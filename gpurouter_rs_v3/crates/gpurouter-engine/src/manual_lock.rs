// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Keep-Manual-Routes helper: locked copper extraction, coverage detection, preservation check.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::types::{EngineBoardInput, EnginePad, EngineTrack, EngineVia};

#[derive(Debug, Clone, Default)]
pub struct ManualLockSummary {
    pub locked_track_count: usize,
    pub locked_via_count: usize,
    pub evicted_conflicting_tracks: usize,
    pub evicted_conflicting_vias: usize,
    pub locked_nets: Vec<String>,
    pub fully_connected_nets: Vec<String>,
    pub covered_pair_keys: BTreeSet<(String, String, String)>,
}

fn round3(v: f64) -> i64 {
    (v * 1000.0).round() as i64
}

/// Canonical order-insensitive signature for a locked track segment.
pub fn track_signature(t: &EngineTrack) -> (String, usize, i64, Vec<(i64, i64)>) {
    let pts: Vec<(i64, i64)> = t.points.iter().map(|p| (round3(p[0]), round3(p[1]))).collect();
    let mut rev = pts.clone();
    rev.reverse();
    let canon = if pts <= rev { pts } else { rev };
    (t.net.clone(), t.layer, round3(t.width), canon)
}

/// Canonical signature for a locked via.
pub fn via_signature(v: &EngineVia) -> (String, i64, i64, i64, i64, usize, usize) {
    (
        v.net.clone(),
        round3(v.x),
        round3(v.y),
        round3(v.diameter),
        round3(v.drill),
        v.start_layer.min(v.end_layer),
        v.start_layer.max(v.end_layer),
    )
}

fn dist_pt_to_seg(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-18 {
        return (px - ax).hypot(py - ay);
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0);
    (px - (ax + t * dx)).hypot(py - (ay + t * dy))
}

struct Uf {
    p: Vec<usize>,
}
impl Uf {
    fn new(n: usize) -> Self {
        Self { p: (0..n).collect() }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.p[x] != x {
            self.p[x] = self.p[self.p[x]];
            x = self.p[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.p[rb] = ra;
        }
    }
}

/// Extract locked manual copper summary and detect pad pairs already connected by locked copper.
pub fn analyze_manual_locks(board: &EngineBoardInput) -> ManualLockSummary {
    let mut locked_nets = BTreeSet::new();
    for t in &board.locked_tracks {
        if !t.net.is_empty() {
            locked_nets.insert(t.net.clone());
        }
    }
    for v in &board.locked_vias {
        if !v.net.is_empty() {
            locked_nets.insert(v.net.clone());
        }
    }

    let pad_by_id: HashMap<&str, &EnginePad> =
        board.pads.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut fully_connected_nets = Vec::new();
    let mut covered_pair_keys = BTreeSet::new();

    for net in &board.nets {
        let net_pads: Vec<&EnginePad> = net
            .pad_ids
            .iter()
            .filter_map(|id| pad_by_id.get(id.as_str()).copied())
            .collect();
        if net_pads.len() < 2 {
            continue;
        }
        let lt: Vec<&EngineTrack> = board
            .locked_tracks
            .iter()
            .filter(|t| t.net == net.name && t.points.len() >= 2)
            .collect();
        let lv: Vec<&EngineVia> = board
            .locked_vias
            .iter()
            .filter(|v| v.net == net.name)
            .collect();
        if lt.is_empty() && lv.is_empty() {
            continue;
        }
        let np = net_pads.len();
        let nt = lt.len();
        let nv = lv.len();
        let mut uf = Uf::new(np + nt + nv);

        for (ti, t) in lt.iter().enumerate() {
            for (pi, pad) in net_pads.iter().enumerate() {
                if !pad.layers.contains(&t.layer) {
                    continue;
                }
                let hit = t.points.windows(2).any(|w| {
                    dist_pt_to_seg(pad.x, pad.y, w[0][0], w[0][1], w[1][0], w[1][1])
                        <= pad.outer_radius() + t.width * 0.5 + 0.5
                });
                if hit {
                    uf.union(pi, np + ti);
                }
            }
        }
        for (vi, v) in lv.iter().enumerate() {
            let lo = v.start_layer.min(v.end_layer);
            let hi = v.start_layer.max(v.end_layer);
            for (pi, pad) in net_pads.iter().enumerate() {
                if pad.layers.iter().any(|&l| l >= lo && l <= hi)
                    && (pad.x - v.x).hypot(pad.y - v.y) <= pad.outer_radius() + v.diameter * 0.5 + 0.5
                {
                    uf.union(pi, np + nt + vi);
                }
            }
            for (ti, t) in lt.iter().enumerate() {
                if t.layer < lo || t.layer > hi {
                    continue;
                }
                let hit = t.points.windows(2).any(|w| {
                    dist_pt_to_seg(v.x, v.y, w[0][0], w[0][1], w[1][0], w[1][1])
                        <= v.diameter * 0.5 + t.width * 0.5 + 0.5
                });
                if hit {
                    uf.union(np + ti, np + nt + vi);
                }
            }
        }
        for i in 0..nt {
            for j in (i + 1)..nt {
                if lt[i].layer != lt[j].layer {
                    continue;
                }
                let tol = (lt[i].width + lt[j].width) * 0.5 + 0.5;
                let hit = lt[i].points.iter().any(|p| {
                    lt[j]
                        .points
                        .windows(2)
                        .any(|w| dist_pt_to_seg(p[0], p[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol)
                });
                if hit {
                    uf.union(np + i, np + j);
                }
            }
        }

        let mut all_connected = true;
        for i in 0..np {
            for j in (i + 1)..np {
                if uf.find(i) == uf.find(j) {
                    let (a, b) = if net_pads[i].id <= net_pads[j].id {
                        (net_pads[i].id.clone(), net_pads[j].id.clone())
                    } else {
                        (net_pads[j].id.clone(), net_pads[i].id.clone())
                    };
                    covered_pair_keys.insert((net.name.clone(), a, b));
                } else {
                    all_connected = false;
                }
            }
        }
        if all_connected {
            fully_connected_nets.push(net.name.clone());
        }
    }

    ManualLockSummary {
        locked_track_count: board.locked_tracks.len(),
        locked_via_count: board.locked_vias.len(),
        evicted_conflicting_tracks: 0,
        evicted_conflicting_vias: 0,
        locked_nets: locked_nets.into_iter().collect(),
        fully_connected_nets,
        covered_pair_keys,
    }
}

/// Remove pre-existing locked copper that physically violates ExactDRC clearance
/// against foreign pads, through-hole drill barrels, keepouts, or board edge,
/// and peel any dangling stub segments on affected `(net, layer)` chains left
/// open by those evictions. All clean locked tracks and vias are preserved
/// byte-for-geometry.
pub fn sanitize_conflicting_locked_copper(
    board: &EngineBoardInput,
) -> (EngineBoardInput, usize, usize) {
    sanitize_conflicting_locked_copper_for_nets(board, None)
}

/// Variant with `strip_nets`: only locked copper belonging to the nets being
/// overwritten is allowed to be stripped; every other net's locked tracks/vias
/// are preserved byte-for-geometry (no DRC eviction on protected nets).
///
/// In `GuidedOnly` / `selected_nets` + `overwrite_guided_nets=true` mode this
/// guarantees that non-target manual copper is 100% bit-locked.
pub fn sanitize_conflicting_locked_copper_for_nets(
    board: &EngineBoardInput,
    strip_nets: Option<&HashSet<String>>,
) -> (EngineBoardInput, usize, usize) {
    let (mut bad_tracks, mut bad_vias) = crate::drc_referee::find_conflicting_locked_copper(board);
    if let Some(strip) = strip_nets {
        for (ti, t) in board.locked_tracks.iter().enumerate() {
            if !strip.contains(&t.net) {
                bad_tracks[ti] = false;
            }
        }
        for (vi, v) in board.locked_vias.iter().enumerate() {
            if !strip.contains(&v.net) {
                bad_vias[vi] = false;
            }
        }
    }
    let has_bad_t = bad_tracks.iter().any(|&b| b);
    let has_bad_v = bad_vias.iter().any(|&b| b);
    if !has_bad_t && !has_bad_v {
        return (board.clone(), 0, 0);
    }

    // Collect `(net, layer)` pairs impacted by directly evicted locked tracks.
    let mut affected: BTreeSet<(String, usize)> = BTreeSet::new();
    for (ti, &is_bad) in bad_tracks.iter().enumerate() {
        if is_bad {
            let t = &board.locked_tracks[ti];
            affected.insert((t.net.clone(), t.layer));
        }
    }

    // Iteratively peel locked track stubs whose open endpoint previously joined
    // an evicted track and is not anchored to any same-net pad, surviving via,
    // or other surviving locked track.
    loop {
        let mut newly_evicted = false;
        for (ti, trk) in board.locked_tracks.iter().enumerate() {
            if bad_tracks[ti] || trk.points.len() < 2 {
                continue;
            }
            if !affected.contains(&(trk.net.clone(), trk.layer)) {
                continue;
            }
            let ends = [trk.points[0], *trk.points.last().unwrap()];
            let mut should_peel = false;
            for end in ends {
                let touched_evicted = board.locked_tracks.iter().enumerate().any(|(tj, ev)| {
                    if !bad_tracks[tj] || ev.net != trk.net || ev.layer != trk.layer || ev.points.len() < 2 {
                        return false;
                    }
                    let tol = (trk.width + ev.width) * 0.5 + 0.5;
                    ev.points.windows(2).any(|w| {
                        dist_pt_to_seg(end[0], end[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol
                    })
                });
                if !touched_evicted {
                    continue;
                }
                let anchored_pad = board.pads.iter().any(|p| {
                    p.net == trk.net
                        && p.layers.contains(&trk.layer)
                        && (end[0] - p.x).hypot(end[1] - p.y) <= p.outer_radius() + trk.width * 0.5 + 0.5
                });
                if anchored_pad {
                    continue;
                }
                let anchored_via = board.locked_vias.iter().enumerate().any(|(vi, v)| {
                    if bad_vias[vi] || v.net != trk.net {
                        return false;
                    }
                    let lo = v.start_layer.min(v.end_layer);
                    let hi = v.start_layer.max(v.end_layer);
                    trk.layer >= lo
                        && trk.layer <= hi
                        && (end[0] - v.x).hypot(end[1] - v.y) <= v.diameter * 0.5 + trk.width * 0.5 + 0.5
                });
                if anchored_via {
                    continue;
                }
                let anchored_track = board.locked_tracks.iter().enumerate().any(|(tj, other)| {
                    if tj == ti
                        || bad_tracks[tj]
                        || other.net != trk.net
                        || other.layer != trk.layer
                        || other.points.len() < 2
                    {
                        return false;
                    }
                    let tol = (trk.width + other.width) * 0.5 + 0.5;
                    other.points.windows(2).any(|w| {
                        dist_pt_to_seg(end[0], end[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol
                    })
                });
                if !anchored_track {
                    should_peel = true;
                    break;
                }
            }
            if should_peel {
                bad_tracks[ti] = true;
                newly_evicted = true;
            }
        }
        if !newly_evicted {
            break;
        }
    }

    // Also evict any surviving locked track island on an affected `(net, layer)` that no
    // longer reaches ANY same-net pad or surviving via (prevents floating locked fragments
    // left stranded after evicting a conflicting middle segment).
    for (anet, alayer) in &affected {
        let idxs: Vec<usize> = board
            .locked_tracks
            .iter()
            .enumerate()
            .filter(|(ti, t)| !bad_tracks[*ti] && &t.net == anet && t.layer == *alayer && t.points.len() >= 2)
            .map(|(ti, _)| ti)
            .collect();
        if idxs.is_empty() {
            continue;
        }
        let m = idxs.len();
        let mut uf = Uf::new(m);
        for a in 0..m {
            let ta = &board.locked_tracks[idxs[a]];
            for b in (a + 1)..m {
                let tb = &board.locked_tracks[idxs[b]];
                let tol = (ta.width + tb.width) * 0.5 + 0.5;
                let touches = ta.points.iter().any(|p| {
                    tb.points.windows(2).any(|w| {
                        dist_pt_to_seg(p[0], p[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol
                    })
                }) || tb.points.iter().any(|p| {
                    ta.points.windows(2).any(|w| {
                        dist_pt_to_seg(p[0], p[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol
                    })
                });
                if touches {
                    uf.union(a, b);
                }
            }
        }
        let mut anchored_roots: BTreeSet<usize> = BTreeSet::new();
        for a in 0..m {
            let ta = &board.locked_tracks[idxs[a]];
            let hits_pad = board.pads.iter().any(|p| {
                &p.net == anet
                    && p.layers.contains(alayer)
                    && ta.points.windows(2).any(|w| {
                        dist_pt_to_seg(p.x, p.y, w[0][0], w[0][1], w[1][0], w[1][1])
                            <= p.outer_radius() + ta.width * 0.5 + 0.5
                    })
            });
            let hits_via = board.locked_vias.iter().enumerate().any(|(vi, v)| {
                if bad_vias[vi] || &v.net != anet {
                    return false;
                }
                let lo = v.start_layer.min(v.end_layer);
                let hi = v.start_layer.max(v.end_layer);
                *alayer >= lo
                    && *alayer <= hi
                    && ta.points.windows(2).any(|w| {
                        dist_pt_to_seg(v.x, v.y, w[0][0], w[0][1], w[1][0], w[1][1])
                            <= v.diameter * 0.5 + ta.width * 0.5 + 0.5
                    })
            });
            if hits_pad || hits_via {
                anchored_roots.insert(uf.find(a));
            }
        }
        for a in 0..m {
            if !anchored_roots.contains(&uf.find(a)) {
                bad_tracks[idxs[a]] = true;
            }
        }
    }

    let evicted_t = bad_tracks.iter().filter(|&&b| b).count();
    let evicted_v = bad_vias.iter().filter(|&&b| b).count();
    let mut clean = board.clone();
    clean.locked_tracks = board
        .locked_tracks
        .iter()
        .enumerate()
        .filter(|(i, _)| !bad_tracks[*i])
        .map(|(_, t)| t.clone())
        .collect();
    clean.locked_vias = board
        .locked_vias
        .iter()
        .enumerate()
        .filter(|(i, _)| !bad_vias[*i])
        .map(|(_, v)| v.clone())
        .collect();
    (clean, evicted_t, evicted_v)
}

/// Verify every locked track and via is preserved byte-for-geometry in the final copper lists.
pub fn verify_manual_preservation(
    expected_tracks: &[EngineTrack],
    expected_vias: &[EngineVia],
    output_tracks: &[EngineTrack],
    output_vias: &[EngineVia],
) -> Result<(), String> {
    let mut got_t: BTreeMap<(String, usize, i64, Vec<(i64, i64)>), usize> = BTreeMap::new();
    for t in output_tracks {
        *got_t.entry(track_signature(t)).or_insert(0) += 1;
    }
    for exp in expected_tracks {
        let sig = track_signature(exp);
        match got_t.get_mut(&sig) {
            Some(c) if *c > 0 => *c -= 1,
            _ => return Err(format!("locked track missing or altered on net '{}'", exp.net)),
        }
    }

    let mut got_v: BTreeMap<(String, i64, i64, i64, i64, usize, usize), usize> = BTreeMap::new();
    for v in output_vias {
        *got_v.entry(via_signature(v)).or_insert(0) += 1;
    }
    for exp in expected_vias {
        let sig = via_signature(exp);
        match got_v.get_mut(&sig) {
            Some(c) if *c > 0 => *c -= 1,
            _ => return Err(format!("locked via missing or altered on net '{}'", exp.net)),
        }
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{EngineDesignRules, EngineLayerSpec, EngineNet, EnginePadShape, PreferredDir};

    #[test]
    fn strip_nets_clears_covered_pairs_for_overwritten_target_nets() {
        let layers = (0..2).map(|i| EngineLayerSpec {
            index: i, name: format!("L{i}"), preferred_dir: PreferredDir::Horizontal,
        }).collect();
        let board = EngineBoardInput {
            name: "STRIP_TEST".into(),
            outline: vec![[0.0,0.0],[400.0,0.0],[400.0,300.0],[0.0,300.0]],
            layers,
            rules: EngineDesignRules::default(),
            pads: vec![
                EnginePad { id: "P0".into(), net: "TGT".into(), component_id: 1, x: 50.0, y: 50.0,
                    layers: vec![0], drill_diameter: 0.0, shape: EnginePadShape::Circle { diameter: 20.0 } },
                EnginePad { id: "P1".into(), net: "TGT".into(), component_id: 2, x: 350.0, y: 50.0,
                    layers: vec![0], drill_diameter: 0.0, shape: EnginePadShape::Circle { diameter: 20.0 } },
                EnginePad { id: "P2".into(), net: "KEEP".into(), component_id: 3, x: 50.0, y: 250.0,
                    layers: vec![0], drill_diameter: 0.0, shape: EnginePadShape::Circle { diameter: 20.0 } },
                EnginePad { id: "P3".into(), net: "KEEP".into(), component_id: 4, x: 350.0, y: 250.0,
                    layers: vec![0], drill_diameter: 0.0, shape: EnginePadShape::Circle { diameter: 20.0 } },
            ],
            keepouts: Vec::new(),
            pour_regions: Vec::new(),
            pour_nets: Vec::new(),
            locked_tracks: vec![
                EngineTrack { net: "TGT".into(), layer: 0, points: vec![[50.0,50.0],[350.0,50.0]], width: 6.0, locked: true },
                EngineTrack { net: "KEEP".into(), layer: 0, points: vec![[50.0,250.0],[350.0,250.0]], width: 6.0, locked: true },
            ],
            locked_vias: Vec::new(),
            nets: vec![
                EngineNet { name: "TGT".into(), width_mil: 6.0, clearance_mil: 6.0,
                    pad_ids: vec!["P0".into(),"P1".into()], priority: 10, is_diff_pair: false, is_power: false },
                EngineNet { name: "KEEP".into(), width_mil: 6.0, clearance_mil: 6.0,
                    pad_ids: vec!["P2".into(),"P3".into()], priority: 10, is_diff_pair: false, is_power: false },
            ],
        };
        let strip: HashSet<String> = ["TGT".to_string()].into_iter().collect();
        let (clean, ev_t, _ev_v) = sanitize_conflicting_locked_copper_for_nets(&board, Some(&strip));
        assert_eq!(ev_t, 0, "clean locked copper of both nets must remain");
        let mut summary = analyze_manual_locks(&clean);
        assert!(summary.covered_pair_keys.contains(&("TGT".into(), "P0".into(), "P1".into())));
        assert!(summary.covered_pair_keys.contains(&("KEEP".into(), "P2".into(), "P3".into())));
        summary.covered_pair_keys.retain(|(net, _, _)| !strip.contains(net));
        summary.fully_connected_nets.retain(|net| !strip.contains(net));
        assert!(!summary.covered_pair_keys.contains(&("TGT".into(), "P0".into(), "P1".into())));
        assert!(summary.covered_pair_keys.contains(&("KEEP".into(), "P2".into(), "P3".into())));
        assert_eq!(clean.locked_tracks.len(), 2);
    }
}
