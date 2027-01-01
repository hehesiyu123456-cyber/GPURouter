// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Direct in-process referee backed by `gpurouter-drc` 32L ExactDRC.
//!
//! Calls `gpurouter_drc_rs::engine::clearance_pass` and `edge_violation` directly
//! in Rust without any C-ABI marshaling, paired with exact per-net connectivity
//! (Union-Find) and dangling-endpoint verification.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use gpurouter_drc_rs::engine::{
    clearance_pass, edge_violation, prim_capsule, prim_circle, prim_from_ring, Kind, Prim, RuleSet,
    Violation, QUAD_SEGS_HOLE, QUAD_SEGS_VIA,
};
use gpurouter_drc_rs::geom::{ring_area_centroid, Pt};

use crate::types::{
    EngineBoardInput, EngineDrcSummary, EngineDrcViolation, EngineTrack, EngineVia,
};

fn build_ruleset(board: &EngineBoardInput) -> RuleSet {
    let r = &board.rules;
    RuleSet {
        clearance_pad_track: r.clearance_pad_track,
        clearance_track_track: r.clearance_track_track,
        clearance_via_track: r.clearance_via_track,
        clearance_via_via: r.clearance_via_via,
        clearance_hole_track: r.clearance_hole_track,
        clearance_hole_hole: r.clearance_hole_hole,
        clearance_keepout: r.clearance_keepout,
        clearance_copper_edge: r.clearance_copper_edge,
        ..RuleSet::default()
    }
}

fn clean_outline(outline: &[[f64; 2]]) -> Vec<Pt> {
    let mut pts: Vec<Pt> = outline.to_vec();
    if pts.len() > 1 && pts[0] == pts[pts.len() - 1] {
        pts.pop();
    }
    pts
}

fn outline_inner_nonempty(outline: &[Pt], d: f64) -> bool {
    if outline.len() < 3 {
        return false;
    }
    let n = outline.len();
    let mut area = 0.0;
    for i in 0..n {
        let a = outline[i];
        let b = outline[(i + 1) % n];
        area += a[0] * b[1] - b[0] * a[1];
    }
    let ccw = area > 0.0;
    let mut lines: Vec<(Pt, Pt)> = Vec::with_capacity(n);
    for i in 0..n {
        let a = outline[i];
        let b = outline[(i + 1) % n];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let l = dx.hypot(dy);
        if l < 1e-12 {
            continue;
        }
        let nx = if ccw { -dy / l } else { dy / l };
        let ny = if ccw { dx / l } else { -dx / l };
        lines.push(([a[0] + nx * d, a[1] + ny * d], [b[0] + nx * d, b[1] + ny * d]));
    }
    if lines.len() < 3 {
        return false;
    }
    let mut ring: Vec<Pt> = Vec::with_capacity(lines.len());
    for i in 0..lines.len() {
        let (p0, p1) = lines[i];
        let (q0, q1) = lines[(i + 1) % lines.len()];
        let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
        let d2 = [q1[0] - q0[0], q1[1] - q0[1]];
        let den = d1[0] * d2[1] - d1[1] * d2[0];
        if den.abs() < 1e-12 {
            ring.push(p1);
            continue;
        }
        let t = ((q0[0] - p0[0]) * d2[1] - (q0[1] - p0[1]) * d2[0]) / den;
        ring.push([p0[0] + t * d1[0], p0[1] + t * d1[1]]);
    }
    let (a, _) = ring_area_centroid(&ring);
    a.abs() > 1e-9
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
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

fn point_in_or_near_poly(px: f64, py: f64, ring: &[[f64; 2]], tol: f64) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (xi, yi) = (ring[i][0], ring[i][1]);
        let (xj, yj) = (ring[j][0], ring[j][1]);
        if dist_pt_to_seg(px, py, xi, yi, xj, yj) <= tol {
            return true;
        }
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / ((yj - yi).abs().max(1e-18) * (yj - yi).signum()) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Run direct in-process ExactDRC clearance, board-edge, dangling, and connectivity checks.
///
/// Checks both newly routed copper and preserved locked copper against all static pads,
/// through-hole drill barrels, keepouts, board edges, and other tracks, matching the
/// exact semantics of Python `gpurouter.drc.exact_drc.check_board_drc` on exported `.ses`.
pub fn run_exact_drc(
    board: &EngineBoardInput,
    tracks: &[EngineTrack],
    vias: &[EngineVia],
) -> EngineDrcSummary {
    run_exact_drc_opts(board, tracks, vias, true)
}

/// Run ExactDRC with explicit control over whether locked pre-existing copper participates
/// as live (`is_routed = true`) primitives in clearance and board-edge checks.
pub fn run_exact_drc_opts(
    board: &EngineBoardInput,
    tracks: &[EngineTrack],
    vias: &[EngineVia],
    check_locked_copper: bool,
) -> EngineDrcSummary {
    let t0 = Instant::now();
    let nl = board.num_layers();
    let rules = build_ruleset(board);

    let mut nets: Vec<String> = Vec::new();
    let mut net_index: HashMap<String, u32> = HashMap::new();
    let mut intern_net = |name: &str| -> u32 {
        if let Some(&id) = net_index.get(name) {
            return id;
        }
        let id = nets.len() as u32;
        nets.push(name.to_owned());
        net_index.insert(name.to_owned(), id);
        id
    };

    let mut layer_prims: Vec<Vec<Prim>> = (0..nl).map(|_| Vec::new()).collect();
    let mut layer_tracks: Vec<Vec<(u32, Vec<Pt>, f64, bool)>> = (0..nl).map(|_| Vec::new()).collect();

    // 1. Keepouts
    for ko in &board.keepouts {
        let nid = intern_net(ko.net.as_deref().unwrap_or(""));
        for &li in &ko.layers {
            if li < nl && ko.polygon.len() >= 3 {
                layer_prims[li].push(prim_from_ring(
                    Kind::Keepout,
                    nid,
                    li as u32,
                    u32::MAX,
                    false,
                    ko.polygon.clone(),
                ));
            }
        }
    }

    // 2. Pads + pad drill holes (assign unique synthetic net names to unconnected pads
    // matching Python `exact_drc.py` `__UNCONN_PAD_<idx>` semantics).
    for (pi, pad) in board.pads.iter().enumerate() {
        let syn_name;
        let net_name = if pad.net.is_empty() {
            syn_name = format!("__UNCONN_PAD_{pi}");
            syn_name.as_str()
        } else {
            pad.net.as_str()
        };
        let nid = intern_net(net_name);
        let ring = pad.copper_ring();
        for &li in &pad.layers {
            if li < nl && ring.len() >= 3 {
                layer_prims[li].push(prim_from_ring(
                    Kind::Pad,
                    nid,
                    li as u32,
                    pad.component_id,
                    false,
                    ring.clone(),
                ));
            }
        }
        if pad.drill_diameter > 0.0 {
            let r = pad.drill_diameter * 0.5;
            for (li, prims) in layer_prims.iter_mut().enumerate() {
                prims.push(prim_circle(
                    Kind::Hole,
                    nid,
                    li as u32,
                    pad.component_id,
                    false,
                    pad.x,
                    pad.y,
                    r,
                    QUAD_SEGS_HOLE,
                ));
            }
        }
    }

    // 3. Locked + routed tracks
    // In SES export / audit-ses parity mode, every track present in the final copper
    // (both preserved locked tracks and newly routed tracks) is live copper checked
    // against all static pads, drill holes, keepouts, and tracks.
    let mut all_tracks: Vec<&EngineTrack> =
        Vec::with_capacity(board.locked_tracks.len() + tracks.len());
    all_tracks.extend(board.locked_tracks.iter());
    all_tracks.extend(tracks.iter());

    for t in &all_tracks {
        if t.layer >= nl || t.points.is_empty() {
            continue;
        }
        let nid = intern_net(&t.net);
        let is_routed = check_locked_copper || !t.locked;
        layer_prims[t.layer].push(prim_capsule(
            nid,
            t.layer as u32,
            &t.points,
            t.width,
            is_routed,
        ));
        layer_tracks[t.layer].push((nid, t.points.clone(), t.width, t.locked));
    }

    // 4. Locked + routed vias
    let mut all_vias: Vec<&EngineVia> = Vec::with_capacity(board.locked_vias.len() + vias.len());
    all_vias.extend(board.locked_vias.iter());
    all_vias.extend(vias.iter());

    for v in &all_vias {
        let nid = intern_net(&v.net);
        let lo = v.start_layer.min(v.end_layer);
        let hi = v.start_layer.max(v.end_layer).min(nl.saturating_sub(1));
        let is_routed = check_locked_copper || !v.locked;
        let vr = v.diameter * 0.5;
        let hr = v.drill * 0.5;
        for li in lo..=hi {
            layer_prims[li].push(prim_circle(
                Kind::Via,
                nid,
                li as u32,
                u32::MAX,
                is_routed,
                v.x,
                v.y,
                vr,
                QUAD_SEGS_VIA,
            ));
            if hr > 0.0 {
                layer_prims[li].push(prim_circle(
                    Kind::Hole,
                    nid,
                    li as u32,
                    u32::MAX,
                    is_routed,
                    v.x,
                    v.y,
                    hr,
                    QUAD_SEGS_HOLE,
                ));
            }
        }
    }

    // Run sealed gpurouter-drc clearance_pass per layer.
    let mut seen: HashSet<(String, String, String, i64, i64)> = HashSet::new();
    let mut raw_results: Vec<Violation> = Vec::new();
    let mut build_ns: u128 = 0;
    let mut query_ns: u128 = 0;
    let mut check_ns: u128 = 0;
    let mut kind_counts = [0u32; 25];

    for (li, prims) in layer_prims.iter().enumerate() {
        if prims.len() >= 2 {
            let layer_name = board
                .layers
                .get(li)
                .map(|l| l.name.as_str())
                .unwrap_or("L?");
            let _ = clearance_pass(
                &rules,
                prims,
                &nets,
                layer_name,
                &mut seen,
                &mut raw_results,
                &mut build_ns,
                &mut query_ns,
                &mut check_ns,
                &mut kind_counts,
            );
        }
    }
    let clearance_violations = raw_results.len();

    // Board-edge pass (unlocked tracks only).
    let outline = clean_outline(&board.outline);
    let mut edge_violations = 0usize;
    if !outline.is_empty() && outline_inner_nonempty(&outline, rules.clearance_copper_edge - rules.clearance_eps) {
        for (li, trks) in layer_tracks.iter().enumerate() {
            let layer_name = board
                .layers
                .get(li)
                .map(|l| l.name.as_str())
                .unwrap_or("L?");
            for (nid, pts, width, locked) in trks {
                if !check_locked_copper && *locked {
                    continue;
                }
                if let Some(v) = edge_violation(
                    &rules,
                    &outline,
                    pts,
                    *width,
                    &nets[*nid as usize],
                    layer_name,
                ) {
                    edge_violations += 1;
                    raw_results.push(v);
                }
            }
        }
    }

    // Connectivity & dangling endpoint checks per net.
    let (dangling_count, unconnected_count) = check_connectivity_and_dangling(board, tracks, vias);

    let violations = raw_results
        .into_iter()
        .map(|v| EngineDrcViolation {
            sub_type: v.sub_type,
            net_a: v.net_a,
            net_b: v.net_b,
            layer: v.layer,
            x: v.x,
            y: v.y,
            measured_mil: v.measured_mil,
            required_mil: v.required_mil,
            category: v.category,
        })
        .collect();

    EngineDrcSummary {
        clearance_violations,
        edge_violations,
        dangling_count,
        unconnected_count,
        total_drc_ms: t0.elapsed().as_secs_f64() * 1000.0,
        violations,
    }
}

fn check_connectivity_and_dangling(
    board: &EngineBoardInput,
    tracks: &[EngineTrack],
    vias: &[EngineVia],
) -> (usize, usize) {
    let mut dangling = 0usize;
    let mut unconnected = 0usize;
    let touch_tol = 0.5 * board.rules.pitch_mil.max(0.5);

    let pad_by_id: HashMap<&str, &crate::types::EnginePad> =
        board.pads.iter().map(|p| (p.id.as_str(), p)).collect();

    for net in &board.nets {
        let net_pads: Vec<&crate::types::EnginePad> = net
            .pad_ids
            .iter()
            .filter_map(|id| pad_by_id.get(id.as_str()).copied())
            .collect();
        if net_pads.len() < 2 {
            continue;
        }
        let net_tracks: Vec<&EngineTrack> = board
            .locked_tracks
            .iter()
            .chain(tracks.iter())
            .filter(|t| t.net == net.name && t.points.len() >= 2)
            .collect();
        let net_vias: Vec<&EngineVia> = board
            .locked_vias
            .iter()
            .chain(vias.iter())
            .filter(|v| v.net == net.name)
            .collect();

        let n_p = net_pads.len();
        let n_t = net_tracks.len();
        let n_v = net_vias.len();
        let mut uf = UnionFind::new(n_p + n_t + n_v);

        // Precompute pad polygons once for this net.
        let pad_rings: Vec<Vec<[f64; 2]>> = net_pads.iter().map(|p| p.copper_ring()).collect();

        // Pad <-> Track
        for (ti, trk) in net_tracks.iter().enumerate() {
            let t_node = n_p + ti;
            for (pi, pad) in net_pads.iter().enumerate() {
                if !pad.layers.contains(&trk.layer) {
                    continue;
                }
                let hit = trk.points.iter().any(|pt| {
                    point_in_or_near_poly(pt[0], pt[1], &pad_rings[pi], trk.width * 0.5 + 0.1)
                }) || trk.points.windows(2).any(|w| {
                    dist_pt_to_seg(pad.x, pad.y, w[0][0], w[0][1], w[1][0], w[1][1])
                        <= pad.outer_radius() + trk.width * 0.5 + 0.1
                });
                if hit {
                    uf.union(pi, t_node);
                }
            }
        }

        // Pad <-> Via
        for (vi, via) in net_vias.iter().enumerate() {
            let v_node = n_p + n_t + vi;
            let lo = via.start_layer.min(via.end_layer);
            let hi = via.start_layer.max(via.end_layer);
            for (pi, pad) in net_pads.iter().enumerate() {
                if pad.layers.iter().any(|&l| l >= lo && l <= hi)
                    && point_in_or_near_poly(via.x, via.y, &pad_rings[pi], via.diameter * 0.5 + 0.1)
                {
                    uf.union(pi, v_node);
                }
            }
        }

        // Via <-> Track
        for (vi, via) in net_vias.iter().enumerate() {
            let v_node = n_p + n_t + vi;
            let lo = via.start_layer.min(via.end_layer);
            let hi = via.start_layer.max(via.end_layer);
            for (ti, trk) in net_tracks.iter().enumerate() {
                if trk.layer < lo || trk.layer > hi {
                    continue;
                }
                let hit = trk.points.windows(2).any(|w| {
                    dist_pt_to_seg(via.x, via.y, w[0][0], w[0][1], w[1][0], w[1][1])
                        <= via.diameter * 0.5 + trk.width * 0.5 + 0.1
                });
                if hit {
                    uf.union(n_p + ti, v_node);
                }
            }
        }

        // Track <-> Track (same layer, T-junction / endpoint overlap allowed)
        for i in 0..n_t {
            for j in (i + 1)..n_t {
                if net_tracks[i].layer != net_tracks[j].layer {
                    continue;
                }
                let tol = (net_tracks[i].width + net_tracks[j].width) * 0.5 + 0.1;
                let connected = net_tracks[i].points.iter().any(|p| {
                    net_tracks[j]
                        .points
                        .windows(2)
                        .any(|w| dist_pt_to_seg(p[0], p[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol)
                }) || net_tracks[j].points.iter().any(|p| {
                    net_tracks[i]
                        .points
                        .windows(2)
                        .any(|w| dist_pt_to_seg(p[0], p[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol)
                });
                if connected {
                    uf.union(n_p + i, n_p + j);
                }
            }
        }

        let root0 = uf.find(0);
        for pi in 1..n_p {
            if uf.find(pi) != root0 {
                unconnected += 1;
            }
        }

        // Dangling check: unlocked track endpoints must land on a pad, via, or another segment.
        for (ti, trk) in net_tracks.iter().enumerate() {
            if trk.locked {
                continue;
            }
            for end in [trk.points[0], *trk.points.last().unwrap()] {
                let on_pad = net_pads.iter().enumerate().any(|(pi, pad)| {
                    pad.layers.contains(&trk.layer)
                        && point_in_or_near_poly(end[0], end[1], &pad_rings[pi], trk.width * 0.5 + touch_tol)
                });
                if on_pad {
                    continue;
                }
                let on_via = net_vias.iter().any(|v| {
                    let lo = v.start_layer.min(v.end_layer);
                    let hi = v.start_layer.max(v.end_layer);
                    trk.layer >= lo
                        && trk.layer <= hi
                        && (end[0] - v.x).hypot(end[1] - v.y) <= v.diameter * 0.5 + touch_tol
                });
                if on_via {
                    continue;
                }
                let on_other_trk = net_tracks.iter().enumerate().any(|(tj, other)| {
                    if tj == ti || other.layer != trk.layer {
                        return false;
                    }
                    let tol = (trk.width + other.width) * 0.5 + touch_tol;
                    other
                        .points
                        .windows(2)
                        .any(|w| dist_pt_to_seg(end[0], end[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol)
                });
                if !on_other_trk {
                    dangling += 1;
                }
            }
        }

        // Orphaned via check (matches Python `exact_drc.py` "Orphaned via"):
        // any unlocked via touching zero pads and zero tracks on its spanned layers is dangling.
        for via in &net_vias {
            if via.locked {
                continue;
            }
            let lo = via.start_layer.min(via.end_layer);
            let hi = via.start_layer.max(via.end_layer);
            let touches_pad = net_pads.iter().enumerate().any(|(pi, pad)| {
                pad.layers.iter().any(|&l| l >= lo && l <= hi)
                    && point_in_or_near_poly(via.x, via.y, &pad_rings[pi], via.diameter * 0.5 + touch_tol)
            });
            if touches_pad {
                continue;
            }
            let touches_trk = net_tracks.iter().any(|trk| {
                trk.layer >= lo
                    && trk.layer <= hi
                    && trk.points.windows(2).any(|w| {
                        dist_pt_to_seg(via.x, via.y, w[0][0], w[0][1], w[1][0], w[1][1])
                            <= via.diameter * 0.5 + trk.width * 0.5 + touch_tol
                    })
            });
            if !touches_trk {
                dangling += 1;
            }
        }
    }

    (dangling, unconnected)
}

/// Return the names of multi-pin nets that still have at least one disconnected pad island,
/// plus the count of fully connected multi-pin nets.
pub fn analyze_net_connectivity(
    board: &EngineBoardInput,
    tracks: &[EngineTrack],
    vias: &[EngineVia],
) -> (usize, Vec<String>) {
    let mut completed = 0usize;
    let mut incomplete = Vec::new();
    let pad_by_id: HashMap<&str, &crate::types::EnginePad> =
        board.pads.iter().map(|p| (p.id.as_str(), p)).collect();

    for net in &board.nets {
        let net_pads: Vec<&crate::types::EnginePad> = net
            .pad_ids
            .iter()
            .filter_map(|id| pad_by_id.get(id.as_str()).copied())
            .collect();
        if net_pads.len() < 2 {
            continue;
        }
        let net_tracks: Vec<&EngineTrack> = board
            .locked_tracks
            .iter()
            .chain(tracks.iter())
            .filter(|t| t.net == net.name && t.points.len() >= 2)
            .collect();
        let net_vias: Vec<&EngineVia> = board
            .locked_vias
            .iter()
            .chain(vias.iter())
            .filter(|v| v.net == net.name)
            .collect();

        let n_p = net_pads.len();
        let n_t = net_tracks.len();
        let n_v = net_vias.len();
        let mut uf = UnionFind::new(n_p + n_t + n_v);
        let pad_rings: Vec<Vec<[f64; 2]>> = net_pads.iter().map(|p| p.copper_ring()).collect();

        for (ti, trk) in net_tracks.iter().enumerate() {
            let t_node = n_p + ti;
            for (pi, pad) in net_pads.iter().enumerate() {
                if !pad.layers.contains(&trk.layer) {
                    continue;
                }
                let hit = trk.points.iter().any(|pt| {
                    point_in_or_near_poly(pt[0], pt[1], &pad_rings[pi], trk.width * 0.5 + 0.1)
                }) || trk.points.windows(2).any(|w| {
                    dist_pt_to_seg(pad.x, pad.y, w[0][0], w[0][1], w[1][0], w[1][1])
                        <= pad.outer_radius() + trk.width * 0.5 + 0.1
                });
                if hit {
                    uf.union(pi, t_node);
                }
            }
        }
        for (vi, via) in net_vias.iter().enumerate() {
            let v_node = n_p + n_t + vi;
            let lo = via.start_layer.min(via.end_layer);
            let hi = via.start_layer.max(via.end_layer);
            for (pi, pad) in net_pads.iter().enumerate() {
                if pad.layers.iter().any(|&l| l >= lo && l <= hi)
                    && point_in_or_near_poly(via.x, via.y, &pad_rings[pi], via.diameter * 0.5 + 0.1)
                {
                    uf.union(pi, v_node);
                }
            }
        }
        for (vi, via) in net_vias.iter().enumerate() {
            let v_node = n_p + n_t + vi;
            let lo = via.start_layer.min(via.end_layer);
            let hi = via.start_layer.max(via.end_layer);
            for (ti, trk) in net_tracks.iter().enumerate() {
                if trk.layer < lo || trk.layer > hi {
                    continue;
                }
                let hit = trk.points.windows(2).any(|w| {
                    dist_pt_to_seg(via.x, via.y, w[0][0], w[0][1], w[1][0], w[1][1])
                        <= via.diameter * 0.5 + trk.width * 0.5 + 0.1
                });
                if hit {
                    uf.union(n_p + ti, v_node);
                }
            }
        }
        for i in 0..n_t {
            for j in (i + 1)..n_t {
                if net_tracks[i].layer != net_tracks[j].layer {
                    continue;
                }
                let tol = (net_tracks[i].width + net_tracks[j].width) * 0.5 + 0.1;
                let connected = net_tracks[i].points.iter().any(|p| {
                    net_tracks[j]
                        .points
                        .windows(2)
                        .any(|w| dist_pt_to_seg(p[0], p[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol)
                }) || net_tracks[j].points.iter().any(|p| {
                    net_tracks[i]
                        .points
                        .windows(2)
                        .any(|w| dist_pt_to_seg(p[0], p[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol)
                });
                if connected {
                    uf.union(n_p + i, n_p + j);
                }
            }
        }
        let root0 = uf.find(0);
        if (1..n_p).all(|pi| uf.find(pi) == root0) {
            completed += 1;
        } else {
            incomplete.push(net.name.clone());
        }
    }
    (completed, incomplete)
}

/// Hard-gate legalization: if any clearance, board-edge, or dangling-endpoint violation
/// survives all repair passes, deterministically evict the minimal offending unlocked
/// track/via and prune any resulting dangling stubs so exported copper never ships shorts.
pub fn legalize_zero_drc(
    board: &EngineBoardInput,
    tracks: &mut Vec<EngineTrack>,
    vias: &mut Vec<EngineVia>,
) -> EngineDrcSummary {
    let mut drc = run_exact_drc(board, tracks, vias);
    if drc.clearance_violations == 0 && drc.edge_violations == 0 && drc.dangling_count == 0 {
        return drc;
    }

    let pad_by_id: HashMap<&str, &crate::types::EnginePad> =
        board.pads.iter().map(|p| (p.id.as_str(), p)).collect();
    let touch_tol = 0.5 * board.rules.pitch_mil.max(0.5);
    let max_steps = (tracks.len() + vias.len()).min(2048) + 16;

    for _step in 0..max_steps {
        if drc.clearance_violations == 0 && drc.edge_violations == 0 && drc.dangling_count == 0 {
            break;
        }

        // 1. Evict closest unlocked track/via participating in clearance or edge violations.
        // When multiple distinct violations exist on large boards, evict one closest primitive
        // per unique violation in a batch (avoiding hundreds of full ExactDRC re-runs).
        if drc.clearance_violations + drc.edge_violations > 0 {
            let clr_viols: Vec<&EngineDrcViolation> = drc
                .violations
                .iter()
                .filter(|v| {
                    let c = v.category.to_ascii_lowercase();
                    let s = v.sub_type.to_ascii_lowercase();
                    c.contains("clearance")
                        || c.contains("edge")
                        || s.contains("clearance")
                        || s.contains("edge")
                        || s.contains("track")
                        || s.contains("via")
                        || s.contains("hole")
                        || s.contains("slot")
                })
                .collect();
            if clr_viols.is_empty() {
                break;
            }
            let batch_limit = if tracks.len() > 1500 { 16 } else { 1 };
            let mut drop_t: HashSet<usize> = HashSet::new();
            let mut drop_v: HashSet<usize> = HashSet::new();

            for v in clr_viols {
                if drop_t.len() + drop_v.len() >= batch_limit {
                    break;
                }
                let v_layer_idx = board.layers.iter().position(|l| l.name == v.layer);
                let sub_low = v.sub_type.to_ascii_lowercase();
                let prefer_via = (sub_low.contains("via") || sub_low.contains("hole"))
                    && !sub_low.contains("track");

                let mut best_trk: Option<(f64, usize)> = None;
                for (ti, t) in tracks.iter().enumerate() {
                    if t.locked || drop_t.contains(&ti) {
                        continue;
                    }
                    if t.net != v.net_a && t.net != v.net_b {
                        continue;
                    }
                    let layer_pen = match v_layer_idx {
                        Some(li) if li == t.layer => 0.0,
                        Some(_) => 10_000.0,
                        None => 0.0,
                    };
                    let d = t
                        .points
                        .windows(2)
                        .map(|w| dist_pt_to_seg(v.x, v.y, w[0][0], w[0][1], w[1][0], w[1][1]))
                        .fold(f64::INFINITY, f64::min);
                    let score = layer_pen + d;
                    if best_trk.is_none() || score < best_trk.unwrap().0 {
                        best_trk = Some((score, ti));
                    }
                }

                let mut best_via: Option<(f64, usize)> = None;
                for (vi, via) in vias.iter().enumerate() {
                    if via.locked || drop_v.contains(&vi) {
                        continue;
                    }
                    if via.net != v.net_a && via.net != v.net_b {
                        continue;
                    }
                    let lo = via.start_layer.min(via.end_layer);
                    let hi = via.start_layer.max(via.end_layer);
                    let layer_pen = match v_layer_idx {
                        Some(li) if li >= lo && li <= hi => 0.0,
                        Some(_) => 10_000.0,
                        None => 0.0,
                    };
                    let d = (via.x - v.x).hypot(via.y - v.y);
                    let score = layer_pen + d;
                    if best_via.is_none() || score < best_via.unwrap().0 {
                        best_via = Some((score, vi));
                    }
                }

                match (best_trk, best_via) {
                    (Some((dt, ti)), Some((dv, vi))) => {
                        if (prefer_via && dv <= dt + 4.0) || dv + 1.0 < dt {
                            drop_v.insert(vi);
                        } else {
                            drop_t.insert(ti);
                        }
                    }
                    (Some((_, ti)), None) => {
                        drop_t.insert(ti);
                    }
                    (None, Some((_, vi))) => {
                        drop_v.insert(vi);
                    }
                    (None, None) => {}
                }
            }

            let removed_any = !drop_t.is_empty() || !drop_v.is_empty();
            if !removed_any {
                break;
            }
            if !drop_t.is_empty() {
                let mut idx = 0usize;
                tracks.retain(|_| {
                    let keep = !drop_t.contains(&idx);
                    idx += 1;
                    keep
                });
            }
            if !drop_v.is_empty() {
                let mut idx = 0usize;
                vias.retain(|_| {
                    let keep = !drop_v.contains(&idx);
                    idx += 1;
                    keep
                });
            }
            // Prune dangling stubs and orphaned vias immediately after eviction.
            prune_dangling_and_orphan_vias(board, &pad_by_id, touch_tol, tracks, vias);
            drc = run_exact_drc(board, tracks, vias);
            continue;
        }

        // 2. Prune any remaining dangling unlocked tracks / orphaned vias.
        if drc.dangling_count > 0 {
            let pruned = prune_dangling_and_orphan_vias(board, &pad_by_id, touch_tol, tracks, vias);
            if pruned == 0 {
                break;
            }
            drc = run_exact_drc(board, tracks, vias);
        }
    }

    drc
}

fn prune_dangling_and_orphan_vias(
    board: &EngineBoardInput,
    pad_by_id: &HashMap<&str, &crate::types::EnginePad>,
    touch_tol: f64,
    tracks: &mut Vec<EngineTrack>,
    vias: &mut Vec<EngineVia>,
) -> usize {
    let mut total_removed = 0usize;
    loop {
        let mut drop_tracks = vec![false; tracks.len()];
        let mut removed_this_round = 0usize;

        for (ti, trk) in tracks.iter().enumerate() {
            if trk.locked || trk.points.len() < 2 {
                continue;
            }
            let net_pads: Vec<&crate::types::EnginePad> = board
                .nets
                .iter()
                .find(|n| n.name == trk.net)
                .map(|n| {
                    n.pad_ids
                        .iter()
                        .filter_map(|id| pad_by_id.get(id.as_str()).copied())
                        .collect()
                })
                .unwrap_or_default();
            let pad_rings: Vec<Vec<[f64; 2]>> = net_pads.iter().map(|p| p.copper_ring()).collect();

            let mut is_dangling = false;
            for end in [trk.points[0], *trk.points.last().unwrap()] {
                let on_pad = net_pads.iter().enumerate().any(|(pi, pad)| {
                    pad.layers.contains(&trk.layer)
                        && point_in_or_near_poly(
                            end[0],
                            end[1],
                            &pad_rings[pi],
                            trk.width * 0.5 + touch_tol,
                        )
                });
                if on_pad {
                    continue;
                }
                let on_via = board
                    .locked_vias
                    .iter()
                    .chain(vias.iter())
                    .any(|v| {
                        v.net == trk.net && {
                            let lo = v.start_layer.min(v.end_layer);
                            let hi = v.start_layer.max(v.end_layer);
                            trk.layer >= lo
                                && trk.layer <= hi
                                && (end[0] - v.x).hypot(end[1] - v.y) <= v.diameter * 0.5 + touch_tol
                        }
                    });
                if on_via {
                    continue;
                }
                let on_other = board
                    .locked_tracks
                    .iter()
                    .enumerate()
                    .map(|(_, t)| (usize::MAX, t))
                    .chain(tracks.iter().enumerate())
                    .any(|(tj, other)| {
                        if tj == ti || other.net != trk.net || other.layer != trk.layer {
                            return false;
                        }
                        let tol = (trk.width + other.width) * 0.5 + touch_tol;
                        other.points.windows(2).any(|w| {
                            dist_pt_to_seg(end[0], end[1], w[0][0], w[0][1], w[1][0], w[1][1])
                                <= tol
                        })
                    });
                if !on_other {
                    is_dangling = true;
                    break;
                }
            }
            if is_dangling {
                drop_tracks[ti] = true;
                removed_this_round += 1;
            }
        }

        if removed_this_round > 0 {
            let mut idx = 0usize;
            tracks.retain(|_| {
                let keep = !drop_tracks[idx];
                idx += 1;
                keep
            });
            total_removed += removed_this_round;
        }

        // Remove unlocked vias that no longer connect at least 2 distinct copper layers/elements.
        let mut drop_vias = vec![false; vias.len()];
        let mut vias_removed = 0usize;
        for (vi, via) in vias.iter().enumerate() {
            if via.locked {
                continue;
            }
            let lo = via.start_layer.min(via.end_layer);
            let hi = via.start_layer.max(via.end_layer);
            let mut touched_layers: HashSet<usize> = HashSet::new();
            for t in board.locked_tracks.iter().chain(tracks.iter()) {
                if t.net != via.net || t.layer < lo || t.layer > hi {
                    continue;
                }
                let tol = via.diameter * 0.5 + t.width * 0.5 + touch_tol;
                if t.points
                    .windows(2)
                    .any(|w| dist_pt_to_seg(via.x, via.y, w[0][0], w[0][1], w[1][0], w[1][1]) <= tol)
                {
                    touched_layers.insert(t.layer);
                }
            }
            for p in &board.pads {
                if p.net != via.net {
                    continue;
                }
                let ring = p.copper_ring();
                if point_in_or_near_poly(via.x, via.y, &ring, via.diameter * 0.5 + touch_tol) {
                    for &l in &p.layers {
                        if l >= lo && l <= hi {
                            touched_layers.insert(l);
                        }
                    }
                }
            }
            // A plane_access via connecting a pad/stub to a same-net internal copper pour
            // counts the pour's layer as a live connection ONLY if it already touches at least
            // one real pad or track (so a completely detached via on 2 pours is still pruned!).
            if !touched_layers.is_empty()
                && !board.pour_regions.is_empty()
                && board.pour_nets.iter().any(|n| n == &via.net)
            {
                for pr in &board.pour_regions {
                    if pr.net == via.net
                        && pr.layer >= lo
                        && pr.layer <= hi
                        && point_in_or_near_poly(via.x, via.y, &pr.polygon, via.diameter * 0.5)
                    {
                        touched_layers.insert(pr.layer);
                    }
                }
            }
            if touched_layers.len() < 2 {
                drop_vias[vi] = true;
                vias_removed += 1;
            }
        }
        if vias_removed > 0 {
            let mut idx = 0usize;
            vias.retain(|_| {
                let keep = !drop_vias[idx];
                idx += 1;
                keep
            });
            total_removed += vias_removed;
        }

        if removed_this_round == 0 && vias_removed == 0 {
            break;
        }
    }
    total_removed
}

/// Identify indices of `board.locked_tracks` and `board.locked_vias` whose exact
/// geometry violates clearance against foreign static board obstacles (pads,
/// through-hole drill barrels, keepouts) or the board outline edge.
///
/// Uses the same `gpurouter-drc` primitive geometry, clearance rules, and epsilon
/// (`CLEARANCE_EPS` / `PRUNE_EPS`) as `run_exact_drc`.
pub fn find_conflicting_locked_copper(board: &EngineBoardInput) -> (Vec<bool>, Vec<bool>) {
    use gpurouter_drc_rs::engine::{
        analytic_cap_dist, prim_dist, required_clearance, PRUNE_EPS,
    };

    let nl = board.num_layers();
    let rules = build_ruleset(board);
    let mut bad_tracks = vec![false; board.locked_tracks.len()];
    let mut bad_vias = vec![false; board.locked_vias.len()];
    if board.locked_tracks.is_empty() && board.locked_vias.is_empty() {
        return (bad_tracks, bad_vias);
    }

    let mut nets: Vec<String> = Vec::new();
    let mut net_index: HashMap<String, u32> = HashMap::new();
    let mut intern_net = |name: &str| -> u32 {
        if let Some(&id) = net_index.get(name) {
            return id;
        }
        let id = nets.len() as u32;
        nets.push(name.to_owned());
        net_index.insert(name.to_owned(), id);
        id
    };

    // Build static per-layer obstacles: keepouts, pads, and through-hole drill barrels.
    let mut static_prims: Vec<Vec<Prim>> = (0..nl).map(|_| Vec::new()).collect();
    for ko in &board.keepouts {
        let nid = intern_net(ko.net.as_deref().unwrap_or(""));
        for &li in &ko.layers {
            if li < nl && ko.polygon.len() >= 3 {
                static_prims[li].push(prim_from_ring(
                    Kind::Keepout,
                    nid,
                    li as u32,
                    u32::MAX,
                    false,
                    ko.polygon.clone(),
                ));
            }
        }
    }
    for pad in &board.pads {
        let nid = intern_net(&pad.net);
        let ring = pad.copper_ring();
        for &li in &pad.layers {
            if li < nl && ring.len() >= 3 {
                static_prims[li].push(prim_from_ring(
                    Kind::Pad,
                    nid,
                    li as u32,
                    pad.component_id,
                    false,
                    ring.clone(),
                ));
            }
        }
        if pad.drill_diameter > 0.0 {
            let r = pad.drill_diameter * 0.5;
            for (li, prims) in static_prims.iter_mut().enumerate() {
                prims.push(prim_circle(
                    Kind::Hole,
                    nid,
                    li as u32,
                    pad.component_id,
                    false,
                    pad.x,
                    pad.y,
                    r,
                    QUAD_SEGS_HOLE,
                ));
            }
        }
    }

    let bbox_dist = |a: &[f64; 4], b: &[f64; 4]| -> f64 {
        let dx = (a[0] - b[2]).max(b[0] - a[2]).max(0.0);
        let dy = (a[1] - b[3]).max(b[1] - a[3]).max(0.0);
        (dx * dx + dy * dy).sqrt()
    };

    let conflicts_with_static = |prim: &Prim, layer: usize| -> bool {
        if layer >= static_prims.len() {
            return false;
        }
        for sp in &static_prims[layer] {
            let has_keepout = sp.kind == Kind::Keepout || prim.kind == Kind::Keepout;
            let same_hole_pair = prim.kind == Kind::Hole && sp.kind == Kind::Hole;
            if prim.net_id == sp.net_id && !has_keepout && !same_hole_pair {
                continue;
            }
            if same_hole_pair
                && (prim.centroid[0] - sp.centroid[0]).hypot(prim.centroid[1] - sp.centroid[1])
                    < rules.touch_tol
            {
                continue;
            }
            let req = required_clearance(&rules, prim.kind, sp.kind);
            if bbox_dist(&prim.bbox, &sp.bbox) + rules.clearance_eps >= req {
                continue;
            }
            if let (Some(ca), Some(cb)) = (&prim.cap, &sp.cap) {
                if analytic_cap_dist(ca, cb) + rules.clearance_eps >= req + PRUNE_EPS {
                    continue;
                }
            }
            let d = prim_dist(prim, sp);
            if d + rules.clearance_eps < req + PRUNE_EPS {
                return true;
            }
        }
        false
    };

    let outline = clean_outline(&board.outline);
    let check_edge = !outline.is_empty()
        && outline_inner_nonempty(&outline, rules.clearance_copper_edge - rules.clearance_eps);

    for (ti, t) in board.locked_tracks.iter().enumerate() {
        if t.layer >= nl || t.points.is_empty() {
            continue;
        }
        let nid = intern_net(&t.net);
        let prim = prim_capsule(nid, t.layer as u32, &t.points, t.width, true);
        if conflicts_with_static(&prim, t.layer) {
            bad_tracks[ti] = true;
            continue;
        }
        if check_edge {
            let lname = board
                .layers
                .get(t.layer)
                .map(|l| l.name.as_str())
                .unwrap_or("L?");
            if edge_violation(&rules, &outline, &t.points, t.width, &t.net, lname).is_some() {
                bad_tracks[ti] = true;
            }
        }
    }

    for (vi, v) in board.locked_vias.iter().enumerate() {
        let nid = intern_net(&v.net);
        let lo = v.start_layer.min(v.end_layer);
        let hi = v.start_layer.max(v.end_layer).min(nl.saturating_sub(1));
        let vr = v.diameter * 0.5;
        let hr = v.drill * 0.5;
        'via_layers: for li in lo..=hi {
            let vp = prim_circle(Kind::Via, nid, li as u32, u32::MAX, true, v.x, v.y, vr, QUAD_SEGS_VIA);
            if conflicts_with_static(&vp, li) {
                bad_vias[vi] = true;
                break 'via_layers;
            }
            if hr > 0.0 {
                let hp = prim_circle(
                    Kind::Hole,
                    nid,
                    li as u32,
                    u32::MAX,
                    true,
                    v.x,
                    v.y,
                    hr,
                    QUAD_SEGS_HOLE,
                );
                if conflicts_with_static(&hp, li) {
                    bad_vias[vi] = true;
                    break 'via_layers;
                }
            }
        }
    }

    (bad_tracks, bad_vias)
}
