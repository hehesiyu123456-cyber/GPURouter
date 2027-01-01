// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! SMD/QFN/BGA escape fanout and paired differential escape corridor planning.

use std::collections::{BTreeMap, HashMap, HashSet};

use gpurouter_drc_rs::engine::{
    edge_violation, prim_capsule, prim_circle, prim_dist, prim_from_ring, Kind, Prim, RuleSet,
    QUAD_SEGS_HOLE, QUAD_SEGS_VIA,
};

use crate::types::{EngineBoardInput, EnginePad, EngineTrack, EngineVia, XY};

pub const MIN_BGA_SIDE: usize = 4;
pub const MIN_FINE_PITCH_BGA_PADS: usize = 36;
pub const MAX_MICROVIAS_PER_COMPONENT: usize = 600;

#[derive(Debug, Clone)]
pub struct BgaArray {
    pub component_id: u32,
    pub rows: usize,
    pub cols: usize,
    pub pitch_x_mil: f64,
    pub pitch_y_mil: f64,
    pub is_fine_pitch: bool,
    pub pad_ids: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct TerminalAnchor {
    pub pad_id: String,
    pub net: String,
    pub x: f64,
    pub y: f64,
    pub layer: usize,
    pub needs_via: bool,
    pub microvia: bool,
}

#[derive(Debug, Clone)]
pub struct DiffCorridorPair {
    pub pair_key: String,
    pub net_p: String,
    pub net_n: String,
    pub anchor_p: XY,
    pub anchor_n: XY,
    pub escape_dir: XY,
    pub pitch_mil: f64,
}

#[derive(Debug, Clone, Default)]
pub struct FanoutPlan {
    pub bga_arrays: Vec<BgaArray>,
    pub anchors: HashMap<String, TerminalAnchor>,
    pub diff_corridors: Vec<DiffCorridorPair>,
    pub microvias_planned: usize,
}

fn snap_to_grid(x: f64, y: f64, ox: f64, oy: f64, pitch: f64) -> XY {
    let gx = ((x - ox) / pitch).round();
    let gy = ((y - oy) / pitch).round();
    [ox + gx * pitch, oy + gy * pitch]
}

fn cluster_axis(mut values: Vec<f64>, tol: f64) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mut clusters: Vec<(f64, usize)> = vec![(values[0], 1)];
    for v in values.into_iter().skip(1) {
        let last = clusters.last_mut().unwrap();
        let mean = last.0 / (last.1 as f64);
        if (v - mean).abs() <= tol {
            last.0 += v;
            last.1 += 1;
        } else {
            clusters.push((v, 1));
        }
    }
    clusters.into_iter().map(|(s, c)| s / (c as f64)).collect()
}

fn is_regular_pitch(centres: &[f64]) -> Option<f64> {
    if centres.len() < 2 {
        return None;
    }
    let mut diffs: Vec<f64> = centres.windows(2).map(|w| w[1] - w[0]).collect();
    diffs.sort_by(|a, b| a.total_cmp(b));
    let median = diffs[diffs.len() / 2];
    if median <= 1e-3 {
        return None;
    }
    let regular = diffs.iter().all(|&d| (d - median).abs() <= median * 0.20);
    if regular { Some(median) } else { None }
}

/// Detect regular rectangular BGA arrays (`>= 4x4` grid) by `component_id`.
pub fn detect_bga_arrays(board: &EngineBoardInput) -> Vec<BgaArray> {
    let mut by_comp: BTreeMap<u32, Vec<&EnginePad>> = BTreeMap::new();
    for pad in &board.pads {
        if pad.component_id != u32::MAX {
            by_comp.entry(pad.component_id).or_default().push(pad);
        }
    }
    let mut out = Vec::new();
    for (comp_id, pads) in by_comp {
        if pads.len() < MIN_BGA_SIDE * MIN_BGA_SIDE {
            continue;
        }
        let xs = cluster_axis(pads.iter().map(|p| p.x).collect(), 3.0);
        let ys = cluster_axis(pads.iter().map(|p| p.y).collect(), 3.0);
        if xs.len() < MIN_BGA_SIDE || ys.len() < MIN_BGA_SIDE {
            continue;
        }
        let (Some(px), Some(py)) = (is_regular_pitch(&xs), is_regular_pitch(&ys)) else {
            continue;
        };
        let fill = (pads.len() as f64) / ((xs.len() * ys.len()) as f64);
        if fill < 0.45 {
            continue;
        }
        let is_fine_pitch = pads.len() >= MIN_FINE_PITCH_BGA_PADS && px.min(py) <= 32.0;
        let mut pad_ids: Vec<String> = pads.iter().map(|p| p.id.clone()).collect();
        pad_ids.sort();
        out.push(BgaArray {
            component_id: comp_id,
            rows: ys.len(),
            cols: xs.len(),
            pitch_x_mil: px,
            pitch_y_mil: py,
            is_fine_pitch,
            pad_ids,
        });
    }
    out
}

/// Canonical differential pair base key if `net` matches `*_P`/`*_N` or `*+`/`*-`.
pub fn diff_pair_partner_key(net: &str, known_nets: &[String]) -> Option<(String, bool, String)> {
    if net.len() < 2 {
        return None;
    }
    let upper = net.to_ascii_uppercase();
    if upper.ends_with("_P") || upper.ends_with("_N") {
        let is_pos = upper.ends_with("_P");
        let base = &net[..net.len() - 2];
        let partner = format!("{base}_{}", if is_pos { "N" } else { "P" });
        if known_nets.iter().any(|n| n.eq_ignore_ascii_case(&partner)) {
            return Some((base.to_owned(), is_pos, partner));
        }
    }
    if upper.ends_with('P') || upper.ends_with('N') {
        let is_pos = upper.ends_with('P');
        let base = &net[..net.len() - 1];
        let partner = format!("{base}{}", if is_pos { "N" } else { "P" });
        if known_nets.iter().any(|n| n == &partner) {
            return Some((base.to_owned(), is_pos, partner));
        }
    }
    if let Some(pos) = net.find(['+', '-']) {
        let is_pos = net.as_bytes()[pos] == b'+';
        let mut partner = net.to_owned();
        partner.replace_range(pos..=pos, if is_pos { "-" } else { "+" });
        let base = format!("{}{}", &net[..pos], &net[pos + 1..]);
        if known_nets.iter().any(|n| n == &partner) {
            return Some((base, is_pos, partner));
        }
    }
    None
}

/// Plan SMD/QFN/BGA escape anchors and paired differential escape corridors.
pub fn plan_board_fanout(board: &EngineBoardInput, pitch_mil: f64) -> FanoutPlan {
    let pitch = pitch_mil.max(0.5);
    let [ox, oy, _, _] = board.bounds();
    let nl = board.num_layers().max(1);
    let bga_arrays = detect_bga_arrays(board);
    let mut bga_pad_meta: HashMap<&str, (usize, usize, bool)> = HashMap::new();
    for arr in &bga_arrays {
        for pid in &arr.pad_ids {
            bga_pad_meta.insert(pid.as_str(), (arr.rows, arr.cols, arr.is_fine_pitch));
        }
    }

    let mut anchors: HashMap<String, TerminalAnchor> = HashMap::new();
    let mut microvias_planned = 0usize;

    // Group pads by component to compute centroids for radial dogbone escape.
    let mut comp_centroids: HashMap<u32, (f64, f64, usize)> = HashMap::new();
    for p in &board.pads {
        let entry = comp_centroids.entry(p.component_id).or_insert((0.0, 0.0, 0));
        entry.0 += p.x;
        entry.1 += p.y;
        entry.2 += 1;
    }

    for pad in &board.pads {
        let base_layer = pad.layers.first().copied().unwrap_or(0).min(nl - 1);
        let is_bga = bga_pad_meta.contains_key(pad.id.as_str());
        if is_bga && nl > 1 && pad.layers.len() == 1 {
            let (rows, cols, is_fine) = bga_pad_meta[pad.id.as_str()];
            let (sx, sy, cnt) = comp_centroids[&pad.component_id];
            let cx = sx / (cnt as f64);
            let cy = sy / (cnt as f64);
            let dx = pad.x - cx;
            let dy = pad.y - cy;
            let norm = dx.hypot(dy).max(1e-6);
            let esc = (rows.min(cols) as f64).min(1.0) * 0.5 * pitch.max(8.0);
            let [ax, ay] = snap_to_grid(
                pad.x + (dx / norm) * esc,
                pad.y + (dy / norm) * esc,
                ox.floor(),
                oy.floor(),
                pitch,
            );
            let use_micro = is_fine && microvias_planned < MAX_MICROVIAS_PER_COMPONENT;
            if use_micro {
                microvias_planned += 1;
            }
            anchors.insert(
                pad.id.clone(),
                TerminalAnchor {
                    pad_id: pad.id.clone(),
                    net: pad.net.clone(),
                    x: ax,
                    y: ay,
                    layer: if use_micro { (base_layer + 1).min(nl - 1) } else { base_layer },
                    needs_via: true,
                    microvia: use_micro,
                },
            );
        } else {
            anchors.insert(
                pad.id.clone(),
                TerminalAnchor {
                    pad_id: pad.id.clone(),
                    net: pad.net.clone(),
                    x: pad.x,
                    y: pad.y,
                    layer: base_layer,
                    needs_via: false,
                    microvia: false,
                },
            );
        }
    }

    // Outer-anchor differential escape corridor pairing.
    let known_nets: Vec<String> = board.nets.iter().map(|n| n.name.clone()).collect();
    let pad_by_id: HashMap<&str, &EnginePad> =
        board.pads.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut seen_pairs: BTreeMap<String, (String, String)> = BTreeMap::new();
    for net in &board.nets {
        if let Some((base, is_pos, partner)) = diff_pair_partner_key(&net.name, &known_nets) {
            if is_pos {
                seen_pairs.insert(base, (net.name.clone(), partner));
            }
        }
    }

    let mut diff_corridors = Vec::new();
    for (pair_key, (net_p, net_n)) in seen_pairs {
        let p_pads: Vec<&EnginePad> = board
            .nets
            .iter()
            .find(|n| n.name == net_p)
            .map(|n| n.pad_ids.iter().filter_map(|id| pad_by_id.get(id.as_str()).copied()).collect())
            .unwrap_or_default();
        let n_pads: Vec<&EnginePad> = board
            .nets
            .iter()
            .find(|n| n.name == net_n)
            .map(|n| n.pad_ids.iter().filter_map(|id| pad_by_id.get(id.as_str()).copied()).collect())
            .unwrap_or_default();
        if p_pads.is_empty() || n_pads.is_empty() {
            continue;
        }
        // Pair the closest source pad pair across P and N as the outer escape anchor.
        let mut best: Option<(f64, &EnginePad, &EnginePad)> = None;
        for pp in &p_pads {
            for np in &n_pads {
                let d = (pp.x - np.x).hypot(pp.y - np.y);
                if best.is_none() || d < best.unwrap().0 {
                    best = Some((d, pp, np));
                }
            }
        }
        let Some((pair_dist, pp, np)) = best else {
            continue;
        };
        let dx = np.x - pp.x;
        let dy = np.y - pp.y;
        let len = dx.hypot(dy).max(1e-6);
        // Perpendicular escape direction pointing toward the board interior center.
        let [bx0, by0, bx1, by1] = board.bounds();
        let mid_x = 0.5 * (pp.x + np.x);
        let mid_y = 0.5 * (pp.y + np.y);
        let cx = 0.5 * (bx0 + bx1);
        let cy = 0.5 * (by0 + by1);
        let mut ex = -dy / len;
        let mut ey = dx / len;
        if (cx - mid_x) * ex + (cy - mid_y) * ey < 0.0 {
            ex = -ex;
            ey = -ey;
        }
        let esc_len = pitch * 2.0;
        let anchor_p = [pp.x + ex * esc_len, pp.y + ey * esc_len];
        let anchor_n = [np.x + ex * esc_len, np.y + ey * esc_len];
        diff_corridors.push(DiffCorridorPair {
            pair_key,
            net_p,
            net_n,
            anchor_p,
            anchor_n,
            escape_dir: [ex, ey],
            pitch_mil: pair_dist,
        });
    }

    FanoutPlan {
        bga_arrays,
        anchors,
        diff_corridors,
        microvias_planned,
    }
}

/// Effective routing anchor produced by geometry-verified Stage-1 fanout.
#[derive(Debug, Clone)]
pub struct Stage1Anchor {
    pub x: f64,
    pub y: f64,
    pub layers: Vec<usize>,
    pub escaped: bool,
    /// Optional fine-pitch neckdown width (mil) when escaped via a narrow QFN/FPC stub.
    pub neck_width_mil: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct FinePitchBgaCluster {
    pub component_id: u32,
    pub layer: usize,
    pub p20_pitch_mil: f64,
    pub aspect_ratio: f64,
    pub centroid: XY,
    pub max_radius_mil: f64,
    pub pad_indices: Vec<usize>,
}

/// Detect fine-pitch BGA clusters including 45-degree rotated arrays
/// (`p20_nn <= 18.0 mil`, `>= 36` SMD pads, aspect ratio `0.6..=1.6`),
/// covering M4 `U20`/`U21` and M3 `U1`/`U21`/`U33`/`U34`/`U5`.
pub fn detect_fine_pitch_bga_rotated(board: &EngineBoardInput) -> Vec<FinePitchBgaCluster> {
    let mut groups: BTreeMap<(u32, usize), Vec<usize>> = BTreeMap::new();
    for (pi, pad) in board.pads.iter().enumerate() {
        if pad.component_id != u32::MAX && pad.layers.len() == 1 {
            groups.entry((pad.component_id, pad.layers[0])).or_default().push(pi);
        }
    }
    let mut out = Vec::new();
    for ((comp_id, layer), mut indices) in groups {
        if indices.len() < MIN_FINE_PITCH_BGA_PADS {
            continue;
        }
        indices.sort_by(|&a, &b| board.pads[a].id.cmp(&board.pads[b].id));
        let mut x0 = f64::INFINITY;
        let mut y0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut y1 = f64::NEG_INFINITY;
        let mut sx = 0.0;
        let mut sy = 0.0;
        for &pi in &indices {
            let p = &board.pads[pi];
            x0 = x0.min(p.x);
            y0 = y0.min(p.y);
            x1 = x1.max(p.x);
            y1 = y1.max(p.y);
            sx += p.x;
            sy += p.y;
        }
        let w = (x1 - x0).max(1e-3);
        let h = (y1 - y0).max(1e-3);
        let aspect = w / h;
        if !(0.6..=1.6).contains(&aspect) {
            continue;
        }
        // Distinguish filled BGA arrays from hollow perimeter QFNs (e.g. XU316 128-pin QFN):
        // a real BGA has multiple interior balls inside the central 70% box.
        let ix0 = x0 + 0.15 * w;
        let ix1 = x1 - 0.15 * w;
        let iy0 = y0 + 0.15 * h;
        let iy1 = y1 - 0.15 * h;
        let interior_count = indices
            .iter()
            .filter(|&&pi| {
                let p = &board.pads[pi];
                p.x >= ix0 && p.x <= ix1 && p.y >= iy0 && p.y <= iy1
            })
            .count();
        if interior_count < 8 {
            continue;
        }
        // Compute nearest-neighbor distance for every pad (rotation-invariant).
        let mut nn_dists: Vec<f64> = Vec::with_capacity(indices.len());
        for &pi in &indices {
            let p = &board.pads[pi];
            let mut best = f64::INFINITY;
            for &qi in &indices {
                if qi == pi {
                    continue;
                }
                let q = &board.pads[qi];
                let d = (p.x - q.x).hypot(p.y - q.y);
                if d > 1e-3 && d < best {
                    best = d;
                }
            }
            if best.is_finite() {
                nn_dists.push(best);
            }
        }
        if nn_dists.is_empty() {
            continue;
        }
        nn_dists.sort_by(|a, b| a.total_cmp(b));
        let p20 = nn_dists[(nn_dists.len() * 20) / 100];
        if p20 > 18.0 {
            continue;
        }
        let cx = sx / (indices.len() as f64);
        let cy = sy / (indices.len() as f64);
        let max_r = indices
            .iter()
            .map(|&pi| (board.pads[pi].x - cx).hypot(board.pads[pi].y - cy))
            .fold(0.0_f64, f64::max);
        out.push(FinePitchBgaCluster {
            component_id: comp_id,
            layer,
            p20_pitch_mil: p20,
            aspect_ratio: aspect,
            centroid: [cx, cy],
            max_radius_mil: max_r,
            pad_indices: indices,
        });
    }
    out
}

/// Geometry-verified Stage-1 fanout primitives (enclosed via-in-pad + 45-deg fine-pitch
/// BGA microvia/blind-via fanout + axial fine-pitch perimeter escape stubs) ready to be
/// consumed directly by PathFinder.
#[derive(Debug, Clone, Default)]
pub struct Stage1Fanout {
    pub anchors: HashMap<String, Stage1Anchor>,
    pub tracks: Vec<EngineTrack>,
    pub vias: Vec<EngineVia>,
    pub via_in_pad_count: usize,
    pub bga_microvia_count: usize,
    pub escape_stub_count: usize,
}

struct FanoutSpatialGrid {
    inv_cell: f64,
    cells: HashMap<(i32, i32), Vec<usize>>,
}

impl FanoutSpatialGrid {
    fn new(cell_size: f64) -> Self {
        Self {
            inv_cell: 1.0 / cell_size.max(8.0),
            cells: HashMap::new(),
        }
    }

    fn insert(&mut self, idx: usize, bb: &[f64; 4]) {
        let x0 = (bb[0] * self.inv_cell).floor() as i32;
        let y0 = (bb[1] * self.inv_cell).floor() as i32;
        let x1 = (bb[2] * self.inv_cell).floor() as i32;
        let y1 = (bb[3] * self.inv_cell).floor() as i32;
        for gx in x0..=x1 {
            for gy in y0..=y1 {
                self.cells.entry((gx, gy)).or_default().push(idx);
            }
        }
    }

    fn query_into(&self, bb: &[f64; 4], pad: f64, out: &mut Vec<usize>) {
        out.clear();
        let x0 = ((bb[0] - pad) * self.inv_cell).floor() as i32;
        let y0 = ((bb[1] - pad) * self.inv_cell).floor() as i32;
        let x1 = ((bb[2] + pad) * self.inv_cell).floor() as i32;
        let y1 = ((bb[3] + pad) * self.inv_cell).floor() as i32;
        for gx in x0..=x1 {
            for gy in y0..=y1 {
                if let Some(bucket) = self.cells.get(&(gx, gy)) {
                    out.extend_from_slice(bucket);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

fn bbox_of_ring(ring: &[XY]) -> [f64; 4] {
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for p in ring {
        if p[0] < x0 { x0 = p[0]; }
        if p[1] < y0 { y0 = p[1]; }
        if p[0] > x1 { x1 = p[0]; }
        if p[1] > y1 { y1 = p[1]; }
    }
    if !x0.is_finite() {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [x0, y0, x1, y1]
    }
}

fn bbox_dist_min(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let dx = (a[0] - b[2]).max(b[0] - a[2]).max(0.0);
    let dy = (a[1] - b[3]).max(b[1] - a[3]).max(0.0);
    dx.hypot(dy)
}

fn ray_hits_bbox(px: f64, py: f64, dx: f64, dy: f64, max_len: f64, bb: &[f64; 4]) -> bool {
    let x0 = bb[0] - 3.0;
    let y0 = bb[1] - 3.0;
    let x1 = bb[2] + 3.0;
    let y1 = bb[3] + 3.0;
    if dx > 0.5 {
        py >= y0 && py <= y1 && x1 >= px + 2.0 && x0 <= px + max_len
    } else if dx < -0.5 {
        py >= y0 && py <= y1 && x0 <= px - 2.0 && x1 >= px - max_len
    } else if dy > 0.5 {
        px >= x0 && px <= x1 && y1 >= py + 2.0 && y0 <= py + max_len
    } else {
        px >= x0 && px <= x1 && y0 <= py - 2.0 && y1 >= py - max_len
    }
}

/// Generate ExactDRC-verified Stage-1 fanout (45-deg fine-pitch BGA blind/microvia
/// via-in-pad + enclosed inner power-bar via-in-pad + staggered axial neck-width escape
/// stubs for fine-pitch QFN/FPC/QFP/USB perimeter pads).
pub fn generate_stage1_fanout(
    board: &EngineBoardInput,
    origin: XY,
    pitch_mil: f64,
    active_pad_ids: &HashSet<String>,
) -> Stage1Fanout {
    generate_stage1_fanout_with_existing(board, origin, pitch_mil, active_pad_ids, &[], &[])
}

/// Same as `generate_stage1_fanout`, additionally respecting already-placed tracks/vias
/// (such as `plane_access` vias/stubs) during ExactDRC verification.
pub fn generate_stage1_fanout_with_existing(
    board: &EngineBoardInput,
    origin: XY,
    pitch_mil: f64,
    active_pad_ids: &HashSet<String>,
    existing_tracks: &[EngineTrack],
    existing_vias: &[EngineVia],
) -> Stage1Fanout {
    let mut out = Stage1Fanout::default();
    let nl = board.num_layers().max(1);
    let pitch = pitch_mil.max(0.5);
    let r = &board.rules;

    for p in &board.pads {
        out.anchors.insert(
            p.id.clone(),
            Stage1Anchor {
                x: p.x,
                y: p.y,
                layers: p.layers.clone(),
                escaped: false,
                neck_width_mil: None,
            },
        );
    }
    if board.pads.is_empty() || active_pad_ids.is_empty() {
        return out;
    }

    let ruleset = RuleSet {
        clearance_pad_track: r.clearance_pad_track,
        clearance_track_track: r.clearance_track_track,
        clearance_via_track: r.clearance_via_track,
        clearance_via_via: r.clearance_via_via,
        clearance_hole_track: r.clearance_hole_track,
        clearance_hole_hole: r.clearance_hole_hole,
        clearance_keepout: r.clearance_keepout,
        clearance_copper_edge: r.clearance_copper_edge,
        ..RuleSet::default()
    };
    let mut outline: Vec<XY> = board.outline.clone();
    if outline.len() > 1 && outline[0] == *outline.last().unwrap() {
        outline.pop();
    }

    let margin = 0.08;
    let req_hh = r.clearance_hole_hole + margin;
    let req_ko = r.clearance_keepout + margin;
    let req_pt = r.clearance_pad_track + margin;
    let req_ht = r.clearance_hole_track + margin;
    let req_vt = r.clearance_via_track.max(r.clearance_via_via) + margin;
    let req_tt = r.clearance_track_track.max(r.clearance_via_track) + margin;
    let max_req = req_hh.max(req_ko).max(req_pt).max(req_ht).max(req_vt).max(req_tt);
    let cell_sz = (max_req * 3.0).max(40.0);

    // Precompute pad polygons, bboxes, and spatial-hashed gpurouter-drc Prim instances.
    let n_pads = board.pads.len();
    let pad_rings: Vec<Vec<XY>> = board.pads.iter().map(|p| p.copper_ring()).collect();
    let pad_bboxes: Vec<[f64; 4]> = pad_rings.iter().map(|rg| bbox_of_ring(rg)).collect();

    let mut layer_pad_prims: Vec<Vec<(usize, Prim)>> = (0..nl).map(|_| Vec::new()).collect();
    let mut layer_pad_grids: Vec<FanoutSpatialGrid> =
        (0..nl).map(|_| FanoutSpatialGrid::new(cell_sz)).collect();
    // Holes store (net, lo_layer, hi_layer, prim) so blind microvias only collide on overlapping spans.
    let mut holes: Vec<(String, usize, usize, Prim)> = Vec::new();
    let mut hole_grid = FanoutSpatialGrid::new(cell_sz);
    for (pi, p) in board.pads.iter().enumerate() {
        let prim = prim_from_ring(Kind::Pad, pi as u32, 0, p.component_id, false, pad_rings[pi].clone());
        let bb = prim.bbox;
        for &li in &p.layers {
            if li < nl {
                let idx = layer_pad_prims[li].len();
                layer_pad_prims[li].push((pi, prim.clone()));
                layer_pad_grids[li].insert(idx, &bb);
            }
        }
        if p.drill_diameter > 0.0 {
            let hp = prim_circle(
                Kind::Hole,
                pi as u32,
                0,
                p.component_id,
                false,
                p.x,
                p.y,
                p.drill_diameter * 0.5,
                QUAD_SEGS_HOLE,
            );
            let hbb = hp.bbox;
            let hidx = holes.len();
            holes.push((p.net.clone(), 0, nl - 1, hp));
            hole_grid.insert(hidx, &hbb);
        }
    }

    let mut layer_keepouts: Vec<Vec<(Option<String>, Prim)>> = (0..nl).map(|_| Vec::new()).collect();
    let mut layer_ko_grids: Vec<FanoutSpatialGrid> =
        (0..nl).map(|_| FanoutSpatialGrid::new(cell_sz)).collect();
    for ko in &board.keepouts {
        if ko.polygon.len() < 3 {
            continue;
        }
        let kp = prim_from_ring(Kind::Keepout, 0, 0, u32::MAX, false, ko.polygon.clone());
        let kbb = kp.bbox;
        for &li in &ko.layers {
            if li < nl {
                let idx = layer_keepouts[li].len();
                layer_keepouts[li].push((ko.net.clone(), kp.clone()));
                layer_ko_grids[li].insert(idx, &kbb);
            }
        }
    }

    let mut placed_copper: Vec<Vec<(String, Prim)>> = (0..nl).map(|_| Vec::new()).collect();
    let mut placed_grids: Vec<FanoutSpatialGrid> =
        (0..nl).map(|_| FanoutSpatialGrid::new(cell_sz)).collect();
    for t in board.locked_tracks.iter().chain(existing_tracks.iter()) {
        if t.layer < nl && t.points.len() >= 2 {
            let p = prim_capsule(0, t.layer as u32, &t.points, t.width, true);
            let bb = p.bbox;
            let idx = placed_copper[t.layer].len();
            placed_copper[t.layer].push((t.net.clone(), p));
            placed_grids[t.layer].insert(idx, &bb);
        }
    }
    for v in board.locked_vias.iter().chain(existing_vias.iter()) {
        let lo = v.start_layer.min(v.end_layer);
        let hi = v.start_layer.max(v.end_layer).min(nl - 1);
        let cg = prim_circle(Kind::Via, 0, 0, u32::MAX, true, v.x, v.y, v.diameter * 0.5, QUAD_SEGS_VIA);
        let cbb = cg.bbox;
        for li in lo..=hi {
            let idx = placed_copper[li].len();
            placed_copper[li].push((v.net.clone(), cg.clone()));
            placed_grids[li].insert(idx, &cbb);
        }
        if v.drill > 0.0 {
            let hp = prim_circle(Kind::Hole, 0, 0, u32::MAX, true, v.x, v.y, v.drill * 0.5, QUAD_SEGS_HOLE);
            let hbb = hp.bbox;
            let hidx = holes.len();
            holes.push((v.net.clone(), lo, hi, hp));
            hole_grid.insert(hidx, &hbb);
        }
    }

    let mut qbuf: Vec<usize> = Vec::with_capacity(64);

    let via_legal_span = |net: &str,
                          vx: f64,
                          vy: f64,
                          via_dia: f64,
                          via_drill: f64,
                          lo: usize,
                          hi: usize,
                          placed_copper: &[Vec<(String, Prim)>],
                          placed_grids: &[FanoutSpatialGrid],
                          holes: &[(String, usize, usize, Prim)],
                          hole_grid: &FanoutSpatialGrid,
                          qbuf: &mut Vec<usize>|
     -> bool {
        let lo = lo.min(hi);
        let hi = hi.min(nl - 1);
        if !outline.is_empty()
            && edge_violation(&ruleset, &outline, &[[vx, vy]], via_dia, net, "L0").is_some()
        {
            return false;
        }
        let cg = prim_circle(Kind::Via, 0, 0, u32::MAX, true, vx, vy, via_dia * 0.5, QUAD_SEGS_VIA);
        let dg = prim_circle(Kind::Hole, 0, 0, u32::MAX, true, vx, vy, via_drill * 0.5, QUAD_SEGS_HOLE);
        // Same-net & foreign Hole-to-Hole check across overlapping layer spans.
        hole_grid.query_into(&dg.bbox, req_hh, qbuf);
        for &hidx in qbuf.iter() {
            let (_, hlo, hhi, ref hp) = holes[hidx];
            if hhi < lo || hlo > hi {
                continue;
            }
            if bbox_dist_min(&dg.bbox, &hp.bbox) < req_hh && prim_dist(&dg, hp) < req_hh {
                return false;
            }
        }
        for li in lo..=hi {
            layer_ko_grids[li].query_into(&cg.bbox, req_ko, qbuf);
            for &idx in qbuf.iter() {
                let (ref knet, ref kp) = layer_keepouts[li][idx];
                if knet.as_deref() != Some(net)
                    && bbox_dist_min(&cg.bbox, &kp.bbox) < req_ko
                    && prim_dist(&cg, kp) < req_ko
                {
                    return false;
                }
            }
            layer_pad_grids[li].query_into(&cg.bbox, req_pt.max(req_ht), qbuf);
            for &idx in qbuf.iter() {
                let (pi, ref pp) = layer_pad_prims[li][idx];
                if board.pads[pi].net == net {
                    continue;
                }
                if bbox_dist_min(&cg.bbox, &pp.bbox) < req_pt && prim_dist(&cg, pp) < req_pt {
                    return false;
                }
                if via_drill > 0.0
                    && bbox_dist_min(&dg.bbox, &pp.bbox) < req_ht
                    && prim_dist(&dg, pp) < req_ht
                {
                    return false;
                }
            }
            placed_grids[li].query_into(&cg.bbox, req_vt.max(req_ht), qbuf);
            for &idx in qbuf.iter() {
                let (ref onet, ref op) = placed_copper[li][idx];
                if onet == net {
                    continue;
                }
                if bbox_dist_min(&cg.bbox, &op.bbox) < req_vt && prim_dist(&cg, op) < req_vt {
                    return false;
                }
                if via_drill > 0.0
                    && bbox_dist_min(&dg.bbox, &op.bbox) < req_ht
                    && prim_dist(&dg, op) < req_ht
                {
                    return false;
                }
            }
        }
        true
    };

    let stub_legal = |net: &str,
                      li: usize,
                      pts: &[XY],
                      width: f64,
                      placed_copper: &[Vec<(String, Prim)>],
                      placed_grids: &[FanoutSpatialGrid],
                      holes: &[(String, usize, usize, Prim)],
                      hole_grid: &FanoutSpatialGrid,
                      qbuf: &mut Vec<usize>|
     -> bool {
        if !outline.is_empty()
            && edge_violation(&ruleset, &outline, pts, width, net, "L0").is_some()
        {
            return false;
        }
        let sg = prim_capsule(0, li as u32, pts, width, true);
        layer_ko_grids[li].query_into(&sg.bbox, req_ko, qbuf);
        for &idx in qbuf.iter() {
            let (ref knet, ref kp) = layer_keepouts[li][idx];
            if knet.as_deref() != Some(net)
                && bbox_dist_min(&sg.bbox, &kp.bbox) < req_ko
                && prim_dist(&sg, kp) < req_ko
            {
                return false;
            }
        }
        hole_grid.query_into(&sg.bbox, req_ht, qbuf);
        for &hidx in qbuf.iter() {
            let (ref hnet, hlo, hhi, ref hp) = holes[hidx];
            if li < hlo || li > hhi {
                continue;
            }
            if hnet != net && bbox_dist_min(&sg.bbox, &hp.bbox) < req_ht && prim_dist(&sg, hp) < req_ht {
                return false;
            }
        }
        layer_pad_grids[li].query_into(&sg.bbox, req_pt, qbuf);
        for &idx in qbuf.iter() {
            let (pi, ref pp) = layer_pad_prims[li][idx];
            if board.pads[pi].net == net {
                continue;
            }
            if bbox_dist_min(&sg.bbox, &pp.bbox) < req_pt && prim_dist(&sg, pp) < req_pt {
                return false;
            }
        }
        placed_grids[li].query_into(&sg.bbox, req_tt, qbuf);
        for &idx in qbuf.iter() {
            let (ref onet, ref op) = placed_copper[li][idx];
            if onet == net {
                continue;
            }
            if bbox_dist_min(&sg.bbox, &op.bbox) < req_tt && prim_dist(&sg, op) < req_tt {
                return false;
            }
        }
        true
    };

    let diff_nets: HashSet<&str> = board
        .nets
        .iter()
        .filter(|n| n.is_diff_pair)
        .map(|n| n.name.as_str())
        .collect();

    // Rank inner signal layers (prefer non-pour layers for BGA blind microvia fanout).
    let mut layer_pour_cov = vec![0.0_f64; nl];
    for pr in &board.pour_regions {
        if pr.layer < nl {
            layer_pour_cov[pr.layer] += pr.coverage_ratio;
        }
    }
    let mut inner_sig_layers: Vec<usize> = (1..nl.saturating_sub(1))
        .filter(|&l| layer_pour_cov[l] <= 0.45)
        .collect();
    if inner_sig_layers.is_empty() && nl > 2 {
        inner_sig_layers = (1..(nl - 1)).collect();
    }
    if nl > 1 && !inner_sig_layers.contains(&(nl - 1)) {
        inner_sig_layers.push(nl - 1);
    }

    // 0. 45-degree rotated fine-pitch BGA blind/microvia via-in-pad fanout (6L+ HDI).
    // Covers M4 U20 (565 balls, 15.7 mil) / U21 (69 pads, 13.7 mil) and M3 U1/U21/U33/U34/U5.
    if nl >= 6 {
        let bga_clusters = detect_fine_pitch_bga_rotated(board);
        let micro_cands: [(f64, f64); 5] = if r.default_via_diameter <= 11.0 {
            [
                (10.0, 4.0),
                (11.6, 4.0),
                (12.0, 4.0),
                (12.12, 5.12),
                (r.default_via_diameter, r.default_via_drill),
            ]
        } else {
            [
                (11.6, 4.0),
                (10.0, 4.0),
                (12.0, 4.0),
                (12.12, 5.12),
                (r.default_via_diameter, r.default_via_drill),
            ]
        };

        // Precompute which nets have pads on opposite outer surfaces (layer mismatch -> needs via).
        let mut net_layer_mask: HashMap<&str, u64> = HashMap::new();
        for p in &board.pads {
            if !p.net.is_empty() {
                let entry = net_layer_mask.entry(p.net.as_str()).or_insert(0);
                for &l in &p.layers {
                    if l < 64 {
                        *entry |= 1u64 << l;
                    }
                }
            }
        }

        for cluster in &bga_clusters {
            let [cx, cy] = cluster.centroid;
            let max_r = cluster.max_radius_mil.max(1.0);
            let mut ordered: Vec<(u8, i64, usize)> = Vec::new();
            for &pi in &cluster.pad_indices {
                let p = &board.pads[pi];
                if p.net.is_empty() || !active_pad_ids.contains(&p.id) {
                    continue;
                }
                let dist_c = (p.x - cx).hypot(p.y - cy);
                let depth_frac = (1.0 - dist_c / max_r).clamp(0.0, 1.0);
                let lmask = net_layer_mask.get(p.net.as_str()).copied().unwrap_or(0);
                let other_layers = lmask & !(1u64 << cluster.layer);
                let is_outer = depth_frac < 0.14 && other_layers == 0;
                if is_outer {
                    // Let outer perimeter balls escape radially on the surface with 3.5-4.0 mil neckdown.
                    continue;
                }
                let diff_pri = if diff_nets.contains(p.net.as_str()) { 0u8 } else { 1u8 };
                // Inner-most rings first, deterministic by pad index.
                ordered.push((diff_pri, -((depth_frac * 1000.0).round() as i64), pi));
            }
            ordered.sort_unstable();

            let mut placed_in_cluster = 0usize;
            for (_, depth_neg, pi) in ordered {
                if placed_in_cluster >= MAX_MICROVIAS_PER_COMPONENT {
                    break;
                }
                let p = &board.pads[pi];
                let pl = cluster.layer;
                let depth_frac = ((-depth_neg) as f64) / 1000.0;
                let ring_idx = ((depth_frac * (inner_sig_layers.len().max(1) as f64)).floor() as usize)
                    % inner_sig_layers.len().max(1);

                // Candidate target signal layers ordered by ring depth.
                let mut target_layers: Vec<usize> = Vec::with_capacity(inner_sig_layers.len());
                for k in 0..inner_sig_layers.len() {
                    let tl = inner_sig_layers[(ring_idx + k) % inner_sig_layers.len()];
                    if tl != pl {
                        target_layers.push(tl);
                    }
                }
                if target_layers.is_empty() {
                    continue;
                }

                let mut placed = false;
                'cand_via: for &(dia, drill) in &micro_cands {
                    for &tl in &target_layers {
                        let lo = pl.min(tl);
                        let hi = pl.max(tl);
                        if via_legal_span(
                            &p.net,
                            p.x,
                            p.y,
                            dia,
                            drill,
                            lo,
                            hi,
                            &placed_copper,
                            &placed_grids,
                            &holes,
                            &hole_grid,
                            &mut qbuf,
                        ) {
                            out.vias.push(EngineVia {
                                net: p.net.clone(),
                                x: p.x,
                                y: p.y,
                                start_layer: lo,
                                end_layer: hi,
                                diameter: dia,
                                drill,
                                locked: false,
                            });
                            let cg = prim_circle(
                                Kind::Via,
                                0,
                                0,
                                u32::MAX,
                                true,
                                p.x,
                                p.y,
                                dia * 0.5,
                                QUAD_SEGS_VIA,
                            );
                            let cbb = cg.bbox;
                            for li in lo..=hi {
                                let idx = placed_copper[li].len();
                                placed_copper[li].push((p.net.clone(), cg.clone()));
                                placed_grids[li].insert(idx, &cbb);
                            }
                            if drill > 0.0 {
                                let hp = prim_circle(
                                    Kind::Hole,
                                    0,
                                    0,
                                    u32::MAX,
                                    true,
                                    p.x,
                                    p.y,
                                    drill * 0.5,
                                    QUAD_SEGS_HOLE,
                                );
                                let hbb = hp.bbox;
                                let hidx = holes.len();
                                holes.push((p.net.clone(), lo, hi, hp));
                                hole_grid.insert(hidx, &hbb);
                            }
                            let span_layers: Vec<usize> = (lo..=hi)
                                .filter(|&l| l == tl || l == pl || layer_pour_cov[l] <= 0.45)
                                .collect();
                            out.anchors.insert(
                                p.id.clone(),
                                Stage1Anchor {
                                    x: p.x,
                                    y: p.y,
                                    layers: if span_layers.is_empty() {
                                        vec![tl]
                                    } else {
                                        span_layers
                                    },
                                    escaped: true,
                                    neck_width_mil: Some(3.8_f64.min(r.default_track_width)),
                                },
                            );
                            out.via_in_pad_count += 1;
                            out.bga_microvia_count += 1;
                            placed_in_cluster += 1;
                            placed = true;
                            break 'cand_via;
                        }
                    }
                }
                let _ = placed;
            }
        }
    }

    // Group SMD pads into local spatial clusters (<= 55 mil bbox gap on the same layer)
    // using a spatial hash grid (O(N) even on 2,400+ pad HDI boards).
    let mut parent: Vec<usize> = (0..n_pads).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    for i in 0..n_pads {
        if board.pads[i].layers.len() != 1 {
            continue;
        }
        let li = board.pads[i].layers[0];
        if li >= nl {
            continue;
        }
        layer_pad_grids[li].query_into(&pad_bboxes[i], 55.0, &mut qbuf);
        for &idx in &qbuf {
            let j = layer_pad_prims[li][idx].0;
            if j <= i || board.pads[j].layers.len() != 1 || board.pads[j].layers[0] != li {
                continue;
            }
            if bbox_dist_min(&pad_bboxes[i], &pad_bboxes[j]) <= 55.0 {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }
    let mut clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n_pads {
        if board.pads[i].layers.len() == 1 {
            let root = find(&mut parent, i);
            clusters.entry(root).or_default().push(i);
        }
    }

    let all_layers: Vec<usize> = (0..nl).collect();

    for (_, mut cpads) in clusters {
        if cpads.len() < 4 {
            continue;
        }
        // Prioritize differential pairs first inside each fine-pitch cluster on 6L+ HDI boards (e.g. USB1).
        if nl >= 6 {
            cpads.sort_by(|&a, &b| {
                let da = if diff_nets.contains(board.pads[a].net.as_str()) { 0u8 } else { 1u8 };
                let db = if diff_nets.contains(board.pads[b].net.as_str()) { 0u8 } else { 1u8 };
                da.cmp(&db).then_with(|| board.pads[a].id.cmp(&board.pads[b].id))
            });
        }

        let mut sx = 0.0;
        let mut sy = 0.0;
        for &pi in &cpads {
            sx += board.pads[pi].x;
            sy += board.pads[pi].y;
        }
        let cx = sx / (cpads.len() as f64);
        let cy = sy / (cpads.len() as f64);

        // 1. Enclosed interior SMD pads (e.g. XU316 inner ISO0V9 power bars & central GND EP) -> Via-in-Pad.
        if nl >= 2 && cpads.len() >= 5 {
            for &pi in &cpads {
                let p = &board.pads[pi];
                if p.net.is_empty()
                    || !active_pad_ids.contains(&p.id)
                    || out.anchors.get(&p.id).map(|a| a.escaped).unwrap_or(false)
                {
                    continue;
                }
                let bb = pad_bboxes[pi];
                let pw = bb[2] - bb[0];
                let ph = bb[3] - bb[1];
                if pw.min(ph) < r.default_via_diameter * 0.85 {
                    continue;
                }
                let enclosed = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
                    .iter()
                    .all(|&(dx, dy)| {
                        cpads
                            .iter()
                            .any(|&qi| qi != pi && ray_hits_bbox(p.x, p.y, dx, dy, 180.0, &pad_bboxes[qi]))
                    });
                if !enclosed {
                    continue;
                }

                let mut cands = vec![snap_to_grid(p.x, p.y, origin[0], origin[1], pitch)];
                if pw > ph * 1.8 {
                    for off in [-30.0, 30.0, -50.0, 50.0] {
                        cands.push(snap_to_grid(p.x + off, p.y, origin[0], origin[1], pitch));
                    }
                } else if ph > pw * 1.8 {
                    for off in [-30.0, 30.0, -50.0, 50.0] {
                        cands.push(snap_to_grid(p.x, p.y + off, origin[0], origin[1], pitch));
                    }
                }

                for [vx, vy] in cands {
                    if vx < bb[0] - 2.0 || vx > bb[2] + 2.0 || vy < bb[1] - 2.0 || vy > bb[3] + 2.0 {
                        continue;
                    }
                    if via_legal_span(
                        &p.net,
                        vx,
                        vy,
                        r.default_via_diameter,
                        r.default_via_drill,
                        0,
                        nl - 1,
                        &placed_copper,
                        &placed_grids,
                        &holes,
                        &hole_grid,
                        &mut qbuf,
                    ) {
                        out.vias.push(EngineVia {
                            net: p.net.clone(),
                            x: vx,
                            y: vy,
                            start_layer: 0,
                            end_layer: nl - 1,
                            diameter: r.default_via_diameter,
                            drill: r.default_via_drill,
                            locked: false,
                        });
                        let cg = prim_circle(
                            Kind::Via,
                            0,
                            0,
                            u32::MAX,
                            true,
                            vx,
                            vy,
                            r.default_via_diameter * 0.5,
                            QUAD_SEGS_VIA,
                        );
                        let cbb = cg.bbox;
                        for li in 0..nl {
                            let idx = placed_copper[li].len();
                            placed_copper[li].push((p.net.clone(), cg.clone()));
                            placed_grids[li].insert(idx, &cbb);
                        }
                        if r.default_via_drill > 0.0 {
                            let hp = prim_circle(
                                Kind::Hole,
                                0,
                                0,
                                u32::MAX,
                                true,
                                vx,
                                vy,
                                r.default_via_drill * 0.5,
                                QUAD_SEGS_HOLE,
                            );
                            let hbb = hp.bbox;
                            let hidx = holes.len();
                            holes.push((p.net.clone(), 0, nl - 1, hp));
                            hole_grid.insert(hidx, &hbb);
                        }
                        if (vx - p.x).hypot(vy - p.y) > 1e-4 {
                            let pl = p.layers[0];
                            let bw = r.default_track_width.min(pw.min(ph) * 0.7).max(4.0);
                            let bpts = vec![[p.x, p.y], [vx, vy]];
                            let cap = prim_capsule(0, pl as u32, &bpts, bw, true);
                            let cap_bb = cap.bbox;
                            let idx = placed_copper[pl].len();
                            placed_copper[pl].push((p.net.clone(), cap));
                            placed_grids[pl].insert(idx, &cap_bb);
                            out.tracks.push(EngineTrack {
                                net: p.net.clone(),
                                layer: pl,
                                points: bpts,
                                width: bw,
                                locked: false,
                            });
                        }
                        out.anchors.insert(
                            p.id.clone(),
                            Stage1Anchor {
                                x: vx,
                                y: vy,
                                layers: all_layers.clone(),
                                escaped: true,
                                neck_width_mil: None,
                            },
                        );
                        out.via_in_pad_count += 1;
                        break;
                    }
                }
            }
        }

        // 2. Fine-pitch perimeter SMD pads -> staggered axial neck-width outward escape stubs.
        // Supports U20 outer ring (3.5-4.0 mil), U21 axial stub (3.6-4.0 mil), and USB1 stepped
        // fanout (3.5-4.0 mil, diff pairs prioritized).
        let tight_thresh = (r.clearance_pad_track + 0.5 * r.default_track_width + pitch).max(14.0).min(22.0);
        for &pi in &cpads {
            let p = &board.pads[pi];
            if p.net.is_empty()
                || !active_pad_ids.contains(&p.id)
                || out.anchors.get(&p.id).map(|a| a.escaped).unwrap_or(false)
            {
                continue;
            }
            let pl = p.layers[0];
            if pl >= nl {
                continue;
            }
            let mut min_gap = f64::INFINITY;
            layer_pad_grids[pl].query_into(&pad_bboxes[pi], tight_thresh, &mut qbuf);
            for &idx in &qbuf {
                let qi = layer_pad_prims[pl][idx].0;
                if qi == pi || board.pads[qi].net == p.net {
                    continue;
                }
                let d = bbox_dist_min(&pad_bboxes[pi], &pad_bboxes[qi]);
                if d < min_gap {
                    min_gap = d;
                }
            }
            if !min_gap.is_finite() || min_gap >= tight_thresh {
                continue;
            }

            let bb = pad_bboxes[pi];
            let pw = bb[2] - bb[0];
            let ph = bb[3] - bb[1];
            let elongated = pw.max(ph) >= pw.min(ph).max(0.1) * 1.35;
            let dx_c = p.x - cx;
            let dy_c = p.y - cy;

            // Choose neck width narrow enough to clear adjacent fine-pitch pads cleanly.
            let ultra_fine = nl >= 6 && r.clearance_pad_track <= 4.5 && min_gap < 6.5;
            let stub_w = if ultra_fine {
                3.6_f64.min(r.default_track_width)
            } else if r.clearance_pad_track <= 4.5 {
                4.0_f64.min(r.default_track_width)
            } else {
                5.0_f64.min(r.default_track_width).max(4.0)
            };

            let (cand_dirs, half_len): ([(f64, f64); 3], f64) = if pw >= ph * 1.15 {
                let sx = if dx_c >= 0.0 { 1.0 } else { -1.0 };
                let sy = if dy_c >= 0.0 { 1.0 } else { -1.0 };
                ([(sx, 0.0), (-sx, 0.0), (0.0, sy)], pw * 0.5)
            } else if ph >= pw * 1.15 {
                let sx = if dx_c >= 0.0 { 1.0 } else { -1.0 };
                let sy = if dy_c >= 0.0 { 1.0 } else { -1.0 };
                ([(0.0, sy), (0.0, -sy), (sx, 0.0)], ph * 0.5)
            } else if dx_c.abs() >= dy_c.abs() {
                let sx = if dx_c >= 0.0 { 1.0 } else { -1.0 };
                let sy = if dy_c >= 0.0 { 1.0 } else { -1.0 };
                ([(sx, 0.0), (0.0, sy), (-sx, 0.0)], pw.max(ph) * 0.5)
            } else {
                let sx = if dx_c >= 0.0 { 1.0 } else { -1.0 };
                let sy = if dy_c >= 0.0 { 1.0 } else { -1.0 };
                ([(0.0, sy), (sx, 0.0), (0.0, -sy)], pw.max(ph) * 0.5)
            };

            // For non-elongated array pads (e.g. BGA balls), only place escape stubs on
            // outer-perimeter pads whose primary outward ray is clear of sibling pads, so
            // rigid stubs never block inner BGA escape channels.
            if !elongated && min_gap >= 11.0 {
                let (ux0, uy0) = cand_dirs[0];
                let blocked_outward = cpads
                    .iter()
                    .any(|&qi| qi != pi && ray_hits_bbox(p.x, p.y, ux0, uy0, 60.0, &pad_bboxes[qi]));
                if blocked_outward {
                    continue;
                }
            }

            let extras: [f64; 4] = if ultra_fine {
                [12.0, 18.0, 24.0, 8.0]
            } else {
                [16.0, 22.0, 12.0, 28.0]
            };

            'escape_try: for &(ux, uy) in &cand_dirs {
                for &extra_out in &extras {
                    let reach = half_len + extra_out;
                    let raw_tx = p.x + ux * reach;
                    let raw_ty = p.y + uy * reach;
                    let [tx, ty] = snap_to_grid(raw_tx, raw_ty, origin[0], origin[1], pitch);
                    let pts: Vec<XY> = if ux.abs() > 0.5 {
                        if (ty - p.y).abs() <= 0.05 {
                            vec![[p.x, p.y], [tx, p.y]]
                        } else {
                            vec![[p.x, p.y], [tx, p.y], [tx, ty]]
                        }
                    } else if (tx - p.x).abs() <= 0.05 {
                        vec![[p.x, p.y], [p.x, ty]]
                    } else {
                        vec![[p.x, p.y], [p.x, ty], [tx, ty]]
                    };
                    if stub_legal(
                        &p.net,
                        pl,
                        &pts,
                        stub_w,
                        &placed_copper,
                        &placed_grids,
                        &holes,
                        &hole_grid,
                        &mut qbuf,
                    ) {
                        let cap = prim_capsule(0, pl as u32, &pts, stub_w, true);
                        let cap_bb = cap.bbox;
                        let idx = placed_copper[pl].len();
                        placed_copper[pl].push((p.net.clone(), cap));
                        placed_grids[pl].insert(idx, &cap_bb);
                        out.tracks.push(EngineTrack {
                            net: p.net.clone(),
                            layer: pl,
                            points: pts,
                            width: stub_w,
                            locked: false,
                        });
                        out.anchors.insert(
                            p.id.clone(),
                            Stage1Anchor {
                                x: tx,
                                y: ty,
                                layers: vec![pl],
                                escaped: true,
                                neck_width_mil: Some(
                                    (stub_w + if ultra_fine { 0.4 } else { 0.5 })
                                        .min(r.default_track_width),
                                ),
                            },
                        );
                        out.escape_stub_count += 1;
                        break 'escape_try;
                    }
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drc_referee::run_exact_drc;
    use crate::types::{EngineDesignRules, EngineLayerSpec, EngineNet, EnginePadShape, PreferredDir};

    #[test]
    fn detect_45deg_rotated_fine_pitch_bga_and_place_verified_microvias() {
        let mut pads = Vec::new();
        let mut nets = Vec::new();
        let mut active = HashSet::new();
        let pitch = 15.7;
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        for r in 0..7 {
            for c in 0..7 {
                let u = ((c as f64) - 3.0) * pitch;
                let v = ((r as f64) - 3.0) * pitch;
                let x = 300.0 + (u - v) * inv_s2;
                let y = 300.0 + (u + v) * inv_s2;
                let id = format!("B_{r}_{c}");
                let net = format!("SIG_{r}_{c}");
                pads.push(EnginePad {
                    id: id.clone(),
                    net: net.clone(),
                    component_id: 20,
                    x,
                    y,
                    layers: vec![0],
                    drill_diameter: 0.0,
                    shape: EnginePadShape::Circle { diameter: 10.6 },
                });
                active.insert(id.clone());
                nets.push(EngineNet {
                    name: net,
                    width_mil: 4.0,
                    clearance_mil: 4.05,
                    pad_ids: vec![id],
                    priority: 10,
                    is_diff_pair: false,
                    is_power: false,
                });
            }
        }
        let board = EngineBoardInput {
            name: "ROTATED_BGA_TEST".to_owned(),
            outline: vec![[0.0, 0.0], [600.0, 0.0], [600.0, 600.0], [0.0, 600.0]],
            layers: (0..8)
                .map(|i| EngineLayerSpec {
                    index: i,
                    name: format!("L{i}"),
                    preferred_dir: if i % 2 == 0 {
                        PreferredDir::Horizontal
                    } else {
                        PreferredDir::Vertical
                    },
                })
                .collect(),
            rules: EngineDesignRules {
                clearance_pad_track: 4.05,
                clearance_track_track: 3.55,
                clearance_via_track: 4.05,
                clearance_via_via: 4.05,
                clearance_hole_track: 4.05,
                clearance_hole_hole: 5.10,
                clearance_keepout: 5.10,
                clearance_copper_edge: 10.2,
                default_track_width: 4.0,
                default_via_diameter: 10.0,
                default_via_drill: 6.0,
                pitch_mil: 2.0,
            },
            pads,
            keepouts: Vec::new(),
            pour_regions: Vec::new(),
            pour_nets: Vec::new(),
            locked_tracks: Vec::new(),
            locked_vias: Vec::new(),
            nets,
        };
        let clusters = detect_fine_pitch_bga_rotated(&board);
        assert_eq!(clusters.len(), 1);
        assert!(clusters[0].p20_pitch_mil <= 16.0);
        let fanout = generate_stage1_fanout(&board, [0.0, 0.0], 2.0, &active);
        assert!(fanout.bga_microvia_count >= 25, "expected inner-ring microvias, got {}", fanout.bga_microvia_count);
        let drc = run_exact_drc(&board, &fanout.tracks, &fanout.vias);
        assert_eq!(drc.clearance_violations, 0);
        assert_eq!(drc.edge_violations, 0);
    }
}
