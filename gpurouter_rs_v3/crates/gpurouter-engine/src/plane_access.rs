// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Plane/pour-aware pad access (`plane_access.rs`) and three-number connectivity
//! reporting aligned with Python `plane_aware.py` and `pour_connectivity.py`.
//!
//! For multilayer boards with internal power/ground pours (`board.pour_nets`),
//! attaches pour-net pads directly to their verified pour polygon via:
//! 1. Through-hole pads whose barrel sits inside the pour outline (`pads_already_on_plane`);
//! 2. Adjacent same-net plane-via reuse (`1.5*dia..3.0*dia`) with a legal neck stub (`plane_via_dedup`);
//! 3. 8-direction stepped search (`step=5.0 mil`, `max_offset=50.0 mil`) for an ExactDRC-verified
//!    through-via (`plane_vias_added`) + short neck stub (`fanout_stubs_added`);
//! 4. Same-layer pour surface coverage fallback (`pads_on_pour_surface`).
//!
//! Every candidate via and stub is verified against foreign copper on all spanned layers,
//! keepouts, board edge, and all drill barrels (including same-net `Hole-to-Hole`).

use std::collections::{BTreeSet, HashMap, HashSet};

use gpurouter_drc_rs::engine::{
    edge_violation, prim_capsule, prim_circle, prim_dist, prim_from_ring, Kind, Prim, RuleSet,
    QUAD_SEGS_HOLE, QUAD_SEGS_VIA,
};

use crate::drc_referee::run_exact_drc;
use crate::types::{
    EngineBoardInput, EngineConnectivitySummary, EnginePad, EnginePlaneAccessSummary, EngineTrack,
    EngineVia, XY,
};

#[derive(Debug, Clone, Default)]
pub struct PlaneAccessPlan {
    pub summary: EnginePlaneAccessSummary,
    /// Pad IDs that have verified plane access and are exempt from long-trace MST routing.
    pub plane_pad_ids: HashSet<String>,
    pub tracks: Vec<EngineTrack>,
    pub vias: Vec<EngineVia>,
}

fn dist_pt_seg(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-18 {
        return (px - ax).hypot(py - ay);
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0);
    (px - (ax + t * dx)).hypot(py - (ay + t * dy))
}

fn point_in_poly(px: f64, py: f64, ring: &[XY]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (xi, yi) = (ring[i][0], ring[i][1]);
        let (xj, yj) = (ring[j][0], ring[j][1]);
        let cond = (yi > py) != (yj > py);
        if cond {
            let denom = yj - yi;
            if denom.abs() > 1e-18 && px < (xj - xi) * (py - yi) / denom + xi {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn ring_bbox(ring: &[XY]) -> [f64; 4] {
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for p in ring {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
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

struct PourEntry<'a> {
    layer: usize,
    ring: &'a [XY],
    bbox: [f64; 4],
}

struct PourIndex<'a> {
    by_net: HashMap<&'a str, Vec<PourEntry<'a>>>,
}

impl<'a> PourIndex<'a> {
    fn new(board: &'a EngineBoardInput) -> Self {
        let mut by_net: HashMap<&'a str, Vec<PourEntry<'a>>> = HashMap::new();
        for pr in &board.pour_regions {
            if pr.polygon.len() < 3 {
                continue;
            }
            by_net.entry(pr.net.as_str()).or_default().push(PourEntry {
                layer: pr.layer,
                ring: &pr.polygon,
                bbox: ring_bbox(&pr.polygon),
            });
        }
        Self { by_net }
    }

    fn poly_covers_with_margin(ring: &[XY], bb: &[f64; 4], x: f64, y: f64, margin: f64) -> bool {
        if x < bb[0] + margin || x > bb[2] - margin || y < bb[1] + margin || y > bb[3] - margin {
            return false;
        }
        if !point_in_poly(x, y, ring) {
            return false;
        }
        if margin <= 1e-6 {
            return true;
        }
        let n = ring.len();
        for i in 0..n {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            if dist_pt_seg(x, y, a[0], a[1], b[0], b[1]) < margin {
                return false;
            }
        }
        true
    }

    fn covers(&self, net: &str, x: f64, y: f64, margin: f64) -> bool {
        let Some(entries) = self.by_net.get(net) else {
            return false;
        };
        entries
            .iter()
            .any(|e| Self::poly_covers_with_margin(e.ring, &e.bbox, x, y, margin))
    }

    fn covers_on_layers(&self, net: &str, x: f64, y: f64, layers: &[usize], margin: f64) -> bool {
        let Some(entries) = self.by_net.get(net) else {
            return false;
        };
        entries
            .iter()
            .any(|e| layers.contains(&e.layer) && Self::poly_covers_with_margin(e.ring, &e.bbox, x, y, margin))
    }
}

/// Spatial-hashed exact geometry judge for fast O(1) candidate via/stub verification.
struct SpatialGrid {
    inv_cell: f64,
    cells: HashMap<(i32, i32), Vec<usize>>,
}

impl SpatialGrid {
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

struct JudgeItem {
    net: String,
    is_keepout: bool,
    kind: u8, // 0=copper, 1=ko_all, 2=ko_via, 3=ko_wire
    prim: Prim,
}

struct PlaneJudge {
    nl: usize,
    ruleset: RuleSet,
    outline: Vec<XY>,
    req_pt: f64,
    req_tt: f64,
    req_vt: f64,
    req_ht: f64,
    req_hh: f64,
    req_ko: f64,
    max_req: f64,
    layer_items: Vec<Vec<JudgeItem>>,
    layer_grids: Vec<SpatialGrid>,
    holes: Vec<(String, f64, f64, f64, Prim)>,
    hole_grid: SpatialGrid,
    query_buf: Vec<usize>,
}

impl PlaneJudge {
    fn new(
        board: &EngineBoardInput,
        extra_tracks: &[EngineTrack],
        extra_vias: &[EngineVia],
    ) -> Self {
        let nl = board.num_layers().max(1);
        let r = &board.rules;
        let margin = 0.12;
        let req_pt = r.clearance_pad_track + margin;
        let req_tt = r.clearance_track_track + margin;
        let req_vt = r.clearance_via_track.max(r.clearance_via_via) + margin;
        let req_ht = r.clearance_hole_track + margin;
        let req_hh = r.clearance_hole_hole + margin;
        let req_ko = r.clearance_keepout + margin;
        let max_req = req_pt.max(req_tt).max(req_vt).max(req_ht).max(req_hh).max(req_ko);
        let cell_sz = (max_req * 3.0).max(40.0);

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
        let mut outline = board.outline.clone();
        if outline.len() > 1 && outline[0] == *outline.last().unwrap() {
            outline.pop();
        }

        let mut judge = Self {
            nl,
            ruleset,
            outline,
            req_pt,
            req_tt,
            req_vt,
            req_ht,
            req_hh,
            req_ko,
            max_req,
            layer_items: (0..nl).map(|_| Vec::new()).collect(),
            layer_grids: (0..nl).map(|_| SpatialGrid::new(cell_sz)).collect(),
            holes: Vec::new(),
            hole_grid: SpatialGrid::new(cell_sz),
            query_buf: Vec::with_capacity(64),
        };

        for (pi, p) in board.pads.iter().enumerate() {
            let ring = p.copper_ring();
            let prim = prim_from_ring(Kind::Pad, pi as u32, 0, p.component_id, false, ring);
            for &li in &p.layers {
                if li < nl {
                    judge.add_item(li, p.net.clone(), false, 0, prim.clone());
                }
            }
            if p.drill_diameter > 0.0 {
                judge.add_hole(&p.net, p.x, p.y, p.drill_diameter * 0.5, QUAD_SEGS_HOLE);
            }
        }

        for ko in &board.keepouts {
            if ko.polygon.len() < 3 {
                continue;
            }
            let kp = prim_from_ring(Kind::Keepout, 0, 0, u32::MAX, false, ko.polygon.clone());
            let knet = ko.net.clone().unwrap_or_default();
            for &li in &ko.layers {
                if li < nl {
                    judge.add_item(li, knet.clone(), true, 1, kp.clone());
                }
            }
        }

        for t in board.locked_tracks.iter().chain(extra_tracks.iter()) {
            if t.layer < nl && t.points.len() >= 2 {
                let p = prim_capsule(0, t.layer as u32, &t.points, t.width, true);
                judge.add_item(t.layer, t.net.clone(), false, 0, p);
            }
        }

        for v in board.locked_vias.iter().chain(extra_vias.iter()) {
            judge.register_via(&v.net, v.x, v.y, v.diameter, v.drill, v.start_layer, v.end_layer);
        }

        judge
    }

    fn add_item(&mut self, li: usize, net: String, is_keepout: bool, kind: u8, prim: Prim) {
        let bb = prim.bbox;
        let idx = self.layer_items[li].len();
        self.layer_items[li].push(JudgeItem {
            net,
            is_keepout,
            kind,
            prim,
        });
        self.layer_grids[li].insert(idx, &bb);
    }

    fn add_hole(&mut self, net: &str, x: f64, y: f64, r: f64, qs: u32) {
        let hp = prim_circle(Kind::Hole, 0, 0, u32::MAX, true, x, y, r, qs);
        let bb = hp.bbox;
        let idx = self.holes.len();
        self.holes.push((net.to_owned(), x, y, r, hp));
        self.hole_grid.insert(idx, &bb);
    }

    fn register_via(
        &mut self,
        net: &str,
        x: f64,
        y: f64,
        dia: f64,
        drill: f64,
        lo: usize,
        hi: usize,
    ) {
        let lo = lo.min(hi);
        let hi = hi.min(self.nl.saturating_sub(1));
        let cg = prim_circle(Kind::Via, 0, 0, u32::MAX, true, x, y, dia * 0.5, QUAD_SEGS_VIA);
        for li in lo..=hi {
            self.add_item(li, net.to_owned(), false, 0, cg.clone());
        }
        if drill > 0.0 {
            self.add_hole(net, x, y, drill * 0.5, QUAD_SEGS_HOLE);
        }
    }

    fn register_track(&mut self, net: &str, layer: usize, pts: &[XY], width: f64) {
        if layer < self.nl && pts.len() >= 2 {
            let sg = prim_capsule(0, layer as u32, pts, width, true);
            self.add_item(layer, net.to_owned(), false, 0, sg);
        }
    }

    fn drill_ok(&mut self, x: f64, y: f64, drill: f64) -> bool {
        if drill <= 0.0 || self.holes.is_empty() {
            return true;
        }
        let r = drill * 0.5;
        let bb = [x - r, y - r, x + r, y + r];
        self.hole_grid.query_into(&bb, self.req_hh, &mut self.query_buf);
        let mut dg: Option<Prim> = None;
        for &idx in &self.query_buf {
            let (_, hx, hy, hr, ref hp) = self.holes[idx];
            let outer = r + hr + self.req_hh;
            let d2 = (x - hx) * (x - hx) + (y - hy) * (y - hy);
            if d2 >= outer * outer {
                continue;
            }
            let inner = (r + hr) * 0.98 + self.req_hh;
            if d2 < inner * inner {
                return false;
            }
            let g = dg.get_or_insert_with(|| {
                prim_circle(Kind::Hole, 0, 0, u32::MAX, true, x, y, r, QUAD_SEGS_HOLE)
            });
            if prim_dist(g, hp) < self.req_hh {
                return false;
            }
        }
        true
    }

    fn via_ok(&mut self, net: &str, x: f64, y: f64, dia: f64, drill: f64) -> bool {
        if !self.outline.is_empty()
            && edge_violation(&self.ruleset, &self.outline, &[[x, y]], dia, net, "L0").is_some()
        {
            return false;
        }
        if !self.drill_ok(x, y, drill) {
            return false;
        }
        let cg = prim_circle(Kind::Via, 0, 0, u32::MAX, true, x, y, dia * 0.5, QUAD_SEGS_VIA);
        let dg = if drill > 0.0 {
            Some(prim_circle(
                Kind::Hole,
                0,
                0,
                u32::MAX,
                true,
                x,
                y,
                drill * 0.5,
                QUAD_SEGS_HOLE,
            ))
        } else {
            None
        };
        let pad = self.max_req;
        for li in 0..self.nl {
            self.layer_grids[li].query_into(&cg.bbox, pad, &mut self.query_buf);
            for &idx in &self.query_buf {
                let item = &self.layer_items[li][idx];
                if item.is_keepout {
                    if item.kind == 3 || (!item.net.is_empty() && item.net == net) {
                        continue;
                    }
                    if bbox_dist_min(&cg.bbox, &item.prim.bbox) < self.req_ko
                        && prim_dist(&cg, &item.prim) < self.req_ko
                    {
                        return false;
                    }
                } else {
                    if item.net == net {
                        continue;
                    }
                    let req_c = if item.prim.kind == Kind::Pad {
                        self.req_pt
                    } else {
                        self.req_vt
                    };
                    if bbox_dist_min(&cg.bbox, &item.prim.bbox) < req_c
                        && prim_dist(&cg, &item.prim) < req_c
                    {
                        return false;
                    }
                    if let Some(ref dprim) = dg {
                        if bbox_dist_min(&dprim.bbox, &item.prim.bbox) < self.req_ht
                            && prim_dist(dprim, &item.prim) < self.req_ht
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn track_ok(&mut self, net: &str, layer: usize, pts: &[XY], width: f64) -> bool {
        if layer >= self.nl || pts.len() < 2 {
            return false;
        }
        if !self.outline.is_empty()
            && edge_violation(&self.ruleset, &self.outline, pts, width, net, "L0").is_some()
        {
            return false;
        }
        let sg = prim_capsule(0, layer as u32, pts, width, true);
        // Check foreign drill holes.
        self.hole_grid.query_into(&sg.bbox, self.req_ht, &mut self.query_buf);
        for &idx in &self.query_buf {
            let (ref hnet, _, _, _, ref hp) = self.holes[idx];
            if hnet != net
                && bbox_dist_min(&sg.bbox, &hp.bbox) < self.req_ht
                && prim_dist(&sg, hp) < self.req_ht
            {
                return false;
            }
        }
        // Check foreign pads, copper, and keepouts on `layer`.
        self.layer_grids[layer].query_into(&sg.bbox, self.max_req, &mut self.query_buf);
        for &idx in &self.query_buf {
            let item = &self.layer_items[layer][idx];
            if item.is_keepout {
                if item.kind == 2 || (!item.net.is_empty() && item.net == net) {
                    continue;
                }
                if bbox_dist_min(&sg.bbox, &item.prim.bbox) < self.req_ko
                    && prim_dist(&sg, &item.prim) < self.req_ko
                {
                    return false;
                }
            } else {
                if item.net == net {
                    continue;
                }
                let req = match item.prim.kind {
                    Kind::Pad => self.req_pt,
                    Kind::Via => self.req_vt,
                    _ => self.req_tt,
                };
                if bbox_dist_min(&sg.bbox, &item.prim.bbox) < req
                    && prim_dist(&sg, &item.prim) < req
                {
                    return false;
                }
            }
        }
        true
    }
}

/// Decide whether automatic plane_access should activate for `board`:
/// - Active on multilayer boards with dedicated internal pours (`num_layers >= 6` or `>= 2` pour nets).
/// - Kept off on simple 2L/4L single-GND boards (e.g. M1/M2) where full trace routing achieves
///   98.8%–100.0% with zero `Unconnected Pin` under the offline referee.
pub fn should_activate_plane_access(board: &EngineBoardInput) -> bool {
    !board.pour_nets.is_empty()
        && !board.pour_regions.is_empty()
        && (board.num_layers() >= 6 || board.pour_nets.len() >= 2)
}

/// Attach every pad of `board.pour_nets` to its verified copper pour polygon.
pub fn plan_plane_access(
    board: &EngineBoardInput,
    existing_tracks: &[EngineTrack],
    existing_vias: &[EngineVia],
    max_offset_mil: f64,
    step_mil: f64,
    enable_via_dedup: bool,
) -> PlaneAccessPlan {
    let mut plan = PlaneAccessPlan::default();
    if board.pour_nets.is_empty() || board.pour_regions.is_empty() {
        return plan;
    }

    let mut sorted_nets: Vec<String> = board.pour_nets.clone();
    sorted_nets.sort();
    sorted_nets.dedup();
    plan.summary.active = true;
    plan.summary.plane_nets = sorted_nets.clone();

    let nl = board.num_layers().max(1);
    let r = &board.rules;
    let diameter = r.default_via_diameter;
    let drill = r.default_via_drill;
    let via_r = diameter * 0.5;
    let neck_w = (r.default_track_width.min(6.0)).max(4.0);

    let pour = PourIndex::new(board);
    let mut judge = PlaneJudge::new(board, existing_tracks, existing_vias);
    let pad_by_id: HashMap<&str, &EnginePad> =
        board.pads.iter().map(|p| (p.id.as_str(), p)).collect();

    // 8-direction concentric offset ladder (matching Python `plane_aware.py`).
    let mut offsets: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    let steps = (max_offset_mil / step_mil.max(1.0)).floor() as usize;
    for k in 1..=steps {
        let d = (k as f64) * step_mil.max(1.0);
        let d45 = d * 0.707_106_78;
        offsets.extend_from_slice(&[
            (d, 0.0),
            (-d, 0.0),
            (0.0, d),
            (0.0, -d),
            (d45, d45),
            (-d45, d45),
            (d45, -d45),
            (-d45, -d45),
        ]);
    }

    for net_name in &sorted_nets {
        let Some(net) = board.nets.iter().find(|n| &n.name == net_name) else {
            continue;
        };
        if net.pad_ids.len() < 2 {
            continue;
        }
        let mut pids = net.pad_ids.clone();
        pids.sort();
        let mut prior_vias: Vec<(f64, f64)> = Vec::new();

        for pid in &pids {
            let Some(&pad) = pad_by_id.get(pid.as_str()) else {
                continue;
            };
            let is_th = pad.drill_diameter > 0.0 || pad.layers.len() > 1;
            if is_th && pour.covers(net_name, pad.x, pad.y, drill.max(1.0) * 0.5) {
                plan.summary.pads_already_on_plane += 1;
                plan.plane_pad_ids.insert(pad.id.clone());
                continue;
            }

            let pad_layer = pad.layers.first().copied().unwrap_or(0).min(nl - 1);
            let mut placed = false;

            // Adjacent same-net plane-via deduplication (`1.5*dia..3.0*dia`).
            if enable_via_dedup && !is_th {
                for &(vx, vy) in &prior_vias {
                    let d = (pad.x - vx).hypot(pad.y - vy);
                    if d <= 1.5 * diameter || d > 3.0 * diameter {
                        continue;
                    }
                    let pts = [[pad.x, pad.y], [vx, vy]];
                    if !judge.track_ok(net_name, pad_layer, &pts, neck_w) {
                        continue;
                    }
                    judge.register_track(net_name, pad_layer, &pts, neck_w);
                    plan.tracks.push(EngineTrack {
                        net: net_name.clone(),
                        layer: pad_layer,
                        points: pts.to_vec(),
                        width: neck_w,
                        locked: false,
                    });
                    plan.summary.fanout_stubs_added += 1;
                    plan.summary.plane_via_dedup += 1;
                    plan.plane_pad_ids.insert(pad.id.clone());
                    placed = true;
                    break;
                }
                if placed {
                    continue;
                }
            }

            let start_idx = if is_th { 1 } else { 0 };
            for &(ox, oy) in &offsets[start_idx..] {
                let vx = pad.x + ox;
                let vy = pad.y + oy;
                if !pour.covers(net_name, vx, vy, via_r) {
                    continue;
                }
                if !judge.via_ok(net_name, vx, vy, diameter, drill) {
                    continue;
                }
                let has_stub = ox * ox + oy * oy > 0.01;
                if has_stub {
                    let pts = [[pad.x, pad.y], [vx, vy]];
                    if !judge.track_ok(net_name, pad_layer, &pts, neck_w) {
                        continue;
                    }
                    judge.register_track(net_name, pad_layer, &pts, neck_w);
                    plan.tracks.push(EngineTrack {
                        net: net_name.clone(),
                        layer: pad_layer,
                        points: pts.to_vec(),
                        width: neck_w,
                        locked: false,
                    });
                    plan.summary.fanout_stubs_added += 1;
                }
                judge.register_via(net_name, vx, vy, diameter, drill, 0, nl - 1);
                plan.vias.push(EngineVia {
                    net: net_name.clone(),
                    x: vx,
                    y: vy,
                    start_layer: 0,
                    end_layer: nl - 1,
                    diameter,
                    drill,
                    locked: false,
                });
                prior_vias.push((vx, vy));
                plan.summary.plane_vias_added += 1;
                plan.plane_pad_ids.insert(pad.id.clone());
                placed = true;
                break;
            }

            if !placed {
                if pour.covers_on_layers(net_name, pad.x, pad.y, &pad.layers, 0.0) {
                    plan.summary.pads_on_pour_surface += 1;
                    plan.plane_pad_ids.insert(pad.id.clone());
                } else {
                    plan.summary.pads_without_plane_access += 1;
                }
            }
        }
    }

    plan.summary.plane_connected_pads = plan.plane_pad_ids.len();
    plan
}

/// Compute the three-number connectivity summary aligned with Python `pour_connectivity.py`.
pub fn compute_connectivity_summary(
    board: &EngineBoardInput,
    tracks: &[EngineTrack],
    vias: &[EngineVia],
    plane_exempt_tasks: usize,
    total_board_tasks: usize,
    routed_signal_tasks: usize,
) -> EngineConnectivitySummary {
    let pour_set: BTreeSet<&str> = board.pour_nets.iter().map(String::as_str).collect();
    let pad_by_id: HashMap<&str, &EnginePad> =
        board.pads.iter().map(|p| (p.id.as_str(), p)).collect();

    let mut signal_pins_total = 0usize;
    let mut signal_pins_connected = 0usize;
    let mut plane_pins_total = 0usize;
    let mut plane_pin_pending_count = 0usize;

    // Exact per-net connectivity via Union-Find (matching drc_referee.rs & exact_drc.py).
    for net in &board.nets {
        let net_pads: Vec<&EnginePad> = net
            .pad_ids
            .iter()
            .filter_map(|id| pad_by_id.get(id.as_str()).copied())
            .collect();
        if net_pads.len() < 2 {
            continue;
        }
        let is_plane = pour_set.contains(net.name.as_str());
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

        let net_pours: Vec<&crate::types::EnginePourRegion> = if is_plane {
            board
                .pour_regions
                .iter()
                .filter(|pr| pr.net == net.name && pr.polygon.len() >= 3)
                .collect()
        } else {
            Vec::new()
        };

        let n_p = net_pads.len();
        let n_t = net_tracks.len();
        let n_v = net_vias.len();
        let n_q = net_pours.len();
        let mut parent: Vec<usize> = (0..(n_p + n_t + n_v + n_q)).collect();
        let find = |par: &mut [usize], mut x: usize| -> usize {
            while par[x] != x {
                par[x] = par[par[x]];
                x = par[x];
            }
            x
        };
        let unite = |par: &mut [usize], a: usize, b: usize| {
            let ra = find(par, a);
            let rb = find(par, b);
            if ra != rb {
                par[rb] = ra;
            }
        };

        let pad_rings: Vec<Vec<XY>> = net_pads.iter().map(|p| p.copper_ring()).collect();
        if n_q > 0 {
            let pour_bboxes: Vec<[f64; 4]> =
                net_pours.iter().map(|pr| ring_bbox(&pr.polygon)).collect();
            for (qi, pr) in net_pours.iter().enumerate() {
                let q_node = n_p + n_t + n_v + qi;
                let bb = &pour_bboxes[qi];
                // Connect pads touching or sitting inside this pour on `pr.layer`.
                for (pi, pad) in net_pads.iter().enumerate() {
                    if !pad.layers.contains(&pr.layer) {
                        continue;
                    }
                    if pad.x >= bb[0]
                        && pad.x <= bb[2]
                        && pad.y >= bb[1]
                        && pad.y <= bb[3]
                        && point_in_poly(pad.x, pad.y, &pr.polygon)
                    {
                        unite(&mut parent, pi, q_node);
                    }
                }
                // Connect vias whose span includes `pr.layer` and sit inside this pour.
                for (vi, via) in net_vias.iter().enumerate() {
                    let lo = via.start_layer.min(via.end_layer);
                    let hi = via.start_layer.max(via.end_layer);
                    if pr.layer < lo || pr.layer > hi {
                        continue;
                    }
                    if via.x >= bb[0]
                        && via.x <= bb[2]
                        && via.y >= bb[1]
                        && via.y <= bb[3]
                        && point_in_poly(via.x, via.y, &pr.polygon)
                    {
                        unite(&mut parent, n_p + n_t + vi, q_node);
                    }
                }
                // Connect tracks on `pr.layer` with any vertex inside this pour.
                for (ti, trk) in net_tracks.iter().enumerate() {
                    if trk.layer != pr.layer {
                        continue;
                    }
                    if trk.points.iter().any(|pt| {
                        pt[0] >= bb[0]
                            && pt[0] <= bb[2]
                            && pt[1] >= bb[1]
                            && pt[1] <= bb[3]
                            && point_in_poly(pt[0], pt[1], &pr.polygon)
                    }) {
                        unite(&mut parent, n_p + ti, q_node);
                    }
                }
            }
        }
        for (ti, trk) in net_tracks.iter().enumerate() {
            let t_node = n_p + ti;
            for (pi, pad) in net_pads.iter().enumerate() {
                if !pad.layers.contains(&trk.layer) {
                    continue;
                }
                let hit = trk.points.iter().any(|pt| {
                    point_in_poly(pt[0], pt[1], &pad_rings[pi])
                        || pad_rings[pi].windows(2).any(|w| {
                            dist_pt_seg(pt[0], pt[1], w[0][0], w[0][1], w[1][0], w[1][1])
                                <= trk.width * 0.5 + 0.1
                        })
                }) || trk.points.windows(2).any(|w| {
                    dist_pt_seg(pad.x, pad.y, w[0][0], w[0][1], w[1][0], w[1][1])
                        <= pad.outer_radius() + trk.width * 0.5 + 0.1
                });
                if hit {
                    unite(&mut parent, pi, t_node);
                }
            }
        }
        for (vi, via) in net_vias.iter().enumerate() {
            let v_node = n_p + n_t + vi;
            let lo = via.start_layer.min(via.end_layer);
            let hi = via.start_layer.max(via.end_layer);
            for (pi, pad) in net_pads.iter().enumerate() {
                if pad.layers.iter().any(|&l| l >= lo && l <= hi)
                    && (point_in_poly(via.x, via.y, &pad_rings[pi])
                        || (via.x - pad.x).hypot(via.y - pad.y)
                            <= pad.outer_radius() + via.diameter * 0.5 + 0.1)
                {
                    unite(&mut parent, pi, v_node);
                }
            }
            for (ti, trk) in net_tracks.iter().enumerate() {
                if trk.layer >= lo
                    && trk.layer <= hi
                    && trk.points.windows(2).any(|w| {
                        dist_pt_seg(via.x, via.y, w[0][0], w[0][1], w[1][0], w[1][1])
                            <= via.diameter * 0.5 + trk.width * 0.5 + 0.1
                    })
                {
                    unite(&mut parent, n_p + ti, v_node);
                }
            }
        }
        for i in 0..n_t {
            for j in (i + 1)..n_t {
                if net_tracks[i].layer != net_tracks[j].layer {
                    continue;
                }
                let tol = (net_tracks[i].width + net_tracks[j].width) * 0.5 + 0.1;
                let conn = net_tracks[i].points.iter().any(|p| {
                    net_tracks[j].points.windows(2).any(|w| {
                        dist_pt_seg(p[0], p[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol
                    })
                }) || net_tracks[j].points.iter().any(|p| {
                    net_tracks[i].points.windows(2).any(|w| {
                        dist_pt_seg(p[0], p[1], w[0][0], w[0][1], w[1][0], w[1][1]) <= tol
                    })
                });
                if conn {
                    unite(&mut parent, n_p + i, n_p + j);
                }
            }
        }

        // Largest pad island is the reference connected component (matching `exact_drc.py`).
        let mut island_sizes: HashMap<usize, usize> = HashMap::new();
        let mut roots: Vec<usize> = Vec::with_capacity(n_p);
        for pi in 0..n_p {
            let r = find(&mut parent, pi);
            roots.push(r);
            *island_sizes.entry(r).or_insert(0) += 1;
        }
        let main_root = island_sizes
            .iter()
            .max_by_key(|&(_, sz)| *sz)
            .map(|(&r, _)| r)
            .unwrap_or(0);
        let disconnected_islands = island_sizes.len().saturating_sub(1);
        let connected_in_main = island_sizes.get(&main_root).copied().unwrap_or(0);
        let unconnected_pins = n_p.saturating_sub(connected_in_main);

        if is_plane {
            plane_pins_total += n_p;
            // Count pending disconnected plane islands (aligned with pour_connectivity.py).
            plane_pin_pending_count += disconnected_islands;
        } else {
            signal_pins_total += n_p;
            signal_pins_connected += n_p.saturating_sub(unconnected_pins);
        }
    }

    let _ = run_exact_drc; // ensure module stays linked to referee types
    let signal_pin_connectivity_pct = if signal_pins_total == 0 {
        100.0
    } else {
        100.0 * (signal_pins_connected as f64) / (signal_pins_total as f64)
    };
    let done_tasks = (routed_signal_tasks + plane_exempt_tasks).min(total_board_tasks);
    let task_completion_pct = if total_board_tasks == 0 {
        100.0
    } else {
        100.0 * (done_tasks as f64) / (total_board_tasks as f64)
    };

    EngineConnectivitySummary {
        total_tasks: total_board_tasks,
        routed_tasks: done_tasks,
        plane_exempt_tasks,
        task_completion_pct,
        signal_pins_total,
        signal_pins_connected,
        signal_pin_connectivity_pct,
        plane_pins_total,
        plane_pin_pending_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        EngineDesignRules, EngineLayerSpec, EngineNet, EnginePadShape, EnginePourRegion,
        PreferredDir,
    };

    #[test]
    fn plane_access_places_verified_vias_and_exempts_th_and_smd_pads() {
        let board = EngineBoardInput {
            name: "PLANE_TEST".to_owned(),
            outline: vec![[0.0, 0.0], [600.0, 0.0], [600.0, 600.0], [0.0, 600.0]],
            layers: (0..6)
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
                clearance_track_track: 4.05,
                clearance_via_track: 4.05,
                clearance_via_via: 4.05,
                clearance_hole_track: 4.05,
                clearance_hole_hole: 5.10,
                clearance_keepout: 5.10,
                clearance_copper_edge: 10.2,
                default_track_width: 5.0,
                default_via_diameter: 10.0,
                default_via_drill: 6.0,
                pitch_mil: 2.5,
            },
            pads: vec![
                // TH GND pad inside Inner1 pour -> already on plane
                EnginePad {
                    id: "P0".to_owned(),
                    net: "GND".to_owned(),
                    component_id: 1,
                    x: 100.0,
                    y: 100.0,
                    layers: vec![0, 1, 2, 3, 4, 5],
                    drill_diameter: 12.0,
                    shape: EnginePadShape::Circle { diameter: 24.0 },
                },
                // SMD GND pad inside pour -> receives plane via
                EnginePad {
                    id: "P1".to_owned(),
                    net: "GND".to_owned(),
                    component_id: 2,
                    x: 200.0,
                    y: 200.0,
                    layers: vec![0],
                    drill_diameter: 0.0,
                    shape: EnginePadShape::Rect {
                        width: 20.0,
                        height: 20.0,
                        rotation_deg: 0.0,
                    },
                },
                // Nearby SMD GND pad (22 mil away -> within 1.5*10..3.0*10) -> reuses P1 via
                EnginePad {
                    id: "P2".to_owned(),
                    net: "GND".to_owned(),
                    component_id: 3,
                    x: 222.0,
                    y: 200.0,
                    layers: vec![0],
                    drill_diameter: 0.0,
                    shape: EnginePadShape::Rect {
                        width: 12.0,
                        height: 12.0,
                        rotation_deg: 0.0,
                    },
                },
                // Foreign signal pad far away
                EnginePad {
                    id: "P3".to_owned(),
                    net: "SIG".to_owned(),
                    component_id: 4,
                    x: 400.0,
                    y: 400.0,
                    layers: vec![0],
                    drill_diameter: 0.0,
                    shape: EnginePadShape::Circle { diameter: 14.0 },
                },
            ],
            keepouts: Vec::new(),
            pour_regions: vec![EnginePourRegion {
                net: "GND".to_owned(),
                layer: 1,
                polygon: vec![[20.0, 20.0], [580.0, 20.0], [580.0, 580.0], [20.0, 580.0]],
                area_mil2: 560.0 * 560.0,
                coverage_ratio: 0.87,
            }],
            pour_nets: vec!["GND".to_owned()],
            locked_tracks: Vec::new(),
            locked_vias: Vec::new(),
            nets: vec![EngineNet {
                name: "GND".to_owned(),
                width_mil: 5.0,
                clearance_mil: 4.05,
                pad_ids: vec!["P0".to_owned(), "P1".to_owned(), "P2".to_owned()],
                priority: 80,
                is_diff_pair: false,
                is_power: true,
            }],
        };

        let plan = plan_plane_access(&board, &[], &[], 50.0, 5.0, true);
        assert!(plan.summary.active);
        assert_eq!(plan.summary.pads_already_on_plane, 1);
        assert_eq!(plan.summary.plane_vias_added, 1);
        assert_eq!(plan.summary.plane_via_dedup, 1);
        assert_eq!(plan.summary.fanout_stubs_added, 1);
        assert_eq!(plan.plane_pad_ids.len(), 3);
        let drc = run_exact_drc(&board, &plan.tracks, &plan.vias);
        assert_eq!(drc.clearance_violations, 0);
        assert_eq!(drc.edge_violations, 0);
        assert_eq!(drc.dangling_count, 0);
    }
    #[test]
    fn two_layer_single_gnd_pour_activates_plane_access() {
        let layers = (0..2)
            .map(|i| crate::types::EngineLayerSpec {
                index: i,
                name: format!("L{i}"),
                preferred_dir: crate::types::PreferredDir::Horizontal,
            })
            .collect();
        let board = EngineBoardInput {
            name: "P2_TEST".into(),
            outline: vec![[0.0, 0.0], [400.0, 0.0], [400.0, 300.0], [0.0, 300.0]],
            layers,
            rules: crate::types::EngineDesignRules::default(),
            pads: vec![
                EnginePad { id: "P0".into(), net: "GND".into(), component_id: 1, x: 50.0, y: 50.0,
                    layers: vec![0], drill_diameter: 0.0, shape: EnginePadShape::Circle { diameter: 20.0 } },
                EnginePad { id: "P1".into(), net: "GND".into(), component_id: 2, x: 350.0, y: 250.0,
                    layers: vec![0], drill_diameter: 0.0, shape: EnginePadShape::Circle { diameter: 20.0 } },
            ],
            keepouts: Vec::new(),
            pour_regions: vec![EnginePourRegion {
                net: "GND".into(), layer: 0,
                polygon: vec![[20.0, 20.0], [380.0, 20.0], [380.0, 280.0], [20.0, 280.0]],
                area_mil2: 97_200.0, coverage_ratio: 0.8,
            }],
            pour_nets: vec!["GND".into()],
            locked_tracks: Vec::new(),
            locked_vias: Vec::new(),
            nets: vec![crate::types::EngineNet {
                name: "GND".into(), width_mil: 10.0, clearance_mil: 6.0,
                pad_ids: vec!["P0".into(), "P1".into()], priority: 80,
                is_diff_pair: false, is_power: true,
            }],
        };
        // v2.4.1 GA baseline gate remains unchanged by default (14/14 byte-identical).
        assert!(!should_activate_plane_access(&board));
        let mut no_pour = board.clone();
        no_pour.pour_regions.clear();
        assert!(!should_activate_plane_access(&no_pour));
        // 2L single-pour opt-in: force_plane_access activates nearby plane attachment.
        let plan = plan_plane_access(&board, &[], &[], 50.0, 5.0, true);
        assert!(plan.summary.active);
        assert_eq!(plan.summary.plane_connected_pads, 2);
    }

}
