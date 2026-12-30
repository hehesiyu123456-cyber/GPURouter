// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// GPURouter v2.4 Rust Phase 1 — exact 2D clearance geometry kernel.
// License: MITNC-1.0. Pure CPU, zero external crates.
//
// C ABI for `ctypes`:
//   ctx = drc_new()
//   drc_reset(ctx); drc_set_rule(ctx, id, value); drc_add_layer(ctx, name)
//   drc_intern_net(ctx, name) -> id
//   drc_add_poly / drc_add_circle / drc_add_track / drc_set_outline
//   n = drc_run(ctx)
//   drc_result_get(ctx, i, &out) ; drc_stats(ctx, &st)
//   drc_free(ctx)

pub mod abi;
pub mod bvh;
pub mod engine;
pub mod geom;

use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::time::Instant;

use engine::*;
use geom::Pt;

pub const RULE_PAD_TRACK: u32 = 0;
pub const RULE_TRACK_TRACK: u32 = 1;
pub const RULE_VIA_TRACK: u32 = 2;
pub const RULE_VIA_VIA: u32 = 3;
pub const RULE_HOLE_TRACK: u32 = 4;
pub const RULE_HOLE_HOLE: u32 = 5;
pub const RULE_KEEPOUT: u32 = 6;
pub const RULE_COPPER_EDGE: u32 = 7;

pub const KIND_PAD: u32 = 0;
pub const KIND_TRACK: u32 = 1;
pub const KIND_VIA: u32 = 2;
pub const KIND_HOLE: u32 = 3;
pub const KIND_KEEPOUT: u32 = 4;

#[repr(C)]
pub struct ViolationC {
    pub sub_type: [u8; 64],
    pub net_a: [u8; 128],
    pub net_b: [u8; 128],
    pub layer: [u8; 64],
    pub category: [u8; 64],
    pub x: f64,
    pub y: f64,
    pub measured_mil: f64,
    pub required_mil: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StatsC {
    pub build_bvh_ms: f64,
    pub query_ms: f64,
    pub check_ms: f64,
    pub total_ms: f64,
    pub prims: u32,
    pub candidate_pairs: u32,
    pub raw_hits: u32,
    pub violations: u32,
}

pub struct DrcCtx {
    rules: RuleSet,
    layers: Vec<String>,
    nets: Vec<String>,
    net_index: HashMap<String, u32>,
    /// per-layer primitives
    prims: Vec<Vec<Prim>>,
    /// per-layer edge-check candidates: (net_id, pts, width, locked)
    tracks: Vec<Vec<(u32, Vec<Pt>, f64, bool)>>,
    outline: Vec<Pt>,
    results: Vec<Violation>,
    stats: StatsC,
    kind_counts: [u32; 25],
}

impl DrcCtx {
    fn new() -> DrcCtx {
        DrcCtx {
            rules: RuleSet::default(),
            layers: Vec::new(),
            nets: Vec::new(),
            net_index: HashMap::new(),
            prims: Vec::new(),
            tracks: Vec::new(),
            outline: Vec::new(),
            results: Vec::new(),
            kind_counts: [0u32; 25],
            stats: StatsC {
                build_bvh_ms: 0.0,
                query_ms: 0.0,
                check_ms: 0.0,
                total_ms: 0.0,
                prims: 0,
                candidate_pairs: 0,
                raw_hits: 0,
                violations: 0,
            },
        }
    }

    fn ensure_layers(&mut self) {
        while self.prims.len() < self.layers.len() {
            self.prims.push(Vec::new());
            self.tracks.push(Vec::new());
        }
    }
}

fn write_cstr(dst: &mut [u8], s: &str) {
    let bytes = s.as_bytes();
    let n = bytes.len().min(dst.len() - 1);
    dst[..n].copy_from_slice(&bytes[..n]);
    for b in dst.iter_mut().skip(n) {
        *b = 0;
    }
}

#[no_mangle]
pub extern "C" fn drc_new() -> *mut DrcCtx {
    Box::into_raw(Box::new(DrcCtx::new()))
}

#[no_mangle]
pub extern "C" fn drc_free(ctx: *mut DrcCtx) {
    if !ctx.is_null() {
        unsafe {
            drop(Box::from_raw(ctx));
        }
    }
}

#[no_mangle]
pub extern "C" fn drc_reset(ctx: *mut DrcCtx) {
    if ctx.is_null() {
        return;
    }
    unsafe {
        let c = &mut *ctx;
        let rules = c.rules.clone();
        *c = DrcCtx::new();
        c.rules = rules;
    }
}

#[no_mangle]
pub extern "C" fn drc_set_rule(ctx: *mut DrcCtx, rule_id: u32, value: f64) {
    if ctx.is_null() {
        return;
    }
    unsafe {
        let c = &mut *ctx;
        match rule_id {
            RULE_PAD_TRACK => c.rules.clearance_pad_track = value,
            RULE_TRACK_TRACK => c.rules.clearance_track_track = value,
            RULE_VIA_TRACK => c.rules.clearance_via_track = value,
            RULE_VIA_VIA => c.rules.clearance_via_via = value,
            RULE_HOLE_TRACK => c.rules.clearance_hole_track = value,
            RULE_HOLE_HOLE => c.rules.clearance_hole_hole = value,
            RULE_KEEPOUT => c.rules.clearance_keepout = value,
            RULE_COPPER_EDGE => c.rules.clearance_copper_edge = value,
            _ => {}
        }
    }
}

#[no_mangle]
pub extern "C" fn drc_add_layer(ctx: *mut DrcCtx, name: *const c_char) -> u32 {
    if ctx.is_null() || name.is_null() {
        return u32::MAX;
    }
    unsafe {
        let c = &mut *ctx;
        let s = CStr::from_ptr(name).to_string_lossy().into_owned();
        c.layers.push(s);
        c.ensure_layers();
        (c.layers.len() - 1) as u32
    }
}

#[no_mangle]
pub extern "C" fn drc_intern_net(ctx: *mut DrcCtx, name: *const c_char) -> u32 {
    if ctx.is_null() || name.is_null() {
        return u32::MAX;
    }
    unsafe {
        let c = &mut *ctx;
        let s = CStr::from_ptr(name).to_string_lossy().into_owned();
        if let Some(&id) = c.net_index.get(&s) {
            return id;
        }
        let id = c.nets.len() as u32;
        c.nets.push(s.clone());
        c.net_index.insert(s, id);
        id
    }
}

fn read_pts(xs: *const f64, ys: *const f64, n: u32) -> Vec<Pt> {
    let mut pts = Vec::with_capacity(n as usize);
    if xs.is_null() || ys.is_null() {
        return pts;
    }
    unsafe {
        for i in 0..n as usize {
            pts.push([*xs.add(i), *ys.add(i)]);
        }
    }
    pts
}

#[no_mangle]
pub extern "C" fn drc_add_poly(
    ctx: *mut DrcCtx,
    kind: u32,
    layer: u32,
    net_id: u32,
    component_id: u32,
    is_routed: u32,
    xs: *const f64,
    ys: *const f64,
    n: u32,
) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    unsafe {
        let c = &mut *ctx;
        c.ensure_layers();
        if (layer as usize) >= c.prims.len() || n < 3 {
            return -2;
        }
        let pts = read_pts(xs, ys, n);
        let k = match kind {
            KIND_PAD => Kind::Pad,
            KIND_KEEPOUT => Kind::Keepout,
            _ => return -3,
        };
        let p = prim_from_ring(k, net_id, layer, component_id, is_routed != 0, pts);
        c.prims[layer as usize].push(p);
        0
    }
}

#[no_mangle]
pub extern "C" fn drc_add_circle(
    ctx: *mut DrcCtx,
    kind: u32,
    layer: u32,
    net_id: u32,
    component_id: u32,
    is_routed: u32,
    cx: f64,
    cy: f64,
    r: f64,
    qs: u32,
) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    unsafe {
        let c = &mut *ctx;
        c.ensure_layers();
        if (layer as usize) >= c.prims.len() {
            return -2;
        }
        let k = match kind {
            KIND_VIA => Kind::Via,
            KIND_HOLE => Kind::Hole,
            _ => return -3,
        };
        // `is_routed` mirrors exact_drc.py's `_Prim.is_routed`:
        // 0 for static pad drill holes, (!locked) for vias / via drill holes.
        let p = prim_circle(k, net_id, layer, component_id, is_routed != 0, cx, cy, r, qs);
        c.prims[layer as usize].push(p);
        0
    }
}

#[no_mangle]
pub extern "C" fn drc_add_track(
    ctx: *mut DrcCtx,
    layer: u32,
    net_id: u32,
    locked: u32,
    xs: *const f64,
    ys: *const f64,
    n: u32,
    width: f64,
) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    unsafe {
        let c = &mut *ctx;
        c.ensure_layers();
        if (layer as usize) >= c.prims.len() || n == 0 {
            return -2;
        }
        let pts = read_pts(xs, ys, n);
        let p = prim_capsule(net_id, layer, &pts, width, locked == 0); // is_routed = !locked

        c.prims[layer as usize].push(p);
        c.tracks[layer as usize].push((net_id, pts, width, locked != 0));
        0
    }
}

#[no_mangle]
pub extern "C" fn drc_set_outline(
    ctx: *mut DrcCtx,
    xs: *const f64,
    ys: *const f64,
    n: u32,
) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    unsafe {
        let c = &mut *ctx;
        let mut pts = read_pts(xs, ys, n);
        if pts.len() > 1 && pts[0] == pts[pts.len() - 1] {
            pts.pop();
        }
        c.outline = pts;
        0
    }
}

/// Eroded board polygon is non-empty (mirrors `inner_safe.is_empty`).
fn outline_inner_nonempty(outline: &[Pt], d: f64) -> bool {
    if outline.len() < 3 {
        return false;
    }
    // Offset every edge inward by d (CCW outline -> left normal is inward).
    let n = outline.len();
    let mut lines: Vec<(Pt, Pt)> = Vec::with_capacity(n);
    let mut area = 0.0;
    for i in 0..n {
        let a = outline[i];
        let b = outline[(i + 1) % n];
        area += a[0] * b[1] - b[0] * a[1];
    }
    let ccw = area > 0.0;
    for i in 0..n {
        let a = outline[i];
        let b = outline[(i + 1) % n];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let l = (dx * dx + dy * dy).sqrt();
        if l < 1e-12 {
            continue;
        }
        let nx = if ccw { -dy / l } else { dy / l };
        let ny = if ccw { dx / l } else { -dx / l };
        lines.push((
            [a[0] + nx * d, a[1] + ny * d],
            [b[0] + nx * d, b[1] + ny * d],
        ));
    }
    if lines.len() < 3 {
        return false;
    }
    // Simple conservative test: a rectangle-like polygon's eroded ring is
    // non-empty iff the offset lines still form a positive-area ring.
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
    let (a, _) = geom::ring_area_centroid(&ring);
    a.abs() > 1e-9
}

#[no_mangle]
pub extern "C" fn drc_run(ctx: *mut DrcCtx) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    unsafe {
        let c = &mut *ctx;
        let t_all = Instant::now();
        c.results.clear();
        c.stats = StatsC {
            build_bvh_ms: 0.0,
            query_ms: 0.0,
            check_ms: 0.0,
            total_ms: 0.0,
            prims: 0,
            candidate_pairs: 0,
            raw_hits: 0,
            violations: 0,
        };

        let rules = c.rules.clone();
        let mut seen: std::collections::HashSet<(String, String, String, i64, i64)> =
            std::collections::HashSet::new();
        let mut build_ns: u128 = 0;
        let mut query_ns: u128 = 0;
        let mut check_ns: u128 = 0;

        // --- clearance pass per layer ---
        for li in 0..c.layers.len() {
            let layer_name = c.layers[li].clone();
            let prims = std::mem::take(&mut c.prims[li]);
            c.stats.prims += prims.len() as u32;
            if prims.len() >= 2 {
                let hits = engine::clearance_pass(
                    &rules,
                    &prims,
                    &c.nets,
                    &layer_name,
                    &mut seen,
                    &mut c.results,
                    &mut build_ns,
                    &mut query_ns,
                    &mut check_ns,
                    &mut c.kind_counts,
                );
                c.stats.raw_hits += hits as u32;
            }
            c.prims[li] = prims;
        }

        // --- board-edge pass (unlocked tracks only) ---
        if !c.outline.is_empty() {
            let d = rules.clearance_copper_edge - rules.clearance_eps;
            let nonempty = outline_inner_nonempty(&c.outline, d);
            if nonempty {
                for li in 0..c.layers.len() {
                    let layer_name = c.layers[li].clone();
                    let tracks = std::mem::take(&mut c.tracks[li]);
                    for (net_id, pts, width, locked) in &tracks {
                        if *locked {
                            continue;
                        }
                        if let Some(v) = edge_violation(
                            &rules,
                            &c.outline,
                            pts,
                            *width,
                            &c.nets[*net_id as usize],
                            &layer_name,
                        ) {
                            c.results.push(v);
                        }
                    }
                    c.tracks[li] = tracks;
                }
            }
        }

        c.stats.build_bvh_ms = build_ns as f64 / 1e6;
        c.stats.query_ms = query_ns as f64 / 1e6;
        c.stats.check_ms = check_ns as f64 / 1e6;
        c.stats.total_ms = t_all.elapsed().as_nanos() as f64 / 1e6;
        c.stats.violations = c.results.len() as u32;
        c.results.len() as i32
    }
}

#[no_mangle]
pub extern "C" fn drc_result_count(ctx: *mut DrcCtx) -> u32 {
    if ctx.is_null() {
        return 0;
    }
    unsafe { (*ctx).results.len() as u32 }
}

#[no_mangle]
pub extern "C" fn drc_result_get(ctx: *mut DrcCtx, idx: u32, out: *mut ViolationC) -> i32 {
    if ctx.is_null() || out.is_null() {
        return -1;
    }
    unsafe {
        let c = &*ctx;
        let v = match c.results.get(idx as usize) {
            Some(v) => v,
            None => return -2,
        };
        let mut dst = ViolationC {
            sub_type: [0u8; 64],
            net_a: [0u8; 128],
            net_b: [0u8; 128],
            layer: [0u8; 64],
            category: [0u8; 64],
            x: v.x,
            y: v.y,
            measured_mil: v.measured_mil,
            required_mil: v.required_mil,
        };
        write_cstr(&mut dst.sub_type, &v.sub_type);
        write_cstr(&mut dst.net_a, &v.net_a);
        write_cstr(&mut dst.net_b, &v.net_b);
        write_cstr(&mut dst.layer, &v.layer);
        write_cstr(&mut dst.category, &v.category);
        *out = dst;
        0
    }
}

#[no_mangle]
pub extern "C" fn drc_stats(ctx: *mut DrcCtx, out: *mut StatsC) -> i32 {
    if ctx.is_null() || out.is_null() {
        return -1;
    }
    unsafe {
        *out = (*ctx).stats;
        0
    }
}

/// Debug: fill `out` with 25 counts of (i,j) kind pairs (5x5) that produced a
/// violation candidate. Only used by the parity harness.
#[no_mangle]
pub extern "C" fn drc_debug_kind_counts(ctx: *mut DrcCtx, out: *mut u32) -> i32 {
    if ctx.is_null() || out.is_null() {
        return -1;
    }
    unsafe {
        let c = &*ctx;
        for i in 0..25 {
            *out.add(i) = c.kind_counts[i];
        }
        0
    }
}

/// Version string for sanity checks from the host.
#[no_mangle]
pub extern "C" fn drc_version() -> u32 {
    0x0204_0001
}
