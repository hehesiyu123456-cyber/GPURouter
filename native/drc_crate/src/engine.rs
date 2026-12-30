// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// GPURouter v2.4 Rust Phase 1 — exact clearance DRC engine.
// License: MITNC-1.0. Pure CPU, zero external crates.
//
// Mirrors `gpurouter/drc/exact_drc.py` section 2 (Clearance & Board Edge):
//   * per-layer primitive set: pads (copper), pad drill holes (quad_segs=10),
//     tracks (capsule, quad_segs=8), vias (copper circle + drill hole,
//     quad_segs=12), keepouts
//   * candidate pairs from a static BVH over buffers expanded by
//     `max_req * 0.52`, exactly like the Python STRtree prefilter
//   * same-net exclusion (keepouts and routed hole pairs exempt),
//     identical-hole exemption (<0.05 mil centroid), static-static skip
//   * required clearance by primitive kind pair
//   * violation when `dist + clearance_eps < req`
//   * dedup key (sub_type, sorted nets, round(vx/4), round(vy/4)) with the
//     midpoint of both centroids
//   * board-edge clearance for unlocked tracks

use crate::bvh::Bvh;
use crate::geom::*;

/// Python `round(x)` semantics: round-half-to-even (banker's rounding).
/// Rust's `f64::round()` rounds halves away from zero, which shifts 4-mil
/// dedup buckets at exact ties such as 2658.0 / 4.0 = 664.5.
#[inline]
pub fn py_round(x: f64) -> f64 {
    let f = x.floor();
    let frac = x - f;
    if frac > 0.5 {
        f + 1.0
    } else if frac < 0.5 {
        f
    } else {
        let half = f * 0.5;
        if half.floor() == half {
            f
        } else {
            f + 1.0
        }
    }
}

/// Python `round(x, 2)` semantics.
#[inline]
pub fn py_round2(x: f64) -> f64 {
    py_round(x * 100.0) / 100.0
}

/// Python `int(round(x / 4.0))` dedup bucket coordinate.
#[inline]
pub fn py_bucket(x: f64) -> i64 {
    // Python `int(round(vx / 4.0))`: CPython uses round-half-to-even, but the
    // value `vx` itself is already rounded to 2 decimals and the division by
    // 4 is exact in binary64; on .5 ties, Python's banker's rounding agrees
    // with Rust's `f64::round_ties_even`. Keep py_round for tie handling.
    py_round(x / 4.0) as i64
}

pub const CLEARANCE_EPS: f64 = 0.08;
pub const TOUCH_TOL: f64 = 0.05;
/// Safety margin for analytic lower-bound prunes: the GEOS polygonal distance
/// can be ~1e-13 below the analytic capsule distance at exact tangencies
/// (e.g. 15.759999999999764 vs 15.76), so a bare `>=` prune would drop
/// borderline violations.
pub const PRUNE_EPS: f64 = 1e-9;
pub const QUAD_SEGS_TRACK: u32 = 8;
pub const QUAD_SEGS_VIA: u32 = 12;
pub const QUAD_SEGS_HOLE: u32 = 10;
pub const QUAD_SEGS_KEEPOUT: u32 = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Pad = 0,
    Track = 1,
    Via = 2,
    Hole = 3,
    Keepout = 4,
}

impl Kind {
    pub fn from_u32(v: u32) -> Kind {
        match v {
            0 => Kind::Pad,
            1 => Kind::Track,
            2 => Kind::Via,
            3 => Kind::Hole,
            _ => Kind::Keepout,
        }
    }
}

#[derive(Clone)]
pub struct Prim {
    pub kind: Kind,
    pub net_id: u32,
    pub layer: u32,
    pub component_id: u32,
    pub is_routed: bool,
    /// Convex pieces whose union is the primitive geometry (pads may be one
    /// concave polygon).
    pub pieces: Vec<Vec<Pt>>,
    /// For a single-piece convex pad/keepout: the polygon ring itself.
    pub ring: Vec<Pt>,
    pub centroid: Pt,
    pub bbox: [f64; 4],
    /// Analytic lower-bound shape: (polyline, radius) for tracks (capsule) and
    /// vias/holes (point circle). None for pads/keepouts.
    pub cap: Option<(Vec<Pt>, f64)>,
    /// True when `ring` holds the whole geometry as one convex polygon.
    pub is_convex_ring: bool,
}

#[derive(Clone)]
pub struct RuleSet {
    pub clearance_pad_track: f64,
    pub clearance_track_track: f64,
    pub clearance_via_track: f64,
    pub clearance_via_via: f64,
    pub clearance_hole_track: f64,
    pub clearance_hole_hole: f64,
    pub clearance_keepout: f64,
    pub clearance_copper_edge: f64,
    pub touch_tol: f64,
    pub clearance_eps: f64,
}

impl Default for RuleSet {
    fn default() -> Self {
        RuleSet {
            clearance_pad_track: 6.05,
            clearance_track_track: 6.05,
            clearance_via_track: 6.05,
            clearance_via_via: 6.05,
            clearance_hole_track: 7.0,
            clearance_hole_hole: 12.0,
            clearance_keepout: 12.0,
            clearance_copper_edge: 10.2,
            touch_tol: TOUCH_TOL,
            clearance_eps: CLEARANCE_EPS,
        }
    }
}

impl RuleSet {
    pub fn max_req(&self) -> f64 {
        self.clearance_pad_track
            .max(self.clearance_track_track)
            .max(self.clearance_via_track)
            .max(self.clearance_hole_track)
            .max(self.clearance_hole_hole)
            .max(self.clearance_keepout)
    }
}

#[derive(Clone, Debug)]
pub struct Violation {
    pub sub_type: String,
    pub net_a: String,
    pub net_b: String,
    pub layer: String,
    pub x: f64,
    pub y: f64,
    pub measured_mil: f64,
    pub required_mil: f64,
    pub category: String,
    pub detail: String,
}

pub struct LayerPrims {
    pub prims: Vec<Prim>,
}

pub fn required_clearance(rules: &RuleSet, a: Kind, b: Kind) -> f64 {
    let has_keepout = a == Kind::Keepout || b == Kind::Keepout;
    if has_keepout {
        return rules.clearance_keepout;
    }
    if a == Kind::Hole && b == Kind::Hole {
        return rules.clearance_hole_hole;
    }
    if a == Kind::Hole || b == Kind::Hole {
        return rules.clearance_hole_track;
    }
    if a == Kind::Track && b == Kind::Track {
        return rules.clearance_track_track;
    }
    let has_via = a == Kind::Via || b == Kind::Via;
    let has_track = a == Kind::Track || b == Kind::Track;
    if has_via && has_track {
        return rules.clearance_via_track;
    }
    if a == Kind::Pad || b == Kind::Pad {
        return rules.clearance_pad_track;
    }
    rules.clearance_via_via
}

pub fn pair_sub_type(a: Kind, b: Kind) -> &'static str {
    let mut ka = a as u32;
    let mut kb = b as u32;
    if ka > kb {
        std::mem::swap(&mut ka, &mut kb);
    }
    match (ka, kb) {
        (1, 1) => "Track to Track",
        (1, 2) => "Track to Via",
        (0, 1) => "Pad to Track",
        (0, 2) => "Pad to Via",
        (2, 2) => "Via to Via",
        (1, 3) => "Hole to Track",
        (2, 3) => "Hole to Via",
        (0, 3) => "Hole to Pad",
        (3, 3) => "Hole to Hole",
        _ => {
            if ka == 4 || kb == 4 {
                "Slot Region to Copper"
            } else {
                "Unknown"
            }
        }
    }
}

/// Exact distance between two primitives built from convex pieces.
pub fn prim_dist(a: &Prim, b: &Prim) -> f64 {
    if a.is_convex_ring && b.is_convex_ring {
        return convex_dist(&a.ring, &b.ring);
    }
    if !a.ring.is_empty() && !b.ring.is_empty() {
        return poly_vs_poly_dist(&a.ring, &b.ring);
    }
    if !a.ring.is_empty() {
        return prim_pieces_vs_ring(&b.pieces, &a.ring, a.is_convex_ring);
    }
    if !b.ring.is_empty() {
        return prim_pieces_vs_ring(&a.pieces, &b.ring, b.is_convex_ring);
    }
    let mut best = f64::INFINITY;
    let bbs_a: Vec<[f64; 4]> = a.pieces.iter().map(|p| bbox_of(p)).collect();
    let bbs_b: Vec<[f64; 4]> = b.pieces.iter().map(|p| bbox_of(p)).collect();
    for (ia, pa) in a.pieces.iter().enumerate() {
        for (ib, pb) in b.pieces.iter().enumerate() {
            let lb = bbox_dist(&bbs_a[ia], &bbs_b[ib]);
            if lb >= best {
                continue;
            }
            let d = convex_dist(pa, pb);
            if d < best {
                best = d;
                if best == 0.0 {
                    return 0.0;
                }
            }
        }
    }
    best
}

/// Lower bound on the distance between two axis-aligned boxes.
fn bbox_dist(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let dx = (a[0] - b[2]).max(b[0] - a[2]).max(0.0);
    let dy = (a[1] - b[3]).max(b[1] - a[3]).max(0.0);
    (dx * dx + dy * dy).sqrt()
}

/// Analytic capsule/circle distance (lower bound on the polygonal distance,
/// because the GEOS buffer polygons are inscribed in the true capsule/circle).
pub fn analytic_cap_dist(a: &(Vec<Pt>, f64), b: &(Vec<Pt>, f64)) -> f64 {
    let (pa, ra) = a;
    let (pb, rb) = b;
    let mut best = f64::INFINITY;
    if pa.len() == 1 && pb.len() == 1 {
        best = dist(pa[0], pb[0]);
    } else if pa.len() == 1 {
        let p = pa[0];
        for j in 0..pb.len().saturating_sub(1) {
            let d = seg_pt_dist(p, pb[j], pb[j + 1]);
            if d < best {
                best = d;
            }
        }
    } else if pb.len() == 1 {
        let p = pb[0];
        for i in 0..pa.len().saturating_sub(1) {
            let d = seg_pt_dist(p, pa[i], pa[i + 1]);
            if d < best {
                best = d;
            }
        }
    } else {
        for i in 0..pa.len() - 1 {
            for j in 0..pb.len() - 1 {
                let d = seg_seg_dist(pa[i], pa[i + 1], pb[j], pb[j + 1]);
                if d < best {
                    best = d;
                    if best == 0.0 {
                        return 0.0;
                    }
                }
            }
        }
    }
    (best - ra - rb).max(0.0)
}

fn prim_pieces_vs_ring(pieces: &[Vec<Pt>], ring: &[Pt], ring_convex: bool) -> f64 {
    let mut best = f64::INFINITY;
    for p in pieces {
        let d = if ring_convex {
            convex_dist(ring, p)
        } else {
            poly_vs_convex_dist(ring, p)
        };
        if d < best {
            best = d;
            if best == 0.0 {
                return 0.0;
            }
        }
    }
    best
}

/// Build a pad/keepout primitive from a single polygon ring.
pub fn prim_from_ring(kind: Kind, net_id: u32, layer: u32, component_id: u32,
                      is_routed: bool, ring: Vec<Pt>) -> Prim {
    let (_, centroid) = ring_area_centroid(&ring);
    let bbox = bbox_of(&ring);
    let convex = ring_is_convex(&ring);
    Prim {
        kind,
        net_id,
        layer,
        component_id,
        is_routed,
        pieces: Vec::new(),
        ring,
        centroid,
        bbox,
        cap: None,
        is_convex_ring: convex,
    }
}

/// Build a circular primitive (via copper / drill hole) with the GEOS vertex
/// layout for `quad_segs`.
pub fn prim_circle(kind: Kind, net_id: u32, layer: u32, component_id: u32,
                   is_routed: bool, cx: f64, cy: f64, r: f64, qs: u32) -> Prim {
    let ring = circle_ring(cx, cy, r, qs);
    let mut p = prim_from_ring(kind, net_id, layer, component_id, is_routed, ring);
    p.cap = Some((vec![[cx, cy]], r));
    p.is_convex_ring = true;
    p
}

/// Build a capsule primitive from a polyline track.
pub fn prim_capsule(net_id: u32, layer: u32, pts: &[Pt], width: f64, is_routed: bool) -> Prim {
    let r = width * 0.5;
    let pieces = capsule_pieces(pts, r, QUAD_SEGS_TRACK);
    // Two-point track: the buffer is a convex stadium (a single convex ring);
    // its vertex centroid matches GEOS's polygon centroid exactly. For longer
    // polylines, use the union-of-convex-pieces centroid.
    let mut convex_ring: Vec<Pt> = Vec::new();
    let (_, centroid, is_convex) = if pts.len() == 2 && pts[0] != pts[1] {
        convex_ring = buffer_ring(pts, r, QUAD_SEGS_TRACK);
        let (_, c) = ring_area_centroid(&convex_ring);
        (0.0, c, true)
    } else {
        let (_, c) = union_area_centroid(&pieces);
        (0.0, c, false)
    };
    let mut bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for p in &pieces {
        let bb = bbox_of(p);
        if bb[0] < bbox[0] { bbox[0] = bb[0]; }
        if bb[1] < bbox[1] { bbox[1] = bb[1]; }
        if bb[2] > bbox[2] { bbox[2] = bb[2]; }
        if bb[3] > bbox[3] { bbox[3] = bb[3]; }
    }
    Prim {
        kind: Kind::Track,
        net_id,
        layer,
        component_id: 0,
        is_routed,
        pieces,
        ring: convex_ring,
        centroid,
        bbox,
        cap: Some((pts.to_vec(), r)),
        is_convex_ring: is_convex,
    }
}

/// A candidate violation pair discovered by the BVH pass.
pub struct PairHit {
    pub i: u32,
    pub j: u32,
    pub sub_type: &'static str,
    pub dist: f64,
    pub req: f64,
    pub vx: f64,
    pub vy: f64,
}

/// Layer clearance pass.  `prims` are already filtered to this layer.
/// Returns raw violating pairs in deterministic (i, j) order, with the same
/// dedup key applied as the Python referee.
#[allow(clippy::too_many_arguments)]
pub fn clearance_pass(
    rules: &RuleSet,
    prims: &[Prim],
    net_names: &[String],
    layer_name: &str,
    seen: &mut std::collections::HashSet<(String, String, String, i64, i64)>,
    out: &mut Vec<Violation>,
    build_bvh_ns: &mut u128,
    query_ns: &mut u128,
    check_ns: &mut u128,
    kind_counts: &mut [u32; 25],
) -> usize {
    if prims.len() < 2 {
        return 0;
    }
    let expand = rules.max_req() * 0.52;

    // --- BVH build over expanded bboxes ---
    let t0 = std::time::Instant::now();
    let expanded: Vec<[f64; 4]> = prims.iter().map(|p| bbox_expand(p.bbox, expand)).collect();
    let bvh = Bvh::build(&expanded);
    *build_bvh_ns += t0.elapsed().as_nanos();

    // --- query: each primitive's expanded bbox against the tree ---
    let t1 = std::time::Instant::now();
    let mut hits: Vec<(u32, u32)> = Vec::new();
    let mut cand: Vec<u32> = Vec::with_capacity(64);
    for i in 0..prims.len() as u32 {
        bvh.query_into(&expanded[i as usize], &mut cand);
        let bi = expanded[i as usize];
        for &j in &cand {
            if j > i && bbox_overlap(&bi, &expanded[j as usize]) {
                hits.push((i, j));
            }
        }
    }
    *query_ns += t1.elapsed().as_nanos();

    hits.sort_unstable();
    let n_hits = hits.len();

    let t2 = std::time::Instant::now();
    for &(i, j) in &hits {
        let pa = &prims[i as usize];
        let pb = &prims[j as usize];

        let same_hole_pair =
            pa.kind == Kind::Hole && pb.kind == Kind::Hole && (pa.is_routed || pb.is_routed);
        let has_keepout = pa.kind == Kind::Keepout || pb.kind == Kind::Keepout;
        if pa.net_id == pb.net_id && !has_keepout && !same_hole_pair {
            continue;
        }
        if same_hole_pair && dist(pa.centroid, pb.centroid) < rules.touch_tol {
            continue;
        }
        if !pa.is_routed && !pb.is_routed {
            continue;
        }

        let req = required_clearance(rules, pa.kind, pb.kind);
        // Cheapest exact lower bound: the bbox distance of the true primitive
        // bboxes. If it already clears the rule, no violation is possible.
        if bbox_dist(&pa.bbox, &pb.bbox) + rules.clearance_eps >= req {
            continue;
        }
        // Analytic capsule/circle distance is a lower bound on the polygonal
        // (GEOS-inscribed) distance. If the lower bound already clears the
        // rule, no violation is possible and the exact test is skipped.
        if let (Some(ca), Some(cb)) = (&pa.cap, &pb.cap) {
            if analytic_cap_dist(ca, cb) + rules.clearance_eps >= req + PRUNE_EPS {
                continue;
            }
        }
        let d = prim_dist(pa, pb);
        if d + rules.clearance_eps < req + PRUNE_EPS {
            let kk = pa.kind as usize * 5 + pb.kind as usize;
            kind_counts[kk] += 1;
            let sub = pair_sub_type(pa.kind, pb.kind);
            let vx = py_round2((pa.centroid[0] + pb.centroid[0]) * 0.5);
            let vy = py_round2((pa.centroid[1] + pb.centroid[1]) * 0.5);
            let mut na = net_names[pa.net_id as usize].clone();
            let mut nb = net_names[pb.net_id as usize].clone();
            if na > nb {
                std::mem::swap(&mut na, &mut nb);
            }
            let key = (
                sub.to_string(),
                na,
                nb,
                py_bucket(vx),
                py_bucket(vy),
            );
            if seen.contains(&key) {
                continue;
            }
            seen.insert(key);
            let mut out_na = net_names[pa.net_id as usize].clone();
            let mut out_nb = net_names[pb.net_id as usize].clone();
            if out_na > out_nb {
                std::mem::swap(&mut out_na, &mut out_nb);
            }
            out.push(Violation {
                sub_type: sub.to_string(),
                net_a: out_na,
                net_b: out_nb,
                layer: layer_name.to_string(),
                x: vx,
                y: vy,
                measured_mil: py_round(d * 1000.0) / 1000.0,
                required_mil: py_round(req * 1000.0) / 1000.0,
                category: "Clearance Error".to_string(),
                detail: String::new(),
            });
        }
    }
    *check_ns += t2.elapsed().as_nanos();
    n_hits
}

/// Board-edge check for a single unlocked track on a layer.
/// `outline_ring` is the board outline exterior ring.
pub fn edge_violation(
    rules: &RuleSet,
    outline_ring: &[Pt],
    seg_pts: &[Pt],
    width: f64,
    net: &str,
    layer_name: &str,
) -> Option<Violation> {
    let pieces = capsule_pieces(seg_pts, width * 0.5, QUAD_SEGS_TRACK);
    let mut best = f64::INFINITY;
    for p in &pieces {
        // Distance from a convex piece to the board outline boundary:
        // 0 when the piece touches or crosses the boundary, otherwise the
        // minimum vertex/edge distance.
        let n = p.len();
        for i in 0..n {
            let a = p[i];
            let b = p[(i + 1) % n];
            for k in 0..outline_ring.len() {
                let c = outline_ring[k];
                let d = outline_ring[(k + 1) % outline_ring.len()];
                let dd = seg_seg_dist(a, b, c, d);
                if dd < best {
                    best = dd;
                    if best == 0.0 {
                        break;
                    }
                }
            }
            if best == 0.0 {
                break;
            }
        }
        if best == 0.0 {
            break;
        }
    }
    if best + rules.clearance_eps < rules.clearance_copper_edge {
        let mx = seg_pts[0][0];
        let my = seg_pts[0][1];
        return Some(Violation {
            sub_type: "Copper to Board Edge".to_string(),
            net_a: net.to_string(),
            net_b: "BOARD_EDGE".to_string(),
            layer: layer_name.to_string(),
            x: py_round(mx * 1000.0) / 1000.0,
            y: py_round(my * 1000.0) / 1000.0,
            measured_mil: py_round(best * 1000.0) / 1000.0,
            required_mil: rules.clearance_copper_edge,
            category: "Clearance Error".to_string(),
            detail: String::new(),
        });
    }
    None
}


