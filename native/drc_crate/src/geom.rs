// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// GPURouter v2.4 Rust Phase 1 — exact 2D clearance geometry primitives.
// License: MITNC-1.0. Pure CPU, zero external crates.

use std::f64::consts::PI;

pub type Pt = [f64; 2];

#[inline]
pub fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
pub fn cross(a: Pt, b: Pt) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
pub fn orient(a: Pt, b: Pt, c: Pt) -> f64 {
    cross(sub(b, a), sub(c, a))
}

#[inline]
pub fn hypot(dx: f64, dy: f64) -> f64 {
    (dx * dx + dy * dy).sqrt()
}

#[inline]
pub fn dist(a: Pt, b: Pt) -> f64 {
    hypot(a[0] - b[0], a[1] - b[1])
}

/// Squared distance helper (used for toleranced endpoint comparisons).
#[inline]
pub fn dist2(a: Pt, b: Pt) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

/// Point-to-segment distance.
pub fn seg_pt_dist(p: Pt, a: Pt, b: Pt) -> f64 {
    let d = sub(b, a);
    let l2 = d[0] * d[0] + d[1] * d[1];
    if l2 <= 0.0 {
        return hypot(p[0] - a[0], p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0);
    hypot(p[0] - (a[0] + t * d[0]), p[1] - (a[1] + t * d[1]))
}

fn on_seg(a: Pt, b: Pt, p: Pt) -> bool {
    let scale = 1.0 + (b[0] - a[0]).abs() + (b[1] - a[1]).abs();
    if orient(a, b, p).abs() > 1e-9 * scale {
        return false;
    }
    let eps = 1e-9;
    p[0] >= a[0].min(b[0]) - eps
        && p[0] <= a[0].max(b[0]) + eps
        && p[1] >= a[1].min(b[1]) - eps
        && p[1] <= a[1].max(b[1]) + eps
}

/// True when two closed segments touch or cross.
pub fn segs_intersect(a: Pt, b: Pt, c: Pt, d: Pt) -> bool {
    let d1 = orient(c, d, a);
    let d2 = orient(c, d, b);
    let d3 = orient(a, b, c);
    let d4 = orient(a, b, d);
    if ((d1 > 0.0) != (d2 > 0.0)) && ((d3 > 0.0) != (d4 > 0.0)) {
        return true;
    }
    on_seg(a, b, c) || on_seg(a, b, d) || on_seg(c, d, a) || on_seg(c, d, b)
}

/// Segment-to-segment distance (2D, exact for non-degenerate segments).
pub fn seg_seg_dist(a: Pt, b: Pt, c: Pt, d: Pt) -> f64 {
    if segs_intersect(a, b, c, d) {
        return 0.0;
    }
    seg_pt_dist(a, c, d)
        .min(seg_pt_dist(b, c, d))
        .min(seg_pt_dist(c, a, b))
        .min(seg_pt_dist(d, a, b))
}

/// Ray-casting point-in-polygon (works for simple concave rings).
pub fn point_in_ring(p: Pt, ring: &[Pt]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = ring[i];
        let b = ring[j];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Point-in-convex-polygon test (ring must be convex, either winding).
pub fn point_in_convex(p: Pt, poly: &[Pt]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut pos = 0u32;
    let mut neg = 0u32;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let o = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        if o > 0.0 {
            pos = 1;
        } else if o < 0.0 {
            neg = 1;
        }
        if pos == 1 && neg == 1 {
            return false;
        }
    }
    true
}

/// True when a simple ring is convex (all cross products share a sign).
pub fn ring_is_convex(ring: &[Pt]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut pos = 0u32;
    let mut neg = 0u32;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let c = ring[(i + 2) % n];
        let o = orient(a, b, c);
        if o > 1e-12 {
            pos = 1;
        } else if o < -1e-12 {
            neg = 1;
        }
        if pos == 1 && neg == 1 {
            return false;
        }
    }
    true
}

/// Bounding circle of a convex polygon: (center, radius).
fn bound_circle(poly: &[Pt]) -> (Pt, f64) {
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &p in poly {
        cx += p[0];
        cy += p[1];
    }
    let k = poly.len().max(1) as f64;
    cx /= k;
    cy /= k;
    let mut r = 0.0;
    for &p in poly {
        let d = hypot(p[0] - cx, p[1] - cy);
        if d > r {
            r = d;
        }
    }
    ([cx, cy], r)
}

/// Separating-axis test for two convex polygons. O((na+nb)*(na+nb)) with
/// early exit; no sqrt, no division.
fn sat_disjoint(a: &[Pt], b: &[Pt]) -> bool {
    // Check the smaller polygon's edges first: a separating axis is more likely
    // to be found early, and the projection cost is the same per axis.
    let (first, second) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    for poly in [first, second] {
        let n = poly.len();
        for i in 0..n {
            let p = poly[i];
            let q = poly[(i + 1) % n];
            let nx = -(q[1] - p[1]);
            let ny = q[0] - p[0];
            let mut amin = f64::INFINITY;
            let mut amax = f64::NEG_INFINITY;
            for &v in a {
                let s = v[0] * nx + v[1] * ny;
                if s < amin { amin = s; }
                if s > amax { amax = s; }
            }
            let mut bmin = f64::INFINITY;
            let mut bmax = f64::NEG_INFINITY;
            for &v in b {
                let s = v[0] * nx + v[1] * ny;
                if s < bmin { bmin = s; }
                if s > bmax { bmax = s; }
            }
            if amax < bmin || bmax < amin {
                return true;
            }
        }
    }
    false
}

/// Fast overlap test for two convex polygons:
///   1. bounding-circle reject
///   2. separating-axis test (no edge-pair loop)
pub fn convex_intersects(a: &[Pt], b: &[Pt]) -> bool {
    if a.len() < 3 || b.len() < 3 {
        return false;
    }
    let (ca, ra) = bound_circle(a);
    let (cb, rb) = bound_circle(b);
    if dist(ca, cb) > ra + rb {
        return false;
    }
    !sat_disjoint(a, b)
}

/// Separating-axis lower bound on the distance between two convex polygons.
/// For each edge normal n of both polygons, `gap = max(bmin - amax, amin - bmax)`
/// is a valid lower bound on the Euclidean distance (dividing by |n|). Taking
/// the maximum over all axes yields a tight pruning bound with O(na+nb) cost
/// per axis and no square roots until the final division.
fn sat_lower_bound(a: &[Pt], b: &[Pt], best: f64) -> f64 {
    let mut lower = 0.0_f64;
    for poly in [a, b] {
        let n = poly.len();
        for i in 0..n {
            let p = poly[i];
            let q = poly[(i + 1) % n];
            let ex = q[0] - p[0];
            let ey = q[1] - p[1];
            let len2 = ex * ex + ey * ey;
            if len2 < 1e-24 {
                continue;
            }
            let nx = -ey;
            let ny = ex;
            let mut amin = f64::INFINITY;
            let mut amax = f64::NEG_INFINITY;
            for &v in a {
                let s = v[0] * nx + v[1] * ny;
                if s < amin { amin = s; }
                if s > amax { amax = s; }
            }
            let mut bmin = f64::INFINITY;
            let mut bmax = f64::NEG_INFINITY;
            for &v in b {
                let s = v[0] * nx + v[1] * ny;
                if s < bmin { bmin = s; }
                if s > bmax { bmax = s; }
            }
            let gap = if bmin > amax {
                bmin - amax
            } else if amin > bmax {
                amin - bmax
            } else {
                0.0
            };
            if gap > 0.0 {
                let lb = gap / len2.sqrt();
                if lb > lower {
                    lower = lb;
                    if lower >= best {
                        return lower;
                    }
                }
            }
        }
    }
    lower
}

/// Exact distance between two convex polygons with SAT lower-bound pruning.
/// Returns 0 when they overlap. Vertex-to-edge scans stop as soon as the SAT
/// lower bound proves every remaining pair cannot beat `best`.
pub fn convex_dist(a: &[Pt], b: &[Pt]) -> f64 {
    if a.len() < 3 || b.len() < 3 {
        return convex_dist_degenerate(a, b);
    }
    let ba = bbox_of(a);
    let bb = bbox_of(b);
    let bbox_lb = bbox_dist(&ba, &bb);
    let (ca, ra) = bound_circle(a);
    let (cb, rb) = bound_circle(b);
    let circle_lb = (dist(ca, cb) - ra - rb).max(0.0);
    let disjoint = bbox_lb > 0.0 || circle_lb > 0.0;
    if !disjoint {
        if bbox_overlap(&ba, &bb) && convex_intersects(a, b) {
            return 0.0;
        }
    }
    let na = a.len();
    let nb = b.len();
    let mut best = f64::INFINITY;
    let lower = if disjoint {
        sat_lower_bound(a, b, f64::INFINITY).max(bbox_lb).max(circle_lb)
    } else {
        0.0
    };
    for i in 0..na {
        if lower >= best {
            return best;
        }
        let p = a[i];
        for j in 0..nb {
            let d = seg_pt_dist(p, b[j], b[(j + 1) % nb]);
            if d < best {
                best = d;
            }
        }
    }
    for j in 0..nb {
        if lower >= best {
            return best;
        }
        let p = b[j];
        for i in 0..na {
            let d = seg_pt_dist(p, a[i], a[(i + 1) % na]);
            if d < best {
                best = d;
            }
        }
    }
    best
}

#[allow(dead_code)]
fn convex_dist_full(a: &[Pt], b: &[Pt]) -> f64 {
    let mut best = f64::INFINITY;
    let na = a.len();
    let nb = b.len();
    for i in 0..na {
        let p = a[i];
        for j in 0..nb {
            let d = seg_pt_dist(p, b[j], b[(j + 1) % nb]);
            if d < best {
                best = d;
            }
        }
    }
    for j in 0..nb {
        let p = b[j];
        for i in 0..na {
            let d = seg_pt_dist(p, a[i], a[(i + 1) % na]);
            if d < best {
                best = d;
            }
        }
    }
    best
}

fn convex_dist_degenerate(a: &[Pt], b: &[Pt]) -> f64 {
    let mut best = f64::INFINITY;
    for &p in a {
        for &q in b {
            let d = dist(p, q);
            if d < best {
                best = d;
            }
        }
    }
    best
}

/// Distance between a simple polygon (possibly concave) and a convex piece.
pub fn poly_vs_convex_dist(ring: &[Pt], piece: &[Pt]) -> f64 {
    if ring.len() < 3 {
        return convex_dist(ring, piece);
    }
    for &p in piece {
        if point_in_ring(p, ring) {
            return 0.0;
        }
    }
    for &p in ring {
        if point_in_ring(p, piece) {
            return 0.0;
        }
    }
    let mut best = f64::INFINITY;
    let nr = ring.len();
    let np = piece.len();
    for i in 0..nr {
        let p0 = ring[i];
        let p1 = ring[(i + 1) % nr];
        for j in 0..np {
            let q0 = piece[j];
            let q1 = piece[(j + 1) % np];
            let d = seg_seg_dist(p0, p1, q0, q1);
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

/// Distance between two simple polygons (possibly concave).
pub fn poly_vs_poly_dist(a: &[Pt], b: &[Pt]) -> f64 {
    if a.len() < 3 {
        return poly_vs_convex_dist(b, a);
    }
    if b.len() < 3 {
        return poly_vs_convex_dist(a, b);
    }
    for &p in a {
        if point_in_ring(p, b) {
            return 0.0;
        }
    }
    for &p in b {
        if point_in_ring(p, a) {
            return 0.0;
        }
    }
    let mut best = f64::INFINITY;
    let na = a.len();
    let nb = b.len();
    for i in 0..na {
        let p0 = a[i];
        let p1 = a[(i + 1) % na];
        for j in 0..nb {
            let q0 = b[j];
            let q1 = b[(j + 1) % nb];
            let d = seg_seg_dist(p0, p1, q0, q1);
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

// ---------------------------------------------------------------------------
// GEOS-compatible buffer construction (round cap / round join)
// ---------------------------------------------------------------------------

/// GEOS `Point(x, y).buffer(r, quad_segs=qs)`: 4*qs vertices, clockwise from 0.
pub fn circle_ring(cx: f64, cy: f64, r: f64, qs: u32) -> Vec<Pt> {
    let n = (4 * qs) as usize;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let a = -2.0 * PI * (k as f64) / (n as f64);
        out.push([cx + r * a.cos(), cy + r * a.sin()]);
    }
    out
}

/// JTS OffsetSegmentGenerator.addFillet: n = round(|sweep| / (pi/2 / qs)).
fn arc_pts(cx: f64, cy: f64, r: f64, a0: f64, sweep: f64, qs: u32) -> Vec<Pt> {
    let quantum = (PI / 2.0) / (qs as f64);
    let n = ((sweep.abs() / quantum) + 0.5) as i32;
    if n < 1 {
        return vec![[cx + r * (a0 + sweep).cos(), cy + r * (a0 + sweep).sin()]];
    }
    let inc = sweep / (n as f64);
    let mut out = Vec::with_capacity(n as usize);
    for k in 1..=n {
        let a = a0 + inc * (k as f64);
        out.push([cx + r * a.cos(), cy + r * a.sin()]);
    }
    out
}

fn cw_sweep(a0: f64, a1: f64) -> f64 {
    let mut d = a1 - a0;
    while d > 0.0 {
        d -= 2.0 * PI;
    }
    while d <= -2.0 * PI {
        d += 2.0 * PI;
    }
    d
}

fn intersect_lines(p: Pt, d: Pt, q: Pt, e: Pt) -> Option<Pt> {
    let den = d[0] * e[1] - d[1] * e[0];
    if den.abs() < 1e-14 {
        return None;
    }
    let t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den;
    Some([p[0] + t * d[0], p[1] + t * d[1]])
}

fn norm_dir(dx: f64, dy: f64) -> Pt {
    let l = hypot(dx, dy);
    [dx / l, dy / l]
}

/// Exterior ring that GEOS produces for
/// `LineString(pts).buffer(r, quad_segs=qs, cap_style='round', join_style='round')`.
pub fn buffer_ring(pts: &[Pt], r: f64, qs: u32) -> Vec<Pt> {
    // dedupe consecutive duplicate points
    let mut p: Vec<Pt> = Vec::with_capacity(pts.len());
    for &q in pts {
        if p.is_empty() || q[0] != p[p.len() - 1][0] || q[1] != p[p.len() - 1][1] {
            p.push(q);
        }
    }
    if p.is_empty() {
        return Vec::new();
    }
    if p.len() == 1 {
        return circle_ring(p[0][0], p[0][1], r, qs);
    }
    let nseg = p.len() - 1;
    let mut segs: Vec<Pt> = Vec::with_capacity(nseg);
    let mut thetas: Vec<f64> = Vec::with_capacity(nseg);
    for i in 0..nseg {
        let u = norm_dir(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]);
        segs.push(u);
        thetas.push(u[1].atan2(u[0]));
    }
    let left = |i: usize| -> Pt { [-segs[i][1], segs[i][0]] };
    let right = |i: usize| -> Pt { [segs[i][1], -segs[i][0]] };

    let mut ring: Vec<Pt> = Vec::with_capacity(4 * nseg + 2 * (4 * qs) as usize + 8);

    // left side, forward
    let l0 = left(0);
    ring.push([p[0][0] + l0[0] * r, p[0][1] + l0[1] * r]);
    for i in 0..nseg {
        if i > 0 {
            let cr = segs[i - 1][0] * segs[i][1] - segs[i - 1][1] * segs[i][0];
            if cr > 1e-12 {
                // left turn -> concave on the left: replace endpoint by intersection
                let pl = left(i - 1);
                let cl = left(i);
                let ip = intersect_lines(
                    [p[i][0] + pl[0] * r, p[i][1] + pl[1] * r],
                    segs[i - 1],
                    [p[i][0] + cl[0] * r, p[i][1] + cl[1] * r],
                    segs[i],
                );
                ring.pop();
                if let Some(v) = ip {
                    ring.push(v);
                }
            } else if cr < -1e-12 {
                // right turn -> convex on the left: fillet arc
                let a0 = thetas[i - 1] + PI / 2.0;
                let a1 = thetas[i] + PI / 2.0;
                ring.extend(arc_pts(p[i][0], p[i][1], r, a0, cw_sweep(a0, a1), qs));
            }
        }
        let cl = left(i);
        ring.push([p[i + 1][0] + cl[0] * r, p[i + 1][1] + cl[1] * r]);
    }

    // end cap: theta_last+90 -> theta_last-90 (clockwise)
    let a0 = thetas[nseg - 1] + PI / 2.0;
    ring.extend(arc_pts(p[nseg][0], p[nseg][1], r, a0, -PI, qs));

    // right side, backward
    for i in (0..nseg).rev() {
        if i < nseg - 1 {
            let cr = segs[i][0] * segs[i + 1][1] - segs[i][1] * segs[i + 1][0];
            if cr < -1e-12 {
                // right turn -> concave on the right
                let nr = right(i + 1);
                let crr = right(i);
                let ip = intersect_lines(
                    [p[i + 1][0] + nr[0] * r, p[i + 1][1] + nr[1] * r],
                    segs[i + 1],
                    [p[i + 1][0] + crr[0] * r, p[i + 1][1] + crr[1] * r],
                    segs[i],
                );
                ring.pop();
                if let Some(v) = ip {
                    ring.push(v);
                }
            } else if cr > 1e-12 {
                // left turn -> convex on the right: fillet arc
                let a0 = thetas[i + 1] - PI / 2.0;
                let a1 = thetas[i] - PI / 2.0;
                ring.extend(arc_pts(p[i + 1][0], p[i + 1][1], r, a0, cw_sweep(a0, a1), qs));
            }
        }
        let crr = right(i);
        ring.push([p[i][0] + crr[0] * r, p[i][1] + crr[1] * r]);
    }

    // start cap: theta_0-90 -> theta_0-270 (clockwise)
    let a0 = thetas[0] - PI / 2.0;
    ring.extend(arc_pts(p[0][0], p[0][1], r, a0, -PI, qs));
    ring
}

/// Convex piece decomposition of the same buffer (union == GEOS buffer).
/// Each piece is a convex polygon; distance between two buffers is the min
/// distance over all piece pairs.
pub fn capsule_pieces(pts: &[Pt], r: f64, qs: u32) -> Vec<Vec<Pt>> {
    let mut p: Vec<Pt> = Vec::with_capacity(pts.len());
    for &q in pts {
        if p.is_empty() || q[0] != p[p.len() - 1][0] || q[1] != p[p.len() - 1][1] {
            p.push(q);
        }
    }
    if p.is_empty() {
        return Vec::new();
    }
    if p.len() == 1 {
        return vec![circle_ring(p[0][0], p[0][1], r, qs)];
    }
    let nseg = p.len() - 1;
    let mut pieces: Vec<Vec<Pt>> = Vec::with_capacity(nseg + 2 * qs as usize + 2);

    // one rectangle per segment
    for i in 0..nseg {
        let a = p[i];
        let b = p[i + 1];
        let u = norm_dir(b[0] - a[0], b[1] - a[1]);
        let nx = -u[1];
        let ny = u[0];
        pieces.push(vec![
            [a[0] + nx * r, a[1] + ny * r],
            [b[0] + nx * r, b[1] + ny * r],
            [b[0] - nx * r, b[1] - ny * r],
            [a[0] - nx * r, a[1] - ny * r],
        ]);
    }

    // fillet fan at every convex interior vertex
    for i in 1..nseg {
        let (px, py) = (p[i][0], p[i][1]);
        let t1 = (p[i][1] - p[i - 1][1]).atan2(p[i][0] - p[i - 1][0]);
        let t2 = (p[i + 1][1] - p[i][1]).atan2(p[i + 1][0] - p[i][0]);
        let mut dtheta = t2 - t1;
        while dtheta > PI {
            dtheta -= 2.0 * PI;
        }
        while dtheta <= -PI {
            dtheta += 2.0 * PI;
        }
        if dtheta.abs() < 1e-12 {
            continue;
        }
        let a0 = if dtheta > 0.0 {
            t1 - PI / 2.0
        } else {
            t1 + PI / 2.0
        };
        let mut fan = vec![[px, py], [px + r * a0.cos(), py + r * a0.sin()]];
        fan.extend(arc_pts(px, py, r, a0, dtheta, qs));
        pieces.push(fan);
    }

    // start cap
    {
        let sx = p[0][0];
        let sy = p[0][1];
        let t0 = (p[1][1] - sy).atan2(p[1][0] - sx);
        let a0 = t0 - PI / 2.0;
        let mut fan = vec![[sx, sy], [sx + r * a0.cos(), sy + r * a0.sin()]];
        fan.extend(arc_pts(sx, sy, r, a0, -PI, qs));
        pieces.push(fan);
    }
    // end cap
    {
        let ex = p[nseg][0];
        let ey = p[nseg][1];
        let tl = (ey - p[nseg - 1][1]).atan2(ex - p[nseg - 1][0]);
        let a0 = tl + PI / 2.0;
        let mut fan = vec![[ex, ey], [ex + r * a0.cos(), ey + r * a0.sin()]];
        fan.extend(arc_pts(ex, ey, r, a0, -PI, qs));
        pieces.push(fan);
    }
    pieces
}

// ---------------------------------------------------------------------------
// Area / centroid helpers
// ---------------------------------------------------------------------------

/// Signed area and centroid of a ring (shoelace).
/// Exact GEOS 3.13.1 `algorithm::Centroid` ring centroid (bit-for-bit).
///
/// Mirrors `src/algorithm/Centroid.cpp` (`addShell` / `addTriangle` /
/// `getCentroid`) and `Orientation::isCCW`:
/// - `areaBasePt = ring[0]`
/// - `isPositiveArea = !isCCW(ring)`
/// - `cg3 += sign * a2 * (base + p_i + p_{i+1})`, `areasum2 += sign * a2`
/// - `centroid = cg3 / 3 / areasum2`
///
/// Preserving this exact floating-point order is required for 0.01-mil
/// centroid-tie parity on M10 2x/3x (`FB_LP` / `K5_G`, x=1125.995) and
/// M4 8-layer board.
/// `ring` may be closed or open; the last vertex is ignored when it equals
/// the first (GEOS `CoordinateSequence` includes the closing vertex).
pub fn ring_area_centroid(ring: &[Pt]) -> (f64, Pt) {
    let n = ring.len();
    if n < 3 {
        let mut sx = 0.0;
        let mut sy = 0.0;
        for &p in ring {
            sx += p[0];
            sy += p[1];
        }
        let k = n.max(1) as f64;
        return (0.0, [sx / k, sy / k]);
    }
    let closed = n >= 4 && ring[0][0] == ring[n - 1][0] && ring[0][1] == ring[n - 1][1];
    let m = if closed { n - 1 } else { n };
    let base = ring[0];
    let sign = if geos_is_ccw(ring, m) { -1.0 } else { 1.0 };
    let mut cg_x = 0.0;
    let mut cg_y = 0.0;
    let mut areasum2 = 0.0;
    for i in 0..m {
        let p1 = ring[i];
        let p2 = ring[(i + 1) % m];
        let a2 = (p1[0] - base[0]) * (p2[1] - base[1])
            - (p2[0] - base[0]) * (p1[1] - base[1]);
        cg_x += sign * a2 * (base[0] + p1[0] + p2[0]);
        cg_y += sign * a2 * (base[1] + p1[1] + p2[1]);
        areasum2 += sign * a2;
    }
    if areasum2.abs() < 1e-12 {
        let mut sx = 0.0;
        let mut sy = 0.0;
        for &p in ring.iter().take(m) {
            sx += p[0];
            sy += p[1];
        }
        return (0.0, [sx / m as f64, sy / m as f64]);
    }
    (areasum2 * 0.5, [cg_x / 3.0 / areasum2, cg_y / 3.0 / areasum2])
}

/// GEOS 3.13.1 `Orientation::isCCW` (highest-point cap rule).
/// `m` is the number of distinct vertices (excluding the closing duplicate).
fn geos_is_ccw(ring: &[Pt], m: usize) -> bool {
    if m < 3 {
        return false;
    }
    let mut i_up_hi = 0usize;
    let up_hi = ring[0];
    let mut up_low = ring[0];
    let mut prev_y = up_hi[1];
    for i in 1..=m {
        let py = ring[i % m][1];
        if py > prev_y && py >= up_hi[1] {
            i_up_hi = i;
            up_low = ring[(i - 1) % m];
        }
        prev_y = py;
    }
    if i_up_hi == 0 {
        return false;
    }
    let hi_pt = ring[i_up_hi % m];
    let mut i_down_low = i_up_hi;
    loop {
        i_down_low = (i_down_low + 1) % m;
        if i_down_low == i_up_hi || ring[i_down_low][1] != hi_pt[1] {
            break;
        }
    }
    let down_low = ring[i_down_low];
    let i_down_hi = if i_down_low > 0 { i_down_low - 1 } else { m - 1 };
    let down_hi = ring[i_down_hi];
    if hi_pt == down_hi {
        if up_low == hi_pt || down_low == hi_pt || up_low == down_low {
            return false;
        }
        // Orientation::index(up_low, hi_pt, down_low) == COUNTERCLOCKWISE
        let det = (hi_pt[0] - up_low[0]) * (down_low[1] - up_low[1])
            - (hi_pt[1] - up_low[1]) * (down_low[0] - up_low[0]);
        return det > 0.0;
    }
    (down_hi[0] - hi_pt[0]) < 0.0
}

/// Area and centroid of the union of convex pieces (used for capsule buffers
/// whose raw offset ring self-intersects; GEOS polygonizes the same union).
pub fn union_area_centroid(pieces: &[Vec<Pt>]) -> (f64, Pt) {
    let mut edges: Vec<(Pt, Pt)> = Vec::new();
    for p in pieces {
        let n = p.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            edges.push((p[i], p[(i + 1) % n]));
        }
    }
    let mut kept: Vec<(Pt, Pt)> = Vec::new();
    let mut area2 = 0.0;
    let mut cx_sum = 0.0;
    let mut cy_sum = 0.0;

    for (ei, &(a, b)) in edges.iter().enumerate() {
        let d = sub(b, a);
        let len = hypot(d[0], d[1]);
        if len < 1e-12 {
            continue;
        }
        let mut ts: Vec<f64> = vec![0.0, 1.0];
        for (ej, &(c, dd)) in edges.iter().enumerate() {
            if ei == ej {
                continue;
            }
            let e = sub(dd, c);
            let den = cross(d, e);
            if den.abs() < 1e-14 {
                let t0 = ((c[0] - a[0]) * d[0] + (c[1] - a[1]) * d[1]) / (len * len);
                let t1 = ((dd[0] - a[0]) * d[0] + (dd[1] - a[1]) * d[1]) / (len * len);
                if t0 > 0.0 && t0 < 1.0 {
                    ts.push(t0);
                }
                if t1 > 0.0 && t1 < 1.0 {
                    ts.push(t1);
                }
                continue;
            }
            let ca = sub(c, a);
            let t = cross(ca, e) / den;
            let u = cross(ca, d) / den;
            if t > 0.0 && t < 1.0 && u >= -1e-12 && u <= 1.0 + 1e-12 {
                ts.push(t);
            }
        }
        ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
        for w in ts.windows(2) {
            let (t0, t1) = (w[0], w[1]);
            if t1 - t0 < 1e-12 {
                continue;
            }
            let p = [a[0] + d[0] * t0, a[1] + d[1] * t0];
            let q = [a[0] + d[0] * t1, a[1] + d[1] * t1];
            let mid = [(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5];
            let nx = -d[1] / len;
            let ny = d[0] / len;
            let eps = 1e-6;
            let pl = [mid[0] + nx * eps, mid[1] + ny * eps];
            let pr = [mid[0] - nx * eps, mid[1] - ny * eps];
            let in_l = pieces.iter().any(|pc| point_in_ring(pl, pc));
            let in_r = pieces.iter().any(|pc| point_in_ring(pr, pc));
            if in_l == in_r {
                continue;
            }
            let (s, e2) = if in_l { (p, q) } else { (q, p) };
            if kept
                .iter()
                .any(|&(x, y)| dist2(x, s) < 1e-14 && dist2(y, e2) < 1e-14)
            {
                continue;
            }
            kept.push((s, e2));
            let cr = s[0] * e2[1] - e2[0] * s[1];
            area2 += cr;
            cx_sum += (s[0] + e2[0]) * cr;
            cy_sum += (s[1] + e2[1]) * cr;
        }
    }
    let area = area2 * 0.5;
    if area.abs() < 1e-12 {
        return (0.0, [0.0, 0.0]);
    }
    (area, [cx_sum / (6.0 * area), cy_sum / (6.0 * area)])
}

/// Bounding box [minx, miny, maxx, maxy].
pub fn bbox_of(pts: &[Pt]) -> [f64; 4] {
    let mut bb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for &p in pts {
        if p[0] < bb[0] {
            bb[0] = p[0];
        }
        if p[1] < bb[1] {
            bb[1] = p[1];
        }
        if p[0] > bb[2] {
            bb[2] = p[0];
        }
        if p[1] > bb[3] {
            bb[3] = p[1];
        }
    }
    bb
}

pub fn bbox_expand(bb: [f64; 4], d: f64) -> [f64; 4] {
    [bb[0] - d, bb[1] - d, bb[2] + d, bb[3] + d]
}

/// Lower bound on the distance between two primitives: distance between their
/// axis-aligned bounding boxes.
pub fn bbox_dist(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let dx = (a[0] - b[2]).max(b[0] - a[2]).max(0.0);
    let dy = (a[1] - b[3]).max(b[1] - a[3]).max(0.0);
    (dx * dx + dy * dy).sqrt()
}

pub fn bbox_overlap(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}
