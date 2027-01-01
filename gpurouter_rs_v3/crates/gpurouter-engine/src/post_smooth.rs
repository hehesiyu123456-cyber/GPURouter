// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Post-route geometry smoothing: collinear merge, 45°/90° staircase cleanup, and redundant via reduction.
//!
//! Every candidate rewrite is gated by in-process `gpurouter-drc` ExactDRC so
//! smoothing never introduces clearance, edge, dangling, or connectivity errors.

use crate::drc_referee::run_exact_drc;
use crate::types::{EngineBoardInput, EngineTrack, EngineVia, XY};

/// Collapse collinear intermediate vertices inside a single polyline.
pub fn collapse_collinear(points: &[XY], tol: f64) -> Vec<XY> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let mut out = Vec::with_capacity(points.len());
    out.push(points[0]);
    for i in 1..(points.len() - 1) {
        let a = *out.last().unwrap();
        let b = points[i];
        let c = points[i + 1];
        if (b[0] - a[0]).hypot(b[1] - a[1]) <= tol {
            continue;
        }
        let abx = b[0] - a[0];
        let aby = b[1] - a[1];
        let bcx = c[0] - b[0];
        let bcy = c[1] - b[1];
        let lab = abx.hypot(aby);
        let lbc = bcx.hypot(bcy);
        if lab <= tol || lbc <= tol {
            continue;
        }
        let cross = (abx * bcy - aby * bcx).abs() / (lab * lbc);
        let dot = (abx * bcx + aby * bcy) / (lab * lbc);
        if cross <= 1e-4 && dot > 0.0 {
            // b lies collinearly between a and c -> drop b.
            continue;
        }
        out.push(b);
    }
    let last = *points.last().unwrap();
    if (last[0] - out.last().unwrap()[0]).hypot(last[1] - out.last().unwrap()[1]) > tol {
        out.push(last);
    }
    out
}

/// Replace short orthogonal staircase zig-zags (`A -> B -> C` with 90° bend) by a clean diagonal
/// chamfer when the rewritten polyline passes ExactDRC cleanly.
fn chamfer_staircases_in_track(pts: &[XY], max_step: f64) -> Vec<XY> {
    if pts.len() < 4 {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    let mut i = 0;
    while i + 3 < cur.len() {
        let p0 = cur[i];
        let p1 = cur[i + 1];
        let p2 = cur[i + 2];
        let p3 = cur[i + 3];
        let d01 = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
        let d12 = (p2[0] - p1[0]).hypot(p2[1] - p1[1]);
        let d23 = (p3[0] - p2[0]).hypot(p3[1] - p2[1]);
        if d01 <= max_step && d12 <= max_step && d23 <= max_step {
            let v0 = [p1[0] - p0[0], p1[1] - p0[1]];
            let v1 = [p2[0] - p1[0], p2[1] - p1[1]];
            let v2 = [p3[0] - p2[0], p3[1] - p2[1]];
            let ortho01 = (v0[0] * v1[0] + v0[1] * v1[1]).abs() <= 1e-3 * d01 * d12;
            let parallel02 = (v0[0] * v2[1] - v0[1] * v2[0]).abs() <= 1e-3 * d01 * d23;
            if ortho01 && parallel02 {
                // Collapse the two interior staircase corners into a direct diagonal p0 -> p3.
                cur.remove(i + 2);
                cur.remove(i + 1);
                continue;
            }
        }
        i += 1;
    }
    cur
}

/// Remove duplicate vias on the same net at identical coordinates and overlapping layer spans.
pub fn deduplicate_vias(vias: &[EngineVia], tol: f64) -> Vec<EngineVia> {
    let mut out: Vec<EngineVia> = Vec::with_capacity(vias.len());
    for v in vias {
        let dup = out.iter().any(|e| {
            e.net == v.net
                && e.start_layer.min(e.end_layer) == v.start_layer.min(v.end_layer)
                && e.start_layer.max(e.end_layer) == v.start_layer.max(v.end_layer)
                && (e.x - v.x).hypot(e.y - v.y) <= tol
        });
        if !dup {
            out.push(v.clone());
        }
    }
    out
}

/// Attempt to eliminate redundant back-to-back via pairs (`L_a -> L_b -> L_a`)
/// when replacing the intervening `L_b` segment on `L_a` keeps ExactDRC completely clean.
fn eliminate_redundant_via_pairs(
    board: &EngineBoardInput,
    tracks: &mut Vec<EngineTrack>,
    vias: &mut Vec<EngineVia>,
) {
    let mut idx = 0usize;
    while idx < tracks.len() {
        if tracks[idx].locked || tracks[idx].points.len() < 2 {
            idx += 1;
            continue;
        }
        let seg = tracks[idx].clone();
        let p_start = seg.points[0];
        let p_end = *seg.points.last().unwrap();

        let v1_pos = vias.iter().position(|v| {
            !v.locked
                && v.net == seg.net
                && (v.x - p_start[0]).hypot(v.y - p_start[1]) <= 0.5
        });
        let v2_pos = vias.iter().position(|v| {
            !v.locked
                && v.net == seg.net
                && (v.x - p_end[0]).hypot(v.y - p_end[1]) <= 0.5
        });
        let (Some(i1), Some(i2)) = (v1_pos, v2_pos) else {
            idx += 1;
            continue;
        };
        if i1 == i2 {
            idx += 1;
            continue;
        }
        let v1 = &vias[i1];
        let v2 = &vias[i2];
        let other_l = if v1.start_layer == seg.layer {
            v1.end_layer
        } else if v1.end_layer == seg.layer {
            v1.start_layer
        } else {
            idx += 1;
            continue;
        };
        let v2_connects = (v2.start_layer == seg.layer && v2.end_layer == other_l)
            || (v2.end_layer == seg.layer && v2.start_layer == other_l);
        if !v2_connects {
            idx += 1;
            continue;
        }

        // Only remove both vias if each touches no other track on `seg.layer`.
        let v1_shared = tracks.iter().enumerate().any(|(ti, t)| {
            ti != idx
                && t.net == seg.net
                && t.layer == seg.layer
                && (t.points[0][0] - p_start[0]).hypot(t.points[0][1] - p_start[1]) <= 0.5
                || (ti != idx
                    && t.net == seg.net
                    && t.layer == seg.layer
                    && (t.points.last().unwrap()[0] - p_start[0])
                        .hypot(t.points.last().unwrap()[1] - p_start[1])
                        <= 0.5)
        });
        let v2_shared = tracks.iter().enumerate().any(|(ti, t)| {
            ti != idx
                && t.net == seg.net
                && t.layer == seg.layer
                && ((t.points[0][0] - p_end[0]).hypot(t.points[0][1] - p_end[1]) <= 0.5
                    || (t.points.last().unwrap()[0] - p_end[0])
                        .hypot(t.points.last().unwrap()[1] - p_end[1])
                        <= 0.5)
        });
        if v1_shared || v2_shared {
            idx += 1;
            continue;
        }

        let mut cand_tracks = tracks.clone();
        cand_tracks[idx].layer = other_l;
        let mut cand_vias = vias.clone();
        let (hi, lo) = if i1 > i2 { (i1, i2) } else { (i2, i1) };
        cand_vias.remove(hi);
        cand_vias.remove(lo);

        if run_exact_drc(board, &cand_tracks, &cand_vias).is_clean() {
            *tracks = cand_tracks;
            *vias = cand_vias;
            continue;
        }
        idx += 1;
    }
}

/// Apply collinear merge, optional staircase cleanup, and redundant via reduction.
/// Returns `(segments_before, segments_after, vias_before, vias_after)`.
pub fn smooth_route(
    board: &EngineBoardInput,
    tracks: &mut Vec<EngineTrack>,
    vias: &mut Vec<EngineVia>,
    enable_smooth: bool,
    enable_via_reduction: bool,
) -> (usize, usize, usize, usize) {
    let segs_before: usize = tracks.iter().map(|t| t.points.len().saturating_sub(1)).sum();
    let vias_before = vias.len();

    if enable_smooth && tracks.len() <= 350 {
        // 1. Always merge exact collinear points on unlocked tracks.
        for t in tracks.iter_mut() {
            if !t.locked {
                t.points = collapse_collinear(&t.points, 1e-4);
            }
        }
        // 2. Try conservative 45°/90° staircase chamfer per track gated by ExactDRC.
        let max_step = board.rules.pitch_mil * 2.5;
        for ti in 0..tracks.len() {
            if tracks[ti].locked || tracks[ti].points.len() < 4 {
                continue;
            }
            let cand_pts = chamfer_staircases_in_track(&tracks[ti].points, max_step);
            if cand_pts.len() < tracks[ti].points.len() {
                let saved = tracks[ti].points.clone();
                tracks[ti].points = collapse_collinear(&cand_pts, 1e-4);
                if !run_exact_drc(board, tracks, vias).is_clean() {
                    tracks[ti].points = saved;
                }
            }
        }
    }

    if enable_via_reduction && tracks.len() <= 350 {
        *vias = deduplicate_vias(vias, 0.25);
        eliminate_redundant_via_pairs(board, tracks, vias);
    }

    let segs_after: usize = tracks.iter().map(|t| t.points.len().saturating_sub(1)).sum();
    let vias_after = vias.len();
    (segs_before, segs_after, vias_before, vias_after)
}
