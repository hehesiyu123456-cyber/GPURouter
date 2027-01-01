// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Dense micro-staircase collapse cleanup (v2.3 parity, ExactDRC-gated).

use crate::drc_referee::run_exact_drc;
use crate::types::{EngineBoardInput, EngineTrack, EngineVia, XY};

pub const MICRO_LEN_MIL: f64 = 2.5;
pub const MICRO_TURN_MIN_DEG: f64 = 2.0;
pub const MICRO_TURN_MAX_DEG: f64 = 170.0;
pub const JUNCTION_TOL_MIL: f64 = 0.5;

#[derive(Debug, Clone, Default)]
pub struct MicroStairReport {
    pub runs_found: usize,
    pub runs_collapsed: usize,
    pub vertices_before: usize,
    pub vertices_after: usize,
    pub acute_before: usize,
    pub acute_after: usize,
}

fn seg_len(a: XY, b: XY) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

fn turn_deg(p0: XY, p1: XY, p2: XY) -> f64 {
    let dx1 = p1[0] - p0[0];
    let dy1 = p1[1] - p0[1];
    let dx2 = p2[0] - p1[0];
    let dy2 = p2[1] - p1[1];
    let n1 = dx1.hypot(dy1);
    let n2 = dx2.hypot(dy2);
    if n1 < 1e-9 || n2 < 1e-9 {
        return 0.0;
    }
    let cross = (dx1 * dy2 - dy1 * dx2).abs();
    let dot = dx1 * dx2 + dy1 * dy2;
    cross.atan2(dot).to_degrees()
}

fn acute_count(pts: &[XY]) -> usize {
    let mut n = 0;
    for w in pts.windows(3) {
        let a = turn_deg(w[0], w[1], w[2]);
        if seg_len(w[0], w[1]) >= 2.0 && seg_len(w[1], w[2]) >= 2.0 && a < 174.0 && (180.0 - a) < 45.0 {
            n += 1;
        }
    }
    n
}

fn find_micro_runs(pts: &[XY], max_seg_len: f64) -> Vec<(usize, usize)> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i + 2 < n {
        if seg_len(pts[i], pts[i + 1]) > max_seg_len {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j + 1 < n && seg_len(pts[j], pts[j + 1]) <= max_seg_len {
            let t = turn_deg(pts[j - 1], pts[j], pts[j + 1]);
            if t < MICRO_TURN_MIN_DEG || t > MICRO_TURN_MAX_DEG {
                break;
            }
            j += 1;
        }
        if j >= i + 2 {
            runs.push((i, j));
            i = j;
        } else {
            i += 1;
        }
    }
    runs
}

fn is_attached_to_other_copper(
    pt: XY,
    net: &str,
    layer: usize,
    skip_track_idx: usize,
    tracks: &[EngineTrack],
    vias: &[EngineVia],
    board: &EngineBoardInput,
) -> bool {
    if board.pads.iter().any(|p| {
        p.net == net
            && p.layers.contains(&layer)
            && (p.x - pt[0]).hypot(p.y - pt[1]) <= p.outer_radius() + JUNCTION_TOL_MIL
    }) {
        return true;
    }
    if vias.iter().any(|v| {
        let lo = v.start_layer.min(v.end_layer);
        let hi = v.start_layer.max(v.end_layer);
        v.net == net
            && layer >= lo
            && layer <= hi
            && (v.x - pt[0]).hypot(v.y - pt[1]) <= v.diameter * 0.5 + JUNCTION_TOL_MIL
    }) {
        return true;
    }
    tracks.iter().enumerate().any(|(ti, t)| {
        ti != skip_track_idx
            && t.net == net
            && t.layer == layer
            && t.points.iter().any(|p| seg_len(*p, pt) <= JUNCTION_TOL_MIL)
    })
}

/// Collapse dense alternating micro-stair runs while gating every edit with ExactDRC.
pub fn collapse_micro_stairs(
    board: &EngineBoardInput,
    tracks: &mut Vec<EngineTrack>,
    vias: &[EngineVia],
    max_seg_len: f64,
) -> MicroStairReport {
    if tracks.len() > 350 {
        let vertices = tracks.iter().map(|t| t.points.len()).sum();
        let acute = tracks.iter().map(|t| acute_count(&t.points)).sum();
        return MicroStairReport {
            runs_found: 0,
            runs_collapsed: 0,
            vertices_before: vertices,
            vertices_after: vertices,
            acute_before: acute,
            acute_after: acute,
        };
    }
    let vertices_before: usize = tracks.iter().map(|t| t.points.len()).sum();
    let acute_before: usize = tracks.iter().map(|t| acute_count(&t.points)).sum();
    let drc_before = run_exact_drc(board, tracks, vias);

    let mut runs_found = 0usize;
    let mut runs_collapsed = 0usize;

    for ti in 0..tracks.len() {
        if tracks[ti].locked || tracks[ti].points.len() < 4 {
            continue;
        }
        let runs = find_micro_runs(&tracks[ti].points, max_seg_len);
        if runs.is_empty() {
            continue;
        }
        runs_found += runs.len();
        // Process runs from back to front so earlier indices remain valid.
        for (start, end) in runs.into_iter().rev() {
            let net = tracks[ti].net.clone();
            let layer = tracks[ti].layer;
            let interior_attached = ((start + 1)..end).any(|k| {
                is_attached_to_other_copper(tracks[ti].points[k], &net, layer, ti, tracks, vias, board)
            });
            if interior_attached {
                continue;
            }
            let saved_pts = tracks[ti].points.clone();
            let acute_track_before = acute_count(&saved_pts);
            let mut cand = Vec::with_capacity(saved_pts.len() - (end - start - 1));
            cand.extend_from_slice(&saved_pts[..=start]);
            cand.extend_from_slice(&saved_pts[end..]);

            if acute_count(&cand) > acute_track_before {
                continue;
            }
            tracks[ti].points = cand;
            let drc_after = run_exact_drc(board, tracks, vias);
            if drc_after.clearance_violations > drc_before.clearance_violations
                || drc_after.edge_violations > drc_before.edge_violations
                || drc_after.dangling_count > drc_before.dangling_count
                || drc_after.unconnected_count > drc_before.unconnected_count
            {
                tracks[ti].points = saved_pts;
            } else {
                runs_collapsed += 1;
            }
        }
    }

    let vertices_after: usize = tracks.iter().map(|t| t.points.len()).sum();
    let acute_after: usize = tracks.iter().map(|t| acute_count(&t.points)).sum();
    MicroStairReport {
        runs_found,
        runs_collapsed,
        vertices_before,
        vertices_after,
        acute_before,
        acute_after,
    }
}
