// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Differential pair coupling inspection and ExactDRC-guarded serpentine length tuning.

use std::collections::BTreeMap;

use crate::drc_referee::run_exact_drc;
use crate::fanout::diff_pair_partner_key;
use crate::types::{EngineBoardInput, EngineTrack, EngineVia, XY};

pub const MIN_STRAIGHT_MIL: f64 = 8.0;
pub const MAX_SWING_MIL: f64 = 42.0;
pub const MIN_SWING_MIL: f64 = 0.5;
pub const MAX_TOTAL_ADD_MIL: f64 = 120.0;
pub const DEFAULT_TOLERANCE_MIL: f64 = 5.0;
pub const MAX_TEETH: usize = 8;
pub const SWING_STEPS: usize = 24;
pub const MIN_ADD_MIL: f64 = 1.0;

#[derive(Debug, Clone)]
pub struct DiffPairSpec {
    pub key: String,
    pub net_p: String,
    pub net_n: String,
    pub tolerance_mil: f64,
}

#[derive(Debug, Clone, Default)]
pub struct DiffPairReport {
    pub pairs_found: usize,
    pub pairs_tuned: usize,
    pub meanders_added: usize,
    pub total_added_mil: f64,
    pub skew_before_mil: f64,
    pub skew_after_mil: f64,
    pub reverted: bool,
}

/// Detect differential pairs from explicit `is_diff_pair` or `_P`/`_N`, `+`/`-` suffixes.
pub fn detect_diff_pairs(board: &EngineBoardInput, tolerance_mil: f64) -> Vec<DiffPairSpec> {
    let known: Vec<String> = board.nets.iter().map(|n| n.name.clone()).collect();
    let mut map: BTreeMap<String, (String, String)> = BTreeMap::new();
    for net in &board.nets {
        if let Some((base, is_pos, partner)) = diff_pair_partner_key(&net.name, &known) {
            if is_pos {
                map.insert(base, (net.name.clone(), partner));
            }
        }
    }
    map.into_iter()
        .map(|(key, (net_p, net_n))| DiffPairSpec {
            key,
            net_p,
            net_n,
            tolerance_mil: tolerance_mil.max(0.5),
        })
        .collect()
}

pub fn net_total_length_mil(tracks: &[EngineTrack], net: &str) -> f64 {
    tracks
        .iter()
        .filter(|t| t.net == net)
        .map(EngineTrack::length)
        .sum()
}

/// Generate a rectangular/45-beveled trombone serpentine replacing straight span `p0 -> p1`.
///
/// `side` is `+1.0` (left normal) or `-1.0` (right normal).
pub fn trombone_points(p0: XY, p1: XY, teeth: usize, amplitude: f64, side: f64) -> Vec<XY> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len = dx.hypot(dy);
    if len <= 1e-6 || teeth == 0 || amplitude <= MIN_SWING_MIL {
        return vec![p0, p1];
    }
    let ux = dx / len;
    let uy = dy / len;
    let nx = -uy * side;
    let ny = ux * side;
    let margin = (len * 0.10).min(4.0);
    let usable = len - 2.0 * margin;
    if usable <= 1.0 {
        return vec![p0, p1];
    }
    let pitch = usable / (teeth as f64);
    let half_w = pitch * 0.25;
    let mut pts = Vec::with_capacity(teeth * 4 + 2);
    pts.push(p0);
    for k in 0..teeth {
        let s0 = margin + (k as f64) * pitch;
        let s1 = s0 + half_w;
        let s2 = s0 + pitch - half_w;
        let s3 = s0 + pitch;
        let a = [p0[0] + ux * s0, p0[1] + uy * s0];
        let b = [p0[0] + ux * s1 + nx * amplitude, p0[1] + uy * s1 + ny * amplitude];
        let c = [p0[0] + ux * s2 + nx * amplitude, p0[1] + uy * s2 + ny * amplitude];
        let d = [p0[0] + ux * s3, p0[1] + uy * s3];
        pts.push(a);
        pts.push(b);
        pts.push(c);
        pts.push(d);
    }
    pts.push(p1);
    pts
}

fn polyline_len(pts: &[XY]) -> f64 {
    pts.windows(2)
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .sum()
}

fn drc_regressed(
    before: &crate::types::EngineDrcSummary,
    after: &crate::types::EngineDrcSummary,
) -> bool {
    after.clearance_violations > before.clearance_violations
        || after.edge_violations > before.edge_violations
        || after.dangling_count > before.dangling_count
        || after.unconnected_count > before.unconnected_count
}

/// Tune all detected differential pairs via serpentine length matching (ExactDRC-guarded).
pub fn apply_diff_length_match(
    board: &EngineBoardInput,
    tracks: &mut Vec<EngineTrack>,
    vias: &[EngineVia],
    tolerance_mil: f64,
    enabled: bool,
) -> DiffPairReport {
    let pairs = detect_diff_pairs(board, tolerance_mil);
    let mut report = DiffPairReport {
        pairs_found: pairs.len(),
        ..DiffPairReport::default()
    };
    if !enabled || pairs.is_empty() || tracks.is_empty() || tracks.len() > 600 {
        return report;
    }

    let drc_before = run_exact_drc(board, tracks, vias);

    for pair in &pairs {
        let lp = net_total_length_mil(tracks, &pair.net_p);
        let ln = net_total_length_mil(tracks, &pair.net_n);
        if lp <= 0.0 || ln <= 0.0 {
            continue;
        }
        let skew0 = (lp - ln).abs();
        report.skew_before_mil = report.skew_before_mil.max(skew0);
        if skew0 <= pair.tolerance_mil {
            report.skew_after_mil = report.skew_after_mil.max(skew0);
            continue;
        }

        let target_need = (skew0 - 0.5 * pair.tolerance_mil).min(MAX_TOTAL_ADD_MIL);
        let short_net = if lp < ln { &pair.net_p } else { &pair.net_n };

        // Pick the longest unlocked straight segment on the shorter branch.
        let mut best_seg: Option<(f64, usize, usize)> = None;
        for (ti, t) in tracks.iter().enumerate() {
            if t.locked || t.net != *short_net {
                continue;
            }
            for (si, w) in t.points.windows(2).enumerate() {
                let sl = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
                if sl >= MIN_STRAIGHT_MIL && (best_seg.is_none() || sl > best_seg.unwrap().0) {
                    best_seg = Some((sl, ti, si));
                }
            }
        }
        let Some((seg_len, ti, si)) = best_seg else {
            report.skew_after_mil = report.skew_after_mil.max(skew0);
            continue;
        };

        let p0 = tracks[ti].points[si];
        let p1 = tracks[ti].points[si + 1];
        let saved = tracks[ti].points.clone();
        // Score all geometry candidates purely mathematically (O(1), zero DRC calls),
        // then test only the closest candidates with ExactDRC (384x faster on large boards).
        let max_amp = MAX_SWING_MIL.min(seg_len * 0.45);
        let mut candidates: Vec<(f64, Vec<XY>, f64)> = Vec::new();
        for teeth in (1..=MAX_TEETH).rev() {
            for side in [1.0f64, -1.0f64] {
                for step in 1..=SWING_STEPS {
                    let amp = MIN_SWING_MIL
                        + (max_amp - MIN_SWING_MIL) * ((step as f64) / (SWING_STEPS as f64));
                    let meander = trombone_points(p0, p1, teeth, amp, side);
                    let added = polyline_len(&meander) - seg_len;
                    if added < MIN_ADD_MIL || added > MAX_TOTAL_ADD_MIL {
                        continue;
                    }
                    if added > skew0 + pair.tolerance_mil {
                        continue;
                    }
                    let err = (added - target_need).abs();
                    let mut cand_pts = Vec::with_capacity(saved.len() + meander.len());
                    cand_pts.extend_from_slice(&saved[..si]);
                    cand_pts.extend_from_slice(&meander);
                    cand_pts.extend_from_slice(&saved[(si + 2)..]);
                    candidates.push((err, cand_pts, added));
                }
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut best_candidate: Option<(f64, Vec<XY>, f64)> = None;
        for (err, cand_pts, added) in candidates.into_iter().take(8) {
            tracks[ti].points = cand_pts.clone();
            let drc_after = run_exact_drc(board, tracks, vias);
            if !drc_regressed(&drc_before, &drc_after) {
                best_candidate = Some((err, cand_pts, added));
                break;
            }
        }
        tracks[ti].points = saved.clone();

        if let Some((_err, pts, added)) = best_candidate {
            tracks[ti].points = pts;
            report.pairs_tuned += 1;
            report.meanders_added += 1;
            report.total_added_mil += added;
        } else {
            tracks[ti].points = saved;
            report.reverted = true;
        }

        let lp2 = net_total_length_mil(tracks, &pair.net_p);
        let ln2 = net_total_length_mil(tracks, &pair.net_n);
        report.skew_after_mil = report.skew_after_mil.max((lp2 - ln2).abs());
    }

    report
}
