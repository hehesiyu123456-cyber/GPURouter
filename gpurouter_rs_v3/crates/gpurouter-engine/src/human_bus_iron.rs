// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Signature post-route parallel bus ironing (default ON, strictly ExactDRC-guarded).
//!
//! Groups same-layer parallel non-differential, non-power bus members sharing a
//! common prefix (`bus_key`), straightens tiny jogs while preserving exact
//! start/end anchors, and equalizes lateral lane spacing toward uniform
//! `track_w + clearance` pitch via small rigid lateral shifts.

use std::collections::BTreeMap;

use crate::drc_referee::run_exact_drc;
use crate::fanout::diff_pair_partner_key;
use crate::human_width::{is_ground_name, is_power_name};
use crate::post_smooth::collapse_collinear;
use crate::types::{EngineBoardInput, EngineTrack, EngineVia, XY};

pub const MIN_GROUP_MEMBERS: usize = 3;
pub const MIN_SEG_LEN_MIL: f64 = 18.0;
pub const MAX_SEG_LEN_MIL: f64 = 2500.0;
pub const ANGLE_TOL_DEG: f64 = 12.0;
pub const MAX_SHIFT_MIL: f64 = 24.0;
pub const MAX_TARGET_GAP_MIL: f64 = 32.0;

#[derive(Debug, Clone)]
pub struct BusIronConfig {
    pub enabled: bool,
    pub min_group_members: usize,
    pub min_seg_len_mil: f64,
    pub max_shift_mil: f64,
    pub target_gap_mil: Option<f64>,
}

impl Default for BusIronConfig {
    fn default() -> Self {
        Self {
            enabled: true, // Signature feature: default ON
            min_group_members: MIN_GROUP_MEMBERS,
            min_seg_len_mil: MIN_SEG_LEN_MIL,
            max_shift_mil: MAX_SHIFT_MIL,
            target_gap_mil: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct BusIronReport {
    pub enabled: bool,
    pub groups_found: usize,
    pub chains_shifted: usize,
    pub jogs_collapsed: usize,
    pub spacing_stddev_before: f64,
    pub spacing_stddev_after: f64,
    pub corners_before: usize,
    pub corners_after: usize,
    pub reverted: bool,
}

/// Strip trailing digits to derive a bus group key (diff pairs & power/GND excluded).
pub fn bus_key(net: &str, known_nets: &[String]) -> Option<String> {
    if net.is_empty() {
        return None;
    }
    let up = net.to_ascii_uppercase();
    if is_ground_name(&up) || is_power_name(&up) {
        return None;
    }
    if diff_pair_partner_key(net, known_nets).is_some() {
        return None;
    }
    let trimmed = net.trim_end_matches(|c: char| c.is_ascii_digit());
    if trimmed.is_empty() || trimmed == net {
        return None;
    }
    Some(trimmed.to_owned())
}

fn seg_angle_deg(a: XY, b: XY) -> f64 {
    let ang = (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees().rem_euclid(180.0);
    ang
}

fn angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).abs().rem_euclid(180.0);
    d.min(180.0 - d)
}

fn nearest_cardinal_dir(ang: f64) -> f64 {
    [0.0f64, 45.0, 90.0, 135.0]
        .into_iter()
        .min_by(|a, b| angle_diff(ang, *a).total_cmp(&angle_diff(ang, *b)))
        .unwrap_or(0.0)
}

fn count_corners(tracks: &[EngineTrack]) -> usize {
    let mut c = 0usize;
    for t in tracks {
        for w in t.points.windows(3) {
            let dx1 = w[1][0] - w[0][0];
            let dy1 = w[1][1] - w[0][1];
            let dx2 = w[2][0] - w[1][0];
            let dy2 = w[2][1] - w[1][1];
            let n1 = dx1.hypot(dy1);
            let n2 = dx2.hypot(dy2);
            if n1 < 1e-6 || n2 < 1e-6 {
                continue;
            }
            let cross = (dx1 * dy2 - dy1 * dx2).abs();
            let dot = dx1 * dx2 + dy1 * dy2;
            if cross.atan2(dot).to_degrees() > 1.0 {
                c += 1;
            }
        }
    }
    c
}

fn stddev(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() as f64);
    var.sqrt()
}

fn compute_group_spacing_stddev(positions: &[f64]) -> f64 {
    if positions.len() < 3 {
        return 0.0;
    }
    let mut sorted = positions.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let gaps: Vec<f64> = sorted.windows(2).map(|w| w[1] - w[0]).collect();
    stddev(&gaps)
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

/// Apply parallel bus straightening and lane spacing equalization (strictly ExactDRC-guarded).
pub fn apply_bus_iron(
    board: &EngineBoardInput,
    tracks: &mut Vec<EngineTrack>,
    vias: &[EngineVia],
    cfg: &BusIronConfig,
) -> BusIronReport {
    let corners_before = count_corners(tracks);
    let mut report = BusIronReport {
        enabled: cfg.enabled,
        corners_before,
        corners_after: corners_before,
        ..BusIronReport::default()
    };
    if !cfg.enabled || tracks.is_empty() || tracks.len() > 350 {
        return report;
    }

    let drc_before = run_exact_drc(board, tracks, vias);
    let known_nets: Vec<String> = board.nets.iter().map(|n| n.name.clone()).collect();

    // 1. Collapse trivial collinear jogs on bus tracks first (ExactDRC-gated) so
    //    straight multi-vertex bus trunks become clean 2-point spans before lane equalization.
    for ti in 0..tracks.len() {
        if tracks[ti].locked || tracks[ti].points.len() < 3 {
            continue;
        }
        if bus_key(&tracks[ti].net, &known_nets).is_none() {
            continue;
        }
        let saved = tracks[ti].points.clone();
        let merged = collapse_collinear(&saved, 1e-3);
        if merged.len() < saved.len() {
            let delta = saved.len() - merged.len();
            tracks[ti].points = merged;
            let drc_after = run_exact_drc(board, tracks, vias);
            if drc_regressed(&drc_before, &drc_after) {
                tracks[ti].points = saved;
            } else {
                report.jogs_collapsed += delta;
            }
        }
    }

    // 2. Group unlocked straight-ish bus segments by (layer, bus_key, dominant_angle_bucket).
    #[derive(Clone)]
    struct BusMember {
        track_idx: usize,
        seg_idx: usize,
        dir_deg: f64,
        perp_pos: f64,
        width: f64,
        len: f64,
    }
    let mut groups: BTreeMap<(usize, String, i32), Vec<BusMember>> = BTreeMap::new();
    for (ti, t) in tracks.iter().enumerate() {
        if t.locked || t.points.len() < 2 {
            continue;
        }
        let Some(bk) = bus_key(&t.net, &known_nets) else {
            continue;
        };
        for (si, w) in t.points.windows(2).enumerate() {
            let len = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            if len < cfg.min_seg_len_mil || len > MAX_SEG_LEN_MIL {
                continue;
            }
            let ang = seg_angle_deg(w[0], w[1]);
            let dom = nearest_cardinal_dir(ang);
            if angle_diff(ang, dom) > ANGLE_TOL_DEG {
                continue;
            }
            let rad = dom.to_radians();
            let (ux, uy) = (rad.cos(), rad.sin());
            let (nx, ny) = (-uy, ux);
            let mid_x = 0.5 * (w[0][0] + w[1][0]);
            let mid_y = 0.5 * (w[0][1] + w[1][1]);
            let perp = mid_x * nx + mid_y * ny;
            groups
                .entry((t.layer, bk.clone(), dom.round() as i32))
                .or_default()
                .push(BusMember {
                    track_idx: ti,
                    seg_idx: si,
                    dir_deg: dom,
                    perp_pos: perp,
                    width: t.width,
                    len,
                });
        }
    }

    let mut std_before_all = Vec::new();
    let mut std_after_all = Vec::new();

    for (_key, members) in groups {
        // Keep the longest segment per distinct net inside this group.
        let mut best_by_net: BTreeMap<String, BusMember> = BTreeMap::new();
        for m in members {
            let net = tracks[m.track_idx].net.clone();
            match best_by_net.get(&net) {
                Some(prev) if prev.len >= m.len => {}
                _ => {
                    best_by_net.insert(net, m);
                }
            }
        }
        let mut unique: Vec<BusMember> = best_by_net.into_values().collect();
        unique.sort_by(|a, b| a.perp_pos.total_cmp(&b.perp_pos));
        if unique.len() < cfg.min_group_members {
            continue;
        }
        report.groups_found += 1;

        let positions: Vec<f64> = unique.iter().map(|m| m.perp_pos).collect();
        let sb = compute_group_spacing_stddev(&positions);
        std_before_all.push(sb);

        // Compute ideal centered equal-spacing target positions.
        let avg_w = unique.iter().map(|m| m.width).sum::<f64>() / (unique.len() as f64);
        let default_pitch = (avg_w + board.rules.clearance_track_track).min(MAX_TARGET_GAP_MIL);
        let raw_span = positions.last().unwrap() - positions[0];
        let natural_pitch = (raw_span / ((unique.len() - 1) as f64)).max(default_pitch);
        let target_pitch = cfg
            .target_gap_mil
            .unwrap_or(default_pitch.max(natural_pitch.min(MAX_TARGET_GAP_MIL)));
        let center = positions.iter().sum::<f64>() / (positions.len() as f64);
        let half_span = 0.5 * target_pitch * ((unique.len() - 1) as f64);

        let mut after_positions = positions.clone();
        for (rank, m) in unique.iter().enumerate() {
            let desired = (center - half_span) + (rank as f64) * target_pitch;
            let shift = (desired - m.perp_pos).clamp(-cfg.max_shift_mil, cfg.max_shift_mil);
            if shift.abs() < 0.25 {
                continue;
            }
            let rad = m.dir_deg.to_radians();
            let (nx, ny) = (-rad.sin(), rad.cos());

            let saved_pts = tracks[m.track_idx].points.clone();
            let n_pts = saved_pts.len();
            if n_pts == 2 {
                // Keep exact pad anchors by introducing clean lead-in/lead-out transitions around the ironed trunk.
                let a = saved_pts[0];
                let b = saved_pts[1];
                let ux = rad.cos();
                let uy = rad.sin();
                let len = (b[0] - a[0]).hypot(b[1] - a[1]);
                let stub = (shift.abs() + 2.0).min(len * 0.25);
                if stub < 1.0 {
                    continue;
                }
                let p1 = [a[0] + ux * stub + nx * shift, a[1] + uy * stub + ny * shift];
                let p2 = [b[0] - ux * stub + nx * shift, b[1] - uy * stub + ny * shift];
                tracks[m.track_idx].points = collapse_collinear(&[a, p1, p2, b], 1e-4);
            } else {
                // Interior trunk segment: shift its interior vertices laterally while keeping exact anchors.
                let i0 = m.seg_idx;
                let i1 = m.seg_idx + 1;
                if i0 == 0 || i1 + 1 >= n_pts {
                    continue;
                }
                let mut cand = saved_pts.clone();
                cand[i0][0] += nx * shift;
                cand[i0][1] += ny * shift;
                cand[i1][0] += nx * shift;
                cand[i1][1] += ny * shift;
                tracks[m.track_idx].points = collapse_collinear(&cand, 1e-4);
            }

            let drc_after = run_exact_drc(board, tracks, vias);
            if drc_regressed(&drc_before, &drc_after) {
                tracks[m.track_idx].points = saved_pts;
                report.reverted = true;
            } else {
                after_positions[rank] = m.perp_pos + shift;
                report.chains_shifted += 1;
            }
        }
        std_after_all.push(compute_group_spacing_stddev(&after_positions));
    }

    if !std_before_all.is_empty() {
        report.spacing_stddev_before =
            std_before_all.iter().sum::<f64>() / (std_before_all.len() as f64);
        report.spacing_stddev_after =
            std_after_all.iter().sum::<f64>() / (std_after_all.len() as f64);
    }
    report.corners_after = count_corners(tracks);
    report
}
