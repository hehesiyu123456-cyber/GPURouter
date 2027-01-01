// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! IPC-2152 tiered trace width grading and generic adaptive width relaxation.

use std::collections::{BTreeMap, BTreeSet};

use crate::drc_referee::run_exact_drc;
use crate::types::{EngineBoardInput, EngineNet, EngineTrack, EngineVia};

pub const DEFAULT_MAX_RELAX_ROUNDS: usize = 4;
pub const RELAX_STEP_FRACTION: f64 = 0.50;
pub const MIN_WIDENED_MIL: f64 = 0.5;
pub const POWER_TRUNK_THRESHOLD_MIL: f64 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetWidthClass {
    PowerTrunk,
    PowerBranch,
    Ground,
    Differential,
    Signal,
}

#[derive(Debug, Clone)]
pub struct WidthProfile {
    pub power_trunk_mil: f64,
    pub power_branch_mil: f64,
    pub ground_mil: f64,
    pub signal_mil: f64,
    pub differential_mil: f64,
}

impl Default for WidthProfile {
    fn default() -> Self {
        Self {
            power_trunk_mil: 16.0,
            power_branch_mil: 10.0,
            ground_mil: 12.0,
            signal_mil: 6.0,
            differential_mil: 5.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct HumanWidthReport {
    pub applied: bool,
    pub nets_changed: usize,
    pub segments_changed: usize,
    pub nets_reverted: usize,
    pub reverted_all: bool,
}

#[derive(Debug, Clone)]
pub struct AdaptiveRelaxConfig {
    pub enabled: bool,
    pub max_rounds: usize,
    pub relax_step: f64,
}

impl Default for AdaptiveRelaxConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_rounds: DEFAULT_MAX_RELAX_ROUNDS,
            relax_step: RELAX_STEP_FRACTION,
        }
    }
}

/// Compute minimum IPC-2152 trace width in mils for given current, copper weight, and temp rise.
///
/// Uses `I = k * dT^0.44 * A^0.725` with `k = 0.048` (external) or `0.024` (internal),
/// area `A` in sq mils, and `1 oz` copper = `1.378 mil`.
pub fn ipc2152_width_mil(
    current_amps: f64,
    copper_oz: f64,
    temp_rise_c: f64,
    external_layer: bool,
) -> f64 {
    if current_amps <= 0.0 {
        return 6.0;
    }
    let oz = copper_oz.max(0.5);
    let dt = temp_rise_c.max(1.0);
    let k = if external_layer { 0.048 } else { 0.024 };
    let area_sq_mil = (current_amps / (k * dt.powf(0.44))).powf(1.0 / 0.725);
    let thickness_mil = oz * 1.378;
    (area_sq_mil / thickness_mil).max(4.0)
}

/// Classify a net name / flags into a width ladder tier.
pub fn classify_net_width(net: &EngineNet) -> NetWidthClass {
    let upper = net.name.to_ascii_uppercase();
    if is_ground_name(&upper) {
        return NetWidthClass::Ground;
    }
    if net.is_power || is_power_name(&upper) {
        return if net.width_mil >= POWER_TRUNK_THRESHOLD_MIL {
            NetWidthClass::PowerTrunk
        } else {
            NetWidthClass::PowerBranch
        };
    }
    if net.is_diff_pair || upper.ends_with("_P") || upper.ends_with("_N") {
        return NetWidthClass::Differential;
    }
    NetWidthClass::Signal
}

pub fn is_ground_name(upper: &str) -> bool {
    upper == "GND"
        || upper == "VSS"
        || upper == "AGND"
        || upper == "DGND"
        || upper == "PGND"
        || upper.starts_with("GND_")
        || upper.ends_with("_GND")
}

pub fn is_power_name(upper: &str) -> bool {
    ["VCC", "VDD", "VIN", "AVDD", "DVDD", "VBAT", "VPP", "VDDA", "VCCA", "VDDIO", "VCCIO", "+3V3", "+5V", "+12V"]
        .iter()
        .any(|tok| upper.contains(tok))
}

/// Assign IPC-2152 tiered widths onto a cloned `EngineBoardInput` before routing.
pub fn grade_board_net_widths(
    board: &EngineBoardInput,
    profile: &WidthProfile,
) -> EngineBoardInput {
    let mut out = board.clone();
    let floor = board.rules.default_track_width.max(4.0);
    for net in &mut out.nets {
        let target = match classify_net_width(net) {
            NetWidthClass::PowerTrunk => profile.power_trunk_mil,
            NetWidthClass::PowerBranch => profile.power_branch_mil,
            NetWidthClass::Ground => profile.ground_mil,
            NetWidthClass::Differential => profile.differential_mil,
            NetWidthClass::Signal => profile.signal_mil,
        };
        if net.width_mil <= 0.0 {
            net.width_mil = target.max(floor);
        }
    }
    out
}

/// Nominal floor width for adaptive relaxation (power nets keep higher nominal floor).
pub fn nominal_width_for_net(board: &EngineBoardInput, net: &EngineNet) -> f64 {
    let fine = board.rules.clearance_pad_track <= 4.5;
    let base = if fine {
        4.0
    } else {
        board.rules.default_track_width.min(6.0).max(4.0)
    };
    let upper = net.name.to_ascii_uppercase();
    if net.is_power || is_power_name(&upper) || is_ground_name(&upper) {
        if fine {
            5.0
        } else {
            board.rules.default_track_width.min(8.0).max(6.0)
        }
    } else {
        base
    }
}

/// Step widened blocked nets one notch back toward their nominal width floor.
/// Returns `true` if at least one net width was actually reduced.
pub fn relax_blocked_net_widths(
    board: &mut EngineBoardInput,
    blocked_nets: &BTreeSet<String>,
    relax_step: f64,
) -> bool {
    let step = relax_step.clamp(0.1, 1.0);
    let mut changed = false;
    let base_rules = board.clone();
    for (idx, net) in board.nets.iter_mut().enumerate() {
        if !blocked_nets.contains(&net.name) {
            continue;
        }
        let nominal = nominal_width_for_net(&base_rules, &base_rules.nets[idx]);
        if net.width_mil > nominal + MIN_WIDENED_MIL {
            let next_w = (net.width_mil - (net.width_mil - nominal) * step).max(nominal);
            if next_w < net.width_mil - 1e-4 {
                net.width_mil = next_w;
                changed = true;
            }
        }
    }
    changed
}

/// Apply post-route width regularization with ExactDRC per-net rollback.
pub fn apply_human_width(
    board: &EngineBoardInput,
    tracks: &mut Vec<EngineTrack>,
    vias: &[EngineVia],
    profile: &WidthProfile,
    enabled: bool,
) -> HumanWidthReport {
    let mut report = HumanWidthReport::default();
    if !enabled || tracks.is_empty() {
        return report;
    }

    let drc_before = run_exact_drc(board, tracks, vias);
    let net_map: BTreeMap<&str, &EngineNet> =
        board.nets.iter().map(|n| (n.name.as_str(), n)).collect();
    let saved = tracks.clone();

    let mut plan_by_net: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, seg) in tracks.iter_mut().enumerate() {
        if seg.locked {
            continue;
        }
        let target = if let Some(net) = net_map.get(seg.net.as_str()) {
            match classify_net_width(net) {
                NetWidthClass::PowerTrunk => profile.power_trunk_mil,
                NetWidthClass::PowerBranch => profile.power_branch_mil,
                NetWidthClass::Ground => profile.ground_mil,
                NetWidthClass::Differential => profile.differential_mil,
                NetWidthClass::Signal => profile.signal_mil,
            }
        } else {
            continue;
        };
        if (seg.width - target).abs() > 1e-4 {
            seg.width = target;
            plan_by_net.entry(seg.net.clone()).or_default().push(i);
        }
    }

    if plan_by_net.is_empty() {
        return report;
    }

    let drc_after = run_exact_drc(board, tracks, vias);
    if regressed(&drc_before, &drc_after) {
        let mut bad_nets = BTreeSet::new();
        for v in &drc_after.violations {
            if !v.net_a.is_empty() {
                bad_nets.insert(v.net_a.clone());
            }
            if !v.net_b.is_empty() {
                bad_nets.insert(v.net_b.clone());
            }
        }
        for net_name in &bad_nets {
            if let Some(indices) = plan_by_net.get(net_name) {
                for &i in indices {
                    tracks[i] = saved[i].clone();
                }
                report.nets_reverted += 1;
            }
        }
        let drc_check = run_exact_drc(board, tracks, vias);
        if regressed(&drc_before, &drc_check) {
            *tracks = saved;
            report.reverted_all = true;
            return report;
        }
    }

    let mut changed_nets = BTreeSet::new();
    for i in 0..tracks.len() {
        if (tracks[i].width - saved[i].width).abs() > 1e-4 {
            report.segments_changed += 1;
            changed_nets.insert(tracks[i].net.clone());
        }
    }
    report.nets_changed = changed_nets.len();
    report.applied = report.segments_changed > 0;
    report
}

fn regressed(
    before: &crate::types::EngineDrcSummary,
    after: &crate::types::EngineDrcSummary,
) -> bool {
    after.clearance_violations > before.clearance_violations
        || after.edge_violations > before.edge_violations
        || after.dangling_count > before.dangling_count
        || after.unconnected_count > before.unconnected_count
}
