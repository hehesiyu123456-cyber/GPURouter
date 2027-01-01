// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Design rules, IPC-2152 / IPC-2221B current-carrying trace width,
// differential pairs, manual locking and 32-layer masks (u32).

use std::collections::BTreeMap;

use crate::ir::{Board, DiffPair, GlobalDesignRules};

/// 32-layer bitmask (one bit per copper layer index 0..31).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerMask(pub u32);

impl LayerMask {
    pub const ALL: LayerMask = LayerMask(0xFFFF_FFFF);
    pub const NONE: LayerMask = LayerMask(0);

    pub fn from_layer(idx: usize) -> Self {
        if idx < 32 {
            LayerMask(1u32 << idx)
        } else {
            LayerMask::NONE
        }
    }

    pub fn from_layers<I: IntoIterator<Item = usize>>(layers: I) -> Self {
        let mut m = 0u32;
        for idx in layers {
            if idx < 32 {
                m |= 1u32 << idx;
            }
        }
        LayerMask(m)
    }

    pub fn contains(self, idx: usize) -> bool {
        idx < 32 && (self.0 & (1u32 << idx)) != 0
    }

    pub fn insert(&mut self, idx: usize) {
        if idx < 32 {
            self.0 |= 1u32 << idx;
        }
    }

    pub fn remove(&mut self, idx: usize) {
        if idx < 32 {
            self.0 &= !(1u32 << idx);
        }
    }

    pub fn union(self, other: LayerMask) -> LayerMask {
        LayerMask(self.0 | other.0)
    }

    pub fn intersect(self, other: LayerMask) -> LayerMask {
        LayerMask(self.0 & other.0)
    }

    pub fn without(self, other: LayerMask) -> LayerMask {
        LayerMask(self.0 & !other.0)
    }

    pub fn count(self) -> u32 {
        self.0.count_ones()
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn for_num_layers(num_layers: usize) -> Self {
        let n = num_layers.min(32);
        LayerMask(if n == 32 { u32::MAX } else { (1u32 << n) - 1 })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum NetRole {
    Signal,
    Power,
    Ground,
    DiffPair,
    Clock,
    Analog,
    AnalogSensitive,
    SwitchNode,
    HighSpeed,
}

impl NetRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            NetRole::Signal => "signal",
            NetRole::Power => "power",
            NetRole::Ground => "ground",
            NetRole::DiffPair => "diff_pair",
            NetRole::Clock => "clock",
            NetRole::Analog => "analog",
            NetRole::AnalogSensitive => "analog_sensitive",
            NetRole::SwitchNode => "switch_node",
            NetRole::HighSpeed => "high_speed",
        }
    }

    pub fn is_power_like(&self) -> bool {
        matches!(self, NetRole::Power | NetRole::Ground)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NetConstraint {
    pub net: String,
    pub role: NetRole,
    pub min_width_mil: f64,
    pub target_width_mil: f64,
    pub clearance_mil: f64,
    pub allowed_layers: LayerMask,
    pub preferred_layers: LayerMask,
    pub diff_partner: String,
    pub diff_gap_mil: f64,
    pub length_tolerance_mil: f64,
    pub max_vias: usize,
    pub locked: bool,
    pub skip: bool,
    pub repel_from_roles: Vec<String>,
}

impl NetConstraint {
    pub fn new(net: &str, rules: &GlobalDesignRules, num_layers: usize) -> Self {
        Self {
            net: net.to_string(),
            role: NetRole::Signal,
            min_width_mil: rules.track_width_min,
            target_width_mil: rules.track_width_default,
            clearance_mil: rules.clearance_track_track,
            allowed_layers: LayerMask::for_num_layers(num_layers),
            preferred_layers: LayerMask::for_num_layers(num_layers),
            diff_partner: String::new(),
            diff_gap_mil: 0.0,
            length_tolerance_mil: 0.0,
            max_vias: usize::MAX,
            locked: false,
            skip: false,
            repel_from_roles: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RuleSet {
    pub rules: GlobalDesignRules,
    pub net_constraints: BTreeMap<String, NetConstraint>,
    pub diff_pairs: Vec<DiffPair>,
    pub disabled_layers: LayerMask,
    pub layer_directions: BTreeMap<String, String>,
    pub net_widths_mil: BTreeMap<String, f64>,
    pub net_skip: Vec<String>,
    pub manual_locked_nets: Vec<String>,
}

impl RuleSet {
    pub fn from_board(board: &Board) -> Self {
        let mut rs = RuleSet {
            rules: board.rules.clone(),
            disabled_layers: LayerMask::NONE,
            ..Default::default()
        };
        for net in board.nets.keys() {
            rs.net_constraints.insert(
                net.clone(),
                NetConstraint::new(net, &board.rules, board.num_layers()),
            );
        }
        rs.diff_pairs = board.diff_pairs.clone();
        for dp in &rs.diff_pairs {
            if let Some(a) = rs.net_constraints.get_mut(&dp.net_p) {
                a.role = NetRole::DiffPair;
                a.diff_partner = dp.net_n.clone();
                a.diff_gap_mil = dp.gap_mil;
                a.length_tolerance_mil = dp.length_tolerance_mil;
                a.target_width_mil = dp.target_width_mil.max(a.target_width_mil);
            }
            if let Some(b) = rs.net_constraints.get_mut(&dp.net_n) {
                b.role = NetRole::DiffPair;
                b.diff_partner = dp.net_p.clone();
                b.diff_gap_mil = dp.gap_mil;
                b.length_tolerance_mil = dp.length_tolerance_mil;
                b.target_width_mil = dp.target_width_mil.max(b.target_width_mil);
            }
        }
        rs
    }

    pub fn apply_manual_locks(&mut self, locked_nets: &[String]) {
        for name in locked_nets {
            if let Some(nc) = self.net_constraints.get_mut(name) {
                nc.locked = true;
            }
        }
        self.manual_locked_nets = locked_nets.to_vec();
    }

    pub fn set_disabled_layers(&mut self, mask: LayerMask) {
        self.disabled_layers = mask;
        for nc in self.net_constraints.values_mut() {
            nc.allowed_layers = nc.allowed_layers.without(mask);
        }
    }

    pub fn set_layer_direction(&mut self, layer: usize, direction: &str) {
        let name = format!("L{}", layer);
        self.layer_directions.insert(name, direction.to_string());
    }

    pub fn set_net_width(&mut self, net: &str, width_mil: f64) {
        self.net_widths_mil.insert(net.to_string(), width_mil);
        if let Some(nc) = self.net_constraints.get_mut(net) {
            nc.target_width_mil = width_mil;
            nc.min_width_mil = nc.min_width_mil.min(width_mil);
        }
    }

    pub fn set_diff_pair(&mut self, p: &str, n: &str, gap_mil: f64, width_mil: f64) {
        let dp = DiffPair {
            net_p: p.to_string(),
            net_n: n.to_string(),
            gap_mil,
            target_width_mil: width_mil,
            length_tolerance_mil: 0.0,
        };
        if !self.diff_pairs.contains(&dp) {
            self.diff_pairs.push(dp);
        }
        for (a, b) in [(p, n), (n, p)] {
            if let Some(nc) = self.net_constraints.get_mut(a) {
                nc.role = NetRole::DiffPair;
                nc.diff_partner = b.to_string();
                nc.diff_gap_mil = gap_mil;
                nc.target_width_mil = width_mil;
            }
        }
    }

    /// Infer differential partners from net names (`_P`/`_N`, `+`/`-`, `_DP`/`_DN`).
    pub fn infer_diff_pairs(&mut self) {
        let names: Vec<String> = self.net_constraints.keys().cloned().collect();
        let upper: BTreeMap<String, String> = names
            .iter()
            .map(|n| (n.to_ascii_uppercase(), n.clone()))
            .collect();
        for name in &names {
            if self
                .net_constraints
                .get(name)
                .map(|nc| !nc.diff_partner.is_empty())
                .unwrap_or(false)
            {
                continue;
            }
            let up = name.to_ascii_uppercase();
            let mate = if let Some(s) = up.strip_suffix('+') {
                upper.get(&format!("{}-", s)).cloned()
            } else if let Some(s) = up.strip_suffix('-') {
                upper.get(&format!("{}+", s)).cloned()
            } else if let Some(s) = up.strip_suffix("_P") {
                upper.get(&format!("{}_N", s)).cloned()
            } else if let Some(s) = up.strip_suffix("_N") {
                upper.get(&format!("{}_P", s)).cloned()
            } else if let Some(s) = up.strip_suffix("_DP") {
                upper.get(&format!("{}_DN", s)).cloned()
            } else if let Some(s) = up.strip_suffix("_DN") {
                upper.get(&format!("{}_DP", s)).cloned()
            } else {
                None
            };
            if let Some(mate) = mate {
                if mate != *name {
                    self.set_diff_pair(name, &mate, 8.0, self.rules.track_width_default);
                }
            }
        }
    }
}

/// IPC-2221B / IPC-2152 external-layer current carrying equation:
/// `I = k * dT^0.44 * Area^0.725`, k = 0.048 (external), 0.024 (internal).
pub fn ipc2152_trace_width_mil(
    current_amp: f64,
    temp_rise_c: f64,
    copper_oz: f64,
    is_internal: bool,
) -> f64 {
    if current_amp <= 0.0 {
        return 0.0;
    }
    let dt = temp_rise_c.max(1.0);
    let k = if is_internal { 0.024 } else { 0.048 };
    let area_mil2 = (current_amp / (k * dt.powf(0.44))).powf(1.0 / 0.725);
    let thickness_mil = (copper_oz * 1.378).max(0.1);
    area_mil2 / thickness_mil
}

/// Minimum trace width (mil) to keep DC IR drop <= max_drop_v.
pub fn voltage_drop_width_mil(
    current_amp: f64,
    est_length_mil: f64,
    max_drop_v: f64,
    copper_oz: f64,
    ambient_c: f64,
) -> f64 {
    if current_amp <= 0.0 || est_length_mil <= 0.0 || max_drop_v <= 0.0 {
        return 0.0;
    }
    const COPPER_RHO_OHM_M: f64 = 1.68e-8;
    const COPPER_TEMPCO: f64 = 0.00393;
    let max_r = max_drop_v / current_amp;
    let rho_t = COPPER_RHO_OHM_M * (1.0 + COPPER_TEMPCO * (ambient_c - 20.0));
    let thickness_m = (copper_oz * 1.378).max(0.1) * 0.0000254;
    let length_m = est_length_mil * 0.0000254;
    let width_m = (rho_t * length_m) / (max_r * thickness_m);
    width_m / 0.0000254
}

/// Outer-layer microstrip width (mil) for target characteristic impedance (IPC-2141).
pub fn microstrip_width_for_z0(
    target_z0: f64,
    dielectric_mil: f64,
    er: f64,
    copper_oz: f64,
) -> f64 {
    let t = copper_oz * 1.378;
    let h = dielectric_mil.max(1.0);
    let (mut lo, mut hi) = (2.0f64, 200.0f64);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let z = (87.0 / (er + 1.41).sqrt()) * ((5.98 * h) / (0.8 * mid + t)).ln();
        if z > target_z0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Conservative single via barrel current capacity (A), IPC-2221 internal k=0.024.
pub fn single_via_current_amp(drill_mil: f64, plating_mil: f64, temp_rise_c: f64) -> f64 {
    let mean_d = (drill_mil - plating_mil).max(1.0);
    let barrel_area = std::f64::consts::PI * mean_d * plating_mil;
    0.024 * temp_rise_c.max(1.0).powf(0.44) * barrel_area.powf(0.725)
}

/// Parallel via count required for a given current.
pub fn parallel_vias_for_current(current_amp: f64, drill_mil: f64, plating_mil: f64, dt: f64) -> usize {
    let cap = single_via_current_amp(drill_mil, plating_mil, dt);
    if cap <= 0.0 {
        return 1;
    }
    (current_amp / cap).ceil().max(1.0) as usize
}

/// Apply IPC-2152 width sizing to power/ground nets in a `RuleSet`.
pub fn apply_ipc_widths(rs: &mut RuleSet, copper_oz: f64, temp_rise_c: f64, net_currents: &BTreeMap<String, f64>) {
    for (net, current) in net_currents {
        if let Some(nc) = rs.net_constraints.get_mut(net) {
            if !nc.role.is_power_like() {
                continue;
            }
            let w = ipc2152_trace_width_mil(*current, temp_rise_c, copper_oz, false);
            if w > nc.target_width_mil {
                nc.target_width_mil = w;
            }
            rs.net_widths_mil.insert(net.clone(), nc.target_width_mil);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_mask_32() {
        assert_eq!(LayerMask::for_num_layers(32), LayerMask::ALL);
        assert_eq!(LayerMask::for_num_layers(1).count(), 1);
        let mut m = LayerMask::NONE;
        m.insert(31);
        assert!(m.contains(31));
        assert!(!m.contains(32));
    }

    #[test]
    fn ipc_width_monotonic() {
        let w1 = ipc2152_trace_width_mil(1.0, 10.0, 1.0, false);
        let w2 = ipc2152_trace_width_mil(2.0, 10.0, 1.0, false);
        let wi = ipc2152_trace_width_mil(1.0, 10.0, 1.0, true);
        assert!(w2 > w1 && wi > w1);
    }

    #[test]
    fn diff_pair_inference() {
        let mut b = Board::new("T");
        b.nets.insert("USB_D+".into(), vec![]);
        b.nets.insert("USB_D-".into(), vec![]);
        let mut rs = RuleSet::from_board(&b);
        rs.infer_diff_pairs();
        assert!(!rs.diff_pairs.is_empty());
        assert!(rs.net_constraints["USB_D+"].locked == false);
    }
}
