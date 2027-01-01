// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Net routing ordering: decoupling priority, diff pairs, power/plane weights.

use std::collections::{BTreeMap, BTreeSet};

use crate::fanout::diff_pair_partner_key;
use crate::human_width::{is_ground_name, is_power_name};
use crate::types::{EngineBoardInput, PreferredDir};

pub const DECAP_PRIORITY: i32 = 100;
pub const DECAP_VIA_COST_MULT: f32 = 0.35;
pub const DIFF_PRIORITY: i32 = 90;
pub const POWER_PRIORITY: i32 = 80;
pub const DEFAULT_CHAIN_HOPS: usize = 3;

#[derive(Debug, Clone, Default)]
pub struct RoutingOrderPlan {
    pub ordered_nets: Vec<String>,
    pub decap_nets: BTreeSet<String>,
    pub diff_nets: BTreeSet<String>,
    pub power_nets: BTreeSet<String>,
    pub via_cost_mult_by_net: BTreeMap<String, f32>,
    pub preferred_layer_bias: Vec<PreferredDir>,
}

/// Build a deterministic routing order prioritizing decoupling loops, diff pairs, and power rails.
pub fn plan_routing_order(board: &EngineBoardInput) -> RoutingOrderPlan {
    let known_names: Vec<String> = board.nets.iter().map(|n| n.name.clone()).collect();
    let mut decap_nets = BTreeSet::new();
    let mut diff_nets = BTreeSet::new();
    let mut power_nets = BTreeSet::new();
    let mut via_cost_mult_by_net = BTreeMap::new();

    // Detect decoupling nets: nets containing both a capacitor pad (`C*`) and IC pad (`U*`/`Q*`).
    let mut cap_nets = BTreeSet::new();
    let mut ic_nets = BTreeSet::new();
    for pad in &board.pads {
        let up = pad.id.to_ascii_uppercase();
        if up.starts_with('C') {
            cap_nets.insert(pad.net.clone());
        } else if up.starts_with('U') || up.starts_with('Q') {
            ic_nets.insert(pad.net.clone());
        }
    }

    let mut scored: Vec<(i32, String)> = Vec::with_capacity(board.nets.len());
    for net in &board.nets {
        let upper = net.name.to_ascii_uppercase();
        let is_power = net.is_power || is_power_name(&upper) || is_ground_name(&upper);
        let is_diff =
            net.is_diff_pair || diff_pair_partner_key(&net.name, &known_names).is_some();
        let is_decap = is_power && cap_nets.contains(&net.name) && ic_nets.contains(&net.name);

        let mut prio = net.priority;
        if is_decap {
            decap_nets.insert(net.name.clone());
            prio = prio.max(DECAP_PRIORITY);
            via_cost_mult_by_net.insert(net.name.clone(), DECAP_VIA_COST_MULT);
        } else if is_diff {
            diff_nets.insert(net.name.clone());
            prio = prio.max(DIFF_PRIORITY);
            via_cost_mult_by_net.insert(net.name.clone(), 1.5);
        } else if is_power {
            power_nets.insert(net.name.clone());
            prio = prio.max(POWER_PRIORITY);
            via_cost_mult_by_net.insert(net.name.clone(), 0.75);
        } else {
            via_cost_mult_by_net.insert(net.name.clone(), 1.0);
        }
        scored.push((prio, net.name.clone()));
    }

    // Highest priority first; ties broken deterministically by net name.
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let preferred_layer_bias = board.layers.iter().map(|l| l.preferred_dir).collect();

    RoutingOrderPlan {
        ordered_nets: scored.into_iter().map(|(_, n)| n).collect(),
        decap_nets,
        diff_nets,
        power_nets,
        via_cost_mult_by_net,
        preferred_layer_bias,
    }
}

/// Apply computed priority order back onto a cloned board for PathFinder consumption.
pub fn apply_routing_order(board: &EngineBoardInput, plan: &RoutingOrderPlan) -> EngineBoardInput {
    let mut out = board.clone();
    let total = plan.ordered_nets.len() as i32;
    let rank: BTreeMap<&str, i32> = plan
        .ordered_nets
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), total - (i as i32)))
        .collect();
    for net in &mut out.nets {
        if let Some(&r) = rank.get(net.name.as_str()) {
            net.priority = net.priority.max(r);
        }
    }
    out
}
