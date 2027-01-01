// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Engine-side guide bridge (`guide_bridge.rs`).
//!
//! Carries guide document / corridor matches from `gpurouter-core` into the
//! engine's `EngineRouteConfig` via a lightweight, dependency-free adapter,
//! builds the two-pass soft-potential history deltas and computes corridor
//! fitness metrics. `None` on every non-guided run => byte-identical v2.4.1 GA.

use std::collections::{BTreeMap, HashMap};

use gpurouter_core::{GuideDocument, GuideField, GuideFitness, GuideNetRef, DEFAULT_ALPHA};

use crate::types::{EngineBoardInput, EngineRouteConfig, EngineRouteResult};

/// Guide inputs handed to `run_pipeline` / `EngineRouteConfig`.
#[derive(Debug, Clone)]
pub struct GuideBridgeConfig {
    pub document: GuideDocument,
    pub corridors: Vec<gpurouter_core::GuideCorridor>,
    pub matches: Vec<gpurouter_core::CorridorMatch>,
    pub nets: Vec<GuideNetRef>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GuideFitnessSummary {
    pub matched_nets: usize,
    pub guided_nets: Vec<String>,
    pub corridor_ratio: f64,
    pub auto_forked_nets: usize,
}

/// Build `GuideNetRef` views from an `EngineBoardInput` (coordinates in mils).
pub fn engine_net_refs(board: &EngineBoardInput) -> Vec<GuideNetRef> {
    let pad_comp: HashMap<&str, String> = board
        .pads
        .iter()
        .map(|p| (p.id.as_str(), format!("COMP_{}", p.component_id)))
        .collect();
    board
        .nets
        .iter()
        .map(|n| GuideNetRef {
            name: n.name.clone(),
            pads: n
                .pad_ids
                .iter()
                .filter_map(|pid| {
                    let p = board.pads.iter().find(|x| x.id == *pid)?;
                    let comp = pad_comp.get(pid.as_str()).cloned().unwrap_or_default();
                    Some((p.x, p.y, comp))
                })
                .collect(),
        })
        .collect()
}

/// Populate guide fields on `EngineRouteConfig` from the bridge config and grid geometry.
pub fn apply_bridge_config(
    cfg: &mut EngineRouteConfig,
    bridge: &GuideBridgeConfig,
    origin_x: f64,
    origin_y: f64,
    pitch: f64,
    nx: usize,
    ny: usize,
    nl: usize,
) -> GuideField {
    let field = GuideField::build(
        &bridge.document,
        &bridge.matches,
        &bridge.nets,
        origin_x,
        origin_y,
        pitch,
        nx,
        ny,
    );
    let guided_nets = field.guided_nets.clone();
    let corridor_by_net: BTreeMap<String, usize> = bridge
        .matches
        .iter()
        .map(|m| (m.net.clone(), m.corridor_idx))
        .collect();

    // Build two-pass soft-potential deltas:
    // - Pass 1: guided nets get their corridor soft potential; unguided nets get
    //   `unguided_corridor_reserve` soft avoidance.
    // - Pass 2 (Pass B): guided potential maintained, unguided reserve -> 0.
    let mut pass1 = vec![0.0f32; nx * ny];
    let mut pass2 = vec![0.0f32; nx * ny];
    for gy in 0..ny {
        for gx in 0..nx {
            let idx = gy * nx + gx;
            let mut max_guided = 0.0f32;
            let mut max_reserve = 0.0f32;
            let wx = origin_x + (gx as f64) * pitch;
            let wy = origin_y + (gy as f64) * pitch;
            for m in &bridge.matches {
                let poly = field.polylines_mil.get(m.corridor_idx).map(|v| v.as_slice()).unwrap_or(&[]);
                let (d, _) = gpurouter_core::dist_to_polyline(wx, wy, poly);
                let r = field.release_radius_mil.get(m.corridor_idx).copied().unwrap_or(39.37);
                let lane = field.lane_offsets.get(&m.net).copied().unwrap_or(0.0);
                let cap = field.cost_cap.get(m.corridor_idx).copied().unwrap_or(1.8);
                let eff = (d - lane.abs()).abs();
                if d.is_finite() && eff < r {
                    let c = (cap as f64 * (1.0 - eff / r).powi(2)).clamp(0.0, cap as f64) as f32;
                    if c > max_guided {
                        max_guided = c;
                    }
                }
            }
            let reserve = field.cell_cost("", None, gx, gy, [wx, wy], 1.0);
            if reserve > max_reserve {
                max_reserve = reserve;
            }
            pass1[idx] = max_guided.max(max_reserve);
            pass2[idx] = max_guided;
        }
    }
    let _ = (guided_nets.len(), corridor_by_net.len(), nl);
    cfg.guide_pass_deltas = Some(vec![pass1, pass2]);
    // Shared 2D guide field for `DirectionalV24` GPU kernel (never replicated per net).
    let layer_mask = if nl >= 32 { i32::MAX } else { (1i32 << nl) - 1 };
    let mut target_s_by_net = BTreeMap::new();
    for m in &bridge.matches {
        let nr = bridge.nets.iter().find(|n| n.name == m.net);
        let ts = nr.map(|n| n.pads.iter().map(|p| {
            let poly = field.polylines_mil.get(m.corridor_idx).map(|v| v.as_slice()).unwrap_or(&[]);
            gpurouter_core::dist_to_polyline(p.0, p.1, poly).1
        }).fold(0.0f64, f64::max)).unwrap_or(1.0) as f32;
        target_s_by_net.insert(m.net.clone(), ts);
    }
    cfg.gpu_guide_field = Some(GpuGuideField {
        sdf: field.sdf.clone(),
        s_param: field.s_param.clone(),
        tan_dir: field.tan_dir.clone(),
        release_r: field.release_radius_mil.first().copied().unwrap_or(39.37) as f32,
        alpha: DEFAULT_ALPHA as f32,
        beta: 0.35,
        layer_mask,
        corridor_by_net,
        lane_offsets: field.lane_offsets.clone(),
        target_s_by_net,
        preferred_layers: field.preferred_layers.clone(),
        corridor_strength: bridge.corridors.iter().map(|c| c.strength as f32).collect(),
    });
    cfg.guided_nets = field.guided_nets.clone();
    cfg.selected_nets = bridge.document.selected_nets.clone();
    cfg.guided_only = bridge.document.scope == gpurouter_core::GuideScope::GuidedOnly;
    cfg.guided_net_corridor = bridge
        .matches
        .iter()
        .map(|m| (m.net.clone(), m.corridor_idx))
        .collect();
    cfg.guide_preferred_layers = bridge
        .corridors
        .iter()
        .map(|c| c.preferred_layers.clone())
        .collect();
    field
}

/// Compute guide fitness summary from the routed result.
pub fn compute_fitness(
    field: &GuideField,
    matches: &[gpurouter_core::CorridorMatch],
    result: &EngineRouteResult,
) -> GuideFitnessSummary {
    let net_corridor_map: BTreeMap<String, usize> = matches
        .iter()
        .map(|m| (m.net.clone(), m.corridor_idx))
        .collect();
    let mut pts = Vec::new();
    for t in &result.tracks {
        if net_corridor_map.contains_key(&t.net) {
            pts.extend_from_slice(&t.points);
        }
    }
    let fitness: GuideFitness = field.fitness(&pts, &net_corridor_map);
    GuideFitnessSummary {
        matched_nets: fitness.matched_nets,
        guided_nets: field.guided_nets.clone(),
        corridor_ratio: fitness.corridor_ratio,
        auto_forked_nets: fitness.auto_forked_nets,
    }
}

/// Shared 2D guide tensors uploaded once to the directional GPU kernel.
#[derive(Debug, Clone)]
pub struct GpuGuideField {
    pub sdf: Vec<f32>,
    pub s_param: Vec<f32>,
    pub tan_dir: Vec<[f32; 2]>,
    pub release_r: f32,
    pub alpha: f32,
    pub beta: f32,
    pub layer_mask: i32,
    pub corridor_by_net: BTreeMap<String, usize>,
    pub lane_offsets: BTreeMap<String, f64>,
    pub target_s_by_net: BTreeMap<String, f32>,
    pub preferred_layers: Vec<Vec<usize>>,
    pub corridor_strength: Vec<f32>,
}
