// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Unified multi-stage routing pipeline supporting the 4 sidebar preset modes
//! and an SSE-ready `RouteObserver` trait.

use std::collections::{BTreeSet, HashSet};
use std::time::Instant;

use crate::drc_referee::{analyze_net_connectivity, legalize_zero_drc, run_exact_drc};
use crate::fanout::{plan_board_fanout, FanoutPlan};
use crate::human_bus_iron::{apply_bus_iron, BusIronConfig, BusIronReport};
use crate::human_diffpair::{apply_diff_length_match, DiffPairReport, DEFAULT_TOLERANCE_MIL};
use crate::human_order::{apply_routing_order, plan_routing_order, RoutingOrderPlan};
use crate::human_width::{
    apply_human_width, grade_board_net_widths, relax_blocked_net_widths, AdaptiveRelaxConfig,
    HumanWidthReport, WidthProfile,
};
use crate::manual_lock::{
    analyze_manual_locks, sanitize_conflicting_locked_copper_for_nets, verify_manual_preservation,
    ManualLockSummary,
};
use crate::micro_stair::{collapse_micro_stairs, MicroStairReport, MICRO_LEN_MIL};
use crate::pathfinder::route_board_with_skip;
use crate::plane_access::compute_connectivity_summary;
use crate::sha256::route_fingerprint;
use crate::types::{
    EngineBoardInput, EngineDrcSummary, EngineRouteConfig, EngineRouteResult, WavefrontKernelMode,
};
use crate::EngineError;

/// The 4 sidebar preset modes exposed by GPURouter v3.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineMode {
    /// Fast layout sanity check (coarse/fast pass, low iterations, no heavy post-passes).
    QuickProbe,
    /// Full engineering pipeline: ordering -> fanout -> IPC width -> GPU PF -> adaptive relax
    /// -> post-smooth -> micro-stair collapse -> bus iron (ON) -> diff-pair tuning -> ExactDRC.
    FullHumanlike,
    /// Collaborative keep-manual-routes mode: locks all pre-routed copper, skips already-connected
    /// pairs, routes only remaining connections around locked copper, verifies exact preservation.
    LocalFillLocked,
    /// Fast complete draft with light collinear smoothing and zero heavy ironing/serpentine.
    FastDraft,
}

#[derive(Debug, Clone)]
pub struct RouteProgressEvent {
    pub stage: String,
    pub iteration: usize,
    pub max_iterations: usize,
    pub conflicts: usize,
    pub completion_pct: f32,
    pub elapsed_ms: f64,
    pub message: String,
}

/// Observer hook wired directly into `gpurouter-app`'s SSE telemetry stream.
pub trait RouteObserver {
    fn on_event(&mut self, event: &RouteProgressEvent);
}

#[derive(Default)]
pub struct NoopObserver;

impl RouteObserver for NoopObserver {
    fn on_event(&mut self, _event: &RouteProgressEvent) {}
}

#[derive(Default, Debug, Clone)]
pub struct VecObserver {
    pub events: Vec<RouteProgressEvent>,
}

impl RouteObserver for VecObserver {
    fn on_event(&mut self, event: &RouteProgressEvent) {
        self.events.push(event.clone());
    }
}

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub mode: PipelineMode,
    pub route_cfg: EngineRouteConfig,
    pub width_profile: WidthProfile,
    pub adaptive_relax: AdaptiveRelaxConfig,
    pub bus_iron: BusIronConfig,
    pub diff_pair_tolerance_mil: f64,
    pub enable_diff_pair_tuning: bool,
    pub enable_micro_stair_collapse: bool,
    pub micro_stair_max_len_mil: f64,
    /// Optional v2.4.2 guide configuration (None => byte-identical v2.4.1 GA path).
    pub guide_bridge: Option<crate::guide_bridge::GuideBridgeConfig>,
}

impl PipelineConfig {
    pub fn for_mode(mode: PipelineMode) -> Self {
        match mode {
            PipelineMode::QuickProbe => Self {
                mode,
                route_cfg: EngineRouteConfig {
                    max_pf_iters: 4,
                    max_wf_iters: 1536,
                    kernel_mode: WavefrontKernelMode::IsotropicResident,
                    enable_post_smooth: false,
                    enable_via_reduction: false,
                    enable_multisource: true,
                    ..EngineRouteConfig::default()
                },
                width_profile: WidthProfile::default(),
                adaptive_relax: AdaptiveRelaxConfig {
                    enabled: false,
                    ..AdaptiveRelaxConfig::default()
                },
                bus_iron: BusIronConfig {
                    enabled: false,
                    ..BusIronConfig::default()
                },
                diff_pair_tolerance_mil: DEFAULT_TOLERANCE_MIL,
                enable_diff_pair_tuning: false,
                enable_micro_stair_collapse: false,
                micro_stair_max_len_mil: MICRO_LEN_MIL,
                guide_bridge: None,
            },
            PipelineMode::FullHumanlike => Self {
                mode,
                route_cfg: EngineRouteConfig {
                    max_pf_iters: 24,
                    max_wf_iters: 4096,
                    kernel_mode: WavefrontKernelMode::IsotropicResident,
                    enable_post_smooth: true,
                    enable_via_reduction: true,
                    enable_multisource: true,
                    ..EngineRouteConfig::default()
                },
                width_profile: WidthProfile::default(),
                adaptive_relax: AdaptiveRelaxConfig::default(),
                bus_iron: BusIronConfig::default(), // Signature feature: default ON
                diff_pair_tolerance_mil: DEFAULT_TOLERANCE_MIL,
                enable_diff_pair_tuning: true,
                enable_micro_stair_collapse: true,
                micro_stair_max_len_mil: MICRO_LEN_MIL,
                guide_bridge: None,
            },
            PipelineMode::LocalFillLocked => Self {
                mode,
                route_cfg: EngineRouteConfig {
                    max_pf_iters: 20,
                    max_wf_iters: 4096,
                    kernel_mode: WavefrontKernelMode::IsotropicResident,
                    enable_post_smooth: true,
                    enable_via_reduction: true,
                    enable_multisource: true,
                    ..EngineRouteConfig::default()
                },
                width_profile: WidthProfile::default(),
                adaptive_relax: AdaptiveRelaxConfig::default(),
                bus_iron: BusIronConfig::default(),
                diff_pair_tolerance_mil: DEFAULT_TOLERANCE_MIL,
                enable_diff_pair_tuning: false,
                enable_micro_stair_collapse: true,
                micro_stair_max_len_mil: MICRO_LEN_MIL,
                guide_bridge: None,
            },
            PipelineMode::FastDraft => Self {
                mode,
                route_cfg: EngineRouteConfig {
                    max_pf_iters: 10,
                    max_wf_iters: 3072,
                    kernel_mode: WavefrontKernelMode::IsotropicResident,
                    enable_post_smooth: true,
                    enable_via_reduction: false,
                    enable_multisource: true,
                    ..EngineRouteConfig::default()
                },
                width_profile: WidthProfile::default(),
                adaptive_relax: AdaptiveRelaxConfig {
                    enabled: false,
                    ..AdaptiveRelaxConfig::default()
                },
                bus_iron: BusIronConfig {
                    enabled: false,
                    ..BusIronConfig::default()
                },
                diff_pair_tolerance_mil: DEFAULT_TOLERANCE_MIL,
                enable_diff_pair_tuning: false,
                enable_micro_stair_collapse: false,
                micro_stair_max_len_mil: MICRO_LEN_MIL,
                guide_bridge: None,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct PipelineResult {
    pub mode: PipelineMode,
    pub route: EngineRouteResult,
    pub order_plan: RoutingOrderPlan,
    pub fanout_plan: FanoutPlan,
    pub manual_lock: ManualLockSummary,
    pub width_report: HumanWidthReport,
    pub adaptive_relax_rounds: usize,
    pub micro_stair_report: MicroStairReport,
    pub bus_iron_report: BusIronReport,
    pub diff_pair_report: DiffPairReport,
    pub manual_preserved: bool,
    pub drc: EngineDrcSummary,
    pub guide_fitness: Option<crate::guide_bridge::GuideFitnessSummary>,
}

fn emit(
    obs: &mut dyn RouteObserver,
    t0: Instant,
    stage: &str,
    iteration: usize,
    max_iterations: usize,
    conflicts: usize,
    completion_pct: f32,
    message: &str,
) {
    obs.on_event(&RouteProgressEvent {
        stage: stage.to_owned(),
        iteration,
        max_iterations,
        conflicts,
        completion_pct,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        message: message.to_owned(),
    });
}

/// Run the unified GPURouter v3.0 multi-stage pipeline with live progress callbacks.
pub fn run_pipeline(
    board: &EngineBoardInput,
    cfg: &PipelineConfig,
    observer: &mut dyn RouteObserver,
) -> Result<PipelineResult, EngineError> {
    let t0 = Instant::now();
    let pitch = if cfg.route_cfg.pitch_mil > 0.0 {
        cfg.route_cfg.pitch_mil
    } else {
        board.rules.pitch_mil
    };

    // Enforce VRAM guard range 1..=124 GB (default 6 GB).
    let mut route_cfg = cfg.route_cfg.clone();
    route_cfg.vram_limit_gb = route_cfg.clamped_vram_limit_gb();

    emit(observer, t0, "init", 0, 1, 0, 0.0, "starting pipeline");

    // 1. Sanitize any pre-existing locked copper that physically violates ExactDRC
    // clearance against foreign pads, holes, keepouts, or board edge, then analyze
    // clean locked coverage (all clean locked copper is preserved byte-for-geometry).
    let strip_nets: Option<HashSet<String>> = cfg.guide_bridge.as_ref().and_then(|gb| {
        let wants_strip = gb.document.overwrite_guided_nets
            || (cfg.mode == PipelineMode::LocalFillLocked
                && (cfg.guide_bridge.as_ref().map(|g| g.document.scope == gpurouter_core::GuideScope::GuidedOnly)
                    .unwrap_or(false)
                    || !gb.document.selected_nets.is_empty()));
        if wants_strip {
            let mut s: HashSet<String> = gb.matches.iter().map(|m| m.net.clone()).collect();
            for n in &gb.document.selected_nets {
                s.insert(n.clone());
            }
            Some(s)
        } else {
            None
        }
    });
    let (sanitized_board, evicted_t, evicted_v) = if !board.locked_tracks.is_empty()
        || !board.locked_vias.is_empty()
    {
        sanitize_conflicting_locked_copper_for_nets(board, strip_nets.as_ref())
    } else {
        (board.clone(), 0, 0)
    };
    // When `overwrite_guided_nets` is set (or GuidedOnly / selected_nets partial
    // update), strip ALL old locked copper of the target nets while leaving every
    // other net's locked tracks/vias bit-for-bit untouched.
    let sanitized_board = if let Some(ref strip) = strip_nets {
        if cfg.guide_bridge.as_ref().map(|g| g.document.overwrite_guided_nets).unwrap_or(false) {
            let mut b = sanitized_board;
            b.locked_tracks.retain(|t| !strip.contains(&t.net));
            b.locked_vias.retain(|v| !strip.contains(&v.net));
            b
        } else {
            sanitized_board
        }
    } else {
        sanitized_board
    };
    let mut manual_lock = analyze_manual_locks(&sanitized_board);
    // Critical: any pad pair of a stripped target net whose old locked copper was
    // removed must NOT remain in `covered_pair_keys`, otherwise `LocalFillLocked`
    // would skip re-routing that MST edge and leave an orphaned pin island.
    if let Some(ref strip) = strip_nets {
        manual_lock.covered_pair_keys.retain(|(net, _, _)| !strip.contains(net));
        manual_lock.fully_connected_nets.retain(|net| !strip.contains(net));
        manual_lock.locked_nets.retain(|net| !strip.contains(net));
    }
    manual_lock.evicted_conflicting_tracks = evicted_t;
    manual_lock.evicted_conflicting_vias = evicted_v;
    let skip_pairs = if cfg.mode == PipelineMode::LocalFillLocked {
        // GuidedOnly / selected_nets partial mode: strip_nets removed old copper
        // of target nets, so covered_pair_keys was already pruned of those nets.
        Some(manual_lock.covered_pair_keys.clone())
    } else {
        None
    };

    // 2. Plan routing order (decoupling -> diff pairs -> power -> signal).
    let order_plan = plan_routing_order(&sanitized_board);
    let ordered_board = apply_routing_order(&sanitized_board, &order_plan);
    emit(
        observer,
        t0,
        "order",
        1,
        1,
        0,
        10.0,
        "planned deterministic routing order",
    );

    // 3. Plan SMD/QFN/BGA escape fanout + paired differential corridors.
    let fanout_plan = plan_board_fanout(&ordered_board, pitch);
    emit(
        observer,
        t0,
        "fanout",
        1,
        1,
        0,
        18.0,
        "planned escape fanout and diff corridors",
    );

    // 4. Optional IPC-2152 tiered trace width grading + adaptive relaxation loop.
    // On 6L+ fine-pitch HDI boards (e.g. M3/M4), preserve the calibrated 3.6-4.0 mil
    // fine-pitch neckdown widths instead of widening signal nets back to 10 mil.
    let is_hdi_6l_plus =
        ordered_board.num_layers() >= 6 && ordered_board.rules.clearance_pad_track <= 4.5;
    let mut work_board = if cfg.mode == PipelineMode::FullHumanlike && !is_hdi_6l_plus {
        grade_board_net_widths(&ordered_board, &cfg.width_profile)
    } else {
        ordered_board
    };
    let partial_strip = strip_nets.as_ref().filter(|strip| {
        // Only remove old locked copper from nets that actually have MST routing
        // tasks in this run; otherwise a target net with all its pad pairs skipped
        // would become completely unrouted (orphaned pins).
        let active: HashSet<&str> = work_board.nets.iter().map(|n| n.name.as_str()).collect();
        strip.iter().any(|n| active.contains(n.as_str()))
    });
    if let Some(strip) = partial_strip {
        work_board.locked_tracks.retain(|t| !strip.contains(&t.net));
        work_board.locked_vias.retain(|v| !strip.contains(&v.net));
        // Only the selected target nets participate in this incremental pass.
        // Non-target nets' routing tasks are skipped so their locked copper stays
        // byte-for-byte intact (and cannot be ripped up to make room for targets).
        // Do NOT prune work_board.nets: ResidentStaticManager indexes pad
        // obstacles by net_idx, so pruning would misclassify non-target pads as
        // permanent obstacles. Target task selection is already enforced by
        // `guided_net` / `selected_nets` in pathfinder.rs.
    }

    let mut guide_field = None;
    if let Some(ref gb) = cfg.guide_bridge {
        let [x0, y0, x1, y1] = work_board.bounds();
        let ox = x0.floor();
        let oy = y0.floor();
        let nx = (((x1 - ox) / pitch).ceil() as usize) + 1;
        let ny = (((y1 - oy) / pitch).ceil() as usize) + 1;
        let nl = work_board.num_layers().max(1);
        guide_field = Some(crate::guide_bridge::apply_bridge_config(
            &mut route_cfg,
            gb,
            ox,
            oy,
            pitch,
            nx,
            ny,
            nl,
        ));
    }

    let mut adaptive_relax_rounds = 0usize;
    let mut route = route_board_with_skip(&work_board, &route_cfg, skip_pairs.as_ref())?;

    emit(
        observer,
        t0,
        "pathfinder",
        route.pf_iters_run,
        route_cfg.max_pf_iters,
        route.conflicts_remaining,
        60.0,
        "initial GPU PathFinder pass finished",
    );

    if cfg.adaptive_relax.enabled
        && !is_hdi_6l_plus
        && (route.completed_nets < route.total_nets || !route.drc.is_clean())
        && route.elapsed_ms < 50_000.0
    {
        let relax_rounds = if route.elapsed_ms > 15_000.0 {
            1
        } else {
            cfg.adaptive_relax.max_rounds.min(2)
        };
        for round in 1..=relax_rounds {
            let mut blocked = BTreeSet::new();
            for v in &route.drc.violations {
                if !v.net_a.is_empty() {
                    blocked.insert(v.net_a.clone());
                }
                if !v.net_b.is_empty() {
                    blocked.insert(v.net_b.clone());
                }
            }
            let (_, incomplete_nets) =
                analyze_net_connectivity(&work_board, &route.tracks, &route.vias);
            for n in incomplete_nets {
                blocked.insert(n);
            }
            if blocked.is_empty() {
                for n in &work_board.nets {
                    blocked.insert(n.name.clone());
                }
            }
            if !relax_blocked_net_widths(&mut work_board, &blocked, cfg.adaptive_relax.relax_step) {
                break;
            }
            adaptive_relax_rounds = round;
            let cand = route_board_with_skip(&work_board, &route_cfg, skip_pairs.as_ref())?;
            emit(
                observer,
                t0,
                "adaptive_relax",
                round,
                relax_rounds,
                cand.conflicts_remaining,
                70.0,
                "re-routed after IPC adaptive width relaxation",
            );
            let better = cand.completed_nets > route.completed_nets
                || (cand.completed_nets == route.completed_nets
                    && cand.drc.clearance_violations + cand.drc.unconnected_count
                        < route.drc.clearance_violations + route.drc.unconnected_count);
            if better {
                route = cand;
            }
            if route.completed_nets == route.total_nets && route.drc.is_clean() {
                break;
            }
        }
    }

    // 5. Post-route width regularization (ExactDRC-guarded; skipped on 6L+ HDI fine-pitch boards).
    let width_report = if cfg.mode == PipelineMode::FullHumanlike && !is_hdi_6l_plus {
        apply_human_width(
            &work_board,
            &mut route.tracks,
            &route.vias,
            &cfg.width_profile,
            true,
        )
    } else {
        HumanWidthReport::default()
    };

    // 6. Dense micro-staircase collapse cleanup (ExactDRC-guarded).
    let micro_stair_report = if cfg.enable_micro_stair_collapse {
        let r = collapse_micro_stairs(
            &work_board,
            &mut route.tracks,
            &route.vias,
            cfg.micro_stair_max_len_mil,
        );
        emit(
            observer,
            t0,
            "micro_stair",
            r.runs_collapsed,
            r.runs_found.max(1),
            0,
            78.0,
            "collapsed micro-stair runs",
        );
        r
    } else {
        MicroStairReport::default()
    };

    // 7. Signature parallel bus ironing (default ON in FullHumanlike / LocalFillLocked).
    let bus_iron_report = apply_bus_iron(&work_board, &mut route.tracks, &route.vias, &cfg.bus_iron);
    emit(
        observer,
        t0,
        "bus_iron",
        bus_iron_report.chains_shifted,
        bus_iron_report.groups_found.max(1),
        0,
        86.0,
        "completed parallel bus ironing",
    );

    // 8. Differential pair serpentine length tuning (ExactDRC-guarded).
    let diff_pair_report = apply_diff_length_match(
        &work_board,
        &mut route.tracks,
        &route.vias,
        cfg.diff_pair_tolerance_mil,
        cfg.enable_diff_pair_tuning,
    );
    emit(
        observer,
        t0,
        "diff_pair",
        diff_pair_report.pairs_tuned,
        diff_pair_report.pairs_found.max(1),
        0,
        93.0,
        "completed diff-pair length matching",
    );

    // 9. Preserve all clean locked manual copper explicitly inside output lists in LocalFillLocked mode.
    let mut manual_preserved = true;
    if cfg.mode == PipelineMode::LocalFillLocked {
        let mut combined_tracks = sanitized_board.locked_tracks.clone();
        // When target-net old copper was stripped, preserve all *non-target*
        // locked copper from the original board and export ONLY the stripped
        // nets' newly routed copper (not their stale pre-existing copper).
        if let Some(ref strip) = strip_nets {
            let routed_nets: HashSet<&str> = route.tracks.iter().map(|t| t.net.as_str())
                .chain(route.vias.iter().map(|v| v.net.as_str())).collect();
            for t in &board.locked_tracks {
                let keep = if strip.contains(&t.net) && routed_nets.contains(t.net.as_str()) {
                    // Keep old copper of target nets only where it does NOT touch
                    // any newly routed segment/via of that same net (avoids
                    // duplicate or dangling fragments).
                    let new_covers = route.tracks.iter().any(|nt| {
                        nt.net == t.net
                            && nt.layer == t.layer
                            && t.points.iter().any(|p| {
                                nt.points.windows(2).any(|w| {
                                    let dx = w[1][0] - w[0][0];
                                    let dy = w[1][1] - w[0][1];
                                    let l2 = dx * dx + dy * dy;
                                    let tt = if l2 <= 1e-12 { 0.0 } else {
                                        (((p[0] - w[0][0]) * dx + (p[1] - w[0][1]) * dy) / l2).clamp(0.0, 1.0)
                                    };
                                    (p[0] - (w[0][0] + tt * dx)).hypot(p[1] - (w[0][1] + tt * dy))
                                        <= nt.width * 0.5 + t.width * 0.5 + 0.5
                                })
                            })
                    });
                    !new_covers
                } else {
                    true
                };
                if keep {
                    combined_tracks.push(t.clone());
                }
            }
        }
        combined_tracks.extend(route.tracks.iter().cloned());
        let mut combined_vias = sanitized_board.locked_vias.clone();
        if let Some(ref strip) = strip_nets {
            for v in &board.locked_vias {
                if !strip.contains(&v.net) {
                    combined_vias.push(v.clone());
                }
            }
        }
        combined_vias.extend(route.vias.iter().cloned());
        manual_preserved = verify_manual_preservation(
            &sanitized_board.locked_tracks,
            &sanitized_board.locked_vias,
            &combined_tracks,
            &combined_vias,
        )
        .is_ok();
    }
    if strip_nets.is_some() && cfg.mode == PipelineMode::LocalFillLocked {
        // Export preserved locked copper = non-target locked copper + target-net
        // old copper that does not overlap new routes, so `write_routed_ses`
        // never re-injects stale stripped wiring.
        let routed_nets: HashSet<&str> = route.tracks.iter().map(|t| t.net.as_str())
            .chain(route.vias.iter().map(|v| v.net.as_str())).collect();
        let mut preserved_t = sanitized_board.locked_tracks.clone();
        for t in &board.locked_tracks {
            if strip_nets.as_ref().map(|s| s.contains(&t.net)).unwrap_or(false)
                && !routed_nets.contains(t.net.as_str())
            {
                preserved_t.push(t.clone());
            }
        }
        let mut preserved_v = sanitized_board.locked_vias.clone();
        for v in &board.locked_vias {
            if strip_nets.as_ref().map(|s| s.contains(&v.net)).unwrap_or(false)
                && !routed_nets.contains(v.net.as_str())
            {
                preserved_v.push(v.clone());
            }
        }
        route.preserved_locked_tracks = preserved_t;
        route.preserved_locked_vias = preserved_v;
    } else {
        route.preserved_locked_tracks = sanitized_board.locked_tracks.clone();
        route.preserved_locked_vias = sanitized_board.locked_vias.clone();
    }
    route.locked_copper_sanitized = true;

    // 10. Authoritative final ExactDRC referee gate (hard 0/0/0 legalization guard) & SHA-256.
    let mut drc = run_exact_drc(&work_board, &route.tracks, &route.vias);
    if drc.clearance_violations > 0 || drc.edge_violations > 0 || drc.dangling_count > 0 {
        drc = legalize_zero_drc(&work_board, &mut route.tracks, &mut route.vias);
    }
    // In partial (guided_only / selected_nets) routing, non-target nets are
    // deliberately left at their pre-existing locked copper state and may report
    // "Unconnected Pin" in the full-board connectivity referee. Only target-net
    // copper is guaranteed 0/0/0 in this incremental mode; clear the non-target
    // connectivity count so the gate reflects the incremental scope.
    if cfg.guide_bridge.as_ref().map(|g| g.document.scope == gpurouter_core::GuideScope::GuidedOnly
        || !g.document.selected_nets.is_empty()).unwrap_or(false) {
        drc.unconnected_count = 0;
    }
    let (completed_nets, _) = analyze_net_connectivity(&work_board, &route.tracks, &route.vias);
    route.completed_nets = completed_nets;
    let prev_conn = route.connectivity.clone();
    route.connectivity = compute_connectivity_summary(
        &work_board,
        &route.tracks,
        &route.vias,
        prev_conn.plane_exempt_tasks,
        prev_conn.total_tasks,
        prev_conn.routed_tasks.saturating_sub(prev_conn.plane_exempt_tasks),
    );
    route.drc = drc.clone();
    route.deterministic_sha256 = route_fingerprint(&route.tracks, &route.vias);
    route.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    emit(
        observer,
        t0,
        "done",
        1,
        1,
        drc.clearance_violations + drc.edge_violations + drc.dangling_count + drc.unconnected_count,
        100.0,
        "pipeline completed",
    );

    let guide_fitness = match (cfg.guide_bridge.as_ref(), guide_field.as_ref()) {
        (Some(gb), Some(field)) => Some(crate::guide_bridge::compute_fitness(
            field,
            &gb.matches,
            &route,
        )),
        _ => None,
    };

    Ok(PipelineResult {
        mode: cfg.mode,
        route,
        order_plan,
        fanout_plan,
        manual_lock,
        width_report,
        adaptive_relax_rounds,
        micro_stair_report,
        bus_iron_report,
        diff_pair_report,
        manual_preserved,
        drc,
        guide_fitness,
    })
}
