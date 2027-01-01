// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Pure-Rust GPU-accelerated PCB routing solver pipeline (`gpurouter-engine`).
//!
//! Uses only local `gpurouter-cuda` (embedded PTX kernels via `nvcuda.dll`) and
//! local `gpurouter-drc` (in-process 32L ExactDRC). Zero external crates.

pub mod batch_plan;
pub mod drc_referee;
pub mod fanout;
pub mod guide_bridge;
pub mod human_bus_iron;
pub mod human_diffpair;
pub mod human_order;
pub mod human_width;
pub mod manual_lock;
pub mod micro_stair;
pub mod pathfinder;
pub mod pipeline;
pub mod plane_access;
pub mod post_smooth;
pub mod sha256;
pub mod static_field;
pub mod types;
pub mod wavefront_gpu;

pub use batch_plan::{plan_batches, plan_guide_priority, BatchPlan, BatchTaskSpec, GuidePriority};
pub use drc_referee::{find_conflicting_locked_copper, run_exact_drc, run_exact_drc_opts};
pub use guide_bridge::{apply_bridge_config, compute_fitness, engine_net_refs, GuideBridgeConfig, GuideFitnessSummary};
pub use fanout::{
    detect_bga_arrays, detect_fine_pitch_bga_rotated, diff_pair_partner_key, plan_board_fanout,
    FanoutPlan, FinePitchBgaCluster,
};
pub use human_bus_iron::{apply_bus_iron, bus_key, BusIronConfig, BusIronReport};
pub use human_diffpair::{
    apply_diff_length_match, detect_diff_pairs, trombone_points, DiffPairReport, DiffPairSpec,
};
pub use human_order::{apply_routing_order, plan_routing_order, RoutingOrderPlan};
pub use human_width::{
    apply_human_width, classify_net_width, grade_board_net_widths, ipc2152_width_mil,
    relax_blocked_net_widths, AdaptiveRelaxConfig, HumanWidthReport, NetWidthClass, WidthProfile,
};
pub use manual_lock::{
    analyze_manual_locks, sanitize_conflicting_locked_copper, sanitize_conflicting_locked_copper_for_nets, verify_manual_preservation,
    ManualLockSummary,
};
pub use micro_stair::{collapse_micro_stairs, MicroStairReport};
pub use pathfinder::{route_board, route_board_with_skip};
pub use pipeline::{
    run_pipeline, NoopObserver, PipelineConfig, PipelineMode, PipelineResult, RouteObserver,
    RouteProgressEvent, VecObserver,
};
pub use plane_access::{
    compute_connectivity_summary, plan_plane_access, should_activate_plane_access, PlaneAccessPlan,
};
pub use post_smooth::{collapse_collinear, deduplicate_vias, smooth_route};
pub use static_field::{DiskOffsets, StaticField};
pub use types::{
    EngineBoardInput, EngineConnectivitySummary, EngineDesignRules, EngineDrcSummary,
    EngineDrcViolation, EngineKeepout, EngineLayerSpec, EngineNet, EnginePad, EnginePadShape,
    EnginePlaneAccessSummary, EnginePourRegion, EngineRouteConfig, EngineRouteResult, EngineTrack,
    EngineVia, PreferredDir, WavefrontKernelMode, XY,
};
pub use wavefront_gpu::{GpuWavefrontSolver, LatticePath};

use std::fmt;

#[derive(Debug, Clone)]
pub enum EngineError {
    Cuda(gpurouter_cuda::CudaError),
    InvalidBoard(&'static str),
}

impl From<gpurouter_cuda::CudaError> for EngineError {
    fn from(value: gpurouter_cuda::CudaError) -> Self {
        Self::Cuda(value)
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda(err) => write!(f, "CUDA error: {err}"),
            Self::InvalidBoard(msg) => write!(f, "invalid board: {msg}"),
        }
    }
}

impl std::error::Error for EngineError {}
