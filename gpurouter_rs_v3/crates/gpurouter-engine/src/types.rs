// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Decoupled I/O boundary types for `gpurouter-engine`.
//!
//! Designed so external DSN/SES/JSON frontends (`gpurouter-core`) snap in with
//! zero serialization overhead and no direct dependency coupling.

use gpurouter_cuda::clamp_vram_limit_gb;
use gpurouter_cuda::AUTO_VRAM_GUARD_DEFAULT_GB;

pub type XY = [f64; 2];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreferredDir {
    Horizontal,
    Vertical,
    Any,
}

#[derive(Debug, Clone)]
pub struct EngineLayerSpec {
    pub index: usize,
    pub name: String,
    pub preferred_dir: PreferredDir,
}

#[derive(Debug, Clone)]
pub struct EngineDesignRules {
    pub clearance_pad_track: f64,
    pub clearance_track_track: f64,
    pub clearance_via_track: f64,
    pub clearance_via_via: f64,
    pub clearance_hole_track: f64,
    pub clearance_hole_hole: f64,
    pub clearance_keepout: f64,
    pub clearance_copper_edge: f64,
    pub default_track_width: f64,
    pub default_via_diameter: f64,
    pub default_via_drill: f64,
    pub pitch_mil: f64,
}

impl Default for EngineDesignRules {
    fn default() -> Self {
        Self {
            clearance_pad_track: 6.05,
            clearance_track_track: 6.05,
            clearance_via_track: 6.05,
            clearance_via_via: 6.05,
            clearance_hole_track: 7.0,
            clearance_hole_hole: 12.0,
            clearance_keepout: 12.0,
            clearance_copper_edge: 10.2,
            default_track_width: 6.0,
            default_via_diameter: 18.0,
            default_via_drill: 10.0,
            pitch_mil: 4.0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum EnginePadShape {
    Rect { width: f64, height: f64, rotation_deg: f64 },
    Circle { diameter: f64 },
    Polygon { ring: Vec<XY> },
}

#[derive(Debug, Clone)]
pub struct EnginePad {
    pub id: String,
    pub net: String,
    pub component_id: u32,
    pub x: f64,
    pub y: f64,
    pub layers: Vec<usize>,
    pub drill_diameter: f64,
    pub shape: EnginePadShape,
}

impl EnginePad {
    /// Return a closed-free CCW polygon ring approximating the pad copper in mils.
    pub fn copper_ring(&self) -> Vec<XY> {
        match &self.shape {
            EnginePadShape::Rect {
                width,
                height,
                rotation_deg,
            } => {
                let hw = width * 0.5;
                let hh = height * 0.5;
                let rad = rotation_deg.to_radians();
                let (s, c) = rad.sin_cos();
                let corners = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
                corners
                    .into_iter()
                    .map(|[lx, ly]| [self.x + lx * c - ly * s, self.y + lx * s + ly * c])
                    .collect()
            }
            EnginePadShape::Circle { diameter } => {
                let r = diameter * 0.5;
                let segs = 16usize;
                (0..segs)
                    .map(|i| {
                        let a = 2.0 * std::f64::consts::PI * (i as f64) / (segs as f64);
                        [self.x + r * a.cos(), self.y + r * a.sin()]
                    })
                    .collect()
            }
            EnginePadShape::Polygon { ring } => ring.clone(),
        }
    }

    /// Bounding radius from `(x, y)` to the furthest pad copper corner/point.
    pub fn outer_radius(&self) -> f64 {
        match &self.shape {
            EnginePadShape::Rect { width, height, .. } => 0.5 * width.hypot(*height),
            EnginePadShape::Circle { diameter } => 0.5 * diameter,
            EnginePadShape::Polygon { ring } => ring
                .iter()
                .map(|p| (p[0] - self.x).hypot(p[1] - self.y))
                .fold(0.0, f64::max),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineKeepout {
    pub id: String,
    pub net: Option<String>,
    pub layers: Vec<usize>,
    pub polygon: Vec<XY>,
}

#[derive(Debug, Clone)]
pub struct EnginePourRegion {
    pub net: String,
    pub layer: usize,
    pub polygon: Vec<XY>,
    pub area_mil2: f64,
    pub coverage_ratio: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineTrack {
    pub net: String,
    pub layer: usize,
    pub points: Vec<XY>,
    pub width: f64,
    pub locked: bool,
}

impl EngineTrack {
    pub fn length(&self) -> f64 {
        self.points
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
            .sum()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineVia {
    pub net: String,
    pub x: f64,
    pub y: f64,
    pub start_layer: usize,
    pub end_layer: usize,
    pub diameter: f64,
    pub drill: f64,
    pub locked: bool,
}

#[derive(Debug, Clone)]
pub struct EngineNet {
    pub name: String,
    pub width_mil: f64,
    pub clearance_mil: f64,
    pub pad_ids: Vec<String>,
    pub priority: i32,
    pub is_diff_pair: bool,
    pub is_power: bool,
}

#[derive(Debug, Clone)]
pub struct EngineBoardInput {
    pub name: String,
    pub outline: Vec<XY>,
    pub layers: Vec<EngineLayerSpec>,
    pub rules: EngineDesignRules,
    pub pads: Vec<EnginePad>,
    pub keepouts: Vec<EngineKeepout>,
    pub pour_regions: Vec<EnginePourRegion>,
    pub pour_nets: Vec<String>,
    pub locked_tracks: Vec<EngineTrack>,
    pub locked_vias: Vec<EngineVia>,
    pub nets: Vec<EngineNet>,
}

impl EngineBoardInput {
    /// Axis-aligned bounding box `[min_x, min_y, max_x, max_y]` of the board outline.
    pub fn bounds(&self) -> [f64; 4] {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for p in &self.outline {
            if p[0] < min_x { min_x = p[0]; }
            if p[1] < min_y { min_y = p[1]; }
            if p[0] > max_x { max_x = p[0]; }
            if p[1] > max_y { max_y = p[1]; }
        }
        if !min_x.is_finite() {
            [0.0, 0.0, 100.0, 100.0]
        } else {
            [min_x, min_y, max_x, max_y]
        }
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WavefrontKernelMode {
    /// Compacted isotropic resident kernel (`compact_run_blocks` + `wavefront_relax_resident`).
    IsotropicResident,
    /// Simple uncompacted step kernel (`wavefront_relax_step`).
    SimpleStep,
    /// v2.2 9-state directional heading kernel (`wavefront_relax_resident_dir`).
    DirectionalV22,
    /// v2.4 9-state directional heading kernel (`v24_wavefront_relax_dir`).
    DirectionalV24,
}

#[derive(Debug, Clone)]
pub struct EngineRouteConfig {
    pub pitch_mil: f64,
    pub max_pf_iters: usize,
    pub max_wf_iters: usize,
    pub via_cost: f32,
    pub p_fac_init: f32,
    pub p_fac_mult: f32,
    pub history_inc: f32,
    pub kernel_mode: WavefrontKernelMode,
    pub enable_post_smooth: bool,
    pub enable_via_reduction: bool,
    pub enable_multisource: bool,
    /// User-controllable VRAM cap in GB, clamped strictly to `1..=124` (default `6`).
    pub vram_limit_gb: u32,
    /// Optional guide soft-potential plane costs (one `nx*ny` vector per pass).
    /// `None` on every non-guided run => byte-identical v2.4.1 GA behavior.
    pub guide_pass_deltas: Option<Vec<Vec<f32>>>,
    /// Nets matched to a guide corridor (Priority 0 occupancy).
    pub guided_nets: Vec<String>,
    /// Explicit target net filter (`GuidedOnly` / `--selected-nets`).
    pub selected_nets: Vec<String>,
    /// Route only guided/selected nets (drop all other nets).
    pub guided_only: bool,
    /// Per-net multiplier applied to the guide soft cost (1.0 for guided,
    /// `unguided_corridor_reserve` for unguided first pass, 0.0 in Pass B).
    pub guided_net_corridor: Vec<(String, usize)>,
    /// Preferred guide layers per corridor.
    pub guide_preferred_layers: Vec<Vec<usize>>,
    /// Force `plane_access` activation (2L single-pour exemption, CLI/API opt-in).
    pub force_plane_access: bool,
    /// Optional shared 2D guide field for `DirectionalV24` GPU kernel.
    pub gpu_guide_field: Option<crate::guide_bridge::GpuGuideField>,
}

impl Default for EngineRouteConfig {
    fn default() -> Self {
        Self {
            pitch_mil: 4.0,
            max_pf_iters: 24,
            max_wf_iters: 512,
            via_cost: 18.0,
            p_fac_init: 1.5,
            p_fac_mult: 1.75,
            history_inc: 1.25,
            kernel_mode: WavefrontKernelMode::IsotropicResident,
            enable_post_smooth: true,
            enable_via_reduction: true,
            enable_multisource: true,
            vram_limit_gb: AUTO_VRAM_GUARD_DEFAULT_GB,
            guide_pass_deltas: None,
            guided_nets: Vec::new(),
            selected_nets: Vec::new(),
            guided_only: false,
            guided_net_corridor: Vec::new(),
            guide_preferred_layers: Vec::new(),
            force_plane_access: false,
            gpu_guide_field: None,
        }
    }
}

impl EngineRouteConfig {
    pub fn clamped_vram_limit_gb(&self) -> u32 {
        clamp_vram_limit_gb(Some(self.vram_limit_gb as f64), AUTO_VRAM_GUARD_DEFAULT_GB)
    }
}

#[derive(Debug, Clone)]
pub struct EngineDrcViolation {
    pub sub_type: String,
    pub net_a: String,
    pub net_b: String,
    pub layer: String,
    pub x: f64,
    pub y: f64,
    pub measured_mil: f64,
    pub required_mil: f64,
    pub category: String,
}

#[derive(Debug, Clone, Default)]
pub struct EngineDrcSummary {
    pub clearance_violations: usize,
    pub edge_violations: usize,
    pub dangling_count: usize,
    pub unconnected_count: usize,
    pub total_drc_ms: f64,
    pub violations: Vec<EngineDrcViolation>,
}

impl EngineDrcSummary {
    pub fn is_clean(&self) -> bool {
        self.clearance_violations == 0
            && self.edge_violations == 0
            && self.dangling_count == 0
            && self.unconnected_count == 0
    }
}

#[derive(Debug, Clone, Default)]
pub struct EnginePlaneAccessSummary {
    pub active: bool,
    pub plane_nets: Vec<String>,
    pub pads_already_on_plane: usize,
    pub pads_on_pour_surface: usize,
    pub plane_vias_added: usize,
    pub plane_via_dedup: usize,
    pub fanout_stubs_added: usize,
    pub pads_without_plane_access: usize,
    pub plane_connected_pads: usize,
}

#[derive(Debug, Clone, Default)]
pub struct EngineConnectivitySummary {
    pub total_tasks: usize,
    pub routed_tasks: usize,
    pub plane_exempt_tasks: usize,
    pub task_completion_pct: f64,
    pub signal_pins_total: usize,
    pub signal_pins_connected: usize,
    pub signal_pin_connectivity_pct: f64,
    pub plane_pins_total: usize,
    pub plane_pin_pending_count: usize,
}

#[derive(Debug, Clone)]
pub struct EngineRouteResult {
    pub tracks: Vec<EngineTrack>,
    pub vias: Vec<EngineVia>,
    pub preserved_locked_tracks: Vec<EngineTrack>,
    pub preserved_locked_vias: Vec<EngineVia>,
    pub locked_copper_sanitized: bool,
    pub completed_nets: usize,
    pub total_nets: usize,
    pub conflicts_remaining: usize,
    pub pf_iters_run: usize,
    pub gpu_device_name: String,
    pub gpu_wavefront_launches: u64,
    pub gpu_demand_kernel_launches: u64,
    pub vram_cap_mb: u64,
    pub vram_peak_tracked_bytes: u64,
    pub vram_free_before_bytes: u64,
    pub vram_free_after_bytes: u64,
    pub smooth_segments_before: usize,
    pub smooth_segments_after: usize,
    pub smooth_vias_before: usize,
    pub smooth_vias_after: usize,
    pub elapsed_ms: f64,
    pub drc: EngineDrcSummary,
    pub plane_access: EnginePlaneAccessSummary,
    pub connectivity: EngineConnectivitySummary,
    pub deterministic_sha256: String,
}
