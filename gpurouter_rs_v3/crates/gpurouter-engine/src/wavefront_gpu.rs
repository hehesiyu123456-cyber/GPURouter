// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! GPU wavefront solver driver backed by embedded PTX kernels via `gpurouter-cuda`.

use std::collections::HashSet;

use gpurouter_cuda::{
    CudaContext, CudaDriver, DeviceBuffer, KernelLibrary, VramArenaGuard,
};

use crate::static_field::{DiskOffsets, StaticField};
use crate::types::{EngineRouteConfig, WavefrontKernelMode};
use crate::EngineError;

pub const INF_COST: f32 = 1.0e6;

/// Returned path as `(layer, gx, gy)` lattice steps from source to target.
#[derive(Debug, Clone)]
pub struct LatticePath {
    pub steps: Vec<(usize, i32, i32)>,
    pub cost: f32,
}

/// VRAM-resident solver holding all persistent static/demand/history tensors.
pub struct GpuWavefrontSolver {
    pub ctx: CudaContext,
    pub kernels: KernelLibrary,
    pub guard: VramArenaGuard,
    pub nl: usize,
    pub ny: usize,
    pub nx: usize,
    pub pitch: f32,
    pub gd_x: i32,
    pub gd_y: i32,
    pub wavefront_launches: u64,
    pub demand_launches: u64,
    pub vram_free_before: u64,
    last_roi: (i32, i32, i32, i32),

    // Persistent device buffers (all tracked by `guard` and freed in `Drop`).
    hard_perm_dev: DeviceBuffer<u8>,
    hard_hole_dev: DeviceBuffer<u8>,
    static_neck_dev: DeviceBuffer<i16>,
    static_wide_dev: DeviceBuffer<i16>,
    static_via_dev: DeviceBuffer<i16>,
    demand_trk_dev: DeviceBuffer<i16>,
    demand_via_dev: DeviceBuffer<i16>,
    demand_drl_dev: DeviceBuffer<i16>,
    term_open_dev: DeviceBuffer<u8>,
    own_via_open_dev: DeviceBuffer<u8>,
    history_dev: DeviceBuffer<f32>,
    h_pen_dev: DeviceBuffer<f32>,
    v_pen_dev: DeviceBuffer<f32>,

    dist_a_dev: DeviceBuffer<f32>,
    dist_b_dev: DeviceBuffer<f32>,
    blk_active_a_dev: DeviceBuffer<u8>,
    blk_active_b_dev: DeviceBuffer<u8>,
    blk_list_dev: DeviceBuffer<i32>,
    blk_count_dev: DeviceBuffer<i32>,
    changed_flag_dev: DeviceBuffer<i32>,
    disk_bits_dev: DeviceBuffer<u64>,
    disk_cnts_dev: DeviceBuffer<i32>,
    // Reusable scatter coordinate scratch buffers (eliminates per-call cuMemAlloc/cuMemFree).
    scratch_ys_dev: DeviceBuffer<i32>,
    scratch_xs_dev: DeviceBuffer<i32>,
    scratch_ys_host: Vec<i32>,
    scratch_xs_host: Vec<i32>,
    term_open_scratch: Vec<u8>,
    own_via_open_scratch: Vec<u8>,

    // Lazily allocated 9-state directional buffers when DirectionalV22/V24 is used.
    dir_a_dev: Option<DeviceBuffer<f32>>,
    dir_b_dev: Option<DeviceBuffer<f32>>,
    // Shared 2D guide tensors (nx*ny, nx*ny, nx*ny*2) - never replicated per net/layer.
    guide_sdf_dev: DeviceBuffer<f32>,
    guide_s_param_dev: DeviceBuffer<f32>,
    guide_tan_dir_dev: DeviceBuffer<f32>,
    guide_enabled: bool,
    guide_d_star: f32,
    guide_target_s: f32,
    guide_release_r: f32,
    guide_alpha: f32,
    guide_beta: f32,
    guide_layer_mask: i32,
}

impl GpuWavefrontSolver {
    pub fn new(
        sfield: &StaticField,
        cfg: &EngineRouteConfig,
    ) -> Result<Self, EngineError> {
        let driver = CudaDriver::open().map_err(EngineError::Cuda)?;
        let ctx = CudaContext::new(&driver, 0).map_err(EngineError::Cuda)?;
        let (free_before, _total) = ctx.mem_info().map_err(EngineError::Cuda)?;
        let kernels = KernelLibrary::load(&ctx).map_err(EngineError::Cuda)?;
        let mut guard = VramArenaGuard::from_gb(cfg.clamped_vram_limit_gb(), true);

        let nl = sfield.nl;
        let ny = sfield.ny;
        let nx = sfield.nx;
        let plane = ny * nx;
        let total = nl * plane;
        let gd_x = ((nx + 15) / 16) as i32;
        let gd_y = ((ny + 15) / 16) as i32;
        let blk_total = nl * (gd_x as usize) * (gd_y as usize);

        let mut hard_perm_dev = guard.alloc_guarded::<u8>(&ctx, total)?;
        hard_perm_dev.copy_from_host(&sfield.hard_perm)?;

        let mut hard_hole_dev = guard.alloc_guarded::<u8>(&ctx, plane)?;
        hard_hole_dev.copy_from_host(&sfield.hard_hole)?;

        let mut static_neck_dev = guard.alloc_guarded::<i16>(&ctx, total)?;
        static_neck_dev.memset_zero()?;

        let mut static_wide_dev = guard.alloc_guarded::<i16>(&ctx, total)?;
        static_wide_dev.memset_zero()?;

        let mut static_via_dev = guard.alloc_guarded::<i16>(&ctx, plane)?;
        static_via_dev.memset_zero()?;

        let mut demand_trk_dev = guard.alloc_guarded::<i16>(&ctx, total)?;
        demand_trk_dev.memset_zero()?;

        let mut demand_via_dev = guard.alloc_guarded::<i16>(&ctx, plane)?;
        demand_via_dev.memset_zero()?;

        let mut demand_drl_dev = guard.alloc_guarded::<i16>(&ctx, plane)?;
        demand_drl_dev.memset_zero()?;

        let mut term_open_dev = guard.alloc_guarded::<u8>(&ctx, total)?;
        term_open_dev.memset_zero()?;

        let mut own_via_open_dev = guard.alloc_guarded::<u8>(&ctx, plane)?;
        own_via_open_dev.memset_zero()?;

        let mut history_dev = guard.alloc_guarded::<f32>(&ctx, total)?;
        let history_ones = vec![1.0f32; total];
        history_dev.copy_from_host(&history_ones)?;

        let mut h_pen_dev = guard.alloc_guarded::<f32>(&ctx, nl)?;
        h_pen_dev.copy_from_host(&sfield.h_pen)?;

        let mut v_pen_dev = guard.alloc_guarded::<f32>(&ctx, nl)?;
        v_pen_dev.copy_from_host(&sfield.v_pen)?;

        let dist_a_dev = guard.alloc_guarded::<f32>(&ctx, total)?;
        let dist_b_dev = guard.alloc_guarded::<f32>(&ctx, total)?;

        let mut blk_active_a_dev = guard.alloc_guarded::<u8>(&ctx, blk_total)?;
        blk_active_a_dev.memset_zero()?;
        let mut blk_active_b_dev = guard.alloc_guarded::<u8>(&ctx, blk_total)?;
        blk_active_b_dev.memset_zero()?;
        let blk_list_dev = guard.alloc_guarded::<i32>(&ctx, blk_total.max(1))?;
        let blk_count_dev = guard.alloc_guarded::<i32>(&ctx, 1)?;
        let changed_flag_dev = guard.alloc_guarded::<i32>(&ctx, 1)?;
        let mut disk_bits_dev = guard.alloc_guarded::<u64>(&ctx, plane)?;
        disk_bits_dev.memset_zero()?;
        let mut disk_cnts_dev = guard.alloc_guarded::<i32>(&ctx, plane)?;
        disk_cnts_dev.memset_zero()?;
        let scratch_cap = 65_536usize;
        let scratch_ys_dev = guard.alloc_guarded::<i32>(&ctx, scratch_cap)?;
        let scratch_xs_dev = guard.alloc_guarded::<i32>(&ctx, scratch_cap)?;
        let mut guide_sdf_dev = guard.alloc_guarded::<f32>(&ctx, plane)?;
        guide_sdf_dev.memset_zero()?;
        let mut guide_s_param_dev = guard.alloc_guarded::<f32>(&ctx, plane)?;
        guide_s_param_dev.memset_zero()?;
        let mut guide_tan_dir_dev = guard.alloc_guarded::<f32>(&ctx, plane * 2)?;
        guide_tan_dir_dev.memset_zero()?;

        let mut solver = Self {
            ctx,
            kernels,
            guard,
            nl,
            ny,
            nx,
            pitch: sfield.pitch as f32,
            gd_x,
            gd_y,
            wavefront_launches: 0,
            demand_launches: 0,
            vram_free_before: free_before as u64,
            last_roi: (0, 0, (nx as i32) - 1, (ny as i32) - 1),
            hard_perm_dev,
            hard_hole_dev,
            static_neck_dev,
            static_wide_dev,
            static_via_dev,
            demand_trk_dev,
            demand_via_dev,
            demand_drl_dev,
            term_open_dev,
            own_via_open_dev,
            history_dev,
            h_pen_dev,
            v_pen_dev,
            dist_a_dev,
            dist_b_dev,
            blk_active_a_dev,
            blk_active_b_dev,
            blk_list_dev,
            blk_count_dev,
            changed_flag_dev,
            disk_bits_dev,
            disk_cnts_dev,
            scratch_ys_dev,
            scratch_xs_dev,
            scratch_ys_host: Vec::with_capacity(16_384),
            scratch_xs_host: Vec::with_capacity(16_384),
            term_open_scratch: vec![0u8; total],
            own_via_open_scratch: vec![0u8; plane],
            dir_a_dev: None,
            dir_b_dev: None,
            guide_sdf_dev,
            guide_s_param_dev,
            guide_tan_dir_dev,
            guide_enabled: false,
            guide_d_star: 0.0,
            guide_target_s: 1.0,
            guide_release_r: 1.0,
            guide_alpha: 0.0,
            guide_beta: 0.0,
            guide_layer_mask: 0,
        };
        solver
            .kernels
            .launch_fill_dist(&mut solver.dist_a_dev, INF_COST, total)?;
        solver
            .kernels
            .launch_fill_dist(&mut solver.dist_b_dev, INF_COST, total)?;
        solver.ctx.synchronize()?;
        Ok(solver)
    }

    /// Return the GPU device name reported by `nvcuda.dll`.
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Dilate `(ys, xs)` by `offsets` on the GPU using `fd_disk_or_bits` and return unique cells.
    pub fn dilate_disk_gpu(
        &mut self,
        src_cells: &[(i32, i32)],
        offsets: &DiskOffsets,
    ) -> Result<Vec<(i32, i32)>, EngineError> {
        if src_cells.is_empty() || offsets.is_empty() {
            return Ok(Vec::new());
        }
        let ys: Vec<i32> = src_cells.iter().map(|c| c.1).collect();
        let xs: Vec<i32> = src_cells.iter().map(|c| c.0).collect();
        let ys_dev = self.ctx.upload(&ys)?;
        let xs_dev = self.ctx.upload(&xs)?;
        let oy_dev = self.ctx.upload(&offsets.oy)?;
        let ox_dev = self.ctx.upload(&offsets.ox)?;

        self.disk_bits_dev.memset_zero()?;
        self.kernels.launch_fd_disk_or_bits(
            &mut self.disk_bits_dev,
            &ys_dev,
            &xs_dev,
            src_cells.len() as i32,
            1u64,
            &oy_dev,
            &ox_dev,
            offsets.len() as i32,
            self.ny as i32,
            self.nx as i32,
        )?;
        self.demand_launches += 1;
        self.ctx.synchronize()?;

        let host = self.disk_bits_dev.to_vec()?;
        let mut out = Vec::new();
        for y in 0..self.ny {
            let row = y * self.nx;
            for x in 0..self.nx {
                if host[row + x] != 0 {
                    out.push((x as i32, y as i32));
                }
            }
        }
        Ok(out)
    }

    /// Dilate `(ys, xs)` using `fd_disk_counts` on the GPU and return `(gx, gy, count)` cells.
    pub fn dilate_disk_counts_gpu(
        &mut self,
        src_cells: &[(i32, i32)],
        offsets: &DiskOffsets,
    ) -> Result<Vec<(i32, i32, i16)>, EngineError> {
        if src_cells.is_empty() || offsets.is_empty() {
            return Ok(Vec::new());
        }
        let ys: Vec<i32> = src_cells.iter().map(|c| c.1).collect();
        let xs: Vec<i32> = src_cells.iter().map(|c| c.0).collect();
        let ys_dev = self.ctx.upload(&ys)?;
        let xs_dev = self.ctx.upload(&xs)?;
        let oy_dev = self.ctx.upload(&offsets.oy)?;
        let ox_dev = self.ctx.upload(&offsets.ox)?;

        self.disk_cnts_dev.memset_zero()?;
        self.kernels.launch_fd_disk_counts(
            &ys_dev,
            &xs_dev,
            src_cells.len() as i32,
            &oy_dev,
            &ox_dev,
            offsets.len() as i32,
            self.ny as i32,
            self.nx as i32,
            &mut self.disk_cnts_dev,
        )?;
        self.demand_launches += 1;
        self.ctx.synchronize()?;

        let host = self.disk_cnts_dev.to_vec()?;
        let mut out = Vec::new();
        for y in 0..self.ny {
            let row = y * self.nx;
            for x in 0..self.nx {
                let c = host[row + x];
                if c > 0 {
                    out.push((x as i32, y as i32, c.min(i16::MAX as i32) as i16));
                }
            }
        }
        Ok(out)
    }

    fn upload_scatter_coords(&mut self, cells: &[(i32, i32)]) -> Result<i32, EngineError> {
        let n = cells.len();
        if n > self.scratch_ys_dev.len() {
            let new_cap = n.next_power_of_two().max(65_536);
            self.scratch_ys_dev = self.guard.alloc_guarded::<i32>(&self.ctx, new_cap)?;
            self.scratch_xs_dev = self.guard.alloc_guarded::<i32>(&self.ctx, new_cap)?;
        }
        self.scratch_ys_host.clear();
        self.scratch_xs_host.clear();
        self.scratch_ys_host.reserve(n);
        self.scratch_xs_host.reserve(n);
        for &(x, y) in cells {
            self.scratch_xs_host.push(x);
            self.scratch_ys_host.push(y);
        }
        self.scratch_ys_dev
            .copy_from_host_prefix(&self.scratch_ys_host)?;
        self.scratch_xs_dev
            .copy_from_host_prefix(&self.scratch_xs_host)?;
        Ok(n as i32)
    }

    /// Scatter constant `delta` into `static_neck_dev[layer, ys, xs]` via `fd_scatter_i16_const`
    /// using persistent scratch buffers (zero `cuMemAlloc`/`cuMemFree` per net switch).
    pub fn scatter_static_neck_gpu(
        &mut self,
        layer: usize,
        cells: &[(i32, i32)],
        delta: i32,
    ) -> Result<(), EngineError> {
        if cells.is_empty() || delta == 0 || layer >= self.nl {
            return Ok(());
        }
        let n = self.upload_scatter_coords(cells)?;
        self.kernels.launch_fd_scatter_i16_const(
            &mut self.static_neck_dev,
            self.nl as i32,
            layer as i32,
            self.ny as i32,
            self.nx as i32,
            &self.scratch_ys_dev,
            &self.scratch_xs_dev,
            n,
            delta,
        )?;
        self.demand_launches += 1;
        Ok(())
    }

    /// Scatter constant `delta` into 2D `static_via_dev[ys, xs]` via `fd_scatter2d_i16_const`.
    pub fn scatter_static_via_gpu(
        &mut self,
        cells: &[(i32, i32)],
        delta: i32,
    ) -> Result<(), EngineError> {
        if cells.is_empty() || delta == 0 {
            return Ok(());
        }
        let n = self.upload_scatter_coords(cells)?;
        self.kernels.launch_fd_scatter2d_i16_const(
            &mut self.static_via_dev,
            self.ny as i32,
            self.nx as i32,
            &self.scratch_ys_dev,
            &self.scratch_xs_dev,
            n,
            delta,
        )?;
        self.demand_launches += 1;
        Ok(())
    }

    /// Upload global all-obstacles static base arrays once per width bucket.
    pub fn upload_static_base(
        &mut self,
        base_neck: &[i16],
        base_via: &[i16],
    ) -> Result<(), EngineError> {
        self.static_neck_dev.copy_from_host(base_neck)?;
        self.static_via_dev.copy_from_host(base_via)?;
        Ok(())
    }

    /// Upload compact per-net terminal opening masks (`term_open` and `own_via_open`).
    /// Uses `memset_zero` + sparse `write_at` when <= 32 cells, or a single bulk HtoD
    /// transfer from a zero-reset host scratch buffer when larger (never thousands of
    /// 1-byte driver calls).
    pub fn upload_term_open_sparse(
        &mut self,
        term_cells: &[(usize, i32, i32)],
        via_cells: &[(i32, i32)],
    ) -> Result<(), EngineError> {
        let plane = self.ny * self.nx;
        if term_cells.len() <= 32 {
            self.term_open_dev.memset_zero()?;
            for &(l, gx, gy) in term_cells {
                if l < self.nl && gx >= 0 && gx < self.nx as i32 && gy >= 0 && gy < self.ny as i32 {
                    let idx = l * plane + (gy as usize) * self.nx + (gx as usize);
                    self.term_open_dev.write_at(idx, 1u8)?;
                }
            }
        } else {
            for &(l, gx, gy) in term_cells {
                if l < self.nl && gx >= 0 && gx < self.nx as i32 && gy >= 0 && gy < self.ny as i32 {
                    let idx = l * plane + (gy as usize) * self.nx + (gx as usize);
                    self.term_open_scratch[idx] = 1u8;
                }
            }
            self.term_open_dev.copy_from_host(&self.term_open_scratch)?;
            for &(l, gx, gy) in term_cells {
                if l < self.nl && gx >= 0 && gx < self.nx as i32 && gy >= 0 && gy < self.ny as i32 {
                    let idx = l * plane + (gy as usize) * self.nx + (gx as usize);
                    self.term_open_scratch[idx] = 0u8;
                }
            }
        }
        if via_cells.len() <= 32 {
            self.own_via_open_dev.memset_zero()?;
            for &(gx, gy) in via_cells {
                if gx >= 0 && gx < self.nx as i32 && gy >= 0 && gy < self.ny as i32 {
                    let idx = (gy as usize) * self.nx + (gx as usize);
                    self.own_via_open_dev.write_at(idx, 1u8)?;
                }
            }
        } else {
            for &(gx, gy) in via_cells {
                if gx >= 0 && gx < self.nx as i32 && gy >= 0 && gy < self.ny as i32 {
                    let idx = (gy as usize) * self.nx + (gx as usize);
                    self.own_via_open_scratch[idx] = 1u8;
                }
            }
            self.own_via_open_dev
                .copy_from_host(&self.own_via_open_scratch)?;
            for &(gx, gy) in via_cells {
                if gx >= 0 && gx < self.nx as i32 && gy >= 0 && gy < self.ny as i32 {
                    let idx = (gy as usize) * self.nx + (gx as usize);
                    self.own_via_open_scratch[idx] = 0u8;
                }
            }
        }
        Ok(())
    }

    /// Scatter constant `delta` into `demand_trk_dev[layer, ys, xs]` via `fd_scatter_i16_const`.
    pub fn scatter_demand_track_gpu(
        &mut self,
        layer: usize,
        cells: &[(i32, i32)],
        delta: i32,
    ) -> Result<(), EngineError> {
        if cells.is_empty() || delta == 0 || layer >= self.nl {
            return Ok(());
        }
        let n = self.upload_scatter_coords(cells)?;
        self.kernels.launch_fd_scatter_i16_const(
            &mut self.demand_trk_dev,
            self.nl as i32,
            layer as i32,
            self.ny as i32,
            self.nx as i32,
            &self.scratch_ys_dev,
            &self.scratch_xs_dev,
            n,
            delta,
        )?;
        self.demand_launches += 1;
        Ok(())
    }

    /// Scatter constant `delta` into 2D `demand_via_dev[ys, xs]` via `fd_scatter2d_i16_const`.
    pub fn scatter_demand_via_gpu(
        &mut self,
        cells: &[(i32, i32)],
        delta: i32,
    ) -> Result<(), EngineError> {
        if cells.is_empty() || delta == 0 {
            return Ok(());
        }
        let n = self.upload_scatter_coords(cells)?;
        self.kernels.launch_fd_scatter2d_i16_const(
            &mut self.demand_via_dev,
            self.ny as i32,
            self.nx as i32,
            &self.scratch_ys_dev,
            &self.scratch_xs_dev,
            n,
            delta,
        )?;
        self.demand_launches += 1;
        Ok(())
    }

    /// Scatter constant `delta` into 2D `demand_drl_dev[ys, xs]` via `fd_scatter2d_i16_const`.
    pub fn scatter_demand_drl_gpu(
        &mut self,
        cells: &[(i32, i32)],
        delta: i32,
    ) -> Result<(), EngineError> {
        if cells.is_empty() || delta == 0 {
            return Ok(());
        }
        let n = self.upload_scatter_coords(cells)?;
        self.kernels.launch_fd_scatter2d_i16_const(
            &mut self.demand_drl_dev,
            self.ny as i32,
            self.nx as i32,
            &self.scratch_ys_dev,
            &self.scratch_xs_dev,
            n,
            delta,
        )?;
        self.demand_launches += 1;
        Ok(())
    }

    /// Solve shortest path strictly inside ROI `[rx0..=rx1, ry0..=ry1]` (fast local wavefront).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_connection_roi(
        &mut self,
        mode: WavefrontKernelMode,
        sources: &[(usize, i32, i32)],
        targets: &[(usize, i32, i32)],
        roi: (i32, i32, i32, i32),
        via_cost: f32,
        p_fac: f32,
        strict_hard: bool,
        max_iters: usize,
        passable_simple: Option<&[u8]>,
        via_ok_simple: Option<&[u8]>,
        cell_mult_simple: Option<&[f32]>,
    ) -> Result<Option<LatticePath>, EngineError> {
        if sources.is_empty() || targets.is_empty() {
            return Ok(None);
        }
        match mode {
            WavefrontKernelMode::IsotropicResident => self.solve_isotropic_roi(
                sources,
                targets,
                roi,
                via_cost,
                p_fac,
                strict_hard,
                max_iters,
            ),
            _ => self.solve_connection(
                mode,
                sources,
                targets,
                via_cost,
                p_fac,
                strict_hard,
                max_iters,
                passable_simple,
                via_ok_simple,
                cell_mult_simple,
            ),
        }
    }

    /// Reset dynamic per-net static obstacle/opening masks and upload fresh host snapshots.
    pub fn upload_net_context(
        &mut self,
        static_neck: &[i16],
        static_via: &[i16],
        demand_trk: &[i16],
        demand_via: &[i16],
        demand_drl: &[i16],
        term_open: &[u8],
        own_via_open: &[u8],
        history: &[f32],
    ) -> Result<(), EngineError> {
        self.static_neck_dev.copy_from_host(static_neck)?;
        self.static_via_dev.copy_from_host(static_via)?;
        self.demand_trk_dev.copy_from_host(demand_trk)?;
        self.demand_via_dev.copy_from_host(demand_via)?;
        self.demand_drl_dev.copy_from_host(demand_drl)?;
        self.term_open_dev.copy_from_host(term_open)?;
        self.own_via_open_dev.copy_from_host(own_via_open)?;
        self.history_dev.copy_from_host(history)?;
        Ok(())
    }

    /// Upload updated `demand_trk_dev` slice via GPU scatter or full sync.
    pub fn sync_demand_and_history(
        &mut self,
        demand_trk: &[i16],
        demand_via: &[i16],
        demand_drl: &[i16],
        history: &[f32],
    ) -> Result<(), EngineError> {
        self.demand_trk_dev.copy_from_host(demand_trk)?;
        self.demand_via_dev.copy_from_host(demand_via)?;
        self.demand_drl_dev.copy_from_host(demand_drl)?;
        self.history_dev.copy_from_host(history)?;
        Ok(())
    }

    /// Upload the shared 2D guide field once for the entire routing pass.
    /// Footprint = `plane * 4 * 4` bytes (M4: ~1.6 MiB; always < 4 MiB).
    pub fn upload_guide_field(
        &mut self,
        sdf: &[f32],
        s_param: &[f32],
        tan_dir: &[[f32; 2]],
    ) -> Result<(), EngineError> {
        let plane = self.ny * self.nx;
        if sdf.len() == plane && s_param.len() == plane && tan_dir.len() == plane {
            self.guide_sdf_dev.copy_from_host(sdf)?;
            self.guide_s_param_dev.copy_from_host(s_param)?;
            let mut flat = Vec::with_capacity(plane * 2);
            for d in tan_dir {
                flat.push(d[0]);
                flat.push(d[1]);
            }
            self.guide_tan_dir_dev.copy_from_host(&flat)?;
            self.guide_enabled = true;
        }
        Ok(())
    }

    /// Set per-net scalar guide parameters for the directional kernel.
    pub fn set_guide_params(
        &mut self,
        d_star: f32,
        target_s: f32,
        release_r: f32,
        alpha: f32,
        beta: f32,
        layer_mask: i32,
    ) {
        self.guide_d_star = d_star;
        self.guide_target_s = target_s;
        self.guide_release_r = release_r;
        self.guide_alpha = alpha;
        self.guide_beta = beta;
        self.guide_layer_mask = layer_mask;
    }

    /// Upload only the `history_dev` cell-cost multiplier tensor (guide soft potential).
    pub fn sync_history_only(&mut self, history: &[f32]) -> Result<(), EngineError> {
        self.history_dev.copy_from_host(history)?;
        Ok(())
    }

    /// Solve shortest path from `sources` to any cell in `targets` using the configured GPU PTX kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_connection(
        &mut self,
        mode: WavefrontKernelMode,
        sources: &[(usize, i32, i32)],
        targets: &[(usize, i32, i32)],
        via_cost: f32,
        p_fac: f32,
        strict_hard: bool,
        max_iters: usize,
        passable_simple: Option<&[u8]>,
        via_ok_simple: Option<&[u8]>,
        cell_mult_simple: Option<&[f32]>,
    ) -> Result<Option<LatticePath>, EngineError> {
        if sources.is_empty() || targets.is_empty() {
            return Ok(None);
        }
        match mode {
            WavefrontKernelMode::IsotropicResident => self.solve_isotropic_resident(
                sources,
                targets,
                via_cost,
                p_fac,
                strict_hard,
                max_iters,
            ),
            WavefrontKernelMode::SimpleStep => self.solve_simple_step(
                sources,
                targets,
                via_cost,
                max_iters,
                passable_simple,
                via_ok_simple,
                cell_mult_simple,
            ),
            WavefrontKernelMode::DirectionalV22 | WavefrontKernelMode::DirectionalV24 => {
                self.solve_directional(
                    mode == WavefrontKernelMode::DirectionalV24,
                    sources,
                    targets,
                    via_cost,
                    p_fac,
                    strict_hard,
                    max_iters,
                )
            }
        }
    }

    fn solve_isotropic_resident(
        &mut self,
        sources: &[(usize, i32, i32)],
        targets: &[(usize, i32, i32)],
        via_cost: f32,
        p_fac: f32,
        strict_hard: bool,
        max_iters: usize,
    ) -> Result<Option<LatticePath>, EngineError> {
        self.solve_isotropic_roi(
            sources,
            targets,
            (0, 0, (self.nx as i32) - 1, (self.ny as i32) - 1),
            via_cost,
            p_fac,
            strict_hard,
            max_iters,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_isotropic_roi(
        &mut self,
        sources: &[(usize, i32, i32)],
        targets: &[(usize, i32, i32)],
        roi: (i32, i32, i32, i32),
        via_cost: f32,
        p_fac: f32,
        strict_hard: bool,
        max_iters: usize,
    ) -> Result<Option<LatticePath>, EngineError> {
        let plane = self.ny * self.nx;
        let rx0 = roi.0.max(0);
        let ry0 = roi.1.max(0);
        let rx1 = roi.2.min((self.nx as i32) - 1);
        let ry1 = roi.3.min((self.ny as i32) - 1);
        if rx1 < rx0 || ry1 < ry0 {
            return Ok(None);
        }
        let roi_w = (rx1 - rx0 + 1) as usize;
        let roi_h = (ry1 - ry0 + 1) as usize;
        let roi_gd_x = ((roi_w + 15) / 16) as i32;
        let roi_gd_y = ((roi_h + 15) / 16) as i32;
        let roi_blk_plane = (roi_gd_x as usize) * (roi_gd_y as usize);

        // Reset previous ROI (so stale distances outside the new ROI can never leak into backtrack).
        let (prx0, pry0, prx1, pry1) = self.last_roi;
        self.kernels.launch_fill_two_roi(
            &mut self.dist_a_dev,
            &mut self.dist_b_dev,
            self.nl as i32,
            self.ny as i32,
            self.nx as i32,
            prx0,
            pry0,
            prx1,
            pry1,
            INF_COST,
        )?;
        // Also reset current ROI in case it extends past `last_roi`.
        if rx0 < prx0 || ry0 < pry0 || rx1 > prx1 || ry1 > pry1 {
            self.kernels.launch_fill_two_roi(
                &mut self.dist_a_dev,
                &mut self.dist_b_dev,
                self.nl as i32,
                self.ny as i32,
                self.nx as i32,
                rx0,
                ry0,
                rx1,
                ry1,
                INF_COST,
            )?;
        }
        self.last_roi = (rx0, ry0, rx1, ry1);

        self.blk_active_a_dev.memset_zero()?;
        self.blk_active_b_dev.memset_zero()?;
        self.ctx.synchronize()?;

        // Seed only source cells (4 bytes each) and ROI-local active block flags (1 byte each).
        let mut active_blks = Vec::new();
        for &(l, gx, gy) in sources {
            if l < self.nl && gx >= rx0 && gx <= rx1 && gy >= ry0 && gy <= ry1 {
                let idx = l * plane + (gy as usize) * self.nx + (gx as usize);
                self.dist_a_dev.write_at(idx, 0.0f32)?;
                self.dist_b_dev.write_at(idx, 0.0f32)?;
                let bx = ((gx - rx0) as usize) / 16;
                let by = ((gy - ry0) as usize) / 16;
                active_blks.push(l * roi_blk_plane + by * (roi_gd_x as usize) + bx);
            }
        }
        if active_blks.is_empty() {
            return Ok(None);
        }
        active_blks.sort_unstable();
        active_blks.dedup();
        for bidx in active_blks {
            self.blk_active_a_dev.write_at(bidx, 1u8)?;
        }

        let mut use_a_as_in = true;
        let strict_i32 = i32::from(strict_hard);
        // Sync convergence flag every 8 iterations to cut PCIe stalls dramatically.
        let check_every = 8usize;
        for it in 0..max_iters {
            self.blk_count_dev.memset_zero()?;
            if it % check_every == 0 {
                self.changed_flag_dev.memset_zero()?;
            }

            if use_a_as_in {
                self.kernels.launch_compact_run_blocks(
                    &self.blk_active_a_dev,
                    &mut self.blk_active_b_dev,
                    &mut self.blk_list_dev,
                    &mut self.blk_count_dev,
                    self.nl as i32,
                    roi_gd_x,
                    roi_gd_y,
                )?;
            } else {
                self.kernels.launch_compact_run_blocks(
                    &self.blk_active_b_dev,
                    &mut self.blk_active_a_dev,
                    &mut self.blk_list_dev,
                    &mut self.blk_count_dev,
                    self.nl as i32,
                    roi_gd_x,
                    roi_gd_y,
                )?;
            }

            if use_a_as_in {
                self.kernels.launch_wavefront_relax_resident(
                    &self.dist_a_dev,
                    &mut self.dist_b_dev,
                    &self.hard_perm_dev,
                    &self.hard_hole_dev,
                    &self.static_neck_dev,
                    &self.static_wide_dev,
                    &self.static_via_dev,
                    &self.demand_trk_dev,
                    &self.demand_via_dev,
                    &self.demand_drl_dev,
                    &self.term_open_dev,
                    &self.own_via_open_dev,
                    &self.history_dev,
                    &self.h_pen_dev,
                    &self.v_pen_dev,
                    self.nl as i32,
                    self.ny as i32,
                    self.nx as i32,
                    self.pitch,
                    via_cost,
                    p_fac,
                    1.0,
                    strict_i32,
                    rx0,
                    ry0,
                    rx1,
                    ry1,
                    &mut self.changed_flag_dev,
                    &self.blk_active_a_dev,
                    &mut self.blk_active_b_dev,
                    roi_gd_x,
                    roi_gd_y,
                    2,
                    &self.blk_list_dev,
                    0,
                    &self.blk_count_dev,
                )?;
            } else {
                self.kernels.launch_wavefront_relax_resident(
                    &self.dist_b_dev,
                    &mut self.dist_a_dev,
                    &self.hard_perm_dev,
                    &self.hard_hole_dev,
                    &self.static_neck_dev,
                    &self.static_wide_dev,
                    &self.static_via_dev,
                    &self.demand_trk_dev,
                    &self.demand_via_dev,
                    &self.demand_drl_dev,
                    &self.term_open_dev,
                    &self.own_via_open_dev,
                    &self.history_dev,
                    &self.h_pen_dev,
                    &self.v_pen_dev,
                    self.nl as i32,
                    self.ny as i32,
                    self.nx as i32,
                    self.pitch,
                    via_cost,
                    p_fac,
                    1.0,
                    strict_i32,
                    rx0,
                    ry0,
                    rx1,
                    ry1,
                    &mut self.changed_flag_dev,
                    &self.blk_active_b_dev,
                    &mut self.blk_active_a_dev,
                    roi_gd_x,
                    roi_gd_y,
                    2,
                    &self.blk_list_dev,
                    0,
                    &self.blk_count_dev,
                )?;
            }
            self.wavefront_launches += 1;
            use_a_as_in = !use_a_as_in;
            if (it + 1) % check_every == 0 {
                self.ctx.synchronize()?;
                if self.changed_flag_dev.to_vec()?[0] == 0 {
                    break;
                }
            }
        }
        self.ctx.synchronize()?;

        // Backtrack directly on the GPU via `backtrack_resident_kernel`.
        let final_dist = if use_a_as_in {
            &self.dist_a_dev
        } else {
            &self.dist_b_dev
        };
        let mut tgt_flat = Vec::with_capacity(targets.len() * 3);
        for &(l, gx, gy) in targets {
            tgt_flat.push(l as i32);
            tgt_flat.push(gx);
            tgt_flat.push(gy);
        }
        let tgt_dev = self.ctx.upload(&tgt_flat)?;
        let max_steps = (self.nx + self.ny) * self.nl * 4 + 64;
        let mut out_path_dev = self.ctx.alloc_zeroed::<i32>(max_steps * 3)?;
        let mut out_len_dev = self.ctx.alloc_zeroed::<i32>(1)?;

        self.kernels.launch_backtrack_resident(
            final_dist,
            &self.hard_hole_dev,
            &self.static_via_dev,
            &self.demand_via_dev,
            &self.demand_drl_dev,
            &self.own_via_open_dev,
            strict_i32,
            self.nl as i32,
            self.ny as i32,
            self.nx as i32,
            &tgt_dev,
            targets.len() as i32,
            max_steps as i32,
            &mut out_path_dev,
            &mut out_len_dev,
        )?;
        self.ctx.synchronize()?;

        let path_len = out_len_dev.to_vec()?[0] as usize;
        if path_len == 0 {
            return Ok(None);
        }
        let raw_path = out_path_dev.to_vec()?;
        let mut steps = Vec::with_capacity(path_len);
        for i in 0..path_len {
            let l = raw_path[i * 3] as usize;
            let gx = raw_path[i * 3 + 1];
            let gy = raw_path[i * 3 + 2];
            steps.push((l, gx, gy));
        }
        steps.reverse(); // source -> target
        Ok(Some(LatticePath { steps, cost: 0.0 }))
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_simple_step(
        &mut self,
        sources: &[(usize, i32, i32)],
        targets: &[(usize, i32, i32)],
        via_cost: f32,
        max_iters: usize,
        passable_simple: Option<&[u8]>,
        via_ok_simple: Option<&[u8]>,
        cell_mult_simple: Option<&[f32]>,
    ) -> Result<Option<LatticePath>, EngineError> {
        let plane = self.ny * self.nx;
        let total = self.nl * plane;
        let pass_host = match passable_simple {
            Some(p) => p.to_vec(),
            None => vec![1u8; total],
        };
        let mut pass_pinned = pass_host;
        let mut init_a = vec![INF_COST; total];
        for &(l, gx, gy) in sources {
            if l < self.nl && gx >= 0 && gx < self.nx as i32 && gy >= 0 && gy < self.ny as i32 {
                let idx = l * plane + (gy as usize) * self.nx + (gx as usize);
                init_a[idx] = 0.0;
                pass_pinned[idx] = 0; // pin source cell at 0.0
            }
        }
        let via_host = via_ok_simple
            .map(|v| v.to_vec())
            .unwrap_or_else(|| vec![1u8; plane]);
        let mult_host = cell_mult_simple
            .map(|m| m.to_vec())
            .unwrap_or_else(|| vec![1.0f32; total]);

        let pass_dev = self.ctx.upload(&pass_pinned)?;
        let via_dev = self.ctx.upload(&via_host)?;
        let mult_dev = self.ctx.upload(&mult_host)?;
        self.dist_a_dev.copy_from_host(&init_a)?;
        self.dist_b_dev.copy_from_host(&init_a)?;

        let mut use_a = true;
        for _ in 0..max_iters {
            self.changed_flag_dev.memset_zero()?;
            if use_a {
                self.kernels.launch_wavefront_relax_step(
                    &self.dist_a_dev,
                    &mut self.dist_b_dev,
                    &pass_dev,
                    &via_dev,
                    &mult_dev,
                    &self.h_pen_dev,
                    &self.v_pen_dev,
                    self.nl as i32,
                    self.ny as i32,
                    self.nx as i32,
                    self.pitch,
                    via_cost,
                    0,
                    0,
                    (self.nx - 1) as i32,
                    (self.ny - 1) as i32,
                    &mut self.changed_flag_dev,
                )?;
            } else {
                self.kernels.launch_wavefront_relax_step(
                    &self.dist_b_dev,
                    &mut self.dist_a_dev,
                    &pass_dev,
                    &via_dev,
                    &mult_dev,
                    &self.h_pen_dev,
                    &self.v_pen_dev,
                    self.nl as i32,
                    self.ny as i32,
                    self.nx as i32,
                    self.pitch,
                    via_cost,
                    0,
                    0,
                    (self.nx - 1) as i32,
                    (self.ny - 1) as i32,
                    &mut self.changed_flag_dev,
                )?;
            }
            self.wavefront_launches += 1;
            self.ctx.synchronize()?;
            use_a = !use_a;
            if self.changed_flag_dev.to_vec()?[0] == 0 {
                break;
            }
        }

        let dist_host = if use_a {
            self.dist_a_dev.to_vec()?
        } else {
            self.dist_b_dev.to_vec()?
        };
        Ok(backtrack_isotropic_host(
            &dist_host,
            &via_host,
            self.nl,
            self.ny,
            self.nx,
            targets,
        ))
    }

    fn ensure_dir_buffers(&mut self) -> Result<(), EngineError> {
        let len = self.nl * 9 * self.ny * self.nx;
        if self.dir_a_dev.is_none() {
            let a = self.guard.alloc_guarded::<f32>(&self.ctx, len)?;
            let b = self.guard.alloc_guarded::<f32>(&self.ctx, len)?;
            self.dir_a_dev = Some(a);
            self.dir_b_dev = Some(b);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_directional(
        &mut self,
        use_v24: bool,
        sources: &[(usize, i32, i32)],
        targets: &[(usize, i32, i32)],
        via_cost: f32,
        p_fac: f32,
        strict_hard: bool,
        max_iters: usize,
    ) -> Result<Option<LatticePath>, EngineError> {
        self.ensure_dir_buffers()?;
        let plane = self.ny * self.nx;
        let len = self.nl * 9 * plane;
        let mut init = vec![INF_COST; len];
        let blk_plane = (self.gd_x as usize) * (self.gd_y as usize);
        let mut blk_prev = vec![0u8; self.nl * blk_plane];

        for &(l, gx, gy) in sources {
            if l < self.nl && gx >= 0 && gx < self.nx as i32 && gy >= 0 && gy < self.ny as i32 {
                // Seed ANY heading (h = 8) at source cells.
                let idx = l * 9 * plane + 8 * plane + (gy as usize) * self.nx + (gx as usize);
                init[idx] = 0.0;
                let bx = (gx as usize) / 16;
                let by = (gy as usize) / 16;
                blk_prev[l * blk_plane + by * (self.gd_x as usize) + bx] = 1;
            }
        }

        let dir_a = self.dir_a_dev.as_mut().unwrap();
        let dir_b = self.dir_b_dev.as_mut().unwrap();
        dir_a.copy_from_host(&init)?;
        dir_b.copy_from_host(&init)?;
        self.blk_active_a_dev.copy_from_host(&blk_prev)?;
        self.blk_active_b_dev.memset_zero()?;

        let strict_i32 = i32::from(strict_hard);
        let rx0 = 0i32;
        let ry0 = 0i32;
        let rx1 = (self.nx - 1) as i32;
        let ry1 = (self.ny - 1) as i32;
        let mut use_a = true;

        for _ in 0..max_iters {
            self.changed_flag_dev.memset_zero()?;
            let (d_in, d_out, b_prev, b_next) = if use_a {
                (
                    self.dir_a_dev.as_ref().unwrap(),
                    self.dir_b_dev.as_mut().unwrap(),
                    &self.blk_active_a_dev,
                    &mut self.blk_active_b_dev,
                )
            } else {
                (
                    self.dir_b_dev.as_ref().unwrap(),
                    self.dir_a_dev.as_mut().unwrap(),
                    &self.blk_active_b_dev,
                    &mut self.blk_active_a_dev,
                )
            };
            if use_v24 {
                self.kernels.launch_v24_wavefront_relax_dir(
                    d_in,
                    d_out,
                    &self.hard_perm_dev,
                    &self.hard_hole_dev,
                    &self.static_neck_dev,
                    &self.static_wide_dev,
                    &self.static_via_dev,
                    &self.demand_trk_dev,
                    &self.demand_via_dev,
                    &self.demand_drl_dev,
                    &self.term_open_dev,
                    &self.own_via_open_dev,
                    &self.history_dev,
                    &self.h_pen_dev,
                    &self.v_pen_dev,
                    self.nl as i32,
                    self.ny as i32,
                    self.nx as i32,
                    self.pitch,
                    via_cost,
                    p_fac,
                    1.0,
                    strict_i32,
                    rx0,
                    ry0,
                    rx1,
                    ry1,
                    &mut self.changed_flag_dev,
                    b_prev,
                    b_next,
                    self.gd_x,
                    self.gd_y,
                    &self.guide_sdf_dev,
                    &self.guide_s_param_dev,
                    &self.guide_tan_dir_dev,
                    i32::from(self.guide_enabled),
                    self.guide_d_star,
                    self.guide_target_s,
                    self.guide_release_r,
                    self.guide_alpha,
                    self.guide_beta,
                    self.guide_layer_mask,
                )?;
            } else {
                self.kernels.launch_wavefront_relax_resident_dir(
                    d_in,
                    d_out,
                    &self.hard_perm_dev,
                    &self.hard_hole_dev,
                    &self.static_neck_dev,
                    &self.static_wide_dev,
                    &self.static_via_dev,
                    &self.demand_trk_dev,
                    &self.demand_via_dev,
                    &self.demand_drl_dev,
                    &self.term_open_dev,
                    &self.own_via_open_dev,
                    &self.history_dev,
                    &self.h_pen_dev,
                    &self.v_pen_dev,
                    self.nl as i32,
                    self.ny as i32,
                    self.nx as i32,
                    self.pitch,
                    via_cost,
                    p_fac,
                    1.0,
                    strict_i32,
                    rx0,
                    ry0,
                    rx1,
                    ry1,
                    &mut self.changed_flag_dev,
                    b_prev,
                    b_next,
                    self.gd_x,
                    self.gd_y,
                    0,
                    &self.blk_list_dev,
                    0,
                )?;
            }
            self.wavefront_launches += 1;
            self.ctx.synchronize()?;
            use_a = !use_a;
            if self.changed_flag_dev.to_vec()?[0] == 0 {
                break;
            }
        }

        let dir_host = if use_a {
            self.dir_a_dev.as_ref().unwrap().to_vec()?
        } else {
            self.dir_b_dev.as_ref().unwrap().to_vec()?
        };
        let hard_hole = self.hard_hole_dev.to_vec()?;
        let static_via = self.static_via_dev.to_vec()?;
        let demand_via = self.demand_via_dev.to_vec()?;
        let demand_drl = self.demand_drl_dev.to_vec()?;
        let own_via_open = self.own_via_open_dev.to_vec()?;

        // Collapse heading dimension to minimum cost per (layer, y, x) for clean steepest-descent backtrack.
        let mut flat = vec![INF_COST; self.nl * plane];
        for l in 0..self.nl {
            for xy in 0..plane {
                let mut best = INF_COST;
                for h in 0..9 {
                    let v = dir_host[l * 9 * plane + h * plane + xy];
                    if v < best {
                        best = v;
                    }
                }
                flat[l * plane + xy] = best;
            }
        }
        let mut via_ok = vec![0u8; plane];
        for xy in 0..plane {
            let ok = own_via_open[xy] != 0
                || (hard_hole[xy] == 0
                    && static_via[xy] <= 0
                    && demand_drl[xy] <= 0
                    && (!strict_hard || demand_via[xy] <= 0));
            via_ok[xy] = u8::from(ok);
        }
        Ok(backtrack_isotropic_host(
            &flat, &via_ok, self.nl, self.ny, self.nx, targets,
        ))
    }

    pub fn peak_tracked_bytes(&self) -> u64 {
        self.guard.peak_tracked_bytes()
    }

    pub fn cap_mb(&self) -> u64 {
        self.guard.cap_mb()
    }

    pub fn free_vram_bytes(&self) -> Result<u64, EngineError> {
        let (free, _) = self.ctx.mem_info().map_err(EngineError::Cuda)?;
        Ok(free as u64)
    }
}

fn backtrack_isotropic_host(
    dist: &[f32],
    via_ok: &[u8],
    nl: usize,
    ny: usize,
    nx: usize,
    targets: &[(usize, i32, i32)],
) -> Option<LatticePath> {
    let plane = ny * nx;
    let mut best_v = 5.0e5f32;
    let mut best = None;
    for &(tl, tx, ty) in targets {
        if tl < nl && tx >= 0 && tx < nx as i32 && ty >= 0 && ty < ny as i32 {
            let v = dist[tl * plane + (ty as usize) * nx + (tx as usize)];
            if v < best_v {
                best_v = v;
                best = Some((tl, tx, ty));
            }
        }
    }
    let (mut l, mut gx, mut gy) = best?;
    let mut cur_v = best_v;
    let mut steps = vec![(l, gx, gy)];
    let mut visited = HashSet::new();
    visited.insert((l, gx, gy));
    let dxs = [1i32, -1, 0, 0, 1, 1, -1, -1];
    let dys = [0i32, 0, 1, -1, 1, -1, 1, -1];
    let max_steps = (nx + ny) * nl * 4 + 64;

    for _ in 0..max_steps {
        if cur_v <= 1e-4 {
            steps.reverse();
            return Some(LatticePath {
                steps,
                cost: best_v,
            });
        }
        let mut next_v = cur_v - 1e-4;
        let mut next_cand: Option<(usize, i32, i32)> = None;
        for d in 0..8 {
            let nx_c = gx + dxs[d];
            let ny_c = gy + dys[d];
            if nx_c >= 0 && nx_c < nx as i32 && ny_c >= 0 && ny_c < ny as i32 {
                let nv = dist[l * plane + (ny_c as usize) * nx + (nx_c as usize)];
                if nv < next_v && !visited.contains(&(l, nx_c, ny_c)) {
                    next_v = nv;
                    next_cand = Some((l, nx_c, ny_c));
                }
            }
        }
        let xy = (gy as usize) * nx + (gx as usize);
        if via_ok[xy] != 0 {
            for l2 in 0..nl {
                if l2 == l {
                    continue;
                }
                let nv = dist[l2 * plane + xy];
                if nv < next_v && !visited.contains(&(l2, gx, gy)) {
                    next_v = nv;
                    next_cand = Some((l2, gx, gy));
                }
            }
        }
        let Some((nl_b, ngx_b, ngy_b)) = next_cand else {
            break;
        };
        l = nl_b;
        gx = ngx_b;
        gy = ngy_b;
        cur_v = next_v;
        visited.insert((l, gx, gy));
        steps.push((l, gx, gy));
    }
    None
}
