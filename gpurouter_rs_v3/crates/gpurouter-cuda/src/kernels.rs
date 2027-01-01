// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Embedded precompiled PTX modules and typed kernel launch helpers.
//!
//! Zero runtime NVRTC, zero runtime Python: all PTX text is embedded at compile
//! time via `include_str!` and JIT-compiled by the NVIDIA driver via
//! `cuModuleLoadDataEx`.

use std::collections::HashMap;
use std::ffi::c_void;

use crate::driver::{CuDevicePtr, CudaContext, CudaFunction, CudaModule, DeviceBuffer};
use crate::CudaError;

pub const PTX_WAVEFRONT_CORE: &str = include_str!("../ptx/wavefront_core.ptx");
pub const PTX_WAVEFRONT_DIR_V22: &str = include_str!("../ptx/wavefront_dir_v22.ptx");
pub const PTX_WAVEFRONT_DIR_V24: &str = include_str!("../ptx/wavefront_dir_v24.ptx");

pub const CORE_KERNEL_NAMES: &[&str] = &[
    "fill_dist_kernel",
    "wavefront_relax_step",
    "wavefront_relax_resident",
    "compact_run_blocks",
    "backtrack_resident_kernel",
    "scatter_add_i16_roi_cnts",
    "scatter_add_i16_roi_const",
    "fd_scatter_i16_const",
    "fd_scatter_i16_cnts",
    "fd_scatter2d_i16_const",
    "fd_scatter2d_i16_cnts",
    "fd_disk_counts",
    "fd_disk_or_bits",
    "init_batch_rois_kernel",
    "seed_batch_sources_kernel",
    "wavefront_relax_batch_resident",
    "backtrack_batch_resident_kernel",
    "batch_convergence_reduce",
    "converge_probe",
    "fill_two_roi",
    "wf_seed_queue",
    "wf_queue_persistent",
];

pub const DIR_V22_KERNEL_NAMES: &[&str] = &["wavefront_relax_resident_dir"];
pub const DIR_V24_KERNEL_NAMES: &[&str] = &["v24_wavefront_relax_dir"];

/// All embedded PTX modules loaded onto a live `CudaContext`.
pub struct KernelLibrary {
    _core_module: CudaModule,
    _dir_v22_module: CudaModule,
    _dir_v24_module: CudaModule,
    functions: HashMap<&'static str, CudaFunction>,
}

impl KernelLibrary {
    /// Load all embedded PTX modules via `cuModuleLoadDataEx` and resolve all 24 kernel entries.
    pub fn load(ctx: &CudaContext) -> Result<Self, CudaError> {
        let core_module = ctx.load_ptx(PTX_WAVEFRONT_CORE)?;
        let dir_v22_module = ctx.load_ptx(PTX_WAVEFRONT_DIR_V22)?;
        let dir_v24_module = ctx.load_ptx(PTX_WAVEFRONT_DIR_V24)?;

        let mut functions = HashMap::with_capacity(
            CORE_KERNEL_NAMES.len() + DIR_V22_KERNEL_NAMES.len() + DIR_V24_KERNEL_NAMES.len(),
        );
        for &name in CORE_KERNEL_NAMES {
            functions.insert(name, core_module.get_function(name)?);
        }
        for &name in DIR_V22_KERNEL_NAMES {
            functions.insert(name, dir_v22_module.get_function(name)?);
        }
        for &name in DIR_V24_KERNEL_NAMES {
            functions.insert(name, dir_v24_module.get_function(name)?);
        }

        Ok(Self {
            _core_module: core_module,
            _dir_v22_module: dir_v22_module,
            _dir_v24_module: dir_v24_module,
            functions,
        })
    }

    pub fn kernel_count(&self) -> usize {
        self.functions.len()
    }

    pub fn get_function(&self, name: &str) -> Option<&CudaFunction> {
        self.functions.get(name)
    }

    fn require(&self, name: &'static str) -> Result<&CudaFunction, CudaError> {
        self.functions.get(name).ok_or_else(|| CudaError::SymbolNotFound {
            library: "embedded_ptx".to_owned(),
            symbol: name.to_owned(),
        })
    }

    /// Launch `fill_dist_kernel(buf, val, n)`.
    pub fn launch_fill_dist(
        &self,
        buf: &mut DeviceBuffer<f32>,
        val: f32,
        n: usize,
    ) -> Result<(), CudaError> {
        if n == 0 {
            return Ok(());
        }
        let func = self.require("fill_dist_kernel")?;
        let mut buf_ptr: CuDevicePtr = buf.as_device_ptr();
        let mut val_arg: f32 = val;
        let mut n_arg: usize = n;
        let block = 256u32;
        let grid = ((n + block as usize - 1) / block as usize) as u32;
        let mut params = [
            (&mut buf_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut val_arg as *mut f32).cast::<c_void>(),
            (&mut n_arg as *mut usize).cast::<c_void>(),
        ];
        unsafe { func.launch((grid, 1, 1), (block, 1, 1), 0, &mut params) }
    }

    /// Launch `fill_two_roi(a, b, nl, ny, nx, rx0, ry0, rx1, ry1, v)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fill_two_roi(
        &self,
        a: &mut DeviceBuffer<f32>,
        b: &mut DeviceBuffer<f32>,
        nl: i32,
        ny: i32,
        nx: i32,
        rx0: i32,
        ry0: i32,
        rx1: i32,
        ry1: i32,
        val: f32,
    ) -> Result<(), CudaError> {
        let total = nl * (ry1 - ry0 + 1) * (rx1 - rx0 + 1);
        if total <= 0 {
            return Ok(());
        }
        let func = self.require("fill_two_roi")?;
        let mut a_ptr = a.as_device_ptr();
        let mut b_ptr = b.as_device_ptr();
        let mut nl_arg = nl;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut rx0_arg = rx0;
        let mut ry0_arg = ry0;
        let mut rx1_arg = rx1;
        let mut ry1_arg = ry1;
        let mut val_arg = val;
        let grid = ((total as u32) + 255) / 256;
        let mut params = [
            (&mut a_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut b_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nl_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut rx0_arg as *mut i32).cast::<c_void>(),
            (&mut ry0_arg as *mut i32).cast::<c_void>(),
            (&mut rx1_arg as *mut i32).cast::<c_void>(),
            (&mut ry1_arg as *mut i32).cast::<c_void>(),
            (&mut val_arg as *mut f32).cast::<c_void>(),
        ];
        unsafe { func.launch((grid.min(1024), 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Launch `fd_scatter_i16_const(grid, nl, li, ny, nx, ys, xs, n, delta)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fd_scatter_i16_const(
        &self,
        grid_buf: &mut DeviceBuffer<i16>,
        nl: i32,
        li: i32,
        ny: i32,
        nx: i32,
        ys: &DeviceBuffer<i32>,
        xs: &DeviceBuffer<i32>,
        n: i32,
        delta: i32,
    ) -> Result<(), CudaError> {
        if n <= 0 {
            return Ok(());
        }
        let func = self.require("fd_scatter_i16_const")?;
        let mut g_ptr = grid_buf.as_device_ptr();
        let mut nl_arg = nl;
        let mut li_arg = li;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut ys_ptr = ys.as_device_ptr();
        let mut xs_ptr = xs.as_device_ptr();
        let mut n_arg = n;
        let mut delta_arg = delta;
        let grid = ((n as u32) + 255) / 256;
        let mut params = [
            (&mut g_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nl_arg as *mut i32).cast::<c_void>(),
            (&mut li_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut ys_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut xs_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut n_arg as *mut i32).cast::<c_void>(),
            (&mut delta_arg as *mut i32).cast::<c_void>(),
        ];
        unsafe { func.launch((grid, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Launch `fd_scatter2d_i16_const(grid, ny, nx, ys, xs, n, delta)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fd_scatter2d_i16_const(
        &self,
        grid_buf: &mut DeviceBuffer<i16>,
        ny: i32,
        nx: i32,
        ys: &DeviceBuffer<i32>,
        xs: &DeviceBuffer<i32>,
        n: i32,
        delta: i32,
    ) -> Result<(), CudaError> {
        if n <= 0 {
            return Ok(());
        }
        let func = self.require("fd_scatter2d_i16_const")?;
        let mut g_ptr = grid_buf.as_device_ptr();
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut ys_ptr = ys.as_device_ptr();
        let mut xs_ptr = xs.as_device_ptr();
        let mut n_arg = n;
        let mut delta_arg = delta;
        let grid = ((n as u32) + 255) / 256;
        let mut params = [
            (&mut g_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut ys_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut xs_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut n_arg as *mut i32).cast::<c_void>(),
            (&mut delta_arg as *mut i32).cast::<c_void>(),
        ];
        unsafe { func.launch((grid, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Launch `fd_scatter_i16_cnts(grid, nl, li, ny, nx, ys, xs, cnts, n, sign)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fd_scatter_i16_cnts(
        &self,
        grid_buf: &mut DeviceBuffer<i16>,
        nl: i32,
        li: i32,
        ny: i32,
        nx: i32,
        ys: &DeviceBuffer<i32>,
        xs: &DeviceBuffer<i32>,
        cnts: &DeviceBuffer<i16>,
        n: i32,
        sign: i32,
    ) -> Result<(), CudaError> {
        if n <= 0 {
            return Ok(());
        }
        let func = self.require("fd_scatter_i16_cnts")?;
        let mut g_ptr = grid_buf.as_device_ptr();
        let mut nl_arg = nl;
        let mut li_arg = li;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut ys_ptr = ys.as_device_ptr();
        let mut xs_ptr = xs.as_device_ptr();
        let mut cnts_ptr = cnts.as_device_ptr();
        let mut n_arg = n;
        let mut sign_arg = sign;
        let grid = ((n as u32) + 255) / 256;
        let mut params = [
            (&mut g_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nl_arg as *mut i32).cast::<c_void>(),
            (&mut li_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut ys_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut xs_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut cnts_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut n_arg as *mut i32).cast::<c_void>(),
            (&mut sign_arg as *mut i32).cast::<c_void>(),
        ];
        unsafe { func.launch((grid, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Launch `fd_disk_counts(ys, xs, n, oy, ox, noff, ny, nx, out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fd_disk_counts(
        &self,
        ys: &DeviceBuffer<i32>,
        xs: &DeviceBuffer<i32>,
        n: i32,
        oy: &DeviceBuffer<i32>,
        ox: &DeviceBuffer<i32>,
        noff: i32,
        ny: i32,
        nx: i32,
        out: &mut DeviceBuffer<i32>,
    ) -> Result<(), CudaError> {
        let total = (n as u64) * (noff as u64);
        if total == 0 {
            return Ok(());
        }
        let func = self.require("fd_disk_counts")?;
        let mut ys_ptr = ys.as_device_ptr();
        let mut xs_ptr = xs.as_device_ptr();
        let mut n_arg = n;
        let mut oy_ptr = oy.as_device_ptr();
        let mut ox_ptr = ox.as_device_ptr();
        let mut noff_arg = noff;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut out_ptr = out.as_device_ptr();
        let grid = ((total + 255) / 256).min(4096) as u32;
        let mut params = [
            (&mut ys_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut xs_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut n_arg as *mut i32).cast::<c_void>(),
            (&mut oy_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ox_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut noff_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut out_ptr as *mut CuDevicePtr).cast::<c_void>(),
        ];
        unsafe { func.launch((grid, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Launch `fd_disk_or_bits(out, ys, xs, n, bit, oy, ox, noff, ny, nx)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fd_disk_or_bits(
        &self,
        out: &mut DeviceBuffer<u64>,
        ys: &DeviceBuffer<i32>,
        xs: &DeviceBuffer<i32>,
        n: i32,
        bit: u64,
        oy: &DeviceBuffer<i32>,
        ox: &DeviceBuffer<i32>,
        noff: i32,
        ny: i32,
        nx: i32,
    ) -> Result<(), CudaError> {
        let total = (n as u64) * (noff as u64);
        if total == 0 {
            return Ok(());
        }
        let func = self.require("fd_disk_or_bits")?;
        let mut out_ptr = out.as_device_ptr();
        let mut ys_ptr = ys.as_device_ptr();
        let mut xs_ptr = xs.as_device_ptr();
        let mut n_arg = n;
        let mut bit_arg = bit;
        let mut oy_ptr = oy.as_device_ptr();
        let mut ox_ptr = ox.as_device_ptr();
        let mut noff_arg = noff;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let grid = ((total + 255) / 256).min(4096) as u32;
        let mut params = [
            (&mut out_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ys_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut xs_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut n_arg as *mut i32).cast::<c_void>(),
            (&mut bit_arg as *mut u64).cast::<c_void>(),
            (&mut oy_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ox_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut noff_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
        ];
        unsafe { func.launch((grid, 1, 1), (256, 1, 1), 0, &mut params) }
    }

    /// Launch `wavefront_relax_step(...)` over ROI `[rx0..=rx1, ry0..=ry1]` across `nl` layers.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_wavefront_relax_step(
        &self,
        dist_in: &DeviceBuffer<f32>,
        dist_out: &mut DeviceBuffer<f32>,
        passable: &DeviceBuffer<u8>,
        via_ok: &DeviceBuffer<u8>,
        cell_mult: &DeviceBuffer<f32>,
        h_pen: &DeviceBuffer<f32>,
        v_pen: &DeviceBuffer<f32>,
        nl: i32,
        ny: i32,
        nx: i32,
        pitch: f32,
        via_cost: f32,
        rx0: i32,
        ry0: i32,
        rx1: i32,
        ry1: i32,
        changed_flag: &mut DeviceBuffer<i32>,
    ) -> Result<(), CudaError> {
        let w = rx1 - rx0 + 1;
        let h = ry1 - ry0 + 1;
        if w <= 0 || h <= 0 || nl <= 0 {
            return Ok(());
        }
        let func = self.require("wavefront_relax_step")?;
        let mut din_ptr = dist_in.as_device_ptr();
        let mut dout_ptr = dist_out.as_device_ptr();
        let mut pass_ptr = passable.as_device_ptr();
        let mut via_ptr = via_ok.as_device_ptr();
        let mut mult_ptr = cell_mult.as_device_ptr();
        let mut hp_ptr = h_pen.as_device_ptr();
        let mut vp_ptr = v_pen.as_device_ptr();
        let mut nl_arg = nl;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut pitch_arg = pitch;
        let mut via_cost_arg = via_cost;
        let mut rx0_arg = rx0;
        let mut ry0_arg = ry0;
        let mut rx1_arg = rx1;
        let mut ry1_arg = ry1;
        let mut chg_ptr = changed_flag.as_device_ptr();
        let bx = 16u32;
        let by = 16u32;
        let gx = ((w as u32) + bx - 1) / bx;
        let gy = ((h as u32) + by - 1) / by;
        let mut params = [
            (&mut din_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut dout_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut pass_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut via_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut mult_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hp_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut vp_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nl_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut pitch_arg as *mut f32).cast::<c_void>(),
            (&mut via_cost_arg as *mut f32).cast::<c_void>(),
            (&mut rx0_arg as *mut i32).cast::<c_void>(),
            (&mut ry0_arg as *mut i32).cast::<c_void>(),
            (&mut rx1_arg as *mut i32).cast::<c_void>(),
            (&mut ry1_arg as *mut i32).cast::<c_void>(),
            (&mut chg_ptr as *mut CuDevicePtr).cast::<c_void>(),
        ];
        unsafe { func.launch((gx, gy, nl as u32), (bx, by, 1), 0, &mut params) }
    }

    /// Launch `compact_run_blocks(blk_active_prev, blk_active_next, blk_list, blk_count, nl, gd_x, gd_y)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_compact_run_blocks(
        &self,
        blk_active_prev: &DeviceBuffer<u8>,
        blk_active_next: &mut DeviceBuffer<u8>,
        blk_list: &mut DeviceBuffer<i32>,
        blk_count: &mut DeviceBuffer<i32>,
        nl: i32,
        gd_x: i32,
        gd_y: i32,
    ) -> Result<(), CudaError> {
        let total = nl * gd_x * gd_y;
        if total <= 0 {
            return Ok(());
        }
        let func = self.require("compact_run_blocks")?;
        let mut prev_ptr = blk_active_prev.as_device_ptr();
        let mut next_ptr = blk_active_next.as_device_ptr();
        let mut list_ptr = blk_list.as_device_ptr();
        let mut cnt_ptr = blk_count.as_device_ptr();
        let mut nl_arg = nl;
        let mut gdx_arg = gd_x;
        let mut gdy_arg = gd_y;
        let block = 256u32;
        let grid = ((total as u32) + block - 1) / block;
        let mut params = [
            (&mut prev_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut next_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut list_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut cnt_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nl_arg as *mut i32).cast::<c_void>(),
            (&mut gdx_arg as *mut i32).cast::<c_void>(),
            (&mut gdy_arg as *mut i32).cast::<c_void>(),
        ];
        unsafe { func.launch((grid, 1, 1), (block, 1, 1), 0, &mut params) }
    }

    /// Launch `wavefront_relax_resident(...)` using `use_list` = 0 (full ROI), 1 (host count), or 2 (device count).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_wavefront_relax_resident(
        &self,
        dist_in: &DeviceBuffer<f32>,
        dist_out: &mut DeviceBuffer<f32>,
        hard_perm: &DeviceBuffer<u8>,
        hard_hole: &DeviceBuffer<u8>,
        static_neck: &DeviceBuffer<i16>,
        static_wide: &DeviceBuffer<i16>,
        static_via: &DeviceBuffer<i16>,
        demand_trk: &DeviceBuffer<i16>,
        demand_via: &DeviceBuffer<i16>,
        demand_drl: &DeviceBuffer<i16>,
        term_open: &DeviceBuffer<u8>,
        own_via_open: &DeviceBuffer<u8>,
        history_cost: &DeviceBuffer<f32>,
        h_pen: &DeviceBuffer<f32>,
        v_pen: &DeviceBuffer<f32>,
        nl: i32,
        ny: i32,
        nx: i32,
        pitch: f32,
        via_cost: f32,
        p_fac: f32,
        wide_pen: f32,
        strict_hard: i32,
        rx0: i32,
        ry0: i32,
        rx1: i32,
        ry1: i32,
        changed_flag: &mut DeviceBuffer<i32>,
        blk_active_prev: &DeviceBuffer<u8>,
        blk_active_next: &mut DeviceBuffer<u8>,
        gd_x: i32,
        gd_y: i32,
        use_list: i32,
        blk_list: &DeviceBuffer<i32>,
        n_run: i32,
        blk_count: &DeviceBuffer<i32>,
    ) -> Result<(), CudaError> {
        if gd_x <= 0 || gd_y <= 0 || nl <= 0 {
            return Ok(());
        }
        let func = self.require("wavefront_relax_resident")?;
        let mut din_ptr = dist_in.as_device_ptr();
        let mut dout_ptr = dist_out.as_device_ptr();
        let mut hp_perm_ptr = hard_perm.as_device_ptr();
        let mut hp_hole_ptr = hard_hole.as_device_ptr();
        let mut s_neck_ptr = static_neck.as_device_ptr();
        let mut s_wide_ptr = static_wide.as_device_ptr();
        let mut s_via_ptr = static_via.as_device_ptr();
        let mut d_trk_ptr = demand_trk.as_device_ptr();
        let mut d_via_ptr = demand_via.as_device_ptr();
        let mut d_drl_ptr = demand_drl.as_device_ptr();
        let mut term_ptr = term_open.as_device_ptr();
        let mut ovia_ptr = own_via_open.as_device_ptr();
        let mut hist_ptr = history_cost.as_device_ptr();
        let mut hpen_ptr = h_pen.as_device_ptr();
        let mut vpen_ptr = v_pen.as_device_ptr();
        let mut nl_arg = nl;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut pitch_arg = pitch;
        let mut via_cost_arg = via_cost;
        let mut p_fac_arg = p_fac;
        let mut wide_pen_arg = wide_pen;
        let mut strict_arg = strict_hard;
        let mut rx0_arg = rx0;
        let mut ry0_arg = ry0;
        let mut rx1_arg = rx1;
        let mut ry1_arg = ry1;
        let mut chg_ptr = changed_flag.as_device_ptr();
        let mut bprev_ptr = blk_active_prev.as_device_ptr();
        let mut bnext_ptr = blk_active_next.as_device_ptr();
        let mut gdx_arg = gd_x;
        let mut gdy_arg = gd_y;
        let mut ulist_arg = use_list;
        let mut blist_ptr = blk_list.as_device_ptr();
        let mut nrun_arg = n_run;
        let mut bcnt_ptr = blk_count.as_device_ptr();

        let grid = if use_list == 1 {
            if n_run <= 0 {
                return Ok(());
            }
            (n_run as u32, 1, 1)
        } else if use_list == 2 {
            ((nl * gd_x * gd_y) as u32, 1, 1)
        } else {
            (gd_x as u32, gd_y as u32, nl as u32)
        };
        let mut params = [
            (&mut din_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut dout_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hp_perm_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hp_hole_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut s_neck_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut s_wide_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut s_via_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut d_trk_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut d_via_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut d_drl_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut term_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ovia_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hist_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hpen_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut vpen_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nl_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut pitch_arg as *mut f32).cast::<c_void>(),
            (&mut via_cost_arg as *mut f32).cast::<c_void>(),
            (&mut p_fac_arg as *mut f32).cast::<c_void>(),
            (&mut wide_pen_arg as *mut f32).cast::<c_void>(),
            (&mut strict_arg as *mut i32).cast::<c_void>(),
            (&mut rx0_arg as *mut i32).cast::<c_void>(),
            (&mut ry0_arg as *mut i32).cast::<c_void>(),
            (&mut rx1_arg as *mut i32).cast::<c_void>(),
            (&mut ry1_arg as *mut i32).cast::<c_void>(),
            (&mut chg_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut bprev_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut bnext_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut gdx_arg as *mut i32).cast::<c_void>(),
            (&mut gdy_arg as *mut i32).cast::<c_void>(),
            (&mut ulist_arg as *mut i32).cast::<c_void>(),
            (&mut blist_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nrun_arg as *mut i32).cast::<c_void>(),
            (&mut bcnt_ptr as *mut CuDevicePtr).cast::<c_void>(),
        ];
        unsafe { func.launch(grid, (16, 16, 1), 0, &mut params) }
    }

    /// Launch `backtrack_resident_kernel(...)` on GPU to extract the steepest-descent path.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_backtrack_resident(
        &self,
        dist: &DeviceBuffer<f32>,
        hard_hole: &DeviceBuffer<u8>,
        static_via: &DeviceBuffer<i16>,
        demand_via: &DeviceBuffer<i16>,
        demand_drl: &DeviceBuffer<i16>,
        own_via_open: &DeviceBuffer<u8>,
        strict_hard: i32,
        nl: i32,
        ny: i32,
        nx: i32,
        targets: &DeviceBuffer<i32>,
        num_targets: i32,
        max_steps: i32,
        out_path: &mut DeviceBuffer<i32>,
        out_len: &mut DeviceBuffer<i32>,
    ) -> Result<(), CudaError> {
        let func = self.require("backtrack_resident_kernel")?;
        let mut d_ptr = dist.as_device_ptr();
        let mut hole_ptr = hard_hole.as_device_ptr();
        let mut svia_ptr = static_via.as_device_ptr();
        let mut dvia_ptr = demand_via.as_device_ptr();
        let mut ddrl_ptr = demand_drl.as_device_ptr();
        let mut ovia_ptr = own_via_open.as_device_ptr();
        let mut strict_arg = strict_hard;
        let mut nl_arg = nl;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut tgt_ptr = targets.as_device_ptr();
        let mut ntgt_arg = num_targets;
        let mut maxs_arg = max_steps;
        let mut path_ptr = out_path.as_device_ptr();
        let mut len_ptr = out_len.as_device_ptr();
        let mut params = [
            (&mut d_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hole_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut svia_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut dvia_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ddrl_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ovia_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut strict_arg as *mut i32).cast::<c_void>(),
            (&mut nl_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut tgt_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ntgt_arg as *mut i32).cast::<c_void>(),
            (&mut maxs_arg as *mut i32).cast::<c_void>(),
            (&mut path_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut len_ptr as *mut CuDevicePtr).cast::<c_void>(),
        ];
        unsafe { func.launch((1, 1, 1), (1, 1, 1), 0, &mut params) }
    }

    /// Launch `wavefront_relax_resident_dir(...)` (v2.2 9-state directional wavefront).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_wavefront_relax_resident_dir(
        &self,
        dist_in: &DeviceBuffer<f32>,
        dist_out: &mut DeviceBuffer<f32>,
        hard_perm: &DeviceBuffer<u8>,
        hard_hole: &DeviceBuffer<u8>,
        static_neck: &DeviceBuffer<i16>,
        static_wide: &DeviceBuffer<i16>,
        static_via: &DeviceBuffer<i16>,
        demand_trk: &DeviceBuffer<i16>,
        demand_via: &DeviceBuffer<i16>,
        demand_drl: &DeviceBuffer<i16>,
        term_open: &DeviceBuffer<u8>,
        own_via_open: &DeviceBuffer<u8>,
        history_cost: &DeviceBuffer<f32>,
        h_pen: &DeviceBuffer<f32>,
        v_pen: &DeviceBuffer<f32>,
        nl: i32,
        ny: i32,
        nx: i32,
        pitch: f32,
        via_cost: f32,
        p_fac: f32,
        wide_pen: f32,
        strict_hard: i32,
        rx0: i32,
        ry0: i32,
        rx1: i32,
        ry1: i32,
        changed_flag: &mut DeviceBuffer<i32>,
        blk_active_prev: &DeviceBuffer<u8>,
        blk_active_next: &mut DeviceBuffer<u8>,
        gd_x: i32,
        gd_y: i32,
        use_list: i32,
        blk_list: &DeviceBuffer<i32>,
        n_run: i32,
    ) -> Result<(), CudaError> {
        if gd_x <= 0 || gd_y <= 0 || nl <= 0 {
            return Ok(());
        }
        let func = self.require("wavefront_relax_resident_dir")?;
        let mut din_ptr = dist_in.as_device_ptr();
        let mut dout_ptr = dist_out.as_device_ptr();
        let mut hp_perm_ptr = hard_perm.as_device_ptr();
        let mut hp_hole_ptr = hard_hole.as_device_ptr();
        let mut s_neck_ptr = static_neck.as_device_ptr();
        let mut s_wide_ptr = static_wide.as_device_ptr();
        let mut s_via_ptr = static_via.as_device_ptr();
        let mut d_trk_ptr = demand_trk.as_device_ptr();
        let mut d_via_ptr = demand_via.as_device_ptr();
        let mut d_drl_ptr = demand_drl.as_device_ptr();
        let mut term_ptr = term_open.as_device_ptr();
        let mut ovia_ptr = own_via_open.as_device_ptr();
        let mut hist_ptr = history_cost.as_device_ptr();
        let mut hpen_ptr = h_pen.as_device_ptr();
        let mut vpen_ptr = v_pen.as_device_ptr();
        let mut nl_arg = nl;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut pitch_arg = pitch;
        let mut via_cost_arg = via_cost;
        let mut p_fac_arg = p_fac;
        let mut wide_pen_arg = wide_pen;
        let mut strict_arg = strict_hard;
        let mut rx0_arg = rx0;
        let mut ry0_arg = ry0;
        let mut rx1_arg = rx1;
        let mut ry1_arg = ry1;
        let mut chg_ptr = changed_flag.as_device_ptr();
        let mut bprev_ptr = blk_active_prev.as_device_ptr();
        let mut bnext_ptr = blk_active_next.as_device_ptr();
        let mut gdx_arg = gd_x;
        let mut gdy_arg = gd_y;
        let mut ulist_arg = use_list;
        let mut blist_ptr = blk_list.as_device_ptr();
        let mut nrun_arg = n_run;
        let grid = if use_list != 0 {
            if n_run <= 0 {
                return Ok(());
            }
            (n_run as u32, 1, 1)
        } else {
            (gd_x as u32, gd_y as u32, nl as u32)
        };
        let mut params = [
            (&mut din_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut dout_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hp_perm_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hp_hole_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut s_neck_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut s_wide_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut s_via_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut d_trk_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut d_via_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut d_drl_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut term_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ovia_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hist_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hpen_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut vpen_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nl_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut pitch_arg as *mut f32).cast::<c_void>(),
            (&mut via_cost_arg as *mut f32).cast::<c_void>(),
            (&mut p_fac_arg as *mut f32).cast::<c_void>(),
            (&mut wide_pen_arg as *mut f32).cast::<c_void>(),
            (&mut strict_arg as *mut i32).cast::<c_void>(),
            (&mut rx0_arg as *mut i32).cast::<c_void>(),
            (&mut ry0_arg as *mut i32).cast::<c_void>(),
            (&mut rx1_arg as *mut i32).cast::<c_void>(),
            (&mut ry1_arg as *mut i32).cast::<c_void>(),
            (&mut chg_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut bprev_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut bnext_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut gdx_arg as *mut i32).cast::<c_void>(),
            (&mut gdy_arg as *mut i32).cast::<c_void>(),
            (&mut ulist_arg as *mut i32).cast::<c_void>(),
            (&mut blist_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nrun_arg as *mut i32).cast::<c_void>(),
        ];
        unsafe { func.launch(grid, (16, 16, 1), 0, &mut params) }
    }

    /// Launch `v24_wavefront_relax_dir(...)` (v2.4 9-state directional wavefront).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_v24_wavefront_relax_dir(
        &self,
        dist_in: &DeviceBuffer<f32>,
        dist_out: &mut DeviceBuffer<f32>,
        hard_perm: &DeviceBuffer<u8>,
        hard_hole: &DeviceBuffer<u8>,
        static_neck: &DeviceBuffer<i16>,
        static_wide: &DeviceBuffer<i16>,
        static_via: &DeviceBuffer<i16>,
        demand_trk: &DeviceBuffer<i16>,
        demand_via: &DeviceBuffer<i16>,
        demand_drl: &DeviceBuffer<i16>,
        term_open: &DeviceBuffer<u8>,
        own_via_open: &DeviceBuffer<u8>,
        history_cost: &DeviceBuffer<f32>,
        h_pen: &DeviceBuffer<f32>,
        v_pen: &DeviceBuffer<f32>,
        nl: i32,
        ny: i32,
        nx: i32,
        pitch: f32,
        via_cost: f32,
        p_fac: f32,
        wide_pen: f32,
        strict_hard: i32,
        rx0: i32,
        ry0: i32,
        rx1: i32,
        ry1: i32,
        changed_flag: &mut DeviceBuffer<i32>,
        blk_active_prev: &DeviceBuffer<u8>,
        blk_active_next: &mut DeviceBuffer<u8>,
        gd_x: i32,
        gd_y: i32,
        guide_sdf: &DeviceBuffer<f32>,
        guide_s_param: &DeviceBuffer<f32>,
        guide_tan_dir: &DeviceBuffer<f32>,
        guide_enabled: i32,
        d_star: f32,
        target_s: f32,
        release_r: f32,
        alpha: f32,
        beta: f32,
        preferred_layer_mask: i32,
    ) -> Result<(), CudaError> {
        if gd_x <= 0 || gd_y <= 0 || nl <= 0 {
            return Ok(());
        }
        let func = self.require("v24_wavefront_relax_dir")?;
        let mut din_ptr = dist_in.as_device_ptr();
        let mut dout_ptr = dist_out.as_device_ptr();
        let mut hp_perm_ptr = hard_perm.as_device_ptr();
        let mut hp_hole_ptr = hard_hole.as_device_ptr();
        let mut s_neck_ptr = static_neck.as_device_ptr();
        let mut s_wide_ptr = static_wide.as_device_ptr();
        let mut s_via_ptr = static_via.as_device_ptr();
        let mut d_trk_ptr = demand_trk.as_device_ptr();
        let mut d_via_ptr = demand_via.as_device_ptr();
        let mut d_drl_ptr = demand_drl.as_device_ptr();
        let mut term_ptr = term_open.as_device_ptr();
        let mut ovia_ptr = own_via_open.as_device_ptr();
        let mut hist_ptr = history_cost.as_device_ptr();
        let mut hpen_ptr = h_pen.as_device_ptr();
        let mut vpen_ptr = v_pen.as_device_ptr();
        let mut nl_arg = nl;
        let mut ny_arg = ny;
        let mut nx_arg = nx;
        let mut pitch_arg = pitch;
        let mut via_cost_arg = via_cost;
        let mut p_fac_arg = p_fac;
        let mut wide_pen_arg = wide_pen;
        let mut strict_arg = strict_hard;
        let mut rx0_arg = rx0;
        let mut ry0_arg = ry0;
        let mut rx1_arg = rx1;
        let mut ry1_arg = ry1;
        let mut chg_ptr = changed_flag.as_device_ptr();
        let mut bprev_ptr = blk_active_prev.as_device_ptr();
        let mut bnext_ptr = blk_active_next.as_device_ptr();
        let mut gdx_arg = gd_x;
        let mut gdy_arg = gd_y;
        let mut g_sdf_ptr = guide_sdf.as_device_ptr();
        let mut g_sp_ptr = guide_s_param.as_device_ptr();
        let mut g_tan_ptr = guide_tan_dir.as_device_ptr();
        let mut genabled_arg = guide_enabled;
        let mut dstar_arg = d_star;
        let mut targets_arg = target_s;
        let mut release_arg = release_r;
        let mut alpha_arg = alpha;
        let mut beta_arg = beta;
        let mut layermask_arg = preferred_layer_mask;
        let mut params = [
            (&mut din_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut dout_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hp_perm_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hp_hole_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut s_neck_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut s_wide_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut s_via_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut d_trk_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut d_via_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut d_drl_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut term_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut ovia_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hist_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut hpen_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut vpen_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut nl_arg as *mut i32).cast::<c_void>(),
            (&mut ny_arg as *mut i32).cast::<c_void>(),
            (&mut nx_arg as *mut i32).cast::<c_void>(),
            (&mut pitch_arg as *mut f32).cast::<c_void>(),
            (&mut via_cost_arg as *mut f32).cast::<c_void>(),
            (&mut p_fac_arg as *mut f32).cast::<c_void>(),
            (&mut wide_pen_arg as *mut f32).cast::<c_void>(),
            (&mut strict_arg as *mut i32).cast::<c_void>(),
            (&mut rx0_arg as *mut i32).cast::<c_void>(),
            (&mut ry0_arg as *mut i32).cast::<c_void>(),
            (&mut rx1_arg as *mut i32).cast::<c_void>(),
            (&mut ry1_arg as *mut i32).cast::<c_void>(),
            (&mut chg_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut bprev_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut bnext_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut gdx_arg as *mut i32).cast::<c_void>(),
            (&mut gdy_arg as *mut i32).cast::<c_void>(),
            (&mut g_sdf_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut g_sp_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut g_tan_ptr as *mut CuDevicePtr).cast::<c_void>(),
            (&mut genabled_arg as *mut i32).cast::<c_void>(),
            (&mut dstar_arg as *mut f32).cast::<c_void>(),
            (&mut targets_arg as *mut f32).cast::<c_void>(),
            (&mut release_arg as *mut f32).cast::<c_void>(),
            (&mut alpha_arg as *mut f32).cast::<c_void>(),
            (&mut beta_arg as *mut f32).cast::<c_void>(),
            (&mut layermask_arg as *mut i32).cast::<c_void>(),
        ];
        unsafe { func.launch((gd_x as u32, gd_y as u32, nl as u32), (16, 16, 1), 0, &mut params) }
    }
}
