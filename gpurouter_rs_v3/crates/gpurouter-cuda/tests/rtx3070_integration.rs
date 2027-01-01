// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Real RTX 3070 integration tests for zero-dependency pure-Rust `gpurouter-cuda`.

use gpurouter_cuda::ffi::{is_module_loaded, loaded_module_names};
use gpurouter_cuda::{
    clamp_vram_limit_gb, estimate_dilation_peak_bytes, resolve_vram_cap_mb, CudaContext,
    CudaDriver, CudaError, KernelLibrary, Nvml, VramArenaGuard, CORE_KERNEL_NAMES,
    DIR_V22_KERNEL_NAMES, DIR_V24_KERNEL_NAMES,
};

const INF_COST: f32 = 1.0e6;

#[test]
fn test_zero_python_zero_nvrtc_in_process() {
    for banned in [
        "python3.dll",
        "python310.dll",
        "python311.dll",
        "python312.dll",
        "python313.dll",
        "nvrtc64_120_0.dll",
        "nvrtc64_120_0.alt.dll",
        "nvrtc-builtins64_129.dll",
    ] {
        assert!(
            !is_module_loaded(banned),
            "forbidden runtime DLL mapped in process: {banned}"
        );
    }

    let modules = loaded_module_names();
    assert!(!modules.is_empty(), "K32EnumProcessModules returned empty list");
    for m in &modules {
        let lower = m.to_ascii_lowercase();
        assert!(
            !lower.contains("python"),
            "unexpected Python module mapped: {m}"
        );
        assert!(
            !lower.contains("nvrtc"),
            "unexpected NVRTC module mapped: {m}"
        );
        assert!(
            !lower.contains("cupy"),
            "unexpected CuPy module mapped: {m}"
        );
    }
    println!(
        "[RUNTIME CHECK] {} modules loaded; zero python/nvrtc/cupy DLLs detected",
        modules.len()
    );
}

#[test]
fn test_nvml_rtx3070_telemetry() {
    let nvml = Nvml::open().expect("NVML should initialize on NVIDIA host");
    let count = nvml.device_count().expect("device count");
    assert!(count >= 1, "expected at least 1 NVIDIA GPU");

    let snap = nvml.snapshot(0).expect("NVML snapshot(0)");
    println!(
        "[NVML] dev={} name='{}' temp={}C util_gpu={}% util_mem={}% used={:.1}MiB free={:.1}MiB total={:.1}MiB",
        snap.device_index,
        snap.name,
        snap.temperature_c,
        snap.gpu_util_pct,
        snap.mem_util_pct,
        snap.mem_used_mib(),
        snap.mem_free_mib(),
        snap.mem_total_mib()
    );
    assert!(snap.name.to_ascii_uppercase().contains("NVIDIA") || snap.name.to_ascii_uppercase().contains("RTX"));
    assert!(snap.mem_total_bytes > 4 * 1024 * 1024 * 1024);
    assert!(snap.temperature_c > 0 && snap.temperature_c < 110);
    assert!(snap.gpu_util_pct <= 100 && snap.mem_util_pct <= 100);
}

#[test]
fn test_ptx_load_and_all_kernels_resolve() {
    let driver = CudaDriver::open().expect("CudaDriver::open");
    let ctx = CudaContext::new(&driver, 0).expect("CudaContext::new");
    let (free_before, total) = ctx.mem_info().expect("mem_info");
    println!(
        "[CUDA] device='{}' free={:.1}MiB total={:.1}MiB",
        ctx.device_name(),
        free_before as f64 / (1024.0 * 1024.0),
        total as f64 / (1024.0 * 1024.0)
    );

    let lib = KernelLibrary::load(&ctx).expect("KernelLibrary::load");
    let expected =
        CORE_KERNEL_NAMES.len() + DIR_V22_KERNEL_NAMES.len() + DIR_V24_KERNEL_NAMES.len();
    assert_eq!(lib.kernel_count(), expected);
    assert_eq!(expected, 24);
    for &name in CORE_KERNEL_NAMES
        .iter()
        .chain(DIR_V22_KERNEL_NAMES.iter())
        .chain(DIR_V24_KERNEL_NAMES.iter())
    {
        assert!(
            lib.get_function(name).is_some(),
            "missing kernel symbol {name}"
        );
    }
    println!("[PTX] Loaded 3 embedded PTX modules, resolved all {expected}/24 kernel entries");
}

#[test]
fn test_fill_dist_and_fill_two_roi_bit_exact() {
    let driver = CudaDriver::open().expect("CudaDriver::open");
    let ctx = CudaContext::new(&driver, 0).expect("CudaContext::new");
    let lib = KernelLibrary::load(&ctx).expect("KernelLibrary::load");

    let (nl, ny, nx) = (2usize, 12usize, 16usize);
    let n = nl * ny * nx;
    let mut dist_a = ctx.alloc::<f32>(n).expect("alloc dist_a");
    let mut dist_b = ctx.alloc::<f32>(n).expect("alloc dist_b");

    lib.launch_fill_dist(&mut dist_a, 42.5, n).expect("fill a");
    lib.launch_fill_dist(&mut dist_b, 17.25, n).expect("fill b");
    ctx.synchronize().expect("sync fill_dist");

    let a0 = dist_a.to_vec().expect("dtoh a0");
    let b0 = dist_b.to_vec().expect("dtoh b0");
    assert!(a0.iter().all(|&v| v.to_bits() == 42.5f32.to_bits()));
    assert!(b0.iter().all(|&v| v.to_bits() == 17.25f32.to_bits()));

    // Reset ROI [3..=10, 2..=8] on both layers to INF_COST in one launch.
    let (rx0, ry0, rx1, ry1) = (3i32, 2i32, 10i32, 8i32);
    lib.launch_fill_two_roi(
        &mut dist_a,
        &mut dist_b,
        nl as i32,
        ny as i32,
        nx as i32,
        rx0,
        ry0,
        rx1,
        ry1,
        INF_COST,
    )
    .expect("fill_two_roi");
    ctx.synchronize().expect("sync fill_two_roi");

    let a1 = dist_a.to_vec().expect("dtoh a1");
    let b1 = dist_b.to_vec().expect("dtoh b1");
    for l in 0..nl {
        for y in 0..ny {
            for x in 0..nx {
                let idx = (l * ny + y) * nx + x;
                let inside = (x as i32) >= rx0
                    && (x as i32) <= rx1
                    && (y as i32) >= ry0
                    && (y as i32) <= ry1;
                let exp_a = if inside { INF_COST } else { 42.5 };
                let exp_b = if inside { INF_COST } else { 17.25 };
                assert_eq!(a1[idx].to_bits(), exp_a.to_bits(), "a mismatch at ({l},{y},{x})");
                assert_eq!(b1[idx].to_bits(), exp_b.to_bits(), "b mismatch at ({l},{y},{x})");
            }
        }
    }
    println!("[PARITY] fill_dist_kernel + fill_two_roi bit-exact across {n} cells x 2 buffers");
}

#[test]
fn test_fd_scatter_and_disk_kernels_bit_exact() {
    let driver = CudaDriver::open().expect("CudaDriver::open");
    let ctx = CudaContext::new(&driver, 0).expect("CudaContext::new");
    let lib = KernelLibrary::load(&ctx).expect("KernelLibrary::load");

    let (nl, ny, nx) = (2usize, 16usize, 20usize);
    let mut grid_dev = ctx.alloc_zeroed::<i16>(nl * ny * nx).expect("alloc grid");
    let ys_host = vec![2i32, 5, 10, 14];
    let xs_host = vec![3i32, 7, 12, 18];
    let cnts_host = vec![2i16, 4, 1, 3];
    let ys_dev = ctx.upload(&ys_host).expect("upload ys");
    let xs_dev = ctx.upload(&xs_host).expect("upload xs");
    let cnts_dev = ctx.upload(&cnts_host).expect("upload cnts");

    // 1. fd_scatter_i16_const on layer 1 with delta = +5
    lib.launch_fd_scatter_i16_const(
        &mut grid_dev,
        nl as i32,
        1,
        ny as i32,
        nx as i32,
        &ys_dev,
        &xs_dev,
        ys_host.len() as i32,
        5,
    )
    .expect("fd_scatter_i16_const");

    // 2. fd_scatter_i16_cnts on layer 0 with sign = +2
    lib.launch_fd_scatter_i16_cnts(
        &mut grid_dev,
        nl as i32,
        0,
        ny as i32,
        nx as i32,
        &ys_dev,
        &xs_dev,
        &cnts_dev,
        ys_host.len() as i32,
        2,
    )
    .expect("fd_scatter_i16_cnts");
    ctx.synchronize().expect("sync scatter");

    let got_grid = grid_dev.to_vec().expect("dtoh grid");
    let mut exp_grid = vec![0i16; nl * ny * nx];
    for i in 0..ys_host.len() {
        let y = ys_host[i] as usize;
        let x = xs_host[i] as usize;
        exp_grid[(1 * ny + y) * nx + x] += 5;
        exp_grid[(0 * ny + y) * nx + x] += 2 * cnts_host[i];
    }
    assert_eq!(got_grid, exp_grid, "fd_scatter_i16_* mismatch");

    // 3. fd_disk_counts with a 5-cell plus-shaped kernel
    let oy_host = vec![0i32, -1, 1, 0, 0];
    let ox_host = vec![0i32, 0, 0, -1, 1];
    let oy_dev = ctx.upload(&oy_host).expect("upload oy");
    let ox_dev = ctx.upload(&ox_host).expect("upload ox");
    let mut counts_dev = ctx.alloc_zeroed::<i32>(ny * nx).expect("alloc counts");
    let src_y = vec![4i32, 4];
    let src_x = vec![6i32, 7];
    let src_y_dev = ctx.upload(&src_y).expect("upload src_y");
    let src_x_dev = ctx.upload(&src_x).expect("upload src_x");

    lib.launch_fd_disk_counts(
        &src_y_dev,
        &src_x_dev,
        src_y.len() as i32,
        &oy_dev,
        &ox_dev,
        oy_host.len() as i32,
        ny as i32,
        nx as i32,
        &mut counts_dev,
    )
    .expect("fd_disk_counts");

    // 4. fd_disk_or_bits with two distinct layer bits
    let mut bits_dev = ctx.alloc_zeroed::<u64>(ny * nx).expect("alloc bits");
    lib.launch_fd_disk_or_bits(
        &mut bits_dev,
        &src_y_dev,
        &src_x_dev,
        src_y.len() as i32,
        1u64 << 3,
        &oy_dev,
        &ox_dev,
        oy_host.len() as i32,
        ny as i32,
        nx as i32,
    )
    .expect("fd_disk_or_bits bit3");
    lib.launch_fd_disk_or_bits(
        &mut bits_dev,
        &ys_dev,
        &xs_dev,
        ys_host.len() as i32,
        1u64 << 11,
        &oy_dev,
        &ox_dev,
        oy_host.len() as i32,
        ny as i32,
        nx as i32,
    )
    .expect("fd_disk_or_bits bit11");
    ctx.synchronize().expect("sync disk");

    let got_counts = counts_dev.to_vec().expect("dtoh counts");
    let got_bits = bits_dev.to_vec().expect("dtoh bits");

    let mut exp_counts = vec![0i32; ny * nx];
    let mut exp_bits = vec![0u64; ny * nx];
    for (&sy, &sx) in src_y.iter().zip(src_x.iter()) {
        for (&oy, &ox) in oy_host.iter().zip(ox_host.iter()) {
            let ty = sy + oy;
            let tx = sx + ox;
            if ty >= 0 && ty < ny as i32 && tx >= 0 && tx < nx as i32 {
                let p = (ty as usize) * nx + (tx as usize);
                exp_counts[p] += 1;
                exp_bits[p] |= 1u64 << 3;
            }
        }
    }
    for (&sy, &sx) in ys_host.iter().zip(xs_host.iter()) {
        for (&oy, &ox) in oy_host.iter().zip(ox_host.iter()) {
            let ty = sy + oy;
            let tx = sx + ox;
            if ty >= 0 && ty < ny as i32 && tx >= 0 && tx < nx as i32 {
                exp_bits[(ty as usize) * nx + (tx as usize)] |= 1u64 << 11;
            }
        }
    }
    assert_eq!(got_counts, exp_counts, "fd_disk_counts mismatch");
    assert_eq!(got_bits, exp_bits, "fd_disk_or_bits mismatch");
    println!("[PARITY] fd_scatter_i16_{{const,cnts}} + fd_disk_{{counts,or_bits}} bit-exact");
}

#[test]
fn test_wavefront_relax_step_2layer_via_exact() {
    let driver = CudaDriver::open().expect("CudaDriver::open");
    let ctx = CudaContext::new(&driver, 0).expect("CudaContext::new");
    let lib = KernelLibrary::load(&ctx).expect("KernelLibrary::load");

    let (nl, ny, nx) = (2usize, 12usize, 12usize);
    let plane = ny * nx;
    let total = nl * plane;
    let pitch = 2.0f32;
    let via_cost = 10.0f32;

    // Layer 0 has a solid vertical wall at x=5 blocking direct path; layer 1 is open.
    // A single via is allowed at (y=6, x=2), forcing a layer jump to reach x>=6 on layer 0
    // (or stay on layer 1 to reach target at (l=0, y=6, x=10) via second via at (y=6, x=9)).
    let mut passable = vec![1u8; total];
    passable[6 * nx + 1] = 0; // pin source cell so dist_out keeps 0.0 (wavefront_relax_step contract)
    for y in 0..ny {
        passable[y * nx + 5] = 0; // wall on layer 0
    }
    let mut via_ok = vec![0u8; plane];
    via_ok[6 * nx + 2] = 1;
    via_ok[6 * nx + 9] = 1;

    let cell_mult = vec![1.0f32; total];
    let h_pen = vec![1.0f32, 1.0f32];
    let v_pen = vec![1.0f32, 1.0f32];

    let mut init_dist = vec![INF_COST; total];
    init_dist[6 * nx + 1] = 0.0; // source at (l=0, y=6, x=1)

    // CPU reference Bellman-Ford
    let mut cpu_a = init_dist.clone();
    let mut cpu_b = init_dist.clone();
    for _ in 0..80 {
        let mut changed = false;
        for l in 0..nl {
            let step_h = pitch * h_pen[l];
            let step_v = pitch * v_pen[l];
            let step_d = pitch * 1.41421356f32 * 0.5f32 * (h_pen[l] + v_pen[l]);
            for y in 0..ny {
                for x in 0..nx {
                    let idx = l * plane + y * nx + x;
                    if passable[idx] == 0 {
                        cpu_b[idx] = cpu_a[idx];
                        continue;
                    }
                    let mut best = 1.0e30f32;
                    if x > 0 { best = best.min(cpu_a[idx - 1] + step_h); }
                    if x + 1 < nx { best = best.min(cpu_a[idx + 1] + step_h); }
                    if y > 0 { best = best.min(cpu_a[idx - nx] + step_v); }
                    if y + 1 < ny { best = best.min(cpu_a[idx + nx] + step_v); }
                    if x > 0 && y > 0 { best = best.min(cpu_a[idx - nx - 1] + step_d); }
                    if x + 1 < nx && y > 0 { best = best.min(cpu_a[idx - nx + 1] + step_d); }
                    if x > 0 && y + 1 < ny { best = best.min(cpu_a[idx + nx - 1] + step_d); }
                    if x + 1 < nx && y + 1 < ny { best = best.min(cpu_a[idx + nx + 1] + step_d); }
                    let xy = y * nx + x;
                    if via_ok[xy] != 0 {
                        for l2 in 0..nl {
                            if l2 == l { continue; }
                            best = best.min(cpu_a[l2 * plane + xy] + via_cost);
                        }
                    }
                    if best < 1.0e30f32 {
                        cpu_b[idx] = best;
                    }
                    if best < cpu_a[idx] - 1e-4 {
                        changed = true;
                    }
                }
            }
        }
        std::mem::swap(&mut cpu_a, &mut cpu_b);
        if !changed {
            break;
        }
    }

    // GPU run using real extracted wavefront_relax_step PTX kernel
    let mut dist_a = ctx.upload(&init_dist).expect("upload dist_a");
    let mut dist_b = ctx.upload(&init_dist).expect("upload dist_b");
    let pass_dev = ctx.upload(&passable).expect("upload passable");
    let via_dev = ctx.upload(&via_ok).expect("upload via_ok");
    let mult_dev = ctx.upload(&cell_mult).expect("upload cell_mult");
    let hp_dev = ctx.upload(&h_pen).expect("upload h_pen");
    let vp_dev = ctx.upload(&v_pen).expect("upload v_pen");
    let mut chg_dev = ctx.alloc_zeroed::<i32>(1).expect("alloc chg");

    let mut iters = 0usize;
    for it in 0..80 {
        chg_dev.memset_zero().expect("zero chg");
        lib.launch_wavefront_relax_step(
            &dist_a,
            &mut dist_b,
            &pass_dev,
            &via_dev,
            &mult_dev,
            &hp_dev,
            &vp_dev,
            nl as i32,
            ny as i32,
            nx as i32,
            pitch,
            via_cost,
            0,
            0,
            (nx - 1) as i32,
            (ny - 1) as i32,
            &mut chg_dev,
        )
        .expect("wavefront_relax_step");
        ctx.synchronize().expect("sync wf");
        let chg = chg_dev.to_vec().expect("dtoh chg")[0];
        std::mem::swap(&mut dist_a, &mut dist_b);
        iters = it + 1;
        if chg == 0 {
            break;
        }
    }

    let gpu_out = dist_a.to_vec().expect("dtoh gpu_out");
    let mut max_diff = 0.0f32;
    for i in 0..total {
        let diff = (gpu_out[i] - cpu_a[i]).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    let tgt_cost = gpu_out[6 * nx + 10];
    // (1->2) on L0 + via(L0->L1) + (2->9) on L1 + via(L1->L0) + (9->10) on L0 = 9 steps + 2 vias.
    let expected_tgt = 9.0 * pitch + 2.0 * via_cost;
    assert_eq!(tgt_cost.to_bits(), expected_tgt.to_bits());
    assert!(
        max_diff <= 1e-4,
        "GPU vs CPU wavefront max_diff={max_diff} exceeded tolerance"
    );
    println!(
        "[PARITY] wavefront_relax_step 2-layer via route converged in {iters} iters, tgt_cost={tgt_cost:.4}, max_diff={max_diff:.6}"
    );
}

#[test]
fn test_vram_arena_cap_guard_and_teardown() {
    assert_eq!(clamp_vram_limit_gb(None, 6), 6);
    assert_eq!(clamp_vram_limit_gb(Some(0.0), 6), 1);
    assert_eq!(clamp_vram_limit_gb(Some(250.0), 6), 124);
    assert_eq!(clamp_vram_limit_gb(Some(12.4), 6), 12);
    assert_eq!(resolve_vram_cap_mb(None, None), (6144, false));
    assert_eq!(resolve_vram_cap_mb(None, Some("16")), (16384, true));
    assert_eq!(resolve_vram_cap_mb(Some("2048"), Some("16")), (2048, true));
    assert_eq!(resolve_vram_cap_mb(None, Some("999")), (124 * 1024, true));
    assert_eq!(resolve_vram_cap_mb(None, Some("0")), (1024, true));
    assert!(estimate_dilation_peak_bytes(4, 512, 512, 5) > 0);

    let driver = CudaDriver::open().expect("CudaDriver::open");
    let ctx = CudaContext::new(&driver, 0).expect("CudaContext::new");
    let (free_initial, total) = ctx.mem_info().expect("mem_info initial");

    // 1. Guard with 1 GB cap rejects a 2 GB allocation WITHOUT touching cuMemAlloc_v2.
    let mut guard_1g = VramArenaGuard::from_gb(1, true);
    let over_cap = (2u64 * 1024 * 1024 * 1024) / 4; // 2 GiB in u32 elements
    let err = guard_1g
        .alloc_guarded::<u32>(&ctx, over_cap as usize)
        .err()
        .expect("over-cap allocation must fail");
    assert!(matches!(err, CudaError::VramCapExceeded { .. }), "unexpected err: {err}");
    assert_eq!(guard_1g.tracked_bytes(), 0);

    // 2. Guard with 124 GB user override still rejects request exceeding real free VRAM.
    let mut guard_124g = VramArenaGuard::from_gb(124, true);
    let over_free = (total as u64 + 128 * 1024 * 1024) / 4;
    let err2 = guard_124g
        .alloc_guarded::<u32>(&ctx, over_free as usize)
        .err()
        .expect("over-free allocation must fail");
    assert!(
        matches!(err2, CudaError::VramInsufficientFree { .. }),
        "unexpected err2: {err2}"
    );

    // 3. Valid 16 MiB allocation succeeds and releases VRAM cleanly on drop.
    let len_16m = (16 * 1024 * 1024) / 4;
    {
        let buf = guard_1g
            .alloc_guarded::<u32>(&ctx, len_16m)
            .expect("16 MiB guarded alloc should succeed");
        let (free_during, _) = ctx.mem_info().expect("mem_info during");
        assert_eq!(guard_1g.tracked_bytes(), 16 * 1024 * 1024);
        assert!(free_during < free_initial, "expected VRAM drop while allocated");
        drop(buf);
        guard_1g.record_free(16 * 1024 * 1024);
    }
    ctx.synchronize().expect("sync after free");
    let (free_after, _) = ctx.mem_info().expect("mem_info after");
    assert_eq!(guard_1g.tracked_bytes(), 0);
    assert!(
        free_after >= free_initial.saturating_sub(4 * 1024 * 1024),
        "VRAM did not recover cleanly: initial={free_initial} after={free_after}"
    );
    println!(
        "[VRAM] initial={:.1}MiB after={:.1}MiB total={:.1}MiB; over-cap & over-free rejected",
        free_initial as f64 / (1024.0 * 1024.0),
        free_after as f64 / (1024.0 * 1024.0),
        total as f64 / (1024.0 * 1024.0)
    );
    drop(ctx);
}
