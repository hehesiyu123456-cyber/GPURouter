# GPURouter v3.0 Route B — Wave 1 Track A Report (`gpurouter-drc` + Embedded PTX + `gpurouter-cuda`)

> Date: 2026-12-30 · Host: Home RTX 3070 (8 GiB) · Toolchain: `rustc 1.101.0` / `cargo 1.101.0` (`stable-x86_64-pc-windows-msvc`)
> Workspace: `PUBLIC_FIXTURE_PATH\`
> License: `LicenseRef-MITNC-1.0`

## 1. Summary

Wave 1 Track A deliverables are complete and verified on physical RTX 3070 hardware:

- **Zero external Rust dependencies** (`[dependencies]` empty in both `crates/gpurouter-drc/Cargo.toml` and `crates/gpurouter-cuda/Cargo.toml`, `edition = "2021"`).
- **Zero compiler warnings** across the entire workspace (`--release`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`).
- **Zero runtime Python, zero CuPy, zero NVRTC**: all 24 CUDA C `__global__` kernels were extracted from the read-only v2.4.0 reference tree and precompiled at build time with `nvrtc64_120_0.dll` (12.9) using `--gpu-architecture=compute_75` (`0` errors, `0` warnings). Total embedded PTX payload is **329,076 bytes (321.4 KiB)** via `include_str!`.
- **Sealed 32L Rust ExactDRC** copied into `crates/gpurouter-drc` (package `gpurouter-drc`, lib `gpurouter_drc_rs`): **5/5 unit tests passed**.
- **Real RTX 3070 integration suite** (`crates/gpurouter-cuda/tests/rtx3070_integration.rs`): **7/7 passed in 0.56 s**, including bit-exact kernel parity, NVML telemetry, 24/24 PTX entry resolution, VRAM guard rejection, and clean VRAM teardown.
- **Static & dynamic import audit**: `dumpbin /dependents` and in-process `K32EnumProcessModules` confirm zero `python*.dll`, zero `nvrtc*.dll`, and zero `cupy*` dependencies. Even `nvcuda.dll` and `nvml.dll` are loaded lazily via Win32 `LoadLibraryW` (UTF-16 / Chinese-path safe).

## 2. Precompiled PTX Inventory (`compute_75`, NVRTC 12.9)

Build-time script: `tools/compile_ptx.py` (loads `nvrtc64_120_0.dll` + `nvrtc-builtins64_129.dll` via `ctypes`).
Build log: `crates/gpurouter-cuda/ptx/compile_log.txt`
Machine-readable manifest: `crates/gpurouter-cuda/ptx/kernel_inventory.json`

| Module | Origin (read-only v2.4.0) | `.cu` Bytes | `.ptx` Bytes | `.ptx` SHA-256 | Kernels | NVRTC Log |
| --- | --- | ---: | ---: | --- | ---: | --- |
| `wavefront_core` | `gpurouter/gpu/kernels.py:_CUDA_SRC` | 54,235 | 194,653 | `b83e4e451c806d405d83b4614b3090c3f7cca2afe6efb780480107dd354a20a7` | 22 | 0 errors, 0 warnings |
| `wavefront_dir_v22` | `gpurouter/engine/v22_dir_wavefront.py:DIR_CUDA_SRC` | 9,142 | 93,859 | `7f68b6cfb9dfc4e3e428643bb30eef186e8387c41f75bc4db1989ad0e2bf496a` | 1 | 0 errors, 0 warnings |
| `wavefront_dir_v24` | `gpurouter/engine/_v24_gpu_wavefront_cb.py:_V24_DIR_KERNEL_SRC` | 6,697 | 40,564 | `b3db7d4e84451ef9605ca576a3ddb58d92f92010a072d34dab5cf2894e7624c1` | 1 | 0 errors, 0 warnings |
| **Total** | | **70,074** | **329,076** | | **24** | **0 errors, 0 warnings** |

Note on extraction audit: in addition to `gpurouter/gpu/kernels.py` (22 kernels), repository-wide scan found 2 additional directional wavefront kernels in `gpurouter/engine/v22_dir_wavefront.py` (`wavefront_relax_resident_dir`) and `gpurouter/engine/_v24_gpu_wavefront_cb.py` (`v24_wavefront_relax_dir`). All 24 kernels are extracted, compiled, embedded, and verified resolvable via `cuModuleGetFunction`.

### Kernel Entry List (24/24 Resolved on RTX 3070)

- `wavefront_core.ptx` (22): `fill_dist_kernel`, `wavefront_relax_step`, `wavefront_relax_resident`, `compact_run_blocks`, `backtrack_resident_kernel`, `scatter_add_i16_roi_cnts`, `scatter_add_i16_roi_const`, `fd_scatter_i16_const`, `fd_scatter_i16_cnts`, `fd_scatter2d_i16_const`, `fd_scatter2d_i16_cnts`, `fd_disk_counts`, `fd_disk_or_bits`, `init_batch_rois_kernel`, `seed_batch_sources_kernel`, `wavefront_relax_batch_resident`, `backtrack_batch_resident_kernel`, `batch_convergence_reduce`, `converge_probe`, `fill_two_roi`, `wf_seed_queue`, `wf_queue_persistent`
- `wavefront_dir_v22.ptx` (1): `wavefront_relax_resident_dir`
- `wavefront_dir_v24.ptx` (1): `v24_wavefront_relax_dir`

## 3. Crate Architecture (`crates/gpurouter-cuda`)

- `src/ffi.rs`: Direct `extern "system"` Win32 bindings (`LoadLibraryW`, `GetProcAddress`, `FreeLibrary`, `GetModuleHandleW`, `K32EnumProcessModules`, `K32GetModuleBaseNameW`) with UTF-16LE wide-string conversion (Chinese-path safe) and runtime module audit helpers.
- `src/nvml.rs`: Dynamic loader for `C:\Windows\System32\nvml.dll` (`nvmlInit_v2`, `nvmlShutdown`, `nvmlDeviceGetCount_v2`, `nvmlDeviceGetHandleByIndex_v2`, `nvmlDeviceGetName`, `nvmlDeviceGetMemoryInfo`, `nvmlDeviceGetUtilizationRates`, `nvmlDeviceGetTemperature`). Strict `CudaError::NotNvidiaDevice` rejection if missing or 0 GPUs.
- `src/driver.rs`: Dynamic loader for `C:\Windows\System32\nvcuda.dll` (`cuInit`, `cuDeviceGet`, `cuDeviceGetName`, `cuCtxCreate_v2`, `cuCtxDestroy_v2`, `cuModuleLoadDataEx`, `cuModuleUnload`, `cuModuleGetFunction`, `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemsetD8_v2`, `cuLaunchKernel`, `cuStreamSynchronize`, `cuCtxSynchronize`, `cuMemGetInfo_v2`). Safe RAII wrappers (`CudaDriver`, `CudaContext`, `CudaModule`, `CudaFunction`, `DeviceBuffer<T>`) with `Arc`-ordered teardown guaranteeing buffers and modules release before `cuCtxDestroy_v2`.
- `src/vram_arena.rs`: Pure-Rust port of `vram_arena.py` policy (`1..=124` GB clamp, default `6` GB / `6144` MiB, `resolve_vram_cap_mb`, `estimate_dilation_peak_bytes`, `VramArenaGuard`). Hard allocation guard checks both configured cap and real `cuMemGetInfo_v2` free VRAM before calling `cuMemAlloc_v2`.
- `src/kernels.rs`: Embeds all 3 `.ptx` files via `include_str!`, loads via `cuModuleLoadDataEx`, exposes generic lookup plus typed launch helpers for `fill_dist_kernel`, `fill_two_roi`, `fd_scatter_i16_const`, `fd_scatter_i16_cnts`, `fd_disk_counts`, `fd_disk_or_bits`, and `wavefront_relax_step`.

## 4. Real Hardware Verification Outputs

### `gpurouter-cuda` (`cargo test --release -p gpurouter-cuda --test rtx3070_integration -- --test-threads=1 --nocapture`)

```text
running 7 tests
test test_fd_scatter_and_disk_kernels_bit_exact ... [PARITY] fd_scatter_i16_{const,cnts} + fd_disk_{counts,or_bits} bit-exact
ok
test test_fill_dist_and_fill_two_roi_bit_exact ... [PARITY] fill_dist_kernel + fill_two_roi bit-exact across 384 cells x 2 buffers
ok
test test_nvml_rtx3070_telemetry ... [NVML] dev=0 name='NVIDIA GeForce RTX 3070' temp=25C util_gpu=4% util_mem=1% used=865.6MiB free=7326.4MiB total=8192.0MiB
ok
test test_ptx_load_and_all_kernels_resolve ... [CUDA] device='NVIDIA GeForce RTX 3070' free=7114.0MiB total=8191.5MiB
[PTX] Loaded 3 embedded PTX modules, resolved all 24/24 kernel entries
ok
test test_vram_arena_cap_guard_and_teardown ... [VRAM] initial=7114.0MiB after=7114.0MiB total=8191.5MiB; over-cap & over-free rejected
ok
test test_wavefront_relax_step_2layer_via_exact ... [PARITY] wavefront_relax_step 2-layer via route converged in 17 iters, tgt_cost=38.0000, max_diff=0.000000
ok
test test_zero_python_zero_nvrtc_in_process ... [RUNTIME CHECK] 46 modules loaded; zero python/nvrtc/cupy DLLs detected
ok

test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.56s
```

### `gpurouter-drc` (`cargo test --release -p gpurouter-drc -- --nocapture`)

```text
running 5 tests
test abi::tests::abi_version_and_error_table ... ok
test abi::tests::sat_lower_bound_is_disjoint_proof ... ok
test abi::tests::shape_convex_flags_and_sat ... ok
test abi::tests::buffered_intersects_touch_tol ... ok
test bvh::tests::bvh_finds_overlapping_pair ... ok

test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

### Static PE Import Audit (`dumpbin /nologo /dependents`)

Release test executable `rtx3070_integration-714ad0cfefd02db6.exe` (**1,146,880 bytes**, including all 329 KiB of embedded PTX):

```text
bcryptprimitives.dll
KERNEL32.dll
ntdll.dll
USERENV.dll
api-ms-win-core-synch-l1-2-0.dll
VCRUNTIME140.dll
api-ms-win-crt-string-l1-1-0.dll
api-ms-win-crt-math-l1-1-0.dll
api-ms-win-crt-runtime-l1-1-0.dll
api-ms-win-crt-stdio-l1-1-0.dll
api-ms-win-crt-locale-l1-1-0.dll
api-ms-win-crt-heap-l1-1-0.dll
```

No `python*.dll`, no `nvrtc*.dll`, no `cupy*`, and no static import of `nvcuda.dll` or `nvml.dll`.

## 5. Compliance & Isolation Check

- Read-only reference trees, main repository, archived `dist\*`, `C:\GPURouter`, and the Three Locks were untouched.
- Zero hits in all newly created files for prohibited client names or company names (checked via case-insensitive regex scan excluding `target/`).
- No background processes left running; VRAM returned cleanly (`7114.0 MiB` free before and after test execution).
