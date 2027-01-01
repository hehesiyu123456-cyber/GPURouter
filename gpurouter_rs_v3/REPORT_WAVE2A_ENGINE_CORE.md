# GPURouter v3.0 Route B — Wave 2A Report (`gpurouter-engine` Core Solver Pipeline)

> Date: 2026-12-30 · Host: Home RTX 3070 (8 GiB) · Toolchain: `rustc 1.101.0` / `cargo 1.101.0` (`stable-x86_64-pc-windows-msvc`)
> Workspace: `PUBLIC_FIXTURE_PATH\`
> License: `LicenseRef-MITNC-1.0`

## 1. Summary

Wave 2A (`crates/gpurouter-engine/`) is implemented, integrated with `gpurouter-cuda` and `gpurouter-drc`, and verified on physical RTX 3070 hardware:

- **Zero external crates**: `gpurouter-engine` depends exclusively on local path crates `gpurouter-cuda` and `gpurouter-drc` (`edition = "2021"`).
- **Zero compiler warnings** across the full workspace (`gpurouter-cuda`, `gpurouter-drc`, `gpurouter-engine`) in `--release` (`lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`).
- **Full workspace test pass**: **17/17 passed** (`gpurouter-cuda` 7/7, `gpurouter-drc` 5/5, `gpurouter-engine` 5/5).
- **Pure-Rust + embedded PTX runtime**: `dumpbin /dependents` on `rtx3070_engine_tests.exe` (**1,523,200 bytes / 1.45 MiB**, including all 329 KiB PTX + 32L ExactDRC + solver + tests) confirms only standard Windows CRT/Kernel32/ntdll/USERENV/bcryptprimitives DLLs. Zero `python*.dll`, zero `nvrtc*.dll`, zero `cupy*`.
- **100% completion, `ExactDRC 0/0/0`, byte-identical determinism, clean VRAM teardown** across 2-layer crossing, 4-layer congested multi-source, and both 9-state directional GPU PTX kernels (`v22` and `v24`).

## 2. Crate Layout & Added Helpers

### Updated `crates/gpurouter-cuda/src/kernels.rs`
Added safe typed launch wrappers (no raw CUDA parameter arrays needed in `gpurouter-engine`):
- `launch_compact_run_blocks`
- `launch_wavefront_relax_resident`
- `launch_backtrack_resident`
- `launch_wavefront_relax_resident_dir` (v2.2 9-state directional)
- `launch_v24_wavefront_relax_dir` (v2.4 9-state directional)

### New `crates/gpurouter-engine/src/`
- `types.rs`: Decoupled I/O boundary structs (`EngineBoardInput`, `EngineLayerSpec`, `EngineDesignRules`, `EngineNet`, `EnginePad`, `EnginePadShape`, `EngineKeepout`, `EngineTrack`, `EngineVia`, `EngineRouteConfig` with `vram_limit_gb` clamped `1..=124` default `6`, `WavefrontKernelMode`, `EngineDrcSummary`, `EngineRouteResult`).
- `sha256.rs`: Zero-dependency FIPS 180-4 SHA-256 and canonical `route_fingerprint` over sorted tracks/vias.
- `static_field.rs`: Board outline safe margin, keepouts, pad copper & drill rasterization, clearance inflation, preferred H/V layer direction penalties (`h_pen`, `v_pen`), and `DiskOffsets` for GPU disk dilation.
- `wavefront_gpu.rs`: VRAM-resident `GpuWavefrontSolver` invoking embedded PTX kernels (`fill_dist_kernel`, `fill_two_roi`, `fd_disk_or_bits`, `fd_disk_counts`, `fd_scatter_i16_const`, `compact_run_blocks`, `wavefront_relax_resident`, `backtrack_resident_kernel`, `wavefront_relax_step`, `wavefront_relax_resident_dir`, `v24_wavefront_relax_dir`), tracked by `VramArenaGuard`.
- `pathfinder.rs`: Deterministic Prim MST multi-pin decomposition, multi-source subtree seeding, negotiated congestion loop (present/history penalties, rip-up & reroute), GPU halo dilation stamping, and ExactDRC feedback loop.
- `post_smooth.rs`: Collinear vertex merge, conservative 45°/90° staircase chamfer, duplicate via removal, and back-to-back redundant via pair elimination (every rewrite gated by in-process ExactDRC).
- `drc_referee.rs`: Direct in-process pure-Rust calls to `gpurouter_drc_rs::engine::clearance_pass` and `edge_violation` (zero C-ABI marshaling overhead), plus exact Union-Find per-net connectivity and dangling endpoint verification.

## 3. Real RTX 3070 Integration Results (`gpurouter-engine`)

Command: `cargo test --release -p gpurouter-engine -- --test-threads=1 --nocapture`

| Test / Case | Kernel Mode | Nets | PF Iters | Conflicts | WF Launches | FD Launches | Tracks / Vias | Smooth Segs / Vias | ExactDRC (clr/edge/dang/unconn) | DRC ms | Total ms | VRAM Peak / Delta | SHA-256 (prefix) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: | --- |
| `2L_ISO` | `IsotropicResident` | 4/4 | 1 | 0 | 174 | 18 | 6 / 4 | 6→6 / 4→4 | 0 / 0 / 0 / 0 | 0.05 | 185.07 | 0.12 / 0.00 MiB | `61d230bcdc5380cc` |
| `4L_MS_R1` | `IsotropicResident` | 5/5 | 1 | 0 | 410 | 35 | 10 / 7 | 21→21 / 7→7 | 0 / 0 / 0 / 0 | 0.25 | 127.91 | 0.31 / 0.00 MiB | `1370048f623aed96` |
| `4L_MS_R2` | `IsotropicResident` | 5/5 | 1 | 0 | 410 | 35 | 10 / 7 | 21→21 / 7→7 | 0 / 0 / 0 / 0 | 0.26 | 149.84 | 0.31 / 0.00 MiB | `1370048f623aed96` |
| `2L_DIR_V24` | `DirectionalV24` | 4/4 | 1 | 0 | 191 | 18 | 6 / 4 | 6→6 / 4→4 | 0 / 0 / 0 / 0 | 0.05 | 96.91 | 0.41 / 0.00 MiB | `61d230bcdc5380cc` |
| `2L_DIR_V22` | `DirectionalV22` | 4/4 | 1 | 0 | 183 | 24 | 6 / 4 | 6→6 / **8→4** | 0 / 0 / 0 / 0 | 0.04 | 100.36 | 0.41 / 0.00 MiB | `00630595bd8499e9` |

- **4L Dual-Run Deterministic SHA-256**: `1370048f623aed96406599b2e36ba08002a4a6c833a8c5cb059b13ce9930a80e` (100% identical across both independent runs).
- **Post-Smooth Test**: `segs=4->3`, `vias=2->0`, `ExactDRC=0/0/0` (`2L_DIR_V22` also collapsed redundant vias `8->4` automatically).
- **Runtime DLL Audit**: 44 modules loaded inside engine test process; zero `python`/`nvrtc`/`cupy` DLLs.

## 4. Full Workspace Test Summary

Command: `cargo test --release --workspace -- --test-threads=1`

- `gpurouter-cuda` (`rtx3070_integration`): **7 passed, 0 failed** (0.54 s)
- `gpurouter-drc` (unit tests): **5 passed, 0 failed** (0.00 s)
- `gpurouter-engine` (`rtx3070_engine_tests`): **5 passed, 0 failed** (0.63 s)
- Total warnings: **0**

## 5. Static PE Import Audit (`dumpbin /nologo /dependents`)

`rtx3070_engine_tests-456c1fb2ecb836f7.exe` (**1,523,200 bytes**):

```text
bcryptprimitives.dll
KERNEL32.dll
ntdll.dll
USERENV.dll
api-ms-win-core-synch-l1-2-0.dll
VCRUNTIME140.dll
api-ms-win-crt-math-l1-1-0.dll
api-ms-win-crt-string-l1-1-0.dll
api-ms-win-crt-runtime-l1-1-0.dll
api-ms-win-crt-stdio-l1-1-0.dll
api-ms-win-crt-locale-l1-1-0.dll
api-ms-win-crt-heap-l1-1-0.dll
```

## 6. Compliance & Isolation Check

- Zero touch on `gpurouter_rs_v3_core\`, `gpurouter_rs_v3_webview\`, main repo, archived `dist\`, `C:\GPURouter`, read-only reference trees, and the Three Locks.
- MITNC-1.0 & company-name scan across all authored files (excluding `target/` and pre-existing `ARCHITECTURE_ROUTE_B_V3.md`): **0 hits**.
- GPU VRAM released cleanly on teardown (`vram_delta = 0.00 MiB` on all 5 test cases).
