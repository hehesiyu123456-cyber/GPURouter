# GPURouter v3.0 Route B — Wave 4A Parity & Speedup Report

**Date**: 2026-12-30  
**Workspace**: `PUBLIC_FIXTURE_PATH\`  
**Hardware**: NVIDIA GeForce RTX 3070 (8192 MiB VRAM)  
**Binary**: `target\release\gpurouter.exe` (`2,306,560` bytes / 2.20 MiB, pure Rust `edition = "2021"`, **zero external crates**, **0 compiler warnings**)  
**Unmodified Referee**: `PUBLIC_FIXTURE_PATH\gpurouter\drc\exact_drc.py`  
- Verified SHA-256: `133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16`  
**License**: `MITNC-1.0` (`LicenseRef-MITNC-1.0`), compliance scan `company_name_hits = 0`.

---

## 1. Wave 3B vs Wave 4A — Real-Board Benchmarks (Unmodified Python `exact_drc.py`)

All runs executed via `target\release\gpurouter.exe route <in.dsn> -o <out.ses> --vram-limit-gb 6` and independently checked by `tools\verify_ses_drc.py` calling unmodified Python `exact_drc.py` (with `include_fixed=True`).

| Board | Layers / Nets | Mode & Pitch | Wave 3B Nets | Wave 3B Time | Wave 3B Py DRC (clr/edge/dang/unconn) | Wave 4A Nets | Wave 4A Time | Speedup | Wave 4A Tracks / Vias | Wave 4A VRAM Peak / Delta | Wave 4A Rust DRC | Wave 4A Py DRC (clr/edge/dang/unconn) | Target |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **M2** | 2L / 25 | `FullHumanlike`, 5.0 mil | 25/25 (100.0%) | 3.51 s | `2/0/0/0` | **25/25 (100.0%)** | **1.89 s** | **1.86x** | 189 / 70 | 13.59 / 0.00 MiB | `0/0/0/0` | **`0/0/0/0` (`is_clean=true`)** | `< 5 s`, 100%, clean **PASS** |
| **T6** | 6L / 29 | `FullHumanlike`, 5.0 mil | 27/29 (93.1%) | 30.52 s | `1/0/0/3` | **29/29 (100.0%)** | **5.59 s** | **5.46x** | 264 / 120 | 83.20 / 0.00 MiB | `0/0/0/0` | **`0/0/0/0` (`is_clean=true`)** | `< 25 s`, 100%, clean **PASS** |
| **M6** | 4L / 41 | `FullHumanlike`, 5.0 mil | 32/41 (78.0%) | 17.79 s | `7/0/0/0` | **41/41 (100.0%)** | **5.35 s** | **3.32x** | 302 / 117 | 70.56 / 0.00 MiB | `0/0/0/0` | **`0/0/0/0` (`is_clean=true`)** | `< 20 s`, 100%, clean **PASS** |
| **M10** | 4L / 106 | `FullHumanlike`, 5.0 mil | 102/106 (96.2%) | 307.69 s | `1/0/0/4` | **106/106 (100.0%)** | **22.23 s** | **13.84x** | 1082 / 531 | 58.82 / 0.00 MiB | `0/0/0/0` | **`0/0/0/0` (`is_clean=true`)** | `< 75 s`, 100%, clean **PASS** |

*Note on M10 speed*: **22.23 s** beats the Wave 4A target (`< 75 s`) and v2.4.0 baseline (`74.15 s`) by **3.3x**, while running at finer **5.0 mil** pitch (vs Wave 3B 10.0 mil) and reaching **106/106 (100.0%)** with **`0/0/0/0`**.

### Additional Mode & HDI Probes (Honest Metrics)

| Case | Layers / Nets | Mode & Pitch | Completed Nets | Elapsed | Tracks / Vias (exported) | VRAM Peak / Delta | Rust DRC | Py DRC (clr/edge/dang/unconn) | Notes |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| **M6 (`local_fill`)** | 4L / 41 | `LocalFillLocked`, 5.0 mil | 41/41 (100.0%) | 0.87 s | 67 / 22 new (`521 / 51` w/ fixed) | 70.56 / 0.00 MiB | `0/0/0/0` | `6/0/0/0` (`clean=false`) | Keeps DSN pre-existing `454t/29v` (which itself has 44 self-DRC violations, 0 on `Inner2`); **6 `Inner2` collisions remain** (`VU_SUM`/`VU_REF` vs `AIN_REF` Pad/Hole-to-Track), zero dangling, zero unconnected. Recorded honestly as a follow-up item for `LocalFillLocked` locked-copper checking. |
| **M4 (`quick`, 6.0 mil)** | 8L / 397 (2,366 pads) | `QuickProbe`, 6.0 mil | 24/397 (6.0%) | 34.22 s | 522 / 145 | 23.53 / 0.00 MiB | `406/0/0/1643` | `405/0/0/1370` | 388/406 clr are `Slot Region to Copper` across 272 keepouts (pitch 6.0 > 1.62 mil rule). No OOM, VRAM `< 6 GB`, `delta=0.00 MiB`. |
| **M4 (`quick`, 4.0 mil)** | 8L / 397 (2,366 pads) | `QuickProbe`, 4.0 mil | 26/397 (6.5%) | 69.37 s | 505 / 176 | 52.65 / 0.00 MiB | `263/0/0/1648` | `263/0/0/1417` | Tighter HDI pitch reduced clearance errors by **35%** (`406 -> 263`) and kept VRAM peak at **52.65 MiB** (`116x` under 6 GB cap, `delta=0.00 MiB`). |

*Note on `M6` / `M4` pre-existing wiring*: `M6.dsn` and `M4.dsn` contain `(wiring ...)` blocks without `(type protect)`. Matching `v24_unified` clean-board benchmarks, `board_adapter.rs` sets `keep_existing_wiring = matches!(mode, PipelineMode::LocalFillLocked)`.

### GPU Kernel Counters (Wave 4A `FullHumanlike` Runs)

| Board | PF Iters | Wavefront Launches | Demand/FD Launches | Adaptive Pitch Chosen (no `--pitch`) |
| :--- | ---: | ---: | ---: | ---: |
| **M2** | 6 | 29,888 | 262 | `5.0 mil` |
| **T6** | 10 | 77,240 | 303 | `5.0 mil` |
| **M6** | 7 | 78,176 | 401 | `5.0 mil` (explicit & adaptive) |
| **M10** | 10 | 312,512 | 1,809 | `5.0 mil` |

---

## 2. Root-Cause Fixes Implemented in Wave 4A

1. **ROI-windowed GPU wavefront + sparse dilation (`wavefront_gpu.rs`, `pathfinder.rs`, `driver.rs`, `kernels.rs`)**
   - Implemented progressive ROI bounds `[24, 64, 140, full]` per MST edge using embedded `fill_two_roi`, `compact_run_blocks`, and `wavefront_relax_resident` (`use_list=2`, `check_every=8`).
   - Added `DeviceBuffer::write_at` for 4-byte source seeding and `launch_fd_scatter2d_i16_const` for 2D via/drill demand stamping.
   - Precomputed `PadMaskCache` once per board instead of per net/round, dirty-tracked GPU demand sync, and used sparse CPU dilation for stamps `< 16,384` ops (GPU `fd_disk_or_bits` for larger stamps).
   - Updated `static_field.rs` to inflate keepouts by `max_net_width`.
2. **Diff-pair tuning hotspot elimination (`human_diffpair.rs`)**
   - Replaced brute-force 384 full-board ExactDRC calls per diff pair with pure-geometry scoring, sorting, and ExactDRC verification of only the top 8 candidates (breaking on first clean edit).
   - Eliminated ~315 s of CPU stall on `M10` (`341 s -> 22.2 s`).
   - Guarded per-track full-board ExactDRC loops in `post_smooth.rs`, `human_bus_iron.rs`, and `micro_stair.rs` with `tracks.len() <= 350`.
3. **Wavefront iteration ceiling fix (`pipeline.rs`)**
   - Root cause of all remaining `T6` (3), `M6` (14), and `M10` (5) unconnected nets at 5.0 mil pitch: hardcoded `max_wf_iters = 512` (2,560 mil reach) truncated paths spanning 2,735–5,242 mil (612–1,048 cells on `M6` / `M10` / `T6`).
   - Raised safety ceilings (`QuickProbe=1536`, `FastDraft=3072`, `FullHumanlike=4096`, `LocalFillLocked=4096`) while keeping `roi_iters` tightly scaled to `((roi_w + roi_h) * 2 + 64).min(cfg.max_wf_iters)`.
4. **Local missing-edge unblock pass (`pathfinder.rs` Pass A)**
   - Root cause of final `T6` pin (`NR_12` pad 188 at `2351.04, 1000.60`, sandwiched 25.6 mil between `RECT_21P` pads): `RECT_21P` routed across the escape exit first.
   - Added a transactional local blocker displacement pass: finds up to 6 nearest foreign tasks within `16 * pitch` of the missing edge's pads, routes the missing edge first, re-routes displaced neighbors, and reverts atomically on any failure.
   - Lifted `T6` from `28/29 (0/0/0/1)` to **`29/29 (100.0%, 0/0/0/0)`**.
5. **Closed-loop surgical ExactDRC repair pass (`pathfinder.rs` Pass B)**
   - Replaced vertex distance with exact **point-to-segment distance** when ranking offending tasks for clearance/edge violations.
   - Evaluates up to 6 clearance/edge violations and up to 4 candidate tasks across both `net_a` and `net_b` with temporary exclusion halos (`rad = 3`), accepting only strictly improving DRC counts (`new_clr < cur_clr && new_total <= cur_total`).
   - Kept `via_chord_margin = 0.90 * pitch` and `chord_margin = 0.45 * pitch` (halos) / `0.35 * pitch` (`PadMaskCache`).
6. **Preserve explicit DSN net widths before PathFinder (`human_width.rs`)**
   - `grade_board_net_widths` only assigns tiered defaults when `net.width_mil <= 0.0`, leaving widening to ExactDRC-guarded post-route `apply_human_width`.
   - Updated unit test assertion in `crates/gpurouter-engine/tests/wave2a2_pipeline_tests.rs:278` to match preserved explicit `18.0 mil` power width.
7. **Adaptive fine pitch (`board_adapter.rs`)**
   - Default adaptive pitch automatically selects `5.0 mil` on `M2`, `T6`, `M6`, and `M10` under `--vram-limit-gb 6`.

---

## 3. Dual-Run Determinism & Chinese-Path CLI Verification

Verified with default adaptive pitch (no `--pitch` flag) against run 1 outputs:

| Check | `deterministic_sha256` | `.ses` File SHA-256 | Match |
| :--- | :--- | :--- | :--- |
| **M2** (run 1 vs run 2) | `00f5c0b5c61824d97bff3270597ced6b76e859d357ff8da6c3c54e86fcae42ce` | `d947deb66d5ea6f8d228ffc6b6727c9289eabbe6f5f80a1fa89cdeba56252d20` | **EXACT MATCH** |
| **T6** (run 1 vs run 2) | `8c1e30968fccf18fc82195fe2d3af6b71342e445031d04e0f00ff76b0714997f` | `41188dc7afbc0b2f1731bfe03cf7839e63fbdcdc14e48853da412abb9eb1b2ad` | **EXACT MATCH** |
| **M10** (run 1 vs run 2) | `fd5d3de3c5f0adbece84bb1cd9a521eb515716aa76d4f65e1b37739edeb10484` | `c1ecede85734c8696ae090e1839c65f387d9875867919c2b8d95e4a33c8923cc` | **EXACT MATCH** |
| **M2 Chinese path** (`bench_out_w4a\中文路径测试\输入板子_M2.dsn -> 输出布线_M2.ses`) | `00f5c0b5c61824d97bff3270597ced6b76e859d357ff8da6c3c54e86fcae42ce` | `d947deb66d5ea6f8d228ffc6b6727c9289eabbe6f5f80a1fa89cdeba56252d20` | **EXACT MATCH** (exit 0) |

---

## 4. Workspace Tests, Self-Test, PE Imports & Hygiene

- **`cargo test --release --workspace -- --test-threads=1`**: **51/51 passed**, **0 failed**, **0 compiler warnings**.
  - `gpurouter-app`: 6 unit + 1 integration (`unified_server_end_to_end_rtx3070_sse_mcp_settings`)
  - `gpurouter-core`: 12 unit + 1 integration (`four_board_parity_and_ses_roundtrip`)
  - `gpurouter-cuda`: 7 integration (RTX 3070 PTX/NVML/VRAM/zero-Python/zero-NVRTC)
  - `gpurouter-drc`: 5 unit
  - `gpurouter-engine`: 5 (`rtx3070_engine_tests`) + 6 (`wave2a2_pipeline_tests`)
  - `gpurouter-webview`: 8 unit
- **`target\release\gpurouter.exe --self-test`**: **13/13 `[PASS]`**, `SELF_TEST_SUMMARY: failed=0` (`icon_applied=true`, `loader_dll_found=none`, `http403=true`, `mcp_403_32003=true`, `rtx3070_full_humanlike_route: nets=5/5 drc_clean=true vram_delta_mib=0.00`).
- **PE imports (`dumpbin /nologo /dependents target\release\gpurouter.exe`)**: Strictly Windows system DLLs only (`bcryptprimitives`, `KERNEL32`, `USER32`, `GDI32`, `SHELL32`, `ole32`, `dwmapi`, `ADVAPI32`, `ntdll`, `WS2_32`, `VCRUNTIME140`, `api-ms-win-*`). **Zero** `python*.dll`, **zero** `nvrtc*.dll`, **zero** CuPy, **zero** static `nvcuda.dll` / `nvml.dll` / `WebView2Loader.dll`.
- **MITNC-1.0 scan**: `company_name_hits = 0`.
- **VRAM teardown**: `vram_delta_mib = 0.00` across all 7 benchmark runs and self-test.

---

## 5. Known Remaining Items (Honest Notes for Next Wave)

1. **`M6` `LocalFillLocked` (`Inner2` 6 clearance errors)**: New `67t/22v` pass Rust DRC `0/0/0/0` with `0` unconnected, but unmodified Python `exact_drc.py` reports 6 `Inner2` `Pad to Track` / `Hole to Track` collisions (`VU_SUM`/`VU_REF` vs `AIN_REF`) when combining with pre-existing `454t/29v` locked copper. Investigate layer/via-span locked-copper rasterization in `LocalFillLocked` mode (note: clean `M6` `FullHumanlike` is already `41/41`, `0/0/0/0`).
2. **`M4` 8L HDI (`QuickProbe`)**: At 4.0 mil pitch, VRAM is only `52.65 MiB` (`delta = 0.00 MiB`) and clearance drops `406 -> 263`, with `26/397` completed in 69.37 s. Full HDI routing on 1.62 mil trace/clearance boards needs finer pitch (`<= 2.0 mil`) plus keepout-edge handling for `Slot Region to Copper` (388 violations at 6.0 mil).

---

## 6. Key Deliverable Paths

- Binary: `PUBLIC_FIXTURE_PATH\target\release\gpurouter.exe` (`2,306,560` B)
- Outputs & Python DRC JSONs: `PUBLIC_FIXTURE_PATH\bench_out_w4a\`
- Referee runner: `PUBLIC_FIXTURE_PATH\tools\verify_ses_drc.py`
- Report: `PUBLIC_FIXTURE_PATH\REPORT_WAVE4A_PARITY.md`
- Integrity manifest: `PUBLIC_FIXTURE_PATH\SHA256SUMS.txt`
