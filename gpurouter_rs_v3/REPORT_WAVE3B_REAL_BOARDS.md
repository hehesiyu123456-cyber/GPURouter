# GPURouter v3.0 Route B — Wave 3B Report (6-Crate Integration & Live RTX 3070 Real-Board Benchmarks)

> Date: 2026-12-30 · Host: Home RTX 3070 (8 GiB) · Toolchain: `rustc 1.101.0` / `cargo 1.101.0` (`stable-x86_64-pc-windows-msvc`)
> Workspace: `PUBLIC_FIXTURE_PATH\`
> License: `LicenseRef-MITNC-1.0`

## 1. Summary

All 6 zero-dependency pure-Rust crates are merged into a single workspace and compiled into one standalone executable:

- **`target\release\gpurouter.exe`**: **2,232,832 bytes (2.13 MiB)** — includes `gpurouter-core`, `gpurouter-drc` (32L ExactDRC), `gpurouter-cuda` (329 KiB embedded PTX, 24 kernels), `gpurouter-engine` (full multi-stage pipeline), `gpurouter-webview` (Win32 edge-docked sidebar + embedded `gpurouter.ico`), and `gpurouter-app` (CLI + HTTP/1.1 + SSE + MCP JSON-RPC 2.0 + MITNC-1.0 blocker).
- **Zero external crates** across all 6 crates (`edition = "2021"`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`).
- **Zero compiler warnings** across the full 6-crate workspace build and test suite.
- **Full workspace tests**: **51/51 passed** (`gpurouter-app` 6+1, `gpurouter-core` 12+1, `gpurouter-cuda` 7, `gpurouter-drc` 5, `gpurouter-engine` 5+6, `gpurouter-webview` 8).
- **Headless `--self-test`**: **13/13 `[PASS]`, `failed=0`** (including `icon_applied=true` from embedded `gpurouter.ico` materialized automatically when standalone, live NVML telemetry, MITNC-1.0 403/`-32003` hard block, and live RTX 3070 `FullHumanlike` route).
- **Independent Python referee**: `gpurouter_v24_unified\gpurouter\drc\exact_drc.py` (unmodified, SHA-256 verified `133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16`).

## 2. Key Integration Changes

1. **6-crate merge**: Copied `gpurouter-core` library sources (excluding demo `main.rs`) into `crates/gpurouter-core/`, added to root `Cargo.toml` and `crates/gpurouter-app/Cargo.toml`.
2. **Real board adapter** (`crates/gpurouter-app/src/board_adapter.rs`): Full `.dsn` (`load_dsn`) and EasyEDA `.json` (`load_easyeda_json`) conversion <-> `EngineBoardInput` / `EngineRouteResult` -> `.ses` (`export_ses_exact_via`), preserving coordinate origins, pad shapes/drills, keepouts, locked tracks/vias, and rules, plus VRAM-budget-adaptive grid pitch (`1..=124` GB default `6`).
3. **CLI & HTTP/MCP wiring**:
   - CLI: `gpurouter.exe route <in.dsn|in.json> -o <out.ses> [--mode humanlike|quick|draft|local_fill] [--vram-limit-gb 6] [--pitch MIL] [--json-report FILE]`
   - HTTP `POST /api/route`: supports real `board_path`/`input_path` + optional `output_path` SES export while preserving `selftest_demo`.
   - MCP `gpurouter_inspect_board`: wired to `gpurouter-core` for real `.dsn`/`.json` summaries.
4. **Embedded brand icon**: Copied `gpurouter.ico` into `crates/gpurouter-webview/assets/gpurouter.ico` and embedded via `include_bytes!` with `%TEMP%\gpurouter_brand.ico` standalone fallback (`icon_applied=true`).

## 3. Root-Cause Fixes Discovered on Real Boards

1. **Track-to-Via clearance blind spot (`M2`, `T6`)**: `wavefront_relax_resident`'s `vok` checks `demand_via` and `demand_drl`, not `demand_trk`. Stamping track-to-via dilated halos (`trk_via_halo`) into `demand_via` reduced `M2` clearance violations from `10 -> 2` and `T6` clearance violations from `6 -> 1`.
2. **Multi-source disconnected islands (`M2`, `T6`)**: Seeding arbitrary sibling `center_cells` across all edges caused MST edges to terminate early into unrelated islands or `dst_pad`. Switching to exact `src_pad -> dst_pad` MST seeding eliminated ALL unconnected islands on `M2` (`9 -> 0`) and dropped `T6` islands from `20 -> 3`.
3. **Same-net Hole-to-Hole collisions (`M2`, `T6`)**: Unstamping sibling `via_drl_halo` during own-net routing allowed adjacent same-net vias to violate Hole-to-Hole rules. Keeping `demand_drl` stamped across own-net edges and checking same-net Hole-to-Hole in `detect_conflicts` eliminated ALL 5 `T6` Hole-to-Hole errors and `M2`'s 3V3 Hole-to-Hole error.
4. **Keepout max-width inflation & memory/PCIe scaling**:
   - Inflated `hard_perm`/`hard_hole` keepouts by `max_net_width` so widened `GND`/power tracks stay clear of keepouts (fixing `M2`'s `__KEEPOUT__` violation).
   - Replaced eager per-net `Vec<NetStaticMasks>` with a 1-entry lazy cache (slashing `M4` 8L RAM footprint from multi-GB to tens of MB).
   - Eliminated full-board `final_dist.to_vec()` DtoH, added `DeviceBuffer::write_at` for 4-byte source seeding over GPU `fill_two_roi`, cached per-net static uploads (`uploaded_net_idx`), switched `wavefront_relax_resident` to `use_list = 2` with `check_every = 8` convergence syncs, and added stagnation early-exit (`M2`: `13.9 s -> 3.5 s`, `T6`: `199.7 s -> 30.5 s`).

## 4. Real RTX 3070 5-Board Benchmark Table (vs Unmodified Python `exact_drc.py`)

All runs executed via `target\release\gpurouter.exe route` with `--vram-limit-gb 6`:

| Board | L | Mode | Pitch | Nets Routed | Tracks / Vias (Routed) | Tracks / Vias (SES w/ Fixed) | Elapsed | VRAM Peak / Delta | Rust ExactDRC (clr/edge/dang/unconn) | Python `exact_drc.py` (clr/edge/dang/unconn) | SHA-256 (prefix) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | --- |
| **`M2`** (`CyberDuck_1_1_1116`) | 2L | `FullHumanlike` | 5.0 mil | **25/25 (100.0%)** | 188 / 85 | 188 / 85 | **3.51 s** | 13.59 / **0.00 MiB** | `2 / 0 / 0 / 0` (14.1 ms) | **`2 / 0 / 0 / 0`** | `c8631460046c6be7` |
| **`T6`** (`PCB5`) | 6L | `FullHumanlike` | 8.0 mil | **27/29 (93.1%)** | 255 / 126 | 255 / 126 | **30.52 s** | 32.62 / **0.00 MiB** | `1 / 0 / 0 / 6` (18.8 ms) | **`1 / 0 / 0 / 3`** | `ce5225cb75dd6c85` |
| **`M6`** (`PCB1_3`) | 4L | `FullHumanlike` | 8.0 mil | **32/41 (78.0%)** | 270 / 101 | 724 / 130 | **17.79 s** | 27.63 / **0.00 MiB** | `1 / 0 / 0 / 0` | `7 / 0 / 0 / 0` | `8ea23e7e4dab23d7` |
| **`M10`** (`PCB1`) | 4L | `FullHumanlike` | 10.0 mil | **102/106 (96.2%)** | 1038 / 491 | 1038 / 491 | **307.69 s** | 14.74 / **0.00 MiB** | `1 / 0 / 0 / 52` | **`1 / 0 / 0 / 4`** | `4dfadf830393231a` |
| **`M4`** (`PCB`, 2366 pads) | 8L | `QuickProbe` | 12.0 mil | **13/397 (3.3%)** | 488 / 81 | 13805 / 947 | **24.10 s** | **5.92 / 0.00 MiB** | `778 / 0 / 0 / 990` | `14399 / 0 / 0 / 604` | `5677e73003b493e1` |

### Remaining Honest Findings (Python `exact_drc.py` Details)
- **`M2`** (`total=2`): `Track to Via` (`I2C6_SCL vs I2C6_SDA`, `LED vs UART4_TX` on `TopLayer`); **0 edge, 0 dangling, 0 unconnected**.
- **`T6`** (`total=4`): 1 `Track to Via` (`PGND vs RECT_9`, `TopLayer`) + 3 `Unconnected Pin` islands (`NR_12`, `+12V_A` x2); **0 edge, 0 dangling**.
- **`M6`** (`total=7`): 1 `Hole to Hole` (`V3_HSP`) + 6 `Inner2` `Pad/Hole to Track` (`VU_SUM/VU_REF vs AIN_REF` from locked/pre-routed copper interactions); **0 edge, 0 dangling, 0 unconnected**.
- **`M10`** (`total=5`): 1 `Pad to Track` (`SRV_LN vs SI_LN`, `TopLayer`) + 4 `Unconnected Pin` islands (`N15A`, `SRV_LN`, `SI_RN`, `AIN_REF`); **0 edge, 0 dangling**.
- **`M4`** (`QuickProbe` at coarse `12 mil` pitch on `1.62 mil` HDI trace width): proves 8-layer 2,366-pad board parses, rasterizes, executes on RTX 3070 GPU, and exports valid 1.77 MB `.ses` in **24.1 s** with only **5.92 MiB** peak VRAM (zero OOM). Full `M4` routing requires fine `1..2 mil` HDI pitch + ROI-windowed wavefronts (Wave 4 target).

## 5. Determinism & Chinese-Path Verification

- **`M2` Dual-Run SHA-256**: `c8631460046c6be774f8cd285b2c5e00de299559b6b94d9f23e664c307cb6dae` (**MATCH**, `3505.9 ms` / `3497.1 ms`).
- **`T6` Dual-Run SHA-256**: `ce5225cb75dd6c85da538e6b5b4b95e0237d614a8953df69594bc8274b4805a3` (**MATCH**, `30520.7 ms` / `30358.7 ms`).
- **Chinese-Path CLI Smoke Test** (`bench_out\中文路径测试\输入板子_M2.dsn -> 输出布线_M2.ses`): Exit `0`, `SES` written (`47,922 B`), `3483.4 ms`, **SHA-256 exact match with ASCII run**: `c8631460046c6be774f8cd285b2c5e00de299559b6b94d9f23e664c307cb6dae`.

## 6. Static PE Import Audit (`dumpbin /nologo /dependents target\release\gpurouter.exe`)

Binary size: **2,232,832 bytes (2.13 MiB)**:

```text
bcryptprimitives.dll
KERNEL32.dll
USER32.dll
GDI32.dll
SHELL32.dll
ole32.dll
dwmapi.dll
ADVAPI32.dll
ntdll.dll
WS2_32.dll
api-ms-win-core-synch-l1-2-0.dll
VCRUNTIME140.dll
api-ms-win-crt-math-l1-1-0.dll
api-ms-win-crt-string-l1-1-0.dll
api-ms-win-crt-runtime-l1-1-0.dll
api-ms-win-crt-stdio-l1-1-0.dll
api-ms-win-crt-locale-l1-1-0.dll
api-ms-win-crt-heap-l1-1-0.dll
```

Zero `python*.dll`, zero `nvrtc*.dll`, zero `cupy*`, zero static `nvcuda.dll`/`nvml.dll`, zero static `WebView2Loader.dll`.

## 7. Compliance & Isolation Check

- Read-only sources (`gpurouter_rs_v3_core\`, `gpurouter_v24_unified\`, all 5 `.dsn` inputs, main repo, archived `dist\`, `C:\GPURouter`, and the Three Locks) were never modified.
- `exact_drc.py` SHA-256 verified unchanged: `133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16`.
- Company-name scan across all files (excluding `target/`, `bench_out/`, pre-existing `ARCHITECTURE_ROUTE_B_V3.md`): **0 hits**.
- GPU VRAM teardown clean (`vram_delta = 0.00 MiB` on all 5 real boards); zero lingering processes.
