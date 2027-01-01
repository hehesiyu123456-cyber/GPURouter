# GPURouter v3.0 Route B — Wave 2A-2 Report (Full Engineering Pipeline Modules)

> Date: 2026-12-30 · Host: Home RTX 3070 (8 GiB) · Toolchain: `rustc 1.101.0` / `cargo 1.101.0` (`stable-x86_64-pc-windows-msvc`)
> Workspace: `PUBLIC_FIXTURE_PATH\`
> License: `LicenseRef-MITNC-1.0`

## 1. Summary

Wave 2A-2 completes the full pure-Rust engineering routing pipeline inside `crates/gpurouter-engine/`:

- **Zero external crates** (`[dependencies]` contains only local `gpurouter-cuda` + `gpurouter-drc`, `edition = "2021"`).
- **Zero compiler warnings** across the full workspace (`--release`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`).
- **Full workspace suite**: **23/23 passed** (`gpurouter-cuda` 7/7, `gpurouter-drc` 5/5, `gpurouter-engine` core 5/5, `gpurouter-engine` Wave 2A-2 pipeline 6/6).
- **Zero runtime Python / CuPy / NVRTC**: confirmed via in-process `K32EnumProcessModules` audit.
- **Signature features active & verified**: parallel bus ironing (`default ON`), differential pair serpentine tuning, IPC-2152 tiered trace width + adaptive relaxation, fine-pitch BGA/SMD escape fanout + diff corridor pairing, decoupling/power ordering, manual lock byte-exact preservation (`LocalFillLocked`), micro-staircase collapse, and all 4 preset modes with `RouteObserver` SSE-ready events.

## 2. New Modules (`crates/gpurouter-engine/src/`)

| Module | Purpose & Key APIs |
| --- | --- |
| `fanout.rs` | `detect_bga_arrays` (`>= 4x4`, fine-pitch `>= 36` pads / microvia planning), `diff_pair_partner_key`, `plan_board_fanout` (radial escape anchors + outer-anchor paired differential escape corridors). |
| `human_width.rs` | `ipc2152_width_mil` (external/internal IPC-2152 formula), `classify_net_width`, `grade_board_net_widths`, `apply_human_width` (ExactDRC per-net rollback), `relax_blocked_net_widths` (monotonic relaxation keeping unblocked power nets widened). |
| `human_bus_iron.rs` | Signature parallel bus ironing (`BusIronConfig::default().enabled == true`): `bus_key`, collinear jog collapse first, longest-segment grouping per net, centered equal-spacing lane shifts preserving exact pad anchors, strictly ExactDRC-gated. |
| `human_diffpair.rs` | `detect_diff_pairs`, `trombone_points`, `apply_diff_length_match`: searches teeth `1..=8`, both sides, swings up to `42 mil`, bounded by `120 mil` total add, strictly ExactDRC-gated. |
| `human_order.rs` | `plan_routing_order` / `apply_routing_order`: prioritizes decoupling loops (`C*` + `U*`/`Q*`, priority `100`, `via_cost_mult = 0.35`), diff pairs (`90`), power rails (`80`), and preferred layer bias. |
| `manual_lock.rs` | `analyze_manual_locks` (extracts locked tracks/vias + Union-Find already-connected pad pairs), `verify_manual_preservation` (byte-for-geometry canonical signature check). |
| `micro_stair.rs` | `collapse_micro_stairs`: detects dense alternating micro-stair runs (`<= 2.5 mil`), protects same-net junctions, enforces non-increasing acute corner count, strictly ExactDRC-gated. |
| `pipeline.rs` | `run_pipeline` supporting all 4 sidebar preset modes (`QuickProbe`, `FullHumanlike`, `LocalFillLocked`, `FastDraft`), `RouteObserver` trait (`NoopObserver`, `VecObserver`) emitting `RouteProgressEvent` (`stage`, `iteration`, `max_iterations`, `conflicts`, `completion_pct`, `elapsed_ms`, `message`), enforcing `vram_limit_gb` clamped `1..=124` (default `6`). |

Also extended `pathfinder.rs` with `route_board_with_skip` so `LocalFillLocked` skips already-connected manual pad pairs while keeping locked copper as hard clearance obstacles.

## 3. Real RTX 3070 Test Metrics

### Wave 2A-2 Suite (`cargo test --release -p gpurouter-engine --test wave2a2_pipeline_tests -- --test-threads=1 --nocapture`)

| Test | Key Metrics | ExactDRC (clr/edge/dang/unconn) |
| --- | --- | :---: |
| `test_bus_iron_improves_spacing_and_exact_drc_clean` | `groups=1`, `shifted=4`, `jogs=8`, `stddev=7.717 -> 0.000`, `reverted=false` | `0 / 0 / 0 / 0` |
| `test_diff_pair_length_matching_reduces_skew_and_drc_clean` | `pairs=1`, `tuned=1`, `meanders=1`, `added=35.11 mil`, `skew=40.00 -> 4.89 mil`, `reverted=false` | `0 / 0 / 0 / 0` |
| `test_ipc2152_width_grading_and_adaptive_relax` | `1A ext=11.83 mil / int=30.76 mil`, `3A ext=53.82 mil`; `order=["VCC_3V3","SIG_X"]`; `relaxed_sig=8.00 mil`, `unblocked_pwr=16.00 mil`, `segs_changed=2` | `0 / 0 / 0 / 0` |
| `test_micro_stair_collapse_reduces_vertices_and_drc_clean` | `runs=1/1`, `vertices=9 -> 4` | `0 / 0 / 0 / 0` |
| `test_fanout_bga_and_diff_corridor` | `bga=1 (fine=true, microvias=36)`, `diff_corridors=1` | N/A (plan) |
| `QuickProbe` | `nets=5/5`, `events=7`, `manual_ok=true`, `bus_groups=0`, `138.7 ms`, `vram_delta=0.00 MiB`, `sha=5d5f14c67ed0bb57` | `0 / 0 / 0 / 0` |
| `FastDraft` | `nets=5/5`, `events=7`, `manual_ok=true`, `bus_groups=0`, `99.9 ms`, `vram_delta=0.00 MiB`, `sha=5d5f14c67ed0bb57` | `0 / 0 / 0 / 0` |
| `LocalFillLocked` | `nets=5/5`, `events=8`, `manual_ok=true`, `bus_groups=1`, `92.0 ms`, `vram_delta=0.00 MiB`, `sha=f42133c5e6f99732` | `0 / 0 / 0 / 0` |
| `FullHumanlike` | `nets=5/5`, `events=8`, `manual_ok=true`, `bus_groups=1`, `100.3 ms`, `vram_delta=0.00 MiB`, `sha=77840d55d5f7db0c` | `0 / 0 / 0 / 0` |

- **FullHumanlike Dual-Run Determinism SHA-256**: `77840d55d5f7db0c7eb8c6a92a5079c2b927e0765897f039890e4c6422161e42` (identical across two independent GPU runs).
- **Observer sequence verified**: starts at `stage="init"` (`0%`) and ends at `stage="done"` (`100%`).

### Full Workspace Verification (`cargo test --release --workspace -- --test-threads=1`)

- `gpurouter-cuda` (`rtx3070_integration`): **7 passed, 0 failed** (0.50 s)
- `gpurouter-drc` (unit tests): **5 passed, 0 failed** (0.00 s)
- `gpurouter-engine` (`rtx3070_engine_tests`): **5 passed, 0 failed** (0.56 s)
- `gpurouter-engine` (`wave2a2_pipeline_tests`): **6 passed, 0 failed** (0.64 s)
- Total: **23/23 passed, 0 compiler warnings**.

## 4. Compliance & Isolation Check

- Zero touch on `gpurouter_rs_v3_core\`, `gpurouter_rs_v3_webview\`, `gpurouter_rs_v3_app\`, main repo, archived `dist\`, `C:\GPURouter`, read-only reference trees, and the Three Locks.
- MITNC-1.0 & company-name scan across all authored files (excluding `target/` and pre-existing `ARCHITECTURE_ROUTE_B_V3.md`): **0 hits**.
- GPU VRAM released cleanly on teardown (`vram_delta = 0.00 MiB` on all pipeline modes).
