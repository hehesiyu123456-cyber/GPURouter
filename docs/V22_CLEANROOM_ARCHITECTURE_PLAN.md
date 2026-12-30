# GPURouter v2.2 Clean-Room Architecture & Engineering Plan

> **Document Status**: Design Baseline (read-only analysis pass; zero production code modified)  
> **Target Platform**: Windows 10/11 · NVIDIA GPU (GTX/RTX, CUDA/CuPy) · EasyEDA Pro (`.eext` native bridge)  
> **License**: `MITNC-1.0` (`LicenseRef-MITNC-1.0`) · LOGO-only / `GPURouter` branding  
> **Methodology**: 100% clean-room design derived solely from first-principles EDA algorithms, our own v2.1 repository source code, and our own RTX 3070 (8 GB) profiling data.

---

## Section 1: Measured v2.1 Baseline & Exact Root-Cause Diagnosis

### 1.1 Source Evidence & Three-Locks Baseline

All measurements below come strictly from:
1. Clean-room RTX 3070 (8 GB) profiler run (`task-43.log`, CuPy resident run, final free VRAM `7112.0 / 8191.5 MiB`).
2. v2.1 RTX 3070 end-to-end benchmark (`scratch/v21_home_gpu_run/home_rtx3070_v21_results.json`, CuPy `14.2.0`).

| Locked File | SHA-256 | Status |
|---|---|---|
| `gpurouter/drc/exact_drc.py` | `133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16` | Verified intact |
| `tests/test_framework_c0.py` | `6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75` | Verified intact |
| `gpurouter/core/license_guard.py` | `c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16` | Verified intact |

### 1.2 End-to-End v2.1 Baseline Summary (RTX 3070, 8 GB)

| Board | Layers / Nets / Pads | Unprofiled Wall (s) | Profiled Wall (s) | Completion | ExactDRC | SES Vias | SES 45°/90° | Wirelength (mil) | Bends |
|---|---|---|---|---|---|---|---|---|---|
| `M2_2L_NATIVE` (`m2_cyberduck_board`) | 2L / 25 / 141 | 7.06 | 8.846 | **100.0%** (56/56) | `0/0/0` (41 pour pending) | 63 (profiled: 65) | 77.85% (post-smooth: 73.58%) | 38,738.66 | 397 |
| `T6_SAC1_6L_30net_baseline` (`PCB5`) | 6L / 29 / 232 | 30.48 | 43.641 | **100.0%** (132/132) | `0/0/0` | 189 (profiled: 205) | 78.93% (post-smooth: 95.09% internal) | 84,369.72 | 899 |
| `T6_SAC1_6L_30net_adaptive` (`PCB5`) | 6L / 29 / 232 | 36.17 | — | 96.97% (128/132) | `0/0/0` (5 unconn.) | 182 | 78.20% | 83,139.16 | 987 |
| `M10_AMP_4L_106net` (`PCB1`) | 4L / 106 / 722 | 102.62 | — | **100.0%** (551/551) | `0/0/0` | 589 | 75.68% | 233,056.49 | 4,190 |

> **Adaptive-width note on T6**: With `adaptive_width=True` (`home_rtx3070_v21_results.json`), 8 widened power rails (`12–34 mil`) consumed escape channels and caused 4 unrouted tasks (`96.97%`, `neckdown_count=167`), while tuning `RECT_21` skew from `34.71 -> 4.05 mil`. With `adaptive_width=False` (default `humanlike`), T6 hits `100.0%` (`132/132`) with ExactDRC `0/0/0`. This directly motivates split Power vs Signal auto-widening controls in Wave 3.

### 1.3 Phase-by-Phase Wall-Clock Breakdown (`task-43.log`)

| Phase / Timer Key | `M2_2L_NATIVE` (s) | % of Wall | `T6_SAC1_6L` (s) | % of Wall | Notes |
|---|---|---|---|---|---|
| `3_pathfinder_total` | **6.863** | **77.6%** | **28.188** | **64.6%** | Dominant phase on both boards |
| — `wf_stats.total_sec` (GPU kernel + sync) | 2.147 (105 calls, 20.45 ms avg) | 24.3% | 14.437 (274 calls, 52.69 ms avg) | 33.1% | `avg_roi_cells`: **713k** (M2) / **2.02M** (T6) |
| — `pf_c3_multi_width` | 0.091 | 1.0% | 1.506 | 3.5% | Post-negotiation widening |
| — `pf_detect_conflicts` | 0.148 (5 calls) | 1.7% | 1.215 (9 calls) | 2.8% | Conflict scan per iter |
| — `pf_detect_exact_drc` | 0.073 (1 call) | 0.8% | 0.545 (2 calls) | 1.2% | DRC inside conflict check |
| — `pf_static_field_build` | 0.227 | 2.6% | 0.480 | 1.1% | One-time rasterization |
| — `pf_lattice_to_prim` | 0.022 (104 calls) | 0.2% | 0.052 (267 calls) | 0.1% | Negligible |
| — **Unaccounted Pathfinder host overhead** | **~4.15** | **46.9%** | **~9.95** | **22.8%** | `_switch_open_net`, halos, overlay, `free_all_blocks()` |
| `7_human_diff` | 0.154 (`0` tuned) | 1.7% | **4.824** (`1` tuned) | **11.1%** | Calls `judge_board` ×2 + per-net `judge_net` |
| `8_bus_iron` | **0.690** (`4` DRC calls) | **7.8%** | **4.810** (`4` DRC calls) | **11.0%** | `clusters_found=0` on both boards! |
| `5_pipeline_exact_drc` | 0.307 (2 calls) | 3.5% | **1.988** (2 calls) | **4.6%** | Re-judged because `human_bus_iron` discards report |
| `6_post_smooth` | 0.356 | 4.0% | 1.634 | 3.7% | Actual `_smooth_one_track` is only 0.041s / 0.008s! |
| — `ps_exact_drc` | 0.331 (2 calls) | 3.7% | **1.895** (2 calls) | **4.3%** | Dominates smoothing time (cumulative) |
| — `ps_elim_vias` | 0.126 | 1.4% | 0.447 | 1.0% | Removed only 8 (M2) / 7 (T6) vias |
| `9_final_legalize` | 0.203 | 2.3% | 1.060 | 2.4% | Monotone removal guard |
| `4_stitch_terminals` | 0.205 | 2.3% | 0.990 | 2.3% | Sub-mil endpoint stitch |
| `1_fanout` + `2_plane_access` | 0.011 | 0.1% | 0.080 | 0.2% | Negligible |
| **Total Wall (profiled)** | **8.846** | **100%** | **43.641** | **100%** | `batch_stats.enabled=false` on both |

> **Redundant ExactDRC Tax**: On T6, `5_pipeline_exact_drc` (`1.988s`, 2 calls) + `ps_exact_drc` (`1.895s`, 2 calls) + `pf_detect_exact_drc` (`0.545s`, 2 calls) = **`4.428s`** of standalone ExactDRC *before* counting the `4` internal calls inside `8_bus_iron` and `judge_board` ×2 + per-net `judge_net` calls inside `7_human_diff`.

### 1.4 Via Source Breakdown (`task-43.log`)

| Board | Total Vias | `routed` | `plane_via` | `fanout` (via-in-pad) | `borrowed_via_repair` | Removed by `post_smooth` |
|---|---|---|---|---|---|---|
| `M2_2L_NATIVE` | 65 | **38 (58.5%)** | **27 (41.5%)** | 0 | 0 | 8 (`73 -> 65`, 11.0%) |
| `T6_SAC1_6L` | 205 | **197 (96.1%)** | 0 | 7 (3.4%) | 1 (0.5%) | 7 (`212 -> 205`, 3.3%) |

**Key takeaway**: On multilayer signal boards (`T6`, 6L), **96.1%** of all vias are created directly by the Pathfinder wavefront itself (`routed`), and post-route `eliminate_redundant_vias` only eliminates **3.3%**. Reducing vias meaningfully requires **source-level changes** inside Pathfinder and the wavefront cost model (layer assignment prior, isotropic vs direction-aware bend/via costing, span-aware via pricing, multi-source subtree expansion), not just post-route cleanup.

### 1.5 Verified Root Causes (Exact File Paths & Line Numbers)

#### Root Cause 1 — `post_smooth.py` Angle-Compliance Regression (`M2: 90.91% -> 73.58%`)
- **Files/lines**:
  - `gpurouter/engine/post_smooth.py:55` — `SmoothConfig.angle_tol_mil: float = 2.0`
  - `gpurouter/engine/post_smooth.py:186-192` — `_is_axis_aligned` and `_is_45_deg`:
    ```python
    def _is_axis_aligned(a: XY, b: XY, tol: float = 2.0) -> bool:
        return abs(a[0] - b[0]) <= tol or abs(a[1] - b[1]) <= tol

    def _is_45_deg(a: XY, b: XY, tol: float = 2.0) -> bool:
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return dx <= tol or dy <= tol or abs(dx - dy) <= tol
    ```
  - `gpurouter/engine/post_smooth.py:844-856` — `_smooth_one_track` shortcut branch checks `_is_45_deg(p0, p2, cfg.angle_tol_mil)` and replaces `(p0, p1, p2)` with chord `[p0, p2]`, then re-examines from `i = max(1, i - 1)` across `max_passes = 3`.
- **Why it breaks**: Using a **linear distance tolerance (`2.0 mil`)** instead of an **angular tolerance (degrees)** breaks completely on short 2-mil grid staircases:
  - A knight's move `(dx=4, dy=2)` or `(dx=2, dy=4)` has `abs(dx - dy) = 2.0 <= 2.0` → accepted as "45°" even though its true angle is **26.57° / 63.43°** (**18.4° off!**).
  - `(dx=6, dy=2)` has `dx=6, dy=2` → **18.43° / 71.57°**!
  - Multi-pass re-examination (`i = max(1, i - 1)`) chains shortcuts and compounds drift.
- **Measured damage (`task-43.log`)**:
  - `M2`: `pre_smooth_45_90 = 90.91%` (`836` segs → ~`76` non-45/90) → `shortcuts = 166`, `miters = 1` → `post_smooth_45_90 = 73.58%` (`670` segs → ~`177` non-45/90). **`836 - 166 = 670`**, proving those 166 shortcuts introduced **~101 brand-new illegal-angle segments** (**-17.33 pp**)!
  - `T6`: `pre_smooth_45_90 = 95.92%` (`2182` segs → ~`89` non-45/90) → `shortcuts = 25`, `miters = 0` → `post_smooth_45_90 = 95.09%` (`2157` segs → ~`106` non-45/90). **+17 illegal-angle segments** (**-0.83 pp**)!
- **Compounding factor**: `post_smooth.py:2409` intentionally disabled `_merge_chains` before smoothing because permissive joins created non-45 pad-exit tails, leaving no strict collinear vertex merge pass after smoothing.

#### Root Cause 2 — `kernels.py` Isotropic Wavefront & Device Syncs in `set_layer_penalties`
- **Isotropic state / zero bend cost**:
  - `gpurouter/gpu/kernels.py:173-318` (`wavefront_relax_resident`) and `kernels.py:1805-1907` (`_route_resident_cpu`) store a single scalar distance `dist[l, gy, gx]` per cell with no heading/direction dimension. All 8 transitions from any predecessor are priced identically regardless of turn angle (`0°` straight vs `45°` vs `90°` vs `135°` vs `180°`). This causes staircase zig-zags and opportunistic mid-run turns.
- **Flat layer-change cost (blind to layer span & via crowding)**:
  - `gpurouter/gpu/kernels.py:303-315`: Every layer transition `l2 != l` pays the exact same flat `via_cost + v_cong`, ignoring physical layer span `|l2 - l|` (for future blind/buried vs through-via pricing) and preferring random layer hops when congestion nudges cost slightly.
- **Per-task CUDA memory pool flush (`free_all_blocks()`)**:
  - `gpurouter/gpu/kernels.py:953-959`:
    ```python
    def set_layer_penalties(self, h_multipliers, v_multipliers):
        ...
        if self.ctx.use_gpu:
            self._h_pen_dev = cp.asarray(self.h_pen)
            self._v_pen_dev = cp.asarray(self.v_pen)
            cp.get_default_memory_pool().free_all_blocks()
    ```
  - `gpurouter/engine/pathfinder.py:2495-2523` & `2645-2650`: Every `si_tier == 1` task and every `_pb_pref_layer` bus task calls `solver.set_layer_penalties(...)` **twice** per solve (set + `finally` restore). Calling `free_all_blocks()` on every task forces a **full CUDA device synchronization and allocator pool flush** inside the inner routing loop!
- **Per-step compaction sync (currently off)**: `kernels.py:1132-1166` correctly leaves `GPUROUTER_COMPACT_FRONTIER=0` because `int(self._blk_count[0])` syncs every step; however, `batch_convergence_reduce` (`kernels.py:865-918`) is only wired inside `route_disjoint_batch_gpu` (`kernels.py:1572-1609`), NOT the single-task serial path (`kernels.py:1168-1178`), which still runs `src_buf.ravel()[tgt_flat].min()` D→H sync every `check_every=16` iterations.

#### Root Cause 3 — `pathfinder.py` Host Overhead, `BATCH_ROUTE=0`, ROI Bloat & Pair-by-Pair Decomposition
- **Batch routing disabled**: `gpurouter/engine/pathfinder.py:2672` (`GPUROUTER_BATCH_ROUTE=0`). Even when enabled, `humanlike.env` pre-stages/overrides tasks via `pkgB`, and `_batch_eligible` (`pathfinder.py:2745-2777`) disqualifies any task with `si_tier == 1`, `extra_clearance_mil > 0`, `repel_by_net`, `_pb_exclude`, or `_hr_tiers.k_of(task) > 0` unless `GPUROUTER_P3D_OVERLAY=1`.
- **ROI sizing bloat**: `gpurouter/engine/pipeline.py:61` defaults `roi_margin_mil: float = 400.0` (used at `pathfinder.py:2484`). On a 2-mil pitch grid, a *single short pin-to-pin task* gets at least an `800×800` cell window (`× nl` = **3.84M cells on 6L**!). Measured averages in `task-43.log`: **`713,217` cells/call on M2** and **`2,018,609` cells/call on T6** — roughly **5–10× larger** than necessary for typical local nets.
- **Pair-by-pair MST decomposition instead of multi-source subtree wavefront**:
  - `gpurouter/engine/pathfinder.py:1130-1153` (`_mst_edges_for_anchors`) decomposes an $N$-pin net into $N-1$ independent 2-pin `ConnTask` pairs. Each pair routes strictly between two anchor cells (unless `strict_p2p=False`, where sibling copper is zero-cost? Wait: `_switch_open_net` opens the whole net, clearing sibling *track* demand, yet the wavefront only seeds `sources = [aa]` and `targets = [ab]`, NOT the already-routed subtree nodes!). Result: redundant parallel runs, extra T-junction vias, and wasted wavefront solves.
- **Heavy Python host-side context switching & overlay churn**:
  - `gpurouter/engine/pathfinder.py:2258-2312` (`_switch_open_net`): Every task switch runs Python loops over `net_neck_stamps_dev`, `net_via_stamps_dev`, `net_extra_*` (including lazy CPU→GPU upload + release via `ensure_extra_stamps_dev` / `release_extra_stamps_dev`!), and `_apply_task_copper_demand` across all sibling tasks and tier grids.
  - `gpurouter/engine/human_overlay.py:252-290`: On T6, `_CostOverlay` allocates `scratch_bytes=93,141,600` (88.8 MiB) + `count_bytes=46,570,800` (44.4 MiB) = **133.2 MiB**, cloning full-board `history_dev` ROI blocks on overlaid calls.
- **Non-uniform via cost discipline**: `pathfinder.py:2347-2363` applies `SIGNAL_VIA_COST_FACTOR` only to ordinary digital signals (and multiplies decap tasks by `0.35`), with no per-net via budget or global layer-assignment preference prior for non-bus signals.

#### Root Cause 4 — Post-Route DRC Duplication & Incompatible Referee Basis
- `gpurouter/engine/human_common.py:134-142` (`judge_board` / `judge_net`) calls `check_board_drc(..., include_fixed=False)`.
- `gpurouter/engine/pipeline.py:331` and `gpurouter/engine/_drc_reuse.py:36-41` use `DEFAULT_JUDGE_PARAMS` with `include_fixed=True`.
- Because the two bases differ (`include_fixed=False` vs `True`), `human_diff` (`4.824s` on T6) and `human_bus_iron` (`4.810s` on T6, `drc_calls=4`) **cannot reuse** `result.drc_report`, and neither attaches a `mark_reusable(...)` report on exit. Consequently, `pipeline.py:371-372` sets `drc_current = False` after `human_bus_iron`, forcing a **redundant full-board ExactDRC** at the end of `route_board`.
- Worse, in `human_bus_iron.py:729-785`, `Stage 0` (`dedup_tracks`), `Stage 1` (`straight_edits`), and `Stage 2` (`_cluster_segments` — which found `clusters_found=0` on both M2 and T6!) execute full-board DRC + repeated `_LocalJudge` rebuilds (`human_bus_iron.py:855`).
- In `human_diff.py:1005-1035`, `judge_net` runs inside the inner meander candidate loop for up to 20 rounds × every candidate straight, creating 4.8s wall time even when only `1` pair is tuned on T6.

#### Root Cause 5 — Minor v2.1 Correctness Findings (Track in Hygiene Backlog)
- `gpurouter/report_export.py:155` casts `board_meta.get('layers')` directly to `int()`, crashing if `BoardIR.summary_dict()['layers']` is a list (fix: `len(layers) if isinstance(layers, list) else int(layers)`).
- `verify_manual_preserved` (`home_rtx3070_v21_results.json` `lock_verify.M2_2L_NATIVE`) reads only `RouteResult.tracks` without merging `board.fixed_tracks`, causing a false `0/1` warning even though PathFinder skipped `$1N280` cleanly (`rerouted=51 vs 52`, ExactDRC `0/0/0`).
- `M4_RK3566_8L_BGA` 10s probe spent `17.54s` inside `pkgB_prestage` before checking `time_budget_s` (`27.98s` total).

---

## Section 2: GPURouter v2.2 Clean-Room Architecture & Three-Wave Roadmap

All optimizations are strictly clean-room, grounded in standard textbook EDA algorithms (Lee/Moore/Hadlock wavefront, PathFinder negotiated congestion, Prim/Steiner multi-source trees, greedy layer assignment, 8-heading shortest-path graphs, mitered octilinear geometry), and gated behind explicit default-OFF env flags (literal `== "1"`).

### Wave 1 — Quality & Source-Level Via / Bend Reduction (Highest ROI)

#### 1A. Fix `post_smooth` Angle-Compliance Regression & Safe Collinear Merge
- **Goal**: Turn `post_smooth` from a net *destroyer* of 45°/90° compliance (`M2: 90.91% -> 73.58%`) into a strict *monotone improver* (`>= 96%` on routed segments, zero newly introduced non-octilinear chords).
- **Design**:
  1. Replace linear distance test in `_is_axis_aligned` / `_is_45_deg` (`post_smooth.py:186-192`) with a **true angular check**:
     ```python
     def _is_octilinear_angle(a: XY, b: XY, angle_tol_deg: float = 1.5) -> bool:
         dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
         if dx <= 1e-6 and dy <= 1e-6:
             return True
         ang = math.degrees(math.atan2(dy, dx))  # [0, 90]
         return min(abs(ang - 0.0), abs(ang - 45.0), abs(ang - 90.0)) <= angle_tol_deg
     ```
     (Similarly, `_is_axis_aligned_deg(a, b, tol_deg=1.5)` for miter corner eligibility.)
  2. Guard `_smooth_one_track` shortcut acceptance: a chord `[p0, p2]` is legal **only if** `_is_octilinear_angle(p0, p2, cfg.angle_tol_deg)` holds AND it does not introduce an acute turn (`< 90°`) with neighboring segments `(p_prev, p0)` or `(p2, p_next)`.
  3. Add a **post-shortcut collinear merge pass** (`_collapse_collinear_pts`, tolerance `0.5°` / `0.05 mil` perpendicular distance) that collapses redundant midpoints on straight H/V/45° runs *without* touching junctions, pads, or vias — avoiding the old `_merge_chains` pad-exit bug.
  4. Support clean **exact 45° bevel/miter snap** when a short diagonal chord is slightly off-angle (`1.5° < err <= 10°`): split into one exact `0°/90°` leg + one exact `45°` leg only if legal under `_LocalJudge`.
  5. Gating flag: `GPUROUTER_V22_OCTILINEAR_SMOOTH=1` (default `"0"`). When `"0"`, `_smooth_one_track` keeps exact v2.1 behavior.

#### 1B. Source-Level Via Minimization
Target the **96.1%** (`197/205` on T6) `routed` via share with four orthogonal clean-room mechanisms:
1. **Global Layer-Assignment Prior** (`engine/layer_assign.py`, new pure-Python module):
   - Before PathFinder round 1, run a fast greedy edge-conflict graph coloring / track-demand balance over 2-pin task bboxes on preferred H/V layers.
   - Assign each non-tier-1 task a soft `preferred_layer` (`1.0×` cost vs `1.18–1.35×` off-layer multiplier) so co-planar nets stay on their assigned layer from the start instead of hopping vias blindly.
   - Flag: `GPUROUTER_V22_LAYER_ASSIGN=1`.
2. **Span-Aware Via Pricing** (`gpu/kernels.py` + `engine/pathfinder.py`):
   - Keep through-hole pricing monotonic with layer change cost plus a small non-zero floor per layer transition and optional user preset factor (`via_cost_mult`).
   - Add an explicit **per-net via budget soft penalty**: when a net exceeds its estimated minimum via count (e.g., `2` for 2-pin, `2 + (n_pins - 2)` for multi-pin), multiply subsequent `via_cost` by `1.45×` (capped before `1e6` forbid sentinel) on later negotiation rounds.
   - Flag: `GPUROUTER_V22_SPAN_VIA_COST=1`.
3. **Power/Ground Via Discipline**:
   - In `pathfinder.py:2348-2363`, keep `decap` short-drop discounts (`0.35×`) *strictly within* `decap_max_radius_mil` of the IC/cap pad; outside that radius, power/ground nets pay full `via_cost` so they don't stitch random islands with excess vias.
   - Deduplicate adjacent `plane_via` candidates in `plane_aware.py` within `1.5 × via_diameter` when a shared ground/power neck reaches the same pour island legally.
   - Flag: `GPUROUTER_V22_PWR_VIA_DISCIPLINE=1`.
4. **Post-Route Staircase / Redundant Via-Pair Collapsing** (`engine/post_smooth.py`):
   - Extend `eliminate_redundant_vias` (`post_smooth.py:1436`) to recognize **2-via and 3-via staircase hops** (e.g. `L0 -> L1 -> L0` or `L0 -> L1 -> L2` where an intermediate single-segment hop `< 250 mil` has clear space on `L0` or `L2`) and reroute the short bridge on the same layer via `_LocalJudge` + local clearance check.
   - Flag: `GPUROUTER_V22_VIA_COLLAPSE=1`.

#### 1C. Direction-Aware 8-Heading GPU Wavefront & Multi-Source Subtree Wavefront
1. **Clean-Room 8-Heading State Wavefront (`kernels.py` + CPU twin)**:
   - Store distance state with directional awareness using a compact **8-heading (or 4-axis-pair) state** `dist[nl, 8, ny, nx]` *only* inside the task ROI (NOT full-board global allocation!) so VRAM stays bounded even on 8L BGA boards (see §3.2 VRAM budget).
   - Transition cost between incoming heading `h_in` and outgoing heading `h_out`:
     - `0°` (straight): `0.0`
     - `45°` (octilinear turn): `pitch * k45` (clean-room default `k45 = 0.25`)
     - `90°` (right angle): `pitch * k90` (default `k90 = 1.60`)
     - `135°` (acute): `pitch * k135` (default `k135 = 6.0` — strong discouragement!)
     - `180°` (reversal): blocked / `INF`
     - Layer transition resets heading to `ANY` (`h=8` or free exit on new layer) while paying `via_cost`.
   - Include a mathematically matching NumPy CPU twin (`_route_resident_cpu_dir`) for CI parity tests.
   - Flag: `GPUROUTER_V22_DIR_WAVEFRONT=1`.
2. **Multi-Source Subtree Wavefront for Multi-Pin Nets**:
   - For non-Tier-1 nets with `>= 3` pins (when `strict_p2p=False`), instead of restricting `sources` strictly to the single pad `aa` in `_mst_edges_for_anchors` order, seed `sources` with **all grid cells of the already-routed subtree** (tracks + vias) of the same net inside the expanded ROI (capped/downsampled to e.g. 256 representative spine cells + all vias/pads).
   - Result: true Steiner-like branching directly at the nearest legal trunk point or existing via, eliminating redundant parallel runs and extra vias without a separate Steiner solver pass.
   - Respect `strict_p2p=True` (`si_tier == 1` fly-by/diff-pair nets remain strictly point-to-point, zero T-stubs).
   - Flag: `GPUROUTER_V22_MULTISOURCE_NET=1`.

---

### Wave 2 — End-to-End GPU Acceleration (Target: 3–5× Speedup on T6 & M10)

#### 2A. Eliminate Host-Side Python Pathfinder Bottleneck (`~9.95s` on T6, `~4.15s` on M2)
1. **Kill `free_all_blocks()` in `set_layer_penalties()`** (immediate zero-risk win!):
   - `gpu/kernels.py:953-959`: Remove `cp.get_default_memory_pool().free_all_blocks()` from the hot per-task setter; update pre-allocated `_h_pen_dev` / `_v_pen_dev` **in-place** via `.set(self.h_pen)` (or pass a tiny per-task layer-penalty index into the kernel!). Leave pool trimming strictly at iteration boundaries under `GPUROUTER_VRAM_TRIM=1`.
   - Flag: `GPUROUTER_V22_FAST_LAYER_PEN=1`.
2. **Device-Side Net Context Switch & Halo Rasterization**:
   - Eliminate repeated lazy host→device uploads (`ensure_extra_stamps_dev` / `release_extra_stamps_dev` churn in `_switch_open_net`, `pathfinder.py:2266-2295`) when free VRAM exceeds `2×` extra-stamp footprint (keep resident on GPU on 8 GB+ cards for M2/T6/M10).
   - Replace per-task Python loops over sibling halos with a single batched CUDA scatter kernel (`scatter_multi_i16_roi`) or C-extension helper (`native/fast_stamps.c`).
   - Flag: `GPUROUTER_V22_RESIDENT_STAMPS=1`.
3. **Adaptive Tight ROI Margins + Batched Disjoint-ROI Execution**:
   - Replace fixed `roi_margin_mil=400.0` with **span-adaptive ROI margin**: `clip(0.35 * span_mil + 40.0, 60.0, 400.0)` on round 1 (expanding to `400.0` or full board only on fallback/conflict!). Cuts typical `avg_roi_cells` on T6 from **2.02M → ~0.25–0.45M cells** (4–8× fewer cells scanned per wavefront call!).
   - Enable `GPUROUTER_BATCH_ROUTE=1` + `GPUROUTER_BATCH_ALL_ITERS=1` + `GPUROUTER_BATCH_TIGHT_ROI=1` (via a unified opt-in preset flag `GPUROUTER_V22_FAST_BATCH=1`) together with **grouped layer-penalty profiles** and single-scalar device-side convergence (`batch_convergence_reduce`, extended to single-task serial path as well so `check_every` syncs drop 4×).
   - Use **sparse ROI overlay** in `human_overlay.py` so small tasks do not touch the 93 MiB full-board `scratch` buffer.

#### 2B. Accelerate Post-Routing Passes & Unify ExactDRC Reuse
1. **Unify Referee Basis (`include_fixed=True` everywhere when manual copper is locked)** (`engine/human_common.py`):
   - Pass `include_fixed=True` (matching `DEFAULT_JUDGE_PARAMS` in `_drc_reuse.py:36-41`) and accept an optional `baseline_drc` report into `apply_human_diff` and `apply_human_bus_iron`.
   - Call `mark_reusable(after_report, board, out)` on exit so `pipeline.py` skips the redundant final `check_board_drc` when no copper changed after the last check.
   - **Immediate savings on T6**: eliminates **2–4 full-board ExactDRC calls (~2–4s saved)**.
2. **ROI-Scoped Screening in `human_diff` & `human_bus_iron`**:
   - In `human_diff.py:1005-1035`: Gate candidate meanders with `judge_clearance_roi` (STRtree local query, ~1 ms) first; only run `judge_net` on the accepted winner and skip the trailing full-board `judge_board` if `tuned == 0` (already handled) or reuse the cached DRC when rolling back.
   - In `human_bus_iron.py:729-865`: Build `_LocalJudge` **once** per batch (incremental update on accepted shifts instead of rebuilding inside the cluster loop at line 855), skip Stage 2 DRC loop when `clusters_found == 0`, and share Stage 0 + Stage 1 into a single ExactDRC adjudication pass.
   - **Expected savings on T6**: `7_human_diff` `4.82s -> ~0.8s`; `8_bus_iron` `4.81s -> ~0.6s`; `5_pipeline_exact_drc` + `ps_exact_drc` `3.88s -> ~1.5s`.
   - Flag: `GPUROUTER_V22_FAST_POSTROUTE=1`.

---

### Wave 3 — High-Speed Copilot UX & Rule Controls (EasyEDA Pro + Windows Focus)

All UI work preserves **LOGO-only / `GPURouter` branding**, **`MITNC-1.0` compliance**, and **live CPU/RAM/GPU system resource telemetry** (`sidebar.html:653-656`, `GAUGE_DEFS`). Zero multi-EDA format bloat.

| Feature | Engine / Server Hook | `.eext` Bridge Hook (`extension/lceda-plugin/src/index.ts`) | Sidebar UI (`gpurouter/web/sidebar.html`) |
|---|---|---|---|
| **Clear Traces Keep Vias (`keep_vias`)** | `POST /api/lceda/ripup` (`ui_server.py:2903`) accepts `{project, keep_locked, keep_vias}`; save pre-clear snapshot (`snapshots.py`) before deleting lines | In `ripupNative()` (`index.ts:448`): when `keep_vias=true`, delete via `pcb_PrimitiveLine.delete(...)` instead of `clearRouting('all')` (feature-detected fallback warning if API absent) | Split ripup button or dropdown: `清线` / `清线保留过孔` next to `#ripupBtn` (`sidebar.html:547`) |
| **Ignore Pour Connectivity Toggle** | `EngineConfig.ignore_pour_connectivity: bool = False` (default False = v2.1 behavior); when True, `pipeline.py` skips `plan_plane_access` exemption & routes explicit copper traces for pour nets | Passes flag in `POST /api/route` body | Checkbox in `#advRules` (`sidebar.html:550`): `忽略铺铜连通性（强制走线连接电源/地）` |
| **Via-Cost Preset Selector** | Map preset to `via_cost_mult` on `EngineConfig` (`Low = 0.6`, `Balanced = 1.0`, `Minimal Vias = 2.2`) wired directly to `pathfinder.py` `via_cost` | Sent in `POST /api/route` payload | `<select id="viaPresetSel">` in `#advRules`: `低代价 / 均衡 / 最少过孔` |
| **Split Auto-Widening Controls** | `EngineConfig.auto_widen_power: bool` & `auto_widen_signal: bool` (both default follow `adaptive_width`); `constraints.py:553` (`apply_ipc_widths`) filters `net_rules` by `is_power_like(nc.role)` vs signal roles — directly fixes T6 adaptive-width escape-channel congestion! | Sent in `POST /api/route` payload | Replace single `#adaptiveWidthChk` (`sidebar.html:573`) with two explicit toggles: `电源网自动加粗 (IPC-2152)` + `信号网自动调宽 / 受控阻抗` |
| **Light/Dark Theme + ZH/EN i18n** | Persist `lang` in `localStorage` (alongside existing `gpurouter.theme`, `sidebar.html:465-479` & `#themeSel` at line 633) | Respect `lang` on toast/dialog labels if sent | Add compact `中 / EN` toggle pill in titlebar (beside `#collapseBtn`), lightweight dictionary `I18N = {zh: {...}, en: {...}}` covering all controls, tooltips, KPIs, and **telemetry gauge labels** (`CPU / RAM / GPU / VRAM`) without removing telemetry! |

Plus two small v2.1 hygiene fixes bundled in Wave 3:
- Fix `gpurouter/report_export.py:155` list-vs-int handling for `board_meta['layers']`.
- Fix `verify_manual_preserved` to merge `board.fixed_tracks` / `board.fixed_vias` when validating manual route retention.
- Enforce `time_budget_s` check inside `pkgB_prestage` so the 10s probe respects its budget on 8L BGA boards like M4.

---

## Section 3: Feature-Flag Registry, VRAM Budget & Acceptance Gates

### 3.1 Feature-Flag Registry (All Default `"0"`, Strict `== "1"` Parsing)

All new flags MUST be registered in `scripts/env_preflight.py` (`GUARD_ENV_KEYS`, lines 72–100) and parsed with strict literal `os.environ.get(KEY, "0") == "1"` (no truthy strings like `"true"`/`"yes"`).

| Env Variable | Wave | Default | Scope | Interaction / Safety Note |
|---|---|---|---|---|
| `GPUROUTER_V22_OCTILINEAR_SMOOTH` | 1A | `"0"` | `engine/post_smooth.py` | Angular `_is_octilinear_angle` guard + acute-turn veto + collinear merge |
| `GPUROUTER_V22_LAYER_ASSIGN` | 1B | `"0"` | `engine/layer_assign.py`, `pathfinder.py` | Pre-round soft layer preference; respects `si_tier==1` & customer layer locks |
| `GPUROUTER_V22_SPAN_VIA_COST` | 1B | `"0"` | `gpu/kernels.py`, `pathfinder.py` | Span-aware via pricing + per-net via-budget soft escalation |
| `GPUROUTER_V22_PWR_VIA_DISCIPLINE` | 1B | `"0"` | `pathfinder.py`, `plane_aware.py` | Radius-limited decap discount + deduplicated adjacent plane vias |
| `GPUROUTER_V22_VIA_COLLAPSE` | 1B | `"0"` | `engine/post_smooth.py` | Collapses short 2/3-via staircase hops; ExactDRC gated |
| `GPUROUTER_V22_DIR_WAVEFRONT` | 1C | `"0"` | `gpu/kernels.py` (+ CPU twin) | ROI-local 8-heading wavefront + piecewise bend cost; auto-falls back if VRAM low |
| `GPUROUTER_V22_MULTISOURCE_NET` | 1C | `"0"` | `pathfinder.py` | Multi-source subtree seeding for non-`strict_p2p` multi-pin nets |
| `GPUROUTER_V22_FAST_LAYER_PEN` | 2A | `"0"` | `gpu/kernels.py` | Removes `free_all_blocks()` from `set_layer_penalties()` |
| `GPUROUTER_V22_RESIDENT_STAMPS` | 2A | `"0"` | `pathfinder.py`, `gpu/grid_field.py` | Keeps extra stamps VRAM-resident when within budget |
| `GPUROUTER_V22_ADAPTIVE_ROI` | 2A | `"0"` | `pathfinder.py`, `batch_plan.py` | Span-adaptive ROI margin `clip(0.35*span+40, 60, 400)` with fallback |
| `GPUROUTER_V22_FAST_BATCH` | 2A | `"0"` | `pathfinder.py`, `gpu/kernels.py` | Unified opt-in enabling disjoint batch across all iters + `batch_convergence_reduce` |
| `GPUROUTER_V22_FAST_POSTROUTE` | 2B | `"0"` | `human_common.py`, `human_diff.py`, `human_bus_iron.py`, `pipeline.py` | Unified `include_fixed=True` DRC reuse + ROI pre-filter + single-build `_LocalJudge` |

### 3.2 VRAM Budget (8 GB RTX 3070 Minimum Target, 12 GB RTX 3060 Reference)

| Buffer / Feature | Formula | `M2` (2L) | `T6` (6L) | `M10` (4L) | `M4` (8L BGA) |
|---|---|---|---|---|---|
| v2.1 resident grids (`dist_a/b` fp32 + obstacles + demand + history) | `~44 B/cell` | ~40 MB | ~140 MB | ~180 MB | ~2.5 GB (with `AUTO_VRAM_GUARD`) |
| `human_overlay` scratch + count (`task-43.log`) | `6 B/cell` | ~5 MB | 133 MB | ~120 MB | ~350 MB |
| **Wave 1C 8-heading ROI buffer** (`dist_a/b` fp32, ROI-local!) | `2 × 8 × 4 B × (nl × roi_w × roi_h)` | ~45 MB (713k cells) | ~129 MB (2.0M) → **~26 MB** (400k adaptive ROI) | ~40 MB (adaptive ROI) | **Capped at 512 MB**; auto-fallback to isotropic when exceeded |
| **Wave 2A resident extra stamps** | `sparse 10 B/cell` | < 10 MB | < 30 MB | < 80 MB | Streamed (off via `AUTO_VRAM_GUARD`) |
| **Total Peak Target (8 GB RTX 3070)** | Safety ceiling: **≤ 6.0 GB** | **< 1.0 GB** | **< 1.2 GB** | **< 1.5 GB** | **≤ 6.0 GB** |

### 3.3 Quantified Acceptance Gates (v2.1 → v2.2 Targets)

**Hard Non-Regression Gates (MUST pass on every wave before promotion):**
- All three locked files SHA-256 unchanged (`exact_drc.py`, `test_framework_c0.py`, `license_guard.py`).
- All-flags-OFF (`--preset reference`) produces **bit-identical** outputs to v2.1.
- `ExactDRC = 0 / 0 / 0` (`Clearance = 0`, `Dangling = 0`, `Warnings = 0`) on `M2`, `T6`, `M10`.
- Completion rate `>= v2.1`: `M2 = 100%`, `T6 baseline = 100%`, `M10 = 100%`.
- `MITNC-1.0` compliance, zero forbidden client references, zero company name text, live CPU/RAM/GPU telemetry visible in sidebar.

**Quantified Improvement Targets:**

| Metric | Board | v2.1 Measured | Wave 1 Target | Wave 2 Target (Cumulative) |
|---|---|---|---|---|
| **Post-smooth 45°/90°** | `M2_2L` | 73.58% (pre: 90.91%) | **≥ 93.0%** (no regression vs pre-smooth!) | **≥ 96.0%** |
| **SES 45°/90°** | `M2 / T6 / M10` | 77.85% / 78.93% / 75.68% | **≥ 88% / ≥ 90% / ≥ 88%** | **≥ 92% / ≥ 93% / ≥ 91%** |
| **Routed Vias** | `T6_SAC1_6L` | 197 routed (205 total) | **≤ 140 routed (-29%)** | **≤ 120 routed (-39%)** |
| **Total Vias** | `M10_AMP_4L` | 589 | **≤ 440 (-25%)** | **≤ 390 (-34%)** |
| **Total Vias** | `M2_2L` | 63–65 (38 routed + 27 plane) | **≤ 52 (-17%)** | **≤ 48 (-24%)** |
| **Wall Time (RTX 3070)** | `T6_SAC1_6L` | 30.48s (profiled 43.64s) | ~26–30s (neutral) | **≤ 10.0s (≥ 3× faster!)** |
| **Wall Time (RTX 3070)** | `M10_AMP_4L` | 102.62s | ~90–105s (neutral) | **≤ 28.0s (≥ 3.5× faster!)** |
| **Wall Time (RTX 3070)** | `M2_2L` | 7.06s (profiled 8.85s) | ~6.5–7.5s | **≤ 2.8s (≥ 2.5× faster!)** |

---

## Section 4: Ready-to-Execute Wave 1A + 1B Coding Sprint Specification

> **Strict rule for implementing agent**: Keep all new behavior behind the Wave 1A/1B opt-in env flags (default `"0"`, strict `== "1"`). Do NOT touch the three locked files. Keep GPU idle during unit tests; run one consolidated RTX 3070 A/B benchmark only after all unit tests pass.

### 4.1 Files to Edit / Create
1. **Edit `gpurouter/engine/post_smooth.py`** (Wave 1A + 1B-4):
   - Add `SmoothConfig.angle_tol_deg: float = 1.5` and `octilinear_strict: bool = False`.
   - Add `_is_octilinear_angle(a, b, tol_deg)` and `_is_axis_aligned_deg(a, b, tol_deg)` + `_turn_angle_deg(p0, p1, p2)`.
   - Add `_collapse_collinear_pts(pts, tol_deg=0.5, perp_tol_mil=0.05)` protecting junctions/vias/pads.
   - Gate `_smooth_one_track` (lines 844–875) behind `GPUROUTER_V22_OCTILINEAR_SMOOTH == "1"` (or `cfg.octilinear_strict`): reject any shortcut chord failing `_is_octilinear_angle` or introducing an acute `< 90°` turn with adjacent legs; run `_collapse_collinear_pts` after the pass.
   - Extend `eliminate_redundant_vias` (line 1436+) with `_collapse_via_staircases(...)` gated behind `GPUROUTER_V22_VIA_COLLAPSE == "1"`: detect 2-via `L_a -> L_b -> L_a` bridges with intermediate length `<= 250 mil` and test same-layer replacement via `_LocalJudge.legal_polyline`.
2. **Create `gpurouter/engine/layer_assign.py`** (Wave 1B-1):
   - Pure-Python, zero-CuPy module `assign_preferred_layers(board, tasks, anchors, constraints) -> Dict[int, int]`.
   - Greedy bbox-overlap minimization balancing H/V preferred directions across signal layers; skips `si_tier == 1` nets (already handled by reference-plane preference) and nets with `forbid_via_layer_change`.
3. **Edit `gpurouter/engine/pathfinder.py`** (Wave 1B-1, 1B-2, 1B-3):
   - Read flags once at entry (`GPUROUTER_V22_LAYER_ASSIGN`, `GPUROUTER_V22_SPAN_VIA_COST`, `GPUROUTER_V22_PWR_VIA_DISCIPLINE`).
   - Apply soft off-layer multiplier (`1.22×`) from `layer_assign` using existing `h_mults`/`v_mults` (restored cleanly in `finally:`).
   - In `_route_single_task` (lines 2347–2363): under `GPUROUTER_V22_SPAN_VIA_COST=1`, escalate `task_via_cost` by `1.45×` when `it >= 2` and a net's current routed via count exceeds its soft budget `max(2, n_pins)`.
   - Under `GPUROUTER_V22_PWR_VIA_DISCIPLINE=1`, apply the `0.35×` decap via discount only when `task.span_mil <= 120.0`.
4. **Edit `gpurouter/engine/plane_aware.py`** (Wave 1B-3):
   - Under `GPUROUTER_V22_PWR_VIA_DISCIPLINE=1`, deduplicate candidate `plane_via` placements within `1.5 × diameter` for pads of the same net on the same pour region where a short legal surface neck connects them.
5. **Edit `scripts/env_preflight.py`** (Registry):
   - Append the 5 Wave 1A/1B keys to `GUARD_ENV_KEYS` (lines 72–100).

### 4.2 Unit Tests to Add
- `tests/test_v22_octilinear_smooth.py`:
  - Verify knight's move `(0,0) -> (2,0) -> (2,4)` is **rejected** by `_smooth_one_track` when `GPUROUTER_V22_OCTILINEAR_SMOOTH=1` (vs accepted when `"0"`).
  - Verify true 45° `(0,0) -> (2,0) -> (2,2)` IS accepted.
  - Verify acute turn veto prevents `< 90°` corners on chained shortcuts.
  - Verify `_collapse_collinear_pts` reduces redundant vertices on straight H/V/45° runs while preserving T-junction vertices.
  - Verify flag OFF preserves exact v2.1 output.
- `tests/test_v22_via_minimization.py`:
  - Verify `assign_preferred_layers` is deterministic, skips `si_tier == 1` & locked nets, and separates overlapping H/V bboxes across layers.
  - Verify `_collapse_via_staircases` collapses an unobstructed `L0 -> L1 -> L0` bridge into a single `L0` segment (removing 2 vias) and leaves an obstructed bridge untouched.
  - Verify `GPUROUTER_V22_PWR_VIA_DISCIPLINE=1` restricts decap via discount to `span_mil <= 120.0`.
  - Verify `test_env_preflight.py` passes with updated `GUARD_ENV_KEYS`.

### 4.3 Verification Commands (Run After Coding Sprint)
```powershell
# 1. Verify three-locks untouched
Get-FileHash -Algorithm SHA256 `
  gpurouter\drc\exact_drc.py, `
  tests\test_framework_c0.py, `
  gpurouter\core\license_guard.py

# 2. Run new unit tests + regression suite (CPU-only, fast)
pytest tests/test_v22_octilinear_smooth.py tests/test_v22_via_minimization.py `
       tests/test_post_smooth.py tests/test_env_preflight.py tests/test_framework_c0.py

# 3. Single consolidated RTX 3070 A/B check on M2 + T6 (OFF vs Wave 1A+1B ON)
#    Assert: ExactDRC 0/0/0, completion 100%, M2 post_smooth 45/90 >= 90.91%, T6 vias < 189
```

---

*End of Clean-Room Architecture Plan — GPURouter v2.2*
