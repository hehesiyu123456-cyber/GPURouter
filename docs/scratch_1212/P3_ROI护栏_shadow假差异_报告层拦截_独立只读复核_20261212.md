# P3 ROI 护栏 + shadow 假差异修复 + 报告层拦截 · 独立只读复核

日期：2026-12-12
任务 ID：task_aa8799af12ac / dispatch ctx_1431bd09e12a
复核范围：只读复核实施报告声称的 6 项验收点；未改任何项目文件、未 commit/PR、未跑全板/EDA。
主目录：`E:\AI\GPU启发式布线软件\01-核心引擎源码_gpurouter`（ASCII junction `E:\gpurouter` 同指）。

## 总评

**结论：6 项验收点均通过；有 3 项非阻塞残余风险（配置方式、ui_server 防御纵深的一个盲点、docstring/代码不一致）。**
- 三道裁判锁 SHA-256 与任务书一致，`exact_drc.py` 零改动，生产路由调用点未改，`GPUROUTER_BATCH_ROUTE` 默认 0。
- P3 最小 ROI 面积/覆盖闸门确实会把过小/覆盖不足的 ROI 回退为全板 P1，marker 写 `fallback_reason`/`fallback_to_full=True`，负向测试覆盖。
- shadow p3 回退分支确实跳过 ROI 过滤，metadata 写 `roi_fallback`/`roi_filtered=False`，不再把 fallback 当 0 差异假阳性。
- 四个正式报告写入点均接入 guard；带 projection marker 或 `drc_local_mode` telemetry 的 artificial-zero 报告无法冒充全板红线通过；真实全板报告不受影响。
- 补跑 103 项 subset：**103 passed in 9.66s**；ui_server collect：9 collected；全量 pytest：248 passed / 5 pre-existing failed / 12 skipped，5 个失败与历史记录一致且均为外部 fixture 缺失导致。

## 1. 三道锁 / 默认值 / 生产路由调用点

| 锁定文件 | 实测 SHA-256 | 任务书期望 | 结果 |
|---|---|---|---|
| `gpurouter/drc/exact_drc.py` | `133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16` | `133444e8…d33d16` | ✅ |
| `tests/test_framework_c0.py` | `6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75` | `6a82e7d0…c4d75` | ✅ |
| `gpurouter/core/license_guard.py` | `c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16` | `c87ea931…5290e16` | ✅ |

- 三文件 mtime 分别为 2026-12-05 19:43 / 19:33 / 19:23，均早于本轮改动（2026-12-12 04:2x）；`exact_drc.py` 零改动。
- `GPUROUTER_BATCH_ROUTE` 默认仍为 `"0"`：`gpurouter/engine/pathfinder.py:1673` `os.environ.get("GPUROUTER_BATCH_ROUTE", "0") == "1"`，与 `.tmp/task48/baseline_src/.../pathfinder.py` 同位置逐字一致。
- 生产路由调用点未改：`pathfinder.py` 与本轮前基线相比仅有 1 个 hunk（S5-1 三数字统计字段），`@@ -2309,16 +2309,36 @@`，没有任何 batch/route 调用点差异；`batch_plan.py` 与基线逐字节相同。`pipeline.py` 的变更来自更早的 S5 任务 C（DRC reuse marking），不属于本次 P3 任务改动，且未触及 batch 路由。
- 生产代码中没有任何 `project_*` / `shadow_compare` / `is_enabled()` / `GPUROUTER_DRC_LOCAL_*` 调用点（仅 `_drc_local.py` 自身与测试使用），所以三道激活闸门默认 OFF 且没有偷偷接入生产。

## 2. P3 最小 ROI 面积/覆盖闸门

实现位置：`gpurouter/engine/_drc_local.py:451-498` `_small_roi_reason`、`:552-578` `project_roi_clearance_only` 的 fallback 分支。

**最小边长闸门**：`side = min(width, height)`；`side < ROI_MIN_SIDE_FACTOR * padding` → `"roi_too_small"`。`padding` 默认 `ROI_MARGIN_FACTOR * max_req = 4 × 12 mil = 48 mil`，因此合法 ROI 最小边长 96 mil。
**覆盖率闸门**：对 ROI 外扩 `padding` 的 near_poly，收集所有与 near_poly 相交的 clearance 参与者（net-bearing pads、keepouts、fixed/routed tracks/vias），要求其中至少 `ROI_MIN_OBSTACLE_COVERAGE = 0.25` 与 ROI 本体相交；零参与者也判 `"roi_obstacle_coverage_too_low"`。

验证结果：
- 两种负向路径都会进入 `project_clearance_only`（完整 phase-2 几何）并设置 marker：
  ```
  {"mode": "clearance_only", "fallback_reason": ..., "fallback_to_full": True,
   "roi_bounds": ..., "roi_area_ratio": ...}
  ```
- 负向测试覆盖：
  - `test_p3_tiny_roi_falls_back_instead_of_reporting_zero`（10×10 ROI，真实冲突在 (600,105)，断言 fallback + 原因 + violation 列表等于 P1 + `counts > 0`，不再假 0）。
  - `test_p3_low_coverage_roi_falls_back`（400×400 ROI 放在空角，断言 `"roi_obstacle_coverage_too_low"`）。
  - `test_p3_explicit_margin_and_empty_changed_geometry_fallback`（`margin_mil=1.0` 时同样落到 `roi_too_small`；`changed=[]` 抛 `ValueError`）。
  - `test_p3_roi_area_gate_falls_back_to_p1`（上界 30% 面积闸门）。
- 独立 probe：`assert_publishable_drc` 会拒绝 fallback 报告，`publishable_drc_summary` 输出 unavailable。

**阈值的依据与可审计性**：
- `ROI_MIN_SIDE_FACTOR=2.0`：源码注释给出推导——点 bbox 外扩 padding 后边长 2P，裁判 4 mil dedup 网格 + 0.52×max_req 膨胀，小于 2P 的 ROI 无法包含完整 clearance 邻域。理由可审计，数值合理。
- `ROI_MIN_OBSTACLE_COVERAGE=0.25`：源码注释给出保守理由——P=4×max_req 时正确推导的 ROI 应包含绝大多数邻域，<25% 视为裁剪/错位；零参与者视为 vacuous。理由可审计，但属于启发式阈值，尚无真板数据标定。
- **可配置性**：两个阈值是模块级常量（已在 `__all__` 导出），**不是 env/参数可配置**。代码审计容易（常量集中、注释完整），但生产/影子评测中不能按板卡调参，必须改代码。若后续真板验证发现阈值过严/过松，修改成本是发版而不是配置。此点不构成当前验收失败，但列为残余风险。

**轻微 docstring/代码不一致**：`_small_roi_reason` 注释称“Pads of nets without routed copper are skipped”，但代码 `net_pads = {pid for pids in board.nets.values() for pid in pids}` 实际包含了所有有 net 的 pad（包括未布铜 net 的 pad）。此方向偏保守（分母略大 → 更容易 fallback），不影响安全结论，但注释应修正。

## 3. shadow p3 回退分支假差异修复

实现位置：`gpurouter/engine/_drc_local.py:735-759`。

- `meta = getattr(projected, PROJECTED_MARKER, {})`；`fallback = meta.get("fallback_reason")`；`fallback_to_full = bool(meta.get("fallback_to_full") or fallback is not None)`。只要 fallback reason 存在（兼容旧 marker 没有 `fallback_to_full` 的情况），就认定回退。
- 回退分支：`record["roi_fallback"] = fallback`、`record["fallback_to_full"] = True`、`record["roi_bounds"] = None`、`record["roi_filtered"] = False`，**不**对 `full_list` 做 ROI 过滤。因此比较的是 full vs full，`equivalent=True`。
- 非回退的合法 ROI：`roi_filtered=True`、保留 ROI 边界并照常过滤 full list，与原行为一致。
- 测试：
  - `test_shadow_compare_p3_fallback_is_not_fake_difference`（area gate 回退，ROI 外有真实 violation，断言 `equivalent=True`、`len(full_violations) >= 2`、`full == projected`）。
  - `test_shadow_compare_p3_small_roi_fallback_no_fake_difference`（新增小 ROI 回退也走同一安全路径）。
  - `test_shadow_compare_p3_roi_filters_full_board`（合法 ROI 仍正常过滤）。
- 结论：假差异假阳性已消除。

## 4. 报告层拦截

新增 API（`_drc_local.py:245-318`）：
- `assert_publishable_drc(report)`：`is_projected()` 或 `_is_artificial_zero()` 时抛 `ProjectedReportLeakError`。`_is_artificial_zero` 检查 marker（权威）和 `report.telemetry["drc_local_mode"]` 是否属于三种投影模式（防御纵深）。
- `publishable_drc_summary(report, reason=...)`：投影/artificial-zero → `unavailable_drc(reason)`，payload 为 `{available: False, status: "unavailable", passed: None, counts: {}, sub_counts: {}, reason}`；真实报告 → `summary_dict()` 并补 `available=True`。
- `unavailable_drc(reason)`：统一 unavailable payload。

四个正式报告写入点：

| 写入点 | 接入方式 | 结果 |
|---|---|---|
| `gpurouter/ui_server.py` `_drc_payload` / `report.json` | line 60 import；line 153-155 对 `is_projected` 返回 `unavailable_drc(f"projected DRC ({mode}) unavailable for publication")`；`report.json` 的 `drc` 与 `ses_audit.drc` 都经 `_drc_payload` | ✅ 有 marker 的投影不会出红线 |
| `gpurouter/cli.py` `cmd_route` | line 23 import；line 150 `publishable_drc_summary(result.drc_report)` | ✅ |
| `benchmarks/run_mature_benchmark.py` `run_one` / `write_summary` | line 25 import；line 65 `assert_publishable_drc(drc)` 在 `sub`/`clearance_error`/`redline_pass` 计算前；line 89 `publishable_drc_summary(drc)` 写 JSON，MD 使用同一 row | ✅ |
| `benchmarks/run_mature_vs_manual.py` `run_one` / `write_reports` | line 30 import；line 269 `assert_publishable_drc(drc)` 在 `audit_connectivity`/三数字/redline 计算前；异常 → `status=error`，MD 写 `unavailable（评测未完成）` | ✅ |

验证：
- `test_publishable_guard_rejects_all_projected_reports`：P1/P2/P3 全被拒，summary 全 unavailable。
- `test_publishable_guard_rejects_unmarked_artificial_zero`：去掉 marker 但保留 telemetry 的 P2 仍被拒。
- `test_publishable_guard_allows_whole_board_report`：真实全板报告通过，`counts` 与 `summary_dict()` 一致。
- `test_report_writers_emit_unavailable_for_projected_reports`：CLI summary 与 `ui_server._drc_payload` 都输出 unavailable，无 `clearance_error` 字段。
- 独立 probe：reuse marker（`_drc_reuse_key`/`_smooth_judge_basis`）不会被误判为投影；真实零违规全板报告仍 `available=True`。

**残余盲点（非阻塞）**：`ui_server._drc_payload` 只调用 `is_projected(report)`，**没有**调用 `_is_artificial_zero(report)` 的等价逻辑。独立 probe 构造了一个去掉 marker 但保留 `telemetry["drc_local_mode"]="connectivity_only"` 的报告，`_drc_payload` 仍输出 `passed=True, clearance_error=0` 的红线式 payload，而 `publishable_drc_summary` 同一报告正确输出 unavailable。由于 `_is_artificial_zero` 是私有函数，ui_server 无法直接复用；`DRCReport` dataclass 本身也没有 `telemetry` 字段，实际生产路径出现这种“去 marker 保 telemetry”的副本需要额外代码。风险有限但存在，建议后续把 `_is_artificial_zero` 公开为 `is_artificial_zero_drc()` 并在 `_drc_payload` 中一并使用。

**“unavailable”的口径差异**：两个 benchmark writer 用 `assert_*` 抛异常 → row 写 `status=error` / MD `ERROR` 或 `unavailable（评测未完成）`，而不是字面 `status=unavailable`。但红线数字不会被计算/发布，不会出现假通过；与任务书“正确输出 unavailable”的实质安全目标一致。CLI/ui_server 则直接输出字面 `status=unavailable`。

## 5. 补跑测试与 ui_server collect

命令均通过 ASCII junction `/e/gpurouter`，并设 `TEMP/TMP=E:\gpurouter\.tmp`、`CUPY_CACHE_DIR=E:\gpurouter\.cupy-cache`、`PIP_CACHE_DIR=E:\gpurouter\.pip-cache`（等价于 `gpu_env.bat` 的 TEMP/TMP/CUPY/PIP 设置）。

| 检查 | 命令 | 结果 |
|---|---|---|
| 103 subset | `../.venv/Scripts/python.exe -m pytest tests/test_s5_s6_drc_local_projection.py tests/test_connectivity_metrics.py tests/test_s4_si_and_plane.py tests/test_post_smooth.py tests/test_s5_task_c_drc_reuse.py tests/test_native_drc_refresh.py tests/test_s6_batch_route.py tests/test_s6_batch_integration.py tests/test_s6_batch_plan.py -q` | **103 passed in 9.66s** ✅ 与实施报告一致 |
| 投影专项 | `-m pytest -q tests/test_s5_s6_drc_local_projection.py` | **39 passed in 0.88s** ✅ |
| ui_server collect | `-m pytest --collect-only -q tests/test_ui_server.py` | **9 collected in 0.79s** ✅ |
| 全量 pytest | `-m pytest -q tests` | **248 passed / 5 failed / 12 skipped in 13.46s**；5 个失败与历史 `.tmp/s5_9_review_full_tests.txt` 完全相同，均为外部 fixture 缺失：`D:\...\B7r.json`（test_ui_server 2/3/4）、`D:\AI\...\.eext`（sidebar plugin）、desktop preload cache（test_desktop_app）。非本次改动引入。 |

日志留存：
- `scratch/p3_review_103_tests.log`
- `scratch/p3_review_projection_tests.log`
- `scratch/p3_review_ui_collect.log`
- `scratch/p3_review_full_tests.log`

## 6. 剩余风险与真机前置

### 已识别残余风险
1. **阈值不可配置**：`ROI_MIN_SIDE_FACTOR` / `ROI_MIN_OBSTACLE_COVERAGE` 是代码常量，真板标定后调整需要改代码/发版；且 0.25 是启发式值，尚无真板数据证明其对所有板卡密度都安全。
2. **ui_server 防御纵深盲点**：未检查无 marker 但带 `drc_local_mode` telemetry 的 artificial-zero 报告（详见 §4）。
3. **docstring/代码不一致**：`_small_roi_reason` 注释关于跳过未布铜 net 的 pad 与实现不符（保守方向，不影响安全）。
4. **P3 未接入生产**：所有投影/ shadow 仍为 explicit-only、默认 OFF；本次交付只提供“安全可接入的原语 + 报告层拦截”，没有真正的局部化提速收益。不能把 103 passed 解读为性能达标。
5. **全量测试有 5 个环境性失败**：非本轮引入，但 CI/交付若以全绿为门槛，需补齐外部 fixture 或让这些测试 skip。

### 真机前置（必须完成才可宣称生产可用）
- **阶段 3 evict 集合相等**：按只读设计 §149/§237/§249 的门槛，在 capped/真板上注入违约，比较整板裁判与 P3 投影的“应 evict 集合”逐项相等；当前测试仅覆盖 39 个合成 fixture，没有真板 evict 集合验证。
- **changed 集合完整性**：`project_roi_clearance_only` 的 ROI 来源依赖调用方传入完整的 `changed`（TrackSeg/ViaInst/Pad/Keepout/geometry）。真实接入时必须证明 `changed` 覆盖所有可能影响 ROI 内 clearance 的几何增量（含 fixed copper、via barrel、pad shape、keepout），否则 ROI 会漏审；闸门只能拒绝“明显过小/覆盖不足”，不能证明“ROI 足够”。
- **阈值真板验证**：在 ≥3 种不同密度/板厚的真板上标定 `ROI_MIN_SIDE_FACTOR=2.0` / `ROI_MIN_OBSTACLE_COVERAGE=0.25`，记录 ROI 命中率、fallback 次数、漏审数；若真板出现大量 fallback，则局部化收益归零，应重新评估阈值或放弃 P3 生产接入。
- **接入生产前需补的测试**：真板端-to-end 的 `ui_server` / CLI / benchmark writer“投影报告注入 → unavailable”测试（当前只测了 helper 层，未测真实写文件的集成路径）。

## 复核痕迹

- 只读操作：源码阅读、SHA-256 校验、pytest collect/run、独立 Python probe（内存中构造 DRCReport，不写项目文件）。
- 未运行：全板 M1–M4 评测、EDA/LCEDA、任何写操作到项目源码/报告。
- 未创建 commit/PR。
