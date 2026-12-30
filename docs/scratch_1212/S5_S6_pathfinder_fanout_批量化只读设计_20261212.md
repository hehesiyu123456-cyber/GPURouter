# S5/S6 性能下一个杠杆 —— pathfinder / fanout 批量化只读设计

> 性质：**只读设计**。未改任何项目源码、裁判、默认值或算法；未跑全板长评测；未跑 EDA；未 commit / 未建 PR。
> 依据：`scratch/task_c_20261212/S5_任务C_耗时优化_只读诊断与micro-benchmark_20261212.md`；`S5_任务C_实施报告_20261212.md`（DRC 复用已实施，收益 0）；`benchmarks/out/s6_2_benchmark_status.md`（PRD/S6-2 门槛）；`benchmarks/out/gpu_batch_ab_final.md`（batch 正式 A/B）。
> 当前源码版本：`pathfinder.py` **2350 行**、`fanout.py` **627 行**（2026-12-12 实测）；`GPUROUTER_BATCH_ROUTE` 默认仍为 `"0"`。
> 日期：2026-12-12。

---

## 0. 执行摘要（先说结论）

1. **热点的“账”要重算。** 任务 C 报告引用的 `cprofile_opt_final.md`（36.35s，Top-30 行号 `pathfinder.py:1143/1454`、`fanout.py:208`、`kernels.py:524`）是**历史数据**（2026-12-09，且生成于已被覆盖的旧源码，行号与当前 2350 行版本不匹配）。当前仓库中**真正对应现行源码**的 profile 是 `benchmarks/out/cprofile_M4.prof`（2026-12-12 02:20 录制，38.835s，行号 `pathfinder.py:1146/1457/337/205/1329/161/113/787/1076/586/762`、`fanout.py:212/89/299`、`kernels.py:990` 全部与当前源码逐一对齐），其配套文字报告为 `benchmarks/out/cprofile_report.md`。本设计以**当前 profile 为主、历史 profile 仅作趋势对照**。
2. **“pathfinder+fanout = 61.9%”是分母混用造成的轻微夸大。** 历史 36.35s profile：13.702 + 7.439 = 21.141s → **58.2%**（61.9% 是按 34.18s 的 fanout 变体 wall 计算的）。当前 38.835s profile：18.898 + 3.871 = 22.769s → **58.6%**。结论方向不变（这两块仍是最大可控项），但数字要按 58% 口径对外。
3. **真正的“热点中的热点”`shapely.constructive.buffer`（465,311 次 / 12.145s）并不在 pathfinder 的逐任务 Python 循环里。** pstats 归因显示：约 **247,786 次（53%）来自被锁定的 `exact_drc.py:91 check_board_drc` 内部的逐层 `expanded = [pr.geom.buffer(...)]`**；`fanout._is_enclosed_by_siblings` 贡献 68,203 次（14.7%），`ir.py` 的 `drill_geom/copper_geom/to_geom` 合计约 113,221 次（24.3%），`pathfinder` 静态光环构建仅约 21,298 次（4.6%）。**这意味着：在“不改 `exact_drc.py`（锁定裁判）”的硬约束下，12.1s 中约一半以上不可通过 pathfinder/fanout 批量化触及**——这是本轮最重要的负面结论，必须诚实挂账。
4. **可批量化的最小集合只有三项**：① fanout 兄弟包围检测（2.485s → ~0.5s）；② pathfinder 逐任务 halo 栅格化（2.098s + 1.926s → ~1.2–1.5s）；③ 把已存在的 `GPUROUTER_BATCH_ROUTE` 首轮批量路径扩展到后续迭代/C3（**只能 env-gated，绝不改默认**）。三项全做，capped 乐观估计省 5–8s（约 13–21%），**仍打不到 ≤10–12s 门禁**；数学上即使把 pathfinder+fanout 全部耗时归零，38.835s 也只能降到 16.07s（2.4×）。**PRD/S6-2 的 5–10× 全板提速不可能仅靠 pathfinder/fanout 批量化达成**，必须同时处理锁定 DRC 的调用次数/局部化（算法改动）和迭代收敛轮数。
5. **不要重复造轮子。** `batch_plan.py` + `FusedWavefrontSolver.route_batch_resident_gpu` + `pathfinder._route_first_round_batched` 已经实现了“多任务共享一次 CUDA grid launch、零拷贝、ROI 严格不相交”；正式 A/B 三轮显示 16.55% / 15.73% / 9.92% 提速，但第三轮跌破 10% 门槛且缺跨板数据，**结论是维持 serial 默认**。本设计只做“补全未批处理的相邻环节”，不新建第二套 batch 机制。

---

## 1. 数据溯源：哪些 cprofile 是历史数据、哪些仍适用于 2350 行版本

| 报告 / profile | 录制时间 | wall | 关键行号证据 | 与当前 2350 行版本是否一致 | 用途 |
|---|---|---:|---|---|---|
| `benchmarks/out/cprofile_opt_final.md` + 旧 `cprofile_M4.prof`（已被覆盖） | 2026-12-09 | 36.35s | `pathfinder.py:1143/1454`、`fanout.py:208`、`kernels.py:524` | ❌ **历史数据**；行号全部偏低 2–3 行，且 `kernels.py` 函数位置已变 | 仅作趋势对照；其百分比口径还混用了 34.18s 分母 |
| `cprofile_opt_{combined,pathfinder,fanout,pipeline,drc_once}.md` | 2026-12-09 | 34–54s | 同上旧行号 | ❌ **历史数据** | 仅作各优化分支的相对趋势 |
| `scratch/task_c_20261212/baseline/cprofile_M4_historical.prof` / `cprofile_opt_final_historical.md` | 2026-12-12 01:38 归档 | 34.15s | 快照自 D: 盘旧环境（`pathfinder.py:1144/1455`、`fanout.py:212`、`kernels.py:524`） | ❌ **历史数据**（旧盘符/旧源码） | 不改；作为 before 存档 |
| `scratch/task_c_20261212/baseline/cprofile_M4_before.prof` | 2026-12-12 01:40 | 13.60s | `status=error`（capped 短跑未收敛） | ❌ 不可用于耗时结论 | 仅存档 |
| **`benchmarks/out/cprofile_M4.prof` / `cprofile_report.md`**（与 `baseline/cprofile_M4_after.prof` 同哈希 `f9cbfd68…`） | **2026-12-12 02:20** | **38.835s** | `pathfinder.py:1146/1457/337/205/1329/161/113/787/1076/586/762`、`fanout.py:212/89/299`、`kernels.py:990` **全部与当前源码逐行对齐** | ✅ **当前版本，唯一可用于本设计的 profile** | 本设计全部数字来源 |
| `scratch/task_c_20261212/microbench_result.json` | 2026-12-12 | 单次裁判中位数 3031.6ms；指纹 10.4ms | 不依赖行号 | ✅ 仍适用（量级判断） | 证明“裁判秒级、指纹毫秒级” |
| `gpu_batch_ab_final.md` | 2026-12-12 | 全板 serial 988–1039s / batch 841–890s | 启动时 2330 行，运行中 pathfinder 更新到 2350 行（仅新增统计字段） | ⚠️ 基本适用；严格单一版本需冻结后复跑 | batch 路径收益/风险依据 |

**结论**：任务 C 报告里“`constructive.buffer` 549k 次 / 12.62s 在 pathfinder 里、批量化是候选”的表述，因为引用旧 profile 且把 Shapely 全局 buffer 误归到 pathfinder 而**已失真**。当前口径是 465,311 次 / 12.145s，且主要属于锁定 DRC 与 fanout。

---

## 2. 当前 profile 的热点全景（38.835s capped 40-net）

| 函数（当前源码行号） | ncalls | cumtime | 占 capped wall | 性质 |
|---|---:|---:|---:|---|
| `run_pathfinder_routing` (`pathfinder.py:1146`) | 1 | 18.898s | 48.7% | 阶段汇总（含下列各子项） |
| `check_board_drc` (`drc/exact_drc.py:91`) | 8 | 14.481s | 37.3% | **锁定裁判**，不可改 |
| `shapely.constructive.buffer` | 465,311 | 12.145s | 31.3% | 跨阶段 Shapely 原语；53% 在锁定 DRC 内 |
| `_route_single_task` (`pathfinder.py:1457`) | 132 | 8.184s | 21.1% | 逐任务串行路由主体 |
| `pathfinder.ExactStaticField.build` (`:337`) | 1 | 6.708s | 17.3% | 一次性静态栅格化（非逐任务） |
| `route_resident_gpu` (`kernels.py:990`) | 144 | 4.361s | 11.2% | **已经是一次 GPU kernel / 任务**；batch 路径可合并 launch |
| `_build_per_net_extra_stamps` (`pathfinder.py:205`) | 1 | 4.587s | 11.8% | 一次性预处理 |
| `plan_board_fanout` (`fanout.py:212`) | 1 | 3.871s | 10.0% | 阶段汇总 |
| `_is_enclosed_by_siblings` (`fanout.py:89`) | 490 | 2.485s | 6.4% | 逐焊盘 Shapely buffer + STRtree |
| `_compute_task_halos` (`pathfinder.py:1329`) | 116 | 2.098s | 5.4% | 逐任务栅格化 |
| `detect_exact_drc_task_ids` (`:1076`) | 1 | 1.930s | 5.0% | 局部终局裁判（不可删） |
| `rasterize_polyline_indices` (`:161`) | 470 | 1.926s | 5.0% | 逐线段 capsule 栅格化 |
| `rasterize_polygon_indices` (`:113`) | 20,191 | 1.585s | 4.1% | 静态构建期为主 |
| `upgrade_multi_width_and_parallel_vias` (`:787`) | 1 | 0.940s | 2.4% | C3 后处理（含一次 exact DRC） |

**逐任务 Python 循环 / 逐任务栅格化 / 逐任务 Shapely 检查的清单**（按可批量化潜力排序）：

| 位置 | 循环粒度 | 当前做法 | 是否已有批量原语可复用 |
|---|---|---|---|
| `fanout.py:89 _is_enclosed_by_siblings` | 每焊盘 490 次 | 每次调用把全部兄弟 pad `buffer(3.0)`（68,203 次 buffer）+ 新建 STRtree + 4 条射线逐条 query | 无；但 `shapely.buffer` 支持数组、`STRtree` 支持批量 query |
| `fanout.py:299 _via_legal` / `:335 _stub_legal` | 每候选 186 / 416 次 | 逐候选 buffer + STRtree query；已有 `_IDX_REBUILD=128` 增量树 | 部分（`_query_copper`/`_query_holes` 已批量化 yield） |
| `pathfinder.py:1329 _compute_task_halos` → `:161 rasterize_polyline_indices` | 每任务 116 次 / 每线段 470 次 | 每线段一次 NumPy 广播 distance + `np.nonzero`；每 via 4 种 disk 栅格化 | `rasterize_disk_indices` 已是欧氏闭式；可整体批处理 |
| `pathfinder.py:1457 _route_single_task` 内 `term_open_dev` / `own_via_open_dev` 写入、`block_trk`、`extra_block` | 每任务 132 次 | 逐任务 CuPy scatter（少量 kernel launch） | `batch_plan.py` + `route_batch_resident_gpu` 已有“合并 launch + ROI 掩码 + LIFO undo” |
| `pathfinder.py:1421 _switch_open_net` | 137 次 | 切网时整批静态 stamp 增减；已合并 per-net dtype 数组 | 已部分批量；剩余是必要语义 |
| `pathfinder.py:1202 _dilated_halo` / `:1216 _expand` | 234 / 260 次 | 每偏移块 CPU 展开 + `np.unique` + 上传 CuPy；已有 `dilate_cache` | 可再合并为一次 CuPy `unique`/scatter |
| `pathfinder.py:586 detect_conflicting_task_ids` | 4 次（每轮一次） | 已有 `shapely.buffer` 数组批量 + STRtree 批量 query | **已批量化，无需再做** |
| `pathfinder.py:787 upgrade_multi_width_and_parallel_vias` | 1 次（含 3 轮 exact 回滚） | 已有 `_batch_track_geoms` + 增量 STRtree | 已部分批量；剩余是 exact 回滚语义，必须逐项 |
| `drc/exact_drc.py:275`（锁定） | 每板 8 次 × 每图层 | 逐 primitive `geom.buffer(max_req*0.52)`（占 buffer 大头） | **不可改**（锁定裁判） |

---

## 3. 可批量化的最小集合（含收益估计与风险）

### 3.1 集合 A（首选，纯 CPU、可离线验证）：fanout 兄弟包围检测批量化

**现状**：`_is_enclosed_by_siblings(pad, siblings)` 每个 pad 调用一次，490 次 / 2.485s；每次都把同一个 component 的全部兄弟 pad 重新 `buffer(3.0)`，再建一棵 STRtree，发 4 条射线。**同一个 component 的 siblings 列表完全相同，几何被重复构造数百次。**

**改法（最小）**：
1. 在 `plan_board_fanout` 的 `for comp_name, cpads in sorted(by_comp.items())` 循环内，先构造一次 `sib_geoms = shapely.buffer(np.asarray([p.shape_geom for p in cpads]), 3.0)`（数组调用，逐元素 GEOS 结果与逐个 `.buffer(3.0)` 一致），并建**一棵 per-component STRtree**。
2. `_is_enclosed_by_siblings(pad, cpads, tree, shapes)` 改为只发 4 条射线；用 `tree.query(ray_arr, predicate="intersects")` 一次查 4 条，再逐条判 `hits==4`。跳过自身仍按 `pad_id` 判定（保留原语义）。
3. 保留 `len(siblings) < 5 → False`、180 mil 射线长度、`buffer(3.0)`、`hits == 4`（**注意：docstring 写“>=3 of 4”，实现是 `hits == 4`；以实现为准，不改语义**）。

**收益估计**：消除 490 次树重建与 68k 次重复 buffer；capped 预计 2.485s → 0.4–0.7s，**省 1.8–2.1s（约 5%）**。全板 BGA/QFN 密集板上按 pad 数线性放大，收益更大。

**风险**：
- **确定性/红线**：必须逐 pad 保持“4 方向全命中”判定与遍历顺序；数组 buffer 的 GEOS 结果与逐个调用在相同 quad_segs 下应一致，需用单测逐几何 `equals_exact` 校验；任何不一致 → 回退逐项路径。
- **内存**：每 component 一份 buffered 数组，M4 级板 <10 MB，可忽略。
- **范围**：只改 `fanout.py`，不动任何锁定文件，不动 `TerminalAnchor`/via 放置顺序。

### 3.2 集合 B（CPU/NumPy，可离线验证）：逐任务 halo 栅格化批量化

**现状**：`_compute_task_halos`（116 次 / 2.098s）对每条 track 调一次 `rasterize_polyline_indices`（470 次 / 1.926s），对每个 via 调 4–5 次 `rasterize_disk_indices`；每次分配 ROI 网格并 `np.nonzero`，随后 `_dedup_dev_indices` 再 `np.unique`。

**改法（最小）**：
1. 把“同一任务内、同一 radius 类别”的多条 segment 的 capsule 距离计算合并成一个 3-D 广播数组 `(n_seg, H, W)`，一次 `np.min` + 一次 `np.nonzero`；对 via 的 disk 索引同理按半径分组合并。
2. `_dedup_dev_indices` 改为把所有层/所有类别的 `(ys, xs)` 一次性 `np.concatenate` + `np.unique`（当前已按层做，可进一步 fuses 层间 common via-part），减少 931 次 `np.unique` 调用。
3. `_dilated_halo` 的 `_expand` 已按 32 偏移分块，可把同一 task 的多层 halo 合并成一次 `_expand`，并用 CuPy 端 `unique`（若 `ctx.use_gpu`）替代 CPU→GPU 往返；但**只在收益被 microbench 证实后做**，因为当前仅 0.643s。

**收益估计**：capped 2.098s + 1.926s = 4.024s → 1.5–2.2s，**省 1.8–2.5s（约 5–6%）**。

**风险**：
- **几何等价**：`rasterize_polyline_indices` 用的是“精确 capsule ⊇ Shapely 内接 buffer”的保守超集，合并后必须**保持同一浮点运算顺序与同一 ROI 取法**（`floor/ceil`、广播 C 序），否则逐格掩码可能翻转 → 红线风险。改为 CuPy 时浮点归约顺序变化更危险，建议先只做 NumPy 合并。
- **内存**：`(n_seg, H, W)` 中间数组可能爆 RAM；必须按 ROI 面积分块（沿用现有 32 偏移分块思路），单块上限可配置。
- **确定性**：`np.unique` 结果有序，合并后同一格的 counts 求和顺序变化可能改变 int16 饱和行为；必须用 capped 前后 SES 逐字节对比验证。

### 3.3 集合 C（需真机 GPU、env-gated、绝不改默认）：扩展已存在的 batch 路由

**现状**：`_route_first_round_batched`（`pathfinder.py:1887`）只在 `it == 1` 且 `GPUROUTER_BATCH_ROUTE=1` 时运行；`plan_batches` 按 ROI 不相交 + 异网分组（max_batch=16, margin=100mil），`_batch_eligible` 排除 SI tier-1、extra_clearance、role-repel 任务；`route_batch_resident_gpu` 一次 CUDA grid 跑完整批。A/B 实测 eligible=563/753（74.8%）、hits=478、batches=61，首轮 prep≈0.7s、gpu≈5.9s、serial≈155s、conflict≈0.7s，CuPy 峰值 ~7.55 GB。

**改法（最小）**：
1. **不新建机制**，把同一 `_route_first_round_batched` 复用到 `it >= 2` 的 dirty 子集（仍是 env-gated）；或只把 `_batch_eligible` 放宽到“per-task 层惩罚可通过 spec 传递”的 tier-1 任务（`via_cost/p_fac/wide_pen` 已是 spec 字段，层惩罚需新增 per-task 数组）。
2. 保留全部 fallback：`singleton/ROI/exception` 一律回 serial；保留 `_undo_batch_deltas` 的 LIFO 精确撤销；保留 `_switch_open_net(None)` 收口。
3. **默认仍为 `GPUROUTER_BATCH_ROUTE=0`**；新增行为只能用**新 env 变量**（如 `GPUROUTER_BATCH_ROUTE_EXT=1`）且仅在该变量显式置 1 且 batch 主开关也为 1 时生效；`tests/test_native_drc_refresh.py:343` 断言的 `os.environ.get("GPUROUTER_BATCH_ROUTE", "0")` 字面串必须保持。

**收益估计**：正式 A/B 首轮 batch 已带来 9.92–16.55% 全板提速；扩展到后续轮次理论上再省 5–15% 全板（取决于每轮 dirty 独立 ROI 比例）。但这**改变几何选择顺序**（A/B 中 batch 495/753 vs serial 494/753），不属于逐位等价优化；不能作为“默认加速”计入门禁。

**风险**：
- **确定性/红线**：A/B 中早期版本曾出现 2 个 Clearance Error（后修复），且 batch 每轮多布通 1 条。任何扩展都必须重跑三轮 A/B + 三计数守恒。
- **内存**：现有 batch 零拷贝共享网格，峰值 ~7.55 GB；扩展不会复制网格，但 `prep` 阶段的 scatter 数组随 batch 内任务数线性增长，需保留 `max_batch=16` 上限并监控 `cupy_peak_*_mb`。
- **不得重复造轮子**：不要把 `_route_single_task` 再包一层“伪批量”；现有 kernel + planner 已经是答案。

### 3.4 集合 D（明确不做，属于算法/锁定改动）

| 项 | 为什么不纳入最小集合 |
|---|---|
| `exact_drc.py:275` 的 465k buffer | 锁定裁判，禁止改；占 buffer 大头，且 DRC 复用已完成、评测路径收益 0 |
| `pathfinder.py:1046/1094` 局部 exact 回滚/evict | 正确性闭环，延后即失去回滚依据；“只审变更邻域”是算法改动 |
| 把 capped 8 次 DRC 直接删到 1 次 | 评测路径无有效基线（任务 C 已证实 8→8），且终局 SES 回读裁判不可复用 |
| 改 `max_iters` / 停滞守卫 / push-shove 策略 | 改变收敛语义与布通率，属算法改动，需 EDA 验收 |

---

## 4. 与已启用 batch 路由的关系（不要重复造轮子）

- **已有能力清单**：`engine/batch_plan.py`（贪心 ROI着色，纯 Python 只读）→ `kernels.py:1195 route_disjoint_batch_gpu` / `:1503 route_batch_resident_gpu`（单 CUDA grid、零全板拷贝）→ `pathfinder.py:1667–2019`（env gate、 eligibility、prep/undo/commit/fallback、统计）。这是一条完整链路，本设计只做**增量补全**，不新建 planner、不新建 kernel、不改 CUDA C 源码。
- **A/B 事实**（`gpu_batch_ab_final.md`）：三轮 988→867 / 998→841 / 988→890s，提速 16.55% / 15.73% / **9.92%**；三轮 serial 指标逐位一致、三轮 batch 指标逐位一致；红线全 0；但第三轮未过 10% 且只有 M4 一块板 → **维持 serial 默认**。
- **关系矩阵**：

| 本设计集合 | 与现有 batch 的关系 | 是否影响 serial 默认）
|---|---|---|
| A fanout 包围检测 | 正交：fanout 在 pathfinder 之前，batch 开关管不到；改完 serial/batch 两臂都受益 | ❌ 不影响 |
| B halo 栅格化 | 正交：`_compute_task_halos` 在 serial 提交和 batch commit 都被调用；改完两臂都受益 | ❌ 不影响 |
| C 扩展 batch 轮次/eligibility | 直接复用现有 planner/kernel + undo 机制 | ❌ 保持 `=0`，需新 env 显式开启 |
| D 锁定 DRC / 算法 | 不碰 | ❌ |

- **明确禁止**：把 `GPUROUTER_BATCH_ROUTE` 默认值改成 `1`；在 serial 路径静默走 batch；删掉 `test_native_drc_refresh.py` 断言的字符串；绕过 `_batch_eligible` 的排除规则。

---

## 5. 收益总账与 5–10× 目标的诚实边界

### 5.1 capped 40-net 收益叠加（基于当前 38.835s profile，乐观估计，不外推全板）

| 阶段 | 当前耗时 | 改后 | 节省 | 累计 wall |
|---|---:|---:|---:|---:|
| A fanout 包围检测 | 2.485s | 0.5s | 1.99s | 36.85s |
| B halo 栅格化 | 4.024s | 1.8s | 2.22s | 34.63s |
| C 扩展 batch（capped 启用时） | ~5s 可重叠部分 | ~3s | ~2s | ~32.6s |
| D 锁定 DRC（不可动） | 14.481s | 14.481s | 0 | — |

**合计约 6.2s / 16%**（serial 默认路径只含 A+B，约 4.2s / 11%）。相对 38.835s 的 5–10× 目标（≤10s）差距巨大。

### 5.2 数学上界（必须说清）

- 把 pathfinder + fanout 全部归零：38.835 − 22.769 = **16.07s，只有 2.4×**。
- 要达 capped ≤10–12s，还必须在锁定 DRC（14.481s）、`enforce_zero_clearance`/`smooth_route`/`connect_fix` 等非 pathfinder 阶段再省 ≥8s，这意味着**改 DRC 调用策略或收敛轮数，已是算法改动**，超出本只读设计范围。
- 全板 988s → ≤240s 需要 4.1×；batch 实测最多 16.55%（1.2×）；即便 batch + A + B 全上，距 4.1× 仍很远。**PRD/S6-2 的 5–10× 不能由“pathfinder/fanout 批量化”单独交付**，需要把 DRC 局部化、迭代收敛、C3 回滚策略一起纳入下一轮算法设计。

### 5.3 风险登记表

| 风险 | 等级 | 缓解 |
|---|---|---|
| 几何掩码逐格不一致 → 红线 Clearance 回归 | 高（集合 B） | 先只做 NumPy 合并；逐格 `np.array_equal` 单测；capped 三计数守恒；异常回退逐项路径 |
| 数组 buffer 与逐个 buffer 几何不等价 | 中（集合 A） | `equals_exact` 逐几何对比；保留 `quad_segs` 与射线长度；失败回退 |
| batch 扩展改变几何/确定性 | 高（集合 C） | 新 env 显式开启；三轮 A/B；SES 逐字节 reproducibility；三计数守恒 |
| VRAM/CuPy 峰值超限 | 中（集合 C/B） | 保留 max_batch=16、分块上限；记录 `cupy_peak_*_mb`；超阈值回退 |
| 把历史 profile 当当前数据 | 中 | 每阶段复跑 capped profile 并核对行号；本设计已给出对照表 |
| 误改锁定文件 | 高 | 每阶段验三道锁哈希：`exact_drc.py=133444e8…d33d16`、`test_framework_c0.py=6a82e7d0…c4d75`、`license_guard.py=c87ea931…5290e16` |

---

## 6. 分阶段实施路线（每阶段独立验证、可回滚）

> 所有阶段均以 `GPUROUTER_BATCH_ROUTE=0`（serial 默认）为主验收口径；集合 C 单独以 `=1` + 新 env 验收。每阶段一个独立 commit/可回滚单元，未达门槛不进入下一阶段。

### 阶段 0（前置，零行为变化）：行级遥测 + 当前基线复录
- 内容：在 capped 脚本里记录 8 次 `check_board_drc` 的行级归因（任务 C §3.1 方案）与 A/B/C 三类函数的 `perf_counter`；复录 `cprofile_M4.prof` 并确认行号仍对齐 2350 行版本。
- 离线验证命令：
  ```sh
  cd "E:\AI\GPU启发式布线软件\01-核心引擎源码_gpurouter"
  "../.venv/Scripts/python.exe" benchmarks/profile_engine.py --only M4 --max-nets 40 --max-iters 2
  "../.venv/Scripts/python.exe" -I -c "import hashlib; [print(p, hashlib.sha256(open(p,'rb').read()).hexdigest()) for p in ['gpurouter/drc/exact_drc.py','tests/test_framework_c0.py','gpurouter/core/license_guard.py']]"
  ```
- 门槛：三道锁哈希不变；`GPUROUTER_BATCH_ROUTE` 默认仍 `0`；新 profile 中目标函数行号与当前源码一致。
- 可离线：✅（capped 短跑，不是长评测）。

### 阶段 1（集合 A）：fanout 包围检测批量化
- 内容：per-component 一次数组 buffer + 一棵 STRtree；4 射线批量 query；保留全部判定语义与回退。
- 离线验证：
  ```sh
  "../.venv/Scripts/python.exe" -m pytest -q tests/test_s6_bga_fanout.py tests/test_framework_c0.py
  "../.venv/Scripts/python.exe" benchmarks/profile_engine.py --only M4 --max-nets 40 --max-iters 2
  ```
- 门槛（capped microbench）：`_is_enclosed_by_siblings` cumtime ≤ 0.8s（当前 2.485s）；capped wall ≤ 37.0s；终局三计数与基线逐项相同；`fanout.stats` 七项计数逐项相同；`GPUROUTER_BATCH_ROUTE` 默认未变；有真实 GPU 时再验后续阶段。
- 可离线：✅（纯 CPU/Shapely，不需要 CUDA）。

### 阶段 2（集合 B）：halo 栅格化批量化
- 内容：同任务同半径 segment/via 合并栅格；fuse `_dedup_dev_indices`；保留保守超集语义与分块上限。
- 离线验证：
  ```sh
  "../.venv/Scripts/python.exe" -m pytest -q tests/test_s6_bga_fanout.py tests/test_s6_batch_integration.py tests/test_s5_task_c_drc_reuse.py
  "../.venv/Scripts/python.exe" benchmarks/profile_engine.py --only M4 --max-nets 40 --max-iters 2
  ```
- 门槛（capped）：`_compute_task_halos` + `rasterize_polyline_indices` 合计 ≤ 2.2s（当前 4.024s）；capped wall ≤ 34.5s；逐格掩码相等的单测全绿；三计数守恒；逐位 SES 对比（见下）通过。
- 可离线：✅（NumPy 合并可 CPU 验证；CuPy 变体需真机）。

### 阶段 3（集合 C）：现有 batch 路径扩展（env-gated）
- 内容：把 `_route_first_round_batched` 扩到后续轮次和/或放宽 `_batch_eligible`；新增 `GPUROUTER_BATCH_ROUTE_EXT`，默认关闭；沿用所有 undo/fallback。
- 门槛（capped，先本地再真机）：
  ```sh
  GPUROUTER_BATCH_ROUTE=1 GPUROUTER_BATCH_ROUTE_EXT=1 \
    "../.venv/Scripts/python.exe" benchmarks/profile_engine.py --only M4 --max-nets 40 --max-iters 2
  "../.venv/Scripts/python.exe" -m pytest -q tests/test_s6_batch_plan.py tests/test_s6_batch_integration.py tests/test_s6_batch_route.py
  ```
  batch 统计命中数上升、`roi_fb`/`exc_fb` 不增；capped 三计数不劣于 serial；默认串口径 0 不变；`test_native_drc_refresh.py` 断言仍过。
- 可离线：⚠️ CPU fallback 单测可离线；真实收益/红线需**真机 GPU**。

### 阶段 4（单板 → 六板 → EDA）
- **单板**（真机 GPU，长评测，本任务不跑）：
  ```sh
  cd "E:\AI\GPU启发式布线软件\01-核心引擎源码_gpurouter"
  # 用 ASCII junction 路径避免 NVRTC 非 ASCII 路径失败
  "E:\gpurouter\.venv\Scripts\python.exe" benchmarks/run_mature_vs_manual.py --only M4
  "E:\gpurouter\.venv\Scripts\python.exe" benchmarks/run_reproducibility.py --board M4
  ```
  门槛：三计数 `Clearance=0 / Dangling=0 / ses_warnings=0`（权威口径 `run_mature_vs_manual.py:261` 对 SES 回读）；serial 逐字节 SES 与基线 SHA-256 相同；相对阶段 0 的 serial 墙钟下降 ≥10%；batch 臂单独做三轮 A/B（若阶段 3 开启）。
- **六板**（真机 GPU，长评测）：六块自包含板为 M1/M2/M3/M4/hs_huangshan_4L/mb1_6L（B1r/B3r/B4r/B5r/B7r/b2 依赖外部 D: 夹具，本机缺失，属既有环境基线失败，不算回归）：
  ```sh
  "E:\gpurouter\.venv\Scripts\python.exe" benchmarks/run_mature_benchmark.py
  "E:\gpurouter\.venv\Scripts\python.exe" benchmarks/run_mature_vs_manual.py
  ```
  门槛：六板全部 `status=done`；每板三计数红线成立；无新增 fixture failure；`run_reproducibility.py` 每板两次 SES 逐字节一致。
- **EDA**（仅当需插件/回读交叉验证）：通过 easyeda CLI/连接器导入导出 SES、回读几何与 DRC；门槛为导入后三计数与离线权威口径一致。**本任务不跑 EDA。**

---

## 7. 真机 GPU / EDA 与离线的边界

| 工作项 | 离线可做 | 需真机 GPU | 需 EDA |
|---|---|---|---|
| pstats 归因、行号对齐、历史/当前数据辨别 | ✅ | ❌ | ❌ |
| 集合 A fanout 批量化实现 + 几何等价单测 | ✅ | ❌ | ❌ |
| 集合 B NumPy 合并实现 + 逐格掩码单测 | ✅ | ❌ | ❌ |
| 集合 B 的 CuPy `unique` / kernel 融合变体 | 仅代码与 CPU fallback 测试 | ✅ | ❌ |
| 集合 C batch 扩展的 planner/undo 单测 | ✅（CPU fallback） | ❌ | ❌ |
| 集合 C 的真实收益、VRAM 峰值、红线 A/B | ❌ | ✅ | ❌ |
| capped 40-net microbench（含 cProfile） | ✅（需 ASCII 路径 venv 以避免 NVRTC 失败） | 可选 | ❌ |
| 单板 M4 全板长评测 | ❌ | ✅ | ❌ |
| 六板全板长评测 | ❌ | ✅ | ❌ |
| SES 导入回读交叉验证、插件可视化 | ❌ | ❌ | ✅ |
| `run_reproducibility.py --dry-run` | ✅ | ❌ | ❌ |

> 本机 `01-核心引擎源码_gpurouter/.venv` 因路径含非 ASCII 导致 CuPy NVRTC 打不开 `cupy/complex.cuh`（历史已知问题）；离线 capped 复录须用 ASCII 路径等价 venv（如 `C:\TempTaskC`）或 `E:\gpurouter` junction，否则只能跑 CPU 口径。

---

## 8. 结论与诚实挂账

- 当前唯一可信 capped 数据是 38.835s 的 `cprofile_M4.prof`；任务 C 引用的 36.35s / 61.9% 属历史口径与分母混用，方向正确但数字需更正。
- 最大 Shapely 热点 12.145s 中约 53% 位于**锁定且不可改**的 `exact_drc.py`，这从根本上限制了“只做 pathfinder/fanout 批量化”的天花板；数学上界 2.4×，达不到 PRD 5–10×。
- 最小可批量集合是 A（fanout 包围检测）、B（halo 栅格化）、C（复用现有 batch 机制扩展到更多轮次/任务），合计 capped 乐观 16%，serial 默认路径约 11%；全部可独立回滚、逐级验证。
- `GPUROUTER_BATCH_ROUTE` 默认保持 `0`；不重复造 batch 轮子；不改三道裁判锁；未改任何源码；未跑全板/EDA；未 commit/PR。
- **挂账**：若要真正冲击 ≤240s 全板门禁，下一轮必须把“DRC 局部化/调用策略 + 收敛轮数 + C3 回滚”作为算法课题立项，并在真机 GPU 上做多板 A/B 与 EDA 红线交叉验证；本设计不承诺该部分收益。
