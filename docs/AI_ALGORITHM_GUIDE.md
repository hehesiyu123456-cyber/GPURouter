# AI 算法直通接口指南（AI_ALGORITHM_GUIDE）

> 公开契约文档：只描述外部算法 / AI 客户端可见的接口，不含任何闭源引擎内部实现。
> 许可：`LicenseRef-MITNC-1.0`（MIT + NO CLAUDE License）。
> 禁止一切 Claude / Anthropic 客户端接入（MCP 协议层硬拒绝）。

本指南覆盖「GPURouter 开源框架 AI 算法直通接口」六项交付：

| # | 交付 | 入口 |
|---|---|---|
| 1 | `arena init` 一键脚手架 + 机读 JSON Schema + `llms.txt` | `gpurouter arena init <dir>`，`schemas/*.schema.json` |
| 2 | 标准化只读 `BoardSnapshot` IR | `gpurouter.arena_sdk.BoardSnapshot` |
| 3 | `BoardOracle` 净空与规则查询接口 | `gpurouter.arena_sdk.BoardOracle` |
| 4 | 结构化 ExactDRC JSON 报告 | `gpurouter.arena_sdk.exact_drc_report` |
| 5 | 三级一键打分 `arena bench --json` | `gpurouter arena bench --engine <id> --suite smoke --json` |
| 6 | MCP 工具封装（禁止 Claude / Anthropic 接入） | `gpurouter mcp` 新增 5 个纯 CPU 工具 |

---

## 1. 五分钟上手

```bash
# 1) 生成算法脚手架（engine.py + README.md）
python -m gpurouter.cli arena init ./my-algo --name my-algo

# 2) 注册为本地插件目录并跑 smoke 级打分（纯 CPU、秒级）
GPURouter_ENGINES_DIR=./my-algo python -m gpurouter.cli arena bench --engine my-algo --suite smoke --json
```

模板开箱即通过全部 5 个 smoke 场景（ExactDRC 0/0/0、布通率 100%、退出码 0）。
随后把 `engine.py` 里的 `_route_pair` 换成你的算法即可。

PowerShell 写法：

```powershell
python -m gpurouter.cli arena init .\my-algo --name my-algo
$env:GPURouter_ENGINES_DIR = ".\my-algo"
python -m gpurouter.cli arena bench --engine my-algo --suite smoke --json
```

`arena init` 选项：`--name <algo>`（engine_id，默认取目录名，需匹配
`[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`）、`--force`（覆盖已有文件）、`--json`（机读输出）。

---

## 2. 插件契约（RoutingEnginePlugin）

一个算法就是一个 Python 模块（`engine.py`），导出以下任一入口（按顺序匹配）：
`PLUGIN` 实例、`plugin` / `ENGINE` / `engine` 实例、`get_engine()` /
`create_engine()` / `build_engine()` 工厂、`Engine` / `Plugin` 类。

必需属性：

| 属性 | 类型 | 说明 |
|---|---|---|
| `engine_id` | `str` | 全局唯一，匹配 `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}` |
| `display_name` | `str` | 展示名 |
| `author` | `str` | 作者 |
| `version` | `str` | 版本 |
| `requires_gpu` | `bool` | 是否依赖 GPU |
| `is_closed_binary` | `bool` | 开源算法必须为 `False` |

必需方法：

```python
def route(self, board, constraints, config, bus) -> RouteResult: ...
```

- 输入：`board`（`BoardIR`）、`constraints`（`ConstraintsSet`）、`config`（`EngineConfig`）、
  `bus`（`PluginBus`）。
- 进度：调用 `bus.emit_iteration(iteration, partial_result, metrics)`；
  返回 `False` 表示请求优雅停止，应立即停止布线并把剩余连接记入 `unrouted_pairs`。
- 输出：标准 `RouteResult(board_name, tracks, vias, unrouted_pairs, telemetry)`。
- 红线：纯 CPU、完全离线（不得 `import socket / http / urllib.request / requests` 等）、
  不得引用闭源引擎内部模块。

### RouteResult 字段

- `tracks: list[TrackSeg]` — `TrackSeg(net, layer, pts, width, locked=False, source_tag="routed")`
- `vias: list[ViaInst]` — `ViaInst(net, x, y, diameter, drill, start_layer, end_layer, padstack, locked=False, source_tag="routed")`
- `unrouted_pairs: list[(net, pad_a, pad_b)]`
- `telemetry["routing"] = {"engine_id", "routed_tasks", "total_tasks", "completion_pct", "wall_sec"}`

---

## 3. BoardSnapshot（交付②）

`gpurouter.arena_sdk.BoardSnapshot`：不可变、只读、纯数据的板子投影。

```python
from gpurouter.arena_sdk import BoardSnapshot

snap = BoardSnapshot.from_board_file("benchmarks/arena/boards/RP2040_4L_MIT.board.json")
snap = BoardSnapshot.from_board(board, constraints)   # 已有 BoardIR 时
snap.to_dict() / snap.to_json() / BoardSnapshot.from_dict(d)
```

字段组（全量见 `schemas/board_snapshot.schema.json`）：

- 板框：`bbox`、`outline_rings`（精确顶点）、`width_mil`、`height_mil`
- 层栈：`layers`（`index / name / kind / copper_oz / dielectric_mil / er / direction`）
- 板级规则：`rules`（间距、线宽、过孔默认值）
- 焊盘：`pads`（精确坐标 / 层 / 尺寸 / 网 / 钻孔 / 旋转 / `shape_rings`）
- 固定铜：`tracks`、`vias`（含 `end_layer = -1` 哨兵）
- 禁布区：`keepouts`（`kind`: `all | wire | via | hole`）
- 浇铜：`pours`
- 网表：`nets`（网名 -> 焊盘 id）、`ratsnest`（每网 MST 飞线）
- 按网规则：`net_rules`、差分对：`diff_pairs`
- 摘要：`summary`

约束：全部坐标 / 长度 / 面积单位为 **mil**；原点左下、Y 轴向上；
`to_dict()` 键序确定（`sort_keys=True`）；`from_dict()` 无损往返；
快照不可变（修改会抛 `FrozenInstanceError` / `TypeError`）。

---

## 4. BoardOracle（交付③）

`gpurouter.arena_sdk.BoardOracle(snapshot)`：四个固定只读查询方法，返回扁平
JSON 可序列化数据，统一带 `"units": "mil"`。非法参数抛 `ValueError`。

```python
from gpurouter.arena_sdk import BoardOracle

oracle = BoardOracle(snap)
oracle.get_net_rules("PWR")
oracle.query_obstacles([0, 0, 100, 100], layer=0, exclude_net="PWR")
oracle.check_segment_clearance("PWR", 0, [200, 300], [500, 300], width=10.0)
oracle.check_via_clearance("PWR", 400, 300, drill=12.01, pad=24.02)
```

| 方法 | 作用 | 返回要点 |
|---|---|---|
| `get_net_rules(net)` | 按网线宽 / 间距规则 | `min_width_mil`、`target_width_mil`、`effective_clearance_mil` 等；`source` 为 `per_net` 或 `board_defaults` |
| `query_obstacles(bbox, layer, exclude_net=None)` | 区域内障碍（确定性排序） | 元素含 `type`（`pad / track / via / pour / keepout`）、`net`、`layer`、`bbox` 及类型字段 |
| `check_segment_clearance(net, layer, p0, p1, width)` | 直线段净空判决 | `ok`、`min_clearance_mil`、`required_mil`、`margin_mil`、`blocker_type`、`blocker_net`、`blocker_pos` |
| `check_via_clearance(net, x, y, drill, pad)` | 过孔净空判决（全叠层） | 同上结构 |

口径提示：同网铜在 oracle 中一律不算障碍（用于放置启发式）；同网孔对孔的制造
规则以 ExactDRC JSON 报告为最终裁决（见 §5 的 `same_net_semantics`）。

---

## 5. 结构化 ExactDRC JSON（交付④）

```python
from gpurouter.arena_sdk import exact_drc_report, map_drc_report

report = exact_drc_report(board, result=None, include_fixed=True, top_hotspots=10)
```

顶层字段：`schema`（`gpurouter.arena_sdk.drc_report/1`）、`units`、`passed`、
`total`、`elapsed_ms`、`counts`、`sub_counts`、`violations`、`hotspots`、
`same_net_semantics`。

每条 `violations[]`：

- `type`（ExactDRC 违规类型，如 `Track to Track`、`Pad to Track`、`Hole to Hole`、
  `Slot Region to Copper`、`Copper to Board Edge`、`Unconnected Pin`、`Dangling Copper`）
- `category`、`layer`、`pos` `[x, y]`、`net_a`、`net_b`
- `actual_mil`、`required_mil`、`deficit_mil`（连通类违规无几何测量，为 `null`）
- `element_ids`（恒为 `null`）、`detail`

`hotspots[]`：按网聚合（`net`、`violation_count`、`max_deficit_mil`、`types`），
按次数降序、网名升序，`top_hotspots` 截断。
`same_net_semantics`：逐条说明同网铜 / 同网孔对孔 / 禁布区 / 板边 / 线宽的口径。

Schema：`schemas/drc_report.schema.json`。

---

## 6. 三级 arena bench 打分（交付⑤）

```bash
python -m gpurouter.cli arena bench --engine <id> --suite smoke --json
python -m gpurouter.cli arena bench --engine <id> --suite fast --json
python -m gpurouter.cli arena bench --engine <id> --suite full --json
```

`--suite` 是 `--tier` 的别名（两者等价）。三档：

| 档位 | 内容 | 耗时量级 |
|---|---|---|
| `smoke` | 内置合成 5 场景（direct_connect / via_layer_change / obstacle_detour / fine_pitch_pads / diff_pair） | 秒级 |
| `fast` | 单公开板 `RP2040_4L_MIT` | 十秒级 |
| `full` | 全部公开板（`RP2040_4L_MIT` + `M2`） | 分钟级 |

计分卡顶层字段（全量见 `schemas/scorecard.schema.json`）：
`schema`（`gpurouter.arena.bench/1`）、`tier`、`engine_id`、`baseline_id`、
`cases`、`results[]`、`baseline_results[]`、`deltas[]`、`totals`、`gates`、
`failure_first_cause`、`tier_note`、`wall_ms_total`。

每条 `results[]`：`case`、`kind`、`completion_pct`、`routed_tasks`、`total_tasks`、
`via_count`、`corner_count`、`deg45_rate`、`length_mil`、`wall_ms`、`drc`
（`clearance_error / connection_error / edge_clearance` 三元组）、`first_violation`、`error`。

门禁：`gates = {no_errors, exact_drc_zero, full_completion, all_pass}`；
`exit 0` 仅当 `all_pass=true`，否则 `exit 2`（未注册引擎返回 JSON 错误对象 + exit 2）。
`failure_first_cause` 给出第一个失败门禁 / 违规类型。除 `wall_ms*` 计时字段外，
同一输入两次运行的计分卡逐字节一致。

---

## 7. MCP 工具封装（交付⑥，MITNC-1.0）

`python -m gpurouter.mcp_server`（或 `gpurouter mcp`）在原有 7 个工具之外新增 5 个纯 CPU 工具：

| 工具 | 作用 | 关键参数 |
|---|---|---|
| `inspect_board_snapshot` | 生成 `BoardSnapshot`（可按字段组裁剪 / `exclude_rings`） | `input_path`、`groups`、`exclude_rings` |
| `query_board_oracle` | 调 BoardOracle 四方法之一 | `input_path`、`method`、`arguments` |
| `get_drc_report` | 结构化 ExactDRC JSON（可选带 `.ses`） | `input_path`、`ses_path`、`top_hotspots` |
| `run_arena_bench` | 跑 arena bench 返回计分卡 | `engine_id`、`tier`/`suite`、`baseline_id`、`max_iters`、`json` |
| `init_arena_algorithm` | 生成算法脚手架 | `dir`、`name`、`force` |

- 参数错误（`ValueError`）映射为 JSON-RPC `-32602 INVALID_PARAMS`。
- `initialize` 与每个 `tools/call` 入口都执行 `MITNC-1.0` 拦截：
  禁止一切 Claude / Anthropic 接入：`clientInfo` / 请求头 / 环境变量 / 工具参数中出现 `claude` 或 `anthropic`
  即返回 JSON-RPC `-32003`（HTTP 传输返回 403）。
- 合规客户端（Codex CLI、Cursor、Antigravity、Windsurf、Trae、WorkBuddy、
  Cherry Studio、OpenCode 等）正常通过。

配置生成：

```bash
python -m gpurouter.cli mcp --print-config
```

---

## 8. 机读 JSON Schema

`schemas/` 目录（JSON Schema Draft 2020-12）：

| 文件 | 描述对象 |
|---|---|
| `board_snapshot.schema.json` | `BoardSnapshot.to_dict()` 输出 |
| `drc_report.schema.json` | `exact_drc_report()` 输出 |
| `scorecard.schema.json` | `arena bench --json` 输出（含错误对象分支） |
| `algorithm_contract.schema.json` | 算法描述符、`RouteResult`、oracle 查询参数与判决 |

加载入口：`gpurouter.arena_sdk.load_schema(name)` / `schema_path(name)` / `schema_dir()`。

---

## 9. 合规与边界

- 纯 CPU 默认；`--prefer-gpu` 为显式可选。
- 完全离线：SDK 与算法模板不 import 网络模块。
- 零闭源泄漏：SDK 只依赖公开契约（`core.ir`、`core.constraints`、`io` 加载器与
  只读 `drc.check_board_drc` 公开入口）。
- `MITNC-1.0`：禁止一切 Claude / Anthropic 客户端接入；MCP 在握手与每次工具调用
  都执行拦截。
- 全部 payload 单位为 mil，键序确定。
