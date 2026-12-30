# 社区开源算法目录（engines/community）

本目录收录通过「算法擂台」门禁的社区开源布线算法（贡献路径 A，默认路径）。
许可一律为 `LicenseRef-MITNC-1.0`（MIT + NO CLAUDE License）：完全离线、零外部请求、
禁止一切 Claude / Anthropic 接入。

## 目录约定

每个算法一个独立子目录：

```
engines/community/<algo_id>/
  engine.py        # 插件本体：导出 PLUGIN 对象（契约见 gpurouter/core/plugin_bus.py）
  README.md        # 算法思路、参数、适用板型
  scorecard/       # gpurouter arena run 产出的确定性 JSON + Markdown 成绩单
```

## `engine.py` 最小契约

模块需导出一个满足 `RoutingEnginePlugin` 协议的对象：

```python
PLUGIN = MyEngine()   # 或提供 get_engine() / create_engine() / Engine 类
```

必需属性：`engine_id`（全局唯一）、`display_name`、`author`、`version`、
`requires_gpu`、`is_closed_binary = False`；
必需方法：`route(board, constraints, config, bus) -> RouteResult`
（进度与安全停止通过 `bus.emit_iteration(...)` 回报）。

`engines/reference_stub/engine.py` 是可直接复制的 ~60 行起步模板。

## 提交流程

1. 在 `benchmarks/arena/` 的公开板（`RP2040_4L_MIT`、`M2`）上跑
   `gpurouter arena run --engine <id> --baseline gpurouter-default`；
2. 硬门槛：ExactDRC `0/0/0`；零外部请求、零禁用客户端引用、符合 MITNC-1.0；
   至少一项硬指标（布通率 / 过孔数 / 45° 合规率 / 墙钟）显著优于默认引擎且其余不回退；
3. PR 附带成绩单（JSON + Markdown）；详见根目录 `CONTRIBUTING_ALGORITHMS.md`。
