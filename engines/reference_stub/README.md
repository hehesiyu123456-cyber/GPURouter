# reference_stub — 最小开源示例引擎（纯开源形态的开箱即用引擎）

`engine.py`（约 60 行）是最小可运行的 `RoutingEnginePlugin` 示例：
演示 板载入 -> `bus.emit_iteration` 进度/停止 -> 返回 `RouteResult` 的完整生命周期。

- engine_id：`reference-stub`
- 许可：`LicenseRef-MITNC-1.0`
- 用途：教学 / 起步模板。它把每个未布线引脚对用一条直线连起来，
  **不追求** 布通率与 DRC 合规 —— 预期通不过 arena 门禁，这正是擂台存在的意义。

纯开源框架包（公开仓 / public-src，零 `.pyd`）下载后即以本引擎开箱运行；
完整默认引擎请安装 `GPURouter-v*.Setup.exe`，或下载独立 Release 附件
`gpurouter-default-engine-cp312-win_amd64.zip` 解压到 `gpurouter/` 目录。

试用：把 `engine.py` 复制到 `%LOCALAPPDATA%\GPURouter\engines\`，重启侧边栏，
在「布线引擎」下拉中选择「参考桩引擎（最小开源示例）」。
