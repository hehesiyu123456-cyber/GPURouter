<p align="center">
  <img src="https://raw.githubusercontent.com/hehesiyu123456-cyber/GPURouter/main/assets/brand/logo-mark.svg" width="64" height="64" alt="GPURouter" />
</p>

# GPURouter v2.1.0-beta Release Notes

> 定位升级：**NVIDIA GPU 高速布线助手** —— 原生联动嘉立创 EDA Pro，纯本地离线运行，零付费墙。
> 发布日期：`2026-12-26` ｜ 数据批次：`final-merged-wave1to6-home-rtx3070-verified`
> 许可协议：**MITNC-1.0 (MIT + NO CLAUDE License)**

## 一、核心亮点

1. **聚焦「高速布线助手」6 大实战工作流**：10 秒快探验布局、布局定稿出初版、删线删孔后快照快速恢复、删局部走线锁人工自动补线、手动放引导过孔引导路径、让工程师聚焦关键路径/电源/反馈区。
2. **6 大核心优势**：纯本地离线隐私安全、NVIDIA GPU 并行加速、接近手工布走线（出厂默认总线平行熨烫）、差分对等长布线、自适应线宽（IPC-2152 1oz/2oz & ΔT 10°C/20°C）、开源免费快速迭代不耗 Token。
3. **3 项独家加分能力**：
   - 嘉立创原生画布点击定位（快探拥堵区与未连清单直跳画布高亮）；
   - 一键导出 ExactDRC 自检交付报告与脱敏诊断；
   - 内置独立 MCP Server（stdio / loopback HTTP JSON-RPC 2.0，支持 Codex CLI, Cursor, Antigravity, Trae, Windsurf, WorkBuddy, Cherry Studio, OpenCode）。
4. **单文件一键安装与在线查更**：发布 `GPURouter-v2.1.0-beta-Setup.exe`，内置 Python 3.12 + CuPy CUDA 12 运行时、中文路径 ASCII 隔离、贴边侧边栏（可收起为细把手）、3 步 `.eext` 导入向导与版本在线检查。
5. **Wave 5/6 高级可选工程能力（默认 OFF，不影响常规中小板高速路径）**：
   - **`GPUROUTER_AUTO_VRAM_GUARD=1`**：8GB / 12GB 显卡大板自动低显存流式护航，仅在预估位片膨胀峰值超剩余显存安全阈值时自动启用分块与主机流式回传（峰值显存池压至 ~3.1 GB，消除大板 CuPy OOM）；
   - **`GPUROUTER_IPC_ADAPTIVE_RELAX=1`**：细间距通道受阻时按轮自动仅对受阻网局部退让线宽（保留无拥塞电源网加粗，不低于板规/客户下限）；RTX 3070 实测 `T6_SAC1_6L_30net` 自适应模式由 `96.97%`（128/132）单轮推回 **`100.00%`（132/132）+ `ExactDRC 0 / 0 / 0`**（76.56 s，205 孔），`M6` 由 `95.56%` 推回 `100.00%` + `0 / 0 / 0`；
   - **`manual_lock` 全链路防丢段校验**：生产链路显式传入 `board=board` 合并 `fixed_tracks` / `fixed_vias` 校验，覆盖原始引擎输出与 SES 重导全链路，锁定段零丢失；并同步修复 `report_export.py` 层名列表兼容。

## 二、100% 满通真板 · 固定 5 行同口径基准

> 仅收录 **100.00% 满通 + ExactDRC 0/0/0** 真板参与正面对比；判定器：`锁定版 exact_drc.py (check_board_drc · Clearance / Dangling / SES Warnings)`。

### M10 真实功放主控板（4 层 · 106 网）（4L / 106 网 / 722 焊盘 / 551 连接）

| 同口径指标 | GPURouter v2.1 (RTX GPU) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | 146.65 s | 60.60 s | 2.64 s 中断 |
| **② 布通率** | 100.00% (551/551) | 100.00% (657/657 脚) | 付费墙拒跑 🔒 |
| **③ 线长 / 拐点** | 5,942.1 mm / 2,742 拐点 | 6,076.8 mm / 1,087 拐点 | — |
| **④ 过孔数** | 634 颗 | 260 颗 | — |
| **⑤ ExactDRC 终审** | 0 / 0 / 0 ✅ | 0 / 0 / 0 ✅ | 免费版超限拒跑 🔒 |

> 竞品原始报错：`Error: design exceeds free version limits (pins=722 nets=106 layers=4), please upgrade to Pro`

### T6 音频子板（6 层 · 30 网）（6L / 30 网 / 232 焊盘 / 132 连接）

| 同口径指标 | GPURouter v2.1 (RTX GPU) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | 42.34 s | 10.30 s | 1.21 s 中断 |
| **② 布通率** | 100.00% (132/132) | 100.00% (161/161 脚) | 付费墙拒跑 🔒 |
| **③ 线长 / 拐点** | 2,149.3 mm / 165 拐点 | 2,185.5 mm / 303 拐点 | — |
| **④ 过孔数** | 205 颗 | 68 颗 | — |
| **⑤ ExactDRC 终审** | 0 / 0 / 0 ✅ | 84 处间距违例 ❌ | 免费版超限拒跑 🔒 |

> 竞品原始报错：`Error: design exceeds free version limits (pins=232 nets=30 layers=6), please upgrade to Pro`

### T3 音频子板（6 层 · 9 网）（6L / 9 网 / 36 焊盘 / 16 连接）

| 同口径指标 | GPURouter v2.1 (RTX GPU) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | 2.03 s | 4.59 s | 0.82 s 中断 |
| **② 布通率** | 100.00% (16/16) | 100.00% (25/25 脚) | 付费墙拒跑 🔒 |
| **③ 线长 / 拐点** | 279.1 mm / 92 拐点 | 279.4 mm / 35 拐点 | — |
| **④ 过孔数** | 8 颗 | 3 颗 | — |
| **⑤ ExactDRC 终审** | 0 / 0 / 0 ✅ | 5 处间距违例 ❌ | 免费版超限拒跑 🔒 |

> 竞品原始报错：`Error: design exceeds free version limits (pins=36 nets=9 layers=6), please upgrade to Pro`

### M2 CyberDuck 多模态开发板（2 层 · 含铺铜原生板）（2L / 25 网 / 141 焊盘 / 56 连接）

| 同口径指标 | GPURouter v2.1 (RTX GPU) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | 8.36 s | 待含铺铜同口径复测 | 待含铺铜同口径复测 |
| **② 布通率** | 100.00% (56/56) | 待含铺铜同口径复测 | 待含铺铜同口径复测 |
| **③ 线长 / 拐点** | 985.2 mm / 359 拐点 | — | — |
| **④ 过孔数** | 65 颗 | — | — |
| **⑤ ExactDRC 终审** | 0 / 0 / 0 ✅ | 待含铺铜同口径复测 | 待含铺铜同口径复测 |

### example_2L（2 层 · 17 网）（2L / 17 网 / 87 焊盘 / 63 连接）

| 同口径指标 | GPURouter v2.1 (RTX GPU) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | 2.13 s | 4.60 s | 2.29 s |
| **② 布通率** | 100.00% (63/63) | 100.00% (79/79 脚) | 100.00% (79/79 脚) |
| **③ 线长 / 拐点** | 543.7 mm / 189 拐点 | 586.1 mm / 79 拐点 | 591.6 mm / 104 拐点 (58% 45/90°) |
| **④ 过孔数** | 0 颗 | 0 颗 | 0 颗 |
| **⑤ ExactDRC 终审** | 0 / 0 / 0 ✅ | 0 / 0 / 0 ✅ | 0 / 0 / 0 ✅ |

## 三、高密复杂板「高速布线助手」工作流展示

- **立创·泰山派 RK3566（8 层 · 397 网 · 565 球 BGA）**：`10.99s` 快探识别首要堵点（`U20 ↔ C79` 溢出 232 次、`U20 ↔ U6` 223 次、`U20 ↔ C18` 182 次），自动扫平 **85.7%** 常规线（`501/753` 任务），过孔 **`1,648` 颗**（较真人 `1,790` 颗少 **7.9%**），`ExactDRC 0 / 0 / 0`，45/90° 角度规范率 **`92.86%`**。

## 四、硬件与软件要求

- Windows 10 / 11（64 位）
- NVIDIA GTX / RTX 独立显卡（驱动 ≥ 525，CUDA 12.x；无 CPU 回退）
- 嘉立创 EDA 专业版（EasyEDA Pro `~3.2.0`）

## 五、开源协议与合规声明

**MITNC-1.0 (MIT + NO CLAUDE License)**：禁止一切 Claude / Anthropic 客户端、模型与代理接入；内置 MCP Server 在握手与工具调用阶段硬拦截（HTTP `403` / JSON-RPC `-32003`）。

## 六、嘉立创大赛公开复跑与真机实证

- 本次公开源码包与主分支同步合入 **19 个已过脱敏门禁的实证包文件**，详见仓库 [`docs/REVIEW_EVIDENCE.md`](https://github.com/hehesiyu123456-cyber/GPURouter/blob/main/docs/REVIEW_EVIDENCE.md)。
- 包含公开 MIT 4 层 QFN-56 基准六维四方对照、N2 拥塞负例实测、嘉立创 EDA Pro 真机回灌与冷重启持久化截图，以及一键复跑脚本 `scripts/reproduce_contest_benchmark.py`。

## 七、三道核心锁定文件校验（SHA-256）

- `gpurouter/drc/exact_drc.py`: `133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16`
- `tests/test_framework_c0.py`: `6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75`
- `gpurouter/core/license_guard.py`: `c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16`

## 八、附件说明与反馈

- **宣传视频说明**：本次先行发布安装包、`.eext` 插件与脱敏源码包；新版高水准宣传片制作审定后将单独补充上传，不阻塞 v2.1.0-beta 使用。
- **问题反馈**：请在桌面侧边栏点击「一键复制脱敏诊断」，前往 [GitHub Issues](https://github.com/hehesiyu123456-cyber/GPURouter/issues/new/choose) 提交。
