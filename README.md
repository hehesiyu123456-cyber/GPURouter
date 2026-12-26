<p align="center">
  <img src="assets/brand/logo-mark.svg" width="84" height="84" alt="GPURouter" />
</p>

<h1 align="center">GPURouter v2.1.0-beta</h1>

<p align="center">
  <strong>不是替代你的黑盒，是你的 NVIDIA GPU 高速布线助手</strong><br />
  原生联动嘉立创 EDA 专业版 · 纯本地离线零上传 · ExactDRC 0/0/0 终审 · 开源免费零付费墙
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v2.1.0--beta-111111" alt="v2.1.0-beta" />
  <img src="https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078D4" alt="Windows 10/11 x64" />
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA%2012%20(%E2%89%A5525)-76B900" alt="NVIDIA GPU" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0%20(NO%20CLAUDE)-D9534F" alt="MITNC-1.0" />
</p>

> **纯本地离线运行 · 零板卡数据上传 · 零付费墙 · 无 CPU 回退。**
> 许可协议：**MITNC-1.0 (MIT + NO CLAUDE License)** —— 禁止一切 Claude / Anthropic 客户端、模型与代理接入。

---

## 6 大核心优势

- **纯本地离线 · 隐私安全**（`零上传`）：全部计算与 ExactDRC 终审均在本机 NVIDIA GPU 完成，不联网、不上传任何原理图或 PCB，商业项目核心设计绝不出门。
- **NVIDIA GPU 并行加速**（`CUDA 12`）：基于 CuPy / CUDA RawKernel 并行波前与 Pathfinder 协商迭代，秒级快探、十秒至数分钟扫平整板常规连接。
- **接近手工布走线**（`默认开启`）：出厂默认启用「像人布 · 总线平行熨烫」，自动拉直平行总线、削减碎折角与冗余线段，45/90° 走线更工整易读。
- **差分对等长布线**（`高速耦合`）：内置差分对识别与耦合优先策略，辅助高速信号控制间距与长度偏斜，减少后续人工返工。
- **自适应线宽分级**（`IPC-2152`）：按 1oz/2oz 铜厚与 ΔT 10°C/20°C 温升模型自动生成载流线宽建议，电源主干更粗、信号通道更合理。
- **快速迭代 · 开源零付费墙**（`不耗 Token`）：MITNC-1.0 开源免费，无层数/焊盘付费墙锁死，本地无限次试错重布不消耗一分钱 API Token。

## 3 项独家加分能力

- **嘉立创原生画布点击定位**：快探报告与未连挂账列表支持点击直跳嘉立创 EDA Pro 画布高亮定位，堵在哪颗芯片之间一眼看到。
- **一键导出 DRC 自检交付报告**：自动汇总 ExactDRC（Clearance / Dangling / SES Warnings）与脱敏运行诊断，方便评审归档与 Issue 反馈。
- **内置独立 MCP Server**：支持标准 stdio / loopback HTTP JSON-RPC 2.0 一键接入非 Claude 合规工具（Codex、Cursor、Antigravity、Trae、Windsurf、WorkBuddy、OpenCode）。

---

## 「高速布线助手」6 大实战工作流

> 理念：**工程师管布局、关键路径、电源环路与反馈区；GPU 管快速尝试、常规连接、快照恢复与快速重布。**

| 步骤 | 场景 | 定位 | 价值 |
| --- | --- | --- | --- |
| `01` | **10 秒快探验布局** | 布局体检 | 摆完元器件先跑 10 秒快探，直接标出最堵的芯片通道（如 U20 ↔ C79 / U6），不盲目等半小时才发现走不通。 |
| `02` | **布局定稿出初版** | 整板开局 | 布局定稿后一键交给 GPU 扫平绝大部分常规走线，快速产出 ExactDRC 0/0/0 的可审阅初版铜皮。 |
| `03` | **删线删孔后快速恢复** | 快照兜底 | 大胆尝试改版与大面积拆线拆孔，基于回写快照秒级回退恢复，降低试错心理负担。 |
| `04` | **删局部走线 · 锁人工自动补线** | 人机协同 | 手动删掉不满意的局部线束，勾选保留已有人工走线，让 GPU 绕开已锁铜皮只重补空白连接。 |
| `05` | **手动放引导过孔 · 引导路径** | 意图注入 | 只需在关键转弯或换层位置打下几个引导过孔，GPU 自动顺着工程师指定的通道意图完成连线。 |
| `06` | **工程师专注核心关键区** | 价值聚焦 | 把精力留在电源环路、模拟反馈、高速敏感区与拓扑美感上；把重复尝试、连接与重布交给 GPU。 |

---

## 100% 满通真板 · 固定 5 行同口径三方实测

> 正面对比组**只收录 GPURouter 100.00% 满通 + ExactDRC 0/0/0 的真板**，全表严格锁死 5 行同口径。
> 判定器：`锁定版 exact_drc.py (check_board_drc · Clearance / Dangling / SES Warnings)`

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

### 8 层高密 BGA 助手工作流展示（不作未满通对拼）

- **立创·泰山派 RK3566（8 层 · 397 网 · 565 球 BGA）**：`10.99s` 快探直指 `U20 ↔ C79`（溢出 232 次）/ `U20 ↔ U6`（223 次）/ `U20 ↔ C18`（182 次），一键跳转嘉立创 EDA 画布定位；随后自动扫平 **85.7%** 常规线（`501/753` 任务），过孔 **`1,648` 颗**（较真人 `1,790` 颗少 **7.9%**），`ExactDRC 0 / 0 / 0`，再由工程师锁线精修收尾。

---

## 3 步极速上手（单文件安装包）

1. 下载并运行 **`GPURouter-v2.1.0-beta-Setup.exe`**（243.81 MB，[Releases](https://github.com/hehesiyu123456-cyber/GPURouter/releases)），内置 Python 3.12 + CUDA 12 运行时与中文路径隔离，免解压免配环境。
2. 按侧边栏内置 3 步向导，将 **`gpurouter-lceda-plugin-v2.1.0-beta.eext`** 导入嘉立创 EDA Pro「扩展管理器 → 导入」，并勾选 **「允许外部交互」**。
3. 先点 **「10 秒快探」** 检查拥堵热点，再一键布线、核对 **`ExactDRC 0/0/0`** 并回写画布重铺铜；支持侧边栏在线检查更新与一键导出自检报告。

---

## 独立 MCP Server（非 Claude 合规工具）

内置 stdio / loopback HTTP JSON-RPC 2.0 MCP 服务，动态生成本机配置（零硬编码路径），支持：
`Codex CLI`, `Cursor`, `Antigravity`, `Trae`, `Windsurf`, `WorkBuddy`, `Cherry Studio`, `OpenCode`。

> ⚠️ **MITNC-1.0 强制声明**：禁止一切 Claude / Anthropic 客户端、模型与代理接入，MCP 服务端硬拦截并返回 HTTP `403` / JSON-RPC `-32003`。本仓库不提供任何 Claude / Anthropic 接入说明。

---

## 嘉立创大赛公开复跑与真机实证

本仓库内置完整的 **19 文件公开复跑实证包**（MIT 开源 4L QFN-56 基准、N2 拥塞负例、嘉立创 EDA Pro 真机回灌与冷重启持久化截图、一键复跑脚本），详见：

- 实证总报告：[`docs/REVIEW_EVIDENCE.md`](docs/REVIEW_EVIDENCE.md)
- 4L QFN-56 基准与出处声明：[`benchmarks/public_4l_qfn/SOURCE_AND_LICENSE.md`](benchmarks/public_4l_qfn/SOURCE_AND_LICENSE.md)
- 拥塞负例实测：[`benchmarks/congestion_negative/n2_congestion_results.json`](benchmarks/congestion_negative/n2_congestion_results.json)
- 一键复跑脚本：`python scripts/reproduce_contest_benchmark.py --help`

---

## 反馈与许可

- 问题反馈：[GitHub Issues](https://github.com/hehesiyu123456-cyber/GPURouter/issues/new/choose)（侧边栏一键复制脱敏诊断）
- 开源协议：**MITNC-1.0 (MIT + NO CLAUDE License)**
