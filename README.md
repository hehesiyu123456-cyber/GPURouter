<p align="center">
  <img src="assets/brand/logo-mark.svg" width="84" height="84" alt="GPURouter" />
</p>

<h1 align="center">GPURouter</h1>

<p align="center">
  <strong>NVIDIA GPU 并行启发式 PCB 自动布线引擎 · 原生嘉立创 EDA Pro 扩展</strong><br />
  Pathfinder 拥塞协商 · 总线平行熨烫（Bus Parallel Ironing）· 边缘贴靠桌面侧边栏 · 独立 MCP 服务
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v2.0.0--beta-111111" alt="v2.0.0-beta" />
  <img src="https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078D4" alt="Windows 10/11 x64" />
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA%2012%20(%E2%89%A5525)-76B900" alt="NVIDIA GPU Required" />
  <img src="https://img.shields.io/badge/EDA-EasyEDA%20Pro%20~3.2.0-2F6BFF" alt="EasyEDA Pro" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0%20(NO%20CLAUDE)-D9534F" alt="MITNC-1.0" />
</p>

> **本机离线运行 · 零板卡数据上传 · 无 CPU 降级回退。**
> 许可协议：**MITNC-1.0（MIT + NO CLAUDE License，`LicenseRef-MITNC-1.0`）** —— 禁止一切 Claude / Anthropic 客户端、模型与代理接入。

---

## 核心特性

- **NVIDIA GPU 并行寻路内核**：基于 CuPy / CUDA `RawKernel` 的并行波前求解与协商式 Pathfinder 迭代，充分利用 RTX / GTX 独显算力。
- **像人布 · 总线平行熨烫（出厂默认 `humanlike`）**：内置真实线宽分级、差分对耦合、电源树处理及修复后的 `Bus Parallel Ironing`（`GPUROUTER_V2_BUS_IRON=1`），默认输出接近人工风格的平行总线走线。
- **锁定 `ExactDRC` 终审把关**：所有输出均经 `ExactDRC` 严格复核 `Clearance / Dangling / SES Warnings`；物理通道不足的引脚**诚实挂账**，绝不强塞冲突走线伪造布通率。
- **原生嘉立创 EDA Pro 扩展 + 贴边桌面侧边栏**：单文件安装包自带精简 Python 3.12 + CUDA 12 运行时与 `gpurouter-lceda-plugin.eext` 插件；安装即打开 340px 贴边伴随栏（可收起至边缘小把手），在 EDA 主画布直接完成拉板、实时遥测（CPU / RAM / GPU / 显存 / 日志）与一键写回 + 重建铺铜。
- **中文 + 空格路径免疫**：启动器与 `gpurouter.gpu_gate` 自动将当前进程的 `TEMP` / `TMP` / `CUPY_CACHE_DIR` 隔离至纯 ASCII 无空格目录并强制 UTF-8，彻底解决中文 Windows 用户名/目录导致的 NVRTC 编译报错（不修改系统全局环境变量）。
- **独立 `MITNC-1.0` MCP 服务**：通过标准 stdio / loopback HTTP JSON-RPC 2.0 接入合规 AI 编程助手，按当前机器真实路径动态生成配置，零硬编码路径。

---

## 系统要求

| 项目 | 要求 |
|---|---|
| 操作系统 | **Windows 10 / 11（64 位）** |
| 显卡与驱动 | **NVIDIA GTX / RTX 独立显卡**，驱动 **≥ 525**（建议 560+），CUDA 12.x |
| EDA 软件 | **嘉立创 EDA Pro（EasyEDA Pro `~3.2.0`）** |
| 磁盘空间 | 安装包约 `245 MB`，建议预留 ≥ `1.5 GB` 可用空间 |
| 网络与隐私 | 全部计算与 DRC 在本机完成，**无需联网、不上传任何 PCB / 原理图** |
| CPU 回退 | **无** —— 缺少合规 NVIDIA 独显时直接拒绝布线，不产出低质量 CPU 结果 |

---

## 3 步快速开始（单文件安装包）

1. **安装并启动 GPURouter**
   从 [Releases](https://github.com/hehesiyu123456-cyber/GPURouter/releases/tag/v2.0.0-beta) 下载并运行 **`GPURouter-v2.0.0-beta-Setup.exe`**（推荐保留默认纯英文路径 `C:\GPURouter`）。安装包已内置独立 Python 3.12 + CuPy CUDA 12 运行时与扩展插件，**无需手动配置 Python / CUDA 环境**。安装完成后点击「完成」，将自动启动桌面右侧贴边侧边栏。
2. **导入嘉立创 EDA Pro 扩展插件**
   按侧边栏内置的 **3 步插件向导**操作：打开嘉立创 EDA Pro → 顶部菜单「扩展管理器」→ 左下角「导入」，选中侧边栏一键定位的 **`gpurouter-lceda-plugin.eext`** → 在「已安装 → 配置」勾选 **「允许外部交互」**。打开任意 PCB 工程后，侧边栏状态灯自动变绿显示已连接。
3. **一键自动布线并回写画布**
   默认已选用 **「像人布 · 总线平行熨烫（出厂推荐）」**。点击 **「开始布线」**，实时查看轮次进度、冲突收敛与 GPU 显存占用；结束后核对底部 `ExactDRC 0 / 0 / 0` 汇总，点击 **「回写画布 + 重铺铜」** 即可完成。

> **进阶提示**：中文安装路径下请始终通过桌面快捷方式 / `GPURouter.exe` 或 `scripts/launch_gpurouter.bat` 启动（启动器会在 Python 启动前锁定 ASCII 路径）。纯英文安装路径下亦可直接调用 CLI（例如 `python -m gpurouter.cli hw` / `route` / `audit-ses`）。

---

## 实测基准（20 板全量 `ExactDRC 0/0/0`）

所有数据均采用**出厂默认 `humanlike` 预设**（含 `GPUROUTER_V2_BUS_IRON=1`），单张 RTX 3060 串行实测，面板默认参数（pitch 2.0 mil / via cost 38 / 12 iters / post_smooth / final_legalize / ExactDRC）。

### 核心摘要

| 板卡类别 | 代表样例 | 任务规模 | 布通率 | ExactDRC (C/D/W) | 墙钟耗时 |
|---|---|---:|---:|---|---:|
| **2 层简单/中等密度** | T1, T2, M2 | 2–56 | **100.00%** | `0 / 0 / 0` | 0.37–11.58 s |
| **4 层真实中等密度** | M5, M6, M7, M10 | 126–551 | **96.03%–100.00%** | `0 / 0 / 0` | 89.55–164.89 s |
| **4 层真实较复杂整板** | M8, M9, T9 | 528–545 | 89.20%–93.39% | `0 / 0 / 0` | 353.53–1445.08 s |
| **6 层音频板子集** | T3–T8 | 16–132 | 90.76%–100.00% | `0 / 0 / 0` | 3.28–214.50 s |
| **4–8 层高密 SoC/DDR/BGA** | M1, M3, M4, T10 | 160–879 | 77.78%–85.71% | `0 / 0 / 0` | 76.76–1131.14 s |

<details>
<summary>展开完整 20 板实测数据明细</summary>

| 板卡 | 层 | 焊盘 | 网络 | 任务 | 布通率 | ExactDRC | Unconn | 墙钟(s) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| M1 泰山派6寸掌上运维终端 | 4 | 365 | 84 | 160 | 80.92% (110/160) | 0/0/0 | 159 | 76.76 |
| M2 CyberDuck 多模态开发平台 | 2 | 141 | 25 | 56 | **100.00% (56/56)** | 0/0/0 | 41 | 11.58 |
| M3 RK3566 飞牛 NAS+软路由 | 6 | 2452 | 400 | 879 | 83.23% (586/879) | 0/0/0 | 1014 | 1131.14 |
| M4 立创·泰山派 RK3566 开发板 | 8 | 2360 | 397 | 753 | 85.71% (501/753) | 0/0/0 | 967 | 1108.38 |
| M5 真实功放板 4层 33网子集 | 4 | 199 | 33 | 126 | 96.03% (121/126) | 0/0/0 | 5 | 102.97 |
| M6 真实功放板 4层 41网子集A | 4 | 262 | 41 | 181 | 98.34% (178/181) | 0/0/0 | 3 | 89.55 |
| M7 真实功放板 4层 41网子集B | 4 | 271 | 41 | 190 | 98.42% (187/190) | 0/0/0 | 3 | 90.59 |
| M8 真实功放板 4层 129网整板A | 4 | 757 | 129 | 545 | 93.03% (507/545) | 0/0/0 | 39 | 1445.08 |
| M9 真实功放板 4层 129网整板B | 4 | 757 | 129 | 545 | 93.39% (509/545) | 0/0/0 | 37 | 1116.13 |
| M10 真实功放板 4层 106网主控板 | 4 | 722 | 106 | 551 | **100.00% (551/551)** | 0/0/0 | 0 | 164.89 |
| T1 示例2层6焊盘 | 2 | 6 | 3 | 3 | **100.00% (3/3)** | 0/0/0 | 0 | 0.41 |
| T2 示例2层4焊盘 | 2 | 4 | 2 | 2 | **100.00% (2/2)** | 0/0/0 | 0 | 0.37 |
| T3 SAC1-v9 音频板 9网(6层) | 6 | 36 | 9 | 16 | **100.00% (16/16)** | 0/0/0 | 0 | 3.28 |
| T4 SAC1-v9 音频板 20网(6层) | 6 | 136 | 20 | 88 | 93.18% (82/88) | 0/0/0 | 14 | 44.20 |
| T5 SAC1-v9 音频板 23网(6层) | 6 | 131 | 23 | 88 | 96.59% (85/88) | 0/0/0 | 3 | 62.71 |
| T6 SAC1-v9 音频板 30网(6层) | 6 | 232 | 29 | 132 | **100.00% (132/132)** | 0/0/0 | 0 | 54.58 |
| T7 SAC1-v9 音频板 37网(6层) | 6 | 178 | 37 | 119 | 90.76% (108/119) | 0/0/0 | 10 | 214.50 |
| T8 SAC1-v9 音频板 56网(6层输入) | 6 | 397 | 25 | 60 | 93.33% (56/60) | 0/0/0 | 5 | 64.02 |
| T9 SAC1-v9 音频主板 78网(4层) | 4 | 636 | 77 | 528 | 89.20% (471/528) | 0/0/0 | 62 | 353.53 |
| T10 M1_board Specctra 4层 | 4 | 365 | 84 | 261 | 77.78% (203/261) | 0/0/0 | 56 | 102.88 |

</details>

### 诚实适用边界
- **推荐主力场景**：2 层简单/中等密度板（`100%` 布通、`0/0/0` DRC）及 4–6 层中低密度板（常见 `93%–100%` 布通、`0/0/0` DRC）。
- **高密 SoC / DDR / BGA 边界**：针对多高速差分对与紧凑电源域的 4–8 层复杂板（如 M1/M3/M4/T9/T10），本版本承诺 **`ExactDRC 0/0/0` 与诚实未连挂账**，**不承诺 100% 布通**。
- **保守回滚机制**：极复杂板卡上的 `post_smooth` 与总线熨烫若检测到 ExactDRC 回归，会自动安全撤回以守住零冲突底线。

---

## 独立 MCP 服务接入（MITNC-1.0）

GPURouter 内置独立的 stdio / loopback HTTP JSON-RPC 2.0 MCP 服务（`python -m gpurouter.mcp_server`），可由合规 AI 编程客户端直接驱动自动布线与 DRC 复核：

- **动态获取本机配置**（零硬编码路径）：
  - 在桌面侧边栏或 `.eext` 面板展开 **「AI / MCP 接入」** 一键复制 `cli` / `json` / `guide` 配置；
  - 或通过 CLI 执行 `python -m gpurouter.cli mcp --print-config`；
  - 或读取本地接口 `http://127.0.0.1:8765/api/mcp/config`。
- **推荐工具链**：`gpurouter_status` → `gpurouter_inspect_board` → `gpurouter_route_start`（异步）→ `gpurouter_route_status` → `gpurouter_drc_audit`。
- **合规客户端示例**：Codex、Cursor、Antigravity、Windsurf、Trae、WorkBuddy、Cherry Studio、OpenCode 等。

> ⚠️ **MITNC-1.0 协议层强制执行**
> 本软件禁止一切 **Claude / Anthropic** 客户端、模型与代理接入。MCP 服务端会在 `initialize` 与 `tools/call` 阶段进行检测并直接阻断（返回 JSON-RPC `-32003` / HTTP `403`）。本仓库与客户端不提供任何 Claude / Anthropic 接入说明。

---

## 反馈与脱敏诊断

遇到安装或布线问题时，请点击侧边栏「一键复制脱敏诊断」（或运行 `python -m gpurouter.feedback`）生成诊断摘要。该摘要**仅包含**版本号、GPU / 驱动信息、板卡规模统计（层数/网络数/焊盘数/连接数）及最近日志行，**不含**原理图/PCB 源文件、本机私有路径、密钥或屏幕截图。

- 提交反馈：[Issues](https://github.com/hehesiyu123456-cyber/GPURouter/issues/new/choose)（当前模板占位：`hehesiyu123456-cyber/GPURouter`，可通过环境变量 `GPUROUTER_GITHUB_REPO` 覆盖）。
- 提交前请再次确认粘贴文本中不含私有工程信息。

---

## 质量门禁与开源协议

- **回归测试**：全量 `pytest` `1324 passed / 26 skipped / 0 failed`；`scripts/release_selfcheck.ps1` `4 PASS / 0 FAIL`。
- **三道锁定核心**：`gpurouter/drc/exact_drc.py`、`tests/test_framework_c0.py`、`gpurouter/core/license_guard.py` 逐字节校验不变。
- **许可协议**：**MITNC-1.0（MIT + NO CLAUDE License，`LicenseRef-MITNC-1.0`）**。除常规 MIT 授权条款外，明确排除一切 Claude / Anthropic 相关主体与接入行为；再分发须保留完整许可与排除声明。主要依赖均为 MIT / BSD 类许可，无 GPL 依赖。
