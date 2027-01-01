<p align="center">
  <img src="assets/brand/logo-mark.svg" width="84" height="84" alt="GPURouter" />
</p>

<h1 align="center">GPURouter v2.4.2</h1>

<p align="center">
  <strong>不是替代你的黑盒，是你的 NVIDIA GPU + Rust 高速布线助手</strong><br />
  纯 Rust 零依赖单文件架构 · 5.03 MiB 安装包（较 v2.4.0 缩小约 50 倍） · 手绘引导线走廊布线 · 嘉立创铺铜避让与局部改线 · 开源免费零付费墙
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v2.4.2-111111" alt="v2.4.2" />
  <img src="https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078D4" alt="Windows 10/11 x64" />
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA%2012%20(%E2%89%A5525)-76B900" alt="NVIDIA GPU" />
  <img src="https://img.shields.io/badge/runtime-Pure%20Rust%20Zero--Dependency-F74C00" alt="Pure Rust" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0%20(NO%20CLAUDE)-D9534F" alt="MITNC-1.0" />
</p>

> **纯本地离线运行 · 零板卡数据上传 · 零付费墙 · 无 CPU 回退。**
> 许可协议：**MITNC-1.0 (MIT + NO CLAUDE License)**，版权归 **苏宿工业园区焰光戟工业设计工作室** —— 禁止一切 Claude / Anthropic 客户端、模型与代理接入。

---

## v2.4.2 Release 下载

正式版资产见 [**v2.4.2 Release**](https://github.com/hehesiyu123456-cyber/GPURouter/releases/tag/v2.4.2)：

| 文件 | 说明 | 大小 |
|---|---|---:|
| `GPURouter-v2.4.2-Setup.exe` | Windows x64 纯 Rust 零依赖独立安装包 | 5,271,490 B（5.03 MiB） |
| `gpurouter.exe` | 纯 Rust 单文件可执行体 | 2,984,960 B |
| `gpurouter-lceda-plugin-v2.4.2.eext` | 嘉立创 EDA Pro (`~3.2.0`) 原生扩展插件包 | 2,297,064 B |
| `gpurouter-v2.4.2-public-src.tar.gz` | 公开脱敏源码包（MITNC-1.0） | 2,839,148 B |
| `SHA256SUMS.txt` | 全量 SHA-256 校验清单 | `sha256sum -c SHA256SUMS.txt` |

---

## v2.4.2（GA）核心升级

1. **纯 Rust 零依赖架构 · 5.03 MiB Setup.exe（缩小约 50 倍）**：
   - 彻底移除捆绑 Python 3.12 / CuPy CUDA 12 / 37 个 `.pyd` / WebView 运行时依赖，安装包由 v2.4.0 的 `245.89 MiB` 降至 `5.03 MiB`；
   - 零外部 Rust crate，静态 PE 依赖仅 Windows 系统 DLL，NVIDIA `nvcuda.dll` / `nvml.dll` 按需动态加载；免疫 Python 路径与中文用户名 / 中文路径问题，冷启动更快、显存 RAII 零残留。
2. **手绘引导线走廊布线**：
   - 在嘉立创 EDA Pro 画布上手绘引导线定义布线走廊，引擎沿用户指定走廊收敛，兼顾关键网络的走线意图与整机布通率；
   - 保持 45/90° 工整走线与「像人布 · 总线平行熨烫」默认策略，减少人工返工。
3. **嘉立创铺铜避让与局部改线**：
   - 布线与局部改线阶段识别已有铺铜 / 锁定铜皮，执行铺铜避让与局部重布，避免破坏既有铜区；
   - 与嘉立创 EDA Pro 原生 `.dsn` / `.ses` 回灌链路联动，支持对局部问题线段做定向重算而不必整板重跑。
4. **未登录打包反馈 + GitHub OAuth Device Flow 一键提 Issue**：
   - 未登录状态即可在本地打包脱敏诊断反馈 zip（零板卡敏感数据上传），便于离线留存与手工转交；
   - 软件内集成 GitHub OAuth Device Flow（公开 Client ID `Ov23lihL4dUxN8vyvncu`，不内嵌 Client Secret），授权后可从桌面侧边栏一键提交脱敏诊断到 GitHub Issue。
5. **GA14 16/16 零回归**：GA14 回归组 `16/16` 全部布通、零回归，ExactDRC 终审 `0/0/0`；19 个大赛公开复跑实证文件在主分支逐字节完整保留。

---

## 6 大核心优势

- **纯本地离线 · 隐私安全**（`零上传`）：全部布线计算与 ExactDRC 终审均在本机完成，不联网、不上传任何原理图或 PCB，商业项目核心设计绝不出门。
- **NVIDIA GPU + Rust 双擎加速**：GPU 并行波前与 PathFinder 协商迭代，叠加 Rust ExactDRC 终审，实测多层板 DRC `10×–31×` 加速，整板提速显著。
- **接近手工布走线**（`默认开启`）：出厂默认启用「像人布 · 总线平行熨烫」，自动拉直平行总线、削减碎折角与冗余线段，45/90° 走线更工整易读。
- **差分对等长布线**（`高速耦合`）：内置差分对识别与耦合优先策略，辅助高速信号控制间距与长度偏斜，减少后续人工返工。
- **自适应线宽分级**（`IPC-2152`）：按 1oz/2oz 铜厚与 ΔT 10°C/20°C 温升模型自动生成载流线宽建议，电源主干更粗、信号通道更合理。
- **快速迭代 · 开源零付费墙**（`不耗 Token`）：MITNC-1.0 开源免费，无层数/焊盘付费墙锁死，本地无限次试错重布不消耗一分钱 API Token。

## 3 项独家加分能力

- **嘉立创原生画布点击定位**：快探报告与未连挂账列表支持点击直跳嘉立创 EDA Pro 画布高亮定位，堵在哪颗芯片之间一眼看到。
- **一键导出 DRC 自检交付报告**：自动汇总 ExactDRC（Clearance / Dangling / SES Warnings）与脱敏运行诊断，方便评审归档与 Issue 反馈。
- **内置独立 MCP Server**：支持标准 stdio / loopback HTTP JSON-RPC 2.0 一键接入非 Claude 合规工具（`Codex CLI`, `Cursor`, `Antigravity`, `Trae`, `Windsurf`, `WorkBuddy`, `Cherry Studio`, `OpenCode`）；MITNC-1.0 硬拦截 Claude / Anthropic 客户端并返回 HTTP `403` / JSON-RPC `-32003`。

---

## 「高速布线助手」6 大实战工作流

> 理念：**工程师管布局、关键路径、电源环路与反馈区；GPU 管快速尝试、常规连接、快照恢复与快速重布。**

| 步骤 | 场景 | 定位 | 价值 |
| --- | --- | --- | --- |
| `01` | **10 秒快探验布局** | 布局体检 | 摆完元器件先跑 10 秒快探，直接标出最堵的芯片通道，不盲目等半小时才发现走不通。 |
| `02` | **布局定稿出初版** | 整板开局 | 布局定稿后一键交给 GPU 扫平绝大部分常规走线，快速产出 `ExactDRC 0/0/0` 的可审阅初版铜皮。 |
| `03` | **删线删孔后快速恢复** | 快照兜底 | 大胆尝试改版与大面积拆线拆孔，基于回写快照秒级回退恢复，降低试错心理负担。 |
| `04` | **删局部走线 · 锁人工自动补线** | 人机协同 | 手动删掉不满意的局部线束，勾选保留已有人工走线，让 GPU 绕开已锁铜皮只重补空白连接。 |
| `05` | **手绘引导线 / 引导过孔 · 引导路径** | 意图注入 | 在关键转弯或换层位置手绘走廊或打下引导过孔，GPU 自动顺着工程师指定的通道意图完成连线。 |
| `06` | **工程师专注核心关键区** | 价值聚焦 | 把精力留在电源环路、模拟反馈、高速敏感区与拓扑美感上；把重复尝试、连接与重布交给 GPU。 |

---

## 100% 满通真板 · 固定 5 行同口径基准对比

> 正面对比组**只收录 GPURouter 100.00% 满通 + ExactDRC 0/0/0 的真板**，全表严格锁死 5 行同口径。
> 判定器：`锁定版 exact_drc.py (check_board_drc · Clearance / Dangling / SES Warnings)`

### M10 真实功放主控板（4 层 · 106 网 / 722 焊盘 / 551 连接）

| 同口径指标 | GPURouter v2.4.0 (RTX GPU + Rust) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | **74.15 s**（v2.1: 146.65 s，提速 1.98×） | 60.60 s | 2.64 s 中断 |
| **② 布通率** | **100.00% (551/551)** | 100.00% (657/657 脚) | 付费墙拒跑 |
| **③ 45/90° / 线长 / 拐点** | `deg45 = 92.09%`（`38/38` 差分对洁净） | 6,076.8 mm / 1,087 拐点 | — |
| **④ 过孔数** | 634 颗 | 260 颗 | — |
| **⑤ ExactDRC 终审** | **0 / 0 / 0**（Rust DRC `109/109` 零回退） | 0 / 0 / 0 | 免费版超限拒跑 |

### T6 音频子板（6 层 · 30 网 / 232 焊盘 / 132 连接）

| 同口径指标 | GPURouter v2.4.0 (RTX GPU + Rust) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | **16.60 s**（v2.1: 42.34 s，提速 2.55×） | 10.30 s | 1.21 s 中断 |
| **② 布通率** | **100.00% (132/132)** | 100.00% (161/161 脚) | 付费墙拒跑 |
| **③ 线长 / 拐点** | 2,149.3 mm / 165 拐点（v2.1 基线） | 2,185.5 mm / 303 拐点 | — |
| **④ 过孔数** | 196 颗（v2.4-beta 同 SES；v2.1: 205 颗） | 68 颗 | — |
| **⑤ ExactDRC 终审** | **0 / 0 / 0**（Rust DRC `11/11` 零回退，`rs_ms=280.92`） | 84 处间距违例 | 免费版超限拒跑 |

### M2 CyberDuck 多模态开发板（2 层 · 25 网 / 141 焊盘 / 56 连接）

| 同口径指标 | GPURouter v2.4.0 (RTX GPU + Rust) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | **4.12 s**（v2.1: 8.36 s，提速 2.03×） | 待含铺铜同口径复测 | 待含铺铜同口径复测 |
| **② 布通率** | **100.00% (56/56)** | 待含铺铜同口径复测 | 待含铺铜同口径复测 |
| **③ 线长 / 拐点** | 985.2 mm / 359 拐点（v2.1 含铺铜基线） | — | — |
| **④ 过孔数** | 66 颗（v2.4-beta 同 SES；v2.1: 65 颗） | — | — |
| **⑤ ExactDRC 终审** | **0 / 0 / 0**（含铺铜原生板；Rust DRC `6/6` 零回退，`rs_ms=78.4`） | 待含铺铜同口径复测 | 待含铺铜同口径复测 |

### T3 音频子板（6 层 · 9 网 / 36 焊盘 / 16 连接 — v2.1 锁定同口径基准）

| 同口径指标 | GPURouter v2.1 (RTX GPU) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | 2.03 s | 4.59 s | 0.82 s 中断 |
| **② 布通率** | 100.00% (16/16) | 100.00% (25/25 脚) | 付费墙拒跑 |
| **③ 线长 / 拐点** | 279.1 mm / 92 拐点 | 279.4 mm / 35 拐点 | — |
| **④ 过孔数** | 8 颗 | 3 颗 | — |
| **⑤ ExactDRC 终审** | 0 / 0 / 0 | 5 处间距违例 | 免费版超限拒跑 |

### example_2L（2 层 · 17 网 / 87 焊盘 / 63 连接 — v2.1 锁定同口径基准）

| 同口径指标 | GPURouter v2.1 (RTX GPU) | FreeRouting v2.6.0 (CPU) | PCB AutoRouter v1.4807 |
| --- | --- | --- | --- |
| **① 耗时** | 2.13 s | 4.60 s | 2.29 s |
| **② 布通率** | 100.00% (63/63) | 100.00% (79/79 脚) | 100.00% (79/79 脚) |
| **③ 线长 / 拐点** | 543.7 mm / 189 拐点 | 586.1 mm / 79 拐点 | 591.6 mm / 104 拐点 (58% 45/90°) |
| **④ 过孔数** | 0 颗 | 0 颗 | 0 颗 |
| **⑤ ExactDRC 终审** | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

---

## 高密板助手与极限压力验证（不含竞品对拼）

- **M1（4L · v2.4.0 GA Shadow）**：`58.27 s`，实时 Rust DRC **`18/18` 零回退**，实时加速 **`11.201×`**（`3472.62 → 310.02 ms`），独立 SES Shadow **`19.91×`**，`clearance=0 / dangling=0`，SES 与基线逐字节一致。
- **M3（6L · v2.4.0 GA）**：`617.08 s`，实时 Rust DRC **`56/56` 零回退**，独立 SES Shadow **`16.96×`**，`906` 孔，`deg45=94.75%`，`clearance=0 / dangling=0`，SES 与基线逐字节一致。
- **M4（8L · Arm B v2）**：`475.37 s`，实时 Rust DRC `14/14` 零回退，独立 SES Shadow **`10.47×`**，`1,773` 孔，`deg45=93.44%`，`clearance=0 / dangling=0`。
- **M8（4L）**：`997.46 s`，独立 SES Shadow **`16.98×`**，`322` 孔，`deg45=95.71%`，`clearance=0 / dangling=0`。
- **M9（4L · 低显存档位 `LOW_VRAM5`）**：`192.64 s`，实时 Rust DRC `9/9` 零回退，独立 SES Shadow **`13.25×`**，`486` 孔，`deg45=89.74%`，零 OOM，`clearance=0 / dangling=0`。
- **10L Stress（M4 衍生 10 层压力板）**：`552.22 s`，实时 Rust DRC `15/15` 零回退，独立 SES Shadow **`11.54×`**，`1,786` 孔，`deg45=93.54%`，`clearance=0 / dangling=0`。
- **15 组 `10L / 16L / 32L` Rust ExactDRC 合成回归**：`15/15` 组实现 `FN=0 / FP=0 / geoFN=0 / geoFP=0`；`1×` 名义规则 `3/3` 逐行零误差匹配（`10L 11.03×`、`16L 13.16×`、`32L 16.76×`）。

---

## 3 步极速上手（5.03 MiB 纯 Rust 安装包）

1. 下载并运行 v2.4.2 的 **`GPURouter-v2.4.2-Setup.exe`**（5.03 MiB，[v2.4.2 Release](https://github.com/hehesiyu123456-cyber/GPURouter/releases/tag/v2.4.2)），零 Python / 零 CuPy / 零外部运行时，免解压免配环境。
2. 按侧边栏内置 3 步向导，将 **`gpurouter-lceda-plugin-v2.4.2.eext`** 导入嘉立创 EDA Pro「扩展管理器 → 导入」，并勾选 **「允许外部交互」**。
3. 先点 **「10 秒快探」** 检查拥堵热点，再用手绘引导线指定关键走廊、一键布线、核对 **`ExactDRC 0/0/0`** 并回写画布重铺铜；需要局部调整时使用铺铜避让与局部改线，支持侧边栏在线检查更新、导出自检报告、未登录打包本地反馈 zip 及 GitHub OAuth Device Flow 一键提 Issue。

### 硬件与软件要求

- **操作系统**：Windows 10 / 11（64 位）
- **显卡**：NVIDIA GTX / RTX 独立显卡（驱动 ≥ 525，CUDA 12.x；无 CPU 回退）
- **EDA**：嘉立创 EDA 专业版（EasyEDA Pro `~3.2.0`，需开启 **「允许外部交互」**）

---

## 独立 MCP Server（非 Claude 合规工具）

内置 stdio / loopback HTTP JSON-RPC 2.0 MCP 服务，动态生成本机配置（零硬编码路径），支持：
`Codex CLI`, `Cursor`, `Antigravity`, `Trae`, `Windsurf`, `WorkBuddy`, `Cherry Studio`, `OpenCode`。

> **MITNC-1.0 强制声明**：禁止一切 Claude / Anthropic 客户端、模型与代理接入，MCP 服务端硬拦截并返回 HTTP `403` / JSON-RPC `-32003`。本仓库不提供任何 Claude / Anthropic 接入说明。

---

## 嘉立创大赛公开复跑与真机实证（19 个文件逐字节保留）

详见实证总报告 [`docs/REVIEW_EVIDENCE.md`](docs/REVIEW_EVIDENCE.md)。19 个已过脱敏门禁的大赛公开复跑实证文件全部保留在原路径，链接不断：

- [`docs/REVIEW_EVIDENCE.md`](docs/REVIEW_EVIDENCE.md)
- [`benchmarks/public_4l_qfn/SOURCE_AND_LICENSE.md`](benchmarks/public_4l_qfn/SOURCE_AND_LICENSE.md)
- [`benchmarks/public_4l_qfn/gpurouter_routed.ses`](benchmarks/public_4l_qfn/gpurouter_routed.ses)
- [`benchmarks/public_4l_qfn/gpurouter_routed_baseline.ses`](benchmarks/public_4l_qfn/gpurouter_routed_baseline.ses)
- [`benchmarks/public_4l_qfn/m2_lceda_exported.dsn`](benchmarks/public_4l_qfn/m2_lceda_exported.dsn)
- [`benchmarks/public_4l_qfn/m2_lceda_gpurouter.ses`](benchmarks/public_4l_qfn/m2_lceda_gpurouter.ses)
- [`benchmarks/public_4l_qfn/m2_lceda_roundtrip_before_drc.png`](benchmarks/public_4l_qfn/m2_lceda_roundtrip_before_drc.png)
- [`benchmarks/public_4l_qfn/m2_lceda_roundtrip_board_zoom.png`](benchmarks/public_4l_qfn/m2_lceda_roundtrip_board_zoom.png)
- [`benchmarks/public_4l_qfn/m2_lceda_roundtrip_drc_panel.png`](benchmarks/public_4l_qfn/m2_lceda_roundtrip_drc_panel.png)
- [`benchmarks/public_4l_qfn/m2_lceda_roundtrip_full.png`](benchmarks/public_4l_qfn/m2_lceda_roundtrip_full.png)
- [`benchmarks/public_4l_qfn/provenance.json`](benchmarks/public_4l_qfn/provenance.json)
- [`benchmarks/public_4l_qfn/qfn4l_six_dim_benchmark.json`](benchmarks/public_4l_qfn/qfn4l_six_dim_benchmark.json)
- [`benchmarks/public_4l_qfn/rp2040_4l_copper_compare.png`](benchmarks/public_4l_qfn/rp2040_4l_copper_compare.png)
- [`benchmarks/public_4l_qfn/rp2040_4l_mit.dsn`](benchmarks/public_4l_qfn/rp2040_4l_mit.dsn)
- [`benchmarks/congestion_negative/congestion_N2_keepout.dsn`](benchmarks/congestion_negative/congestion_N2_keepout.dsn)
- [`benchmarks/congestion_negative/congestion_N2_sealed_wall.dsn`](benchmarks/congestion_negative/congestion_N2_sealed_wall.dsn)
- [`benchmarks/congestion_negative/congestion_N2_unsolvable.dsn`](benchmarks/congestion_negative/congestion_N2_unsolvable.dsn)
- [`benchmarks/congestion_negative/n2_congestion_results.json`](benchmarks/congestion_negative/n2_congestion_results.json)
- [`scripts/reproduce_contest_benchmark.py`](scripts/reproduce_contest_benchmark.py)（`python scripts/reproduce_contest_benchmark.py --help`）

---

## 反馈与许可

- **未登录离线方式**：桌面侧边栏点击「打包本地反馈 zip」，脱敏诊断 zip 留存或手工转交。
- **软件内一键提 Issue**：通过 GitHub OAuth Device Flow 授权后，桌面侧边栏一键提交脱敏诊断到 [GitHub Issues](https://github.com/hehesiyu123456-cyber/GPURouter/issues/new/choose)。
- **开源协议**：**MITNC-1.0 (MIT + NO CLAUDE License)**，版权归苏宿工业园区焰光戟工业设计工作室；详见 [`LICENSE`](LICENSE)。
