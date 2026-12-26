# GPURouter 嘉立创大赛公开复跑与真机实证报告（REVIEW_EVIDENCE）

> **协议声明**：GPURouter 源码与发布产物采用 **`MITNC-1.0`** 协议分发；`benchmarks/public_4l_qfn/` 中的第三方开源硬件基准数据保留其原始 MIT License 版权声明。
> **定位说明**：GPURouter 定位为 **高速布线助手（High-Speed Routing Copilot）** —— 10 秒快探查堵点、初版快速布线、删线快恢复、锁人工走线自动补线、引导过孔注入意图，让工程师把精力集中在关键高速/电源/模拟路径。
> **评测红线**：所有自动布线对比统一使用锁定版 `gpurouter/drc/exact_drc.py`（SHA-256 `133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16`）作为客观裁判；绝不造假、绝不隐藏飞线、绝不把未布通裸板当作正面对比卖点。

---

## 1. 公开开源 4 层 QFN 基准板六维四方对照实测

- **基准工程**：`RP2040_4L_MIT`（`Breadstick-Innovations/22008-RP2040-Dev-Board`，Rev 4，**MIT License**，详见 `benchmarks/public_4l_qfn/SOURCE_AND_LICENSE.md`）
- **板卡规格**：**4 层**（`TopLayer` / `Inner1` / `Inner2` / `BottomLayer`）、20.32 × 48.26 mm（800 × 1900 mil）、核心器件 **RP2040 `QFN40P700X700X90-57N`（QFN-56 + EP，0.4 mm 间距，57 焊盘）**、**56 可布线网**（≤100 网）、201 焊盘、142 MST 连接
- **统一规则**：`clearance = 5.0 mil`、`width = 6.0 mil`、`via = 18.11 mil`（0.46 mm / 0.20 mm），输入 DSN SHA-256：`2e4844d747af7165e25c231b06d45450d28115ae6fc817142c6a90ab48b07580`
- **硬件环境**：GPURouter 运行于单卡 **NVIDIA GeForce RTX 3070 (8 GB)**（CuPy 14.2.0）；竞品运行于同机 CPU（20 核）
- **快探诊断（RTX 3070）**：**2.42 s** 完成快探，识别 `139/142 (97.89%)` 并定位 `board_all` 扇出区 Top 堵点。

### 六维四方对照表（同板同规则 · 锁定版 `exact_drc.py` 终审）

| 对比方案 | ① 布通率 | ② 未连接引脚 | ③ 跨层合法性 | ④ ExactDRC (间距/悬空/警告) | ⑤ 载流线宽 / IPC-2152 | ⑥ 耗时 | 线长 / 过孔 / 45-90° |
|---|---|---|---|---|---|---|---|
| **GPURouter v2.1 自适应线宽（RTX 3070）** | 92.96% (132/142 任务) / 95.02% 脚 | 10 脚（诚实挂账） | **PASS**（4 层合法） | **`0 / 0 / 0` ✅** | **9 种线宽**（5.0~34.0 mil，IPC-2152 更新 10/56 网，87 处自动颈缩） | 20.15 s | 972.1 mm / 146 孔 / **96.42%** |
| **GPURouter v2.1 标准基线（RTX 3070）** | 94.37% (134/142 任务) / 96.02% 脚 | 8 脚（诚实挂账） | **PASS**（4 层合法） | **`0 / 0 / 0` ✅** | **7 种线宽**（5.0~20.0 mil） | 16.65 s | 995.3 mm / 147 孔 / **96.79%** |
| FreeRouting CLI v2.6.0（CPU，ASCII 临时路径） | 100.00% (201/201 脚) | 0 脚 | PASS（4 层合法） | **`4 / 0 / 0` ❌**（4 处板边间距违例） | **仅 1 种**（全板统一 6.0 mil，无载流分级） | 10.06 s（未超时） | 971.8 mm / 60 孔 / 100.0% |
| PCB AutoRouter v1.4807（CPU） | 付费墙拒跑 🔒 | — | — | 无法生成 SES | — | 0.37 s 中断（rc=1） | 原文报错：`Error: design exceeds free version limits (pins=201 nets=56 layers=4), please upgrade to Pro` |
| 人工原铜参考（MIT 原版 KiCad） | 80.60%（裸走线口径，不含 4 块 GND 覆铜） | 39 脚（多为覆铜直连 GND） | PASS（F/B 两层信号 + 内层 GND 平面） | `37 / 53 / 0`（5.0 mil 统一口径下与原版 0.1 mm 规则存在差异） | **5 种线宽**（7.87~29.53 mil） | 人工设计 | 832.4 mm / 112 孔 / 100.0% |

> **关键发现与诚实注记**：
> 1. **差分对偏斜收敛**：GPURouter v2.1 自动识别板载两对 USB 差分线 —— 自适应模式下 `RP2040__MCU_USB_D_N|P` 保持 `0.25 mil`，`RP2040__USB_D_N|P` 偏斜从 **`19.30 mil` 收敛至 `4.04 mil`**（降幅 79%）。
> 2. **中文路径兼容性实证**：FreeRouting CLI v2.6.0（Java 25）直接读取含中文的 Windows 路径时会抛出 `WindowsFileSystemProvider` 异常崩溃；复跑脚本自动通过 ASCII 临时目录为其提供公平运行环境，而 GPURouter 原生支持中文路径。
> 3. **1.0 mil 细网格实验对比**（留存 JSON）：`pitch=1.0 mil` 耗时 `76.42 s`、布通 `126/142 (88.73%)`、`ExactDRC 0/0/0`；默认 `2.0 mil` 网格在 4L QFN-56 上取得更高布通率与 4.6× 速度优势。
> 4. **直观视觉对照**：见 [`benchmarks/public_4l_qfn/rp2040_4l_copper_compare.png`](../benchmarks/public_4l_qfn/rp2040_4l_copper_compare.png)。

---

## 2. 嘉立创 EDA Pro V4.1.140 真机回灌闭环与持久化验证

由于 `RP2040_4L_MIT` 为 KiCad 开源工程（本机无 `kicad-cli`，且嘉立创 EDA Pro 在无登录/无团队上下文下不提供自动化 KiCad→`.eprj2` CLI 转换），为取得**零伪造、可溯源的嘉立创真机原生闭环证据**，我们在公开开源 OSHWHub 原生工程 **`CyberDuck_1_1_1116`（`M2_2L_NATIVE`）** 的隔离副本上完成了完整真机闭环：

1. 从 **嘉立创 EDA Pro V4.1.140** 原生导出 `m2_lceda_exported.dsn`（158,183 B，`SHA-256: 972541a374f7c32ba855370a2578a6cc43352f01584abd57d23ce5f29f91ab67`）
2. 在 RTX 3070 上用 **GPURouter v2.1** 实跑：**`103 / 103`（`100.00%` 满通）**、**14.37 s**、`296` 段线 / `90` 过孔、**`ExactDRC = 0 / 0 / 0`**（`m2_lceda_gpurouter.ses`，`SHA-256: efe438da29eb771d0c682650733cfd00bcbf5b2e1ea3fedac4af232ec8fd6de0`）
3. 在隔离副本 `m2_cyberduck_clean_rt.eprj2` 上清线 → 通过原生菜单 `文件 → 导入 → 自动布线(SES)...` 回灌 → 在铺铜管理器中**重建所有铺铜（`POUR1` 顶层 GND / `POUR2` 底层 GND）** → **`保存成功!`**（`3,313,664` B，`SHA-256: 99c175cf525fc049fdc57b3c5bb372051acce17fecf90b667c97aac3313566f2`）
4. **冷关闭嘉立创 EDA Pro 进程 → 冷重启重开工程** → 再次打开 `CyberDuck_1_1_1116` → 再次重建所有铺铜 → 执行原生 **`检查DRC`**。

### 原生 DRC 演变与 L1/L2 口径诚实对账

| 阶段 | 总项数 | 间距错误 | 连接性错误 | 网表错误 | 备注 |
|---|---:|---:|---:|---:|---|
| 原始开源工程（回灌前） | 84 | 0 | **83** | 1 | 原工程存在明显未连飞线 |
| SES 回灌后（未重建铺铜） | 1,289 | 1,134 | — | 1 | 新走线/过孔与旧 GND 铺铜未重切 |
| **重建铺铜 + 保存后** | **410** | **255**（较重铺前 **-77.5%**） | **3**（较原版 **-96.4%**） | 1 | 其余含 CAN 差分长度差 `4.514 mm` 及线宽物理提醒 |
| **冷关闭重开 + 二次重铺铜 + 原生 DRC** | **410** | **255** | **3** | 1 | **与保存前完全一致，证明 100% 持久化落盘** |

- **L1/L2 规则差异诚实说明**：嘉立创 EDA Pro 默认 Safe Spacing 为 `0.200 mm (7.874 mil)`、`1oz` 最小线宽为 `0.200 mm (7.874 mil)`；导出的 DSN 规则为 `6.05 mil`，并含部分 `0.152 mm (6.0 mil)` 颈缩线。因此原生 DRC 如实报告 `410` 项（绝不伪造为 0）；在导出 DSN 同规则下 GPURouter `ExactDRC` 为 **`0 / 0 / 0`**。
- **溯源校验**：`provenance.json` 中 `drc_mtime_ge_ses_mtime = true`（SES mtime `2026-12-25T14:53:21Z` ≤ 原生 DRC 截图 mtime `2026-12-25T15:13:15Z`）。
- **真机截图**：
  - 全景与原生 DRC：[`m2_lceda_roundtrip_full.png`](../benchmarks/public_4l_qfn/m2_lceda_roundtrip_full.png)
  - 重铺铜后画布放大：[`m2_lceda_roundtrip_board_zoom.png`](../benchmarks/public_4l_qfn/m2_lceda_roundtrip_board_zoom.png)
  - 原生 DRC 面板放大：[`m2_lceda_roundtrip_drc_panel.png`](../benchmarks/public_4l_qfn/m2_lceda_roundtrip_drc_panel.png)
  - 回灌前原始基线（83 连接性错误）：[`m2_lceda_roundtrip_before_drc.png`](../benchmarks/public_4l_qfn/m2_lceda_roundtrip_before_drc.png)

---

## 3. Stage 1 最新 100% 满通基准板实测摘要（RTX 3070）

数据直接来自家机 RTX 3070 Stage 1 实测产物（`home_rtx3070_v21_results.json` / `final_metrics_v21.json`）：

| 板卡 | 层数 / 规模 | GPURouter v2.1（RTX 3070） | FreeRouting v2.6.0（CPU） | PCB AutoRouter v1.4807 |
|---|---|---|---|---|
| **M10 功放主控板** | 4L / 106 网 / 722 焊盘 / 551 连接 | **102.62 s · 100.00% · `0/0/0`** · 5,919.6 mm（短于对手）· 自适应线宽 16/106 · 差分调谐 37/38 | 60.60 s · 100.00% · `0/0/0` · 6,076.8 mm | 付费墙拒跑 🔒 |
| **T6 音频子板** | 6L / 30 网 / 232 焊盘 / 132 连接 | **30.48 s · 100.00% · `0/0/0`** · 2,143.0 mm（注：开自适应电源加粗后 96.97%、0/0/0、167 颈缩） | 10.30 s · 100.00% · **`84` 处违例 ❌** | 付费墙拒跑 🔒 |
| **T3 音频子板** | 6L / 9 网 / 36 焊盘 / 16 连接 | **1.59 s · 100.00% · `0/0/0`**（快于对手 2.9×） | 4.59 s · 100.00% · **`5` 处违例 ❌** | 付费墙拒跑 🔒 |
| **M2 CyberDuck（含铺铜原生）** | 2L / 25 网 / 141 焊盘 / 56 任务 | **7.06 s · 100.00% · `0/0/0`** · 9 种自适应线宽 · 63 孔 | 待含铺铜同口径复测 | 待含铺铜同口径复测 |
| **example_2L** | 2L / 17 网 / 87 焊盘 / 63 连接 | **1.97 s · 100.00% · `0/0/0`** · 542.8 mm · 0 孔 | 4.60 s · 100.00% · `0/0/0` · 586.1 mm | 2.29 s · 100.00% · `0/0/0` · 591.6 mm |

- **高速布线助手实战场景（M4 立创·泰山派 RK3566，8L / 397 网 / 565 球 BGA）**：
  - **10.13 s 快探**直接定位 Top 堵点（`U20 ↔ C79` 溢出 232、`U20 ↔ U6` 溢出 223、`U20 ↔ C18` 溢出 182）；
  - 自动扫平 **85.7% 常规连接**（585.11 s、1,648 过孔较原铜少 7.9%、45/90° **92.86%** vs 原铜 38.60%、`ExactDRC 0/0/0`），剩余高密度受限引脚诚实挂账由工程师锁线微调收尾。

---

## 4. N2 拥塞负例实跑与诚实披露验证

为证明系统**绝不虚报 100%、绝不越墙硬穿或隐藏飞线**，我们在 RTX 3070 上实跑三组拥塞用例（见 `benchmarks/congestion_negative/n2_congestion_results.json`）：

| 用例 | 物理场景 | 快探结果 | 完整布线结果 | ExactDRC (Clear/Dang/Warn) | 结论 |
|---|---|---|---|---|---|
| `congestion_N2_unsolvable.dsn` | 2026-12-17 旧 CPU 版未解 11 网窄通道用例 | 0.26 s · **11/11 (100%)** | 0.53 s · **11/11 (100%)** | **`0 / 0 / 0`**（unconn=0） | v2.1 GPU 波前已完全攻克旧用例 |
| `congestion_N2_keepout.dsn` | 局部禁布墙（y=100..800，上下留 100 mil 通道） | 0.02 s · **2/2 (100%)** | 0.04 s · **2/2 (100%)** | **`0 / 0 / 0`**（unconn=0） | 合法绕行上下通道，不穿墙 |
| **`congestion_N2_sealed_wall.dsn`** | **全高度双层禁布墙（y=0..900，物理彻底封死）** | **0.17 s · `0/2 (0.0%)`**，精准标出 `R1/C1/R2/C2` 周边与走廊堵点 | **`0/2 (0.0%)` 诚实挂账** | **`0 / 0 / 0`**（unconn=2） | **绝不越墙硬穿、绝不虚报 100%** |

---

## 5. 六大核心优势

1. **纯本地离线 · 隐私安全**：全部计算与 ExactDRC 终审在本地 NVIDIA GPU 完成，零上传。
2. **NVIDIA GPU 并行加速**：CuPy / CUDA 并行波前与 Pathfinder 迭代，秒级快探、十秒至数分钟扫平常规线。
3. **接近手工布走线**：出厂默认启用总线平行熨烫，自动拉直总线并削减碎折角（RP2040 4L 达 96.79%、M4 8L 达 92.86% 45/90°）。
4. **差分对等长布线**：自动识别差分对并执行耦合与偏斜收敛（RP2040 USB `19.30 → 4.04 mil`、M10 调谐 `37/38` 对）。
5. **自适应线宽分级（IPC-2152）**：按 1oz/2oz 与 ΔT 10°C/20°C 自动分级加粗电源干线与密集区颈缩。
6. **开源免费 · 零付费墙**：`MITNC-1.0` 开源，无层数/焊盘/网络数商业锁死，本地无限次迭代不消耗 Token。

---

## 6. 评审一键复跑指南

```bash
# 查看参数说明
python scripts/reproduce_contest_benchmark.py --help

# 单板复跑（仅 GPURouter + 锁定版 exact_drc.py，校验三道锁与 DSN SHA-256）
python scripts/reproduce_contest_benchmark.py \
  --board benchmarks/public_4l_qfn/rp2040_4l_mit.dsn \
  --repo-root /path/to/GPURouter \
  --skip-competitors \
  --out-dir ./repro_out

# 完整复跑（含 FreeRouting CLI v2.6.0 与 PCB AutoRouter v1.4807 对照）
python scripts/reproduce_contest_benchmark.py \
  --board benchmarks/public_4l_qfn/rp2040_4l_mit.dsn \
  --repo-root /path/to/GPURouter \
  --out-dir ./repro_out
```

输出产物：`reproduce_out/reproduce_report.json`、`reproduce_out/reproduce_report.md` 及对应 `.ses` 文件。
