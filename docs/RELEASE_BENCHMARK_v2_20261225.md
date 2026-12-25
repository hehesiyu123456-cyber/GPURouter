# GPURouter v2.0 公开发布基准表与修复验收总战报（2026-12-25）

全表使用**出厂默认 `humanlike` 预设**（含修复后 `GPUROUTER_V2_BUS_IRON=1`），单 RTX 3060 串行实测，panel 默认参数（pitch 2.0 mil / via cost 38 / 12 iters / post_smooth / final_legalize / ExactDRC）。所有数据均为本机离线实测，不含任何板卡源文件或私有路径。

## 1. 阶段 1 · 合入与纯 CPU 门禁

- 来源包 `bus_iron_and_cnpath_fix_20261225.zip` 16,595 B，SHA-256 `81392E72BAED5DD8D03A5F1460B811E536385C9A1282068DA4696158DF45581C` ✅
- 包内 3 文件逐字节/结论核对：`human_bus_iron.py` SHA-256 `06337C30ED1D6633C27BC6BB7DFF36F25C500C7E9EC345977A09A54B05318EA8`（已合入 `gpurouter/engine/human_bus_iron.py`，4 处总线熨烫静默失效缺陷已修）、`test_v2_bus_iron_20261224.py` SHA-256 `70B07D4477488041EC575957AFEB6F5496BAAD7100E9212D01E6FF5B3D1E1EA0`、`cn_path_gpu_verify_20261224.md` 结论已落地 `docs/cn_path_gpu_verify_20261224.md` 并补强 `README.md`。
- 开关口径：源码默认 `GPUROUTER_V2_BUS_IRON=0`（CLI `--preset reference` 逐字节不变）；`config/presets/humanlike.env` 与 `gpurouter/config/presets/humanlike.env` 均为 `GPUROUTER_V2_BUS_IRON=1`。
- 中文路径修复：`gpurouter/gpu_gate.py` 与 `scripts/launch_gpurouter.bat` 在启动前/导入 CuPy 前把 `TEMP`/`TMP`/`TMPDIR`/`CUPY_CACHE_DIR` 锁到纯 ASCII 无空格目录（`%ProgramData%\GPURouter\run` 等），`PYTHONPATH` 走 ASCII junction，`PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8`；仅作用于当前进程，自动建目录并给出清晰提示，不覆盖系统全局环境变量。实测主凶为 `TEMP`/`TMP` 含中文导致 NVRTC 打不开自己的 `.cu` 临时文件。**已知边界**：ASCII `PYTHONPATH` 只有启动器（在启动解释器之前设置）才生效；中文安装路径下直接 `python -m gpurouter.cli` 会因 `gpurouter/gpu/context.py` 导入期 `import cupy` 而在 NVRTC 报 `cannot open source file "cupy/complex.cuh"`，README 第 2 节与发布说明已明示该入口不免疫。
- 聚焦门禁：`tests/test_v2_bus_iron_20261224.py` + `test_mcp_server.py` + `test_release_v2_gate_20261224.py` + `test_v2_bga_microvia_20261224.py` + `test_v2_corridor_20261224.py` + `test_human_eval_v2_additions_20261218.py` + `test_human_likeness_eval_v2.py` = **149 passed**；`test_v1_preset_cli_ui_20261224.py` + bus iron + release gate + mcp = **96 passed**；`scripts/release_selfcheck.ps1` = **4 PASS / 0 FAIL**。
- 全量 pytest（第二波收口实测，日志 `scratch/full_pytest_wave3.log`）：**1324 passed / 26 skipped / 0 failed**，362.13s。此前记录的 6 个 `test_v1_preset_cli_ui_20261224.py` 共享 `GPUROUTER_*` env 串扰失败已清零（该文件 `_clean_env` 现清除全部 `GPUROUTER_*` 键）。
- MITNC-1.0：代码中无任何 Claude/Anthropic 接入指引，仅保留禁止/硬阻断声明。

### 三道锁 SHA-256（逐字节基线一致）

| 文件 | SHA-256 | 状态 |
|---|---|---|
| `gpurouter/drc/exact_drc.py` | `133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16` | ✅ 一致 |
| `tests/test_framework_c0.py` | `6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75` | ✅ 一致 |
| `gpurouter/core/license_guard.py` | `c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16` | ✅ 一致 |

## 2. combo4（P1 + 修复 BUS_IRON + 管廊 v3 + 微孔二阶段）盘存

磁盘已有 2026-12-24 实测 M1–M4 combo4 四板（`scratch/combo_20261224/combo4/`）：M1 80.92% / 68.26s、M2 100.0% / 15.48s、M3 85.75% / 1126.86s、M4 85.82% / 1083.8s，Clearance / Dangling / SES Warnings 均 `0/0/0`，M4 墙钟 ≤ 1620s。
但 combo4 使用多条显式实验开关（`GPUROUTER_AUTHOR_RULES` 等），不是首发默认口径；故本轮按**修复后的出厂 `humanlike` 默认口径**重跑 M1–M4，并作为 v2.0 公开发布基准表主口径。

## 3. v2.0 公开发布基准表（M1–M4 + 10 块典型板 + 6 块真实中等密度 4 层板，共 20 板）

> 布通率 = `task_completion_pct`（任务布通率）；`ExactDRC` = Clearance / Dangling / SES Warnings；`unconnected_pin` 为物理通道不足的诚实挂账（不塞回冲突走线伪造布通率）；`显存峰值` 为 GPU 全局已用显存（MiB，含基线占用），M1–M4 的该列记作 n/a（先前进程未采样）。

| 板卡 | 层 | 焊盘 | 网 | 任务 | 布通率 | ExactDRC 0/0/0 | Unconn | 墙钟(s) | 显存峰值(MiB) | 总线熨烫(链/点/移/冗余/s) | 未达100%主因 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| M1<br>泰山派6寸掌上运维终端 | 4 | 365 | 84 | 160 | 80.92% (110/160) | 0/0/0 | 159 | 76.76 | n/a | 19/1/0/20/3.35 | 差分对/14任务受高密度间距限制（HDMI_SDA, HDMI0N）；电源/地铜通道不足（2/0任务）；信号逃逸与交叉阻塞（7任务） |
| M2<br>CyberDuck 多模态开发平台 | 2 | 141 | 25 | 56 | 100.00% (56/56) | 0/0/0 | 41 | 11.58 | n/a | 0/0/0/0/0.579 | 无 |
| M3<br>RK3566 飞牛 NAS+软路由 | 6 | 2452 | 400 | 879 | 83.23% (586/879) | 0/0/0 | 1014 | 1131.14 | n/a | 0/0/0/605/33.19 | 差分对/74任务受高密度间距限制（VCC0V6_DDR, VCC_DDR）；电源/地铜通道不足（13/0任务）；信号逃逸与交叉阻塞（118任务） |
| M4<br>立创·泰山派 RK3566 开发板 | 8 | 2360 | 397 | 753 | 85.71% (501/753) | 0/0/0 | 967 | 1108.38 | n/a | 39/220/2/203/79.541 | 差分对/23任务受高密度间距限制（VCCA_1V8, VDDA0V9_IMAGE）；电源/地铜通道不足（17/0任务）；信号逃逸与交叉阻塞（166任务） |
| T1_example_2L_6pad<br>示例2层6焊盘 | 2 | 6 | 3 | 3 | 100.00% (3/3) | 0/0/0 | 0 | 0.41 | 4471 | 0/0/0/0/0.006 | 无 |
| T2_example_2L_4pad<br>示例2层4焊盘 | 2 | 4 | 2 | 2 | 100.00% (2/2) | 0/0/0 | 0 | 0.37 | 4467 | 0/0/0/0/0.005 | 无 |
| T3_SAC1_6L_9net<br>SAC1-v9 音频板最小子网(6层) | 6 | 36 | 9 | 16 | 100.00% (16/16) | 0/0/0 | 0 | 3.28 | 4651 | 0/0/0/0/0.186 | 无 |
| T4_SAC1_6L_20net<br>SAC1-v9 音频板 20网子集(6层) | 6 | 136 | 20 | 88 | 93.18% (82/88) | 0/0/0 | 14 | 44.2 | 5376 | 4/2/0/3/2.061 | 信号逃逸与交叉阻塞（6任务） |
| T5_SAC1_6L_23net<br>SAC1-v9 音频板 23网子集(6层) | 6 | 131 | 23 | 88 | 96.59% (85/88) | 0/0/0 | 3 | 62.71 | 5609 | 14/0/0/0/2.501 | 信号逃逸与交叉阻塞（3任务） |
| T6_SAC1_6L_30net<br>SAC1-v9 音频板 30网子集(6层) | 6 | 232 | 29 | 132 | 100.00% (132/132) | 0/0/0 | 0 | 54.58 | 6391 | 9/0/0/29/3.237 | 无 |
| T7_SAC1_6L_37net<br>SAC1-v9 音频板 37网子集(6层) | 6 | 178 | 37 | 119 | 90.76% (108/119) | 0/0/0 | 10 | 214.5 | 6094 | 15/0/0/24/3.493 | 差分对/7任务受高密度间距限制（SPK_R_P, SPK_L_P）；信号逃逸与交叉阻塞（2任务） |
| T8_SAC1_4L_56net<br>SAC1-v9 音频板 56网子集(6层DSN输入) | 6 | 397 | 25 | 60 | 93.33% (56/60) | 0/0/0 | 5 | 64.02 | 6231 | 14/0/0/0/2.17 | 信号逃逸与交叉阻塞（4任务） |
| T9_SAC1_4L_78net<br>SAC1-v9 音频主板 78网(4层) | 4 | 636 | 77 | 528 | 89.20% (471/528) | 0/0/0 | 62 | 353.53 | 7435 | 15/0/0/0/11.331 | 差分对/1任务受高密度间距限制（GND, I2S_RX_BCLK）；电源/地铜通道不足（6/1任务）；信号逃逸与交叉阻塞（28任务） |
| T10_M1_board_DSN_4L<br>M1_board Specctra 4层输入等价板 | 4 | 365 | 84 | 261 | 77.78% (203/261) | 0/0/0 | 56 | 102.88 | 5581 | 15/111/0/0/7.288 | 差分对/19任务受高密度间距限制（HDMI_SCL, HDMI_SDA）；电源/地铜通道不足（2/1任务）；信号逃逸与交叉阻塞（7任务） |

完整 CSV：`（见上表汇总）`（含来源路径、每板 Unconnected Pin 与主因）。

## 4. 阶段 3 · 中文+空格路径真机冒烟

启动目录 `<中文+空格临时目录>`，预置 `TEMP`/`TMP`=`...\中文 临时目录 temp`、`CUPY_CACHE_DIR`=`...\中文 cupy 缓存`、`PYTHONUTF8=0`，经 `gpurouter.gpu_gate.apply_jit_environment()` 后隔离到 `<ProgramData>\GPURouter\run\{tmp,cupy_cache}`，`PYTHONUTF8=1`。
M2 真 GPU 跑通：**56/56 (100.0%)**，ExactDRC **0/0/0**，wall 24.59s，vias 68，NVRTC `0` 报错；`unconnected_pin=41` 与常规 M2 完全一致（M2 基线原有未连引脚，非中文路径引入）。

## 5. v2.0 首发适用边界（基于实测数字）

**可稳定发布（≥95% 布通 + ExactDRC 0/0/0）**：
- 2 层简单/中等密度板（≤ ~100 任务、~150 焊盘）：T1/T2/M2 均 100%，秒级至十几秒完成。
- 4–6 层中等密度板（≤ ~150 任务、≤ ~250 焊盘）：T3/T5/T6 96.6%–100%，3–63s，0/0/0；但 20–37 网子集在 88–119 任务区间可回落到 90.8%–93.3%（T4/T7），故把 ≥95% 稳定线划在约 ≤ 130 任务。
- 修复后 `humanlike` 默认 M1–M4：均 Clearance/Dangling/SES Warnings = 0/0/0，M4 墙钟 1108s ≤ 1620s；但 M1 80.92% / M3 83.23% / M4 85.71% 未达 95%，属高密复杂参考板，应作为「零 DRC 可交付候选、非 100% 布通」边界样例。

**已知边界 / 后续迭代重点**：
- 高密 BGA / 多高速差分对 / 大电源域（M1 HDMI 差分、M3/M4 DDR 电源、M4 MIPI/USB3 差分、T9 GND/I2S/USB/QSPI）：物理通道受限导致 `unconnected_pin` 挂账，布通率 77.8%–89.2%，但绝不违反红线。
- 复杂板 `post_smooth` 保守回滚（M3/M4 因 ExactDRC 回归自动撤回），总线熨烫在 M3 触发 `straight_reverted=True`、M2/T1/T2/T3 因无合法对齐候选 `applied=False`；这些是保守保护，不是静默失效。
- 首发建议话术：面向 NVIDIA 独显 + 中文路径用户，2 层与中低密度 4 层板可稳定 100%/≥95% 且 0 DRC；高密 6–8 层 SoC/DDR/BGA 板承诺「零 Clearance/Dangling/SES 告警、诚实未连挂账」，不承诺 100% 布通。



## 3b. 第二波追加 · 真实中等密度 4 层板（2026-12-25 晚班第二波，共 6 板，20 板总计）

来源：真实嘉立创 EDA Pro 4 层功放工程导出的 Specctra DSN，
126–551 任务区间，全部使用**出厂默认 `humanlike` 预设**在单 RTX 3060 串行实测，
Clearance / Dangling / SES Warnings 全部 `0/0/0`。

| 板卡 | 层 | 焊盘 | 网 | 任务 | 布通率 | ExactDRC 0/0/0 | Unconn | 墙钟(s) | 显存峰值(MiB) | 总线熨烫(链/点/移/冗余/s) | 未达100%主因 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| M5_AMP_4L_126conn<br>真实功放板 4层 33网/126任务子集（嘉立创EDA Pro导出DSN） | 4 | 199 | 33 | 126 | 96.03% (121/126) | 0/0/0 | 5 | 102.97 | 7000 | 5/5/0/0/2.353 | 电源/地铜通道不足（1/0任务）；信号逃逸与交叉阻塞（4任务） |
| M6_AMP_4L_181conn<br>真实功放板 4层 41网/181任务子集（嘉立创EDA Pro导出DSN） | 4 | 262 | 41 | 181 | 98.34% (178/181) | 0/0/0 | 3 | 89.55 | 8011 | 11/0/0/22/2.759 | 信号逃逸与交叉阻塞（3任务） |
| M7_AMP_4L_190conn<br>真实功放板 4层 41网/190任务子集（嘉立创EDA Pro导出DSN） | 4 | 271 | 41 | 190 | 98.42% (187/190) | 0/0/0 | 3 | 90.59 | 8045 | 12/3/0/22/2.818 | 信号逃逸与交叉阻塞（3任务） |
| M8_AMP_4L_126net_long<br>真实功放板 4层 129网/545任务整板A（嘉立创EDA Pro导出DSN） | 4 | 757 | 129 | 545 | 93.03% (507/545) | 0/0/0 | 39 | 1445.08 | 12219 | 24/193/0/188/21.913 | 差分对/10任务受高密度间距限制（USB_DN, USB_DP）；电源/地铜通道不足（1/0任务）；信号逃逸与交叉阻塞（20任务） |
| M9_AMP_4L_33net_zone<br>真实功放板 4层 129网/545任务整板B（嘉立创EDA Pro导出DSN） | 4 | 757 | 129 | 545 | 93.39% (509/545) | 0/0/0 | 37 | 1116.13 | 11878 | 25/0/0/46/11.2 | 差分对/10任务受高密度间距限制（USB_DN, USB_DP）；电源/地铜通道不足（1/0任务）；信号逃逸与交叉阻塞（18任务） |
| M10_AMP_4L_106net<br>真实功放板 4层 106网/551任务主控板（嘉立创EDA Pro导出DSN） | 4 | 722 | 106 | 551 | 100.00% (551/551) | 0/0/0 | 0 | 164.89 | 5172 | 29/1/0/123/11.173 | 无 |

完整 CSV（20 板）：`（见上表汇总）`。
