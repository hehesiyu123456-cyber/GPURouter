# 公开开源 4 层 QFN 基准板来源与许可证说明（SOURCE_AND_LICENSE）

## 1. 基准板基本信息

| 字段 | 值 |
|---|---|
| 基准代号 | `RP2040_4L_MIT` |
| 原始工程名 | `22008-RP2040-Dev-Board` (`RP2040_Dev_Board.kicad_pcb`, Rev 4) |
| 上游开源仓库 | `https://github.com/Breadstick-Innovations/22008-RP2040-Dev-Board` |
| 原作者 | Michael Rangen (Breadstick Innovations) |
| 开源协议 | **MIT License** (Copyright (c) 2022 Michael Rangen) |
| 铜层数 | **4 层**（`TopLayer` / `Inner1` / `Inner2` / `BottomLayer`） |
| 板框尺寸 | 20.32 mm × 48.26 mm（800.0 mil × 1900.0 mil） |
| 核心 QFN 器件 | `U202` — Raspberry Pi **RP2040**（`QFN40P700X700X90-57N`，QFN-56 + EP，0.4 mm 引脚间距，57 焊盘） |
| 元件 / 焊盘数 | 44 个含电气焊盘器件（源板含 logo/定位孔等共 106 封装） / 201 焊盘 |
| 可布线网络数 | **56 网**（≤ 100 网；含 `GND`、`3V3_LDO`、`+1V1`、`VBUS`、`USB_D+/D-`、`MCU_QSPI_*`、`SWCLK`、`GPIO*` 等） |
| MST 连接数 | 142 条 |
| 原始参考铜皮 | 532 段走线（F.Cu 422 / B.Cu 110）、112 过孔、4 个 GND 覆铜区（总走线长 832.36 mm，45/90° 占比 100.0%） |
| 制造商工艺定位 | 原 README 明确说明针对 **JLCPCB 4 层 SMT 标准工艺** 设计 |

## 2. 原始文件与转换产物 SHA-256

- 源文件：`RP2040_Dev_Board.kicad_pcb`（来自上述 MIT 开源仓库）
  - 转换脚本：`kicad_to_dsn_and_author.py`（纯确定性 S-expression 解析，无手工修改焊盘/坐标）
  - 坐标校验：231/1064 走线端点精确落于焊盘中心（≤0.02 mm），179/201 焊盘与作者走线端点重合（≤1.0 mil）；其余 22 个非端点焊盘为 GND 覆铜直连、USB 屏蔽脚及 `unconnected-*` 脚。
- 转换后 Specctra DSN：`rp2040_4l_mit.dsn`
  - 设计规则（匹配 4 层标准工艺与 QFN-56 0.4 mm 间距）：`clearance = 5.0 mil`、`track_width = 6.0 mil`、`via = 18.11 mil`（0.46 mm 外径 / 0.20 mm 钻孔，与作者原板过孔一致）
- 本基准板不含任何私有设计或非公开项目数据，可随评审复跑包公开分发。

## 3. MIT License 原文

```text
MIT License

Copyright (c) 2022 Michael Rangen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

> 说明：本仓库软件代码本身采用 **`MITNC-1.0`** 协议分发；`benchmarks/public_4l_qfn/` 下的第三方开源硬件基准数据保留其原始 MIT License 版权声明。
