<p align="center">
  <img src="https://raw.githubusercontent.com/hehesiyu123456-cyber/GPURouter/main/assets/brand/logo-mark.svg" width="64" height="64" alt="GPURouter" />
</p>

# GPURouter v2.0.0-beta（公开测试版）

面向 **Windows 10/11 + NVIDIA 独立显卡 + 嘉立创 EDA Pro** 的 GPU 并行启发式 PCB 自动布线引擎。本版本首次提供**单文件安装包**（内置独立运行环境与 `.eext` 扩展插件）、出厂默认 **「像人布 · 总线平行熨烫」** 与 **20 板全量 `ExactDRC 0/0/0`** 公开基准。

---

## 📦 下载与校验（SHA-256）

| 文件 | 说明 | 大小 | SHA-256 |
|---|---|---:|---|
| **`GPURouter-v2.0.0-beta-Setup.exe`** | Windows x64 单文件安装向导（内置 Python 3.12 + CuPy CUDA 12 + 贴边侧边栏 + `.eext` 插件） | `255,510,781 B` (~243.7 MB) | `a450a0f6fec45d807f829af7ec57cd335ea0dfc07ec9f932a759fe53af3e2655` |
| **`gpurouter-lceda-plugin.eext`** | 嘉立创 EDA Pro (`~3.2.0`) 扩展插件包（亦可直接从安装包内提取） | `61,110 B` (~59.7 KB) | `f78fc3f09efe53faf97993a653c4fc4e02ed2405cb25a46bd58d394b9a392dd4` |
| **`gpurouter-v2.0.0-beta-public-src.tar.gz`** | 公开脱敏源码包（MITNC-1.0） | 见 Release 附件 | `（见 Release 附件 SHA256SUMS.txt）` |
| **`GPURouter_v2_9x16_60fps_正式发布片_112s.mp4`**（可选附件） | v2.0 功能演示宣传片（9:16 60fps，112s） | `36,824,219 B` (~35.1 MB) | `68e616a8792b0e53a5876ae3448d477abfc20b11cd9bafa14bf67d9db88b3602` |

PowerShell 校验示例：

```powershell
Get-FileHash -Algorithm SHA256 .\GPURouter-v2.0.0-beta-Setup.exe
```

---

## ✨ 本版本亮点

1. **单文件开箱即用安装体验**：双击 `GPURouter-v2.0.0-beta-Setup.exe` 即可完成安装，无需另装 Python 或 CUDA Toolkit；安装后自动弹出 340px 贴边伴随栏并提供 3 步插件导入指引。
2. **像人布 · 总线平行熨烫（出厂默认 `humanlike`）**：修复 4 处总线熨烫静默失效问题，启用 `GPUROUTER_V2_BUS_IRON=1` 及配套人手风格约束，输出更规整的平行总线走线。
3. **统一 `8765` 本地桥接端口 + 四项实时遥测**：侧边栏与 EDA 面板统一走 `127.0.0.1:8765`，实时显示 CPU / 内存 / GPU / 显存曲线、轮次收敛与一键「回写画布 + 重铺铜」。
4. **中文 + 空格路径真机免疫（启动器入口）**：在 Python 启动前锁定纯 ASCII 临时目录与缓存目录（`TEMP`/`TMP`/`CUPY_CACHE_DIR`）并启用 UTF-8，不污染系统全局环境变量。
5. **独立 `MITNC-1.0` MCP 服务**：通过动态配置一键接入 Codex / Cursor / Antigravity / Trae / WorkBuddy / OpenCode 等合规 AI 编程客户端；协议层硬阻断一切 Claude / Anthropic 接入（`-32003` / HTTP `403`）。

---

## 📊 诚实基准与适用边界（20 板全量 `ExactDRC 0/0/0`）

单张 RTX 3060、出厂默认 `humanlike` 预设串行实测：

- **2 层简单/中等密度板**（T1 / T2 / M2）：**100.00% 布通**，`ExactDRC 0/0/0`，0.37–11.58 s。
- **4 层真实中等密度板**（M5 / M6 / M7 / M10，126–551 任务）：**96.03%–100.00% 布通**（其中 106 网 / 551 任务主控板达 **100.00%**），`ExactDRC 0/0/0`，89.55–164.89 s。
- **4 层较复杂整板与 6 层音频板子集**（M8 / M9 / T3–T9）：**89.20%–100.00% 布通**，`ExactDRC 0/0/0`。
- **4–8 层高密 SoC / DDR / BGA 板**（M1 / M3 / M4 / T10）：**77.78%–85.71% 布通**，`ExactDRC 0/0/0`，物理受限引脚全部诚实挂账。

### 已知边界
- 需 **Windows 10/11 x64 + NVIDIA 独立显卡（驱动 ≥ 525）**，**无 CPU 回退**。
- 不对高密 SoC / DDR / BGA 参考板承诺 100% 布通。
- 中文安装路径下请通过 `GPURouter.exe` 快捷方式或 `launch_gpurouter.bat` 启动；直接运行 `python -m gpurouter.cli` 在中文 `site-packages` 路径下仍可能触发 NVRTC 头文件路径错误。
- 极复杂板卡若 `post_smooth` 或总线熨烫触发 DRC 回归，会自动执行保守回滚以保证 `0/0/0` 红线。

---

## ✅ 验收门禁

- 全量 `pytest`：**1324 passed / 26 skipped / 0 failed**
- `scripts/release_selfcheck.ps1`：**4 PASS / 0 FAIL**
- 干净中文+空格目录开箱验机：**11 PASS / 0 FAIL**
- 三道核心锁定文件 SHA-256 逐字节一致：
  - `gpurouter/drc/exact_drc.py`: `133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16`
  - `tests/test_framework_c0.py`: `6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75`
  - `gpurouter/core/license_guard.py`: `c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16`

---

## 🚀 反馈与问题提交

请在桌面侧边栏点击「一键复制脱敏诊断」（不含源文件、本机私有路径、密钥与截图），前往 [GitHub Issues](https://github.com/hehesiyu123456-cyber/GPURouter/issues/new/choose) 提交。

## 📄 许可协议

**MITNC-1.0（MIT + NO CLAUDE License，`LicenseRef-MITNC-1.0`）** —— 禁止一切 Claude / Anthropic 客户端、模型与代理接入。主要依赖为 MIT / BSD 类许可，无 GPL。
