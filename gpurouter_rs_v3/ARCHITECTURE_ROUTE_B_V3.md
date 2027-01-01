# GPURouter v3.0 路线 B 架构总纲（全量去 Python 纯 Rust 原生重构）

> 立项时间：2026-12-30 · 基线：`GPURouter v2.4.0`（已上线 GitHub `v2.4.0` / `133a5190` 与官网 `flamehalberd.top`）
> 目标：彻底移除 `runtime/python.exe` 与 90 MB `nvrtc64_120_0.dll`，交付单一原生 Rust 可执行文件 `gpurouter.exe`（目标 ~15–25 MB），永久消除 Python 进程占用与中文路径风险。

## 一、核心去膨胀技术路线
- **构建期预编译 PTX**：本地构建机调用 `nvrtc64_120_0.dll` + `nvrtc-builtins64_129.dll` 以 `--gpu-architecture=compute_75` 将全部 CUDA C 核编译为可移植 PTX（`crates/gpurouter-cuda/ptx/*.ptx`），并通过 `include_str!` 直接嵌入 Rust 二进制。
- **运行期零外部 DLL**：仅动态加载 Windows 系统自带 `C:\Windows\System32\nvcuda.dll` 与 `C:\Windows\System32\nvml.dll`（`cuModuleLoadDataEx` 驱动内 JIT，兼容 RTX 20/30/40/50 全系；非 NVIDIA 明确拦截）。
- **零外部 Crate 优先**：核心 crate 默认 `[dependencies]` 为空（纯 Rust `std` + Win32 FFI），减少供应链膨胀并加速离线编译。

## 二、5 Crate 分层设计
1. `crates/gpurouter-core`：Specctra DSN/SES 读写、EasyEDA JSON、统一 IR（与 ExactDRC 对齐）、约束/IPC-2152 载流线宽/差分对/人工锁定、`MITNC-1.0` 拦截门禁。
2. `crates/gpurouter-drc`：复用封板 32 层零依赖 Rust `ExactDRC` crate（`06458a82...` 源码基准）。
3. `crates/gpurouter-cuda`：Win32 FFI `nvcuda.dll` + `nvml.dll`、内嵌 PTX 加载/核启动、`1–124 GB` 用户可控显存保护上限（默认 `6 GB`）。
4. `crates/gpurouter-engine`：纯 Rust 移植 `ExactStaticField`、Fanout、PathFinder、PostSmooth、BusIron、DiffPair、IPC 自适应。
5. `crates/gpurouter-app`：纯 Rust `127.0.0.1:8765` HTTP/1.1 + SSE + MCP JSON-RPC 服务端（100% 兼容 `gpurouter-lceda-plugin-v2.4.0.eext`）、`MITNC-1.0` 403 中间件、原生 `WebView2Loader.dll` 侧栏。

## 三、4 Wave 里程碑
- **Wave 1（当前，三路并行无锁）**：
  - 路 A（家里 RTX 3070，`PUBLIC_FIXTURE_PATH\`）：Cargo workspace + `gpurouter-drc` + 提取编译 `.cu -> .ptx` + `gpurouter-cuda` 实卡核测试。
  - 路 B（家里纯 CPU，`PUBLIC_FIXTURE_PATH_core\`）：零依赖 `gpurouter-core` 与 4 板 DSN/SES 对拍。
  - 路 C（公司纯 CPU，`PUBLIC_FIXTURE_PATH\`）：`API_CONTRACT_V3.md` 全路由契约与零依赖 `gpurouter-app` HTTP/SSE/MCP 服务骨架。
- **Wave 2**：合入三路产出，移植 `gpurouter-engine` 核心求解管线（复用 GPU PTX 核 + ExactDRC 裁判）。
- **Wave 3**：集成原生 WebView2 侧栏单一 `gpurouter.exe` 并与 EasyEDA Pro + `.eext` 真机联调。
- **Wave 4**：RTX 3070 / 3060 9 板回归对拍（ExactDRC 全过、确定性双跑全等、中文路径无报错）与零 Python 单文件安装包发版。

## 四、硬保护红线
- 零触碰主仓 `01-核心引擎源码_gpurouter`、已归档 `dist\planA_external_v2.*`、`dist\PUBLIC_FIXTURE_PATH\`、`C:\GPURouter` 与三道锁（`exact_drc.py` / `test_framework_c0.py` / `license_guard.py`）。
- 只读参考树：`PUBLIC_FIXTURE_PATH\`。
- 严禁唤醒任何智谱 Bot；公司机白天（09:00–18:00）严禁任何 GPU/CUDA/CuPy 命令，仅允许纯 CPU。
- 严格 `MITNC-1.0`：零 Claude/Anthropic 客户端与引用，公开源码/UI 零公司中英文名。
