# 中文路径 CuPy JIT 免疫真机压测报告（RTX 3070 · 2026-12-24）

## 结论一句话
国内 Windows 用户的中文/空格路径会通过 **NVRTC 临时 `.cu` 文件路径** 和 **CuPy 包安装路径** 两条链路打穿 GPU 编译。
把 `TEMP/TMP`（必做）和 `CUPY_CACHE_DIR`（建议）锁到纯英文无空格路径、运行时/CuPy 安装也落在纯英文路径，并加 `PYTHONUTF8=1`，即可从中文目录启动 **100% 真 GPU 命中（`exc_fb=0`）、零 NVRTC 乱码报错、clearance/dangling/ses_warnings = 0/0/0**。

## 真机环境
- GPU：NVIDIA GeForce RTX 3070 8GB，驱动正常
- Python 3.12.10，CuPy 14.2.0（`cupy_cuda12x`），无 CUDA Toolkit（纯 NVRTC 运行时）
- 测试根目录：`D:\AI\中文路径压测 2026\gpurouter_portable_test\`（含中文 + 空格）
- 隔离 ASCII 目录：`D:\AI\gpurouter_cn_test_ascii\`（`tmp\`、`cupy_cache\`）

## 1. 复现：默认无保护下的 NVRTC 中文路径坑（已触发）

### 1.1 最小复现（`RawKernel`）
环境：`TEMP=TMP=D:\AI\中文路径压测 2026\gpurouter_portable_test\临时目录 temp`，`CUPY_CACHE_DIR=...\cupy缓存 目录`

精确报错（原样摘录）：

```
cupy.cuda.compiler.CompileException: Catastrophic error: cannot open source file
"D:\AI\涓\ue15f枃璺\ue21a緞鍘嬫祴 2026\gpurouter_portable_test\涓存椂鐩\ue1bc綍 temp\tmpbp48gbhp\23c42cc06e55924d60ee2c8c60d495522f9530fc.cubin.cu"

1 catastrophic error detected in the compilation of
"D:\AI\中文路径压测 2026\gpurouter_portable_test\临时目录 temp\tmpbp48gbhp\23c42cc06e55924d60ee2c8c60d495522f9530fc.cubin.cu".
Compilation terminated.
```

要点：
- 报错里出现的 `涓\ue15f枃璺...` 是 UTF-8 中文被 NVRTC 按 GBK/ANSI 解释后的乱码；NVRTC 打不开自己的临时源文件。
- 打印该异常本身还会二次触发 `UnicodeEncodeError: 'gbk' codec can't encode character '\ue15f'`（未设 `PYTHONUTF8=1` 时）——这就是用户看到的「乱码报错」。

### 1.2 引擎级复现（真实布线 `GPUROUTER_BATCH_ROUTE=1`）
同样环境直接跑 M2 整板布线，返回 `status: error`，`error` 字段为同一条 NVRTC 乱码报错，整板布线中断：

```
status: error
error: Catastrophic error: cannot open source file "D:\AI\涓?枃璺?緞鍘嬫祴 2026\...\涓存椂鐩?綍 temp\tmpyh9fq4_b\9cbefec6d85c0e26e31f5c7048d66c57681f3246.cubin.cu"
```

### 1.3 变量归因矩阵（4 组全新临时目录 + 唯一 kernel 名，避免缓存混淆）

| 用例 | CuPy 包路径 | TEMP/TMP | CUPY_CACHE_DIR | 结果 |
|---|---|---|---|---|
| case1 | 中文（原样） | 中文 | 中文 | FAIL `cannot open source file "D:\AI\涓...cubin.cu"` |
| case2 | ASCII junction | 中文 | 中文 | FAIL 同上（NVRTC 临时文件路径） |
| case3 | ASCII junction | ASCII | 中文 | **OK** |
| case4 | ASCII junction | 中文 | ASCII | FAIL 同上（证明 `TEMP/TMP` 是主凶） |
| case5 | 中文（原样） | ASCII | ASCII | FAIL `cannot open source file "cupy/complex.cuh"`（include 路径中文） |

结论：
- **`TEMP/TMP` 是主凶**：CuPy 把 NVRTC 源码写进 `tempfile.gettempdir()`，该路径含中文即乱码。
- **`CUPY_CACHE_DIR` 含中文不是致命项**（缓存是二进制读写，不走 NVRTC 源文件路径），但为稳妥仍建议锁 ASCII。
- **CuPy 包安装路径含中文会打穿 `#include <cupy/complex.cuh>`**：一键便携包必须落在纯英文路径（或建 ASCII junction）。

## 2. 验证：隔离方案在中文目录下 100% 真 GPU 命中

环境（cwd 仍是中文+空格目录）：
```
TEMP  = D:\AI\gpurouter_cn_test_ascii\tmp
TMP   = D:\AI\gpurouter_cn_test_ascii\tmp
CUPY_CACHE_DIR = D:\AI\gpurouter_cn_test_ascii\cupy_cache
PYTHONUTF8 = 1
```

| 步骤 | 结果 |
|---|---|
| B · `cp.RawKernel` 编译执行 | `RawKernel OK [1, 2, 3, 4, 5] sec 0.10` |
| C · 真实整板布线 M2（`GPUROUTER_BATCH_ROUTE=1`） | `status=done`，56/56 tasks，100% |
| C · GPU 命中统计 | `eligible=27 ineligible=25 batches=7 hits=24 roi_fb=0 exc_fb=0`，`gpu=0.811s`，`cupy_used=103.83MB/368.39MB` |
| D · ExactDRC 审计（`audit-ses`） | `ses_warnings=0`，`clearance=0`，`dangling=0`；41 个 `Connection Error` 全部是 M2 基线原有未连引脚（与 `off_M2` 的 `unconnected_pin=41` 一致），非中文路径引入 |

## 3. 可直接合入 `scripts/launch_gpurouter.bat` 的环境变量清单

> 原则：**只隔离路径，不改 CuPy 行为；所有新目录由脚本自建，失败不弹窗、不写系统环境变量。**

```bat
@echo off
setlocal EnableExtensions

REM ---- 1) 运行时根目录必须纯英文无空格（可用 %~dp0 或固定 ASCII 目录）----
set "GPUR_HOME=%~dp0"
if "%GPUR_HOME:~-1%"=="\" set "GPUR_HOME=%GPUR_HOME:~0,-1%"

REM ---- 2) 纯英文隔离目录（自动创建，不污染系统 TEMP）----
set "GPUR_ASCII=%LOCALAPPDATA%\GPURouter\run"
if not exist "%GPUR_ASCII%\tmp"        mkdir "%GPUR_ASCII%\tmp"        >nul 2>&1
if not exist "%GPUR_ASCII%\cupy_cache" mkdir "%GPUR_ASCII%\cupy_cache" >nul 2>&1

REM ---- 3) 关键隔离：TEMP/TMP 必须纯英文（NVRTC 主凶）----
set "TEMP=%GPUR_ASCII%\tmp"
set "TMP=%GPUR_ASCII%\tmp"
set "CUPY_CACHE_DIR=%GPUR_ASCII%\cupy_cache"
set "TMPDIR=%GPUR_ASCII%\tmp"

REM ---- 4) UTF-8 输出，避免 GBK 打印异常时二次崩溃/乱码 ----
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

REM ---- 5) 若便携包目录仍含中文：把源码包挂到 ASCII junction，并让 PYTHONPATH 走它 ----
REM   例：mklink /J "%GPUR_ASCII%\src" "D:\中文路径\gpurouter_portable"
REM set "PYTHONPATH=%GPUR_ASCII%\src"
REM set "GPUROUTER_HOME=%GPUR_ASCII%\src"

REM ---- 6) 可选：CUDA_PATH 缺失时消除 CuPy 启动告警（不设也不影响 NVRTC）----
REM set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x"

REM ---- 7) 启动 ----
cd /d "%GPUR_HOME%"
python -m gpurouter.cli %*
```

最小必需项（缺一不可）：
1. `TEMP`、`TMP` → 纯英文无空格目录（**必须**）
2. `PYTHONUTF8=1`（强烈建议，消除 GBK 乱码二次异常）
3. CuPy / 运行时安装路径 → 纯英文（**必须**；中文便携包用 `mklink /J` ASCII junction 映射）
4. `CUPY_CACHE_DIR` → 纯英文（建议，非致命）
5. `PYTHONPATH` → 指向 ASCII junction 的源码目录（便携包目录含中文时必需）

## 4. 复现/验证脚本与日志
- `run_cn_verify.py` — 四步自动验证（A 复现 / B 隔离 RawKernel / C 真 GPU 整板布线 / D ExactDRC）
- `cn_path_verify_result.json` — 结构化结果
- `run_cn_verify.log` — 完整输出日志
- `test_cn_matrix.py` — 变量归因矩阵脚本
- `repro_engine_cn.log` — 引擎级复现日志
- 测试完成后已清理临时大文件（`portable_py/` 158MB 的 CuPy 副本、`route_out*/`、`临时目录 temp/` 内临时文件），仅保留脚本与日志。
