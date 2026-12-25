@echo off
setlocal EnableExtensions
chcp 65001 >nul
REM GPURouter v2.0 portable one-click launcher (NVIDIA GPU only, MITNC-1.0)
REM Zero configuration on Chinese username paths:
REM   * picks the bundled venv python (or falls back to py -3)
REM   * locks TEMP / TMP / TMPDIR / CUPY_CACHE_DIR to a pure-ASCII runtime root
REM     (NVRTC writes its generated .cu file into TEMP; a CJK TEMP is the
REM     primary cause of "Catastrophic error: cannot open source file ...cubin.cu")
REM   * sets PYTHONPATH to the venv's site-packages (via an ASCII junction when
REM     the install path contains non-ASCII characters)
REM   * sets PYTHONUTF8=1 and PYTHONIOENCODING=utf-8 to avoid cp936 mangling
REM All paths are resolved relative to this script; no hard-coded drive/user.

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%ROOT%\python.exe"
if not exist "%PY%" for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do set "PY=%%P"
if not exist "%PY%" (
  echo [GPURouter] Python 3.11+ not found. Please install Python or use the portable package.
  exit /b 2
)

REM ---- Chinese-path NVRTC isolation: pure-ASCII runtime root (never CJK) ----
set "GPUR_ASCII="
if defined GPUROUTER_ASCII_ROOT call :try_ascii "%GPUROUTER_ASCII_ROOT%"
if not defined GPUR_ASCII if defined ProgramData call :try_ascii "%ProgramData%\GPURouter\run"
if not defined GPUR_ASCII if defined PUBLIC call :try_ascii "%PUBLIC%\GPURouter\run"
if not defined GPUR_ASCII if defined SystemDrive call :try_ascii "%SystemDrive%\GPURouter\run"
if not defined GPUR_ASCII call :try_ascii "%LOCALAPPDATA%\GPURouter\run"
if not defined GPUR_ASCII call :try_ascii "%USERPROFILE%\GPURouter\run"
if not defined GPUR_ASCII (
  echo [GPURouter] No writable pure-ASCII runtime directory found for TEMP/TMP.
  echo [GPURouter] Set GPUROUTER_ASCII_ROOT to an ASCII-only writable folder and retry.
  exit /b 3
)
set "TEMP=%GPUR_ASCII%\tmp"
set "TMP=%GPUR_ASCII%\tmp"
set "TMPDIR=%GPUR_ASCII%\tmp"
set "CUPY_CACHE_DIR=%GPUR_ASCII%\cupy_cache"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

REM Chinese-path CuPy/NVRTC JIT fix: explicit venv site-packages on PYTHONPATH.
for /f "usebackq delims=" %%S in (`call "%PY%" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])" 2^>nul`) do set "SITE=%%S"
if defined SITE call :ascii_junction "%SITE%"
if defined SITE set "PYTHONPATH=%SITE%;%PYTHONPATH%"

"%PY%" -c "from gpurouter.gpu_gate import check_nvidia_gate, NO_GPU_MESSAGE; import sys; g=check_nvidia_gate(); print(NO_GPU_MESSAGE if not g['ok'] else ('[GPURouter] NVIDIA GPU ready: '+str(g['gpu_name']))) if not g['ok'] else None; sys.exit(0 if g['ok'] else 2)" || exit /b 2

echo [GPURouter] Starting companion sidebar (MITNC-1.0 / NO CLAUDE)...
"%PY%" -m gpurouter.sidebar_app %*
exit /b %ERRORLEVEL%

REM ---- helpers -------------------------------------------------------------
:try_ascii
REM Accept %1 only when it is pure ASCII and the tmp/cupy_cache dirs can be made.
set "GPUR_OK="
for /f "usebackq delims=" %%A in (`call "%PY%" -c "import sys; p=sys.argv[1]; print('1' if p and all(ord(c)<128 for c in p) else '0')" "%~1" 2^>nul`) do set "GPUR_OK=%%A"
if not "%GPUR_OK%"=="1" goto :eof
if not exist "%~1\tmp" mkdir "%~1\tmp" >nul 2>&1
if not exist "%~1\cupy_cache" mkdir "%~1\cupy_cache" >nul 2>&1
if exist "%~1\tmp" if exist "%~1\cupy_cache" set "GPUR_ASCII=%~1"
goto :eof

:ascii_junction
REM If the site-packages path is non-ASCII, expose it through an ASCII junction.
set "SITE=%~1"
set "GPUR_OK="
for /f "usebackq delims=" %%A in (`call "%PY%" -c "import sys; p=sys.argv[1]; print('1' if p and all(ord(c)<128 for c in p) else '0')" "%SITE%" 2^>nul`) do set "GPUR_OK=%%A"
if "%GPUR_OK%"=="1" goto :eof
set "JL=%GPUR_ASCII%\site-packages"
if not exist "%JL%\cupy" mklink /J "%JL%" "%SITE%" >nul 2>&1
if exist "%JL%\cupy" set "SITE=%JL%"
goto :eof
