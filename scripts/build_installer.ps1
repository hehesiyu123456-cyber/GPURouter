<#
.SYNOPSIS
  Build standalone single-file GPURouter v2.0 Windows installer (Inno Setup 6).
.DESCRIPTION
  1. Stages a clean self-contained Python 3.12 + CuPy CUDA 12 + PyWebView runtime
     plus app code, brand assets, built .eext plugin, and native GPURouter.exe launcher.
  2. Verifies the staged runtime under a stripped PATH (no system Python) and runs
     a real GPU routing smoke test on example.dsn when available.
  3. Compiles scripts\gpurouter_setup.iss via ISCC.exe to produce
     <OutDir>\GPURouter-v<Version>-Setup.exe and prints size + SHA-256.
  Zero hard-coded author paths.
#>
param(
    [string]$Repo = (Split-Path -Parent $PSScriptRoot),
    [string]$StageDir = "",
    [string]$OutDir = "",
    [string]$Python = "",
    [string]$Iscc = "",
    [string]$Version = "2.0.0-beta",
    [string]$SampleDsn = "",
    [switch]$SkipGpuTest,
    [switch]$SkipCompile
)

$ErrorActionPreference = "Stop"

$ParentDir = Split-Path -Parent $Repo
if (-not $StageDir) { $StageDir = Join-Path $ParentDir "scratch\installer_stage" }
if (-not $OutDir) { $OutDir = Join-Path $ParentDir "dist" }
if (-not $SampleDsn) {
    $candidateDsn = Join-Path $ParentDir "scratch\item29\probe\example.dsn"
    if (Test-Path $candidateDsn) { $SampleDsn = $candidateDsn }
}

# Resolve Python 3.12
if (-not $Python) {
    $pyCmd = Get-Command python.exe -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notmatch 'WindowsApps' } |
        Select-Object -First 1
    if ($pyCmd) { $Python = $pyCmd.Source }
}
if (-not $Python -or -not (Test-Path $Python)) {
    throw "Python interpreter not found. Pass -Python <path>."
}
$PyRoot = Split-Path -Parent $Python
Write-Host "[1/5] Using Python: $Python (root: $PyRoot)"

# Resolve csc.exe (.NET Framework 4.x)
$Csc = Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $Csc)) {
    throw "csc.exe not found at $Csc"
}

# Resolve ISCC.exe (Inno Setup 6)
if (-not $Iscc -and -not $SkipCompile) {
    $isccCmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($isccCmd) { $Iscc = $isccCmd.Source }
    if (-not $Iscc) {
        $candidates = @(
            (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
            (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
            (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe")
        )
        foreach ($c in $candidates) {
            if ($c -and (Test-Path $c)) { $Iscc = $c; break }
        }
    }
    if (-not $Iscc -or -not (Test-Path $Iscc)) {
        throw "Inno Setup 6 ISCC.exe not found. Pass -Iscc <path>."
    }
}
if ($Iscc) { Write-Host "[1/5] Using ISCC: $Iscc" }

function Copy-TreeClean {
    param(
        [string]$Src,
        [string]$Dst,
        [string[]]$ExcludeDirs = @("__pycache__", "tests", "test"),
        [string[]]$ExcludeFiles = @("*.pyc", "*.pyo", "*.pdb")
    )
    if (-not (Test-Path $Src)) { return }
    New-Item -ItemType Directory -Force -Path $Dst | Out-Null
    $rcArgs = @($Src, $Dst, "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/NC", "/NS", "/NP", "/R:2", "/W:1")
    if ($ExcludeDirs.Count -gt 0) {
        $rcArgs += "/XD"
        $rcArgs += $ExcludeDirs
    }
    if ($ExcludeFiles.Count -gt 0) {
        $rcArgs += "/XF"
        $rcArgs += $ExcludeFiles
    }
    & robocopy @rcArgs | Out-Null
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy failed ($LASTEXITCODE) copying $Src -> $Dst"
    }
}

# Clean stage directory
Write-Host "[2/5] Staging self-contained runtime into $StageDir ..."
if (Test-Path $StageDir) {
    Remove-Item -Recurse -Force $StageDir
}
$RuntimeDir = Join-Path $StageDir "runtime"
$RuntimeLib = Join-Path $RuntimeDir "Lib"
$RuntimeSP  = Join-Path $RuntimeLib "site-packages"
$AppDir     = Join-Path $StageDir "app"
$PluginDir  = Join-Path $StageDir "plugin"
New-Item -ItemType Directory -Force -Path $RuntimeDir, $RuntimeLib, $RuntimeSP, $AppDir, $PluginDir | Out-Null

# Core Python binaries & DLLs
$coreFiles = @("python.exe", "pythonw.exe", "python312.dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt")
foreach ($f in $coreFiles) {
    $src = Join-Path $PyRoot $f
    if (Test-Path $src) {
        Copy-Item -Force $src (Join-Path $RuntimeDir $f)
    }
}
Copy-TreeClean (Join-Path $PyRoot "DLLs") (Join-Path $RuntimeDir "DLLs") @("__pycache__") @("*.pdb", "*.pyc")
Copy-TreeClean (Join-Path $PyRoot "Lib") $RuntimeLib @("__pycache__", "site-packages", "test", "tests", "tkinter", "idlelib", "turtledemo", "ensurepip", "venv") @("*.pyc", "*.pyo", "*.pdb")

# Required site-packages only
$SrcSP = Join-Path $PyRoot "Lib\site-packages"
$reqDirs = @(
    "cupy", "cupy_backends", "cupyx", "cuda", "fastrlock",
    "numpy", "numpy.libs",
    "scipy", "scipy.libs",
    "shapely", "shapely.libs",
    "psutil", "webview", "pythonnet", "clr_loader",
    "proxy_tools", "PIL", "cffi", "pycparser"
)
foreach ($d in $reqDirs) {
    $s = Join-Path $SrcSP $d
    if (Test-Path $s) {
        Copy-TreeClean $s (Join-Path $RuntimeSP $d) @("__pycache__") @("*.pyc", "*.pyo", "*.pdb")
    }
}

$reqFiles = @("pynvml.py", "bottle.py", "clr.py", "typing_extensions.py")
foreach ($f in $reqFiles) {
    $s = Join-Path $SrcSP $f
    if (Test-Path $s) {
        Copy-Item -Force $s (Join-Path $RuntimeSP $f)
    }
}
Get-ChildItem -Path $SrcSP -Filter "_cffi_backend*.pyd" -File | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $RuntimeSP $_.Name)
}

# Dist-info metadata for required packages (small; preserves importlib.metadata lookups)
$distPatterns = @(
    "cupy_cuda12x-*.dist-info", "cuda_pathfinder-*.dist-info", "fastrlock-*.dist-info",
    "numpy-*.dist-info", "scipy-*.dist-info", "shapely-*.dist-info",
    "psutil-*.dist-info", "nvidia_ml_py-*.dist-info", "pywebview-*.dist-info",
    "pythonnet-*.dist-info", "clr_loader-*.dist-info", "bottle-*.dist-info",
    "proxy_tools-*.dist-info", "pillow-*.dist-info", "cffi-*.dist-info",
    "pycparser-*.dist-info", "typing_extensions-*.dist-info"
)
foreach ($pat in $distPatterns) {
    Get-ChildItem -Path $SrcSP -Filter $pat -Directory -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-TreeClean $_.FullName (Join-Path $RuntimeSP $_.Name) @() @()
    }
}

# Minimal NVIDIA CUDA 12 runtime packages (skip ~2 GB cublas/cusolver/cusparse/cufft/curand)
$SrcNvidia = Join-Path $SrcSP "nvidia"
$DstNvidia = Join-Path $RuntimeSP "nvidia"
if (Test-Path $SrcNvidia) {
    New-Item -ItemType Directory -Force -Path $DstNvidia | Out-Null
    $nvInit = Join-Path $SrcNvidia "__init__.py"
    if (Test-Path $nvInit) { Copy-Item -Force $nvInit (Join-Path $DstNvidia "__init__.py") }
    foreach ($sub in @("cuda_nvrtc", "cuda_runtime", "nvjitlink")) {
        $s = Join-Path $SrcNvidia $sub
        if (Test-Path $s) {
            Copy-TreeClean $s (Join-Path $DstNvidia $sub) @("__pycache__") @("*.pyc", "*.pyo", "*.pdb", "*.lib")
        }
    }
}

# Copy app code, config, brand assets, license
Copy-TreeClean (Join-Path $Repo "gpurouter") (Join-Path $AppDir "gpurouter") @("__pycache__", "jobs") @("*.pyc", "*.pyo")
if (Test-Path (Join-Path $Repo "config")) {
    Copy-TreeClean (Join-Path $Repo "config") (Join-Path $AppDir "config") @("__pycache__") @("*.pyc")
}
Copy-TreeClean (Join-Path $Repo "assets\brand") (Join-Path $AppDir "assets\brand") @() @()
Get-ChildItem -Path $Repo -Filter "LICENSE*" -File -ErrorAction SilentlyContinue | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $AppDir $_.Name)
}

# Copy built .eext plugin
$eextSrc = Join-Path $Repo "extension\lceda-plugin\dist\gpurouter-lceda-plugin.eext"
if (-not (Test-Path $eextSrc)) {
    throw "Built .eext plugin not found at $eextSrc"
}
Copy-Item -Force $eextSrc (Join-Path $PluginDir "gpurouter-lceda-plugin.eext")

# Compile native GPURouter.exe GUI launcher
Write-Host "[3/5] Compiling native GPURouter.exe launcher ..."
$icoPath = Join-Path $Repo "assets\brand\gpurouter.ico"
$csPath  = Join-Path $PSScriptRoot "GPURouterLauncher.cs"
$exeOut  = Join-Path $StageDir "GPURouter.exe"
& $Csc /nologo /target:winexe /optimize+ /platform:x64 /win32icon:$icoPath /out:$exeOut $csPath
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $exeOut)) {
    throw "csc.exe failed compiling GPURouter.exe (exit $LASTEXITCODE)"
}

$stageBytes = (Get-ChildItem -Path $StageDir -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("      Staged size: {0:N1} MB" -f ($stageBytes / 1MB))

# Clean-environment standalone test with stripped PATH
if (-not $SkipGpuTest) {
    Write-Host "[4/5] Running clean-env stripped-PATH standalone GPU test ..."
    $oldPath = $env:PATH
    $oldPyPath = $env:PYTHONPATH
    $oldTemp = $env:TEMP
    $oldTmp = $env:TMP
    $oldCupy = $env:CUPY_CACHE_DIR
    $oldUtf8 = $env:PYTHONUTF8
    $oldNoUser = $env:PYTHONNOUSERSITE
    $asciiBase = if ($env:ProgramData -and ($env:ProgramData -notmatch '[^\x00-\x7F]')) { $env:ProgramData } elseif ($env:PUBLIC -and ($env:PUBLIC -notmatch '[^\x00-\x7F]')) { $env:PUBLIC } else { "$env:SystemDrive\" }
    $testRunRoot = Join-Path $asciiBase "GPURouter\build_test"
    $testTmp = Join-Path $testRunRoot "tmp"
    $testCache = Join-Path $testRunRoot "cupy_cache"
    $testOutSes = Join-Path $testRunRoot "out.ses"
    $asciiSpLink = Join-Path $testRunRoot "site-packages"
    $asciiAppLink = Join-Path $testRunRoot "app"
    if (Test-Path $testRunRoot) {
        # Remove junctions first without recursing into targets
        foreach ($lk in @($asciiSpLink, $asciiAppLink)) {
            if (Test-Path $lk) { cmd /c rmdir "$lk" 2>$null | Out-Null }
        }
        Remove-Item -Recurse -Force $testRunRoot -ErrorAction SilentlyContinue
    }
    New-Item -ItemType Directory -Force -Path $testTmp, $testCache | Out-Null
    $testSP = $RuntimeSP
    $testApp = $AppDir
    if ($RuntimeSP -match '[^\x00-\x7F]') {
        cmd /c mklink /J "$asciiSpLink" "$RuntimeSP" | Out-Null
        if (Test-Path $asciiSpLink) { $testSP = $asciiSpLink }
    }
    if ($AppDir -match '[^\x00-\x7F]') {
        cmd /c mklink /J "$asciiAppLink" "$AppDir" | Out-Null
        if (Test-Path $asciiAppLink) { $testApp = $asciiAppLink }
    }
    try {
        $nvrtcBin = Join-Path $testSP "nvidia\cuda_nvrtc\bin"
        $cudartBin = Join-Path $testSP "nvidia\cuda_runtime\bin"
        $nvjitBin = Join-Path $testSP "nvidia\nvjitlink\bin"
        $env:PATH = "$nvrtcBin;$cudartBin;$nvjitBin;$RuntimeDir;C:\Windows\System32;C:\Windows"
        $env:PYTHONPATH = "$testApp;$testSP"
        $env:TEMP = $testTmp
        $env:TMP = $testTmp
        $env:TMPDIR = $testTmp
        $env:CUPY_CACHE_DIR = $testCache
        $env:GPUROUTER_ASCII_ROOT = $testRunRoot
        $env:PYTHONUTF8 = "1"
        $env:PYTHONIOENCODING = "utf-8"
        $env:PYTHONNOUSERSITE = "1"

        $stagedPy = Join-Path $RuntimeDir "python.exe"
        $gateCode = "import json; from gpurouter.gpu_gate import check_nvidia_gate; r = check_nvidia_gate(); print(json.dumps(r, ensure_ascii=False)); raise SystemExit(0 if r.get('ok') else 2)"
        $gateOut = & $stagedPy -c $gateCode
        Write-Host "      gpu_gate: $gateOut"
        if ($LASTEXITCODE -ne 0) { throw "Staged gpu_gate failed!" }

        if ($SampleDsn -and (Test-Path $SampleDsn)) {
            $routeCode = @'
import sys, json
from pathlib import Path
from gpurouter.io.dsn_io import load_dsn
from gpurouter.core.constraints import ConstraintsSet
from gpurouter.core.license_guard import DevUnrestrictedPolicy
from gpurouter.engine.pipeline import EngineConfig, RoutingEngine, create_default_bus
from gpurouter.io.ses_io import export_ses

dsn, out_ses = sys.argv[1], sys.argv[2]
board = load_dsn(dsn)
constraints = ConstraintsSet.from_board_defaults(board)
cfg = EngineConfig(prefer_gpu=True, max_iters=6, final_legalize=True)
engine = RoutingEngine(config=cfg, license_policy=DevUnrestrictedPolicy(), plugin_bus=create_default_bus())
res = engine.route_board(board, constraints)
export_ses(out_ses, board, res)
size = Path(out_ses).stat().st_size if Path(out_ses).is_file() else 0
print(json.dumps({'ok': size > 0, 'ses_bytes': size, 'tracks': len(getattr(res, 'tracks', []) or []), 'vias': len(getattr(res, 'vias', []) or []), 'unrouted': len(getattr(res, 'unrouted', []) or [])}))
if size <= 0:
    raise SystemExit(3)
'@
            $routeOut = & $stagedPy -c $routeCode $SampleDsn $testOutSes
            Write-Host "      route_test: $routeOut"
            if ($LASTEXITCODE -ne 0) { throw "Staged GPU routing smoke test failed!" }
        } else {
            Write-Host "      (No sample DSN found; skipped routing smoke test)"
        }
    } finally {
        foreach ($lk in @($asciiSpLink, $asciiAppLink)) {
            if (Test-Path $lk) { cmd /c rmdir "$lk" 2>$null | Out-Null }
        }
        $env:PATH = $oldPath
        $env:PYTHONPATH = $oldPyPath
        $env:TEMP = $oldTemp
        $env:TMP = $oldTmp
        $env:CUPY_CACHE_DIR = $oldCupy
        $env:PYTHONUTF8 = $oldUtf8
        $env:PYTHONNOUSERSITE = $oldNoUser
    }
} else {
    Write-Host "[4/5] Skipped standalone GPU test (-SkipGpuTest)."
}

if ($SkipCompile) {
    Write-Host "[5/5] Skipped ISCC compile (-SkipCompile)."
    exit 0
}

Write-Host "[5/5] Compiling single-file installer with Inno Setup 6 ..."
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$issPath = Join-Path $PSScriptRoot "gpurouter_setup.iss"
& $Iscc "/DRepoDir=$Repo" "/DStageDir=$StageDir" "/DOutDir=$OutDir" "/DAppVersion=$Version" $issPath
if ($LASTEXITCODE -ne 0) {
    throw "ISCC.exe failed (exit $LASTEXITCODE)"
}

$setupExe = Join-Path $OutDir ("GPURouter-v{0}-Setup.exe" -f $Version)
if (-not (Test-Path $setupExe)) {
    throw "Expected installer not found: $setupExe"
}
$fi = Get-Item $setupExe
$hash = (Get-FileHash -Path $setupExe -Algorithm SHA256).Hash
Write-Host ("=== BUILD OK ===")
Write-Host ("Installer: {0}" -f $fi.FullName)
Write-Host ("Size:      {0:N2} MB ({1} bytes)" -f ($fi.Length / 1MB), $fi.Length)
Write-Host ("SHA-256:   {0}" -f $hash)
