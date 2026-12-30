<#
.SYNOPSIS
  GPURouter v2.0 clean-install self-check (read-only, pure CPU, MITNC-1.0).
.DESCRIPTION
  Checks Python dependencies, NVIDIA GPU/driver/CuPy readiness, .eext plugin
  archive integrity, and C1 hard-coded author-path violations.
  Emits a PASS/FAIL checklist and exits 0 only when every item passes.
#>
param(
    [string]$Repo = (Split-Path -Parent $PSScriptRoot),
    [string]$Python = ""
)

$ErrorActionPreference = "Continue"
$results = New-Object System.Collections.Generic.List[object]

function Add-Check {
    param([string]$Name, [bool]$Ok, [string]$Detail)
    $status = if ($Ok) { "PASS" } else { "FAIL" }
    $script:results.Add([pscustomobject]@{ Status = $status; Item = $Name; Detail = $Detail })
}

if (-not $Python) {
    $candidate = Join-Path $Repo ".venv\Scripts\python.exe"
    $parenVenv = Join-Path (Split-Path -Parent $Repo) ".venv\Scripts\python.exe"
    $Python = "python"
    foreach ($c in @($candidate, $parenVenv)) {
        if (Test-Path $c) { $Python = $c; break }
    }
}

# 1. Dependencies
# NOTE: PowerShell 5.1 strips double quotes from native-exe arguments, so the
# probe uses single-quoted Python literals only (double quotes would turn
# ``mods = ["numpy", ...]`` into ``mods = [numpy, ...]`` and silently break).
$depCode = @'
import sys, json
mods = ['numpy', 'scipy', 'shapely', 'psutil', 'pynvml', 'cupy']
missing = []
for m in mods:
    try:
        __import__(m)
    except Exception:
        missing.append(m)
print(json.dumps({'python': sys.version.split()[0], 'missing': missing}))
'@
$depOut = & $Python -c $depCode 2>$null
$dep = $null
try { $dep = ($depOut | Out-String | ConvertFrom-Json) } catch { $dep = $null }
if ($null -eq $dep -or $null -eq $dep.python) {
    Add-Check "Python 3.11+ & dependencies" $false ("cannot run python: " + [string]$depOut)
} else {
    $depMissing = @($dep.missing)
    Add-Check "Python 3.11+ & dependencies" ($depMissing.Count -eq 0) ("python=" + [string]$dep.python + " missing=" + ($depMissing -join ","))
}

# 2. NVIDIA GPU / driver / CuPy
$gpuCode = @'
import json
from gpurouter.gpu_gate import check_nvidia_gate
print(json.dumps(check_nvidia_gate(), ensure_ascii=False))
'@
$gpuOut = & $Python -c $gpuCode 2>$null
$gpu = $null
try { $gpu = ($gpuOut | Out-String | ConvertFrom-Json) } catch { $gpu = $null }
if ($null -eq $gpu) {
    Add-Check "NVIDIA GPU + CUDA (no CPU fallback)" $false ("gpu_gate failed: " + [string]$gpuOut)
} else {
    Add-Check "NVIDIA GPU + CUDA (no CPU fallback)" ([bool]$gpu.ok) ("gpu=" + [string]$gpu.gpu_name + " driver=" + [string]$gpu.driver_version + " reason=" + [string]$gpu.reason)
}

# 3. .eext archive integrity
$eext = Join-Path $Repo "extension\lceda-plugin\dist\gpurouter-lceda-plugin.eext"
if (Test-Path $eext) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zipBytes = [System.IO.Compression.ZipFile]::OpenRead($eext)
    try {
        $names = @($zipBytes.Entries | ForEach-Object { $_.FullName })
        $required = @("extension.json", "dist/index.js", "images/logo.png", "iframe/panel.html", "panel.html", "dist/panel.html", "README.md", "CHANGELOG.md", "LICENSE")
        $missing = @($required | Where-Object { $names -notcontains $_ })
        Add-Check ".eext archive integrity" ($missing.Count -eq 0) ("entries=" + $names.Count + " missing=" + [string]($missing -join ","))
    } finally { $zipBytes.Dispose() }
} else {
    Add-Check ".eext archive integrity" $false "missing $eext"
}

# 4. C1 hard-coded author paths (new release modules only)
$c1Files = @(
    "gpurouter\mcp_config.py", "gpurouter\mcp_server.py", "gpurouter\gpu_gate.py",
    "gpurouter\feedback.py", "gpurouter\cli.py", "scripts\launch_gpurouter.bat",
    "gpurouter\web\sidebar.html", "gpurouter\web\panel.html"
)
$forbidden = @('C:\Users\1\', 'C:\Users\Mayn\', 'D:\AI\GPU启发式布线软件\01', 'D:\功放\')
$hits = @()
foreach ($rel in $c1Files) {
    $p = Join-Path $Repo $rel
    if (Test-Path $p) {
        $txt = Get-Content -Raw -Encoding UTF8 $p
        foreach ($f in $forbidden) { if ($txt.Contains($f)) { $hits += "$rel contains $f" } }
    }
}
Add-Check "C1 hard-coded author paths zero violations" ($hits.Count -eq 0) ($(if ($hits.Count -eq 0) { "clean" } else { $hits -join "; " }))

Write-Host "=== GPURouter v2.0 release self-check ==="
foreach ($r in $results) {
    $color = if ($r.Status -eq "PASS") { "Green" } else { "Red" }
    Write-Host ("[{0}] {1} - {2}" -f $r.Status, $r.Item, $r.Detail) -ForegroundColor $color
}
$failed = @($results | Where-Object { $_.Status -eq "FAIL" }).Count
Write-Host ("Summary: {0} PASS / {1} FAIL" -f ($results.Count - $failed), $failed)
exit $(if ($failed -eq 0) { 0 } else { 1 })
