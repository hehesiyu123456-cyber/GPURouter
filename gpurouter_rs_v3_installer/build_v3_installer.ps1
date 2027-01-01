param(
    [Parameter(Mandatory = $true)]
    [string]$ExePath,

    [string]$Version = "2.4.2",

    [string]$OutDir = "$PSScriptRoot\out",

    [string]$EextPath = "$PSScriptRoot\gpurouter-lceda-plugin-v2.4.2.eext",

    [string]$IcoPath = "$PSScriptRoot\..\gpurouter_rs_v3\crates\gpurouter-webview\assets\gpurouter.ico",

    [string]$LogoSvgPath = "$PSScriptRoot\..\gpurouter_rs_v3\crates\gpurouter-webview\assets\logo-mark.svg",

    [string]$LicensePath = "$PSScriptRoot\LICENSE",

    [string]$IsccPath = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ExePath)) { throw "ExePath not found: $ExePath" }
if (-not (Test-Path $EextPath)) { throw "EextPath not found: $EextPath" }
if (-not (Test-Path $IcoPath)) { throw "IcoPath not found: $IcoPath" }
if (-not (Test-Path $LogoSvgPath)) { throw "LogoSvgPath not found: $LogoSvgPath" }
if (-not (Test-Path $LicensePath)) { throw "LicensePath not found: $LicensePath" }
if (-not (Test-Path $IsccPath)) {
    $cmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if ($cmd) { $IsccPath = $cmd.Source } else { throw "ISCC.exe not found: $IsccPath" }
}

$WorkRoot = $PSScriptRoot
$StageDir = Join-Path $WorkRoot "stage"
$AssetsDir = Join-Path $WorkRoot "assets"

if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir, (Join-Path $StageDir "assets"), (Join-Path $StageDir "plugin"), $AssetsDir, $OutDir | Out-Null

# Stage minimal zero-Python payload
Copy-Item $ExePath (Join-Path $StageDir "gpurouter.exe") -Force
Copy-Item $LicensePath (Join-Path $StageDir "LICENSE") -Force
Copy-Item $IcoPath (Join-Path $StageDir "assets\gpurouter.ico") -Force
Copy-Item $LogoSvgPath (Join-Path $StageDir "assets\logo-mark.svg") -Force
# Copy .eext under the canonical filename expected by /api/plugin/eext-info
Copy-Item $EextPath (Join-Path $StageDir "plugin\gpurouter-lceda-plugin.eext") -Force

# Prepare wizard assets (copy icon + generate crisp 7x7 dot-halberd BMPs with zero text)
Copy-Item $IcoPath (Join-Path $AssetsDir "gpurouter.ico") -Force
$sideBmp = Join-Path $AssetsDir "wizard_side.bmp"
$smallBmp = Join-Path $AssetsDir "wizard_small.bmp"

python -c @"
import struct

# Official 7x7 dot-halberd mark coordinates inside 9x9 viewBox
DARK = {(5,1),(5,2),(5,3),(1,4),(2,4),(3,4),(4,4),(5,4),(6,4),(7,4),(4,5),(5,5),(4,6),(5,6),(5,7)}
LIGHT = {(gx,gy) for gx in range(1,8) for gy in range(1,8) if (gx,gy) not in DARK}

def render_bmp(path, w, h, bg, fg_dark, fg_light, cx, cy, cell, r_dark, r_light):
    row_stride = (w * 3 + 3) & ~3
    buf = bytearray(row_stride * h)
    # Fill background (BGR)
    for y in range(h):
        base = y * row_stride
        for x in range(w):
            buf[base + x*3:base + x*3 + 3] = bytes((bg[2], bg[1], bg[0]))
    # Draw circles
    def draw_circle(px, py, r, color):
        r2 = r * r
        y0 = max(0, int(py - r - 1))
        y1 = min(h - 1, int(py + r + 1))
        x0 = max(0, int(px - r - 1))
        x1 = min(w - 1, int(px + r + 1))
        bgr = bytes((color[2], color[1], color[0]))
        for y in range(y0, y1 + 1):
            dy = y - py
            by = (h - 1 - y) * row_stride  # bottom-up BMP
            for x in range(x0, x1 + 1):
                dx = x - px
                if dx*dx + dy*dy <= r2:
                    buf[by + x*3:by + x*3 + 3] = bgr
    for gx, gy in LIGHT:
        draw_circle(cx + (gx - 4.0) * cell, cy + (gy - 4.0) * cell, r_light, fg_light)
    for gx, gy in DARK:
        draw_circle(cx + (gx - 4.0) * cell, cy + (gy - 4.0) * cell, r_dark, fg_dark)
    file_size = 54 + len(buf)
    header = struct.pack('<2sIHHI', b'BM', file_size, 0, 0, 54)
    dib = struct.pack('<IIIHHIIIIII', 40, w, h, 1, 24, 0, len(buf), 2835, 2835, 0, 0)
    with open(path, 'wb') as f:
        f.write(header + dib + buf)

render_bmp(r'$sideBmp', 164, 314, (243,244,246), (17,17,17), (200,200,200), 82.0, 140.0, 14.0, 5.4, 3.5)
render_bmp(r'$smallBmp', 55, 58, (255,255,255), (17,17,17), (200,200,200), 27.5, 29.0, 6.0, 2.3, 1.5)
"@
if ($LASTEXITCODE -ne 0) { throw "Failed to generate wizard BMP assets" }

# Assert zero Python / NVRTC / pyd / cupy in staging directory
$bad = Get-ChildItem -Path $StageDir -Recurse -File | Where-Object {
    $_.Name -match '(?i)^(python|nvrtc|cupy)|\.pyd$'
}
if ($bad) {
    throw "Forbidden runtime files detected in stage: $($bad.FullName -join ', ')"
}

# Build installer in an ASCII temp dir first (avoids Windows EndUpdateResource error 110 on AV/Unicode paths), then move to OutDir
$issPath = Join-Path $WorkRoot "GPURouter_v3.iss"
$tmpOut = Join-Path $env:TEMP ("gpurouter_iscc_out_" + [System.Diagnostics.Process]::GetCurrentProcess().Id)
New-Item -ItemType Directory -Force -Path $tmpOut | Out-Null
try {
    & $IsccPath "/DStageDir=$StageDir" "/DOutDir=$tmpOut" "/DAssetsDir=$AssetsDir" "/DAppVersion=$Version" $issPath
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed with exit code $LASTEXITCODE" }
    $builtExe = Join-Path $tmpOut "GPURouter-v$Version-Setup.exe"
    $setupExe = Join-Path $OutDir "GPURouter-v$Version-Setup.exe"
    Move-Item -Path $builtExe -Destination $setupExe -Force
} finally {
    Remove-Item -Recurse -Force $tmpOut -ErrorAction SilentlyContinue
}
if (-not (Test-Path $setupExe)) { throw "Expected installer missing: $setupExe" }
$bytes = (Get-Item $setupExe).Length
$sha = (Get-FileHash -Path $setupExe -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "INSTALLER_OK=$setupExe"
Write-Host "INSTALLER_BYTES=$bytes"
Write-Host "INSTALLER_SHA256=$sha"
