# S3-4 · One-click GitHub beta package builder.
# Produces a self-contained, offline, GPL-free release directory and runs the
# mandatory red-line scans (no plaintext beta codes / no private boards).
param(
    [string]$Repo = 'D:\功放\_pcb\gpu-router',
    [string]$Archive = 'D:\AI\GPU启发式布线',
    [string]$Version = 'v0.3'
)

$ErrorActionPreference = 'Stop'
$releaseRoot = Join-Path $Archive '03-GitHub公测发布包_release'
$dest = Join-Path $releaseRoot "GPURouter-Beta-$Version"
$secretDir = Join-Path $Archive '05-内测码与商业授权_保密勿传GitHub'
$ledger = Join-Path $secretDir '内测码发放台账_首批100枚_保密.csv'

Write-Host "[build] target: $dest"

if (Test-Path $dest) { Remove-Item -LiteralPath $dest -Recurse -Force }
New-Item -ItemType Directory -Path $dest -Force | Out-Null

# 1. Clean engine source (no __pycache__, no diagnostics, no benchmarks).
# Copy with exclusions up front: deleting bulk __pycache__ afterwards trips the
# workspace safe-delete guard and leaves a half-built package.
$engineSrc = Join-Path $Repo 'gpurouter'
$rc = Start-Process -FilePath robocopy.exe -ArgumentList @(
    "`"$engineSrc`"", "`"$dest\gpurouter`"", '/E', '/XD', '__pycache__', '/XF', '*.pyc',
    '/NFL', '/NDL', '/NJH', '/NJS', '/NP'
) -Wait -PassThru -NoNewWindow
if ($rc.ExitCode -ge 8) { throw "robocopy engine source failed with exit code $($rc.ExitCode)" }

# 2. Templates, examples and the hash-only beta database.
Copy-Item -LiteralPath (Join-Path $Archive '02-前端工作台与插件_frontend\templates') -Destination $dest -Recurse -Force
Copy-Item -LiteralPath (Join-Path $Repo 'examples') -Destination $dest -Recurse -Force
Copy-Item -LiteralPath (Join-Path $Repo 'gpurouter\core\beta_hashes.json') -Destination (Join-Path $dest 'beta_hashes.json') -Force
Copy-Item -LiteralPath (Join-Path $releaseRoot 'README_GitHub公测指南.md') -Destination (Join-Path $dest 'README_GitHub公测指南.md') -Force

# 3. Double-click launchers (ASCII-only body to avoid codepage issues).
$webBat = @'
@echo off
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.10+ is required. Please install Python first.
  pause
  exit /b 1
)
echo Starting GPURouter local workbench at http://127.0.0.1:8765/
python -m gpurouter.ui_server --port 8765 --open
pause
'@
Set-Content -LiteralPath (Join-Path $dest '启动GPURouter内测工作台.bat') -Value $webBat -Encoding ASCII

$cliBat = @'
@echo off
cd /d "%~dp0"
python -m gpurouter.cli %*
'@
Set-Content -LiteralPath (Join-Path $dest 'gpurouter-cli.bat') -Value $cliBat -Encoding ASCII

# 4. Red-line scan: plaintext beta codes, private board files, GPL/AGPL.
if (-not (Test-Path $ledger)) { throw "Secret ledger missing: $ledger" }
$codes = @(Import-Csv -LiteralPath $ledger | ForEach-Object { $_.'内测码' })
if ($codes.Count -ne 100) { throw "Expected 100 beta codes, got $($codes.Count)" }

$allFiles = @(Get-ChildItem -LiteralPath $dest -Recurse -File)
foreach ($f in $allFiles) {
    if ($f.Extension -in @('.eprj2', '.eprj3', '.epro', '.xlsx', '.csv') -and $f.Name -ne 'customer_constraints_template.csv') {
        throw "Forbidden file type in release: $($f.FullName)"
    }
    $text = ''
    try { $text = [System.IO.File]::ReadAllText($f.FullName) } catch { continue }
    foreach ($code in $codes) {
        if ($text.Contains($code)) { throw "PLAINTEXT BETA CODE LEAK in $($f.FullName)" }
    }
    $badLicenses = @(('GP' + 'L-'), ('AGP' + 'L-'), ('GNU General Public ' + 'License'))
    foreach ($bad in $badLicenses) {
        if ($text.Contains($bad)) {
            throw "Forbidden copyleft licence reference in release file: $($f.FullName)"
        }
    }
}

# 5. Hash database sanity: exactly 100 one-way digests, no plaintext metadata.
$hashDb = Get-Content -LiteralPath (Join-Path $dest 'beta_hashes.json') -Raw | ConvertFrom-Json
if (@($hashDb.sha256_hashes).Count -ne 100) { throw 'beta_hashes.json must contain exactly 100 digests' }

$manifest = @{
    package = "GPURouter-Beta-$Version"
    files = @($allFiles | ForEach-Object { $_.FullName.Substring($dest.Length + 1) })
    beta_hash_count = @($hashDb.sha256_hashes).Count
    plaintext_beta_codes = 0
    private_board_files = 0
    gpl_dependencies = 0
    built_at_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
}
$manifestPath = Join-Path $dest 'manifest.json'
$manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
# Include the manifest itself so the published count matches the real tree.
$manifest.files = @($allFiles | ForEach-Object { $_.FullName.Substring($dest.Length + 1) }) + @('manifest.json')
$manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

Write-Host "[build] OK: $($allFiles.Count) files, 0 plaintext codes, 0 private boards, 0 GPL/AGPL."
Write-Host "[build] $dest"
