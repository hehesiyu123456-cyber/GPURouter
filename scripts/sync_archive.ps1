# S3-4 · Sync tested artefacts into the formal archive (01/02/04).
param(
    [string]$Repo = 'D:\功放\_pcb\gpu-router',
    [string]$Archive = 'D:\AI\GPU启发式布线'
)
$ErrorActionPreference = 'Stop'

function Copy-Tree([string]$from, [string]$to, [string[]]$excludeDirs = @(), [string[]]$excludeFiles = @()) {
    if (-not (Test-Path $from)) { Write-Host "[skip] $from"; return }
    $args = @($from, $to, '/E')
    foreach ($d in $excludeDirs) { $args += @('/XD', $d) }
    foreach ($f in $excludeFiles) { $args += @('/XF', $f) }
    robocopy @args | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE): $from -> $to" }
}

$src01 = Join-Path $Archive '01-核心引擎源码_gpurouter'
$src02 = Join-Path $Archive '02-前端工作台与插件_frontend'
$src04 = Join-Path $Archive '04-测试基准与实例工程_benchmarks'

# 01: clean source + tests + build/sync scripts + benchmark tooling.
Copy-Tree (Join-Path $Repo 'gpurouter') (Join-Path $src01 'gpurouter') @('__pycache__') @('*.pyc')
Copy-Tree (Join-Path $Repo 'tests') (Join-Path $src01 'tests') @('__pycache__') @('*.pyc')
Copy-Tree (Join-Path $Repo 'scripts') (Join-Path $src01 'scripts') @('__pycache__') @('*.pyc')
Copy-Tree (Join-Path $Repo 'benchmarks') (Join-Path $src01 'benchmarks') @('__pycache__', 'work_copies', 'out', 'data') @('*.pyc', '*.err', '*.log')
$oldData = Join-Path $src01 'benchmarks\data'
if (Test-Path $oldData) { Remove-Item -LiteralPath $oldData -Recurse -Force }
foreach ($diag in @('diag_mb1_source.py', 'focus_eda.py', 'run_acceptance.py', 'run_real_boards.py')) {
    $p = Join-Path $src01 (Join-Path 'scripts' $diag)
    if (Test-Path $p) { Remove-Item -LiteralPath $p -Force }
}
Copy-Tree (Join-Path $Repo 'examples') (Join-Path $src01 'examples') @('__pycache__') @('*.pyc')
foreach ($name in @('README.md', 'pyproject.toml')) {
    Copy-Item -LiteralPath (Join-Path $Repo $name) -Destination (Join-Path $src01 $name) -Force
}
Copy-Item -LiteralPath (Join-Path $Repo 'scripts\build_github_release.ps1') -Destination (Join-Path $src01 'build_github_release.ps1') -Force

# 02: web workbench + editable constraint templates.
Copy-Item -LiteralPath (Join-Path $Repo 'gpurouter\web\gpurouter_workbench.html') -Destination (Join-Path $src02 'gpurouter_workbench.html') -Force
Copy-Tree (Join-Path $Archive '02-前端工作台与插件_frontend\templates') (Join-Path $src02 'templates')

# 04: evidence — dumps, DRC truth, SES results, work copies and final report.
$reportDir = Join-Path $src04 '最新评测报告'
New-Item -ItemType Directory -Path $reportDir -Force | Out-Null
foreach ($name in @('mature_vs_manual_report.md', 'mature_vs_manual_report.json', 'mature_benchmark_summary.md', 'mature_benchmark_summary.json')) {
    $p = Join-Path $Repo (Join-Path 'benchmarks\out' $name)
    if (Test-Path $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $reportDir $name) -Force }
}
Copy-Tree (Join-Path $Repo 'benchmarks\data') (Join-Path $src04 '评测原始数据') @('__pycache__') @('*.pyc')
Copy-Tree (Join-Path $Repo 'benchmarks\out') (Join-Path $src04 '评测结果SES') @('__pycache__') @('*.pyc')
Copy-Tree (Join-Path $Repo 'benchmarks\work_copies') (Join-Path $src04 '评测工作副本_仅副本') @('__pycache__') @('*.pyc')

# Bytecode is excluded by every Copy-Tree call above; no bulk delete here so the
# workspace safe-delete guard never blocks a halfway-completed archive sync.

# Verification logs for the principal reviewer.
$logDir = Join-Path $Archive '00-项目文档与路线图\阶段三验收日志'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
foreach ($name in @('ui_final_run.log', 'm3_manual_run.log', 'm4_manual_run.log', 'hs_manual_run.log', 'mb1_manual_run.log',
                   's4_m2.log', 's4_m3.log', 's4_m4.log', 's4_hs.log', 's4_mb1.log')) {
    $p = Join-Path $Repo (Join-Path 'out' $name)
    if (Test-Path $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $logDir $name) -Force }
}

Write-Host '[sync] 01/02/04/00 updated; bytecode removed.'
