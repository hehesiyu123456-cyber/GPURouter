"""S6 packaging dry-run is reproducible and honest about offline blockers.

Runs scratch/s6_packaging_validate.py offline (read-only, no network, no build)
and asserts:
  - red-line locks, G6-1 core file inventory (18/15), NVRTC runtime set and
    license evidence all PASS;
  - MSVC / installer toolchain, Cython availability and governance decisions
    (R1/R2/R5) are reported as BLOCKED, not silently passed or failed;
  - the machine-readable result file is written and self-consistent.
The validator lives in scratch because it is packaging preparation evidence,
not production code.  Nothing here modifies source, defaults or locks.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRATCH = REPO.parent / "scratch"
VALIDATOR = SCRATCH / "s6_packaging_validate.py"
RESULT = SCRATCH / "s6_packaging_validation_result.json"


def test_s6_packaging_dry_run_is_reproducible() -> None:
    if not VALIDATOR.is_file():
        import pytest
        pytest.skip("packaging validator not present in this checkout")
    cp = subprocess.run(
        [sys.executable, "-I", str(VALIDATOR), str(REPO), str(REPO.parent / ".venv")],
        capture_output=True, text=True, timeout=180,
    )
    assert cp.returncode == 0, cp.stdout[-2000:] + cp.stderr[-2000:]
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    checks = {row["id"]: row for row in data["checks"]}
    assert data["verdict"] == "OFFLINE-DRY-RUN-OK"
    assert data["fail_count"] == 0
    for cid in ("C0", "C1", "C2", "C3"):
        assert checks[cid]["status"] == "PASS", (cid, checks[cid])
    for cid in ("C5", "C6", "C7"):
        assert checks[cid]["status"] == "BLOCKED", (cid, checks[cid])
    # C4 is the known version mismatch: either PASS (fixed later) or BLOCKED.
    assert checks["C4"]["status"] in ("PASS", "BLOCKED")
    # 2026-12-21 (智囊 2026-12-20 终审裁决 4): 不再卡死文件数; 断言实际打包集合与
    # 仓内受控清单完全一致 (不能缺, 不能多) + 15 个命名核心文件都在。
    c1 = checks["C1"]["detail"]
    assert c1["manifest"] == "benchmarks/rules/core_plaintext_manifest.json"
    assert c1["manifest_error"] is None
    assert c1["missing_from_repo"] == []
    assert c1["extra_not_in_manifest"] == []
    assert c1["manifest_count"] == c1["literal_count"]
    assert c1["named_15_present"] == 15
    assert checks["C5"]["detail"]["cl.exe"] is False
