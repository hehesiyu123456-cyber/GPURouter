"""S5-2 · Native DRC refresh tool-chain tests (mock EDA; no real DRC run).

Run (ASCII junction + env from gpu_env.bat)::
    export TEMP='E:\\gpurouter\\.tmp' TMP='E:\\gpurouter\\.tmp' \\
        CUPY_CACHE_DIR='E:\\gpurouter\\.cupy-cache'
    cd /e/gpurouter && .venv/Scripts/python.exe -m pytest \\
        01-*/tests/test_native_drc_refresh.py -q

Covers: mock DRC JSON, mtime assertion (stale detection), 32MB truncation
reason field, unavailable semantics in the report reader, and the locked-file
SHA-256 invariant.
"""
from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

# --- ASCII-junction bootstrap ------------------------------------------------
_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

REPO = Path(_PKG)
sys.path.insert(0, str(REPO / "scripts"))
import refresh_native_drc as refresh  # noqa: E402

from benchmarks import run_mature_vs_manual as runner  # noqa: E402
from gpurouter.io import lceda_bridge  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _write_ses(tmp_path: Path, mtime_ns: int) -> Path:
    ses = tmp_path / "M1_smoothed.ses"
    ses.write_bytes(b"(specctra ses)\n" * 100)
    os.utime(ses, ns=(mtime_ns, mtime_ns))
    return ses


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _mock_drc(total: int = 255) -> dict:
    return {"ok": True, "passed": False, "total": total,
            "counts": {"Connection Error": total}, "violations": []}


# ---------------------------------------------------------------------------
# 1. freshness / mtime assertion
# ---------------------------------------------------------------------------
def test_freshness_drc_after_ses(tmp_path: Path) -> None:
    ses = _write_ses(tmp_path, 1_700_000_000_000_000_000)
    sm = refresh._ses_metadata(str(ses))
    dm = {"found": True, "drc_mtime_epoch_ns": 1_700_000_001_000_000_000}
    verdict = refresh.check_freshness(sm, dm)
    assert verdict["drc_after_ses"] is True
    assert verdict["stale"] is False
    assert verdict["delta_ns"] == 1_000_000_000


def test_freshness_stale_drc_before_ses(tmp_path: Path) -> None:
    ses = _write_ses(tmp_path, 1_700_000_010_000_000_000)
    sm = refresh._ses_metadata(str(ses))
    dm = {"found": True, "drc_mtime_epoch_ns": 1_700_000_000_000_000_000}
    verdict = refresh.check_freshness(sm, dm)
    assert verdict["drc_after_ses"] is False
    assert verdict["stale"] is True
    assert "drc_mtime_before_ses_mtime" in verdict["reason"]


# ---------------------------------------------------------------------------
# 2. mock DRC JSON -> canonical file with metadata, no EDA call
# ---------------------------------------------------------------------------
def test_refresh_writes_canonical_metadata_from_mock(tmp_path: Path) -> None:
    ses_ns = int(time.time_ns()) - 10_000_000_000  # 10s old
    ses = _write_ses(tmp_path, ses_ns)
    out = tmp_path / "M1_native_drc.json"
    result = refresh.refresh_board(
        "M1", str(ses), "", str(out),
        mock_drc=_mock_drc(7),
    )
    assert result["ok"] is True
    assert result["available"] is True
    assert result.get("mocked") is True
    assert out.is_file()
    doc = _load(out)
    assert doc["tag"] == "M1"
    assert doc["total"] == 7
    assert doc["ses_sha256"] == hashlib.sha256(ses.read_bytes()).hexdigest()
    assert doc["ses_bytes"] == ses.stat().st_size
    assert doc["ses_mtime_epoch_ns"] == ses_ns
    assert doc["drc_mtime_epoch_ns"] >= doc["ses_mtime_epoch_ns"]
    assert doc["freshness"]["stale"] is False
    assert doc["available"] is True
    assert doc["reason"] is None
    assert [s["step"] for s in doc["steps"]] == [
        "rip_up", "import_ses", "pour_rebuild", "drc"]


def test_refresh_stale_drc_is_not_promoted(tmp_path: Path) -> None:
    future_ns = int(time.time_ns()) + 86_400_000_000_000  # SES 1 day in future
    ses = _write_ses(tmp_path, future_ns)
    out = tmp_path / "M1_native_drc.json"
    result = refresh.refresh_board("M1", str(ses), "", str(out), mock_drc=_mock_drc())
    assert result["ok"] is False
    assert result["available"] is False
    assert "stale" in result["reason"]
    assert not out.exists(), "stale DRC must never become canonical"
    evidence = tmp_path / "M1_native_drc.stale.json"
    assert evidence.is_file()
    doc = _load(evidence)
    assert doc["freshness"]["stale"] is True
    assert doc["drc"]["available"] is True  # captured report preserved as evidence


# ---------------------------------------------------------------------------
# 3. 32MB truncation -> explicit failure reason field, never fabricated
# ---------------------------------------------------------------------------
def test_response_too_large_sets_reason_and_no_canonical_file(tmp_path: Path) -> None:
    ses = _write_ses(tmp_path, int(time.time_ns()) - 1_000_000_000)
    out = tmp_path / "M4_native_drc.json"
    truncated = {"ok": False, "error": "response_too_large: response exceeds 33554432-byte limit",
                 "total": 0, "counts": {}, "violations": []}
    result = refresh.refresh_board("M4", str(ses), "", str(out),
                                   mode=refresh.MODE_DIRECT, mock_drc=truncated)
    assert result["available"] is False
    assert "response_too_large" in result["reason"]
    assert "js_summary" in result["reason"]
    assert not out.exists()
    assert not (tmp_path / "M4_native_drc.stale.json").exists()


def test_bridge_reports_js_aggregation_hint_on_truncation(monkeypatch, tmp_path: Path) -> None:
    """The misleading 'scope by region/net' advice is replaced by debug exec."""
    monkeypatch.setattr(lceda_bridge, "_run",
                        lambda args, timeout=60.0: {
                            "ok": False, "returncode": 1,
                            "stdout": "",
                            "stderr": "read response: response exceeds 33554432-byte limit",
                            "error": "exit_1: response too large",
                            "elapsed_sec": 0.1, "cmd": args,
                        })
    out = lceda_bridge.run_drc("any-board")
    assert out["ok"] is False
    assert out["error"].startswith("response_too_large")
    assert "debug exec" in out["error"]
    assert "js" in out["error"].lower()


def test_bridge_run_drc_summary_uses_debug_exec_and_never_fabricates(monkeypatch) -> None:
    """JS summary path transports a KB-scale aggregation, not full violations."""
    seen = {}

    def _fake_run(args, timeout=60.0):
        seen["args"] = list(args)
        summary = {
            "passed": False, "total": 4, "counts": {"Connection Error": 4},
            "violations_available": False, "by_net_counts": {"GND": 4},
        }
        return {"ok": True, "returncode": 0,
                "stdout": json.dumps(summary), "stderr": "",
                "error": None, "elapsed_sec": 0.2, "cmd": args}

    monkeypatch.setattr(lceda_bridge, "_run", _fake_run)
    out = lceda_bridge.run_drc_summary("big-board", scope="GND")
    assert out["ok"] is True
    assert out["mode"] == "js_summary"
    assert out["violations_available"] is False
    assert out["by_net_counts"] == {"GND": 4}
    assert out["scope"] == "GND"
    assert out["response_bytes"] < 4096
    assert seen["args"][:2] == ["debug", "exec"]
    assert "--code" in seen["args"]
    assert "eda.pcb_Drc.check" in seen["args"][seen["args"].index("--code") + 1]


def test_merge_segmented_summaries_sums_counts_and_rejects_failures() -> None:
    good = [
        {"ok": True, "scope": "GND", "total": 3, "counts": {"Connection Error": 3},
         "by_net_counts": {"GND": 3}, "passed": False},
        {"ok": True, "scope": "NET_S", "total": 2,
         "counts": {"Clearance Error": 2}, "by_net_counts": {"NET_S": 2},
         "passed": False},
    ]
    merged = refresh.merge_segmented_summaries(good)
    assert merged["ok"] is True
    assert merged["total"] == 5
    assert merged["counts"] == {"Connection Error": 3, "Clearance Error": 2}
    assert merged["by_net_counts"] == {"GND": 3, "NET_S": 2}
    bad = refresh.merge_segmented_summaries(
        [good[0], {"ok": False, "error": "response_too_large"}])
    assert bad["ok"] is False
    assert "segment_1_failed" in bad["reason"]


def test_js_summary_payload_requires_by_net_counts(tmp_path: Path) -> None:
    ses = _write_ses(tmp_path, int(time.time_ns()) - 1_000_000_000)
    drc = {"ok": True, "passed": True, "total": 0, "counts": {},
           "violations_available": False}  # no by_net_counts
    result = refresh.refresh_board("M3", str(ses), "", str(tmp_path / "M3.json"),
                                   mode=refresh.MODE_JS, mock_drc=drc)
    assert result["available"] is False
    assert result["reason"] == "js_summary_missing_by_net_counts"


# ---------------------------------------------------------------------------
# 4. report reader: unavailable semantics + DRC mtime
# ---------------------------------------------------------------------------
def test_native_drc_reader_fresh_and_stale(tmp_path: Path) -> None:
    fresh = tmp_path / "fresh.json"
    fresh.write_text(json.dumps({
        "available": True, "total": 12, "counts": {},
        "ses_mtime": "2026-12-11T00:00:00+08:00",
        "drc_mtime": "2026-12-11T01:00:00+08:00",
        "freshness": {"drc_after_ses": True, "stale": False},
    }), encoding="utf-8")
    out = runner._native_drc(str(fresh))
    assert out["available"] is True
    assert out["total"] == 12
    assert out["drc_mtime"] == "2026-12-11T01:00:00+08:00"

    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps({
        "available": True, "total": 12, "counts": {},
        "ses_mtime": "2026-12-11T02:00:00+08:00",
        "drc_mtime": "2026-12-11T01:00:00+08:00",
        "freshness": {"drc_after_ses": False, "stale": True},
    }), encoding="utf-8")
    out = runner._native_drc(str(stale))
    assert out["available"] is False
    assert out["total"] is None  # never 0
    assert "stale" in out["reason"]


def test_native_drc_reader_unavailable_and_legacy(tmp_path: Path) -> None:
    unavailable = tmp_path / "unavail.json"
    unavailable.write_text(json.dumps({
        "available": False, "reason": "eda_unavailable: health=not_found",
        "total": 0, "counts": {},
    }), encoding="utf-8")
    out = runner._native_drc(str(unavailable))
    assert out["available"] is False
    assert "eda_unavailable" in out["reason"]
    assert out["total"] is None

    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"total": 5, "counts": {}}), encoding="utf-8")
    out = runner._native_drc(str(legacy))
    assert out["available"] is False
    assert out["reason"] == "legacy_drc_no_freshness_metadata"
    assert out["total"] is None

    assert runner._native_drc(None)["available"] is False
    assert runner._native_drc(str(tmp_path / "missing.json"))["reason"] == "file_not_found"


def test_markdown_renders_drc_mtime_and_unavailable_reason(tmp_path: Path,
                                                           monkeypatch) -> None:
    monkeypatch.setattr(runner, "OUT", str(tmp_path))
    monkeypatch.setattr(runner, "REPORT_JSON", str(tmp_path / "r.json"))
    monkeypatch.setattr(runner, "REPORT_MD", str(tmp_path / "r.md"))
    rows = [{
        "board": "M1", "title": "t", "dump": "x", "status": "done",
        "native_drc_author": {"available": False, "reason": "no_drc_configured"},
        "native_drc_gpu": {
            "available": True, "total": 9,
            "drc_mtime": "2026-12-11T09:00:00+08:00",
            "ses_mtime": "2026-12-11T08:00:00+08:00", "counts": {},
        },
        "manual": {"track_length_mm": 1.0, "via_count": 2},
        "gpu": {
            "elapsed_sec": 1.0, "completion_pct": 90.0,
            "routed_tasks": 9, "total_tasks": 10,
            "track_length_mm": 1.0, "via_count": 1,
            "clearance_error": 0, "dangling_copper": 0, "ses_warnings": 0,
            "si_audit": {}, "completion_pct_new": None,
        },
        "comparison": {"length_reduction_pct": 0.0, "via_reduction_pct": 50.0,
                       "redline_pass": True},
        "connectivity": {
            "signal_pin_connectivity_pct": 80.0,
            "plane_pin_pending_count": 3,
            "completion_pct_new": None,
            "completion_pct_new_reason": "L3 native DRC unavailable: stale",
        },
    }]
    runner.write_reports(rows)
    md = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "2026-12-11T09:00:00+08:00" in md
    assert "unavailable" in md
    doc = _load(tmp_path / "r.json")
    assert doc["boards"][0]["connectivity"]["completion_pct_new"] is None


# ---------------------------------------------------------------------------
# 5. no-fabrication guard: completion_pct_new stays null without L3
# ---------------------------------------------------------------------------
def test_completion_new_stays_null_when_drc_unavailable(monkeypatch, tmp_path: Path) -> None:
    """Guard in run_one keeps the new rate null for a stale GPU DRC."""
    source = (REPO / "benchmarks" / "run_mature_vs_manual.py").read_text(encoding="utf-8")
    assert 'conn.completion_pct_new = None' in source
    assert 'if not gpu_drc.get("available")' in source
    # The guard must not fill 0 anywhere in the unavailable branch.
    segment = source.split('if not gpu_drc.get("available"):', 1)[1].split("out.update", 1)[0]
    assert "= 0" not in segment


# ---------------------------------------------------------------------------
# 6. locked files unchanged
# ---------------------------------------------------------------------------
def test_locked_file_hashes_unchanged() -> None:
    locked = {
        "gpurouter/drc/exact_drc.py":
            "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
        "tests/test_framework_c0.py":
            "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
        "gpurouter/core/license_guard.py":
            "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
    }
    for rel, expected in locked.items():
        digest = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
        assert digest == expected, rel


def test_batch_route_default_still_zero() -> None:
    src = (REPO / "gpurouter" / "engine" / "pathfinder.py").read_text(encoding="utf-8")
    assert 'os.environ.get("GPUROUTER_BATCH_ROUTE", "0")' in src
