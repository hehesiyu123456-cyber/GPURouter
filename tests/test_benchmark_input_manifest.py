"""S5 任务 B · six-board benchmark input self-containment (offline, no routing).

Run under the ASCII junction + gpu_env.bat environment::

    cd /e/gpurouter
    export TEMP='E:\\gpurouter\\.tmp' TMP='E:\\gpurouter\\.tmp' \
        CUPY_CACHE_DIR='E:\\gpurouter\\.cupy-cache'
    .venv/Scripts/python.exe -m pytest \\
        01-*/tests/test_benchmark_input_manifest.py -q

Covers:
  * M1..M4 dumps exist in benchmarks/data, have a usable ``copper`` section,
    hash-match the manifest and load into a BoardIR with zero routing;
  * hs / mb1 return an explicit ``unavailable`` record with the
    ``easyeda pcb dump --include-copper`` re-capture command and never fall
    back to an out-of-repo D: path;
  * benchmark harnesses surface ``unavailable`` rather than a fabricated
    metric row.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

# ASCII-junction bootstrap (same pattern as other S5 tests).
_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from benchmarks import input_manifest as manifest  # noqa: E402
from gpurouter.io import load_easyeda_json  # noqa: E402

DATA = manifest.DATA


def test_manifest_lists_six_boards_without_duplicate_entries():
    doc = manifest._read_manifest()
    assert set(doc["boards"]) == set(manifest.KNOWN_BOARDS)
    # Every file entry is unique: M3/M4 were already in benchmarks/data and
    # must not be registered twice.
    seen = {}
    for tag, board in doc["boards"].items():
        for name in (board.get("files") or {}):
            assert name not in seen, f"duplicate input registration: {name} in {tag}/{seen[name]}"
            seen[name] = tag
    assert "--include-copper" in doc["recapture_command"]


def test_m1_m4_inputs_available_and_load_without_routing():
    """The four local boards resolve via benchmarks/data and parse into BoardIR."""
    for tag in manifest.AVAILABLE_BOARDS:
        check = manifest.check_input(tag)
        assert check["availability"] == "available", (tag, check)
        assert check["reason"] is None
        assert check["copper_ok"] is True
        assert check["sha256_match"] is True
        assert os.path.isfile(check["path"])
        assert check["path"].startswith(DATA)
        # Loader parses geometry only: no engine / GPU / routing is invoked.
        board = load_easyeda_json(check["path"])
        assert board.num_layers >= 2
        assert len(board.pads) > 0


def test_m1_m4_dump_sha256_matches_manifest_exactly():
    doc = manifest._read_manifest()
    for tag in manifest.AVAILABLE_BOARDS:
        entry = doc["boards"][tag]
        dump = entry["dump"]
        expected = entry["files"][dump]["sha256"]
        assert manifest.sha256_file(os.path.join(DATA, dump)) == expected


def test_hs_and_mb1_missing_report_unavailable_with_recapture_command():
    """hs/mb1 have no local dump: unavailable, not error, with a re-capture hint."""
    for tag in manifest.UNAVAILABLE_BOARDS:
        check = manifest.check_input(tag)
        assert check["availability"] == "unavailable"
        assert check["reason"]
        assert "missing_input_dump" in check["reason"]
        assert check["path"].startswith(DATA), "must never point at D:"
        assert not check["path"].lower().startswith("d:")
        assert "--include-copper" in check["recapture_command"]
        assert check["recapture_required"] if "recapture_required" in check else True
        # The manifest checklist is loader-friendly and explicit.
        item = manifest.dump_recapture_checklist()[tag]
        assert item["availability"] == "unavailable"
        assert item["recapture_required"] is True


def test_copperless_dump_is_rejected_even_if_file_exists(tmp_path):
    """A snapshot without a copper section cannot silently enter a report."""
    missing_copper = tmp_path / "legacy_hs.json"
    missing_copper.write_text(json.dumps({
        "copperLayers": 4,
        "components": [],
        "routedLines": 12,  # legacy shape: integer placeholder, no copper object
    }), encoding="utf-8")
    reason = manifest._copper_check(str(missing_copper))
    assert reason and "missing_copper_section" in reason


def test_check_all_ready_four_of_six():
    summary = manifest.check_all()
    assert summary["ready"] == list(manifest.AVAILABLE_BOARDS)
    assert summary["missing"] == list(manifest.UNAVAILABLE_BOARDS)
    assert summary["ready_count"] == 4
    assert summary["total"] == 6


def test_runner_input_gate_returns_unavailable_without_routing():
    """run_one short-circuits to an 'unavailable' row for a missing board."""
    from benchmarks import run_mature_vs_manual as runner

    for tag in manifest.UNAVAILABLE_BOARDS:
        cfg = next(b for b in runner.BOARDS if b["tag"] == tag)
        row = runner.run_one(cfg, 2.0, 1)
        assert row["status"] == "unavailable"
        assert row["reason"]
        assert "--include-copper" in (row["recapture_command"] or "")
        # No metrics were produced: nothing can be presented as a measurement.
        assert "gpu" not in row and "comparison" not in row
        assert "manual" not in row


def test_runner_reports_no_legacy_d_path_for_six_boards():
    """None of the six-board configs keeps an out-of-repo D: input path."""
    from benchmarks import run_mature_vs_manual as runner
    for cfg in runner.BOARDS:
        assert "legacy" not in cfg, cfg["tag"]
        assert cfg["dump"].endswith(".json")
