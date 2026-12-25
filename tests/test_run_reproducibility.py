"""S5-7 / P0-4 · reproducibility harness unit tests (no GPU, no board dump).

Run under the ASCII junction + gpu_env.bat environment so CuPy/NVRTC paths are
valid for the broader suite; these tests themselves only exercise pure helpers.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks import run_reproducibility as repro  # noqa: E402

REQUIRED_FIELDS = {
    "schema_version", "generated_at_utc", "mode", "board",
    "input", "command", "command_string", "parameters", "environment",
    "runs", "ses_sha256", "verdict", "pass", "first_diff_byte",
}


def test_identical_ses_passes(tmp_path):
    """Same SES bytes twice -> pass, identical SHAs, no first difference."""
    a = b"(session (routes (net A (wire (path F.Cu 6 0 0 1000 0)))))"
    cmp = repro.compare_ses(a, a)
    assert cmp["pass"] is True
    assert cmp["verdict"] == "pass"
    assert cmp["first_diff_byte"] is None
    assert cmp["ses_sha256"] == [repro.sha256_bytes(a)] * 2


def test_different_ses_fails_with_first_diff(tmp_path):
    """A one-byte change -> fail and the exact first differing byte index."""
    a = b"(session (routes (net A (wire (path F.Cu 6 0 0 1000 0)))))"
    b = bytearray(a)
    b[13] = ord("X") if b[13] != ord("X") else ord("Y")
    b = bytes(b)
    cmp = repro.compare_ses(a, b)
    assert cmp["pass"] is False
    assert cmp["verdict"] == "fail"
    assert cmp["first_diff_byte"] == 13
    assert cmp["ses_sha256"][0] != cmp["ses_sha256"][1]
    # Prefix case: difference is at the point the shorter payload ends.
    assert repro.first_diff_byte(a, a[:10]) == 10


def test_dry_run_report_has_all_fields(tmp_path):
    """``--dry-run`` writes a complete evidence JSON (pass and fail modes)."""
    out = str(tmp_path / "dry_pass.json")
    report = repro.run_dry_run("M2", 2.0, 8, command=["python", "x"], out=out)
    assert REQUIRED_FIELDS <= set(report)
    assert report["verdict"] == "pass"
    assert report["board"] == "M2"
    assert len(report["ses_sha256"]) == 2
    assert report["first_diff_byte"] is None
    assert report["input"]["mock"] is True
    assert "GPUROUTER_BATCH_ROUTE" in json.dumps(report["environment"])
    assert os.path.isfile(out)
    on_disk = json.load(open(out, encoding="utf-8"))
    assert REQUIRED_FIELDS <= set(on_disk)
    assert on_disk["verdict"] == "pass"

    out_fail = str(tmp_path / "dry_fail.json")
    fail_report = repro.run_dry_run("M2", 2.0, 8, mock_diff_at=12, out=out_fail)
    assert fail_report["verdict"] == "fail"
    assert fail_report["first_diff_byte"] == 12


def test_board_resolution_reuses_existing_registry():
    """Board tags resolve to configs from the shared runner, not a copied table."""
    cfg = repro.resolve_board("m2")
    assert cfg["tag"] == "M2"
    assert cfg["dump"].endswith("m2_cyberduck_board.json")
    try:
        repro.normalize_board("unknown-board")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown board must be rejected")
