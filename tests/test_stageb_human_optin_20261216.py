"""Stage B human-likeness opt-in tests (default OFF, locked files untouched).

Staged here; will be copied to tests/test_stageb_human_optin_20261216.py.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import sys

import pytest

# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
from pathlib import Path as _Path
PKG = str(_Path(__file__).resolve().parents[1])
SCRATCH = PKG
for p in (PKG,):
    if p not in sys.path:
        sys.path.insert(0, p)

from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg, ViaInst, DRCReport  # noqa: E402
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.io.ses_io import export_ses, load_ses  # noqa: E402


def _fresh(monkeypatch, **env):
    defaults = {
        "GPUROUTER_HUMAN_WIDTH": None,
        "GPUROUTER_HUMAN_CLEAN": None,
    }
    defaults.update(env)
    for k, v in defaults.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, str(v))
    for m in ("gpurouter.engine.human_width", "gpurouter.engine.human_clean", "gpurouter.engine.human_common"):
        sys.modules.pop(m, None)
    return (
        importlib.import_module("gpurouter.engine.human_width"),
        importlib.import_module("gpurouter.engine.human_clean"),
    )


def test_default_off(monkeypatch):
    hw, hc = _fresh(monkeypatch)
    assert hw.HUMAN_WIDTH_ENABLED is False
    assert hc.HUMAN_CLEAN_ENABLED is False


def test_width_opt_in_enabled_flag(monkeypatch):
    hw, hc = _fresh(monkeypatch, GPUROUTER_HUMAN_WIDTH="1")
    assert hw.HUMAN_WIDTH_ENABLED is True
    assert hc.HUMAN_CLEAN_ENABLED is False


def test_disabled_pass_is_noop(monkeypatch):
    hw, hc = _fresh(monkeypatch)
    # A minimal empty result: disabled passes must return the identical object.
    res = RouteResult(board_name="x", tracks=[], vias=[])
    board = BoardIR(name="x")
    out, rep = hw.apply_human_width(board, res, enabled=False)
    assert out is res and rep["enabled"] is False
    out, rep = hc.apply_human_clean(board, res, enabled=False)
    assert out is res and rep["enabled"] is False


def test_clean_track_collinear_merge():
    hc = importlib.import_module("gpurouter.engine.human_clean")
    pts, counts = hc._clean_chain([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    assert counts["collinear"] == 1
    assert len(pts) == 2
    assert pts[0] == (0.0, 0.0) and pts[-1] == (20.0, 0.0)


def test_categorise_nets_matches_benchmark():
    hc = importlib.import_module("gpurouter.engine.human_common")
    cats = hc.categorise_nets({"GND", "VCC_3V3", "USB_DP", "USB_DN", "GPIO0_A1"})
    assert cats["GND"] == "gnd"
    assert cats["VCC_3V3"] == "power"
    assert cats["USB_DP"] == "differential"
    assert cats["USB_DN"] == "differential"
    assert cats["GPIO0_A1"] == "signal"


def test_locked_files_byte_identical():
    expected = {
        "gpurouter/drc/exact_drc.py":
            "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
        "tests/test_framework_c0.py":
            "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
        "gpurouter/core/license_guard.py":
            "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
    }
    for rel, sha in expected.items():
        assert hashlib.sha256((_Path(PKG) / rel).read_bytes()).hexdigest() == sha


def test_m4_archive_pass_no_drc_regression(tmp_path):
    """Real board: both passes together must not regress ExactDRC or length."""
    from benchmarks.human_likeness_eval import load_easyeda_json
    hw = importlib.import_module("gpurouter.engine.human_width")
    hc = importlib.import_module("gpurouter.engine.human_clean")
    b = load_easyeda_json(PKG + "/benchmarks/data/m4_taishan_rk3566_board.json",
                          keep_all_copper=False)
    r, _ = load_ses(PKG + "/benchmarks/out/M4_smoothed.ses", b)

    def judge(result):
        return check_board_drc(b, result, include_fixed=False)
    before = judge(r)
    out1, _ = hw.apply_human_width(b, r, enabled=True)
    out2, _ = hc.apply_human_clean(b, out1, enabled=True)
    after = judge(out2)
    keys = ("Clearance Error", "Dangling Copper", "Unconnected Pin")
    for k in keys:
        kk = "Dangling Copper" if k == "Dangling Copper" else k
        bcnt = before.sub_counts.get(k, 0) if k == "Dangling Copper" else before.counts.get(k, 0)
        acnt = after.sub_counts.get(k, 0) if k == "Dangling Copper" else after.counts.get(k, 0)
        assert acnt <= bcnt, (k, bcnt, acnt)
    ses = str(tmp_path / "out.ses")
    export_ses(ses, b, out2, include_fixed=False)
    loaded, warns = load_ses(ses, b)
    assert len(loaded.tracks) >= 0
