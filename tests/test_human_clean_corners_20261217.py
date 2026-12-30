"""P1 corner snapping opt-in tests (default OFF; locked files untouched)."""
from __future__ import annotations

import importlib
import math
import os
import sys

import pytest

# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
from pathlib import Path
PKG = str(Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)

from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg  # noqa: E402


def _fresh(monkeypatch, corners=None, clean=None):
    for k in ("GPUROUTER_HUMAN_CLEAN_CORNERS", "GPUROUTER_HUMAN_CLEAN"):
        monkeypatch.delenv(k, raising=False)
    if corners is not None:
        monkeypatch.setenv("GPUROUTER_HUMAN_CLEAN_CORNERS", str(corners))
    if clean is not None:
        monkeypatch.setenv("GPUROUTER_HUMAN_CLEAN", str(clean))
    sys.modules.pop("gpurouter.engine.human_clean", None)
    return importlib.import_module("gpurouter.engine.human_clean")


def test_default_off(monkeypatch):
    hc = _fresh(monkeypatch)
    assert hc.HUMAN_CLEAN_ENABLED is False
    assert hc.CORNER_SNAP_ENABLED is False
    pts = [(0.0, 0.0), (10.0, 3.0), (20.0, 0.0)]
    out, counts = hc._clean_chain(list(pts))
    assert out == pts and counts["snap45"] == 0


def test_snap_corner_opt_in(monkeypatch):
    hc = _fresh(monkeypatch, corners=1)
    assert hc.CORNER_SNAP_ENABLED is True
    # A corner off the 45/90 grid should be snapped when the move is small.
    pts = [(0.0, 0.0), (10.0, 3.0), (20.0, 0.0)]
    out, counts = hc._clean_chain(list(pts))
    assert counts["snap45"] >= 1
    assert out[0] == pts[0] and out[-1] == pts[-1]


def test_disabled_pass_is_noop(monkeypatch):
    hc = _fresh(monkeypatch)
    res = RouteResult(board_name="x", tracks=[
        TrackSeg(net="N", layer=0, pts=((0.0, 0.0), (10.0, 0.0)), width=4.0)], vias=[])
    out, rep = hc.apply_human_clean(BoardIR(name="x"), res, enabled=False)
    assert out is res and rep["enabled"] is False


def test_m1_archive_p1_no_drc_regression(monkeypatch):
    """Real M1: corner pass must not regress locked ExactDRC."""
    from gpurouter.io.easyeda_io import load_easyeda_json
    from gpurouter.io.ses_io import load_ses
    from gpurouter.engine.human_common import judge_board, drc_regressed
    hc = _fresh(monkeypatch, corners=1)
    b = load_easyeda_json(PKG + "/benchmarks/data/m1_taishan_palm_board.json",
                          keep_all_copper=False)
    ses = Path(PKG) / "benchmarks" / "data" / "m1_smoothed.ses"
    if not ses.is_file():
        pytest.skip(f"external private SES asset missing: {ses}")
    r, _ = load_ses(str(ses), b)
    before = judge_board(b, r)
    out, rep = hc.apply_human_clean(b, r, enabled=True)
    assert rep["enabled"] is True
    assert not drc_regressed(before, judge_board(b, out))
