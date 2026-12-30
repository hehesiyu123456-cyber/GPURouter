"""P0-1 diff-couple opt-in tests (default OFF; locked files untouched)."""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import replace

import pytest

# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
from pathlib import Path as _Path
PKG = str(_Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)

from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg  # noqa: E402


def _fresh(monkeypatch, enabled=None):
    if monkeypatch is not None:
        monkeypatch.delenv("GPUROUTER_DIFF_COUPLE", raising=False)
        if enabled is not None:
            monkeypatch.setenv("GPUROUTER_DIFF_COUPLE", str(enabled))
    else:
        os.environ.pop("GPUROUTER_DIFF_COUPLE", None)
    for m in ("gpurouter.engine.human_diff_couple", "gpurouter.engine.human_diff"):
        sys.modules.pop(m, None)
    return importlib.import_module("gpurouter.engine.human_diff_couple")


def test_default_off(monkeypatch):
    m = _fresh(monkeypatch)
    assert m.HUMAN_DIFF_COUPLE_ENABLED is False
    res = RouteResult(board_name="x", tracks=[], vias=[])
    out, rep = m.apply_diff_couple(BoardIR(name="x"), res, enabled=False)
    assert out is res and rep["enabled"] is False


def test_parallel_gap_detection():
    m = _fresh(None)
    p = TrackSeg(net="DP", layer=0, pts=((0.0, 0.0), (100.0, 0.0)), width=4.0)
    n = TrackSeg(net="DN", layer=0, pts=((0.0, 80.0), (100.0, 80.0)), width=4.0)
    g = m._parallel_gap(p, n)
    assert g is not None and abs(g[0] - 80.0) < 1e-6
    cross = TrackSeg(net="DN", layer=0, pts=((50.0, -40.0), (50.0, 40.0)), width=4.0)
    assert m._parallel_gap(p, cross) is None


def test_no_diff_pairs_is_noop(monkeypatch):
    m = _fresh(monkeypatch)
    b = BoardIR(name="x")
    res = RouteResult(board_name="x", tracks=[
        TrackSeg(net="A", layer=0, pts=((0.0, 0.0), (10.0, 0.0)), width=4.0)], vias=[])
    out, rep = m.apply_diff_couple(b, res, enabled=True, target_gap_mil=60.0)
    assert rep["pairs_total"] == 0 and rep["applied"] is False


def test_m1_archive_pilot_no_redline_regression(monkeypatch):
    """Real M1 board: full ExactDRC must not regress; skip reasons reported."""
    from gpurouter.io.easyeda_io import load_easyeda_json
    from gpurouter.io.ses_io import load_ses
    from gpurouter.engine.human_common import judge_board, drc_regressed
    m = _fresh(monkeypatch)
    b = load_easyeda_json(PKG + "/benchmarks/data/m1_taishan_palm_board.json",
                          keep_all_copper=False)
    ses = _Path(PKG) / "benchmarks" / "data" / "m1_smoothed.ses"
    if not ses.is_file():
        pytest.skip(f"external private SES asset missing: {ses}")
    r, _ = load_ses(str(ses), b)
    before = judge_board(b, r)
    out, rep = m.apply_diff_couple(b, r, enabled=True, target_gap_mil=60.0)
    assert rep["pairs_total"] > 0
    assert set(rep["skip_counts"]) >= {"ok", "skipped_endpoint", "roi_fail"}
    assert rep["elapsed_sec"] <= 61.0
    assert not drc_regressed(before, judge_board(b, out))
