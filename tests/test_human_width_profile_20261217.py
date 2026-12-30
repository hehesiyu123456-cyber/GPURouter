"""P0-2 board-calibrated width profile tests (explicit opt-in, default OFF).

Locks untouched; no network; production default stays byte-identical.
"""
from __future__ import annotations

import importlib
import json
import os
import sys

import pytest

# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
from pathlib import Path as _Path
PKG = str(_Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)

from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg  # noqa: E402


def _fresh(monkeypatch, profile=None, width_flag=None):
    monkeypatch.delenv("GPUROUTER_HUMAN_WIDTH_PROFILE", raising=False)
    monkeypatch.delenv("GPUROUTER_HUMAN_WIDTH", raising=False)
    if width_flag is not None:
        monkeypatch.setenv("GPUROUTER_HUMAN_WIDTH", str(width_flag))
    if profile is not None:
        monkeypatch.setenv("GPUROUTER_HUMAN_WIDTH_PROFILE", str(profile))
    sys.modules.pop("gpurouter.engine.human_width", None)
    return importlib.import_module("gpurouter.engine.human_width")


def test_profile_default_off(monkeypatch):
    hw = _fresh(monkeypatch)
    assert hw.HUMAN_WIDTH_ENABLED is False
    assert hw.load_width_profile() is None
    assert hw._segment_target("signal", 20.0) == hw.TARGET_WIDTH_MIL["signal"]


def test_profile_read_and_targets(monkeypatch, tmp_path):
    p = tmp_path / "profile.json"
    p.write_text(json.dumps({"signal": 6.0, "power_trunk": 10.0,
                             "power_branch": 5.0, "bogus": -1}), encoding="utf-8")
    hw = _fresh(monkeypatch, profile=p)
    prof = hw.load_width_profile()
    assert prof == {"signal": 6.0, "power_trunk": 10.0, "power_branch": 5.0}
    assert hw._segment_target("signal", 20.0, prof) == 6.0
    assert hw._segment_target("power", 20.0, prof) == 10.0
    assert hw._segment_target("power", 6.0, prof) == 5.0


def test_profile_invalid_is_none(monkeypatch, tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("not json", encoding="utf-8")
    hw = _fresh(monkeypatch, profile=p)
    assert hw.load_width_profile() is None


def test_disabled_pass_is_noop(monkeypatch):
    hw = _fresh(monkeypatch, profile=None, width_flag=None)
    res = RouteResult(board_name="x", tracks=[TrackSeg(net="N", layer=0,
                      pts=((0.0, 0.0), (10.0, 0.0)), width=20.0)], vias=[])
    out, rep = hw.apply_human_width(BoardIR(name="x"), res, enabled=False)
    assert out is res and rep["enabled"] is False


def test_m4_archive_profile_applies_without_drc_regression(monkeypatch, tmp_path):
    """Real board: profile width edits must not regress locked ExactDRC."""
    from gpurouter.io.easyeda_io import load_easyeda_json
    from gpurouter.io.ses_io import load_ses
    p = tmp_path / "m4.json"
    p.write_text(json.dumps({"signal": 4.5, "power_trunk": 10.0,
                             "power_branch": 7.0, "gnd": 8.0,
                             "differential": 4.0}), encoding="utf-8")
    hw = _fresh(monkeypatch, profile=p)
    b = load_easyeda_json(PKG + "/benchmarks/data/m4_taishan_rk3566_board.json",
                          keep_all_copper=False)
    r, _ = load_ses(PKG + "/benchmarks/out/M4_stageB_diff.ses", b)
    from gpurouter.engine.human_common import judge_board, drc_regressed
    before = judge_board(b, r)
    out, rep = hw.apply_human_width(b, r, enabled=True)
    assert rep["enabled"] is True
    # Connectivity must not regress (locked referee; no negative effects).
    assert not drc_regressed(before, judge_board(b, out))
    assert len(out.tracks) == len(r.tracks)
    assert len(out.vias) == len(r.vias)
