"""Stage B #3 — differential-pair skew tuning (opt-in, default OFF).

Covers: default OFF byte-identical, flag is read from env, skew actually drops
on a normal pair, per-pair rollback on ExactDRC clearance collision (never
modify the LOCKED referee), and the three locked files stay byte-identical.
"""
from __future__ import annotations

import hashlib
import importlib
import math
import os
import sys
from dataclasses import replace

import pytest

# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
from pathlib import Path as _Path
PKG = str(_Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)

from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg, ViaInst  # noqa: E402
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.io.easyeda_io import load_easyeda_json  # noqa: E402
from gpurouter.io.ses_io import load_ses  # noqa: E402


def _fresh(monkeypatch, **env):
    defaults = {"GPUROUTER_HUMAN_DIFF": None}
    defaults.update(env)
    for k, v in defaults.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, str(v))
    sys.modules.pop("gpurouter.engine.human_diff", None)
    return importlib.import_module("gpurouter.engine.human_diff")


def test_default_off(monkeypatch):
    hd = _fresh(monkeypatch)
    assert hd.HUMAN_DIFF_ENABLED is False


def test_opt_in_flag(monkeypatch):
    hd = _fresh(monkeypatch, GPUROUTER_HUMAN_DIFF="1")
    assert hd.HUMAN_DIFF_ENABLED is True


def test_disabled_pass_is_noop(monkeypatch):
    hd = _fresh(monkeypatch)
    res = RouteResult(board_name="x", tracks=[], vias=[])
    board = BoardIR(name="x", nets={}, layers=[], pads=[])
    out, rep = hd.apply_human_diff(board, res, enabled=False)
    assert out is res and rep["enabled"] is False


def _mini_board(nets=("DP", "DN")):
    # Two-layer board with two pads; no fills, generous rules.
    from gpurouter.core.ir import GlobalDesignRules, LayerSpec
    rules = GlobalDesignRules(clearance_track_track=1.0, clearance_pad_track=1.0,
                              clearance_copper_edge=1.0)
    board = BoardIR(name="mini", nets={n: [] for n in nets},
                    layers=[LayerSpec(0, "TopLayer", 1), LayerSpec(1, "BottomLayer", 2)],
                    rules=rules)
    return board


def test_normal_pair_skew_reduction():
    hd = importlib.import_module("gpurouter.engine.human_diff")
    board = _mini_board()
    # P is short (20 mil), N is long (40 mil); same layer, well separated.
    p = TrackSeg("DP", 0, ((10.0, 10.0), (30.0, 10.0)), 4.0)
    n = TrackSeg("DN", 0, ((10.0, 40.0), (50.0, 40.0)), 4.0)
    result = RouteResult(board_name="mini", tracks=[p, n], vias=[])
    before = abs(sum(s.length_mil for s in result.tracks if s.net == "DP")
                 - sum(s.length_mil for s in result.tracks if s.net == "DN"))
    out, rep = hd.apply_human_diff(board, result, enabled=True)
    p_out = [s for s in out.tracks if s.net == "DP"][0]
    after = abs(sum(s.length_mil for s in out.tracks if s.net == "DP")
                - sum(s.length_mil for s in out.tracks if s.net == "DN"))
    assert rep["enabled"] is True
    assert after < before
    assert p_out.pts[0] == p.pts[0] and p_out.pts[-1] == p.pts[-1]


def test_collision_rolls_back_pair():
    hd = importlib.import_module("gpurouter.engine.human_diff")
    board = _mini_board()
    p = TrackSeg("DP", 0, ((10.0, 10.0), (30.0, 10.0)), 4.0)
    n = TrackSeg("DN", 0, ((10.0, 40.0), (50.0, 40.0)), 4.0)
    # A foreign net sits right where any meander would go, with a huge width so
    # the geometry pre-screen and the ExactDRC both reject the insertion.
    blocker = TrackSeg("OTHER", 0, ((10.0, 18.0), (50.0, 18.0)), 40.0)
    result = RouteResult(board_name="mini", tracks=[p, n, blocker], vias=[])
    out, rep = hd.apply_human_diff(board, result, enabled=True)
    p_out = [s for s in out.tracks if s.net == "DP"][0]
    assert p_out.pts == p.pts          # lossless rollback
    assert rep["pairs_reverted"] >= 1
    assert rep["applied"] is False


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


def test_m4_archive_skew_improves_without_drc_regression():
    """Real M4 SES: the skew that can be tuned goes down; Clearance/Dangling
    unchanged.

    2026-12-19: the skew rule follows the v2 ruler — a pad-escape stub of at
    most 30 mil with an end on a pad is left out (tests/test_skew_align_20261219.py).
    On this archive the MIPI pairs are then within tolerance before human_diff
    runs and are no longer meandered.  Of the two pairs still out of tolerance
    neither can reach it here (USB_OTG: too little straight; USB3_HOST1: 1787
    mil, its short branch has no main line), so the pass count can no longer
    grow.  What must hold: it does not drop, no pair gets worse, and the skew
    that can be tuned goes down.
    """
    hd = importlib.import_module("gpurouter.engine.human_diff")
    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.engine.si_audit import audit_si
    b = load_easyeda_json(PKG + "/benchmarks/data/m4_taishan_rk3566_board.json",
                          keep_all_copper=False)
    r, _ = load_ses(PKG + "/benchmarks/out/M4_stageB_clean2.ses", b)
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    si_before = audit_si(b, cs, r)
    before = check_board_drc(b, r, include_fixed=False)
    out, rep = hd.apply_human_diff(b, r, enabled=True, constraints=cs)
    after = check_board_drc(b, out, include_fixed=False)
    si_after = audit_si(b, cs, out)
    # 21 pairs, 19 with both branches routed: 17 within by the main-line skew
    # (5 of them pad escapes only), 2 to tune, 2 with a branch not routed.
    assert si_before["diff_pairs_total"] == 19 and rep["pairs_total"] == 21
    assert si_before["diff_pairs_within_5mil"] == rep["pairs_within_tol_before"] == 17
    assert rep["pairs_skinny"] == 2 and rep["pairs_all_escape_stubs"] == 5
    # the rule before 2026-12-19, still reported: 9 of the 19
    assert si_before["total_length_diff_pairs_within_5mil"] == 9
    assert si_after["diff_pairs_within_5mil"] >= si_before["diff_pairs_within_5mil"]
    assert set(si_after["diff_skew_samples_mil"]) == set(si_before["diff_skew_samples_mil"])
    assert all(v <= si_before["diff_skew_samples_mil"][k]
               for k, v in si_after["diff_skew_samples_mil"].items())
    assert sum(si_after["diff_skew_samples_mil"].values()) < sum(si_before["diff_skew_samples_mil"].values())
    for k in ("Clearance Error", "Clearance Error in the same footprint"):
        assert after.counts.get(k, 0) <= before.counts.get(k, 0)
    assert after.sub_counts.get("Dangling Copper", 0) <= before.sub_counts.get("Dangling Copper", 0)
