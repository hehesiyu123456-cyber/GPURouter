"""Skew rule of human_diff / SI audit / human_diffpair aligned with the v2 ruler.

Owner's ruling of 2026-12-19 09:10 (acceptance criteria, section 6): a
pad-escape stub — a track at most 30 mil long with one end on a pad — is left
out of the P/N length difference, exactly as ``benchmarks/human_likeness_eval.py``
(``_is_fanout_stub``) does.  This file checks, on tiny CPU boards:

* the engine's stub test is the ruler's own (same constants, same verdict on
  a grid of cases, the ruler's function called side by side);
* ``apply_human_diff`` tunes by the main-line skew: a pair whose difference
  lies entirely in pad escapes is left alone, a pair whose main lines differ
  is tuned on the main line, and a stub never takes a meander;
* the 30 mil / "one end on a pad" boundaries, both ends on pads, no end on a pad;
* the report carries both rules (net = ``skew_*`` / ``net_skew_*``, total =
  ``total_length_*``) and the SI audit the same;
* ``human_diffpair`` plans meanders and reserve bands for the main-line skew
  only, when it is given the pads.

The ruler is imported read-only; nothing of it is changed.
"""
from __future__ import annotations

import importlib
import json
import math
import random
import sys
import types

import pytest
from shapely.geometry import Point

# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
from pathlib import Path as _Path
PKG = str(_Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)

from gpurouter.core.constraints import ConstraintsSet, NetConstraint  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, LayerSpec, Pad, RouteResult, TrackSeg,
)

hd = importlib.import_module("gpurouter.engine.human_diff")
hdp = importlib.import_module("gpurouter.engine.human_diffpair")
audit_si = importlib.import_module("gpurouter.engine.si_audit").audit_si
R = importlib.import_module("benchmarks.human_likeness_eval")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _board(pads, nets=()):
    """Two-layer board without outline; ``pads`` are ``(net, x, y)`` round pads
    of radius 10 on layer 0, registered in ``board.nets``."""
    rules = GlobalDesignRules(clearance_track_track=1.0, clearance_pad_track=1.0,
                              clearance_copper_edge=1.0)
    board = BoardIR(name="mini", nets={n: [] for n in nets},
                    layers=[LayerSpec(0, "TopLayer", 1), LayerSpec(1, "BottomLayer", 2)],
                    rules=rules)
    for i, (net, x, y) in enumerate(pads):
        board.pads.append(Pad(i, f"U1.{i}", "U1", str(i), net, float(x), float(y), (0,),
                              Point(float(x), float(y)).buffer(10.0)))
        board.nets.setdefault(net, []).append(i)
    return board


def _seg(net, a, b, layer=0, width=4.0):
    return TrackSeg(net, layer, (a, b), width)


def _run(board, tracks, constraints=None):
    result = RouteResult(board_name="mini", tracks=list(tracks), vias=[])
    return result, hd.apply_human_diff(board, result, enabled=True, constraints=constraints)


def _detail(rep, base):
    return [d for d in rep["pair_details"] if d["pair"] == base][0]


def _nets_tracks(tracks, net):
    return [s for s in tracks if s.net == net]


def _ruler_mains(board, tracks, pnet, nnet):
    """What the v2 ruler measures for one pair on these tracks: the two main
    lengths it leaves after ``_is_fanout_stub`` (its own helpers)."""
    model = types.SimpleNamespace(pads=[R.PadLite(p.ref, p.component, p.net, float(p.x), float(p.y))
                                        for p in board.pads])

    def main(net):
        return sum(R._segment_length(s.pts) for s in tracks
                   if s.net == net and not R._is_fanout_stub(
                       model, net, R.Trace(net, s.layer, tuple(s.pts), float(s.width))))

    return main(pnet), main(nnet)


def _cs(pairs, max_skew_mil=5.0):
    per_net = {}
    for p_net, n_net in pairs:
        per_net[p_net] = NetConstraint(net=p_net, diff_partner=n_net, max_skew_mil=max_skew_mil)
        per_net[n_net] = NetConstraint(net=n_net, diff_partner=p_net, max_skew_mil=max_skew_mil)
    return ConstraintsSet(per_net=per_net)


class _Task:
    """Stand-in for ConnTask: only ``.net`` and ``.tracks`` are read."""

    def __init__(self, net, tracks):
        self.net, self.tracks = net, list(tracks)


# ===========================================================================
# 1 · the stub test is the ruler's
# ===========================================================================
def test_stub_constants_are_the_rulers():
    assert R.FANOUT_STUB_MAX_MIL == hd.ESCAPE_STUB_MAX_MIL == hdp.ESCAPE_STUB_MAX_MIL == 30.0
    assert R.TOUCH_TOL_MIL == hd.PAD_TOUCH_TOL_MIL == hdp.PAD_TOUCH_TOL_MIL == 2.0


_PAD_P = ("X_P", 100.0, 100.0)
_PAD_P2 = ("X_P", 125.0, 100.0)
_PAD_N = ("X_N", 100.0, 100.0)            # same place, another net


def _verdicts(pads, pts, net="X_P"):
    """The three verdicts on one polyline: ruler, human_diff, human_diffpair."""
    board = _board(pads)
    seg = TrackSeg(net, 0, tuple(pts), 4.0)
    model = types.SimpleNamespace(pads=[R.PadLite(p.ref, p.component, p.net, p.x, p.y)
                                        for p in board.pads])
    ruler = R._is_fanout_stub(model, net, R.Trace(net, 0, tuple(pts), 4.0))
    engine = hd.is_escape_stub(seg, hd.pad_centres(board))
    estimate = hdp.is_escape_stub(seg, pads=board)
    return ruler, engine, estimate


@pytest.mark.parametrize("pads, pts, stub", [
    # --- length: at most 30 mil, the whole polyline --------------------------
    ([_PAD_P], [(100.0, 100.0), (129.0, 100.0)], True),          # 29 mil
    ([_PAD_P], [(100.0, 100.0), (131.0, 100.0)], False),         # 31 mil
    ([_PAD_P], [(100.0, 100.0), (130.0, 100.0)], True),          # exactly 30: still a stub
    ([_PAD_P], [(100.0, 100.0), (130.001, 100.0)], False),       # a hair over 30
    # the whole polyline counts, not one sub-segment
    ([_PAD_P], [(100.0, 100.0), (115.0, 100.0), (115.0, 115.0)], True),     # 15 + 15
    ([_PAD_P], [(100.0, 100.0), (116.0, 100.0), (116.0, 116.0)], False),    # 16 + 16
    ([_PAD_P], [(100.0, 100.0), (130.0, 100.0), (160.0, 100.0)], False),    # 60 in 30-mil legs
    ([_PAD_P], [(100.0, 100.0)], True),                           # one vertex on the pad: the
    ([_PAD_P], [(150.0, 150.0)], False),                          # ruler's verdict, unchanged
    # --- which end ------------------------------------------------------------
    ([_PAD_P], [(100.0, 100.0), (125.0, 100.0)], True),          # first vertex on the pad
    ([_PAD_P], [(125.0, 100.0), (100.0, 100.0)], True),          # last vertex on the pad
    ([_PAD_P, _PAD_P2], [(100.0, 100.0), (125.0, 100.0)], True),  # both ends on pads: a stub too
    ([_PAD_P], [(140.0, 100.0), (165.0, 100.0)], False),         # no end on a pad
    # --- how close to the pad centre ----------------------------------------
    ([_PAD_P], [(102.0, 100.0), (125.0, 100.0)], True),          # 2.0 mil: still on the pad
    ([_PAD_P], [(102.5, 100.0), (125.0, 100.0)], False),         # 2.5 mil: off the pad
    ([_PAD_P], [(98.0, 100.0), (75.0, 100.0)], True),            # 2.0 the other way
    # --- whose pad -------------------------------------------------------------
    ([_PAD_N], [(100.0, 100.0), (125.0, 100.0)], False),         # a pad of another net
    ([], [(100.0, 100.0), (125.0, 100.0)], False),               # the board has no pads
])
def test_stub_test_agrees_with_the_ruler(pads, pts, stub):
    assert _verdicts(pads, pts) == (stub, stub, stub)


def test_stub_test_agrees_with_the_ruler_on_random_tracks():
    rng = random.Random(20261219)
    pads = [("X_P", rng.uniform(80.0, 200.0), rng.uniform(80.0, 200.0)) for _ in range(4)]
    pads += [("X_N", rng.uniform(80.0, 200.0), rng.uniform(80.0, 200.0)) for _ in range(2)]
    for _ in range(600):
        a = (rng.uniform(60.0, 240.0), rng.uniform(60.0, 240.0))
        b = (a[0] + rng.uniform(-35.0, 35.0), a[1] + rng.uniform(-35.0, 35.0))
        pts = [a, b]
        if rng.random() < 0.3:
            c = (b[0] + rng.uniform(-20.0, 20.0), b[1] + rng.uniform(-20.0, 20.0))
            if math.hypot(c[0] - b[0], c[1] - b[1]) > 0.5:
                pts.append(c)
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 0.5:
            continue
        ruler, engine, estimate = _verdicts(pads, pts, rng.choice(("X_P", "X_N")))
        assert engine == ruler and estimate == ruler


def test_stub_test_takes_pads_in_every_form():
    pts = ((100.0, 100.0), (125.0, 100.0))
    seg = TrackSeg("X_P", 0, pts, 4.0)
    pad = Pad(0, "U1.0", "U1", "0", "X_P", 100.0, 100.0, (0,), Point(100.0, 100.0).buffer(10.0))
    assert hdp.is_escape_stub(seg, pads=types.SimpleNamespace(pads=[pad]))
    assert hdp.is_escape_stub(seg, pads=pad)                      # one pad on its own
    assert hdp.is_escape_stub(seg, pads=[pad])
    assert hdp.is_escape_stub(seg, pads=[("X_P", 100.0, 100.0)])
    assert hdp.is_escape_stub(seg, pads=[{"net": "X_P", "x": 100.0, "y": 100.0}])
    assert hdp.is_escape_stub(seg, pads=hdp.pad_centres([("X_P", 100.0, 100.0)]))
    assert not hdp.is_escape_stub(seg)                  # no pads given: nothing is a stub
    # a bare tuple has no net of its own: the caller names it
    bare = (0, 100.0, 100.0, 125.0, 100.0, 4.0)
    assert not hdp.is_escape_stub(bare, pads=[("X_P", 100.0, 100.0)])
    assert hdp.is_escape_stub(bare, pads=[("X_P", 100.0, 100.0)], net="X_P")


def test_pair_lengths_reports_both_rules():
    board = _board([("A_P", 100.0, 100.0)])
    tracks = [_seg("A_P", (100.0, 100.0), (120.0, 100.0)),        # 20 mil pad escape
              _seg("A_P", (120.0, 100.0), (420.0, 100.0)),        # 300 mil main line
              _seg("A_N", (100.0, 300.0), (400.0, 300.0))]        # 300 mil main line
    m = hd.pair_lengths(board, tracks, "A_P", "A_N")
    assert m == {"p_total_mil": 320.0, "n_total_mil": 300.0,
                 "p_net_mil": 300.0, "n_net_mil": 300.0,
                 "total_skew_mil": 20.0, "net_skew_mil": 0.0}
    assert hd.pair_lengths(board, tracks, "A_P", "A_N", hd.pad_centres(board)) == m
    assert m["p_total_mil"] - m["p_net_mil"] == pytest.approx(20.0)   # what was left out


# ===========================================================================
# 2 · apply_human_diff: tuned by the main-line skew, on the main line
# ===========================================================================
def test_difference_all_in_a_pad_escape_is_left_alone():
    """Main lines equal (300 / 300); P carries a 20 mil pad escape on top."""
    board = _board([("A_P", 100.0, 100.0), ("A_N", 100.0, 300.0), ("A_N", 400.0, 300.0)])
    tracks = [_seg("A_P", (100.0, 100.0), (120.0, 100.0)),
              _seg("A_P", (120.0, 100.0), (420.0, 100.0)),
              _seg("A_N", (100.0, 300.0), (400.0, 300.0))]
    result, (out, rep) = _run(board, tracks)

    assert out is result                                   # nothing tuned, no meander
    assert rep["reason"] == "all-pairs-within-tol"
    assert rep["pairs_total"] == 1 and rep["pairs_skinny"] == 0
    assert rep["pairs_tuned"] == 0 and rep["applied"] is False
    assert rep["skew_before"] == {} and rep["skew_after"] == {}
    assert rep["pairs_within_tol_before"] == 1 and rep["pairs_within_tol_after"] == 1
    assert rep["pairs_no_space"] == 0 and rep["pairs_all_escape_stubs"] == 0
    # the total-length rule would have tuned this pair (20 mil over 5): report only
    assert rep["total_length_pairs_within_tol_before"] == 0
    assert rep["total_length_pairs_within_tol_after"] == 0
    d = rep["pair_details"][0]
    assert (d["pair"], d["status"]) == ("A_", "within")
    assert d["skew_before"] == d["skew_after"] == pytest.approx(0.0)
    assert d["net_skew_before"] == d["net_skew_after"] == pytest.approx(0.0)
    assert d["total_length_skew_before"] == d["total_length_skew_after"] == 20.0
    assert d["net_length_mil"] == [300.0, 300.0]
    assert d["escape_stub_mil"] == [20.0, 0.0]
    assert d["meanders"] == [] and d["meander_segments"] == 0
    assert [s.pts for s in out.tracks] == [s.pts for s in tracks]


def test_main_lines_differ_is_tuned_on_the_main_line():
    """P = 25 mil pad escape + 200 mil main line, N = 250 mil main line."""
    board = _board([("T_P", 100.0, 100.0), ("T_N", 100.0, 300.0), ("T_N", 350.0, 300.0)])
    stub = _seg("T_P", (100.0, 100.0), (125.0, 100.0))
    tracks = [stub, _seg("T_P", (125.0, 100.0), (325.0, 100.0)),
              _seg("T_N", (100.0, 300.0), (350.0, 300.0))]
    result, (out, rep) = _run(board, tracks)

    assert out is not result and rep["applied"] is True and rep["reverted"] is False
    assert rep["pairs_skinny"] == 1 and rep["pairs_tuned"] == 1
    assert rep["skew_before"] == {"T_": 50.0}
    assert rep["pairs_within_tol_before"] == 0 and rep["pairs_within_tol_after"] == 1
    d = _detail(rep, "T_")
    assert d["status"] == "tuned"
    assert d["skew_before"] == 50.0 and d["net_skew_before"] == 50.0   # main lines 200 / 250
    assert d["total_length_skew_before"] == 25.0                        # every track 225 / 250
    assert d["skew_after"] == d["net_skew_after"] == rep["skew_after"]["T_"]
    assert d["skew_after"] <= d["tol_mil"]
    # the stub is untouched: the total length stays 25 mil (the escape) ahead of
    # the main line, so the total-length skew is the escape less the net skew
    assert d["total_length_skew_after"] == pytest.approx(25.0 - d["skew_after"], abs=0.015)
    assert d["escape_stub_mil"] == [25.0, 0.0]
    assert d["meander_segments"] == 1
    assert d["meanders"][0]["straight_mil"] == 200.0                # the main line's straight
    assert _nets_tracks(out.tracks, "T_P")[0].pts == stub.pts        # the escape as it was
    assert len(_nets_tracks(out.tracks, "T_P")) == 2
    assert _nets_tracks(out.tracks, "T_N")[0].pts == tracks[2].pts   # only the short branch
    # and the v2 ruler measures what the report says
    p_main, n_main = _ruler_mains(board, out.tracks, "T_P", "T_N")
    assert [round(p_main, 2), round(n_main, 2)] == d["net_length_mil"]
    assert abs(p_main - n_main) == pytest.approx(d["skew_after"], abs=0.01)


def test_short_branch_of_stubs_only_has_no_space():
    """P is one 27 mil pad escape, N a 300 mil main line (M4's USB3_HOST1)."""
    board = _board([("S_P", 100.0, 100.0), ("S_N", 100.0, 300.0), ("S_N", 400.0, 300.0)])
    tracks = [_seg("S_P", (100.0, 100.0), (127.0, 100.0)),
              _seg("S_N", (100.0, 300.0), (400.0, 300.0))]
    result, (out, rep) = _run(board, tracks)

    assert out is result                                   # a stub never takes a meander
    assert rep["pairs_skinny"] == 1 and rep["pairs_tuned"] == 0
    assert rep["pairs_reverted"] == 1 and rep["pairs_no_space"] == 1
    assert rep["reason"] == "no-legal-meander"
    assert rep["skew_before"] == {"S_": 300.0} and rep["skew_after"] == {}
    assert rep["pairs_within_tol_before"] == 0 and rep["pairs_within_tol_after"] == 0
    d = _detail(rep, "S_")
    assert d["status"] == "no_space" and d["meanders"] == []
    assert d["skew_before"] == d["skew_after"] == 300.0
    assert d["net_length_mil"] == [0.0, 300.0] and d["escape_stub_mil"] == [27.0, 0.0]
    assert d["total_length_skew_before"] == 273.0            # the rule before 2026-12-19


def test_a_stub_straight_is_not_used_even_when_the_main_line_cannot_fill_the_gap():
    """P = 29 mil pad escape + one 40 mil main straight, N = 300 mil main line.
    The 29 mil straight could take a meander of its own; it must not."""
    board = _board([("U_P", 100.0, 100.0), ("U_N", 100.0, 300.0), ("U_N", 400.0, 300.0)])
    stub = _seg("U_P", (100.0, 100.0), (129.0, 100.0))
    tracks = [stub, _seg("U_P", (129.0, 100.0), (169.0, 100.0)),
              _seg("U_N", (100.0, 300.0), (400.0, 300.0))]
    result, (out, rep) = _run(board, tracks)

    d = _detail(rep, "U_")
    assert d["status"] == "tuned" and d["meander_segments"] == 1
    assert d["meanders"][0]["straight_mil"] == 40.0            # the main line's only straight
    assert d["meanders"][0]["added_mil"] < 14.0                # what a 40 mil straight gives
    assert _nets_tracks(out.tracks, "U_P")[0].pts == stub.pts   # the escape as it was
    assert d["escape_stub_mil"] == [29.0, 0.0]
    assert d["skew_before"] == 260.0                          # main lines 40 / 300
    assert d["skew_after"] == pytest.approx(260.0 - d["meanders"][0]["added_mil"], abs=0.01)
    assert rep["pairs_tuned"] == 1 and rep["pairs_within_tol_after"] == 0


def test_boundaries_30_mil_and_one_end_on_a_pad():
    """Four pairs on one board.

    S29  29 mil on a pad + main line     -> pad escape, pair within tolerance
    S31  31 mil on a pad + main line     -> counts: 31 mil over, tuned
    F29  29 mil with no pad at either end -> counts: 29 mil over, tuned
    B29  29 mil between two pads + main   -> pad escape (both ends on pads), within
    """
    pads = [("S29_P", 100.0, 100.0), ("S31_P", 100.0, 400.0), ("B29_P", 100.0, 1000.0),
            ("B29_P", 129.0, 1000.0)]
    board = _board(pads, nets=("S29_N", "S31_N", "F29_P", "F29_N", "B29_N"))
    tracks = [
        _seg("S29_P", (100.0, 100.0), (129.0, 100.0)), _seg("S29_P", (129.0, 100.0), (329.0, 100.0)),
        _seg("S29_N", (100.0, 180.0), (300.0, 180.0)),
        _seg("S31_P", (100.0, 400.0), (131.0, 400.0)), _seg("S31_P", (131.0, 400.0), (331.0, 400.0)),
        _seg("S31_N", (100.0, 480.0), (300.0, 480.0)),
        _seg("F29_P", (100.0, 700.0), (129.0, 700.0)), _seg("F29_P", (129.0, 700.0), (329.0, 700.0)),
        _seg("F29_N", (100.0, 780.0), (300.0, 780.0)),
        _seg("B29_P", (100.0, 1000.0), (129.0, 1000.0)), _seg("B29_P", (129.0, 1000.0), (329.0, 1000.0)),
        _seg("B29_N", (100.0, 1080.0), (300.0, 1080.0)),
    ]
    result, (out, rep) = _run(board, tracks)

    assert rep["pairs_total"] == 4
    assert rep["pairs_skinny"] == 2 and rep["pairs_tuned"] == 2 and rep["reverted"] is False
    assert rep["skew_before"] == {"F29_": 29.0, "S31_": 31.0}
    assert rep["pairs_within_tol_before"] == 2 and rep["pairs_within_tol_after"] == 4
    assert rep["pairs_all_escape_stubs"] == 0
    assert {d["pair"]: d["status"] for d in rep["pair_details"]} == {
        "S29_": "within", "S31_": "tuned", "F29_": "tuned", "B29_": "within"}
    assert _detail(rep, "S29_")["net_length_mil"] == [200.0, 200.0]
    assert _detail(rep, "S29_")["escape_stub_mil"] == [29.0, 0.0]
    assert _detail(rep, "B29_")["net_length_mil"] == [200.0, 200.0]
    assert _detail(rep, "B29_")["escape_stub_mil"] == [29.0, 0.0]
    assert _detail(rep, "S31_")["net_length_mil"][0] == 231.0          # 31 + 200: the 31 counts
    assert _detail(rep, "S31_")["escape_stub_mil"] == [0.0, 0.0]
    assert _detail(rep, "F29_")["net_length_mil"][0] == 229.0          # 29 + 200: no pad, it counts
    assert _detail(rep, "F29_")["escape_stub_mil"] == [0.0, 0.0]
    for base in ("S31_", "F29_"):
        d = _detail(rep, base)
        assert d["skew_after"] <= 5.0
        assert d["meander_segments"] == 1
        # N's main line (200) grew by exactly what its one meander added
        added = sum(m["added_mil"] for m in d["meanders"])
        assert d["net_length_mil"][1] == pytest.approx(200.0 + added, abs=0.015)
        assert d["skew_after"] == pytest.approx(d["skew_before"] - added, abs=0.015)
    # every pair is 29 or 31 mil over 5 on the total length: that rule would have
    # tuned all four.  Under it only the two tuned pairs end within 5; S29 and
    # B29 keep their 29 mil of pad escape, which nobody tunes any more.
    assert rep["total_length_pairs_within_tol_before"] == 0
    assert rep["total_length_pairs_within_tol_after"] == 2
    assert [d["pair"] for d in rep["pair_details"]
            if d["total_length_skew_after"] <= d["tol_mil"]] == ["F29_", "S31_"]
    for net in ("S29_P", "S29_N", "B29_P", "B29_N"):
        assert [s.pts for s in _nets_tracks(out.tracks, net)] == [s.pts for s in _nets_tracks(tracks, net)]
    for d in rep["pair_details"]:
        p_main, n_main = _ruler_mains(board, out.tracks, d["pair"] + "P", d["pair"] + "N")
        assert [round(p_main, 2), round(n_main, 2)] == d["net_length_mil"]   # the ruler agrees
        assert d["total_length_skew_before"] == pytest.approx(
            {"S29_": 29.0, "S31_": 31.0, "F29_": 29.0, "B29_": 29.0}[d["pair"]])


def test_pair_of_pad_escapes_only_has_no_skew_to_tune():
    """Both branches are one pad escape (M4's MIPI_DSI pairs): 27 / 20 mil."""
    board = _board([("C_P", 100.0, 100.0), ("C_N", 100.0, 300.0)])
    tracks = [_seg("C_P", (100.0, 100.0), (127.0, 100.0)),
              _seg("C_N", (100.0, 300.0), (120.0, 300.0))]
    result, (out, rep) = _run(board, tracks)

    assert out is result and rep["pairs_skinny"] == 0
    assert rep["pairs_within_tol_before"] == 1 and rep["pairs_within_tol_after"] == 1
    assert rep["pairs_all_escape_stubs"] == 1
    assert rep["total_length_pairs_within_tol_before"] == 0     # 7 mil on the total length
    assert rep["total_length_pairs_within_tol_after"] == 0
    d = rep["pair_details"][0]
    assert d["status"] == "within" and d["skew_before"] == d["skew_after"] == 0.0
    assert d["total_length_skew_before"] == 7.0
    assert d["net_length_mil"] == [0.0, 0.0] and d["escape_stub_mil"] == [27.0, 20.0]


def test_report_with_both_rules_is_json_serialisable():
    board = _board([("T_P", 100.0, 100.0)], nets=("T_N",))
    _, (out, rep) = _run(board, [_seg("T_P", (100.0, 100.0), (125.0, 100.0)),
                                 _seg("T_P", (125.0, 100.0), (325.0, 100.0)),
                                 _seg("T_N", (100.0, 300.0), (350.0, 300.0))])
    decoded = json.loads(json.dumps(rep))
    assert decoded["pair_details"] == rep["pair_details"]
    assert rep["pairs_total"] == 1 and out is not None


def test_what_is_left_out_survives_the_ses_round_trip(tmp_path):
    """human_diff judges the tracks in memory, the ruler the written SES: the
    stub verdict must not change in between (SES coordinates are rounded to
    0.001 mil, collinear vertices dropped)."""
    from gpurouter.io.ses_io import export_ses, load_ses

    board = _board([("E_P", 100.0, 100.0), ("E_P", 100.0, 130.0)])
    board.nets.setdefault("E_N", [])
    tracks = [_seg("E_P", (100.0, 100.0), (130.0, 100.0)),          # 30.0 exactly: a stub
              _seg("E_P", (130.0, 100.0), (330.0, 100.0)),
              _seg("E_P", (100.0, 130.0), (99.4, 130.0)),           # a 0.6 mil tail on a pad
              _seg("E_N", (100.0, 300.0), (350.0, 300.0))]
    result, (out, rep) = _run(board, tracks)
    ses = tmp_path / "e.ses"
    export_ses(str(ses), board, out, include_fixed=False)
    again, warnings = load_ses(str(ses), board)
    assert warnings == []
    d = _detail(rep, "E_")
    assert d["status"] == "tuned" and d["skew_before"] == 50.0     # main lines 200 / 250
    p_main, n_main = _ruler_mains(board, again.tracks, "E_P", "E_N")
    assert [round(p_main, 2), round(n_main, 2)] == d["net_length_mil"]
    p_all = sum(R._segment_length(s.pts) for s in again.tracks if s.net == "E_P")
    # the 30.0 mil track and the 0.6 mil tail are left out on both sides of the SES
    assert round(p_all - p_main, 2) == d["escape_stub_mil"][0] == 30.6


# ===========================================================================
# 3 · SI audit
# ===========================================================================
def test_si_audit_counts_by_the_main_line_skew():
    """K: main lines 300 / 300 with a 20 mil pad escape on P.  W: 300 / 350."""
    board = _board([("K_P", 100.0, 100.0), ("K_N", 100.0, 300.0), ("K_N", 400.0, 300.0)])
    cs = _cs([("K_P", "K_N"), ("W_P", "W_N")])
    tracks = [_seg("K_P", (100.0, 100.0), (120.0, 100.0)), _seg("K_P", (120.0, 100.0), (420.0, 100.0)),
              _seg("K_N", (100.0, 300.0), (400.0, 300.0)),
              _seg("W_P", (100.0, 600.0), (400.0, 600.0)), _seg("W_N", (100.0, 660.0), (450.0, 660.0))]
    rep = audit_si(board, cs, RouteResult(board_name="mini", tracks=tracks, vias=[]))

    assert rep["diff_pairs_total"] == 2
    assert rep["diff_pairs_within_5mil"] == 1
    assert rep["diff_skew_pass_rate_pct"] == 50.0
    assert rep["diff_skew_samples_mil"] == {"K_P|K_N": 0.0, "W_P|W_N": 50.0}
    assert rep["diff_skew_excludes_escape_stub"] is True
    # the rule before 2026-12-19, kept next to it: neither pair was within 5 mil
    assert rep["total_length_diff_pairs_within_5mil"] == 0
    assert rep["total_length_diff_skew_pass_rate_pct"] == 0.0
    assert rep["total_length_diff_skew_samples_mil"] == {"K_P|K_N": 20.0, "W_P|W_N": 50.0}


def test_si_audit_branch_without_main_line():
    """One branch is a pad escape only (0 mil of main line), the other 300:
    300 mil over, under either rule."""
    board = _board([("S_P", 100.0, 100.0), ("S_N", 100.0, 300.0), ("S_N", 400.0, 300.0)])
    cs = _cs([("S_P", "S_N")])
    tracks = [_seg("S_P", (100.0, 100.0), (127.0, 100.0)), _seg("S_N", (100.0, 300.0), (400.0, 300.0))]
    rep = audit_si(board, cs, RouteResult(board_name="mini", tracks=tracks, vias=[]))
    assert rep["diff_pairs_total"] == 1 and rep["diff_pairs_within_5mil"] == 0
    assert rep["diff_skew_samples_mil"] == {"S_P|S_N": 300.0}
    assert rep["total_length_diff_skew_samples_mil"] == {"S_P|S_N": 273.0}


def test_si_audit_pair_of_pad_escapes_only_is_within():
    board = _board([("C_P", 100.0, 100.0), ("C_N", 100.0, 300.0)])
    cs = _cs([("C_P", "C_N")])
    tracks = [_seg("C_P", (100.0, 100.0), (127.0, 100.0)), _seg("C_N", (100.0, 300.0), (120.0, 300.0))]
    rep = audit_si(board, cs, RouteResult(board_name="mini", tracks=tracks, vias=[]))
    assert rep["diff_pairs_within_5mil"] == 1 and rep["diff_skew_pass_rate_pct"] == 100.0
    assert rep["diff_skew_samples_mil"] == {"C_P|C_N": 0.0}
    assert rep["total_length_diff_pairs_within_5mil"] == 0
    assert rep["total_length_diff_skew_samples_mil"] == {"C_P|C_N": 7.0}


def test_si_audit_and_human_diff_agree_on_every_pair():
    board = _board([("S29_P", 100.0, 100.0), ("S31_P", 100.0, 400.0), ("B29_P", 100.0, 1000.0),
                    ("B29_P", 129.0, 1000.0), ("C_P", 100.0, 1300.0), ("C_N", 100.0, 1380.0)],
                   nets=("S29_N", "S31_N", "F29_P", "F29_N", "B29_N"))
    tracks = [
        _seg("S29_P", (100.0, 100.0), (129.0, 100.0)), _seg("S29_P", (129.0, 100.0), (329.0, 100.0)),
        _seg("S29_N", (100.0, 180.0), (300.0, 180.0)),
        _seg("S31_P", (100.0, 400.0), (131.0, 400.0)), _seg("S31_P", (131.0, 400.0), (331.0, 400.0)),
        _seg("S31_N", (100.0, 480.0), (300.0, 480.0)),
        _seg("B29_P", (100.0, 1000.0), (129.0, 1000.0)), _seg("B29_P", (129.0, 1000.0), (329.0, 1000.0)),
        _seg("B29_N", (100.0, 1080.0), (300.0, 1080.0)),
        _seg("C_P", (100.0, 1300.0), (127.0, 1300.0)), _seg("C_N", (100.0, 1380.0), (120.0, 1380.0)),
    ]
    cs = _cs([("S29_P", "S29_N"), ("S31_P", "S31_N"), ("B29_P", "B29_N"), ("C_P", "C_N")])
    result = RouteResult(board_name="mini", tracks=tracks, vias=[])
    _, (_, rep) = _run(board, tracks, constraints=cs)
    si = audit_si(board, cs, result)
    assert rep["pairs_total"] == si["diff_pairs_total"] == 4
    # within by the main-line skew: S29, B29 (pad escapes) and C (two pad escapes only)
    assert rep["pairs_within_tol_before"] == si["diff_pairs_within_5mil"] == 3
    assert rep["total_length_pairs_within_tol_before"] == si["total_length_diff_pairs_within_5mil"]
    for d in rep["pair_details"]:
        p_net, n_net = d["pair"].split("|")
        assert si["diff_skew_samples_mil"][d["pair"]] == pytest.approx(d["skew_before"], abs=0.01)
        assert (si["total_length_diff_skew_samples_mil"][d["pair"]]
                == pytest.approx(d["total_length_skew_before"], abs=0.01))
        p_main, n_main = _ruler_mains(board, result.tracks, p_net, n_net)
        assert abs(p_main - n_main) == pytest.approx(d["skew_before"], abs=0.01)


# ===========================================================================
# 4 · human_diffpair: plan and band for the main-line skew only
# ===========================================================================
PITCH = 2.0
BOUNDS = (400, 400)        # nx, ny of the reserve grid (origin 0,0)


def test_pair_skew_with_total_lengths():
    r = hdp.pair_skew(300.0, 300.0, p_total_mil=320.0, n_total_mil=300.0)
    assert r["skew_mil"] == 0.0 and r["needs_tuning"] is False and r["short"] is None
    assert r["total_skew_mil"] == pytest.approx(20.0)
    assert r["p_escape_stub_mil"] == pytest.approx(20.0) and r["n_escape_stub_mil"] == 0.0
    # a branch without a main line is 0, not "missing": the pair is 1787 mil over
    r = hdp.pair_skew(0.0, 1787.1, p_total_mil=28.61, n_total_mil=1815.82)
    assert r["valid"] is True and r["needs_tuning"] is True and r["short"] == "P"
    assert r["skew_mil"] == pytest.approx(1787.1)
    assert hdp.pair_skew(0.0, 1787.1)["valid"] is False          # no totals given: as before
    # two branches of pad escapes only: nothing to compare, no skew
    r = hdp.pair_skew(0.0, 0.0, p_total_mil=27.2, n_total_mil=20.0)
    assert r["valid"] is True and r["needs_tuning"] is False and r["short"] is None
    assert r["total_skew_mil"] == pytest.approx(7.2)
    # not routed at all is still "missing"
    assert hdp.pair_skew(0.0, 300.0, p_total_mil=0.0, n_total_mil=300.0)["reason"] == "missing-branch"


def test_branch_lengths_and_straights_with_pads():
    board = _board([("A_P", 100.0, 200.0)])
    task = _Task("A_P", [TrackSeg("A_P", 0, ((100.0, 200.0), (120.0, 200.0)), 4.0),
                         TrackSeg("A_P", 0, ((120.0, 200.0), (420.0, 200.0)), 4.0)])
    assert hdp.branch_length(task) == pytest.approx(320.0)
    assert hdp.branch_net_length(task) == pytest.approx(320.0)            # no pads: the total
    assert hdp.branch_net_length(task, board) == pytest.approx(300.0)
    assert hdp.branch_net_length(task, board.pads) == pytest.approx(300.0)
    assert hdp.branch_net_length(task, [("A_P", 100.0, 200.0)]) == pytest.approx(300.0)
    both = hdp.branch_straights(task)
    assert [(s["track"], s["index"], s["span"]) for s in both] == [(0, 0, 20.0), (1, 0, 300.0)]
    main = hdp.branch_straights(task, pads=board)
    assert [(s["track"], s["index"], s["span"]) for s in main] == [(1, 0, 300.0)]


def _stub_pair():
    """P = 20 mil pad escape + 300 mil main line, N = 300 mil main line."""
    board = _board([("A_P", 100.0, 200.0)])
    p = _Task("A_P", [TrackSeg("A_P", 0, ((100.0, 200.0), (120.0, 200.0)), 4.0),
                      TrackSeg("A_P", 0, ((120.0, 200.0), (420.0, 200.0)), 4.0)])
    n = _Task("A_N", [TrackSeg("A_N", 0, ((100.0, 210.0), (400.0, 210.0)), 4.0)])
    return board, p, n


def test_pair_reserve_gives_no_band_when_only_the_total_length_is_out():
    """Main lines equal, the whole difference (20 mil) in P's pad escape."""
    board, p, n = _stub_pair()
    for pads in (board, board.pads, [("A_P", 100.0, 200.0)]):
        r = hdp.pair_reserve(p, n, PITCH, pads=pads, bounds=BOUNDS)
        assert r["reason"] == "within-tolerance"
        assert r["band"] is None and r["plan"] is None and r["meander"] is None
        assert r["skew"]["needs_tuning"] is False and r["skew"]["skew_mil"] == 0.0
        assert r["skew"]["total_skew_mil"] == pytest.approx(20.0)      # report only
    # the same without the pads: nothing tells a stub from a main line, so the
    # total lengths decide, as before 2026-12-19
    r = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS)
    assert r["reason"] == "ok" and r["band"] is not None and r["band"]["band"]
    assert r["skew"]["needs_tuning"] is True and r["skew"]["total_skew_mil"] == r["skew"]["skew_mil"]


def test_entry_pair_reserve_passes_the_pads_through(monkeypatch):
    board, p, n = _stub_pair()
    monkeypatch.setenv(hdp.ENV_SWITCH, "1")
    r = hdp.entry_pair_reserve(p, n, PITCH, pads=board, bounds=BOUNDS)
    assert r["reason"] == "within-tolerance" and r["band"] is None
    monkeypatch.setenv(hdp.ENV_SWITCH, "0")
    assert hdp.entry_pair_reserve(p, n, PITCH, pads=board, bounds=BOUNDS) is None


def test_pair_reserve_plans_on_the_main_line_when_the_main_lines_differ():
    """P = 25 mil pad escape + 200 mil main line, N = 250 mil main line."""
    board = _board([("A_P", 100.0, 200.0)], nets=("A_N",))
    p = _Task("A_P", [TrackSeg("A_P", 0, ((100.0, 200.0), (125.0, 200.0)), 4.0),
                      TrackSeg("A_P", 0, ((125.0, 200.0), (325.0, 200.0)), 4.0)])
    n = _Task("A_N", [TrackSeg("A_N", 0, ((100.0, 210.0), (350.0, 210.0)), 4.0)])
    r = hdp.pair_reserve(p, n, PITCH, pads=board, bounds=BOUNDS)
    assert r["reason"] == "ok" and r["band"] is not None and r["band"]["band"]
    assert r["skew"]["short"] == "P" and r["skew"]["skew_mil"] == pytest.approx(50.0)
    assert r["skew"]["total_skew_mil"] == pytest.approx(25.0)
    plan = r["plan"]
    assert plan["rounds"] and plan["done"] is True
    assert [(rd["straight"], rd["span_mil"]) for rd in plan["rounds"]] == [(0, 200.0)]
    assert [(c["track"], c["index"], c["span_mil"]) for c in r["meander"]["straights"]] == [(1, 0, 200.0)]

    # what the real apply_human_diff does with these tracks, the ruler's rule:
    tracks = list(p.tracks) + list(n.tracks)
    result = RouteResult(board_name="mini", tracks=tracks, vias=[])
    out, rep = hd.apply_human_diff(board, result, enabled=True)
    d = _detail(rep, "A_")
    assert d["meander_segments"] == len(plan["rounds"])
    assert d["skew_after"] <= 5.0
    assert [m["added_mil"] for m in d["meanders"]] == [round(rd["add_mil"], 2) for rd in plan["rounds"]]


def test_pair_reserve_short_branch_of_stubs_only():
    """P is one 27 mil pad escape whose straight could take a meander, N a
    300 mil main line: with the pads there is nothing on P's main line."""
    board = _board([("A_P", 100.0, 200.0)])
    p = _Task("A_P", [TrackSeg("A_P", 0, ((100.0, 200.0), (127.0, 200.0)), 4.0)])
    n = _Task("A_N", [TrackSeg("A_N", 0, ((100.0, 210.0), (400.0, 210.0)), 4.0)])
    r = hdp.pair_reserve(p, n, PITCH, pads=board, bounds=BOUNDS)
    assert r["reason"] == "no-main-straight"
    assert r["band"] is None and r["meander"] is None
    assert r["skew"]["needs_tuning"] is True and r["skew"]["short"] == "P"
    assert r["skew"]["skew_mil"] == pytest.approx(300.0)
    assert r["plan"] is not None and r["plan"]["rounds"] == []
    # without the pads the stub's straight is a candidate, as before
    r = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS)
    assert r["reason"] == "ok" and r["band"]["band"]
    assert [(c["track"], c["index"]) for c in r["meander"]["straights"]] == [(0, 0)]


def test_pair_reserve_stub_boundaries():
    """29 mil on a pad is left out (no band), 31 mil on a pad counts (band)."""
    for length, reason in ((29.0, "within-tolerance"), (30.0, "within-tolerance"),
                           (31.0, "ok")):
        board = _board([("A_P", 100.0, 200.0), ("A_P", 100.0 + length, 200.0)])
        p = _Task("A_P", [TrackSeg("A_P", 0, ((100.0, 200.0), (100.0 + length, 200.0)), 4.0),
                          TrackSeg("A_P", 0, ((100.0 + length, 200.0), (300.0 + length, 200.0)), 4.0)])
        n = _Task("A_N", [TrackSeg("A_N", 0, ((100.0, 210.0), (300.0, 210.0)), 4.0)])
        r = hdp.pair_reserve(p, n, PITCH, pads=board, bounds=BOUNDS)
        assert r["reason"] == reason, length
        assert (r["band"] is not None) == (reason == "ok")
        assert r["skew"]["skew_mil"] == pytest.approx(0.0 if length <= 30.0 else length)
    # both ends on pads: still left out; no end on a pad: it counts
    board = _board([("A_P", 100.0, 200.0), ("A_P", 129.0, 200.0)])
    p = _Task("A_P", [TrackSeg("A_P", 0, ((100.0, 200.0), (129.0, 200.0)), 4.0),
                      TrackSeg("A_P", 0, ((129.0, 200.0), (329.0, 200.0)), 4.0)])
    n = _Task("A_N", [TrackSeg("A_N", 0, ((100.0, 210.0), (300.0, 210.0)), 4.0)])
    assert hdp.pair_reserve(p, n, PITCH, pads=board, bounds=BOUNDS)["reason"] == "within-tolerance"
    board = _board([])
    assert hdp.pair_reserve(p, n, PITCH, pads=board, bounds=BOUNDS)["reason"] == "ok"


def test_pair_reserve_and_apply_human_diff_see_the_same_pairs_on_one_board():
    """The four boundary pairs of the human_diff test, as tasks."""
    board = _board([("S29_P", 100.0, 100.0), ("S31_P", 100.0, 400.0), ("B29_P", 100.0, 1000.0),
                    ("B29_P", 129.0, 1000.0)],
                   nets=("S29_N", "S31_N", "F29_P", "F29_N", "B29_N"))
    pairs = {
        "S29_": ([((100.0, 100.0), (129.0, 100.0)), ((129.0, 100.0), (329.0, 100.0))],
                 [((100.0, 180.0), (300.0, 180.0))]),
        "S31_": ([((100.0, 400.0), (131.0, 400.0)), ((131.0, 400.0), (331.0, 400.0))],
                 [((100.0, 480.0), (300.0, 480.0))]),
        "F29_": ([((100.0, 700.0), (129.0, 700.0)), ((129.0, 700.0), (329.0, 700.0))],
                 [((100.0, 780.0), (300.0, 780.0))]),
        "B29_": ([((100.0, 1000.0), (129.0, 1000.0)), ((129.0, 1000.0), (329.0, 1000.0))],
                 [((100.0, 1080.0), (300.0, 1080.0))]),
    }
    tracks = []
    for base, (p_tr, n_tr) in pairs.items():
        tracks += [TrackSeg(base + "P", 0, seg, 4.0) for seg in p_tr]
        tracks += [TrackSeg(base + "N", 0, seg, 4.0) for seg in n_tr]
    _, (out, rep) = _run(board, tracks)
    for base, (p_tr, n_tr) in pairs.items():
        p = _Task(base + "P", [TrackSeg(base + "P", 0, seg, 4.0) for seg in p_tr])
        n = _Task(base + "N", [TrackSeg(base + "N", 0, seg, 4.0) for seg in n_tr])
        r = hdp.pair_reserve(p, n, PITCH, pads=board, bounds=BOUNDS)
        d = _detail(rep, base)
        # a band exactly for the pairs the engine tunes, on none of the others
        assert (r["band"] is not None) == (d["status"] == "tuned"), base
        assert r["skew"]["skew_mil"] == pytest.approx(d["skew_before"]), base
        assert r["skew"]["total_skew_mil"] == pytest.approx(d["total_length_skew_before"]), base
        if d["status"] == "tuned":
            assert len(r["plan"]["rounds"]) == d["meander_segments"] == 1, base
            meander = d["meanders"][0]
            # the straight the band covers is the straight that was meandered
            n_task = next(t for t in (p, n) if t.net == base + r["skew"]["short"])
            covered = r["meander"]["straights"][0]
            a, b = n_task.tracks[covered["track"]].pts[covered["index"]:covered["index"] + 2]
            assert [round(a[0], 2), round(a[1], 2)] == meander["from"], base
            assert [round(b[0], 2), round(b[1], 2)] == meander["to"], base


def test_snake_plan_on_main_line_lengths_only():
    """The plan is fed main-line lengths and main-line straights; a short
    branch without a main line has nothing to meander."""
    plan = hdp.snake_plan(0.0, 1787.1, 5.0, [])
    assert plan["short"] == "P" and plan["rounds"] == [] and plan["done"] is False
    assert plan["required_add_mil"] == pytest.approx(1782.1) and plan["remaining_mil"] == pytest.approx(1782.1)
    plan = hdp.snake_plan(200.0, 250.0, 5.0, [200.0])
    assert plan["short"] == "P" and plan["done"] is True and len(plan["rounds"]) == 1
    est = hdp.snake_estimate(50.0, 5.0, 200.0)
    assert est["tunable"] and est["covers_required"] and est["reason"] == "ok"
