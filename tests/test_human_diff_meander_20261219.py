"""human_diff v2 (2026-12-19): side choice, best straight, several straights.

Pure CPU.  The boards are hand-built the same way as in
``test_human_diff_report_fields_20261219.py`` (no outline, 1 mil clearances,
4 mil wide tracks); the real module is imported and the LOCKED ExactDRC runs
on the tiny single-net projections exactly as in production.

What is pinned here, one group per design decision:

* ``_trombone``'s ``side`` parameter is a pure mirror of the shape.
* Left illegal / right legal -> the meander goes right.
* Both sides legal -> the larger gain; then no acute corner at the meander's
  ends; then the side farther from the obstacles; a tie keeps v1's left.
* Several straights -> the one that can add the most, not the first legal one.
* One straight is not enough -> the next one is used; a straight that already
  carries a meander, and the legs it is made of, are never used again.
* One long straight takes a large skew in a single round (no 42.5 mil / round).
* The shapes come in steps: a round widens its window when the largest legal
  one falls short, and a pair is done only when it is within tolerance.
* The per-pair total stops at ``MAX_TOTAL_ADD_MIL``.
* Everything else on the polyline is kept (v1 dropped it), an ExactDRC
  refusal falls through to the next option, and the result is deterministic.
* ``pair_details`` lists each pair's meanders.
"""
from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

import pytest

PKG = str(Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, LayerSpec, RouteResult, TrackSeg,
)

hd = importlib.import_module("gpurouter.engine.human_diff")

LEFT, RIGHT = hd.SIDE_LEFT, hd.SIDE_RIGHT
CAP = 2.0 * (math.sqrt(2.0) - 1.0)          # gain of one tooth per mil of swing


def _mini_board(nets):
    rules = GlobalDesignRules(clearance_track_track=1.0, clearance_pad_track=1.0,
                              clearance_copper_edge=1.0)
    return BoardIR(
        name="mini", nets={n: [] for n in nets},
        layers=[LayerSpec(0, "TopLayer", 1), LayerSpec(1, "BottomLayer", 2)],
        rules=rules,
    )


def _seg(net, layer, a, b, width=4.0):
    return TrackSeg(net, layer, (a, b), width)


def _run(board, tracks, **kw):
    result = RouteResult(board_name="mini", tracks=list(tracks), vias=[])
    return hd.apply_human_diff(board, result, enabled=True, **kw)


def _tracks(out, net):
    return [s for s in out.tracks if s.net == net]


def _detail(rep, base):
    return next(d for d in rep["pair_details"] if d["pair"] == base)


def _length(pts):
    return sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(pts, pts[1:]))


def _offsets(pts, a, b):
    """Signed lateral offset of every point from the straight a->b (left is +)."""
    (x0, y0), (x1, y1) = a, b
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    return [-(x - x0) * uy + (y - y0) * ux for x, y in pts]


def _cos_turn(p, q, r):
    """Cosine of the turn at q between the legs p->q and q->r."""
    a = (q[0] - p[0], q[1] - p[1])
    b = (r[0] - q[0], r[1] - q[1])
    return (a[0] * b[0] + a[1] * b[1]) / (math.hypot(*a) * math.hypot(*b))


def _inside_angle(p, q, r):
    """The corner's inside angle at q in degrees (180 = straight, 0 = fold-back)."""
    return 180.0 - math.degrees(math.acos(max(-1.0, min(1.0, _cos_turn(p, q, r)))))


def _one_trombone(a, b, n, s, side):
    """The polyline ``_trombone`` builds for n teeth of swing s on ``side``
    (two 45-degree legs and a plateau per tooth, as its docstring says)."""
    (x0, y0), (x1, y1) = a, b
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy * side, ux * side
    step = L / n
    pts = [tuple(a)]
    for j in range(n):
        pts.append((x0 + ux * (j * step + s) + nx * s, y0 + uy * (j * step + s) + ny * s))
        pts.append((x0 + ux * ((j + 1) * step - s) + nx * s,
                    y0 + uy * ((j + 1) * step - s) + ny * s))
        pts.append((x0 + ux * (j + 1) * step, y0 + uy * (j + 1) * step))
    return pts


def _assert_is_one_trombone(pts, m):
    """``pts`` is exactly the one meander record ``m`` describes, nothing stacked on it."""
    side = 1 if m["side"] == "left" else -1
    expected = _one_trombone(tuple(m["from"]), tuple(m["to"]), m["teeth"], m["swing_mil"], side)
    assert len(pts) == len(expected)
    for p, q in zip(pts, expected):
        assert p == pytest.approx(q, abs=0.03)          # swing_mil is stored to 0.01


# ---------------------------------------------------------------------------
# _trombone's side parameter
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("a,b,target", [((0.0, 0.0), (200.0, 0.0), 30.0),
                                         ((10.0, 20.0), (133.4, 65.6), 17.3),
                                         ((5.0, -3.0), (-295.0, -3.0), 42.0)])
def test_side_parameter_mirrors_the_shape(a, b, target):
    default = hd._trombone(a, b, hd.MAX_SWING_MIL, target)
    left = hd._trombone(a, b, hd.MAX_SWING_MIL, target, LEFT)
    right = hd._trombone(a, b, hd.MAX_SWING_MIL, target, RIGHT)
    assert default == left                                   # the old call is the old shape
    assert left is not None and len(right) == len(left)
    assert right[0] == left[0] and right[-1] == left[-1]     # same endpoints
    off_l, off_r = _offsets(left, a, b), _offsets(right, a, b)
    assert [pytest.approx(-o, abs=1e-9) for o in off_l] == off_r   # mirrored
    assert max(off_l) > 0 and min(off_r) < 0
    assert _length(right) == pytest.approx(_length(left), abs=1e-9)  # same gain


# ---------------------------------------------------------------------------
# side choice
# ---------------------------------------------------------------------------
def test_left_blocked_right_free_swings_right():
    """A foreign track runs 1 mil above the straight's copper: the baseline is
    legal, no meander is (the smallest one swings 1.75 mil), so v1's left side
    is out and the pair used to be given up as no_space."""
    board = _mini_board(("DP", "DN", "OTHER"))
    dp = _seg("DP", 0, (10.0, 100.0), (210.0, 100.0))          # 200 mil
    dn = _seg("DN", 0, (10.0, 400.0), (225.0, 400.0))          # 215 mil: skew 15
    lid = _seg("OTHER", 0, (10.0, 105.0), (210.0, 105.0))      # copper 103..107

    out, rep = _run(board, [dp, dn, lid])

    assert rep["pairs_reverted"] == 0 and rep["pairs_no_space"] == 0
    assert rep["applied"] is True
    detail = _detail(rep, "D")
    assert detail["status"] == "tuned" and detail["skew_after"] <= detail["tol_mil"]
    assert detail["meander_segments"] == 1 and detail["meanders"][0]["side"] == "right"
    tuned = _tracks(out, "DP")[0].pts
    assert tuned[0] == dp.pts[0] and tuned[-1] == dp.pts[-1]
    assert max(y for _x, y in tuned) <= 100.0 + 1e-9           # nothing on the left
    assert min(y for _x, y in tuned) < 100.0                   # and a real meander on the right
    # the left really is out: v1's own screen refuses every left shape
    result = RouteResult(board_name="mini", tracks=[dp, dn, lid], vias=[])
    obstacles = hd._seg_obstacles(board, result, "DP", 0)
    left_shapes = list(hd._shapes(dp.pts[0], dp.pts[1], 15.5, LEFT, 200.0))
    assert left_shapes                                  # shapes exist ...
    assert not any(hd._coords_legal(p, 0, 4.0, obstacles, board) for _g, p in left_shapes)
    assert hd._coords_legal(dp.pts, 0, 4.0, obstacles, board)       # ... but the baseline is fine


def test_both_sides_legal_takes_the_side_farther_from_obstacles():
    """Equal gain on both sides: the obstacle decides.  Above, the partner itself
    is the obstacle; below, a foreign net; with nothing near, left as v1."""
    def board_and_tracks(other_y):
        board = _mini_board(("DP", "DN", "OTHER")) if other_y is not None else _mini_board(("DP", "DN"))
        dp = _seg("DP", 0, (10.0, 100.0), (210.0, 100.0))
        if other_y is None:                               # partner far away, nothing else
            dn = _seg("DN", 0, (10.0, 400.0), (220.5, 400.0))
            return board, [dp, dn]
        if other_y > 100.0:
            dn = _seg("DN", 0, (10.0, other_y), (220.5, other_y))   # 210.5 mil: skew 10.5
            return board, [dp, dn]
        dn = _seg("DN", 0, (10.0, 400.0), (220.5, 400.0))
        return board, [dp, dn, _seg("OTHER", 0, (10.0, other_y), (210.0, other_y))]

    for other_y, side in ((118.0, "right"), (82.0, "left"), (None, "left")):
        board, tracks = board_and_tracks(other_y)
        out, rep = _run(board, tracks)
        d = _detail(rep, "D")
        assert d["status"] == "tuned" and d["skew_after"] <= d["tol_mil"], other_y
        assert d["meanders"][0]["side"] == side, other_y
        ys = [y for _x, y in _tracks(out, "DP")[0].pts]
        assert (max(ys) <= 100.0 + 1e-9) if side == "right" else (min(ys) >= 100.0 - 1e-9)


def test_preferred_side_order():
    """One straight legal on both sides: gain, then no acute corner, then room,
    then left.  ``_preferred`` returns (first tried, fallback)."""
    def opt(added, acute, room):
        return {"added": added, "acute": acute, "room": room}

    big, small = opt(12.0, 1, 0.5), opt(11.0, 0, 80.0)
    assert hd._preferred(big, small) == (big, small)        # gain outranks the rest
    assert hd._preferred(small, big) == (big, small)
    a, b = opt(12.0, 1, 80.0), opt(12.0, 0, 0.5)
    assert hd._preferred(a, b) == (b, a)                    # no acute corner outranks room
    assert hd._preferred(b, a) == (b, a)
    a, b = opt(12.0, 0, 10.0), opt(12.0, 0, 10.0 + hd.SIDE_TIE_MIL - 0.01)
    assert hd._preferred(a, b) == (a, b) and hd._preferred(b, a) == (b, a)   # a tie keeps left
    a, b = opt(12.0, 0, 10.0), opt(12.0, 0, 10.0 + hd.SIDE_TIE_MIL + 0.01)
    assert hd._preferred(a, b) == (b, a) and hd._preferred(b, a) == (b, a)   # more room wins


def test_side_without_an_acute_corner_beats_a_tie_in_room():
    """The straight ends in a 90-degree stub.  Swinging towards the stub makes
    the last leg meet it at 45 degrees; the other side meets it at 135.  Room
    is equal (nothing near), so the corner decides."""
    board = _mini_board(("DP", "DN"))
    dp = TrackSeg("DP", 0, ((10.0, 100.0), (210.0, 100.0), (210.0, 120.0)), 4.0)   # 220 mil
    dn = _seg("DN", 0, (10.0, 400.0), (250.5, 400.0))          # 240.5 mil: skew 20.5
    out, rep = _run(board, [dp, dn])
    d = _detail(rep, "D")
    assert d["status"] == "tuned" and d["skew_after"] <= d["tol_mil"]
    assert d["meander_segments"] == 1
    m = d["meanders"][0]
    assert m["side"] == "right" and m["acute_corners"] == 0 and m["straight_mil"] == 200.0
    pts = _tracks(out, "DP")[0].pts
    assert pts[-2:] == dp.pts[-2:]                             # the stub is kept
    assert _inside_angle(pts[-3], pts[-2], pts[-1]) == pytest.approx(135.0)


def test_exactdrc_refusal_falls_through_to_the_other_side(monkeypatch):
    """The preferred side is screened legal but ExactDRC refuses it: the other
    side of the same straight is tried next, and the refused shape never again."""
    board = _mini_board(("DP", "DN", "OTHER"))
    dp = _seg("DP", 0, (10.0, 100.0), (210.0, 100.0))
    dn = _seg("DN", 0, (10.0, 400.0), (220.5, 400.0))
    below = _seg("OTHER", 0, (10.0, 82.0), (210.0, 82.0))      # makes left the preferred side
    real_judge = hd.judge_net
    calls = []

    def refuse_left(b, r, net):
        counts = real_judge(b, r, net)
        calls.append(counts)
        if any(y > 100.0 + 1e-9 for s in r.tracks if s.net == "DP" for _x, y in s.pts):
            return dict(counts, clearance=counts.get("clearance", 0) + 1)
        return counts

    monkeypatch.setattr(hd, "judge_net", refuse_left)
    try:
        out, rep = _run(board, [dp, dn, below])
    finally:
        monkeypatch.setattr(hd, "judge_net", real_judge)

    d = _detail(rep, "D")
    assert d["status"] == "tuned" and d["skew_after"] <= d["tol_mil"]
    assert d["meanders"][0]["side"] == "right"
    assert len(calls) == 3            # before, the refused left meander, the right one
    assert max(y for _x, y in _tracks(out, "DP")[0].pts) <= 100.0 + 1e-9


# ---------------------------------------------------------------------------
# which straight
# ---------------------------------------------------------------------------
def _three_straights():
    """DP = 40 + 90 + 300 mil in that stored order, all far apart; DN is 60 mil
    longer.  The first straight can add 13.3, the second 34.0, the last 55.5."""
    dp = [_seg("DP", 0, (10.0, 10.0), (50.0, 10.0)),
          _seg("DP", 0, (10.0, 60.0), (100.0, 60.0)),
          _seg("DP", 0, (10.0, 120.0), (310.0, 120.0))]
    dn = _seg("DN", 0, (10.0, 300.0), (500.0, 300.0))          # 490 mil vs 430: skew 60
    return _mini_board(("DP", "DN")), dp, dn


def test_takes_the_straight_that_can_add_the_most_not_the_first():
    board, dp, dn = _three_straights()
    out, rep = _run(board, dp + [dn])
    d = _detail(rep, "D")
    assert d["status"] == "tuned" and d["skew_after"] <= d["tol_mil"]
    assert d["meander_segments"] == 1                          # one straight was enough
    m = d["meanders"][0]
    assert m["to"] == [310.0, 120.0] and m["straight_mil"] == 300.0   # the last one, not the first
    assert 55.0 <= m["added_mil"] <= 56.0 and m["teeth"] == 4
    tuned = _tracks(out, "DP")
    assert tuned[0].pts == dp[0].pts and tuned[1].pts == dp[1].pts    # first two untouched
    assert len(tuned[2].pts) == 1 + 3 * 4
    assert tuned[2].pts[0] == dp[2].pts[0] and tuned[2].pts[-1] == dp[2].pts[-1]
    assert m["layer"] == 0 and m["layer_name"] == "TopLayer"


def test_next_straight_used_when_one_is_not_enough_and_never_stacked():
    """DP = 40 mil (adds at most 13.3) + 60 mil (at most 21.5); the pair needs 25."""
    board = _mini_board(("DP", "DN"))
    dp = [_seg("DP", 0, (10.0, 10.0), (50.0, 10.0)),
          _seg("DP", 0, (10.0, 120.0), (70.0, 120.0))]
    dn = _seg("DN", 0, (10.0, 300.0), (140.0, 300.0))          # 130 mil vs 100: skew 30

    out, rep = _run(board, dp + [dn])
    d = _detail(rep, "D")
    assert d["status"] == "tuned" and d["skew_after"] <= d["tol_mil"]
    assert d["meander_segments"] == 2
    first, second = d["meanders"]
    # the bigger straight first, then the other one
    assert (first["to"], second["to"]) == ([70.0, 120.0], [50.0, 10.0])
    assert first["added_mil"] == pytest.approx(26.0 * CAP, abs=0.01)     # its full capacity
    assert second["added_mil"] >= hd.MIN_ADD_MIL
    assert first["added_mil"] + second["added_mil"] == pytest.approx(30.0 - d["skew_after"], abs=0.02)
    # one trombone per straight, nothing stacked on the first one's legs
    # (36.8 mil legs and an 8 mil plateau: all long enough to be candidates)
    tuned = sorted(_tracks(out, "DP"), key=lambda s: s.pts[0][1])
    _assert_is_one_trombone(tuned[0].pts, second)
    _assert_is_one_trombone(tuned[1].pts, first)
    assert tuned[1].pts[0] == dp[1].pts[0] and tuned[1].pts[-1] == dp[1].pts[-1]


def test_adjacent_straights_of_one_polyline_are_used_in_turn():
    """One polyline, two straights: each gets its own meander, the corner between
    them is kept, and no corner anywhere on the result is acute."""
    board = _mini_board(("DP", "DN"))
    dp = [TrackSeg("DP", 0, ((10.0, 10.0), (70.0, 10.0), (70.0, 70.0)), 4.0)]   # 60 + 60
    dn = _seg("DN", 0, (10.0, 300.0), (160.0, 300.0))          # 150 mil vs 120: skew 30
    out, rep = _run(board, dp + [dn])
    d = _detail(rep, "D")
    assert d["status"] == "tuned" and d["skew_after"] <= d["tol_mil"]
    assert d["meander_segments"] == 2
    assert sorted(m["straight_mil"] for m in d["meanders"]) == [60.0, 60.0]
    pts = _tracks(out, "DP")[0].pts
    assert pts[0] == (10.0, 10.0) and pts[-1] == (70.0, 70.0) and (70.0, 10.0) in pts
    assert (len(pts) - 1) % 3 == 0 and len(pts) > 4
    assert all(m["acute_corners"] == 0 for m in d["meanders"])
    # no acute corner anywhere on the tuned polyline, the joint included
    assert min(_inside_angle(p, q, r) for p, q, r in zip(pts, pts[1:], pts[2:])) >= 90.0 - 1e-6


def test_long_straight_takes_a_big_skew_in_one_round():
    """A 100 mil skew on a 600 mil straight: one meander, several teeth (v1 needed
    at least three rounds of at most 42.5 mil each, stacked)."""
    board = _mini_board(("DP", "DN"))
    dp = _seg("DP", 0, (10.0, 10.0), (610.0, 10.0))            # 600 mil
    dn = _seg("DN", 0, (10.0, 300.0), (715.0, 300.0))          # 705 mil: skew 105
    out, rep = _run(board, [dp, dn])
    d = _detail(rep, "D")
    assert d["status"] == "tuned" and d["skew_after"] <= d["tol_mil"]
    assert d["meander_segments"] == 1
    m = d["meanders"][0]
    assert m["teeth"] == 3 and m["added_mil"] == pytest.approx(100.0, abs=0.5)
    assert m["added_mil"] > hd.MAX_SWING_MIL                    # more than one v1 round
    assert len(_tracks(out, "DP")[0].pts) == 1 + 3 * 3


def test_window_is_widened_when_the_shapes_fall_short():
    """45 mil are missing.  The largest legal shape up to 45.5 adds 44.87 (v1
    stopped there: 0.13 mil short, the pair stayed above tolerance).  The next
    shape up adds 46.4 and is legal, so the round takes it: still one meander."""
    board = _mini_board(("DP", "DN"))
    dp = _seg("DP", 0, (10.0, 10.0), (310.0, 10.0))            # 300 mil
    dn = _seg("DN", 0, (10.0, 300.0), (360.0, 300.0))          # 350 mil vs 300: skew 50
    shapes = [g for g, _p in hd._shapes(dp.pts[0], dp.pts[1], 45.5, LEFT, 300.0)]
    assert max(shapes) == pytest.approx(44.87, abs=0.02)       # the premise of this test

    out, rep = _run(board, [dp, dn])
    d = _detail(rep, "D")
    assert d["status"] == "tuned" and d["skew_after"] <= d["tol_mil"]
    assert d["meander_segments"] == 1
    assert 45.0 <= d["meanders"][0]["added_mil"] <= 45.0 + 1.0 + hd.CHASE_MAX_MIL


def test_what_is_still_missing_after_one_straight_goes_to_the_next():
    """Both sides of the 300 mil straight are limited to an 11.5 mil swing: the
    best it can do is 74.0 of the 80 mil missing, and no larger shape fits
    either.  The remaining 6 mil come from the second straight."""
    board = _mini_board(("DP", "DN", "OTHER"))
    dp = [_seg("DP", 0, (10.0, 10.0), (310.0, 10.0)),
          _seg("DP", 0, (10.0, 120.0), (100.0, 120.0))]
    dn = _seg("DN", 0, (10.0, 400.0), (485.0, 400.0))          # 475 mil vs 390: skew 85
    lid = _seg("OTHER", 0, (-100.0, 26.5), (420.0, 26.5))      # copper 24.5..28.5
    floor = _seg("OTHER", 0, (-100.0, -6.5), (420.0, -6.5))    # copper -8.5..-4.5

    out, rep = _run(board, dp + [dn, lid, floor])
    d = _detail(rep, "D")
    assert d["status"] == "tuned" and d["skew_after"] <= d["tol_mil"]
    assert d["meander_segments"] == 2
    first, second = d["meanders"]
    assert (first["to"], second["to"]) == ([310.0, 10.0], [100.0, 120.0])
    assert 70.0 < first["added_mil"] < 80.0                    # short of the 80 missing ...
    assert first["added_mil"] + second["added_mil"] >= 80.0    # ... made up on the next straight
    for m in d["meanders"]:
        assert m["swing_mil"] <= 11.5 + 0.01


def test_stops_at_max_total_add():
    """A 400 mil skew with two 1500 mil straights: geometry is not the limit,
    ``MAX_TOTAL_ADD_MIL`` is."""
    board = _mini_board(("DP", "DN"))
    dp = [_seg("DP", 0, (10.0, 10.0), (1510.0, 10.0)),
          _seg("DP", 0, (10.0, 300.0), (1510.0, 300.0))]
    dn = _seg("DN", 0, (10.0, 600.0), (3410.0, 600.0))         # 3400 mil vs 3000: skew 400
    out, rep = _run(board, dp + [dn])
    d = _detail(rep, "D")
    assert d["status"] == "tuned"
    assert d["skew_after"] > d["tol_mil"]                      # hopeless, and known to be
    total = sum(m["added_mil"] for m in d["meanders"])
    assert hd.MAX_SWING_MIL < total <= hd.MAX_TOTAL_ADD_MIL
    assert d["skew_after"] == pytest.approx(d["skew_before"] - total, abs=0.02)
    # the second straight had room for the other ~280 mil and got only what the cap left
    assert d["meander_segments"] == 2
    assert d["meanders"][1]["straight_mil"] == 1500.0
    assert d["meanders"][1]["added_mil"] <= hd.MAX_TOTAL_ADD_MIL - d["meanders"][0]["added_mil"] + 1e-9
    far = hd._trombone(dp[1].pts[0], dp[1].pts[1], hd.MAX_SWING_MIL, 278.0)
    assert far is not None and _length(far) - 1500.0 > 250.0


def test_result_is_deterministic():
    board, dp, dn = _three_straights()
    out1, rep1 = _run(board, dp + [dn])
    out2, rep2 = _run(board, dp + [dn])
    assert [s.pts for s in out1.tracks] == [s.pts for s in out2.tracks]
    assert rep1["pair_details"] == rep2["pair_details"]


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
MEANDER_KEYS = {"layer", "layer_name", "straight_mil", "side", "added_mil",
                "teeth", "swing_mil", "acute_corners", "from", "to"}


def test_pair_details_list_each_meander():
    board = _mini_board(("DP", "DN", "OK_P", "OK_N", "Z_P", "Z_N"))
    dp = [_seg("DP", 0, (10.0, 10.0), (50.0, 10.0)),
          _seg("DP", 1, (10.0, 120.0), (70.0, 120.0))]
    dn = _seg("DN", 0, (10.0, 300.0), (140.0, 300.0))
    ok = [_seg("OK_P", 1, (10.0, 500.0), (110.0, 500.0)),
          _seg("OK_N", 1, (10.0, 560.0), (110.0, 560.0))]
    out, rep = _run(board, dp + [dn] + ok + [_seg("Z_P", 0, (10.0, 700.0), (110.0, 700.0))])
    d = _detail(rep, "D")
    assert d["meander_segments"] == 2 == len(d["meanders"])
    for m in d["meanders"]:
        assert set(m) == MEANDER_KEYS
        assert m["added_mil"] >= hd.MIN_ADD_MIL and m["teeth"] >= 1 and m["swing_mil"] > 0
        assert m["side"] in ("left", "right") and isinstance(m["acute_corners"], int)
        assert m["from"] != m["to"]
    by_end = {tuple(m["to"]): m for m in d["meanders"]}
    assert by_end[(70.0, 120.0)]["layer"] == 1
    assert by_end[(70.0, 120.0)]["layer_name"] == "BottomLayer"
    assert by_end[(50.0, 10.0)]["layer"] == 0 and by_end[(50.0, 10.0)]["straight_mil"] == 40.0
    added = sum(m["added_mil"] for m in d["meanders"])
    assert added == pytest.approx(d["skew_before"] - d["skew_after"], abs=0.02)
    # the list is in the order the meanders were added: most first
    assert d["meanders"][0]["added_mil"] >= d["meanders"][1]["added_mil"]
    # every other status: nothing
    assert _detail(rep, "OK_")["meanders"] == [] and _detail(rep, "OK_")["meander_segments"] == 0
    assert _detail(rep, "Z_")["meanders"] == [] and _detail(rep, "Z_")["meander_segments"] == 0
    # the four summary fields mean what they meant
    assert (rep["pairs_within_tol_before"], rep["pairs_within_tol_after"], rep["pairs_no_space"]) == (1, 2, 0)
    decoded = json.loads(json.dumps(rep))
    assert decoded["pair_details"] == rep["pair_details"]


def test_whole_board_rollback_lists_no_meander(monkeypatch):
    """Rollback: nothing of the edits is in the returned tracks, so nothing is listed."""
    board, dp, dn = _three_straights()
    real_judge = hd.judge_board
    calls = []

    def regress_once(b, r):
        counts = real_judge(b, r)
        calls.append(counts)
        return dict(counts, clearance=counts.get("clearance", 0) + 1) if len(calls) == 2 else counts

    monkeypatch.setattr(hd, "judge_board", regress_once)
    try:
        out, rep = _run(board, dp + [dn])
    finally:
        monkeypatch.setattr(hd, "judge_board", real_judge)
    assert rep["reverted"] is True and rep["pairs_tuned"] == 1
    d = _detail(rep, "D")
    assert d["status"] == "no_space" and d["meanders"] == [] and d["meander_segments"] == 0
    assert [s.pts for s in out.tracks] == [s.pts for s in dp + [dn]]


# ---------------------------------------------------------------------------
# what must not have changed
# ---------------------------------------------------------------------------
def test_disabled_and_nothing_to_do_leave_the_result_alone():
    board = _mini_board(("DP", "DN"))
    dp = _seg("DP", 0, (10.0, 100.0), (210.0, 100.0))
    dn = _seg("DN", 0, (10.0, 400.0), (220.5, 400.0))
    result = RouteResult(board_name="mini", tracks=[dp, dn], vias=[])
    out, rep = hd.apply_human_diff(board, result, enabled=False)
    assert out is result                                       # the very same object
    assert rep["enabled"] is False and rep["reason"] == "disabled"
    assert rep["pair_details"] == []

    matched = RouteResult(board_name="mini", tracks=[
        _seg("DP", 0, (10.0, 100.0), (210.0, 100.0)),
        _seg("DN", 0, (10.0, 400.0), (210.0, 400.0))], vias=[])
    out, rep = hd.apply_human_diff(board, matched, enabled=True)
    assert out is matched and rep["reason"] == "all-pairs-within-tol"
    assert _detail(rep, "D") == {"pair": "D", "tol_mil": 5.0, "skew_before": 0.0,
                                 "skew_after": 0.0, "status": "within",
                                 "meanders": [], "meander_segments": 0,
                                 # 2026-12-19 skew rule: the same skew once more under its
                                 # own name, the total-length skew, and the two lengths.
                                 "net_skew_before": 0.0, "net_skew_after": 0.0,
                                 "total_length_skew_before": 0.0,
                                 "total_length_skew_after": 0.0,
                                 "net_length_mil": [200.0, 200.0],
                                 "escape_stub_mil": [0.0, 0.0]}


def test_meander_geometry_is_45_degree_and_inside_the_swing_cap():
    board = _mini_board(("DP", "DN"))
    dp = _seg("DP", 0, (10.0, 10.0), (610.0, 10.0))
    dn = _seg("DN", 0, (10.0, 300.0), (715.0, 300.0))
    out, _rep = _run(board, [dp, dn])
    pts = _tracks(out, "DP")[0].pts
    assert max(abs(o) for o in _offsets(pts, dp.pts[0], dp.pts[1])) <= hd.MAX_SWING_MIL + 1e-6
    for p, q in zip(pts, pts[1:]):
        dx, dy = abs(q[0] - p[0]), abs(q[1] - p[1])
        assert min(dx, dy) < 1e-9 or abs(dx - dy) < 1e-9        # flat or exactly 45 degrees
