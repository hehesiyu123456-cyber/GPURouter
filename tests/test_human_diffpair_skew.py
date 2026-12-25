"""Package B · human_diffpair — skew / trombone / plan against human_diff.py (CPU).

``human_diff.py`` changed on 2026-12-19 (v2): the trombone takes a side, every
straight of the short branch competes on both sides, there is one meander per
straight and several straights per pair, the per-round target is no longer
capped at MAX_SWING_MIL, and a pair stops at MAX_TOTAL_ADD_MIL.  These tests
keep the copy in human_diffpair.py in step with it: constants and source
lines, the emitted polyline point by point on both sides, the shape search,
and the whole per-pair replay against ``apply_human_diff`` itself on blank
boards.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import re
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_MOD_PATH = _HERE.parents[0] / "gpurouter" / "engine" / "human_diffpair.py"
_DIFF_PATH = _HERE.parents[0] / "gpurouter" / "engine" / "human_diff.py"


def _load():
    spec = importlib.util.spec_from_file_location("human_diffpair_under_test", _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hdp = _load()
_DIFF_SRC = _DIFF_PATH.read_text(encoding="utf-8")

K = 2.0 * (math.sqrt(2.0) - 1.0)
LEFT, RIGHT = hdp.SIDE_LEFT, hdp.SIDE_RIGHT


# --------------------------------------------------------------------------
def test_constants_still_match_human_diff():
    """Drift guard: our mirrored constants vs. the real file, and the source
    lines the copy relies on (v2)."""
    for name in ("MIN_STRAIGHT_MIL", "MAX_SWING_MIL", "MAX_TOTAL_ADD_MIL",
                 "SEG_MARGIN_MIL", "JOIN_TOL_MIL", "MIN_ADD_MIL", "CHASE_MAX_MIL",
                 "SIDE_TIE_MIL",
                 # the v2 ruler's skew rule (2026-12-19), see tests/test_skew_align_20261219.py
                 "ESCAPE_STUB_MAX_MIL", "PAD_TOUCH_TOL_MIL"):
        m = re.search(rf"^{name} = ([0-9.]+)", _DIFF_SRC, re.M)
        assert m, name
        assert float(m.group(1)) == getattr(hdp, name), name
    assert "SIDE_ROOM_CAP_MIL = 2.0 * MAX_SWING_MIL" in _DIFF_SRC
    assert hdp.SIDE_ROOM_CAP_MIL == 84.0
    assert "SIDE_LEFT = 1" in _DIFF_SRC and hdp.SIDE_LEFT == 1
    assert "SIDE_RIGHT = -1" in _DIFF_SRC and hdp.SIDE_RIGHT == -1
    # --- the shape search (_trombone) ---
    assert "for n in range(1, 9)" in _DIFF_SRC
    assert hdp.MAX_TEETH == 8
    assert "if max_swing <= 0.5" in _DIFF_SRC
    assert hdp.MIN_SWING_MIL == 0.5
    assert "for k in range(1, 25)" in _DIFF_SRC
    assert hdp.SWING_STEPS == 24
    assert "max_swing = min(MAX_SWING_MIL, L / (2.0 * n) - SEG_MARGIN_MIL)" in _DIFF_SRC
    assert "add = n * 2.0 * s * (math.sqrt(2.0) - 1.0)" in _DIFF_SRC
    assert "if add > target_add + 0.5" in _DIFF_SRC
    assert "if add > best_add" in _DIFF_SRC
    assert "nx, ny = -uy * side, ux * side" in _DIFF_SRC
    assert "if L < MIN_STRAIGHT_MIL" in _DIFF_SRC
    assert "if math.hypot(b[0] - pts[-1][0], b[1] - pts[-1][1]) > JOIN_TOL_MIL" in _DIFF_SRC
    # --- one pair's rounds (apply_human_diff, v2) ---
    assert "for _round in range(20)" in _DIFF_SRC
    assert hdp.MAX_ROUNDS == 20
    assert "remaining = abs(length.get(pnet, 0.0) - length.get(nnet, 0.0)) - tol" in _DIFF_SRC
    assert "cap_left = MAX_TOTAL_ADD_MIL - pair_added" in _DIFF_SRC
    assert "if remaining <= 1e-9 or cap_left < MIN_ADD_MIL" in _DIFF_SRC
    assert hdp.ROUND_EPS == 1e-9
    assert "extra_max = max(0.0, min(CHASE_MAX_MIL, tol - 1.0))" in _DIFF_SRC
    assert "target = min(remaining + 0.5 + extra, cap_left - 0.5)" in _DIFF_SRC
    assert "extra = min(extra + 1.0, extra_max)" in _DIFF_SRC
    assert "if added < MIN_ADD_MIL" in _DIFF_SRC
    assert "short = pnet if lp < ln else nnet" in _DIFF_SRC
    # v1's per-round ceiling is gone
    assert "target = min(MAX_SWING_MIL, remaining + 0.5)" not in _DIFF_SRC
    # --- which side first (_preferred) ---
    assert "for side in (SIDE_LEFT, SIDE_RIGHT)" in _DIFF_SRC
    assert 'if left["added"] > right["added"] + 1e-6' in _DIFF_SRC
    assert 'if left["acute"] != right["acute"]' in _DIFF_SRC
    assert 'if right["room"] > left["room"] + SIDE_TIE_MIL' in _DIFF_SRC
    # --- tolerance ---
    assert "tol = 5.0" in _DIFF_SRC
    assert hdp.DEFAULT_TOLERANCE_MIL == 5.0
    assert "return max(1.0, tol)" in _DIFF_SRC


# --------------------------------------------------------------------------
def test_pair_skew_basic():
    r = hdp.pair_skew(1000.0, 1020.0)
    assert r["skew_mil"] == pytest.approx(20.0)
    assert r["short"] == "P"
    assert r["tolerance_mil"] == 5.0
    assert r["needs_tuning"] is True
    assert r["valid"] is True
    r2 = hdp.pair_skew(1020.0, 1000.0)
    assert r2["short"] == "N"
    assert r2["skew_mil"] == r["skew_mil"]


def test_pair_skew_within_tolerance():
    r = hdp.pair_skew(1000.0, 1004.0)
    assert r["skew_mil"] == pytest.approx(4.0)
    assert r["needs_tuning"] is False          # human_diff: `if skew <= tol: continue`
    assert hdp.pair_skew(1000.0, 1005.0)["needs_tuning"] is False   # equal is not tuned
    assert hdp.pair_skew(1000.0, 1005.1)["needs_tuning"] is True


def test_pair_skew_tolerance_floor():
    assert hdp.pair_skew(10.0, 20.0, 0.0)["tolerance_mil"] == 1.0     # max(1.0, tol)
    assert hdp.pair_skew(10.0, 20.0, 3.0)["tolerance_mil"] == 3.0


def test_pair_skew_missing_branch():
    r = hdp.pair_skew(0.0, 100.0)
    assert r["valid"] is False
    assert r["needs_tuning"] is False
    assert r["reason"] == "missing-branch"
    assert r["skew_mil"] == 0.0
    assert hdp.pair_skew(100.0, 0.0)["valid"] is False


def test_pair_skew_equal_lengths():
    r = hdp.pair_skew(500.0, 500.0)
    assert r["skew_mil"] == 0.0 and r["short"] is None


def test_path_length():
    segs = [(0, 0.0, 0.0, 30.0, 40.0, 4.0), (1, 0.0, 0.0, 100.0, 0.0, 4.0)]
    assert hdp.path_length(segs) == pytest.approx(150.0)
    assert hdp.path_length(segs, layer=0) == pytest.approx(50.0)
    assert hdp.path_length(segs, layer=1) == pytest.approx(100.0)
    assert hdp.path_length([]) == 0.0


# --------------------------------------------------------------------------
def _frame(a, b):
    (x0, y0), (x1, y1) = a, b
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    return L, ux, uy


def _along_off(p, a, b):
    """(along, lateral offset) of ``p`` in the straight's frame (left positive)."""
    L, ux, uy = _frame(a, b)
    rx, ry = p[0] - a[0], p[1] - a[1]
    return rx * ux + ry * uy, -rx * uy + ry * ux


def test_trombone_points_geometry():
    """The v2 shape on the left: per tooth rise top (+s), plateau end (+s), foot (0)."""
    a, b = (0.0, 0.0), (300.0, 0.0)
    pts = hdp.trombone_points(a, b, 3, 10.0)
    assert pts[0] == a and pts[-1] == b
    assert len(pts) == 1 + 3 * 3                      # the last foot is b, not repeated
    assert pts[1] == (10.0, 10.0) and pts[2] == (90.0, 10.0)
    assert pts[3] == (100.0, 0.0)
    assert pts[4] == (110.0, 10.0) and pts[5] == (190.0, 10.0)
    assert pts[6] == (200.0, 0.0)
    assert pts[7] == (210.0, 10.0) and pts[8] == (290.0, 10.0)
    assert pts[9] == b
    # every move is 45 degrees or flat, and nothing leaves [0, +s] laterally
    for p, q in zip(pts, pts[1:]):
        dx, dy = abs(q[0] - p[0]), abs(q[1] - p[1])
        assert dy < 1e-9 or abs(dx - dy) < 1e-9
    assert all(-1e-9 <= p[1] <= 10.0 + 1e-9 for p in pts)
    with pytest.raises(ValueError):
        hdp.trombone_points(a, b, 0, 10.0)
    with pytest.raises(ValueError):
        hdp.trombone_points(a, b, 2, 10.0, 0)


def test_trombone_right_is_the_mirror_of_left():
    for a, b in (((0.0, 0.0), (200.0, 0.0)), ((10.0, 20.0), (133.4, 65.6)), ((0.0, 0.0), (0.0, 95.0))):
        for n, s in ((1, 36.75), (4, 16.75), (7, 7.29)):
            left = hdp.trombone_points(a, b, n, s, LEFT)
            right = hdp.trombone_points(a, b, n, s, RIGHT)
            assert len(left) == len(right) == 1 + 3 * n
            for p, q in zip(left, right):
                (tp, op), (tq, oq) = _along_off(p, a, b), _along_off(q, a, b)
                assert tp == pytest.approx(tq, abs=1e-9) and op == pytest.approx(-oq, abs=1e-9)
            assert hdp.trombone_added_length(_frame(a, b)[0], n, s, LEFT) == \
                pytest.approx(hdp.trombone_added_length(_frame(a, b)[0], n, s, RIGHT), abs=1e-9)


def test_trombone_added_length_scales_with_teeth():
    """Each tooth gains 2s(sqrt2-1); n teeth gain n times that, on either side."""
    for side in (LEFT, RIGHT):
        for n in (1, 2, 5, 8):
            add = hdp.trombone_added_length(200.0, n, 10.0, side)
            assert add == pytest.approx(n * K * 10.0, abs=1e-9)


def _human_diff():
    """The real module.  Importing it pulls in gpurouter (and cupy), but nothing
    in that import creates a CUDA context, so the test stays CPU-only."""
    pkg = str(_HERE.parents[0])
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    return importlib.import_module("gpurouter.engine.human_diff")


def _polyline(pts):
    return sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(pts, pts[1:]))


def _shape_of(pts):
    """(teeth, swing, side) of a polyline ``human_diff._trombone`` returned."""
    n = (len(pts) - 1) // 3
    _t, off = _along_off(pts[1], pts[0], pts[-1])
    return n, abs(off), (LEFT if off > 0.0 else RIGHT)


_HD_CASES = [
    ((0.0, 0.0), (200.0, 0.0), 42.0),        # 7 teeth, 22 points
    ((0.0, 0.0), (200.0, 0.0), 6.0),
    ((0.0, 0.0), (600.0, 0.0), 120.0),
    ((0.0, 0.0), (95.0, 0.0), 30.0),         # 1 tooth, swing 36.8
    ((0.0, 0.0), (2000.0, 0.0), 400.0),      # 8 teeth at the 42 mil swing cap
    ((10.0, 20.0), (133.4, 65.6), 17.3),     # arbitrary angle
    ((0.0, 0.0), (0.0, 91.9), 40.0),         # vertical
    ((5.0, -3.0), (-295.0, -3.0), 42.0),     # stored the other way round
    ((0.0, 0.0), (60.0, 0.0), 0.6),          # the smallest target
    ((0.0, 0.0), (91.99, 0.0), 42.0),
    ((0.0, 0.0), (92.0, 0.0), 42.0),
]


def test_trombone_points_match_human_diff_point_by_point():
    """Same (a, b, teeth, swing, side): our copy and human_diff._trombone itself,
    on the left and on the right."""
    hd = _human_diff()
    for side in (LEFT, RIGHT):
        for a, b, target in _HD_CASES:
            pts = hd._trombone(a, b, hd.MAX_SWING_MIL, target, side)
            assert pts is not None, (a, b, target, side)
            n, swing, got_side = _shape_of(pts)
            assert got_side == side, (a, b, target, side)
            assert len(pts) == 1 + 3 * n, (a, b, target, side)
            mine = hdp.trombone_points(a, b, n, swing, side)
            assert len(mine) == len(pts), (a, b, target, side)
            for p, q in zip(mine, pts):
                assert p == pytest.approx(q, abs=1e-9), (a, b, target, side, p, q)
            # and the polyline really gains what n * 2s(sqrt2-1) says
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            assert _polyline(pts) - L == pytest.approx(n * 2.0 * swing * (math.sqrt(2.0) - 1.0),
                                                   abs=1e-9)
            assert hdp.trombone_added_length(L, n, swing, side) == pytest.approx(_polyline(pts) - L, abs=1e-9)


def test_best_trombone_is_the_shape_human_diff_picks():
    """Tooth count, swing and gain of best_trombone vs. the real search, both
    sides, targets past the old 42 mil ceiling included."""
    hd = _human_diff()
    lengths = (7.9, 8.0, 8.99, 9.0, 9.5, 12.0, 20.0, 45.7, 60.0, 91.9, 92.0, 93.3,
               120.0, 184.1, 200.0, 300.0, 600.0, 735.9, 736.2, 2000.0)
    targets = (0.6, 0.9, 3.0, 6.0, 10.3, 15.5, 20.0, 34.79, 35.0, 41.9, 42.0,
               60.0, 100.0, 119.5, 200.0, 278.0)
    compared = same_shape = 0
    for L in lengths:
        for target in targets:
            mine = hdp.best_trombone(L, target)
            for side in (LEFT, RIGHT):
                pts = hd._trombone((0.0, 0.0), (L, 0.0), hd.MAX_SWING_MIL, target, side)
                if pts is None:
                    assert mine is None, (L, target)
                    continue
                assert mine is not None, (L, target)
                n, swing, _sgn = _shape_of(pts)
                gain = _polyline(pts) - L
                assert mine["add_mil"] == pytest.approx(gain, abs=1e-9), (L, target)
                if side is LEFT:
                    compared += 1
                    if mine["teeth"] == n and abs(mine["swing_mil"] - swing) <= 1e-9:
                        same_shape += 1
                    else:       # only a rounding tie may pick a shape of equal gain
                        assert mine["add_mil"] == pytest.approx(
                            n * 2.0 * swing * (math.sqrt(2.0) - 1.0), abs=1e-9), (L, target)
    assert compared > 200
    assert same_shape == compared            # today: literally the same shape every time
    # a narrower swing cap only removes shapes that swing too far
    full = hdp.best_trombone(600.0, 119.5)
    capped = hdp.best_trombone(600.0, 119.5, swing_cap_mil=11.5)
    assert full["swing_mil"] <= 42.0 and capped["swing_mil"] <= 11.5 + 1e-9
    assert capped["add_mil"] < full["add_mil"]
    assert hdp._legal_gain(600.0, 119.5, swing_cap_mil=11.5) == pytest.approx(capped["add_mil"])
    assert hdp.best_trombone(600.0, 5.0, swing_cap_mil=0.3) is None      # nothing may swing: no shape


def test_best_trombone_matches_a_literal_reference():
    def ref(L, target_add, max_swing=42.0, seg_margin=4.0):
        best, best_add = None, 0.0
        for n in range(1, 9):
            ms = min(max_swing, L / (2.0 * n) - seg_margin)
            if ms <= 0.5:
                break
            for k in range(1, 25):
                s = ms * k / 24
                add = n * 2.0 * s * (math.sqrt(2.0) - 1.0)
                if add > target_add + 0.5:
                    continue
                if add > best_add:
                    best_add = add
                    best = (n, s, add)
        return best

    for target, L in ((15.5, 200.0), (42.0, 200.0), (55.5, 400.0), (119.5, 120.0),
                      (12.0, 60.0), (45.5, 300.0), (278.0, 736.0)):
        e = hdp.best_trombone(L, target)
        r = ref(L, target)
        assert r is not None
        assert e["teeth"] == r[0] and e["swing_mil"] == pytest.approx(r[1])
        assert e["add_mil"] == pytest.approx(r[2])
        assert hdp.trombone_added_length(L, r[0], r[1]) == pytest.approx(r[2], abs=1e-9)


# --------------------------------------------------------------------------
def test_snake_estimate_within_tolerance():
    e = hdp.snake_estimate(3.0, 5.0, 200.0)
    assert e["required_add_mil"] == 0.0
    assert e["tunable"] is False and e["covers_required"] is False
    assert e["reason"] == "within-tolerance"
    assert e["min_span_mil"] == 0.0


def test_snake_estimate_one_straight_tops_it_up():
    e = hdp.snake_estimate(20.0, 5.0, 200.0)
    assert e["required_add_mil"] == pytest.approx(15.0)
    assert e["teeth"] == 1 and e["swing_mil"] == pytest.approx(42.0 * 11.0 / 24.0, abs=1e-9)
    assert e["add_mil"] == pytest.approx(e["teeth"] * K * e["swing_mil"])
    assert 15.0 <= e["add_mil"] <= 15.0 + 1.0 + 1e-9          # gain + 0.5, plus the 0.5 slack
    assert hdp.trombone_added_length(200.0, e["teeth"], e["swing_mil"]) == pytest.approx(e["add_mil"], abs=1e-9)
    assert e["tunable"] is True and e["covers_required"] is True and e["reason"] == "ok"
    assert e["extra_mil"] == 0.0 and e["target_mil"] == pytest.approx(15.5)
    assert e["along_span_mil"] == pytest.approx(200.0)
    assert e["along_min_mil"] == pytest.approx(2.0 * (e["swing_mil"] + 4.0))
    assert e["along_min_mil"] <= 200.0
    assert e["across_mil"] == pytest.approx(e["swing_mil"])
    assert e["across_worst_mil"] == pytest.approx(42.0)
    assert e["cap_left_mil"] == 120.0 and e["capped_add_mil"] == pytest.approx(15.0)
    assert e["min_span_mil"] == pytest.approx(2.0 * (15.0 / K + 4.0))
    assert e["min_span_mil"] < e["along_span_mil"]


def test_snake_estimate_window_is_chased_when_shapes_fall_short():
    """45 mil are missing on a 300 mil straight: the best shape up to 45.5 adds
    44.87, so the round widens its window by 1 mil and takes the next one."""
    e = hdp.snake_estimate(50.0, 5.0, 300.0)
    assert e["required_add_mil"] == pytest.approx(45.0)
    assert hdp.best_trombone(300.0, 45.5)["add_mil"] == pytest.approx(44.87, abs=0.02)
    assert e["extra_mil"] == 1.0 and e["target_mil"] == pytest.approx(46.5)
    assert e["teeth"] == 2 and e["swing_mil"] == pytest.approx(28.0, abs=1e-9)
    assert e["add_mil"] == pytest.approx(46.39, abs=0.01)
    assert e["covers_required"] is True and e["reason"] == "ok"


def test_snake_estimate_falls_short_on_a_short_straight():
    e = hdp.snake_estimate(20.0, 5.0, 20.0)
    assert e["tunable"] is True and e["covers_required"] is False
    assert e["reason"] == "falls-short"
    assert e["add_mil"] == pytest.approx(K * 6.0, abs=1e-9)        # the straight's full capacity
    assert e["extra_mil"] == 2.0                                    # chased as far as allowed


def test_snake_estimate_is_no_longer_capped_at_42_mil_a_round():
    """v1 aimed at min(42, remaining + 0.5); v2 only has the pair cap."""
    e = hdp.snake_estimate(125.0, 5.0, 600.0)              # 120 missing
    assert e["required_add_mil"] == pytest.approx(120.0)
    assert e["target_mil"] == pytest.approx(119.5)         # min(120.5, cap_left - 0.5)
    assert 100.0 < e["add_mil"] <= 120.0 + 1e-9
    assert e["covers_required"] is False                   # no shape lands in the last 4 mil
    assert e["cap_left_mil"] == 120.0 and e["capped_add_mil"] == 120.0
    big = hdp.snake_estimate(400.0, 5.0, 600.0)
    assert big["add_mil"] > 42.5 and big["min_span_mil"] is None


def test_snake_estimate_pair_cap():
    e = hdp.snake_estimate(400.0, 5.0, 600.0, pair_added_mil=119.5)
    assert e["reason"] == "pair-cap" and e["tunable"] is False
    assert e["cap_left_mil"] == pytest.approx(0.5)
    assert e["min_span_mil"] is None
    e = hdp.snake_estimate(400.0, 5.0, 600.0, pair_added_mil=100.0)
    assert e["cap_left_mil"] == 20.0 and e["add_mil"] <= 20.0 + 1e-9


def test_snake_estimate_span_too_short():
    e = hdp.snake_estimate(20.0, 5.0, 7.9)
    assert e["tunable"] is False
    assert e["reason"] == "span-too-short"
    assert e["along_span_mil"] == pytest.approx(7.9)
    assert e["min_span_mil"] == pytest.approx(2.0 * (15.0 / K + 4.0))     # still says how long a run must be


def test_snake_estimate_no_candidate_span():
    e = hdp.snake_estimate(20.0, 5.0, None)
    assert e["tunable"] is False
    assert e["reason"] == "no-candidate-span"
    assert e["required_add_mil"] == pytest.approx(15.0)


def test_snake_estimate_no_feasible_tooth():
    # L just above MIN_STRAIGHT but below the margin requirement for n = 1
    e = hdp.snake_estimate(20.0, 5.0, 9.0, )
    assert e["tunable"] is False
    assert e["reason"] == "no-feasible-tooth"


def test_snake_estimate_below_the_minimum_add():
    """What is left to add is below MIN_ADD_MIL: the round takes the smallest
    legal shape, which over-adds a little (v2 only stops at `remaining <= 1e-9`)."""
    e = hdp.snake_estimate(1.5, 0.0, 200.0)
    assert e["required_add_mil"] == pytest.approx(0.5)     # tol floored to 1.0
    assert e["tunable"] is True and e["covers_required"] is True
    assert e["add_mil"] == pytest.approx(K * 42.0 / 24.0, abs=1e-9)       # 1.45: k = 1


def test_snake_estimate_deterministic():
    a = hdp.snake_estimate(37.0, 5.0, 233.0)
    b = hdp.snake_estimate(37.0, 5.0, 233.0)
    assert a == b


def test_min_span_for_gain():
    """Shortest straight on which one v2 meander tops the gain up: 2n(s + 4),
    fewest teeth that fit, never more than the pair cap allows."""
    assert hdp.min_span_for_gain(0.0) == 0.0
    assert hdp.min_span_for_gain(-3.0) == 0.0
    assert hdp.min_span_for_gain(15.0) == pytest.approx(2.0 * (15.0 / K + 4.0))
    one_tooth_max = K * 42.0                                  # 34.79 mil
    assert hdp.min_span_for_gain(one_tooth_max) == pytest.approx(92.0, abs=0.05)
    two = one_tooth_max + 1.0
    assert hdp.min_span_for_gain(two) == pytest.approx(2.0 * 2.0 * (two / (2.0 * K) + 4.0))
    assert hdp.min_span_for_gain(115.0) == pytest.approx(2.0 * 4.0 * (115.0 / (4.0 * K) + 4.0))
    # the pair cap is the ceiling now (v1's geometry ceiling of 278 mil is far above it)
    assert hdp.min_span_for_gain(120.0) == pytest.approx(2.0 * 4.0 * (120.0 / (4.0 * K) + 4.0))
    assert hdp.min_span_for_gain(120.01) is None
    assert hdp.min_span_for_gain(91.0, pair_added_mil=28.5) is not None
    assert hdp.min_span_for_gain(91.0, pair_added_mil=29.5) is None
    # below MIN_ADD_MIL the smallest legal shape is what a straight must carry
    assert hdp.min_span_for_gain(0.5) == pytest.approx(2.0 * (1.0 / K + 4.0), abs=1e-3)
    # the number is real: a straight of that length tops it up in one meander
    for need in (0.5, 20.0, 100.0):
        L = hdp.min_span_for_gain(need)
        e = hdp.snake_estimate(need + 1.0, 1.0, L)
        assert e["covers_required"] is True, need
        assert e["add_mil"] >= need - 1e-9, need


# --------------------------------------------------------------------------
def test_branch_straights_follow_stored_vertices():
    """v2's straight = one sub-segment between two stored vertices; collinear
    vertices are not merged; short ones and locked tracks are skipped."""
    class Track:
        def __init__(self, pts, width=4.0, layer=0, locked=False):
            self.pts, self.width, self.layer, self.locked = tuple(pts), width, layer, locked

    task = type("T", (), {"tracks": [
        Track([(0.0, 0.0), (100.0, 0.0), (100.0, 50.0)]),            # 100 + 50
        Track([(0.0, 200.0), (5.0, 200.0), (85.0, 200.0)]),          # 5 (too short) + 80
        Track([(0.0, 300.0), (90.0, 300.0)], locked=True),
        Track(tuple((10.0 * i, 400.0) for i in range(8))),           # seven 10 mil pieces
    ]})()
    st = hdp.branch_straights(task)
    assert [(s["track"], s["index"], round(s["span"], 6)) for s in st] == [
        (0, 0, 100.0), (0, 1, 50.0), (1, 1, 80.0),
        (3, 0, 10.0), (3, 1, 10.0), (3, 2, 10.0), (3, 3, 10.0), (3, 4, 10.0), (3, 5, 10.0), (3, 6, 10.0)]
    s = st[1]                                                     # the vertical leg: joined to the horizontal one
    assert s["a"] == (100.0, 0.0) and s["b"] == (100.0, 50.0)
    assert s["ux"] == pytest.approx(0.0) and s["uy"] == pytest.approx(1.0)
    assert s["d_in"] == pytest.approx((1.0, 0.0)) and s["d_out"] is None
    assert st[0]["d_in"] is None and st[0]["d_out"] == pytest.approx((0.0, 1.0))
    assert st[0]["layer"] == 0 and st[0]["width"] == 4.0
    # plain segments and track objects work too
    assert [round(x["span"], 6) for x in hdp.branch_straights([(0, 0.0, 0.0, 30.0, 40.0, 4.0)])] == [50.0]
    assert hdp.branch_straights([]) == []
    # the geometric view (merged) is still available, on request
    assert hdp.longest_straight(task) == 100.0
    assert hdp.longest_straight(task, merge_collinear=False) == 100.0
    dense = type("T", (), {"tracks": [Track(tuple((10.0 * i, 400.0) for i in range(8)))]})()
    assert hdp.longest_straight(dense) == 70.0                     # merged
    assert hdp.longest_straight(dense, merge_collinear=False) == 10.0


def test_snake_plan_replays_v2_on_plain_lengths():
    # DP = 40 + 90 + 300, 60 mil short: the 300 straight carries it in one meander
    plan = hdp.snake_plan(430.0, 490.0, 5.0, [40.0, 90.0, 300.0])
    assert plan["short"] == "P" and plan["required_add_mil"] == pytest.approx(55.0)
    assert plan["straights_used"] == [2] and plan["segments"] == 1
    r = plan["rounds"][0]
    assert (r["span_mil"], r["teeth"], round(r["add_mil"], 2)) == (300.0, 4, 55.5)
    assert plan["done"] is True and plan["remaining_mil"] == 0.0 and plan["cap_hit"] is False
    assert plan["added_mil"] == pytest.approx(r["add_mil"]) and plan["along_total_mil"] == 300.0
    # DP = 40 + 60, 25 missing after tolerance: the bigger straight first, then the other
    plan = hdp.snake_plan(100.0, 130.0, 5.0, [40.0, 60.0])
    assert plan["straights_used"] == [1, 0] and plan["segments"] == 2
    first, second = plan["rounds"]
    assert first["add_mil"] == pytest.approx(26.0 * K)                 # the 60 straight's full capacity
    assert first["extra_mil"] == 2.0                                    # chased as far as allowed, still short
    assert second["add_mil"] >= hdp.MIN_ADD_MIL and plan["done"] is True
    assert 25.0 <= plan["added_mil"] <= 25.0 + 1.0 + 1e-9       # over-adds at most the 1 mil slack
    # the pair cap: 400 mil short with two 1500 mil straights — geometry is not the limit
    plan = hdp.snake_plan(3000.0, 3400.0, 5.0, [1500.0, 1500.0])
    assert plan["segments"] == 2 and plan["cap_hit"] is True and plan["done"] is False
    assert hdp.MAX_SWING_MIL < plan["added_mil"] <= hdp.MAX_TOTAL_ADD_MIL
    assert plan["rounds"][1]["add_mil"] <= hdp.MAX_TOTAL_ADD_MIL - plan["rounds"][0]["add_mil"] + 1e-9
    assert plan["min_span_mil"] is None
    # nothing to meander, or nothing long enough
    assert hdp.snake_plan(100.0, 130.0, 5.0, [])["rounds"] == []
    assert hdp.snake_plan(100.0, 130.0, 5.0, [5.0, 7.9])["rounds"] == []
    assert hdp.snake_plan(100.0, 130.0, 5.0, [9.0])["rounds"] == []
    # the short branch may be N
    plan = hdp.snake_plan(490.0, 430.0, 5.0, [300.0])
    assert plan["short"] == "N" and plan["segments"] == 1
    # within tolerance
    plan = hdp.snake_plan(100.0, 104.0, 5.0, [300.0])
    assert plan["rounds"] == [] and plan["done"] is True
    # what to reserve: the first two straights the plan meanders
    plan = hdp.snake_plan(430.0, 490.0, 5.0, [40.0, 90.0, 300.0])
    assert hdp.reserve_straights(plan) == [2]
    assert hdp.reserve_straights(hdp.snake_plan(100.0, 130.0, 5.0, [40.0, 60.0])) == [1, 0]
    assert hdp.reserve_straights(hdp.snake_plan(100.0, 130.0, 5.0, [40.0, 60.0]), 1) == [1]


# --------------------------------------------------------------------------
# the whole per-pair replay against apply_human_diff itself (blank mini boards)
# --------------------------------------------------------------------------
class _Task:
    def __init__(self, net, tracks):
        self.net, self.tracks = net, list(tracks)


def _blank_boards():
    """(name, DP tracks, DN track) — the coordinator's meander cases plus the
    partner alongside.  Nothing else on the board, so every meander is legal."""
    from gpurouter.core.ir import TrackSeg

    def seg(a, b):
        return TrackSeg("DP", 0, (a, b), 4.0)

    def dn(a, b):
        return TrackSeg("DN", 0, (a, b), 4.0)

    return [
        ("three straights, skew 60", [seg((10.0, 10.0), (50.0, 10.0)), seg((10.0, 60.0), (100.0, 60.0)),
                                      seg((10.0, 120.0), (310.0, 120.0))], dn((10.0, 300.0), (500.0, 300.0))),
        ("40 + 60, skew 30", [seg((10.0, 10.0), (50.0, 10.0)), seg((10.0, 120.0), (70.0, 120.0))],
         dn((10.0, 300.0), (140.0, 300.0))),
        ("polyline 60 + 60, skew 30", [TrackSeg("DP", 0, ((10.0, 10.0), (70.0, 10.0), (70.0, 70.0)), 4.0)],
         dn((10.0, 300.0), (160.0, 300.0))),
        ("600 straight, skew 105", [seg((10.0, 10.0), (610.0, 10.0))], dn((10.0, 300.0), (715.0, 300.0))),
        ("300 straight, skew 50 (window chased)", [seg((10.0, 10.0), (310.0, 10.0))],
         dn((10.0, 300.0), (360.0, 300.0))),
        ("two 1500, skew 400 (pair cap)", [seg((10.0, 10.0), (1510.0, 10.0)), seg((10.0, 300.0), (1510.0, 300.0))],
         dn((10.0, 600.0), (3410.0, 600.0))),
        ("stored the other way round, skew 20", [TrackSeg("DP", 0, ((400.0, 50.0), (100.0, 50.0)), 4.0)],
         dn((10.0, 300.0), (330.0, 300.0))),
        ("polyline 3 legs, skew 70", [TrackSeg("DP", 0, ((10.0, 10.0), (160.0, 10.0), (160.0, 150.0), (30.0, 150.0)), 4.0)],
         dn((10.0, 400.0), (580.0, 400.0))),
        ("dense collinear vertices (no straight)", [TrackSeg("DP", 0, tuple((10.0 + 5.0 * i, 10.0) for i in range(41)), 4.0)],
         dn((10.0, 300.0), (290.0, 300.0))),
        ("partner alongside, skew 50", [seg((10.0, 10.0), (310.0, 10.0))], dn((10.0, 17.0), (360.0, 17.0))),
        ("partner below, DP stored the other way, skew 50", [TrackSeg("DP", 0, ((310.0, 10.0), (10.0, 10.0)), 4.0)],
         dn((10.0, 3.0), (360.0, 3.0))),
    ]


def test_snake_plan_matches_apply_human_diff_on_blank_boards():
    """What v2 really does to a pair (straights, gains, shapes and sides) is
    what snake_plan says, and pair_reserve puts the band on those straights,
    on those sides."""
    hd = _human_diff()
    from gpurouter.core.ir import BoardIR, GlobalDesignRules, LayerSpec, RouteResult
    for name, dp, d in _blank_boards():
        board = BoardIR(name="mini", nets={"DP": [], "DN": []},
                        layers=[LayerSpec(0, "TopLayer", 1), LayerSpec(1, "BottomLayer", 2)],
                        rules=GlobalDesignRules(clearance_track_track=1.0, clearance_pad_track=1.0,
                                                clearance_copper_edge=1.0))
        _out, rep = hd.apply_human_diff(board, RouteResult(board_name="mini", tracks=dp + [d], vias=[]),
                                        enabled=True)
        detail = rep["pair_details"][0]
        theirs = [(m["straight_mil"], m["added_mil"], m["teeth"], m["swing_mil"]) for m in detail["meanders"]]
        their_sides = [m["side"] for m in detail["meanders"]]
        straights = hdp.branch_straights(dp)
        plan = hdp.snake_plan(sum(t.length_mil for t in dp), d.length_mil, detail["tol_mil"], straights,
                              branch=dp, partner=[d], clearance_mil=1.0)
        assert len(plan["rounds"]) == len(theirs), name
        for r, (span, added, teeth, swing) in zip(plan["rounds"], theirs):    # v2 rounds its records to 0.01
            assert r["span_mil"] == pytest.approx(span, abs=0.01), name
            assert r["add_mil"] == pytest.approx(added, abs=0.011), name
            assert r["teeth"] == teeth and r["swing_mil"] == pytest.approx(swing, abs=0.011), name
        assert [r["label"] for r in plan["rounds"]] == their_sides, name
        assert plan["segments"] == detail["meander_segments"], name

        r = hdp.pair_reserve(_Task("DP", dp), _Task("DN", [d]), 2.0, clearance_mil=1.0, bounds=(3000, 800))
        if not theirs:
            assert r["band"] is None and r["reason"] == "no-straight", name
            continue
        assert r["reason"] == "ok", name
        picked = r["band"]["picked"][:2]                      # (tag, track, sub, side)
        assert [1 if p[3] > 0 else -1 for p in picked] == [1 if s == "left" else -1 for s in their_sides[:2]], name
        assert r["band"]["along_mil"] == pytest.approx(sum(x[0] for x in theirs[:2]), abs=0.02), name
        assert r["meander"]["segments"] == min(2, len(theirs)), name
