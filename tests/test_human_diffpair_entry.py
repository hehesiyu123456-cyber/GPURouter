"""Package B · human_diffpair — hook-level helpers (pure CPU, small grids).

Covers what the integration worker relies on: the ``ring_field`` signature and
results agreed with ``human_bundle``, the engine-grid keywords, the task
helpers (copper, length, tolerance, gap, straight runs, swing side), the
one-call ``pair_reserve`` step, the overlay bookkeeping reference and the
switch-checked entry points.
"""
from __future__ import annotations

import importlib.util
import inspect
import math
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_MOD_PATH = _HERE.parents[0] / "gpurouter" / "engine" / "human_diffpair.py"
_BUNDLE_PATH = _HERE.parents[0] / "gpurouter" / "engine" / "human_bundle.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hdp = _load("human_diffpair_under_test", _MOD_PATH)

PITCH = 2.0
ORIGIN = (0.0, 0.0)
BOUNDS = (300, 300)          # nx, ny


# ---- fakes -----------------------------------------------------------------
class Track:
    """Stand-in for TrackSeg: .layer .pts .width and a computed .length_mil."""

    def __init__(self, layer, pts, width=4.0, net=""):
        self.layer, self.pts, self.width, self.net = layer, tuple(pts), width, net

    @property
    def length_mil(self):
        return sum(math.hypot(b[0] - a[0], b[1] - a[1])
                   for a, b in zip(self.pts, self.pts[1:]))


class Task:
    """Stand-in for ConnTask: only .conn_id .net .tracks are read."""

    def __init__(self, conn_id, net, tracks):
        self.conn_id, self.net, self.tracks = conn_id, net, list(tracks)


class NC:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Boom:
    """Any attribute access is a test failure (switch-off proof)."""

    def __getattr__(self, name):
        raise AssertionError("entry point touched %r while the switch is off" % name)


def _centres(ys, xs):
    return ORIGIN[0] + np.asarray(xs) * PITCH, ORIGIN[1] + np.asarray(ys) * PITCH


def _mask(ys, xs, shape=(BOUNDS[1], BOUNDS[0])):
    m = np.zeros(shape, dtype=bool)
    m[ys, xs] = True
    return m


# ===========================================================================
# ring_field vs. the common convention / human_bundle
# ===========================================================================
@pytest.fixture(scope="module")
def bundle():
    if not _BUNDLE_PATH.exists():
        pytest.skip("human_bundle.py not present")
    return _load("human_bundle_reference", _BUNDLE_PATH)


def test_ring_field_signature_matches_human_bundle(bundle):
    a = inspect.signature(hdp.ring_field).parameters
    b = inspect.signature(bundle.ring_field).parameters
    assert list(a) == list(b)
    for name in a:
        assert a[name].kind is b[name].kind, name
        assert a[name].default == b[name].default, name
    assert list(a) == ["segments", "ring_dist", "ring_halfwidth", "mult_ring",
                       "mult_other", "pitch", "origin", "bounds"]


def test_ring_field_agrees_with_human_bundle(bundle):
    segs = [(0, 100.0, 100.0, 300.0, 100.0),
            (1, 100.0, 100.0, 260.0, 260.0),
            (0, 50.5, 37.25, 90.0, 141.3)]
    for origin, bounds in (((3.0, 5.0), (200, 150)), ((0.0, 0.0), None)):
        mine = hdp.ring_field(segs, 10.0, 2.0, 0.6, 1.3, 2.0, origin, bounds)
        theirs = bundle.ring_field(segs, 10.0, 2.0, 0.6, 1.3, 2.0, origin, bounds)
        assert mine["mult_ring"] == theirs["mult_ring"] == 0.6
        assert mine["mult_other"] == theirs["mult_other"] == 1.3
        assert sorted(mine["ring"]) == sorted(theirs["ring"]) == [0, 1]
        for layer in (0, 1):
            for i in (0, 1):
                assert np.array_equal(mine["ring"][layer][i], theirs["ring"][layer][i])
    # one deliberate difference on degenerate input: a zero-length tuple is a
    # point ring for human_bundle and nothing here (a real track never has one)
    degenerate = [(0, 240.0, 160.0, 240.0, 160.0)]
    assert hdp.ring_field(degenerate, 10.0, 2.0, 0.6, 1.3, 2.0)["ring"] == {}
    assert bundle.ring_field(degenerate, 10.0, 2.0, 0.6, 1.3, 2.0)["ring"][0][0].size > 0


def test_bounds_is_nx_ny_and_clips():
    f = hdp.ring_field([(0, 0.0, 28.0, 300.0, 28.0)], 10.0, 2.0, 0.6, 1.3, PITCH,
                       origin=(0.0, 0.0), bounds=(60, 30))
    ys, xs = f["ring"][0]
    assert xs.max() == 59                       # nx = 60 clips x
    assert ys.max() == 20                       # rows 8..10 and 18..20, well inside ny = 30
    assert ys.min() == 8


def test_geometry_below_origin_needs_bounds_or_lower_origin():
    seg = [(0, -50.0, 0.0, -10.0, 0.0)]
    with pytest.raises(ValueError):
        hdp.ring_field(seg, 10.0, 2.0, 0.6, 1.3, PITCH)
    low = hdp.ring_field(seg, 10.0, 2.0, 0.6, 1.3, PITCH, (-100.0, -100.0))
    assert low["ring"][0][0].size > 0
    assert low["ring"][0][0].min() >= 0 and low["ring"][0][1].min() >= 0
    clipped = hdp.ring_field(seg, 10.0, 2.0, 0.6, 1.3, PITCH, (0.0, 0.0), (200, 100))
    assert clipped["ring"][0][0].size > 0      # the end cap at x = -10 reaches x >= 0
    assert clipped["ring"][0][1].min() >= 0


def _reference_ring(segs, r_in, r_out, pitch, ox, oy, nx, ny):
    gy, gx = np.mgrid[0:ny, 0:nx]
    px, py = ox + gx * pitch, oy + gy * pitch
    out = {}
    for li, x0, y0, x1, y1 in segs:
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        t = np.clip(((px - x0) * dx + (py - y0) * dy) / l2, 0.0, 1.0)
        d = np.hypot(px - (x0 + t * dx), py - (y0 + t * dy))
        m = (d >= r_in - 1e-9) & (d <= r_out + 1e-9)
        out[li] = out.get(li, np.zeros_like(m)) | m
    return out


def test_row_blocking_does_not_change_the_cells(monkeypatch):
    segs = [(0, 20.0, 20.0, 220.0, 220.0),        # long 45-degree run
            (1, 30.0, 200.0, 260.0, 200.0),
            (0, 100.0, 100.0, 100.0, 180.0)]
    nx, ny = BOUNDS
    ref = _reference_ring(segs, 8.0, 12.0, PITCH, 0.0, 0.0, nx, ny)
    for rows in (1, 3, 7, 64, 128, 10_000):
        monkeypatch.setattr(hdp, "_CHUNK_ROWS", rows)
        f = hdp.ring_field(segs, 10.0, 2.0, 0.6, 1.3, PITCH, (0.0, 0.0), BOUNDS)
        assert sorted(f["ring"]) == [0, 1]
        for layer in (0, 1):
            assert np.array_equal(_mask(*f["ring"][layer]), ref[layer]), rows


def test_default_halfwidth_leaves_a_legal_row_on_both_sides():
    """Ring centre = the tightest legal N centreline.  P sits 0.4 mil off the
    grid rows, so the nearest rows are 7.6 / 9.6 / 11.6 mil out (above) and
    8.4 / 10.4 / 12.4 (below); rows closer than 10 mil are inside P's
    clearance.  A one-pitch half-width still discounts a legal row on each
    side of P; the half pitch human_bundle uses leaves one side without any
    (below P only)."""
    seg = [(0, 20.0, 100.4, 80.0, 100.4, 4.0)]      # r = 2 + 6 + 2 = 10

    def legal_rows(halfwidth):
        f = hdp.shadow_field(seg, 6.0, PITCH, n_width_mil=4.0,
                             ring_halfwidth=halfwidth, bounds=BOUNDS)
        px, py = _centres(*f["ring"][0])
        mid = (px > 30.0) & (px < 70.0)
        d = np.abs(py[mid] - 100.4)
        return sorted({round(float(v), 3) for v in py[mid][d >= 10.0 - 1e-6]})

    thick = legal_rows(None)                       # default: one pitch
    thin = legal_rows(0.5 * PITCH)
    assert 112.0 in thick and 90.0 in thick        # legal row above AND below P
    assert thin == [90.0]                          # half pitch: below P only


# ===========================================================================
# task helpers
# ===========================================================================
def test_copper_segments_keep_direction_and_accept_tasks():
    t = Task(7, "A_P", [Track(0, [(100.0, 200.0), (300.0, 200.0), (300.0, 260.0)]),
                        Track(1, [(300.0, 260.0), (420.0, 260.0)], 6.0)])
    assert hdp.copper_segments(t) == [
        (0, 100.0, 200.0, 300.0, 200.0, 4.0),
        (0, 300.0, 200.0, 300.0, 260.0, 4.0),
        (1, 300.0, 260.0, 420.0, 260.0, 6.0)]
    assert hdp.copper_segments(t, layer=1) == [(1, 300.0, 260.0, 420.0, 260.0, 6.0)]
    # direction is the stored one, duplicates are dropped, never re-ordered
    back = Task(8, "A_N", [Track(0, [(300.0, 200.0), (300.0, 200.0), (100.0, 200.0)])])
    assert hdp.copper_segments(back) == [(0, 300.0, 200.0, 100.0, 200.0, 4.0)]
    assert hdp.copper_segments([(0, 30.0, 10.0, 10.0, 10.0), (0, 10.0, 10.0, 30.0, 10.0)]) \
        == [(0, 30.0, 10.0, 10.0, 10.0, 0.0), (0, 10.0, 10.0, 30.0, 10.0, 0.0)]
    assert hdp.copper_segments([(0, 30.0, 10.0, 10.0, 10.0)], default_width=5.0)[0][5] == 5.0
    assert hdp.copper_segments(None) == [] and hdp.copper_segments(Task(9, "x", [])) == []
    with pytest.raises(ValueError):
        hdp.copper_segments([(0, 1.0, 2.0, 3.0)])


def test_straight_spans_merge_collinear_vertices():
    line = [(10.0 * i, 0.0) for i in range(21)]            # 21 vertices, one run
    with pytest.raises(ValueError):
        hdp.straight_spans([(0, line)])                   # not a (layer, x0, y0, x1, y1)
    assert hdp.straight_spans(Track(0, line, 4.0)) == [(0, 0.0, 0.0, 200.0, 0.0, 4.0, 200.0)]
    assert hdp.straight_spans([(0, 0.0, 0.0, 200.0, 0.0)])[0][5:] == (0.0, 200.0)
    # stored direction is kept
    rev = Track(0, [(200.0 - 10.0 * i, 0.0) for i in range(21)], 4.0)
    assert hdp.straight_spans(rev)[0][1:5] == (200.0, 0.0, 0.0, 0.0)
    # a 90-degree turn gives two runs, longest first, whatever the input order
    corner = Track(0, [(0.0, 0.0), (100.0, 0.0), (100.0, 50.0)], 4.0)
    assert [(r[1:7]) for r in hdp.straight_spans(corner)] == [
        (0.0, 0.0, 100.0, 0.0, 4.0, 100.0), (100.0, 0.0, 100.0, 50.0, 4.0, 50.0)]
    # going back along the same line is a new run
    back = Track(0, [(0.0, 0.0), (100.0, 0.0), (40.0, 0.0)], 4.0)
    assert [(r[1:5] + (r[6],)) for r in hdp.straight_spans(back)] == [
        (0.0, 0.0, 100.0, 0.0, 100.0), (100.0, 0.0, 40.0, 0.0, 60.0)]
    # collinearity tolerance
    flat = Track(0, [(0.0, 0.0), (100.0, 0.0), (200.0, 0.0005)], 4.0)
    bent = Track(0, [(0.0, 0.0), (100.0, 0.0), (200.0, 0.02)], 4.0)
    assert len(hdp.straight_spans(flat)) == 1 and len(hdp.straight_spans(bent)) == 2
    # short runs are dropped (human_diff._trombone: L < MIN_STRAIGHT -> None)
    stub = Track(0, [(0.0, 0.0), (5.0, 0.0), (5.0, 100.0)], 4.0)
    assert len(hdp.straight_spans(stub)) == 1
    assert hdp.straight_spans(Track(0, [(0.0, 0.0), (8.0, 0.0)], 4.0)) != []
    # equal lengths: layer, then geometry decide — not input order
    a, b = (0, 100.0, 50.0, 200.0, 50.0, 4.0), (1, 100.0, 60.0, 200.0, 60.0, 4.0)
    assert [r[0] for r in hdp.straight_spans([b, a])] == [0, 1]
    assert hdp.longest_straight(corner) == 100.0
    assert hdp.longest_straight(stub) == 100.0
    assert hdp.longest_straight(Task(1, "x", [])) == 0.0
    assert hdp.longest_straight(Track(0, [(0.0, 0.0), (5.0, 0.0)], 4.0)) == 0.0


def test_branch_length_follows_human_diff():
    class Stored:                                   # length_mil is a plain field here
        def __init__(self, v):
            self.length_mil = v

    assert hdp.branch_length(Task(1, "P", [Stored(12.5), Stored(7.0)])) == 19.5
    # fallback: polyline length; every layer counts
    t = Task(1, "P", [Track(0, [(0.0, 0.0), (30.0, 40.0)]), Track(1, [(0.0, 0.0), (100.0, 0.0)])])
    assert hdp.branch_length(t) == pytest.approx(150.0)
    assert hdp.branch_length([(0, 0.0, 0.0, 30.0, 40.0, 4.0)]) == pytest.approx(50.0)
    assert hdp.branch_length(None) == 0.0 and hdp.branch_length([]) == 0.0


def test_pair_tolerance_and_pair_gap_mirror_human_diff():
    per_net = {"A_P": NC(max_skew_mil=3.0, diff_gap_mil=8.0), "A_N": NC(max_skew_mil=9.0),
               "B_P": None, "B_N": NC(max_skew_mil=0.0, diff_gap_mil=0.0),
               "C_P": NC(max_skew_mil=0.4)}
    assert hdp.pair_tolerance(per_net, "A_P", "A_N") == 3.0     # P's entry wins
    assert hdp.pair_tolerance({"A_P": None, "A_N": NC(max_skew_mil=9.0)}, "A_P", "A_N") == 9.0
    assert hdp.pair_tolerance(per_net, "B_P", "B_N") == 5.0     # zero -> default
    assert hdp.pair_tolerance(per_net, "C_P", "C_N") == 1.0     # floor
    assert hdp.pair_tolerance(None, "A_P", "A_N") == 5.0
    assert hdp.pair_tolerance(per_net, "ZZ_P", "ZZ_N") == 5.0
    assert hdp.pair_gap(per_net, "A_P", "A_N", 6.05) == 8.0
    assert hdp.pair_gap(per_net, "B_P", "B_N", 6.05) == 6.05    # no rule -> clearance
    assert hdp.pair_gap(None, "X_P", "X_N", 6.05) == 6.05
    # shadow_field consumes it: 0.5 * wP + gap + 0.5 * wN
    assert hdp.shadow_ring_dist(4.0, hdp.pair_gap(per_net, "A_P", "A_N", 6.05), 4.0) == 12.0


# ===========================================================================
# which side human_diff can swing to
# ===========================================================================
def _run(x0, y, x1, layer=0, width=4.0):
    return Track(layer, [(float(x0), float(y)), (float(x1), float(y))], width)


# ===========================================================================
# which side human_diff (v2) tries first, and following it with the band
# ===========================================================================
def test_preferred_side_follows_v2_order():
    st = hdp.branch_straights(_run(100, 200, 500))[0]          # 400 mil towards +x
    on_its_left = _run(100, 210, 500)
    on_its_right = _run(100, 190, 500)
    # both sides free: no acute corner either way, room not known -> left, as before
    r = hdp.preferred_side(st)
    assert (r["side"], r["label"], r["reason"]) == (hdp.SIDE_LEFT, "left", "left-on-a-tie")
    assert r["gain_left"] == r["gain_right"] > 100.0            # no 42 mil ceiling any more
    assert r["acute_left"] == r["acute_right"] == 0
    # the partner one wire pitch away leaves that side no swing at all: the other adds more
    r = hdp.preferred_side(st, [on_its_left], 6.0)
    assert (r["side"], r["reason"]) == (hdp.SIDE_RIGHT, "more-gain")
    assert r["gain_left"] == 0.0 and r["gain_right"] > 100.0
    r = hdp.preferred_side(st, [on_its_right], 6.0)
    assert (r["side"], r["reason"]) == (hdp.SIDE_LEFT, "more-gain")
    # without a clearance the near side can still make small meanders, just fewer mils
    r = hdp.preferred_side(st, [on_its_left])
    assert r["reason"] == "more-gain" and 0.0 < r["gain_left"] < r["gain_right"]
    # the partner on another layer does not count
    assert hdp.preferred_side(st, [Track(1, [(100.0, 210.0), (500.0, 210.0)])], 6.0)["reason"] == "left-on-a-tie"


def test_plan_sides_follow_the_legs_of_earlier_meanders():
    """A corner (60 + 60): the first straight meanders to the right to avoid
    an acute corner with the second; the second is then joined to that
    meander's last leg, which leaves both of its sides open, so left."""
    task = Task(1, "DP", [Track(0, [(10.0, 10.0), (70.0, 10.0), (70.0, 70.0)])])
    plan = hdp.snake_plan(120.0, 150.0, 5.0, hdp.branch_straights(task), branch=task)
    assert plan["straights_used"] == [0, 1]
    assert [r["label"] for r in plan["rounds"]] == ["right", "left"]
    assert [r["side_reason"] for r in plan["rounds"]] == ["fewer-acute-corners", "left-on-a-tie"]
    # without the branch only the stored neighbours are known: the second straight then looks acute on the left
    plan = hdp.snake_plan(120.0, 150.0, 5.0, hdp.branch_straights(task))
    assert [r["label"] for r in plan["rounds"]] == ["right", "right"]
    # with lengths only there is no geometry to decide from
    plan = hdp.snake_plan(120.0, 150.0, 5.0, [60.0, 60.0])
    assert [r["side_reason"] for r in plan["rounds"]] == ["no-geometry", "no-geometry"]


def test_band_follows_a_straights_plan():
    """``straights`` pins down what to cover, in the plan's order, each whole
    and on the side given — whatever their length order."""
    p = Task(1, "A_P", [Track(0, [(100.0, 200.0), (500.0, 200.0)])])
    n = Task(2, "A_N", [Track(0, [(100.0, 210.0), (200.0, 210.0), (200.0, 320.0), (420.0, 320.0)])])
    plan = [(0, 1, hdp.SIDE_RIGHT), (0, 2, hdp.SIDE_LEFT)]
    b = hdp.reserve_band(p, n, 0.0, PITCH, meander_net="N", straights=plan, bounds=BOUNDS)
    assert b["picked"] == [("N", 0, 1, -1), ("N", 0, 2, 1)]
    assert b["along_mil"] == pytest.approx(330.0)                 # 110 + 220, the budget is not a limit here
    assert [sp[5] for sp in b["spans"]] == [110.0, 220.0]
    assert [sp[9] for sp in b["spans"]] == ["right", "left"]
    straights = hdp.branch_straights(n)
    ys, xs = b["band"][0]
    px, py = _centres(ys, xs)
    # straight (0, 1) runs +y: its right is +x -> x in [202, 286], y in [210, 320]
    first = (py <= 320.0 + 1e-6)
    assert first.any() and (~first).any()
    assert px[first].min() >= 202.0 - 1e-6 and px[first].max() <= 286.0 + 1e-6
    assert py[first].min() >= 210.0 - 1e-6
    # straight (0, 2) runs +x: its left is +y -> y in [322, 406], x in [200, 420]
    assert py[~first].min() >= 322.0 - 1e-6 and py[~first].max() <= 406.0 + 1e-6
    assert px[~first].min() >= 200.0 - 1e-6 and px[~first].max() <= 420.0 + 1e-6
    # the first straight (100 mil) got nothing
    assert not ((px < 200.0 - 1e-6) & (py > 212.0)).any()
    with pytest.raises(ValueError):
        hdp.reserve_band(p, n, 0.0, PITCH, straights=plan, bounds=BOUNDS)       # which branch?
    # unknown (track, sub) pairs are simply not there to cover
    none = hdp.reserve_band(p, n, 0.0, PITCH, meander_net="N", straights=[(3, 0, 1)], bounds=BOUNDS)
    assert none["band"] == {} and none["picked"] == []


# ===========================================================================
# one call: skew -> plan -> band
# ===========================================================================
def _pair(p_y=200.0, n_end=380.0, n_y=210.0):
    p = Task(1, "A_P", [Track(0, [(100.0, p_y), (500.0, p_y)])])
    n = Task(2, "A_N", [Track(0, [(100.0, n_y), (float(n_end), n_y)])])
    return p, n


def test_pair_reserve_end_to_end():
    p, n = _pair()                                  # P 400 mil, N 280 mil
    r = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS)
    assert set(r) == {"skew", "plan", "meander", "band", "reason"}
    assert r["reason"] == "ok"
    assert r["skew"]["skew_mil"] == pytest.approx(120.0) and r["skew"]["short"] == "N"
    assert r["skew"]["tolerance_mil"] == 5.0 and r["skew"]["needs_tuning"] is True
    plan = r["plan"]
    assert plan["required_add_mil"] == pytest.approx(115.0) and plan["short"] == "N"
    # one straight: the biggest meander it takes (3 teeth at the full swing) leaves 10.6 mil
    assert plan["straights_used"] == [0] and plan["segments"] == 1
    rd = plan["rounds"][0]
    assert rd["span_mil"] == pytest.approx(280.0) and rd["teeth"] == 3
    assert rd["swing_mil"] == pytest.approx(42.0) and rd["extra_mil"] == 2.0
    assert rd["add_mil"] == pytest.approx(3.0 * 2.0 * 42.0 * (math.sqrt(2.0) - 1.0), abs=1e-9)
    assert plan["done"] is False and plan["remaining_mil"] == pytest.approx(115.0 - rd["add_mil"])
    assert plan["cap_hit"] is False
    # a straight that tops 115 mil up in one meander has to be 309.6 mil long: this one is 280
    assert plan["min_span_mil"] == pytest.approx(309.63, abs=0.05)
    assert plan["min_span_mil"] > plan["along_total_mil"] == 280.0
    # P runs one wire pitch to the right of N's direction: that side has no swing, so left
    assert (rd["side"], rd["label"], rd["side_reason"]) == (hdp.SIDE_LEFT, "left", "more-gain")
    m = r["meander"]
    assert m["segments"] == 1 and m["more_segments"] == 0
    assert m["straights"] == [{"straight": 0, "track": 0, "index": 0, "span_mil": 280.0, "layer": 0,
                               "side": hdp.SIDE_LEFT, "label": "left", "reason": "more-gain"}]
    b = r["band"]
    assert b["mult"] == 3.0 and b["mult_ring"] == 3.0 and b["mult_other"] == 1.0
    assert b["ring"] is b["band"]
    assert b["owner_nets"] == ("A_P", "A_N") and b["meander_net"] == "N"
    assert b["band_width_mil"] == pytest.approx(84.0) and b["along_mil"] == pytest.approx(280.0)
    assert b["picked"] == [("N", 0, 0, 1)]
    assert len(b["spans"]) == 1 and b["spans"][0][8:] == ("N", "left")
    px, py = _centres(*b["band"][0])
    assert px.min() >= 100.0 and px.max() <= 380.0                 # the whole straight
    assert py.min() >= 212.0 - 1e-6 and py.max() <= 296.0 + 1e-6   # its left side, 84 wide
    assert hdp.band_applies(b, "A_P") is False
    assert hdp.band_applies(b, "A_N") is False
    assert hdp.band_applies(b, "CLK0") is True


def test_pair_reserve_covers_two_straights_when_one_is_not_enough():
    p = Task(1, "A_P", [Track(0, [(100.0, 200.0), (500.0, 200.0)])])          # 400 mil
    n = Task(2, "A_N", [Track(0, [(100.0, 210.0), (300.0, 210.0), (300.0, 260.0)])])   # 200 + 50
    r = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS)
    assert r["reason"] == "ok"
    plan = r["plan"]
    assert plan["straights_used"] == [0, 1] and plan["segments"] == 2
    assert plan["rounds"][0]["add_mil"] > hdp.MAX_SWING_MIL          # no 42.5 mil ceiling a round
    assert plan["cap_hit"] is True and plan["done"] is False          # the pair cap, not the straights, limits it
    assert plan["added_mil"] <= hdp.MAX_TOTAL_ADD_MIL
    assert r["meander"]["segments"] == 2 and r["meander"]["more_segments"] == 0
    b = r["band"]
    assert b["along_mil"] == pytest.approx(250.0)                     # both straights, whole
    assert [(t, i) for _tag, t, i, _s in b["picked"]] == [(0, 0), (0, 1)]
    straights = hdp.branch_straights(n)
    # every band cell lies in one straight's along range, on that straight's chosen side
    for k, ((_tag, _t, _i, s), choice) in enumerate(zip(b["picked"], r["meander"]["straights"])):
        assert choice["side"] == s == plan["rounds"][k]["side"]
    ys, xs = b["band"][0]
    for px, py in zip(*_centres(ys, xs)):
        hit = False
        for (_tag, _t, i, s) in b["picked"]:
            st = straights[i]
            rx, ry = px - st["a"][0], py - st["a"][1]
            t = rx * st["ux"] + ry * st["uy"]
            o = (-rx * st["uy"] + ry * st["ux"]) * s
            if -1e-6 <= t <= st["span"] + 1e-6 and 2.0 - 1e-6 <= o <= 86.0 + 1e-6:
                hit = True
        assert hit, (px, py)
    assert ys.size > 1000
    # with one segment allowed the band is the first straight only
    one = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS, max_segments=1)
    assert one["meander"]["segments"] == 1 and one["meander"]["more_segments"] == 1
    assert one["band"]["along_mil"] == pytest.approx(200.0)


def test_pair_reserve_counts_what_v2_would_do():
    """Dense collinear vertices: v2 sees no straight 8 mil or longer, so there
    is nothing to meander and nothing to reserve (the merged view would have
    said 280 mil)."""
    p, n = _pair()
    dense = Task(2, "A_N", [Track(0, [(100.0 + 5.0 * i, 210.0) for i in range(57)])])
    assert hdp.longest_straight(dense) == pytest.approx(280.0)
    assert hdp.branch_straights(dense) == []
    r = hdp.pair_reserve(p, dense, PITCH, bounds=BOUNDS)
    assert r["reason"] == "no-straight" and r["band"] is None and r["meander"] is None
    assert r["plan"]["rounds"] == [] and r["plan"]["remaining_mil"] == pytest.approx(115.0)
    assert r["plan"]["min_span_mil"] == pytest.approx(309.63, abs=0.05)   # how long a straight would have to be


def test_pair_reserve_reasons():
    p, n = _pair(n_end=496.0)                       # skew 4 mil: within tolerance
    r = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS)
    assert r["reason"] == "within-tolerance" and r["band"] is None
    r = hdp.pair_reserve(p, _pair()[1], PITCH, tolerance_mil=200.0, bounds=BOUNDS)
    assert r["reason"] == "within-tolerance" and r["skew"]["tolerance_mil"] == 200.0
    r = hdp.pair_reserve(p, Task(2, "A_N", []), PITCH, bounds=BOUNDS)
    assert r["reason"] == "missing-branch"
    # a straight that is long enough to count but takes no tooth
    r = hdp.pair_reserve(p, Task(2, "A_N", [Track(0, [(100.0, 210.0), (109.0, 210.0)])]), PITCH, bounds=BOUNDS)
    assert r["reason"] == "no-feasible-straight" and r["band"] is None
    # tolerance comes from the constraints when it is not given
    per_net = {"A_N": NC(max_skew_mil=0.0), "A_P": NC(max_skew_mil=1000.0)}
    r = hdp.pair_reserve(*_pair(), PITCH, per_net=per_net, bounds=BOUNDS)
    assert r["reason"] == "within-tolerance" and r["skew"]["tolerance_mil"] == 1000.0
    # P short instead of N: the band follows P's straights, on P's side away from N
    q = Task(1, "A_P", [Track(0, [(100.0, 200.0), (380.0, 200.0)])])
    other = Task(2, "A_N", [Track(0, [(100.0, 210.0), (500.0, 210.0)])])
    r = hdp.pair_reserve(q, other, PITCH, bounds=BOUNDS)
    assert r["reason"] == "ok" and r["plan"]["short"] == "P"
    assert r["band"]["meander_net"] == "P" and r["band"]["picked"] == [("P", 0, 0, -1)]
    _px, py = _centres(*r["band"]["band"][0])
    assert py.max() <= 198.0 + 1e-6                                  # below P, away from N


def test_pair_reserve_with_free_map_and_determinism():
    p, n = _pair()
    assert [c["reason"] for c in hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS)["meander"]["straights"]] == ["more-gain"]
    free = np.ones((BOUNDS[1], BOUNDS[0]), dtype=bool)
    free[106:, :] = False                           # y >= 212 blocked: N's left side is full
    r = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS, free=free)
    choice = r["meander"]["straights"][0]
    assert choice["reason"] == "more-free-cells" and choice["label"] == "right"
    assert (choice["free_left"], choice["free_right"]) == (0, r["band"]["band"][0][0].size)
    assert r["band"]["picked"] == [("N", 0, 0, -1)]
    _px, py = _centres(*r["band"]["band"][0])
    assert py.max() <= 198.0 + 1e-6                 # the other side of the pair, beyond P
    # a free map that agrees with v2's own order changes nothing
    same = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS, free=np.ones((BOUNDS[1], BOUNDS[0]), dtype=bool))
    assert same["meander"]["straights"][0]["reason"] == "more-gain"
    # deterministic
    again = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS)
    first = hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS)
    for layer in first["band"]["band"]:
        assert np.array_equal(again["band"]["band"][layer][0], first["band"]["band"][layer][0])
        assert np.array_equal(again["band"]["band"][layer][1], first["band"]["band"][layer][1])
    assert again["plan"] == first["plan"] and again["meander"] == first["meander"]


# ===========================================================================
# overlay bookkeeping reference
# ===========================================================================
NL, NY, NXL = 2, 40, 40


def _grids():
    return (np.ones((NL, NY, NXL), dtype=np.float32), np.zeros((NL, NY, NXL), dtype=np.int16))


def test_overlay_field_is_lifo_and_exact():
    mult, cnt = _grids()
    pristine = mult.copy()
    ov = hdp.TaskMultOverlay(mult, cnt)
    f = hdp.shadow_field([(0, 4.0, 20.0, 76.0, 20.0, 4.0)], 6.0, PITCH, n_width_mil=4.0,
                         bounds=(NXL, NY))
    g = hdp.ring_field([(0, 20.0, 4.0, 20.0, 76.0)], 10.0, 2.0, 0.7, 1.0, PITCH,
                       bounds=(NXL, NY))
    rec_f = ov.push_field(f)
    eff = mult * ov.other
    ys, xs = f["ring"][0]
    assert ov.other == pytest.approx(1.3)
    assert np.allclose(eff[0][ys, xs], 0.6, atol=1e-6)       # ring: 0.6, not 0.6 * 1.3
    assert np.allclose(eff[0][0, 0], 1.3) and np.allclose(eff[1], 1.3)
    snapshot_f = (mult.copy(), ov.other)
    rec_g = ov.push_field(g)
    eff = mult * ov.other
    gy, gx = g["ring"][0]
    both = _mask(ys, xs, (NY, NXL)) & _mask(gy, gx, (NY, NXL))
    only_g = _mask(gy, gx, (NY, NXL)) & ~_mask(ys, xs, (NY, NXL))
    assert both.any() and only_g.any()
    assert np.allclose(eff[0][both], 0.6 * 0.7, atol=1e-6)   # overlap: multiplied
    assert np.allclose(eff[0][only_g], 0.7 * 1.3, atol=1e-6)
    with pytest.raises(ValueError):
        ov.pop_field(rec_f)                                 # out of order
    ov.pop_field(rec_g)
    assert np.array_equal(mult, snapshot_f[0], equal_nan=True) and ov.other == snapshot_f[1]
    ov.pop_field(rec_f)
    assert mult.tobytes() == pristine.tobytes() and ov.other == 1.0 and ov._stack == []


def test_overlay_field_context_manager_pops_on_error():
    mult, cnt = _grids()
    ov = hdp.TaskMultOverlay(mult, cnt)
    f = hdp.ring_field([(1, 4.0, 20.0, 76.0, 20.0)], 10.0, 2.0, 0.6, 1.3, PITCH,
                       bounds=(NXL, NY))
    with pytest.raises(RuntimeError):
        with ov.field(f) as rec:
            assert ov.other == pytest.approx(1.3) and rec["cells"]
            raise RuntimeError("routing failed")
    assert np.all(mult == 1.0) and ov.other == 1.0 and ov._stack == []
    with ov.field(None):                                     # switch off: nothing happens
        assert ov.other == 1.0
    with pytest.raises(ValueError):
        ov.push_field({"ring": {}, "mult_ring": 0.6, "mult_other": 0.0})


def test_overlay_bands_are_counted_and_may_go_in_any_order():
    mult, cnt = _grids()
    ov = hdp.TaskMultOverlay(mult, cnt)
    b1 = {"ring": {0: (np.array([1, 2], np.int32), np.array([1, 2], np.int32))}}
    b2 = {"ring": {0: (np.array([2, 3], np.int32), np.array([2, 3], np.int32)),
                   1: (np.array([5], np.int32), np.array([5], np.int32))}}
    b3 = {"ring": {0: (np.array([1], np.int32), np.array([1], np.int32))}}
    t1, t2, t3 = ov.push_band(b1), ov.push_band(b2), ov.push_band(b3)
    assert (cnt[0, 1, 1], cnt[0, 2, 2], cnt[0, 3, 3], cnt[1, 5, 5]) == (2, 2, 1, 1)
    assert int(cnt.sum()) == 6                               # counted, not stacked
    ov.pop_band(t2)                                          # the middle one first
    assert (cnt[0, 1, 1], cnt[0, 2, 2], cnt[0, 3, 3], cnt[1, 5, 5]) == (2, 1, 0, 0)
    assert np.all(mult == 1.0) and ov.other == 1.0           # bands never touch `mult`
    ov.push_band(b2)
    ov.clear_bands()
    assert not cnt.any()
    ov.pop_band(t1)
    ov.pop_band(t3)
    assert (cnt[0, 1, 1], cnt[0, 2, 2]) == (-2, -1)          # caller bug would show up here
    with pytest.raises(ValueError):
        hdp.TaskMultOverlay(mult).push_band(b1)


def test_overlay_takes_reserve_band_output():
    mult = np.ones((1, BOUNDS[1], BOUNDS[0]), dtype=np.float32)
    cnt = np.zeros((1, BOUNDS[1], BOUNDS[0]), dtype=np.int16)
    ov = hdp.TaskMultOverlay(mult, cnt)
    p, n = _pair()
    b = hdp.reserve_band(p, n, 280.0, PITCH, meander_net="N", bounds=BOUNDS)
    tok = ov.push_band(b)
    ys, xs = b["band"][0]
    assert np.all(cnt[0][ys, xs] == 1) and int(cnt.sum()) == ys.size
    ov.pop_band(tok)
    assert not cnt.any()


# ===========================================================================
# entry points
# ===========================================================================
def test_switch_off_entries_return_none_and_read_nothing(monkeypatch):
    monkeypatch.delenv(hdp.ENV_SWITCH, raising=False)
    boom = _Boom()
    assert hdp.entry_shadow_field(boom, 6.0, PITCH) is None
    assert hdp.entry_reserve_band(boom, boom, 100.0, PITCH) is None
    assert hdp.entry_choose_side(boom, boom, 100.0, PITCH) is None
    assert hdp.entry_pair_reserve(boom, boom, PITCH) is None
    p, n = _pair()
    before = ([list(t.pts) for t in p.tracks], [list(t.pts) for t in n.tracks])
    assert hdp.entry_pair_reserve(p, n, PITCH) is None
    assert ([list(t.pts) for t in p.tracks], [list(t.pts) for t in n.tracks]) == before
    # the pure functions do not look at the switch at all
    assert hdp.pair_reserve(p, n, PITCH, bounds=BOUNDS)["reason"] == "ok"
    assert hdp.shadow_field(p.tracks, 6.0, PITCH, n_width_mil=4.0)["mult_ring"] == 0.6


def test_switch_on_entries_delegate(monkeypatch):
    monkeypatch.setenv(hdp.ENV_SWITCH, "1")
    p, n = _pair()
    f = hdp.entry_shadow_field(p, 6.0, PITCH, n_width_mil=4.0, bounds=BOUNDS)
    assert f["mult_ring"] == 0.6 and f["mult_other"] == 1.3 and list(f["ring"]) == [0]
    b = hdp.entry_reserve_band(p, n, 100.0, PITCH, bounds=BOUNDS)
    assert b["mult"] == 3.0 and b["band"][0][0].size > 0
    c = hdp.entry_choose_side(p, n, 100.0, PITCH, bounds=BOUNDS)
    assert c["side"] == "outer" and c["band"]["mult"] == 3.0
    r = hdp.entry_pair_reserve(p, n, PITCH, bounds=BOUNDS)
    assert r["reason"] == "ok" and r["band"]["mult"] == 3.0


def test_long_diagonal_is_chunked_not_dense(monkeypatch):
    """A 2400 mil 45-degree run at 2 mil pitch: bbox is 1200 x 1200 cells, but
    only 128 rows are evaluated at a time; the cells do not depend on it."""
    seg = [(0, 20.0, 20.0, 2420.0, 2420.0, 4.0)]
    bounds = (1400, 1400)
    big = hdp.shadow_field(seg, 6.0, PITCH, n_width_mil=4.0, bounds=bounds)
    monkeypatch.setattr(hdp, "_CHUNK_ROWS", 37)
    small = hdp.shadow_field(seg, 6.0, PITCH, n_width_mil=4.0, bounds=bounds)
    assert big["ring"][0][0].size > 1000
    assert np.array_equal(big["ring"][0][0], small["ring"][0][0])
    assert np.array_equal(big["ring"][0][1], small["ring"][0][1])
