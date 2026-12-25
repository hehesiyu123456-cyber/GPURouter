"""Package B · human_diffpair — reserve band + switch tests (pure CPU)."""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_MOD_PATH = _HERE.parents[0] / "gpurouter" / "engine" / "human_diffpair.py"


def _load():
    spec = importlib.util.spec_from_file_location("human_diffpair_under_test", _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hdp = _load()

PITCH = 2.0
ORIGIN = (0.0, 0.0)
SHAPE = (300, 300)
BOUNDS = (SHAPE[1], SHAPE[0])      # nx, ny — same keyword and order as human_bundle.ring_field

# P runs +x at y = 200, N runs +x at y = 210 (left of P's travel direction).
P_SEG = [(0, 100.0, 200.0, 500.0, 200.0, 4.0)]
N_SEG = [(0, 100.0, 210.0, 500.0, 210.0, 4.0)]


def _centres(ys, xs):
    return ORIGIN[0] + np.asarray(xs) * PITCH, ORIGIN[1] + np.asarray(ys) * PITCH


def _band_cells(band):
    ys, xs = band["band"][0]
    return _centres(ys, xs)


# --------------------------------------------------------------------------
def test_band_width_and_position_right_side():
    b = hdp.reserve_band(P_SEG, N_SEG, along_mil=200.0, pitch=PITCH,
                         p_net="A_P", n_net="A_N", origin=ORIGIN, bounds=BOUNDS)
    assert b["side"] == "right"                 # N is on P's left -> outer = right
    assert b["side_reason"] == "opposite-to-N"
    assert b["mult"] == 3.0
    assert b["band_width_mil"] == pytest.approx(84.0)   # 2 x MAX_SWING_MIL
    assert b["along_mil"] == pytest.approx(200.0)
    assert b["owner_nets"] == ("A_P", "A_N")
    px, py = _band_cells(b)
    # P centreline y = 200, right of a +x run is -y: band spans y in [100, 198]
    # inner edge = 0.5 * 4 = 2 mil below the centreline, outer = inner + 84
    assert py.min() >= 200.0 - 2.0 - 84.0 - 1e-6
    assert py.max() <= 200.0 - 2.0 + 1e-6
    assert py.max() - py.min() == pytest.approx(84.0)
    # band never overlaps P or N copper
    assert np.all(np.abs(py - 210.0) > 2.0)
    # along-track extent: the used part is centred on the 400 mil span, so
    # x in [200, 400] for a 200 mil budget
    assert px.min() >= 200.0 - 1e-6 and px.max() <= 400.0 + 1e-6
    assert px.max() - px.min() == pytest.approx(200.0)
    assert b["spans"][0][8] == "P"                 # longest-first, tie -> lower y0


def test_band_explicit_left_side_clears_partner_copper():
    b = hdp.reserve_band(P_SEG, N_SEG, along_mil=200.0, pitch=PITCH, side="left",
                         origin=ORIGIN, bounds=BOUNDS)
    assert b["side"] == "left" and b["side_reason"] == "explicit"
    px, py = _band_cells(b)
    # N copper edge at y = 212; band starts beyond it and is 84 mil wide
    assert py.min() >= 212.0 - 1e-6
    assert py.max() <= 212.0 + 84.0 + 1e-6
    assert py.max() - py.min() == pytest.approx(84.0)


def test_band_is_on_the_outer_side_even_with_reversed_partner():
    """P travels -x, N travels +x: the automatic side is still the outer one."""
    p_rev = [(0, 500.0, 200.0, 100.0, 200.0, 4.0)]
    b = hdp.reserve_band(p_rev, N_SEG, along_mil=200.0, pitch=PITCH,
                         origin=ORIGIN, bounds=BOUNDS)
    assert b["side"] == "left"                 # pair-level label, on P's segments
    px, py = _band_cells(b)
    # the pair occupies y in [198, 212]; the band must sit outside it, on one side
    assert py.max() <= 198.0 + 1e-6 or py.min() >= 212.0 - 1e-6
    assert py.max() - py.min() == pytest.approx(84.0)
    # and the per-span side is recorded
    assert b["spans"][0][-1] in ("left", "right")   # per-span side
    # the stored direction must not change the physical band: the same pair with
    # P stored the other way round (same budget) gives the same cells
    fwd = hdp.reserve_band(P_SEG, N_SEG, along_mil=200.0, pitch=PITCH,
                           origin=ORIGIN, bounds=BOUNDS)
    assert fwd["side"] == "right"              # only the label follows P's direction
    assert np.array_equal(fwd["band"][0][0], b["band"][0][0])
    assert np.array_equal(fwd["band"][0][1], b["band"][0][1])


def test_band_flip_is_the_inner_side():
    b = hdp.reserve_band(P_SEG, N_SEG, along_mil=200.0, pitch=PITCH, side="flip",
                         origin=ORIGIN, bounds=BOUNDS)
    px, py = _band_cells(b)
    # the inner side is where N already is: the band starts beyond N copper
    assert py.min() >= 212.0 - 1e-6
    assert py.max() - py.min() == pytest.approx(84.0)


def test_band_default_side_when_no_partner_evidence():
    b = hdp.reserve_band(P_SEG, [], along_mil=100.0, pitch=PITCH,
                         origin=ORIGIN, bounds=BOUNDS)
    assert b["side"] == "left"
    assert b["side_reason"] == "default-left"


def test_band_45_degree_span():
    p = [(0, 100.0, 100.0, 300.0, 300.0, 4.0)]
    b = hdp.reserve_band(p, [], along_mil=100.0, pitch=PITCH, side="right",
                         origin=ORIGIN, bounds=BOUNDS)
    ys, xs = b["band"][0]
    px, py = _centres(ys, xs)
    # unit direction (0.7071, 0.7071); right normal = (0.7071, -0.7071)
    u = 1.0 / np.sqrt(2.0)
    t = (px - 100.0) * u + (py - 100.0) * u
    o = (px - 100.0) * u - (py - 100.0) * u
    assert o.min() >= 2.0 - 1e-6
    assert o.max() <= 2.0 + 84.0 + 1e-6
    assert t.max() - t.min() <= 100.0 + PITCH + 1e-6


def test_band_along_budget_is_greedy_longest_first():
    segs = [(0, 100.0, 100.0, 160.0, 100.0, 4.0),      # 60 mil
            (0, 100.0, 200.0, 300.0, 200.0, 4.0)]      # 200 mil
    b = hdp.reserve_band(segs, [], along_mil=150.0, pitch=PITCH, side="left",
                         origin=ORIGIN, bounds=BOUNDS)
    assert len(b["spans"]) == 1                        # only the longest is used
    assert b["spans"][0][5] == pytest.approx(150.0)
    assert b["along_mil"] == pytest.approx(150.0)
    # span shorter than the remaining budget is used whole
    b2 = hdp.reserve_band(segs, [], along_mil=230.0, pitch=PITCH, side="left",
                          origin=ORIGIN, bounds=BOUNDS)
    assert len(b2["spans"]) == 2
    assert b2["along_mil"] == pytest.approx(230.0)


def test_band_along_budget_is_per_layer():
    segs = [(0, 100.0, 200.0, 500.0, 200.0, 4.0),
            (1, 100.0, 200.0, 500.0, 200.0, 4.0)]
    b = hdp.reserve_band(segs, [], along_mil=100.0, pitch=PITCH, side="left",
                         origin=ORIGIN, bounds=BOUNDS)
    assert len(b["spans"]) == 2
    assert b["along_mil"] == pytest.approx(200.0)      # 100 mil on each layer


def test_band_skips_short_spans():
    segs = [(0, 100.0, 100.0, 105.0, 100.0, 4.0)]       # 5 mil < MIN_STRAIGHT 8
    b = hdp.reserve_band(segs, [], along_mil=100.0, pitch=PITCH, side="left",
                         origin=ORIGIN, bounds=BOUNDS)
    assert b["band"] == {}
    assert b["along_mil"] == 0.0


def test_band_layers_never_mix():
    p = [(0, 100.0, 200.0, 500.0, 200.0, 4.0), (1, 100.0, 200.0, 500.0, 200.0, 4.0)]
    b = hdp.reserve_band(p, [], along_mil=200.0, pitch=PITCH, side="left",
                         origin=ORIGIN, bounds=BOUNDS)
    assert sorted(b["band"]) == [0, 1]
    for layer in (0, 1):
        ys, xs = b["band"][layer]
        assert ys.size > 0
        assert np.array_equal(ys, b["band"][0][0])       # same geometry, own layer
    # a layer with no copper gets no band
    b2 = hdp.reserve_band(P_SEG, [], along_mil=200.0, pitch=PITCH, side="left",
                          origin=ORIGIN, bounds=BOUNDS)
    assert list(b2["band"]) == [0]


def test_band_zero_budget_is_empty():
    b = hdp.reserve_band(P_SEG, N_SEG, along_mil=0.0, pitch=PITCH,
                         origin=ORIGIN, bounds=BOUNDS)
    assert b["band"] == {}
    assert b["along_mil"] == 0.0


def test_band_cells_unique_sorted():
    segs = [(0, 100.0, 200.0, 500.0, 200.0, 4.0),
            (0, 100.0, 200.0, 500.0, 200.0, 4.0)]
    b = hdp.reserve_band(segs, [], along_mil=200.0, pitch=PITCH, side="left",
                         origin=ORIGIN, bounds=BOUNDS)
    ys, xs = b["band"][0]
    lin = ys.astype(np.int64) * SHAPE[1] + xs
    assert np.all(np.diff(lin) > 0)


def test_band_meander_net_filter():
    b = hdp.reserve_band(P_SEG, N_SEG, along_mil=100.0, pitch=PITCH,
                         meander_net="N", side="left", origin=ORIGIN, bounds=BOUNDS)
    assert b["spans"][0][8] == "N"
    assert b["meander_net"] == "N"
    with pytest.raises(ValueError):
        hdp.reserve_band(P_SEG, N_SEG, 100.0, PITCH, meander_net="X")
    with pytest.raises(ValueError):
        hdp.reserve_band(P_SEG, N_SEG, 100.0, PITCH, side="up")


# --------------------------------------------------------------------------
def test_choose_side_prefers_more_free_cells():
    free = np.ones(SHAPE, dtype=bool)
    # the outer side of this pair is -y (right of P); block it
    free[0:int((200.0 - ORIGIN[1]) / PITCH) + 1, :] = False
    r = hdp.choose_side(P_SEG, N_SEG, along_mil=200.0, pitch=PITCH, free=free,
                        origin=ORIGIN, bounds=BOUNDS)
    assert r["side"] == "inner"                  # the free side wins
    assert r["reason"] == "more-free-cells"
    assert r["free_inner"] > r["free_outer"]
    px, py = _centres(*r["band"]["band"][0])
    assert py.min() >= 212.0 - 1e-6              # inner band sits beyond N


def test_choose_side_tie_falls_back_to_outer_side():
    r = hdp.choose_side(P_SEG, N_SEG, along_mil=200.0, pitch=PITCH,
                        origin=ORIGIN, bounds=BOUNDS)
    assert r["free_outer"] == 0 and r["free_inner"] == 0
    assert r["reason"] == "tie-outer-side"
    assert r["side"] == "outer"
    px, py = _centres(*r["band"]["band"][0])
    assert py.max() <= 198.0 + 1e-6              # outer band is on the -y side


def test_choose_side_per_layer_free():
    free = {0: np.zeros(SHAPE, dtype=bool), 1: np.ones(SHAPE, dtype=bool)}
    p = [(0, 100.0, 200.0, 500.0, 200.0, 4.0), (1, 100.0, 200.0, 500.0, 200.0, 4.0)]
    r = hdp.choose_side(p, [], along_mil=200.0, pitch=PITCH, free=free,
                        origin=ORIGIN, bounds=BOUNDS)
    assert sorted(r["band"]["band"]) == [0, 1]
    # layer 0 is fully blocked, layer 1 free: both candidates see the same map
    assert r["free_outer"] == r["free_inner"]
    assert r["side"] == "outer"


# --------------------------------------------------------------------------
def test_band_applies_exempts_the_pair():
    b = hdp.reserve_band(P_SEG, N_SEG, 200.0, PITCH, p_net="A_P", n_net="A_N",
                         origin=ORIGIN, bounds=BOUNDS)
    assert hdp.band_applies(b, "A_P") is False
    assert hdp.band_applies(b, "A_N") is False
    assert hdp.band_applies(b, "B") is True
    assert hdp.band_applies({}, "B") is False
    assert hdp.band_applies(b, "") is False


def _dist_to_seg(px, py, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return np.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


# --------------------------------------------------------------------------
def test_band_flip_without_partner_evidence_is_still_the_other_side():
    """'flip' is the exact opposite of the automatic choice even when there is
    no partner copper to decide from (automatic default is 'left')."""
    auto = hdp.reserve_band(P_SEG, [], 100.0, PITCH, origin=ORIGIN, bounds=BOUNDS)
    flip = hdp.reserve_band(P_SEG, [], 100.0, PITCH, side="flip",
                            origin=ORIGIN, bounds=BOUNDS)
    assert auto["side"] == "left" and auto["side_reason"] == "default-left"
    assert _band_cells(auto)[1].min() >= 202.0 - 1e-6        # left of +x is +y
    assert _band_cells(flip)[1].max() <= 198.0 + 1e-6
    c = hdp.choose_side(P_SEG, [], 100.0, PITCH, origin=ORIGIN, bounds=BOUNDS)
    assert c["side"] == "outer" and c["free_outer"] == c["free_inner"] == 0
    assert _band_cells(c["band"])[1].min() >= 202.0 - 1e-6


def test_band_clears_partner_whatever_the_stored_direction():
    """Partner at a negative lateral offset with a negative side sign: the band
    must still start beyond the partner's copper (regression)."""
    p_rev = [(0, 500.0, 200.0, 100.0, 200.0, 4.0)]     # P travels -x; N (y = 210) is on its right
    for side in ("right", "flip"):
        b = hdp.reserve_band(p_rev, N_SEG, 200.0, PITCH, side=side,
                             origin=ORIGIN, bounds=BOUNDS)
        px, py = _band_cells(b)
        assert py.min() >= 212.0 - 1e-6
        assert py.max() <= 212.0 + 84.0 + 1e-6
        assert py.max() - py.min() == pytest.approx(84.0)


def test_band_sees_a_short_run_inside_a_long_partner():
    """No endpoint or midpoint of N projects into P's 60 mil run; the exact
    clip still finds N on P's left, so the band goes to the right (outer)."""
    p_short = [(0, 150.0, 200.0, 210.0, 200.0, 4.0)]
    b = hdp.reserve_band(p_short, N_SEG, 60.0, PITCH, meander_net="P",
                         origin=ORIGIN, bounds=BOUNDS)
    assert b["side"] == "right" and b["side_reason"] == "opposite-to-N"
    assert len(b["spans"]) == 1 and b["spans"][0][-1] == "right"
    px, py = _band_cells(b)
    assert py.max() <= 198.0 + 1e-6
    assert px.min() >= 150.0 and px.max() <= 210.0
    # and the band that does look towards N starts beyond N's copper
    inner = hdp.reserve_band(p_short, N_SEG, 60.0, PITCH, meander_net="P", side="left",
                             origin=ORIGIN, bounds=BOUNDS)
    assert _band_cells(inner)[1].min() >= 212.0 - 1e-6


def test_band_never_overlaps_a_parallel_pair():
    """Random angle, widths, gap, clearance, pitch, origin and stored
    directions: on every side choice, no band cell comes closer to P or N
    copper than half its width plus the clearance."""
    rng = np.random.RandomState(20261219)
    checked = 0
    for _ in range(30):
        ang = rng.uniform(0.0, 2.0 * np.pi)
        u = np.array([math.cos(ang), math.sin(ang)])
        nrm = np.array([-u[1], u[0]])
        length = rng.uniform(60.0, 400.0)
        width_p, width_n = rng.uniform(3.0, 8.0, 2)
        gap = rng.uniform(6.0, 30.0)
        clearance = float(rng.uniform(0.0, 6.0))
        pitch = float(rng.uniform(1.5, 5.0))
        origin = (float(rng.uniform(-20.0, 20.0)), float(rng.uniform(-20.0, 20.0)))
        centre = np.array([300.0, 300.0]) + rng.uniform(-50.0, 50.0, 2)
        a = centre - u * length / 2.0
        b = centre + u * length / 2.0
        off = rng.choice([-1.0, 1.0]) * (0.5 * width_p + gap + 0.5 * width_n)
        ln = length * rng.uniform(0.5, 1.0)
        na = centre + nrm * off - u * ln / 2.0
        nb = centre + nrm * off + u * ln / 2.0
        if rng.rand() < 0.5:
            na, nb = nb, na                      # stored either way round
        p = [(0, float(a[0]), float(a[1]), float(b[0]), float(b[1]), float(width_p))]
        n = [(0, float(na[0]), float(na[1]), float(nb[0]), float(nb[1]), float(width_n))]
        along = length * float(rng.choice([1.0, 2.0]))   # 2x: N's run gets a band too
        for side in (None, "flip", "left", "right"):
            band = hdp.reserve_band(p, n, along, pitch, side=side,
                                    clearance_mil=clearance, origin=origin,
                                    bounds=(600, 600))
            assert band["band"], side
            for layer in band["band"]:
                ys, xs = band["band"][layer]
                px = origin[0] + xs * pitch
                py = origin[1] + ys * pitch
                for seg, w in ((p[0], width_p), (n[0], width_n)):
                    d = _dist_to_seg(px, py, seg[1], seg[2], seg[3], seg[4])
                    assert np.all(d >= 0.5 * w + clearance - 1e-6), (side, seg, d.min())
                checked += ys.size
    assert checked > 1000


# --------------------------------------------------------------------------
def test_switch_off_entry_points_return_none_and_touch_nothing(monkeypatch):
    monkeypatch.delenv(hdp.ENV_SWITCH, raising=False)
    assert hdp.enabled() is False
    segs_in = [(0, 100.0, 200.0, 500.0, 200.0, 4.0)]
    snapshot = list(segs_in)
    assert hdp.entry_shadow_field(segs_in, 6.0, PITCH) is None
    assert hdp.entry_reserve_band(segs_in, [], 100.0, PITCH) is None
    assert hdp.entry_choose_side(segs_in, [], 100.0, PITCH) is None
    assert segs_in == snapshot                    # input untouched
    # pure functions still work with the switch off
    assert hdp.shadow_field(segs_in, 6.0, PITCH, n_width_mil=4.0)["mult_ring"] == 0.6


def test_switch_other_values_are_off(monkeypatch):
    for v in ("0", "", "2", "true", "yes"):
        monkeypatch.setenv(hdp.ENV_SWITCH, v)
        assert hdp.enabled() is False
        assert hdp.entry_reserve_band(P_SEG, N_SEG, 100.0, PITCH) is None


def test_switch_on_entry_points_delegate(monkeypatch):
    monkeypatch.setenv(hdp.ENV_SWITCH, "1")
    assert hdp.enabled() is True
    f = hdp.entry_shadow_field(P_SEG, 6.0, PITCH, n_width_mil=4.0,
                                 origin=ORIGIN, bounds=BOUNDS)
    assert f["mult_ring"] == 0.6 and f["mult_other"] == 1.3
    b = hdp.entry_reserve_band(P_SEG, N_SEG, 100.0, PITCH,
                                 origin=ORIGIN, bounds=BOUNDS)
    assert b["mult"] == 3.0 and b["band"][0][0].size > 0
    c = hdp.entry_choose_side(P_SEG, N_SEG, 100.0, PITCH,
                                origin=ORIGIN, bounds=BOUNDS)
    assert c["side"] in ("outer", "inner")


def test_module_does_not_read_env_at_import(monkeypatch):
    monkeypatch.setenv(hdp.ENV_SWITCH, "1")
    spec = importlib.util.spec_from_file_location("hdp_fresh", _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.delenv(hdp.ENV_SWITCH, raising=False)
    assert mod.enabled() is False                # read at call time only
