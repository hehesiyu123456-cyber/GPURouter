"""Package B · human_diffpair — ring / shadow field tests (pure CPU, tiny grids).

Covers: annulus cells land on the right distance, 0.6 in / 1.3 out, 45-degree
segments, capsules at segment ends, layers never mixing, de-duplication,
determinism, and "no cupy / pathfinder import at module import".
"""
from __future__ import annotations

import importlib.util
import math
import sys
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
SHAPE = (200, 200)          # ny, nx  -> 400 mil x 400 mil
BOUNDS = (SHAPE[1], SHAPE[0])      # nx, ny — same keyword and order as human_bundle.ring_field


def _dist_to_seg(px, py, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    t = np.clip(((px - x0) * dx + (py - y0) * dy) / l2, 0.0, 1.0)
    return np.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def _centres(ys, xs):
    return ORIGIN[0] + np.asarray(xs) * PITCH, ORIGIN[1] + np.asarray(ys) * PITCH


def _ring_dist(w_p=4.0, gap=6.0, w_n=4.0):
    return 0.5 * w_p + gap + 0.5 * w_n


# --------------------------------------------------------------------------
def test_module_import_is_cpu_only():
    """The module must not pull in cupy / torch / pathfinder.

    Checked two ways so the assertion also holds when the full suite has
    already imported cupy through another test: (1) the module source has no
    such import statement, (2) loading it adds nothing to sys.modules.
    """
    src = _MOD_PATH.read_text(encoding="utf-8")
    for bad in ("import cupy", "import torch", "from cupy", "from torch",
                "import pathfinder", "from .pathfinder", "from ..gpu"):
        assert bad not in src, bad
    before = set(sys.modules)
    _load()
    added = set(sys.modules) - before
    assert not any(m.split(".")[0] in ("cupy", "torch") for m in added), added
    assert not any("pathfinder" in m or m.startswith("gpurouter.gpu") for m in added), added


def test_constants_match_blueprint():
    assert hdp.SHADOW_MULT_RING == 0.6
    assert hdp.SHADOW_MULT_OTHER == 1.3
    assert hdp.RESERVE_MULT == 3.0
    assert hdp.MAX_SWING_MIL == 42.0
    assert hdp.RESERVE_BAND_WIDTH_MIL == pytest.approx(84.0)
    assert hdp.ENV_SWITCH == "GPUROUTER_HR_DIFF"


# --------------------------------------------------------------------------
def test_ring_cells_sit_on_the_annulus():
    seg = [(0, 100.0, 100.0, 300.0, 100.0, 4.0)]
    f = hdp.shadow_field(seg, gap_mil=6.0, pitch=PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    assert set(f) == {"ring", "mult_ring", "mult_other"}
    assert f["mult_ring"] == 0.6
    assert f["mult_other"] == 1.3
    assert list(f["ring"]) == [0]
    ys, xs = f["ring"][0]
    assert ys.dtype == np.int32 and xs.dtype == np.int32
    px, py = _centres(ys, xs)
    d = _dist_to_seg(px, py, 100.0, 100.0, 300.0, 100.0)
    r = _ring_dist()
    assert np.all(d >= r - PITCH - 1e-6)
    assert np.all(d <= r + PITCH + 1e-6)
    # Along the straight middle of the segment the band is exactly the rows
    # 100 +/- (10 +- 2) = {88..92} and {108..112}; rows 96 / 104 (P copper and
    # its inside) and rows 84 / 116 (outside) are absent there.
    mid = (px > 120.0) & (px < 280.0)
    rows = set(np.round(py[mid], 3).tolist())
    assert rows == {88.0, 90.0, 92.0, 108.0, 110.0, 112.0}


def test_band_multipliers_partition_the_grid():
    seg = [(0, 100.0, 100.0, 300.0, 100.0, 4.0)]
    f = hdp.shadow_field(seg, gap_mil=6.0, pitch=PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    ys, xs = f["ring"][0]
    mask = np.zeros(SHAPE, dtype=bool)
    mask[ys, xs] = True
    mult = np.where(mask, f["mult_ring"], f["mult_other"])
    assert set(np.unique(mult).tolist()) == {0.6, 1.3}
    # a cell far away from P is "other"
    assert mult[10, 10] == 1.3
    # a cell on the ring centre row is "ring"
    gy = int(round((110.0 - ORIGIN[1]) / PITCH))
    assert mult[gy, 150] == 0.6


def test_ring_dist_definition():
    assert hdp.shadow_ring_dist(4.0, 6.0, 4.0) == pytest.approx(10.0)
    assert hdp.shadow_ring_dist(5.0, 0.0, 3.0) == pytest.approx(4.0)


def test_45_degree_segment():
    seg = [(0, 100.0, 100.0, 260.0, 260.0, 4.0)]
    f = hdp.shadow_field(seg, gap_mil=6.0, pitch=PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    ys, xs = f["ring"][0]
    assert ys.size > 0
    px, py = _centres(ys, xs)
    d = _dist_to_seg(px, py, 100.0, 100.0, 260.0, 260.0)
    r = _ring_dist()
    assert np.all(d >= r - PITCH - 1e-6)
    assert np.all(d <= r + PITCH + 1e-6)
    # both sides of the diagonal are represented (offset sign differs)
    side = (px - 100.0) - (py - 100.0)
    assert np.any(side > 0) and np.any(side < 0)


def test_capsule_at_segment_ends():
    seg = [(0, 200.0, 200.0, 240.0, 200.0, 4.0)]
    f = hdp.shadow_field(seg, gap_mil=6.0, pitch=PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    ys, xs = f["ring"][0]
    px, py = _centres(ys, xs)
    d = _dist_to_seg(px, py, 200.0, 200.0, 240.0, 200.0)
    assert np.all(d <= _ring_dist() + PITCH + 1e-6)
    # cells beyond the far end, on the axis, are still ring cells (end cap)
    assert np.any(px > 240.0 + 1e-6)


def test_layers_never_mix():
    segs = [(0, 100.0, 100.0, 300.0, 100.0, 4.0),
            (1, 100.0, 180.0, 300.0, 180.0, 4.0)]
    f = hdp.shadow_field(segs, gap_mil=6.0, pitch=PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    assert sorted(f["ring"]) == [0, 1]
    ys0, xs0 = f["ring"][0]
    ys1, xs1 = f["ring"][1]
    px0, py0 = _centres(ys0, xs0)
    px1, py1 = _centres(ys1, xs1)
    assert np.all(np.abs(py0 - 100.0) <= _ring_dist() + PITCH + 1e-6)
    assert np.all(np.abs(py1 - 180.0) <= _ring_dist() + PITCH + 1e-6)


def test_cells_are_unique_and_sorted():
    segs = [(0, 100.0, 100.0, 300.0, 100.0, 4.0),
            (0, 100.0, 100.0, 300.0, 100.0, 4.0),      # exact duplicate
            (0, 120.0, 100.0, 280.0, 100.0, 4.0)]      # overlapping
    f = hdp.shadow_field(segs, gap_mil=6.0, pitch=PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    ys, xs = f["ring"][0]
    lin = ys.astype(np.int64) * SHAPE[1] + xs
    assert np.all(np.diff(lin) > 0)      # strictly increasing -> unique + sorted


def test_deterministic_and_order_independent():
    segs = [(0, 100.0, 100.0, 300.0, 100.0, 4.0),
            (1, 100.0, 180.0, 300.0, 180.0, 4.0),
            (0, 300.0, 100.0, 100.0, 100.0, 4.0)]
    a = hdp.shadow_field(segs, 6.0, PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    b = hdp.shadow_field(segs, 6.0, PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    c = hdp.shadow_field(list(reversed(segs)), 6.0, PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    for key in sorted(a["ring"]):
        assert np.array_equal(a["ring"][key][0], b["ring"][key][0])
        assert np.array_equal(a["ring"][key][0], c["ring"][key][0])


def test_per_segment_width_groups():
    segs = [(0, 100.0, 100.0, 300.0, 100.0, 4.0),
            (0, 100.0, 160.0, 300.0, 160.0, 8.0)]
    f = hdp.shadow_field(segs, gap_mil=6.0, pitch=PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    ys, xs = f["ring"][0]
    px, py = _centres(ys, xs)
    d4 = np.abs(py - 100.0)
    d8 = np.abs(py - 160.0)
    near4 = d4 <= 20.0
    near8 = d8 <= 20.0
    # every cell belongs to one of the two annuli (4 -> r=10, 8 -> r=12)
    assert np.all(near4 | near8)


def test_ring_field_signature_and_validation():
    f = hdp.ring_field([(0, 100.0, 100.0, 300.0, 100.0)], 10.0, 2.0, 0.6, 1.3, PITCH,
                       origin=ORIGIN, bounds=BOUNDS)
    assert f["mult_ring"] == 0.6 and f["mult_other"] == 1.3
    assert f["ring"][0][0].size > 0
    assert hdp.ring_field([], 10.0, 2.0, 0.6, 1.3, PITCH)["ring"] == {}
    with pytest.raises(ValueError):
        hdp.ring_field([(0, 0.0, 0.0, 10.0, 0.0)], 10.0, 2.0, 0.6, 1.3, 0.0)
    with pytest.raises(ValueError):
        hdp.ring_field([(0, 0.0, 0.0, 10.0, 0.0)], 10.0, -1.0, 0.6, 1.3, PITCH)


def test_trackseg_like_input():
    class _Seg:
        def __init__(self, layer, pts, width):
            self.layer = layer
            self.pts = tuple(pts)
            self.width = width

    seg = _Seg(0, [(100.0, 100.0), (200.0, 100.0), (200.0, 160.0)], 4.0)
    f = hdp.shadow_field([seg], 6.0, PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    ys, xs = f["ring"][0]
    assert ys.size > 0
    assert hdp.path_length([seg]) == pytest.approx(160.0)


def test_zero_length_segments_dropped():
    segs = [(0, 100.0, 100.0, 100.0, 100.0, 4.0)]
    f = hdp.shadow_field(segs, 6.0, PITCH, n_width_mil=4.0,
                         origin=ORIGIN, bounds=BOUNDS)
    assert f["ring"] == {}


def test_missing_width_is_an_error():
    with pytest.raises(ValueError):
        hdp.shadow_field([(0, 100.0, 100.0, 300.0, 100.0)], 6.0, PITCH,
                         n_width_mil=4.0, origin=ORIGIN, bounds=BOUNDS)


def test_halfwidth_changes_the_band():
    seg = [(0, 100.0, 100.0, 300.0, 100.0, 4.0)]
    narrow = hdp.shadow_field(seg, 6.0, PITCH, n_width_mil=4.0, ring_halfwidth=0.5,
                              origin=ORIGIN, bounds=BOUNDS)
    wide = hdp.shadow_field(seg, 6.0, PITCH, n_width_mil=4.0, ring_halfwidth=6.0,
                            origin=ORIGIN, bounds=BOUNDS)
    assert wide["ring"][0][0].size > narrow["ring"][0][0].size
    assert math.isclose(_ring_dist(), 10.0)
