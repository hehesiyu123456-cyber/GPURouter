"""Package B · wiring step 1 on CPU: the cost overlay mechanism and its pathfinder hooks.

``tests/test_human_overlay_20261219.py`` — NumPy only, small grids and two synthetic boards;
nothing in it takes the GPU.  (One test compares the mechanism on CuPy arrays with the NumPy
results; it is opt-in through ``GPUROUTER_TEST_GPU=1`` and skipped otherwise.)

* ``human_overlay.CostOverlay``: nothing overlaid returns the caller's own grid object; a
  band cell pays 3 once and two overlapping bands never 9; placed per pair, removed per pair;
  grid shape and index de-duplication; ROI clipping; rings and the "other" multiplier; the
  excluded pair; the batch grid; the field forms the three package-B modules return.
* The three pathfinder hooks, end to end through the production ``run_pathfinder_routing``:
  with the switches off the result is the pre-step-1 pathfinder's (that copy is loaded as a
  second module; the test is skipped when the backup is absent), with the three HR switches
  on it is byte for byte the off run and every solve still receives ``history_dev`` itself.
* ``GPUROUTER_FIX_TIER_PENALTY_RESTORE`` (default off): the tier-1 layer-cost leak described
  in ``scratch/pkgB_20261218/tier_penalty_probe.md`` is reproduced with the switch off and
  gone with it on -- with the verbatim source blocks replayed on a recording fake solver (the
  probe's method) and with the real NumPy solver.
"""
from __future__ import annotations

import ast
import importlib.util
import math
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, PourRegion, build_standard_stackup  # noqa: E402
from gpurouter.core.license_guard import DevUnrestrictedPolicy  # noqa: E402
from gpurouter.core.plugin_bus import PluginBus  # noqa: E402
from gpurouter.engine import human_bundle as hb  # noqa: E402  (pure module, called read-only)
from gpurouter.engine import human_diffpair as hdp  # noqa: E402  (pure module, called read-only)
from gpurouter.engine import human_overlay as hov  # noqa: E402
from gpurouter.engine import pathfinder as pf  # noqa: E402
from gpurouter.engine.fanout import plan_board_fanout  # noqa: E402
from gpurouter.engine.plane_aware import plan_plane_access  # noqa: E402
from gpurouter.gpu.context import ComputeContext  # noqa: E402
from gpurouter.gpu.kernels import FusedWavefrontSolver  # noqa: E402

HR_SWITCHES = ("GPUROUTER_HR_ORDER", "GPUROUTER_HR_DIFF", "GPUROUTER_HR_BUNDLE")
FIX_SWITCH = "GPUROUTER_FIX_TIER_PENALTY_RESTORE"
PKG_B_SWITCHES = HR_SWITCHES + (FIX_SWITCH,)
#: the pathfinder as it was before this step (package A's final code), kept by the backup
#: rule outside the source tree; the "switches off" comparison loads it as a second module
PRE_STEP1 = ROOT.parent / "_backup_before_wiring_step01_20261219" / "pathfinder.py"
PF_SOURCE = ROOT / "gpurouter" / "engine" / "pathfinder.py"


@pytest.fixture(autouse=True)
def _pkg_b_switches_unset(monkeypatch):
    """No package-B switch reaches a test unless the test sets it."""
    for name in PKG_B_SWITCHES:
        monkeypatch.delenv(name, raising=False)


# ===========================================================================
# the mechanism
# ===========================================================================
def _history(nl=2, ny=5, nx=6):
    """Exactly representable float32 values (1 + k / 8), so products compare bitwise."""
    return (1.0 + np.arange(nl * ny * nx, dtype=np.float32) / np.float32(8.0)).reshape(nl, ny, nx)


#: a ROI far past the grid: clamped to the whole board
FULL = (0, 0, 10 ** 6, 10 ** 6)
F3 = np.float32(3.0)
EMPTY_STATS = {"scratch_bytes": 0, "count_bytes": 0, "bands": 0, "band_cells": 0}


def _overlay(h):
    return hov.CostOverlay(np, h.shape)


def _f(value):
    return np.float32(value)


def _mask(shape, cells):
    m = np.zeros(shape, dtype=bool)
    for li, ys, xs in cells:
        m[li, np.asarray(ys, dtype=int), np.asarray(xs, dtype=int)] = True
    return m


def _cells(g, li, ys, xs):
    return g[li, np.asarray(ys, dtype=int), np.asarray(xs, dtype=int)]


def test_clamp_roi_matches_the_solver():
    solver = FusedWavefrontSolver(ComputeContext(prefer_gpu=False), 2, 7, 9, 2.0)
    for roi in ((0, 0, 8, 6), (-3, -3, 4, 4), (2, 1, 99, 99), (-5, -9, 50, 40), (3, 4, 3, 4)):
        assert hov.clamp_roi(roi, 9, 7) == solver._clamp_roi(roi)
    assert hov.clamp_roi((-3, -3, 4, 4), 9, 7) == (0, 0, 4, 4)      # clamped, never negative


@pytest.mark.parametrize("case", [
    "no argument", "empty rings", "other is one", "empty field", "field without ring",
    "field whose ring is empty", "field whose ring has no cells",
])
def test_nothing_overlaid_returns_the_history_object(case):
    h = _history()
    ov = _overlay(h)
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    fields = {
        "empty field": {},
        "field without ring": {"mult_ring": 0.6, "mult_other": 1.0},
        "field whose ring is empty": {"ring": {}, "mult_ring": 0.6, "mult_other": 1.0},
        "field whose ring has no cells": {"ring": {0: empty}, "mult_ring": 0.6, "mult_other": 1.0},
    }
    if case == "no argument":
        got = ov.effective(h, FULL)
    elif case == "empty rings":
        got = ov.effective(h, FULL, rings=())
    elif case == "other is one":
        got = ov.effective(h, FULL, other=1.0)
    else:
        got = ov.solve_history(h, FULL, fields[case])
    assert got is h
    assert ov.batch_history(h) is h and ov.solve_history(h, FULL) is h
    assert ov.has_bands() is False and ov.band_cells() == ()
    assert ov._scratch is None and ov._count is None          # nothing was allocated at all
    assert ov.stats() == EMPTY_STATS


def test_band_cells_pay_three_once_and_nothing_else_changes():
    h = _history()
    ov = _overlay(h)
    before = h.copy()
    assert ov.push_band("pair", [(0, [1, 1, 2], [1, 2, 2]), (1, [3], [4])]) == 4
    g = ov.effective(h, FULL)
    assert g is not h and not np.shares_memory(g, h)
    assert g.shape == h.shape and g.dtype == np.float32
    np.testing.assert_array_equal(g, np.where(_mask(h.shape, [(0, [1, 1, 2], [1, 2, 2]), (1, [3], [4])]),
                                              h * F3, h))
    np.testing.assert_array_equal(h, before)                   # history itself is never written


@pytest.mark.parametrize("order", [("A", "B"), ("B", "A")])
def test_two_overlapping_bands_are_not_stacked(order):
    h = _history(1, 4, 4)
    ov = _overlay(h)
    a_cells, b_cells = [(0, 0), (0, 1), (1, 1)], [(1, 1), (1, 2), (2, 2)]
    ov.push_band("A", [(0, [c[0] for c in a_cells], [c[1] for c in a_cells])])
    ov.push_band("B", [(0, [c[0] for c in b_cells], [c[1] for c in b_cells])])
    g = ov.effective(h, FULL)
    for y, x in a_cells + b_cells:
        assert g[0, y, x] == h[0, y, x] * F3
    assert g[0, 1, 1] == h[0, 1, 1] * F3                        # under both bands: 3, never 9
    assert g[0, 3, 3] == h[0, 3, 3] and g[0, 0, 3] == h[0, 0, 3]
    assert ov.stats()["band_cells"] == 5                       # the union: 3 + 3 - 1
    # released in either order: the cells that stay under a band still pay 3, the others are
    # exactly their history value again (nothing was multiplied then divided back)
    first, second = order
    ov.release_band(first)
    g = ov.effective(h, FULL)
    for y, x in a_cells + b_cells:
        under = (y, x) in (b_cells if first == "A" else a_cells)
        assert g[0, y, x] == (h[0, y, x] * F3 if under else h[0, y, x])
    ov.release_band(second)
    assert ov.has_bands() is False and ov.effective(h, FULL) is h
    np.testing.assert_array_equal(ov._count, np.zeros_like(ov._count))


def test_bands_are_placed_and_removed_per_pair():
    """Three solves in a row, as the serial path makes them: nothing, a band, the band removed."""
    h = _history(2, 4, 4)
    ov = _overlay(h)
    pair = [(0, [1], [1]), (0, [1], [2]), (1, [2], [3])]
    assert ov.effective(h, (0, 0, 3, 3)) is h                   # before the pair placed its band
    ov.push_band("USB0", pair)
    g = ov.effective(h, (0, 0, 3, 3))
    assert g is not h
    np.testing.assert_array_equal(g, np.where(_mask(h.shape, pair), h * F3, h))
    assert ov.has_band("USB0") is True and ov.has_bands() is True
    ov.release_band("USB0")
    assert ov.has_band("USB0") is False
    assert ov.effective(h, (0, 0, 3, 3)) is h                   # and after the pair gave it up


def test_grid_shape_and_index_deduplication():
    h = _history(3, 7, 9)
    ov = _overlay(h)
    assert ov.stats() == EMPTY_STATS
    # three distinct cells, each listed more than once: twice in one triple (once as floats),
    # a third time in a second triple, and once as nested lists
    n = ov.push_band("k", [(2, [1, 1, 4], [2, 2, 5]), (2, [1.0], [2.0]), (0, [[3]], [[6]])])
    assert n == 3
    cells = ov.band_cells()
    assert [(li, ys.tolist(), xs.tolist()) for li, ys, xs, _keys in cells] == [
        (0, [3], [6]), (2, [1, 4], [2, 5])]                     # per layer, ascending, no duplicate
    g = ov.effective(h, FULL)
    assert g.shape == h.shape and g.dtype == np.float32
    assert ov._count.shape == h.shape and ov._count.dtype == np.int16 and int(ov._count.sum()) == 3
    assert ov.stats() == {"scratch_bytes": h.size * 4, "count_bytes": h.size * 2,
                          "bands": 1, "band_cells": 3}
    np.testing.assert_array_equal(g, np.where(_mask(h.shape, [(0, [3], [6]), (2, [1, 4], [2, 5])]), h * F3, h))
    assert ov.effective(h, FULL) is g                           # one scratch grid, reused
    assert ov.effective(h, (0, 0, 2, 2)) is g
    assert ov.batch_history(h) is g


def test_bad_cells_and_unknown_keys_are_refused():
    h = _history(2, 5, 6)
    ov = _overlay(h)
    with pytest.raises(ValueError):
        ov.push_band("k", [(0, [5], [0])])                      # row outside the grid
    with pytest.raises(ValueError):
        ov.push_band("k", [(0, [0], [-1])])                     # column outside the grid
    with pytest.raises(ValueError):
        ov.push_band("k", [(2, [0], [0])])                      # layer outside the stack
    with pytest.raises(ValueError):
        ov.push_band("k", [(0, [0, 1], [0])])                   # ys and xs of different length
    assert ov.has_bands() is False and ov._count is None        # nothing was placed or allocated
    ov.push_band("k", [(0, [0], [0])])
    with pytest.raises(ValueError):
        ov.push_band("k", [(0, [1], [1])])                      # the same key twice
    with pytest.raises(KeyError):
        ov.release_band("other")
    with pytest.raises(KeyError):
        ov.effective(h, FULL, exclude_pair="other")
    with pytest.raises(ValueError):
        ov.effective(h, FULL, other=0.0)
    with pytest.raises(ValueError):
        ov.effective(h, FULL, rings=((0, [0], [0], 0.0),))      # a multiplier must be positive
    with pytest.raises(ValueError):
        ov.effective(h, FULL, rings=((7, [0], [0], 0.6),))      # layer outside the stack
    assert [(ys.tolist(), xs.tolist()) for _li, ys, xs, _k in ov.band_cells()] == [([0], [0])]
    assert ov.effective(h, FULL, exclude_pair="k") is h          # its own band: nothing left to pay


def test_only_the_roi_block_is_written():
    h = _history(2, 8, 8)
    ov = _overlay(h)
    band = [(0, [1, 6], [1, 6]), (1, [3, 7], [3, 7])]
    ov.push_band("k", band)
    whole = ov.effective(h, FULL)
    np.testing.assert_array_equal(whole, np.where(_mask(h.shape, band), h * F3, h))
    g = ov.effective(h, (0, 4, 1, 5))                            # columns 0..1, rows 4..5: no band cell
    assert g is whole
    np.testing.assert_array_equal(g[:, 4:6, 0:2], h[:, 4:6, 0:2])   # the block this call owns
    # outside it the grid is exactly what it was: the caller reads the ROI block only
    untouched = whole.copy()
    untouched[:, 4:6, 0:2] = g[:, 4:6, 0:2]
    np.testing.assert_array_equal(g, untouched)
    # a band cell inside the ROI block is paid like on the whole grid
    g = ov.effective(h, (5, 5, 7, 7))                            # columns 5..7, rows 5..7
    np.testing.assert_array_equal(g[:, 5:8, 5:8], whole[:, 5:8, 5:8])


def test_negative_roi_bounds_are_clamped_not_wrapped():
    h = _history(1, 6, 6)
    ov = _overlay(h)
    ov.push_band("k", [(0, [1, 4], [1, 4])])
    whole = ov.effective(h, FULL, other=2.0)                     # the whole grid at 2, bands at 6
    g = ov.effective(h, (-3, -3, 1, 1))                          # rows 0..1, columns 0..1
    block = h[0, 0:2, 0:2].copy()                               # this call has no "other": history itself
    block[1, 1] = h[0, 1, 1] * F3                                # ... and its one band cell
    np.testing.assert_array_equal(g[0, 0:2, 0:2], block)
    # had the bounds wrapped round ("from the end"), the corner rows 3..5 x columns 3..5 would
    # have been rewritten from history; it is exactly what the whole-grid call left
    np.testing.assert_array_equal(g[0, 3:6, 3:6], whole[0, 3:6, 3:6])
    assert g[0, 4, 4] == h[0, 4, 4] * F3 * _f(2.0) and g[0, 3, 3] == h[0, 3, 3] * _f(2.0)


def test_shadow_field_ring_and_other():
    h = _history(1, 6, 6)
    ov = _overlay(h)
    field = {"ring": {0: (np.array([2, 2]), np.array([2, 3]))}, "mult_ring": 0.6, "mult_other": 1.3}
    g = ov.solve_history(h, FULL, field)
    want = h * _f(1.3)
    want[0, 2, 2] = h[0, 2, 2] * _f(0.6) * _f(1.3)
    want[0, 2, 3] = h[0, 2, 3] * _f(0.6) * _f(1.3)
    np.testing.assert_array_equal(g, want)
    assert ov.has_bands() is False and ov._count is None          # a field places no band
    assert ov.stats()["scratch_bytes"] == h.size * 4             # only the scratch grid exists


def test_ring_cells_inside_a_band_are_a_product():
    h = _history(1, 6, 6)
    ov = _overlay(h)
    ov.push_band("pair", [(0, [2, 3], [3, 3])])                 # cells (2, 3) and (3, 3)
    field = {"ring": {0: (np.array([2, 2]), np.array([2, 3]))}, "mult_ring": 0.7, "mult_other": 1.0}
    g = ov.solve_history(h, FULL, field)
    assert g[0, 2, 2] == h[0, 2, 2] * _f(0.7)                     # ring only
    assert g[0, 2, 3] == h[0, 2, 3] * _f(0.7) * F3                # bundle ring over a band: 0.7 x 3
    assert g[0, 3, 3] == h[0, 3, 3] * F3                         # band only
    assert g[0, 0, 0] == h[0, 0, 0]
    # with the shadow field's "other" multiplier: ring cell = history x ring x other x band,
    # band cell = history x 3 x other, the rest = history x other
    g = ov.effective(h, FULL, rings=((0, [2], [3], 0.6),), other=1.3)
    assert g[0, 2, 3] == h[0, 2, 3] * _f(0.6) * _f(1.3) * F3
    assert g[0, 3, 3] == h[0, 3, 3] * F3 * _f(1.3)
    assert g[0, 0, 0] == h[0, 0, 0] * _f(1.3)


def test_rings_that_share_a_cell_take_the_strongest_multiplier():
    h = _history(1, 6, 6)
    ov = _overlay(h)
    weak = (0, [1, 2, 2, 1, 2], [1, 2, 2, 1, 1], 0.7)            # (1,1) (2,2) (2,2) (1,1) (2,1)
    strong = (0, [1, 2], [1, 2], 0.6)                            # (1,1) (2,2)
    g = ov.effective(h, FULL, rings=(weak, strong))
    assert g[0, 1, 1] == h[0, 1, 1] * _f(0.6)                    # 0.6, never 0.7 x 0.6
    assert g[0, 2, 2] == h[0, 2, 2] * _f(0.6)                    # listed three times: paid once
    assert g[0, 2, 1] == h[0, 2, 1] * _f(0.7)
    assert g[0, 4, 4] == h[0, 4, 4]
    np.testing.assert_array_equal(ov.effective(h, FULL, rings=(strong, weak)), g)   # order does not matter
    np.testing.assert_array_equal(ov.solve_history(h, FULL, (strong, weak)), g)     # rings as the field
    assert ov.solve_history(h, FULL, ()) is h                                      # no ring: history itself


def test_ring_cells_outside_the_roi_are_ignored():
    h = _history(1, 5, 5)
    ov = _overlay(h)
    whole = ov.effective(h, FULL, other=2.0)                     # the whole grid at 2
    g = ov.effective(h, (2, 2, 3, 3), rings=((0, [1, 2, 3], [1, 2, 3], 0.7),))
    block = h[0, 2:4, 2:4].copy()                               # rows / columns 2..3, no "other"
    block[0, 0] *= _f(0.7)                                      # (2, 2) is a ring cell
    block[1, 1] *= _f(0.7)                                      # (3, 3) is a ring cell
    np.testing.assert_array_equal(g[0, 2:4, 2:4], block)         # (1, 1) lies outside: ignored
    untouched = whole.copy()
    untouched[0, 2:4, 2:4] = g[0, 2:4, 2:4]
    np.testing.assert_array_equal(g, untouched)


def test_a_pair_does_not_pay_its_own_band():
    h = _history(1, 2, 6)
    ov = _overlay(h)
    ov.push_band("own", [(0, [0, 0], [1, 2])])
    ov.push_band("other", [(0, [0, 0], [2, 3])])
    assert ov.has_bands() is True and ov.has_bands("own") is True and ov.has_bands("other") is True
    g = ov.effective(h, FULL, exclude_pair="own")
    assert g[0, 0, 1] == h[0, 0, 1]                              # only its own band: not paid
    assert g[0, 0, 2] == h[0, 0, 2] * F3                         # another band covers it too: paid
    assert g[0, 0, 3] == h[0, 0, 3] * F3
    g = ov.effective(h, FULL, exclude_pair="other")
    assert [g[0, 0, x] for x in (1, 2, 3)] == [h[0, 0, 1] * F3, h[0, 0, 2] * F3, h[0, 0, 3]]
    # a ring cell over a band is a product, except over the pair's own unpaid band
    g = ov.effective(h, FULL, rings=((0, [0, 0], [1, 3], 0.7),), exclude_pair="own")
    assert g[0, 0, 1] == h[0, 0, 1] * _f(0.7)
    assert g[0, 0, 3] == h[0, 0, 3] * _f(0.7) * F3
    ov.release_band("other")
    assert ov.has_bands() is True and ov.has_bands("own") is False
    assert ov.effective(h, FULL, exclude_pair="own") is h        # its own band alone: nothing to pay


def test_batch_history_is_the_whole_grid():
    h = _history(2, 5, 6)
    ov = _overlay(h)
    assert ov.batch_history(h) is h
    band = [(0, [1, 2], [1, 2]), (1, [4], [5])]
    ov.push_band("pair", band)
    g = ov.batch_history(h)
    assert g is not h and g.shape == h.shape
    np.testing.assert_array_equal(g, np.where(_mask(h.shape, band), h * F3, h))
    assert g is ov.effective(h, FULL)                            # the same scratch grid
    ov.release_band("pair")
    assert ov.batch_history(h) is h


def test_release_all_and_stats():
    h = _history(1, 4, 4)
    ov = _overlay(h)
    assert ov.release_all() == 0
    for name, y in (("a", 0), ("b", 1), ("c", 2)):
        ov.push_band(name, [(0, [y], [1])])
    assert ov.stats() == {"scratch_bytes": 0, "count_bytes": h.size * 2, "bands": 3, "band_cells": 3}
    assert ov.release_all() == 3
    assert ov.has_bands() is False and ov.band_cells() == ()
    np.testing.assert_array_equal(ov._count, np.zeros_like(ov._count))   # every count back to 0


def test_merge_rings():
    a = {"ring": {0: (np.array([1, 2]), np.array([1, 1])), 1: (np.array([3]), np.array([0]))},
         "mult_ring": 0.7, "mult_other": 1.0, "width_mil": 6.0}
    b = {"ring": {0: (np.array([2, 1]), np.array([1, 3]))}, "mult_ring": 0.7, "mult_other": 1.0}
    m = hov.merge_rings([a, None, b])
    assert list(m["ring"]) == [0, 1]                             # per layer, ascending
    assert (m["ring"][0][0].tolist(), m["ring"][0][1].tolist()) == ([1, 1, 2], [1, 3, 1])
    assert (m["ring"][1][0].tolist(), m["ring"][1][1].tolist()) == ([3], [0])
    assert m["ring"][0][0].dtype == np.int32 and m["ring"][1][1].dtype == np.int32
    assert m["mult_ring"] == 0.7 and m["mult_other"] == 1.0 and m["width_mil"] == 6.0
    assert hov.merge_rings([a, dict(b, mult_ring=0.6)])["mult_ring"] == 0.6      # the strongest wins
    assert hov.merge_rings([]) == {"ring": {}, "mult_ring": 1.0, "mult_other": 1.0}
    assert hov.merge_rings([None])["ring"] == {}
    with pytest.raises(ValueError):
        hov.merge_rings([a, dict(b, mult_other=1.3)])
    # the union discounts a shared cell once: (2, 1) is in both fields, (1, 3) only in b
    h = _history(2, 5, 6)
    g = _overlay(h).solve_history(h, FULL, m)
    for li, ys, xs in ((0, [1, 1, 2], [1, 3, 1]), (1, [3], [0])):
        np.testing.assert_array_equal(_cells(g, li, ys, xs), _cells(h, li, ys, xs) * _f(0.7))
    np.testing.assert_array_equal(g, np.where(_mask(h.shape, [(0, [1, 2, 1], [1, 1, 3]), (1, [3], [0])]),
                                              h * _f(0.7), h))


def test_history_is_never_written_by_any_overlay():
    h = _history(2, 5, 6)
    before = h.copy()
    ov = _overlay(h)
    ov.push_band("a", [(0, [1], [1])])
    ov.push_band("b", [(0, [1, 2], [1, 2])])
    field = {"ring": {0: (np.array([1, 3]), np.array([1, 3])), 1: (np.array([4]), np.array([4]))},
             "mult_ring": 0.6, "mult_other": 1.3}
    ov.solve_history(h, (1, 1, 4, 4), field)
    ov.effective(h, FULL, exclude_pair="a")
    ov.batch_history(h)
    ov.release_band("a")
    ov.effective(h, FULL)
    np.testing.assert_array_equal(h, before)


def test_the_module_field_forms_go_straight_in():
    """What ``human_bundle.attract_field``, ``human_diffpair.shadow_field`` and ``reserve_band`` return."""
    pitch = 2.0
    shape = (1, 300, 600)                                       # (nl, ny, nx): 600 x 1200 mil
    bounds = (shape[2], shape[1])
    h = _history(*shape)
    ov = _overlay(h)
    attract = hb.attract_field([(0, 100.0, 100.0, 500.0, 100.0)], 6.0, pitch, 8.0,
                               origin=(0.0, 0.0), bounds=bounds)
    shadow = hdp.shadow_field([(0, 100.0, 100.0, 500.0, 100.0, 4.0)], 6.0, pitch, n_width_mil=4.0,
                              origin=(0.0, 0.0), bounds=bounds)
    assert set(shadow) == {"ring", "mult_ring", "mult_other"}
    assert attract["mult_ring"] == 0.7 and shadow["mult_ring"] == 0.6 and shadow["mult_other"] == 1.3
    rings = hov.rings_of(attract)
    assert [(li, ys.dtype.kind, float(mult)) for li, ys, xs, mult in rings] == [(0, "i", 0.7)]
    g = ov.solve_history(h, FULL, attract)
    ys, xs = attract["ring"][0]
    on_ring = np.zeros(shape[1:], dtype=bool)
    on_ring[ys, xs] = True
    np.testing.assert_array_equal(g[0, ys, xs], h[0, ys, xs] * _f(0.7))
    np.testing.assert_array_equal(g[0][~on_ring], h[0][~on_ring])       # attraction: nothing else changes
    band = hdp.reserve_band([(0, 100.0, 200.0, 500.0, 200.0, 4.0)], [(0, 100.0, 210.0, 500.0, 210.0, 4.0)],
                            along_mil=200.0, pitch=pitch, origin=(0.0, 0.0), bounds=bounds)
    ys, xs = band["band"][0]
    assert ys.size > 0
    assert ov.push_band("USB0", band) == ys.size                 # the module's band dictionary as it is
    g = ov.effective(h, FULL)
    np.testing.assert_array_equal(g[0, ys, xs], h[0, ys, xs] * F3)
    assert [c[1].size for c in ov.band_cells()] == [ys.size]


@pytest.mark.skipif(os.environ.get("GPUROUTER_TEST_GPU") != "1",
                    reason="opt-in, it initializes CuPy: GPUROUTER_TEST_GPU=1")
def test_cupy_grids_give_the_numpy_results():
    """The same overlays on CuPy arrays give the NumPy results bit for bit.

    Opt-in (it takes the GPU); run it on the company machine after 18:00 with
    ``GPUROUTER_TEST_GPU=1``.  The G0' run never gets here: with no field and no band placed
    the overlay returns ``history_dev`` itself and no device code of this module runs.
    """
    cp = pytest.importorskip("cupy")
    shape = (3, 40, 50)
    h = _history(*shape)
    field = {"ring": {0: (np.array([3, 3, 20]), np.array([4, 5, 7])), 2: (np.array([30]), np.array([31]))},
             "mult_ring": 0.6, "mult_other": 1.3}
    bands = {"a": [(0, [3, 4, 5], [4, 5, 6]), (2, [30, 31], [31, 32])], "b": [(0, [5, 6], [6, 7]), (1, [10], [11])]}
    roi = (2, 2, 22, 32)                                         # columns 2..22, rows 2..32
    on_roi = (slice(None), slice(2, 33), slice(2, 23))

    def snap(g):
        """A host copy taken now: every call returns the one scratch grid, reused by the next call."""
        return g.get() if hasattr(g, "get") else np.array(g)

    def scenarios(ov, hist):
        """Six overlays in a row, on whatever array library ``ov`` is built for."""
        out = {"field, ROI": snap(ov.solve_history(hist, roi, field))}
        for key, cells in bands.items():
            ov.push_band(key, cells)
        out["field and bands, ROI"] = snap(ov.solve_history(hist, roi, field))
        out["field and bands, board"] = snap(ov.solve_history(hist, FULL, field))
        out["bands only, board"] = snap(ov.batch_history(hist))
        out["pair a not paying"] = snap(ov.effective(hist, FULL, exclude_pair="a"))
        ov.release_band("a")
        out["band b only, board"] = snap(ov.batch_history(hist))
        ov.release_band("b")
        return out

    want = scenarios(_overlay(h), h)
    dev = hov.CostOverlay(cp, shape)
    hd = cp.asarray(h)
    assert isinstance(hd, cp.ndarray)
    assert dev.solve_history(hd, FULL) is hd and dev.batch_history(hd) is hd   # no band placed yet
    got = scenarios(dev, hd)
    for name in ("field, ROI", "field and bands, ROI"):
        np.testing.assert_array_equal(got[name][on_roi], want[name][on_roi])   # a ROI call defines its block
    for name in ("field and bands, board", "bands only, board", "pair a not paying", "band b only, board"):
        np.testing.assert_array_equal(got[name], want[name])                   # bit for bit
    for key, cells in bands.items():
        dev.push_band(key, cells)
    assert isinstance(dev.effective(hd, FULL), cp.ndarray)
    assert dev.stats()["band_cells"] == 7 and int(dev._count.sum()) == 8       # 5 + 3 cells, one shared
    # index arrays that already live on the device are fetched for the bookkeeping
    for key in bands:
        dev.release_band(key)
    dev.push_band("a", [(0, cp.asarray([3, 4, 5]), cp.asarray([4, 5, 6])),
                        (2, cp.asarray([30, 31]), cp.asarray([31, 32]))])
    dev.push_band("b", bands["b"])
    on_device = dict(field, ring={li: (cp.asarray(ys), cp.asarray(xs)) for li, (ys, xs) in field["ring"].items()})
    np.testing.assert_array_equal(snap(dev.solve_history(hd, FULL, on_device)), want["field and bands, board"])
    np.testing.assert_array_equal(snap(dev.effective(hd, FULL)), want["bands only, board"])
    np.testing.assert_array_equal(snap(dev.effective(hd, FULL, exclude_pair="a")), want["pair a not paying"])
    np.testing.assert_array_equal(snap(hd), h)                       # history is not written on the device either
    assert hov.clamp_roi(roi, 50, 40) == roi


# ===========================================================================
# the pathfinder hooks, end to end
# ===========================================================================
def _pad(b, pid, comp, pin, net, x, y, size=24.0):
    geom = box(x - 0.5 * size, y - 0.5 * size, x + 0.5 * size, y + 0.5 * size)
    b.pads.append(Pad(pad_id=pid, ref=f"{comp}.{pin}", component=comp, pin_number=str(pin),
                      net=net, x=x, y=y, layers=(0,), shape_geom=geom))
    if net:
        b.nets.setdefault(net, []).append(pid)


def _board(tier=False):
    """520 x 300 mil, 4 layers, four two-pad nets -- small enough for the NumPy wavefront twin.

    ``tier=True``: ``CLK_A`` is a tier-1 net (the ``CLK`` token) and a GND pour on layer 1 is
    its reference plane, so its layer costs differ from the global ones; every ordinary task
    routed after it inherits them unless ``GPUROUTER_FIX_TIER_PENALTY_RESTORE`` is on.
    """
    rules = GlobalDesignRules(
        clearance_pad_track=4.0, clearance_track_track=4.0, clearance_via_track=4.0,
        clearance_via_via=4.0, clearance_hole_track=7.0, clearance_hole_hole=12.0,
        clearance_keepout=8.0, clearance_copper_edge=10.0, track_width_default=10.0,
        track_width_min=5.0, power_width_default=20.0, via_diameter_default=12.0,
        via_drill_default=6.0,
    )
    b = BoardIR(name="pkgB_step1", outline=box(0.0, 0.0, 520.0, 300.0),
                layers=build_standard_stackup(4), rules=rules)
    first = "CLK_A" if tier else "GND"
    for pid, (x, y, net) in enumerate((
            (60.0, 40.0, first), (200.0, 40.0, first),
            (60.0, 260.0, "SIG_A"), (200.0, 260.0, "SIG_A"),
            (330.0, 40.0, "SIG_B"), (470.0, 40.0, "SIG_B"),
            (330.0, 260.0, "VCC_3V3"), (470.0, 260.0, "VCC_3V3"))):
        _pad(b, pid, "R%d" % (pid + 1), 1, net, x, y, 36.0 if net in ("GND", "VCC_3V3") else 24.0)
    if tier:
        b.pour_regions.append(PourRegion(net="GND", layer=1, geom=box(0.0, 0.0, 520.0, 300.0),
                                         area_mil2=520.0 * 300.0, coverage_ratio=0.95))
    return b


def _constraints(b):
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    return cs


def _profile(values):
    return tuple(round(float(v), 6) for v in np.asarray(values))


class _RecordingOverlay(hov.CostOverlay):
    made = []

    def __init__(self, xp, shape):
        super().__init__(xp, shape)
        _RecordingOverlay.made.append(self)


def _install_spy(mp, spy, grid_net):
    """Record what the solver is given: every layer-cost change and every solve's grid and costs."""
    cls = pf.FusedWavefrontSolver
    orig_set, orig_route, orig_batch = (cls.set_layer_penalties, cls.route_resident_gpu,
                                        cls.route_batch_resident_gpu)
    tier1 = spy["tier1_nets"]

    def set_layer_penalties(self, h, v):
        spy["solver"] = self
        spy["set"].append((_profile(h), _profile(v)))
        return orig_set(self, h, v)

    def route_resident_gpu(self, *args, **kw):
        assert not args, "the pathfinder calls the solver with keyword arguments"
        src = kw["sources_arr_dev"]
        net = grid_net.get((int(src[0, 1]), int(src[0, 2])))
        ev = {"net": net, "tier1": net in tier1, "h": _profile(self.h_pen), "v": _profile(self.v_pen),
              "hist": kw["history_dev"]}
        spy["solver"] = self
        spy["route"].append(ev)
        if spy["refuse"] is not None and spy["refuse"](ev) is False:
            return None                                       # this solve finds no path
        return orig_route(self, **kw)

    def route_batch_resident_gpu(self, specs, *args, **kw):
        spy["solver"] = self
        spy["batch"].append([s["history_dev"] for s in specs])
        return orig_batch(self, specs, *args, **kw)

    mp.setattr(cls, "set_layer_penalties", set_layer_penalties)
    mp.setattr(cls, "route_resident_gpu", route_resident_gpu)
    mp.setattr(cls, "route_batch_resident_gpu", route_batch_resident_gpu)
    mp.setattr(hov, "CostOverlay", _RecordingOverlay)


class _Run:
    def __init__(self, result, spy, error):
        self.tracks, self.vias, self.unrouted, self.stats = result if result is not None else 4 * (None,)
        self.spy, self.error = spy, error


def _route(board, module=pf, env=None, batch="0", spy=False, refuse=None, raises=None):
    """One production ``run_pathfinder_routing`` on the NumPy twin of the wavefront kernel.

    ``spy``: record what the solver was given.  ``refuse``: called with each serial solve's
    record; returning ``False`` makes that solve find no path.  ``raises``: the exception the
    run is expected to die with (it is caught and kept in ``Run.error``).
    """
    cs = _constraints(board)
    ctx = ComputeContext(prefer_gpu=False)
    x0, y0, _x1, _y1 = board.bounds
    fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
    rep = plan_plane_access(board, cs, fan)
    net_of_pid = {p.pad_id: p.net for p in board.pads}
    sfield = pf.ExactStaticField(board, fan, ctx, 2.0)
    grid_net = {sfield.xy_to_grid(a.x, a.y): net_of_pid[pid] for pid, a in fan.anchors.items()
                if net_of_pid.get(pid)}
    record = {"set": [], "route": [], "batch": [], "solver": None, "refuse": refuse,
              "tier1_nets": {n for n, nc in cs.per_net.items() if nc.si_tier == 1}}
    result, error = None, None
    _RecordingOverlay.made = []
    mp = pytest.MonkeyPatch()
    try:
        for key, value in (env or {}).items():
            mp.setenv(key, value)
        mp.setenv("GPUROUTER_BATCH_ROUTE", batch)
        if spy:
            _install_spy(mp, record, grid_net)
        try:
            result = module.run_pathfinder_routing(
                board=board, constraints=cs, fanout=fan, ctx=ctx, license_policy=DevUnrestrictedPolicy(),
                bus=PluginBus(), pitch_mil=2.0, via_cost=38.0, max_iters=6, strict_legalize=True,
                plane_pad_ids=rep.plane_pad_ids,
            )
        except Exception as exc:                                 # noqa: BLE001 - kept for the test
            if raises is None or not isinstance(exc, raises):
                raise
            error = exc
    finally:
        record["overlays"] = list(_RecordingOverlay.made)
        mp.undo()
    return _Run(result, record, error)


def _segs(tracks, vias):
    return [(s.net, s.layer, tuple(s.pts), round(s.width, 4), s.source_tag) for s in tracks] + \
           [("VIA", v.x, v.y, v.start_layer, v.end_layer) for v in vias]


def _stable(obj):
    """Statistics without their timing, and without ``hr_route``: package B adds that block only
    when one of its switches is on (wiring step 2), so an on-run and an off-run differ in it."""
    if isinstance(obj, dict):
        return {k: _stable(v) for k, v in sorted(obj.items())
                if k != "sec" and not k.endswith("_sec") and not k.startswith("cupy_")
                and k not in ("hr_route", "human_route", "conflicts_remaining", "hotspots", "iters_run", "probe_timed_out", "skipped_manual_pairs")}
    if isinstance(obj, (list, tuple)):
        return [_stable(v) for v in obj]
    return obj


def _same_run(a, b):
    assert _segs(a.tracks, a.vias) == _segs(b.tracks, b.vias)
    assert a.unrouted == b.unrouted
    assert _stable(a.stats) == _stable(b.stats)


def _load_pre_step1():
    if not PRE_STEP1.exists():
        return None
    name = "gpurouter.engine._pathfinder_before_pkgB_step01"
    spec = importlib.util.spec_from_file_location(name, PRE_STEP1)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_OFF_RUNS = {}


def _off_run(board_kind, batch="0"):
    """The switches-off run of a board, routed once per (board, batch route) and reused."""
    key = (board_kind, batch)
    if key not in _OFF_RUNS:
        _OFF_RUNS[key] = _route(_board(board_kind), batch=batch)
    return _OFF_RUNS[key]


def test_boards_and_their_defaults():
    plain, tier = _board(), _board(tier=True)
    assert sorted(plain.nets) == ["GND", "SIG_A", "SIG_B", "VCC_3V3"] and plain.pour_regions == []
    cs = _constraints(tier)
    assert cs.per_net["CLK_A"].si_tier == 1 and cs.per_net["CLK_A"].priority > cs.per_net["SIG_A"].priority
    assert cs.per_net["CLK_A"].reference_plane_layer == 1      # the pour on layer 1
    assert cs.per_net["SIG_A"].si_tier == 3 and cs.per_net["VCC_3V3"].si_tier == 2
    for kind in (False, True):
        r = _off_run(kind)
        assert r.unrouted == [] and r.stats["total_tasks"] == 4
        assert "hr_route" not in r.stats                            # no switch on: no statistics block


@pytest.mark.parametrize("tier", [False, True])
def test_switches_off_is_the_pre_step1_pathfinder(tier):
    old = _load_pre_step1()
    if old is None:
        pytest.skip("pre-step-1 pathfinder copy not present: %s" % PRE_STEP1)
    assert old is not pf and getattr(old, "_pb_hov", None) is None
    new = _route(_board(tier), spy=True)
    before = _route(_board(tier), module=old, spy=True)
    assert new.spy["overlays"] == [] and before.spy["overlays"] == []   # no overlay object at all
    _same_run(new, before)
    assert new.spy["set"] == before.spy["set"]                          # same layer-cost calls, leak included
    assert [(e["net"], e["h"], e["v"]) for e in new.spy["route"]] == \
           [(e["net"], e["h"], e["v"]) for e in before.spy["route"]]
    assert new.spy["batch"] == before.spy["batch"] == []
    assert new.spy["route"] and all(e["net"] is not None for e in new.spy["route"])   # every solve is identified
    if tier:
        assert new.spy["set"][0] != new.spy["set"][1]


@pytest.mark.parametrize("batch", ["0", "1"])
def test_hr_switches_on_is_byte_for_byte_the_off_run(batch):
    on = _route(_board(), batch=batch, spy=True, env={name: "1" for name in HR_SWITCHES})
    _same_run(on, _off_run(False, batch))
    # one overlay object for the run; nothing was ever allocated in it
    assert len(on.spy["overlays"]) == 1 and on.spy["overlays"][0].stats() == EMPTY_STATS
    # every solve -- the serial ones and every spec of a batch launch -- received one and the
    # same grid object: history_dev itself, not a copy of it
    hists = [e["hist"] for e in on.spy["route"]] + [h for specs in on.spy["batch"] for h in specs]
    assert hists and all(h is hists[0] for h in hists)
    assert all(e["net"] is not None for e in on.spy["route"])
    if batch == "1":
        assert any(len(specs) >= 2 for specs in on.spy["batch"])   # a real batch was launched
    else:
        assert on.spy["batch"] == []


@pytest.mark.parametrize("values", [("0", "0", "0"), ("", "true", "2")])
def test_only_the_literal_one_switches_on(values):
    on = _route(_board(), spy=True, env=dict(zip(HR_SWITCHES, values)))
    _same_run(on, _off_run(False))
    assert on.spy["overlays"] == []                                   # no overlay object was even made


# ===========================================================================
# GPUROUTER_FIX_TIER_PENALTY_RESTORE
# ===========================================================================
def _tier_run(env=None, refuse=None, raises=None):
    run = _route(_board(tier=True), spy=True, env=env, refuse=refuse, raises=raises)
    assert run.spy["tier1_nets"] == {"CLK_A"}
    assert len(run.spy["set"]) >= 2 and run.spy["set"][0] != run.spy["set"][1]   # global, then tier-1
    return run.spy


def _split(spy):
    """(solves of ordinary nets run under the tier-1 costs, global costs, tier-1 costs)."""
    global_costs, tier_costs = spy["set"][0], spy["set"][1]
    leaked = [e for e in spy["route"] if not e["tier1"] and (e["h"], e["v"]) == tier_costs]
    return leaked, global_costs, tier_costs


def test_tier_penalty_leaks_with_the_fix_off():
    """The behaviour every reference run so far was produced with."""
    spy = _tier_run()
    leaked, global_costs, tier_costs = _split(spy)
    assert spy["route"] and any(e["tier1"] for e in spy["route"]) and any(not e["tier1"] for e in spy["route"])
    assert all((e["h"], e["v"]) == tier_costs for e in spy["route"] if e["tier1"])
    assert leaked, "an ordinary task routed after the tier-1 task inherited its layer costs"
    assert set(spy["set"]) == {global_costs, tier_costs}              # the global costs never came back
    assert (_profile(spy["solver"].h_pen), _profile(spy["solver"].v_pen)) == tier_costs


def test_tier_penalty_ends_with_the_task_when_the_fix_is_on():
    spy = _tier_run(env={FIX_SWITCH: "1"})
    leaked, global_costs, tier_costs = _split(spy)
    assert spy["route"] and any(e["tier1"] for e in spy["route"]) and any(not e["tier1"] for e in spy["route"])
    assert leaked == []
    for e in spy["route"]:
        assert (e["h"], e["v"]) == (tier_costs if e["tier1"] else global_costs), e
    sets = spy["set"]
    assert sets[1::2] == [tier_costs] * len(sets[1::2])                # each tier-1 task sets them ...
    assert sets[2::2] == [global_costs] * len(sets[2::2])              # ... and the global costs follow
    assert len(sets) % 2 == 1
    assert (_profile(spy["solver"].h_pen), _profile(spy["solver"].v_pen)) == global_costs


@pytest.mark.parametrize("value", ["0", "true"])
def test_fix_switch_reads_only_the_literal_one(value):
    leaked, _global, _tier = _split(_tier_run(env={FIX_SWITCH: value}))
    assert leaked


def _explode_on_tier(ev):
    if ev["tier1"]:
        raise RuntimeError("solver exploded")


def _costs(spy):
    return _profile(spy["solver"].h_pen), _profile(spy["solver"].v_pen)


def test_the_costs_are_restored_even_when_the_solver_raises():
    off = _tier_run(refuse=_explode_on_tier, raises=RuntimeError)
    on = _tier_run(env={FIX_SWITCH: "1"}, refuse=_explode_on_tier, raises=RuntimeError)
    assert off["set"] == on["set"][:2] and len(off["set"]) == 2      # global, tier-1, then the crash
    assert on["set"][2:] == [on["set"][0]]                           # on: the finally restored before it spread
    assert _costs(off) == off["set"][1]                              # off: the tier-1 costs stay behind
    assert _costs(on) == on["set"][0]                                # on: the global ones are back


def test_the_costs_are_restored_when_the_tier_task_is_unroutable():
    """``return False`` inside the ``try``: the tier-1 task never routes, the others still do."""
    never = lambda ev: False if ev["tier1"] else None                 # noqa: E731
    off, on = _tier_run(refuse=never), _tier_run(env={FIX_SWITCH: "1"}, refuse=never)
    for spy in (off, on):
        assert any(e["tier1"] for e in spy["route"]) and any(not e["tier1"] for e in spy["route"])
    assert _split(off)[0]
    assert _split(on)[0] == []


# --- the probe's method: the verbatim source blocks on a recording fake solver --------------
GLOBAL = (1.0, 1.0, 1.0, 1.0)
TIER = (0.82, 0.82, 0.82, 2.0)        # reference plane 1, split penalty 30, four layers


class _FakeSolver:
    """Records ``set_layer_penalties`` calls and holds the current layer costs (tier_penalty_probe.md)."""

    def __init__(self):
        self.calls = []
        self.h, self.v = GLOBAL, GLOBAL

    def set_layer_penalties(self, h, v):
        self.calls.append((tuple(h), tuple(v)))
        self.h, self.v = tuple(h), tuple(v)


class _FakeNet:
    def __init__(self, tier, ref_plane=-1, split_pen=0.0):
        self.si_tier, self.reference_plane_layer, self.split_crossing_penalty = tier, ref_plane, split_pen


class _FakeField:
    nl = 4


def _fix_blocks():
    """The tier-1 block, the flag and the restore statement, verbatim, and where they sit."""
    src = PF_SOURCE.read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "_route_single_task")
    tiers = [n for n in ast.walk(fn) if isinstance(n, ast.If)
             and ast.unparse(n.test) == "nc_task is not None and nc_task.si_tier == 1"]
    assert len(tiers) == 1
    tier = tiers[0]
    guard = tier.body[-1]
    assert isinstance(guard, ast.If) and ast.unparse(guard.test) == "_pb_fix_tier_restore"
    flag_on = guard.body[0]
    assert ast.unparse(tier.body[-2]) == "solver.set_layer_penalties(task_h, task_v)"
    flags = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
             and [ast.unparse(t) for t in n.targets] == ["_pb_tier_set"]]
    assert sorted(ast.unparse(f.value) for f in flags) == ["False", "True"] and flag_on in flags
    flag_off = next(f for f in flags if f is not flag_on)
    trys = [n for n in fn.body if isinstance(n, ast.Try)]
    assert len(trys) == 1 and trys[0].finalbody and tier in trys[0].body
    assert flag_off.lineno < trys[0].lineno                     # bound before the try: always readable
    restores = [n for n in trys[0].finalbody if isinstance(n, ast.If) and ast.unparse(n.test) == "_pb_tier_set"]
    assert len(restores) == 1 and trys[0].finalbody[0] is restores[0]   # first in the finally
    assert ast.unparse(restores[0].body[0]) == "solver.set_layer_penalties(h_mults, v_mults)"
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "set_layer_penalties"]
    # 2026-12-22 收口: HR_BUNDLE's built-in same-layer feature adds two more calls
    # (set the group's preferred layer / restore the global costs after each member).
    # The tier-1 set and its restore must still be the first and the last ones.
    assert len(calls) == 4
    assert min(c.lineno for c in calls) == tier.body[-2].lineno
    lines = src.splitlines()

    def block(node):
        return textwrap.dedent("\n".join(lines[node.lineno - 1:node.end_lineno]))

    return block(flag_off), block(tier), block(restores[0])


@pytest.mark.parametrize("outcome", ["routed", "unroutable", "raises"])
@pytest.mark.parametrize("fix", [False, True])
def test_verbatim_blocks_on_a_recording_fake_solver(fix, outcome):
    flag_off, tier, restore = _fix_blocks()
    assert flag_off == "_pb_tier_set = False"
    assert restore == "if _pb_tier_set:\n    solver.set_layer_penalties(h_mults, v_mults)"
    assert "if _pb_fix_tier_restore:\n        _pb_tier_set = True" in tier
    code = "\n".join([
        "def _task(solver, nc_task, h_mults, v_mults, sfield, _pb_fix_tier_restore, outcome):",
        textwrap.indent(flag_off, "    "),
        "    try:",
        textwrap.indent(tier, "        "),
        "        if outcome == 'raises':",
        "            raise RuntimeError('route failed')",
        "        return outcome != 'unroutable'",
        "    finally:",
        textwrap.indent(restore, "        "),
    ])
    ns = {}
    exec(compile(code, "<pathfinder _route_single_task, verbatim blocks>", "exec"), ns)
    task = ns["_task"]

    def run(net):
        solver = _FakeSolver()
        with pytest.raises(RuntimeError) if outcome == "raises" else _nothing():
            assert task(solver, net, GLOBAL, GLOBAL, _FakeField(), fix, outcome) == (outcome == "routed")
        return solver

    solver = run(_FakeNet(1, 1, 30.0))
    if fix:
        assert solver.calls == [(TIER, TIER), (GLOBAL, GLOBAL)]       # set, then put back
        assert solver.h == GLOBAL and solver.v == GLOBAL
    else:
        assert solver.calls == [(TIER, TIER)]                          # set and left there
        assert solver.h == TIER and solver.v == TIER                  # the leak, as before
    solver = run(_FakeNet(3))
    assert solver.calls == [] and solver.h == GLOBAL and solver.v == GLOBAL   # an ordinary task changes nothing


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
