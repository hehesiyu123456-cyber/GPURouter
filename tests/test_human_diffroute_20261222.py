"""human_diffroute — routing-time differential-pair length equalisation prototype (pure CPU).

Covers: main-line lengths with pad-escape stubs excluded, the tolerance floor, the
short-branch selection, the brake-strip geometry (cells really lie across the straight
within the strip width, one cell thick along), the ``within-tolerance`` / ``hopeless`` /
``no-main-line`` reasons, determinism, and "no cupy / pathfinder import at module import".
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_MOD_PATH = _HERE.parents[0] / "gpurouter" / "engine" / "human_diffroute.py"


def _load():
    spec = importlib.util.spec_from_file_location("human_diffroute_under_test", _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hdr = _load()

PITCH = 2.0
ORIGIN = (0.0, 0.0)
BOUNDS = (300, 300)


class _Seg:
    def __init__(self, layer, pts, width=5.8):
        self.layer = layer
        self.pts = tuple(tuple(p) for p in pts)
        self.width = width


class _Task:
    def __init__(self, net, tracks=()):
        self.net = net
        self.tracks = list(tracks)


def _pad(net, x, y):
    class _P:
        pass
    p = _P()
    p.net, p.x, p.y = net, x, y
    return p


# ---------------------------------------------------------------------------
def test_module_import_is_cpu_only():
    src = _MOD_PATH.read_text(encoding="utf-8")
    for bad in ("import cupy", "import torch", "from cupy", "from torch",
                "import pathfinder", "from .pathfinder", "from ..gpu"):
        assert bad not in src, bad
    before = set(sys.modules)
    _load()
    added = set(sys.modules) - before
    assert not any(m.split(".")[0] in ("cupy", "torch") for m in added), added
    assert not any("pathfinder" in m or m.startswith("gpurouter.gpu") for m in added), added


def test_main_line_length_excludes_pad_escape_stubs():
    # P: a 100 mil main line + a 20 mil stub touching its pad; N: a 60 mil main line.
    p = _Task("DP", [_Seg(0, [(0.0, 0.0), (20.0, 0.0)]),
                     _Seg(0, [(20.0, 0.0), (120.0, 0.0)])])
    n = _Task("DN", [_Seg(0, [(0.0, 10.0), (60.0, 10.0)])])
    pads = [_pad("DP", 0.0, 0.0), _pad("DN", 0.0, 10.0)]
    g = hdr.pair_length_gap(p, n, tolerance_mil=5.0, pads=pads)
    assert g["p_len_mil"] == pytest.approx(100.0)
    assert g["n_len_mil"] == pytest.approx(60.0)
    assert g["skew_mil"] == pytest.approx(40.0)
    assert g["short"] == "N" and g["need_add_mil"] == pytest.approx(35.0)
    # without pads no track is a stub -> total lengths
    g2 = hdr.pair_length_gap(p, n, tolerance_mil=5.0, pads=None)
    assert g2["p_len_mil"] == pytest.approx(120.0)
    assert g2["short"] == "N" and g2["need_add_mil"] == pytest.approx(55.0)


def test_tolerance_floor_is_one_mil():
    p = _Task("DP", [_Seg(0, [(0.0, 0.0), (50.0, 0.0)])])
    n = _Task("DN", [_Seg(0, [(0.0, 10.0), (50.3, 10.0)])])
    g = hdr.pair_length_gap(p, n, tolerance_mil=0.0)
    assert g["tolerance_mil"] == 1.0
    assert g["skew_mil"] == pytest.approx(0.3)
    assert g["short"] is None and g["need_add_mil"] == 0.0


def test_within_tolerance_and_no_main_line_reasons():
    p = _Task("DP", [_Seg(0, [(0.0, 0.0), (50.0, 0.0)])])
    n = _Task("DN", [_Seg(0, [(0.0, 10.0), (51.0, 10.0)])])
    r = hdr.equalize_plan(p, n, PITCH, tolerance_mil=5.0, bounds=BOUNDS)
    assert r["reason"] == "within-tolerance" and r["field"] is None
    # both branches are pad-escape stubs only -> no main line
    pads = [_pad("DP", 0.0, 0.0), _pad("DN", 0.0, 10.0)]
    p2 = _Task("DP", [_Seg(0, [(0.0, 0.0), (20.0, 0.0)])])
    n2 = _Task("DN", [_Seg(0, [(0.0, 10.0), (25.0, 10.0)])])
    r2 = hdr.equalize_plan(p2, n2, PITCH, tolerance_mil=5.0, pads=pads, bounds=BOUNDS)
    assert r2["reason"] == "no-main-line" and r2["field"] is None


def test_hopeless_when_need_exceeds_pair_cap():
    p = _Task("DP", [_Seg(0, [(0.0, 0.0), (2000.0, 0.0)])])
    n = _Task("DN", [_Seg(0, [(0.0, 10.0), (100.0, 10.0)])])
    r = hdr.equalize_plan(p, n, PITCH, tolerance_mil=5.0, bounds=BOUNDS)
    assert r["reason"] == "hopeless" and r["field"] is None
    assert r["need_add_mil"] == pytest.approx(1900.0 - 5.0)


def test_brake_strip_lies_across_the_longest_straight():
    p = _Task("DP", [_Seg(0, [(0.0, 0.0), (200.0, 0.0)])])
    n = _Task("DN", [_Seg(0, [(0.0, 10.0), (100.0, 10.0)])])
    r = hdr.equalize_plan(p, n, PITCH, tolerance_mil=5.0, bounds=BOUNDS)
    assert r["reason"] == "ok" and r["short_task"] == "N"
    f = r["field"]
    assert f["mult_ring"] == hdr.BRAKE_MULT > 1.0 and f["mult_other"] == 1.0
    assert list(f["ring"]) == [0]
    ys, xs = f["ring"][0]
    assert ys.dtype == np.int32 and xs.dtype == np.int32
    # N's longest straight runs x=0..100 at y=10, midpoint (50, 10); the strip is across it:
    # cells lie on the cell column x=50 (within half a pitch) and spread in y by half width.
    px = ORIGIN[0] + xs * PITCH
    py = ORIGIN[1] + ys * PITCH
    assert np.all(np.abs(px - 50.0) <= 0.5 * PITCH + 1e-6)
    half = min(hdr.BRAKE_MAX_WIDTH_MIL, (95.0 - 5.0) / 2.0)
    assert np.all(np.abs(py - 10.0) <= half + 1e-6)
    assert f["half_width_mil"] == pytest.approx(half)
    # one cell thick along the straight
    assert len(set(np.round(px, 3).tolist())) <= 2


def test_brake_field_is_deterministic_and_clipped_to_bounds():
    t = _Task("DN", [_Seg(0, [(0.0, 0.0), (100.0, 0.0)])])
    a = hdr.brake_field(t, 20.0, PITCH, origin=ORIGIN, bounds=BOUNDS)
    b = hdr.brake_field(t, 20.0, PITCH, origin=ORIGIN, bounds=BOUNDS)
    assert a["mult_ring"] == b["mult_ring"] and list(a["ring"]) == list(b["ring"])
    assert np.array_equal(a["ring"][0][0], b["ring"][0][0])
    assert np.array_equal(a["ring"][0][1], b["ring"][0][1])
    # a narrow bound keeps every cell inside the grid
    ys, xs = a["ring"][0]
    assert ys.min() >= 0 and ys.max() < BOUNDS[1] and xs.min() >= 0 and xs.max() < BOUNDS[0]
    narrow = hdr.brake_field(t, 20.0, PITCH, origin=ORIGIN, bounds=(40, 40))
    ys2, xs2 = narrow["ring"][0]
    assert xs2.max() < 40 and ys2.max() < 40


def test_no_tracks_gives_empty_field():
    t = _Task("DN", [])
    f = hdr.brake_field(t, 10.0, PITCH)
    assert f["ring"] == {} and f["layer"] is None


def test_width_is_capped_at_max_width():
    t = _Task("DN", [_Seg(0, [(0.0, 0.0), (100.0, 0.0)])])
    f = hdr.brake_field(t, 500.0, PITCH, origin=ORIGIN, bounds=BOUNDS)
    assert f["half_width_mil"] == pytest.approx(hdr.BRAKE_MAX_WIDTH_MIL)
