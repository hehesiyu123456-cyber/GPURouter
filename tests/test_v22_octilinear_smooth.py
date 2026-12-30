"""v2.2 Wave 1A + 2A unit tests (clean-room, pure CPU).

* Wave 1A — ``GPUROUTER_V22_OCTILINEAR_SMOOTH=1``:
  angular octilinear guard in ``post_smooth`` (rejects 26.57°/63.43° knight's
  move chords), acute-turn veto, safe collinear point collapse.
* Wave 2A — ``GPUROUTER_V22_FAST_LAYER_PEN=1``:
  in-place layer penalty updates without ``free_all_blocks()``.

All new switches default OFF and only accept the literal string "1".
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine import post_smooth as ps  # noqa: E402
from gpurouter.engine.post_smooth import SmoothConfig, smooth_route  # noqa: E402
from gpurouter.gpu import kernels as km  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _board(num_layers: int = 2) -> BoardIR:
    return BoardIR(
        name="v22_octi_test",
        outline=Polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000)]),
        layers=build_standard_stackup(num_layers),
        rules=GlobalDesignRules(),
    )


def _pad(pid: int, x: float, y: float, layers, net: str) -> Pad:
    return Pad(
        pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
        x=x, y=y, layers=tuple(layers),
        shape_geom=Point(x, y).buffer(6.0, quad_segs=12),
    )


def _env_preflight():
    path = os.path.join(ROOT, "scripts", "env_preflight.py")
    spec = importlib.util.spec_from_file_location("_v22_env_preflight", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Switch parsing + registry
# ---------------------------------------------------------------------------

def test_octilinear_switch_default_off_and_literal_one(monkeypatch):
    monkeypatch.delenv(ps.ENV_FLAG_V22_OCTILINEAR, raising=False)
    assert ps._v22_octilinear_enabled() is False
    for val in ("0", "", "true", "yes", "2"):
        monkeypatch.setenv(ps.ENV_FLAG_V22_OCTILINEAR, val)
        assert ps._v22_octilinear_enabled() is False
    monkeypatch.setenv(ps.ENV_FLAG_V22_OCTILINEAR, "1")
    assert ps._v22_octilinear_enabled() is True


def test_fast_layer_pen_switch_default_off_and_literal_one(monkeypatch):
    monkeypatch.delenv(km.ENV_FLAG_V22_FAST_LAYER_PEN, raising=False)
    assert km._v22_fast_layer_pen_enabled() is False
    for val in ("0", "", "true", "yes", "2"):
        monkeypatch.setenv(km.ENV_FLAG_V22_FAST_LAYER_PEN, val)
        assert km._v22_fast_layer_pen_enabled() is False
    monkeypatch.setenv(km.ENV_FLAG_V22_FAST_LAYER_PEN, "1")
    assert km._v22_fast_layer_pen_enabled() is True


def test_env_preflight_registers_v22_switches():
    mod = _env_preflight()
    assert ps.ENV_FLAG_V22_OCTILINEAR in mod.GUARD_ENV_KEYS
    assert km.ENV_FLAG_V22_FAST_LAYER_PEN in mod.GUARD_ENV_KEYS


# ---------------------------------------------------------------------------
# Angular predicates
# ---------------------------------------------------------------------------

def test_octilinear_angle_predicate_rejects_knight_moves():
    # 26.57° / 63.43° knight's moves: legacy linear tol accepted them, angular
    # guard must reject them.
    assert ps._is_octilinear_angle((0, 0), (4, 2), 1.5) is False
    assert ps._is_octilinear_angle((0, 0), (2, 4), 1.5) is False
    assert ps._is_octilinear_angle((0, 0), (6, 2), 1.5) is False
    # True 0/45/90 degrees pass.
    assert ps._is_octilinear_angle((0, 0), (10, 0), 1.5) is True
    assert ps._is_octilinear_angle((0, 0), (10, 10), 1.5) is True
    assert ps._is_octilinear_angle((0, 0), (0, 10), 1.5) is True
    assert ps._is_octilinear_angle((5, 5), (5, 5), 1.5) is True  # degenerate


def test_axis_aligned_deg_predicate():
    assert ps._is_axis_aligned_deg((0, 0), (10, 0), 1.5) is True
    assert ps._is_axis_aligned_deg((0, 0), (0, 10), 1.5) is True
    assert ps._is_axis_aligned_deg((0, 0), (10, 10), 1.5) is False
    assert ps._is_axis_aligned_deg((0, 0), (4, 2), 1.5) is False


def test_turn_angle_deg():
    assert math.isclose(ps._turn_angle_deg((0, 0), (10, 0), (20, 0)), 0.0, abs_tol=1e-6)
    assert math.isclose(ps._turn_angle_deg((0, 0), (10, 0), (10, 10)), 90.0, abs_tol=1e-6)
    assert math.isclose(ps._turn_angle_deg((0, 0), (10, 0), (0, 0)), 180.0, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# _smooth_one_track OFF vs ON
# ---------------------------------------------------------------------------

def _knight_move_board_and_seg():
    b = _board()
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 900, 504, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    # Staircase with a 2-mil x 4-mil "knight's move" corner at (200,500)/(202,504)
    seg = TrackSeg(
        "N1", 0,
        ((100, 500), (200, 500), (202, 500), (202, 504), (900, 504)),
        10.0,
    )
    return b, seg


def test_octilinear_shortcut_rejected_when_on_and_kept_when_off(monkeypatch):
    """v2.3 P0: the 2x4 knight's move is rejected in BOTH modes.

    The old test pinned the defect (OFF accepted the 26.57° chord because the
    linear 2-mil tolerance read ``abs(dx-dy) <= 2`` as "45°").  After the P0
    fix the shortcut gate is always a strict 0/45/90 ± angle_tol_deg check,
    so neither mode may introduce a non-octilinear chord.
    """
    b, seg = _knight_move_board_and_seg()
    res = RouteResult("v22_octi_test", tracks=[seg])
    judge = ps._LocalJudge(b, res)

    for strict in (False, True):
        cfg = SmoothConfig(octilinear_strict=strict)
        out, _sc, _ = ps._smooth_one_track(seg, judge, cfg)
        for a, c in zip(out.pts[:-1], out.pts[1:]):
            assert ps._is_octilinear_angle(a, c, 1.5), (strict, a, c)
        # No duplicate zero-length vertices are left behind by the shortcut.
        for a, c in zip(out.pts[:-1], out.pts[1:]):
            assert ps._dist(a, c) > 1e-6, (strict, out.pts)


def test_octilinear_flag_wiring_through_smooth_route(monkeypatch):
    b, seg = _knight_move_board_and_seg()
    res = RouteResult("v22_octi_test", tracks=[seg])

    monkeypatch.delenv(ps.ENV_FLAG_V22_OCTILINEAR, raising=False)
    out_off, _ = smooth_route(b, res)
    monkeypatch.setenv(ps.ENV_FLAG_V22_OCTILINEAR, "1")
    out_on, _ = smooth_route(b, res)

    # ON geometry is octilinear (allowing the 0.24° near-horizontal tail, which
    # is within the 1.5° angular tolerance).
    for a, c in zip(out_on.tracks[0].pts[:-1], out_on.tracks[0].pts[1:]):
        assert ps._is_octilinear_angle(a, c, 1.5), (a, c)
    # ON never introduces a NEW non-octilinear chord vs OFF.
    bad_on = sum(
        1 for a, c in zip(out_on.tracks[0].pts[:-1], out_on.tracks[0].pts[1:])
        if not ps._is_octilinear_angle(a, c, 1.5)
    )
    bad_off = sum(
        1 for a, c in zip(out_off.tracks[0].pts[:-1], out_off.tracks[0].pts[1:])
        if not ps._is_octilinear_angle(a, c, 1.5)
    )
    assert bad_on <= bad_off


def test_true_45_degree_corner_still_shortcut_when_on():
    b = _board()
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 300, 700, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    seg = TrackSeg("N1", 0, ((100, 500), (200, 500), (300, 600), (300, 700)), 10.0)
    res = RouteResult("v22_octi_test", tracks=[seg])
    judge = ps._LocalJudge(b, res)
    cfg = SmoothConfig(octilinear_strict=True)
    out, _, _ = ps._smooth_one_track(seg, judge, cfg)
    for a, c in zip(out.pts[:-1], out.pts[1:]):
        assert ps._is_octilinear_angle(a, c, 1.5), (a, c)


def test_acute_turn_veto_blocks_shortcut():
    # (0,0)->(100,0)->(100,10)->(200,10) : shortcut (100,0)->(200,10) is 5.71° off
    # 45° so it is rejected by the angle guard; use an exact 45° chord that
    # creates an acute turn at (0,0): (0,0)->(100,0)->(100,100)->(0,100).
    b = _board()
    b.pads = [_pad(1, 0, 0, (0,), "N1"), _pad(2, 0, 100, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    seg = TrackSeg("N1", 0, ((0, 0), (100, 0), (100, 100), (0, 100)), 5.0)
    res = RouteResult("v22_octi_test", tracks=[seg])
    judge = ps._LocalJudge(b, res)
    cfg = SmoothConfig(octilinear_strict=True)
    out, _, _ = ps._smooth_one_track(seg, judge, cfg)
    # No interior turn may become acute (interior angle < 90°).
    pts = out.pts
    for i in range(1, len(pts) - 1):
        ta = ps._turn_angle_deg(pts[i - 1], pts[i], pts[i + 1])
        if ta is not None:
            assert ta <= 90.0 + cfg.angle_tol_deg, (i, ta, pts)


# ---------------------------------------------------------------------------
# _collapse_collinear_pts
# ---------------------------------------------------------------------------

def test_collapse_collinear_pts_removes_straight_midpoints():
    pts = [(0, 0), (10, 0), (20, 0), (30, 0)]
    out = ps._collapse_collinear_pts(pts)
    assert out == [(0.0, 0.0), (30.0, 0.0)]

    # 45° straight run
    pts45 = [(0, 0), (10, 10), (20, 20), (30, 30)]
    out45 = ps._collapse_collinear_pts(pts45)
    assert out45 == [(0.0, 0.0), (30.0, 30.0)]


def test_collapse_collinear_pts_keeps_corners():
    pts = [(0, 0), (10, 0), (10, 10)]
    out = ps._collapse_collinear_pts(pts)
    assert out == [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]


def test_collapse_collinear_pts_respects_protect_callback():
    pts = [(0, 0), (10, 0), (20, 0), (30, 0)]
    protected = {(10.0, 0.0)}
    out = ps._collapse_collinear_pts(pts, protect=lambda p: p in protected)
    assert (10.0, 0.0) in out
    assert (20.0, 0.0) not in out


def test_collapse_collinear_pts_keeps_bent_chain():
    pts = [(0, 0), (10, 0), (20, 1)]
    out = ps._collapse_collinear_pts(pts, tol_deg=0.5, perp_tol_mil=0.05)
    assert out == [(0.0, 0.0), (10.0, 0.0), (20.0, 1.0)]


# ---------------------------------------------------------------------------
# OFF byte-identical guard
# ---------------------------------------------------------------------------

def test_off_output_is_unchanged_by_default():
    b = _board()
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 900, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    tracks = [TrackSeg("N1", 0, ((100, 500), (100, 600), (300, 600), (300, 500), (900, 500)), 10.0)]
    res = RouteResult("v22_octi_test", tracks=tracks)

    out_default, rep = smooth_route(b, res)
    out_explicit, _ = smooth_route(b, res, SmoothConfig(octilinear_strict=False))
    assert [s.pts for s in out_default.tracks] == [s.pts for s in out_explicit.tracks]
    assert rep.applied and not rep.reverted, rep.reason

    after = check_board_drc(b, out_default)
    assert after.counts.get("Clearance Error", 0) == 0
    assert after.sub_counts.get("Dangling Copper", 0) == 0


# ---------------------------------------------------------------------------
# Wave 2A: FAST_LAYER_PEN in-place updates
# ---------------------------------------------------------------------------

class _FakeDev:
    """Minimal device-array stub supporting .shape and in-place .set()."""

    def __init__(self, arr):
        self.arr = np.array(arr, dtype=np.float32)
        self.set_calls = 0

    @property
    def shape(self):
        return self.arr.shape

    def set(self, arr):
        self.set_calls += 1
        self.arr[:] = arr


def _solver_stub(nl: int = 4):
    s = object.__new__(km.FusedWavefrontSolver)
    s.nl = nl
    s.ctx = type("Ctx", (), {"use_gpu": True, "xp": np})()
    s.h_pen = np.ones((nl,), dtype=np.float32)
    s.v_pen = np.ones((nl,), dtype=np.float32)
    s._h_pen_dev = _FakeDev(np.ones((nl,), dtype=np.float32))
    s._v_pen_dev = _FakeDev(np.ones((nl,), dtype=np.float32))
    return s


def test_fast_layer_pen_off_calls_free_all_blocks(monkeypatch):
    monkeypatch.delenv(km.ENV_FLAG_V22_FAST_LAYER_PEN, raising=False)
    calls = []

    class _Pool:
        def free_all_blocks(self):
            calls.append(1)

    class _FakeCp:
        @staticmethod
        def asarray(a):
            return _FakeDev(a)

        @staticmethod
        def get_default_memory_pool():
            return _Pool()

    monkeypatch.setattr(km, "cp", _FakeCp)
    s = _solver_stub()
    s.set_layer_penalties([1, 2, 3, 4], [1, 1, 1, 1])
    assert calls == [1]
    assert s._h_pen_dev.arr.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_fast_layer_pen_on_skips_free_all_blocks_and_same_value_upload(monkeypatch):
    monkeypatch.setenv(km.ENV_FLAG_V22_FAST_LAYER_PEN, "1")

    class _Pool:
        def free_all_blocks(self):
            raise AssertionError("free_all_blocks() must not be called when flag is on")

    class _FakeCp:
        @staticmethod
        def asarray(a):
            return _FakeDev(a)

        @staticmethod
        def get_default_memory_pool():
            return _Pool()

    monkeypatch.setattr(km, "cp", _FakeCp)
    s = _solver_stub()
    s._h_pen_host = s.h_pen.copy()
    s._v_pen_host = s.v_pen.copy()

    # Same values: no upload at all.
    s.set_layer_penalties([1, 1, 1, 1], [1, 1, 1, 1])
    assert s._h_pen_dev.set_calls == 0
    assert s._v_pen_dev.set_calls == 0

    # Changed values: one in-place update each.
    s.set_layer_penalties([1, 2, 1, 1], [1, 1, 1, 1])
    assert s._h_pen_dev.set_calls == 1
    assert s._h_pen_dev.arr.tolist() == [1.0, 2.0, 1.0, 1.0]
    assert s._v_pen_dev.set_calls == 0

    # Repeating the same call is again a no-op.
    s.set_layer_penalties([1, 2, 1, 1], [1, 1, 1, 1])
    assert s._h_pen_dev.set_calls == 1
