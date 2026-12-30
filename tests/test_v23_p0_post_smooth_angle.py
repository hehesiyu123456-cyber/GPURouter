"""v2.3 P0 · post_smooth 45°/90° angle-gate regression tests (pure CPU).

Locks the fix for the P0 defect documented in
``docs/V22_CLEANROOM_ARCHITECTURE_PLAN.md`` §1.5 Root Cause 1:

* ``SmoothConfig.angle_tol_mil`` (a 2.0 mil LINEAR distance) was used by
  ``_is_45_deg`` to accept a 2x4 "knight's move" chord (26.57° / 63.43°) as
  "45°".  On M2 that turned 166 legal shortcuts into ~101 brand-new illegal
  angle segments and dropped 45°/90° compliance from 90.91% to 73.58%.
* The fix makes the shortcut/miter gates strictly angular
  (0/45/90 ± ``angle_tol_deg``, default 0.5° = floating-point epsilon) in BOTH
  ``octilinear_strict`` modes, and stops the shortcut from re-inserting
  duplicate zero-length vertices (``pts[:i] + [p0, p2] + pts[i+1:]``).

Acceptance (owner's handoff): compliance >= 90%, ExactDRC 0/0/0.
"""
from __future__ import annotations

import math
import os
import sys

import pytest
from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine import post_smooth as ps  # noqa: E402
from gpurouter.engine.post_smooth import SmoothConfig, smooth_route  # noqa: E402


def _board() -> BoardIR:
    return BoardIR(
        name="v23_p0_smooth",
        outline=Polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000)]),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(),
    )


def _pad(pid: int, x: float, y: float, net: str) -> Pad:
    return Pad(
        pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
        x=x, y=y, layers=(0,),
        shape_geom=Point(x, y).buffer(6.0, quad_segs=12),
    )


def _compliance(track: TrackSeg) -> float:
    """45°/90° compliance over true interior corners (same rule as the ruler).

    A corner is a vertex whose turn angle deviates from a multiple of 45° by
    at most 6.0° (``benchmarks/human_likeness_eval.ANGLE_TOL_DEG``).  Returns
    1.0 when the polyline has no corners (nothing to violate).
    """
    pts = track.pts
    turns = []
    for i in range(1, len(pts) - 1):
        ta = ps._turn_angle_deg(pts[i - 1], pts[i], pts[i + 1])
        if ta is not None and ta >= 3.0:   # ignore collinear sampling points
            turns.append(ta)
    if not turns:
        return 1.0
    ok = 0
    for a in turns:
        dev = min(abs(a - k * 45.0) for k in range(0, 5))
        if dev <= 6.0:
            ok += 1
    return ok / len(turns)


# ---------------------------------------------------------------------------
# 1. Angle predicate: linear tolerance must NOT accept knight's moves
# ---------------------------------------------------------------------------

def test_strict_angle_predicate_rejects_knight_moves():
    for dx, dy in ((4, 2), (2, 4), (6, 2), (2, 6), (10, 4), (4, 10)):
        assert ps._is_octilinear_angle((0, 0), (dx, dy), 0.5) is False, (dx, dy)
    for dx, dy in ((10, 0), (0, 10), (10, 10), (10, -10), (-10, 10)):
        assert ps._is_octilinear_angle((0, 0), (dx, dy), 0.5) is True, (dx, dy)


def test_axis_aligned_deg_rejects_near_axis_off_angle():
    assert ps._is_axis_aligned_deg((0, 0), (10, 0), 0.5) is True
    assert ps._is_axis_aligned_deg((0, 0), (0, 10), 0.5) is True
    assert ps._is_axis_aligned_deg((0, 0), (10, 10), 0.5) is False
    assert ps._is_axis_aligned_deg((0, 0), (10, 1), 0.5) is False


def test_default_angle_tolerance_is_sub_degree():
    cfg = SmoothConfig()
    assert cfg.angle_tol_deg <= 0.5
    # The legacy linear field is retained only for config compatibility.
    assert hasattr(cfg, "angle_tol_mil")


# ---------------------------------------------------------------------------
# 2. Shortcut gate is strict in BOTH modes (octilinear_strict False/True)
# ---------------------------------------------------------------------------

def _knight_staircase() -> tuple[BoardIR, TrackSeg]:
    b = _board()
    b.pads = [_pad(1, 100, 500, "N1"), _pad(2, 900, 512, "N1")]
    b.nets = {"N1": [0, 1]}
    pts = (
        (100, 500), (200, 500), (202, 500), (202, 504),
        (400, 504), (404, 504), (404, 508),
        (600, 508), (602, 508), (602, 512), (900, 512),
    )
    return b, TrackSeg("N1", 0, pts, 10.0)


def test_knight_staircase_shortcut_never_emits_off_angle_chords():
    b, seg = _knight_staircase()
    res = RouteResult("v23_p0_smooth", tracks=[seg])
    judge = ps._LocalJudge(b, res)
    for strict in (False, True):
        cfg = SmoothConfig(octilinear_strict=strict)
        out, _sc, _mt = ps._smooth_one_track(seg, judge, cfg)
        for a, c in zip(out.pts[:-1], out.pts[1:]):
            assert ps._is_octilinear_angle(a, c, 0.5), (strict, a, c)
        # No zero-length duplicate vertices left by the old shortcut splice.
        for a, c in zip(out.pts[:-1], out.pts[1:]):
            assert ps._dist(a, c) > 1e-6, (strict, out.pts)


def test_smooth_route_compliance_ge_90_and_exact_drc_clean():
    b, seg = _knight_staircase()
    res = RouteResult("v23_p0_smooth", tracks=[seg])
    before = _compliance(seg)
    out, rep = smooth_route(b, res)
    assert rep.applied and not rep.reverted, rep.reason
    after = _compliance(out.tracks[0])
    assert after >= 0.90, (before, after, out.tracks[0].pts)
    assert after >= before - 1e-9, (before, after)

    drc = check_board_drc(b, out)
    assert drc.counts.get("Clearance Error", 0) == 0
    assert drc.sub_counts.get("Dangling Copper", 0) == 0
    assert drc.counts.get("Warnings", 0) == 0


def test_true_45_and_90_corners_still_shortcut():
    """The strict gate must not disable legal 45°/90° edits."""
    b = _board()
    b.pads = [_pad(1, 100, 500, "N1"), _pad(2, 500, 900, "N1")]
    b.nets = {"N1": [0, 1]}
    # 90° corner then a true 45° corner.
    seg = TrackSeg("N1", 0, ((100, 500), (300, 500), (300, 700), (500, 900)), 10.0)
    res = RouteResult("v23_p0_smooth", tracks=[seg])
    out, rep = smooth_route(b, res)
    assert rep.shortcuts + rep.miters > 0
    assert out.tracks[0].length_mil < seg.length_mil
    for a, c in zip(out.tracks[0].pts[:-1], out.tracks[0].pts[1:]):
        assert ps._is_octilinear_angle(a, c, 0.5), (a, c)
    drc = check_board_drc(b, out)
    assert drc.counts.get("Clearance Error", 0) == 0


def test_shortcut_splice_leaves_no_duplicate_vertices():
    """Regression: the old ``pts[:i] + [p0, p2] + pts[i+1:]`` duplicated p0/p2."""
    b = _board()
    b.pads = [_pad(1, 100, 500, "N1"), _pad(2, 500, 500, "N1")]
    b.nets = {"N1": [0, 1]}
    # Orthogonal U-shaped staircase: a legal shortcut across the notch.
    seg = TrackSeg("N1", 0, ((100, 500), (200, 500), (200, 600), (300, 600), (300, 500), (500, 500)), 10.0)
    res = RouteResult("v23_p0_smooth", tracks=[seg])
    out, rep = smooth_route(b, res)
    pts = out.tracks[0].pts
    for a, c in zip(pts[:-1], pts[1:]):
        assert ps._dist(a, c) > 1e-6, pts
    assert len(pts) == len(set(pts))
