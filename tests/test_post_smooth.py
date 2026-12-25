"""S3-1 · post_smooth unit tests: shorter traces, fewer vias, zero DRC regression."""
from __future__ import annotations

import math
import os
import sys

import pytest
from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, ViaInst, build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine.post_smooth import SmoothConfig, smooth_route  # noqa: E402


def _board(num_layers: int = 2) -> BoardIR:
    b = BoardIR(
        name="smooth_test",
        outline=Polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000)]),
        layers=build_standard_stackup(num_layers),
        rules=GlobalDesignRules(),
    )
    return b


def _pad(pid: int, x: float, y: float, layers, net: str) -> Pad:
    return Pad(
        pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
        x=x, y=y, layers=tuple(layers),
        shape_geom=Point(x, y).buffer(20.0, quad_segs=12),
    )


def test_staircase_becomes_shorter_and_stays_zero_drc() -> None:
    b = _board()
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 900, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    # Orthogonal staircase: 100,500 -> 100,600 -> 300,600 -> 300,500 -> 900,500
    tracks = [TrackSeg("N1", 0, ((100, 500), (100, 600), (300, 600), (300, 500), (900, 500)), 10.0)]
    res = RouteResult("smooth_test", tracks=tracks)

    before = check_board_drc(b, res)
    assert before.counts.get("Clearance Error", 0) == 0
    assert before.sub_counts.get("Dangling Copper", 0) == 0

    out, rep = smooth_route(b, res)
    assert rep.applied and not rep.reverted, rep.reason
    assert rep.shortcuts + rep.miters > 0
    assert out.tracks[0].length_mil < tracks[0].length_mil - 1.0
    assert rep.length_reduction_pct > 0.0

    after = check_board_drc(b, out)
    assert after.counts.get("Clearance Error", 0) == 0
    assert after.sub_counts.get("Dangling Copper", 0) == 0
    assert after.sub_counts.get("Unconnected Pin", 0) == 0
    assert res.tracks[0].pts == ((100, 500), (100, 600), (300, 600), (300, 500), (900, 500)), "input must be immutable"


def test_illegal_shortcut_is_rejected() -> None:
    """A foreign-net copper block in the shortcut corridor forbids the edit."""
    b = _board()
    b.pads = [
        _pad(1, 100, 500, (0,), "N1"), _pad(2, 300, 600, (0,), "N1"),
        _pad(3, 200, 550, (0,), "N2"),
    ]
    b.nets = {"N1": [0, 1], "N2": [2]}
    tracks = [
        TrackSeg("N1", 0, ((100, 500), (100, 600), (300, 600)), 10.0),
        TrackSeg("N2", 0, ((200, 550), (230, 550)), 10.0),
    ]
    res = RouteResult("smooth_test", tracks=tracks)
    out, rep = smooth_route(b, res)
    # The direct chord across the foreign net is forbidden; a small legal miter
    # of the same corner is fine.
    # The direct chord across the foreign net is forbidden: the corner must
    # survive as a miter (extra vertices) rather than becoming one straight cut.
    assert len(out.tracks[0].pts) >= 3
    report = check_board_drc(b, out)
    assert report.counts.get("Clearance Error", 0) == 0


def test_redundant_via_pair_is_removed() -> None:
    """A -> B -> A loop collapses onto A with both vias deleted."""
    b = _board(2)
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 900, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    tracks = [
        TrackSeg("N1", 0, ((100, 500), (300, 500)), 10.0),
        TrackSeg("N1", 1, ((300, 500), (500, 500)), 10.0),
        TrackSeg("N1", 0, ((500, 500), (900, 500)), 10.0),
    ]
    vias = [
        ViaInst("N1", 300, 500, 24.02, 12.01, 0, 1),
        ViaInst("N1", 500, 500, 24.02, 12.01, 0, 1),
    ]
    res = RouteResult("smooth_test", tracks=tracks, vias=vias)
    before = check_board_drc(b, res)
    assert before.counts.get("Clearance Error", 0) == 0

    out, rep = smooth_route(b, res)
    assert rep.applied and not rep.reverted, rep.reason
    assert rep.vias_removed == 2
    assert len(out.vias) == 0
    after = check_board_drc(b, out)
    assert after.counts.get("Clearance Error", 0) == 0
    assert after.sub_counts.get("Dangling Copper", 0) == 0
    assert after.sub_counts.get("Unconnected Pin", 0) == 0


def test_disabled_mode_is_a_noop() -> None:
    b = _board()
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 900, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    tracks = [TrackSeg("N1", 0, ((100, 500), (100, 600), (300, 600), (300, 500), (900, 500)), 10.0)]
    res = RouteResult("smooth_test", tracks=tracks)
    out, rep = smooth_route(b, res, SmoothConfig(enabled=False))
    assert not rep.applied
    assert out.tracks == res.tracks


def test_final_legalizer_removes_keepout_violation() -> None:
    from shapely.geometry import box
    from gpurouter.core.ir import Keepout
    from gpurouter.engine.post_smooth import enforce_zero_clearance

    b = _board()
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 900, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    b.keepouts = [Keepout(layers=(0,), geom=box(400, 480, 430, 520), net="")]
    seg = TrackSeg("N1", 0, ((100, 500), (900, 500)), 10.0)
    res = RouteResult("smooth_test", tracks=[seg])
    before = check_board_drc(b, res)
    assert before.counts.get("Clearance Error", 0) > 0

    out, stat = enforce_zero_clearance(b, res)
    after = check_board_drc(b, out)
    assert after.counts.get("Clearance Error", 0) == 0
    assert after.sub_counts.get("Dangling Copper", 0) == 0
    assert stat["tracks_removed"] >= 1
