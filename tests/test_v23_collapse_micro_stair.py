"""v2.3 switch: GPUROUTER_V23_COLLAPSE_MICRO_STAIR (default OFF).

Contract pinned here:

* OFF: the switch is not read; the pass returns the input result object
  unchanged and the pipeline never calls it.
* ON: a legal micro-stair run (consecutive <=2.5 mil alternating bends) is
  replaced by a straight / octilinear chord, keeping the run endpoints and
  removing the interior vertices.
* ON: a micro-stair whose chord would violate exact clearance against a
  foreign-net obstacle (track / pad / via / keepout) is NOT collapsed.
* ON: a micro-stair whose interior vertex carries another same-net branch
  (junction) is NOT collapsed.
* ON: two identical runs produce identical geometry (determinism).
"""
from __future__ import annotations

import os
import sys

import pytest
from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, ViaInst,
    build_standard_stackup,
)
from gpurouter.engine import v23_collapse_micro_stair as MSC  # noqa: E402


def _board() -> BoardIR:
    board = BoardIR(
        name="v23_micro_stair",
        outline=Polygon([(0, 0), (400, 0), (400, 300), (0, 300)]),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(),
    )
    pads = [
        Pad(pad_id=0, ref="R0.1", component="R0", pin_number="1", net="N0",
            x=30, y=150, layers=(0,), shape_geom=Point(30, 150).buffer(8.0, quad_segs=8)),
        Pad(pad_id=1, ref="R0.2", component="R0", pin_number="2", net="N0",
            x=150, y=150, layers=(0,), shape_geom=Point(150, 150).buffer(8.0, quad_segs=8)),
    ]
    board.pads = pads
    board.nets = {"N0": [0, 1]}
    return board


def _stair_pts(x0: float = 40.0, y0: float = 150.0) -> tuple:
    """A 6-segment micro-staircase: alternating <=2 mil bends."""
    pts = [(x0, y0)]
    x, y = x0, y0
    for k in range(6):
        if k % 2 == 0:
            x += 2.0
            y += 1.0
        else:
            x += 2.0
            y -= 1.0
        pts.append((x, y))
    return tuple(pts)


def test_micro_stair_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MSC.ENV_FLAG_V23_COLLAPSE_MICRO_STAIR, raising=False)
    assert MSC.enabled() is False
    monkeypatch.setenv(MSC.ENV_FLAG_V23_COLLAPSE_MICRO_STAIR, "0")
    assert MSC.enabled() is False
    monkeypatch.setenv(MSC.ENV_FLAG_V23_COLLAPSE_MICRO_STAIR, "1")
    assert MSC.enabled() is True


def test_micro_stair_off_returns_same_object(monkeypatch: pytest.MonkeyPatch) -> None:
    """OFF must not touch geometry at all: same result object, zero edits."""
    monkeypatch.delenv(MSC.ENV_FLAG_V23_COLLAPSE_MICRO_STAIR, raising=False)
    board = _board()
    seg = TrackSeg("N0", 0, _stair_pts(), 5.0)
    res = RouteResult(board_name=board.name, tracks=[seg], vias=[])
    out, report = MSC.apply_micro_stair_collapse(board, res)
    assert out is res
    assert out.tracks[0] is seg
    assert report["enabled"] is False
    assert report["applied"] is False


def test_micro_stair_legal_run_is_collapsed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MSC.ENV_FLAG_V23_COLLAPSE_MICRO_STAIR, "1")
    board = _board()
    pts = _stair_pts()
    seg = TrackSeg("N0", 0, pts, 5.0)
    res = RouteResult(board_name=board.name, tracks=[seg], vias=[])
    out, report = MSC.apply_micro_stair_collapse(board, res, enabled_flag=True)
    assert report["applied"] is True
    assert report["collapsed_runs"] >= 1
    assert report["vertices_removed"] >= 1
    new_seg = out.tracks[0]
    assert len(new_seg.pts) < len(pts)
    # endpoints preserved exactly
    assert tuple(new_seg.pts[0]) == pytest.approx(pts[0])
    assert tuple(new_seg.pts[-1]) == pytest.approx(pts[-1])


def test_micro_stair_near_obstacle_is_not_collapsed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A foreign-net pad right under the chord blocks the collapse."""
    monkeypatch.setenv(MSC.ENV_FLAG_V23_COLLAPSE_MICRO_STAIR, "1")
    board = _board()
    # Foreign pad sits directly on the straight chord midpoint.
    board.pads.append(
        Pad(pad_id=2, ref="X1.1", component="X1", pin_number="1", net="N_OTHER",
            x=50, y=150, layers=(0,), shape_geom=Point(50, 150).buffer(10.0, quad_segs=8))
    )
    board.nets["N_OTHER"] = [2]
    pts = _stair_pts()
    seg = TrackSeg("N0", 0, pts, 5.0)
    res = RouteResult(board_name=board.name, tracks=[seg], vias=[])
    out, report = MSC.apply_micro_stair_collapse(board, res, enabled_flag=True)
    assert report["applied"] is False
    assert out is res
    assert report["rejected_clearance"] >= 1


def test_micro_stair_junction_is_not_collapsed(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interior vertex carrying another same-net branch stays put."""
    monkeypatch.setenv(MSC.ENV_FLAG_V23_COLLAPSE_MICRO_STAIR, "1")
    board = _board()
    pts = _stair_pts()
    seg = TrackSeg("N0", 0, pts, 5.0)
    # A same-net branch touches the first interior vertex.
    branch = TrackSeg("N0", 0, (pts[1], (pts[1][0], pts[1][1] + 20.0)), 5.0)
    res = RouteResult(board_name=board.name, tracks=[seg, branch], vias=[])
    out, report = MSC.apply_micro_stair_collapse(board, res, enabled_flag=True)
    assert report["applied"] is False
    assert report["rejected_junction"] >= 1


def test_micro_stair_deterministic_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MSC.ENV_FLAG_V23_COLLAPSE_MICRO_STAIR, "1")
    board = _board()
    pts = _stair_pts()
    res = RouteResult(board_name=board.name,
                      tracks=[TrackSeg("N0", 0, pts, 5.0)], vias=[])
    out1, rep1 = MSC.apply_micro_stair_collapse(board, res, enabled_flag=True)
    out2, rep2 = MSC.apply_micro_stair_collapse(board, res, enabled_flag=True)
    assert out1.tracks[0].pts == out2.tracks[0].pts
    assert rep1["collapsed_runs"] == rep2["collapsed_runs"]
    assert rep1["vertices_removed"] == rep2["vertices_removed"]
