"""S4 · SI tiering, plane access, fly-by topology and tiered smoothing tests."""
from __future__ import annotations

import os
import sys

from shapely.geometry import Point, Polygon, box

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, PourRegion, RouteResult, TrackSeg,
    build_standard_stackup,
)
from gpurouter.drc import check_board_drc  # noqa: E402
from gpurouter.engine import audit_si, plan_plane_access  # noqa: E402
from gpurouter.engine.fanout import FanoutPlan  # noqa: E402
from gpurouter.engine.pathfinder import _flyby_edges_for_anchors  # noqa: E402
from gpurouter.engine.post_smooth import SmoothConfig, smooth_route  # noqa: E402


def _toy_board() -> BoardIR:
    b = BoardIR(
        name="si_toy", outline=Polygon([(0, 0), (2000, 0), (2000, 1200), (0, 1200)]),
        layers=build_standard_stackup(4), rules=GlobalDesignRules(),
    )
    for i, x in enumerate((200, 600, 1000, 1400)):
        b.pads.append(Pad(i, f"U1.{i}", "U1", str(i), "USB_DP" if i % 2 == 0 else "USB_DM",
                          x, 300, (0,), Point(x, 300).buffer(20)))
    b.nets = {"USB_DP": [0, 2], "USB_DM": [1, 3]}
    return b


def test_si_tier_and_impedance_inference() -> None:
    b = _toy_board()
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    assert cs.per_net["USB_DP"].si_tier == 1
    assert cs.per_net["USB_DP"].target_z0_ohm == 90.0
    assert cs.per_net["USB_DP"].layer_width_mil
    assert cs.per_net["USB_DP"].max_skew_mil <= 5.0


def test_flyby_topology_has_no_star_node() -> None:
    class A:
        def __init__(self, pid, x, y):
            self.pad_id, self.x, self.y = pid, x, y
    anchors = [A(i, 300 + i * 300, 400) for i in range(4)]
    edges = _flyby_edges_for_anchors(anchors)
    degree = {}
    for a, b in edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    assert len(edges) == 3
    assert max(degree.values()) <= 2


def test_plane_access_places_pad_adjacent_via() -> None:
    b = _toy_board()
    b.pour_nets = {"USB_DP"}
    # A real pour must exist: plane access is verified against pour geometry.
    b.pour_regions = [PourRegion("USB_DP", 1, box(0, 0, 2000, 1200), area_mil2=2.4e6,
                                 coverage_ratio=1.0)]
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    fan = FanoutPlan()
    rep = plan_plane_access(b, cs, fan)
    assert "USB_DP" in rep.plane_nets
    assert rep.plane_vias_added >= 1
    assert all(v.source_tag == "plane_via" for v in fan.vias)
    # Every emitted via must physically sit inside the pour outline.
    for v in fan.vias:
        assert b.pour_regions[0].geom.covers(Point(v.x, v.y).buffer(v.diameter * 0.5 - 0.5))


def test_plane_access_refuses_pad_outside_pour() -> None:
    b = _toy_board()
    b.pour_nets = {"USB_DP"}
    # Pour only covers the left third: the right-hand USB_DP pad has no plane.
    b.pour_regions = [PourRegion("USB_DP", 1, box(0, 0, 500, 1200), area_mil2=6.0e5,
                                 coverage_ratio=0.25)]
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    fan = FanoutPlan()
    rep = plan_plane_access(b, cs, fan)
    # Only the pad that really sits inside the pour may claim plane access.
    assert rep.plane_vias_added == 1
    assert rep.pads_without_plane_access == 1
    assert rep.plane_pad_ids == {0}
    for v in fan.vias:
        assert b.pour_regions[0].geom.covers(Point(v.x, v.y))


def test_tier4_smoothing_keeps_orthogonal_corners() -> None:
    b = _toy_board()
    cs = ConstraintsSet.from_board_defaults(b)
    nc = cs.per_net["USB_DP"]
    nc.si_tier = 4
    cs.compile_electrical(b)
    seg = TrackSeg("USB_DP", 0, ((200, 300), (200, 500), (600, 500), (600, 300)), 10.0)
    result = RouteResult("si_toy", tracks=[seg])
    out, rep = smooth_route(b, result, SmoothConfig(), constraints=cs, dense_regions=[])
    assert rep.gated["tier4"] >= 1
    assert out.tracks[0].pts == seg.pts


def test_si_audit_reports_tstub_and_skew() -> None:
    b = _toy_board()
    b.pads.append(Pad(4, "U1.4", "U1", "4", "USB_DP", 1400, 300, (0,), Point(1400, 300).buffer(20)))
    b.nets["USB_DP"].append(4)
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    # Three-way junction on a high-speed net: must be reported as a T-stub.
    tracks = [
        TrackSeg("USB_DP", 0, ((200, 300), (600, 500)), 10.0),
        TrackSeg("USB_DP", 0, ((600, 500), (1000, 300)), 10.0),
        TrackSeg("USB_DP", 0, ((600, 500), (1400, 500)), 10.0),
        TrackSeg("USB_DM", 0, ((400, 300), (1200, 300)), 10.0),
    ]
    rep = audit_si(b, cs, RouteResult("si_toy", tracks=tracks))
    assert rep["high_speed_nets"] >= 2
    assert rep["high_speed_t_stub_count"] >= 1
    assert rep["diff_pairs_total"] == 1
    assert rep["diff_skew_pass_rate_pct"] in (0.0, 100.0)
