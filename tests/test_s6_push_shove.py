"""S6-2 · Local push-and-shove must never break the Clearance=0 red line.

The strategy temporarily rips up lower-priority routes inside a blocked
connection's congestion window and re-routes them strictly. This integration
test runs a compact board through the full engine and checks that the referee
still sees zero clearance / dangling violations and that the new telemetry is
reported. Failures to recover a ratline remain honestly unrouted.
"""
from __future__ import annotations

import os
import sys

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, build_standard_stackup,
)
from gpurouter.drc import check_board_drc  # noqa: E402
from gpurouter.engine import EngineConfig, RoutingEngine  # noqa: E402


def _pad(pid: int, x: float, y: float, layer: int, net: str) -> Pad:
    return Pad(
        pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
        x=x, y=y, layers=(layer,),
        shape_geom=Point(x, y).buffer(16.0, quad_segs=12),
    )


def _board() -> BoardIR:
    pads = [
        _pad(0, 200, 200, 0, "N_HIGH"), _pad(1, 1100, 200, 1, "N_HIGH"),
        _pad(2, 200, 500, 0, "N_LOW_A"), _pad(3, 1100, 500, 1, "N_LOW_A"),
        _pad(4, 200, 800, 0, "N_LOW_B"), _pad(5, 1100, 800, 1, "N_LOW_B"),
    ]
    return BoardIR(
        name="s6_push_shove",
        outline=Polygon([(0, 0), (1400, 0), (1400, 1000), (0, 1000)]),
        layers=build_standard_stackup(2), rules=GlobalDesignRules(),
        pads=pads,
        nets={net: [p.pad_id for p in pads if p.net == net]
              for net in ("N_HIGH", "N_LOW_A", "N_LOW_B")},
    )


def test_push_shove_preserves_zero_clearance() -> None:
    board = _board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.per_net["N_HIGH"].priority = 90
    cs.per_net["N_LOW_A"].priority = 10
    cs.per_net["N_LOW_B"].priority = 10
    engine = RoutingEngine(EngineConfig(
        pitch_mil=4.0, max_iters=2, prefer_gpu=True,
        run_exact_drc=False, strict_legalize=True, post_smooth=False,
    ))
    result = engine.route_board(board, cs)

    routing = result.telemetry["routing"]
    stats = routing["push_shove"]
    assert set(("attempted", "recovered", "blockers_ripped", "blockers_lost")) <= set(stats)
    assert stats["attempted"] >= 0

    drc = check_board_drc(board, result)
    assert drc.counts.get("Clearance Error", 0) == 0
    assert drc.sub_counts.get("Dangling Copper", 0) == 0
    # Honest bookkeeping: routed + unrouted must still equal total tasks.
    assert routing["routed_tasks"] + routing["unrouted_tasks"] == routing["total_tasks"]
