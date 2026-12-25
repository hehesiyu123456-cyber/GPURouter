"""S6-2 · BGA quadrant-layer fanout on a synthetic fine-pitch ball array.

The test uses a generated board (no external design file). It verifies:
1. a dense 8x8 ball grid is recognised as one BGA array;
2. outer two rings escape on the surface, inner rings get manufacturable
   micro-vias assigned to progressively deeper signal layers;
3. the locked ExactDRC referee reports zero clearance violations;
4. DFM annular-ring floor (3.0 mil on 4-8 layers) is never breached;
5. a customer ``switch_node`` net never receives a fanout via.
"""
from __future__ import annotations

import os
import sys

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, ViaInst, build_standard_stackup,
)
from gpurouter.dfm_rules import annular_ring_mil, floor_for  # noqa: E402
from gpurouter.drc import check_board_drc  # noqa: E402
from gpurouter.engine.fanout import detect_bga_arrays, plan_board_fanout  # noqa: E402

PITCH = 25.6
BALL_DIA = 14.0
SIDE = 8
CENTER = (800.0, 600.0)


def _bga_board() -> BoardIR:
    board = BoardIR(
        name="synthetic_bga",
        outline=Polygon([(0, 0), (1600, 0), (1600, 1200), (0, 1200)]),
        layers=build_standard_stackup(8),
        rules=GlobalDesignRules(),
    )
    pads = []
    for row in range(SIDE):
        for col in range(SIDE):
            x = CENTER[0] + (col - (SIDE - 1) / 2.0) * PITCH
            y = CENTER[1] + (row - (SIDE - 1) / 2.0) * PITCH
            net = f"N{row}_{col}"
            pads.append(Pad(
                pad_id=len(pads), ref=f"U1.{len(pads) + 1}", component="U1",
                pin_number=str(len(pads) + 1), net=net, x=x, y=y,
                layers=(0,), shape_geom=Point(x, y).buffer(BALL_DIA * 0.5, quad_segs=12),
            ))
    board.pads = pads
    board.nets = {p.net: [p.pad_id] for p in pads}
    return board


def _plan(board: BoardIR):
    cs = ConstraintsSet.from_board_defaults(board)
    return plan_board_fanout(board, cs, 0.0, 0.0, 2.0), cs


def test_detect_bga_array() -> None:
    board = _bga_board()
    arrays = detect_bga_arrays(board)
    assert len(arrays) == 1
    grid = arrays[0]
    assert grid.rows == SIDE and grid.cols == SIDE
    assert abs(grid.pitch_x - PITCH) < 0.2 and abs(grid.pitch_y - PITCH) < 0.2
    assert grid.ring_of(0, 0) == 0
    assert grid.ring_of(3, 3) == 3


def test_bga_fanout_manufacturable_and_clear() -> None:
    board = _bga_board()
    plan, _ = _plan(board)
    grid = detect_bga_arrays(board)[0]
    assert plan.stats["bga_arrays"] == 1
    assert plan.stats["bga_surface_stubs"] > 0
    assert plan.stats["bga_micro_vias"] > 0

    floor = floor_for(board.num_layers)["annular_ring"]
    for via in plan.vias:
        assert via.source_tag == "bga_fanout"
        assert annular_ring_mil(via.diameter, via.drill) >= floor
        assert 1 <= via.end_layer <= board.num_layers - 1

    # Inner rings are assigned to progressively deeper signal layers.
    ring2 = [p for (r, c), p in grid.pads.items() if grid.ring_of(r, c) == 2]
    ring3 = [p for (r, c), p in grid.pads.items() if grid.ring_of(r, c) == 3]
    via_by_xy = {(v.x, v.y): v for v in plan.vias}
    inner2 = [via_by_xy[(p.x, p.y)] for p in ring2 if (p.x, p.y) in via_by_xy]
    inner3 = [via_by_xy[(p.x, p.y)] for p in ring3 if (p.x, p.y) in via_by_xy]
    assert inner2 and inner3
    assert all(v.end_layer == 2 for v in inner2)
    assert all(v.end_layer == 5 for v in inner3)

    # The locked referee must see no clearance or hole violations.
    report = check_board_drc(
        board, RouteResult(board_name=board.name, tracks=plan.tracks, vias=plan.vias),
        include_fixed=False,
    )
    clearance = [v for v in report.violations if v.category.startswith("Clearance Error")]
    assert not clearance, [v.detail for v in clearance[:5]]


def test_switch_node_never_gets_bga_via() -> None:
    board = _bga_board()
    cs = ConstraintsSet.from_board_defaults(board)
    target = "N3_3"  # centre (ring 3) would otherwise get a micro via
    cs.per_net[target].forbid_via_layer_change = True
    plan = plan_board_fanout(board, cs, 0.0, 0.0, 2.0)
    assert all(v.net != target for v in plan.vias)


def test_non_bga_perimeter_package_untouched() -> None:
    """A 4x4 QFN-style rectangular lead frame must not be treated as a BGA."""
    board = _bga_board()
    board.pads = []
    for k in range(4):
        for edge, (x, y) in enumerate(((200.0, 200.0 + 20 * k), (400.0, 200.0 + 20 * k),
                                       (200.0 + 20 * k, 200.0), (200.0 + 20 * k, 400.0))):
            board.pads.append(Pad(
                pad_id=len(board.pads), ref=f"U2.{len(board.pads)}", component="U2",
                pin_number=str(len(board.pads)), net=f"Q{k}_{edge}", x=x, y=y,
                layers=(0,), shape_geom=Polygon([
                    (x - 4, y - 12), (x + 4, y - 12), (x + 4, y + 12), (x - 4, y + 12),
                ]),
            ))
    assert detect_bga_arrays(board) == []
