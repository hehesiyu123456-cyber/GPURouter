"""TRUE_WIDTH borrowed-via repair (package A night fix, 2026-12-19).  CPU only.

A task can change layers at a cell where it had borrowed a same-net sibling's via.
If the sibling is re-routed away the cell is bare and the two copper halves of the
task are disconnected (M2 full board, 3V3, three pads as an island).  The repair puts
a through via back where the static clearance allows it; it must only run with the
switch on, and must never add a via that breaks a static clearance or the outline.
"""
import inspect
from types import SimpleNamespace

import pytest
from shapely.geometry import Point, box
from shapely.strtree import STRtree

from gpurouter.core.ir import ViaInst
from gpurouter.engine import human_route, pathfinder
from gpurouter.engine.human_route import BORROWED_VIA_TAG, repair_borrowed_vias


def _sfield(nl=2):
    return SimpleNamespace(
        nl=nl, net_fanout_via_xys={},
        xy_to_grid=lambda x, y: (int(round(x)), int(round(y))),
        grid_to_xy=lambda gx, gy: (float(gx), float(gy)),
    )


def _rules():
    return SimpleNamespace(
        via_diameter_default=12.0, via_drill_default=6.0, via_padstack_default="via0",
        clearance_keepout=6.0, clearance_pad_track=5.0, clearance_track_track=5.0,
        clearance_via_track=6.0, clearance_hole_track=4.0, clearance_hole_hole=8.0,
        clearance_copper_edge=10.0,
    )


def _cache(nl, items_by_l=None, holes=None):
    by_l = {li: list((items_by_l or {}).get(li, [])) for li in range(nl)}
    trees = {li: (STRtree([g for _, _, g in by_l[li]]) if by_l[li] else None) for li in range(nl)}
    return {"by_l": by_l, "trees": trees, "holes": list(holes or [])}


def _task(net="A", nodes=((0, 10, 10), (1, 10, 10), (1, 40, 40)), vias=()):
    return SimpleNamespace(conn_id=1, net=net, tree_nodes=list(nodes), vias=list(vias), tracks=[1])


def _board(outline=None):
    return SimpleNamespace(fixed_vias=[], outline=outline)


@pytest.fixture
def big_outline():
    # centred on the origin so that the small test cells are far from every edge
    return box(-500.0, -500.0, 500.0, 500.0)


def test_a_bare_layer_change_cell_gets_a_through_via(big_outline):
    task = _task()
    stats = repair_borrowed_vias([task], _sfield(), _cache(2), _rules(), _board(big_outline))
    assert stats == {"candidates": 1, "added": 1, "skipped_clearance": 0, "skipped_outline": 0}
    assert len(task.vias) == 1
    v = task.vias[0]
    assert isinstance(v, ViaInst)
    assert (v.x, v.y) == (10.0, 10.0)          # the cell of the layer change, not the next one
    assert v.net == "A" and v.source_tag == BORROWED_VIA_TAG
    assert (v.start_layer, v.end_layer) == (0, 1)
    assert v.diameter == 12.0 and v.drill == 6.0 and v.padstack == "via0"


def test_a_cell_that_already_has_a_same_net_via_is_left_alone(big_outline):
    sibling = _task(net="A", nodes=((0, 5, 5), (0, 9, 9)), vias=[ViaInst("A", 10.0, 10.0, 12.0, 6.0)])
    bare = _task()
    stats = repair_borrowed_vias([sibling, bare], _sfield(), _cache(2), _rules(), _board(big_outline))
    assert stats["candidates"] == 0 and stats["added"] == 0
    assert bare.vias == []
    # the same with a fanout via recorded by the static field
    sfield = _sfield()
    sfield.net_fanout_via_xys = {"A": [(10, 10)]}
    stats = repair_borrowed_vias([_task()], sfield, _cache(2), _rules(), _board(big_outline))
    assert stats["candidates"] == 0


def test_no_layer_change_means_no_candidate(big_outline):
    task = _task(nodes=((0, 10, 10), (0, 40, 40)))
    stats = repair_borrowed_vias([task], _sfield(), _cache(2), _rules(), _board(big_outline))
    assert stats["candidates"] == 0 and task.vias == []


def test_a_foreign_pad_too_close_blocks_the_via(big_outline):
    # via ring radius 6 + clearance 5 (pad-track) = 11 mil needed; the pad edge is 9 mil away
    pad = Point(20.0, 10.0).buffer(1.0)
    task = _task()
    stats = repair_borrowed_vias([task], _sfield(), _cache(2, {1: [("B", "pad", pad)]}), _rules(), _board(big_outline))
    assert stats["skipped_clearance"] == 1 and stats["added"] == 0 and task.vias == []
    # far enough away: added
    far = Point(40.0, 10.0).buffer(1.0)
    task = _task()
    stats = repair_borrowed_vias([task], _sfield(), _cache(2, {0: [("B", "pad", far)]}), _rules(), _board(big_outline))
    assert stats["added"] == 1 and len(task.vias) == 1


def test_a_same_net_pad_does_not_block(big_outline):
    pad = Point(11.0, 10.0).buffer(1.0)
    task = _task()
    stats = repair_borrowed_vias([task], _sfield(), _cache(2, {1: [("A", "pad", pad)]}), _rules(), _board(big_outline))
    assert stats["added"] == 1


def test_a_foreign_hole_too_close_blocks_the_via(big_outline):
    # drill radius 3 + hole-to-hole 8 = 11 mil needed; the hole edge is 5 mil away
    hole = Point(9.0, 10.0).buffer(3.0)
    task = _task()
    stats = repair_borrowed_vias([task], _sfield(), _cache(2, holes=[("B", hole)]), _rules(), _board(big_outline))
    assert stats["skipped_clearance"] == 1 and task.vias == []
    hole = Point(30.0, 10.0).buffer(3.0)
    task = _task()
    stats = repair_borrowed_vias([task], _sfield(), _cache(2, holes=[("B", hole)]), _rules(), _board(big_outline))
    assert stats["added"] == 1


def test_a_cell_outside_or_too_close_to_the_outline_is_skipped():
    task = _task(nodes=((0, 10, 10), (1, 10, 10)))          # 10 mil from the edge: needs 6 + 10 + 0.1
    stats = repair_borrowed_vias([task], _sfield(), _cache(2), _rules(), _board(box(0.0, 0.0, 500.0, 500.0)))
    assert stats["skipped_outline"] == 1 and task.vias == []
    task = _task(nodes=((0, 10, 10), (1, 10, 10)))
    stats = repair_borrowed_vias([task], _sfield(), _cache(2), _rules(), _board(None))
    assert stats["added"] == 1                                   # no outline information: do not block


def test_two_bare_cells_on_one_task_each_get_a_via(big_outline):
    task = _task(nodes=((0, 10, 10), (1, 10, 10), (1, 50, 50), (0, 50, 50), (0, 90, 90), (1, 90, 90)))
    stats = repair_borrowed_vias([task], _sfield(), _cache(2), _rules(), _board(big_outline))
    assert stats["candidates"] == 3 and stats["added"] == 3
    assert sorted((v.x, v.y) for v in task.vias) == [(10.0, 10.0), (50.0, 50.0), (90.0, 90.0)]


def test_the_hook_in_pathfinder_runs_only_under_the_switch():
    # 2026-12-21: 性能补丁 C 把 run_pathfinder_routing 包成调度壳，真正的布线体在
    # _run_pathfinder_routing_impl；优先看 impl（没有补丁 C 时回退到原入口）。
    target = getattr(pathfinder, "_run_pathfinder_routing_impl", None) or pathfinder.run_pathfinder_routing
    src = inspect.getsource(target)
    call = src.index("_hr.repair_borrowed_vias(")
    gate = src.rfind("if _hr_tiers is not None:", 0, call)
    assert gate != -1
    between = src[gate:call]
    assert between.count("\n") <= 3 and "else" not in between
    # the repair comes after the exact-referee eviction loop and before the copper is collected
    assert src.index("Exact-referee eviction") < call < src.index("raw_tracks = [seg for t in tasks for seg in t.tracks]")
    # and a failure of the referee undoes the additions instead of leaving them unverified
    assert "cannot verify: undo every added via" in src


def test_tag_constant():
    assert BORROWED_VIA_TAG == "borrowed_via_repair"
    assert human_route.BORROWED_VIA_TAG == BORROWED_VIA_TAG
