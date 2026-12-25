"""S6-2 batch planner: independent ROIs and different nets share a batch."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.engine.batch_plan import plan_batches  # noqa: E402


def _task(cid: int, net: str, a: int, b: int) -> SimpleNamespace:
    return SimpleNamespace(conn_id=cid, net=net, pad_a=a, pad_b=b)


def _anchor(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y)


def test_batches_are_disjoint_and_net_exclusive() -> None:
    board = SimpleNamespace(pads=[])
    tasks = [
        _task(0, "A", 0, 1),
        _task(1, "B", 2, 3),
        _task(2, "A", 4, 5),
        _task(3, "C", 6, 7),
    ]
    fanout = SimpleNamespace(anchors={
        0: _anchor(0, 0), 1: _anchor(10, 0),
        2: _anchor(20, 0), 3: _anchor(30, 0),
        4: _anchor(500, 0), 5: _anchor(510, 0),
        6: _anchor(900, 0), 7: _anchor(910, 0),
    })
    plan = plan_batches(board, tasks, fanout=fanout, max_batch=4, margin_mil=5.0)
    assert plan.max_batch == 4
    assert plan.batches == [[0, 3], [1, 2]]
    for batch in plan.batches:
        nets = [t.net for t in tasks if t.conn_id in batch]
        assert len(nets) == len(set(nets))
    assert plan.roi_by_task[0] == (-5.0, -5.0, 15.0, 5.0)


def test_full_batch_is_not_extended() -> None:
    board = SimpleNamespace(pads=[])
    tasks = [_task(i, f"N{i}", i * 2, i * 2 + 1) for i in range(3)]
    fanout = SimpleNamespace(anchors={
        0: _anchor(0, 0), 1: _anchor(1, 0),
        2: _anchor(100, 0), 3: _anchor(101, 0),
        4: _anchor(200, 0), 5: _anchor(201, 0),
    })
    plan = plan_batches(board, tasks, fanout=fanout, max_batch=2, margin_mil=0.0)
    assert plan.batches[0] == [0, 1]
    assert plan.batches[1] == [2]


def test_missing_terminal_is_skipped() -> None:
    board = SimpleNamespace(pads=[])
    tasks = [_task(0, "A", 0, 1), _task(1, "B", 2, 99)]
    fanout = SimpleNamespace(anchors={0: _anchor(0, 0), 1: _anchor(1, 0), 2: _anchor(2, 0)})
    plan = plan_batches(board, tasks, fanout=fanout)
    assert plan.batches == [[0]]
    assert set(plan.roi_by_task) == {0}


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        plan_batches(SimpleNamespace(pads=[]), [], max_batch=0)
    with pytest.raises(ValueError):
        plan_batches(SimpleNamespace(pads=[]), [], margin_mil=-1.0)


def test_preserve_order_respects_caller_sequence() -> None:
    board = SimpleNamespace(pads=[])
    # Tasks 5 and 1 overlap; task 9 is disjoint from both.
    tasks = [
        _task(5, "HI", 0, 1),
        _task(1, "LO", 2, 3),
        _task(9, "FAR", 4, 5),
    ]
    fanout = SimpleNamespace(anchors={
        0: _anchor(0, 0), 1: _anchor(10, 0),
        2: _anchor(5, 0), 3: _anchor(15, 0),
        4: _anchor(500, 0), 5: _anchor(510, 0),
    })

    default_plan = plan_batches(board, tasks, fanout=fanout, max_batch=4, margin_mil=5.0)
    assert default_plan.batches == [[1, 9], [5]]

    ordered_plan = plan_batches(
        board, tasks, fanout=fanout, max_batch=4, margin_mil=5.0, preserve_order=True,
    )
    assert ordered_plan.batches == [[5, 9], [1]]
