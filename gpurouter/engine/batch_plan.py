"""Batch planning of independent routing tasks for a multi-task wavefront GPU kernel.

Two tasks can share one GPU pass only when neither can disturb the other, so a
batch holds tasks whose rectangular search windows (ROIs) do not overlap and
whose nets are all different: disjoint ROIs keep the wavefronts apart, and
tasks of one net stay in different batches because their routes are not
independent even when their ROIs are far apart.

Planning is pure Python and read-only: it only looks up each task's two routing
terminals and never touches the GPU, the board or the tasks.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Set, Tuple

if TYPE_CHECKING:
    # Annotations only: a runtime import of `pathfinder` would drag in numpy /
    # shapely and the GPU package, and the planner needs none of them.
    from ..core.ir import BoardIR, Pad
    from .fanout import FanoutPlan
    from .pathfinder import ConnTask

__all__ = ["BatchPlan", "plan_batches"]


@dataclass(frozen=True)
class BatchPlan:
    """Routing tasks grouped into batches that can be routed in one GPU pass."""

    batches: List[List[int]]  # conn_id lists; batches in creation order, visit order inside each
    roi_by_task: Dict[int, Tuple[float, float, float, float]]  # conn_id -> (x_min, y_min, x_max, y_max), mil
    max_batch: int  # batch size cap the plan was built with


def _rects_disjoint(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    """True when two closed rectangles share neither area nor edge.

    P1-C (opt-in): when ``GPUROUTER_CPP_STAMPS=1`` and the gcc DLL is present,
    the identical closed-rectangle predicate runs in native C; any failure
    transparently falls back to the original Python expression.
    """
    if os.environ.get("GPUROUTER_CPP_STAMPS", "0") == "1":
        from ..native import rect_disjoint
        native_rc = rect_disjoint(a, b)
        if native_rc is not None:
            return native_rc
    return a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]


def plan_batches(
    board: BoardIR,
    tasks: Sequence[ConnTask],
    fanout: Optional[FanoutPlan] = None,
    max_batch: int = 8,
    margin_mil: float = 40.0,
    preserve_order: bool = False,
) -> BatchPlan:
    """Greedily color routing tasks into batches that can be routed together.

    When ``preserve_order`` is False (default), tasks are visited in ascending
    ``conn_id`` (ties keep the input order); when ``preserve_order`` is True,
    tasks are visited in the caller's input order (for example priority / span
    order).  Each task joins the first batch, in creation order, whose member
    ROIs are all disjoint from its own, that holds no task of its net, and that
    still has fewer than ``max_batch`` tasks; rectangles that merely touch count
    as overlapping.  A task that fits nowhere opens a new batch.

    A task's ROI is the axis-aligned bounding box of its two routing terminals
    grown by ``margin_mil`` on every side, in board coordinates (mil).  The
    terminals are the Stage-1 fanout anchors (the pad centre, or the end of an
    escape stub / via-in-pad), i.e. the points the pathfinder seeds its
    wavefront from; a pad without an anchor falls back to its centre in
    ``board.pads``.  ROIs are not clipped to the board outline, so a caller
    that converts them to grid cells clamps them itself, exactly as the
    pathfinder does for its own window.  A task whose terminal cannot be found
    gets no ROI and is left out of both ``batches`` and ``roi_by_task``.

    The plan depends on nothing but the arguments, so the same input always
    yields the same plan.
    """
    if max_batch < 1:
        raise ValueError(f"max_batch must be >= 1 (got {max_batch!r})")
    if margin_mil < 0.0:
        raise ValueError(f"margin_mil must be >= 0 (got {margin_mil!r})")

    anchors = fanout.anchors if fanout is not None else {}
    pads_by_id: Optional[Dict[int, Pad]] = None  # indexed on demand, only if an anchor is missing

    def _terminal_xy(pad_id: int) -> Optional[Tuple[float, float]]:
        nonlocal pads_by_id
        anchor = anchors.get(pad_id)
        if anchor is not None:
            return float(anchor.x), float(anchor.y)
        if pads_by_id is None:
            pads_by_id = {p.pad_id: p for p in board.pads}
        pad = pads_by_id.get(pad_id)
        if pad is None:
            return None
        return float(pad.x), float(pad.y)

    batches: List[List[int]] = []
    roi_by_task: Dict[int, Tuple[float, float, float, float]] = {}
    # Per batch: the ROIs and nets of its members, i.e. the admission tests.
    member_rois: List[List[Tuple[float, float, float, float]]] = []
    member_nets: List[Set[str]] = []
    # Batches that still have a free slot, in creation order.  A full batch can
    # never take another task, so skipping it gives exactly the same first-fit
    # choice as walking every batch, without an O(batches) walk per task.
    open_batches: List[int] = []

    ordered = tasks if preserve_order else sorted(tasks, key=lambda t: t.conn_id)
    for task in ordered:
        pa = _terminal_xy(task.pad_a)
        pb = _terminal_xy(task.pad_b)
        if pa is None or pb is None:
            continue
        roi = (
            min(pa[0], pb[0]) - margin_mil,
            min(pa[1], pb[1]) - margin_mil,
            max(pa[0], pb[0]) + margin_mil,
            max(pa[1], pb[1]) + margin_mil,
        )
        roi_by_task[task.conn_id] = roi

        for bi in open_batches:
            if task.net in member_nets[bi]:
                continue
            if not all(_rects_disjoint(roi, other) for other in member_rois[bi]):
                continue
            batches[bi].append(task.conn_id)
            member_rois[bi].append(roi)
            member_nets[bi].add(task.net)
            if len(batches[bi]) >= max_batch:
                open_batches.remove(bi)
            break
        else:
            batches.append([task.conn_id])
            member_rois.append([roi])
            member_nets.append({task.net})
            if max_batch > 1:
                open_batches.append(len(batches) - 1)

    return BatchPlan(batches=batches, roi_by_task=roi_by_task, max_batch=max_batch)
