"""Wave 6 opt-in · IPC-2152 adaptive per-net width relaxation (default OFF).

``GPUROUTER_IPC_ADAPTIVE_RELAX=1`` replaces the Wave 5 board-name whitelist
with a general, board-agnostic strategy:

1. Route once with full IPC-2152 widened nets.
2. If any connection remains unrouted (or the exact DRC referee reports
   overflow connectivity errors), attribute each blocked connection to a
   ``widened`` net using the board's routing geometry.
3. For each blocked net, step its target width back one notch toward the
   nominal board width (``track_width_default`` / ``track_width_min``),
   recompile only those nets' widths and rerun routing locally (the full
   deterministic board solve with the narrowed subset).  Uncongested power
   nets keep their IPC widening intact.
4. Stop as soon as the board is clean or the relaxation budget is exhausted,
   and never accept a round with more unrouted tasks than the previous best.

Everything is inert when the switch is OFF: :func:`adaptive_relax_enabled` is
False and :func:`relax_ipc_widths` returns ``None`` without touching state.
The three red-line lock files are never imported or modified here.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ..core.constraints import ConstraintsSet, NetConstraint, is_power_like
from ..core.ir import BoardIR, RouteResult

ENV = "GPUROUTER_IPC_ADAPTIVE_RELAX"
MAX_ROUNDS_ENV = "GPUROUTER_IPC_ADAPTIVE_RELAX_ROUNDS"

DEFAULT_MAX_ROUNDS = 4
#: Fraction of the nominal width to step back per round (0.5 -> one decisive
#: notch toward nominal; repeated rounds converge monotonically).
RELAX_STEP = 0.50
#: Widening threshold above the nominal width that makes a net a candidate.
MIN_WIDENED_MIL = 0.5


def adaptive_relax_enabled() -> bool:
    """True only for the literal ``GPUROUTER_IPC_ADAPTIVE_RELAX=1``."""
    return (os.environ.get(ENV, "0") or "").strip() == "1"


def max_rounds() -> int:
    try:
        return max(1, min(8, int(os.environ.get(MAX_ROUNDS_ENV, str(DEFAULT_MAX_ROUNDS)))))
    except (TypeError, ValueError):
        return DEFAULT_MAX_ROUNDS


def nominal_width(board: BoardIR, constraints: Optional[ConstraintsSet] = None,
                  net: Optional[str] = None) -> float:
    """Nominal trace width a relaxed net steps back toward.

    Power-like nets have a higher nominal width (``power_width_default``) than
    signal nets; relaxing a power net toward the signal width would undo the
    board's own power-net floor and could be re-raised by
    ``compile_electrical``.  Honouring the per-role nominal keeps the step
    monotonic and physically meaningful.
    """
    floor = max(float(board.rules.track_width_min), float(board.rules.track_width_default))
    if net is not None and constraints is not None:
        nc = (constraints.per_net or {}).get(net)
        if nc is not None and is_power_like(nc.role):
            floor = max(floor, float(board.rules.power_width_default))
    return floor


def widened_nets(
    board: BoardIR,
    constraints: ConstraintsSet,
    ipc_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Return ``{net: routing_width_mil}`` for nets widened above nominal.

    ``net_width_mil`` is the routing-time true width consumed by
    ``classify_net_width_mil``; falling back to ``per_net.target_width_mil``
    keeps the helper useful when only electrical constraints were applied.
    """
    out: Dict[str, float] = {}
    widths = getattr(constraints, "net_width_mil", None) or {}
    for name, nc in (constraints.per_net or {}).items():
        if not name:
            continue
        w = float(widths.get(name, 0.0) or 0.0)
        if w <= 0.0:
            w = float(getattr(nc, "target_width_mil", 0.0) or 0.0)
        nominal = nominal_width(board, constraints, name)
        if w > nominal + MIN_WIDENED_MIL:
            out[name] = w
    return out


def blocked_nets_from_unrouted(
    unrouted_pairs: Iterable[Any],
    widened: Dict[str, float],
    board: BoardIR,
    constraints: Optional[ConstraintsSet] = None,
) -> Set[str]:
    """Return the widened nets whose routing widths should be stepped back.

    Direct attribution: an unrouted net that is itself widened steps its own
    width back.  Indirect attribution: for an unrouted signal net, the
    congestion comes from the *routing-time true widths* (``net_width_mil``)
    of the IPC-widened nets occupying the same local channel.  Rank all
    widened nets by the minimum distance from any of their pads/fixed copper
    to the blocked pad and select the closest ``max_attributed`` nets within
    ``local_radius_mil``.  Untouched nets elsewhere stay fully widened.
    """
    blocked: Set[str] = set()
    pairs = list(unrouted_pairs or ())
    for pair in pairs:
        net = pair[0] if isinstance(pair, (tuple, list)) and pair else None
        if isinstance(net, str) and net in widened:
            blocked.add(net)
    if board is None or not widened:
        return blocked

    local_radius_mil = max(4500.0, float(board.rules.clearance_track_track) * 200.0)
    max_attributed = 4
    # Only widenings that actually exceed the board's nominal width create
    # extra dilated obstacle masks; touching sub-nominal nets is unnecessary.
    widened = {k: v for k, v in widened.items()
               if v > nominal_width(board, constraints, k) + MIN_WIDENED_MIL}
    if not widened:
        return blocked
    # Sample every pad (and fixed copper) of each candidate net, then rank
    # nets by their closest point to the blocked pad -- fixes the earlier
    # first-pad bias that picked remote nets over the actual local channel.
    samples: Dict[str, List[Tuple[float, float]]] = {}
    for net in widened:
        pts = []
        for pid in board.nets.get(net, ()):
            pad = board.pads[pid]
            c = pad.shape_geom.centroid
            pts.append((float(c.x), float(c.y)))
            # For a wide pad, sample its actual boundary vertices too so a
            # nearby blocked channel beside the pad is attributed correctly.
            geom = pad.shape_geom
            coords = getattr(geom, "exterior", None)
            if coords is not None:
                for x, y in list(coords.coords)[::2]:
                    pts.append((float(x), float(y)))
        for seg in board.fixed_tracks:
            if seg.net == net:
                for x, y in seg.pts:
                    pts.append((float(x), float(y)))
        if pts:
            samples[net] = pts
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) < 3:
            continue
        for pid in (pair[1], pair[2]):
            if pid is None or int(pid) < 0 or int(pid) >= len(board.pads):
                continue
            c = board.pads[int(pid)].shape_geom.centroid
            cx, cy = float(c.x), float(c.y)
            ranked = sorted(
                ((net, min((cx - px) ** 2 + (cy - py) ** 2 for px, py in pts))
                 for net, pts in samples.items()),
                key=lambda item: item[1],
            )
            for net, d2 in ranked[:max_attributed]:
                if d2 <= local_radius_mil * local_radius_mil:
                    blocked.add(net)
    return blocked


def blocked_nets_from_drc(
    board: BoardIR,
    result: Optional[RouteResult],
    widened: Dict[str, float],
) -> Set[str]:
    """Attribute exact-DRC connectivity / overflow errors to nearby widened nets.

    Uses the board's pad centres as a conservative spatial proxy: for each
    violation geometry, find the nearest widened net with a pad within
    ``probe_radius_mil``.  Errors without a widened-net owner are ignored so
    the strategy never narrows an innocent net.
    """
    if result is None or not widened:
        return set()
    report = getattr(result, "drc_report", None)
    violations = getattr(report, "violations", None) or []
    if not violations:
        return set()
    probe_radius_mil = max(40.0, float(board.rules.clearance_track_track) * 8.0)
    centres: List[Tuple[str, float, float]] = []
    for net in widened:
        for pid in board.nets.get(net, ()):
            pad = board.pads[pid]
            cx, cy = pad.shape_geom.centroid.x, pad.shape_geom.centroid.y
            centres.append((net, float(cx), float(cy)))
    if not centres:
        return set()
    blocked: Set[str] = set()
    for v in violations:
        geom = getattr(v, "geometry", None)
        if geom is None or geom.is_empty:
            continue
        cx, cy = geom.centroid.x, geom.centroid.y
        best_net, best_d2 = "", probe_radius_mil * probe_radius_mil
        for net, px, py in centres:
            d2 = (cx - px) ** 2 + (cy - py) ** 2
            if d2 < best_d2:
                best_net, best_d2 = net, d2
        if best_net:
            blocked.add(best_net)
    return blocked


def next_width_relaxation(
    widened: Dict[str, float],
    blocked: Set[str],
    board: BoardIR,
    previous: Optional[Dict[str, float]] = None,
    constraints: Optional[ConstraintsSet] = None,
) -> Dict[str, float]:
    """Step only ``blocked`` widened nets one notch toward nominal.

    Returns the complete ``{net: ceiling_mil}`` map to feed into
    ``ConstraintsSet.apply_ipc_widths(width_relax=...)``.  The nominal width
    and each net's ``min_width_mil`` floor are respected.
    """
    relax = dict(previous or {})
    lo = float(board.rules.track_width_min)
    for net in sorted(blocked):
        if net not in widened:
            continue
        nc = (constraints.per_net or {}).get(net) if constraints is not None else None
        nominal = max(lo, nominal_width(board, constraints, net))
        if nc is not None:
            nominal = max(nominal, float(nc.min_width_mil or 0.0))
        current = min(float(relax.get(net, widened[net])), widened[net])
        if current <= nominal + 0.01:
            continue
        stepped = max(nominal, round(current - (current - nominal) * RELAX_STEP, 2))
        if stepped < current - 0.01:
            relax[net] = stepped
    if constraints is not None:
        for net in relax:
            nc = (constraints.per_net or {}).get(net)
            if nc is not None:
                relax[net] = max(relax[net], float(nc.min_width_mil or 0.0))
    return relax


def apply_relax_to_constraints(
    constraints: ConstraintsSet,
    relax: Dict[str, float],
) -> Dict[str, float]:
    """Apply the adaptive width ceilings to the routing-time true widths.

    ``net_width_mil`` is consumed by ``classify_net_width_mil``; on dense
    fine-pitch boards it (not ``per_net.target_width_mil``) is the field that
    determines the dilated obstacle mask.  This is the actual local reroute
    lever: uncongested power nets keep their full IPC widening.
    """
    widths = getattr(constraints, "net_width_mil", None) or {}
    for net, ceiling in relax.items():
        if net in widths:
            widths[net] = round(min(float(widths[net]), float(ceiling)), 2)
        nc = (constraints.per_net or {}).get(net)
        if nc is not None:
            floor = float(nc.min_width_mil or 0.0)
            nc.target_width_mil = round(max(floor, min(float(nc.target_width_mil or 0.0), float(ceiling))), 2)
    return widths


def relaxation_report(
    rounds: int,
    relax: Dict[str, float],
    best_unrouted: int,
    elapsed_sec: float,
    triggered: bool,
) -> Dict[str, Any]:
    return {
        "enabled": True,
        "triggered": triggered,
        "rounds": rounds,
        "relaxed_nets": dict(sorted(relax.items())),
        "best_unrouted": int(best_unrouted),
        "elapsed_sec": round(elapsed_sec, 3),
    }
