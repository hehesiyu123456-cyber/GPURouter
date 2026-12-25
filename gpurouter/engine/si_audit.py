"""S4-2 · Quantified SI audit for Tier-1 nets.

Read-only metrics for the mature-board report:
- high-speed T-stub junctions (zero expected for fly-by topology);
- crossings of split / absent reference-plane regions;
- differential-pair skew and the share of pairs within tolerance (main lines
  only: pad-escape stubs of at most 30 mil with an end on a pad are left out,
  as the v2 ruler does; the total-length numbers are reported as
  ``total_length_*``);
- number of pads placed directly onto a plane with an adjacent via.
"""
from __future__ import annotations

import collections
import math
from typing import Dict, Iterable, List, Tuple

from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from ..core.constraints import ConstraintsSet
from ..core.ir import BoardIR, RouteResult
from .fanout import FanoutPlan

#: A junction only counts as a pad tap when it physically sits on a same-net
#: pad or on a same-net fanout anchor.
PAD_TAP_RADIUS_MIL = 12.0


def _point_on_plane(board: BoardIR, layer: int, x: float, y: float) -> bool:
    p = Point(x, y)
    return any(pr.layer == layer and pr.geom.covers(p) for pr in board.pour_regions)


def audit_si(
    board: BoardIR,
    constraints: ConstraintsSet,
    result: RouteResult,
    fanout: FanoutPlan | None = None,
    plane_pad_ids: Iterable[int] = (),
) -> dict:
    route_tracks = list(result.tracks)
    tracks = route_tracks + (list(fanout.tracks) if fanout else [])
    vias = list(result.vias) + (list(fanout.vias) if fanout else [])
    high_nets = [n for n, nc in constraints.per_net.items() if nc.si_tier == 1]
    high_set = set(high_nets)

    # --- T-stub: >=3 track endpoints meeting away from any pad ----------------
    # Fanout escape stubs are pad taps, not branch stubs: judge only routed
    # topology for the T-stub metric. A junction counts as a legitimate pad tap
    # only when it physically sits on a same-net pad or on a same-net fanout
    # anchor - never merely "somewhere near a pad".
    endpoints: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    for seg in route_tracks:
        if seg.net in high_set and len(board.nets.get(seg.net, [])) >= 3:
            endpoints[seg.net].extend([tuple(seg.pts[0]), tuple(seg.pts[-1])])
    pad_shapes: Dict[str, List[BaseGeometry]] = collections.defaultdict(list)
    for p in board.pads:
        if p.net in high_set:
            pad_shapes[p.net].append(p.shape_geom)
    anchors: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    if fanout is not None:
        for net in high_set:
            for pid in board.nets.get(net, []):
                a = fanout.anchors.get(pid)
                if a is not None:
                    anchors[net].append((a.x, a.y))
    t_stubs = 0
    t_stub_points: List[Tuple[str, float, float]] = []
    for net, pts in endpoints.items():
        buckets: Dict[Tuple[float, float], int] = collections.Counter(
            (round(x, 2), round(y, 2)) for x, y in pts
        )
        for (x, y), count in buckets.items():
            if count < 3:
                continue
            pt = Point(x, y)
            if any(g.distance(pt) <= PAD_TAP_RADIUS_MIL for g in pad_shapes.get(net, ())):
                continue
            if any(math.hypot(x - ax, y - ay) <= PAD_TAP_RADIUS_MIL
                   for ax, ay in anchors.get(net, ())):
                continue
            t_stubs += 1
            t_stub_points.append((net, x, y))

    # --- Reference-plane split crossings -------------------------------------
    split_crossings = 0
    for seg in tracks:
        nc = constraints.per_net.get(seg.net)
        if nc is None or nc.si_tier != 1 or nc.reference_plane_layer < 0:
            continue
        for a, b in zip(seg.pts, seg.pts[1:]):
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            steps = max(1, int(length // 100.0))
            gaps = 0
            in_gap = False
            for k in range(steps + 1):
                t = k / steps
                x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
                on_plane = _point_on_plane(board, nc.reference_plane_layer, x, y)
                if not on_plane and not in_gap:
                    gaps += 1
                    in_gap = True
                elif on_plane:
                    in_gap = False
            split_crossings += gaps

    # --- Differential skew ----------------------------------------------------
    # Skew rule (2026-12-19, the same as human_diff and the v2 ruler): a
    # pad-escape stub — a track at most 30 mil long with an end on a pad of its
    # own net — is left out of both branch lengths.  The three numbers below
    # follow it; the total-length rule (every track counted) is kept next to
    # them as ``total_length_*``.
    from .human_diff import measure_nets, pad_centres  # local: the import graph of
    # gpurouter.engine is left as it was (this module is imported by its __init__).
    diff_nets: set = set()
    for net, nc in constraints.per_net.items():
        if nc.diff_partner and nc.diff_partner in constraints.per_net:
            diff_nets.update((net, nc.diff_partner))
    by_net, _ = measure_nets(tracks, diff_nets, pad_centres(board))
    pairs = 0
    pairs_ok = 0
    pairs_ok_total = 0
    skew_samples: Dict[str, float] = {}
    total_skew_samples: Dict[str, float] = {}
    seen: set[str] = set()
    for net, nc in constraints.per_net.items():
        partner = nc.diff_partner
        if not partner or net in seen or partner not in constraints.per_net:
            continue
        seen.update((net, partner))
        net_total, net_main = by_net.get(net, (0.0, 0.0))
        partner_total, partner_main = by_net.get(partner, (0.0, 0.0))
        if net_total <= 0.0 or partner_total <= 0.0:
            continue  # both branches must actually be routed to judge skew
        tol = max(1.0, nc.max_skew_mil or 5.0)
        skew = abs(net_main - partner_main)
        total_skew = abs(net_total - partner_total)
        pairs += 1
        pairs_ok += 1 if skew <= tol else 0
        pairs_ok_total += 1 if total_skew <= tol else 0
        skew_samples[f"{net}|{partner}"] = round(skew, 2)
        total_skew_samples[f"{net}|{partner}"] = round(total_skew, 2)

    plane_vias = sum(1 for v in vias if v.source_tag == "plane_via")
    return {
        "high_speed_nets": len(high_nets),
        "high_speed_t_stub_count": t_stubs,
        "high_speed_t_stub_points": [
            {"net": n, "x": round(x, 2), "y": round(y, 2)} for n, x, y in t_stub_points[:32]
        ],
        "pad_tap_radius_mil": PAD_TAP_RADIUS_MIL,
        "high_speed_split_crossings": split_crossings,
        "diff_pairs_total": pairs,
        "diff_pairs_within_5mil": pairs_ok,
        # S5-1: no differential pairs is NOT 100% pass -- it is unavailable.
        # Report layer renders None as "无差分对".
        "diff_skew_pass_rate_pct": round(100.0 * pairs_ok / pairs, 2) if pairs else None,
        "diff_skew_samples_mil": skew_samples,
        # Pad-escape stubs are left out of the three numbers above.
        "diff_skew_excludes_escape_stub": True,
        # The same three with every track counted (the rule before 2026-12-19): report only.
        "total_length_diff_pairs_within_5mil": pairs_ok_total,
        "total_length_diff_skew_pass_rate_pct": (
            round(100.0 * pairs_ok_total / pairs, 2) if pairs else None),
        "total_length_diff_skew_samples_mil": total_skew_samples,
        "plane_direct_vias": plane_vias,
        "plane_connected_pads": len(set(plane_pad_ids)),
    }
