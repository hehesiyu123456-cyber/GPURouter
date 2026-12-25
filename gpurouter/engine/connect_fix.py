"""Exact-DRC-driven terminal stitching pass (`C1/C2` completion).

The grid-based PathFinder connects every MST task in lattice space, but
C3 multi-width splitting can leave sub-mil endpoint gaps that the exact DRC
referee (0.05 mil touch tolerance) reports as isolated pad islands. This pass
uses the SAME Shapely geometry as the referee to stitch each isolated pad to
the nearest same-net copper with an exact, clearance-legal bridge.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points
from shapely.strtree import STRtree

from ..core.ir import BoardIR, RouteResult, TrackSeg
from ._drc_local import wired_referee


def stitch_isolated_terminals(board: BoardIR, result: RouteResult, max_bridge_mil: float = 250.0) -> int:
    """Bridge exact-DRC isolated pads to the nearest same-net routed copper."""
    # DRC-local explicit opt-in only.  This consumer reads Unconnected Pin;
    # P2 (connectivity-only, net subset) and P1 (clearance-only) are safe.
    drc = wired_referee(board, result, consumer="stitch_terminals",
                        nets=set(board.nets), include_fixed=False)
    islands = [v for v in drc.violations if v.sub_type == "Unconnected Pin"]
    if not islands:
        return 0

    r = board.rules
    added: List[TrackSeg] = []
    inner_safe = board.outline.buffer(-(r.clearance_copper_edge + 2.0))

    # Index all routed copper by net for fast nearest-neighbour queries
    copper_by_net: Dict[str, List[Tuple[BaseGeometry, int]]] = {}
    for j, seg in enumerate(result.tracks):
        if seg.net:
            copper_by_net.setdefault(seg.net, []).append((seg.to_geom(), j))
    for v in result.vias:
        if v.net:
            copper_by_net.setdefault(v.net, []).append((v.copper_geom(), -1))
    # One R-tree per net: each island only measures nearby same-net copper
    # instead of every copper piece on the net.
    copper_trees: Dict[str, STRtree] = {
        net: STRtree([g for g, _ in lst]) for net, lst in copper_by_net.items()
    }

    # Pads bucketed by net and a 0.2 mil cell. A pad within 0.2 mil on each
    # axis lies in this cell or one of its eight neighbours, so the exact
    # 0.2 mil match test below stays unchanged.
    _CELL = 0.2
    pads_by_cell: Dict[Tuple[int, int, str], List[Tuple[int, object]]] = {}
    for pi, p in enumerate(board.pads):
        cell = (int(math.floor(p.x / _CELL)), int(math.floor(p.y / _CELL)), p.net)
        pads_by_cell.setdefault(cell, []).append((pi, p))

    foreign_by_layer: Dict[int, List[BaseGeometry]] = {li: [] for li in range(board.num_layers)}
    for p in board.pads:
        for li in p.layers:
            foreign_by_layer[li].append(p.shape_geom)
    for seg in result.tracks:
        foreign_by_layer[seg.layer].append(seg.to_geom())
    for v in result.vias:
        for li in range(board.num_layers):
            if v.spans_layer(li):
                foreign_by_layer[li].append(v.copper_geom())
    foreign_trees = {li: STRtree(g) for li, g in foreign_by_layer.items() if g}

    for v in islands:
        net = v.net_a
        # Nearest same-net pad, resolved through the cell hash. Lowest pad
        # index wins, matching the original forward scan order.
        ix = int(math.floor(v.x / _CELL))
        iy = int(math.floor(v.y / _CELL))
        rep = None
        rep_pi = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for pi, p in pads_by_cell.get((ix + dx, iy + dy, net), ()):
                    if abs(p.x - v.x) < 0.2 and abs(p.y - v.y) < 0.2:
                        if rep_pi is None or pi < rep_pi:
                            rep, rep_pi = p, pi
        if rep is None:
            continue

        candidates = copper_by_net.get(net, [])
        cu_tree = copper_trees.get(net)
        if not candidates or cu_tree is None:
            continue
        rep_geom = rep.shape_geom
        best = None  # (distance, geom, index)
        for idx in cu_tree.query(rep_geom.buffer(max_bridge_mil)):
            i = int(idx)
            geom = candidates[i][0]
            d = rep_geom.distance(geom)
            if d < 0.05 or d > max_bridge_mil:
                continue
            if best is None or d < best[0] or (d == best[0] and i < best[2]):
                best = (d, geom, i)
        if best is None:
            continue

        d, target_geom = best[0], best[1]
        p0 = Point(rep.x, rep.y)
        _, p1 = nearest_points(p0, target_geom)
        for li in rep.layers:
            bridge_pts = ((p0.x, p0.y), (p1.x, p1.y))
            bridge = LineString(bridge_pts).buffer(max(3.0, r.track_width_min * 0.5), cap_style=1)
            if not inner_safe.is_empty and not inner_safe.contains(bridge):
                continue
            tree = foreign_trees.get(li)
            legal = True
            if tree is not None:
                for idx in tree.query(bridge.buffer(r.clearance_track_track + 1.0)):
                    fg = foreign_by_layer[li][int(idx)]
                    if fg.distance(bridge) + 0.05 < r.clearance_track_track:
                        legal = False
                        break
            if legal:
                added.append(TrackSeg(net=net, layer=li, pts=bridge_pts,
                                      width=max(r.track_width_min, r.track_width_default),
                                      source_tag="stitch"))
                break

    result.tracks.extend(added)
    return len(added)
