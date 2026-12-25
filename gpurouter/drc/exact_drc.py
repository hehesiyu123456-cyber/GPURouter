"""Exact Offline Geometry & Connectivity DRC Referee (`ExactDRC`).

Uses `Shapely 2.x` (GEOS C++ spatial kernel + `STRtree` R-tree index) to perform:
1. Exact physical-layer electrical connectivity graph analysis per net:
   - Detects unconnected pin islands (`Unconnected Pin`)
   - Detects floating/dangling trace stubs or orphaned vias (`Dangling Copper`)
   - Enforces physical pad layers (an inner-layer wire at an SMD pad coordinate
     with NO via does NOT count as connected!)
2. Exact copper & drill clearance verification per layer:
   - `Track to Track`, `Track to Via`, `SMD/TH Pad to Track`, `Pad to Via`,
     `Via to Via`, `Hole to Track` (drill barrel to foreign copper),
     `Keepout to Copper`, and `Board Edge Clearance`
   - Separates pre-existing `Same Footprint Pad Clearance` from routing violations.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from ..core.ir import BoardIR, DRCReport, DRCViolation, Pad, RouteResult, TrackSeg, ViaInst


@dataclass
class _Prim:
    kind: str               # 'pad' | 'track' | 'via' | 'hole' | 'keepout'
    net: str
    layer: int
    geom: BaseGeometry
    component: str = ""
    is_routed: bool = False
    node_id: int = -1       # index inside per-net union-find


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _pair_sub_type(ka: str, kb: str) -> str:
    s = tuple(sorted((ka, kb)))
    mapping = {
        ("track", "track"): "Track to Track",
        ("track", "via"): "Track to Via",
        ("pad", "track"): "Pad to Track",
        ("pad", "via"): "Pad to Via",
        ("via", "via"): "Via to Via",
        ("hole", "track"): "Hole to Track",
        ("hole", "via"): "Hole to Via",
        ("hole", "pad"): "Hole to Pad",
        ("hole", "hole"): "Hole to Hole",
    }
    if "keepout" in s:
        return "Slot Region to Copper"
    return mapping.get(s, f"{ka} to {kb}")


def _required_clearance(board: BoardIR, pa: _Prim, pb: _Prim) -> float:
    r = board.rules
    kinds = {pa.kind, pb.kind}
    if "keepout" in kinds:
        return r.clearance_keepout
    if pa.kind == "hole" and pb.kind == "hole":
        return r.clearance_hole_hole
    if "hole" in kinds:
        return r.clearance_hole_track
    if kinds == {"track"}:
        return r.clearance_track_track
    if "via" in kinds and "track" in kinds:
        return r.clearance_via_track
    if "pad" in kinds:
        return r.clearance_pad_track
    return r.clearance_via_via


def check_board_drc(
    board: BoardIR,
    result: Optional[RouteResult] = None,
    include_fixed: bool = True,
    include_same_footprint: bool = False,
    touch_tol_mil: float = 0.05,
    clearance_eps_mil: float = 0.08,
) -> DRCReport:
    """Run exact connectivity + geometric clearance audit."""
    t0 = time.perf_counter()
    tracks: List[TrackSeg] = result.all_tracks(board, include_fixed=include_fixed) if result else list(board.fixed_tracks)
    vias: List[ViaInst] = result.all_vias(board, include_fixed=include_fixed) if result else list(board.fixed_vias)

    violations: List[DRCViolation] = []

    # ------------------------------------------------------------------
    # 1. Exact Per-Layer Electrical Connectivity Audit
    # ------------------------------------------------------------------
    tracks_by_net: Dict[str, List[Tuple[TrackSeg, BaseGeometry]]] = {}
    for seg in tracks:
        if seg.net:
            tracks_by_net.setdefault(seg.net, []).append((seg, seg.to_geom()))

    vias_by_net: Dict[str, List[Tuple[ViaInst, BaseGeometry]]] = {}
    for v in vias:
        if v.net:
            end_l = board.num_layers - 1 if v.end_layer < 0 else v.end_layer
            v_norm = ViaInst(v.net, v.x, v.y, v.diameter, v.drill, v.start_layer, end_l, v.padstack, v.locked, v.source_tag)
            vias_by_net.setdefault(v.net, []).append((v_norm, v_norm.copper_geom()))

    for net_name, pad_ids in board.routable_nets().items():
        net_pads: List[Pad] = [board.pads[pid] for pid in pad_ids]
        net_segs = tracks_by_net.get(net_name, [])
        net_vias = vias_by_net.get(net_name, [])

        # Nodes: [0 .. P-1] = pads, [P .. P+T-1] = tracks, [P+T .. P+T+V-1] = vias
        npads, nsegs, nvias = len(net_pads), len(net_segs), len(net_vias)
        uf = _UnionFind(npads + nsegs + nvias)

        for li in range(board.num_layers):
            layer_geoms: List[BaseGeometry] = []
            layer_nodes: List[int] = []

            for i, p in enumerate(net_pads):
                if li in p.layers:
                    layer_geoms.append(p.shape_geom.buffer(touch_tol_mil))
                    layer_nodes.append(i)
            for j, (seg, g) in enumerate(net_segs):
                if seg.layer == li:
                    layer_geoms.append(g.buffer(touch_tol_mil))
                    layer_nodes.append(npads + j)
            for k, (v, g) in enumerate(net_vias):
                if v.spans_layer(li):
                    layer_geoms.append(g.buffer(touch_tol_mil))
                    layer_nodes.append(npads + nsegs + k)

            if len(layer_geoms) < 2:
                continue
            tree = STRtree(layer_geoms)
            pairs = tree.query(layer_geoms, predicate="intersects")
            for a_idx, b_idx in zip(pairs[0], pairs[1]):
                if a_idx < b_idx:
                    uf.union(layer_nodes[int(a_idx)], layer_nodes[int(b_idx)])

        # Group pads by connected component
        comp_pads: Dict[int, List[Pad]] = {}
        for i, p in enumerate(net_pads):
            comp_pads.setdefault(uf.find(i), []).append(p)

        if len(comp_pads) > 1:
            # Largest island is reference; each remaining island produces 1 Connection Error (matches EDA spanning-tree deficit)
            islands = sorted(comp_pads.values(), key=len, reverse=True)
            for isl in islands[1:]:
                rep = isl[0]
                lname = board.layers[rep.layers[0]].name if rep.layers else "TopLayer"
                violations.append(
                    DRCViolation(
                        category="Connection Error",
                        sub_type="Unconnected Pin",
                        net_a=net_name,
                        net_b=net_name,
                        layer=lname,
                        x=round(rep.x, 3),
                        y=round(rep.y, 3),
                        detail=f"Pad {rep.ref} island ({len(isl)} pins) disconnected from main net {net_name}",
                    )
                )

        pad_roots = set(comp_pads.keys())
        for j, (seg, _) in enumerate(net_segs):
            if uf.find(npads + j) not in pad_roots:
                mx, my = seg.pts[0]
                violations.append(
                    DRCViolation(
                        category="Connection Error",
                        sub_type="Dangling Copper",
                        net_a=net_name,
                        net_b=net_name,
                        layer=board.layers[seg.layer].name,
                        x=round(mx, 3),
                        y=round(my, 3),
                        detail=f"Floating track on {net_name} not reaching any valid layer pad",
                    )
                )
        for k, (v, _) in enumerate(net_vias):
            if uf.find(npads + nsegs + k) not in pad_roots:
                violations.append(
                    DRCViolation(
                        category="Connection Error",
                        sub_type="Dangling Copper",
                        net_a=net_name,
                        net_b=net_name,
                        layer="MultiLayer",
                        x=round(v.x, 3),
                        y=round(v.y, 3),
                        detail=f"Orphaned via on {net_name} at ({v.x:.1f}, {v.y:.1f})",
                    )
                )

    # ------------------------------------------------------------------
    # 2. Exact Per-Layer Clearance & Board Edge Audit
    # ------------------------------------------------------------------
    max_req = max(
        board.rules.clearance_pad_track,
        board.rules.clearance_track_track,
        board.rules.clearance_via_track,
        board.rules.clearance_hole_track,
        board.rules.clearance_hole_hole,
        board.rules.clearance_keepout,
    )
    inner_safe = board.outline.buffer(-(board.rules.clearance_copper_edge - clearance_eps_mil))

    seen_clearance_keys = set()
    for li in range(board.num_layers):
        lname = board.layers[li].name
        prims: List[_Prim] = []

        for p in board.pads:
            if li in p.layers:
                prims.append(_Prim("pad", p.net or f"__UNCONN_PAD_{p.pad_id}", li, p.shape_geom, component=p.component))
            if p.drill_diameter > 0.0:
                prims.append(
                    _Prim(
                        "hole",
                        p.net or f"__UNCONN_HOLE_{p.pad_id}",
                        li,
                        p.shape_geom.centroid.buffer(p.drill_diameter * 0.5, quad_segs=10),
                        component=p.component,
                    )
                )

        for seg, g in (item for sub in tracks_by_net.values() for item in sub):
            if seg.layer == li:
                prims.append(_Prim("track", seg.net, li, g, is_routed=(not seg.locked)))
                if not seg.locked and not inner_safe.is_empty and not inner_safe.contains(g):
                    dist_edge = board.outline.exterior.distance(g)
                    if dist_edge + clearance_eps_mil < board.rules.clearance_copper_edge:
                        mx, my = seg.pts[0]
                        violations.append(
                            DRCViolation(
                                category="Clearance Error",
                                sub_type="Copper to Board Edge",
                                net_a=seg.net,
                                net_b="BOARD_EDGE",
                                layer=lname,
                                x=round(mx, 3),
                                y=round(my, 3),
                                measured_mil=round(dist_edge, 3),
                                required_mil=board.rules.clearance_copper_edge,
                            )
                        )

        for v, cg in (item for sub in vias_by_net.values() for item in sub):
            if v.spans_layer(li):
                prims.append(_Prim("via", v.net, li, cg, is_routed=(not v.locked)))
                prims.append(_Prim("hole", v.net, li, v.drill_geom(), is_routed=(not v.locked)))

        for ko in board.keepouts:
            if li in ko.layers:
                prims.append(_Prim("keepout", ko.net or "__KEEPOUT__", li, ko.geom))

        if len(prims) < 2:
            continue

        expanded = [pr.geom.buffer(max_req * 0.52) for pr in prims]
        tree = STRtree(expanded)
        cand = tree.query(expanded, predicate="intersects")
        for i_raw, j_raw in zip(cand[0], cand[1]):
            i, j = int(i_raw), int(j_raw)
            if i >= j:
                continue
            pa, pb = prims[i], prims[j]
            same_hole_pair = (pa.kind == "hole" and pb.kind == "hole" and (pa.is_routed or pb.is_routed))
            if pa.net == pb.net and pa.kind != "keepout" and pb.kind != "keepout" and not same_hole_pair:
                continue
            if same_hole_pair and pa.geom.centroid.distance(pb.geom.centroid) < 0.05:
                continue  # identical via/hole object
            # Skip static pad-to-pad / keepout-to-pad unless requested
            if not pa.is_routed and not pb.is_routed:
                if pa.component and pa.component == pb.component and include_same_footprint:
                    pass
                else:
                    continue

            req = _required_clearance(board, pa, pb)
            dist = pa.geom.distance(pb.geom)
            if dist + clearance_eps_mil < req:
                sub = _pair_sub_type(pa.kind, pb.kind)
                ca, cb = pa.geom.centroid, pb.geom.centroid
                vx, vy = round(0.5 * (ca.x + cb.x), 2), round(0.5 * (ca.y + cb.y), 2)
                dedup = (sub, tuple(sorted((pa.net, pb.net))), int(round(vx / 4.0)), int(round(vy / 4.0)))
                if dedup in seen_clearance_keys:
                    continue
                seen_clearance_keys.add(dedup)
                cat = (
                    "Clearance Error in the same footprint"
                    if (pa.component and pa.component == pb.component and not pa.is_routed and not pb.is_routed)
                    else "Clearance Error"
                )
                violations.append(
                    DRCViolation(
                        category=cat,
                        sub_type=sub,
                        net_a=pa.net,
                        net_b=pb.net,
                        layer=lname,
                        x=vx,
                        y=vy,
                        measured_mil=round(dist, 3),
                        required_mil=round(req, 3),
                    )
                )

    counts = dict(Counter(v.category for v in violations))
    sub_counts = dict(Counter(v.sub_type for v in violations))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return DRCReport(
        passed=(len(violations) == 0),
        total=len(violations),
        counts=counts,
        sub_counts=sub_counts,
        violations=violations,
        elapsed_ms=dt_ms,
    )
