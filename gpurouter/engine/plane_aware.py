"""S4-1 · Plane/Pour-aware pad access.

A mature multilayer PCB connects GND/power with copper pours, not with long
signal traces. For every net that owns at least one pour (`BoardIR.pour_nets`)
this module gives pads *verified* access to that pour:

* a through-hole pad whose barrel sits inside the pour outline is already
  connected;
* an isolated surface-mount pad receives a legal pad-adjacent via (<= 50 mil)
  with a short neck - but only when the via itself lands inside the pour
  outline, so a partial pour can never fake a connection;
* a pad physically covered by a same-layer pour of its own net is a last-resort
  fallback when no via can be placed.

Every candidate via/track is checked against foreign copper, keepouts (honouring
their layer list and wire/via kind), the board edge, and all drill barrels
(including same-net holes) before acceptance. Vias span the whole stack, so
they are checked against copper on every layer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from ..core.ir import BoardIR, Keepout, Pad, TrackSeg, ViaInst
from ..core.constraints import ConstraintsSet
from .fanout import FanoutPlan

XY = Tuple[float, float]
BBox = Tuple[float, float, float, float]


def _batch_track_geoms(segs: Sequence[TrackSeg]) -> List[BaseGeometry]:
    if not segs:
        return []
    out: List[Optional[BaseGeometry]] = [None] * len(segs)
    idx = [i for i, s in enumerate(segs) if len(s.pts) >= 2]
    if idx:
        lines = np.empty(len(idx), dtype=object)
        for k, i in enumerate(idx):
            lines[k] = LineString(segs[i].pts)
        radii = np.asarray([segs[i].width * 0.5 for i in idx], dtype=np.float64)
        buffered = shapely.buffer(lines, radii, quad_segs=8, cap_style="round", join_style="round")
        for k, i in enumerate(idx):
            out[i] = buffered[k]
    for i, s in enumerate(segs):
        if out[i] is None:
            out[i] = s.to_geom()
    return out  # type: ignore[return-value]


def _batch_via_copper(vias: Sequence[ViaInst]) -> List[BaseGeometry]:
    if not vias:
        return []
    xs = np.asarray([v.x for v in vias], dtype=np.float64)
    ys = np.asarray([v.y for v in vias], dtype=np.float64)
    radii = np.asarray([v.diameter * 0.5 for v in vias], dtype=np.float64)
    return list(shapely.buffer(shapely.points(xs, ys), radii, quad_segs=12))


@dataclass
class PlaneAccessReport:
    plane_nets: List[str]
    pads_already_on_plane: int = 0
    pads_on_pour_surface: int = 0
    plane_vias_added: int = 0
    fanout_stubs_added: int = 0
    pads_without_plane_access: int = 0
    plane_pad_ids: Set[int] = None  # type: ignore[assignment]

    def as_dict(self) -> dict:
        return {
            "plane_nets": self.plane_nets,
            "pads_already_on_plane": self.pads_already_on_plane,
            "pads_on_pour_surface": self.pads_on_pour_surface,
            "plane_vias_added": self.plane_vias_added,
            "fanout_stubs_added": self.fanout_stubs_added,
            "pads_without_plane_access": self.pads_without_plane_access,
            "plane_connected_pads": len(self.plane_pad_ids or ()),
        }


class _PourIndex:
    """Per-net pour geometry, pre-shrunk by the required copper margin."""

    def __init__(self, board: BoardIR) -> None:
        self.raw: Dict[str, List[Tuple[int, BaseGeometry]]] = {}
        for pr in board.pour_regions:
            if pr.geom is None or pr.geom.is_empty:
                continue
            self.raw.setdefault(pr.net, []).append((pr.layer, pr.geom))
        self._cache: Dict[Tuple[str, float], List[Tuple[int, BaseGeometry, BBox]]] = {}

    def _shrunk(self, net: str, margin: float) -> List[Tuple[int, BaseGeometry, BBox]]:
        key = (net, round(margin, 3))
        cached = self._cache.get(key)
        if cached is None:
            out: List[Tuple[int, BaseGeometry, BBox]] = []
            for layer, g in self.raw.get(net, ()):
                s = g.buffer(-margin) if margin > 0 else g
                if s is not None and not s.is_empty:
                    shapely.prepare(s)
                    out.append((layer, s, s.bounds))
            self._cache[key] = out
            cached = out
        return cached

    def covers(self, net: str, x: float, y: float, margin: float = 0.0) -> bool:
        pt: Optional[Point] = None
        for _, g, (bx0, by0, bx1, by1) in self._shrunk(net, margin):
            if x < bx0 or x > bx1 or y < by0 or y > by1:
                continue
            if pt is None:
                pt = Point(x, y)
            if g.covers(pt):
                return True
        return False

    def covers_on_layers(self, net: str, x: float, y: float, layers: Sequence[int],
                         margin: float = 0.0) -> bool:
        want = {int(v) for v in layers}
        pt: Optional[Point] = None
        for layer, g, (bx0, by0, bx1, by1) in self._shrunk(net, margin):
            if layer not in want:
                continue
            if x < bx0 or x > bx1 or y < by0 or y > by1:
                continue
            if pt is None:
                pt = Point(x, y)
            if g.covers(pt):
                return True
        return False


class _PlaneJudge:
    def __init__(self, board: BoardIR, fanout: FanoutPlan) -> None:
        self.board = board
        r = board.rules
        self.req = max(
            r.clearance_pad_track, r.clearance_track_track, r.clearance_via_track,
            r.clearance_via_via, r.clearance_hole_track, r.clearance_hole_hole,
            r.clearance_keepout,
        )
        self.hole_req = r.clearance_hole_hole - 0.08
        self.edge_safe = board.outline.buffer(-(r.clearance_copper_edge - 0.08))
        if not self.edge_safe.is_empty:
            shapely.prepare(self.edge_safe)
            self._edge_bounds: Optional[BBox] = self.edge_safe.bounds
        else:
            self._edge_bounds = None
        self._edge_safe_shrunk: Dict[float, Tuple[Optional[BaseGeometry], Optional[BBox]]] = {}

        # Each item: (net, is_keepout, kind, geom, layer_key, minx, miny, maxx, maxy)
        self.items: List[Tuple[str, bool, str, BaseGeometry, str, float, float, float, float]] = []
        self.geoms: List[BaseGeometry] = []
        self._rebuild_every = 128

        for p in board.pads:
            g = p.shape_geom
            bx0, by0, bx1, by1 = g.bounds
            for layer in (p.layers or (0,)):
                self.items.append((p.net, False, "pad", g, str(layer), bx0, by0, bx1, by1))
                self.geoms.append(g)

        all_vias = list(board.fixed_vias) + list(fanout.vias)
        via_coppers = _batch_via_copper(all_vias)
        for v, g in zip(all_vias, via_coppers):
            bx0, by0, bx1, by1 = g.bounds
            self.items.append((v.net, False, "via", g, "all", bx0, by0, bx1, by1))
            self.geoms.append(g)

        all_tracks = list(board.fixed_tracks) + list(fanout.tracks)
        track_geoms = _batch_track_geoms(all_tracks)
        for seg, g in zip(all_tracks, track_geoms):
            bx0, by0, bx1, by1 = g.bounds
            self.items.append((seg.net, False, "track", g, str(seg.layer), bx0, by0, bx1, by1))
            self.geoms.append(g)

        for ko in board.keepouts:
            g = ko.geom
            bx0, by0, bx1, by1 = g.bounds
            layers = ko.layers or tuple(range(board.num_layers))
            ko_net = ko.net or "__KEEPOUT__"
            ko_kind = ko.kind or "all"
            for layer in layers:
                self.items.append((ko_net, True, ko_kind, g, str(layer), bx0, by0, bx1, by1))
                self.geoms.append(g)

        self.tree = STRtree(self.geoms) if self.geoms else None
        self._tree_cover = len(self.geoms)

        # Spatial hash grid for drills: every drill is a circle (x, y, r, quad_segs).
        # Gives O(1) float-only clearance checks with exact Shapely fallback only
        # in the ~0.04 mil polygonisation band.
        raw_drills: List[Tuple[float, float, float, int]] = []
        max_r = r.via_drill_default * 0.5
        for p in board.pads:
            if p.drill_diameter > 0:
                pr = p.drill_diameter * 0.5
                raw_drills.append((p.x, p.y, pr, 10))
                if pr > max_r:
                    max_r = pr
        for v in all_vias:
            if v.drill > 0:
                vr = v.drill * 0.5
                raw_drills.append((v.x, v.y, vr, 12))
                if vr > max_r:
                    max_r = vr
        self._max_drill_r = max_r
        self._drill_cell = max(16.0, self.hole_req + 2.0 * max_r)
        self._drill_inv_cell = 1.0 / self._drill_cell
        self._drill_grid: Dict[Tuple[int, int], List[Tuple[float, float, float, int]]] = {}
        floor = math.floor
        inv = self._drill_inv_cell
        for entry in raw_drills:
            cell = (floor(entry[0] * inv), floor(entry[1] * inv))
            self._drill_grid.setdefault(cell, []).append(entry)

    def _add(self, net: str, group: str, kind: str, layer_key: str, geom: BaseGeometry) -> None:
        bx0, by0, bx1, by1 = geom.bounds
        self.items.append((net, group == "keepout", kind, geom, layer_key, bx0, by0, bx1, by1))
        self.geoms.append(geom)
        if len(self.geoms) - self._tree_cover >= self._rebuild_every:
            self.tree = STRtree(self.geoms)
            self._tree_cover = len(self.geoms)

    def _get_edge_safe_shrunk(self, radius: float) -> Tuple[Optional[BaseGeometry], Optional[BBox]]:
        key = round(radius, 3)
        entry = self._edge_safe_shrunk.get(key)
        if entry is None:
            if self.edge_safe.is_empty:
                entry = (None, None)
            else:
                s = self.edge_safe.buffer(-radius)
                if s is not None and not s.is_empty:
                    shapely.prepare(s)
                    entry = (s, s.bounds)
                else:
                    entry = (None, None)
            self._edge_safe_shrunk[key] = entry
        return entry

    # -- geometry queries -------------------------------------------------
    def _conflicts(self, net: str, geom: BaseGeometry, layer_keys: Optional[Set[str]],
                   skip_keepout_kinds: Set[str]) -> bool:
        threshold = self.req + 0.30
        items = self.items
        if self.tree is not None and self._tree_cover:
            for idx in self.tree.query(geom, predicate="dwithin", distance=threshold).tolist():
                o_net, is_ko, kind, g, lkey, _, _, _, _ = items[idx]
                if layer_keys is not None and lkey not in layer_keys and lkey != "all":
                    continue
                if is_ko:
                    if kind in skip_keepout_kinds:
                        continue
                elif o_net == net:
                    continue
                if geom.distance(g) < threshold:
                    return True
        if self._tree_cover < len(items):
            gx0, gy0, gx1, gy1 = geom.bounds
            qx0, qy0, qx1, qy1 = gx0 - threshold, gy0 - threshold, gx1 + threshold, gy1 + threshold
            for idx in range(self._tree_cover, len(items)):
                o_net, is_ko, kind, g, lkey, bx0, by0, bx1, by1 = items[idx]
                if qx1 < bx0 or qx0 > bx1 or qy1 < by0 or qy0 > by1:
                    continue
                if layer_keys is not None and lkey not in layer_keys and lkey != "all":
                    continue
                if is_ko:
                    if kind in skip_keepout_kinds:
                        continue
                elif o_net == net:
                    continue
                if geom.distance(g) < threshold:
                    return True
        return False

    def track_ok(self, net: str, geom: BaseGeometry, layer: int) -> bool:
        if self.edge_safe.is_empty or not self.edge_safe.covers(geom):
            return False
        return not self._conflicts(net, geom, {str(layer)}, {"via"})

    def via_ok(self, net: str, geom: BaseGeometry) -> bool:
        if self.edge_safe.is_empty or not self.edge_safe.covers(geom):
            return False
        return not self._conflicts(net, geom, None, {"wire"})

    def via_ok_circle(self, net: str, x: float, y: float, radius: float) -> bool:
        if self._edge_bounds is None:
            return False
        ex0, ey0, ex1, ey1 = self._edge_bounds
        if x - radius < ex0 or x + radius > ex1 or y - radius < ey0 or y + radius > ey1:
            return False
        pt = Point(x, y)
        vg: Optional[BaseGeometry] = None
        edge_shrunk, es_bounds = self._get_edge_safe_shrunk(radius)
        if not (
            edge_shrunk is not None
            and es_bounds is not None
            and es_bounds[0] <= x <= es_bounds[2]
            and es_bounds[1] <= y <= es_bounds[3]
            and edge_shrunk.covers(pt)
        ):
            if not self.edge_safe.covers(pt):
                return False
            vg = pt.buffer(radius, quad_segs=12)
            if not self.edge_safe.covers(vg):
                return False

        threshold = self.req + 0.30
        q_dist = threshold + radius
        inner_thresh = threshold + radius * 0.995
        items = self.items

        if self.tree is not None and self._tree_cover:
            for idx in self.tree.query(pt, predicate="dwithin", distance=q_dist).tolist():
                o_net, is_ko, kind, g, _, _, _, _, _ = items[idx]
                if is_ko:
                    if kind == "wire":
                        continue
                elif o_net == net:
                    continue
                dp = pt.distance(g)
                if dp >= q_dist:
                    continue
                if dp < inner_thresh:
                    return False
                if vg is None:
                    vg = pt.buffer(radius, quad_segs=12)
                if vg.distance(g) < threshold:
                    return False

        if self._tree_cover < len(items):
            qx0, qy0, qx1, qy1 = x - q_dist, y - q_dist, x + q_dist, y + q_dist
            for idx in range(self._tree_cover, len(items)):
                o_net, is_ko, kind, g, _, bx0, by0, bx1, by1 = items[idx]
                if qx1 < bx0 or qx0 > bx1 or qy1 < by0 or qy0 > by1:
                    continue
                if is_ko:
                    if kind == "wire":
                        continue
                elif o_net == net:
                    continue
                dp = pt.distance(g)
                if dp >= q_dist:
                    continue
                if dp < inner_thresh:
                    return False
                if vg is None:
                    vg = pt.buffer(radius, quad_segs=12)
                if vg.distance(g) < threshold:
                    return False

        return True

    def drill_ok(self, net: str, x: float, y: float, diameter: float) -> bool:
        if not self._drill_grid:
            return True
        r = diameter * 0.5
        hole_req = self.hole_req
        inv = self._drill_inv_cell
        max_search = r + self._max_drill_r + hole_req
        span = max(1, int(math.ceil(max_search * inv)))
        cx = math.floor(x * inv)
        cy = math.floor(y * inv)
        grid = self._drill_grid
        drill_geom: Optional[BaseGeometry] = None
        for gx in range(cx - span, cx + span + 1):
            for gy in range(cy - span, cy + span + 1):
                bucket = grid.get((gx, gy))
                if not bucket:
                    continue
                for dx, dy, dr, qsegs in bucket:
                    outer = r + dr + hole_req
                    if outer <= 0.0:
                        continue
                    ddx = x - dx
                    ddy = y - dy
                    d2 = ddx * ddx + ddy * ddy
                    if d2 >= outer * outer:
                        continue
                    inner = (r + dr) * 0.995 + hole_req
                    if inner > 0.0 and d2 < inner * inner:
                        return False
                    if drill_geom is None:
                        drill_geom = Point(x, y).buffer(r, quad_segs=12)
                    if drill_geom.distance(Point(dx, dy).buffer(dr, quad_segs=qsegs)) < hole_req:
                        return False
        return True

    def register_via(self, net: str, x: float, y: float, diameter: float, drill: float) -> None:
        self._add(net, "copper", "via", "all", Point(x, y).buffer(diameter * 0.5, quad_segs=12))
        if drill > 0.0:
            dr = drill * 0.5
            if dr > self._max_drill_r:
                self._max_drill_r = dr
            cell = (math.floor(x * self._drill_inv_cell), math.floor(y * self._drill_inv_cell))
            self._drill_grid.setdefault(cell, []).append((x, y, dr, 12))

    def register_track(self, net: str, geom: BaseGeometry, layer: int) -> None:
        self._add(net, "copper", "track", str(layer), geom)


def plan_plane_access(
    board: BoardIR,
    constraints: ConstraintsSet,
    fanout: FanoutPlan,
    max_offset_mil: float = 50.0,
    step_mil: float = 5.0,
) -> PlaneAccessReport:
    """Attach every plane-net pad to its pour; return the ids that need no trace."""
    report = PlaneAccessReport(plane_nets=sorted(board.pour_nets), plane_pad_ids=set())
    if not board.pour_nets:
        return report

    judge = _PlaneJudge(board, fanout)
    pour = _PourIndex(board)
    diameter = board.rules.via_diameter_default
    drill = board.rules.via_drill_default
    via_r = diameter * 0.5
    offsets: List[XY] = [(0.0, 0.0)]
    steps = int(max_offset_mil / max(1.0, step_mil))
    for k in range(1, steps + 1):
        d = k * step_mil
        offsets.extend([(d, 0.0), (-d, 0.0), (0.0, d), (0.0, -d),
                        (d * 0.707, d * 0.707), (-d * 0.707, d * 0.707),
                        (d * 0.707, -d * 0.707), (-d * 0.707, -d * 0.707)])
    for net in sorted(board.pour_nets):
        pids = sorted(board.nets.get(net, []))
        if len(pids) < 2:
            continue
        nc = constraints.per_net.get(net)
        if nc is not None:
            nc.pour_instead_of_route = True
            nc.use_plane_via = True
        for pid in pids:
            pad = board.pads[pid]
            if pad.is_through_hole and pour.covers(net, pad.x, pad.y, margin=max(drill, 1.0) * 0.5):
                report.pads_already_on_plane += 1
                report.plane_pad_ids.add(pid)
                continue
            neck = min(max(5.0, nc.neck_width_mil if nc else 6.0), 12.0)
            placed = False
            cand = offsets if not pad.is_through_hole else offsets[1:]
            for ox, oy in cand:
                vx, vy = pad.x + ox, pad.y + oy
                # The via must really land inside this net's pour copper.
                if not pour.covers(net, vx, vy, margin=via_r):
                    continue
                if not judge.drill_ok(net, vx, vy, drill):
                    continue
                if not judge.via_ok_circle(net, vx, vy, via_r):
                    continue
                if ox * ox + oy * oy > 0.01:
                    stub = LineString([(pad.x, pad.y), (vx, vy)]).buffer(neck * 0.5, quad_segs=8)
                    if not judge.track_ok(net, stub, 0):
                        continue
                    fanout.tracks.append(TrackSeg(
                        net=net, layer=0, pts=((pad.x, pad.y), (vx, vy)),
                        width=neck, source_tag="plane_via_stub",
                    ))
                    judge.register_track(net, stub, 0)
                    report.fanout_stubs_added += 1
                fanout.vias.append(ViaInst(
                    net=net, x=vx, y=vy, diameter=diameter, drill=drill,
                    start_layer=0, end_layer=board.num_layers - 1,
                    source_tag="plane_via",
                ))
                judge.register_via(net, vx, vy, diameter, drill)
                report.plane_vias_added += 1
                report.plane_pad_ids.add(pid)
                placed = True
                break
            if not placed:
                # Same-layer pour physically touches the pad: only this legal
                # fallback may exempt it from a board-wide trace.
                if pour.covers_on_layers(net, pad.x, pad.y, pad.layers, margin=0.0):
                    report.pads_on_pour_surface += 1
                    report.plane_pad_ids.add(pid)
                else:
                    report.pads_without_plane_access += 1
    return report
