"""Stage 1 — High-Density Component Fanout & Via-in-Pad Planner (`C1`).

Solves the #1 real-world PCB autorouting blocker: fine-pitch SMD packages
(0.4 mm dual-ring QFN-60 like XU316 `U3`, 0.5 mm LQFP-48 `U4`, Type-C `USB2`,
MSOP/TSSOP/SOIC) where standard grid expansion is choked by inter-pad clearance.

Two clean, geometry-verified mechanisms:
1. **Enclosed Pad / Thermal EP / Inner Power Bar Via-in-Pad**:
   Detects interior SMD pads surrounded on >=3 sides by sibling pads of the same
   component (e.g., `U3.65` center GND pad and `U3.61..64` inner `0V9_D` bars)
   and places exact `Shapely`-verified through-vias inside the pad, giving instant
   access to all inner/bottom copper layers with zero top-layer congestion.
2. **Fine-Pitch Perimeter Escape Stubs**:
   Detects SMD pads whose edge-to-edge gap to a neighbor pad is tight (`< 22 mil`),
   computes outward escape rays, snaps the escaped endpoint `(tx, ty)` onto the
   exact routing grid `(gx, gy)`, and validates every `neck_width` (`5.6 mil`)
   escape stub against all foreign pads, holes, keepouts, and prior fanout stubs.
"""
from __future__ import annotations

import collections
import math
import os
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import shapely

from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from ..core.constraints import ConstraintsSet
from ..core.ir import BoardIR, Pad, TrackSeg, ViaInst
from ..dfm_rules import floor_for


@dataclass
class BGAGrid:
    """A detected regular ball-grid array on one component / copper layer."""

    component: str
    layer: int
    pads: Dict[Tuple[int, int], Pad]
    pitch_x: float
    pitch_y: float
    row_min: int
    row_max: int
    col_min: int
    col_max: int
    center_x: float
    center_y: float

    @property
    def rows(self) -> int:
        return self.row_max - self.row_min + 1

    @property
    def cols(self) -> int:
        return self.col_max - self.col_min + 1

    def ring_of(self, row: int, col: int) -> int:
        """0-based distance from the nearest array edge (0 = outermost ring)."""
        return min(row - self.row_min, self.row_max - row, col - self.col_min, self.col_max - col)


@dataclass
class TerminalAnchor:
    """Effective routing terminal for a pad after Stage-1 fanout."""
    pad_id: int
    x: float
    y: float
    layers: Tuple[int, ...]
    escaped: bool = False


@dataclass
class FanoutPlan:
    anchors: Dict[int, TerminalAnchor] = field(default_factory=dict)
    tracks: List[TrackSeg] = field(default_factory=list)
    vias: List[ViaInst] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)


def _snap_to_grid(x: float, y: float, ox: float, oy: float, pitch: float) -> Tuple[float, float]:
    gx = round((x - ox) / pitch)
    gy = round((y - oy) / pitch)
    return ox + gx * pitch, oy + gy * pitch


def _build_sibling_index(siblings: List[Pad]):
    """Build the per-component buffered sibling geometry / STRtree shared by all pads.

    The buffered array is produced in one vectorized call; Shapely 2.2.0
    ``buffer(array, 3.0)`` is bit-for-bit ``equals_exact(tol=0)`` equal to the
    per-geometry ``.buffer(3.0)`` path it replaces.  Returns ``None`` for
    components too small for the enclosure test (the old early-out), so no
    geometry is constructed in that case.
    """
    if len(siblings) < 5:
        return None
    # CRITICAL: the vectorized ``shapely.buffer`` defaults to quad_segs=8,
    # while ``geometry.buffer()`` defaults to 16.  Pass 16 explicitly to be
    # bit-for-bit equivalent (equals_exact(tol=0)) to the old per-pad path.
    buffered = shapely.buffer(np.asarray([p.shape_geom for p in siblings], dtype=object),
                              3.0, quad_segs=16)
    return buffered, [p.pad_id for p in siblings], STRtree(buffered)


def _is_enclosed_by_siblings(pad: Pad, siblings: List[Pad], sibling_index=None) -> bool:
    """Return True if all 4 cardinal rays hit sibling pads within 180 mil.

    ``hits == 4`` is intentional: the historical docstring said ">=3" but the
    shipped implementation counts four hits, and that semantic is preserved.
    ``sibling_index`` is the optional per-component prebuilt index from
    :func:`_build_sibling_index`; the two-argument form stays fully supported
    for external callers and reference comparisons.
    """
    # Preserve the old short-circuit even when a stale index is passed in.
    if len(siblings) < 5:
        return False
    if sibling_index is None:
        sibling_index = _build_sibling_index(siblings)
    if sibling_index is None:
        return False
    buffered, pad_ids, tree = sibling_index
    if len(buffered) == 0:
        return False
    px, py = pad.x, pad.y
    dirs = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
    # Emit the four rays in the original order.
    rays = np.asarray([
        LineString([(px + dx * 2.0, py + dy * 2.0), (px + dx * 180.0, py + dy * 180.0)])
        for dx, dy in dirs
    ], dtype=object)
    # Batch all four rays into a single STRtree query.  The documented 2.2
    # return form for an array input is (2, n_pairs): row 0 is the ray index,
    # row 1 the candidate geometry index.  Consuming the pairs explicitly is
    # essential -- treating the result as a ragged (4, k) array would pad
    # short rows with duplicate indices and change the candidate sets.
    pairs = tree.query(rays)  # shape (2, n_pairs)
    hit_rows = set()
    if pairs.size:
        ray_ids, geom_ids = pairs[0], pairs[1]
        for k, i in zip(ray_ids, geom_ids):
            k, i = int(k), int(i)
            if k in hit_rows:
                continue  # this ray already has a confirmed hit
            # Self-exclusion is by pad_id (the old code filtered by id before
            # buffering), never by geometry equality or array position.
            if pad_ids[i] != pad.pad_id and rays[k].intersects(buffered[i]):
                hit_rows.add(k)
                if len(hit_rows) == 4:
                    break
    return len(hit_rows) == 4


def _cluster_axis(values: List[float], tol: float) -> List[float]:
    """Cluster nearly-equal pad centres into grid rows / columns."""
    if not values:
        return []
    ordered = sorted(float(v) for v in values)
    groups: List[List[float]] = [[ordered[0]]]
    for v in ordered[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def _is_regular_pitch(centres: List[float]) -> bool:
    if len(centres) < 4:
        return False
    diffs = [b - a for a, b in zip(centres[:-1], centres[1:])]
    if min(diffs) <= 0.0:
        return False
    pitch = statistics.median(diffs)
    return all(0.78 * pitch <= d <= 1.22 * pitch for d in diffs)


def detect_bga_arrays(board: BoardIR, min_side: int = 4) -> List[BGAGrid]:
    """Detect regular BGA ball arrays (at least ``min_side`` x ``min_side``).

    A candidate must be a dense, near-square pad matrix on one SMD layer with a
    uniform pitch in both axes. QFN/LQFP perimeter rings fail the density test
    and pass-through connector fields fail the pad-shape test, so existing
    escape logic is left untouched for them.
    """
    by_comp: Dict[str, List[Pad]] = collections.defaultdict(list)
    for p in board.pads:
        if p.is_smd and p.net:
            by_comp[p.component].append(p)
    out: List[BGAGrid] = []
    for comp, pads in sorted(by_comp.items()):
        if len(pads) < min_side * min_side:
            continue
        comp_grids: List[BGAGrid] = []
        for layer in sorted({li for p in pads for li in p.layers}):
            layer_pads = [p for p in pads if layer in p.layers]
            if len(layer_pads) < min_side * min_side:
                continue
            xs = _cluster_axis([p.x for p in layer_pads], 2.0)
            ys = _cluster_axis([p.y for p in layer_pads], 2.0)
            if not _is_regular_pitch(xs) or not _is_regular_pitch(ys):
                continue
            px = statistics.median([b - a for a, b in zip(xs[:-1], xs[1:])])
            py = statistics.median([b - a for a, b in zip(ys[:-1], ys[1:])])
            if not (12.0 <= px <= 70.0 and 12.0 <= py <= 70.0):
                continue
            cells: Dict[Tuple[int, int], Pad] = {}
            for p in layer_pads:
                ci = min(range(len(xs)), key=lambda k: abs(xs[k] - p.x))
                ri = min(range(len(ys)), key=lambda k: abs(ys[k] - p.y))
                if abs(xs[ci] - p.x) > 0.2 * px or abs(ys[ri] - p.y) > 0.2 * py:
                    continue
                x0, y0, x1, y1 = p.bbox
                w, h = x1 - x0, y1 - y0
                if w <= 0 or h <= 0:
                    continue
                if not (0.65 <= w / h <= 1.55):
                    continue  # rectangular QFN leads are not BGA balls
                if not (0.35 * px <= w <= 0.90 * px and 0.35 * py <= h <= 0.90 * py):
                    continue
                cells[(ri, ci)] = p
            rows = max(r for r, _ in cells) - min(r for r, _ in cells) + 1 if cells else 0
            cols = max(c for _, c in cells) - min(c for _, c in cells) + 1 if cells else 0
            if rows < min_side or cols < min_side:
                continue
            if len(cells) < 0.55 * rows * cols:
                continue
            row_min, row_max = min(r for r, _ in cells), max(r for r, _ in cells)
            col_min, col_max = min(c for _, c in cells), max(c for _, c in cells)
            comp_grids.append(BGAGrid(
                component=comp, layer=layer, pads=cells, pitch_x=px, pitch_y=py,
                row_min=row_min, row_max=row_max, col_min=col_min, col_max=col_max,
                center_x=0.5 * (xs[col_min] + xs[col_max]),
                center_y=0.5 * (ys[row_min] + ys[row_max]),
            ))
        # One component may expose the same array on several layers; keep the
        # first (outermost) layer only to avoid duplicate vias.
        if comp_grids:
            out.append(comp_grids[0])
    return out


def _bga_signal_layer(board: BoardIR, ring: int) -> int:
    """Map a BGA ring depth onto a progressively deeper signal layer."""
    nl = board.num_layers
    desired = 2 if ring == 2 else (5 if ring == 3 else nl - 1)
    desired = max(1, min(nl - 1, desired))
    for step in range(nl):
        for candidate in (desired - step, desired + step):
            if 1 <= candidate < nl and board.layers[candidate].kind == "signal":
                return candidate
    return nl - 1


def plan_board_fanout(
    board: BoardIR,
    constraints: ConstraintsSet,
    grid_origin_x: float,
    grid_origin_y: float,
    pitch_mil: float,
) -> FanoutPlan:
    """Generate exact geometry-verified fanout vias & escape stubs."""
    plan = FanoutPlan()
    rules = board.rules
    nl = board.num_layers
    all_layers = tuple(range(nl))

    # Default anchors = original physical pad centers & layers
    for p in board.pads:
        plan.anchors[p.pad_id] = TerminalAnchor(p.pad_id, p.x, p.y, p.layers, escaped=False)

    # Build per-layer static spatial index + global drill/keepout lists
    layer_pads: Dict[int, List[Pad]] = {li: [] for li in all_layers}
    for p in board.pads:
        for li in p.layers:
            layer_pads[li].append(p)
    layer_pad_trees: Dict[int, Optional[STRtree]] = {
        li: (STRtree([p.shape_geom for p in layer_pads[li]]) if layer_pads[li] else None)
        for li in all_layers
    }

    existing_holes: List[Tuple[str, BaseGeometry]] = []
    for p in board.pads:
        if p.drill_diameter > 0.0:
            existing_holes.append((p.net, Point(p.x, p.y).buffer(p.drill_diameter * 0.5, quad_segs=10)))
    for v in board.fixed_vias:
        existing_holes.append((v.net, v.drill_geom()))

    inner_safe = board.outline.buffer(-rules.clearance_copper_edge)

    placed_copper_by_layer: Dict[int, List[Tuple[str, BaseGeometry]]] = {li: [] for li in all_layers}
    for seg in board.fixed_tracks:
        placed_copper_by_layer[seg.layer].append((seg.net, seg.to_geom()))
    for v in board.fixed_vias:
        cg = v.copper_geom()
        for li in all_layers:
            if v.spans_layer(li):
                placed_copper_by_layer[li].append((v.net, cg))

    # S6-2: index the growing fanout copper / hole lists. Previously each
    # candidate via or stub linearly compared against every previously placed
    # primitive; on the RK3566 BGA boards that was a verified ~18% of samples.
    copper_trees: Dict[int, Optional[STRtree]] = {
        li: (STRtree([g for _, g in items]) if items else None)
        for li, items in placed_copper_by_layer.items()
    }
    copper_cover = {li: len(items) for li, items in placed_copper_by_layer.items()}
    hole_tree: Optional[STRtree] = STRtree([g for _, g in existing_holes]) if existing_holes else None
    hole_cover = len(existing_holes)
    _IDX_REBUILD = 128

    def _add_copper(li: int, net: str, geom: BaseGeometry) -> None:
        placed_copper_by_layer[li].append((net, geom))
        if len(placed_copper_by_layer[li]) - copper_cover[li] >= _IDX_REBUILD:
            copper_trees[li] = STRtree([g for _, g in placed_copper_by_layer[li]])
            copper_cover[li] = len(placed_copper_by_layer[li])

    def _add_hole(net: str, geom: BaseGeometry) -> None:
        existing_holes.append((net, geom))
        nonlocal hole_tree, hole_cover
        if len(existing_holes) - hole_cover >= _IDX_REBUILD:
            hole_tree = STRtree([g for _, g in existing_holes])
            hole_cover = len(existing_holes)

    def _query_copper(li: int, geom: BaseGeometry, radius: float):
        probe = geom.buffer(radius)
        tree = copper_trees.get(li)
        if tree is not None and copper_cover[li]:
            for idx in tree.query(probe):
                yield placed_copper_by_layer[li][int(idx)]
        for entry in placed_copper_by_layer[li][copper_cover[li]:]:
            yield entry

    def _query_holes(geom: BaseGeometry, radius: float):
        probe = geom.buffer(radius)
        if hole_tree is not None and hole_cover:
            for idx in hole_tree.query(probe):
                yield existing_holes[int(idx)]
        for entry in existing_holes[hole_cover:]:
            yield entry

    def _via_legal(net: str, vx: float, vy: float, via_dia: float, via_drill: float) -> bool:
        cg = Point(vx, vy).buffer(via_dia * 0.5, quad_segs=12)
        dg = Point(vx, vy).buffer(via_drill * 0.5, quad_segs=10)
        if not inner_safe.is_empty and not inner_safe.contains(cg):
            return False
        for ko in board.keepouts:
            if ko.net != net and cg.distance(ko.geom) < rules.clearance_keepout:
                return False
        for _, hg in _query_holes(dg, rules.clearance_hole_hole):
            if dg.distance(hg) < rules.clearance_hole_hole:
                return False
        for li in all_layers:
            tree = layer_pad_trees[li]
            if tree is not None:
                for idx in tree.query(cg.buffer(rules.clearance_pad_track + 0.5)):
                    op = layer_pads[li][int(idx)]
                    if op.net != net and cg.distance(op.shape_geom) < rules.clearance_pad_track:
                        return False
            for onet, og in _query_copper(li, cg, rules.clearance_via_track):
                if onet != net and cg.distance(og) < rules.clearance_via_track:
                    return False
        # `Hole to Pad` / `Hole to Track` / `Hole to Via`: ExactDRC measures
        # these from the DRILL barrel, which can be stricter than the copper
        # ring on fine-pitch boards.  Re-query with the barrel geometry.
        for li in all_layers:
            tree = layer_pad_trees[li]
            if tree is not None:
                for idx in tree.query(dg.buffer(rules.clearance_hole_track + 0.5)):
                    op = layer_pads[li][int(idx)]
                    if op.net != net and dg.distance(op.shape_geom) < rules.clearance_hole_track:
                        return False
            for onet, og in _query_copper(li, dg, rules.clearance_hole_track):
                if onet != net and dg.distance(og) < rules.clearance_hole_track:
                    return False
        return True

    def _stub_legal(net: str, li: int, seg_geom: BaseGeometry) -> bool:
        if not inner_safe.is_empty and not inner_safe.contains(seg_geom):
            return False
        for ko in board.keepouts:
            if li in ko.layers and ko.net != net and seg_geom.distance(ko.geom) < rules.clearance_keepout:
                return False
        for hnet, hg in _query_holes(seg_geom, rules.clearance_hole_track):
            if hnet != net and seg_geom.distance(hg) < rules.clearance_hole_track:
                return False
        tree = layer_pad_trees[li]
        if tree is not None:
            for idx in tree.query(seg_geom.buffer(rules.clearance_pad_track + 0.5)):
                op = layer_pads[li][int(idx)]
                if op.net != net and seg_geom.distance(op.shape_geom) < rules.clearance_pad_track:
                    return False
        for onet, og in _query_copper(li, seg_geom, rules.clearance_track_track):
            if onet != net and seg_geom.distance(og) < rules.clearance_track_track:
                return False
        return True

    # ------------------------------------------------------------------
    # S6-2 · BGA quadrant fanout.
    # Outer two rings escape on the surface; inner rings get micro-vias in
    # pad (or a 45-degree dogbone when the pad is too small), assigned to
    # progressively deeper signal layers by ring depth. Every candidate is
    # validated by the SAME geometry predicates as the legacy fanout and the
    # factory annular-ring floor is never bypassed.
    # ------------------------------------------------------------------
    bga_arrays = detect_bga_arrays(board)
    bga_via_cnt = 0
    bga_stub_cnt = 0
    bga_failed_cnt = 0
    annular_floor = floor_for(nl)["annular_ring"]
    for grid in bga_arrays:
        pitch = min(grid.pitch_x, grid.pitch_y)
        drill = max(4.0, min(rules.via_drill_default * 0.5, 0.20 * pitch))
        dia = drill + 2.0 * annular_floor + 1.0
        if dia > 0.78 * pitch:
            bga_failed_cnt += len(grid.pads)
            continue  # cannot fit a manufacturable via at this pitch
        stub_w = max(rules.track_width_min + 0.5, 5.6)
        for (row, col), pad in sorted(grid.pads.items()):
            if plan.anchors[pad.pad_id].escaped:
                continue
            nc = constraints.per_net.get(pad.net)
            if nc is not None and getattr(nc, "forbid_via_layer_change", False):
                continue  # switch_node: no vias of any kind
            ring = grid.ring_of(row, col)
            # Surface rings normally escape on the outer layer; if that fails,
            # their fallback micro via must still reach a real inner layer.
            target_layer = _bga_signal_layer(board, max(2, ring))
            placed = False

            if ring <= 1:
                dx, dy = pad.x - grid.center_x, pad.y - grid.center_y
                if abs(dx) >= abs(dy):
                    ux, uy = (1.0 if dx >= 0 else -1.0), 0.0
                    reach = 0.5 * grid.pitch_x + max(12.0, 0.55 * pitch)
                else:
                    ux, uy = 0.0, (1.0 if dy >= 0 else -1.0)
                    reach = 0.5 * grid.pitch_y + max(12.0, 0.55 * pitch)
                tx, ty = _snap_to_grid(
                    pad.x + ux * reach, pad.y + uy * reach,
                    grid_origin_x, grid_origin_y, pitch_mil,
                )
                stub = TrackSeg(
                    net=pad.net, layer=grid.layer, pts=((pad.x, pad.y), (tx, ty)),
                    width=stub_w, locked=True, source_tag="bga_fanout",
                )
                if _stub_legal(pad.net, grid.layer, stub.to_geom()):
                    plan.tracks.append(stub)
                    _add_copper(grid.layer, pad.net, stub.to_geom())
                    plan.anchors[pad.pad_id] = TerminalAnchor(
                        pad.pad_id, tx, ty, (grid.layer,), escaped=True,
                    )
                    bga_stub_cnt += 1
                    placed = True

            if placed:
                continue

            # Via-in-pad: micro via centred on the ball, drilled only down to
            # the ring's assigned signal layer.
            if _via_legal(pad.net, pad.x, pad.y, dia, drill):
                via = ViaInst(
                    net=pad.net, x=pad.x, y=pad.y, diameter=dia, drill=drill,
                    start_layer=0, end_layer=target_layer,
                    padstack=rules.via_padstack_default, locked=True, source_tag="bga_fanout",
                )
                plan.vias.append(via)
                cg, dg = via.copper_geom(), via.drill_geom()
                for li in range(0, target_layer + 1):
                    _add_copper(li, pad.net, cg)
                _add_hole(pad.net, dg)
                plan.anchors[pad.pad_id] = TerminalAnchor(
                    pad.pad_id, pad.x, pad.y, (target_layer,), escaped=True,
                )
                bga_via_cnt += 1
                continue

            # 45-degree dogbone fallback: escape to the quadrant corner and
            # place the micro via there instead of inside the ball.
            sx = 1.0 if pad.x >= grid.center_x else -1.0
            sy = 1.0 if pad.y >= grid.center_y else -1.0
            inv = 1.0 / math.sqrt(2.0)
            off = 0.62 * pitch
            vx, vy = _snap_to_grid(
                pad.x + sx * inv * off, pad.y + sy * inv * off,
                grid_origin_x, grid_origin_y, pitch_mil,
            )
            dog = TrackSeg(
                net=pad.net, layer=grid.layer, pts=((pad.x, pad.y), (vx, vy)),
                width=stub_w, locked=True, source_tag="bga_fanout",
            )
            dog_geom = dog.to_geom()
            if _stub_legal(pad.net, grid.layer, dog_geom) and _via_legal(pad.net, vx, vy, dia, drill):
                via = ViaInst(
                    net=pad.net, x=vx, y=vy, diameter=dia, drill=drill,
                    start_layer=0, end_layer=target_layer,
                    padstack=rules.via_padstack_default, locked=True, source_tag="bga_fanout",
                )
                plan.tracks.append(dog)
                plan.vias.append(via)
                cg, dg = via.copper_geom(), via.drill_geom()
                _add_copper(grid.layer, pad.net, dog_geom)
                for li in range(0, target_layer + 1):
                    _add_copper(li, pad.net, cg)
                _add_hole(pad.net, dg)
                plan.anchors[pad.pad_id] = TerminalAnchor(
                    pad.pad_id, vx, vy, (target_layer,), escaped=True,
                )
                bga_via_cnt += 1
                bga_stub_cnt += 1
            else:
                bga_failed_cnt += 1

    by_comp: Dict[str, List[Pad]] = collections.defaultdict(list)
    for p in board.pads:
        by_comp[p.component].append(p)

    via_in_pad_cnt = 0
    escape_stub_cnt = 0
    tight_total = 0

    for comp_name, cpads in sorted(by_comp.items()):
        if len(cpads) < 4:
            continue
        cx = sum(p.x for p in cpads) / len(cpads)
        cy = sum(p.y for p in cpads) / len(cpads)
        # A4: one array buffer + one STRtree per component, reused by every
        # pad in this component.  Nothing below this line in the via/stub
        # placement path is changed.
        sibling_index = _build_sibling_index(cpads)

        # 1. Enclosed inner pads / thermal EPs / power bars -> Via-in-Pad (when board >= 2 layers)
        if nl >= 2 and os.environ.get("GPUROUTER_FAST_PROBE_FANOUT", "0") != "1":
            for p in cpads:
                if not p.net or not p.is_smd:
                    continue
                _nc = constraints.per_net.get(p.net)
                if _nc is not None and getattr(_nc, "forbid_via_layer_change", False):
                    continue  # customer switch_node: never inject a via during fanout
                bx0, by0, bx1, by1 = p.bbox
                pw, ph = bx1 - bx0, by1 - by0
                if min(pw, ph) < rules.via_diameter_default * 0.85:
                    continue
                if not _is_enclosed_by_siblings(p, cpads, sibling_index):
                    continue

                # Candidate via positions inside the pad (snapped to grid)
                cands = [_snap_to_grid(p.x, p.y, grid_origin_x, grid_origin_y, pitch_mil)]
                if pw > ph * 1.8:
                    for off in (-30.0, 30.0, -50.0, 50.0):
                        cands.append(_snap_to_grid(p.x + off, p.y, grid_origin_x, grid_origin_y, pitch_mil))
                elif ph > pw * 1.8:
                    for off in (-30.0, 30.0, -50.0, 50.0):
                        cands.append(_snap_to_grid(p.x, p.y + off, grid_origin_x, grid_origin_y, pitch_mil))

                for vx, vy in cands:
                    if not p.shape_geom.buffer(2.0).contains(Point(vx, vy)):
                        continue
                    if _via_legal(p.net, vx, vy, rules.via_diameter_default, rules.via_drill_default):
                        v_inst = ViaInst(
                            net=p.net,
                            x=vx,
                            y=vy,
                            diameter=rules.via_diameter_default,
                            drill=rules.via_drill_default,
                            start_layer=0,
                            end_layer=nl - 1,
                            padstack=rules.via_padstack_default,
                            locked=True,
                            source_tag="fanout",
                        )
                        plan.vias.append(v_inst)
                        cg = v_inst.copper_geom()
                        for li in all_layers:
                            _add_copper(li, p.net, cg)
                        _add_hole(p.net, v_inst.drill_geom())
                        if math.hypot(vx - p.x, vy - p.y) > 1e-4:
                            pl = p.layers[0]
                            bridge = TrackSeg(
                                net=p.net,
                                layer=pl,
                                pts=((p.x, p.y), (vx, vy)),
                                width=min(rules.track_width_default, min(pw, ph) * 0.7),
                                locked=True,
                                source_tag="fanout",
                            )
                            plan.tracks.append(bridge)
                            _add_copper(pl, p.net, bridge.to_geom())
                        plan.anchors[p.pad_id] = TerminalAnchor(p.pad_id, vx, vy, all_layers, escaped=True)
                        via_in_pad_cnt += 1
                        break

        # 2. Fine-pitch perimeter SMD pads -> exact neck-down outward escape stubs
        for p in cpads:
            if not p.net or not p.is_smd or plan.anchors[p.pad_id].escaped:
                continue
            if os.environ.get("GPUROUTER_FAST_PROBE_FANOUT", "0") == "1":
                continue
            pl = p.layers[0]
            tree = layer_pad_trees[pl]
            min_gap = 999.0
            if tree is not None:
                for idx in tree.query(p.shape_geom.buffer(24.0)):
                    op = layer_pads[pl][int(idx)]
                    if op.pad_id != p.pad_id:
                        d = p.shape_geom.distance(op.shape_geom)
                        if d < min_gap:
                            min_gap = d
            if min_gap >= 22.0:
                continue  # Wide-pitch pad (e.g. 50mil / 100mil SOIC/header), no narrow escape stub needed

            tight_total += 1
            nc = constraints.per_net.get(p.net)
            stub_w = max(rules.track_width_min + 0.5, 5.6)
            if nc and nc.neck_width_mil > 0:
                stub_w = min(nc.neck_width_mil, max(rules.track_width_min + 0.5, min_gap - 2.0))
            stub_w = round(max(rules.track_width_min, min(stub_w, rules.track_width_default)), 2)

            bx0, by0, bx1, by1 = p.bbox
            pw, ph = bx1 - bx0, by1 - by0
            dx_c, dy_c = p.x - cx, p.y - cy

            # Primary escape direction aligns with pad elongation & points away from IC center
            if pw >= ph * 1.15:
                sx = 1.0 if dx_c >= 0 else -1.0
                cand_dirs = [(sx, 0.0), (-sx, 0.0), (0.0, 1.0 if dy_c >= 0 else -1.0)]
                half_len = pw * 0.5
            elif ph >= pw * 1.15:
                sy = 1.0 if dy_c >= 0 else -1.0
                cand_dirs = [(0.0, sy), (0.0, -sy), (1.0 if dx_c >= 0 else -1.0, 0.0)]
                half_len = ph * 0.5
            else:
                if abs(dx_c) >= abs(dy_c):
                    sx = 1.0 if dx_c >= 0 else -1.0
                    cand_dirs = [(sx, 0.0), (0.0, 1.0 if dy_c >= 0 else -1.0), (-sx, 0.0)]
                else:
                    sy = 1.0 if dy_c >= 0 else -1.0
                    cand_dirs = [(0.0, sy), (1.0 if dx_c >= 0 else -1.0, 0.0), (0.0, -sy)]
                half_len = max(pw, ph) * 0.5

            placed = False
            for ux, uy in cand_dirs:
                for extra_out in (14.0, 10.0, 18.0, 7.0):
                    reach = half_len + extra_out
                    raw_tx = p.x + ux * reach
                    raw_ty = p.y + uy * reach
                    tx, ty = _snap_to_grid(raw_tx, raw_ty, grid_origin_x, grid_origin_y, pitch_mil)
                    # Keep escape strictly axial along pad spine inside the tight inter-pad canyon!
                    if abs(ux) > 0.5:
                        ty_mid = p.y
                        pts = ((p.x, p.y), (tx, ty_mid)) if abs(ty - ty_mid) <= 0.01 else ((p.x, p.y), (tx, ty_mid), (tx, ty))
                    else:
                        tx_mid = p.x
                        pts = ((p.x, p.y), (tx_mid, ty)) if abs(tx - tx_mid) <= 0.01 else ((p.x, p.y), (tx_mid, ty), (tx, ty))
                    seg = TrackSeg(net=p.net, layer=pl, pts=pts, width=stub_w, locked=True, source_tag="fanout")
                    sg = seg.to_geom()
                    if _stub_legal(p.net, pl, sg):
                        plan.tracks.append(seg)
                        _add_copper(pl, p.net, sg)
                        plan.anchors[p.pad_id] = TerminalAnchor(p.pad_id, tx, ty, (pl,), escaped=True)
                        escape_stub_cnt += 1
                        placed = True
                        break
                if placed:
                    break

    plan.stats = {
        "via_in_pad": via_in_pad_cnt,
        "tight_pads_detected": tight_total,
        "escape_stubs_placed": escape_stub_cnt,
        "bga_arrays": len(bga_arrays),
        "bga_micro_vias": bga_via_cnt,
        "bga_surface_stubs": bga_stub_cnt,
        "bga_failed_pads": bga_failed_cnt,
    }
    # V2 战线 2: opt-in high-density BGA microvia fanout, thin call after the
    # entire static fanout is planned so it sees every placed copper/hole.
    if os.environ.get("GPUROUTER_V2_BGA_MICROVIA", "0").strip() == "1":
        from .bga_microvia_fanout import (
            MICROVIA_CANDIDATES, apply_bga_microvia_fanout,
            _diff_priority_escape, _tier1_diff_pairs,
        )
        _diff_priority_escape(
            board, constraints, plan, _via_legal, _add_copper, _add_hole,
            MICROVIA_CANDIDATES, _tier1_diff_pairs(board, constraints))
        apply_bga_microvia_fanout(
            board, constraints, plan, grid_origin_x, grid_origin_y, pitch_mil,
            _via_legal, _add_copper, _add_hole, enabled_flag=True)
    return plan
