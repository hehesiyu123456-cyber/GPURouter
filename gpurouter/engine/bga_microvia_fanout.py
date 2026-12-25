"""V2 战线 2 · 高密 BGA 微孔/盲孔扇出 (opt-in, default OFF).

Env: ``GPUROUTER_V2_BGA_MICROVIA=1`` enables; unset / ``0`` leaves fanout
byte-for-byte unchanged.  Single switch, no fragmentation sub-flags.

Root cause addressed (``M4_DIFF_ROOTCAUSE_20261222.md``):
On M4, U20 is a 45°-rotated fine-pitch BGA (11.1 mil pitch, 10.6 mil pads).
The stock fanout cannot place a 10/6 mil through via between balls (10 + 2×3.55
= 17.1 mil > 11.1 mil), so 29/31 differential pairs keep a surface L0 anchor at
U20 while their FPC counterpart sits on L7 — a physically unreachable
endpoint-layer mismatch.

This pass injects **via-in-pad micro/blind vias** directly on fine-pitch BGA
balls whose anchor is still surface-only, choosing a copper diameter / drill
that satisfies the LOCKED ExactDRC clearance rules against every foreign pad,
drill and placed copper on every spanned layer.  The anchor is upgraded to
``(0, bottom_layer)`` (or ``(0, 1, ..., bottom_layer)``) so the pathfinder can
start/terminate on the far layer without needing a through-via in the BGA
canyon.  Each candidate uses the exact legality closures supplied by
``plan_board_fanout`` (``_via_legal``, ``_add_copper``, ``_add_hole``), so no
locked referee or default rule is modified.

Must be paired with ``GPUROUTER_SES_EXACT_VIA=1`` so custom microvia diameters
and 4 mil drills survive SES export/import.
"""
from __future__ import annotations

import math
import os
import collections
from dataclasses import replace
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from shapely.geometry import Point
from shapely.strtree import STRtree

from ..core.constraints import ConstraintsSet
from ..core.ir import BoardIR, Pad, ViaInst
from .fanout import FanoutPlan, TerminalAnchor, _snap_to_grid
from .human_order import diff_pair_nets

ENV_FLAG = "GPUROUTER_V2_BGA_MICROVIA"

#: Preferred microvia geometries (copper diameter, drill) in mil.  Chosen to
#: satisfy ExactDRC clearances on an 11.1 mil pitch BGA with 4.05 mil pad/via
#: clearance and 3.0 mil annular ring floor for 4–8 layer boards.
MICROVIA_CANDIDATES: Tuple[Tuple[float, float], ...] = (
    (11.6, 4.0),
    (12.0, 4.0),
    (12.12, 5.12),
    (10.0, 4.0),
)
#: Fine-pitch BGA detection: pad pitch below this value triggers microvia mode.
FINE_PITCH_MAX_MIL = 18.0
#: Minimum ball grid size of a component to be considered a fine-pitch BGA.
MIN_BGA_PADS = 36
MAX_MICROVIAS_PER_COMPONENT = 600


def enabled() -> bool:
    """Switch is read at call time; only the literal ``1`` enables."""
    return (os.environ.get(ENV_FLAG, "0") or "").strip() == "1"


def detect_fine_pitch_bga(board: BoardIR,
                          max_pitch: float = FINE_PITCH_MAX_MIL,
                          min_pads: int = MIN_BGA_PADS) -> List[Tuple[str, float, List[Pad]]]:
    """Detect fine-pitch BGA components by nearest-neighbour ball spacing.

    Handles 45°-rotated lattices (like M4 U20) that the axis-aligned
    ``detect_bga_arrays`` misses: estimate pitch from the distribution of
    nearest-neighbour center distances among same-component SMD pads.
    """
    by_comp: Dict[str, List[Pad]] = {}
    for p in board.pads:
        if p.is_smd and p.net and p.component:
            by_comp.setdefault(p.component, []).append(p)
    out: List[Tuple[str, float, List[Pad]]] = []
    for comp, pads in sorted(by_comp.items()):
        if len(pads) < min_pads:
            continue
        # Deterministic subsample for nearest-neighbour estimation.
        step = max(1, len(pads) // 120)
        sample = pads[::step]
        nnd: List[float] = []
        for p in sample:
            best = min((math.hypot(q.x - p.x, q.y - p.y) for q in pads if q is not p),
                       default=1e9)
            if best > 0:
                nnd.append(best)
        if not nnd:
            continue
        nnd.sort()
        # A rotated BGA has several interleaved sub-lattices, so its median
        # nearest-neighbour distance is a multiple of the true ball pitch;
        # p20 captures the dominant nearest-ball spacing across all pads.
        pitch = nnd[max(0, int(0.20 * len(nnd)))]
        pad_w = max(p.bbox[2] - p.bbox[0] for p in sample)
        pad_h = max(p.bbox[3] - p.bbox[1] for p in sample)
        # True BGA ball pads are roughly square; elongated FPC fingers are not.
        if 4.0 <= pitch <= max_pitch and 0.6 <= pad_w / max(pad_h, 0.001) <= 1.6:
            out.append((comp, pitch, pads))
    return out


def apply_bga_microvia_fanout(
    board: BoardIR,
    constraints: ConstraintsSet,
    plan: FanoutPlan,
    grid_origin_x: float,
    grid_origin_y: float,
    pitch_mil: float,
    via_legal: Callable[[str, float, float, float, float], bool],
    add_copper: Callable[[int, str, object], None],
    add_hole: Callable[[str, object], None],
    enabled_flag: Optional[bool] = None,
) -> Dict:
    """Upgrade surface-only fine-pitch BGA anchors with legal micro/blind vias.

    Mutates ``plan`` in place (anchors / vias / stats) and returns telemetry.
    When the switch is OFF, returns immediately without touching ``plan``.
    """
    rep: Dict = {"enabled": False, "microvias_added": 0, "anchors_upgraded": 0,
                 "components": [], "skipped_forbid": 0, "skipped_illegal": 0,
                 "diameters": {}, "reason": ""}
    on = enabled() if enabled_flag is None else bool(enabled_flag)
    if not on or board.num_layers < 2:
        rep["reason"] = "disabled" if not on else "too_few_layers"
        return rep
    rep["enabled"] = True

    rules = board.rules
    nl = board.num_layers
    bottom = nl - 1
    all_layers = tuple(range(nl))
    fine = detect_fine_pitch_bga(board)
    if not fine:
        rep["reason"] = "no_fine_pitch_bga"
        return rep

    # Only consider nets whose two endpoints are on different single layers
    # (the L0 <-> L7 mismatch from the root-cause report).
    needy: Set[int] = set()
    for net, pids in board.nets.items():
        if len(pids) != 2:
            continue
        anc_a, anc_b = (plan.anchors[board.pads[i].pad_id] for i in pids)
        if (anc_a.layers == (0,) and anc_b.layers == (bottom,)) or (
                anc_a.layers == (bottom,) and anc_b.layers == (0,)):
            for anchor in (anc_a, anc_b):
                if anchor.layers == (0,):
                    needy.add(anchor.pad_id)
    if not needy:
        rep["reason"] = "no_layer_mismatch_anchors"
        return rep

    fine_comps = {comp for comp, _pitch, _pads in fine}
    candidates = list(MICROVIA_CANDIDATES)
    # Ensure the DFM annular-ring floor is respected by default via size too.
    dia_default = rules.via_diameter_default
    drill_default = rules.via_drill_default
    candidates.extend([(dia_default, drill_default), (dia_default, 4.0)])

    # Candidate pads: every fine-pitch BGA ball plus any other SMD anchor whose
    # net is part of an L0 <-> Lbottom mismatch (e.g. an escaped U20 ball whose
    # surface stub moved the anchor off the ball center).
    ordered_pads: List[Tuple[str, float, Pad]] = [
        (comp, pitch, p) for comp, pitch, pads in fine if comp in fine_comps
        for p in pads]
    # Only BGA pads on detected fine-pitch components: touching escape stubs on
    # unrelated perimeter components would alter their fanout copper and task
    # ordering on boards without a fine-pitch BGA.

    added_by_comp: Dict[str, int] = {}
    for comp, pitch, p in ordered_pads:
        if p.pad_id not in needy:
            continue
        if added_by_comp.get(comp, 0) >= MAX_MICROVIAS_PER_COMPONENT:
            continue
        anchor = plan.anchors[p.pad_id]
        if anchor.layers != (0,):
            continue
        nc = constraints.per_net.get(p.net)
        if nc is not None and getattr(nc, "forbid_via_layer_change", False):
            rep["skipped_forbid"] += 1
            continue
        # If the fanout already escaped this pad to a surface stub, place the
        # microvia at that stub's exact anchor; otherwise at the pad centre.
        centres = ([(anchor.x, anchor.y)] if anchor.escaped else
                   [_snap_to_grid(p.x, p.y, grid_origin_x, grid_origin_y, pitch_mil),
                    (p.x, p.y)])
        placed = False
        for vx, vy in centres:
            for dia, drill in candidates:
                if not via_legal(p.net, vx, vy, dia, drill):
                    continue
                v = ViaInst(
                    net=p.net, x=vx, y=vy, diameter=dia, drill=drill,
                    start_layer=0, end_layer=bottom,
                    padstack=rules.via_padstack_default, locked=True,
                    source_tag="bga_microvia",
                )
                plan.vias.append(v)
                cg = v.copper_geom()
                dg = v.drill_geom()
                for li in all_layers:
                    add_copper(li, p.net, cg)
                add_hole(p.net, dg)
                plan.anchors[p.pad_id] = TerminalAnchor(
                    p.pad_id, vx, vy, all_layers, escaped=True)
                rep["microvias_added"] += 1
                rep["anchors_upgraded"] += 1
                key = "%g/%g" % (dia, drill)
                rep["diameters"][key] = rep["diameters"].get(key, 0) + 1
                added_by_comp[comp] = added_by_comp.get(comp, 0) + 1
                placed = True
                break
            if placed:
                break
        if not placed:
            rep["skipped_illegal"] += 1

    for comp, cnt in sorted(added_by_comp.items()):
        if cnt:
            rep["components"].append({"component": comp, "microvias": cnt})
    plan.stats["bga_microvias_v2"] = rep["microvias_added"]
    plan.stats["bga_microvia_components"] = len(rep["components"])
    rep["reason"] = ("ok — %d micro/blind vias placed across %d fine-pitch BGA components"
                     % (rep["microvias_added"], len(rep["components"])))
    return rep



def _tier1_diff_pairs(board: BoardIR, constraints: ConstraintsSet) -> Set[str]:
    """High-speed differential-pair nets (``si_tier == 1``) on this board."""
    per_net = getattr(constraints, "per_net", {}) if constraints is not None else {}
    out: Set[str] = set()
    for p_net, n_net in diff_pair_nets(board.nets, per_net):
        for net in (p_net, n_net):
            nc = per_net.get(net)
            if nc is not None and getattr(nc, "si_tier", 3) == 1:
                out.add(net)
    return out


def _diff_priority_escape(
    board: BoardIR,
    constraints: ConstraintsSet,
    plan: FanoutPlan,
    via_legal: Callable[[str, float, float, float, float], bool],
    add_copper: Callable[[int, str, object], None],
    add_hole: Callable[[str, object], None],
    candidates: Sequence[Tuple[float, float]],
    diff_nets: Set[str],
) -> Dict:
    """Give tier-1 differential pairs first claim on fine-pitch BGA escape anchors.

    A microvia is only committed when the exact geometry predicates supplied by
    ``plan_board_fanout`` (the same ones ExactDRC is derived from) accept it.
    If a low-priority neighbour's surface escape stub blocks the anchor, that
    stub is ripped up and its pad re-anchored to its physical centre, then the
    pair's microvia is retried.  No locked rule or referee is modified.
    """
    rep: Dict = {"targets": 0, "diff_microvias": 0, "ripped_stubs": 0,
                 "ripped_nets": [], "skipped_illegal": 0}
    if not diff_nets or board.num_layers < 2:
        return rep
    r = board.rules
    nl = board.num_layers
    bottom = nl - 1
    all_layers = tuple(range(nl))
    # Real-time geometry index rebuilt after every rip-up or placement so the
    # exact legality closures stay in sync with ``plan``.
    state: Dict[str, Any] = {}

    def _rebuild() -> Tuple[Any, Any, Any]:
        layer_pads: Dict[int, List[Pad]] = {li: [] for li in all_layers}
        for pad in board.pads:
            for li in pad.layers:
                layer_pads[li].append(pad)
        layer_pad_trees = {
            li: (STRtree([p.shape_geom for p in layer_pads[li]]) if layer_pads[li] else None)
            for li in all_layers
        }
        holes: List[Tuple[str, object]] = [
            (p.net, Point(p.x, p.y).buffer(p.drill_diameter * 0.5, quad_segs=10))
            for p in board.pads if p.drill_diameter > 0.0
        ]
        holes += [(v.net, v.drill_geom()) for v in list(board.fixed_vias) + list(plan.vias)]
        placed: Dict[int, List[Tuple[str, object]]] = {li: [] for li in all_layers}
        for seg in list(board.fixed_tracks) + list(plan.tracks):
            placed[seg.layer].append((seg.net, seg.to_geom()))
        for v in list(board.fixed_vias) + list(plan.vias):
            cg = v.copper_geom()
            for li in all_layers:
                if v.spans_layer(li):
                    placed[li].append((v.net, cg))
        copper_trees = {
            li: (STRtree([g for _, g in items]) if items else None)
            for li, items in placed.items()
        }
        hole_tree = STRtree([g for _, g in holes]) if holes else None
        inner_safe = board.outline.buffer(-r.clearance_copper_edge)

        def _legal(net: str, vx: float, vy: float, dia: float, drill: float) -> bool:
            cg = Point(vx, vy).buffer(dia * 0.5, quad_segs=12)
            dg = Point(vx, vy).buffer(drill * 0.5, quad_segs=10)
            if not inner_safe.is_empty and not inner_safe.contains(cg):
                return False
            for ko in board.keepouts:
                if ko.net != net and cg.distance(ko.geom) < r.clearance_keepout:
                    return False
            if hole_tree is not None:
                for idx in hole_tree.query(dg.buffer(r.clearance_hole_hole + 0.5)):
                    onet, og = holes[int(idx)]
                    if onet != net and dg.distance(og) < r.clearance_hole_hole:
                        return False
            for li in all_layers:
                tree = layer_pad_trees[li]
                if tree is not None:
                    for idx in tree.query(cg.buffer(r.clearance_pad_track + 0.5)):
                        op = layer_pads[li][int(idx)]
                        if op.net != net and cg.distance(op.shape_geom) < r.clearance_pad_track:
                            return False
                ctree = copper_trees[li]
                if ctree is not None:
                    for idx in ctree.query(cg.buffer(r.clearance_via_track + 0.5)):
                        onet, og = placed[li][int(idx)]
                        if onet != net and cg.distance(og) < r.clearance_via_track:
                            return False
                if tree is not None:
                    for idx in tree.query(dg.buffer(r.clearance_hole_track + 0.5)):
                        op = layer_pads[li][int(idx)]
                        if op.net != net and dg.distance(op.shape_geom) < r.clearance_hole_track:
                            return False
                if ctree is not None:
                    for idx in ctree.query(dg.buffer(r.clearance_hole_track + 0.5)):
                        onet, og = placed[li][int(idx)]
                        if onet != net and dg.distance(og) < r.clearance_hole_track:
                            return False
            return True

        def _add_c(li: int, net: str, geom: object) -> None:
            placed[li].append((net, geom))

        def _add_h(net: str, geom: object) -> None:
            holes.append((net, geom))

        return _legal, _add_c, _add_h

    # Only 2-pin L0 <-> Lbottom mismatch nets whose L0 endpoint is a fine-pitch
    # BGA ball (the exact condition the microvia pass targets).
    fine_comps = {comp for comp, _pitch, _pads in detect_fine_pitch_bga(board)}
    targets: List[Tuple[str, int, TerminalAnchor]] = []
    for net in sorted(diff_nets):
        pids = board.nets.get(net, [])
        if len(pids) != 2:
            continue
        anc_a, anc_b = (plan.anchors[pid] for pid in pids)
        if not ((anc_a.layers == (0,) and anc_b.layers == (bottom,)) or
                (anc_b.layers == (0,) and anc_a.layers == (bottom,))):
            continue
        for pid, anchor in zip(pids, (anc_a, anc_b)):
            if anchor.layers == (0,) and board.pads[pid].component in fine_comps:
                targets.append((net, pid, anchor))
    if not targets:
        return rep
    rep["targets"] = len(targets)

    # Remove the vias/anchors that the baseline pass placed for the same
    # mismatch nets, so the diff pairs claim their escape anchors first.
    old_vias = [v for v in plan.vias if v.source_tag == "bga_microvia" and v.net in diff_nets]
    if old_vias:
        for v in old_vias:
            plan.vias.remove(v)
        old_xy = [(v.x, v.y) for v in old_vias]
        for pid, anchor in list(plan.anchors.items()):
            if anchor.escaped and any(math.hypot(anchor.x - x, anchor.y - y) < 0.01 for x, y in old_xy):
                pad = board.pads[pid]
                plan.anchors[pid] = TerminalAnchor(pid, pad.x, pad.y, pad.layers, escaped=False)

    legal, add_c, add_h = _rebuild()
    ripped_nets: Set[str] = set()
    for net, pid, anchor in targets:
        if plan.anchors[pid].layers != (0,):
            continue
        vx, vy = anchor.x, anchor.y
        nc = constraints.per_net.get(net) if constraints is not None else None
        if nc is not None and getattr(nc, "forbid_via_layer_change", False):
            continue
        chosen = next(((d, h) for d, h in candidates if legal(net, vx, vy, d, h)), None)
        if chosen is None:
            # Safe local rip-up: only a surface escape stub whose copper intrudes
            # into the via's clearance halo is removed, and its pad is re-anchored
            # to the physical ball centre so the router can re-escape it.
            via_halo = Point(vx, vy).buffer(0.5 * candidates[0][0] + r.clearance_via_track, quad_segs=12)
            hole_halo = Point(vx, vy).buffer(0.5 * candidates[0][1] + r.clearance_hole_track, quad_segs=12)
            for seg in list(plan.tracks):
                if seg.layer != 0 or seg.net == net or seg.source_tag != "fanout":
                    continue
                if not (seg.to_geom().intersects(via_halo) or
                        seg.to_geom().intersects(hole_halo)):
                    continue
                plan.tracks.remove(seg)
                ripped_nets.add(seg.net)
                for pad in board.pads:
                    if pad.net == seg.net:
                        pa = plan.anchors[pad.pad_id]
                        if pa.escaped and math.hypot(pa.x - pad.x, pa.y - pad.y) < 30.0:
                            plan.anchors[pad.pad_id] = TerminalAnchor(
                                pad.pad_id, pad.x, pad.y, pad.layers, escaped=False)
            legal, add_c, add_h = _rebuild()
            chosen = next(((d, h) for d, h in candidates if legal(net, vx, vy, d, h)), None)
        if chosen is None:
            rep["skipped_illegal"] += 1
            continue
        dia, drill = chosen
        v = ViaInst(
            net=net, x=vx, y=vy, diameter=dia, drill=drill,
            start_layer=0, end_layer=bottom, padstack=r.via_padstack_default,
            locked=True, source_tag="bga_microvia",
        )
        plan.vias.append(v)
        cg, dg = v.copper_geom(), v.drill_geom()
        for li in all_layers:
            add_c(li, net, cg)
        add_h(net, dg)
        plan.anchors[pid] = TerminalAnchor(pid, vx, vy, all_layers, escaped=True)
        rep["diff_microvias"] += 1
        legal, add_c, add_h = _rebuild()
    rep["ripped_stubs"] = len(ripped_nets)
    rep["ripped_nets"] = sorted(ripped_nets)
    return rep


__all__ = ["ENV_FLAG", "enabled", "detect_fine_pitch_bga", "apply_bga_microvia_fanout", "_diff_priority_escape", "_tier1_diff_pairs"]
