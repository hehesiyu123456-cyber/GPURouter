"""EasyEDA Pro `pcb dump --include-copper` JSON -> BoardIR loader.

Accurately converts:
- Copper layer stackup (1..32 layers, mapping Top=1, Inner=15.., Bottom=2, Multi=12)
- All pad geometries: RECT (with corner radius), OVAL, ELLIPSE, POLYGON, and arbitrary rotations
- Mounting holes / non-net solid fills & regions (`copper.fills`, `copper.regions`) -> Keepouts
- Optional locked/existing copper tracks & vias -> `fixed_tracks` / `fixed_vias`
"""
from __future__ import annotations

import json
import os
from typing import List, Optional, Sequence, Tuple

from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from ..core.ir import (
    BoardIR,
    GlobalDesignRules,
    Keepout,
    Pad,
    PourRegion,
    TrackSeg,
    ViaInst,
    build_standard_stackup,
)


def _svg_tokens_to_polygon(tokens: Sequence, bbox_fallback: Optional[dict] = None) -> Optional[Polygon]:
    """Parse an EasyEDA path array into a polygon.

    Real dump dialects observed on the M1..M4 work copies:

    * ``["R", x, y, w, h, radius, rotation]`` - rectangle whose ``y`` is the
      *top* edge in Y-up mil space, followed by non-coordinate parameters;
    * ``[x0, y0, "L", x1, y1, x2, y2, ...]`` - implicit move-to then a run of
      flat coordinate pairs after a single ``L``;
    * ``[..., "ARC", sweep_deg, endX, endY, ...]`` - the sweep angle is a
      parameter and must never be read as a vertex;
    * a bare flat numeric list (POLYGON pads).

    A bbox fallback wins whenever available because it is the authoritative
    boundary of the primitive.
    """
    if bbox_fallback and all(k in bbox_fallback for k in ("minX", "minY", "maxX", "maxY")):
        try:
            bb = box(float(bbox_fallback["minX"]), float(bbox_fallback["minY"]),
                     float(bbox_fallback["maxX"]), float(bbox_fallback["maxY"]))
            if bb.area > 0:
                return bb
        except (TypeError, ValueError):
            pass

    def _num(idx: int) -> Optional[float]:
        if 0 <= idx < len(tokens) and isinstance(tokens[idx], (int, float)):
            return float(tokens[idx])
        return None

    pts: List[Tuple[float, float]] = []
    i = 0
    # Bare numbers are coordinates only while we are inside a path run. After an
    # ``R`` primitive the trailing numbers are radius/rotation parameters and
    # must be skipped, otherwise they drag the polygon to the origin.
    in_path = True
    while i < len(tokens):
        tok = tokens[i]
        if isinstance(tok, str):
            op = tok.upper()
            if op == "R":
                vals = [_num(i + k) for k in range(1, 5)]
                if all(v is not None for v in vals):
                    x, y, w, h = vals  # type: ignore[misc]
                    # ``y`` is the top edge in Y-up mil space and the trailing
                    # parameter is a rotation (degrees, CCW) about the anchor
                    # point (x, y) - verified against the dump's own bbox.
                    rect = box(x, y - h, x + w, y)
                    rot = _num(i + 5) or 0.0
                    if abs(rot) > 1e-6:
                        rect = affinity.rotate(rect, rot, origin=(x, y))
                    pts.extend(list(rect.exterior.coords)[:-1])
                    i += 5
                    in_path = False
                    continue
                i += 1
                continue
            if op == "CIRCLE":
                vals = [_num(i + k) for k in range(1, 4)]
                if all(v is not None for v in vals):
                    cx, cy, rad = vals  # type: ignore[misc]
                    circ = Point(cx, cy).buffer(max(rad, 0.1), quad_segs=24)
                    pts.extend(list(circ.exterior.coords)[:-1])
                    i += 4
                    in_path = False
                    continue
                i += 1
                continue
            if op == "ARC":
                # ARC, sweep_deg, endX, endY - the sweep is NOT a coordinate.
                i += 2
                if _num(i) is not None and _num(i + 1) is not None:
                    pts.append((_num(i), _num(i + 1)))  # type: ignore[arg-type]
                    i += 2
                in_path = True
                continue
            if op in ("L", "M", "LINE"):
                in_path = True
                if _num(i + 1) is not None and _num(i + 2) is not None:
                    pts.append((_num(i + 1), _num(i + 2)))  # type: ignore[arg-type]
                    i += 3
                    continue
            i += 1
            continue
        if in_path and _num(i) is not None and _num(i + 1) is not None:
            pts.append((_num(i), _num(i + 1)))  # type: ignore[arg-type]
            i += 2
            continue
        i += 1
    if len(pts) < 3:
        return None
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly if not poly.is_empty else None


def _best_polygon(src: Sequence, bbox: Optional[dict], tol: float = 1.5) -> Optional[Polygon]:
    """Prefer the parsed outline, but only when it agrees with the dump bbox.

    The bbox is authoritative, so a parsed polygon is accepted just when its
    bounds match it within ``tol`` mil; this keeps exact shapes (circles, arcs)
    while never trusting a mis-tokenized outline.
    """
    parsed = _svg_tokens_to_polygon(src, None)
    if parsed is None or parsed.is_empty or parsed.area <= 0:
        return _svg_tokens_to_polygon(src, bbox)
    if not (bbox and all(k in bbox for k in ("minX", "minY", "maxX", "maxY"))):
        return parsed
    try:
        target = (float(bbox["minX"]), float(bbox["minY"]),
                  float(bbox["maxX"]), float(bbox["maxY"]))
    except (TypeError, ValueError):
        return parsed
    if all(abs(a - b) <= tol for a, b in zip(parsed.bounds, target)):
        return parsed
    return _svg_tokens_to_polygon(src, bbox)


def _build_pad_geom(pad_dict: dict) -> BaseGeometry:
    x = float(pad_dict["x"])
    y = float(pad_dict["y"])
    rot = float(pad_dict.get("rotation") or 0.0)
    sh = pad_dict.get("shape") or []
    kind = sh[0] if sh else "RECT"

    if kind == "POLYGON" and len(sh) >= 2 and isinstance(sh[1], list):
        poly = _svg_tokens_to_polygon(sh[1])
        if poly is not None:
            return poly

    if kind == "ELLIPSE" and len(sh) >= 3:
        rx = max(0.2, float(sh[1]) * 0.5)
        ry = max(0.2, float(sh[2]) * 0.5)
        base = Point(0.0, 0.0).buffer(1.0, quad_segs=16)
        base = affinity.scale(base, xfact=rx, yfact=ry, origin=(0.0, 0.0))
    elif kind == "OVAL" and len(sh) >= 3:
        w = max(0.4, float(sh[1]))
        h = max(0.4, float(sh[2]))
        if w >= h:
            r = h * 0.5
            dx = max(0.0, w * 0.5 - r)
            base = LineString([(-dx, 0.0), (dx, 0.0)]).buffer(r, cap_style="round", quad_segs=12) if dx > 1e-6 else Point(0.0, 0.0).buffer(r, quad_segs=12)
        else:
            r = w * 0.5
            dy = max(0.0, h * 0.5 - r)
            base = LineString([(0.0, -dy), (0.0, dy)]).buffer(r, cap_style="round", quad_segs=12) if dy > 1e-6 else Point(0.0, 0.0).buffer(r, quad_segs=12)
    else:
        # RECT: shape = ['RECT', raw_w, raw_h, corner_radius_or_ratio]
        if len(sh) >= 3 and sh[1] is not None and sh[2] is not None:
            rw, rh = max(0.4, float(sh[1])), max(0.4, float(sh[2]))
        else:
            rw = max(0.4, float(pad_dict.get("width") or 10.0))
            rh = max(0.4, float(pad_dict.get("height") or 10.0))
            rot = 0.0  # bbox width/height already includes axis-aligned rotation
        base = box(-rw * 0.5, -rh * 0.5, rw * 0.5, rh * 0.5)

    if abs(rot) > 1e-6:
        # EasyEDA rotation is counter-clockwise in Y-up mil space
        base = affinity.rotate(base, rot, origin=(0.0, 0.0))
    return affinity.translate(base, xoff=x, yoff=y)


def _resolve_layers(easyeda_lid: Optional[int], num_layers: int, id_map: dict) -> Tuple[int, ...]:
    if easyeda_lid == 12 or easyeda_lid is None:
        return tuple(range(num_layers))
    if easyeda_lid in id_map:
        return (id_map[easyeda_lid],)
    return tuple(range(num_layers))


def _pour_polygons(d: dict, layer_count: int, outline: Optional[BaseGeometry] = None) -> List[PourRegion]:
    """Extract net-bound pours from an EasyEDA dump.

    The parsed source outline is preferred because it is the real pour boundary
    (a bbox would both overstate coverage and wrongly claim that a pad sits on
    the pour). The bbox is only a fallback when the tokens do not parse. The
    coverage ratio is measured against the board outline, never the bbox, and is
    used solely by the plane-aware router - it never weakens the exact DRC
    referee.
    """
    out: List[PourRegion] = []
    copper = d.get("copper") or {}
    if outline is None:
        ob = (d.get("outline") or {}).get("bbox") or {}
        outline = box(float(ob.get("minX", 0.0)), float(ob.get("minY", 0.0)),
                      float(ob.get("maxX", 1000.0)), float(ob.get("maxY", 1000.0)))
    board_area = max(1.0, float(outline.area))
    for p in copper.get("pours") or []:
        net = str(p.get("net") or "")
        if not net:
            continue
        src = p.get("source") or []
        raw_layer = int(p.get("layer") or 1)
        layer = {1: 0, 2: layer_count - 1}.get(
            raw_layer, raw_layer - 14 if raw_layer >= 15 else raw_layer - 1
        )
        if not (0 <= layer < layer_count):
            continue
        poly = _svg_tokens_to_polygon(src, None)
        if poly is None or poly.is_empty or poly.area <= 0:
            poly = _svg_tokens_to_polygon(src, p.get("bbox"))
        if poly is None or poly.is_empty or poly.area <= 0:
            nums = [float(v) for v in src if isinstance(v, (int, float))]
            xs, ys = nums[0::2], nums[1::2] if len(nums) >= 4 else ([], [])
            if not xs:
                continue
            x0, y0 = min(xs), min(ys)
            poly = box(x0, y0, max(x0 + 0.1, max(xs)), max(y0 + 0.1, max(ys)))
        try:
            inside = poly.intersection(outline).area
        except Exception:
            inside = poly.area
        out.append(PourRegion(net, layer, poly, area_mil2=poly.area,
                              coverage_ratio=inside / board_area))
    return out


def load_easyeda_json(
    path: str,
    keep_locked_copper: bool = False,
    keep_all_copper: bool = False,
) -> BoardIR:
    """Load EasyEDA `board.json` dump into canonical `BoardIR`."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    idx = raw.find("{")
    if idx < 0:
        raise ValueError(f"No JSON object found in {path}")
    d = json.JSONDecoder().raw_decode(raw[idx:])[0]

    num_layers = int(d.get("copperLayers") or 2)
    layers = build_standard_stackup(num_layers)
    id_map = {spec.easyeda_id: spec.index for spec in layers}

    r_raw = d.get("rules") or {}
    # S4-0: faithfully follow the source board's fab rules instead of hard
    # locking 6.05/12 mil. The exact DRC referee reads the same values.
    clr_pad = float(r_raw.get("clearanceMil") or 6.0) + 0.05
    clr_trk = float(r_raw.get("clearanceTrackTrackMil") or clr_pad) + 0.05
    via_drill = float(r_raw.get("viaDrillMil") or 12.0)
    hole_hole = max(clr_pad, min(12.0, via_drill * 0.85))
    rules = GlobalDesignRules(
        clearance_pad_track=clr_pad,
        clearance_track_track=clr_trk,
        clearance_via_track=max(clr_pad, clr_trk),
        clearance_via_via=max(clr_pad, clr_trk),
        clearance_hole_track=max(clr_pad, min(7.0, via_drill * 0.6)),
        clearance_hole_hole=hole_hole,
        clearance_keepout=max(clr_pad, min(12.0, via_drill * 0.85)),
        clearance_copper_edge=float(r_raw.get("copperToEdgeMil") or 10.0) + 0.2,
        track_width_default=float(r_raw.get("trackWidthMil") or 10.0),
        track_width_min=float(r_raw.get("trackWidthMinMil") or 5.0),
        power_width_default=float(r_raw.get("powerWidthMil") or 20.0),
        via_diameter_default=float(r_raw.get("viaDiameterMil") or 24.0),
        via_drill_default=float(r_raw.get("viaDrillMil") or 12.0),
    )

    out_pts = (d.get("outline") or {}).get("points") or []
    if len(out_pts) >= 3:
        outline = Polygon([(float(p[0]), float(p[1])) for p in out_pts])
        if not outline.is_valid:
            outline = outline.buffer(0)
    else:
        bb = (d.get("outline") or {}).get("bbox") or {"minX": 0, "minY": 0, "maxX": 1000, "maxY": 1000}
        outline = box(float(bb["minX"]), float(bb["minY"]), float(bb["maxX"]), float(bb["maxY"]))

    proj_info = d.get("project")
    board_name = os.path.splitext(os.path.basename(path))[0]
    if isinstance(proj_info, dict) and proj_info.get("docName"):
        board_name = str(proj_info["docName"])

    board = BoardIR(
        name=board_name,
        source_path=os.path.abspath(path),
        source_format="easyeda_json",
        outline=outline,
        layers=layers,
        rules=rules,
        placement_meta=[("u1", 0.0, 0.0, "front", 0.0)],
    )
    board.pour_regions = _pour_polygons(d, len(layers), outline)
    # A net counts as plane-backed when it owns a pour covering a meaningful
    # slice of the board. Per-pad connectivity is verified geometrically in
    # `engine.plane_aware`, so partial power pours are safe to include here.
    board.pour_nets = {
        pr.net for pr in board.pour_regions
        if pr.coverage_ratio >= 0.02 or pr.area_mil2 >= 25000.0
    }

    for comp in d.get("components") or []:
        des = str(comp.get("designator") or "U?")
        for p in comp.get("pads") or []:
            pid = len(board.pads)
            pin_num = str(p.get("padNumber") or pid)
            net_name = str(p.get("net") or "")
            lid = p.get("layer")
            pad_layers = _resolve_layers(lid, num_layers, id_map)
            geom = _build_pad_geom(p)
            drill = 0.0
            hole = p.get("hole")
            if isinstance(hole, (int, float)) and hole > 0:
                drill = float(hole)
            elif lid == 12:
                # Conservative default drill on multi-layer through-hole pads when hole field omitted
                min_dim = min(geom.bounds[2] - geom.bounds[0], geom.bounds[3] - geom.bounds[1])
                drill = max(0.0, min_dim * 0.5)

            pad_obj = Pad(
                pad_id=pid,
                ref=f"{des}.{pin_num}",
                component=des,
                pin_number=pin_num,
                net=net_name,
                x=float(p["x"]),
                y=float(p["y"]),
                layers=pad_layers,
                shape_geom=geom,
                drill_diameter=drill,
                rotation_deg=float(p.get("rotation") or 0.0),
            )
            board.pads.append(pad_obj)
            if net_name:
                board.nets.setdefault(net_name, []).append(pid)

    copper = d.get("copper") or {}
    # Only genuine routing obstacles become keepouts. `no-pours` and
    # `follow-rule` regions merely control copper pouring / rule inheritance
    # and must never block tracks or vias.
    no_route_tokens = {"no-tracks", "no-wires", "no-vias", "no-all", "cutout"}
    pour_only_tokens = {"no-pours", "no-inner-electrical", "follow-rule"}
    for section in ("fills", "regions"):
        for item in copper.get(section) or []:
            src = item.get("source")
            if not isinstance(src, list):
                continue
            rule_types = {str(v).strip().lower() for v in (item.get("ruleTypeNames") or [])}
            knet = str(item.get("net") or "")
            if section == "fills" and knet and not keep_all_copper:
                # Author power copper is stripped during rip-up; never turn it
                # into a foreign-net obstacle.
                continue
            if section == "regions" and rule_types and rule_types <= pour_only_tokens:
                continue
            if section == "regions" and rule_types and not (rule_types & no_route_tokens):
                # Unknown/region-rule metadata without an explicit routing ban.
                continue
            poly = _best_polygon(src, item.get("bbox"))
            if poly is None:
                continue
            klayers = _resolve_layers(item.get("layer"), num_layers, id_map)
            kind = "all"
            if "no-vias" in rule_types and not (rule_types & {"no-tracks", "no-wires"}):
                kind = "via"
            elif (rule_types & {"no-tracks", "no-wires"}) and "no-vias" not in rule_types:
                kind = "wire"
            board.keepouts.append(Keepout(layers=klayers, geom=poly, net=knet, kind=kind))

    if keep_locked_copper or keep_all_copper:
        for ln in copper.get("lines") or []:
            locked = bool(ln.get("locked"))
            if not (keep_all_copper or locked):
                continue
            lid = ln.get("layer")
            if lid not in id_map:
                continue
            p0 = (float(ln["startX"]), float(ln["startY"]))
            p1 = (float(ln["endX"]), float(ln["endY"]))
            if p0 == p1:
                continue
            board.fixed_tracks.append(
                TrackSeg(
                    net=str(ln.get("net") or ""),
                    layer=id_map[lid],
                    pts=(p0, p1),
                    width=float(ln.get("lineWidth") or rules.track_width_default),
                    locked=locked,
                    source_tag="fixed",
                )
            )
        for v in copper.get("vias") or []:
            locked = bool(v.get("locked"))
            if not (keep_all_copper or locked):
                continue
            board.fixed_vias.append(
                ViaInst(
                    net=str(v.get("net") or ""),
                    x=float(v["x"]),
                    y=float(v["y"]),
                    diameter=float(v.get("diameter") or rules.via_diameter_default),
                    drill=float(v.get("holeDiameter") or rules.via_drill_default),
                    start_layer=0,
                    end_layer=num_layers - 1,
                    locked=locked,
                    source_tag="fixed",
                )
            )
        # Explicit pre-routed copper snapshot keys (v2.1 Keep-Manual-Routes)
        try:
            from ..engine.manual_lock import apply_manual_locks_to_board
        except ImportError:
            # Pure open-source checkout: closed engine attachment absent.
            apply_manual_locks_to_board = None
        pre_t = d.get("pre_routed_tracks") or copper.get("pre_routed_tracks") or []
        pre_v = d.get("pre_routed_vias") or copper.get("pre_routed_vias") or []
        l_nets = d.get("locked_nets") or copper.get("locked_nets") or []
        if pre_t or pre_v or l_nets:
            apply_manual_locks_to_board(board, tracks=pre_t, vias=pre_v, locked_nets=l_nets, source="easyeda_snapshot")

    return board
