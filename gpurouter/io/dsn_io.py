"""Specctra `.dsn` -> canonical `BoardIR` loader.

Enables standalone operation (KiCad, Altium, Allegro, EasyEDA DSN exports)
without requiring EasyEDA live bridge.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..core.ir import (
    BoardIR,
    GlobalDesignRules,
    Keepout,
    LayerSpec,
    Pad,
    TrackSeg,
    ViaInst,
)
from . import sexpr as S


def _f(x) -> float:
    return float(x)


def _unit_to_mil(unit_name: str) -> float:
    u = unit_name.lower()
    if u == "mil":
        return 1.0
    if u == "mm":
        return 1000.0 / 25.4
    if u == "um":
        return 1.0 / 25.4
    if u in ("in", "inch"):
        return 1000.0
    return 1.0


def _rot(pts: np.ndarray, deg: float) -> np.ndarray:
    if not deg:
        return pts
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.stack([pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c], axis=1)


def _parse_shape(node, layer_idx: Dict[str, int], all_layers: List[int], scale: float):
    h = S.head(node)
    a = S.atoms(node)
    if not a:
        return []
    lname = a[0]
    layers = all_layers if lname in ("signal", "pcb") else ([layer_idx[lname]] if lname in layer_idx else [])
    out = []
    if h == "circle":
        d = _f(a[1]) * scale
        cx, cy = (_f(a[2]) * scale, _f(a[3]) * scale) if len(a) >= 4 else (0.0, 0.0)
        for li in layers:
            out.append((li, "circle", np.array([[cx, cy]]), d * 0.5))
    elif h == "rect":
        x1, y1, x2, y2 = (_f(v) * scale for v in a[1:5])
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        for li in layers:
            out.append((li, "poly", pts, 0.0))
    elif h in ("polygon", "path", "polyline_path"):
        ap = _f(a[1]) * scale
        nums = [_f(v) * scale for v in a[2:]]
        pts = np.array(nums[: len(nums) // 2 * 2]).reshape(-1, 2)
        kind = "poly" if h == "polygon" else "path"
        if len(pts) > 1:
            keep = np.ones(len(pts), bool)
            keep[1:] = np.any(np.abs(np.diff(pts, axis=0)) > 1e-9, axis=1)
            pts = pts[keep]
        for li in layers:
            out.append((li, kind, pts, ap * 0.5))
    return out


def _shape_to_shapely(kind: str, pts: np.ndarray, hw: float) -> BaseGeometry:
    if kind == "circle":
        return Point(float(pts[0, 0]), float(pts[0, 1])).buffer(max(0.2, hw), quad_segs=12)
    if kind == "poly" and len(pts) >= 3:
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        return p.buffer(hw, join_style="round") if hw > 0.05 else p
    if len(pts) >= 2:
        return LineString(pts).buffer(max(0.2, hw), cap_style="round", join_style="round", quad_segs=8)
    return Point(float(pts[0, 0]), float(pts[0, 1])).buffer(max(0.2, hw), quad_segs=8)


def load_dsn(path: str, keep_existing_wiring: bool = False) -> BoardIR:
    """Load Specctra `.dsn` file into canonical `BoardIR` (all coords normalized to mil)."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        root = S.parse(fh.read())

    at = S.atoms(root)
    bname = str(at[0]) if at else os.path.splitext(os.path.basename(path))[0]

    unit = "mil"
    resolution = 1000
    res_node = S.child(root, "resolution")
    if res_node and len(res_node) >= 3:
        unit = str(res_node[1])
        resolution = int(float(res_node[2]))
    scale = _unit_to_mil(unit)

    host_cad, host_ver = "EasyEDA Pro", "4.1.71"
    parser_node = S.child(root, "parser")
    if parser_node:
        hc = S.child(parser_node, "host_cad")
        hv = S.child(parser_node, "host_version")
        if hc and len(hc) > 1:
            host_cad = str(hc[1])
        if hv and len(hv) > 1:
            host_ver = str(hv[1])

    st = S.child(root, "structure")
    raw_layers: List[Tuple[str, str]] = []
    for ln in S.children(st, "layer"):
        lname = str(ln[1])
        tp = S.child(ln, "type")
        lkind = str(tp[1]) if tp and len(tp) > 1 else "signal"
        raw_layers.append((lname, lkind))

    nl = len(raw_layers)
    layers: List[LayerSpec] = []
    for idx, (lname, lkind) in enumerate(raw_layers):
        if idx == 0:
            eid = 1
        elif idx == nl - 1:
            eid = 2
        else:
            eid = 14 + idx
        layers.append(LayerSpec(idx, lname, eid, kind=lkind, copper_oz=(1.0 if idx in (0, nl - 1) else 0.5)))

    layer_idx = {l.name: l.index for l in layers}
    all_layers = list(range(nl))

    outline = None
    bnd = S.child(st, "boundary")
    if bnd:
        for sh in S.children(bnd):
            parsed = _parse_shape(sh, layer_idx, all_layers, scale)
            if parsed and len(parsed[0][2]) >= 3:
                poly = Polygon(parsed[0][2])
                outline = poly if poly.is_valid else poly.buffer(0)
                break

    rules = GlobalDesignRules()
    for r in S.children(st, "rule"):
        for item in S.children(r):
            if S.head(item) == "clear" and len(item) >= 2:
                val = _f(item[1]) * scale
                if len(item) == 2:
                    rules.clearance_pad_track = val
                    rules.clearance_track_track = val
                    rules.clearance_via_track = val
                    rules.clearance_via_via = val
                    # Preserve finer HDI board rules (< 3.5 mil) parsed from .dsn
                    # instead of letting the 7.0 mil EasyEDA default override them.
                    if val < 3.5:
                        rules.clearance_hole_track = min(rules.clearance_hole_track, val)
            elif S.head(item) == "width" and len(item) >= 2:
                wval = _f(item[1]) * scale
                rules.track_width_default = wval
                # Preserve finer HDI board trace-width minima (< 3.5 mil).
                if wval < 3.5:
                    rules.track_width_min = min(rules.track_width_min, wval)

    vnode = S.child(st, "via")
    if vnode and len(vnode) > 1:
        rules.via_padstack_default = str(vnode[1])

    keepouts: List[Keepout] = []
    for kname, kkind in (("keepout", "all"), ("via_keepout", "via"), ("wire_keepout", "wire")):
        for ko in S.children(st, kname):
            for sh in S.children(ko):
                for li, skind, pts, hw in _parse_shape(sh, layer_idx, all_layers, scale):
                    keepouts.append(Keepout(layers=(li,), geom=_shape_to_shapely(skind, pts, hw), kind=kkind))

    lib = S.child(root, "library")
    padstacks: Dict[str, list] = {}
    for ps in S.children(lib, "padstack"):
        shapes = []
        for shp in S.children(ps, "shape"):
            for sub in S.children(shp):
                shapes.extend(_parse_shape(sub, layer_idx, all_layers, scale))
        padstacks[str(ps[1])] = shapes

    if rules.via_padstack_default in padstacks:
        vshapes = padstacks[rules.via_padstack_default]
        circs = [hw * 2.0 for _, k, _, hw in vshapes if k == "circle"]
        if circs:
            rules.via_diameter_default = max(circs)
            rules.via_drill_default = rules.via_diameter_default * 0.5

    images: Dict[str, list] = {}
    for im in S.children(lib, "image"):
        pins = []
        for p in S.children(im, "pin"):
            a = S.atoms(p)
            rot = 0.0
            rn = S.child(p, "rotate")
            if rn and len(rn) > 1:
                rot = _f(rn[1])
            pins.append((str(a[0]), str(a[1]), _f(a[2]) * scale, _f(a[3]) * scale, rot))
        images[str(im[1])] = pins

    board = BoardIR(
        name=bname,
        source_path=os.path.abspath(path),
        source_format="dsn",
        host_cad=host_cad,
        host_version=host_ver,
        resolution=resolution,
        outline=outline or box(0, 0, 1000, 1000),
        layers=layers,
        rules=rules,
        keepouts=keepouts,
    )

    pad_by_ref: Dict[str, Pad] = {}
    pl = S.child(root, "placement")
    for comp in S.children(pl, "component"):
        img = images.get(str(comp[1]), [])
        for place in S.children(comp, "place"):
            a = S.atoms(place)
            cname = str(a[0])
            cx, cy = _f(a[1]) * scale, _f(a[2]) * scale
            side = str(a[3]) if len(a) > 3 else "front"
            crot = _f(a[4]) if len(a) > 4 else 0.0
            board.placement_meta.append((cname, cx, cy, side, crot))
            for ps_name, pin_id, px, py, prot in img:
                lp = np.array([[px, py]])
                if side == "back":
                    lp = lp * [-1.0, 1.0]
                cpos = _rot(lp, crot)[0] + [cx, cy]
                p_layers: List[int] = []
                geoms: List[BaseGeometry] = []
                for li, skind, pts, hw in padstacks.get(ps_name, []):
                    q = _rot(pts, prot) + [px, py]
                    if side == "back":
                        q = q * [-1.0, 1.0]
                        li = nl - 1 - li
                    q = _rot(q, crot) + [cx, cy]
                    p_layers.append(li)
                    geoms.append(_shape_to_shapely(skind, q, hw))
                uniq_layers = tuple(sorted(set(p_layers))) if p_layers else (0,)
                u_geom = unary_union(geoms) if geoms else Point(float(cpos[0]), float(cpos[1])).buffer(5.0)
                drill = 0.0
                if len(uniq_layers) > 1:
                    min_d = min(u_geom.bounds[2] - u_geom.bounds[0], u_geom.bounds[3] - u_geom.bounds[1])
                    drill = max(0.0, min_d * 0.5)
                pid = len(board.pads)
                ref = f"{cname}-{pin_id}"
                pad_obj = Pad(
                    pad_id=pid,
                    ref=ref,
                    component=cname,
                    pin_number=pin_id,
                    net="",
                    x=float(cpos[0]),
                    y=float(cpos[1]),
                    layers=uniq_layers,
                    shape_geom=u_geom,
                    drill_diameter=drill,
                    rotation_deg=crot + prot,
                    padstack_name=ps_name,
                )
                pad_by_ref[ref] = pad_obj
                board.pads.append(pad_obj)

    netw = S.child(root, "network")
    for net in S.children(netw, "net"):
        nname = str(net[1])
        pins_node = S.child(net, "pins")
        if pins_node:
            for ref in S.atoms(pins_node):
                p = pad_by_ref.get(str(ref))
                if p is not None:
                    p.net = nname
                    board.nets.setdefault(nname, []).append(p.pad_id)

    if keep_existing_wiring:
        wiring = S.child(root, "wiring")
        for w in S.children(wiring, "wire"):
            nn = S.child(w, "net")
            nname = str(nn[1]) if nn and len(nn) > 1 else ""
            tp = S.child(w, "type")
            locked = bool(tp and len(tp) > 1 and str(tp[1]) in ("protect", "fix"))
            for sh in S.children(w):
                if S.head(sh) in ("path", "polyline_path"):
                    for li, _, pts, hw in _parse_shape(sh, layer_idx, all_layers, scale):
                        if len(pts) >= 2:
                            board.fixed_tracks.append(
                                TrackSeg(
                                    net=nname,
                                    layer=li,
                                    pts=tuple((float(pt[0]), float(pt[1])) for pt in pts),
                                    width=hw * 2.0,
                                    locked=locked,
                                    source_tag="fixed",
                                )
                            )
        for v in S.children(wiring, "via"):
            a = S.atoms(v)
            nn = S.child(v, "net")
            nname = str(nn[1]) if nn and len(nn) > 1 else ""
            tp = S.child(v, "type")
            locked = bool(tp and len(tp) > 1 and str(tp[1]) in ("protect", "fix"))
            board.fixed_vias.append(
                ViaInst(
                    net=nname,
                    x=_f(a[1]) * scale,
                    y=_f(a[2]) * scale,
                    diameter=rules.via_diameter_default,
                    drill=rules.via_drill_default,
                    start_layer=0,
                    end_layer=nl - 1,
                    padstack=str(a[0]),
                    locked=locked,
                    source_tag="fixed",
                )
            )

    if outline is None and board.pads:
        xs = [p.x for p in board.pads]
        ys = [p.y for p in board.pads]
        board.outline = box(min(xs) - 100.0, min(ys) - 100.0, max(xs) + 100.0, max(ys) + 100.0)

    return board
