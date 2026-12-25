"""Zero-Disconnect Specctra `.ses` Exporter & Importer.

Eliminates all 3 historical SES connection bugs:
1. Dynamic per-board `LayerSpec.name` lookup (works for 1, 2, 4, 6 .. 32 layers;
   never mislabels `BottomLayer` as `Inner5`).
2. Per-segment exact width emission (`int(round(seg.width * scale))`), supporting
   multi-width power/signal/neck-down traces natively.
3. Collinear simplification that strictly preserves start/end vertices and never
   drops short pad-center-to-via bridge segments (`>= 0.01 mil`).
4. Span-exact padstacks: a blind/buried via only carries shapes on the layers it
   actually reaches.  Emitting all `num_layers` shapes turned every blind via
   into a through via on re-import, inventing copper on inner layers that the
   in-process DRC could never see.
5. Drill-exact via padstacks (`GPUROUTER_SES_EXACT_VIA=1`, default OFF): when
   the switch is on, vias are grouped by
   ``(base name, start, end, ring diameter, drill diameter)`` and the padstack
   name carries the real copper ring and drill diameters
   (``{base}_l{lo}_{hi}_d{ring_mil*1000}_h{drill_mil*1000}``, e.g.
   ``via0_l0_2_d12120_h5120``).  ``load_ses`` parses that suffix back into
   ``diameter``/``drill``/span regardless of the switch, so a gauge can read an
   exact-via SES without setting the flag.  With the switch off, both export
   and load are byte-for-byte identical to the pre-switch behaviour.
"""
from __future__ import annotations

import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.ir import BoardIR, RouteResult, TrackSeg, ViaInst
from . import sexpr as S

#: Opt-in switch: exact copper-ring + drill diameters in via padstack names.
#: Only the literal ``GPUROUTER_SES_EXACT_VIA=1`` enables it (default OFF).
_SES_EXACT_VIA_ENV = "GPUROUTER_SES_EXACT_VIA"


def ses_exact_via_enabled() -> bool:
    """True only for the literal ``GPUROUTER_SES_EXACT_VIA=1`` (default OFF)."""
    return (os.environ.get(_SES_EXACT_VIA_ENV, "0") or "").strip() == "1"


def simplify_polyline(pts: Sequence[Tuple[float, float]], eps_mil: float = 1e-4) -> Tuple[Tuple[float, float], ...]:
    """Remove redundant collinear interior points while strictly keeping endpoints."""
    cleaned: List[Tuple[float, float]] = []
    for p in pts:
        xy = (float(p[0]), float(p[1]))
        if not cleaned or math.hypot(xy[0] - cleaned[-1][0], xy[1] - cleaned[-1][1]) > eps_mil:
            cleaned.append(xy)
    if len(cleaned) <= 2:
        return tuple(cleaned)

    out: List[Tuple[float, float]] = [cleaned[0]]
    for i in range(1, len(cleaned) - 1):
        x0, y0 = out[-1]
        x1, y1 = cleaned[i]
        x2, y2 = cleaned[i + 1]
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x1, y2 - y1
        cross = abs(dx1 * dy2 - dy1 * dx2)
        dot = dx1 * dx2 + dy1 * dy2
        if cross <= eps_mil * (math.hypot(dx1, dy1) + math.hypot(dx2, dy2)) and dot >= 0.0:
            continue
        out.append(cleaned[i])
    out.append(cleaned[-1])
    return tuple(out)


def _quote_atom(s: str) -> str:
    if not s or any(ch in s for ch in ' \t\r\n()"'):
        return f'"{s}"'
    return s


_PADSTACK_SPAN_RE = re.compile(r"_l(\d+)_(\d+)$")
# Exact-via suffix written when GPUROUTER_SES_EXACT_VIA=1:
# ``_l<lo>_<hi>_d<ring*1000>_h<drill*1000>`` (integers, resolution mil 1000).
_PADSTACK_EXACT_RE = re.compile(r"_l(\d+)_(\d+)_d(\d+)_h(\d+)$")


def _via_span(via: ViaInst, num_layers: int) -> Tuple[int, int]:
    """Resolve a via's copper span to inclusive ``(lo, hi)`` layer indices."""
    return via.normalized_span(num_layers)


def _base_padstack(name: str) -> str:
    """Strip the exact-via and ``_l<lo>_<hi>`` span suffixes :func:`export_ses` adds."""
    return _PADSTACK_SPAN_RE.sub("", _PADSTACK_EXACT_RE.sub("", name))


def _parse_exact_padstack(name: str) -> Optional[Tuple[int, int, int, int]]:
    """Parse the drill-exact padstack suffix into ``(lo, hi, ring_int, drill_int)``.

    Returns ``None`` for names without the ``_l.._d.._h..`` suffix, so legacy
    SES files keep taking the circle/default-driven path (switch-independent).
    """
    m = _PADSTACK_EXACT_RE.search(name)
    if not m:
        return None
    lo, hi = int(m.group(1)), int(m.group(2))
    return (min(lo, hi), max(lo, hi), int(m.group(3)), int(m.group(4)))


def export_ses(
    out_path: str,
    board: BoardIR,
    result: RouteResult,
    include_fixed: bool = False,
) -> dict:
    """Write `RouteResult` to Specctra `.ses` (resolution mil 1000)."""
    sc = int(board.resolution or 1000)
    design = _quote_atom(board.name or "board")

    lines: List[str] = [
        f"(session {design}",
        f"  (base_design {design})",
        "  (placement",
        f"    (resolution mil {sc})",
    ]
    placements = board.placement_meta or [("u1", 0.0, 0.0, "front", 0.0)]
    for cname, cx, cy, side, rot in placements:
        lines.append(f"    (component {_quote_atom(cname)}")
        lines.append(
            f"      (place {_quote_atom(cname)} {int(round(cx * sc))} {int(round(cy * sc))} {side} {rot:g})"
        )
        lines.append("    )")
    lines.extend(
        [
            "  )",
            "  (was_is",
            "  )",
            "  (routes ",
            f"    (resolution mil {sc})",
            "    (parser",
            f'      (host_cad "{board.host_cad}")',
            f'      (host_version "{board.host_version}")',
            "    )",
        ]
    )

    tracks = result.all_tracks(board, include_fixed=include_fixed)
    vias = result.all_vias(board, include_fixed=include_fixed)

    # Collect distinct via padstacks, keyed by (base name, start, end) so a
    # blind/buried via never inherits copper on layers it does not reach.
    # With GPUROUTER_SES_EXACT_VIA=1 the key grows to include the exact ring
    # and drill diameters, so micro vias keep their true hole size on re-import.
    nl = board.num_layers
    exact_via = ses_exact_via_enabled()
    if exact_via:
        via_groups: Dict[Tuple[str, int, int, int, int], Tuple[float, float]] = {}
        for v in vias:
            base = v.padstack or board.rules.via_padstack_default
            lo, hi = _via_span(v, nl)
            key = (base, lo, hi, int(round(v.diameter * sc)), int(round(v.drill * sc)))
            prev = via_groups.get(key)
            if prev is None:
                via_groups[key] = (v.diameter, v.drill)
            else:
                via_groups[key] = (max(prev[0], v.diameter), max(prev[1], v.drill))
        if not via_groups:
            via_groups[
                (
                    board.rules.via_padstack_default,
                    0,
                    nl - 1,
                    int(round(board.rules.via_diameter_default * sc)),
                    int(round(board.rules.via_drill_default * sc)),
                )
            ] = (board.rules.via_diameter_default, board.rules.via_drill_default)
    else:
        via_groups_off: Dict[Tuple[str, int, int], float] = {}
        for v in vias:
            base = v.padstack or board.rules.via_padstack_default
            lo, hi = _via_span(v, nl)
            key = (base, lo, hi)
            via_groups_off[key] = max(via_groups_off.get(key, 0.0), v.diameter)
        if not via_groups_off:
            via_groups_off[(board.rules.via_padstack_default, 0, nl - 1)] = board.rules.via_diameter_default
        via_groups = via_groups_off  # type: ignore[assignment]

    base_counts: Dict[str, int] = {}
    for key in via_groups:
        base = key[0]
        base_counts[base] = base_counts.get(base, 0) + 1
    ps_names: Dict[Tuple[int, ...], str] = {}
    for key in sorted(via_groups):
        base, lo, hi = key[0], key[1], key[2]
        if exact_via:
            # Exact mode: ALWAYS carry the drill suffix, even when a base name
            # has a single group -- a bare name would lose the drill on reload.
            ps_names[key] = f"{base}_l{lo}_{hi}_d{key[3]}_h{key[4]}"
        elif base_counts[base] == 1:
            ps_names[key] = base
        else:
            ps_names[key] = f"{base}_l{lo}_{hi}"

    lines.append("    (library_out ")
    for key in sorted(via_groups):
        ps_name = ps_names[key]
        _, lo, hi = key[0], key[1], key[2]
        dia_rep = via_groups[key][0] if exact_via else via_groups[key]
        dia_int = int(round(dia_rep * sc))
        lines.append(f"      (padstack {_quote_atom(ps_name)}")
        for lspec in board.layers[lo:hi + 1]:
            lines.append("        (shape")
            lines.append(f"          (circle {lspec.name} {dia_int} 0 0)")
            lines.append("        )")
        lines.append("      )")
    lines.append("    )")

    by_net_tracks: Dict[str, List[TrackSeg]] = {}
    by_net_vias: Dict[str, List[ViaInst]] = {}
    for seg in tracks:
        if not seg.net:
            continue
        simp = simplify_polyline(seg.pts)
        if len(simp) >= 2:
            by_net_tracks.setdefault(seg.net, []).append(
                TrackSeg(seg.net, seg.layer, simp, seg.width, seg.locked, seg.source_tag)
            )
    for v in vias:
        if not v.net:
            continue
        by_net_vias.setdefault(v.net, []).append(v)

    all_nets = sorted(set(by_net_tracks) | set(by_net_vias))
    lines.append("    (network_out ")
    emitted_wires = 0
    emitted_vias = 0
    for net in all_nets:
        lines.append(f"      (net {_quote_atom(net)}")
        for seg in by_net_tracks.get(net, ()):
            lname = board.layers[seg.layer].name
            w_int = int(round(seg.width * sc))
            lines.append("        (wire")
            lines.append(f"          (path {lname} {w_int}")
            for x, y in seg.pts:
                lines.append(f"            {int(round(x * sc))} {int(round(y * sc))}")
            lines.append("          )")
            lines.append("        )")
            emitted_wires += 1

        seen_vias = set()
        for v in by_net_vias.get(net, ()):
            vx_i, vy_i = int(round(v.x * sc)), int(round(v.y * sc))
            base = v.padstack or board.rules.via_padstack_default
            lo, hi = _via_span(v, nl)
            if exact_via:
                ps = ps_names[
                    (base, lo, hi, int(round(v.diameter * sc)), int(round(v.drill * sc)))
                ]
            else:
                ps = ps_names[(base, lo, hi)]
            key = (ps, vx_i, vy_i)
            if key in seen_vias:
                continue
            seen_vias.add(key)
            lines.append(f"        (via {_quote_atom(ps)} {vx_i} {vy_i}")
            lines.append("        )")
            emitted_vias += 1
        lines.append("      )")

    lines.extend(["    )", "  )", ")"])
    text = "\n".join(lines) + "\n"
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)

    return {
        "nets": len(all_nets),
        "wires": emitted_wires,
        "vias": emitted_vias,
        "bytes": len(text),
        "path": os.path.abspath(out_path),
    }


def load_ses(ses_path: str, board: BoardIR) -> Tuple[RouteResult, List[str]]:
    """Parse any Specctra `.ses` back into `RouteResult` for offline DRC auditing.

    Returns `(RouteResult, warnings)` where `warnings` captures unknown layer names
    (for example, catching the historical `"Inner5"` bug on a 6-layer board!).
    """
    with open(ses_path, "r", encoding="utf-8", errors="replace") as fh:
        root = S.parse(fh.read())

    routes = S.child(root, "routes")
    res_node = S.child(routes, "resolution") if routes else None
    unit = str(res_node[1]).lower() if (res_node and len(res_node) >= 3) else "mil"
    res_div = float(res_node[2]) if (res_node and len(res_node) >= 3) else 1000.0
    unit_mul = 1.0
    if unit == "mm":
        unit_mul = 1000.0 / 25.4
    elif unit == "um":
        unit_mul = 1.0 / 25.4
    scale = unit_mul / res_div

    layer_map = {l.name: l.index for l in board.layers}
    padstack_dias: Dict[str, float] = {}
    padstack_spans: Dict[str, Tuple[int, int]] = {}
    lib_out = S.child(routes, "library_out") if routes else None
    for ps in S.children(lib_out, "padstack"):
        ps_name = str(ps[1])
        idxs: List[int] = []
        for shp in S.children(ps, "shape"):
            c = S.child(shp, "circle")
            if c and len(c) >= 3:
                padstack_dias[ps_name] = max(padstack_dias.get(ps_name, 0.0), float(c[2]) * scale)
                lidx = layer_map.get(str(c[1]))
                if lidx is not None:
                    idxs.append(lidx)
        if idxs:
            padstack_spans[ps_name] = (min(idxs), max(idxs))

    res = RouteResult(board_name=board.name)
    warnings: List[str] = []
    net_out = S.child(routes, "network_out") if routes else None
    for net_node in S.children(net_out, "net"):
        net_name = str(net_node[1])
        for w in S.children(net_node, "wire"):
            pnode = S.child(w, "path") or S.child(w, "polyline_path")
            if not pnode:
                continue
            a = S.atoms(pnode)
            if len(a) < 6:
                continue
            lname = str(a[0])
            if lname not in layer_map:
                warnings.append(f"Unknown layer '{lname}' on net '{net_name}' (wire dropped)")
                continue
            width_mil = float(a[1]) * scale
            coords = [float(v) * scale for v in a[2:]]
            pts = tuple((coords[k], coords[k + 1]) for k in range(0, len(coords) - 1, 2))
            if len(pts) >= 2:
                res.tracks.append(TrackSeg(net=net_name, layer=layer_map[lname], pts=pts, width=width_mil))

        for v in S.children(net_node, "via"):
            a = S.atoms(v)
            if len(a) < 3:
                continue
            ps_name = str(a[0])
            vx, vy = float(a[1]) * scale, float(a[2]) * scale
            # A drill-exact padstack name (GPUROUTER_SES_EXACT_VIA=1 export)
            # carries the real ring/drill diameters and span; parsing it is
            # switch-independent so a gauge can read such SES files without
            # setting the flag.  Plain names keep the legacy circle/default
            # behaviour unchanged.
            exact = _parse_exact_padstack(ps_name)
            if exact is not None:
                lo, hi, dia_int, drill_int = exact
                dia = dia_int * unit_mul / res_div
                drill = drill_int * unit_mul / res_div
            else:
                dia = padstack_dias.get(ps_name, board.rules.via_diameter_default)
                lo, hi = padstack_spans.get(ps_name, (0, board.num_layers - 1))
                drill = board.rules.via_drill_default
            res.vias.append(
                ViaInst(
                    net=net_name,
                    x=vx,
                    y=vy,
                    diameter=dia,
                    drill=drill,
                    start_layer=lo,
                    end_layer=hi,
                    padstack=_base_padstack(ps_name),
                )
            )
    return res, warnings
