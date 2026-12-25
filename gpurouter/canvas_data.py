"""Compact, JSON-friendly canvas snapshots for the desktop 2D PCB viewer (S5-1).

The module is a **pure read-only adapter**: it never re-parses the source board
file and never mutates `BoardIR` / `RouteResult`. It only projects the canonical
IR (mils, bottom-left origin) into the small payload consumed by
``GET /api/canvas`` and rendered by the HTML5 canvas at 60 fps.

Payload budgets are explicit so a 16-layer / 2000-pad board cannot stall the UI:
tracks, vertices and unrouted fly-lines are capped and all coordinates are
rounded to 2 decimals (0.01 mil, far below any manufacturing resolution).
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

MIL_TO_MM = 0.0254

#: Rendering budget per snapshot.
MAX_TRACKS = 20_000
MAX_POINTS_PER_TRACK = 64
MAX_RATSNEST_LINES = 4_000
MAX_PADS = 12_000

#: Specctra-style layer colours: top red, bottom blue, inners green/purple/orange.
LAYER_COLORS: Tuple[str, ...] = (
    "#e5484d",  # 0 TopLayer
    "#4ade80",  # 1 Inner1
    "#a78bfa",  # 2 Inner2
    "#f97316",  # 3 Inner3
    "#22d3ee",  # 4 Inner4
    "#f472b6",  # 5 Inner5
    "#facc15",  # 6 Inner6
    "#60a5fa",  # 7 Inner7
    "#34d399",  # 8 Inner8
    "#818cf8",  # 9 Inner9
)
BOTTOM_COLOR = "#3b82f6"
VIA_COLOR = "#fbbf24"
THROUGH_HOLE_COLOR = "#fbbf24"


def layer_color(index: int, total_layers: int = 0) -> str:
    """Return the stable display colour of a copper layer index."""
    if total_layers > 1 and index == total_layers - 1:
        return BOTTOM_COLOR
    if 0 <= index < len(LAYER_COLORS):
        return LAYER_COLORS[index]
    return LAYER_COLORS[index % len(LAYER_COLORS)]


def _round_xy(x: float, y: float) -> List[float]:
    """Round a mil coordinate to the canvas payload precision."""
    return [round(float(x), 2), round(float(y), 2)]


def _thin_points(points: Sequence[Tuple[float, float]], limit: int = MAX_POINTS_PER_TRACK) -> List[List[float]]:
    """Evenly sample a polyline, always preserving its first and last vertex."""
    pts = list(points)
    if len(pts) <= limit:
        return [_round_xy(x, y) for x, y in pts]
    if limit < 2:
        return [_round_xy(*pts[0])]
    step = (len(pts) - 1) / float(limit - 1)
    picked: List[List[float]] = []
    for i in range(limit):
        picked.append(_round_xy(*pts[min(len(pts) - 1, int(round(i * step)))]))
    return picked


def _outline_coords(board: Any) -> List[List[float]]:
    """Extract the board outline as one or more closed mil polylines."""
    geom = getattr(board, "outline", None)
    if geom is None or geom.is_empty:
        return []
    geoms: List[Any] = []
    geom_type = getattr(geom, "geom_type", "")
    if geom_type == "Polygon":
        geoms = [geom]
    elif geom_type in ("MultiPolygon", "GeometryCollection"):
        geoms = [g for g in getattr(geom, "geoms", ()) if getattr(g, "geom_type", "") == "Polygon"]
    out: List[List[float]] = []
    for poly in geoms:
        ring = getattr(poly, "exterior", None)
        if ring is None:
            continue
        coords = [_round_xy(x, y) for x, y in ring.coords]
        if len(coords) >= 3:
            out.append(coords)
    return out


def _board_bbox(board: Any) -> Tuple[float, float, float, float]:
    """Return `(x0, y0, x1, y1)` in mils; fall back to a 100x100 mil draft box."""
    try:
        x0, y0, x1, y1 = board.bounds
        if x1 > x0 and y1 > y0:
            return float(x0), float(y0), float(x1), float(y1)
    except Exception:
        pass
    return 0.0, 0.0, 100.0, 100.0


def _prim_ratsnest(coords: Dict[int, Tuple[float, float]]) -> List[List[float]]:
    """Minimum spanning tree over pad centres (primitive fly-line topology).

    Args:
        coords: Mapping of `pad_id` to `(x_mil, y_mil)`.

    Returns:
        A list of ``[x1, y1, x2, y2]`` lines in mils.
    """
    ids = sorted(coords)
    if len(ids) < 2:
        return []
    unused = set(ids)
    current = ids[0]
    unused.remove(current)
    lines: List[List[float]] = []
    while unused and len(lines) < MAX_RATSNEST_LINES:
        cx, cy = coords[current]
        nearest = min(
            unused,
            key=lambda pid: (coords[pid][0] - cx) ** 2 + (coords[pid][1] - cy) ** 2,
        )
        nx, ny = coords[nearest]
        lines.append([round(cx, 2), round(cy, 2), round(nx, 2), round(ny, 2)])
        unused.remove(nearest)
        current = nearest
    return lines


def _pad_shape(geom: Any) -> str:
    """Classify a pad's Shapely geometry into the two shapes the canvas draws."""
    if geom is None or getattr(geom, "is_empty", True):
        return "circle"
    kind = getattr(geom, "geom_type", "")
    if kind == "Polygon":
        exterior = getattr(geom, "exterior", None)
        if exterior is not None and len(exterior.coords) <= 5:
            return "rect"
    return "circle"


def build_canvas_snapshot(
    board: Any,
    result: Any = None,
    progress: Optional[Dict[str, Any]] = None,
    job: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Project a `BoardIR` (and optional `RouteResult`) into a canvas snapshot.

    Args:
        board: Canonical `BoardIR`. Its source file is never re-read.
        result: Optional `RouteResult`; when supplied, its tracks/vias/unrouted
            pairs replace the default (pads + ratsnest only) view.
        progress: Optional already-serialised `ProgressTracker.as_dict()`.
        job: Optional compact job status used to fill progress when no
            `ProgressTracker` is attached.

    Returns:
        A JSON-serialisable dict matching the ``/api/canvas`` contract.
    """
    layers: List[Dict[str, Any]] = []
    total_layers = int(getattr(board, "num_layers", 0) or 0)
    for spec in getattr(board, "layers", ()) or ():
        idx = int(getattr(spec, "index", len(layers)))
        layers.append(
            {
                "index": idx,
                "name": str(getattr(spec, "name", f"Inner{idx}")),
                "color": layer_color(idx, total_layers),
            }
        )

    x0, y0, x1, y1 = _board_bbox(board)
    board_payload: Dict[str, Any] = {
        "name": str(getattr(board, "name", "") or ""),
        "bbox_mil": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
        "size_mm": [round((x1 - x0) * MIL_TO_MM, 3), round((y1 - y0) * MIL_TO_MM, 3)],
    }

    pads_payload: List[Dict[str, Any]] = []
    pad_xy: Dict[int, Tuple[float, float]] = {}
    for pad in list(getattr(board, "pads", ()) or ())[:MAX_PADS]:
        pid = int(getattr(pad, "pad_id", len(pads_payload)))
        px, py = float(getattr(pad, "x", 0.0)), float(getattr(pad, "y", 0.0))
        pad_xy[pid] = (px, py)
        bx0, by0, bx1, by1 = getattr(pad, "bbox", (px, py, px, py))
        radius = max(bx1 - bx0, by1 - by0) * 0.5
        pad_layers = [int(v) for v in (getattr(pad, "layers", ()) or ())]
        pads_payload.append(
            {
                "id": pid,
                "net": str(getattr(pad, "net", "") or ""),
                "ref": str(getattr(pad, "ref", "") or ""),
                "x": round(px, 2),
                "y": round(py, 2),
                "r": round(float(radius), 2),
                "layers": pad_layers,
                "shape": _pad_shape(getattr(pad, "shape_geom", None)),
                "drill": round(float(getattr(pad, "drill_diameter", 0.0) or 0.0), 2),
            }
        )

    tracks_payload: List[Dict[str, Any]] = []
    vias_payload: List[Dict[str, Any]] = []
    ratsnest: List[List[float]] = []

    if result is not None:
        all_tracks = list(result.all_tracks(board, include_fixed=True))
        all_vias = list(result.all_vias(board, include_fixed=True))
        for seg in all_tracks[:MAX_TRACKS]:
            tracks_payload.append(
                {
                    "net": str(getattr(seg, "net", "") or ""),
                    "layer": int(getattr(seg, "layer", 0)),
                    "pts": _thin_points(getattr(seg, "pts", ()) or ()),
                    "w": round(float(getattr(seg, "width", 0.0)), 2),
                    "tag": str(getattr(seg, "source_tag", "") or ""),
                }
            )
        seen_vias: set = set()
        for via in all_vias:
            vx, vy = float(getattr(via, "x", 0.0)), float(getattr(via, "y", 0.0))
            ps = str(getattr(via, "padstack", "") or "")
            key = (ps, round(vx, 2), round(vy, 2))
            if key in seen_vias:
                continue
            seen_vias.add(key)
            vias_payload.append(
                {
                    "net": str(getattr(via, "net", "") or ""),
                    "x": round(vx, 2),
                    "y": round(vy, 2),
                    "d": round(float(getattr(via, "diameter", 0.0)), 2),
                    "drill": round(float(getattr(via, "drill", 0.0)), 2),
                    "layers": [
                        int(getattr(via, "start_layer", 0)),
                        int(getattr(via, "end_layer", total_layers - 1)),
                    ],
                }
            )
        # Authoritative unrouted pairs from the engine win over the MST guess.
        unrouted = getattr(result, "unrouted_pairs", ()) or ()
        for pair in unrouted[:MAX_RATSNEST_LINES]:
            if len(pair) < 3:
                continue
            pa, pb = pad_xy.get(int(pair[1])), pad_xy.get(int(pair[2]))
            if pa and pb:
                ratsnest.append([round(pa[0], 2), round(pa[1], 2), round(pb[0], 2), round(pb[1], 2)])
        if not ratsnest and not unrouted:
            ratsnest = _prim_ratsnest(pad_xy)
    else:
        # No routing result yet: show one MST per routable net, not a hairball.
        for net_name, pad_ids in (getattr(board, "routable_nets", lambda: {})() or {}).items():
            if not net_name or len(pad_ids) < 2:
                continue
            coords = {int(pid): pad_xy[int(pid)] for pid in pad_ids if int(pid) in pad_xy}
            ratsnest.extend(_prim_ratsnest(coords))
            if len(ratsnest) >= MAX_RATSNEST_LINES:
                ratsnest = ratsnest[:MAX_RATSNEST_LINES]
                break

    progress_payload: Dict[str, Any] = {
        "iteration": 0,
        "max_iters": 0,
        "completion_pct": 0.0,
        "current_net": "",
        "stage": "idle",
        "eta_sec": None,
    }
    if progress:
        progress_payload.update(
            {
                "iteration": int(progress.get("iteration") or 0),
                "max_iters": int(progress.get("max_iters") or 0),
                "completion_pct": float(progress.get("overall_pct") or progress.get("completion_pct") or 0.0),
                "current_net": str(progress.get("current_net") or ""),
                "stage": str(progress.get("phase") or progress.get("stage") or "idle"),
                "eta_sec": progress.get("eta_sec"),
            }
        )
    if job:
        if not progress or not progress.get("phase"):
            progress_payload["stage"] = str(job.get("stage") or progress_payload["stage"])
        if not progress_payload["max_iters"]:
            progress_payload["max_iters"] = int(job.get("max_iters") or 0)

    return {
        "board": board_payload,
        "layers": layers,
        "outline": _outline_coords(board),
        "pads": pads_payload,
        "tracks": tracks_payload,
        "vias": vias_payload,
        "ratsnest": ratsnest,
        "progress": progress_payload,
        "stats": {
            "pads": len(pads_payload),
            "tracks": len(tracks_payload),
            "vias": len(vias_payload),
            "ratsnest": len(ratsnest),
        },
    }


def dumps_compact(snapshot: Dict[str, Any]) -> bytes:
    """Serialise a snapshot with no cosmetic whitespace (60 fps friendly)."""
    return json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


__all__ = [
    "LAYER_COLORS",
    "layer_color",
    "build_canvas_snapshot",
    "dumps_compact",
]
