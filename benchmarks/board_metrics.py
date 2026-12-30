"""Compute "author's manual routing" baseline metrics from an `easyeda pcb dump --include-copper` snapshot.

Reports total routed track length (mm), via count, track/arc primitive counts and
per-layer / per-width breakdowns so the GPU re-route can be compared head to head.

Usage:
    python benchmarks/board_metrics.py <dump.json> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

MIL_TO_MM = 0.0254


def arc_length(entry: dict) -> float:
    """Circular-arc length from chord + sweep angle (dump has no centre/radius)."""
    dx = float(entry["endX"]) - float(entry["startX"])
    dy = float(entry["endY"]) - float(entry["startY"])
    chord = math.hypot(dx, dy)
    ang = abs(float(entry.get("arcAngle") or 0.0))
    if ang <= 1e-6 or chord <= 0.0:
        return chord
    theta = math.radians(ang)
    half = theta / 2.0
    if abs(math.sin(half)) < 1e-9:
        return chord
    radius = chord / (2.0 * math.sin(half))
    return radius * theta


def line_length(entry: dict) -> float:
    return math.hypot(
        float(entry["endX"]) - float(entry["startX"]),
        float(entry["endY"]) - float(entry["startY"]),
    )


def compute(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    copper = d.get("copper") or {}
    lines = copper.get("lines") or []
    arcs = copper.get("arcs") or []
    vias = copper.get("vias") or []

    len_lines = sum(line_length(e) for e in lines)
    len_arcs = sum(arc_length(e) for e in arcs)
    total_mil = len_lines + len_arcs

    per_layer: dict[str, float] = {}
    per_width: dict[str, float] = {}
    nets: set[str] = set()
    for e in list(lines) + list(arcs):
        layer = str(e.get("layer"))
        w = str(e.get("lineWidth"))
        length = line_length(e) if "arcAngle" not in e else arc_length(e)
        per_layer[layer] = per_layer.get(layer, 0.0) + length
        per_width[w] = per_width.get(w, 0.0) + length
        n = str(e.get("net") or "")
        if n:
            nets.add(n)

    outline = (d.get("outline") or {}).get("bbox") or {}
    bbox = {k: float(v) for k, v in outline.items() if k in ("minX", "minY", "maxX", "maxY")}

    return {
        "source": os.path.basename(path),
        "project": d.get("project", ""),
        "copper_layers": d.get("copperLayers"),
        "track_primitives": len(lines),
        "arc_primitives": len(arcs),
        "via_count": len(vias),
        "routed_nets": len(nets),
        "total_length_mil": round(total_mil, 3),
        "total_length_mm": round(total_mil * MIL_TO_MM, 3),
        "lines_length_mm": round(len_lines * MIL_TO_MM, 3),
        "arcs_length_mm": round(len_arcs * MIL_TO_MM, 3),
        "per_layer_length_mm": {k: round(v * MIL_TO_MM, 3) for k, v in sorted(per_layer.items())},
        "per_width_length_mm": {k: round(v * MIL_TO_MM, 3) for k, v in sorted(per_width.items())},
        "board_bbox_mil": bbox,
        "board_size_mm": (
            round((bbox.get("maxX", 0.0) - bbox.get("minX", 0.0)) * MIL_TO_MM, 3),
            round((bbox.get("maxY", 0.0) - bbox.get("minY", 0.0)) * MIL_TO_MM, 3),
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--json", dest="out_json", default=None)
    args = ap.parse_args()
    rep = compute(args.dump)
    txt = json.dumps(rep, ensure_ascii=False, indent=2)
    print(txt)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
