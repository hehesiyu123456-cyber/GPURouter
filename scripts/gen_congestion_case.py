"""Generate reproducible congestion cases (N1 solvable / N2 unsolvable).

Single-layer, no-via (``forbid_via_layer_change``) test boards where the number
of independent parallel channels is the bottleneck capacity ``C`` and the
number of required connections is ``N``.  N1 has C >= N (100% routable); N2 has
C = N - k (at least k connections must remain honestly unrouted).

Outputs a Specctra DSN plus a constraints JSON that pins every net to the
single routing layer with via changes forbidden.  Seeded RNG makes it fully
reproducible.  No private board, no network, no locked-file changes.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def build(layers: int, pitch_mil: float, capacity: int, connections: int,
          seed: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    if layers < 1:
        raise ValueError("layers must be >= 1")
    if capacity < 1 or connections < 1:
        raise ValueError("capacity and connections must be >= 1")
    solvable = capacity >= connections
    tag = "N1_solvable" if solvable else "N2_unsolvable"

    # Geometry: engineering-scale board (~50 x 35 mm at pitch 50 mil), horizontal
    # lanes separated by pitch. Each lane carries one net.  Default pitch was
    # raised to >=50 mil so the engine's grid/clearance floor is never the
    # bottleneck -- only channel capacity C is.
    margin = 300.0
    lane_span = max(capacity, connections) * pitch_mil
    height = lane_span + 2 * margin
    width = 1968.0  # ~50 mm
    used_lanes = sorted(rng.sample(range(capacity), min(connections, capacity)))

    layer_names = ["TopLayer"] + [f"Inner{i}" for i in range(1, max(layers - 1, 1))] + ["BottomLayer"]
    lines = [
        f"(pcb congestion_{tag}",
        "  (resolution mil 1000)",
        "  (structure",
    ]
    for idx, name in enumerate(layer_names):
        lines.append(f"    (layer {name} (type signal))")
    lines += [
        f"    (boundary (path 0 0 0 {height:.0f} {width:.0f} {height:.0f} {width:.0f} 0 0 0))",
        f"    (rule (clear 6.05) (width 10))",
        "    (via via0)",
        "  )",
        "  (library",
        "    (padstack pad60 (shape (circle TopLayer 24 0 0)))",
        "    (image R (pin pad60 1 0 0))",
        "    (padstack via0 (shape (circle 24 0 0)))",
        "  )",
        "  (placement",
    ]
    nets = []
    for i in range(connections):
        lane = used_lanes[i] if i < len(used_lanes) else i
        y = margin + (lane + 0.5) * pitch_mil
        lines.append(f'    (component R (place R{i + 1} 150 {y:.1f} front 0))')
        lines.append(f'    (component R (place C{i + 1} {width - 150:.0f} {y:.1f} front 0))')
        nets.append(f"N{i + 1}")
    lines.append("  )")
    lines.append("  (network")
    for i, net in enumerate(nets):
        lines.append(f"    (net {net} (pins R{i + 1}-1 C{i + 1}-1))")
    lines.append("  )")
    lines.append(")")

    out_dir.mkdir(parents=True, exist_ok=True)
    dsn = out_dir / f"congestion_{tag}.dsn"
    dsn.write_text("\n".join(lines) + "\n", encoding="utf-8")

    constraints = {
        "nets": {
            net: {"forbid_via_layer_change": True, "layer": 0}
            for net in nets
        }
    }
    cjson = out_dir / f"congestion_{tag}_constraints.json"
    cjson.write_text(json.dumps(constraints, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    meta = {
        "tag": tag, "layers": layers, "pitch_mil": pitch_mil,
        "capacity_C": capacity, "connections_N": connections,
        "shortfall_k": max(0, connections - capacity),
        "seed": seed, "dsn": str(dsn), "constraints": str(cjson),
        "lanes_used": used_lanes,
        "expected": ("100% routed; Clearance=0; Dangling=0"
                     if solvable else f">={connections - capacity} unrouted; Clearance=0; Dangling=0; non-zero CLI exit"),
    }
    (out_dir / f"congestion_{tag}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--pitch", type=float, default=50.0)
    ap.add_argument("--capacity", type=int, default=4, help="independent channels C")
    ap.add_argument("--connections", type=int, default=4, help="required connections N")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    meta = build(args.layers, args.pitch, args.capacity, args.connections,
                 args.seed, Path(args.out_dir))
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
