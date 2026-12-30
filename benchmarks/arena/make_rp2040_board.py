# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Generate the deterministic public arena board ``RP2040_4L_MIT``.

Output: ``benchmarks/arena/boards/RP2040_4L_MIT.board.json`` in the EasyEDA
``board.json`` dump dialect consumed by ``gpurouter.io.easyeda_io``.  The
board is a small synthetic 4-layer RP2040-style dual-chip layout (two 20-pad
QFN-flavoured chips plus two decoupling caps).  It is 100% machine generated,
MITNC-1.0 licensed and carries zero proprietary data - it exists so the
arena has a stable, fast, redistributable public board; swap in the full
public RP2040 reference board here when it lands.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "boards" / "RP2040_4L_MIT.board.json"

W, H = 1800.0, 1400.0
SIDE = 10                    # pads per chip side column
PITCH = 90.0
Y0 = 420.0
PAD_W, PAD_H = 24.0, 24.0


def chip(des: str, x_left: float, x_right: float) -> dict:
    pads = []
    for k in range(SIDE):
        y = Y0 + k * PITCH
        pads.append({"padNumber": f"L{k}", "net": "", "x": x_left, "y": y,
                     "layer": 1, "shape": ["RECT", PAD_W, PAD_H]})
        pads.append({"padNumber": f"R{k}", "net": "", "x": x_right, "y": y,
                     "layer": 1, "shape": ["RECT", PAD_W, PAD_H]})
    return {"designator": des, "pads": pads}


def cap(des: str, x: float, y: float) -> dict:
    return {"designator": des, "pads": [
        {"padNumber": "1", "net": "PWR", "x": x - 30.0, "y": y, "layer": 1, "shape": ["RECT", PAD_W, PAD_W]},
        {"padNumber": "2", "net": "GND", "x": x + 30.0, "y": y, "layer": 1, "shape": ["RECT", PAD_W, PAD_W]},
    ]}


def main() -> None:
    u1, u2 = chip("U1", 360.0, 520.0), chip("U2", 1280.0, 1440.0)
    p1 = {p["padNumber"]: p for p in u1["pads"]}
    p2 = {p["padNumber"]: p for p in u2["pads"]}
    # 10 signal nets, 3 pads each (one cross-coupled pin per net on U2's far
    # column), plus PWR/GND buses on the remaining U1/U2 left columns
    # (contiguous halves - no interleaving, so the buses stay routable).
    for k in range(SIDE):
        net = f"N{k:02d}"
        p1[f"R{k}"]["net"] = net
        p2[f"L{k}"]["net"] = net
        p2[f"R{(k + 3) % SIDE}"]["net"] = net
        bus_net = "PWR" if k < SIDE // 2 else "GND"
        p1[f"L{k}"]["net"] = bus_net
        p2[f"L{k}"]["net"] = bus_net
    board = {
        "project": {"docName": "RP2040_4L_MIT"},
        "copperLayers": 4,
        "rules": {
            "clearanceMil": 6.0, "clearanceTrackTrackMil": 6.0,
            "trackWidthMil": 10.0, "trackWidthMinMil": 5.0,
            "powerWidthMil": 20.0, "viaDiameterMil": 24.0, "viaDrillMil": 12.0,
            "copperToEdgeMil": 10.0,
        },
        "outline": {"bbox": {"minX": 0.0, "minY": 0.0, "maxX": W, "maxY": H}},
        "components": [u1, u2, cap("C1", 900.0, 500.0), cap("C2", 900.0, 900.0)],
        "copper": {},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(board, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
