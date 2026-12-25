"""Multi-Layer Fine Grid & GPU 2D Euclidean Distance Field (`GridField`).

Rasterizes exact Shapely geometries (rotated pads, drills, keepouts, board outline
margin, and locked copper) onto a fine uniform lattice (default `pitch_mil=2.0`,
configurable down to `1.0 mil`) and computes per-layer 2D Euclidean Distance
Fields `edt_mil[L, Y, X]` on the GPU.

Why this solves "粗细有讲究" cleanly on the GPU:
A trace of width `W` requiring clearance `C` can legally place its centerline at
`(l, gy, gx)` iff `edt_mil[l, gy, gx] >= 0.5 * W + C` (or the cell belongs to
the net's own pad/copper mask). One distance field simultaneously serves 6 mil
signals, 20 mil digital rails, and 60 mil power amp rails!
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from shapely import contains_xy

from ..core.ir import BoardIR
from .context import ComputeContext


class GridField:
    """Device-resident multi-layer ownership + congestion + Euclidean distance field."""

    def __init__(self, board: BoardIR, ctx: ComputeContext, pitch_mil: float = 2.0) -> None:
        self.board = board
        self.ctx = ctx
        self.pitch = float(pitch_mil)

        x0, y0, x1, y1 = board.bounds
        self.origin_x = math.floor(x0)
        self.origin_y = math.floor(y0)
        self.nx = int(math.ceil((x1 - self.origin_x) / self.pitch)) + 1
        self.ny = int(math.ceil((y1 - self.origin_y) / self.pitch)) + 1
        self.nl = board.num_layers

        self.net_to_id: Dict[str, int] = {}
        self.id_to_net: Dict[int, str] = {0: ""}
        for idx, nname in enumerate(sorted(n for n in board.nets if n), start=1):
            self.net_to_id[nname] = idx
            self.id_to_net[idx] = nname

        # Host ownership map: 0 = free, -1 = permanent keepout/edge/unconn, >0 = net_id
        self.owner_cpu = np.zeros((self.nl, self.ny, self.nx), dtype=np.int32)
        self.owner_dev = None
        self.static_edt_dev = None               # (L, ny, nx) float32 in mil
        self.history_cost_dev = None             # (L, ny, nx) float32 PathFinder history

    def xy_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(round((x - self.origin_x) / self.pitch))
        gy = int(round((y - self.origin_y) / self.pitch))
        return max(0, min(self.nx - 1, gx)), max(0, min(self.ny - 1, gy))

    def grid_to_xy(self, gx: int, gy: int) -> Tuple[float, float]:
        return self.origin_x + gx * self.pitch, self.origin_y + gy * self.pitch

    def _rasterize_geom_on_layers(self, geom, layers: Tuple[int, ...], code: int, overwrite_free_only: bool = True) -> None:
        minx, miny, maxx, maxy = geom.bounds
        gx0 = max(0, int(math.floor((minx - self.origin_x) / self.pitch)))
        gy0 = max(0, int(math.floor((miny - self.origin_y) / self.pitch)))
        gx1 = min(self.nx - 1, int(math.ceil((maxx - self.origin_x) / self.pitch)))
        gy1 = min(self.ny - 1, int(math.ceil((maxy - self.origin_y) / self.pitch)))
        if gx1 < gx0 or gy1 < gy0:
            return
        xs = self.origin_x + np.arange(gx0, gx1 + 1, dtype=np.float64) * self.pitch
        ys = self.origin_y + np.arange(gy0, gy1 + 1, dtype=np.float64) * self.pitch
        xx, yy = np.meshgrid(xs, ys)
        # Buffer by half pitch so grid cells grazed by polygon edges are conservatively captured
        mask = contains_xy(geom.buffer(self.pitch * 0.5, quad_segs=6), xx, yy)
        if not np.any(mask):
            return
        for li in layers:
            sub = self.owner_cpu[li, gy0 : gy1 + 1, gx0 : gx1 + 1]
            if overwrite_free_only:
                sub[mask & (sub == 0)] = code
            else:
                sub[mask] = code

    def build_static_obstacles(self) -> "GridField":
        """Rasterize board outline margin, keepouts, pads, drills, and fixed copper, then compute GPU EDT."""
        b = self.board
        all_layers = tuple(range(self.nl))

        # 1. Board outline edge margin -> -1 outside safe interior
        safe_poly = b.outline.buffer(-b.rules.clearance_copper_edge)
        xs = self.origin_x + np.arange(self.nx, dtype=np.float64) * self.pitch
        ys = self.origin_y + np.arange(self.ny, dtype=np.float64) * self.pitch
        xx, yy = np.meshgrid(xs, yy := ys)
        inside_safe = contains_xy(safe_poly, xx, yy)
        outside = ~inside_safe
        for li in all_layers:
            self.owner_cpu[li][outside] = -1

        # 2. Keepouts / mounting holes
        for ko in b.keepouts:
            code = self.net_to_id.get(ko.net, -1) if ko.net else -1
            self._rasterize_geom_on_layers(ko.geom, ko.layers, code, overwrite_free_only=False)

        # 3. Pads & plated/unplated through-hole drills
        for p in b.pads:
            code = self.net_to_id.get(p.net, -1) if p.net else -1
            self._rasterize_geom_on_layers(p.shape_geom, p.layers, code, overwrite_free_only=False)
            if p.drill_diameter > 0.0:
                d_geom = p.shape_geom.centroid.buffer(p.drill_diameter * 0.5, quad_segs=8)
                self._rasterize_geom_on_layers(d_geom, all_layers, code, overwrite_free_only=True)

        # 4. Fixed / locked copper tracks & vias
        for seg in b.fixed_tracks:
            code = self.net_to_id.get(seg.net, -1) if seg.net else -1
            self._rasterize_geom_on_layers(seg.to_geom(), (seg.layer,), code, overwrite_free_only=False)
        for v in b.fixed_vias:
            code = self.net_to_id.get(v.net, -1) if v.net else -1
            end_l = self.nl - 1 if v.end_layer < 0 else v.end_layer
            v_layers = tuple(range(min(v.start_layer, end_l), max(v.start_layer, end_l) + 1))
            self._rasterize_geom_on_layers(v.copper_geom(), v_layers, code, overwrite_free_only=False)

        # Upload to GPU & compute exact per-layer 2D Euclidean Distance Field (mils)
        xp = self.ctx.xp
        self.owner_dev = xp.asarray(self.owner_cpu)
        self.history_cost_dev = xp.ones((self.nl, self.ny, self.nx), dtype=xp.float32)
        self.recompute_edt()
        return self

    def recompute_edt(self) -> None:
        """Compute exact per-layer 2D Euclidean Distance Transform (in mils) to any non-zero cell."""
        xp = self.ctx.xp
        edts = []
        for li in range(self.nl):
            free_2d = (self.owner_dev[li] == 0)
            edts.append(self.ctx.edt_2d_mil(free_2d, self.pitch))
        self.static_edt_dev = xp.stack(edts, axis=0)
        self.ctx.synchronize()

    def build_passable_mask_for_net(self, net_name: str, width_mil: float, clearance_mil: float):
        """Return device bool tensor `(L, ny, nx)` of legal centerline positions for `(net, width, clearance)`.

        Adds `0.75 * pitch` diagonal chord / rasterization safety margin so continuous 45-degree
        segments and round caps strictly satisfy continuous `Shapely` clearance checks.
        """
        nid = self.net_to_id.get(net_name, -999)
        chord_margin = 0.75 * self.pitch
        req_radius = float(0.5 * width_mil + clearance_mil + chord_margin)
        xp = self.ctx.xp
        passable_layers = []
        for li in range(self.nl):
            foreign = (self.owner_dev[li] != 0) & (self.owner_dev[li] != nid)
            d_mil = self.ctx.edt_2d_mil(~foreign, self.pitch)
            passable_layers.append(d_mil >= req_radius)
        return xp.stack(passable_layers, axis=0)

    def stats_dict(self) -> dict:
        tot = self.nl * self.ny * self.nx
        occ = int(np.count_nonzero(self.owner_cpu != 0))
        vram_bytes = tot * (4 + 4 + 4)  # owner int32 + edt float32 + history float32
        return {
            "pitch_mil": self.pitch,
            "shape": (self.nl, self.ny, self.nx),
            "total_cells": tot,
            "occupied_cells": occ,
            "occupied_pct": round(100.0 * occ / max(1, tot), 2),
            "field_tensor_mb": round(vram_bytes / (1024.0 * 1024.0), 2),
        }
