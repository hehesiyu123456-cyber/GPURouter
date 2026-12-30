# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Reference stub routing engine (~60 lines): the minimal open-source example.

Copy this file into ``%LOCALAPPDATA%\\GPURouter\\engines\\`` (or use it as the
starting point of a community PR) and restart the sidebar: the engine shows up
in the "布线引擎" dropdown and is dispatched end-to-end through the PluginBus.

Contract (see ``gpurouter/core/plugin_bus.py``): the module exports a
``PLUGIN`` object with ``engine_id / display_name / author / version /
requires_gpu / is_closed_binary`` plus ``route(board, constraints, config,
bus)`` returning a standard ``RouteResult``.  Everything stays fully offline.

This stub deliberately does almost nothing: it connects each unrouted pad pair
of every routable net with one straight track on the first layer at the
board's minimum width, demonstrating the full lifecycle (board in -> progress
events -> RouteResult out) while leaving every quality metric to *you*.
Expect it to fail the arena ExactDRC gates - that is exactly what the arena
is for.
"""
from __future__ import annotations

import time
from typing import Any

from gpurouter.core.constraints import ConstraintsSet
from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg
from gpurouter.core.plugin_bus import PluginBus

ENGINE_ID = "reference-stub"


class ReferenceStubEngine:
    engine_id = ENGINE_ID
    display_name = "参考桩引擎（最小开源示例）"
    author = "gpurouter-community"
    version = "0.1.0"
    requires_gpu = False
    is_closed_binary = False
    license = "MITNC-1.0"

    def route(
        self,
        board: BoardIR,
        constraints: ConstraintsSet,
        config: Any,
        bus: PluginBus,
    ) -> RouteResult:
        t0 = time.perf_counter()
        layer = 0                              # everything on the first copper layer
        width = board.rules.track_width_min    # thinnest legal trace
        tracks: list[TrackSeg] = []
        routed_pairs: list[tuple[str, int, int]] = []
        unrouted_pairs: list[tuple[str, int, int]] = []
        for net, pad_ids in sorted(board.routable_nets().items()):
            for a, b in zip(pad_ids, pad_ids[1:]):
                pad_a, pad_b = board.pads[a], board.pads[b]
                pair = (net, a, b)
                tracks.append(TrackSeg(net=net, layer=layer,
                                       pts=((pad_a.x, pad_a.y), (pad_b.x, pad_b.y)),
                                       width=width))
                routed_pairs.append(pair)
                # Report progress and honour the graceful-stop signal.
                if not bus.emit_iteration(len(tracks), RouteResult(board_name=board.name, tracks=list(tracks)),
                                          {"engine_id": self.engine_id, "routed_tasks": len(routed_pairs)}):
                    unrouted_pairs.extend((net, x, y)
                                          for n, x, y in board_unrouted(board)
                                          if (n, x, y) not in routed_pairs)
                    break
        result = RouteResult(board_name=board.name, tracks=tracks, unrouted_pairs=unrouted_pairs)
        result.telemetry["routing"] = {
            "engine_id": self.engine_id,
            "routed_tasks": len(routed_pairs),
            "total_tasks": len(routed_pairs) + len(unrouted_pairs),
            "completion_pct": 100.0 if not unrouted_pairs else
            round(100.0 * len(routed_pairs) / max(1, len(routed_pairs) + len(unrouted_pairs)), 2),
            "wall_sec": round(time.perf_counter() - t0, 4),
        }
        return result


def board_unrouted(board: BoardIR) -> list[tuple[str, int, int]]:
    """All (net, pad_a, pad_b) connection pairs of the board, in stable order."""
    return [(net, a, b)
            for net, pad_ids in sorted(board.routable_nets().items())
            for a, b in zip(pad_ids, pad_ids[1:])]


PLUGIN = ReferenceStubEngine()
