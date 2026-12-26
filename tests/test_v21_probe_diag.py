"""Unit tests for v2.1 P0-2 10-second fast probe & congestion bottleneck diagnostics.

CPU-only unit tests (live RTX 3070 smoke runs are executed separately).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, RouteResult, build_standard_stackup  # noqa: E402
from gpurouter.diagnostics.congestion_probe import (  # noqa: E402
    ProbeReport,
    analyze_congestion_from_result,
)


def _board_with_corridor() -> BoardIR:
    b = BoardIR(
        name="probe_test",
        outline=Polygon([(0, 0), (2000, 0), (2000, 1600), (0, 1600)]),
        layers=build_standard_stackup(4),
        rules=GlobalDesignRules(),
    )
    pid = 0
    # Dense cluster around U20 and J4
    for i in range(6):
        n = f"SIG_{i}"
        p_u = Pad(pid, f"U20.{i+1}", "U20", str(i + 1), n, 600.0 + i * 20.0, 800.0, (0,), Point(600.0 + i * 20.0, 800.0).buffer(6.0))
        b.pads.append(p_u)
        b.nets.setdefault(n, []).append(pid)
        pid += 1
        p_j = Pad(pid, f"J4.{i+1}", "J4", str(i + 1), n, 640.0 + i * 20.0, 900.0, (0,), Point(640.0 + i * 20.0, 900.0).buffer(6.0))
        b.pads.append(p_j)
        b.nets.setdefault(n, []).append(pid)
        pid += 1
    # Distant cleanly routed pad pair on U9
    for i in range(2):
        n = f"FAR_{i}"
        b.pads.append(Pad(pid, f"U9.{i}", "U9", str(i), n, 1750.0, 200.0 + i * 40.0, (0,), Point(1750.0, 200.0 + i * 40.0).buffer(8.0)))
        b.nets.setdefault(n, []).append(pid)
        pid += 1
        b.pads.append(Pad(pid, f"U9.{i+10}", "U9", str(i + 10), n, 1850.0, 200.0 + i * 40.0, (0,), Point(1850.0, 200.0 + i * 40.0).buffer(8.0)))
        b.nets.setdefault(n, []).append(pid)
        pid += 1
    return b


def test_analyze_congestion_from_unrouted_pairs_identifies_components() -> None:
    b = _board_with_corridor()
    unrouted = [(f"SIG_{i}", i * 2, i * 2 + 1) for i in range(6)]
    res = RouteResult(
        board_name=b.name,
        unrouted_pairs=unrouted,
        telemetry={"elapsed_sec": 9.4, "routing": {"total_tasks": 8, "routed_tasks": 2, "iters_run": 2}},
    )
    rep = analyze_congestion_from_result(b, res, max_bottlenecks=5)
    assert isinstance(rep, ProbeReport)
    assert abs(rep.completion_pct - 25.0) < 1e-6
    assert rep.routed_tasks == 2
    assert rep.total_tasks == 8
    assert len(rep.unrouted_nets) == 6
    assert len(rep.bottlenecks) >= 1
    top = rep.bottlenecks[0]
    assert "U20" in top["nearby_components"]
    assert "J4" in top["nearby_components"]
    assert top["overflow_count"] > 0
    assert "U20" in top["advice_zh"]
    parsed = json.loads(rep.to_json())
    assert parsed["board_name"] == "probe_test"
    assert parsed["bottlenecks"][0]["x0_mil"] < parsed["bottlenecks"][0]["x1_mil"]


def test_analyze_congestion_ingests_pathfinder_hotspots_and_overflow_map() -> None:
    b = _board_with_corridor()
    ov = np.zeros((100, 100), dtype=np.float32)
    ov[40:44, 30:34] = 5.0
    res = RouteResult(
        board_name=b.name,
        unrouted_pairs=[],
        telemetry={"elapsed_sec": 4.2, "routing": {"total_tasks": 8, "routed_tasks": 8, "iters_run": 1}},
    )
    rep = analyze_congestion_from_result(
        b,
        res,
        grid_congestion={
            "hotspots": [(0, 620.0, 820.0), (0, 630.0, 830.0), (1, 610.0, 810.0)],
            "overflow_map": ov,
            "ox": 0.0,
            "oy": 0.0,
            "pitch": 20.0,
        },
        max_bottlenecks=5,
    )
    assert rep.completion_pct == 100.0
    assert len(rep.bottlenecks) >= 1
    assert rep.bottlenecks[0]["overflow_count"] >= 5
    assert "U20" in rep.bottlenecks[0]["nearby_components"]
    assert rep.summary_zh
