"""S6-2 batch integration: the env-gated first-round path runs without CUDA.

`GPUROUTER_BATCH_ROUTE=1` groups independent tasks with `plan_batches` and
routes each group through `FusedWavefrontSolver.route_batch_resident_gpu`.
On a CPU context that kernel delegates to the serial solver, so these tests
check the wiring, the exact bookkeeping, and that the default path is intact.
"""
from __future__ import annotations

import os
import sys

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, build_standard_stackup,
)
from gpurouter.drc import check_board_drc  # noqa: E402
from gpurouter.engine import EngineConfig, RoutingEngine  # noqa: E402
from gpurouter.gpu.kernels import FusedWavefrontSolver  # noqa: E402


def _pad(pid: int, x: float, y: float, layer: int, net: str) -> Pad:
    return Pad(
        pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
        x=x, y=y, layers=(layer,),
        shape_geom=Point(x, y).buffer(16.0, quad_segs=12),
    )


def _board() -> BoardIR:
    pads = [
        _pad(0, 200, 200, 0, "N_HIGH"), _pad(1, 1100, 200, 1, "N_HIGH"),
        _pad(2, 200, 500, 0, "N_LOW_A"), _pad(3, 1100, 500, 1, "N_LOW_A"),
        _pad(4, 200, 800, 0, "N_LOW_B"), _pad(5, 1100, 800, 1, "N_LOW_B"),
    ]
    return BoardIR(
        name="s6_batch_integration",
        outline=Polygon([(0, 0), (1400, 0), (1400, 1000), (0, 1000)]),
        layers=build_standard_stackup(2), rules=GlobalDesignRules(),
        pads=pads,
        nets={net: [p.pad_id for p in pads if p.net == net]
              for net in ("N_HIGH", "N_LOW_A", "N_LOW_B")},
    )


def _route(monkeypatch, enabled: bool):
    if enabled:
        monkeypatch.setenv("GPUROUTER_BATCH_ROUTE", "1")
    else:
        monkeypatch.delenv("GPUROUTER_BATCH_ROUTE", raising=False)

    seen: list[int] = []
    original = FusedWavefrontSolver.route_batch_resident_gpu

    def spy(self, batch_specs, max_workers=None):
        seen.append(len(batch_specs))
        return original(self, batch_specs, max_workers=max_workers)

    monkeypatch.setattr(FusedWavefrontSolver, "route_batch_resident_gpu", spy)

    board = _board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.per_net["N_HIGH"].priority = 90
    cs.per_net["N_LOW_A"].priority = 10
    cs.per_net["N_LOW_B"].priority = 10
    engine = RoutingEngine(EngineConfig(
        pitch_mil=4.0, max_iters=2, prefer_gpu=False,
        run_exact_drc=False, strict_legalize=True, post_smooth=False,
    ))
    result = engine.route_board(board, cs)
    return board, result, seen


def test_batch_route_env_var_routes_independent_tasks(monkeypatch) -> None:
    board, result, seen = _route(monkeypatch, enabled=True)

    # The three nets sit at three different y bands; the planner groups them
    # into a single batch and the kernel is actually invoked.
    assert seen and sum(seen) >= 2, "batch kernel was never called"
    assert all(n >= 1 for n in seen)

    routing = result.telemetry["routing"]
    # On the CPU fallback this board stays unrouted in *both* modes; what this
    # test pins down is that the batch kernel was really used and the exact
    # routed + unrouted bookkeeping and referee checks still run unchanged.
    assert routing["routed_tasks"] + routing["unrouted_tasks"] == routing["total_tasks"]
    drc = check_board_drc(board, result)
    assert drc.counts.get("Clearance Error", 0) == 0
    assert drc.sub_counts.get("Dangling Copper", 0) == 0


def test_default_path_does_not_call_batch_kernel(monkeypatch) -> None:
    board, result, seen = _route(monkeypatch, enabled=False)

    assert seen == [], "batch kernel must stay off when the env var is absent"
    routing = result.telemetry["routing"]
    assert routing["routed_tasks"] + routing["unrouted_tasks"] == routing["total_tasks"]


def test_batch_failure_falls_back_to_serial(monkeypatch) -> None:
    monkeypatch.setenv("GPUROUTER_BATCH_ROUTE", "1")

    def boom(self, batch_specs, max_workers=None):
        raise RuntimeError("simulated batch failure")

    monkeypatch.setattr(FusedWavefrontSolver, "route_batch_resident_gpu", boom)

    board = _board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.per_net["N_HIGH"].priority = 90
    cs.per_net["N_LOW_A"].priority = 10
    cs.per_net["N_LOW_B"].priority = 10
    engine = RoutingEngine(EngineConfig(
        pitch_mil=4.0, max_iters=2, prefer_gpu=False,
        run_exact_drc=False, strict_legalize=True, post_smooth=False,
    ))
    result = engine.route_board(board, cs)

    routing = result.telemetry["routing"]
    assert routing["routed_tasks"] + routing["unrouted_tasks"] == routing["total_tasks"]
    drc = check_board_drc(board, result)
    assert drc.counts.get("Clearance Error", 0) == 0
