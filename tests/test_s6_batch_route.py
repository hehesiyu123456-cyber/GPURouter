"""S6-2 batch routing: CPU fallback, single-task path, and clone cleanup without CUDA."""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.gpu.context import ComputeContext  # noqa: E402
from gpurouter.gpu.kernels import (  # noqa: E402
    _CUDA_SRC,
    FusedWavefrontSolver,
    scatter_add_i16_roi,
)


def _make_spec(
    nl: int,
    ny: int,
    nx: int,
    source: tuple[int, int, int],
    target: tuple[int, int, int],
    roi: tuple[int, int, int, int],
) -> Dict[str, Any]:
    return {
        "sources_arr_dev": np.array([source], dtype=np.int32),
        "targets_arr_dev": np.array([target], dtype=np.int32),
        "hard_perm_dev": np.zeros((nl, ny, nx), dtype=np.uint8),
        "hard_hole_dev": np.zeros((ny, nx), dtype=np.uint8),
        "static_neck_dev": np.zeros((nl, ny, nx), dtype=np.int16),
        "static_wide_dev": np.zeros((nl, ny, nx), dtype=np.int16),
        "static_via_dev": np.zeros((ny, nx), dtype=np.int16),
        "demand_trk_dev": np.zeros((nl, ny, nx), dtype=np.int16),
        "demand_via_dev": np.zeros((ny, nx), dtype=np.int16),
        "demand_drl_dev": np.zeros((ny, nx), dtype=np.int16),
        "term_open_dev": np.zeros((nl, ny, nx), dtype=np.uint8),
        "own_via_open_dev": np.zeros((ny, nx), dtype=np.uint8),
        "history_dev": np.ones((nl, ny, nx), dtype=np.float32),
        "via_cost": 45.0,
        "p_fac": 1.0,
        "wide_pen": 1.0,
        "strict_hard": False,
        "roi": roi,
    }


def test_batch_route_empty_and_single_task_cpu_fallback() -> None:
    ctx = ComputeContext(prefer_gpu=False)
    assert ctx.use_gpu is False
    solver = FusedWavefrontSolver(ctx, nl=2, ny=12, nx=12, pitch_mil=5.0)

    assert solver.route_batch_resident_gpu([]) == []

    spec = _make_spec(2, 12, 12, source=(0, 1, 1), target=(0, 5, 1), roi=(0, 0, 11, 11))
    serial = solver.route_resident_gpu(**spec)
    batched = solver.route_batch_resident_gpu([spec])

    assert len(batched) == 1
    assert batched[0] is not None
    assert batched[0] == serial
    assert batched[0][0] == (0, 1, 1)
    assert batched[0][-1] == (0, 5, 1)


def test_batch_route_multi_task_cpu_fallback() -> None:
    ctx = ComputeContext(prefer_gpu=False)
    solver = FusedWavefrontSolver(ctx, nl=2, ny=20, nx=20, pitch_mil=5.0)

    spec_a = _make_spec(2, 20, 20, source=(0, 1, 1), target=(0, 5, 3), roi=(0, 0, 8, 8))
    spec_b = _make_spec(2, 20, 20, source=(1, 12, 12), target=(1, 17, 15), roi=(10, 10, 19, 19))

    results = solver.route_batch_resident_gpu([spec_a, spec_b])
    assert len(results) == 2
    assert results[0] is not None and results[0][0] == (0, 1, 1) and results[0][-1] == (0, 5, 3)
    assert results[1] is not None and results[1][0] == (1, 12, 12) and results[1][-1] == (1, 17, 15)


def test_batch_route_partial_alloc_failure_cleans_up_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = ComputeContext(prefer_gpu=False)
    solver = FusedWavefrontSolver(ctx, nl=2, ny=10, nx=10, pitch_mil=5.0)
    solver.set_layer_penalties([1.0, 2.0], [2.0, 1.0])

    created: List[Any] = []

    class FakeClone:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if len(created) == 1:
                raise MemoryError("simulated VRAM OOM")
            self.dist_a = np.zeros((2, 10, 10), dtype=np.float32)
            self.dist_b = np.zeros((2, 10, 10), dtype=np.float32)
            created.append(self)

    monkeypatch.setattr(ctx, "use_gpu", True)
    monkeypatch.setattr("gpurouter.gpu.kernels.FusedWavefrontSolver", FakeClone)

    calls: List[int] = []

    def _fake_route(**spec: Any) -> List[tuple[int, int, int]]:
        calls.append(1)
        src = tuple(int(v) for v in spec["sources_arr_dev"][0])
        tgt = tuple(int(v) for v in spec["targets_arr_dev"][0])
        return [src, tgt]

    monkeypatch.setattr(solver, "route_resident_gpu", _fake_route)

    spec_a = _make_spec(2, 10, 10, source=(0, 1, 1), target=(0, 3, 1), roi=(0, 0, 4, 4))
    spec_b = _make_spec(2, 10, 10, source=(0, 6, 6), target=(0, 8, 6), roi=(5, 5, 9, 9))
    results = solver.route_batch_resident_gpu([spec_a, spec_b])

    assert len(calls) == 2
    assert results == [[(0, 1, 1), (0, 3, 1)], [(0, 6, 6), (0, 8, 6)]]
    assert len(created) == 1
    assert not hasattr(created[0], "dist_a")
    assert not hasattr(created[0], "dist_b")


def test_batch_route_clone_penalties_and_exception_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = ComputeContext(prefer_gpu=False)
    solver = FusedWavefrontSolver(ctx, nl=2, ny=10, nx=10, pitch_mil=5.0)
    solver.set_layer_penalties([1.0, 2.5], [2.5, 1.0])

    created: List[Any] = []
    seen_h_pen: List[np.ndarray] = []

    class FakeClone:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.dist_a = np.zeros((2, 10, 10), dtype=np.float32)
            self.dist_b = np.zeros((2, 10, 10), dtype=np.float32)
            self.h_pen = np.ones((2,), dtype=np.float32)
            self.v_pen = np.ones((2,), dtype=np.float32)
            created.append(self)

        def route_resident_gpu(self, **spec: Any) -> None:
            seen_h_pen.append(self.h_pen.copy())
            raise RuntimeError("boom")

    monkeypatch.setattr(ctx, "use_gpu", True)
    monkeypatch.setattr("gpurouter.gpu.kernels.FusedWavefrontSolver", FakeClone)

    spec_a = _make_spec(2, 10, 10, source=(0, 1, 1), target=(0, 3, 1), roi=(0, 0, 4, 4))
    spec_b = _make_spec(2, 10, 10, source=(0, 6, 6), target=(0, 8, 6), roi=(5, 5, 9, 9))

    with pytest.raises(RuntimeError, match="boom"):
        solver.route_batch_resident_gpu([spec_a, spec_b])

    assert len(created) == 2
    assert len(seen_h_pen) >= 1
    for arr in seen_h_pen:
        assert np.allclose(arr, np.array([1.0, 2.5], dtype=np.float32))
    for clone in created:
        assert not hasattr(clone, "dist_a")
        assert not hasattr(clone, "dist_b")
        assert not hasattr(clone, "h_pen")
        assert not hasattr(clone, "v_pen")


def _make_shared_grids(nl: int, ny: int, nx: int) -> Dict[str, Any]:
    return {
        "hard_perm_dev": np.zeros((nl, ny, nx), dtype=np.uint8),
        "hard_hole_dev": np.zeros((ny, nx), dtype=np.uint8),
        "static_neck_dev": np.zeros((nl, ny, nx), dtype=np.int16),
        "static_wide_dev": np.zeros((nl, ny, nx), dtype=np.int16),
        "static_via_dev": np.zeros((ny, nx), dtype=np.int16),
        "demand_trk_dev": np.zeros((nl, ny, nx), dtype=np.int16),
        "demand_via_dev": np.zeros((ny, nx), dtype=np.int16),
        "demand_drl_dev": np.zeros((ny, nx), dtype=np.int16),
        "term_open_dev": np.zeros((nl, ny, nx), dtype=np.uint8),
        "own_via_open_dev": np.zeros((ny, nx), dtype=np.uint8),
        "history_dev": np.ones((nl, ny, nx), dtype=np.float32),
    }


def test_disjoint_batch_matches_serial_and_delegates_zero_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = ComputeContext(prefer_gpu=False)
    solver = FusedWavefrontSolver(ctx, nl=2, ny=20, nx=20, pitch_mil=5.0)
    shared = _make_shared_grids(2, 20, 20)

    spec_a = {
        **shared,
        "sources_arr_dev": np.array([(0, 1, 1)], dtype=np.int32),
        "targets_arr_dev": np.array([(0, 6, 4)], dtype=np.int32),
        "via_cost": 45.0,
        "p_fac": 1.0,
        "wide_pen": 1.0,
        "strict_hard": False,
        "roi": (0, 0, 8, 8),
    }
    spec_b = {
        **shared,
        "sources_arr_dev": np.array([(1, 12, 12)], dtype=np.int32),
        "targets_arr_dev": np.array([(1, 17, 16)], dtype=np.int32),
        "via_cost": 45.0,
        "p_fac": 1.0,
        "wide_pen": 1.8,
        "strict_hard": False,
        "roi": (10, 10, 19, 19),
    }

    serial_a = solver.route_resident_gpu(**spec_a)
    serial_b = solver.route_resident_gpu(**spec_b)

    delegated: List[int] = []
    orig_disjoint = FusedWavefrontSolver.route_disjoint_batch_gpu

    def spy_disjoint(self, tasks_specs, *args, **kwargs):
        delegated.append(len(tasks_specs))
        return orig_disjoint(self, tasks_specs, *args, **kwargs)

    def forbid_clone(*args, **kwargs):
        raise AssertionError("zero-copy shared-grid batch must never clone solver")

    monkeypatch.setattr(FusedWavefrontSolver, "route_disjoint_batch_gpu", spy_disjoint)
    monkeypatch.setattr("gpurouter.gpu.kernels.FusedWavefrontSolver", forbid_clone)

    batched = solver.route_batch_resident_gpu([spec_a, spec_b])
    assert delegated == [2]
    assert batched == [serial_a, serial_b]
    assert batched[0] is not None and all(0 <= gx <= 8 and 0 <= gy <= 8 for _, gx, gy in batched[0])
    assert batched[1] is not None and all(10 <= gx <= 19 and 10 <= gy <= 19 for _, gx, gy in batched[1])


def test_disjoint_batch_rejects_overlapping_rois() -> None:
    ctx = ComputeContext(prefer_gpu=False)
    solver = FusedWavefrontSolver(ctx, nl=2, ny=16, nx=16, pitch_mil=5.0)
    shared = _make_shared_grids(2, 16, 16)
    tasks = [
        {
            "sources_arr_dev": np.array([(0, 1, 1)], dtype=np.int32),
            "targets_arr_dev": np.array([(0, 4, 4)], dtype=np.int32),
            "via_cost": 45.0, "p_fac": 1.0, "wide_pen": 1.0, "strict_hard": False,
            "roi": (0, 0, 8, 8),
        },
        {
            "sources_arr_dev": np.array([(0, 10, 10)], dtype=np.int32),
            "targets_arr_dev": np.array([(0, 12, 12)], dtype=np.int32),
            "via_cost": 45.0, "p_fac": 1.0, "wide_pen": 1.0, "strict_hard": False,
            "roi": (8, 8, 15, 15),
        },
    ]
    with pytest.raises(ValueError, match="cell-disjoint"):
        solver.route_disjoint_batch_gpu(tasks, **shared)


def test_scatter_add_i16_roi_apply_and_undo_is_exact() -> None:
    ctx = ComputeContext(prefer_gpu=False)
    grid3 = np.full((2, 10, 10), 5, dtype=np.int16)
    grid2 = np.full((10, 10), 3, dtype=np.int16)
    orig3 = grid3.copy()
    orig2 = grid2.copy()

    ys = np.array([1, 2, 7, 8], dtype=np.int32)
    xs = np.array([1, 3, 2, 8], dtype=np.int32)
    cnts = np.array([2, 4, 1, 3], dtype=np.int16)
    roi = (0, 0, 4, 4)

    scatter_add_i16_roi(ctx, grid3, 1, ys, xs, roi, -1, cnts)
    assert int(grid3[1, 1, 1]) == 3
    assert int(grid3[1, 2, 3]) == 1
    assert int(grid3[1, 7, 2]) == 5
    assert int(grid3[1, 8, 8]) == 5
    assert np.array_equal(grid3[0], orig3[0])

    scatter_add_i16_roi(ctx, grid3, 1, ys, xs, roi, +1, cnts)
    assert np.array_equal(grid3, orig3)

    scatter_add_i16_roi(ctx, grid2, 0, ys, xs, roi, -1)
    assert int(grid2[1, 1]) == 2
    assert int(grid2[2, 3]) == 2
    assert int(grid2[7, 2]) == 3
    assert int(grid2[8, 8]) == 3

    scatter_add_i16_roi(ctx, grid2, 0, ys, xs, roi, +1)
    assert np.array_equal(grid2, orig2)


def test_cuda_src_defines_zero_copy_batch_kernels() -> None:
    assert "void wavefront_relax_batch_resident(" in _CUDA_SRC
    assert "void backtrack_batch_resident_kernel(" in _CUDA_SRC
    assert "const int task_id = (int)blockIdx.z / nl;" in _CUDA_SRC
    assert "const int l       = (int)blockIdx.z % nl;" in _CUDA_SRC
    assert "nx_c >= rx0 && nx_c <= rx1 && ny_c >= ry0 && ny_c <= ry1" in _CUDA_SRC


def test_batch_routing_zero_copy_stats_and_stderr_only(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from shapely.geometry import Point, Polygon
    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, build_standard_stackup
    from gpurouter.engine import EngineConfig, RoutingEngine

    monkeypatch.setenv("GPUROUTER_BATCH_ROUTE", "1")
    shared_checks: List[bool] = []
    orig_batch = FusedWavefrontSolver.route_batch_resident_gpu

    def spy_batch(self, batch_specs, max_workers=None):
        if len(batch_specs) >= 2:
            keys = (
                "static_neck_dev", "static_via_dev", "demand_trk_dev",
                "demand_via_dev", "demand_drl_dev", "term_open_dev", "own_via_open_dev",
            )
            first = batch_specs[0]
            shared_checks.append(
                all(spec[k] is first[k] for spec in batch_specs[1:] for k in keys)
            )
        return orig_batch(self, batch_specs, max_workers=max_workers)

    monkeypatch.setattr(FusedWavefrontSolver, "route_batch_resident_gpu", spy_batch)

    def _p(pid: int, x: float, y: float, layer: int, net: str) -> Pad:
        return Pad(
            pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
            x=x, y=y, layers=(layer,),
            shape_geom=Point(x, y).buffer(16.0, quad_segs=12),
        )

    pads = [
        _p(0, 200, 200, 0, "N_A"), _p(1, 500, 200, 0, "N_A"),
        _p(2, 200, 500, 0, "N_B"), _p(3, 500, 500, 0, "N_B"),
    ]
    board = BoardIR(
        name="s6_zero_copy_stats",
        outline=Polygon([(0, 0), (800, 0), (800, 700), (0, 700)]),
        layers=build_standard_stackup(2), rules=GlobalDesignRules(),
        pads=pads,
        nets={"N_A": [0, 1], "N_B": [2, 3]},
    )
    cs = ConstraintsSet.from_board_defaults(board)
    engine = RoutingEngine(EngineConfig(
        pitch_mil=4.0, max_iters=1, prefer_gpu=False,
        run_exact_drc=False, strict_legalize=False, post_smooth=False,
    ))
    result = engine.route_board(board, cs)

    captured = capsys.readouterr()
    assert captured.out == "", f"unexpected stdout output: {captured.out!r}"
    assert "batch_routing" in captured.err
    assert shared_checks == [True], "batch specs must share resident grids without full-board copies"

    bstats = result.telemetry["routing"]["batch_routing"]
    assert bstats["enabled"] is True
    assert bstats["batch_margin_mil"] == 100.0
    assert bstats["max_batch"] == 16
    assert bstats["eligible"] == 2
    assert bstats["ineligible"] == 0
    assert bstats["batches"] == 1
    for key in (
        "hits", "roi_fallbacks", "exception_fallbacks",
        "prep_sec", "gpu_sec", "serial_sec", "conflict_sec",
        "cupy_used_mb", "cupy_total_mb",
    ):
        assert key in bstats
