"""v2.2 fix (20261226 combo crash): DIR_WAVEFRONT dispatch + CPU-twin boundary.

Pure CPU, no GPU required:
* ``route_resident_gpu`` must only delegate to the DIR CPU twin on the CPU
  engine (``ctx.use_gpu is False``); on GPU runs it must fall through to the
  resident CUDA path (previously the twin ran unconditionally and
  ``np.asarray(cupy_array)`` raised TypeError).
* ``_route_resident_cpu_dir`` / ``_to_host`` must turn device-like arrays
  (anything exposing ``.get()``) into host NumPy arrays, and leave host input
  untouched.
* DIR off (default): dispatch unchanged (isotropic CPU twin / isotropic CUDA).
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.gpu import kernels  # noqa: E402
from gpurouter.engine import v22_dir_wavefront as dw  # noqa: E402

ENV = kernels.ENV_FLAG_V22_DIR_WAVEFRONT


class _FakeDev:
    """Stand-in for a CuPy device array: host payload behind ``.get()``."""

    def __init__(self, host: np.ndarray):
        self._host = host

    def get(self) -> np.ndarray:
        return self._host


class _FakeBuf:
    """Stand-in for a CuPy resident buffer (only ``__setitem__``/``fill`` used)."""

    def fill(self, value):
        return None

    def __setitem__(self, key, value):
        return None


class _FakeCp:
    """Minimal ``cp`` namespace so the DIR GPU path can be reached without a GPU."""

    int32 = np.int32
    int64 = np.int64
    uint8 = np.uint8
    float32 = np.float32

    @staticmethod
    def full(*_a, **_k):
        return _FakeBuf()

    @staticmethod
    def zeros(*_a, **_k):
        return _FakeBuf()


class _Rec:
    def __init__(self, tag: str):
        self.tag = tag
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append(kwargs if kwargs else {"args": args})
        return [self.tag]


def _fake_solver(nx: int = 64, ny: int = 64, nl: int = 1, use_gpu: bool = False):
    solver = object.__new__(kernels.FusedWavefrontSolver)
    solver.nx = nx
    solver.ny = ny
    solver.nl = nl
    solver.pitch = 2.0
    solver.ctx = type("C", (), {"use_gpu": use_gpu})()
    solver._blk_total_max = 16
    solver.dist_a = np.zeros((nl, ny, nx), dtype=np.float32)
    solver.dist_b = np.zeros((nl, ny, nx), dtype=np.float32)
    solver._fill_dist = lambda *a, **k: None
    return solver


def _grid_arrays(nx: int = 8, ny: int = 8, nl: int = 1):
    return dict(
        hard_perm_dev=np.zeros((nl, ny, nx), dtype=np.int16),
        hard_hole_dev=np.zeros((ny, nx), dtype=np.uint8),
        static_neck_dev=np.zeros((nl, ny, nx), dtype=np.int16),
        static_wide_dev=np.zeros((nl, ny, nx), dtype=np.int16),
        static_via_dev=np.zeros((ny, nx), dtype=np.int16),
        demand_trk_dev=np.zeros((nl, ny, nx), dtype=np.int16),
        demand_via_dev=np.zeros((ny, nx), dtype=np.int16),
        demand_drl_dev=np.zeros((ny, nx), dtype=np.int16),
        term_open_dev=np.zeros((nl, ny, nx), dtype=np.uint8),
        own_via_open_dev=np.ones((ny, nx), dtype=np.uint8),
        history_dev=np.ones((nl, ny, nx), dtype=np.float32),
    )


def _twin_kwargs(grids, sources, targets):
    kw = dict(grids)
    kw.update(
        sources_arr_dev=sources,
        targets_arr_dev=targets,
        via_cost=38.0,
        p_fac=1.0,
        wide_pen=1.0,
        strict_hard=False,
        roi=(0, 0, 7, 7),
        max_iters=200,
        check_every=4,
    )
    return kw


# ---------------------------------------------------------------- _to_host


def test_to_host_passes_host_arrays_through():
    arr = np.array([[1, 2], [3, 4]], dtype=np.int32)
    out = dw._to_host(arr)
    assert isinstance(out, np.ndarray)
    assert out is arr or np.array_equal(out, arr)
    assert dw._to_host([1, 2, 3], dtype=np.int32).dtype == np.int32


def test_to_host_converts_device_arrays():
    host = np.array([[5, 6], [7, 8]], dtype=np.int32)
    out = dw._to_host(_FakeDev(host))
    assert isinstance(out, np.ndarray)
    assert np.array_equal(out, host)
    out32 = dw._to_host(_FakeDev(host.astype(np.int64)), dtype=np.int32)
    assert out32.dtype == np.int32 and np.array_equal(out32, host)


# ------------------------------------------------- CPU twin accepts devices


def test_cpu_twin_device_arrays_match_numpy_and_return_host_path():
    # nl=2: the DIR wavefront enters a route through a cross-layer via (kernel
    # design), so a single layer cannot route at all; 2 layers must.
    nl, ny, nx = 2, 8, 8
    solver = _fake_solver(nx=nx, ny=ny, nl=nl)
    solver.h_pen = np.ones(nl, dtype=np.float32)
    solver.v_pen = np.ones(nl, dtype=np.float32)
    sources = np.array([[0, 0, 0]], dtype=np.int32)
    targets = np.array([[0, 7, 7]], dtype=np.int32)
    grids = _grid_arrays(nx, ny, nl)

    kw = _twin_kwargs(grids, sources, targets)
    path_host = dw._route_resident_cpu_dir(solver, **kw)
    assert path_host is not None
    assert path_host[0] == (0, 0, 0)
    assert path_host[-1] == (0, 7, 7)
    for step in path_host:
        assert all(isinstance(v, int) for v in step)

    dev_kw = _twin_kwargs(
        {k: _FakeDev(v) for k, v in grids.items()},
        _FakeDev(sources),
        _FakeDev(targets),
    )
    path_dev = dw._route_resident_cpu_dir(solver, **dev_kw)
    assert path_dev == path_host


def test_cpu_twin_single_layer_returns_none_like_kernel_design():
    # The DIR kernel enters a route only via a cross-layer via transition, so
    # a one-layer board has no feasible path; the twin must agree (None), not
    # raise.
    solver = _fake_solver(nx=8, ny=8, nl=1)
    solver.h_pen = np.ones(1, dtype=np.float32)
    solver.v_pen = np.ones(1, dtype=np.float32)
    out = dw._route_resident_cpu_dir(solver, **_twin_kwargs(
        _grid_arrays(8, 8, 1),
        np.array([[0, 0, 0]], dtype=np.int32),
        np.array([[0, 7, 7]], dtype=np.int32),
    ))
    assert out is None


# ------------------------------------------------------- dispatch: DIR on


def test_dir_on_cpu_engine_uses_dir_twin(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    twin = _Rec("twin")
    monkeypatch.setattr(dw, "_route_resident_cpu_dir", twin)
    solver = _fake_solver(use_gpu=False)
    out = kernels.FusedWavefrontSolver.route_resident_gpu(
        solver,
        sources_arr_dev=np.array([[0, 0, 0]], dtype=np.int32),
        targets_arr_dev=np.array([[0, 63, 63]], dtype=np.int32),
        **_grid_arrays(64, 64, 1),
        via_cost=38.0, p_fac=1.0, wide_pen=1.0, strict_hard=False,
        roi=(-1, -1, 999, 999), max_iters=100, check_every=16,
    )
    assert out == ["twin"]
    assert len(twin.calls) == 1
    call = twin.calls[0]
    roi_arg = call["roi"] if "roi" in call else call["args"][18]
    # roi must arrive clamped to the solver grid, as before the fix
    assert tuple(roi_arg) == (0, 0, 63, 63)


def test_dir_on_gpu_engine_skips_cpu_twin_and_goes_to_cuda(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    twin = _Rec("twin")
    monkeypatch.setattr(dw, "_route_resident_cpu_dir", twin)
    monkeypatch.setattr(kernels, "cp", _FakeCp)

    def _boom():
        raise RuntimeError("GPU_DIR_PATH_REACHED")

    monkeypatch.setattr(kernels, "_get_cuda_mod", _boom)
    solver = _fake_solver(use_gpu=True)
    with pytest.raises(RuntimeError, match="GPU_DIR_PATH_REACHED"):
        kernels.FusedWavefrontSolver.route_resident_gpu(
            solver,
            sources_arr_dev=np.array([[0, 0, 0]], dtype=np.int32),
            targets_arr_dev=np.array([[0, 63, 63]], dtype=np.int32),
            **_grid_arrays(64, 64, 1),
            via_cost=38.0, p_fac=1.0, wide_pen=1.0, strict_hard=False,
            roi=(0, 0, 63, 63), max_iters=100, check_every=16,
        )
    assert twin.calls == []  # the 20261226 combo crash: twin must NOT run here


# ------------------------------------------------------- dispatch: DIR off


def test_dir_off_cpu_engine_keeps_isotropic_twin(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert dw._v22_dir_wavefront_enabled() is False
    twin = _Rec("twin")
    iso = _Rec("iso")
    monkeypatch.setattr(dw, "_route_resident_cpu_dir", twin)
    monkeypatch.setattr(kernels.FusedWavefrontSolver, "_route_resident_cpu", iso)
    solver = _fake_solver(use_gpu=False)
    out = kernels.FusedWavefrontSolver.route_resident_gpu(
        solver,
        sources_arr_dev=np.array([[0, 0, 0]], dtype=np.int32),
        targets_arr_dev=np.array([[0, 63, 63]], dtype=np.int32),
        **_grid_arrays(64, 64, 1),
        via_cost=38.0, p_fac=1.0, wide_pen=1.0, strict_hard=False,
        roi=(0, 0, 63, 63), max_iters=100, check_every=16,
    )
    assert out == ["iso"]
    assert twin.calls == []


def test_dir_off_gpu_engine_keeps_isotropic_cuda(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    twin = _Rec("twin")
    monkeypatch.setattr(dw, "_route_resident_cpu_dir", twin)
    monkeypatch.setattr(kernels, "cp", _FakeCp)

    def _boom():
        raise RuntimeError("GPU_ISO_PATH_REACHED")

    monkeypatch.setattr(kernels, "_get_cuda_mod", _boom)
    solver = _fake_solver(use_gpu=True)
    with pytest.raises(RuntimeError, match="GPU_ISO_PATH_REACHED"):
        kernels.FusedWavefrontSolver.route_resident_gpu(
            solver,
            sources_arr_dev=np.array([[0, 0, 0]], dtype=np.int32),
            targets_arr_dev=np.array([[0, 63, 63]], dtype=np.int32),
            **_grid_arrays(64, 64, 1),
            via_cost=38.0, p_fac=1.0, wide_pen=1.0, strict_hard=False,
            roi=(0, 0, 63, 63), max_iters=100, check_every=16,
        )
    assert twin.calls == []
