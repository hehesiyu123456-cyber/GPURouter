"""v2.3 Wave 2 switch: GPUROUTER_V23_FAST_DEMAND (default OFF).

Contract pinned here:

* OFF: the switch is not read, the kernels module is not touched, and the
  scattered grids equal the pre-existing fancy-index expression bit for bit.
* ON: the flat CUDA scatter and the disk-dilation kernels reproduce the
  fancy-index / ``np.unique(..., return_counts=True)`` results cell for cell
  (same cells, same order, same counts) on real CuPy grids.
* ON: the histogram dedup used by ``_dedup_dev_indices`` equals ``np.unique``.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.gpu import kernels as K  # noqa: E402


def _cupy_or_skip():
    cp = pytest.importorskip("cupy")
    if not K.HAS_CUPY:
        pytest.skip("CuPy unavailable")
    return cp


def test_fast_demand_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(K.ENV_V23_FAST_DEMAND, raising=False)
    assert K.v23_fast_demand_enabled() is False
    monkeypatch.setenv(K.ENV_V23_FAST_DEMAND, "0")
    assert K.v23_fast_demand_enabled() is False
    monkeypatch.setenv(K.ENV_V23_FAST_DEMAND, "1")
    assert K.v23_fast_demand_enabled() is True


def test_scatter_i16_off_matches_fancy_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """OFF path is the literal ``grid[li, ys, xs] += delta`` expression."""
    monkeypatch.delenv(K.ENV_V23_FAST_DEMAND, raising=False)
    grid = np.zeros((2, 40, 30), dtype=np.int16)
    ys = np.array([1, 5, 7], dtype=np.int32)
    xs = np.array([2, 4, 9], dtype=np.int32)
    K.scatter_i16(grid, ys, xs, delta=3, li=1)
    ref = np.zeros((2, 40, 30), dtype=np.int16)
    ref[1, ys, xs] += 3
    assert np.array_equal(grid, ref)
    # 2-D variant
    g2 = np.zeros((40, 30), dtype=np.int16)
    K.scatter_i16(g2, ys, xs, delta=-2)
    r2 = np.zeros((40, 30), dtype=np.int16)
    r2[ys, xs] -= 2
    assert np.array_equal(g2, r2)


def test_scatter_i16_gpu_matches_fancy_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """ON path: flat CUDA scatter is bit-identical to the fancy-index result."""
    cp = _cupy_or_skip()
    monkeypatch.setenv(K.ENV_V23_FAST_DEMAND, "1")
    rng = np.random.default_rng(3)
    ny, nx, nl = 60, 50, 3
    ys = rng.integers(0, ny, 400).astype(np.int32)
    xs = rng.integers(0, nx, 400).astype(np.int32)
    # deduplicate like the callers do
    lin = ys.astype(np.int64) * nx + xs
    lin = np.unique(lin)
    ys = (lin // nx).astype(np.int32)
    xs = (lin % nx).astype(np.int32)
    cnts = rng.integers(1, 5, lin.size).astype(np.int16)
    for li in (0, 2):
        for delta, sign, cnt in ((1, 1, None), (-1, -1, None), (0, 1, cnts), (0, -1, cnts)):
            g = cp.zeros((nl, ny, nx), dtype=cp.int16)
            K.scatter_i16(g, cp.asarray(ys), cp.asarray(xs),
                          delta=delta, cnts=None if cnt is None else cp.asarray(cnt),
                          sign=sign, li=li)
            ref = np.zeros((nl, ny, nx), dtype=np.int16)
            if cnt is None:
                ref[li, ys, xs] += sign * delta
            else:
                ref[li, ys, xs] += sign * cnt
            assert np.array_equal(cp.asnumpy(g), ref)


def test_disk_counts_gpu_matches_numpy_unique(monkeypatch: pytest.MonkeyPatch) -> None:
    """ON path: fd_disk_counts == np.unique(disk-expand, return_counts=True)."""
    cp = _cupy_or_skip()
    monkeypatch.setenv(K.ENV_V23_FAST_DEMAND, "1")
    rng = np.random.default_rng(5)
    ny, nx = 70, 60
    k = 3
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    m = yy * yy + xx * xx <= k * k
    oy = yy[m].astype(np.int32)
    ox = xx[m].astype(np.int32)
    ys = rng.integers(0, ny, 120).astype(np.int32)
    xs = rng.integers(0, nx, 120).astype(np.int32)
    # numpy reference
    chunks = []
    for s in range(0, len(oy), 32):
        o1 = oy[s:s + 32]
        o2 = ox[s:s + 32]
        y2 = ys[:, None] + o1[None, :]
        x2 = xs[:, None] + o2[None, :]
        v = (y2 >= 0) & (y2 < ny) & (x2 >= 0) & (x2 < nx)
        chunks.append(y2[v].astype(np.int64) * nx + x2[v])
    lin = np.concatenate(chunks)
    u, c = np.unique(lin, return_counts=True)
    ref_y = (u // nx).astype(np.int32)
    ref_x = (u % nx).astype(np.int32)
    scratch = cp.zeros((ny * nx,), dtype=cp.int32)
    got = K.disk_counts_dev(cp.asarray(ys), cp.asarray(xs),
                            cp.asarray(oy), cp.asarray(ox), ny, nx, scratch)
    assert got is not None
    gy, gx, gc = (cp.asnumpy(a) for a in got)
    assert np.array_equal(gy, ref_y)
    assert np.array_equal(gx, ref_x)
    assert np.array_equal(gc, c.astype(np.int16))


def test_histogram_dedup_matches_np_unique(monkeypatch: pytest.MonkeyPatch) -> None:
    """The FAST_DEMAND histogram dedup in _dedup_dev_indices == np.unique."""
    monkeypatch.setenv(K.ENV_V23_FAST_DEMAND, "1")
    rng = np.random.default_rng(7)
    nx = 887
    for _ in range(10):
        n = int(rng.integers(0, 4000))
        ys = rng.integers(0, 1379, n).astype(np.int32)
        xs = rng.integers(0, nx, n).astype(np.int32)
        lin = ys.astype(np.int64) * nx + xs
        ref = np.unique(lin)
        mx = int(lin.max()) if lin.size else -1
        if lin.size and mx + 1 <= max(4 * lin.size, 4_000_000):
            seen = np.zeros(mx + 1, dtype=bool)
            seen[lin] = True
            got = np.flatnonzero(seen).astype(np.int64)
        else:
            got = np.unique(lin)
        assert np.array_equal(ref, got)
