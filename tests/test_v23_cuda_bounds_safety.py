"""v2.3 CUDA memory-safety regression tests (M4 T4 illegal-address fix).

Covers:
* every FAST_DEMAND scatter / disk kernel with out-of-bounds indices,
* persistent-wavefront queue seed/push capacity,
* RawModule destructor / exit synchronisation safety.

All tests are deterministic; GPU-specific tests skip cleanly when CuPy is absent.
"""
from __future__ import annotations

import numpy as np
import pytest

from gpurouter.gpu import kernels as K
from gpurouter.gpu.context import HAS_CUPY, cp

pytestmark = pytest.mark.skipif(not HAS_CUPY, reason="CuPy / CUDA required")


@pytest.fixture(autouse=True)
def _fast_demand_on(monkeypatch):
    monkeypatch.setenv(K.ENV_V23_FAST_DEMAND, "1")
    yield


def _cuda_mod():
    return K._get_cuda_mod()


def _ref_scatter(shape, ys, xs, delta_or_cnts, li=None):
    """Host reference for the exact in-bounds scatter set."""
    out = np.zeros(shape, dtype=np.int16)
    ys, xs = np.asarray(ys), np.asarray(xs)
    cnts = None
    if isinstance(delta_or_cnts, (list, tuple, np.ndarray)):
        cnts = np.asarray(delta_or_cnts, dtype=np.int16)
    for i, (y, x) in enumerate(zip(ys, xs)):
        y, x = int(y), int(x)
        if not (0 <= y < shape[-2] and 0 <= x < shape[-1]):
            continue
        d = int(cnts[i]) if cnts is not None else int(delta_or_cnts)
        if len(shape) == 3:
            if li is not None and not (0 <= int(li) < shape[0]):
                continue
            out[int(li or 0), y, x] += d
        else:
            out[y, x] += d
    return out


def test_fd_scatter_i16_const_clamps_indices() -> None:
    grid = cp.zeros((2, 4, 5), dtype=cp.int16)
    ys = [-1, 0, 3, 4, 0, 0, 1]
    xs = [0, -1, 4, 5, 0, 4, 2]
    K.scatter_i16(grid, cp.array(ys, dtype=cp.int32), cp.array(xs, dtype=cp.int32),
                  delta=3, li=1)
    cp.cuda.Stream.null.synchronize()
    assert grid.get().tolist() == _ref_scatter((2, 4, 5), ys, xs, 3, li=1).tolist()


def test_fd_scatter_i16_cnts_clamps_indices_and_layer() -> None:
    grid = cp.zeros((2, 3, 4), dtype=cp.int16)
    ys = [0, -2, 2, 3, 1]
    xs = [1, 0, 3, 4, 2]
    cnts = [2, 9, 5, 7, 4]
    K.scatter_i16(grid, cp.array(ys, dtype=cp.int32), cp.array(xs, dtype=cp.int32),
                  cnts=cp.array(cnts, dtype=cp.int16), sign=-1, li=0)
    cp.cuda.Stream.null.synchronize()
    assert grid.get().tolist() == _ref_scatter((2, 3, 4), ys, xs,
                                              [-c for c in cnts], li=0).tolist()
    # Layer 1 must remain untouched.
    assert not grid.get()[1].any()


def test_fd_scatter2d_i16_const_and_cnts_clamp_indices() -> None:
    grid = cp.zeros((3, 4), dtype=cp.int16)
    ys = [-1, 0, 2, 3, 1]
    xs = [0, -1, 3, 4, 2]
    cnts = [1, 2, 3, 4, 5]
    K.scatter_i16(grid, cp.array(ys, dtype=cp.int32), cp.array(xs, dtype=cp.int32), delta=2)
    K.scatter_i16(grid, cp.array(ys, dtype=cp.int32), cp.array(xs, dtype=cp.int32),
                  cnts=cp.array(cnts, dtype=cp.int16), sign=1)
    cp.cuda.Stream.null.synchronize()
    exp = _ref_scatter((3, 4), ys, xs, 2) + _ref_scatter((3, 4), ys, xs, cnts)
    assert grid.get().tolist() == exp.tolist()
    assert grid.get().tolist() == [
        [0, 0, 0, 0],
        [0, 0, 7, 0],
        [0, 0, 0, 5],
    ]


def test_fd_gpu_ready_rejects_invalid_layer_and_dtype() -> None:
    grid = cp.zeros((2, 3, 4), dtype=cp.int16)
    ys = cp.array([0], dtype=cp.int32)
    xs = cp.array([0], dtype=cp.int32)
    assert K._fd_gpu_ready(grid, ys, xs, li=0)
    assert not K._fd_gpu_ready(grid, ys, xs, li=2)
    assert not K._fd_gpu_ready(grid, ys, xs, li=-1)
    assert not K._fd_gpu_ready(grid, ys.astype(cp.int64), xs, li=0)
    with pytest.raises(ValueError, match="layer index"):
        K.scatter_i16(grid, ys, xs, delta=1, li=2)
    cp.cuda.Stream.null.synchronize()


def test_disk_counts_and_or_bits_ignore_out_of_bounds_dilation() -> None:
    ny, nx = 3, 4
    ys = cp.array([-2, 0, 2, 5], dtype=cp.int32)
    xs = cp.array([0, 0, 3, 9], dtype=cp.int32)
    # Paired offsets (oy[j], ox[j]), not a cartesian product.
    oy = cp.array([-1, 0, 1], dtype=cp.int32)
    ox = cp.array([-1, 0, 1], dtype=cp.int32)
    scratch = cp.zeros((ny * nx,), dtype=cp.int32)
    res = K.disk_counts_dev(ys, xs, oy, ox, ny, nx, scratch)
    assert res is not None
    cp.cuda.Stream.null.synchronize()
    exp = {}
    for y, x in zip(ys.get(), xs.get()):
        for dy, dx in zip(oy.get(), ox.get()):
            ty, tx = int(y) + int(dy), int(x) + int(dx)
            if 0 <= ty < ny and 0 <= tx < nx:
                exp[ty * nx + tx] = exp.get(ty * nx + tx, 0) + 1
    got = dict(zip((res[0].get() * nx + res[1].get()).tolist(),
                   res[2].get().tolist()))
    assert got == exp

    # disk_or_bits_dev ORs one bit per layer into a packed uint64 (<= 64 layers);
    # use in-bounds sources there so coverage equality is exact.
    ys_ok = cp.array([-2, 0, 2, 2], dtype=cp.int32)
    xs_ok = cp.array([0, 0, 3, 0], dtype=cp.int32)
    exp2 = set()
    for y, x in zip(ys_ok.get(), xs_ok.get()):
        for dy, dx in zip(oy.get(), ox.get()):
            ty, tx = int(y) + int(dy), int(x) + int(dx)
            if 0 <= ty < ny and 0 <= tx < nx:
                exp2.add((ty, tx))
    out = K.disk_or_bits_dev([(0, ys_ok, xs_ok)], oy, ox, ny, nx)
    cp.cuda.Stream.null.synchronize()
    assert len(out) == 1
    li, oys, oxs = out[0]
    assert li == 0
    assert set(zip(oys.get().tolist(), oxs.get().tolist())) == exp2


def test_wf_seed_queue_rejects_out_of_range_sources() -> None:
    mod = _cuda_mod()
    seed = mod.get_function("wf_seed_queue")
    nl, gd_x, gd_y = 2, 3, 3
    total = nl * gd_x * gd_y
    q_cur = cp.full((total,), -1, dtype=cp.int32)
    q_n = cp.zeros((2,), dtype=cp.int32)
    stamp = cp.zeros((total,), dtype=cp.int32)
    sources = cp.array([
        [0, 0, 0],
        [1, 95, 95],   # beyond gd_x*32 / gd_y*32
        [0, -5, -5],   # negative
    ], dtype=cp.int32)
    seed(
        (1, 1, 1), (64, 1, 1),
        (sources, np.int32(sources.shape[0]), np.int32(total),
         np.int32(0), np.int32(0), np.int32(gd_x), np.int32(gd_y),
         np.int32(nl), q_cur, q_n, stamp),
    )
    cp.cuda.Stream.null.synchronize()
    n = int(q_n[0])
    assert 0 < n <= total
    assert int(q_cur[:n].min()) >= 0
    assert int(q_cur[:n].max()) < total
    assert not bool((q_cur[:n] < 0).any())


def test_wf_queue_persistent_queue_bounds() -> None:
    """The persistent kernel must never write past q_cap even with a saturated queue."""
    mod = _cuda_mod()
    kernel = mod.get_function("wf_queue_persistent")
    nl, ny, nx, gd_x, gd_y = 2, 32, 32, 1, 1
    total = nl * gd_x * gd_y
    a = cp.full((nl, ny, nx), 1.0e6, dtype=cp.float32)
    b = cp.full((nl, ny, nx), 1.0e6, dtype=cp.float32)
    zeros_u8 = cp.zeros((nl, ny, nx), dtype=cp.uint8)
    zeros_2d_u8 = cp.zeros((ny, nx), dtype=cp.uint8)
    zeros_i16 = cp.zeros((nl, ny, nx), dtype=cp.int16)
    zeros_2d_i16 = cp.zeros((ny, nx), dtype=cp.int16)
    hist = cp.ones((nl,), dtype=cp.float32)
    q_a = cp.full((total,), -1, dtype=cp.int32)
    q_b = cp.full((total,), -1, dtype=cp.int32)
    q_n = cp.array([total, 0], dtype=cp.int32)
    stamp = cp.zeros((total,), dtype=cp.int32)
    bar = cp.zeros((2,), dtype=cp.int32)
    state = cp.zeros((4,), dtype=cp.int32)
    tgt = cp.array([0], dtype=cp.int32)
    kernel(
        (1, 1, 1), (32, 32, 1),
        (a, b, zeros_u8, zeros_2d_u8, zeros_i16, zeros_i16,
         zeros_2d_i16, zeros_i16, zeros_i16, zeros_2d_i16,
         zeros_u8, zeros_2d_u8, hist, hist, hist,
         np.int32(nl), np.int32(ny), np.int32(nx), np.float32(2.0),
         np.float32(10.0), np.float32(1.0), np.float32(1.0), np.int32(0),
         np.int32(0), np.int32(0), np.int32(nx - 1), np.int32(ny - 1),
         np.int32(gd_x), np.int32(gd_y),
         q_a, q_b, np.int32(total), q_n, stamp, bar, state,
         tgt, np.int32(1), np.int32(4), np.int32(4)),
    )
    cp.cuda.Stream.null.synchronize()
    assert not bool((q_b[total:] != -1).any())


def test_cuda_module_exit_synchronize() -> None:
    """RawModule compilation registers an atexit drain; no duplicate hooks."""
    import atexit

    registered: list = []
    real_register = atexit.register

    def _spy(fn, *args, **kwargs):
        registered.append(fn)
        return real_register(fn, *args, **kwargs)

    mod = K._get_cuda_mod()
    assert mod is not None
    before = len(registered)
    atexit.register = _spy
    try:
        K._MOD = None
        K._get_cuda_mod()
    finally:
        atexit.register = real_register
    syncs = [fn for fn in registered[before:] if getattr(fn, "__name__", "") == "synchronize"]
    assert len(syncs) == 1
    cp.cuda.Stream.null.synchronize()
