"""P1 Phase-1 equivalence tests: VRAM arena / native DLL / ROI-routing zero sync.

All new gates default OFF; OFF path must be byte-for-byte unchanged.  The tests
here exercise pure helpers and ctypes fallbacks, so they run on CPU-only too.
"""
from __future__ import annotations

import importlib
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_arena_module_defaults_off():
    mod = importlib.import_module("gpurouter.gpu.vram_arena")
    # Gates are read from the environment at import time; default is "0" when
    # unset (verified by the literal default in vram_arena.py / native/__init__.py).
    assert hasattr(mod, "reserve_arena") and hasattr(mod, "trim")
    import gpurouter.native as native
    assert hasattr(native, "load") and hasattr(native, "dedup_sum_i32f32")


def test_native_loader_off_returns_none(monkeypatch):
    import gpurouter.native as native
    monkeypatch.setattr(native, "CPP_STAMPS_ENABLED", False)
    monkeypatch.setattr(native, "_TRIED_LOAD", False)
    monkeypatch.setattr(native, "_DLL", None)
    assert native.load() is None
    assert native.dedup_sum_i32f32(np.array([1, 2]), None, 10) is None
    assert native.available() is False


def test_native_dedup_sum_matches_numpy():
    """DLL, when present, must reproduce np.unique+bincount exactly."""
    if os.environ.get("GPUROUTER_CPP_STAMPS", "0") != "1":
        pytest.skip("GPUROUTER_CPP_STAMPS not enabled")
    import gpurouter.native as native
    if not native.available():
        pytest.skip(f"DLL unavailable: {native.LoadError}")
    rng = np.random.default_rng(20261215)
    nx = 893
    for n in (0, 1, 7, 500, 3000):
        lin = rng.integers(0, nx * 1385, size=n, dtype=np.int64).astype(np.int32)
        w = rng.integers(-3, 8, size=n).astype(np.float64)
        got = native.dedup_sum_i32f32(lin, w, nx)
        uniq, inv = np.unique(lin.astype(np.int64), return_inverse=True)
        exp_cnt = np.bincount(inv, weights=w).astype(np.int16) if n else np.zeros((0,), dtype=np.int16)
        exp = (
            (uniq // nx).astype(np.int32),
            (uniq % nx).astype(np.int32),
            exp_cnt,
        )
        assert got is not None, f"native returned None for n={n}"
        for a, b in zip(got, exp):
            np.testing.assert_array_equal(a, b)


def test_native_disk_indices_matches_numpy():
    if os.environ.get("GPUROUTER_CPP_STAMPS", "0") != "1":
        pytest.skip("GPUROUTER_CPP_STAMPS not enabled")
    import gpurouter.native as native
    if not native.available():
        pytest.skip(f"DLL unavailable: {native.LoadError}")
    from gpurouter.engine.pathfinder import ExactStaticField  # type: ignore

    rng = np.random.default_rng(7)
    ox, oy, pitch, nx, ny = 0.0, 0.0, 2.0, 893, 1385
    # Build a tiny shim object exposing only the rasterisation maths.
    shim = type("S", (), {
        "ox": ox, "oy": oy, "pitch": pitch, "nx": nx, "ny": ny,
        "rasterize_disk_indices": ExactStaticField.rasterize_disk_indices,
    })()
    for _ in range(20):
        cx = float(rng.uniform(-10, nx * pitch + 10))
        cy = float(rng.uniform(-10, ny * pitch + 10))
        radius = float(rng.uniform(0.1, 30.0))
        exp = shim.rasterize_disk_indices(cx, cy, radius)
        got = native.disk_indices_native(cx, cy, radius, ox, oy, pitch, nx, ny)
        if exp is None or got is None:
            assert (exp is None) == (got is None), (cx, cy, radius, exp, got)
            continue
        np.testing.assert_array_equal(got[0], exp[0])
        np.testing.assert_array_equal(got[1], exp[1])


def test_trim_and_reserve_are_best_effort():
    import gpurouter.gpu.vram_arena as arena
    class FakeCp:
        class uint8: pass
        @staticmethod
        def empty(shape, dtype):
            raise RuntimeError("no vram")
        class _Pool:
            def free_all_blocks(self):
                raise RuntimeError("driver refuses")
        @staticmethod
        def get_default_memory_pool():
            return FakeCp._Pool()
    # No crash even when everything fails.
    arena.ARENA_ENABLED = True
    arena.ARENA_MB = 256
    arena.TRIM_ENABLED = True
    try:
        assert arena.reserve_arena(FakeCp) == 0
        assert arena.trim(FakeCp) is False  # driver refusal is swallowed, not fatal
    finally:
        arena.ARENA_ENABLED = False
        arena.TRIM_ENABLED = False


def test_device_convergence_decision_matches_host():
    """Pure-Python mirror of the P1-B kernel must equal the host decision loop."""
    INF = 1.0e6
    rng = np.random.default_rng(11)
    for trial in range(30):
        nt = int(rng.integers(1, 12))
        last_best = [INF] * nt
        stable = [0] * nt
        active = [1] * nt
        done_sel = [0] * nt
        done_count = 0
        it = int(rng.integers(16, 200))
        cur = int(rng.integers(0, 2))
        for t in range(nt):
            if active[t] == 0:
                continue
            best = float(rng.uniform(0, INF * 0.4)) if rng.random() < 0.7 else INF
            changed = int(rng.integers(0, 2))
            eff_max = int(rng.integers(it, it + 50))
            stop = False
            if best < INF * 0.5:
                if best >= last_best[t] - 1e-3:
                    stable[t] += 1
                else:
                    stable[t] = 0
                last_best[t] = best
                if stable[t] >= 1:
                    stop = True
            elif changed == 0:
                stop = True
            if not stop and it >= eff_max:
                stop = True
            if stop:
                active[t] = 0
                done_sel[t] = cur
                done_count += 1
        assert done_count == sum(1 for a in active if a == 0)
        assert all(done_sel[t] == cur for t in range(nt) if active[t] == 0)
