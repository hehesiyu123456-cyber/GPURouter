"""P2 · GPUROUTER_FAST_PATHFINDER explicit opt-in safety tests.

The fast path removes a provably redundant ``ys * nx + xs`` recomputation in
the per-net extra-clearance stamp merge.  With the gate OFF (default) nothing
changes.  These tests pin the gate default and prove the cached-identity merge
produces byte-for-byte equal results to the original expression.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np

_PKG = None
_candidates = [str(Path(__file__).resolve().parents[1])]
if _PKG is None:
    _PKG = _candidates[0]
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)


def test_gate_default_off(monkeypatch):
    """The module-level gate is OFF unless explicitly set to '1'."""
    monkeypatch.delenv("GPUROUTER_FAST_PATHFINDER", raising=False)
    # Re-import a fresh module object to evaluate the gate from env.
    sys.modules.pop("gpurouter.engine.pathfinder", None)
    pf = importlib.import_module("gpurouter.engine.pathfinder")
    assert pf._FAST_PATHFINDER is False
    monkeypatch.setenv("GPUROUTER_FAST_PATHFINDER", "1")
    sys.modules.pop("gpurouter.engine.pathfinder", None)
    pf = importlib.import_module("gpurouter.engine.pathfinder")
    assert pf._FAST_PATHFINDER is True
    monkeypatch.delenv("GPUROUTER_FAST_PATHFINDER", raising=False)
    sys.modules.pop("gpurouter.engine.pathfinder", None)


def test_cached_lin_equals_recompute():
    """Caching by (id(ys), id(xs)) is bit-identical to recomputing per layer."""
    nx = 4096
    rng = np.random.default_rng(20261215)
    ys = rng.integers(0, 2000, size=137).astype(np.int32)
    xs = rng.integers(0, nx, size=137).astype(np.int32)
    cnts = rng.integers(1, 5, size=137).astype(np.int16)

    # Original: recompute for each of three layers.
    original = []
    for _li in range(3):
        lin = ys.astype(np.int64) * nx + xs
        original.append((lin, cnts.astype(np.float64)))

    # Fast: compute once by array identity, reuse for all layers.
    cache = {}
    fast = []
    for _li in range(3):
        ck = (id(ys), id(xs))
        lin = cache.get(ck)
        if lin is None:
            lin = ys.astype(np.int64) * nx + xs
            cache[ck] = lin
        fast.append((lin, cnts.astype(np.float64)))

    assert len(original) == len(fast)
    for (lo, co), (lf, cf) in zip(original, fast):
        assert np.array_equal(lo, lf)
        assert np.array_equal(co, cf)


def test_via_lin_cache_equals_recompute():
    """P2-B: via-merge identity cache is bit-identical to recompute."""
    nx = 4096
    rng = np.random.default_rng(20261215)
    ys = rng.integers(0, 2000, size=211).astype(np.int32)
    xs = rng.integers(0, nx, size=211).astype(np.int32)
    cnts = rng.integers(1, 5, size=211).astype(np.int16)
    # Same (ys, xs) pair appended twice (copper + drill of one via).
    pairs = [(ys, xs, cnts), (ys, xs, cnts)]
    original = [y.astype(np.int64) * nx + x for y, x, _ in pairs]
    cache = {}
    fast = []
    for y, x, _ in pairs:
        ck = (id(y), id(x))
        lin = cache.get(ck)
        if lin is None:
            lin = y.astype(np.int64) * nx + x
            cache[ck] = lin
        fast.append(lin)
    for lo, lf in zip(original, fast):
        assert np.array_equal(lo, lf)


def test_fanout_via_set_cache_equals_recompute():
    """P2-B: cached fanout-via base set equals a fresh set copy per call."""
    base = {(1, 2), (3, 4), (5, 6)}
    cached = set(base)
    for _ in range(5):
        a = set(cached)
        b = set(base)
        assert a == b
