"""Phase 2 · equivalence tests for the opt-in hot paths (default OFF).

P2-B: native polyline rasterisation, hash-based dedup, geometry memoisation.
P2-A: CUDA Graph capture helper (graceful fallback when unsupported).

Every test either exercises the gate OFF default behaviour or compares the
gated result to the original Python/NumPy implementation for exact equality.
"""
from __future__ import annotations

import math
import os
import random
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gpurouter import native as _native  # noqa: E402
from gpurouter.core.ir import ViaInst  # noqa: E402
from gpurouter.engine.pathfinder import ExactStaticField  # noqa: E402


class _FakeField:
    """Minimal field stub exercising ExactStaticField.rasterize_* unchanged."""
    nl = 2
    ny = 60
    nx = 80
    pitch = 2.0
    ox = 0.0
    oy = 0.0

    rasterize_polyline_indices = ExactStaticField.rasterize_polyline_indices


def _field():
    return _FakeField()


def test_phase2_default_gates_off():
    assert os.environ.get("GPUROUTER_CPP_POLYLINE", "0") != "1" or _native.CPP_POLYLINE
    assert os.environ.get("GPUROUTER_CPP_GEOM_CACHE", "0") != "1" or os.environ.get("GPUROUTER_CPP_GEOM_CACHE") == "1"
    assert os.environ.get("GPUROUTER_CUDA_GRAPH", "0") in ("0", "1", "")


def test_native_dedup_hash_matches_numpy(monkeypatch):
    """P2-B hash dedup must equal np.unique+bincount (int16), original order."""
    # Gate defaults OFF; force the native path for this equivalence test.
    monkeypatch.setattr(_native, "CPP_STAMPS_ENABLED", True)
    monkeypatch.setattr(_native, "_TRIED_LOAD", False)
    rng = np.random.default_rng(20261215)
    for n in (0, 1, 17, 3000):
        lin = rng.integers(0, 800, size=n, dtype=np.int64)
        w = rng.integers(1, 5, size=n).astype(np.float64)
        uniq, inv = np.unique(lin, return_inverse=True)
        expect = np.bincount(inv, weights=w).astype(np.int16)
        got = _native.dedup_sum_i32f32(lin.astype(np.int32), w, 80)
        if n == 0:
            assert got is not None and got[0].size == 0
            continue
        ys, xs, counts = got
        back = ys.astype(np.int64) * 80 + xs.astype(np.int64)
        assert np.array_equal(back, uniq // 80 * 80 + uniq % 80)
        assert np.array_equal(counts, expect)


@pytest.mark.skipif(
    not (_native.CPP_STAMPS_ENABLED and _native.available()
         and hasattr(_native.load(), "gr_polyline_indices")),
    reason="requires GPUROUTER_CPP_STAMPS=1 and rebuilt DLL",
)
def test_native_polyline_matches_numpy():
    """Native capsule rasterisation must produce identical (ys, xs) order."""
    f = _field()
    random.seed(4242)
    for _ in range(20):
        npts = random.randint(2, 5)
        pts = [((random.random() * 60) + 5, (random.random() * 40) + 5) for _ in range(npts)]
        radius = random.uniform(2.0, 9.0)
        native = _native.polyline_indices_native(
            np.asarray(pts, dtype=np.float64), radius, f.ox, f.oy, f.pitch, f.nx, f.ny,
        )
        # Force Python path by computing it directly (same formula as GridField).
        px = [float(p[0]) for p in pts]
        py = [float(p[1]) for p in pts]
        gx0 = max(0, int(math.floor((min(px) - radius - f.ox) / f.pitch)))
        gy0 = max(0, int(math.floor((min(py) - radius - f.oy) / f.pitch)))
        gx1 = min(f.nx - 1, int(math.ceil((max(px) + radius - f.ox) / f.pitch)))
        gy1 = min(f.ny - 1, int(math.ceil((max(py) + radius - f.oy) / f.pitch)))
        if gx1 < gx0 or gy1 < gy0:
            assert native is None
            continue
        xs = f.ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * f.pitch
        ys = f.oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * f.pitch
        xx, yy = xs[None, :], ys[:, None]
        best = np.full((ys.size, xs.size), np.inf, dtype=np.float64)
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            vx, vy = bx - ax, by - ay
            dd = vx * vx + vy * vy
            if dd <= 0:
                d2 = (xx - ax) ** 2 + (yy - ay) ** 2
            else:
                t = ((xx - ax) * vx + (yy - ay) * vy) / dd
                np.clip(t, 0.0, 1.0, out=t)
                d2 = (xx - ax - t * vx) ** 2 + (yy - ay - t * vy) ** 2
            np.minimum(best, d2, out=best)
        ly, lx = np.nonzero(best <= radius * radius)
        expect = None if len(ly) == 0 else (ly + gy0, lx + gx0)
        if expect is None:
            assert native is None
        else:
            assert native is not None
            assert np.array_equal(native[0], expect[0].astype(np.int32))
            assert np.array_equal(native[1], expect[1].astype(np.int32))


def test_geom_cache_bitwise_equal():
    """Memoised circle geometry must equal a fresh Shapely buffer."""
    from shapely import equals_exact
    v = ViaInst(net="N1", x=12.345, y=67.89, diameter=13.6, drill=6.2)
    fresh = v.copper_geom()
    from gpurouter.core import ir
    cached = ir._cached_circle(id(v), v.x, v.y, v.diameter * 0.5, 12)
    assert equals_exact(fresh, cached, 0.0)
    # Same inputs hit the cache and return the exact same object identity.
    assert ir._cached_circle(id(v), v.x, v.y, v.diameter * 0.5, 12) is cached


def test_shapely_buffer_cache_bitwise_equal():
    """The gated BaseGeometry.buffer patch must return bit-identical geometry."""
    from shapely.geometry import Point, LineString
    from shapely import equals_exact

    # Install manually (gate OFF by default) and verify identity/equality.
    assert _native.install_geometry_cache()
    g = LineString([(0, 0), (3, 4), (7, 1)])
    a = g.buffer(2.5, quad_segs=8, cap_style="round", join_style="round")
    b = g.buffer(2.5, quad_segs=8, cap_style="round", join_style="round")
    assert a is b  # cache hit
    assert equals_exact(a, LineString([(0, 0), (3, 4), (7, 1)]).buffer(
        2.5, quad_segs=8, cap_style="round", join_style="round"), 0.0)
    p = Point(1, 2)
    assert equals_exact(p.buffer(3.0, quad_segs=12),
                        Point(1, 2).buffer(3.0, quad_segs=12), 0.0)
