"""P1-C · Native C hot-path loader (explicit opt-in, default OFF).

``GPUROUTER_CPP_STAMPS=1`` selects the gcc-compiled ``_fast_stamps.dll`` when
present; any load/symbol/call failure transparently falls back to the original
NumPy implementation.  With the switch OFF no DLL is loaded at all.
"""
from __future__ import annotations

import ctypes
import os
from ctypes import c_double, c_int16, c_int32, c_void_p
from typing import Any, Optional, Sequence

CPP_STAMPS_ENABLED = os.environ.get("GPUROUTER_CPP_STAMPS", "0") == "1"

_DLL: Optional[ctypes.CDLL] = None
_TRIED_LOAD = False
LoadError: Optional[str] = None


def _dll_path() -> str:
    return os.environ.get(
        "GPUROUTER_FAST_STAMPS_DLL",
        os.path.join(os.path.dirname(__file__), "_fast_stamps.dll"),
    )


def load() -> Optional[ctypes.CDLL]:
    global _DLL, _TRIED_LOAD, LoadError
    if not CPP_STAMPS_ENABLED:
        return None
    if _TRIED_LOAD:
        return _DLL
    _TRIED_LOAD = True
    path = _dll_path()
    if not os.path.isfile(path):
        LoadError = f"missing DLL: {path}"
        return None
    try:
        dll = ctypes.CDLL(path)
        dll.gr_dedup_sum_i32f32.argtypes = [
            c_void_p, c_void_p, c_int32, c_void_p, c_void_p, c_void_p,
        ]
        dll.gr_dedup_sum_i32f32.restype = c_int32
        dll.gr_rects_disjoint.argtypes = [c_void_p, c_void_p]
        dll.gr_rects_disjoint.restype = c_int32
        dll.gr_disk_indices.argtypes = [
            c_double, c_double, c_double, c_double, c_double, c_double,
            c_int32, c_int32, c_void_p, c_void_p, c_int32,
        ]
        dll.gr_disk_indices.restype = c_int32
        # P2-B: optional symbols.  An older DLL lacking them must not break
        # Phase 1 behaviour; each wrapper checks the attribute before use.
        for name in ("gr_polyline_indices",):
            if hasattr(dll, name):
                getattr(dll, name).argtypes = [
                    c_void_p, c_int32, c_double, c_double, c_double, c_double,
                    c_int32, c_int32, c_void_p, c_void_p, c_int32,
                ]
                getattr(dll, name).restype = c_int32
        _DLL = dll
    except Exception as exc:
        LoadError = f"{type(exc).__name__}: {exc}"
        _DLL = None
    return _DLL


def available() -> bool:
    return load() is not None


def rect_disjoint(a: Sequence[float], b: Sequence[float]) -> Optional[bool]:
    """Native closed-rect disjointness; None requests the Python fallback."""
    dll = load()
    if dll is None:
        return None
    try:
        import numpy as np
        ca = np.asarray(a, dtype=np.float64)
        cb = np.asarray(b, dtype=np.float64)
        rc = dll.gr_rects_disjoint(ca.ctypes.data_as(c_void_p), cb.ctypes.data_as(c_void_p))
        return bool(rc != 0)
    except Exception:
        return None


def dedup_sum_i32f32(
    lin: Any, weights: Any, nx: int
) -> Optional[tuple[Any, Any]]:
    """Native equivalent of `np.unique(lin, return_inverse=True); bincount`.

    Returns (ys, xs, counts) on success where ys/xs are int32 numpy arrays and
    counts is int16, or None to request the Python fallback.  `lin` and
    `weights` are host numpy arrays of matching length.
    """
    dll = load()
    if dll is None:
        return None
    try:
        import numpy as np

        lin = np.ascontiguousarray(lin, dtype=np.int32)
        n = int(lin.shape[0])
        w = np.ascontiguousarray(weights, dtype=np.float64) if weights is not None else None
        out_lin = np.empty((n,), dtype=np.int32) if n else np.zeros((1,), dtype=np.int32)
        out_cnt = np.empty((n,), dtype=np.int16) if n else np.zeros((1,), dtype=np.int16)
        unique = c_int32(0)
        rc = dll.gr_dedup_sum_i32f32(
            lin.ctypes.data_as(c_void_p),
            w.ctypes.data_as(c_void_p) if w is not None else None,
            c_int32(n),
            out_lin.ctypes.data_as(c_void_p),
            out_cnt.ctypes.data_as(c_void_p),
            ctypes.byref(unique),
        )
        if rc != 0 or unique.value < 0 or unique.value > n:
            return None
        u = int(unique.value)
        if u == 0:
            return (np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int16))
        lin_u = out_lin[:u]
        return (
            (lin_u // nx).astype(np.int32),
            (lin_u % nx).astype(np.int32),
            out_cnt[:u].copy(),
        )
    except Exception:
        return None


def disk_indices_native(
    cx: float, cy: float, radius: float,
    ox: float, oy: float, pitch: float, nx: int, ny: int,
) -> Optional[tuple[Any, Any]]:
    """Conservative disk rasterisation (flat C arrays, no per-row Python work).

    Mirrors `rasterize_disk_indices` exactly: bounds from floor/ceil, inclusive
    per-cell centre inequality.  Returns (ys, xs) int32 arrays or None.
    """
    dll = load()
    if dll is None:
        return None
    try:
        import numpy as np
        # Upper bound on inside cells: bounding box area.
        gx0 = max(0, int(np.floor((cx - radius - ox) / pitch)))
        gy0 = max(0, int(np.floor((cy - radius - oy) / pitch)))
        gx1 = min(nx - 1, int(np.ceil((cx + radius - ox) / pitch)))
        gy1 = min(ny - 1, int(np.ceil((cy + radius - oy) / pitch)))
        cap = (gx1 - gx0 + 1) * (gy1 - gy0 + 1)
        if cap <= 0:
            return None
        out_y = np.empty((cap,), dtype=np.int32)
        out_x = np.empty((cap,), dtype=np.int32)
        n = dll.gr_disk_indices(
            c_double(cx), c_double(cy), c_double(radius),
            c_double(ox), c_double(oy), c_double(pitch),
            c_int32(nx), c_int32(ny),
            out_y.ctypes.data_as(c_void_p), out_x.ctypes.data_as(c_void_p),
            c_int32(cap),
        )
        if n < 0:
            return None
        if n == 0:
            return None
        return (out_y[:n].copy(), out_x[:n].copy())
    except Exception:
        return None


CPP_POLYLINE = os.environ.get("GPUROUTER_CPP_POLYLINE", "0") == "1"


def polyline_indices_native(
    pts: Any, radius: float,
    ox: float, oy: float, pitch: float, nx: int, ny: int,
) -> Optional[tuple[Any, Any]]:
    """P2-B (opt-in): native exact capsule rasterisation.

    Mirrors ``GridField.rasterize_polyline_indices`` byte-for-byte (row-major
    nonzero order).  Returns None whenever the gate/DLL/symbol is unavailable
    so the original NumPy path is used unchanged.
    """
    if not CPP_POLYLINE:
        return None
    dll = load()
    if dll is None or not hasattr(dll, "gr_polyline_indices"):
        return None
    try:
        import numpy as np
        parr = np.ascontiguousarray(pts, dtype=np.float64)
        n = int(parr.shape[0])
        if n < 2:
            return None
        gx0 = max(0, int(np.floor((float(parr[:, 0].min()) - radius - ox) / pitch)))
        gy0 = max(0, int(np.floor((float(parr[:, 1].min()) - radius - oy) / pitch)))
        gx1 = min(nx - 1, int(np.ceil((float(parr[:, 0].max()) + radius - ox) / pitch)))
        gy1 = min(ny - 1, int(np.ceil((float(parr[:, 1].max()) + radius - oy) / pitch)))
        cap = max(1, (gx1 - gx0 + 1) * (gy1 - gy0 + 1)) if gx1 >= gx0 and gy1 >= gy0 else 1
        out_y = np.empty((cap,), dtype=np.int32)
        out_x = np.empty((cap,), dtype=np.int32)
        rc = dll.gr_polyline_indices(
            parr.ctypes.data_as(c_void_p), c_int32(n),
            c_double(radius), c_double(ox), c_double(oy), c_double(pitch),
            c_int32(nx), c_int32(ny),
            out_y.ctypes.data_as(c_void_p), out_x.ctypes.data_as(c_void_p),
            c_int32(cap),
        )
        if rc < 0:
            return None
        if rc == 0:
            return None
        return (out_y[:rc].copy(), out_x[:rc].copy())
    except Exception:
        return None


def install_geometry_cache() -> bool:
    """P2-B (opt-in): memoise Shapely ``BaseGeometry.buffer`` calls.

    cProfile on capped M4: 343,325 Python-level ``buffer`` calls cost 8.1s
    cumulative; 208k of them are repeated ``g.buffer(touch_tol_mil)`` in the
    DRC layer loop.  Shapely geometries are immutable, so caching by object
    identity + all arguments is bit-exact.  A strong reference to the geometry
    is held in the cache entry to make ``id()`` keys safe from GC reuse.

    Returns True when installed.  OFF default: never called / no patch.
    """
    if _GEOM_CACHE_INSTALLED[0]:
        return True
    try:
        from collections import OrderedDict
        from shapely.geometry.base import BaseGeometry

        original = BaseGeometry.buffer
        cache: "OrderedDict[tuple, Any]" = OrderedDict()
        limit = 32768

        def cached_buffer(self, distance, quad_segs=16, cap_style="round",
                          join_style="round", mitre_limit=5.0, single_sided=False, **kwargs):
            key = (id(self), float(distance), int(quad_segs), str(cap_style),
                   str(join_style), float(mitre_limit), bool(single_sided),
                   tuple(sorted(kwargs.items())))
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
                return hit[1]
            result = original(self, distance, quad_segs=quad_segs,
                              cap_style=cap_style, join_style=join_style,
                              mitre_limit=mitre_limit, single_sided=single_sided, **kwargs)
            cache[key] = (self, result)
            if len(cache) > limit:
                cache.popitem(last=False)
            return result

        cached_buffer._phase2_original = original  # type: ignore[attr-defined]
        BaseGeometry.buffer = cached_buffer
        _GEOM_CACHE_INSTALLED[0] = True
        return True
    except Exception:
        return False


_GEOM_CACHE_INSTALLED = [False]
_CPP_GEOM_CACHE = os.environ.get("GPUROUTER_CPP_GEOM_CACHE", "0") == "1"
if _CPP_GEOM_CACHE:
    install_geometry_cache()
