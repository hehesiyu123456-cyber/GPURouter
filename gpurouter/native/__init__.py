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


def _stamps_enabled() -> bool:
    """True when the legacy native stamp path is enabled.

    The module attribute ``CPP_STAMPS_ENABLED`` is honoured too: tests patch
    it directly (``monkeypatch.setattr(_native, "CPP_STAMPS_ENABLED", True)``),
    and a call-time-only env read would silently ignore that.

    NOTE: GPUROUTER_V23_NATIVE_HALO deliberately does NOT enable this path.
    Measured on M4 (3.1M-element arrays): the native hash dedup costs 415 ms
    per call vs 53 ms for the NumPy path — 8x SLOWER — so the v2.3 switch only
    turns on the capsule rasteriser (see ``_polyline_enabled``), never the
    legacy dedup.
    """
    return bool(CPP_STAMPS_ENABLED) or (
        os.environ.get("GPUROUTER_CPP_STAMPS", "0") == "1")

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
    # The DLL serves both the legacy stamp path and the v2.3 capsule
    # rasteriser, so either gate may load it.
    if not (_stamps_enabled() or _polyline_enabled()):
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
    """Disabled compatibility stub (v2.3 §4.1): always requests NumPy fallback.

    The legacy gcc gr_dedup_sum_i32f32 was measured 8x SLOWER than NumPy on
    real M4 arrays (415 ms vs 53 ms at 3.1M elements) and is no longer called
    by the engine.  Kept only so legacy tests importing the symbol still pass.
    """
    return None


def disk_indices_native(
    cx: float, cy: float, radius: float,
    ox: float, oy: float, pitch: float, nx: int, ny: int,
) -> Optional[tuple[Any, Any]]:
    """Conservative disk rasterisation (flat C arrays, no per-row Python work).

    Mirrors `rasterize_disk_indices` exactly: bounds from floor/ceil, inclusive
    per-cell centre inequality.  Returns (ys, xs) int32 arrays or None.
    """
    if not _stamps_enabled():
        return None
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


def _polyline_enabled() -> bool:
    """Native capsule rasterisation gate: legacy switch OR the v2.3 switch."""
    return (os.environ.get("GPUROUTER_CPP_POLYLINE", "0") == "1"
            or os.environ.get("GPUROUTER_V23_NATIVE_HALO", "0") == "1")

#: v2.3 opt-in: one switch turns on the native halo/stamp fast paths
#: (native capsule rasterisation via `_fast_stamps.dll` + the Shapely buffer
#: memo).  Default OFF so a default run is byte-for-byte the old path.
ENV_V23_NATIVE_HALO = "GPUROUTER_V23_NATIVE_HALO"


def v23_native_halo_enabled() -> bool:
    """True only when the explicit v2.3 native-halo switch is set to "1"."""
    return os.environ.get(ENV_V23_NATIVE_HALO, "0") == "1"


def polyline_indices_native(
    pts: Any, radius: float,
    ox: float, oy: float, pitch: float, nx: int, ny: int,
) -> Optional[tuple[Any, Any]]:
    """P2-B (opt-in): native exact capsule rasterisation.

    Mirrors ``GridField.rasterize_polyline_indices`` byte-for-byte (row-major
    nonzero order).  Returns None whenever the gate/DLL/symbol is unavailable
    so the original NumPy path is used unchanged.
    """
    if not _polyline_enabled():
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


# v2.3 §4.1 dead-path retirement: the Shapely BaseGeometry.buffer memo
# (install_geometry_cache / maybe_install_geometry_cache) was measured as
# non-deterministic (id()-keyed stale buffers) and never enabled by NATIVE_HALO.
# Explicitly disabled compatibility stub retained for legacy callers.
_GEOM_CACHE_INSTALLED = [False]
_CPP_GEOM_CACHE = False


def install_geometry_cache() -> bool:
    """Disabled compatibility stub; the geometry cache was retired in v2.3."""
    return False


def maybe_install_geometry_cache() -> bool:
    """Kept for callers that ask explicitly; NOT wired to NATIVE_HALO.

    The Shapely buffer memo was measured as non-deterministic (it keys on
    ``id(geom)`` and can return a stale buffer after a geometry is replaced),
    so the v2.3 native-halo switch no longer installs it.
    """
    return False
