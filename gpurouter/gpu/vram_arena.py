"""P1-A · Explicit-opt-in VRAM arena / pool trim helper (default OFF).

The board-scale CuPy memory pool grows to the transient peak of an entire
routing run (full-board 8-layer arrays plus per-task scratch).  Keeping that
cache resident is what drives the 11.8 GB observation, not the ~264 MB of
resident grid tensors.  This module offers two *separately opt-in* levers:

``GPUROUTER_VRAM_ARENA=1``
    Pre-allocate one fixed arena of ``GPUROUTER_VRAM_ARENA_MB`` (default 2048)
    at solver construction and keep it alive for the process lifetime.  Once
    the arena is reserved, CuPy's pool tends to reuse the arena's free chunks
    instead of growing further; combined with an iteration-boundary trim, the
    pool footprint stays close to the arena size.

``GPUROUTER_VRAM_TRIM=1``
    At each negotiation iteration boundary, call
    ``cp.get_default_memory_pool().free_all_blocks()`` so transient peaks are
    returned to the arena/driver between rounds.  ``dist`` stays fp32: the
    INF_COST sentinel is 1e6, which would overflow fp16.

Both levers are inert when OFF and no CuPy call is made on a CPU-only context.
The trim is best-effort: any exception is swallowed (a driver that refuses to
trim must never abort routing).  A tiny JSON telemetry file records observed
peak pool bytes for A/B measurement.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

ARENA_ENABLED = os.environ.get("GPUROUTER_VRAM_ARENA", "0") == "1"
TRIM_ENABLED = os.environ.get("GPUROUTER_VRAM_TRIM", "0") == "1"
try:
    SOLVER_DTYPE = os.environ.get("GPUROUTER_VRAM_SOLVER_DTYPE", "fp32").strip().lower()
except Exception:
    SOLVER_DTYPE = "fp32"
if SOLVER_DTYPE not in ("fp32", "fp16"):
    SOLVER_DTYPE = "fp32"
try:
    BATCH_CLONE_LIMIT = int(os.environ.get("GPUROUTER_VRAM_BATCH_CLONE_LIMIT", "0"))
except (TypeError, ValueError):
    BATCH_CLONE_LIMIT = 0
try:
    DISTANCE_CAP_MB = max(0, int(os.environ.get("GPUROUTER_VRAM_DISTANCE_CAP_MB", "0")))
except (TypeError, ValueError):
    DISTANCE_CAP_MB = 0
try:
    DILATE_CHUNK_BUDGET = max(0, int(os.environ.get("GPUROUTER_VRAM_DILATE_CHUNK_BUDGET", "0")))
except (TypeError, ValueError):
    DILATE_CHUNK_BUDGET = 0
DILATE_STREAM_HOST = os.environ.get("GPUROUTER_VRAM_DILATE_STREAM_HOST", "0") == "1"

# Wave 6 opt-in (default OFF): automatic VRAM guard.  When enabled, the engine
# estimates the peak bit-sliced dilation tensor footprint from the grid size
# before TierContext setup and compares it against the free device VRAM
# reported by CuPy.  Only when the estimate exceeds the safety fraction of
# free VRAM does it activate the Wave 5 low-VRAM streaming levers (batch clone
# limit, pool cap, chunk budget, host-streamed dilation, boundary trim).
# Regular / small boards therefore keep the original full-speed path.
#
# v2.3 user-selectable VRAM guard (default 6 GB, range 1-124 GB).
# Module-level ``AUTO_VRAM_GUARD`` keeps its historical env default ("0") for
# pure-library callers and tests; UI/CLI default-enable it per job via
# ``preset_env``.  When the user explicitly sets ``GPUROUTER_AUTO_VRAM_GUARD_CAP_GB``
# or ``GPUROUTER_AUTO_VRAM_GUARD_CAP_MB``, that value is honored directly as the
# ceiling/threshold (no clamping down to 6 GB or ``free_bytes * 0.35``; exceeding
# physical VRAM is at the user's own risk).  When unset, the safe 8 GB RTX 3070
# budget ``min(6144 MiB, free_bytes * 0.35)`` remains in effect.
AUTO_VRAM_GUARD = os.environ.get("GPUROUTER_AUTO_VRAM_GUARD", "0") == "1"
AUTO_VRAM_GUARD_DEFAULT_GB = 6
AUTO_VRAM_GUARD_MIN_GB = 1
AUTO_VRAM_GUARD_MAX_GB = 124
AUTO_VRAM_GUARD_CAP_GB = 6.0
AUTO_VRAM_GUARD_MIN_CAP_MB = AUTO_VRAM_GUARD_MIN_GB * 1024
AUTO_VRAM_GUARD_MAX_CAP_MB = AUTO_VRAM_GUARD_MAX_GB * 1024
AUTO_VRAM_GUARD_DEFAULT_CAP_MB = AUTO_VRAM_GUARD_DEFAULT_GB * 1024
try:
    AUTO_VRAM_GUARD_FRACTION = max(0.05, min(0.95, float(
        os.environ.get("GPUROUTER_AUTO_VRAM_GUARD_FRACTION", "0.35"))))
except (TypeError, ValueError):
    AUTO_VRAM_GUARD_FRACTION = 0.35


def clamp_vram_limit_gb(value: Any, default: int = AUTO_VRAM_GUARD_DEFAULT_GB) -> int:
    """Clamp a user-supplied VRAM limit (GB) into ``[1, 124]``."""
    if value is None or isinstance(value, bool):
        return int(default)
    s = str(value).strip()
    if not s:
        return int(default)
    try:
        num = float(s)
    except (TypeError, ValueError):
        return int(default)
    if num != num:  # NaN
        return int(default)
    return max(AUTO_VRAM_GUARD_MIN_GB, min(AUTO_VRAM_GUARD_MAX_GB, int(round(num))))


def resolve_vram_cap_mb(env: Optional[dict] = None) -> tuple[int, bool]:
    """Resolve ``(cap_mb, user_override)`` from environment variables.

    Reads ``GPUROUTER_AUTO_VRAM_GUARD_CAP_MB`` first (exact MiB granularity),
    then ``GPUROUTER_AUTO_VRAM_GUARD_CAP_GB``.  Values are clamped to
    ``[1024, 126976]`` MiB (1-124 GB).  Returns ``(6144, False)`` when unset.
    """
    src = os.environ if env is None else env
    raw_mb = str(src.get("GPUROUTER_AUTO_VRAM_GUARD_CAP_MB", "") or "").strip()
    if raw_mb:
        try:
            mb = int(round(float(raw_mb)))
            return (
                max(AUTO_VRAM_GUARD_MIN_CAP_MB, min(AUTO_VRAM_GUARD_MAX_CAP_MB, mb)),
                True,
            )
        except (TypeError, ValueError):
            pass
    raw_gb = str(src.get("GPUROUTER_AUTO_VRAM_GUARD_CAP_GB", "") or "").strip()
    if raw_gb:
        try:
            gb = float(raw_gb)
            if gb == gb:  # not NaN
                mb = int(round(gb * 1024.0))
                return (
                    max(AUTO_VRAM_GUARD_MIN_CAP_MB, min(AUTO_VRAM_GUARD_MAX_CAP_MB, mb)),
                    True,
                )
        except (TypeError, ValueError):
            pass
    return AUTO_VRAM_GUARD_DEFAULT_CAP_MB, False


AUTO_VRAM_GUARD_CAP_MB, _AUTO_VRAM_GUARD_USER_OVERRIDE = resolve_vram_cap_mb()

try:
    ARENA_MB = max(256, int(os.environ.get("GPUROUTER_VRAM_ARENA_MB", "2048")))
except (TypeError, ValueError):
    ARENA_MB = 2048

_AUTO_STATE: Dict[str, Any] = {
    "armed": False,
    "triggered": False,
    "reason": "",
    "estimated_peak_bytes": 0,
    "free_bytes": 0,
    "safety_fraction": AUTO_VRAM_GUARD_FRACTION,
    "pool_cap_mb": 0,
    "cap_gb": float(AUTO_VRAM_GUARD_CAP_GB),
    "user_override": False,
}

TELEMETRY_PATH = os.environ.get("GPUROUTER_VRAM_TELEMETRY", "").strip()

_RESERVED: list = []
_PEAK_USED = 0
_PEAK_TOTAL = 0
_TRIM_CALLS = 0


def enabled() -> bool:
    return bool(
        AUTO_VRAM_GUARD or ARENA_ENABLED or TRIM_ENABLED or SOLVER_DTYPE == "fp16"
        or BATCH_CLONE_LIMIT > 0 or DISTANCE_CAP_MB > 0
    )


#: Sparse density of dilated per-net stamp index/count vectors relative to the
#: full grid (calibrated from the M8/M9 Wave 5 OOM trace: a full-board dilation
#: holds ~10-30% of grid cells as sparse indices plus a handful of bit-slice
#: rasters, reaching 14.29 GB of pool allocations on a 12 GB device).
_DILATION_SPARSE_FRACTION = 1.5
_DILATION_INDEX_BYTES_PER_CELL = 10   # int32 y + int32 x + int16 count
# Dense bit-sliced rasters (uint64 packed/grown/where per tier) + per-tier
# hard/neck/demand grids, calibrated against the Wave 5 M8/M9 OOM trace.
_DILATION_BASE_BYTES_PER_CELL = 34


def estimate_dilation_peak_bytes(nl: int, ny: int, nx: int, k: int = 5) -> int:
    """Estimate the peak VRAM of bit-sliced dilation for a board of this size.

    Pure CPU arithmetic: no CuPy import and no device query.  The sparse
    index/count vectors, not the dense bit-slice rasters, dominate the Wave 5
    OOM: the estimate models both, calibrated against M8/M9 (58.4M cells ->
    14.29 GB pool) while keeping medium boards (M1/M2/M10) below the guard
    threshold so they keep the original full-speed path.
    """
    cells = max(0, int(nl)) * max(0, int(ny)) * max(0, int(nx))
    if cells <= 0:
        return 0
    k = max(0, int(k))
    sparse_cells = cells * _DILATION_SPARSE_FRACTION * (1.0 + min(k, 2) * 0.35)
    return int(cells * _DILATION_BASE_BYTES_PER_CELL
               + sparse_cells * _DILATION_INDEX_BYTES_PER_CELL
               + 2 * cells * 8)


def auto_guard_state() -> dict:
    """Return a copy of the last automatic VRAM guard decision."""
    return dict(_AUTO_STATE)


def maybe_arm_auto_guard(nl: int, ny: int, nx: int, cp_mod: Any) -> dict:
    """Decide whether to activate the low-VRAM streaming levers for this run.

    Reads ``GPUROUTER_AUTO_VRAM_GUARD``, ``GPUROUTER_AUTO_VRAM_GUARD_CAP_GB``,
    and ``GPUROUTER_AUTO_VRAM_GUARD_CAP_MB`` dynamically so per-job UI/CLI
    ``preset_env`` settings take effect immediately.

    When the user explicitly sets a GB/MB cap, ``user_cap_bytes`` is honored
    directly as both the trigger threshold and the CuPy pool cap (no clamping
    down to 6 GB or ``free_bytes * 0.35``; exceeding physical VRAM is at the
    user's own risk).  When unset (default 6 GB), the safe 8 GB card guard
    ``min(6144 MiB, free_bytes * 0.35)`` applies.
    """
    global BATCH_CLONE_LIMIT, DISTANCE_CAP_MB, DILATE_CHUNK_BUDGET, DILATE_STREAM_HOST, TRIM_ENABLED
    env_guard = os.environ.get("GPUROUTER_AUTO_VRAM_GUARD")
    guard_enabled = bool(AUTO_VRAM_GUARD) if env_guard is None else (env_guard.strip() == "1")
    _AUTO_STATE["armed"] = guard_enabled
    if not guard_enabled:
        _AUTO_STATE["triggered"] = False
        _AUTO_STATE["reason"] = "disabled"
        return auto_guard_state()

    env_has_cap = (
        str(os.environ.get("GPUROUTER_AUTO_VRAM_GUARD_CAP_MB", "") or "").strip() != ""
        or str(os.environ.get("GPUROUTER_AUTO_VRAM_GUARD_CAP_GB", "") or "").strip() != ""
    )
    if env_has_cap:
        cap_mb, user_override = resolve_vram_cap_mb()
    else:
        cap_mb = max(
            AUTO_VRAM_GUARD_MIN_CAP_MB,
            min(AUTO_VRAM_GUARD_MAX_CAP_MB, int(AUTO_VRAM_GUARD_CAP_MB)),
        )
        user_override = False
    cap_gb = round(cap_mb / 1024.0, 3)

    estimate = estimate_dilation_peak_bytes(nl, ny, nx)
    free_bytes = 0
    try:
        if cp_mod is not None:
            device = cp_mod.cuda.Device()
            free_bytes = int(device.mem_info[0])
    except Exception:
        free_bytes = 0
    _AUTO_STATE["estimated_peak_bytes"] = estimate
    _AUTO_STATE["free_bytes"] = free_bytes
    _AUTO_STATE["cap_gb"] = cap_gb
    _AUTO_STATE["user_override"] = user_override

    if user_override:
        # User explicitly picked a 1-124 GB cap: honor it directly (user owns OOM risk).
        threshold = int(cap_mb) * 1024 * 1024
        pool_cap = max(AUTO_VRAM_GUARD_MIN_CAP_MB, min(AUTO_VRAM_GUARD_MAX_CAP_MB, int(cap_mb)))
    else:
        # Default safe guard for 8 GB cards: min(6144 MiB, free_bytes * fraction).
        threshold = int(free_bytes * AUTO_VRAM_GUARD_FRACTION)
        pool_cap = min(cap_mb, AUTO_VRAM_GUARD_DEFAULT_CAP_MB)
        if free_bytes > 0:
            pool_cap = min(pool_cap, int((free_bytes * AUTO_VRAM_GUARD_FRACTION) / (1024 * 1024)))
        pool_cap = max(256, pool_cap)
    _AUTO_STATE["pool_cap_mb"] = pool_cap

    if user_override and estimate > threshold:
        BATCH_CLONE_LIMIT = BATCH_CLONE_LIMIT or 1
        if str(os.environ.get("GPUROUTER_VRAM_DISTANCE_CAP_MB", "") or "").strip() == "":
            DISTANCE_CAP_MB = pool_cap
        else:
            DISTANCE_CAP_MB = DISTANCE_CAP_MB or pool_cap
        DILATE_CHUNK_BUDGET = DILATE_CHUNK_BUDGET or 1
        DILATE_STREAM_HOST = True
        TRIM_ENABLED = True
        _AUTO_STATE["triggered"] = True
        _AUTO_STATE["reason"] = "estimated_peak_above_user_cap"
    elif (not user_override) and free_bytes > 0 and estimate > threshold:
        BATCH_CLONE_LIMIT = BATCH_CLONE_LIMIT or 1
        DISTANCE_CAP_MB = DISTANCE_CAP_MB or pool_cap
        DILATE_CHUNK_BUDGET = DILATE_CHUNK_BUDGET or 1
        DILATE_STREAM_HOST = True
        TRIM_ENABLED = True
        _AUTO_STATE["triggered"] = True
        _AUTO_STATE["reason"] = "estimated_peak_above_free_fraction"
    else:
        _AUTO_STATE["triggered"] = False
        if user_override:
            _AUTO_STATE["reason"] = "within_user_cap"
        else:
            _AUTO_STATE["reason"] = "within_free_budget" if free_bytes > 0 else "device_query_unavailable"
    return auto_guard_state()


def reserve_arena(cp_mod: Any) -> int:
    """Allocate the fixed VRAM arena once (idempotent).  Returns reserved bytes."""
    global _RESERVED
    if not ARENA_ENABLED or cp_mod is None or _RESERVED:
        return 0
    try:
        # One contiguous block pins the reservation; the pool can reuse it as
        # free chunks after each trim.  uint8 keeps element arithmetic trivial.
        block = cp_mod.empty((ARENA_MB * 1024 * 1024,), dtype=cp_mod.uint8)
        _RESERVED.append(block)
        return ARENA_MB * 1024 * 1024
    except Exception:
        # VRAM too small / driver refusing: arena is best-effort, never fatal.
        return 0


def sample_pool(cp_mod: Any) -> tuple[int, int]:
    """Return (used_bytes, total_bytes) of the default CuPy pool, best effort."""
    global _PEAK_USED, _PEAK_TOTAL
    if cp_mod is None:
        return 0, 0
    try:
        pool = cp_mod.get_default_memory_pool()
        used, total = int(pool.used_bytes()), int(pool.total_bytes())
        _PEAK_USED = max(_PEAK_USED, used)
        _PEAK_TOTAL = max(_PEAK_TOTAL, total)
        return used, total
    except Exception:
        return 0, 0


def trim(cp_mod: Any) -> bool:
    """Free cached pool blocks at an iteration boundary.  Returns success."""
    global _TRIM_CALLS
    if not TRIM_ENABLED or cp_mod is None:
        return False
    try:
        cp_mod.get_default_memory_pool().free_all_blocks()
        _TRIM_CALLS += 1
        return True
    except Exception:
        return False


def cap_pool(cp_mod: Any, cap_mb: int) -> bool:
    """Cap CuPy's default pool (best effort) to ``cap_mb`` MiB."""
    if cp_mod is None or cap_mb <= 0:
        return False
    try:
        cp_mod.get_default_memory_pool().set_limit(int(cap_mb) * 1024 * 1024)
        return True
    except Exception:
        return False


def stats() -> dict:
    return {
        "arena_enabled": ARENA_ENABLED,
        "arena_mb": ARENA_MB,
        "arena_reserved_bytes": sum(int(getattr(b, "nbytes", 0)) for b in _RESERVED),
        "trim_enabled": TRIM_ENABLED,
        "trim_calls": _TRIM_CALLS,
        "peak_pool_used_bytes": _PEAK_USED,
        "peak_pool_total_bytes": _PEAK_TOTAL,
        "auto_vram_guard": AUTO_VRAM_GUARD,
        "auto_vram_guard_cap_gb": AUTO_VRAM_GUARD_CAP_GB,
        "auto_vram_guard_min_gb": AUTO_VRAM_GUARD_MIN_GB,
        "auto_vram_guard_max_gb": AUTO_VRAM_GUARD_MAX_GB,
        "auto_vram_guard_cap_mb": AUTO_VRAM_GUARD_CAP_MB,
        "auto_vram_guard_max_cap_mb": AUTO_VRAM_GUARD_MAX_CAP_MB,
        "auto_vram_guard_state": dict(_AUTO_STATE),
    }


def dump_telemetry() -> None:
    """Write the final arena telemetry once, if a path was configured."""
    if not TELEMETRY_PATH:
        return
    try:
        with open(TELEMETRY_PATH, "w", encoding="utf-8") as fh:
            json.dump({"ts": time.time(), **stats()}, fh, indent=2)
    except Exception:
        pass
