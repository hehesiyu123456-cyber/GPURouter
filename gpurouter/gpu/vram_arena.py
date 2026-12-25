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
    ARENA_MB = max(256, int(os.environ.get("GPUROUTER_VRAM_ARENA_MB", "2048")))
except (TypeError, ValueError):
    ARENA_MB = 2048

TELEMETRY_PATH = os.environ.get("GPUROUTER_VRAM_TELEMETRY", "").strip()

_RESERVED: list = []
_PEAK_USED = 0
_PEAK_TOTAL = 0
_TRIM_CALLS = 0


def enabled() -> bool:
    return bool(ARENA_ENABLED or TRIM_ENABLED)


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


def stats() -> dict:
    return {
        "arena_enabled": ARENA_ENABLED,
        "arena_mb": ARENA_MB,
        "arena_reserved_bytes": sum(int(getattr(b, "nbytes", 0)) for b in _RESERVED),
        "trim_enabled": TRIM_ENABLED,
        "trim_calls": _TRIM_CALLS,
        "peak_pool_used_bytes": _PEAK_USED,
        "peak_pool_total_bytes": _PEAK_TOTAL,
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
