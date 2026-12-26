"""Stages 2 & 3 — 100% VRAM-Resident GPU PathFinder + Multi-Width (`C2` & `C3`).

Performance & Quality Architecture:
- All obstacle, demand, drill, and congestion history grids stay **100% resident in GPU VRAM**
  (`cp.int16` / `cp.float32`).
- Per-net self-halo subtraction & task demand updates touch only sparse `(ys_dev, xs_dev)`
  index arrays in VRAM (microseconds, zero full-grid PCIe transfers).
- Backtracking runs inside `backtrack_resident_kernel` in VRAM L2 cache, downloading
  only the path vertices (~2 KB) and immediately simplifying collinear runs via
  `simplify_polyline` (reducing 500-cell lattice walks to 2..6 clean segments).
"""
from __future__ import annotations

import collections
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import shapely
from shapely import contains_xy
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from ..core.constraints import ConstraintsSet, NetConstraint, POWER_LIKE_ROLES, normalize_role
from ..core.ir import BoardIR, RouteResult, TrackSeg, ViaInst
from ..core.license_guard import LicensePolicy
from ..core.plugin_bus import PluginBus
from ..drc.exact_drc import check_board_drc
from ..gpu.context import ComputeContext
from ..gpu.kernels import FusedWavefrontSolver, scatter_add_i16_roi
from ..gpu import vram_arena as _vram_arena
from .. import native as _native
from ..io.ses_io import simplify_polyline
from ._convergence_shadow import evaluate_shadow, shadow_enabled, snapshot_from_iter_record
from ._drc_local import wired_referee
from .batch_plan import plan_batches
from .fanout import FanoutPlan, TerminalAnchor
# pkgA: routing-time true width / author-rule hooks.  Every hook below is gated on
# GPUROUTER_TRUE_WIDTH=1 or GPUROUTER_AUTHOR_RULES=<rules.json>; both default OFF.
from . import human_route as _hr
# pkgB: the task-level cost overlay (GPUROUTER_HR_ORDER / GPUROUTER_HR_DIFF / GPUROUTER_HR_BUNDLE).
# Nothing here reads an environment variable at import; all four pkgB switches default OFF.
from . import human_overlay as _pb_hov
# pkgB: the pure package-B modules (decoupling / order, bus bundles).  Their entry functions
# are called only with the matching switch on.
from . import human_order as _ho
from . import human_diffpair as _hd
from . import human_bundle as _hb
# v2.0 战线 3: 化工厂管廊式全局总线主干走廊规划 (GPUROUTER_V2_CORRIDOR, default 0).
from . import human_corridor as _hc
from .manual_lock import compute_connected_pad_components, is_pair_covered_by_manual

# A1 · Shadow-only convergence telemetry.  C1–C4 in the design are CONTINUE
# conditions: "继续下一轮当且仅当 C1∧C2∧C3∧C4", therefore
#   should_stop_shadow = not(C1∧C2∧C3∧C4)   (above the C5 hard floor).
# This flag is RECORDING ONLY — it never feeds the production break/continue
# loop below.  Full polarity audit + 16-row truth table:
#   scratch/task_convergence_shadow_20261212/收敛判据极性修正_二次独立只读复核_20261212.md §2
#   scratch/task_convergence_shadow_20261212/收敛判据极性审计与修正_20261212.md §3
_SHADOW_TELEMETRY_KEY = "_shadow"

# P2 · Explicit opt-in fast PathFinder task-loop / expansion path.  Default 0:
# byte-for-byte the pre-existing behaviour.  When 1, provably-equivalent NumPy
# redundancies in the extra-clearance stamp merge are removed (see
# ExactStaticField._build_per_net_extra_stamps).  Locked files are untouched.
_FAST_PATHFINDER = os.environ.get("GPUROUTER_FAST_PATHFINDER", "0") == "1"

# P3-a · Explicit opt-in all-iterations batch routing.  Default 0.  Only when
# BOTH GPUROUTER_BATCH_ROUTE=1 and GPUROUTER_BATCH_ALL_ITERS=1 does the it==1
# gate lift; every later iteration first rips up its dirty tasks exactly as the
# serial path does, then routes them through the disjoint-ROI batch kernel with
# current sibling/via state.  Any unsafe batch falls back to the serial route.
_BATCH_ALL_ITERS = os.environ.get("GPUROUTER_BATCH_ALL_ITERS", "0") == "1"

# P3-b · Explicit opt-in tight ROI for batch planning.  Default 0: the batch
# margin stays at 100.0 mil, byte-for-byte the pre-existing behaviour.  When 1,
# ``batch_margin_mil`` is tightened to the value below (50.0 mil by default,
# overridable via GPUROUTER_BATCH_TIGHT_MARGIN_MIL) so that fewer tasks overlap
# / become singletons and more work enters the GPU batch kernel.  It is read
# only on the batched path and never changes the serial default path.
_TIGHT_ROI_ENABLED = os.environ.get("GPUROUTER_BATCH_TIGHT_ROI", "0") == "1"
try:
    _TIGHT_ROI_MARGIN_MIL = float(os.environ.get("GPUROUTER_BATCH_TIGHT_MARGIN_MIL", "50.0"))
except (TypeError, ValueError):
    _TIGHT_ROI_MARGIN_MIL = 50.0

# P3-d · Explicit opt-in per-task overlay routing.  Default 0: the three
# override-bearing task classes (Tier-1 strict-p2p sibling blocking,
# extra-clearance and role-repel foreign-halo stamps) stay ineligible for the
# GPU batch and keep the byte-for-byte serial path.  When 1 AND the master
# BATCH_ROUTE switch is 1, those tasks may enter the disjoint-ROI batch kernel
# with their overrides reproduced as ROI-confined apply/undo deltas.  The
# layer-penalty override is reproduced by grouping kernel launches by penalty
# profile, so no CUDA kernel / batch planner change is required.
_P3D_OVERLAY_ENABLED = os.environ.get("GPUROUTER_P3D_OVERLAY", "0") == "1"

# retryfix (2026-12-20) · Explicit opt-in endgame retry switch.  Default 0:
# byte-for-byte the pre-existing behaviour.  When 1, three endgame repairs
# activate -- every one of them is ADDITIVE ONLY (a failure leaves the task
# honestly empty; no forced short, no already-routed task is touched):
#   (1) after the negotiation loop and BEFORE the S6-2 push, every task that
#       was routed at some point but ended empty gets ONE clean retry at a
#       gentle p_fac with the hotspot ``history_dev`` penalties around it
#       saved and restored (M4 202: task 147 was routed in rounds 1-2, torn
#       down by the round-3 serial reroute, and never given another chance);
#   (2) in legalisation, a task whose two strict re-routes both fail AFTER it
#       was wired before the rip-up gets the S6-2 push once, and the S6-2 push
#       itself stops after ``_RETRY_SHOVE_DRY_LIMIT`` consecutive
#       zero-recovery attempts instead of ripping up to ``max_shoves`` windows
#       for nothing (M4 202 pkgB all-on arm: attempted 10, recovered 0,
#       blockers_ripped 29);
#   (3) ``human_route.TierContext.worn_out`` retires only tasks ABOVE the base
#       width tier, so a base-tier task can no longer count a no-op width
#       assignment into ``skeleton_fallback`` / ``fallback_conflict``.
# Read at import like ``_FAST_PATHFINDER`` / ``_P3D_OVERLAY_ENABLED`` above;
# ``human_route`` re-reads the same variable per call through its
# ``retry_ripped_enabled()`` helper, so the two modules always agree.
_RETRY_RIPPED_ENABLED = os.environ.get("GPUROUTER_RETRY_RIPPED", "0") == "1"
#: consecutive S6-2 attempts without a single recovery after which the push
#: stops ripping neighbouring copper.
_RETRY_SHOVE_DRY_LIMIT = 4
#: gentle p_fac for the clean final retry.  The rounds end near p_fac 300 and
#: the S6-2 push uses 120; the retry runs against the FULL demand of a
#: finished board with strict hard-block semantics, so it stays well below the
#: shove's value -- strong enough to escape a stale hotspot penalty, weak
#: enough not to tunnel through congestion.
_RETRY_P_FAC = 60.0

#: Largest histogram (in cells) the linear dedup may allocate before falling
#: back to the reference np.unique branch (see
#: ``_dedup_sum_lin_numpy_pair``).  Real boards sit far below it (the full M4
#: grid is ~6.6M cells); a synthetic key space approaching 2**31 takes the
#: exact reference branch instead of a 16 GB histogram.
_DEDUP_HISTOGRAM_CELL_BUDGET = 4_000_000


def _dedup_sum_lin_numpy_pair(
    lin_all: np.ndarray, cnt_all: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Patch A · linear-time byte-for-byte replacement for the per-net
    extra-clearance stamp merge

        uniq, inv = np.unique(lin_all, return_inverse=True)
        summed = np.bincount(inv, weights=cnt_all).astype(np.int16)
        return (uniq // nx).astype(np.int32), (uniq % nx).astype(np.int32), summed

    (ExactStaticField._build_per_net_extra_stamps).  Returns ``(uniq, summed)``
    so both call sites keep their original ``(uniq // self.nx)`` /
    ``(uniq % self.nx)`` downstream lines untouched.  The np.unique path sorts every element of ``lin_all``
    (several million int64 per sensitive net on M4) only to discover a set of
    distinct keys that already fits in a ``ny*nx``-sized histogram.  The
    histogram path is O(n) in ``bincount`` plus O(grid) in two array scans and
    produces, element for element and in the same order, the same two arrays:

    1. Key set & order.  ``seen[lin_all] = True`` marks exactly the distinct
       keys; ``np.flatnonzero`` enumerates them in ascending key order.
       ``np.unique`` returns exactly the sorted distinct keys.  Equal.
    2. Per-key sums.  ``np.bincount(lin_all, weights=cnt_all)`` accumulates
       ``cnt_all[i]`` into the bin of key ``lin_all[i]`` for ``i = 0..n-1`` in
       input order.  The old path's ``np.bincount(inv, weights=cnt_all)``
       accumulates the same ``cnt_all[i]`` into the same key's bin in the same
       input order, so every bin holds a bitwise-identical float64 sum.
       (``inv`` is only ever used as the bincount argument.)
    3. int16 truncation.  Both paths apply ``.astype(np.int16)`` to the same
       float64 values (NumPy's float->int cast truncates toward zero); equal.
    4. ys/xs.  The untouched call-site lines floor-divide / modulo the same
       int64 keys by the caller's ``nx`` and cast to int32; equal.  ``uniq``
       here is int64 from ``np.flatnonzero`` exactly as it is int64 from
       ``np.unique``.

    ``seen`` is kept as the key-set oracle (rather than ``sums > 0``) so the
    mapping stays exact for ANY weights, even a hypothetical zero-count entry
    that ``np.unique`` would still report; the real inputs are rasterised
    per-cell hit counts, i.e. always >= 1.

    Preconditions shared with the replaced code: keys are non-negative int64
    (``lin = y * nx + xs`` with y, xs >= 0) and ``lin_all`` is 1-D.  An empty
    input reproduces the empty output of the np.unique path.
    """
    if lin_all.size == 0:
        # np.unique([]) -> empty int64; np.bincount(empty, weights=empty) -> empty
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int16),
        )
    mx = int(lin_all.max())
    if mx + 1 > max(4 * lin_all.size, _DEDUP_HISTOGRAM_CELL_BUDGET):
        # Pathologically sparse key space (the histogram would dwarf the data,
        # e.g. synthetic keys approaching 2**31): fall back to the reference
        # implementation itself, so equivalence holds by construction and
        # memory stays O(n) instead of O(max_key).
        uniq, inv = np.unique(lin_all, return_inverse=True)
        return uniq, np.bincount(inv, weights=cnt_all).astype(np.int16)
    sums = np.bincount(lin_all, weights=cnt_all)      # ascending-key float64 histogram
    seen = np.zeros(sums.shape[0], dtype=bool)
    seen[lin_all] = True
    uniq = np.flatnonzero(seen)                       # int64, ascending == np.unique order
    summed = sums[uniq].astype(np.int16)
    return uniq, summed


def _p3d_overlay_effective(batch_route_enabled: bool) -> bool:
    """True only when BOTH BATCH_ROUTE and the P3-d overlay gate are on."""
    return bool(batch_route_enabled and _P3D_OVERLAY_ENABLED)

# P3-b · Stagnation-guard threshold.  The default OFF path keeps the historical
# single-round guard (``>= 1``).  Only when ``GPUROUTER_BATCH_ALL_ITERS=1`` is
# the guard relaxed to require this many consecutive sub-8% rounds before
# breaking, avoiding the false convergence observed with the batch conflict
# trajectory (4.3% drop at iter1->iter2 was mistaken for stagnation).
_BATCH_STAGNANT_ROUNDS_LIMIT = 2


def _should_break_stagnation(
    stagnant_rounds: int,
    prev_conflicts: int,
    cur_conflicts: int,
    batch_all_iters: bool,
) -> bool:
    """Pure decision helper for the negotiation-loop stagnation guard.

    The threshold is ``1`` on the default path (byte-for-byte the historical
    behaviour) and ``_BATCH_STAGNANT_ROUNDS_LIMIT`` only when the caller is in
    the all-iterations batch mode.  ``stagnant_rounds`` is the count of
    consecutive rounds whose conflict reduction was below 8%; a round with
    ``prev_conflicts <= 0`` is never counted.
    """
    limit = _BATCH_STAGNANT_ROUNDS_LIMIT if batch_all_iters else 1
    return stagnant_rounds >= limit


def _batch_all_iters_effective(batch_route_enabled: bool) -> bool:
    """P3-d gate hardening: the all-iters guard relaxation is INERT unless
    ``GPUROUTER_BATCH_ROUTE=1``.  With batch routing off the pure serial path
    keeps the single-round stagnation guard regardless of the other flag.
    """
    return bool(batch_route_enabled and _BATCH_ALL_ITERS)


def _tight_roi_effective(batch_route_enabled: bool) -> bool:
    """P3-d gate hardening: the tight-ROI gate is INERT unless
    ``GPUROUTER_BATCH_ROUTE=1``.  With batch routing off the margin stays the
    literal 100.0 mil and the ROI boundary fix never runs.
    """
    return bool(batch_route_enabled and _TIGHT_ROI_ENABLED)


# Patch C · keep the routing thread on performance cores.
# Windows 11 schedules normal-priority single threads onto E-cores of hybrid
# CPUs, which slows the single-threaded routing main loop 2.0-2.6x.  For the
# duration of ``run_pathfinder_routing`` the CALLING thread is pinned to the
# P-core logical processors; the previous affinity mask is restored on exit.
# The pin fires ONLY when every gate agrees:
#   (a) the platform is Windows;
#   (b) the CPU model is on a small hybrid whitelist (model numbers verified
#       against Intel Family 6 hybrid parts);
#   (c) Windows itself reports an EfficiencyClass split
#       (GetLogicalProcessorInformationEx) -- on uniform parts every class is
#       0 and nothing happens;
#   (d) the shape is sane: >= 4 P-core LPs, strictly fewer than the total,
#       single processor group, and the per-core LP counts add up to
#       os.cpu_count().
# Anything ambiguous -> no pin.  GPUROUTER_PERFCORE_PIN=0 disables the pin
# without touching any other behaviour.  Scheduling changes CANNOT change the
# routing result; only wall-clock time is affected.
_HYBRID_CPU_MODELS = frozenset({
    (6, 151),  # Intel Alder Lake mobile / 65 W desktop (i7-12700, i7-1270P...)
    (6, 154),  # Intel Alder Lake-S 125 W (i5-12600K / i7-12700K/KF / i9-12900K/KS)
    (6, 183),  # Intel Raptor Lake-S (i5-13600K / i7-13700(K) / i9-13900K/KS)
    (6, 186),  # Intel Raptor Lake-H mobile
})
_PERFCORE_MIN_P_LPS = 4
_PERFCORE_TLS = threading.local()
_PERFCORE_PLAN: Optional[List[int]] = None
_PERFCORE_PLANNED = False


def _parse_cpu_family_model(processor_str: str) -> Optional[Tuple[int, int]]:
    """(family, model) from a ``platform.processor()`` string, else None."""
    import re
    m = re.search(r"Family\s+(\d+)\s+Model\s+(\d+)", processor_str or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def _hybrid_perf_lps(
    records: Sequence[Tuple[int, int, int]],
    family_model: Optional[Tuple[int, int]],
    expected_total: Optional[int] = None,
) -> Optional[List[int]]:
    """Pure decision core of Patch C.

    ``records`` = one tuple per processor core: (EfficiencyClass, group affinity
    mask, group number).  ``expected_total`` is the cross-check against
    ``os.cpu_count()`` (None skips it).  Returns the sorted P-core logical
    processor numbers, or None when any gate fails (callers must then NOT pin).
    """
    if family_model not in _HYBRID_CPU_MODELS or not records:
        return None
    total_lps = 0
    max_class = 0
    for eff_class, mask, group in records:
        if int(group) != 0:
            # Multi-group systems scope thread affinity masks per group; the
            # flat LP numbering below would be wrong.  Do nothing instead.
            return None
        total_lps += bin(int(mask)).count("1")
        max_class = max(max_class, int(eff_class))
    if max_class == 0:
        return None                    # uniform part: Windows sees no split
    if expected_total is not None and total_lps != int(expected_total):
        return None                    # records did not cover the machine
    perf_lps: List[int] = []
    for eff_class, mask, _group in records:
        if int(eff_class) != max_class:
            continue
        m = int(mask)
        lp = 0
        while m:
            if m & 1:
                perf_lps.append(lp)
            m >>= 1
            lp += 1
    perf_lps.sort()
    if len(perf_lps) < _PERFCORE_MIN_P_LPS or len(perf_lps) >= total_lps:
        return None
    return perf_lps


def _win_core_efficiency_records() -> List[Tuple[int, int, int]]:
    """(EfficiencyClass, group_mask, group) per processor core, Windows only.

    Walks the ``GetLogicalProcessorInformationEx(RelationProcessorCore)`` record
    array manually: each record is ``{Relationship u32, Size u32, ...}`` with
    ``Flags`` at +8, ``EfficiencyClass`` at +9, and a single 16-byte
    ``GROUP_AFFINITY`` (mask u64 + group u16) as the record's last 16 bytes --
    which holds both the classic 40-byte and the newer 48-byte record layouts.
    Returns [] on ANY failure so callers treat it as "cannot detect" and do not
    pin.
    """
    import ctypes
    import struct as _struct
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_size_t) != 8:
        return []                      # x64 Windows only; guards the u64 reads
    RelationProcessorCore = 0
    records: List[Tuple[int, int, int]] = []
    try:
        k32 = ctypes.windll.kernel32
        glpie = k32.GetLogicalProcessorInformationEx
        glpie.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        glpie.restype = ctypes.c_int
        need = ctypes.c_uint32(0)
        if glpie(RelationProcessorCore, None, ctypes.byref(need)):
            return records             # no records at all: nothing to do
        if need.value < 24:
            return records
        buf = ctypes.create_string_buffer(int(need.value))
        if not glpie(RelationProcessorCore, buf, ctypes.byref(need)):
            return records
        raw = bytes(bytearray(buf))[: int(need.value)]
        offset = 0
        while offset + 24 <= len(raw):
            relationship, size = _struct.unpack_from("<II", raw, offset)
            if size < 24 or offset + size > len(raw):
                break                  # corrupt/truncated: keep what we have
            if relationship == RelationProcessorCore:
                eff_class = raw[offset + 9]
                ga = offset + size - 16            # trailing GROUP_AFFINITY
                mask, = _struct.unpack_from("<Q", raw, ga)
                group, = _struct.unpack_from("<H", raw, ga + 8)
                records.append((int(eff_class), int(mask), int(group)))
            offset += size
    except Exception:
        return []
    return records


def _perf_core_plan() -> Optional[List[int]]:
    """Detect (once per process) the P-core LP set; None = do not pin."""
    global _PERFCORE_PLAN, _PERFCORE_PLANNED
    if not _PERFCORE_PLANNED:
        _PERFCORE_PLANNED = True
        plan: Optional[List[int]] = None
        try:
            import platform
            family_model = _parse_cpu_family_model(platform.processor())
            plan = _hybrid_perf_lps(
                _win_core_efficiency_records(), family_model, expected_total=os.cpu_count(),
            )
        except Exception:
            plan = None
        _PERFCORE_PLAN = plan
    return _PERFCORE_PLAN


def _perf_core_noop_restore() -> None:
    """Nested-pin sentinel: the outermost call owns set and restore.

    It still unwinds the TLS depth so the outermost restore fires exactly once.
    """
    d = getattr(_PERFCORE_TLS, "depth", 1)
    _PERFCORE_TLS.depth = max(0, d - 1)


def _pin_current_thread_to_performance_cores() -> Optional[Any]:
    """Pin the CALLING thread to the performance-core logical processors.

    Returns a zero-argument restore callable that must be invoked on the same
    thread, or None when the machine is not a reliably-detected hybrid (or the
    pin failed / is disabled) -- in which case nothing was changed.
    """
    if os.environ.get("GPUROUTER_PERFCORE_PIN", "1") != "1":
        return None
    lps = _perf_core_plan()
    if not lps:
        return None
    depth = getattr(_PERFCORE_TLS, "depth", 0)
    _PERFCORE_TLS.depth = depth + 1
    if depth > 0:
        return _perf_core_noop_restore          # an outer call already pinned
    mask = 0
    for lp in lps:
        mask |= 1 << int(lp)
    prev = 0
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        set_aff = k32.SetThreadAffinityMask
        set_aff.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        set_aff.restype = ctypes.c_size_t
        get_cur = k32.GetCurrentThread
        get_cur.restype = ctypes.c_void_p
        prev = int(set_aff(get_cur(), ctypes.c_size_t(mask)))
    except Exception:
        prev = 0
    if not prev:
        _PERFCORE_TLS.depth = depth             # nothing changed; undo bookkeeping
        return None

    def _restore_previous_affinity() -> None:
        d = getattr(_PERFCORE_TLS, "depth", 1)
        _PERFCORE_TLS.depth = d - 1
        if d == 1:
            try:
                import ctypes
                k32 = ctypes.windll.kernel32
                set_aff = k32.SetThreadAffinityMask
                set_aff.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                set_aff.restype = ctypes.c_size_t
                get_cur = k32.GetCurrentThread
                get_cur.restype = ctypes.c_void_p
                set_aff(get_cur(), ctypes.c_size_t(prev))
            except Exception:
                pass                              # restore best-effort, never raise

    return _restore_previous_affinity


def _expand_cell_roi_to_anchors(
    roi: Tuple[int, int, int, int],
    sgx: int, sgy: int, dgx: int, dgy: int,
) -> Tuple[int, int, int, int]:
    """P3-b roi_fallback boundary fix: grow a cell ROI to include both terminals.

    ``_mil_roi_to_cell_roi`` rounds inward (ceil on min, floor on max) to keep
    strictly-disjoint mil ROIs cell-disjoint.  With a tightened margin that
    inward rounding can push a terminal's own grid cell just outside the ROI,
    causing the task to be rejected as a roi_fallback.  Clamping the ROI outward
    to cover both anchor cells recovers such tasks without affecting any task
    whose anchors were already inside (the normal case).  Pure function so the
    boundary is unit-testable in isolation.
    """
    rx0, ry0, rx1, ry1 = roi
    return (
        min(rx0, min(sgx, dgx)),
        min(ry0, min(sgy, dgy)),
        max(rx1, max(sgx, dgx)),
        max(ry1, max(sgy, dgy)),
    )


def _format_iter_line(board_name: str, it: int, rerouted: int, conflicts: int,
                      unrouted: int, sec: Any,
                      shadow: Optional[Dict[str, Any]] = None) -> str:
    """Render the per-iteration stderr diagnostic (A1 suffix is gate-controlled).

    With ``shadow=None`` this is byte-for-byte the pre-A1 line, so the UI
    server's ``_ITER_LINE_RE`` scrape and every existing log consumer keep
    working unchanged.  The optional suffix is pure telemetry text.
    """
    shadow_suffix = (
        f" shadow={shadow['status']}/{shadow['should_stop_shadow']}"
        if shadow is not None else ""
    )
    return (
        f"  [{board_name} iter {it:02d}] rerouted={rerouted:3d} -> "
        f"conflicts={conflicts:3d}, unrouted={unrouted:3d} "
        f"({sec}s){shadow_suffix}"
    )


def _shadow_record_for_iter(it_rec: Dict[str, Any],
                            prev_it_rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Build the A1 shadow telemetry field for one recorded iteration.

    Returns ``None`` when the ``GPUROUTER_CONVERGENCE_SHADOW`` gate is off, so
    gate-OFF output is byte-for-byte identical to the pre-A1 output.  When on,
    this is O(1): it reuses the already-computed ``iter``/``conflicts``/
    ``unrouted`` counters through ``snapshot_from_iter_record`` and appends
    nothing to the routing decisions.  ``completion`` and
    ``high_priority_rescuable`` are not per-iteration engine outputs; they stay
    ``None`` and the shadow verdict is honestly ``unknown`` for those anchors
    rather than guessed.  No new DRC / geometry / GPU work is performed.
    """
    if not shadow_enabled():
        return None
    snapshot = snapshot_from_iter_record(it_rec, prev_it_rec)
    verdict = evaluate_shadow(snapshot)
    return {
        "status": verdict["status"],
        "reason": verdict["reason"],
        "should_stop_shadow": verdict["should_stop_shadow"],
        "conditions": verdict["conditions"],
        "unknown_fields": verdict["unknown_fields"],
    }

#: Radius around a Tier-1 task's own two terminals that stays open while the
#: rest of the same net's routed copper is hard-blocked (point-to-point rule).
P2P_ESCAPE_RADIUS_MIL = 60.0

#: Ordinary digital nets pay this multiple of `via_cost` for a layer change.
try:
    SIGNAL_VIA_COST_FACTOR = max(0.1, float(os.environ.get("GPUROUTER_SIGNAL_VIA_COST_FACTOR", "1.0")))
except (TypeError, ValueError):
    SIGNAL_VIA_COST_FACTOR = 1.0


class RoutingCancelled(Exception):
    """Raised at a round boundary when the caller requests a cooperative stop.

    The engine catches nothing here: the outer UI worker owns the job state and
    decides how to finish without a half-written SES.  Offline runs pass no
    progress object with ``should_stop`` and never see this exception.
    """


@dataclass
class ConnTask:
    conn_id: int
    net: str
    pad_a: int
    pad_b: int
    priority: int
    neck_w: float
    target_w: float
    span_mil: float
    tracks: List[TrackSeg] = field(default_factory=list)
    vias: List[ViaInst] = field(default_factory=list)
    halo_dev: List[Tuple[int, Any, Any]] = field(default_factory=list)
    via_halo_dev: Optional[Tuple[Any, Any]] = None
    drill_dev: Optional[Tuple[Any, Any]] = None
    tree_nodes: List[Tuple[int, int, int]] = field(default_factory=list)
    conflict_hits: int = 0
    halo_version: int = 0  # bumped whenever halo_dev is recomputed


class ExactStaticField:
    """Exact Shapely-rasterized static clearance grids uploaded once to GPU VRAM."""

    def __init__(self, board: BoardIR, fanout: FanoutPlan, ctx: ComputeContext, pitch_mil: float) -> None:
        self.board = board
        self.fanout = fanout
        self.ctx = ctx
        self.pitch = float(pitch_mil)
        x0, y0, x1, y1 = board.bounds
        self.ox = math.floor(x0)
        self.oy = math.floor(y0)
        self.nx = int(math.ceil((x1 - self.ox) / self.pitch)) + 1
        self.ny = int(math.ceil((y1 - self.oy) / self.pitch)) + 1
        self.nl = board.num_layers

        self.static_neck_cpu = np.zeros((self.nl, self.ny, self.nx), dtype=np.int16)
        self.static_wide_cpu = np.zeros((self.nl, self.ny, self.nx), dtype=np.int16)
        self.static_via_cpu = np.zeros((self.ny, self.nx), dtype=np.int16)
        self.hard_perm_cpu = np.zeros((self.nl, self.ny, self.nx), dtype=np.uint8)
        self.hard_hole_cpu = np.zeros((self.ny, self.nx), dtype=np.uint8)

        # Device-resident copies & sparse index lists
        self.static_neck_dev = None
        self.static_wide_dev = None
        self.static_via_dev = None
        self.hard_perm_dev = None
        self.hard_hole_dev = None

        self.net_neck_stamps_dev: Dict[str, List[Tuple[int, Any, Any]]] = collections.defaultdict(list)
        self.net_via_stamps_dev: Dict[str, List[Tuple[Any, Any]]] = collections.defaultdict(list)
        # Per-net EXTRA obstacle halos (customer `extra_clearance_mil` and
        # `repel_from_roles`). Added only while that net is being routed and
        # removed on context close, so they tighten that net alone.
        self.net_extra_neck_stamps_dev: Dict[str, List[Tuple[int, Any, Any, Any]]] = collections.defaultdict(list)
        self.net_extra_via_stamps_dev: Dict[str, List[Tuple[Any, Any, Any]]] = collections.defaultdict(list)
        # Patch B · lazy residency.  The MERGED per-net extra-clearance stamps
        # live here as plain NumPy masters; ``*_dev`` above is only populated
        # while that net is the open routing context (see
        # ``ensure_extra_stamps_dev`` / ``release_extra_stamps_dev``).  On M4
        # only 7 of 154 sensitive nets ever route, so 147 host-side copies
        # never pay for VRAM.
        self.net_extra_neck_stamps_cpu: Dict[str, List[Tuple[int, Any, Any, Any]]] = collections.defaultdict(list)
        self.net_extra_via_stamps_cpu: Dict[str, List[Tuple[Any, Any, Any]]] = collections.defaultdict(list)
        self._extra_stamps_uploaded: Set[str] = set()
        self.extra_stamp_lazy_stats: Dict[str, Any] = {
            "sensitive_nets": 0, "uploads": 0, "releases": 0, "upload_sec": 0.0}
        self.net_fanout_via_xys: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)

    def xy_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(round((x - self.ox) / self.pitch))
        gy = int(round((y - self.oy) / self.pitch))
        return max(0, min(self.nx - 1, gx)), max(0, min(self.ny - 1, gy))

    def grid_to_xy(self, gx: int, gy: int) -> Tuple[float, float]:
        return self.ox + gx * self.pitch, self.oy + gy * self.pitch

    def rasterize_polygon_indices(self, poly: BaseGeometry) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        minx, miny, maxx, maxy = poly.bounds
        gx0 = max(0, int(math.floor((minx - self.ox) / self.pitch)))
        gy0 = max(0, int(math.floor((miny - self.oy) / self.pitch)))
        gx1 = min(self.nx - 1, int(math.ceil((maxx - self.ox) / self.pitch)))
        gy1 = min(self.ny - 1, int(math.ceil((maxy - self.oy) / self.pitch)))
        if gx1 < gx0 or gy1 < gy0:
            return None
        xs = self.ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * self.pitch
        ys = self.oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * self.pitch
        # Shapely broadcasts; avoid materialising two full 2-D meshgrid arrays
        # (this helper is called >12k times on M4).  The byte-for-byte mask is
        # identical because broadcasting yields the same (y, x) coordinate
        # pairs in the same C order as np.meshgrid.
        mask = contains_xy(poly, xs[None, :], ys[:, None])
        ly, lx = np.nonzero(mask)
        if len(ly) == 0:
            return None
        return (ly + gy0).astype(np.int32), (lx + gx0).astype(np.int32)

    def rasterize_disk_indices(
        self, cx: float, cy: float, radius: float
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Vectorised grid indices inside a disk (no GEOS buffer / contains_xy).

        Shapely's ``Point.buffer(r, quad_segs=n)`` is an *inscribed* polygon;
        using the Euclidean disk here is a strict superset of that polygon, so
        every cell blocked before stays blocked. The conservative difference is
        at most the sagitta (0.25 * pitch) and cannot create a clearance error.
        """
        if radius <= 0.0:
            return None
        gx0 = max(0, int(math.floor((cx - radius - self.ox) / self.pitch)))
        gy0 = max(0, int(math.floor((cy - radius - self.oy) / self.pitch)))
        gx1 = min(self.nx - 1, int(math.ceil((cx + radius - self.ox) / self.pitch)))
        gy1 = min(self.ny - 1, int(math.ceil((cy + radius - self.oy) / self.pitch)))
        if gx1 < gx0 or gy1 < gy0:
            return None
        # P1-C (opt-in): exact per-cell native disk rasterisation. Falls back to
        # the original NumPy broadcast path whenever the DLL is unavailable.
        native_hit = _native.disk_indices_native(
            cx, cy, radius, self.ox, self.oy, self.pitch, self.nx, self.ny,
        )
        if native_hit is not None:
            if native_hit[0].size == 0:
                return None
            return native_hit
        xs = self.ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * self.pitch
        ys = self.oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * self.pitch
        # Broadcast instead of materialising two full 2-D meshgrids.
        dx = xs[None, :] - cx
        dy = ys[:, None] - cy
        ly, lx = np.nonzero(dx * dx + dy * dy <= radius * radius)
        if len(ly) == 0:
            return None
        return (ly + gy0).astype(np.int32), (lx + gx0).astype(np.int32)

    def rasterize_polyline_indices(
        self, pts: Sequence[Tuple[float, float]], radius: float
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Vectorised capsule rasterisation of a polyline thicked by ``radius``.

        Replaces ``LineString(pts).buffer(radius)`` + ``contains_xy`` in the hot
        per-task halo path. The exact capsule is again a conservative superset
        of Shapely's inscribed buffer polygon.
        """
        if radius <= 0.0 or not pts:
            return None
        if len(pts) == 1:
            return self.rasterize_disk_indices(pts[0][0], pts[0][1], radius)
        # P2-B (opt-in): exact native capsule rasterisation.  byte-for-byte
        # identical to the NumPy broadcast path below; returns None -> fallback.
        native_poly = _native.polyline_indices_native(
            pts, radius, self.ox, self.oy, self.pitch, self.nx, self.ny,
        )
        if native_poly is not None:
            if native_poly[0].size == 0:
                return None
            return native_poly
        px = [float(p[0]) for p in pts]
        py = [float(p[1]) for p in pts]
        gx0 = max(0, int(math.floor((min(px) - radius - self.ox) / self.pitch)))
        gy0 = max(0, int(math.floor((min(py) - radius - self.oy) / self.pitch)))
        gx1 = min(self.nx - 1, int(math.ceil((max(px) + radius - self.ox) / self.pitch)))
        gy1 = min(self.ny - 1, int(math.ceil((max(py) + radius - self.oy) / self.pitch)))
        if gx1 < gx0 or gy1 < gy0:
            return None
        xs = self.ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * self.pitch
        ys = self.oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * self.pitch
        # Broadcast the x/y axes instead of allocating two full 2-D meshes;
        # the per-segment distance arithmetic below broadcasts to (H, W).
        xx = xs[None, :]
        yy = ys[:, None]
        best = np.full((ys.size, xs.size), np.inf, dtype=np.float64)
        r2 = radius * radius
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            vx, vy = bx - ax, by - ay
            dd = vx * vx + vy * vy
            if dd <= 0.0:
                d2 = (xx - ax) ** 2 + (yy - ay) ** 2
            else:
                t = ((xx - ax) * vx + (yy - ay) * vy) / dd
                np.clip(t, 0.0, 1.0, out=t)
                d2 = (xx - ax - t * vx) ** 2 + (yy - ay - t * vy) ** 2
            np.minimum(best, d2, out=best)
        ly, lx = np.nonzero(best <= r2)
        if len(ly) == 0:
            return None
        return (ly + gy0).astype(np.int32), (lx + gx0).astype(np.int32)

    def _build_per_net_extra_stamps(self, constraints: Any) -> None:
        """Stamp wider foreign-copper halos for nets carrying customer extra-clearance / role-repel rules."""
        extra_req: Dict[str, float] = {}
        getter = getattr(constraints, "repel_pairs", None)
        if callable(getter):
            for sensitive, _avoided, dist in getter():
                extra_req[str(sensitive)] = max(extra_req.get(str(sensitive), 0.0), float(dist))
        for net, nc in (getattr(constraints, "per_net", {}) or {}).items():
            extra = float(getattr(nc, "extra_clearance_mil", 0.0) or 0.0)
            if extra > 0.0:
                extra_req[str(net)] = max(extra_req.get(str(net), 0.0), extra)
        if not extra_req:
            return

        # The same pad / track geometry is re-buffered and re-rasterised for
        # EVERY sensitive net that repels it (dozens of nets on M3/M4). Cache
        # the deduplicated index vectors once per (geometry, distance) pair;
        # only the cheap per-net GPU append remains inside the loop below.
        prep_cache: Dict[Tuple[int, float], Optional[Tuple[Any, Any, Any]]] = {}

        def _prep(geom: BaseGeometry, extra: float) -> Optional[Tuple[Any, Any, Any]]:
            key = (id(geom), round(extra, 4))
            if key in prep_cache:
                return prep_cache[key]
            pad = geom.buffer(extra, quad_segs=8)
            idx = self.rasterize_polygon_indices(pad)
            result: Optional[Tuple[Any, Any, Any]]
            if idx is None:
                result = None
            else:
                lin = idx[0].astype(np.int64) * self.nx + idx[1]
                uniq, counts = np.unique(lin, return_counts=True)
                # Keep CPU index vectors here; they are merged per net below
                # and only the merged result is uploaded once to VRAM.
                result = (
                    (uniq // self.nx).astype(np.int32),
                    (uniq % self.nx).astype(np.int32),
                    counts.astype(np.int16),
                )
            prep_cache[key] = result
            return result

        def _store(net: str, geom: BaseGeometry, layers: Tuple[int, ...], extra: float) -> None:
            prepared = _prep(geom, extra)
            if prepared is None:
                return
            ys, xs, counts = prepared
            # Patch B: per-geometry stamps stay on the host; only the merged
            # result of the net that is actually routed gets uploaded.
            for li in layers:
                self.net_extra_neck_stamps_cpu[net].append((li, ys, xs, counts))
            self.net_extra_via_stamps_cpu[net].append((ys, xs, counts))

        # Build every derived geometry ONCE: constructing `Point(...).buffer`
        # or `seg.to_geom()` inside the per-net loop gave each object a fresh
        # id(), defeating the `prep_cache` above entirely.
        pad_drill_geoms = {
            p.pad_id: Point(p.x, p.y).buffer(p.drill_diameter * 0.5, quad_segs=10)
            for p in self.board.pads if p.drill_diameter > 0.0
        }
        fixed_and_fanout_tracks = list(self.board.fixed_tracks) + list(self.fanout.tracks)
        track_geoms = [(seg, seg.to_geom()) for seg in fixed_and_fanout_tracks]
        fixed_and_fanout_vias = list(self.board.fixed_vias) + list(self.fanout.vias)
        via_geoms = [
            (v, v.copper_geom(), Point(v.x, v.y).buffer(v.drill * 0.5, quad_segs=10))
            for v in fixed_and_fanout_vias
        ]
        all_layers_tuple = tuple(range(self.nl))

        for net, extra in extra_req.items():
            if extra <= 0.0:
                continue
            for p in self.board.pads:
                if p.net and p.net != net:
                    _store(net, p.shape_geom, p.layers, extra)
                    if p.drill_diameter > 0.0:
                        _store(net, pad_drill_geoms[p.pad_id], all_layers_tuple, extra)
            for seg, geom in track_geoms:
                if seg.net and seg.net != net:
                    _store(net, geom, (seg.layer,), extra)
            for v, copper_geom, drill_geom in via_geoms:
                if v.net and v.net != net:
                    end_l = self.nl - 1 if v.end_layer < 0 else v.end_layer
                    layers = tuple(range(min(v.start_layer, end_l), max(v.start_layer, end_l) + 1))
                    _store(net, copper_geom, layers, extra)
                    _store(net, drill_geom, all_layers_tuple, extra)

            # A net can own thousands of foreign-pad stamps; applying each one
            # separately in `_switch_open_net` launches thousands of tiny CuPy
            # scatters per net switch (the M3 first-round hotspot). Merge them
            # into ONE deduplicated scatter per (net, layer) with summed counts.
            xp = self.ctx.xp

            def _cpu(arr: Any) -> np.ndarray:
                getter = getattr(arr, "get", None)
                return np.asarray(getter() if callable(getter) else arr)

            neck_groups: Dict[int, Tuple[List[np.ndarray], List[np.ndarray]]] = collections.defaultdict(
                lambda: ([], [])
            )
            # P2 fast path: the same prepared (ys, xs) pair is appended for every
            # layer a via/pad spans; recomputing ``ys * nx + xs`` per layer is pure
            # redundancy.  Cache by array identity so the arithmetic runs once.
            _lin_by_arr: Dict[Tuple[int, int], np.ndarray] = {}
            # Patch B: merge reads the host-side masters and keeps the merged
            # result on the host as well (no xp.asarray upload in this loop).
            for li, ys_d, xs_d, cnts_d in self.net_extra_neck_stamps_cpu[net]:
                if _FAST_PATHFINDER:
                    ysa = _cpu(ys_d)
                    xsa = _cpu(xs_d)
                    ck = (id(ysa), id(xsa))
                    lin = _lin_by_arr.get(ck)
                    if lin is None:
                        lin = ysa.astype(np.int64) * self.nx + xsa
                        _lin_by_arr[ck] = lin
                    cnta = _cpu(cnts_d).astype(np.float64)
                else:
                    lin = _cpu(ys_d).astype(np.int64) * self.nx + _cpu(xs_d)
                    cnta = _cpu(cnts_d).astype(np.float64)
                neck_groups[li][0].append(lin)
                neck_groups[li][1].append(cnta)
            merged_neck: List[Tuple[int, Any, Any, Any]] = []
            for li, (lins, cnts) in neck_groups.items():
                lin_all = np.concatenate(lins)
                cnt_all = np.concatenate(cnts)
                # P1-C (opt-in): gcc -O3 native dedup+sum, bitwise equal to the
                # np.unique / bincount path; transparent NumPy fallback.
                native_pairs = _native.dedup_sum_i32f32(lin_all, cnt_all, self.nx)
                if native_pairs is not None:
                    nys, nxs, nsum = native_pairs
                    # Patch B: keep the native merge result on the host too.
                    merged_neck.append((li, nys, nxs, nsum))
                    continue
                # Patch A: linear-time merge, element-for-element equal to the
                # np.unique(..., return_inverse=True) + np.bincount code below.
                uniq, summed = _dedup_sum_lin_numpy_pair(lin_all, cnt_all)
                merged_neck.append((
                    li,
                    (uniq // self.nx).astype(np.int32),
                    (uniq % self.nx).astype(np.int32),
                    summed,
                ))
            # Patch B: the merged master stays on the host; the device copy is
            # made on first use (see ``ensure_extra_stamps_dev`` below).
            self.net_extra_neck_stamps_cpu[net] = merged_neck

            via_lins: List[np.ndarray] = []
            via_cnts: List[np.ndarray] = []
            # P2-B fast path: a via contributes the same (ys, xs) pair to the
            # via stamps once; cache the flattened id by identity so repeated
            # copper/drill stamps of the same via skip the recomputation.
            _via_lin_by_arr: Dict[Tuple[int, int], np.ndarray] = {}
            for ys_d, xs_d, cnts_d in self.net_extra_via_stamps_cpu[net]:
                if _FAST_PATHFINDER:
                    ysa = _cpu(ys_d)
                    xsa = _cpu(xs_d)
                    ck = (id(ysa), id(xsa))
                    lin = _via_lin_by_arr.get(ck)
                    if lin is None:
                        lin = ysa.astype(np.int64) * self.nx + xsa
                        _via_lin_by_arr[ck] = lin
                    cnta = _cpu(cnts_d).astype(np.float64)
                else:
                    lin = _cpu(ys_d).astype(np.int64) * self.nx + _cpu(xs_d)
                    cnta = _cpu(cnts_d).astype(np.float64)
                via_lins.append(lin)
                via_cnts.append(cnta)
            if via_lins:
                lin_all = np.concatenate(via_lins)
                cnt_all = np.concatenate(via_cnts)
                native_pairs = _native.dedup_sum_i32f32(lin_all, cnt_all, self.nx)
                if native_pairs is not None:
                    nys, nxs, nsum = native_pairs
                    # Patch B: host-side master only.
                    self.net_extra_via_stamps_cpu[net] = [(nys, nxs, nsum)]
                else:
                    # Patch A: linear-time merge, element-for-element equal to
                    # np.unique(..., return_inverse=True) + np.bincount.
                    uniq, summed = _dedup_sum_lin_numpy_pair(lin_all, cnt_all)
                    self.net_extra_via_stamps_cpu[net] = [(
                        (uniq // self.nx).astype(np.int32),
                        (uniq % self.nx).astype(np.int32),
                        summed,
                    )]
        # Patch B: the counters live on the field ONLY.  run_pathfinder_routing's
        # stats stay key-identical with the pre-patch implementation -- the
        # switches-off guard tests compare that dict verbatim.
        self.extra_stamp_lazy_stats["sensitive_nets"] = len(self.net_extra_neck_stamps_cpu)

    def ensure_extra_stamps_dev(self, net: str) -> None:
        """Patch B · upload this net's merged extra-clearance stamps on first use.

        Content-identical to what ``_build_per_net_extra_stamps`` used to upload
        eagerly for every sensitive net: the same host arrays go through the
        same ``xp.asarray``.  Called on net OPEN (before the tier mirror, whose
        ``_lazy_extra`` reads ``net_extra_neck_stamps_dev``) and before the
        P3-d ROI overlay applies the stamps; idempotent.
        """
        if net in self._extra_stamps_uploaded:
            return
        self._extra_stamps_uploaded.add(net)
        xp = self.ctx.xp
        t0 = time.perf_counter()
        self.net_extra_neck_stamps_dev[net] = [
            (li, xp.asarray(ys), xp.asarray(xs), xp.asarray(cnts))
            for li, ys, xs, cnts in self.net_extra_neck_stamps_cpu.get(net, ())
        ]
        self.net_extra_via_stamps_dev[net] = [
            (xp.asarray(ys), xp.asarray(xs), xp.asarray(cnts))
            for ys, xs, cnts in self.net_extra_via_stamps_cpu.get(net, ())
        ]
        self.extra_stamp_lazy_stats["uploads"] += 1
        self.extra_stamp_lazy_stats["upload_sec"] += time.perf_counter() - t0

    def release_extra_stamps_dev(self, net: str) -> None:
        """Patch B · drop this net's VRAM copies once its context is closed.

        The host-side master in ``*_cpu`` is untouched, so a later re-open of
        the net re-uploads byte-identical arrays.  This is what makes only the
        currently-open sensitive net resident instead of all of them.
        """
        if net not in self._extra_stamps_uploaded:
            return
        self._extra_stamps_uploaded.discard(net)
        self.net_extra_neck_stamps_dev.pop(net, None)
        self.net_extra_via_stamps_dev.pop(net, None)
        self.extra_stamp_lazy_stats["releases"] += 1

    def build(self, base_neck_w: float = 5.6, base_wide_w: float = 20.0, constraints: Any = None) -> "ExactStaticField":
        b = self.board
        r = b.rules
        all_layers = tuple(range(self.nl))
        sagitta = 0.25 * self.pitch

        safe_outline = b.outline.buffer(-(r.clearance_copper_edge + 0.5 * base_neck_w + sagitta))
        xs = self.ox + np.arange(self.nx, dtype=np.float64) * self.pitch
        ys = self.oy + np.arange(self.ny, dtype=np.float64) * self.pitch
        xx, yy = np.meshgrid(xs, ys)
        out_mask = ~contains_xy(safe_outline, xx, yy)
        for li in all_layers:
            self.hard_perm_cpu[li][out_mask] = 1
        self.hard_hole_cpu[out_mask] = 1

        neck_cpu_lists: Dict[Tuple[str, int], Tuple[List[np.ndarray], List[np.ndarray]]] = {}
        via_cpu_lists: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {}

        def _rec_neck(net: str, li: int, ys_a: np.ndarray, xs_a: np.ndarray) -> None:
            pair = neck_cpu_lists.setdefault((net, li), ([], []))
            pair[0].append(ys_a)
            pair[1].append(xs_a)

        def _rec_via(net: str, ys_a: np.ndarray, xs_a: np.ndarray) -> None:
            pair = via_cpu_lists.setdefault(net, ([], []))
            pair[0].append(ys_a)
            pair[1].append(xs_a)

        for ko in b.keepouts:
            idx_t = self.rasterize_polygon_indices(ko.geom.buffer(r.clearance_keepout + 0.5 * base_neck_w + sagitta, quad_segs=8))
            if idx_t is not None:
                for li in ko.layers:
                    if not ko.net:
                        self.hard_perm_cpu[li][idx_t] = 1
                    else:
                        self.static_neck_cpu[li][idx_t] += 1
                        _rec_neck(ko.net, li, idx_t[0], idx_t[1])
            idx_v = self.rasterize_polygon_indices(ko.geom.buffer(r.clearance_keepout + 0.5 * r.via_diameter_default + sagitta, quad_segs=8))
            if idx_v is not None and not ko.net:
                self.hard_hole_cpu[idx_v] = 1

        def _stamp_net_copper(geom: BaseGeometry, layers: Tuple[int, ...], net: str, clr_to_track: float) -> None:
            idx_n = self.rasterize_polygon_indices(geom.buffer(clr_to_track + 0.5 * base_neck_w + sagitta, quad_segs=8))
            if idx_n is not None:
                for li in layers:
                    if net:
                        self.static_neck_cpu[li][idx_n] += 1
                        _rec_neck(net, li, idx_n[0], idx_n[1])
                    else:
                        self.hard_perm_cpu[li][idx_n] = 1

            idx_w = self.rasterize_polygon_indices(geom.buffer(clr_to_track + 0.5 * base_wide_w + sagitta, quad_segs=8))
            if idx_w is not None:
                for li in layers:
                    self.static_wide_cpu[li][idx_w] += 1

            # ExactDRC audits a via twice: `Via to *` through the annular copper
            # ring and `Hole to *` through the drill barrel.  The barrel term can
            # be the stricter of the two on fine-pitch boards, so the via-blocking
            # halo must cover BOTH or a `Hole to Pad` escapes into the SES.
            # The copper term stays at the previous conservative `via_track` bound
            # so no existing placement becomes newly legal.
            via_halo = r.via_center_block_mil(r.clearance_via_track) + sagitta
            idx_v = self.rasterize_polygon_indices(geom.buffer(via_halo, quad_segs=8))
            if idx_v is not None:
                if net:
                    self.static_via_cpu[idx_v] += 1
                    _rec_via(net, idx_v[0], idx_v[1])
                else:
                    self.hard_hole_cpu[idx_v] = 1

        def _stamp_drill(x: float, y: float, drill_dia: float, net: str) -> None:
            dg = Point(x, y).buffer(drill_dia * 0.5, quad_segs=10)
            idx_hh = self.rasterize_polygon_indices(dg.buffer(r.clearance_hole_hole + 0.5 * r.via_drill_default + sagitta, quad_segs=10))
            if idx_hh is not None:
                self.hard_hole_cpu[idx_hh] = 1
            # `Hole to Via`: a foreign via's copper ring must also stay clear of
            # this barrel.  Without this stamp a new via could legally sit with
            # its ring grazing an existing hole.
            idx_hv = self.rasterize_polygon_indices(
                dg.buffer(r.via_center_block_from_drill_mil() + sagitta, quad_segs=10)
            )
            if idx_hv is not None:
                if net:
                    self.static_via_cpu[idx_hv] += 1
                    _rec_via(net, idx_hv[0], idx_hv[1])
                else:
                    self.hard_hole_cpu[idx_hv] = 1
            idx_ht = self.rasterize_polygon_indices(dg.buffer(r.clearance_hole_track + 0.5 * base_neck_w + sagitta, quad_segs=10))
            if idx_ht is not None:
                for li in all_layers:
                    if net:
                        self.static_neck_cpu[li][idx_ht] += 1
                        _rec_neck(net, li, idx_ht[0], idx_ht[1])
                    else:
                        self.hard_perm_cpu[li][idx_ht] = 1

        for p in b.pads:
            _stamp_net_copper(p.shape_geom, p.layers, p.net, r.clearance_pad_track)
            if p.drill_diameter > 0.0:
                _stamp_drill(p.x, p.y, p.drill_diameter, p.net)

        for seg in list(b.fixed_tracks) + list(self.fanout.tracks):
            _stamp_net_copper(seg.to_geom(), (seg.layer,), seg.net, r.clearance_track_track)
        for v in list(b.fixed_vias) + list(self.fanout.vias):
            end_l = self.nl - 1 if v.end_layer < 0 else v.end_layer
            vlayers = tuple(range(min(v.start_layer, end_l), max(v.start_layer, end_l) + 1))
            _stamp_net_copper(v.copper_geom(), vlayers, v.net, r.clearance_via_track)
            _stamp_drill(v.x, v.y, v.drill, v.net)
            if v.net:
                gx, gy = self.xy_to_grid(v.x, v.y)
                self.net_fanout_via_xys[v.net].append((gx, gy))

        if constraints is not None:
            self._build_per_net_extra_stamps(constraints)

        xp = self.ctx.xp
        self.static_neck_dev = xp.asarray(self.static_neck_cpu)
        self.static_wide_dev = xp.asarray(self.static_wide_cpu)
        self.static_via_dev = xp.asarray(self.static_via_cpu)
        self.hard_perm_dev = xp.asarray(self.hard_perm_cpu)
        self.hard_hole_dev = xp.asarray(self.hard_hole_cpu)

        # Merge per-(net, layer) stamps into single compact GPU index vectors (1 scatter op per net/layer!)
        for (net, li), (yl, xl) in neck_cpu_lists.items():
            ys_c = np.concatenate(yl)
            xs_c = np.concatenate(xl)
            # Note: use np.add.at / bincount-equivalent deduplication with counts so duplicate overlaps subtract accurately!
            lin = ys_c * self.nx + xs_c
            uniq_lin, counts = np.unique(lin, return_counts=True)
            u_y = (uniq_lin // self.nx).astype(np.int32)
            u_x = (uniq_lin % self.nx).astype(np.int32)
            self.net_neck_stamps_dev[net].append((li, xp.asarray(u_y), xp.asarray(u_x), xp.asarray(counts.astype(np.int16))))

        for net, (yl, xl) in via_cpu_lists.items():
            ys_c = np.concatenate(yl)
            xs_c = np.concatenate(xl)
            lin = ys_c * self.nx + xs_c
            uniq_lin, counts = np.unique(lin, return_counts=True)
            u_y = (uniq_lin // self.nx).astype(np.int32)
            u_x = (uniq_lin % self.nx).astype(np.int32)
            self.net_via_stamps_dev[net].append((xp.asarray(u_y), xp.asarray(u_x), xp.asarray(counts.astype(np.int16))))

        return self


def _flyby_edges_for_anchors(anchors: Sequence[TerminalAnchor]) -> List[Tuple[int, int]]:
    """Daisy-chain / fly-by topology for high-speed multi-pin nets.

    Pins are ordered along the board's dominant diagonal, then connected only
    to their immediate neighbours. No star node and no T-junction stub.
    """
    if len(anchors) < 2:
        return []
    xs = [a.x for a in anchors]
    ys = [a.y for a in anchors]
    span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
    if span_x >= span_y:
        order = sorted(range(len(anchors)), key=lambda i: anchors[i].x)
    else:
        order = sorted(range(len(anchors)), key=lambda i: anchors[i].y)
    return [(order[i], order[i + 1]) for i in range(len(order) - 1)]


def _mst_edges_for_anchors(anchors: Sequence[TerminalAnchor]) -> List[Tuple[int, int]]:
    n = len(anchors)
    if n < 2:
        return []
    used = [False] * n
    used[0] = True
    out: List[Tuple[int, int]] = []
    for _ in range(n - 1):
        best = None
        for i in range(n):
            if not used[i]:
                continue
            for j in range(n):
                if used[j]:
                    continue
                d = math.hypot(anchors[i].x - anchors[j].x, anchors[i].y - anchors[j].y)
                cand = (round(d, 4), anchors[i].pad_id, anchors[j].pad_id, i, j)
                if best is None or cand < best:
                    best = cand
        if best is None:
            break
        _, _, _, bi, bj = best
        used[bj] = True
        out.append((bi, bj))
    return out


def _lattice_path_to_primitives(
    net_name: str,
    gpath: Sequence[Tuple[int, int, int]],
    start_xy_exact: Optional[Tuple[float, float]],
    end_xy_exact: Tuple[float, float],
    sfield: ExactStaticField,
    width_mil: float,
    existing_via_xys: Set[Tuple[int, int]],
) -> Tuple[List[TrackSeg], List[ViaInst]]:
    """Convert `(layer, gx, gy)` path into collinear-simplified `TrackSeg`s + `ViaInst`s."""
    r = sfield.board.rules
    tracks: List[TrackSeg] = []
    vias: List[ViaInst] = []
    if not gpath:
        return tracks, vias

    cur_l, gx0, gy0 = gpath[0]
    first_xy = sfield.grid_to_xy(gx0, gy0)
    cur_pts: List[Tuple[float, float]] = []
    if start_xy_exact is not None:
        cur_pts.append(start_xy_exact)
        if math.hypot(first_xy[0] - start_xy_exact[0], first_xy[1] - start_xy_exact[1]) > 1e-4:
            cur_pts.append(first_xy)
    else:
        cur_pts.append(first_xy)

    for step_l, gx, gy in gpath[1:]:
        xy = sfield.grid_to_xy(gx, gy)
        if step_l != cur_l:
            simp = simplify_polyline(cur_pts)
            if len(simp) >= 2:
                tracks.append(TrackSeg(net=net_name, layer=cur_l, pts=simp, width=width_mil))
            if (gx, gy) not in existing_via_xys:
                vias.append(
                    ViaInst(
                        net=net_name,
                        x=xy[0],
                        y=xy[1],
                        diameter=r.via_diameter_default,
                        drill=r.via_drill_default,
                        start_layer=0,
                        end_layer=sfield.nl - 1,
                        padstack=r.via_padstack_default,
                    )
                )
            cur_l = step_l
            cur_pts = [xy]
        else:
            cur_pts.append(xy)

    if math.hypot(end_xy_exact[0] - cur_pts[-1][0], end_xy_exact[1] - cur_pts[-1][1]) > 1e-4:
        cur_pts.append(end_xy_exact)
    simp = simplify_polyline(cur_pts)
    if len(simp) >= 2:
        tracks.append(TrackSeg(net=net_name, layer=cur_l, pts=simp, width=width_mil))
    return tracks, vias


def detect_conflicting_task_ids(
    board: BoardIR,
    fanout: FanoutPlan,
    tasks: Sequence[ConnTask],
    static_cache: dict,
) -> Tuple[Set[int], List[Tuple[int, float, float]]]:
    """Fast `STRtree` exact conflict detector using prebuilt static spatial indices."""
    r = board.rules
    nl = board.num_layers
    bad_ids: Set[int] = set()
    hotspots: List[Tuple[int, float, float]] = []

    static_by_l = static_cache["by_l"]
    static_trees = static_cache["trees"]
    static_holes = static_cache["holes"]

    # Every task segment geometry is needed three times below; buffer them all
    # once with a single vectorised shapely call instead of 3x per-segment.
    all_task_segs = [seg for t in tasks for seg in t.tracks]
    seg_geom_by_id = {
        id(seg): g for seg, g in zip(all_task_segs, _batch_track_geoms(all_task_segs))
    }

    for li in range(nl):
        dyn_items: List[Tuple[int, str, str, BaseGeometry]] = []
        for t in tasks:
            for seg in t.tracks:
                if seg.layer == li:
                    dyn_items.append((t.conn_id, t.net, "track", seg_geom_by_id[id(seg)]))
            for v in t.vias:
                if v.spans_layer(li):
                    dyn_items.append((t.conn_id, t.net, "via", v.copper_geom()))
        if not dyn_items:
            continue

        d_geom_arr = np.empty(len(dyn_items), dtype=object)
        for k, it in enumerate(dyn_items):
            d_geom_arr[k] = it[3]
        d_exp = list(shapely.buffer(d_geom_arr, r.clearance_via_track * 0.55))
        dtree = STRtree(d_exp)
        dpairs = dtree.query(d_exp, predicate="intersects")
        for ia, ib in zip(dpairs[0], dpairs[1]):
            a, b = int(ia), int(ib)
            if a >= b:
                continue
            ta, na, ka, ga = dyn_items[a]
            tb, nb, kb, gb = dyn_items[b]
            if na == nb:
                continue
            req = r.clearance_track_track if (ka == "track" and kb == "track") else r.clearance_via_track
            if ga.distance(gb) + 0.05 < req:
                bad_ids.add(ta)
                bad_ids.add(tb)
                ca, cb = ga.centroid, gb.centroid
                hotspots.append((li, 0.5 * (ca.x + cb.x), 0.5 * (ca.y + cb.y)))

        stree = static_trees[li]
        s_list = static_by_l[li]
        if stree is not None:
            for tid, tnet, tkind, tgeom in dyn_items:
                for sidx in stree.query(tgeom, predicate="dwithin", distance=r.clearance_keepout + 0.5):
                    snet, skind, sgeom = s_list[int(sidx)]
                    if snet == tnet and skind != "keepout":
                        continue
                    req = r.clearance_keepout if skind == "keepout" else (r.clearance_pad_track if (skind == "pad" or tkind == "via" or skind == "via") else r.clearance_track_track)
                    if tgeom.distance(sgeom) + 0.05 < req:
                        bad_ids.add(tid)
                        c = tgeom.centroid
                        hotspots.append((li, c.x, c.y))

    dyn_holes: List[Tuple[int, str, BaseGeometry]] = [
        (t.conn_id, t.net, v.drill_geom()) for t in tasks for v in t.vias
    ]

    # `Hole to Pad` / `Hole to Track` against STATIC copper.  The static branch
    # above only compared task *copper* against static geometry, and the drill
    # branch below only compared against other drills, so a via barrel grazing a
    # foreign pad or track was invisible to the proxy and survived into the SES.
    for li in range(nl):
        stree = static_trees[li]
        s_list = static_by_l[li]
        if stree is None or not dyn_holes:
            continue
        for tid, tnet, dgeom in dyn_holes:
            for sidx in stree.query(dgeom, predicate="dwithin", distance=r.clearance_hole_track + 0.5):
                snet, skind, sgeom = s_list[int(sidx)]
                if skind == "keepout" or snet == tnet:
                    continue
                if dgeom.distance(sgeom) + 0.05 < r.clearance_hole_track:
                    bad_ids.add(tid)
                    c = dgeom.centroid
                    hotspots.append((li, c.x, c.y))
                    break

    all_h_geoms = [h[1] for h in static_holes] + [h[2] for h in dyn_holes]
    if all_h_geoms:
        htree = STRtree(all_h_geoms)
        n_stat = len(static_holes)
        for k_idx, (tid, tnet, dgeom) in enumerate(dyn_holes):
            self_idx = n_stat + k_idx
            for oidx_raw in htree.query(dgeom, predicate="dwithin", distance=r.clearance_hole_hole + 0.5):
                oidx = int(oidx_raw)
                if oidx == self_idx:
                    continue
                ogeom = all_h_geoms[oidx]
                if dgeom.centroid.distance(ogeom.centroid) < 0.05:
                    continue
                if dgeom.distance(ogeom) + 0.05 < r.clearance_hole_hole:
                    bad_ids.add(tid)
                    if oidx >= n_stat:
                        bad_ids.add(dyn_holes[oidx - n_stat][0])
                    c = dgeom.centroid
                    hotspots.append((0, c.x, c.y))

        for t in tasks:
            for seg in t.tracks:
                sg = seg_geom_by_id[id(seg)]
                for oidx_raw in htree.query(sg, predicate="dwithin", distance=r.clearance_hole_track + 0.5):
                    oidx = int(oidx_raw)
                    onet = static_holes[oidx][0] if oidx < n_stat else dyn_holes[oidx - n_stat][1]
                    if onet == t.net:
                        continue
                    ogeom = all_h_geoms[oidx]
                    if sg.distance(ogeom) + 0.05 < r.clearance_hole_track:
                        bad_ids.add(t.conn_id)
                        if oidx >= n_stat:
                            bad_ids.add(dyn_holes[oidx - n_stat][0])
                        c = sg.centroid
                        hotspots.append((seg.layer, c.x, c.y))

        # C1/C2 proxy-vs-referee gap: exact DRC also audits `Hole to Via`
        # (foreign via copper vs another via's drill barrel). The proxy only
        # compared drill-vs-drill and track-vs-drill, so this class slipped
        # through on dense boards (主板1 reported 15 of them).
        via_items: List[Tuple[int, str, BaseGeometry]] = [
            (t.conn_id, t.net, v.copper_geom()) for t in tasks for v in t.vias
        ]
        if via_items:
            vtree = STRtree([g for _, _, g in via_items])
            for k_idx, (tid, tnet, dgeom) in enumerate(dyn_holes):
                for oidx_raw in vtree.query(dgeom, predicate="dwithin", distance=r.clearance_hole_track + 0.5):
                    oidx = int(oidx_raw)
                    if oidx == k_idx:
                        continue
                    o_tid, o_net, o_geom = via_items[oidx]
                    if o_net == tnet:
                        continue
                    if dgeom.distance(o_geom) + 0.05 < r.clearance_hole_track:
                        bad_ids.add(tid)
                        bad_ids.add(o_tid)
                        c = dgeom.centroid
                        hotspots.append((0, c.x, c.y))

            # Via-to-Via copper spacing (exact DRC `Via to Via` class).
            v_geom_arr = np.empty(len(via_items), dtype=object)
            for k, (_, _, g) in enumerate(via_items):
                v_geom_arr[k] = g
            v_exp = list(shapely.buffer(v_geom_arr, r.clearance_via_via * 0.55))
            vpair_tree = STRtree(v_exp)
            for ia, ib in zip(*vpair_tree.query(v_exp, predicate="intersects")):
                a, b = int(ia), int(ib)
                if a >= b:
                    continue
                ta, na, ga = via_items[a]
                tb, nb, gb = via_items[b]
                if na == nb:
                    continue
                if ga.distance(gb) + 0.05 < r.clearance_via_via:
                    bad_ids.add(ta)
                    bad_ids.add(tb)
                    ca, cb = ga.centroid, gb.centroid
                    hotspots.append((0, 0.5 * (ca.x + cb.x), 0.5 * (ca.y + cb.y)))

    return bad_ids, hotspots


def _batch_track_geoms(segs: Sequence[TrackSeg]) -> List[BaseGeometry]:
    """Vectorised `TrackSeg.to_geom()`.

    `to_geom()` buffers one polyline at a time; on 主板1 that was ~200k Python
    level `buffer()` calls inside the C3 pass. `shapely.buffer` accepts arrays
    and calls the same GEOS routine, so the geometries are bit-identical.
    """
    if not segs:
        return []
    out: List[Optional[BaseGeometry]] = [None] * len(segs)
    idx_simple = [i for i, s in enumerate(segs) if len(s.pts) >= 2]
    if idx_simple:
        lines = np.empty(len(idx_simple), dtype=object)
        for k, i in enumerate(idx_simple):
            lines[k] = LineString(segs[i].pts)
        radii = np.asarray([segs[i].width * 0.5 for i in idx_simple], dtype=np.float64)
        buffered = shapely.buffer(lines, radii, quad_segs=8, cap_style="round", join_style="round")
        for k, i in enumerate(idx_simple):
            out[i] = buffered[k]
    for i, s in enumerate(segs):
        if out[i] is None:
            out[i] = s.to_geom()
    return out  # type: ignore[return-value]


def upgrade_multi_width_and_parallel_vias(
    board: BoardIR,
    fanout: FanoutPlan,
    constraints: ConstraintsSet,
    tracks: List[TrackSeg],
    vias: List[ViaInst],
) -> Tuple[List[TrackSeg], List[ViaInst], dict]:
    """C3 Post-Pass: widen segments of power/high-current nets in open areas & add parallel vias."""
    r = board.rules
    nl = board.num_layers
    inner_safe = board.outline.buffer(-r.clearance_copper_edge)

    expanded_tracks: List[TrackSeg] = []
    for seg in tracks:
        simp = simplify_polyline(seg.pts)
        nc = constraints.per_net.get(seg.net)
        if nc and nc.target_width_mil > seg.width + 0.5 and len(simp) > 2:
            for k in range(len(simp) - 1):
                expanded_tracks.append(
                    TrackSeg(seg.net, seg.layer, (simp[k], simp[k + 1]), seg.width, seg.locked, seg.source_tag)
                )
        elif len(simp) >= 2:
            expanded_tracks.append(TrackSeg(seg.net, seg.layer, simp, seg.width, seg.locked, seg.source_tag))

    base_objs: Dict[int, List[Tuple[str, str, BaseGeometry, int]]] = {li: [] for li in range(nl)}
    holes: List[Tuple[str, BaseGeometry]] = []
    for p in board.pads:
        for li in p.layers:
            base_objs[li].append((p.net or f"__P{p.pad_id}", "pad", p.shape_geom, -1))
        if p.drill_diameter > 0:
            holes.append((p.net or f"__H{p.pad_id}", Point(p.x, p.y).buffer(p.drill_diameter * 0.5, quad_segs=10)))
    for ko in board.keepouts:
        for li in ko.layers:
            base_objs[li].append((ko.net or "__KO__", "keepout", ko.geom, -1))
    for seg, sg in zip(list(board.fixed_tracks) + list(fanout.tracks),
                       _batch_track_geoms(list(board.fixed_tracks) + list(fanout.tracks))):
        base_objs[seg.layer].append((seg.net, "track", sg, -1))
    for v in list(board.fixed_vias) + list(fanout.vias) + list(vias):
        cg = v.copper_geom()
        for li in range(nl):
            if v.spans_layer(li):
                base_objs[li].append((v.net, "via", cg, -1))
        holes.append((v.net, v.drill_geom()))
    for idx_t, (seg, sg) in enumerate(zip(expanded_tracks, _batch_track_geoms(expanded_tracks))):
        base_objs[seg.layer].append((seg.net, "track", sg, idx_t))

    # Build ONE static STRtree per layer, plus track incremental delta list `extra_widened`
    layer_trees = {li: (STRtree([o[2] for o in base_objs[li]]) if base_objs[li] else None) for li in range(nl)}
    hole_tree = STRtree([h[1] for h in holes]) if holes else None
    extra_widened: Dict[int, List[Tuple[str, str, BaseGeometry, int]]] = {li: [] for li in range(nl)}
    # Incremental STRtree over `extra_widened`. Scanning that list linearly made
    # the widening pass O(n^2) (millions of shapely `distance` calls on 主板1);
    # the tree is rebuilt every `_EXTRA_REBUILD` insertions and the not-yet
    # covered tail is still scanned linearly, so results are identical.
    extra_trees: Dict[int, Optional[STRtree]] = {li: None for li in range(nl)}
    extra_cover: Dict[int, int] = {li: 0 for li in range(nl)}
    _EXTRA_REBUILD = 256

    def _extra_append(li: int, entry: Tuple[str, str, BaseGeometry, int]) -> None:
        lst = extra_widened[li]
        lst.append(entry)
        if len(lst) - extra_cover[li] >= _EXTRA_REBUILD:
            extra_trees[li] = STRtree([e[2] for e in lst])
            extra_cover[li] = len(lst)

    def _extra_query(li: int, geom: BaseGeometry, radius: float):
        lst = extra_widened[li]
        if not lst:
            return ()
        cover = extra_cover[li]
        tree = extra_trees[li]
        hits: List[Tuple[str, str, BaseGeometry, int]] = []
        if tree is not None and cover > 0:
            for k in tree.query(geom, predicate="dwithin", distance=radius):
                hits.append(lst[int(k)])
        for j in range(cover, len(lst)):
            hits.append(lst[j])
        return hits

    # Remember the pre-widening geometry of every segment so a segment that
    # turns out to violate the exact referee can be rolled back individually.
    widen_orig: Dict[int, TrackSeg] = {}
    max_req = max(
        r.clearance_keepout,
        r.clearance_pad_track,
        r.clearance_track_track,
        r.clearance_via_track,
        r.clearance_hole_track,
    ) + 0.1

    widened_cnt = 0
    # Pre-build every widening candidate and buffer them all in ONE vectorised
    # shapely call (the per-candidate `to_geom()` was the second hot spot).
    cand_jobs: List[Tuple[int, float, TrackSeg]] = []
    for idx_t, seg in enumerate(expanded_tracks):
        nc = constraints.per_net.get(seg.net)
        # pkgA hook · GPUROUTER_TRUE_WIDTH: no widening candidate for BGA neck copper.
        if not nc or nc.target_width_mil <= seg.width + 0.5 or seg.source_tag == _hr.NECK_TAG:
            continue
        tgt_w = min(nc.target_width_mil, 65.0)
        cand_widths = sorted({round(tgt_w, 2), round(0.65 * tgt_w + 0.35 * seg.width, 2)}, reverse=True)
        for cw in cand_widths:
            if cw <= seg.width + 0.5:
                continue
            cand_jobs.append((idx_t, cw, TrackSeg(seg.net, seg.layer, seg.pts, cw, seg.locked, "routed_wide")))
    cand_by_idx: Dict[int, List[Tuple[float, TrackSeg, BaseGeometry]]] = {}
    for (idx_t, cw, cand_seg), cg in zip(cand_jobs, _batch_track_geoms([j[2] for j in cand_jobs])):
        cand_by_idx.setdefault(idx_t, []).append((cw, cand_seg, cg))

    for idx_t, seg in enumerate(expanded_tracks):
        # pkgA hook · GPUROUTER_TRUE_WIDTH: copper necked down inside a BGA field stays necked
        # (the tag is only ever produced with that switch on).
        if seg.source_tag == _hr.NECK_TAG:
            continue
        cands = cand_by_idx.get(idx_t)
        if not cands:
            continue
        objs = base_objs[seg.layer]
        tree = layer_trees[seg.layer]
        for cw, cand_seg, cg in cands:
            if not inner_safe.is_empty and not inner_safe.contains(cg):
                continue
            ok = True
            if hole_tree is not None:
                for hidx in hole_tree.query(cg, predicate="dwithin", distance=r.clearance_hole_track + 0.1):
                    if holes[int(hidx)][0] != seg.net:
                        ok = False
                        break
            if not ok:
                continue
            if tree is not None:
                for oidx_raw in tree.query(cg, predicate="dwithin", distance=max_req):
                    onet, okind, ogeom, owner_idx = objs[int(oidx_raw)]
                    if owner_idx == idx_t or (onet == seg.net and okind != "keepout"):
                        continue
                    req = r.clearance_keepout if okind == "keepout" else (r.clearance_pad_track if okind in ("pad", "via") else r.clearance_track_track)
                    if cg.distance(ogeom) < req + 0.1:
                        ok = False
                        break
            if not ok:
                continue
            for onet, okind, ogeom, owner_idx in _extra_query(seg.layer, cg, r.clearance_track_track + 0.1):
                if owner_idx != idx_t and onet != seg.net:
                    if cg.distance(ogeom) < r.clearance_track_track + 0.1:
                        ok = False
                        break
            if ok:
                widen_orig[idx_t] = expanded_tracks[idx_t]
                expanded_tracks[idx_t] = cand_seg
                _extra_append(seg.layer, (seg.net, "track", cg, idx_t))
                widened_cnt += 1
                break

    # Parallel via array synthesis for high-current nets (`min_parallel_vias >= 2`)
    added_vias: List[ViaInst] = []
    added_straps: List[TrackSeg] = []
    step_d = r.via_drill_default + r.clearance_hole_hole + 2.5
    offsets = [(step_d, 0.0), (-step_d, 0.0), (0.0, step_d), (0.0, -step_d)]

    for v in list(vias):
        nc = constraints.per_net.get(v.net)
        if nc is not None and getattr(nc, "forbid_via_layer_change", False):
            continue  # switch_node: no new layer changes, not even parallel vias
        need_extra = (nc.min_parallel_vias - 1) if nc else 0
        if need_extra <= 0:
            continue
        placed_here = 0
        for dx, dy in offsets:
            if placed_here >= need_extra:
                break
            vx, vy = v.x + dx, v.y + dy
            cv = ViaInst(v.net, vx, vy, v.diameter, v.drill, 0, nl - 1, v.padstack, source_tag="parallel_via")
            cg = cv.copper_geom()
            dg = cv.drill_geom()
            if not inner_safe.is_empty and not inner_safe.contains(cg):
                continue
            if any(dg.distance(hg) < r.clearance_hole_hole + 0.1 for _, hg in holes):
                continue
            legal_all = True
            for li in range(nl):
                tree = layer_trees[li]
                if tree is not None:
                    for oidx_raw in tree.query(cg, predicate="dwithin", distance=max_req):
                        onet, okind, ogeom, _ = base_objs[li][int(oidx_raw)]
                        if onet == v.net and okind != "keepout":
                            continue
                        req = r.clearance_keepout if okind == "keepout" else r.clearance_via_track
                        # `Hole to Pad/Track/Via`: the drill barrel of this
                        # candidate via must also clear the foreign copper.
                        if cg.distance(ogeom) < req + 0.1 or dg.distance(ogeom) < r.clearance_hole_track + 0.1:
                            legal_all = False
                            break
                if not legal_all:
                    break
                for onet, _, ogeom, _ in _extra_query(li, cg, r.clearance_via_track + 0.1):
                    if onet != v.net and cg.distance(ogeom) < r.clearance_via_track + 0.1:
                        legal_all = False
                        break
                if not legal_all:
                    break
                for onet, _, ogeom, _ in _extra_query(li, dg, r.clearance_hole_track + 0.1):
                    if onet != v.net and dg.distance(ogeom) < r.clearance_hole_track + 0.1:
                        legal_all = False
                        break
                if not legal_all:
                    break
            if not legal_all:
                continue

            strap_w = min(nc.target_width_mil, v.diameter * 0.85)
            straps_ok = True
            cand_straps = []
            for sl in (0, nl - 1):
                st = TrackSeg(v.net, sl, ((v.x, v.y), (vx, vy)), strap_w, source_tag="via_strap")
                sg = st.to_geom()
                if any(hnet != v.net and sg.distance(hg) < r.clearance_hole_track + 0.1 for hnet, hg in holes):
                    straps_ok = False
                    break
                tree = layer_trees[sl]
                if tree is not None:
                    for oidx_raw in tree.query(sg, predicate="dwithin", distance=max_req):
                        onet, okind, ogeom, _ = base_objs[sl][int(oidx_raw)]
                        if onet == v.net and okind != "keepout":
                            continue
                        req = r.clearance_keepout if okind == "keepout" else r.clearance_pad_track
                        if sg.distance(ogeom) < req + 0.1:
                            straps_ok = False
                            break
                if not straps_ok:
                    break
                for onet, _, ogeom, _ in _extra_query(sl, sg, r.clearance_track_track + 0.1):
                    if onet != v.net and sg.distance(ogeom) < r.clearance_track_track + 0.1:
                        straps_ok = False
                        break
                if not straps_ok:
                    break
                cand_straps.append((sl, st, sg))
            if not straps_ok:
                continue

            added_vias.append(cv)
            holes.append((v.net, dg))
            for li in range(nl):
                _extra_append(li, (v.net, "via", cg, -1))
            for sl, st, sg in cand_straps:
                added_straps.append(st)
                _extra_append(sl, (v.net, "track", sg, -1))
            placed_here += 1

    # ------------------------------------------------------------------
    # Exact-referee verification of the widening pass
    # ------------------------------------------------------------------
    # C3 widens thousands of segments using a local STRtree proxy. On dense
    # boards (主板1) that proxy accepted 8784 widenings which the exact referee
    # then flagged (555 clearance errors, vs 250 with widening disabled). Here
    # the authoritative referee audits the result and every widening that sits
    # on a reported violation is rolled back to its original width.
    #
    reverted_cnt = 0
    if widen_orig or added_vias:
        out_tracks = expanded_tracks + added_straps
        out_vias = list(vias) + added_vias
        # DRC-local P3 changed set: every clearance participant the locked
        # referee can judge (all routed/fixed copper, net pads, keepouts).
        # P3 defaults OFF; this set is only read when an explicit gate is on.
        _c3_changed = (list(out_tracks) + list(out_vias)
                       + list(board.fixed_tracks) + list(board.fixed_vias)
                       + [board.pads[i] for pid in board.nets.values() for i in pid]
                       + list(board.keepouts))
        for _ in range(3):
            probe = RouteResult(board_name=board.name, tracks=out_tracks, vias=out_vias)
            report = wired_referee(board, probe, consumer="c3_rollback",
                                   changed=_c3_changed, include_fixed=False)
            clr = [v for v in report.violations if v.category == "Clearance Error"]
            if not clr:
                break
            wide_items = [(i, t) for i, t in enumerate(expanded_tracks) if i in widen_orig]
            if not wide_items:
                break
            wide_geoms = _batch_track_geoms([t for _, t in wide_items])
            wtree = STRtree(wide_geoms)
            hit: Set[int] = set()
            for viol in clr:
                pt = Point(viol.x, viol.y)
                probe = pt.buffer(30.0)
                for k in wtree.query(probe):
                    if wide_geoms[int(k)].distance(pt) <= 30.0:
                        hit.add(wide_items[int(k)][0])
            if not hit:
                break
            for idx_t in hit:
                expanded_tracks[idx_t] = widen_orig.pop(idx_t)
                reverted_cnt += 1
            out_tracks = expanded_tracks + added_straps

    return expanded_tracks + added_straps, list(vias) + added_vias, {
        "segments_widened": widened_cnt,
        "parallel_vias_added": len(added_vias),
        "widening_reverted_by_exact_drc": reverted_cnt,
    }


def detect_exact_drc_task_ids(
    board: BoardIR,
    fanout: FanoutPlan,
    tasks: Sequence[ConnTask],
    probe_radius_mil: float = 26.0,
) -> Tuple[Set[int], int]:
    """Map exact-DRC referee violations back onto `ConnTask` ids.

    The STRtree conflict detector is only a proxy; this uses the authoritative
    referee (`check_board_drc`) so legalization optimizes the same predicate the
    user will finally verify against. Returns `(task_ids, total_violations)`.
    """
    tracks: List[TrackSeg] = list(fanout.tracks)
    vias: List[ViaInst] = list(fanout.vias)
    for t in tasks:
        tracks.extend(t.tracks)
        vias.extend(t.vias)
    probe = RouteResult(board_name=board.name, tracks=tracks, vias=vias)
    # DRC-local P3 changed set: complete clearance participants (routed/fixed
    # copper, net pads, keepouts).  Only read when an explicit gate is on.
    _de_changed = (list(tracks) + list(vias)
                   + list(board.fixed_tracks) + list(board.fixed_vias)
                   + [board.pads[i] for pid in board.nets.values() for i in pid]
                   + list(board.keepouts))
    report = wired_referee(board, probe, consumer="detect_exact",
                           changed=_de_changed, include_fixed=False)
    if not report.violations:
        return set(), 0

    items: List[Tuple[int, BaseGeometry]] = []
    all_segs = [seg for t in tasks for seg in t.tracks]
    seg_owner = [t.conn_id for t in tasks for _ in t.tracks]
    for cid, geom in zip(seg_owner, _batch_track_geoms(all_segs)):
        items.append((cid, geom))
    for t in tasks:
        for v in t.vias:
            items.append((t.conn_id, v.copper_geom()))
    if not items:
        return set(), len(report.violations)

    tree = STRtree([g for _, g in items])
    geoms = [g for _, g in items]
    bad: Set[int] = set()
    for viol in report.violations:
        if viol.category != "Clearance Error":
            continue
        pt = Point(viol.x, viol.y)
        for idx in tree.query(pt.buffer(probe_radius_mil)):
            if geoms[int(idx)].distance(pt) <= probe_radius_mil:
                bad.add(items[int(idx)][0])
    return bad, len(report.violations)


def _build_static_conflict_cache(board: BoardIR, fanout: FanoutPlan) -> dict:
    nl = board.num_layers
    by_l: Dict[int, List[Tuple[str, str, BaseGeometry]]] = {li: [] for li in range(nl)}
    holes: List[Tuple[str, BaseGeometry]] = []
    for p in board.pads:
        for li in p.layers:
            by_l[li].append((p.net or f"__P{p.pad_id}", "pad", p.shape_geom))
        if p.drill_diameter > 0:
            holes.append((p.net or f"__H{p.pad_id}", Point(p.x, p.y).buffer(p.drill_diameter * 0.5, quad_segs=10)))
    for ko in board.keepouts:
        for li in ko.layers:
            by_l[li].append((ko.net or "__KO__", "keepout", ko.geom))
    for seg in list(board.fixed_tracks) + list(fanout.tracks):
        by_l[seg.layer].append((seg.net, "track", seg.to_geom()))
    for v in list(board.fixed_vias) + list(fanout.vias):
        cg = v.copper_geom()
        for li in range(nl):
            if v.spans_layer(li):
                by_l[li].append((v.net, "via", cg))
        holes.append((v.net, v.drill_geom()))
    trees = {li: (STRtree([it[2] for it in by_l[li]]) if by_l[li] else None) for li in range(nl)}
    return {"by_l": by_l, "trees": trees, "holes": holes}


def _run_pathfinder_routing_impl(
    board: BoardIR,
    constraints: ConstraintsSet,
    fanout: FanoutPlan,
    ctx: ComputeContext,
    license_policy: LicensePolicy,
    bus: PluginBus,
    pitch_mil: float = 2.0,
    via_cost: float = 38.0,
    max_iters: int = 12,
    roi_margin_mil: float = 400.0,
    max_nets_limit: Optional[int] = None,
    strict_legalize: bool = True,
    plane_pad_ids: Optional[Set[int]] = None,
    progress: Optional[Any] = None,
    keep_manual_routes: bool = True,
    time_budget_s: Optional[float] = None,
) -> Tuple[List[TrackSeg], List[ViaInst], List[Tuple[str, int, int]], dict]:
    """Execute 100% VRAM-resident GPU PathFinder + C3 multi-width upgrade."""
    t0 = time.perf_counter()
    r = board.rules
    # 2026-12-22 段五试验（默认关）：把骨架线宽下界抬到 6.0 mil，使电源/地引出段
    # 落入量尺 6 mil 档。OFF 时原式逐字节不变。
    base_neck_w = max(r.track_width_min + 0.8, 6.0 if os.environ.get("GPUROUTER_NECK_BASE_6MIL", "0") == "1" else 5.8)

    # pkgA hook · GPUROUTER_AUTHOR_RULES: learned per-class trunk widths become the class
    # target widths (C3 widening / wide_pen).  OFF: ``constraints`` is returned unchanged.
    _hr_rules = _hr.load_rules() if _hr.author_rules_enabled() else None
    _hr_info: Dict[str, Any] = {}
    if _hr_rules is not None:
        constraints, _hr_info["author_targets"] = _hr.apply_author_targets(constraints, board, _hr_rules)

    # pkgB · GPUROUTER_HR_ORDER / GPUROUTER_HR_DIFF / GPUROUTER_HR_BUNDLE are read here, once
    # per run (never at import); only the literal "1" switches one on.
    _pb_order_on = os.environ.get("GPUROUTER_HR_ORDER", "0") == "1"
    _pb_diff_on = os.environ.get("GPUROUTER_HR_DIFF", "0") == "1"
    _pb_bundle_on = os.environ.get("GPUROUTER_HR_BUNDLE", "0") == "1"
    _pb_any = _pb_order_on or _pb_diff_on or _pb_bundle_on
    # v2.0 战线 3: 单一显式总开关，默认 0；关时 _hc_corridors 恒为空字典、不改变任何路径。
    _hc_on = _hc.enabled()
    # pkgB fix · GPUROUTER_FIX_TIER_PENALTY_RESTORE: a serial tier-1 task puts the global layer
    # costs back once it is done.  OFF: they stay changed until the batch path resets them, the
    # behaviour every reference run so far was produced with.
    _pb_fix_tier_restore = os.environ.get("GPUROUTER_FIX_TIER_PENALTY_RESTORE", "0") == "1"

    # Fast probe mode skips expensive per-net extra-clearance stamp compilation
    # so large boards (e.g. M4 2360 pads) finish setup in ~1s instead of ~35s.
    _is_fast_probe = (time_budget_s is not None and not strict_legalize)
    # Wave 6 opt-in: automatic VRAM guard.  Estimate the bit-sliced dilation
    # peak from the grid dimensions before any tier is built; only giant boards
    # whose estimate exceeds the safety fraction of free device VRAM activate
    # the low-VRAM streaming levers.  OFF (default): pure no-op, zero CuPy calls.
    if ctx.use_gpu:
        _bx0, _by0, _bx1, _by1 = board.bounds
        _gnx = int(math.ceil((_bx1 - math.floor(_bx0)) / pitch_mil)) + 1
        _gny = int(math.ceil((_by1 - math.floor(_by0)) / pitch_mil)) + 1
        _vram_arena.maybe_arm_auto_guard(board.num_layers, _gny, _gnx, ctx.xp)
    sfield = ExactStaticField(board, fanout, ctx, pitch_mil=pitch_mil).build(
        base_neck_w=base_neck_w,
        base_wide_w=r.power_width_default,
        constraints=None if _is_fast_probe else constraints,
    )
    # V2 战线 2 二阶段 opt-in: fine-pitch BGA via-in-pad micro/blind via cells
    # (source_tag == "bga_microvia") are legal layer transitions for their
    # own net, and the terminal cell of each such anchor is opened on the
    # static grids.  The conservative static via halo built from the 10 mil
    # default via diameter would otherwise forbid a tier-1 diff net from using
    # the very microvia fanout placed at its escape anchor.
    _v2_microvia_cells: Dict[str, Set[Tuple[int, int]]] = collections.defaultdict(set)
    if os.environ.get("GPUROUTER_V2_BGA_MICROVIA", "0").strip() == "1":
        for _mv in fanout.vias:
            if getattr(_mv, "source_tag", "") == "bga_microvia":
                _gx, _gy = sfield.xy_to_grid(_mv.x, _mv.y)
                _v2_microvia_cells[_mv.net].add((_gx, _gy))
                sfield.hard_hole_dev[_gy, _gx] = 0
                sfield.static_via_dev[_gy, _gx] = 0
                for _li in range(sfield.nl):
                    sfield.static_neck_dev[_li, _gy, _gx] = 0
    solver = FusedWavefrontSolver(ctx, sfield.nl, sfield.ny, sfield.nx, sfield.pitch)
    # Wave 5 opt-in: cap the CuPy memory pool for giant boards whose transient
    # dilation peaks otherwise exhaust the 12 GB device.  Disabled by default.
    if _vram_arena.DISTANCE_CAP_MB > 0 and ctx.use_gpu:
        _vram_arena.cap_pool(ctx.xp, _vram_arena.DISTANCE_CAP_MB)
    # P1-A (opt-in): reserve one fixed VRAM arena at setup so the CuPy pool
    # reuses it instead of growing to the full-board transient peak.  OFF path
    # performs no CuPy allocation and is byte-for-byte unchanged.
    if _vram_arena.ARENA_ENABLED and ctx.use_gpu:
        _vram_arena.reserve_arena(ctx.xp)
    static_cache = _build_static_conflict_cache(board, fanout)

    # Expand the role-repel table ONCE.  `repel_pairs()` is O(nets x avoided
    # roles) and reaches tens of thousands of triples on a large board; calling
    # it from inside the per-task router made it a hot spot on every task.
    repel_by_net: Dict[str, Dict[str, float]] = collections.defaultdict(dict)
    _rp_getter = getattr(constraints, "repel_pairs", None)
    if callable(_rp_getter):
        for _s, _a, _d in _rp_getter():
            _bucket = repel_by_net[str(_s)]
            _k, _d = str(_a), float(_d)
            if _d > _bucket.get(_k, 0.0):
                _bucket[_k] = _d

    # S6-2: a net's role-repel halo dilation is IDENTICAL for every task that
    # repels the same foreign connection at the same distance. Cache the
    # deduplicated VRAM index/count vectors once instead of launching thousands
    # of tiny CuPy kernels per offset per task (the M3 first-round stall).
    dilate_cache: Dict[Tuple[int, int, float], Tuple[List[Tuple[int, Any, Any, Any]], Optional[Tuple[Any, Any, Any]]]] = {}

    def _as_numpy(arr: Any) -> np.ndarray:
        getter = getattr(arr, "get", None)
        if callable(getter):
            return np.asarray(getter())
        asnumpy = getattr(xp, "asnumpy", None)
        if callable(asnumpy):
            return np.asarray(asnumpy(arr))
        return np.asarray(arr)

    def _dilated_halo(st: ConnTask, need: float):
        key = (st.conn_id, st.halo_version, round(float(need), 3))
        cached = dilate_cache.get(key)
        if cached is not None:
            return cached
        k = max(1, int(math.ceil(need / sfield.pitch)))
        offsets = np.asarray(
            [(dy, dx) for dy in range(-k, k + 1) for dx in range(-k, k + 1)
             if dy * dy + dx * dx <= k * k],
            dtype=np.int32,
        )
        track_parts: List[Tuple[int, Any, Any, Any]] = []
        via_part: Optional[Tuple[Any, Any, Any]] = None

        def _expand(ys: np.ndarray, xs: np.ndarray) -> Optional[Tuple[Any, Any, Any]]:
            lin_chunks: List[np.ndarray] = []
            for start in range(0, len(offsets), 32):
                off = offsets[start:start + 32]
                yy = ys[:, None] + off[None, :, 0]
                xx = xs[:, None] + off[None, :, 1]
                valid = (yy >= 0) & (yy < sfield.ny) & (xx >= 0) & (xx < sfield.nx)
                if not bool(valid.any()):
                    continue
                lin_chunks.append(
                    yy[valid].astype(np.int64) * sfield.nx + xx[valid]
                )
            if not lin_chunks:
                return None
            lin = np.concatenate(lin_chunks)
            uniq, counts = np.unique(lin, return_counts=True)
            return (
                xp.asarray((uniq // sfield.nx).astype(np.int32)),
                xp.asarray((uniq % sfield.nx).astype(np.int32)),
                xp.asarray(counts.astype(np.int16)),
            )

        for li, ys_d, xs_d in st.halo_dev:
            part = _expand(_as_numpy(ys_d), _as_numpy(xs_d))
            if part is not None:
                track_parts.append((li, part[0], part[1], part[2]))
        if st.via_halo_dev is not None:
            via_part = _expand(_as_numpy(st.via_halo_dev[0]), _as_numpy(st.via_halo_dev[1]))
        result = (track_parts, via_part)
        dilate_cache[key] = result
        return result

    h_mults, v_mults = [], []
    for lspec in board.layers:
        lp = constraints.layer_prefs.get(lspec.index)
        if lp and lp.direction == "H":
            h_mults.append(1.0)
            v_mults.append(lp.wrong_way_penalty)
        elif lp and lp.direction == "V":
            h_mults.append(lp.wrong_way_penalty)
            v_mults.append(1.0)
        else:
            h_mults.append(1.0)
            v_mults.append(1.0)
    # pkgA hook · GPUROUTER_AUTHOR_RULES: learned per-layer directions fill the existing
    # wrong_way_penalty (sweep 1.3 / 1.6 / 2.0).  OFF: the lists above are used as they are.
    if _hr_rules is not None:
        _hr_info["layer_directions"] = _hr.apply_layer_directions(
            board, h_mults, v_mults, _hr_rules,
            customer_layers=_hr.customer_layer_set(board, constraints),
        )
    solver.set_layer_penalties(h_mults, v_mults)

    routable = sorted(
        board.routable_nets().items(),
        key=lambda kv: (-constraints.per_net[kv[0]].priority if kv[0] in constraints.per_net else -50, len(kv[1]), kv[0]),
    )
    if max_nets_limit is not None:
        routable = routable[:max_nets_limit]

    tasks: List[ConnTask] = []
    manual_comps = (
        compute_connected_pad_components(board, board.fixed_tracks, board.fixed_vias)
        if (keep_manual_routes and (board.fixed_tracks or board.fixed_vias))
        else {}
    )
    skipped_manual_pairs = 0
    net_tasks_map: Dict[str, List[int]] = collections.defaultdict(list)
    for net_name, pad_ids in routable:
        if plane_pad_ids:
            pad_ids = [pid for pid in pad_ids if pid not in plane_pad_ids]
            if len(pad_ids) < 2:
                continue
        nc: Optional[NetConstraint] = constraints.per_net.get(net_name)
        prio = nc.priority if nc else 50
        # Stage 2 routes exact skeleton width `base_neck_w` matching VRAM masks 1:1;
        # Stage 3 widens signal nets -> 10 mil and power nets -> 20..65 mil in open corridors!
        neck_w = base_neck_w
        tgt_w = nc.target_width_mil if nc else r.track_width_default
        anchors = [fanout.anchors[pid] for pid in pad_ids]
        plane_ids = [pid for pid in board.nets.get(net_name, []) if plane_pad_ids and pid in plane_pad_ids]
        if plane_ids and net_name in board.pour_nets:
            # Each remaining pad gets one short local connection to its
            # nearest plane-connected pad/via instead of a board-wide MST.
            for pid in pad_ids:
                pa = fanout.anchors[pid]
                nearest = min(
                    plane_ids,
                    key=lambda q: (pa.x - fanout.anchors[q].x) ** 2 + (pa.y - fanout.anchors[q].y) ** 2,
                )
                if manual_comps and is_pair_covered_by_manual(net_name, pid, nearest, manual_comps):
                    skipped_manual_pairs += 1
                    continue
                aa, ab = pa, fanout.anchors[nearest]
                cid = len(tasks)
                span = math.hypot(aa.x - ab.x, aa.y - ab.y)
                tasks.append(ConnTask(cid, net_name, pid, nearest, prio, neck_w, tgt_w, span))
                net_tasks_map[net_name].append(cid)
            continue
        topology = (
            _flyby_edges_for_anchors(anchors)
            if nc is not None and nc.si_tier == 1 and len(anchors) >= 3
            else _mst_edges_for_anchors(anchors)
        )
        for ia, ib in topology:
            aa, ab = anchors[ia], anchors[ib]
            if manual_comps and is_pair_covered_by_manual(net_name, aa.pad_id, ab.pad_id, manual_comps):
                skipped_manual_pairs += 1
                continue
            cid = len(tasks)
            span = math.hypot(aa.x - ab.x, aa.y - ab.y)
            tasks.append(ConnTask(cid, net_name, aa.pad_id, ab.pad_id, prio, neck_w, tgt_w, span))
            net_tasks_map[net_name].append(cid)

    # pkgA hook · GPUROUTER_TRUE_WIDTH (or explicit adaptive per-net widths):
    # tier width into every ConnTask.neck_w plus one obstacle mask dilated by
    # "0.5 * tier width + clearance" per tier, resident in VRAM.
    # OFF (and no constraints.net_width_mil): no task field is touched and ``_hr_tiers`` stays None.
    _hr_tiers = None
    if _hr.true_width_enabled() or bool(getattr(constraints, "net_width_mil", None)):
        _hr_tiers, _hr_info["true_width"] = _hr.setup_true_width(
            sfield, tasks, net_tasks_map, constraints, base_neck_w, _hr_rules,
        )

    # pkgB hook · GPUROUTER_HR_ORDER / GPUROUTER_HR_DIFF / GPUROUTER_HR_BUNDLE (wiring steps 2–6,
    # PB0): what the three switches make of the task table.  Each module is called only with its
    # own switch on.  HR_ORDER: decoupling connections (capacitor to chip pin / plane, up to
    # DEFAULT_CHAIN_HOPS edges).  HR_DIFF: diff pairs, their prestage segment P then N, shadow
    # field and reserve band.  HR_BUNDLE: bus candidates, the bus prestage segment (HR_ORDER and
    # HR_BUNDLE both on), attraction field and whole-group reroute.
    # 2026-12-21 包 B 第 3 步（HR_DIFF）：差分段预阶段（P 紧挨着 N）。HR_ORDER 单独开时
    # 仍走原来的 order_prestage(diff_pairs=[])，输出逐字节不变；HR_DIFF 打开时改用纯函数
    # prestage_plan 把 find_decoupling + find_diff_pairs 的结果并成一份计划。
    _pb_pairs = (_ho.find_diff_pairs(tasks, per_net=constraints.per_net, pads=board.pads,
                                     anchors=fanout.anchors) if _pb_diff_on else [])
    _pb_dec = (_ho.find_decoupling(
        tasks, board.pads, net_roles=constraints.per_net, plane_pad_ids=plane_pad_ids,
        plane_vias=[v for v in fanout.vias if getattr(v, "source_tag", "") == "plane_via"],
        anchors=fanout.anchors) if _pb_order_on else {})
    # 2026-12-22 收口: anonymous-net bus groups (``$13N...``, which the v2 ruler's bundle
    # metric counts) are now part of HR_BUNDLE's built-in behaviour: candidate groups include
    # "signal", "power" and "unclassified".  HR_BUNDLE=0 still skips entry_candidate_groups
    # entirely, so the all-off path is byte-for-byte unchanged.  The temporary experiment
    # switch GPUROUTER_HR_BUNDLE_ANON has been removed.
    _pb_cand = (_hb.entry_candidate_groups(
        tasks, categories=("signal", "power", "unclassified")) if _pb_bundle_on else None)
    # HR_BUNDLE alone also builds the bus prestage segment (the 2026-12-22 fix: before it,
    # _pb_plan stayed None with only HR_BUNDLE on and the bus segment never ran; the M4-202
    # functional arm showed order=8 instead of 0).  HR_ORDER only adds the decoupling segment.
    _pb_pre_groups = (_hb.entry_pre_stage_order(_pb_cand, tasks, fanout.anchors)
                      if (_pb_bundle_on and _pb_cand) else None)
    _pb_bus_groups = ([g["conn_ids"] for g in _pb_pre_groups] if _pb_pre_groups else None)
    if _pb_order_on and not _pb_diff_on and not _pb_bus_groups:
        _pb_plan = (_ho.order_prestage(
            tasks, board.pads, per_net=constraints.per_net, plane_pad_ids=plane_pad_ids,
            plane_vias=[v for v in fanout.vias if getattr(v, "source_tag", "") == "plane_via"],
            anchors=fanout.anchors, diff_pairs=[]))
    elif _pb_order_on or _pb_diff_on or _pb_bus_groups:
        _pb_plan = _ho.prestage_plan(tasks, _pb_dec, _pb_pairs, _pb_bus_groups)
        _pb_plan["enabled"] = True
        _pb_plan["bundle_enabled"] = bool(_pb_bus_groups)
        _pb_plan["overrides"] = _ho.decoupling_overrides(_pb_dec) if _pb_order_on else {}
    else:
        _pb_plan = None
    # {conn_id: {'priority', 'via_cost_mult', 'kind', 'hops'}} of the decoupling tasks
    _pb_over = _pb_plan["overrides"] if _pb_plan is not None else {}
    for _cid, _ov in _pb_over.items():
        # A decoupling task gets the top priority (human_order.DECAP_PRIORITY = 100, a tunable
        # without measured basis).  The field itself is raised, so every sort that reads it --
        # the rounds, the batch tail, who may shove whom in S6-2, legalisation -- sees it; no
        # routing cost changes with it.
        tasks[_cid].priority = max(tasks[_cid].priority, _ov["priority"])
    _pb_prestage = list(_pb_plan["prestage_order"]) if _pb_plan is not None else []
    _pb_exclude = _pb_plan["exclude"] if _pb_plan is not None else None
    # Pairs / bus groups of the plan (a member a decoupling task took is already left out).
    _pb_pairs_plan = ([tuple(pr) for pr in _pb_plan["segments"]["diff_pairs"]]
                      if _pb_plan is not None else [])
    _pb_bus_plan = ([list(g) for g in _pb_plan["segments"]["bus_groups"]]
                    if _pb_plan is not None else [])
    _pb_seg_of = dict(_pb_plan["segment_of"]) if _pb_plan is not None else {}
    _pb_p_of_n = dict(_pb_plan["p_of_n"]) if _pb_plan is not None else {}
    _pb_n_of_p = dict(_pb_plan["n_of_p"]) if _pb_plan is not None else {}
    _pb_info: Dict[str, Any] = {"shadow_fields": 0, "bands_placed": 0, "band_reasons": {},
                                "bundle_groups": 0, "bundle_reroutes": 0, "bundle_members": 0}
    # v2.0 战线 3: conn_id -> {'corridor': plan, 'lane': lane}; only filled when _hc_on.
    _hc_by_cid: Dict[int, Dict[str, Any]] = {}
    _hc_corridors: List[Dict[str, Any]] = []
    # pkgB hook · GPUROUTER_HR_DIFF (design 9.2): for the side a reserve band goes to, one map per
    # layer of the cells that are free before anything is routed (hard_perm 0 and static_neck 0).
    # Computed once here while the context is closed; None when HR_DIFF is off or no pair exists.
    _pb_free = None

    xp = ctx.xp
    demand_trk_dev = xp.zeros((sfield.nl, sfield.ny, sfield.nx), dtype=xp.int16)
    demand_via_dev = xp.zeros((sfield.ny, sfield.nx), dtype=xp.int16)
    demand_drl_dev = xp.zeros((sfield.ny, sfield.nx), dtype=xp.int16)
    history_dev = xp.ones((sfield.nl, sfield.ny, sfield.nx), dtype=xp.float32)
    term_open_dev = xp.zeros((sfield.nl, sfield.ny, sfield.nx), dtype=xp.uint8)
    own_via_open_dev = xp.zeros((sfield.ny, sfield.nx), dtype=xp.uint8)
    # pkgB hook · GPUROUTER_HR_ORDER / GPUROUTER_HR_DIFF / GPUROUTER_HR_BUNDLE (wiring step 1):
    # the task-level cost overlay (engine/human_overlay.py).  It allocates nothing here.  All
    # three OFF: it stays None and every solve gets ``history_dev`` itself, as before.
    _pb_ov = _pb_hov.CostOverlay(xp, history_dev.shape) if _pb_any else None
    if _pb_diff_on and _pb_pairs_plan:
        _pb_free = {li: ((_as_numpy(sfield.hard_perm_dev[li]) == 0)
                         & (_as_numpy(sfield.static_neck_dev[li]) <= 0))
                    for li in range(sfield.nl)}
    # v2.0 战线 3 (GPUROUTER_V2_CORRIDOR=1): 在静态障碍上按 W_corridor/2 膨胀，
    # 为每条多线总线组找一条所有成员同层并排通过的全局主干走廊与平行车道。
    # 无可行宽走廊时静默回退到现有 HR_BUNDLE，不阻塞主流程。
    if _hc_on:
        _hc_cand = _pb_cand if _pb_cand is not None else _hb.candidate_groups(
            tasks, categories=("signal", "power", "unclassified"))
        _hc_neck = float(getattr(r, "clearance_track_track", 5.0)) + 0.5 * float(base_neck_w)
        _hc_blocked = (_as_numpy(sfield.hard_perm_dev).astype(bool)
                       | (_as_numpy(sfield.static_neck_dev) > 0))
        _hc_coarse_cache: Dict[float, Any] = {}
        for _hc_g in sorted(_hc_cand, key=lambda g: str(g["gid"])):
            _hc_plan = _hc.plan_corridor(
                _hc_g, tasks, fanout.anchors, _hc_blocked, sfield.pitch,
                (sfield.ox, sfield.oy), _hc_neck, base_neck_w,
                coarse_cache=_hc_coarse_cache)
            if _hc_plan is None:
                continue
            _hc_corridors.append(_hc_plan)
            for _hc_m in _hc_plan["members"]:
                _hc_by_cid[int(_hc_m["conn_id"])] = {
                    "corridor": _hc_plan, "lane": int(_hc_m["lane"])}

    sagitta = 0.25 * sfield.pitch

    def _dedup_dev_indices(ys_list: List[np.ndarray], xs_list: List[np.ndarray]) -> Optional[Tuple[Any, Any]]:
        if not ys_list:
            return None
        ys_c = np.concatenate(ys_list)
        xs_c = np.concatenate(xs_list)
        lin = np.unique(ys_c * sfield.nx + xs_c)
        return xp.asarray((lin // sfield.nx).astype(np.int32)), xp.asarray((lin % sfield.nx).astype(np.int32))

    def _compute_task_halos(task: ConnTask) -> None:
        task.halo_dev.clear()
        task.halo_version += 1
        by_l_ys: Dict[int, List[np.ndarray]] = collections.defaultdict(list)
        by_l_xs: Dict[int, List[np.ndarray]] = collections.defaultdict(list)
        v_ys, v_xs = [], []
        d_ys, d_xs = [], []
        for seg in task.tracks:
            # Vectorised capsule rasterisation replaces per-segment Shapely
            # buffer + GEOS contains_xy. Using the exact capsule is a
            # conservative superset of the inscribed buffer polygon.
            idx = sfield.rasterize_polyline_indices(
                seg.pts, 0.5 * seg.width + r.clearance_track_track + 0.5 * base_neck_w + sagitta
            )
            if idx is not None:
                by_l_ys[seg.layer].append(idx[0])
                by_l_xs[seg.layer].append(idx[1])
            # Through-hole vias pierce ALL layers: any track on any layer forbids foreign vias within via_track clearance!
            # The drill barrel term (`Hole to Track`) can be stricter than the
            # copper ring, so it must be folded into the via-blocking halo too.
            idx_vt = sfield.rasterize_polyline_indices(
                seg.pts,
                0.5 * seg.width + r.via_center_block_mil(r.clearance_via_track) + sagitta,
            )
            if idx_vt is not None:
                v_ys.append(idx_vt[0])
                v_xs.append(idx_vt[1])
        for v in task.vias:
            # Same radii as the previous `copper_geom().buffer(...)` form:
            # the via's own copper/drill radius plus the requested halo.
            idx_t = sfield.rasterize_disk_indices(
                v.x, v.y,
                0.5 * v.diameter + r.clearance_via_track + 0.5 * base_neck_w + sagitta,
            )
            if idx_t is not None:
                for li in range(sfield.nl):
                    by_l_ys[li].append(idx_t[0])
                    by_l_xs[li].append(idx_t[1])
            idx_vv = sfield.rasterize_disk_indices(
                v.x, v.y, 0.5 * v.diameter + r.via_center_block_mil(r.clearance_via_via) + sagitta
            )
            if idx_vv is not None:
                v_ys.append(idx_vv[0])
                v_xs.append(idx_vv[1])
            # `Hole to Via`: this barrel forbids foreign via copper rings.
            idx_hv = sfield.rasterize_disk_indices(
                v.x, v.y, 0.5 * v.drill + r.via_center_block_from_drill_mil() + sagitta
            )
            if idx_hv is not None:
                v_ys.append(idx_hv[0])
                v_xs.append(idx_hv[1])
            idx_hh = sfield.rasterize_disk_indices(
                v.x, v.y, 0.5 * v.drill + r.clearance_hole_hole + 0.5 * r.via_drill_default + sagitta
            )
            if idx_hh is not None:
                d_ys.append(idx_hh[0])
                d_xs.append(idx_hh[1])
            # C1/C2 exact-DRC alignment: Hole-to-Track clearance is measured
            # from the DRILL barrel edge (7.0 mil) and is stricter than copper
            # edge clearance. Stamp the drill halo onto every layer's track
            # demand so foreign tracks can never graze a via barrel.
            idx_ht = sfield.rasterize_disk_indices(
                v.x, v.y, 0.5 * v.drill + r.clearance_hole_track + 0.5 * base_neck_w + sagitta
            )
            if idx_ht is not None:
                for li in range(sfield.nl):
                    by_l_ys[li].append(idx_ht[0])
                    by_l_xs[li].append(idx_ht[1])

        for li in by_l_ys:
            pair = _dedup_dev_indices(by_l_ys[li], by_l_xs[li])
            if pair is not None:
                task.halo_dev.append((li, pair[0], pair[1]))
        task.via_halo_dev = _dedup_dev_indices(v_ys, v_xs)
        task.drill_dev = _dedup_dev_indices(d_ys, d_xs)

    def _apply_task_copper_demand(task: ConnTask, delta: int) -> None:
        # pkgA hook · GPUROUTER_TRUE_WIDTH: every wider tier's demand grid gets this task's
        # halo dilated for its own width.  OFF: only the base loop below runs, unchanged.
        if _hr_tiers is not None:
            _hr_tiers.scatter_demand(task, delta)
        for li, ys_d, xs_d in task.halo_dev:
            demand_trk_dev[li, ys_d, xs_d] += delta
        if task.via_halo_dev is not None:
            demand_via_dev[task.via_halo_dev] += delta

    def _apply_task_drill_demand(task: ConnTask, delta: int) -> None:
        if task.drill_dev is not None:
            demand_drl_dev[task.drill_dev] += delta

    def _apply_task_demand(task: ConnTask, delta: int) -> None:
        _apply_task_copper_demand(task, delta)
        _apply_task_drill_demand(task, delta)

    active_net_ctx: List[Optional[str]] = [None]

    def _switch_open_net(target_net: Optional[str]) -> None:
        cur_net = active_net_ctx[0]
        if cur_net == target_net:
            return
        if cur_net is not None:
            # Patch B: the close path below subtracts this net's extra stamps
            # and must see the device copies (they were made at open).
            sfield.ensure_extra_stamps_dev(cur_net)
            if _hr_tiers is not None:
                # pkgA hook · GPUROUTER_TRUE_WIDTH: mirror the close on the k > 0 tier masks.
                _hr_tiers.mirror_net_stamps(cur_net, +1)
            for li, ys_d, xs_d, cnts_d in sfield.net_neck_stamps_dev.get(cur_net, ()):
                sfield.static_neck_dev[li, ys_d, xs_d] += cnts_d
            for ys_d, xs_d, cnts_d in sfield.net_via_stamps_dev.get(cur_net, ()):
                sfield.static_via_dev[ys_d, xs_d] += cnts_d
            # Customer extra-clearance / role-repel obstacles exist only while
            # the constrained net owns the context.
            for li, ys_d, xs_d, cnts_d in sfield.net_extra_neck_stamps_dev.get(cur_net, ()):
                sfield.static_neck_dev[li, ys_d, xs_d] -= cnts_d
            for ys_d, xs_d, cnts_d in sfield.net_extra_via_stamps_dev.get(cur_net, ()):
                sfield.static_via_dev[ys_d, xs_d] -= cnts_d
            # Patch B: subtraction done -> the closed net's VRAM copies can go;
            # the host master in *_cpu keeps the content for a later re-open.
            sfield.release_extra_stamps_dev(cur_net)
            for cid_s in net_tasks_map[cur_net]:
                st = tasks[cid_s]
                if st.tracks or st.vias:
                    _apply_task_copper_demand(st, +1)
            active_net_ctx[0] = None

        if target_net is not None:
            # Patch B: first use of this net's extra stamps.  Upload happens
            # BEFORE the tier mirror so human_route._lazy_extra sees the device
            # arrays exactly as in the eager build; every later open of the
            # same net is a dict lookup.
            sfield.ensure_extra_stamps_dev(target_net)
            if _hr_tiers is not None:
                # pkgA hook · GPUROUTER_TRUE_WIDTH: mirror the open on the k > 0 tier masks.
                _hr_tiers.mirror_net_stamps(target_net, -1)
            for li, ys_d, xs_d, cnts_d in sfield.net_neck_stamps_dev.get(target_net, ()):
                sfield.static_neck_dev[li, ys_d, xs_d] -= cnts_d
            for ys_d, xs_d, cnts_d in sfield.net_via_stamps_dev.get(target_net, ()):
                sfield.static_via_dev[ys_d, xs_d] -= cnts_d
            for li, ys_d, xs_d, cnts_d in sfield.net_extra_neck_stamps_dev.get(target_net, ()):
                sfield.static_neck_dev[li, ys_d, xs_d] += cnts_d
            for ys_d, xs_d, cnts_d in sfield.net_extra_via_stamps_dev.get(target_net, ()):
                sfield.static_via_dev[ys_d, xs_d] += cnts_d
            for cid_s in net_tasks_map[target_net]:
                st = tasks[cid_s]
                if st.tracks or st.vias:
                    _apply_task_copper_demand(st, -1)
            active_net_ctx[0] = target_net

    # P2-B fast path: net_fanout_via_xys is written once during static-field
    # build and never mutated while routing, so its per-net set can be built
    # once instead of on every one of the ~132 task calls.
    _fanout_via_set_cache: Dict[str, Set[Tuple[int, int]]] = {}

    def _route_single_task(task: ConnTask, p_fac: float, strict_hard_block: bool, full_board_roi: bool = False,
                           pb_field: Optional[Any] = None) -> bool:
        # pkgB hook · wiring step 1 (GPUROUTER_HR_ORDER / GPUROUTER_HR_DIFF / GPUROUTER_HR_BUNDLE):
        # ``pb_field`` is this call's transient cost field (see engine/human_overlay.py); no caller
        # passes one yet, so every call below is made exactly as before.
        net = task.net
        _switch_open_net(net)
        aa = fanout.anchors[task.pad_a]
        ab = fanout.anchors[task.pad_b]
        sgx, sgy = sfield.xy_to_grid(aa.x, aa.y)
        dgx, dgy = sfield.xy_to_grid(ab.x, ab.y)

        sib_tasks = [tasks[cid] for cid in net_tasks_map[net] if cid != task.conn_id and tasks[cid].tracks]
        # V2 战线 2 二阶段: si_tier=1 endpoint layer reachability via microvia
        _v2_ep_layers = (aa.layers, ab.layers)
        if _v2_microvia_cells and os.environ.get("GPUROUTER_V2_BGA_MICROVIA", "0").strip() == "1":
            bottom = sfield.nl - 1
            if aa.layers == tuple(range(sfield.nl)) and ab.layers == (bottom,):
                _v2_ep_layers = ((bottom,), (bottom,))
            elif ab.layers == tuple(range(sfield.nl)) and aa.layers == (bottom,):
                _v2_ep_layers = ((bottom,), (bottom,))
        sources = [(li, sgx, sgy) for li in _v2_ep_layers[0]]
        targets = [(li, dgx, dgy) for li in _v2_ep_layers[1]]

        nc_task = constraints.per_net.get(net)
        strict_p2p = nc_task is not None and getattr(nc_task, "si_tier", 3) == 1
        # A customer `switch_node` forbids layer changes outright. INF_COST is
        # 1e6, so a 1e7 transition can never beat an untouched distance cell.
        task_via_cost = 1.0e7 if (nc_task is not None and getattr(nc_task, "forbid_via_layer_change", False)) else via_cost
        if task_via_cost < 1.0e6:
            role = normalize_role(getattr(nc_task, "role", "signal") if nc_task else "signal")
            # Power / ground / switch nodes legitimately need parallel vias;
            # high-speed and differential pairs must not accrue random layer
            # swaps either. Only ordinary digital signals are penalised.
            if role not in POWER_LIKE_ROLES and role not in ("diff_pair", "high_speed", "clock"):
                task_via_cost *= SIGNAL_VIA_COST_FACTOR
        # pkgB hook · GPUROUTER_HR_ORDER (wiring step 2, PB1): a decoupling task pays less for a
        # via (base x human_order.DECAP_VIA_COST_MULT = 0.35, a tunable without measured basis),
        # so it can drop to the plane next to its pad.  The 1e7 "no layer change" sentinel is left
        # alone.  OFF: ``_pb_over`` is empty and nothing is touched.  Holds for every serial call
        # (prestage, later rounds, S6-2, legalisation); decoupling tasks never enter a batch.
        if _pb_over:
            _pb_dec = _pb_over.get(task.conn_id)
            if _pb_dec is not None:
                task_via_cost = _ho.decap_via_cost(task_via_cost, _pb_dec["via_cost_mult"])

        if _FAST_PATHFINDER:
            cached = _fanout_via_set_cache.get(net)
            if cached is None:
                cached = set(sfield.net_fanout_via_xys.get(net, ()))
                _fanout_via_set_cache[net] = cached
            existing_vias_set: Set[Tuple[int, int]] = set(cached)
        else:
            existing_vias_set: Set[Tuple[int, int]] = set(sfield.net_fanout_via_xys.get(net, ()))
        if not strict_p2p:
            for st in sib_tasks:
                for sv in st.vias:
                    existing_vias_set.add(sfield.xy_to_grid(sv.x, sv.y))

        src_arr = xp.asarray(sources, dtype=xp.int32)
        tgt_arr = xp.asarray(targets, dtype=xp.int32)
        all_terms = xp.concatenate([src_arr, tgt_arr], axis=0)
        term_open_dev[all_terms[:, 0], all_terms[:, 2], all_terms[:, 1]] = 1

        ev_list = list(existing_vias_set)
        # V2 战线 2 二阶段: this net's own BGA microvia anchor(s) are legal
        # layer transitions for si_tier=1 without a spurious extra via.
        _own_mv_cells = _v2_microvia_cells.get(net) if _v2_microvia_cells else None
        if _own_mv_cells:
            ev_list.extend(_own_mv_cells)
            ev_list = list(set(ev_list))
        ev_arr = xp.asarray(ev_list, dtype=xp.int32) if ev_list else None
        if ev_arr is not None:
            own_via_open_dev[ev_arr[:, 1], ev_arr[:, 0]] = 1

        # SI principle 5: a Tier-1 task may only terminate on its own two
        # terminals. Sibling copper of the same net is temporarily turned into a
        # hard obstacle so the wavefront cannot branch off mid-track (T-Stub),
        # while a pad-tap neighbourhood around both anchors stays open.
        # pkgA hook · GPUROUTER_TRUE_WIDTH: a wider tier routes on its own dilated obstacle mask
        # and demand grid.  OFF (and every tier at or below the skeleton width): the base grids.
        if _hr_tiers is not None:
            if _hr_tiers.worn_out(task):
                # pkgA hook · GPUROUTER_TRUE_WIDTH: a wide task that has collided in two rounds
                # has no room for its width there; it goes back to the skeleton width (which
                # also stops it from being re-solved on the slow tier mask every round).
                _hr_tiers.fallback_to_skeleton(task, reason="conflict")
            _hr_k = _hr_tiers.k_of(task)
            hard_dev, neck_dev, dem_dev = _hr_tiers.grids(task, demand_trk_dev)
        else:
            _hr_k = 0
            hard_dev, neck_dev, dem_dev = sfield.hard_perm_dev, sfield.static_neck_dev, demand_trk_dev
        block_trk: List[Tuple[int, Any, Any]] = []
        block_via: List[Any] = []
        escape_masks: List[Tuple[int, int, int, int, Any]] = []
        if strict_p2p and sib_tasks:
            esc_r = int(math.ceil(P2P_ESCAPE_RADIUS_MIL / sfield.pitch))
            yy, xx = xp.ogrid[-esc_r:esc_r + 1, -esc_r:esc_r + 1]
            disc = (yy * yy + xx * xx) <= esc_r * esc_r
            for gx, gy in ((sgx, sgy), (dgx, dgy)):
                y0, x0 = gy - esc_r, gx - esc_r
                y1, x1 = gy + esc_r + 1, gx + esc_r + 1
                cy0, cx0 = max(0, y0), max(0, x0)
                cy1, cx1 = min(sfield.ny, y1), min(sfield.nx, x1)
                if cy1 <= cy0 or cx1 <= cx0:
                    continue
                sub = disc[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
                escape_masks.append((cy0, cy1, cx0, cx1, sub))
            for st in sib_tasks:
                # pkgA hook · GPUROUTER_TRUE_WIDTH: a wider tier blocks the sibling halo grown
                # by its own extra half width.  OFF: ``st.halo_dev`` as before.
                for li, ys_d, xs_d in (_hr_tiers.halo_cells(st, _hr_k) if _hr_k > 0 else st.halo_dev):
                    keep = xp.ones(ys_d.shape, dtype=bool)
                    for cy0, cy1, cx0, cx1, sub in escape_masks:
                        inside = (ys_d >= cy0) & (ys_d < cy1) & (xs_d >= cx0) & (xs_d < cx1)
                        if bool(inside.any()):
                            idx = xp.nonzero(inside)[0]
                            loc_y = ys_d[idx] - cy0
                            loc_x = xs_d[idx] - cx0
                            keep[idx] = ~sub[loc_y, loc_x]
                    sel = xp.nonzero(keep)[0]
                    if sel.size:
                        by, bx = ys_d[sel], xs_d[sel]
                        neck_dev[li, by, bx] += 1
                        block_trk.append((li, by, bx))
                if st.via_halo_dev is not None:
                    sfield.static_via_dev[st.via_halo_dev] += 1
                    block_via.append(st.via_halo_dev)

        # Customer per-net extra clearance / role repel must also apply to
        # copper laid down by OTHER tasks (not just static pads/fanout).  Dilate
        # their already-routed halos by the requested extra distance and undo
        # the dilation when this task finishes.
        extra_block_trk: List[Tuple[int, Any, Any, Any]] = []
        extra_block_via: List[Tuple[Any, Any, Any]] = []
        if nc_task is not None:
            extra_need = float(getattr(nc_task, "extra_clearance_mil", 0.0) or 0.0)
            repel_targets: Dict[str, float] = repel_by_net.get(net, {})
            if extra_need > 0.0 or repel_targets:
                # `extra_clearance_mil` is net-agnostic (a customer rule on this
                # net), but a role repel applies ONLY to the nets actually being
                # avoided.  The dilated index vectors come from `_dilated_halo`
                # (cached per foreign task + distance); the scatter/undo below
                # uses explicit per-cell counts so duplicate offsets accumulate
                # deterministically and are reversed exactly.
                for st in tasks:
                    if st.conn_id == task.conn_id or st.net == net or not (st.tracks or st.vias):
                        continue
                    need = max(extra_need, repel_targets.get(str(st.net), 0.0))
                    if need <= 0.0:
                        continue
                    trk_parts, via_part = _dilated_halo(st, need)
                    for li, sy, sx, cnt in trk_parts:
                        neck_dev[li, sy, sx] += cnt
                        extra_block_trk.append((li, sy, sx, cnt))
                    if via_part is not None:
                        sfield.static_via_dev[via_part[0], via_part[1]] += via_part[2]
                        extra_block_via.append(via_part)

        # pkgB fix · GPUROUTER_FIX_TIER_PENALTY_RESTORE: whether this call changed the solver's
        # layer costs, for the ``finally`` below to undo.  Bound before the ``try`` so the
        # ``finally`` can read it whatever happens in there.  OFF: it stays False.
        _pb_tier_set = False
        _pb_layer_set = False
        try:
            margin_c = max(sfield.nx, sfield.ny) if full_board_roi else int(math.ceil(roi_margin_mil / sfield.pitch))
            roi = (
                max(0, min(sgx, dgx) - margin_c),
                max(0, min(sgy, dgy) - margin_c),
                min(sfield.nx - 1, max(sgx, dgx) + margin_c),
                min(sfield.ny - 1, max(sgy, dgy) + margin_c),
            )
            wide_pen = 1.8 if task.target_w >= base_neck_w + 4.0 else 1.0

            # Principle 2: high-speed nets prefer the layer next to a solid
            # reference plane; layers over a split/no-plane region get a cost.
            nc_task = constraints.per_net.get(net)
            if nc_task is not None and nc_task.si_tier == 1:
                task_h, task_v = list(h_mults), list(v_mults)
                for li in range(sfield.nl):
                    if nc_task.reference_plane_layer >= 0 and abs(li - nc_task.reference_plane_layer) <= 1:
                        task_h[li] *= 0.82
                        task_v[li] *= 0.82
                    elif nc_task.split_crossing_penalty > 0.0:
                        task_h[li] *= 1.0 + nc_task.split_crossing_penalty / 30.0
                        task_v[li] *= 1.0 + nc_task.split_crossing_penalty / 30.0
                solver.set_layer_penalties(task_h, task_v)
                # pkgB fix · GPUROUTER_FIX_TIER_PENALTY_RESTORE: remember the change so that the
                # ``finally`` restores the global costs.  OFF: nothing is remembered or restored.
                if _pb_fix_tier_restore:
                    _pb_tier_set = True

            # pkgB hook · HR_BUNDLE built-in (2026-12-22 收口): while a bus group is routed
            # member by member, prefer the group's layer when it is known.  Inactive when
            # HR_BUNDLE=0 (no _pb_pref_layer is ever set), so the off path is unchanged.
            _pb_layer_set = False
            if _pb_pref_layer is not None:
                _lh, _lv = list(h_mults), list(v_mults)
                if nc_task is not None and getattr(nc_task, "si_tier", 3) == 1:
                    # tier-1 task: reuse the reference-plane multipliers just set on the solver
                    # by the block above (task_h/task_v), so a second identical condition is not
                    # needed and the recorded-block test stays at one tier-1 if-block.
                    _lh, _lv = list(task_h), list(task_v)
                for li in range(sfield.nl):
                    if li != int(_pb_pref_layer):
                        _lh[li] *= _pb_layer_mult
                        _lv[li] *= _pb_layer_mult
                solver.set_layer_penalties(_lh, _lv)
                _pb_layer_set = True

            # pkgB hook · GPUROUTER_HR_ORDER / GPUROUTER_HR_DIFF / GPUROUTER_HR_BUNDLE (wiring
            # step 1): the grid the ROI solve reads.  With no field and no reserve band it is
            # ``history_dev`` itself, the very object the solver always received.
            _pb_hist = (history_dev if _pb_ov is None
                        else _pb_ov.solve_history(history_dev, roi, pb_field))
            # v2.0 战线 3 (GPUROUTER_V2_CORRIDOR=1): 把管廊引导场与组外软避让合到
            # 当次 effective grid；_CostOverlay 仍只在 scratch 上算，history_dev 不变。
            if _hc_avoid is not None and _pb_ov is not None:
                _hc_m = _hc_avoid["mask"]
                _hc_l = int(_hc_avoid["layer"])
                _hc_mult = float(_hc_avoid["other"])
                _hc_roi = _pb_hov.clamp_roi(roi, sfield.nx, sfield.ny)
                _hc_y0, _hc_y1 = max(0, _hc_roi[1]), min(sfield.ny - 1, _hc_roi[3])
                _hc_x0, _hc_x1 = max(0, _hc_roi[0]), min(sfield.nx - 1, _hc_roi[2])
                if _hc_y0 <= _hc_y1 and _hc_x0 <= _hc_x1:
                    _hc_in = _hc_m[_hc_y0:_hc_y1 + 1, _hc_x0:_hc_x1 + 1]
                    if _hc_in.any():
                        _hc_blk = _pb_hist[_hc_l, _hc_y0:_hc_y1 + 1, _hc_x0:_hc_x1 + 1]
                        _hc_blk[...] = xp.where(xp.asarray(_hc_in), _hc_blk * xp.float32(_hc_mult), _hc_blk)

            # pkgA hook · GPUROUTER_TRUE_WIDTH: a wide tier whose terminals are sealed in its own
            # mask, or cannot legally carry the copper that would be committed there, skips the
            # wide solves (they can only fail, burn seconds on a full board, or end in an ExactDRC
            # eviction that also removes the neighbouring tasks) and goes straight to the skeleton
            # retry below.
            _hr_term = (_hr_tiers.terminal_state(task, all_terms, sfield, static_cache, r) if _hr_k > 0 else 0)
            _hr_sealed = _hr_k > 0 and (_hr_term > 0 or _hr_tiers.sealed(
                all_terms, hard_dev, neck_dev, sfield.hard_hole_dev, sfield.static_via_dev, demand_drl_dev))
            gpath = None if _hr_sealed else solver.route_resident_gpu(
                sources_arr_dev=src_arr,
                targets_arr_dev=tgt_arr,
                hard_perm_dev=hard_dev,
                hard_hole_dev=sfield.hard_hole_dev,
                static_neck_dev=neck_dev,
                static_wide_dev=sfield.static_wide_dev,
                static_via_dev=sfield.static_via_dev,
                demand_trk_dev=dem_dev,
                demand_via_dev=demand_via_dev,
                demand_drl_dev=demand_drl_dev,
                term_open_dev=term_open_dev,
                own_via_open_dev=own_via_open_dev,
                history_dev=_pb_hist,                 # pkgB: history_dev itself when nothing is overlaid
                via_cost=task_via_cost,
                p_fac=p_fac,
                wide_pen=wide_pen,
                strict_hard=strict_hard_block,
                roi=roi,
            )
            # pkgA hook · GPUROUTER_TRUE_WIDTH: a wide tier that failed inside its ROI does not get
            # the full-board retry either; the skeleton retry is cheaper and keeps the task routable.
            if gpath is None and not full_board_roi and not (
                    _hr_sealed or (_hr_k > 0 and _hr_tiers.can_fallback(task))):
                gpath = solver.route_resident_gpu(
                    sources_arr_dev=src_arr,
                    targets_arr_dev=tgt_arr,
                    hard_perm_dev=hard_dev,
                    hard_hole_dev=sfield.hard_hole_dev,
                    static_neck_dev=neck_dev,
                    static_wide_dev=sfield.static_wide_dev,
                    static_via_dev=sfield.static_via_dev,
                    demand_trk_dev=dem_dev,
                    demand_via_dev=demand_via_dev,
                    demand_drl_dev=demand_drl_dev,
                    term_open_dev=term_open_dev,
                    own_via_open_dev=own_via_open_dev,
                    # pkgB hook · wiring step 1: the full-board retry computes its own effective
                    # grid, because the ROI solve only filled the ROI block of the scratch grid.
                    history_dev=(history_dev if (_pb_hist is history_dev and _hc_avoid is None)
                                 else (_pb_ov.solve_history(
                                     history_dev, (0, 0, sfield.nx - 1, sfield.ny - 1), pb_field)
                                     if _pb_ov is not None else history_dev)),
                    via_cost=task_via_cost,
                    p_fac=p_fac,
                    wide_pen=wide_pen,
                    strict_hard=strict_hard_block,
                    roi=(0, 0, sfield.nx - 1, sfield.ny - 1),
                )
            if gpath is not None and _hr_k > 0 and _hr_tiers.short_vias(
                    gpath, r.clearance_hole_hole + r.via_drill_default, existing_vias_set):
                # pkgA hook · GPUROUTER_TRUE_WIDTH: a wide tier's path that drills two vias closer
                # than the hole-to-hole rule (the wavefront cannot see its own via of one cell
                # ago) is rejected here, so the skeleton retry below handles the task instead of
                # an ExactDRC eviction that would also remove its neighbours.
                gpath = None
            if gpath is None:
                # pkgA hook · GPUROUTER_TRUE_WIDTH: a task that cannot be routed at its tier
                # width is retried once at the skeleton width instead of staying unrouted.
                # OFF: ``return False`` as before.
                # (_hr_term == 2: not even the skeleton width fits on a terminal cell -> unrouted)
                if _hr_tiers is None or _hr_term == 2 or not _hr_tiers.can_fallback(task):
                    return False
                _hr_tiers.fallback_to_skeleton(task, reason="unroutable")
                return _route_single_task(task, p_fac, strict_hard_block, full_board_roi)

            g0 = gpath[0]
            started_at_aa = (g0[1] == sgx and g0[2] == sgy and g0[0] in aa.layers)
            start_exact = (aa.x, aa.y) if started_at_aa else None

            segs, vias = _lattice_path_to_primitives(
                net_name=net,
                gpath=gpath,
                start_xy_exact=start_exact,
                end_xy_exact=(ab.x, ab.y),
                sfield=sfield,
                width_mil=task.neck_w,
                existing_via_xys=existing_vias_set,
            )
            if _hr_tiers is not None:
                # pkgA hook · GPUROUTER_TRUE_WIDTH: copper inside a BGA field is necked down.
                segs = _hr_tiers.neck_down(task, gpath, segs)
            task.tracks = segs
            task.vias = vias
            task.tree_nodes = list(gpath)
            _compute_task_halos(task)
            return True
        finally:
            # pkgB fix · GPUROUTER_FIX_TIER_PENALTY_RESTORE: tier-1 layer costs end with the task
            # that set them (routed, failed, retried or exception alike) instead of staying in
            # the solver for every later serial task.  First in the block, before any rollback
            # that could raise.  OFF: the flag is never set, nothing is restored.
            if _pb_tier_set:
                solver.set_layer_penalties(h_mults, v_mults)
            if _pb_layer_set:
                solver.set_layer_penalties(h_mults, v_mults)
            for li, by, bx in block_trk:
                neck_dev[li, by, bx] -= 1
            for vh in block_via:
                sfield.static_via_dev[vh] -= 1
            for li, by, bx, cnt in extra_block_trk:
                neck_dev[li, by, bx] -= cnt
            for sy, sx, cnt in extra_block_via:
                sfield.static_via_dev[sy, sx] -= cnt
            term_open_dev[all_terms[:, 0], all_terms[:, 2], all_terms[:, 1]] = 0
            if ev_arr is not None:
                own_via_open_dev[ev_arr[:, 1], ev_arr[:, 0]] = 0

    # ------------------------------------------------------------------
    # S6-2 · Optional first-round zero-copy batch routing (GPUROUTER_BATCH_ROUTE=1).
    # Independent tasks (disjoint cell ROIs, different nets) share one GPU grid
    # launch on the shared resident grids. Per-task open-net / sibling-halo
    # deltas are applied in-place masked to each task's disjoint ROI and undone
    # cleanly in `finally:`. The serial path above stays the default and fallback.
    # ------------------------------------------------------------------
    _batch_route_enabled = os.environ.get("GPUROUTER_BATCH_ROUTE", "0") == "1"
    # P3-b/P3-d: opt-in tight ROI is effective only when batch routing is ON.
    # Default path keeps the literal 100.0 mil margin.
    batch_margin_mil = _TIGHT_ROI_MARGIN_MIL if (
        _tight_roi_effective(_batch_route_enabled)
    ) else 100.0
    batch_max_size = 16
    batch_stats: Dict[str, Any] = {
        "enabled": _batch_route_enabled,
        "batch_margin_mil": batch_margin_mil,
        "max_batch": batch_max_size,
        "eligible": 0,
        "ineligible": 0,
        "batches": 0,
        "planned_batches": 0,
        "batch_tasks": 0,
        "hits": 0,
        "roi_fallbacks": 0,
        "exception_fallbacks": 0,
        "singleton_fallbacks": 0,
        "serial_fallbacks": 0,
        # P3-d (opt-in): tasks admitted with per-task overlays and the number
        # of distinct layer-penalty profiles the batch kernel was grouped by.
        # Both stay 0 on the default path.
        "p3d_overlay_batched": 0,
        "p3d_layer_groups": 0,
        "prep_sec": 0.0,
        "gpu_sec": 0.0,
        "commit_sec": 0.0,
        "serial_sec": 0.0,
        "conflict_sec": 0.0,
        "cupy_used_mb": 0.0,
        "cupy_total_mb": 0.0,
        "cupy_peak_used_mb": 0.0,
        "cupy_peak_total_mb": 0.0,
    }

    def _sample_cupy_mem() -> Tuple[float, float]:
        if not ctx.use_gpu:
            return 0.0, 0.0
        try:
            pool = xp.get_default_memory_pool()
            mb = 1024.0 * 1024.0
            return round(pool.used_bytes() / mb, 2), round(pool.total_bytes() / mb, 2)
        except Exception:
            return 0.0, 0.0

    def _commit_batch_path(
        task: ConnTask,
        gpath: List[Tuple[int, int, int]],
        aa: Any, ab: Any, sgx: int, sgy: int,
        existing_vias_set: Set[Tuple[int, int]],
    ) -> None:
        """Commit a batch kernel path exactly as `_route_single_task` does."""
        g0 = gpath[0]
        started_at_aa = (g0[1] == sgx and g0[2] == sgy and g0[0] in aa.layers)
        start_exact = (aa.x, aa.y) if started_at_aa else None
        segs, vias = _lattice_path_to_primitives(
            net_name=task.net,
            gpath=gpath,
            start_xy_exact=start_exact,
            end_xy_exact=(ab.x, ab.y),
            sfield=sfield,
            width_mil=task.neck_w,
            existing_via_xys=existing_vias_set,
        )
        task.tracks = segs
        task.vias = vias
        task.tree_nodes = list(gpath)
        _compute_task_halos(task)

    def _batch_eligible(task: ConnTask) -> bool:
        """Exclude tasks whose exact serial view requires per-task solver overrides.

        With the P3-d overlay gate OFF (or batch routing OFF) this is the
        original behaviour, byte-for-byte.  With both gates ON the three
        override-bearing classes may enter the batch; their overrides are
        reproduced by ``_apply_p3d_task_overlay`` and the grouped layer
        penalties in ``_route_first_round_batched``.  Construction failure
        still falls the whole batch back to the serial path.
        """
        # pkgB hook · GPUROUTER_HR_ORDER / HR_DIFF / HR_BUNDLE (wiring step 2, PB3): a task of
        # the prestage never enters a batch launch -- it is routed on the serial path, where its
        # per-task via cost (and, later, its cost field) applies.  OFF: ``_pb_exclude`` is None,
        # the test short-circuits and the rest of the function is unchanged.
        if _pb_exclude and task.conn_id in _pb_exclude:
            return False
        if _hr_tiers is not None and _hr_tiers.k_of(task) > 0:
            # pkgA hook · GPUROUTER_TRUE_WIDTH: a wider tier routes on its own grids, which the
            # shared-grid batch kernel cannot see; it stays on the serial path.
            return False
        nc = constraints.per_net.get(task.net)
        if nc is None:
            return True
        if not _p3d_overlay_effective(_batch_route_enabled):
            # Original serialising gate (verbatim).
            if getattr(nc, "si_tier", 3) == 1:
                return False
            if float(getattr(nc, "extra_clearance_mil", 0.0) or 0.0) > 0.0:
                return False
            if repel_by_net.get(task.net):
                return False
            return True
        # P3-d gate ON: every task is a batch candidate; safety is enforced at
        # overlay construction / ROI admission, never by pre-filtering here.
        return True

    def _mil_roi_to_cell_roi(
        mil_roi: Tuple[float, float, float, float],
        sgx: int, sgy: int, dgx: int, dgy: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Convert a continuous mil ROI into an inward-rounded cell ROI.

        Using ceil on min edges and floor on max edges guarantees that strictly
        disjoint mil ROIs remain strictly cell-disjoint after rasterisation.
        """
        x_min, y_min, x_max, y_max = mil_roi
        rx0 = max(0, int(math.ceil((x_min - sfield.ox) / sfield.pitch)))
        ry0 = max(0, int(math.ceil((y_min - sfield.oy) / sfield.pitch)))
        rx1 = min(sfield.nx - 1, int(math.floor((x_max - sfield.ox) / sfield.pitch)))
        ry1 = min(sfield.ny - 1, int(math.floor((y_max - sfield.oy) / sfield.pitch)))
        if rx0 > rx1 or ry0 > ry1:
            return None
        if not (rx0 <= min(sgx, dgx) and max(sgx, dgx) <= rx1 and ry0 <= min(sgy, dgy) and max(sgy, dgy) <= ry1):
            if not _tight_roi_effective(_batch_route_enabled):
                return None
            # P3-b roi_fallback boundary fix: under the opt-in tight margin,
            # inward rounding may push a terminal cell just outside the ROI.
            # Grow the ROI to cover both anchor cells; the caller re-checks
            # disjointness against co-batched members, so safety is unchanged.
            rx0, ry0, rx1, ry1 = _expand_cell_roi_to_anchors(
                (rx0, ry0, rx1, ry1), sgx, sgy, dgx, dgy
            )
        return (rx0, ry0, rx1, ry1)

    def _undo_batch_deltas(undo_ops: List[Tuple[Any, ...]]) -> None:
        """Reverse every in-place batch delta in exact LIFO order."""
        for op in reversed(undo_ops):
            kind = op[0]
            if kind == "i16_cnt":
                _, grid_dev, li, ys, xs, cnts, roi, undo_sign = op
                scatter_add_i16_roi(ctx, grid_dev, li, ys, xs, roi, undo_sign, cnts)
            elif kind == "i16_const":
                _, grid_dev, li, ys, xs, roi, undo_delta = op
                scatter_add_i16_roi(ctx, grid_dev, li, ys, xs, roi, undo_delta)
            elif kind == "term_open":
                _, all_terms = op
                term_open_dev[all_terms[:, 0], all_terms[:, 2], all_terms[:, 1]] = 0
            elif kind == "own_via":
                _, ev_arr = op
                own_via_open_dev[ev_arr[:, 1], ev_arr[:, 0]] = 0

    # ------------------------------------------------------------------
    # P3-d · per-task overlay (explicit opt-in, default 0).  Reproduces the
    # three serial-path task overrides as ROI-confined apply/undo deltas on
    # the shared resident grids so their tasks can join the GPU batch.  Every
    # mutation is masked to the task's strict-disjoint ROI and undone in LIFO
    # order via `_undo_batch_deltas`, exactly like the existing batch deltas.
    # ------------------------------------------------------------------

    def _task_penalty_profile(task: ConnTask) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """Per-task layer penalties, mirroring serial pathfinder.py:1797-1811.

        Returns ``(task_h, task_v)`` tuples.  Only Tier-1 nets rewrite the
        penalties; every other task reuses the global ``h_mults/v_mults``.
        The batch kernel reads ``solver.h_pen/v_pen`` at launch time, so the
        caller groups launches by this profile (no CUDA source change).
        """
        nc = constraints.per_net.get(task.net)
        if nc is not None and getattr(nc, "si_tier", 3) == 1:
            task_h, task_v = list(h_mults), list(v_mults)
            ref_plane = int(getattr(nc, "reference_plane_layer", -1))
            split_pen = float(getattr(nc, "split_crossing_penalty", 0.0) or 0.0)
            for li in range(sfield.nl):
                if ref_plane >= 0 and abs(li - ref_plane) <= 1:
                    task_h[li] *= 0.82
                    task_v[li] *= 0.82
                elif split_pen > 0.0:
                    task_h[li] *= 1.0 + split_pen / 30.0
                    task_v[li] *= 1.0 + split_pen / 30.0
            return (tuple(task_h), tuple(task_v))
        return (tuple(h_mults), tuple(v_mults))

    def _apply_p3d_task_overlay(
        task: ConnTask,
        roi: Tuple[int, int, int, int],
        sgx: int, sgy: int, dgx: int, dgy: int,
        sib_tasks: List[ConnTask],
        undo_ops: List[Tuple[Any, ...]],
        existing_vias_set: Set[Tuple[int, int]],
    ) -> bool:
        """Apply one task's serial overrides inside its disjoint ROI.

        Mirrors `_route_single_task`: Tier-1 sibling-copper hard blocking with
        pad-tap escape masks, plus extra-clearance / role-repel dilated foreign
        halos.  Each scatter is ROI-confined and appended to ``undo_ops`` for
        exact LIFO restoration.  Returns False on any construction error so the
        caller can fall the whole batch back to the serial path.
        """
        net = task.net
        nc = constraints.per_net.get(net)
        strict_p2p = nc is not None and getattr(nc, "si_tier", 3) == 1
        try:
            if strict_p2p and sib_tasks:
                # Same-net sibling copper becomes a hard obstacle, except in a
                # small disc around the task's own two anchors (serial
                # pathfinder.py:1709-1739).  Beyond the ROI the scatter is a
                # no-op, which is safe because the wavefront is ROI-confined.
                esc_r = int(math.ceil(P2P_ESCAPE_RADIUS_MIL / sfield.pitch))
                yy, xx = xp.ogrid[-esc_r:esc_r + 1, -esc_r:esc_r + 1]
                disc = (yy * yy + xx * xx) <= esc_r * esc_r
                escape_masks: List[Tuple[int, int, int, int, Any]] = []
                for gx, gy in ((sgx, sgy), (dgx, dgy)):
                    y0, x0 = gy - esc_r, gx - esc_r
                    y1, x1 = gy + esc_r + 1, gx + esc_r + 1
                    cy0, cx0 = max(0, y0), max(0, x0)
                    cy1, cx1 = min(sfield.ny, y1), min(sfield.nx, x1)
                    if cy1 <= cy0 or cx1 <= cx0:
                        continue
                    sub = disc[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
                    escape_masks.append((cy0, cy1, cx0, cx1, sub))
                for st in sib_tasks:
                    for li, ys_d, xs_d in st.halo_dev:
                        keep = xp.ones(ys_d.shape, dtype=bool)
                        for cy0, cy1, cx0, cx1, sub in escape_masks:
                            inside = (ys_d >= cy0) & (ys_d < cy1) & (xs_d >= cx0) & (xs_d < cx1)
                            if bool(inside.any()):
                                idx = xp.nonzero(inside)[0]
                                loc_y = ys_d[idx] - cy0
                                loc_x = xs_d[idx] - cx0
                                keep[idx] = ~sub[loc_y, loc_x]
                        sel = xp.nonzero(keep)[0]
                        if sel.size:
                            scatter_add_i16_roi(
                                ctx, sfield.static_neck_dev, li, ys_d[sel], xs_d[sel], roi, +1,
                            )
                            undo_ops.append((
                                "i16_const", sfield.static_neck_dev, li,
                                ys_d[sel], xs_d[sel], roi, -1,
                            ))
                    if st.via_halo_dev is not None:
                        vy, vx = st.via_halo_dev
                        scatter_add_i16_roi(ctx, sfield.static_via_dev, 0, vy, vx, roi, +1)
                        undo_ops.append((
                            "i16_const", sfield.static_via_dev, 0, vy, vx, roi, -1,
                        ))
                # The serial path excludes sibling vias from `existing_vias_set`
                # for strict_p2p tasks so no shared via can become a branch tap.
                for st in sib_tasks:
                    for sv in st.vias:
                        gxy = sfield.xy_to_grid(sv.x, sv.y)
                        existing_vias_set.discard(gxy)

            if nc is not None:
                extra_need = float(getattr(nc, "extra_clearance_mil", 0.0) or 0.0)
                repel_targets = repel_by_net.get(net, {})
                if extra_need > 0.0 or repel_targets:
                    for st in tasks:
                        if st.conn_id == task.conn_id or st.net == net or not (st.tracks or st.vias):
                            continue
                        need = max(extra_need, repel_targets.get(str(st.net), 0.0))
                        if need <= 0.0:
                            continue
                        trk_parts, via_part = _dilated_halo(st, need)
                        for li, sy, sx, cnt in trk_parts:
                            scatter_add_i16_roi(
                                ctx, sfield.static_neck_dev, li, sy, sx, roi, +1, cnt,
                            )
                            undo_ops.append((
                                "i16_cnt", sfield.static_neck_dev, li, sy, sx, cnt, roi, -1,
                            ))
                        if via_part is not None:
                            scatter_add_i16_roi(
                                ctx, sfield.static_via_dev, 0,
                                via_part[0], via_part[1], roi, +1, via_part[2],
                            )
                            undo_ops.append((
                                "i16_cnt", sfield.static_via_dev, 0,
                                via_part[0], via_part[1], via_part[2], roi, -1,
                            ))
            return True
        except Exception:
            return False

    def _prepare_zero_copy_batch_task(
        task: ConnTask,
        roi: Tuple[int, int, int, int],
        p_fac: float,
        undo_ops: List[Tuple[Any, ...]],
        apply_p3d_overlay: bool = False,
        hist_dev: Optional[Any] = None,
    ) -> Tuple[Dict[str, Any], Tuple[Any, ...]]:
        """Apply this task's open-net deltas in-place masked to its disjoint cell ROI.

        Zero full-board tensor copies: every mutation is strictly confined to
        ``roi = (rx0, ry0, rx1, ry1)`` on the shared resident grids and recorded
        in ``undo_ops`` for exact restoration in ``finally:``.  When
        ``apply_p3d_overlay`` is True the serial-path per-task overrides are
        reproduced as additional ROI-confined deltas (P3-d, opt-in).
        """
        net = task.net
        rx0, ry0, rx1, ry1 = roi
        aa = fanout.anchors[task.pad_a]
        ab = fanout.anchors[task.pad_b]
        sgx, sgy = sfield.xy_to_grid(aa.x, aa.y)
        dgx, dgy = sfield.xy_to_grid(ab.x, ab.y)
        sources = [(li, sgx, sgy) for li in aa.layers]
        targets = [(li, dgx, dgy) for li in ab.layers]

        nc_task = constraints.per_net.get(net)
        task_via_cost = (
            1.0e7 if (nc_task is not None and getattr(nc_task, "forbid_via_layer_change", False))
            else via_cost
        )
        if task_via_cost < 1.0e6:
            role = normalize_role(getattr(nc_task, "role", "signal") if nc_task else "signal")
            if role not in POWER_LIKE_ROLES and role not in ("diff_pair", "high_speed", "clock"):
                task_via_cost *= SIGNAL_VIA_COST_FACTOR

        existing_vias_set: Set[Tuple[int, int]] = set(sfield.net_fanout_via_xys.get(net, ()))
        for cid in net_tasks_map[net]:
            sibling = tasks[cid]
            if sibling.conn_id != task.conn_id and sibling.vias:
                for sv in sibling.vias:
                    existing_vias_set.add(sfield.xy_to_grid(sv.x, sv.y))

        src_arr = xp.asarray(sources, dtype=xp.int32)
        tgt_arr = xp.asarray(targets, dtype=xp.int32)
        all_terms = xp.concatenate([src_arr, tgt_arr], axis=0)

        # Mirror `_switch_open_net(None -> net)` in-place inside this task's
        # disjoint cell ROI: own net pads stop blocking and routed siblings'
        # copper demand is discounted without touching any other task's ROI.
        for li, ys, xs, cnts in sfield.net_neck_stamps_dev.get(net, ()):
            scatter_add_i16_roi(ctx, sfield.static_neck_dev, li, ys, xs, roi, -1, cnts)
            undo_ops.append(("i16_cnt", sfield.static_neck_dev, li, ys, xs, cnts, roi, +1))
        for ys, xs, cnts in sfield.net_via_stamps_dev.get(net, ()):
            scatter_add_i16_roi(ctx, sfield.static_via_dev, 0, ys, xs, roi, -1, cnts)
            undo_ops.append(("i16_cnt", sfield.static_via_dev, 0, ys, xs, cnts, roi, +1))
        # Patch B: batch routing never opened this net's global context, so the
        # ROI overlay is its own first use — upload here, idempotent.
        sfield.ensure_extra_stamps_dev(net)
        for li, ys, xs, cnts in sfield.net_extra_neck_stamps_dev.get(net, ()):
            scatter_add_i16_roi(ctx, sfield.static_neck_dev, li, ys, xs, roi, +1, cnts)
            undo_ops.append(("i16_cnt", sfield.static_neck_dev, li, ys, xs, cnts, roi, -1))
        for ys, xs, cnts in sfield.net_extra_via_stamps_dev.get(net, ()):
            scatter_add_i16_roi(ctx, sfield.static_via_dev, 0, ys, xs, roi, +1, cnts)
            undo_ops.append(("i16_cnt", sfield.static_via_dev, 0, ys, xs, cnts, roi, -1))
        for cid in net_tasks_map[net]:
            sibling = tasks[cid]
            if cid != task.conn_id and (sibling.tracks or sibling.vias):
                for li, ys, xs in sibling.halo_dev:
                    scatter_add_i16_roi(ctx, demand_trk_dev, li, ys, xs, roi, -1)
                    undo_ops.append(("i16_const", demand_trk_dev, li, ys, xs, roi, +1))
                if sibling.via_halo_dev is not None:
                    vys, vxs = sibling.via_halo_dev
                    scatter_add_i16_roi(ctx, demand_via_dev, 0, vys, vxs, roi, -1)
                    undo_ops.append(("i16_const", demand_via_dev, 0, vys, vxs, roi, +1))

        # P3-d: reproduce the serial path's per-task overrides inside this
        # task's disjoint ROI.  The helper returns False on any construction
        # error; the caller then discards the whole batch's undo log and falls
        # back to serial, so a partially-applied overlay can never leak.
        if apply_p3d_overlay:
            sib_tasks = [
                tasks[cid] for cid in net_tasks_map[net]
                if cid != task.conn_id and (tasks[cid].tracks or tasks[cid].vias)
            ]
            if not _apply_p3d_task_overlay(
                task, roi, sgx, sgy, dgx, dgy, sib_tasks, undo_ops, existing_vias_set,
            ):
                raise RuntimeError(
                    f"P3-d overlay construction failed for task {task.conn_id} ({net})"
                )

        term_open_dev[all_terms[:, 0], all_terms[:, 2], all_terms[:, 1]] = 1
        undo_ops.append(("term_open", all_terms))

        _own_mv_roi = [
            (vx, vy) for vx, vy in _v2_microvia_cells.get(net, ())
            if rx0 <= vx <= rx1 and ry0 <= vy <= ry1
        ]
        ev_in_roi = list(dict.fromkeys(
            [(vx, vy) for vx, vy in existing_vias_set if rx0 <= vx <= rx1 and ry0 <= vy <= ry1]
            + _own_mv_roi
        ))
        if ev_in_roi:
            ev_arr = xp.asarray(ev_in_roi, dtype=xp.int32)
            own_via_open_dev[ev_arr[:, 1], ev_arr[:, 0]] = 1
            undo_ops.append(("own_via", ev_arr))

        wide_pen = 1.8 if task.target_w >= base_neck_w + 4.0 else 1.0
        spec: Dict[str, Any] = {
            "sources_arr_dev": src_arr,
            "targets_arr_dev": tgt_arr,
            "hard_perm_dev": sfield.hard_perm_dev,
            "hard_hole_dev": sfield.hard_hole_dev,
            "static_neck_dev": sfield.static_neck_dev,
            "static_wide_dev": sfield.static_wide_dev,
            "static_via_dev": sfield.static_via_dev,
            "demand_trk_dev": demand_trk_dev,
            "demand_via_dev": demand_via_dev,
            "demand_drl_dev": demand_drl_dev,
            "term_open_dev": term_open_dev,
            "own_via_open_dev": own_via_open_dev,
            # pkgB hook · GPUROUTER_HR_ORDER / GPUROUTER_HR_DIFF / GPUROUTER_HR_BUNDLE (wiring
            # step 1): an effective history grid handed in by the caller, else ``history_dev``
            # itself, the very object the batch kernel always received.
            "history_dev": history_dev if hist_dev is None else hist_dev,
            "via_cost": task_via_cost,
            "p_fac": p_fac,
            "wide_pen": wide_pen,
            "strict_hard": False,
            "roi": roi,
        }
        return spec, (aa, ab, sgx, sgy, existing_vias_set)

    def _route_first_round_batched(ids: List[int], p_fac: float, progress: Optional[Any],
                                   hist_dev: Optional[Any] = None) -> None:
        _switch_open_net(None)
        solver.set_layer_penalties(h_mults, v_mults)
        p3d_active = _p3d_overlay_effective(_batch_route_enabled)
        # pkgB hook · GPUROUTER_HR_ORDER / GPUROUTER_HR_DIFF / GPUROUTER_HR_BUNDLE (wiring
        # step 1): the one history grid every spec of this call reads (a batch launch needs all
        # its specs to share one ``history_dev`` object).  A grid handed in by the caller is
        # used as given; otherwise the reserve bands are folded in once per call, which is
        # ``history_dev`` itself while no band is placed.
        _pb_hist = history_dev if hist_dev is None else hist_dev
        if hist_dev is None and _pb_ov is not None:
            _pb_hist = _pb_ov.batch_history(history_dev)
        eligible = [cid for cid in ids if _batch_eligible(tasks[cid])]
        batch_stats["eligible"] = len(eligible)
        batch_stats["ineligible"] = len(ids) - len(eligible)

        done: Set[int] = set()
        prep_sec = 0.0
        gpu_sec = 0.0
        commit_sec = 0.0
        peak_used = 0.0
        peak_total = 0.0

        if len(eligible) >= 2:
            t_plan = time.perf_counter()
            plan = plan_batches(
                board, [tasks[cid] for cid in eligible], fanout,
                max_batch=batch_max_size, margin_mil=batch_margin_mil,
                preserve_order=True,
            )
            prep_sec += time.perf_counter() - t_plan
            batch_stats["planned_batches"] = len(plan.batches)

            for batch in plan.batches:
                if len(batch) < 2:
                    batch_stats["singleton_fallbacks"] += len(batch)
                    continue

                t_roi = time.perf_counter()
                admitted: List[Tuple[ConnTask, Tuple[int, int, int, int]]] = []
                admitted_rois: List[Tuple[int, int, int, int]] = []
                for cid in batch:
                    task = tasks[cid]
                    aa = fanout.anchors[task.pad_a]
                    ab = fanout.anchors[task.pad_b]
                    sgx, sgy = sfield.xy_to_grid(aa.x, aa.y)
                    dgx, dgy = sfield.xy_to_grid(ab.x, ab.y)
                    cell_roi = _mil_roi_to_cell_roi(plan.roi_by_task[cid], sgx, sgy, dgx, dgy)
                    if cell_roi is None:
                        continue
                    ax0, ay0, ax1, ay1 = cell_roi
                    if any(
                        not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)
                        for bx0, by0, bx1, by1 in admitted_rois
                    ):
                        continue
                    admitted.append((task, cell_roi))
                    admitted_rois.append(cell_roi)
                prep_sec += time.perf_counter() - t_roi

                if len(admitted) < 2:
                    batch_stats["singleton_fallbacks"] += len(admitted)
                    continue

                undo_ops: List[Tuple[Any, ...]] = []
                prepared: List[Tuple[ConnTask, Dict[str, Any], Tuple[Any, ...]]] = []
                results: Optional[List[Any]] = None
                try:
                    t_p = time.perf_counter()
                    for task, cell_roi in admitted:
                        spec, commit_ctx = _prepare_zero_copy_batch_task(
                            task, cell_roi, p_fac, undo_ops, apply_p3d_overlay=p3d_active,
                            hist_dev=_pb_hist,
                        )
                        prepared.append((task, spec, commit_ctx))
                    prep_sec += time.perf_counter() - t_p

                    batch_stats["batches"] += 1
                    batch_stats["batch_tasks"] += len(prepared)
                    if p3d_active:
                        batch_stats["p3d_overlay_batched"] += len(prepared)

                    t_g = time.perf_counter()
                    if p3d_active:
                        # Tier-1 layer penalties are per-task in the serial
                        # path; the batch kernel reads solver.h_pen/v_pen at
                        # launch time.  Group tasks by penalty profile and
                        # launch one kernel per group, restoring the global
                        # penalties afterwards.  On M4 all Tier-1 nets share
                        # the identity profile, so this is a single launch.
                        groups: Dict[
                            Tuple[Tuple[float, ...], Tuple[float, ...]], List[int]
                        ] = {}
                        for idx, (task, _, _) in enumerate(prepared):
                            groups.setdefault(_task_penalty_profile(task), []).append(idx)
                        batch_stats["p3d_layer_groups"] += len(groups)
                        results = [None] * len(prepared)
                        try:
                            for (hp, vp), idxs in groups.items():
                                solver.set_layer_penalties(hp, vp)
                                group_results = solver.route_batch_resident_gpu(
                                    [prepared[i][1] for i in idxs]
                                )
                                for i, r in zip(idxs, group_results):
                                    results[i] = r
                        finally:
                            solver.set_layer_penalties(h_mults, v_mults)
                    else:
                        results = solver.route_batch_resident_gpu(
                            [spec for _, spec, _ in prepared]
                        )
                    gpu_sec += time.perf_counter() - t_g
                    u_mb, tot_mb = _sample_cupy_mem()
                    if u_mb > peak_used:
                        peak_used = u_mb
                    if tot_mb > peak_total:
                        peak_total = tot_mb
                except Exception as exc:
                    results = None
                    print(
                        f"  [{board.name} batch_routing] batch exception fallback "
                        f"({len(admitted)} tasks): {type(exc).__name__}: {exc}",
                        file=sys.stderr, flush=True,
                    )
                finally:
                    t_u = time.perf_counter()
                    _undo_batch_deltas(undo_ops)
                    prep_sec += time.perf_counter() - t_u

                if results is None or len(results) != len(prepared):
                    batch_stats["exception_fallbacks"] += len(admitted)
                    continue

                t_c = time.perf_counter()
                for (task, _, commit_ctx), gpath in zip(prepared, results):
                    if gpath is None:
                        batch_stats["roi_fallbacks"] += 1
                        continue
                    _commit_batch_path(task, gpath, *commit_ctx)
                    _apply_task_copper_demand(task, +1)
                    _apply_task_drill_demand(task, +1)
                    batch_stats["hits"] += 1
                    done.add(task.conn_id)
                    if progress is not None:
                        progress.task_done(task.net, True)
                commit_sec += time.perf_counter() - t_c

        # Group all remaining tasks (ineligible, planner-skipped, singletons,
        # ROI misses, and batch-exception fallbacks) by net before closing the
        # net context once at the end.
        pending_serial = [cid for cid in ids if cid not in done]
        batch_stats["serial_fallbacks"] = len(pending_serial)
        t_s = time.perf_counter()
        if pending_serial:
            pending_serial.sort(
                key=lambda cid: (-tasks[cid].priority, tasks[cid].net, tasks[cid].span_mil, cid)
            )
            _pb_order_b, _pb_defer_b = _pb_pass(pending_serial) if _pb_pairs_plan else (pending_serial, ())
            for cid in _pb_order_b:
                t = tasks[cid]
                _switch_open_net(t.net)
                if t.tracks or t.vias:
                    if _pb_any:
                        _pb_before_rip(cid)
                    _apply_task_drill_demand(t, -1)
                    t.tracks.clear()
                    t.vias.clear()
                    t.halo_dev.clear()
                    t.via_halo_dev = None
                    t.drill_dev = None
                    t.tree_nodes.clear()
                ok = _pb_route(t, p_fac=p_fac, strict_hard_block=False,
                               defer_band=(cid in _pb_defer_b))
                if progress is not None:
                    progress.task_done(t.net, ok)
            _switch_open_net(None)
        serial_sec = time.perf_counter() - t_s

        u_end, tot_end = _sample_cupy_mem()
        batch_stats["prep_sec"] = round(prep_sec, 3)
        batch_stats["gpu_sec"] = round(gpu_sec, 3)
        batch_stats["commit_sec"] = round(commit_sec, 3)
        batch_stats["serial_sec"] = round(serial_sec, 3)
        batch_stats["cupy_used_mb"] = u_end
        batch_stats["cupy_total_mb"] = tot_end
        batch_stats["cupy_peak_used_mb"] = round(max(peak_used, u_end), 2)
        batch_stats["cupy_peak_total_mb"] = round(max(peak_total, tot_end), 2)

    # ------------------------------------------------------------------
    # PathFinder Negotiation Loop (Net-Grouped One-by-One Rip-Up & Reroute)
    # ------------------------------------------------------------------
    p_fac = 4.0
    iter_history = []
    prev_conflicts = -1
    prev_it_rec: Optional[Dict[str, Any]] = None  # A1 shadow snapshot input (O(1))
    stagnant_rounds = 0
    dirty_ids: List[int] = sorted(
        range(len(tasks)),
        key=lambda cid: (-tasks[cid].priority, tasks[cid].net, tasks[cid].span_mil, cid),
    )
    # retryfix · GPUROUTER_RETRY_RIPPED: every conn_id that had copper at the
    # end of the prestage or of some round; the endgame clean retry below gives
    # the ones that ended empty one last chance.  With the switch off the set
    # stays empty and is never written or read.
    ever_routed: Set[int] = set()

    def _ripup_dirty(cid_list: List[int]) -> None:
        """Tear down each dirty task's prior copper before re-routing it.

        Exact copy of the serial loop's pre-route block so the all-iterations
        batch path starts from identical state.  Only used by P3-a.
        """
        for cid in cid_list:
            t = tasks[cid]
            _switch_open_net(t.net)
            if t.tracks or t.vias:
                # pkgB hook · GPUROUTER_HR_DIFF (wiring step 3, PB6): a pair about to be ripped
                # gives up its reserve band first.  OFF: ``_pb_n_of_p`` is empty, no band exists.
                if _pb_any:
                    _pb_before_rip(cid)
                # While `t.net` is open, copper demand is ALREADY subtracted;
                # only drill demand needs an explicit removal here.
                _apply_task_drill_demand(t, -1)
                t.tracks.clear()
                t.vias.clear()
                t.halo_dev.clear()
                t.via_halo_dev = None
                t.drill_dev = None
                t.tree_nodes.clear()

    # pkgB hook · GPUROUTER_HR_ORDER / HR_DIFF / HR_BUNDLE (wiring steps 2–6): the one serial
    # entry of package B (design 3.3) and what hangs on it.  The prestage, the serial rounds and
    # the batch tail route through ``_pb_route``; S6-2 and legalisation keep calling
    # ``_route_single_task`` directly (the bands are gone by then, PB8).  With the switches off
    # the field is None and there is no band: ``_pb_route`` is ``_route_single_task`` with the
    # drill demand booked after a success, as in the rounds.
    _pb_active_field = None               # a field given by the caller (bundle attraction)
    # v2.0 战线 3: 管廊成员专属车道槽之外，组外普通信号在管廊区的软避让罚分
    # (CostOverlay.effective(other=...) 只作用于 ROI，因此仅影响该成员所在 ROI 的组外信号)。
    _hc_avoid: Optional[Dict[str, Any]] = None
    _hc_avoid_cache: Dict[str, Dict[str, Any]] = {}
    # 2026-12-22 收口: HR_BUNDLE=1 now routes a bus group on its first member's dominant layer:
    # the following members get a wrong-layer penalty (×2.0) on other layers, and the attraction
    # ring keeps the validated 0.7 multiplier (human_bundle.RING_MULT).  Both are built into
    # HR_BUNDLE; the four temporary experiment switches (HR_BUNDLE_ANON / LAYER / LAYER_MULT /
    # ATTRACT_MULT) were removed after the v8 five-arm sweep.  With HR_BUNDLE=0 the preferred
    # layer stays None and the constants are never used, so the off path is byte-identical.
    _pb_pref_layer: Optional[int] = None
    _pb_layer_mult = 2.0
    _pb_attract_mult = 0.7

    def _pb_shadow_field(p_task, n_task):
        """The field N is routed under while P has copper (D1): the ring beside P at 0.6, the rest
        of the ROI at 1.3 (human_diffpair).  ``CostOverlay.effective`` makes a ring cell
        ``history x mult_ring x mult_other``, so the ring multiplier is handed over divided by
        ``mult_other``: the module's numbers, ring 0.6 and not 0.78 (human_diffpair.md 1.5)."""
        gap = _hd.pair_gap(constraints.per_net, p_task.net, n_task.net, r.clearance_track_track)
        fld = _hd.entry_shadow_field(p_task, gap, sfield.pitch, p_width_mil=base_neck_w,
                                     n_width_mil=base_neck_w, origin=(sfield.ox, sfield.oy),
                                     bounds=(sfield.nx, sfield.ny))
        if fld is None or not fld["ring"]:
            return None
        _pb_info["shadow_fields"] += 1
        return dict(fld, mult_ring=float(fld["mult_ring"]) / float(fld["mult_other"]))

    def _pb_attract_field(mates, task=None):
        """The bundle attraction field of one member: the ring beside the members already routed
        in this pass (human_bundle, 0.7).  One ring per member width, the
        union of them is the field.  ``mates`` is a non-empty list of ConnTask; ``task`` is the
        member about to be routed (its own width sets the ring distance, as in design 5.3: ring
        centre = 0.5*member width + clearance + 0.5*this task width)."""
        segs_by_w: Dict[float, List[Tuple[int, float, float, float, float]]] = {}
        for m in mates:
            for li, x0, y0, x1, y1 in _hb.track_segments(m):
                segs_by_w.setdefault(float(base_neck_w), []).append((li, x0, y0, x1, y1))
        tw = float(getattr(task, "neck_w", base_neck_w) or base_neck_w)
        fields = []
        for w in sorted(segs_by_w):
            f = _hb.entry_attract_field(
                segs_by_w[w], w, sfield.pitch,
                r.clearance_track_track + 0.5 * tw,
                halfwidth_mil=sfield.pitch, mult_ring=_pb_attract_mult,
                origin=(sfield.ox, sfield.oy), bounds=(sfield.nx, sfield.ny))
            if f is not None and f.get("ring"):
                fields.append(f)
        if not fields:
            return None
        _pb_info["bundle_attract_fields"] = _pb_info.get("bundle_attract_fields", 0) + 1
        return _pb_hov.merge_rings(fields)

    def _pb_field(task):
        """This call's transient field; None with the switches off."""
        if not _pb_any:
            return None
        if _pb_active_field is not None:
            return _pb_active_field
        p_cid = _pb_p_of_n.get(task.conn_id)      # default rule: this is N and P has copper
        if p_cid is None or not (tasks[p_cid].tracks or tasks[p_cid].vias):
            return None
        fld = _pb_shadow_field(tasks[p_cid], task)
        if fld is not None and _pb_ov.has_band(p_cid):   # never against its own pair's band
            fld["exclude_pair"] = p_cid
        return fld

    def _pb_place_band(task, defer=False):
        """Both of a pair have copper: estimate the meander and place the soft reserve band (x3,
        D2 and D4).  One band per pair.  ``defer``: the partner is still to be routed in this
        pass (P first, N right after), so its copper is stale -- N's call places the band."""
        p_cid = task.conn_id if task.conn_id in _pb_n_of_p else _pb_p_of_n.get(task.conn_id)
        if p_cid is None or defer or _pb_ov.has_band(p_cid):
            return
        p_task, n_task = tasks[p_cid], tasks[_pb_n_of_p[p_cid]]
        if not ((p_task.tracks or p_task.vias) and (n_task.tracks or n_task.vias)):
            return
        res = _hd.entry_pair_reserve(
            p_task, n_task, sfield.pitch, per_net=constraints.per_net,
            clearance_mil=r.clearance_track_track, free=_pb_free,
            origin=(sfield.ox, sfield.oy), bounds=(sfield.nx, sfield.ny), pads=board)
        if res is None:
            return
        reason = str(res.get("reason") or "")
        _pb_info["band_reasons"][reason] = _pb_info["band_reasons"].get(reason, 0) + 1
        band = res.get("band")
        if band:
            _pb_ov.push_band(p_cid, band)
            _pb_info["bands_placed"] += 1

    def _pb_before_rip(cid):
        """A pair is about to be ripped (PB6, D3): its band goes first, so the pair is not routed
        against its own band; ``_pb_route`` places it again once both have copper."""
        p_cid = cid if cid in _pb_n_of_p else _pb_p_of_n.get(cid)
        if p_cid is not None and _pb_ov.has_band(p_cid):
            _pb_ov.release_band(p_cid)

    def _pb_pass(ids):
        """One serial pass: (its order, the pairs whose P and N are both in it).  PB7: every pair
        with P right before N.  OFF: the very list given, and nothing to defer."""
        if not _pb_pairs_plan:
            return ids, ()
        idset = set(ids)
        return (_ho.pair_adjacent_order(ids, _pb_pairs_plan),
                frozenset(p for p, n in _pb_pairs_plan if p in idset and n in idset))

    def _pb_route(task, p_fac, strict_hard_block, full_board_roi=False, defer_band=False,
                  mates=None, cid_override=None):
        nonlocal _pb_active_field, _pb_pref_layer, _hc_avoid
        cid = int(task.conn_id) if cid_override is None else int(cid_override)
        fld = None
        if _pb_any:
            if mates:
                fld = _pb_attract_field(mates, task)
            if fld is None:
                fld = _pb_field(task)
        # v2.0 战线 3: 管廊成员用专属车道槽引导场；组外信号在管廊区受软避让罚分。
        _hc_avoid = None
        if _hc_on and cid in _hc_by_cid:
            _hc_info = _hc_by_cid[cid]
            _hc_cf = _hc.corridor_field(
                _hc_info["corridor"], cid, sfield.pitch, (sfield.ox, sfield.oy),
                (sfield.nx, sfield.ny), sfield.nl)
            if _pb_ov is not None:
                _hc_rings = tuple(_hc_cf["rings"])
                _hc_other = float(_hc_cf["other"])
                _hc_ex = fld.get("exclude_pair") if isinstance(fld, dict) else None
                # HR_BUNDLE 的吸引环并入管廊引导场（同一次 effective 调用，不叠乘）
                if isinstance(fld, dict) and fld.get("rings"):
                    _hc_rings += tuple(_pb_hov.rings_of(fld))
                    _hc_other = max(_hc_other, float(fld.get("mult_other", 1.0)))
                fld = {"rings": _hc_rings, "mult_other": _hc_other}
                if _hc_ex is not None:
                    fld["exclude_pair"] = _hc_ex
                # 管廊成员本身已在专属车道得到低代价吸引，不再叠加组外避让罚分
                _pb_info["corridor_fields"] = _pb_info.get("corridor_fields", 0) + 1
        elif _hc_on and _hc_corridors and _pb_ov is not None:
            # 组外普通信号：若其两端锚点落进某条已规划管廊的影响带，
            # 对其 ROI 内的管廊区施加温和罚分，避免零散信号斜劈切断管廊。
            _hc_aa = fanout.anchors[task.pad_a]
            _hc_ab = fanout.anchors[task.pad_b]
            _hc_mx = 0.5 * (_hc_aa.x + _hc_ab.x)
            _hc_my = 0.5 * (_hc_aa.y + _hc_ab.y)
            for _hc_c in _hc_corridors:
                _hc_pts = _hc_c["trunk"]
                _hc_pad = 0.5 * _hc_c["width_mil"] + _hc.AVOID_MARGIN_MIL + 50.0
                if (min(p[0] for p in _hc_pts) - _hc_pad <= _hc_mx <= max(p[0] for p in _hc_pts) + _hc_pad
                        and min(p[1] for p in _hc_pts) - _hc_pad <= _hc_my <= max(p[1] for p in _hc_pts) + _hc_pad):
                    _hc_key = _hc_c["gid"]
                    if _hc_key not in _hc_avoid_cache:
                        _hc_avoid_cache[_hc_key] = _hc.avoid_field(
                            _hc_c, sfield.pitch, (sfield.ox, sfield.oy), (sfield.nx, sfield.ny))
                    _hc_avoid = _hc_avoid_cache[_hc_key]
                    break
        _pb_active_field = fld
        if _pb_pref_layer is None and mates:
            # the group's preferred layer = the dominant layer of the members already routed
            from collections import Counter
            _lay = Counter(_hb.dominant_layer(m) for m in mates if _hb.dominant_layer(m) is not None)
            _pb_pref_layer = _lay.most_common(1)[0][0] if _lay else None
        try:
            ok = _route_single_task(task, p_fac, strict_hard_block, full_board_roi, pb_field=fld)
        finally:
            _pb_active_field = None
            _pb_pref_layer = None
            _hc_avoid = None
        if ok:
            # as in the rounds: while ``task.net`` stays open only drill demand is booked,
            # copper demand commits on the next ``_switch_open_net``
            _apply_task_drill_demand(task, +1)
            if _pb_any:
                _pb_place_band(task, defer_band)
        return ok

    def _pb_run_prestage(order: List[int], p_fac: float) -> None:
        """The prestage: each task of ``order`` serially, on the still empty board (design 3.4).

        No ``progress`` calls: reporting it as round 0 is unverified in the UI (design 10.2)
        and the prestage is short; one summary line goes to stderr instead (stdout is the
        protocol port).  ``_route_single_task`` switches to each task's net itself, so P's copper
        is committed before N starts, exactly as in the serial rounds.

        HR_BUNDLE: each bus group is routed one member after another in the plan's order, the
        i-th member under the attraction field of the members already routed (``mates``).
        """
        t_pre = time.perf_counter()
        routed = 0
        seg: Dict[str, List[int]] = {}
        # position of each bus member in its group (so it sees the earlier members only)
        bus_before: Dict[int, List[int]] = {}
        for g in _pb_bus_plan:
            for i, cid in enumerate(g):
                bus_before[int(cid)] = [int(c) for c in g[:i]]
        for cid in order:
            mates = [tasks[c] for c in (bus_before.get(int(cid)) or [])]
            ok = _pb_route(tasks[cid], p_fac, strict_hard_block=False, mates=mates or None)
            routed += int(ok)
            cnt = seg.setdefault(str(_pb_seg_of.get(cid, "other")), [0, 0])
            cnt[0] += 1
            cnt[1] += int(ok)
        _switch_open_net(None)                 # commits the copper demand of the last task's net
        _pb_info["prestage"] = {"order": len(order), "routed": routed, "unrouted": len(order) - routed,
                                "sec": round(time.perf_counter() - t_pre, 3), "segments": seg}
        print(
            f"  [{board.name} pkgB_prestage] order={len(order)} routed={routed} "
            f"unrouted={len(order) - routed} ({_pb_info['prestage']['sec']}s)",
            file=sys.stderr, flush=True,
        )

    # pkgB hook · GPUROUTER_HR_ORDER / GPUROUTER_HR_DIFF (wiring step 2, PB4): the prestage --
    # decoupling loops under HR_ORDER, then the diff pairs P before N under HR_DIFF, then the
    # bus groups under HR_ORDER + HR_BUNDLE -- before the first round, then its tasks leave
    # ``dirty_ids``.  Leaving them in would undo the prestage: the batch path re-routes whatever
    # it did not batch, in its own order.  A prestage task that is still unrouted comes back
    # through ``unrouted_ids`` (retried in the first three rounds), a conflicted one through
    # ``bad_ids``; either way it is routed serially again (PB3) with its via discount (PB1).
    # OFF: ``_pb_prestage`` is empty, ``dirty_ids`` is the very same list.
    if _pb_prestage:
        _pb_run_prestage(_pb_prestage, p_fac)
        dirty_ids = [cid for cid in dirty_ids if cid not in _pb_exclude]
    if _RETRY_RIPPED_ENABLED:
        ever_routed.update(t.conn_id for t in tasks if t.tracks or t.vias)

    # pkgB hook · GPUROUTER_HR_BUNDLE (wiring step 5): the same-layer groups, frozen once the
    # first round has committed copper (design 5.1), and the per-group reroute counters.  OFF:
    # both stay empty and nothing in the loop below runs.
    _pb_groups: List[Dict[str, Any]] = []
    _pb_counts: Dict[str, int] = {}
    _pb_time_budget = 1200.0
    if _pb_bundle_on:
        try:
            _pb_time_budget = float(os.environ.get("GPUROUTER_HR_TIME_BUDGET_SEC", "1200"))
        except (TypeError, ValueError):
            _pb_time_budget = 1200.0
    probe_hotspots: List[Tuple[int, float, float]] = []
    _probe_deadline = (t0 + float(time_budget_s)) if (time_budget_s is not None and time_budget_s > 0) else None
    _probe_timed_out = False

    for it in range(1, max_iters + 1):
        # 2026-12-22 面板「停止」即时取消：只在轮次边界检查，duck-typed，
        # 没有 should_stop 的离线跑臂/单测完全不受影响（正常输出逐字节不变）。
        _should_stop = getattr(progress, "should_stop", None)
        if _should_stop is not None and _should_stop():
            raise RoutingCancelled("routing cancelled at round %d" % it)
        license_policy.heartbeat_or_abort()
        t_it = time.perf_counter()
        # pkgB hook · GPUROUTER_HR_BUNDLE (wiring step 5, PB5): a same-layer bus group with a
        # dirty member is ripped whole and rerouted serially, in group order, each member under
        # the attraction field of the members already routed.  At most MAX_GROUP_REROUTES (2)
        # times per group; after that the group's dirty members fall back to the single-net
        # logic.  OFF (or after the time budget): ``_pb_gorder`` is empty and ``_pb_rest`` is the
        # very ``dirty_ids`` list.
        _pb_gorder: List[int] = []
        if _pb_groups and dirty_ids and (time.perf_counter() - t0) < _pb_time_budget:
            _pb_gp = _hb.entry_plan_group_reroute(dirty_ids, _pb_groups, _pb_counts)
            if _pb_gp is not None:
                _pb_counts = _pb_gp["counts"]
                _pb_gorder = list(_pb_gp["order"])
                if _pb_gorder:
                    _pb_info["bundle_reroutes"] += 1
                    _pb_info["bundle_members"] += len(_pb_gorder)
        _pb_gset = set(_pb_gorder)
        _pb_rest = ([c for c in dirty_ids if c not in _pb_gset] if _pb_gorder else dirty_ids)
        if progress is not None:
            progress.start_round(it, max_iters, len(_pb_gorder) + len(_pb_rest))
        _batch_this_iter = _batch_route_enabled and dirty_ids and (it == 1 or _BATCH_ALL_ITERS)
        if _pb_gorder:
            _ripup_dirty(_pb_gorder)
            # only same-group members already routed count as mates (a wrong-group mate would
            # give the attraction field / layer preference the wrong geometry)
            _pb_gid_of = _hb.group_map(_pb_groups)
            for _pb_i, cid in enumerate(_pb_gorder):
                t = tasks[cid]
                _switch_open_net(t.net)
                if t.tracks or t.vias:
                    _apply_task_drill_demand(t, -1)
                    t.tracks.clear()
                    t.vias.clear()
                    t.halo_dev.clear()
                    t.via_halo_dev = None
                    t.drill_dev = None
                    t.tree_nodes.clear()
                _pb_g = _pb_gid_of.get(int(cid))
                _pb_mates = [tasks[c] for c in _pb_gorder[:_pb_i]
                             if _pb_g is not None and _pb_gid_of.get(int(c)) == _pb_g]
                ok = _pb_route(t, p_fac, strict_hard_block=False,
                               mates=_pb_mates or None, cid_override=cid)
                if progress is not None:
                    progress.task_done(t.net, ok)
            _switch_open_net(None)
        if _batch_this_iter:
            if it > 1:
                # P3-a: mirror the serial rip-up exactly before batching later
                # rounds; sibling/via state fed to each batch spec is the
                # post-ripup state, and unsafe batches fall back to serial.
                _ripup_dirty(_pb_rest)
            _route_first_round_batched(_pb_rest, p_fac, progress)
        else:
            _pb_order, _pb_defer = _pb_pass(_pb_rest) if _pb_pairs_plan else (_pb_rest, ())
            for cid in _pb_order:
                if _probe_deadline is not None and time.perf_counter() >= _probe_deadline:
                    _probe_timed_out = True
                    break
                t = tasks[cid]
                _switch_open_net(t.net)
                if t.tracks or t.vias:
                    # Note: while `t.net` is open, `t`'s copper demand is ALREADY subtracted! Only remove drill demand!
                    _apply_task_drill_demand(t, -1)
                    t.tracks.clear()
                    t.vias.clear()
                    t.halo_dev.clear()
                    t.via_halo_dev = None
                    t.drill_dev = None
                    t.tree_nodes.clear()
                if _pb_any:
                    _pb_before_rip(cid)
                ok = _pb_route(t, p_fac=p_fac, strict_hard_block=False,
                               defer_band=(cid in _pb_defer))
                if progress is not None:
                    progress.task_done(t.net, ok)
        _switch_open_net(None)
        # retryfix · GPUROUTER_RETRY_RIPPED: snapshot the round's commit state
        # (serial tail and batch commits alike) while every context is closed.
        if _RETRY_RIPPED_ENABLED:
            ever_routed.update(t.conn_id for t in tasks if t.tracks or t.vias)

        t_conf = time.perf_counter()
        bad_ids, hotspots = detect_conflicting_task_ids(board, fanout, tasks, static_cache)
        if hotspots:
            for _hs in hotspots:
                if len(probe_hotspots) < 400:
                    probe_hotspots.append((int(_hs[0]), float(_hs[1]), float(_hs[2])))
        if _batch_this_iter:
            batch_stats["conflict_sec"] = round(time.perf_counter() - t_conf, 3)
            # P3-a: emit one stats line per batched iteration.  it==1 keeps the
            # historical text verbatim; later rounds add an `iter=` prefix in
            # the new, opt-in-only multi-round mode (default OFF => never).
            prefix = f"  [{board.name} batch_routing]" + (f" iter={it}" if it > 1 else "")
            print(
                f"{prefix} eligible={batch_stats['eligible']} "
                f"ineligible={batch_stats['ineligible']} batches={batch_stats['batches']} "
                f"hits={batch_stats['hits']} roi_fb={batch_stats['roi_fallbacks']} "
                f"exc_fb={batch_stats['exception_fallbacks']} "
                f"prep={batch_stats['prep_sec']}s gpu={batch_stats['gpu_sec']}s "
                f"serial={batch_stats['serial_sec']}s conflict={batch_stats['conflict_sec']}s "
                f"cupy_used={batch_stats['cupy_used_mb']}MB/{batch_stats['cupy_total_mb']}MB "
                f"(peak={batch_stats['cupy_peak_used_mb']}MB/{batch_stats['cupy_peak_total_mb']}MB)",
                file=sys.stderr, flush=True,
            )
        unrouted_ids = [t.conn_id for t in tasks if not t.tracks and not t.vias]
        if progress is not None:
            progress.set_conflicts(len(bad_ids) + len(unrouted_ids))
        it_rec = {
            "iter": it,
            "rerouted": len(dirty_ids),
            "conflicts": len(bad_ids),
            "unrouted": len(unrouted_ids),
            "p_fac": round(p_fac, 2),
            "sec": round(time.perf_counter() - t_it, 2),
        }
        # A1 · Append-only shadow telemetry.  Gate OFF returns None and leaves
        # it_rec and the stderr line exactly as before.  Gate ON adds one extra
        # key (`_shadow`) to this iter_history row plus a stderr suffix; neither
        # feeds the breaks below.  C1-C4 are CONTINUE conditions and
        # should_stop_shadow = not(C1∧C2∧C3∧C4) (C5 floor) — see the comment at
        # the module top and the truth-table report
        # scratch/task_convergence_shadow_20261212/收敛判据极性修正_二次独立只读复核_20261212.md §2.
        shadow = _shadow_record_for_iter(it_rec, prev_it_rec)
        if shadow is not None:
            it_rec[_SHADOW_TELEMETRY_KEY] = shadow
        iter_history.append(it_rec)
        prev_it_rec = it_rec
        # P1-A (opt-in): return cached pool blocks at the iteration boundary so
        # transient peaks do not stay resident and inflate the board-scale VRAM
        # footprint.  OFF path makes no CuPy call and is byte-for-byte unchanged.
        if _vram_arena.TRIM_ENABLED and ctx.use_gpu:
            _vram_arena.sample_pool(xp)
            _vram_arena.trim(xp)
        # Diagnostics MUST go to stderr: stdout is the wire protocol for the
        # MCP server (`python -m gpurouter.mcp_server`) and for any pipeline
        # that parses machine-readable output.  A bare print() here corrupted
        # the JSON-RPC stream on the very first `gpurouter_route` call.
        print(
            _format_iter_line(
                board.name, it, len(dirty_ids), len(bad_ids), len(unrouted_ids),
                it_rec["sec"], shadow,
            ),
            file=sys.stderr, flush=True,
        )

        if not bad_ids and not unrouted_ids:
            break
        if not bad_ids and it >= 2:
            break
        if _probe_timed_out or (_probe_deadline is not None and time.perf_counter() >= _probe_deadline):
            _probe_timed_out = True
            break
        # Stagnation guard: once a round shaves off less than 8% of the
        # conflicts, the remaining rounds only burn GPU seconds (the observed
        # 59 -> 49 -> 48 -> 49 tail). Hand over to legalization.
        if prev_conflicts > 0 and len(bad_ids) >= prev_conflicts * 0.92:
            stagnant_rounds += 1
        else:
            stagnant_rounds = 0
        prev_conflicts = len(bad_ids)
        # P3-b: the default path keeps the historical single-round guard.  Only
        # the opt-in all-iterations batch mode tolerates two consecutive
        # sub-8% rounds, avoiding the false convergence seen at batch
        # iter1->iter2 (4.3% drop) that cost 0.45pp of route completion.
        if _should_break_stagnation(
            stagnant_rounds, prev_conflicts, len(bad_ids),
            _batch_all_iters_effective(_batch_route_enabled),
        ):
            break

        h_rad = max(2, int(round(8.0 / sfield.pitch)))
        for h_l, hx, hy in hotspots:
            gx, gy = sfield.xy_to_grid(hx, hy)
            x0, x1 = max(0, gx - h_rad), min(sfield.nx - 1, gx + h_rad)
            y0, y1 = max(0, gy - h_rad), min(sfield.ny - 1, gy + h_rad)
            history_dev[h_l, y0 : y1 + 1, x0 : x1 + 1] += 1.6

        for cid in bad_ids:
            tasks[cid].conflict_hits += 1

        # pkgB hook · GPUROUTER_HR_BUNDLE (wiring step 5): same-layer groups are worked out once
        # at the end of round 1, when every member that can have copper has it, and frozen after
        # that (the reroute counter is kept per group id).  OFF: no candidates, no groups.
        if it == 1 and _pb_cand:
            _pb_groups = _hb.entry_layer_groups(_pb_cand, tasks, fanout.anchors) or []
            _pb_info["bundle_groups"] = len(_pb_groups)
        next_dirty = set(bad_ids) | (set(unrouted_ids) if it <= 3 else set())
        if not next_dirty:
            break
        net_max_hits = collections.defaultdict(int)
        for cid in next_dirty:
            net_max_hits[tasks[cid].net] = max(net_max_hits[tasks[cid].net], tasks[cid].conflict_hits)
        dirty_ids = sorted(
            next_dirty,
            key=lambda cid: (-net_max_hits[tasks[cid].net], -tasks[cid].priority, tasks[cid].net, tasks[cid].span_mil, cid),
        )
        p_fac = min(300.0, p_fac * 1.85)

    # pkgB hook · GPUROUTER_HR_DIFF / GPUROUTER_HR_BUNDLE (wiring step 3, PB8): the negotiation
    # loop is over, so every reserve band is released before S6-2, legalisation and C3 (the
    # bands only exist while the rounds are negotiating).  OFF: nothing was placed.
    if _pb_ov is not None:
        _pb_ov.release_all()

    # ------------------------------------------------------------------
    # retryfix · Endgame clean retry (GPUROUTER_RETRY_RIPPED=1 only).
    # A task that was routed at some point of the run but ended empty -- torn
    # down by a later serial reroute that then failed -- is retried ONCE with
    # strict hard-block semantics on the full board, at a gentle p_fac, with
    # the hotspot penalties the negotiation added around it saved and restored
    # (``history_dev`` is only ever written by the round loop's hotspot bump,
    # never by the solver, so the restore also guarantees that the phases after
    # this block see exactly the grid they would have seen without the retry).
    # Success keeps the route; failure leaves the task empty.  Nothing that is
    # already routed is ever touched: the retry is strictly additive.
    # ------------------------------------------------------------------
    retry_stats: Dict[str, Any] = {"candidates": 0, "recovered": 0, "still_empty": 0, "sec": 0.0}
    if _RETRY_RIPPED_ENABLED:
        retry_ids = [cid for cid in sorted(ever_routed)
                     if not (tasks[cid].tracks or tasks[cid].vias)]
        retry_stats["candidates"] = len(retry_ids)
        if retry_ids:
            t_retry = time.perf_counter()
            retry_window = max(5, int(math.ceil(240.0 / sfield.pitch)))
            for cid in sorted(retry_ids, key=lambda c: (tasks[c].span_mil, c)):
                t = tasks[cid]
                aa = fanout.anchors[t.pad_a]
                ab = fanout.anchors[t.pad_b]
                gx0, gy0 = sfield.xy_to_grid(aa.x, aa.y)
                gx1, gy1 = sfield.xy_to_grid(ab.x, ab.y)
                hy0 = max(0, min(gy0, gy1) - retry_window)
                hy1 = min(sfield.ny - 1, max(gy0, gy1) + retry_window)
                hx0 = max(0, min(gx0, gx1) - retry_window)
                hx1 = min(sfield.nx - 1, max(gx0, gx1) + retry_window)
                hist_keep = history_dev[:, hy0:hy1 + 1, hx0:hx1 + 1].copy()
                _switch_open_net(None)
                ok = _route_single_task(t, p_fac=_RETRY_P_FAC, strict_hard_block=True,
                                        full_board_roi=True)
                if ok:
                    _apply_task_drill_demand(t, +1)
                    ever_routed.add(cid)
                _switch_open_net(None)
                history_dev[:, hy0:hy1 + 1, hx0:hx1 + 1] = hist_keep
                if ok:
                    retry_stats["recovered"] += 1
                else:
                    retry_stats["still_empty"] += 1
            retry_stats["sec"] = round(time.perf_counter() - t_retry, 3)

    # ------------------------------------------------------------------
    # S6-2 · Local push-and-shove for the last stubborn ratlines.
    # A blocked high-priority connection rip-ups a few LOWER-priority routes
    # inside its local congestion window, takes the freed channel first, then
    # re-routes the displaced routes with strict hard-block semantics. Every
    # failure stays honestly unrouted; nothing is ever restored with shorts.
    # ------------------------------------------------------------------
    push_stats = {
        "attempted": 0, "recovered": 0,
        "blockers_ripped": 0, "blockers_lost": 0,
    }
    shove_window = max(5, int(math.ceil(240.0 / sfield.pitch)))
    max_shoves = min(12, max(0, len(tasks) // 20 + 4))

    def _shove_blockers(t: ConnTask) -> List[ConnTask]:
        """Up to four wired lower-priority routes around ``t``'s centre (S6-2 rule).

        retryfix · extracted verbatim from the loop body below so the
        legalisation push can reuse the exact same victim-selection rule.
        """
        aa, ab = fanout.anchors[t.pad_a], fanout.anchors[t.pad_b]
        ax, ay = sfield.xy_to_grid(aa.x, aa.y)
        bx, by = sfield.xy_to_grid(ab.x, ab.y)
        cx, cy = 0.5 * (ax + bx), 0.5 * (ay + by)
        candidates: List[Tuple[float, ConnTask]] = []
        for other in tasks:
            if other is t or other.net == t.net or not (other.tracks or other.vias):
                continue
            if other.priority > t.priority:
                continue
            if other.priority == t.priority and other.span_mil >= t.span_mil:
                continue
            nodes = np.asarray(other.tree_nodes, dtype=np.float64)
            if nodes.size == 0:
                continue
            dist2 = (nodes[:, 1] - cx) ** 2 + (nodes[:, 2] - cy) ** 2
            dist = float(math.sqrt(float(dist2.min())))
            if dist <= shove_window:
                candidates.append((dist, other))
        candidates.sort(key=lambda kv: (kv[0], kv[1].priority, kv[1].conn_id))
        return [other for _, other in candidates[:4]]

    def _shove_once(t: ConnTask, blockers: List[ConnTask]) -> Tuple[bool, int, int]:
        """The S6-2 push itself: rip ``blockers``, route ``t``, strict-reroute them.

        Returns ``(t_routed, n_ripped, n_lost)``.  retryfix · extracted
        verbatim from the loop body below so the legalisation push reuses the
        exact same rip / route / strict-restore sequence.
        """
        ripped = 0
        _switch_open_net(None)
        for blocker in blockers:
            if blocker.tracks or blocker.vias:
                # Context is closed: tear down the full copper + drill demand.
                _apply_task_demand(blocker, -1)
                blocker.tracks.clear()
                blocker.vias.clear()
                blocker.halo_dev.clear()
                blocker.via_halo_dev = None
                blocker.drill_dev = None
                blocker.tree_nodes.clear()
                ripped += 1
        _switch_open_net(None)

        routed = _route_single_task(t, p_fac=120.0, strict_hard_block=False, full_board_roi=True)
        if routed:
            _apply_task_drill_demand(t, +1)
        _switch_open_net(None)
        lost = 0
        for blocker in blockers:
            rerouted = (
                _route_single_task(blocker, p_fac=100.0, strict_hard_block=True, full_board_roi=True)
                or _route_single_task(blocker, p_fac=160.0, strict_hard_block=True, full_board_roi=False)
            )
            if rerouted:
                _apply_task_drill_demand(blocker, +1)
            else:
                lost += 1
        _switch_open_net(None)
        return routed, ripped, lost

    stalled = [t for t in tasks if not t.tracks and not t.vias]
    stalled.sort(key=lambda t: (-t.priority, t.span_mil, t.conn_id))
    shove_dry = 0
    shove_dry_stopped = False
    _skip_probe_tail = (_probe_deadline is not None and not strict_legalize)
    for t in ([] if _skip_probe_tail else stalled[:max_shoves]):
        blockers = _shove_blockers(t)
        if not blockers:
            continue
        push_stats["attempted"] += 1
        routed, ripped, lost = _shove_once(t, blockers)
        if routed:
            push_stats["recovered"] += 1
        push_stats["blockers_ripped"] += ripped
        push_stats["blockers_lost"] += lost
        # retryfix · GPUROUTER_RETRY_RIPPED: several consecutive attempts
        # without a single recovery mean the window is saturated -- every
        # further shove only rips more of other nets' copper (M4 202, pkgB
        # all-on arm: attempted 10, recovered 0, blockers_ripped 29).  OFF:
        # the loop runs to ``max_shoves`` exactly as before.
        if _RETRY_RIPPED_ENABLED:
            shove_dry = 0 if routed else shove_dry + 1
            if shove_dry >= _RETRY_SHOVE_DRY_LIMIT:
                shove_dry_stopped = True
                break

    # ------------------------------------------------------------------
    # Final Zero-DRC Legalization (rip-up / reroute, NEVER hard-short)
    # ------------------------------------------------------------------
    # The STRtree conflict detector is a conservative proxy for the exact DRC
    # referee. Two invariants must hold here:
    #
    # 1. Net context discipline. `_switch_open_net(net)` subtracts the net's
    #    static stamps AND the copper demand of every routed sibling task from
    #    VRAM; the matching commit happens when the context is closed. So while
    #    a net is open we must NEVER touch copper demand by hand (that double
    #    counts) and we must ALWAYS close the context at the end of a batch
    #    (otherwise the last net's static stamps leak out of the grid).
    # 2. No forced shorts. Legalization reroutes with `strict_hard_block=True`
    #    only. If the channel is physically blocked the task honestly stays
    #    empty and lands in `unrouted_pairs` — restoring a known-conflicting
    #    backup would inject hundreds of 0.0 mil hard shorts.
    exact_evicted = 0
    # retryfix · GPUROUTER_RETRY_RIPPED: the legalisation push (same S6-2
    # pattern, reported separately so ``push_shove`` keeps meaning S6-2 only).
    legalize_push_stats: Dict[str, Any] = {
        "attempted": 0, "recovered": 0,
        "blockers_ripped": 0, "blockers_lost": 0,
    }
    if strict_legalize:
        # Close any residual context so every task's demand is fully committed.
        _switch_open_net(None)
        prev_bad: Set[int] = set()
        for _ in range(min(4, max_iters)):
            bad_ids, _ = detect_conflicting_task_ids(board, fanout, tasks, static_cache)
            if not bad_ids or bad_ids == prev_bad:
                break
            prev_bad = set(bad_ids)
            to_fix = sorted(bad_ids, key=lambda cid: (-tasks[cid].priority, tasks[cid].span_mil, cid))
            was_wired: Set[int] = set()
            for cid in to_fix:
                t = tasks[cid]
                if t.tracks or t.vias:
                    was_wired.add(cid)
                    # Context is closed here, so tear down the FULL demand.
                    _apply_task_demand(t, -1)
                    t.tracks.clear()
                    t.vias.clear()
                    t.halo_dev.clear()
                    t.via_halo_dev = None
                    t.drill_dev = None
                    t.tree_nodes.clear()
            for cid in to_fix:
                t = tasks[cid]
                relegalized = (
                    _route_single_task(t, p_fac=100.0, strict_hard_block=True, full_board_roi=False)
                    or _route_single_task(t, p_fac=140.0, strict_hard_block=True, full_board_roi=True)
                )
                if relegalized:
                    # Copper demand is committed by `_switch_open_net` on close;
                    # only the drill demand has to be applied manually.
                    _apply_task_drill_demand(t, +1)
                # retryfix · GPUROUTER_RETRY_RIPPED: a task that HAD copper
                # before this rip-up and whose two strict re-routes both failed
                # gets the S6-2 push once (rip a few low-priority neighbours in
                # its window -> route it -> strict-reroute them).  If the push
                # cannot route it either, it stays honestly empty -- exactly
                # like the S6-2 push, never a forced short.
                elif _RETRY_RIPPED_ENABLED and cid in was_wired:
                    blockers = _shove_blockers(t)
                    if blockers:
                        pushed, ripped, lost = _shove_once(t, blockers)
                        legalize_push_stats["attempted"] += 1
                        if pushed:
                            legalize_push_stats["recovered"] += 1
                        legalize_push_stats["blockers_ripped"] += ripped
                        legalize_push_stats["blockers_lost"] += lost
                # else: keep the task EMPTY. Never restore a conflicting backup.
            _switch_open_net(None)

        # --------------------------------------------------------------
        # Exact-referee eviction (final safety net, removal only)
        # --------------------------------------------------------------
        # Removing copper is monotone — it can never create a new clearance
        # violation — whereas feeding exact violations back into the reroute
        # loop oscillated badly (176 -> 954 violations). So the few tasks the
        # authoritative referee still flags are simply evicted.
        #
        _switch_open_net(None)
        for _ in range(3):
            exact_bad, n_exact = detect_exact_drc_task_ids(board, fanout, tasks)
            if not exact_bad or n_exact == 0:
                break
            evicted_now = 0
            for cid in sorted(exact_bad):
                t = tasks[cid]
                if not (t.tracks or t.vias):
                    continue
                _apply_task_demand(t, -1)
                t.tracks.clear()
                t.vias.clear()
                t.halo_dev.clear()
                t.via_halo_dev = None
                t.drill_dev = None
                t.tree_nodes.clear()
                evicted_now += 1
            exact_evicted += evicted_now
            if evicted_now == 0:
                break

    # pkgA night fix (2026-12-19), GPUROUTER_TRUE_WIDTH only (`_hr_tiers is not None`):
    # a task may have borrowed a same-net sibling's via at a layer change; if the
    # sibling was re-routed away that cell is bare and the copper halves are
    # disconnected.  Put a via back where the static clearance allows it, then let
    # the exact referee veto any added via (removal only, same as the loop above).
    # With the switch off `_hr_tiers` is None and not one line of this runs.
    _hr_via_repair = {"candidates": 0, "added": 0, "skipped_clearance": 0, "skipped_outline": 0, "reverted": 0}
    if _hr_tiers is not None:
        _hr_via_repair = dict(_hr.repair_borrowed_vias(tasks, sfield, static_cache, r, board))
        _hr_via_repair["reverted"] = 0
        if _hr_via_repair["added"]:
            _switch_open_net(None)
            try:
                _exact_bad, _ = detect_exact_drc_task_ids(board, fanout, tasks)
            except Exception:  # noqa: BLE001 - cannot verify: undo every added via
                _exact_bad = {t.conn_id for t in tasks
                              if any(v.source_tag == _hr.BORROWED_VIA_TAG for v in t.vias)}
            for _cid in sorted(_exact_bad):
                _t = tasks[_cid]
                _kept = [v for v in _t.vias if v.source_tag != _hr.BORROWED_VIA_TAG]
                _hr_via_repair["reverted"] += len(_t.vias) - len(_kept)
                _t.vias[:] = _kept
        if isinstance(getattr(_hr_tiers, "stats", None), dict):
            _hr_tiers.stats["borrowed_via_repair"] = dict(_hr_via_repair)

    raw_tracks = [seg for t in tasks for seg in t.tracks]
    raw_vias = [v for t in tasks for v in t.vias]
    unrouted_pairs = [(t.net, t.pad_a, t.pad_b) for t in tasks if not t.tracks and not t.vias]

    if _skip_probe_tail:
        final_tracks, final_vias, c3_stats = raw_tracks, raw_vias, {"skipped_for_probe": True}
    else:
        final_tracks, final_vias, c3_stats = upgrade_multi_width_and_parallel_vias(
            board=board,
            fanout=fanout,
            constraints=constraints,
            tracks=raw_tracks,
            vias=raw_vias,
        )

    all_tracks = list(fanout.tracks) + final_tracks
    all_vias = list(fanout.vias) + final_vias
    # S5-1 three-number connectivity accounting.  The legacy completion is
    # computed exactly as before (flyline tasks + plane-connected pads over all
    # flyline tasks + plane pads) and is exported under both the historical key
    # and the explicit ``task_completion_pct`` alias.  Pin-level plane figures
    # are unavailable here (the offline engine does not model poured copper),
    # so they are None (the report layer's "unavailable" sentinel) -- never a
    # fabricated 0 that could be mistaken for a verified count.
    legacy_completion = round(
        100.0 * ((len(tasks) - len(unrouted_pairs)) + len(plane_pad_ids or ()))
        / max(1, len(tasks) + len(plane_pad_ids or ())), 2
    )
    stats = {
        "total_tasks": len(tasks),
        "plane_connected_pads": len(plane_pad_ids or ()),
        "total_connections": len(tasks) + len(plane_pad_ids or ()),
        "routed_tasks": len(tasks) - len(unrouted_pairs),
        "unrouted_tasks": len(unrouted_pairs),
        "completion_pct": legacy_completion,
        # Legacy task-level rate (same number as completion_pct, kept verbatim).
        "task_completion_pct": legacy_completion,
        "task_completion_source": "legacy_pathfinder_stats",
        # Pin-level rates require the read-only DRC classification performed in
        # gpurouter.drc.pour_connectivity by the report layer; leave them
        # unavailable here instead of guessing.
        "signal_pin_connectivity_pct": None,
        # Not computed by the engine: no poured-copper model, so the pending
        # count is unknown. The report layer fills this from audit_connectivity().
        "plane_pin_pending_count": None,
        "completion_pct_new": None,
        "completion_pct_new_reason": "L3 native DRC confirmation unavailable",
        "fanout": fanout.stats,
        "pathfinder_iters": iter_history,
        "legalize_exact_evicted": exact_evicted,
        "push_shove": push_stats,
        "batch_routing": batch_stats,
        "c3_multi_width": c3_stats,
        "iters_run": len(iter_history),
        "conflicts_remaining": int(iter_history[-1]["conflicts"]) if iter_history else 0,
        "hotspots": probe_hotspots,
        "skipped_manual_pairs": skipped_manual_pairs,
        "probe_timed_out": _probe_timed_out,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    # retryfix · GPUROUTER_RETRY_RIPPED: telemetry for the three endgame
    # repairs.  OFF: the key is absent and the stats dict is byte-identical.
    if _RETRY_RIPPED_ENABLED:
        stats["retry_ripped"] = {
            "final_retry": retry_stats,
            "legalize_push": legalize_push_stats,
            "shove_dry_stopped": shove_dry_stopped,
        }
    if _vram_arena.enabled() and ctx.use_gpu:
        _vram_arena.sample_pool(xp)
        stats["vram_arena"] = _vram_arena.stats()
        _vram_arena.dump_telemetry()
    # pkgA telemetry, only when one of the two switches is on (the OFF stats are unchanged).
    if _hr_info:
        stats["human_route"] = _hr.report(_hr_info, _hr_tiers)
    # pkgB hook · GPUROUTER_HR_ORDER / HR_DIFF / HR_BUNDLE (wiring step 2, PB9): stats["hr_route"],
    # only when one of the three is on (the OFF stats are unchanged).  Plain Python numbers, so
    # it goes into a result JSON as it is; ``sec`` is timing.
    if _pb_any:
        stats["hr_route"] = {
            "switches": {"order": _pb_order_on, "diff": _pb_diff_on, "bundle": _pb_bundle_on,
                         "fix_tier_penalty_restore": _pb_fix_tier_restore},
            "decoupling": {
                "tasks": len(_pb_over),
                "pin": sum(1 for v in _pb_over.values() if v["kind"] == "pin"),
                "plane_via": sum(1 for v in _pb_over.values() if v["kind"] == "plane_via"),
                "by_hops": {str(h): sum(1 for v in _pb_over.values() if v["hops"] == h)
                            for h in sorted({v["hops"] for v in _pb_over.values()})},
            },
            "decap_priority": int(_ho.DECAP_PRIORITY),
            "decap_via_cost_mult": float(_ho.DECAP_VIA_COST_MULT),
            "diff_pairs_found": len(_pb_pairs),                       # found, not used in step 2
            "bus_candidate_groups": len(_pb_cand) if _pb_cand else 0,  # found, not used in step 2
            "prestage": _pb_info.get("prestage", {"order": 0, "routed": 0, "unrouted": 0, "sec": 0.0}),
            "overlay": (_pb_ov.stats() if _pb_ov is not None else
                        {"scratch_bytes": 0, "count_bytes": 0, "bands": 0, "band_cells": 0}),
            "diff": {"pairs": len(_pb_pairs_plan),
                     "shadow_fields": _pb_info.get("shadow_fields", 0),
                     "bands_placed": _pb_info.get("bands_placed", 0),
                     "band_reasons": dict(_pb_info.get("band_reasons", {}))},
            "bundle": {"candidate_groups": len(_pb_cand) if _pb_cand else 0,
                       "prestage_groups": len(_pb_bus_plan),
                       "layer_groups": _pb_info.get("bundle_groups", 0),
                       "attract_fields": _pb_info.get("bundle_attract_fields", 0),
                       "reroute_passes": _pb_info.get("bundle_reroutes", 0),
                       "rerouted_members": _pb_info.get("bundle_members", 0)},
            "corridor": {"enabled": _hc_on, "planned": len(_hc_corridors),
                         "members": len(_hc_by_cid),
                         "fields": _pb_info.get("corridor_fields", 0)},
        }
    return all_tracks, all_vias, unrouted_pairs, stats


def run_pathfinder_routing(
    board: BoardIR,
    constraints: ConstraintsSet,
    fanout: FanoutPlan,
    ctx: ComputeContext,
    license_policy: LicensePolicy,
    bus: PluginBus,
    pitch_mil: float = 2.0,
    via_cost: float = 38.0,
    max_iters: int = 12,
    roi_margin_mil: float = 400.0,
    max_nets_limit: Optional[int] = None,
    strict_legalize: bool = True,
    plane_pad_ids: Optional[Set[int]] = None,
    progress: Optional[Any] = None,
    keep_manual_routes: bool = True,
    time_budget_s: Optional[float] = None,
) -> Tuple[List[TrackSeg], List[ViaInst], List[Tuple[str, int, int]], dict]:
    """Patch C wrapper around ``_run_pathfinder_routing_impl``.

    On reliably-detected Intel hybrid parts (P/E split), the CALLING thread is
    pinned to the performance-core logical processors for the whole routing run
    and restored afterwards -- Windows 11 otherwise parks normal-priority
    single threads on E-cores (2.0-2.6x slower).  The pin changes scheduling
    only, never the routing result; it is skipped entirely when detection is
    not certain, and ``GPUROUTER_PERFCORE_PIN=0`` disables it.  Note the
    wrapper deliberately re-states the original signature instead of
    ``*args/**kwargs`` so callers keep full keyword checking.
    """
    _restore_affinity = _pin_current_thread_to_performance_cores()
    try:
        return _run_pathfinder_routing_impl(
            board=board,
            constraints=constraints,
            fanout=fanout,
            ctx=ctx,
            license_policy=license_policy,
            bus=bus,
            pitch_mil=pitch_mil,
            via_cost=via_cost,
            max_iters=max_iters,
            roi_margin_mil=roi_margin_mil,
            max_nets_limit=max_nets_limit,
            strict_legalize=strict_legalize,
            plane_pad_ids=plane_pad_ids,
            progress=progress,
            keep_manual_routes=keep_manual_routes,
            time_budget_s=time_budget_s,
        )
    finally:
        if _restore_affinity is not None:
            _restore_affinity()
