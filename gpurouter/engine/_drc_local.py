"""S5/S6 — pure *input* projections for the locked ExactDRC referee.

This sidecar does **not** modify ``gpurouter/drc/exact_drc.py`` (or any other
locked file) and does **not** replace any call site.  Every projection ends in
a call to the unmodified, locked ``check_board_drc``.  The primitives are
explicit-only: nothing in the engine imports or calls them by default.

Why projections are possible without touching the referee
----------------------------------------------------------

``check_board_drc`` has two almost independent phases:

1. Connectivity (phase 1): ``for net_name in board.routable_nets()`` loops
   per net, with per-net union-find / STRtree.  Emptying ``board.nets`` makes
   the whole loop a no-op while phase 2 is untouched.
2. Clearance (phase 2): pads / keepouts / routed tracks / vias are collected
   per layer and compared with ``dist + clearance_eps < required``.
   ``_required_clearance`` reads only ``board.rules``; zeroing every clearance
   rule makes that comparison false for every primitive pair, so phase 2
   produces zero violations while phase 1 still runs normally.

The three primitives
--------------------

``project_clearance_only`` (P1)
    Empty the net table (plus  ``fixed_tracks``/``fixed_vias`` — consumed
    only through ``all_tracks``/``all_vias``, so they are forwarded verbatim
    to the projected result) and run the locked referee.  The clearance
    violation list is bitwise identical to a full-board call.  Used for
    clearance-only consumers (C3 rollback audit, detect_exact_task_ids).

``project_connectivity_only`` (P2)
    Restrict ``board.nets``/pads/fixed copper and the result to a net subset,
    and zero all clearance rules on a *copy* of ``board.rules``.  The
    ``Unconnected Pin`` / ``Dangling Copper`` list for nets in the subset is
    bitwise identical to the full-board call.  Used for connectivity-only
    consumers (stitch, enforce).  Its clearance count is **artificially 0**
    and must never be published.

``project_roi_clearance_only`` (P3)
    P1 plus an ROI filter on the clearance primitives.  In-range violations
    are bitwise identical to the whole-board report; out-of-range items are
    intentionally not reported (the ROI must be large enough to cover every
    changed primitive's ``max_req`` neighbourhood and the 4 mil dedup grid).

Shadow mode / safety contract
-----------------------------

All gates are env-gated and default OFF:

* ``GPUROUTER_DRC_LOCAL_SHADOW`` — when ``1``, the high-level helper
  ``shadow_compare`` runs BOTH the full-board referee and the projected
  referee and returns a structured full-vs-projected comparison record.
  It never writes to ``result.drc_report`` and never replaces a verdict.
* ``GPUROUTER_DRC_LOCAL_CLR`` / ``GPUROUTER_DRC_LOCAL_CONN`` /
  ``GPUROUTER_DRC_LOCAL_ROI`` — explicit activation gates for P1/P2/P3.
  Safe consumers (C3 rollback / detect_exact / stitch / enforce) call the
  locked referee through :func:`wired_referee`, which is a byte-for-byte
  pass-through while every gate is OFF (the default).  Authoritative
  callers (SES terminal verdict, report publication) never use it.  The
  P3 ROI gates (``> 30%`` of the board, too-small absolute ROI, or
  too-low clearance-obstacle coverage) auto-fall back to full-board P1
  and record a ``fallback_reason`` / ``fallback_to_full`` marker.

Report publication guard
------------------------
Projected reports (P1/P2/P3, including P2's artificial clearance-zero result)
must never become a formal JSON/MD report or a whole-board red-line pass.
``assert_publishable_drc`` raises at report boundaries, and
``publishable_drc_summary`` / ``unavailable_drc`` emit an explicit
``unavailable`` payload instead.  CLI, workbench and benchmark report writers
call these guards; no projection is ever used as a release verdict.

Any exception / malformed input raises inside the low-level builders, and
``project_*_safe`` returns ``None`` so the caller falls back to the original
whole-board call (whitelist, never blacklist).
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from ..core.ir import (
    BoardIR,
    DRCReport,
    DRCViolation,
    GlobalDesignRules,
    Keepout,
    Pad,
    RouteResult,
    TrackSeg,
    ViaInst,
)
from ..drc.exact_drc import check_board_drc

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & environment gates (all default OFF, no defaults changed)
# ---------------------------------------------------------------------------

#: Categories emitted by the referee's phase 1 (connectivity).
CONNECTIVITY_CATEGORIES: frozenset = frozenset({"Connection Error"})
#: Sub-types emitted by phase 1.
CONNECTIVITY_SUBTYPES: frozenset = frozenset({"Unconnected Pin", "Dangling Copper"})
#: Categories emitted by phase 2 (clearance).
CLEARANCE_CATEGORIES: frozenset = frozenset({
    "Clearance Error", "Clearance Error in the same footprint",
})
CLEARANCE_SUBTYPES: frozenset = frozenset({
    "Track to Track", "Track to Via", "Pad to Track", "Pad to Via",
    "Via to Via", "Hole to Track", "Hole to Via", "Hole to Pad",
    "Hole to Hole", "Slot Region to Copper", "Copper to Board Edge",
})

#: Clearance rule fields zeroed by P2's rules copy.
_CLEARANCE_RULE_FIELDS: Tuple[str, ...] = (
    "clearance_pad_track", "clearance_track_track", "clearance_via_track",
    "clearance_via_via", "clearance_hole_track", "clearance_hole_hole",
    "clearance_keepout", "clearance_copper_edge",
)

#: Referee defaults — kept identical to the locked signature.  Projections
#: pass these explicitly so a future referee default change cannot silently
#: alter the projection contract.
_REFEREE_DEFAULTS: Dict[str, Any] = {
    "include_fixed": True,
    "include_same_footprint": False,
    "touch_tol_mil": 0.05,
    "clearance_eps_mil": 0.08,
}

ENV_SHADOW = "GPUROUTER_DRC_LOCAL_SHADOW"
ENV_CLEARANCE = "GPUROUTER_DRC_LOCAL_CLR"
ENV_CONNECTIVITY = "GPUROUTER_DRC_LOCAL_CONN"
ENV_ROI = "GPUROUTER_DRC_LOCAL_ROI"

#: Attribute marking a report as a projected (never publishable) result.
PROJECTED_MARKER = "_drc_local_projection"
#: Telemetry key used by the shadow comparison record.
TELEMETRY_KEY = "drc_local_mode"

#: P3 hard gate: ROI area > 30% of board area falls back to P1.
ROI_AREA_LIMIT_RATIO = 0.30
#: P3 default margin multiplier applied to ``max_req`` for bbox expansion.
ROI_MARGIN_FACTOR = 4.0
#: Small-ROI floor: the smallest ROI P3 can legitimately derive is the bbox
#: of a *point* primitive expanded by the same padding P (side = 2*P, area
#: (2P)^2).  With the current rules max_req=12 mil and P=4*max_req=48 mil,
#: that is 96x96 mil² / 9216 mil².  The referee dedups on a 4 mil grid and
#: expands primitives by 0.52*max_req, so a smaller ROI cannot contain a
#: whole clearance neighbourhood: an ROI such as (10,10,20,20) returns a
#: vacuous zero-count report and silently hides a real violation
#: (independent review §3.3).  Such an ROI falls back to full-board P1.
#: Default is unchanged; an optional env override allows real-board tuning
#: without a code release.
ROI_MIN_SIDE_FACTOR_DEFAULT = 2.0
#: Small-ROI coverage floor: fraction of clearance participants (net-bearing
#: pads, keepouts, fixed/routed copper) inside the ROI's padded neighbourhood
#: that must actually intersect the ROI.  P=4*max_req means a correctly
#: derived ROI already includes the vast majority of its neighbourhood;
#: <25% indicates a cropped/misplaced ROI rather than a legitimate local
#: projection.  ``None``/zero participants is treated as vacuous -> fallback.
#: Default is unchanged; an optional env override allows real-board tuning
#: without a code release.
ROI_MIN_OBSTACLE_COVERAGE_DEFAULT = 0.25

ENV_ROI_MIN_SIDE_FACTOR = "GPUROUTER_ROI_MIN_SIDE_FACTOR"
ENV_ROI_MIN_OBSTACLE_COVERAGE = "GPUROUTER_ROI_MIN_OBSTACLE_COVERAGE"


def _env_float(name: str, default: float, low: float, high: float) -> float:
    """Read a float threshold override from ``name``; fall back on bad input.

    Valid values must be finite and within ``[low, high]``.  Missing, empty,
    non-numeric, non-finite or out-of-range values log a warning and use
    ``default``.  Kept as a private helper to avoid expanding the public API.
    """
    raw = os.environ.get(name, "")
    if raw is None or not str(raw).strip():
        return default  # absent / blank is not an override, so no warning
    try:
        value = float(raw)
    except (TypeError, ValueError):
        _log.warning("invalid %s=%r (not a number); using default %s", name, raw, default)
        return default
    if not math.isfinite(value) or not (low <= value <= high):
        _log.warning("invalid %s=%r (must be finite and in [%s, %s]); using default %s",
                     name, raw, low, high, default)
        return default
    return value


def roi_min_side_factor() -> float:
    """P3 absolute side floor (multiplier of padding); env-overridable."""
    return _env_float(ENV_ROI_MIN_SIDE_FACTOR, ROI_MIN_SIDE_FACTOR_DEFAULT, 1.0, 100.0)


def roi_min_obstacle_coverage() -> float:
    """P3 obstacle-coverage floor; env-overridable within ``[0.0, 1.0]``."""
    return _env_float(ENV_ROI_MIN_OBSTACLE_COVERAGE,
                      ROI_MIN_OBSTACLE_COVERAGE_DEFAULT, 0.0, 1.0)


def enabled(env_name: str) -> bool:
    """Return True only when the named projection gate is explicitly ``1``."""
    return os.environ.get(env_name, "0") == "1"


def shadow_enabled() -> bool:
    """Shadow mode is OFF unless explicitly enabled."""
    return enabled(ENV_SHADOW)


def is_enabled(primitive: str) -> bool:
    """Check a named primitive gate (``p1``/``p2``/``p3``)."""
    return enabled({"p1": ENV_CLEARANCE, "p2": ENV_CONNECTIVITY,
                    "p3": ENV_ROI}.get(primitive, "GPUROUTER_DRC_LOCAL_NEVER"))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _params(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Merge caller parameters over the locked referee defaults."""
    p = dict(_REFEREE_DEFAULTS)
    p.update({k: v for k, v in kwargs.items() if k in _REFEREE_DEFAULTS})
    return p


def _validate(board: BoardIR, result: Optional[RouteResult]) -> None:
    """Whitelist validation: anything unusual forces whole-board fallback."""
    if board is None or result is None:
        raise ValueError("board and result are required for projection")
    if not isinstance(board, BoardIR) or not isinstance(result, RouteResult):
        raise TypeError("projection requires BoardIR / RouteResult instances")
    if board.num_layers < 1 or board.outline.is_empty:
        raise ValueError("invalid board stackup or outline")
    if not isinstance(board.nets, dict):
        raise TypeError("board.nets must be a dict")


def _filtered_result(result: RouteResult, nets: Set[str]) -> RouteResult:
    """Copy a RouteResult keeping only copper for ``nets`` (never mutate input)."""
    return replace(
        result,
        tracks=[seg for seg in result.tracks if seg.net in nets],
        vias=[v for v in result.vias if v.net in nets],
        unrouted_pairs=[pair for pair in result.unrouted_pairs if pair and pair[0] in nets],
        drc_report=None,
    )


def _mark(report: DRCReport, mode: str, nets: Optional[Iterable[str]] = None,
          roi_bounds: Optional[Tuple[float, float, float, float]] = None) -> DRCReport:
    """Tag a projected report.  The report stays fully usable as a DRCReport,
    but the marker makes it trivial to refuse publication downstream.
    """
    meta: Dict[str, Any] = {"mode": mode}
    if nets is not None:
        meta["nets"] = sorted(nets)
    if roi_bounds is not None:
        meta["roi_bounds"] = tuple(roi_bounds)
    setattr(report, PROJECTED_MARKER, meta)
    return report


def is_projected(report: Optional[DRCReport]) -> bool:
    """True if ``report`` came from one of the projections (never publish)."""
    return bool(report is not None and hasattr(report, PROJECTED_MARKER))


#: Marker for a DRC payload that is explicitly unavailable (never a 0-clearance
#: pass).  Report renderers must emit this instead of a full-board red line.
UNAVAILABLE_MARKER = "unavailable"


class ProjectedReportLeakError(ValueError):
    """Raised when a projected DRC report reaches a publication boundary."""


def assert_publishable_drc(report: Optional[DRCReport]) -> None:
    """Hard guard for report boundaries: reject any projected report.

    A P1/P2/P3 report (or any report carrying a projection marker / artificial
    clearance-zero payload) must never be written into a formal JSON/MD report
    or counted as a whole-board red-line pass.  Call this immediately before
    serialising/publishing a DRC report; it raises instead of degrading a
    board's verdict.
    """
    if is_projected(report) or _is_artificial_zero(report):
        raise ProjectedReportLeakError(
            "projected / artificial-zero DRC report must not be published; "
            "use unavailable instead of a full-board pass"
        )


#: Telemetry values that identify an artificially-zero clearance report.
ARTIFICIAL_ZERO_MODES: frozenset = frozenset({
    "clearance_only", "connectivity_only", "roi_clearance_only",
})


def is_artificial_zero_drc(report: Optional[DRCReport]) -> bool:
    """Defence-in-depth signal for an unmarked artificial-zero clearance report.

    Only the projection marker is authoritative.  A raw zero-clearance report
    is *not* treated as a leak by itself: a legitimate whole-board report can
    have zero clearance violations (that is the normal red-line pass).  An
    explicit second signal is the ``drc_local_mode`` telemetry key set to a
    projection mode, which the safe wrappers / shadow records carry.  Public so
    report writers (e.g. ``ui_server._drc_payload``) can share this check.
    """
    if report is None:
        return False
    if getattr(report, PROJECTED_MARKER, None) is not None:
        return True
    telemetry = getattr(report, "telemetry", None)
    if isinstance(telemetry, dict):
        return telemetry.get(TELEMETRY_KEY) in ARTIFICIAL_ZERO_MODES
    return False


# Backward-compatible internal alias; the rest of this module and existing
# tests may still import the original private name.
_is_artificial_zero = is_artificial_zero_drc


def unavailable_drc(reason: str) -> Dict[str, Any]:
    """Explicit 'unavailable' payload for formal reports (never a red line)."""
    return {
        "available": False,
        "status": UNAVAILABLE_MARKER,
        "passed": None,
        "counts": {},
        "sub_counts": {},
        "reason": reason or "projected DRC unavailable for publication",
    }


def publishable_drc_summary(report: Optional[DRCReport],
                            reason: str = "projected DRC unavailable") -> Dict[str, Any]:
    """Return a summary safe for formal JSON/MD publication.

    Unmarked, whole-board reports go through ``summary_dict`` (or a minimal
    fallback for non-standard report objects).  Projected or artificial-zero
    reports are replaced with an explicit ``unavailable`` payload so a formal
    report can never present a projection as a full-board clearance pass.
    """
    if report is None:
        return {"available": False, "status": UNAVAILABLE_MARKER, "reason": "no DRC report"}
    if is_projected(report) or _is_artificial_zero(report):
        return unavailable_drc(reason)
    if hasattr(report, "summary_dict"):
        out = dict(report.summary_dict())
    else:
        out = {
            "passed": bool(getattr(report, "passed", False)),
            "total": int(getattr(report, "total", 0)),
            "counts": dict(getattr(report, "counts", {}) or {}),
            "sub_counts": dict(getattr(report, "sub_counts", {}) or {}),
            "elapsed_ms": round(float(getattr(report, "elapsed_ms", 0.0)), 2),
        }
    out["available"] = True
    return out


def _full_params(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return _params(kwargs)


def _clearance_subset(report: DRCReport,
                      bounds: Tuple[float, float, float, float]) -> List[DRCViolation]:
    """Clearance violations whose midpoint lies inside ``bounds`` (inclusive).

    The referee places each violation at the midpoint of the two primitive
    centroids (rounded to 0.01 mil).  ROI filtering uses that exact stored
    coordinate so a filtered list is a literal subset of the full list.
    """
    x0, y0, x1, y1 = bounds
    return [v for v in report.violations
            if v.category in CLEARANCE_CATEGORIES
            and x0 <= v.x <= x1 and y0 <= v.y <= y1]


# ---------------------------------------------------------------------------
# P1 · clearance-only projection
# ---------------------------------------------------------------------------

def project_clearance_only(board: BoardIR, result: RouteResult,
                           **kwargs: Any) -> DRCReport:
    """Run the locked referee with connectivity phase disabled.

    ``board.nets`` is emptied so ``routable_nets()`` returns nothing and phase
    1 is a no-op.  All phase-2 inputs (pads, keepouts, outline, rules, fixed
    copper via ``include_fixed``, routed copper) are forwarded unchanged.
    The returned **clearance** violations are bitwise identical to a full
    ``check_board_drc(board, result)`` call; connectivity categories are absent.
    """
    _validate(board, result)
    p = _params(kwargs)
    # Empty net table only.  Do NOT clear fixed_tracks/fixed_vias: include_fixed
    # uses them through all_tracks/all_vias and phase 2 must see them.
    board_lite = replace(board, nets={})
    report = check_board_drc(board_lite, result, **p)
    return _mark(report, "clearance_only")


# ---------------------------------------------------------------------------
# P2 · connectivity-only projection (net subset)
# ---------------------------------------------------------------------------

def _zero_clearance_rules(rules: GlobalDesignRules) -> GlobalDesignRules:
    """Copy design rules and zero every clearance field used by phase 2."""
    data = vars(rules).copy()
    for field in _CLEARANCE_RULE_FIELDS:
        if field in data:
            data[field] = 0.0
    return GlobalDesignRules(**data)


def project_connectivity_only(board: BoardIR, result: RouteResult,
                              nets: Optional[Iterable[str]] = None,
                              **kwargs: Any) -> DRCReport:
    """Run the locked referee with phase 2 neutralised on a net subset.

    The net table, fixed copper and routed copper are restricted to ``nets``
    (all nets when ``nets is None``); the pad list is deliberately kept intact,
    because the locked referee does ``board.pads[pid]`` — ``pid`` is a *list
    index*, not a stable identifier.  Filtering the list would shift those
    indices and change phase-1 results.  (The design report suggested filtering
    pads while preserving original pad_id values; that is incompatible with the
    locked referee's positional indexing, so the stronger bitwise-equality
    invariant takes precedence.)  A **copy** of the rules has all clearances
    zeroed, making ``dist + eps < 0`` impossible; phase 2 therefore yields zero
    clearance violations even though it still sees every pad.  The connectivity
    violations for nets in the subset are bitwise identical to the full call.

    The report carries a projection marker: its clearance count is
    artificially zero and must never be written to ``result.drc_report`` or
    used as a release verdict.
    """
    _validate(board, result)
    p = _params(kwargs)
    wanted = set(board.nets) if nets is None else set(nets)
    # Unknown nets are ignored (whitelist): they cannot contribute violations.
    wanted &= set(board.nets)
    subset_nets = {n: list(pids) for n, pids in board.nets.items() if n in wanted}

    board_sub = replace(
        board,
        nets=subset_nets,
        # Keep the full pad list: the locked referee indexes pads by list
        # position (board.pads[pid]); filtering it would corrupt pad indices.
        pads=list(board.pads),
        fixed_tracks=[seg for seg in board.fixed_tracks if seg.net in wanted],
        fixed_vias=[v for v in board.fixed_vias if v.net in wanted],
        rules=_zero_clearance_rules(board.rules),
        # keepouts / layers / outline / pour_nets untouched
    )
    result_sub = _filtered_result(result, wanted)
    report = check_board_drc(board_sub, result_sub, **p)
    return _mark(report, "connectivity_only", nets=wanted)


# ---------------------------------------------------------------------------
# P3 · ROI clearance-only projection
# ---------------------------------------------------------------------------

def _max_required_clearance(rules: GlobalDesignRules) -> float:
    return max(float(getattr(rules, field, 0.0)) for field in _CLEARANCE_RULE_FIELDS)


def _roi_bounds_from_geometry(geoms: Sequence[BaseGeometry], padding: float) \
        -> Optional[Tuple[float, float, float, float]]:
    """Union bbox of ``geoms`` expanded by ``padding`` on all sides."""
    valid = [g for g in geoms if g is not None and not g.is_empty]
    if not valid:
        return None
    x0, y0, x1, y1 = valid[0].bounds
    for g in valid[1:]:
        bx0, by0, bx1, by1 = g.bounds
        x0, y0, x1, y1 = min(x0, bx0), min(y0, by0), max(x1, bx1), max(y1, by1)
    return (x0 - padding, y0 - padding, x1 + padding, y1 + padding)


def _roi_area_ratio(bounds: Tuple[float, float, float, float],
                    board: BoardIR) -> float:
    """ROI rectangle area / board outline area (0.0 when board has no area)."""
    x0, y0, x1, y1 = bounds
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    board_area = board.outline.area
    if board_area <= 0.0:
        return 1.0
    return area / board_area


def _small_roi_reason(bounds: Tuple[float, float, float, float],
                      board: BoardIR, result: RouteResult,
                      padding: float) -> Optional[str]:
    """Detect an ROI too small/cropped to be a complete clearance projection.

    Returns ``None`` when the ROI is acceptable, otherwise a short reason
    string to record in the projection marker's ``fallback_reason``.  The
    upper area gate is handled separately by the caller.  The two checks:
      1. absolute size — side >= ``roi_min_side_factor() * padding``.  The
         tightest legal auto-ROI is a point bbox grown by ``padding`` on each
         side, so anything smaller cannot contain a full neighbourhood;
      2. coverage — at least ``roi_min_obstacle_coverage()`` of the geometric
         candidates (net-table pads, keepouts, fixed/routed copper) whose
         bounding geometry touches the ROI expanded by ``padding`` must also
         touch the ROI itself.  This is a crop/placement heuristic, NOT a
         proof that each candidate can form a clearance pair: a pad whose net
         has no routed copper is still counted.  Zero candidates is vacuous:
         a "clear" result would be meaningless.
    Every pad referenced by ``board.nets`` counts as a candidate, including
    pads of nets that have no routed copper: they are intentionally kept in
    the coverage denominator (conservative — a slightly larger denominator
    makes fallback more likely, never less).  Only the pad's ``shape_geom``
    enters the count; drill barrels derived from that pad by the referee are
    not separate candidates.  Unconnected pads outside the net table (e.g.
    ``net == ""``) are excluded, even though the whole-board referee still
    visits them in phase 2; keepouts and fixed/routed copper are always
    included.  The P3 input filter later keeps every pad intersecting the
    core ROI (not a clearance-eligible subset), so this denominator is a
    superset of the primitives actually forwarded to the referee.
    """
    x0, y0, x1, y1 = bounds
    side = min(max(0.0, x1 - x0), max(0.0, y1 - y0))
    if side < roi_min_side_factor() * padding:
        return "roi_too_small"

    roi_poly = box(x0, y0, x1, y1)
    near_poly = box(x0 - padding, y0 - padding, x1 + padding, y1 + padding)
    net_pads = {pid for pids in board.nets.values() for pid in pids}

    candidates: List[BaseGeometry] = []
    for idx, pad in enumerate(board.pads):
        if idx in net_pads:
            candidates.append(pad.shape_geom)
    candidates.extend(k.geom for k in board.keepouts)
    candidates.extend(s.to_geom() for s in board.fixed_tracks)
    candidates.extend(v.copper_geom() for v in board.fixed_vias)
    candidates.extend(s.to_geom() for s in result.tracks)
    candidates.extend(v.copper_geom() for v in result.vias)

    # A participant counts as "near" when its clearance neighbourhood touches
    # the ROI; the denominator is exactly the set P3 would feed to the referee.
    near_geoms = [g for g in candidates
                  if g is not None and not g.is_empty and g.intersects(near_poly)]
    if not near_geoms:
        return "roi_obstacle_coverage_too_low"
    inside = sum(1 for g in near_geoms if g.intersects(roi_poly))
    if inside / len(near_geoms) < roi_min_obstacle_coverage():
        return "roi_obstacle_coverage_too_low"
    return None


def project_roi_clearance_only(board: BoardIR, result: RouteResult,
                               changed: Sequence[Any] = (),
                               roi: Optional[Tuple[float, float, float, float]] = None,
                               margin_mil: Optional[float] = None,
                               **kwargs: Any) -> DRCReport:
    """P1 further restricted to an ROI around changed primitives.

    ``changed`` items may be ``TrackSeg`` / ``ViaInst`` / ``Pad`` / Shapely
    geometries, or ``(geometry, ...)`` tuples whose first element is one of
    those.  ``roi`` may be passed explicitly (x0, y0, x1, y1); otherwise it is
    ``bbox(changed)`` padded by
    ``(max_req + margin_mil or 4 × max_req)`` on every side.

    Only P1 clearance violations whose stored midpoint falls inside the ROI
    are returned.  This is a literal subset of the full-board clearance list,
    and each retained record is bitwise identical to the full-board record.
    If the ROI exceeds ``ROI_AREA_LIMIT_RATIO`` of the board, the function
    **automatically falls back to plain P1** (full phase-2 geometry), which is
    recorded in the projection marker.

    Never use for connectivity consumers, the SES terminal verdict, or any
    published report.
    """
    _validate(board, result)
    p = _params(kwargs)
    max_req = _max_required_clearance(board.rules)
    padding = (max_req + margin_mil) if margin_mil is not None else ROI_MARGIN_FACTOR * max_req
    if padding < 0.0:
        raise ValueError("ROI padding must be non-negative")

    if roi is None:
        geoms: List[BaseGeometry] = []
        for item in changed:
            if isinstance(item, (TrackSeg, ViaInst, Pad, Keepout)):
                g = (_geom_of(item))
            elif isinstance(item, tuple) and item:
                g = _geom_of(item[0])
            else:
                g = item
            if hasattr(g, "is_empty"):
                geoms.append(g)
        roi = _roi_bounds_from_geometry(geoms, padding)
    if roi is None:
        raise ValueError("ROI projection requires changed geometry or an explicit roi")
    if len(roi) != 4:
        raise ValueError("roi must be a 4-tuple (x0, y0, x1, y1)")
    x0, y0, x1, y1 = float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3])
    if x1 < x0 or y1 < y0:
        raise ValueError("invalid ROI rectangle")
    bounds = (x0, y0, x1, y1)

    ratio = _roi_area_ratio(bounds, board)
    fallback_reason: Optional[str] = None
    if ratio > ROI_AREA_LIMIT_RATIO:
        fallback_reason = "roi_area_gate"
        _log.debug("ROI covers %.1f%% of board (> %.1f%%); falling back to P1",
                   ratio * 100.0, ROI_AREA_LIMIT_RATIO * 100.0)
    else:
        # The upper gate alone cannot catch a too-small/misplaced ROI: such an
        # ROI silently returns zero violations (independent review §3.3).
        small = _small_roi_reason(bounds, board, result, padding)
        if small is not None:
            fallback_reason = small
            _log.debug("ROI rejected (%s); falling back to P1", small)
    if fallback_reason is not None:
        report = project_clearance_only(board, result, **kwargs)
        # Mark the fallback explicitly.  ``roi_bounds`` is retained for
        # diagnostics but shadow consumers MUST check ``fallback_to_full``
        # before filtering the full-board report to these rejected bounds:
        # filtering a whole-board P1 report to a rejected ROI manufactured a
        # fake difference (independent review §3.2).
        meta: Dict[str, Any] = {
            "mode": "clearance_only", "fallback_reason": fallback_reason,
            "fallback_to_full": True, "roi_bounds": bounds,
            "roi_area_ratio": round(ratio, 6),
        }
        setattr(report, PROJECTED_MARKER, meta)
        return report

    # True input projection: feed the locked referee a board/result whose
    # clearance primitives are restricted to the ROI.  ``nets`` is empty (P1)
    # so phase 1 never reads the filtered pad list — no positional pad-index
    # hazard here.  The ROI padding guarantees that every primitive that can
    # participate in a violation inside the core ROI is retained.
    roi_poly = box(x0, y0, x1, y1)
    board_roi = replace(
        board,
        nets={},
        pads=[p for p in board.pads if p.shape_geom.intersects(roi_poly)],
        fixed_tracks=[s for s in board.fixed_tracks if s.to_geom().intersects(roi_poly)],
        fixed_vias=[v for v in board.fixed_vias if v.copper_geom().intersects(roi_poly)],
        keepouts=[k for k in board.keepouts if k.geom.intersects(roi_poly)],
    )
    result_roi = replace(
        result,
        tracks=[s for s in result.tracks if s.to_geom().intersects(roi_poly)],
        vias=[v for v in result.vias if v.copper_geom().intersects(roi_poly)],
        drc_report=None,
    )
    whole = check_board_drc(board_roi, result_roi, **p)
    # Belt-and-braces: keep only ROI-midpoint violations.  A correct input
    # projection makes this a no-op; it also bounds any boundary surprise.
    kept = _clearance_subset(whole, bounds)
    report = replace(whole, violations=kept)
    # Recompute counts from the retained list (the referee's counters are
    # derived from violations; keep the same derivation rule).
    from collections import Counter
    report.counts = dict(Counter(v.category for v in kept))
    report.sub_counts = dict(Counter(v.sub_type for v in kept))
    report.total = len(kept)
    report.passed = not kept
    return _mark(report, "roi_clearance_only", roi_bounds=bounds)


def _geom_of(item: Any) -> BaseGeometry:
    """Best-effort exact geometry of a routing primitive (no approximation)."""
    if isinstance(item, TrackSeg):
        return item.to_geom()
    if isinstance(item, ViaInst):
        return item.copper_geom()
    if isinstance(item, Pad):
        return item.shape_geom
    if isinstance(item, Keepout):
        return item.geom
    return item


# ---------------------------------------------------------------------------
# Safe wrappers — whitelist fallback for callers that will integrate later
# ---------------------------------------------------------------------------

def project_clearance_only_safe(board: BoardIR, result: RouteResult,
                                **kwargs: Any) -> Optional[DRCReport]:
    """Return a P1 report, or ``None`` to force whole-board fallback."""
    try:
        return project_clearance_only(board, result, **kwargs)
    except Exception as exc:  # noqa: BLE001 - explicit whitelist fallback
        _log.warning("P1 projection failed; falling back to whole board: %s", exc)
        return None


def project_connectivity_only_safe(board: BoardIR, result: RouteResult,
                                   nets: Optional[Iterable[str]] = None,
                                   **kwargs: Any) -> Optional[DRCReport]:
    """Return a P2 report, or ``None`` to force whole-board fallback."""
    try:
        return project_connectivity_only(board, result, nets=nets, **kwargs)
    except Exception as exc:  # noqa: BLE001 - explicit whitelist fallback
        _log.warning("P2 projection failed; falling back to whole board: %s", exc)
        return None


def project_roi_clearance_only_safe(board: BoardIR, result: RouteResult,
                                    **kwargs: Any) -> Optional[DRCReport]:
    """Return a P3 report, or ``None`` to force whole-board fallback."""
    try:
        return project_roi_clearance_only(board, result, **kwargs)
    except Exception as exc:  # noqa: BLE001 - explicit whitelist fallback
        _log.warning("P3 projection failed; falling back to whole board: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Explicit production wiring (all gates OFF by default)
# ---------------------------------------------------------------------------

#: Module-level accumulator of DRC-local decisions for the current process.
#: Reset with :func:`reset_wiring_stats`.  Read-only telemetry: never affects a
#: verdict.  Each call to :func:`wired_referee` appends exactly one record.
_WIRING_STATS: List[Dict[str, Any]] = []


def reset_wiring_stats() -> None:
    """Clear the per-process DRC-local wiring telemetry (safe no-op)."""
    _WIRING_STATS.clear()


def wiring_stats() -> Dict[str, Any]:
    """Summarise DRC-local usage: calls, mode counts, ROI hits/fallbacks.

    The summary is a plain dict suitable for process telemetry / A/B reports.
    It reports what happened, not what should have happened, so it is safe to
    publish alongside (never in place of) the authoritative DRC numbers.
    """
    by_mode: Dict[str, int] = {}
    roi_hit = 0
    roi_fallback = 0
    roi_fallback_reasons: Dict[str, int] = {}
    for rec in _WIRING_STATS:
        mode = str(rec.get("mode", "full"))
        by_mode[mode] = by_mode.get(mode, 0) + 1
        if rec.get("roi_hit") is True:
            roi_hit += 1
        if rec.get("roi_fallback") is True:
            roi_fallback += 1
            reason = str(rec.get("roi_fallback_reason", "unknown"))
            roi_fallback_reasons[reason] = roi_fallback_reasons.get(reason, 0) + 1
    return {
        "enabled": any(enabled(g) for g in
                       (ENV_CLEARANCE, ENV_CONNECTIVITY, ENV_ROI)),
        "calls": len(_WIRING_STATS),
        "by_mode": dict(by_mode),
        "roi_hit": roi_hit,
        "roi_fallback": roi_fallback,
        "roi_fallback_reasons": roi_fallback_reasons,
    }


def wired_referee(board: BoardIR, result: RouteResult, consumer: str,
                  changed: Sequence[Any] = (),
                  nets: Optional[Iterable[str]] = None,
                  **kwargs: Any) -> DRCReport:
    """Route a *safe* consumer through DRC-local projection, or full board.

    This is the single production entry point for explicit opt-in.  With every
    gate OFF (the default) the behaviour is a byte-for-byte pass-through to the
    unmodified, locked ``check_board_drc`` — no projection is constructed, so
    default behaviour cannot change.  Projection is used only when the caller's
    ``consumer`` is on the design's whitelist for that primitive AND the
    matching env gate is explicitly ``1``.  Any projection failure falls back
    to the full board (whitelist, never blacklist).

    ``consumer`` is one of: ``c3_rollback`` / ``detect_exact`` (allow P1, and
    P3 when the ROI gate is on), ``stitch_terminals`` (allow P1/P2),
    ``enforce_clearance`` (allow P1 only), ``inclusive_*`` (P1 only).  The SES
    terminal verdict and other authoritative callers must NOT use this helper.

    The returned report is a normal ``DRCReport`` for internal consumers only;
    projected reports carry :data:`PROJECTED_MARKER` and report-layer guards
    still refuse to publish them.  Decision telemetry is recorded in
    :func:`wiring_stats`; it is never written into a verdict.
    """
    p3_enabled = is_enabled("p3")
    p1_enabled = is_enabled("p1") or p3_enabled
    p2_enabled = is_enabled("p2")
    allow_p1 = consumer in ("c3_rollback", "detect_exact", "stitch_terminals",
                            "enforce_clearance")
    allow_p3 = consumer in ("c3_rollback", "detect_exact")
    allow_p2 = consumer == "stitch_terminals"

    rec: Dict[str, Any] = {"consumer": consumer, "mode": "full"}

    if allow_p3 and p3_enabled and changed:
        report = project_roi_clearance_only_safe(board, result, changed=changed,
                                                 **kwargs)
        if report is not None:
            meta = getattr(report, PROJECTED_MARKER, {}) or {}
            rec["mode"] = "roi_clearance_only"
            rec["roi_hit"] = not bool(meta.get("fallback_to_full"))
            rec["roi_fallback"] = bool(meta.get("fallback_to_full") or
                                       meta.get("fallback_reason"))
            if meta.get("fallback_reason"):
                rec["roi_fallback_reason"] = str(meta["fallback_reason"])
            _WIRING_STATS.append(rec)
            return report
        rec["roi_fallback"] = True
        rec["roi_fallback_reason"] = "projection_exception"
    elif allow_p1 and p1_enabled:
        # A caller may request P3 explicitly without supplying changed
        # geometry; fall through to P1 rather than fabricate an ROI.
        report = project_clearance_only_safe(board, result, **kwargs)
        if report is not None:
            rec["mode"] = "clearance_only"
            _WIRING_STATS.append(rec)
            return report
        rec["p1_fallback"] = True
    elif allow_p2 and p2_enabled:
        report = project_connectivity_only_safe(board, result, nets=nets,
                                                **kwargs)
        if report is not None:
            rec["mode"] = "connectivity_only"
            _WIRING_STATS.append(rec)
            return report
        rec["p2_fallback"] = True

    # Default / disabled / whitelist-excluded / fallback: locked full board.
    _WIRING_STATS.append(rec)
    return check_board_drc(board, result, **kwargs)


# ---------------------------------------------------------------------------
# Shadow comparison interface (full vs projected)
# ---------------------------------------------------------------------------

def _record_list(report: DRCReport, categories: frozenset) -> List[Dict[str, Any]]:
    """Exact field-by-field serialisation of selected violations."""
    return [
        {
            "category": v.category, "sub_type": v.sub_type,
            "net_a": v.net_a, "net_b": v.net_b, "layer": v.layer,
            "x": v.x, "y": v.y, "measured_mil": v.measured_mil,
            "required_mil": v.required_mil, "detail": v.detail,
        }
        for v in report.violations if v.category in categories
    ]


def shadow_compare(board: BoardIR, result: RouteResult, primitive: str,
                   projected: Optional[DRCReport] = None,
                   **kwargs: Any) -> Dict[str, Any]:
    """Compare a projected report against a fresh full-board adjudication.

    This is the **only** place that may run both judgements for comparison.
    It is explicit-only: callers must opt in.  The returned record contains
    full/projected violation lists (field-by-field), their counts, and a
    boolean ``equivalent``.  It never mutates ``result.drc_report`` and never
    replaces a verdict.  If ``GPUROUTER_DRC_LOCAL_SHADOW`` is ``0`` the
    full-board call is skipped and ``shadow_enabled`` is reported False.

    ``primitive`` is one of ``p1`` / ``p2`` / ``p3``.  For ``p2`` an optional
    ``nets`` keyword restricts the compared connectivity subset.  For ``p3``
    pass ``changed`` / ``roi``; the comparison filters full-board clearance
    violations to the projected ROI.  If P3 fell back to whole-board P1
    (``fallback_to_full`` in the marker), ROI filtering is skipped and the
    record carries ``roi_fallback`` / ``roi_filtered=False`` so a full-vs-full
    comparison is never reported as a fake ROI difference.
    """
    if primitive not in ("p1", "p2", "p3"):
        raise ValueError(f"unknown projection primitive: {primitive}")
    shadow = shadow_enabled()
    if projected is None:
        projected = {
            "p1": project_clearance_only,
            "p2": project_connectivity_only,
            "p3": project_roi_clearance_only,
        }[primitive](board, result, **{
            k: v for k, v in kwargs.items()
            if k in ("nets", "changed", "roi", "margin_mil",
                     "include_fixed", "include_same_footprint",
                     "touch_tol_mil", "clearance_eps_mil")
        })
    record: Dict[str, Any] = {
        "primitive": primitive,
        "shadow_enabled": shadow,
        "projected_mode": getattr(projected, PROJECTED_MARKER, {}).get("mode", "unknown"),
    }
    if not shadow:
        record["equivalent"] = None
        return record

    full = check_board_drc(board, result, **_full_params(kwargs))
    if primitive == "p1":
        cat = CLEARANCE_CATEGORIES
        full_list = _record_list(full, cat)
        proj_list = _record_list(projected, cat)
    elif primitive == "p2":
        cat = CONNECTIVITY_CATEGORIES
        nets = kwargs.get("nets")
        wanted = set(nets) if nets is not None else None
        full_list = [r for r in _record_list(full, cat)
                     if wanted is None or r["net_a"] in wanted]
        proj_list = _record_list(projected, cat)
    else:  # p3 — compare clearance in the ROI, unless P3 fell back to full P1
        cat = CLEARANCE_CATEGORIES
        meta = getattr(projected, PROJECTED_MARKER, {})
        bounds = meta.get("roi_bounds")
        fallback = meta.get("fallback_reason")
        fallback_to_full = bool(meta.get("fallback_to_full") or fallback is not None)
        full_list = _record_list(full, cat)
        proj_list = _record_list(projected, cat)
        record["roi_fallback"] = fallback
        record["fallback_to_full"] = fallback_to_full
        if fallback_to_full:
            # The projection already ran the full-board P1 referee.  Filtering
            # the full list to the rejected ROI would manufacture a fake
            # difference (independent review §3.2); compare full vs full.
            record["roi_bounds"] = None
            record["roi_filtered"] = False
        elif bounds is not None:
            x0, y0, x1, y1 = bounds
            full_list = [r for r in full_list
                         if x0 <= r["x"] <= x1 and y0 <= r["y"] <= y1]
            record["roi_bounds"] = bounds
            record["roi_filtered"] = True
        else:
            record["roi_bounds"] = None
            record["roi_filtered"] = False

    record.update({
        "full_violations": full_list,
        "projected_violations": proj_list,
        "full_counts": {k: len([r for r in full_list if r["category"] == k])
                        for k in sorted({r["category"] for r in full_list})},
        "projected_counts": {k: len([r for r in proj_list if r["category"] == k])
                             for k in sorted({r["category"] for r in proj_list})},
        "equivalent": full_list == proj_list,
        "telemetry": {TELEMETRY_KEY: record["projected_mode"]},
    })
    return record


__all__ = [
    "CONNECTIVITY_CATEGORIES", "CONNECTIVITY_SUBTYPES",
    "CLEARANCE_CATEGORIES", "CLEARANCE_SUBTYPES",
    "ENV_SHADOW", "ENV_CLEARANCE", "ENV_CONNECTIVITY", "ENV_ROI",
    "PROJECTED_MARKER", "TELEMETRY_KEY", "ROI_AREA_LIMIT_RATIO",
    "ROI_MIN_SIDE_FACTOR_DEFAULT", "ROI_MIN_OBSTACLE_COVERAGE_DEFAULT",
    "ENV_ROI_MIN_SIDE_FACTOR", "ENV_ROI_MIN_OBSTACLE_COVERAGE",
    "roi_min_side_factor", "roi_min_obstacle_coverage",
    "ARTIFICIAL_ZERO_MODES",
    "UNAVAILABLE_MARKER", "ProjectedReportLeakError",
    "enabled", "shadow_enabled", "is_enabled",
    "is_projected", "is_artificial_zero_drc", "assert_publishable_drc", "unavailable_drc",
    "publishable_drc_summary",
    "project_clearance_only", "project_connectivity_only",
    "project_roi_clearance_only",
    "project_clearance_only_safe", "project_connectivity_only_safe",
    "project_roi_clearance_only_safe",
    "reset_wiring_stats", "wiring_stats", "wired_referee",
    "shadow_compare",
]
