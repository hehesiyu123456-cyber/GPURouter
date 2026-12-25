"""S5/S6 — shadow-only, O(1) convergence-round criterion (default OFF).

This sidecar implements the four-condition criterion described in
``scratch/S5_S6_DRC局部化与收敛轮数_只读设计_20261212.md`` §3.2/§3.3.
The design states: "继续下一轮当且仅当 C1∧C2∧C3∧C4" — C1–C4 are **continue**
conditions, and the round is finished when any one of them is unmet:

* C1 absolute necessity — the round still has work:
  ``conflicts > 0 or unrouted > 0`` (with a completion sanity anchor);
* C2 segmented marginal benefit — the proxy-conflict reduction reaches 5 %
  for iterations <= 2 and 10 % from iteration 3 onward;
* C3 connectivity must not regress — ``unrouted`` never increases;
* C4 high-priority coverage — an unattempted stalled high-priority task with
  a rippable lower-priority blocker in its shove window is still available,
  so one more round is allowed before handing over to legalization.

Polarity (audited 2026-12-12, see
``scratch/task_convergence_shadow_20261212/收敛判据极性审计与修正_20261212.md``):
``should_stop_shadow=True`` means "the design would stop this round", i.e.
**at least one of C1–C4 is unmet** (subject to the C5 hard floor, which
suppresses any stop before ``iteration >= 2``).  All four met means
"continue" and yields ``should_stop_shadow=False``.  An earlier version
of this module inverted that decision (all met -> stop); that was corrected
here because the design's C1–C4 are continue signals.  The flag remains
**advisory only**: it is never wired to the production loop, which keeps its
existing guard unchanged.  Unknown input still keeps the flag False.

Safety contract
---------------
``evaluate_shadow`` is a **pure function**: it reads per-round telemetry only,
never imports / calls the router, the DRC referee or any GPU code, and never
mutates its input.  It recommends a stop **only** when at least one of C1–C4
is unmet (i.e. the design's "continue" conjunction is broken).  Every missing
field, out-of-range value, ambiguous alias, non-finite number or otherwise
uninterpretable input yields ``should_stop_shadow=False`` with
``status="unknown"`` — shadow mode must never stop the real loop on data it
cannot explain.  The C5 hard floor (``iteration >= 2``) mirrors the design's
"C5" guard and is also conservative-by-default: below it no stop is
recommended even when C1–C4 are unmet.

Integration contract
--------------------
Nothing in ``pathfinder.py`` imports or calls this module.  The only entry
point for a future caller is ``record_shadow``, gated by
``GPUROUTER_CONVERGENCE_SHADOW`` (default ``0``; only the literal ``"1"`` turns
it on).  With the gate off it returns ``None`` and appends nothing; callers can
therefore add a single recording line later without changing any verdict.
``snapshot_from_iter_record`` shows how to build a snapshot from the existing
``it_rec`` telemetry in O(1) — no new DRC call, no new geometry measurement.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

_log = logging.getLogger(__name__)

#: Env gate for the shadow recorder.  Default OFF; no existing env is reused.
ENV_CONVERGENCE_SHADOW = "GPUROUTER_CONVERGENCE_SHADOW"

#: Telemetry field names.  ``iter`` is accepted as an alias of ``iteration``
#: because ``pathfinder.py``'s ``it_rec`` uses that spelling.
KEY_ITERATION = "iteration"
KEY_ITERATION_ALIAS = "iter"
KEY_CONFLICTS = "conflicts"
KEY_PREV_CONFLICTS = "prev_conflicts"
KEY_UNROUTED = "unrouted"
KEY_PREV_UNROUTED = "prev_unrouted"
KEY_COMPLETION = "completion"
KEY_HIGH_PRIORITY_RESCUABLE = "high_priority_rescuable"

#: Verdict statuses / reason codes (stable strings for telemetry + tests).
STATUS_STOP = "stop"
STATUS_CONTINUE = "continue"
STATUS_UNKNOWN = "unknown"

REASON_STOP = "stop_a_continue_condition_is_unmet"
REASON_CONTINUE = "continue_all_four_conditions_met"
REASON_MIN_ITERATION = "continue_C5_min_iteration_not_reached"
REASON_C1_ABSOLUTE = "stop_C1_no_remaining_work"
REASON_C2_MARGINAL = "stop_C2_marginal_benefit_insufficient"
REASON_C3_CONNECTIVITY = "stop_C3_connectivity_regressed"
REASON_C4_NO_RESCUABLE = "stop_C4_no_high_priority_rescue_available"
REASON_UNKNOWN = "unknown_missing_or_uninterpretable_telemetry"

_CONDITION_NAMES = (
    "C1_absolute",
    "C2_marginal_benefit",
    "C3_connectivity_no_regression",
    "C4_high_priority_coverage",
)

_MISSING = object()


@dataclass(frozen=True)
class ShadowThresholds:
    """Tunable constants; defaults are the design-doc values (§3.2).

    These are *new shadow-only* constants.  No existing engine default, judge
    parameter or production threshold is read or changed by this module.
    """

    #: Marginal benefit required for iterations <= ``early_iterations``.
    early_reduction: float = 0.05
    #: Marginal benefit required from ``early_iterations + 1`` onward.
    late_reduction: float = 0.10
    #: Last "early" iteration (design: ``it <= 2`` uses 5 %, ``it >= 3`` 10 %).
    early_iterations: int = 2
    #: C1 absolute-necessity floor: at least this many proxy conflicts or
    #: unrouted connections must exist for the round to have work to do.
    #: Default 1 mirrors the design's ``c_t > 0 or u_t > 0``; it is a *new*
    #: shadow constant, not an engine default.
    absolute_work_floor: int = 1
    #: Completion sanity floor; 0.0 means "valid range only" by default.
    min_completion: float = 0.0
    #: C5 hard floor: no shadow stop before this iteration (design: ``it >= 2``).
    min_iteration: int = 2


def shadow_enabled() -> bool:
    """True only when the shadow gate is explicitly set to ``"1"``."""
    return os.environ.get(ENV_CONVERGENCE_SHADOW, "0") == "1"


def _valid_thresholds(t: ShadowThresholds) -> bool:
    values = (t.early_reduction, t.late_reduction)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) for v in values):
        return False
    if not 0.0 <= t.early_reduction <= 1.0 or not 0.0 <= t.late_reduction <= 1.0:
        return False
    if not isinstance(t.early_iterations, int) or isinstance(t.early_iterations, bool):
        return False
    if not isinstance(t.min_iteration, int) or isinstance(t.min_iteration, bool):
        return False
    if (not isinstance(t.absolute_work_floor, int) or isinstance(t.absolute_work_floor, bool)
            or t.absolute_work_floor < 0):
        return False
    if (not isinstance(t.min_completion, (int, float)) or isinstance(t.min_completion, bool)
            or not math.isfinite(t.min_completion) or not 0.0 <= t.min_completion <= 1.0):
        return False
    return t.early_iterations >= 1 and t.min_iteration >= 1


def _read_int(telemetry: Mapping[str, Any], key: str,
              alias: Optional[str] = None) -> Tuple[Optional[int], bool]:
    """Read a non-negative integral telemetry field.

    Returns ``(value, ok)``.  ``bool`` is rejected explicitly (``True`` is an
    ``int`` subclass in Python but is never a valid count here); integral
    floats such as ``3.0`` are accepted because telemetry may be JSON-decoded.
    """
    value = telemetry.get(key, _MISSING)
    if alias is not None and alias in telemetry and key in telemetry:
        # A3: both spellings supplied. Keep the documented canonical-key
        # precedence (no verdict change), but surface a genuine disagreement
        # instead of silently discarding the alias.
        canonical_ok = (value is not None and not isinstance(value, bool)
                        and (isinstance(value, int)
                             or (isinstance(value, float) and math.isfinite(value)
                                 and value.is_integer())))
        alias_raw = telemetry[alias]
        alias_ok = (alias_raw is not None and not isinstance(alias_raw, bool)
                    and (isinstance(alias_raw, int)
                         or (isinstance(alias_raw, float) and math.isfinite(alias_raw)
                             and alias_raw.is_integer())))
        if canonical_ok and alias_ok and int(value) != int(alias_raw):
            _log.warning("telemetry alias conflict: %s=%r and %s=%r differ; "
                         "using canonical %s", key, value, alias, alias_raw, key)
    if value is _MISSING and alias is not None:
        value = telemetry.get(alias, _MISSING)
    if value is _MISSING or value is None or isinstance(value, bool):
        return None, False
    if isinstance(value, int):
        number = int(value)
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        number = int(value)
    else:
        return None, False
    if number < 0:
        return None, False
    return number, True


def _read_unit_float(telemetry: Mapping[str, Any], key: str) -> Tuple[Optional[float], bool]:
    """Read a finite ``[0, 1]`` telemetry field (e.g. completion)."""
    value = telemetry.get(key, _MISSING)
    if value is _MISSING or value is None or isinstance(value, bool):
        return None, False
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None, False
    number = float(value)
    if not 0.0 <= number <= 1.0:
        return None, False
    return number, True


def _verdict(should_stop: bool, status: str, reason: str,
             conditions: Dict[str, str], metrics: Dict[str, Any],
             unknown_fields: List[str]) -> Dict[str, Any]:
    return {
        "should_stop_shadow": bool(should_stop),
        "status": status,
        "reason": reason,
        "conditions": conditions,
        "metrics": metrics,
        "unknown_fields": unknown_fields,
    }


def evaluate_shadow(telemetry: Optional[Mapping[str, Any]],
                    thresholds: Optional[ShadowThresholds] = None) -> Dict[str, Any]:
    """Evaluate the shadow stop decision from per-round telemetry only.

    C1–C4 are the design's *continue* conditions.  ``should_stop_shadow`` is
    True when the continue conjunction is broken (any condition fails), never
    when all four pass.  A ``conditions`` value of ``"pass"`` therefore means
    "continue signal present"; ``"fail"`` means "stop signal present".

    Args:
        telemetry: mapping with ``iteration`` (or ``iter``), ``conflicts``,
            ``prev_conflicts``, ``unrouted``, ``prev_unrouted``, ``completion``
            and ``high_priority_rescuable``.  All are required; any missing or
            uninterpretable value forces an ``unknown`` verdict.
        thresholds: optional :class:`ShadowThresholds` override.  The defaults
            come from the design doc and are not engine defaults.

    Returns:
        A dict with ``should_stop_shadow``, ``reason``, ``metrics`` (plus
        ``status``, ``conditions`` and ``unknown_fields``).  It never raises on
        malformed telemetry — malformed means ``unknown``, never ``stop``.
    """
    t = thresholds if thresholds is not None else ShadowThresholds()
    conditions = {name: "unknown" for name in _CONDITION_NAMES}
    metrics: Dict[str, Any] = {
        "iteration": None,
        "conflicts": None,
        "prev_conflicts": None,
        "unrouted": None,
        "prev_unrouted": None,
        "completion": None,
        "reduction": None,
        "reduction_threshold": None,
        "high_priority_rescuable": None,
    }
    if not isinstance(t, ShadowThresholds) or not _valid_thresholds(t):
        return _verdict(False, STATUS_UNKNOWN, REASON_UNKNOWN, conditions, metrics,
                        ["thresholds"])
    if not isinstance(telemetry, Mapping):
        return _verdict(False, STATUS_UNKNOWN, REASON_UNKNOWN, conditions, metrics,
                        ["telemetry"])

    unknown: List[str] = []

    def read_count(key: str, alias: Optional[str] = None) -> Optional[int]:
        value, ok = _read_int(telemetry, key, alias)
        if not ok:
            # Report the field actually supplied so callers can fix the right
            # key (``it_rec`` uses ``iter``, not ``iteration``).
            supplied = key if key in telemetry else (alias or key)
            if supplied not in unknown:
                unknown.append(supplied)
        return value

    iteration = read_count(KEY_ITERATION, KEY_ITERATION_ALIAS)
    conflicts = read_count(KEY_CONFLICTS)
    prev_conflicts = read_count(KEY_PREV_CONFLICTS)
    unrouted = read_count(KEY_UNROUTED)
    prev_unrouted = read_count(KEY_PREV_UNROUTED)
    rescuable = read_count(KEY_HIGH_PRIORITY_RESCUABLE)
    completion, completion_ok = _read_unit_float(telemetry, KEY_COMPLETION)
    if not completion_ok:
        unknown.append(KEY_COMPLETION)

    metrics.update({
        "iteration": iteration,
        "conflicts": conflicts,
        "prev_conflicts": prev_conflicts,
        "unrouted": unrouted,
        "prev_unrouted": prev_unrouted,
        "completion": completion,
        "high_priority_rescuable": rescuable,
    })
    if unknown:
        return _verdict(False, STATUS_UNKNOWN, REASON_UNKNOWN, conditions, metrics, unknown)

    assert iteration is not None and conflicts is not None and prev_conflicts is not None
    assert unrouted is not None and prev_unrouted is not None and rescuable is not None
    assert completion is not None

    # O(1) reuse of the previously recorded proxy conflict count.  max(1, ...)
    # matches the design doc and avoids a divide-by-zero when both are 0; such
    # a zero-reduction round still has to clear the marginal-benefit gate.
    reduction = (prev_conflicts - conflicts) / max(1, prev_conflicts)
    reduction_threshold = t.early_reduction if iteration <= t.early_iterations else t.late_reduction
    metrics["reduction"] = reduction
    metrics["reduction_threshold"] = reduction_threshold

    # C1–C4 are the design's CONTINUE signals (design §3.2: "继续下一轮当且仅当
    # C1∧C2∧C3∧C4").  "pass" means the continue signal is present.
    # C1: the round still has work (``c_t > 0 or u_t > 0``) with a sane
    # completion anchor; C2: marginal reduction meets the staged threshold;
    # C3: connectivity does not regress; C4: a high-priority rescue is still
    # available (rescuable > 0), which keeps the round worth continuing.
    c1 = (conflicts + unrouted >= t.absolute_work_floor
          and completion >= t.min_completion)
    c2 = reduction >= reduction_threshold
    c3 = unrouted <= prev_unrouted
    c4 = rescuable > 0
    conditions.update({
        "C1_absolute": "pass" if c1 else "fail",
        "C2_marginal_benefit": "pass" if c2 else "fail",
        "C3_connectivity_no_regression": "pass" if c3 else "fail",
        "C4_high_priority_coverage": "pass" if c4 else "fail",
    })

    # C5 is a hard floor, not one of the four conditions: below it no stop is
    # recommended even when a continue condition is unmet.
    if iteration < t.min_iteration:
        return _verdict(False, STATUS_CONTINUE, REASON_MIN_ITERATION,
                        conditions, metrics, [])
    # STOP as soon as any continue condition is unmet.  Report the first
    # unmet condition as the reason; conditions themselves are all recorded
    # above, so callers can inspect the full conjunction.
    for passed, reason in (
        (c1, REASON_C1_ABSOLUTE),
        (c2, REASON_C2_MARGINAL),
        (c3, REASON_C3_CONNECTIVITY),
        (c4, REASON_C4_NO_RESCUABLE),
    ):
        if not passed:
            return _verdict(True, STATUS_STOP, reason, conditions, metrics, [])
    # All four continue signals present: the design would run another round.
    return _verdict(False, STATUS_CONTINUE, REASON_CONTINUE, conditions, metrics, [])


def snapshot_from_iter_record(iter_record: Mapping[str, Any],
                              prev_record: Optional[Mapping[str, Any]] = None,
                              *,
                              completion: Any = None,
                              high_priority_rescuable: Any = None) -> Dict[str, Any]:
    """Build a shadow snapshot from an existing ``it_rec`` row (O(1), read-only).

    ``prev_record`` supplies ``prev_conflicts`` / ``prev_unrouted``; omitting it
    leaves those fields absent so :func:`evaluate_shadow` reports ``unknown``
    rather than guessing.  ``completion`` and ``high_priority_rescuable`` are
    passed through verbatim (missing -> ``None`` -> ``unknown``).  This helper
    is offered for a future recording line only; no production call site uses
    it in this change.
    """
    current: Mapping[str, Any] = iter_record if isinstance(iter_record, Mapping) else {}
    previous: Mapping[str, Any] = prev_record if isinstance(prev_record, Mapping) else {}
    snapshot: Dict[str, Any] = {
        KEY_ITERATION: current.get(KEY_ITERATION, current.get(KEY_ITERATION_ALIAS)),
        KEY_CONFLICTS: current.get(KEY_CONFLICTS),
        KEY_UNROUTED: current.get(KEY_UNROUTED),
        KEY_PREV_CONFLICTS: previous.get(KEY_CONFLICTS),
        KEY_PREV_UNROUTED: previous.get(KEY_UNROUTED),
        KEY_COMPLETION: completion,
        KEY_HIGH_PRIORITY_RESCUABLE: high_priority_rescuable,
    }
    return snapshot


def record_shadow(telemetry: Optional[Mapping[str, Any]],
                  history: Optional[List[Dict[str, Any]]] = None,
                  *,
                  thresholds: Optional[ShadowThresholds] = None,
                  force: bool = False) -> Optional[Dict[str, Any]]:
    """Gate-controlled shadow recorder.

    With ``GPUROUTER_CONVERGENCE_SHADOW != "1"`` this returns ``None`` and does
    not touch ``history``.  When enabled (or when ``force=True`` for offline
    tests), it evaluates the verdict and returns an append-only record; passing
    a list as ``history`` appends that record so an integration point can reuse
    ``iter_history`` without changing the loop's decisions.
    """
    if not force and not shadow_enabled():
        return None
    verdict = evaluate_shadow(telemetry, thresholds)
    record: Dict[str, Any] = {
        "iteration": verdict["metrics"]["iteration"],
        "shadow": verdict,
    }
    if history is not None:
        if not isinstance(history, list):
            raise TypeError("history must be a list when provided")
        history.append(record)
    return record


__all__ = [
    "ENV_CONVERGENCE_SHADOW",
    "KEY_ITERATION", "KEY_ITERATION_ALIAS", "KEY_CONFLICTS", "KEY_PREV_CONFLICTS",
    "KEY_UNROUTED", "KEY_PREV_UNROUTED", "KEY_COMPLETION",
    "KEY_HIGH_PRIORITY_RESCUABLE",
    "STATUS_STOP", "STATUS_CONTINUE", "STATUS_UNKNOWN",
    "REASON_STOP", "REASON_CONTINUE", "REASON_MIN_ITERATION", "REASON_C1_ABSOLUTE", "REASON_C2_MARGINAL",
    "REASON_C3_CONNECTIVITY", "REASON_C4_NO_RESCUABLE", "REASON_UNKNOWN",
    "ShadowThresholds", "shadow_enabled", "evaluate_shadow",
    "snapshot_from_iter_record", "record_shadow",
]
