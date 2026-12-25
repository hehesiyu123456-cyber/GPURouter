"""Stage B #1 — human-like trace-width ladder (opt-in, default OFF).

Env: GPUROUTER_HUMAN_WIDTH=1 enables; unset/0 leaves routing byte-identical.
Read-only on the three locked files; calls the LOCKED ExactDRC only.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg
from gpurouter.drc.exact_drc import check_board_drc  # LOCKED — read-only call

from .human_common import (
    POWER_TRUNK_UPPER_FIX_MIL, POWER_TRUNK_THRESHOLD_MIL,
    TARGET_WIDTH_MIL, categorise_nets, drc_regressed, judge_board,
    net_length,
)

HUMAN_WIDTH_ENABLED = os.environ.get("GPUROUTER_HUMAN_WIDTH", "0") == "1"


def load_width_profile() -> Optional[Dict[str, float]]:
    """Optional board-calibrated width profile (explicit opt-in, default OFF).

    ``GPUROUTER_HUMAN_WIDTH_PROFILE`` names a JSON file with absolute target
    widths in mil, e.g. ``{"power_trunk": 10, "power_branch": 5,
    "gnd": 10, "signal": 6, "differential": 4}``.  Missing/invalid values are
    ignored so production defaults stay byte-identical when unset.
    """
    path = os.environ.get("GPUROUTER_HUMAN_WIDTH_PROFILE", "")
    if not path:
        return None
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    out: Dict[str, float] = {}
    for key in ("power_trunk", "power_branch", "gnd", "signal", "differential"):
        try:
            val = float(raw[key])
        except (KeyError, TypeError, ValueError):
            continue
        if 1.0 <= val <= 200.0:
            out[key] = val
    return out or None


def _segment_target(cat: str, width: float,
                    profile: Optional[Dict[str, float]] = None) -> Optional[float]:
    """Width target for one segment of a given net category.

    With a profile, every segment of a category is snapped to that category's
    author-derived target (trunk/branch split by the same 10 mil threshold).
    Without a profile the original stage-B targets are used unchanged.
    """
    if profile:
        if cat == "power":
            return profile.get("power_trunk" if width >= POWER_TRUNK_THRESHOLD_MIL
                               else "power_branch")
        return profile.get(cat)
    if cat == "power":
        if width > 15.01:
            return POWER_TRUNK_UPPER_FIX_MIL
        if width < POWER_TRUNK_THRESHOLD_MIL - 0.01:
            return None  # leave narrow power branches untouched
        return None       # already inside trunk band
    if cat == "gnd":
        return TARGET_WIDTH_MIL.get(cat) if abs(width - 8.0) > 0.01 else None
    if cat == "differential":
        return TARGET_WIDTH_MIL.get(cat) if width > 4.01 else None
    if cat == "signal":
        return TARGET_WIDTH_MIL.get(cat) if width > 5.6 else None
    return None


def apply_human_width(
    board: BoardIR,
    result: RouteResult,
    enabled: bool = True,
    length_growth_limit: float = 0.02,
) -> Tuple[RouteResult, Dict]:
    """Return a width-regularised RouteResult plus telemetry.

    Input is never mutated.  All width edits are applied in one batch, then a
    whole-board ExactDRC judgement identifies offending nets; every net that
    introduced a new clearance violation is rolled back individually with a
    final ExactDRC confirmation.  Connectivity cannot change (width only),
    and per-net length growth is bounded.
    """
    t0 = time.perf_counter()
    profile = load_width_profile()
    report: Dict = {
        "enabled": enabled, "applied": False, "reverted": False, "reason": "",
        "nets_changed": 0, "segments_changed": 0, "nets_reverted": 0,
        "profile": profile, "drc_before": {}, "drc_after": {}, "elapsed_sec": 0.0,
    }
    if not enabled or not result.tracks:
        report["reason"] = "disabled" if not enabled else "no_tracks"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    board_before = judge_board(board, result)
    report["drc_before"] = board_before

    cats = categorise_nets(s.net for s in result.tracks)
    plan: Dict[str, List[int]] = {}
    targets: Dict[int, float] = {}
    for i, s in enumerate(result.tracks):
        cat = cats.get(s.net, "signal")
        target = _segment_target(cat, float(s.width), profile)
        if target is None or abs(float(s.width) - target) <= 1e-6:
            continue
        targets[i] = target
        plan.setdefault(s.net, []).append(i)

    if not plan:
        report["reason"] = "no-width-candidates"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    # Profile mode is deliberately NARROW-ONLY: shrinking copper can never
    # create a clearance violation, so these edits are provably safe without
    # extra referee calls.  Widening to an author trunk width is skipped — it
    # needs a per-segment ExactDRC ROI gate that is too slow on full boards and
    # is left to a separate, explicitly opted-in pass.
    roi_skipped = 0
    if profile:
        kept: Dict[int, float] = {}
        for i, target in targets.items():
            if target <= float(result.tracks[i].width) + 1e-6:
                kept[i] = target
            else:
                roi_skipped += 1
        targets = kept
        report["widening_skipped"] = roi_skipped

    def apply_targets(tmap: Dict[int, float]):
        tracks = list(result.tracks)
        for i, target in tmap.items():
            tracks[i] = replace(tracks[i], width=target)
        return replace(result, tracks=tracks, drc_report=None)

    if profile:
        # Profile mode: narrow-only edits, ordered by shrinkage magnitude.
        # Binary-search the largest prefix that keeps every locked referee
        # counter no-worse (this also protects connectivity, not just clearance).
        ordered = sorted(targets.items(),
                         key=lambda kv: float(result.tracks[kv[0]].width) - kv[1],
                         reverse=True)

        def with_prefix(n: int):
            return apply_targets(dict(ordered[:n]))

        hi = len(ordered)
        out = with_prefix(hi)
        if drc_regressed(board_before, judge_board(board, out)):
            lo, hi = 0, hi
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if drc_regressed(board_before, judge_board(board, with_prefix(mid))):
                    hi = mid
                else:
                    lo = mid
            hi = lo
            out = with_prefix(hi)
        after = judge_board(board, out)
        report["profile_prefix_accepted"] = hi
        report["profile_prefix_total"] = len(ordered)
        report["nets_reverted"] = len(plan) - len({result.tracks[i].net for i, _ in ordered[:hi]})
        if drc_regressed(board_before, after):
            report["reverted"] = True
            report["reason"] = "ExactDRC board regression, no safe profile prefix"
            report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
            return result, report
    else:
        # Original stage-B behaviour: batch edit with per-net clearance rollback.
        out = apply_targets(targets)
        after = judge_board(board, out)
        if drc_regressed(board_before, after):
            rep = check_board_drc(board, out, include_fixed=False)
            bad_nets = ({v.net_a for v in rep.violations if v.category == "Clearance Error"}
                        | {v.net_b for v in rep.violations if v.category == "Clearance Error"})
            tracks = list(result.tracks)
            for net in bad_nets & set(plan):
                for i in plan[net]:
                    tracks[i] = result.tracks[i]
            out = replace(result, tracks=tracks, drc_report=None)
            after = judge_board(board, out)
            report["nets_reverted"] = len(bad_nets & set(plan))
            if drc_regressed(board_before, after):
                report["reverted"] = True
                report["reason"] = "ExactDRC board regression after per-net rollback"
                report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
                return result, report

    new_tracks = out.tracks
    changed_nets = [n for n in plan if any(
        abs(new_tracks[i].width - result.tracks[i].width) > 1e-6 for i in plan[n])]
    report["segments_changed"] = sum(
        1 for i in range(len(new_tracks))
        if abs(new_tracks[i].width - result.tracks[i].width) > 1e-6)
    report["nets_changed"] = len(changed_nets)
    report["drc_after"] = after
    if not changed_nets:
        report["reason"] = "no-legal-width-edit"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    report["applied"] = True
    report["reason"] = ("ok — %d nets width-regularised, %d segments snapped; "
                        "board ExactDRC no-worse" % (len(changed_nets),
                                                     report["segments_changed"]))
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return out, report
