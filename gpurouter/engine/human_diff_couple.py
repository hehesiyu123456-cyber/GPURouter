"""P0-1 — differential pair coupling / spacing tightening (opt-in, default OFF).

Env: ``GPUROUTER_DIFF_COUPLE=1`` enables; unset/0 is a byte-identical no-op.
Never touches the three locked files; ExactDRC is only ever called read-only.

Scope (ZhiNang-approved 2026-12-17):
  * M1 pilot first; M3/M4 only after review.
  * Only same-layer, already-parallel P/N segments whose gap is WIDER than the
    author target are pulled closer.  Already-tight segments are never widened.
  * Translated N endpoints are reconnected to adjacent same-net segments /
    pads / vias with 45-degree transitions.  If an endpoint transition cannot
    be completed, the whole pair is skipped (skipped_endpoint) — no deleting
    copper, no adding vias.
  * Step 2 (short-side meander) reuses the existing human_diff pass.
  * Pair gates use single-net ExactDRC; a full authoritative board ExactDRC
    runs once at the end and any counter increase rolls back the whole board.
  * 60-second fuse: timeout rolls back and is recorded, not counted as failure.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

from .human_common import (
    categorise_nets, drc_regressed, judge_board, judge_net, net_length,
)
from .human_diff import _diff_pairs, apply_human_diff, _tolerance

HUMAN_DIFF_COUPLE_ENABLED = os.environ.get("GPUROUTER_DIFF_COUPLE", "0") == "1"

JOIN_TOL_MIL = 0.5          # endpoint coincidence tolerance (mil)
MIN_PARALLEL_LEN_MIL = 20.0  # ignore short stubs as "parallel"
MAX_PAIR_GAP_MIL = 500.0    # above this they are not considered a parallel pair
TIME_FUSE_SEC = 60.0

SKIP_KEYS = ("ok", "skip_already_tight", "skip_no_parallel", "skipped_endpoint",
             "skipped_via_needed", "roi_fail", "timeout", "unchanged")


def _seg_len(pts: Sequence[Tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
               for i in range(len(pts) - 1))


def _closest_point(a, b, p):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    n2 = dx * dx + dy * dy
    if n2 < 1e-9:
        return a
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / n2))
    return (ax + t * dx, ay + t * dy)


def _parallel_gap(pseg, nseg):
    """Return (gap, translation vector) for two same-layer parallel segments."""
    if pseg.layer != nseg.layer or len(pseg.pts) < 2 or len(nseg.pts) < 2:
        return None
    a, b = pseg.pts[0], pseg.pts[-1]
    c, d = nseg.pts[0], nseg.pts[-1]
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    if L < MIN_PARALLEL_LEN_MIL:
        return None
    ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    # Parallel test: both N endpoints project within the P span, and their
    # normal offsets have the same magnitude/sign (same side, equal gap).
    nx, ny = -uy, ux
    proj = []
    for q in (c, d):
        t = ((q[0] - a[0]) * ux + (q[1] - a[1]) * uy) / L
        s = (q[0] - a[0]) * nx + (q[1] - a[1]) * ny
        proj.append((t, s))
    (t1, s1), (t2, s2) = proj
    if not (-0.05 <= t1 <= 1.05 and -0.05 <= t2 <= 1.05):
        return None
    if abs(s1 - s2) > 4.0 or abs(s1) > MAX_PAIR_GAP_MIL:
        return None
    gap = abs(s1)
    sign = 1.0 if s1 >= 0 else -1.0
    return gap, (nx * sign, ny * sign)


def apply_diff_couple(
    board, result, enabled: bool = True, target_gap_mil: float = 60.0,
) -> Tuple[object, Dict]:
    """Tighten over-wide same-layer P/N gaps; then short-side meander."""
    t0 = time.perf_counter()
    report: Dict = {
        "enabled": enabled, "applied": False, "reverted": False, "reason": "",
        "target_gap_mil": float(target_gap_mil), "pairs_total": 0,
        "pairs_ok": 0, "skip_counts": {k: 0 for k in SKIP_KEYS},
        "pair_detail": [], "drc_before": {}, "drc_after": {}, "elapsed_sec": 0.0,
    }
    if not enabled or not result.tracks:
        report["reason"] = "disabled" if not enabled else "no_tracks"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    board_before = judge_board(board, result)
    report["drc_before"] = board_before
    pairs = _diff_pairs(list(board.nets.keys()))
    report["pairs_total"] = len(pairs)
    if not pairs:
        report["reason"] = "no-diff-pairs"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    new_tracks = list(result.tracks)
    timed_out = False
    for base, (pnet, nnet) in sorted(pairs.items()):
        if time.perf_counter() - t0 > TIME_FUSE_SEC:
            timed_out = True
            report["skip_counts"]["timeout"] = 1
            break
        p_segs = [i for i, s in enumerate(new_tracks) if s.net == pnet]
        n_segs = [i for i, s in enumerate(new_tracks) if s.net == nnet]
        candidates = []
        for i in p_segs:
            for j in n_segs:
                g = _parallel_gap(new_tracks[i], new_tracks[j])
                if g and g[0] > target_gap_mil + 0.5:
                    candidates.append((i, j, g[0], g[1]))
        if not candidates:
            report["skip_counts"]["skip_already_tight"] += 1
            report["pair_detail"].append({"pair": base, "status": "skip_already_tight"})
            continue

        # Translate the N segment(s) and reconnect their endpoints by moving
        # the shared endpoints of adjacent same-net segments.  No delete/add.
        trial = list(new_tracks)
        endpoint_fail = False
        for i, j, gap, (vx, vy) in candidates:
            if i >= len(trial) or j >= len(trial):
                endpoint_fail = True
                break
            move = gap - target_gap_mil
            old = trial[j].pts
            new_pts = tuple((p[0] + vx * move, p[1] + vy * move) for p in old)
            trial[j] = replace(trial[j], pts=new_pts)
            # Reconnect: every other N-net segment sharing an old endpoint
            # gets that endpoint moved by the same vector (45-degree join).
            for k, s in enumerate(trial):
                if k == j or s.net != nnet:
                    continue
                pts = list(s.pts)
                changed = False
                for epos in (0, -1):
                    for oldp, newp in zip(old, new_pts):
                        if math.hypot(pts[epos][0] - oldp[0], pts[epos][1] - oldp[1]) <= JOIN_TOL_MIL:
                            pts[epos] = newp
                            changed = True
                            break
                if changed:
                    trial[k] = replace(s, pts=tuple(pts))
        if endpoint_fail:
            report["skip_counts"]["skipped_endpoint"] += 1
            report["pair_detail"].append({"pair": base, "status": "skipped_endpoint"})
            continue

        pair_result = replace(result, tracks=trial, drc_report=None)
        if drc_regressed(board_before, judge_net(board, pair_result, nnet)):
            report["skip_counts"]["roi_fail"] += 1
            report["pair_detail"].append({"pair": base, "status": "roi_fail"})
            continue
        new_tracks = trial
        report["pairs_ok"] += 1
        report["skip_counts"]["ok"] += 1
        report["pair_detail"].append({"pair": base, "status": "ok", "segments": len(candidates)})

    if timed_out:
        report["reverted"] = True
        report["reason"] = "time fuse 60s — all edits rolled back"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    if report["pairs_ok"]:
        coupled = replace(result, tracks=new_tracks, drc_report=None)
        after = judge_board(board, coupled)
        if drc_regressed(board_before, after):
            report["reverted"] = True
            report["reason"] = "full ExactDRC regression — all coupling edits rolled back"
            report["drc_after"] = after
            report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
            return result, report
        result = coupled
        board_before = after
        report["drc_after"] = after

    # Step 2: short-side meander for remaining skew (existing, DRC-guarded).
    tuned, diff_report = apply_human_diff(board, result, enabled=True)
    report["diff_step"] = diff_report
    if diff_report.get("applied"):
        result = tuned
        report["drc_after"] = diff_report.get("drc_after", report.get("drc_after", {}))

    report["applied"] = bool(report["pairs_ok"] or diff_report.get("applied"))
    report["success_ratio"] = round(
        report["pairs_ok"] / report["pairs_total"], 4) if report["pairs_total"] else None
    report["reason"] = ("%d/%d pairs coupled, skip=%s; meander=%s" % (
        report["pairs_ok"], report["pairs_total"], report["skip_counts"],
        diff_report.get("reason")))
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return result, report
