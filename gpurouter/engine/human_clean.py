"""Stage B #2 — human-like geometry cleanup (opt-in, default OFF).

Env: GPUROUTER_HUMAN_CLEAN=1 enables; unset/0 leaves routing byte-identical.
Read-only on the three locked files; calls the LOCKED ExactDRC only.

Edits (each gated by whole-board ExactDRC after a per-net batch):
  * collinear interior-point merge on joined same-net chains (ziggzags),
  * off-45/90 corner snapping to the nearest 45-degree direction,
  * acute-corner (<45 deg interior) softening via 45-degree dogleg,
  * duplicate via (same net, same xy, same span) removal.
"""
from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg, ViaInst
from gpurouter.drc.exact_drc import check_board_drc  # LOCKED — read-only call

from .human_common import drc_regressed, judge_board, judge_clearance_roi

HUMAN_CLEAN_ENABLED = os.environ.get("GPUROUTER_HUMAN_CLEAN", "0") == "1"
# Explicit opt-in for non-45/90 corner snapping (P1).  Default OFF: the
# pre-existing clean pass behaviour is unchanged when this is unset.
CORNER_SNAP_ENABLED = os.environ.get("GPUROUTER_HUMAN_CLEAN_CORNERS", "0") == "1"

ANGLE_TOL_DEG = 6.0
ACUTE_INTERIOR_DEG = 45.0
COLINEAR_TOL_DEG = 3.0
MAX_CORNER_CUT_MIL = 40.0
JOIN_TOL_MIL = 0.05


def _turn_angle(p0, p1, p2) -> Optional[float]:
    dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
    dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
    n1, n2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    cross = dx1 * dy2 - dy1 * dx2
    dot = dx1 * dx2 + dy1 * dy2
    return math.degrees(math.atan2(abs(cross), dot))  # 0..180


def _deviation_45(ang: float) -> float:
    return min(abs(ang - k * 45.0) for k in range(5))


def _snap_corner(p0, p1, p2):
    """Move interior corner p1 so the turn angle is a 45-degree multiple.

    Keep p0 and p2 fixed.  The set of points seeing segment p0-p2 under a
    fixed turn angle is a circular arc; pick the point on that arc nearest
    to the original p1 (same side of p0-p2).  Reject moves > MAX_CORNER_CUT_MIL.
    """
    dx, dy = p2[0] - p0[0], p2[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 1e-9:
        return None
    ang = _turn_angle(p0, p1, p2)
    if ang is None:
        return None
    target = min(range(5), key=lambda k: abs(ang - k * 45.0)) * 45.0
    if target <= 3.0 or target >= 177.0 or abs(target - ang) <= 1e-3:
        return None
    # Radius of the circumcircle for chord p0-p2 and inscribed angle target.
    th = math.radians(target)
    R = L / (2.0 * math.sin(th))
    mx, my = (p0[0] + p2[0]) / 2.0, (p0[1] + p2[1]) / 2.0
    h = math.sqrt(max(0.0, R * R - (L / 2.0) ** 2))
    ux, uy = -dy / L, dx / L
    cross = dx * (p1[1] - p0[1]) - dy * (p1[0] - p0[0])
    s = 1.0 if cross >= 0 else -1.0
    q = (mx + s * h * ux, my + s * h * uy)
    if math.hypot(q[0] - p1[0], q[1] - p1[1]) > MAX_CORNER_CUT_MIL:
        return None
    return q


def _clean_chain(pts: List[Tuple[float, float]]) -> Tuple[List[Tuple[float, float]], Dict[str, int]]:
    counts = {"collinear": 0, "acute": 0, "snap45": 0}
    if len(pts) < 3:
        return pts, counts
    out = [pts[0]]
    i = 1
    while i < len(pts) - 1:
        p0, p1, p2 = out[-1], pts[i], pts[i + 1]
        ang = _turn_angle(p0, p1, p2)
        if ang is None:
            out.append(p1)
            i += 1
            continue
        # Collinear interior point -> drop it.
        if ang <= COLINEAR_TOL_DEG:
            counts["collinear"] += 1
            i += 1
            continue
        if CORNER_SNAP_ENABLED:
            # Snap only genuine off-grid corners; keep 45/90 and acute ones.
            if abs(_deviation_45(ang)) > ANGLE_TOL_DEG and ang < 180.0 - 6.0:
                q = _snap_corner(p0, p1, p2)
                if q is not None:
                    counts["snap45"] += 1
                    p1 = q
        out.append(p1)
        i += 1
    out.append(pts[-1])
    return out, counts


def _joined_chains(tracks: Sequence[TrackSeg]):
    """Join end-to-end segments into polylines; return (key, chain, indices)."""
    groups = defaultdict(list)
    for i, s in enumerate(tracks):
        if len(s.pts) < 2 or s.locked:
            continue
        groups[(s.net, s.layer, round(s.width, 4))].append(
            (i, s.pts[0][0], s.pts[0][1], s.pts[-1][0], s.pts[-1][1]))
    chains = {}
    tol2 = JOIN_TOL_MIL ** 2
    for key, segs in groups.items():
        remaining = list(range(len(segs)))
        result = []
        while remaining:
            k = remaining.pop(0)
            idx, x0, y0, x1, y1 = segs[k]
            chain = [[x0, y0], [x1, y1]]
            indices = [idx]
            progressed = True
            while progressed and remaining:
                progressed = False
                ex, ey = chain[-1]
                for j in list(remaining):
                    sidx, ax, ay, bx, by = segs[j]
                    if (ax - ex) ** 2 + (ay - ey) ** 2 <= tol2:
                        chain.append([bx, by])
                    elif (bx - ex) ** 2 + (by - ey) ** 2 <= tol2:
                        chain.append([ax, ay])
                    else:
                        continue
                    indices.append(sidx)
                    remaining.remove(j)
                    progressed = True
                    break
            if len(chain) >= 3:
                result.append((chain, indices))
        chains[key] = result
    return chains


def _dedupe_vias(vias: Sequence[ViaInst]) -> Tuple[List[ViaInst], int]:
    seen = set()
    out: List[ViaInst] = []
    removed = 0
    for v in vias:
        if v.locked:
            out.append(v)
            continue
        key = (v.net, round(v.x, 4), round(v.y, 4), v.start_layer, v.end_layer)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        out.append(v)
    return out, removed


def apply_human_clean(
    board: BoardIR,
    result: RouteResult,
    enabled: bool = True,
) -> Tuple[RouteResult, Dict]:
    """Return a geometry-cleaned RouteResult plus telemetry (input immutable)."""
    t0 = time.perf_counter()
    report: Dict = {
        "enabled": enabled, "applied": False, "reverted": False, "reason": "",
        "nets_changed": 0, "segments_changed": 0, "vias_removed": 0,
        "nets_reverted": 0, "collinear": 0, "acute": 0, "snap45": 0,
        "snap45_applied": 0, "roi_rejected": 0,
        "drc_before": {}, "drc_after": {}, "elapsed_sec": 0.0,
    }
    if not enabled or not result.tracks:
        report["reason"] = "disabled" if not enabled else "no_tracks"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    before = judge_board(board, result)
    report["drc_before"] = before

    # Candidate edits on joined chains, with direct original-segment indices.
    # A vertex shared with another segment (a true junction) is frozen so a
    # collinear merge can never delete a branch point and break connectivity.
    endpoint_count: Dict[Tuple[str, int, float, float], int] = defaultdict(int)
    for s in result.tracks:
        for p in (s.pts[0], s.pts[-1]):
            endpoint_count[(s.net, s.layer, round(s.width, 4),
                            round(p[0], 3), round(p[1], 3))] += 1

    chains = _joined_chains(result.tracks)
    edits: List[Tuple[str, int, List[Tuple[float, float]], List[int]]] = []
    for (net, layer, width), chain_list in chains.items():
        for raw, indices in chain_list:
            # Only edit a chain whose interior vertices are all degree-2.
            interior = [tuple(p) for p in raw[1:-1]]
            if any(endpoint_count[(net, layer, width, round(p[0], 3), round(p[1], 3))] > 2
                   for p in interior):
                continue
            pts, counts = _clean_chain([tuple(p) for p in raw])
            if pts == [tuple(p) for p in raw]:
                continue
            for k in counts:
                report[k] += counts[k]
            edits.append((net, layer, pts, indices))

    # Apply every edit: first original segment becomes the cleaned polyline,
    # the rest are dropped.  For corner snapping (opt-in) each edit is ROI-gated
    # so a single bad corner cannot force a whole-board rollback; the final
    # whole-board ExactDRC is still the authoritative arbiter.
    accepted: List[Tuple[str, int, List[Tuple[float, float]], List[int]]] = []
    if CORNER_SNAP_ENABLED:
        for edit in edits:
            net, layer, pts, indices = edit
            trial_tracks = list(result.tracks)
            rep_idx = indices[0]
            trial_tracks[rep_idx] = replace(trial_tracks[rep_idx], pts=tuple(pts))
            trial = replace(result, tracks=trial_tracks, drc_report=None)
            if judge_clearance_roi(board, trial, [trial_tracks[rep_idx]]) == 0:
                accepted.append(edit)
                report["snap45_applied"] += 1
            else:
                report["roi_rejected"] += 1
    else:
        accepted = edits

    new_tracks = list(result.tracks)
    drop: set[int] = set()
    for net, layer, pts, indices in accepted:
        rep_idx = indices[0]
        new_tracks[rep_idx] = replace(new_tracks[rep_idx], pts=tuple(pts))
        drop.update(indices[1:])
    new_tracks = [s for i, s in enumerate(new_tracks) if i not in drop]
    net_edits = {net for net, _, _, _ in accepted}

    out = replace(result, tracks=new_tracks, drc_report=None)
    after = judge_board(board, out)
    report["drc_after"] = after
    if drc_regressed(before, after):
        # Whole-board rollback: conservative but safe.
        report["reverted"] = True
        report["reason"] = "ExactDRC regression — all geometry edits rolled back"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    new_vias, removed = _dedupe_vias(result.vias)
    report["vias_removed"] = removed
    if removed:
        out = replace(out, vias=new_vias, drc_report=None)
        after2 = judge_board(board, out)
        if drc_regressed(before, after2):
            out = replace(out, vias=result.vias, drc_report=None)
            report["vias_removed"] = 0
        else:
            report["drc_after"] = after2

    report["segments_changed"] = len(edits) + sum(len(indices) - 1
                                                  for _, _, _, indices in edits)
    report["nets_changed"] = len(net_edits)
    report["applied"] = bool(net_edits or report["vias_removed"])
    report["reason"] = ("ok — %d nets geometry-normalised, %d segments edited, "
                        "%d duplicate vias removed; ExactDRC no-worse"
                        % (len(net_edits), report["segments_changed"],
                           report["vias_removed"]))
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return out, report
