"""Stage B #3 — differential-pair length matching via safe trombone meanders.

Env: ``GPUROUTER_HUMAN_DIFF=1`` enables; unset / 0 leaves routing byte-identical.
Read-only on the three locked files; calls the LOCKED ExactDRC only.

For every diff pair whose P/N trace-length skew exceeds its SI tolerance, the
shorter branch is lengthened by replacing safe straights with 45-degree
trombones (meanders) that return to the same endpoints.  Each pair is judged
in isolation on an LOCKED ExactDRC single-net projection: any new Clearance /
Dangling / Unconnected / Connection counter immediately refuses that meander.
A whole-board ExactDRC confirmation follows all edits.

Straight and side selection (2026-12-19):

* A meander may swing to either side of its straight.  Both sides are screened
  with the same obstacle test (``_coords_legal``); the side with the larger
  legal gain is used, and when the two are equal the one that leaves no acute
  corner at the meander's ends, then the one with more room to the obstacles,
  then the left side as before.
* Every straight of the short branch is scored and the one that can add the
  most is used first, not the first legal one.
* A pair may use several straights, one meander each, never stacked.  A round
  aims at what is still missing plus 0.5 mil (never more than
  ``MAX_TOTAL_ADD_MIL`` per pair), so one long straight can absorb a large
  skew with many teeth at once.  The shapes come in steps; when the largest
  legal one falls short, the round widens its window a little instead of
  leaving the pair a hair above tolerance, and whatever is still missing after
  that goes to the next straight.

Skew rule (2026-12-19, aligned with the v2 ruler
``benchmarks/human_likeness_eval.py`` / ``_is_fanout_stub``):

* A pad-escape stub — a track whose whole polyline is at most 30 mil long and
  has an end within 2 mil of the centre of a pad of its own net — is left out
  of the P and the N length.  ``skew`` is the difference of what is left, the
  main lines; it decides whether a pair is tuned and when it is done.
* Meanders go on the main line only.  A meander in a stub would push that
  track over 30 mil and turn it into a main line in the ruler's eyes.
* The total-length skew (every track counted, the rule before that date) is
  still reported, as ``total_length_*``.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from shapely.geometry import LineString, Point

from gpurouter.core.constraints import ConstraintsSet
from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg
from gpurouter.drc.exact_drc import check_board_drc  # LOCKED — read-only call

from .human_common import (
    categorise_nets, drc_key_counts, drc_regressed, judge_board, judge_net,
)

# Backward-compatible snapshot attribute (do not gate runtime activation on this;
# use ``is_human_diff_enabled()`` so preset/env changes after import take effect).
HUMAN_DIFF_ENABLED = os.environ.get("GPUROUTER_HUMAN_DIFF", "0") == "1"


def is_human_diff_enabled(explicit: Optional[bool] = None) -> bool:
    """Runtime check for differential-pair length matching activation.

    Precedence:
    1. ``explicit`` (when not ``None``) wins outright.
    2. Otherwise active when either ``GPUROUTER_HUMAN_DIFF=1`` or
       ``GPUROUTER_HR_DIFF=1`` is set in the process environment.
    3. Returns ``False`` when both env vars are unset or ``0``.
    """
    if explicit is not None:
        return bool(explicit)
    return (
        (os.environ.get("GPUROUTER_HUMAN_DIFF", "0") or "").strip() == "1"
        or (os.environ.get("GPUROUTER_HR_DIFF", "0") or "").strip() == "1"
    )


def summarize_diff_telemetry(
    hd_report: Optional[Dict[str, Any]],
    smooth_diff_skew: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build concise UI-friendly diff-pair tuning telemetry from engine reports.

    Supports both ``apply_human_diff`` and ``post_smooth.tune_diff_skew`` (or
    both combined), returning unified summary metrics plus ``pairs_detail``
    (up to 10 entries with ``pair``, ``before_mil``, ``after_mil``, ``status``).
    """
    hd = hd_report if isinstance(hd_report, dict) else {}
    sm = smooth_diff_skew if isinstance(smooth_diff_skew, dict) else {}

    has_hd = bool(hd)
    has_sm = bool(sm) and (
        int(sm.get("pairs", 0) or 0) > 0
        or int(sm.get("trombones", 0) or 0) > 0
        or bool(sm.get("skew_before"))
        or bool(sm.get("skew_after"))
        or bool(sm.get("reverted", False))
    )
    if has_hd and has_sm:
        source = "human_diff+post_smooth"
    elif has_hd:
        source = "human_diff"
    elif has_sm:
        source = "post_smooth"
    else:
        source = "none"

    details = hd.get("pair_details") or []
    before_vals: List[float] = []
    after_vals: List[float] = []
    pairs_detail: List[Dict[str, Any]] = []

    if details:
        for d in details:
            if not isinstance(d, dict):
                continue
            status = str(d.get("status") or "unknown")
            if status == "invalid":
                continue
            try:
                sb = float(d.get("skew_before", 0.0))
                sa = float(d.get("skew_after", 0.0))
            except (TypeError, ValueError):
                continue
            before_vals.append(sb)
            after_vals.append(sa)
            if len(pairs_detail) < 10:
                pairs_detail.append({
                    "pair": str(d.get("pair") or "-"),
                    "before_mil": round(sb, 2),
                    "after_mil": round(sa, 2),
                    "status": status,
                })
    else:
        sb_map = dict(hd.get("skew_before") or {}) if isinstance(hd.get("skew_before"), dict) else {}
        sa_map = dict(hd.get("skew_after") or {}) if isinstance(hd.get("skew_after"), dict) else {}
        if not sb_map and isinstance(sm.get("skew_before"), dict):
            sb_map = dict(sm.get("skew_before") or {})
        if not sa_map and isinstance(sm.get("skew_after"), dict):
            sa_map = dict(sm.get("skew_after") or {})
        fail_map = sm.get("fail_reason") if isinstance(sm.get("fail_reason"), dict) else {}

        all_keys = sorted(set(sb_map.keys()) | set(sa_map.keys()))
        for key in all_keys:
            try:
                sb = float(sb_map.get(key, sa_map.get(key, 0.0)))
                sa = float(sa_map.get(key, sb))
            except (TypeError, ValueError):
                continue
            before_vals.append(sb)
            after_vals.append(sa)
            if len(pairs_detail) < 10:
                finfo = fail_map.get(key) if isinstance(fail_map.get(key), dict) else {}
                reason = str(finfo.get("reason") or "")
                if reason == "already-pass":
                    status = "within"
                elif int(finfo.get("applied_trombones", 0) or 0) > 0 or sa < sb - 0.05:
                    status = "tuned"
                elif reason:
                    status = reason
                else:
                    status = "within" if sa <= sb + 0.05 else "untuned"
                pairs_detail.append({
                    "pair": str(key),
                    "before_mil": round(sb, 2),
                    "after_mil": round(sa, 2),
                    "status": status,
                })

    detected = int(hd.get("pairs_total", 0) or sm.get("pairs", 0) or len(pairs_detail))
    tuned = int(hd.get("pairs_tuned", 0) or sm.get("trombones", 0) or 0)
    reverted = bool(hd.get("reverted", False) or sm.get("reverted", False))
    if reverted:
        tuned = 0
    enabled = bool(hd.get("enabled", has_sm))
    return {
        "enabled": enabled,
        "source": source,
        "diff_pairs_detected": detected,
        "diff_pairs_tuned": tuned,
        "max_skew_before_mil": round(max(before_vals), 2) if before_vals else 0.0,
        "max_skew_after_mil": round(max(after_vals), 2) if after_vals else 0.0,
        "pairs_detail": pairs_detail,
        "applied": bool(hd.get("applied", False) or (sm.get("trombones", 0) or 0) > 0),
        "reverted": reverted,
        "reason": str(hd.get("reason") or sm.get("revert_reason") or ""),
    }

# --- meander geometry (mil) -------------------------------------------------
MIN_STRAIGHT_MIL = 8.0        # ignore tiny fanout stubs
MAX_SWING_MIL = 42.0          # trombone half-amplitude (kept small for BGA)
MAX_TOTAL_ADD_MIL = 120.0      # per-pair cap: never chase huge unfixable skews
SEG_MARGIN_MIL = 4.0          # endpoint margin when selecting a sub-span
JOIN_TOL_MIL = 0.05

# --- straight / side selection ----------------------------------------------
MIN_ADD_MIL = 1.0            # a meander adding less than this is noise, not tuning
CHASE_MAX_MIL = 2.0          # how far a round may widen its window when shapes fall short
SIDE_TIE_MIL = 0.05          # left/right room difference smaller than this is a tie
SIDE_ROOM_CAP_MIL = 2.0 * MAX_SWING_MIL   # free room beyond this counts as equally far
SIDE_LEFT = 1                # offset along (-uy, ux): the side v1 always used
SIDE_RIGHT = -1

# --- skew rule: pad-escape stubs (the v2 ruler's rule) -----------------------
#: A track whose whole polyline is at most this long and has an end this close
#: to the centre of a pad of its own net is a pad-escape stub.  The v2 ruler
#: (benchmarks/human_likeness_eval.py ``_is_fanout_stub``: FANOUT_STUB_MAX_MIL,
#: TOUCH_TOL_MIL) leaves such tracks out of the P/N skew; so does this module.
ESCAPE_STUB_MAX_MIL = 30.0
PAD_TOUCH_TOL_MIL = 2.0


def _diff_pairs(known: Sequence[str],
                constraints: Optional[ConstraintsSet] = None) -> Dict[str, Tuple[str, str]]:
    """base -> (p_net, n_net).

    When ConstraintsSet is supplied, use its authoritative ``diff_partner``
    links (the same source the SI audit uses to measure skew) so every pair
    judged by ``diff_skew_pass_rate_pct`` is also a tuning candidate.  Fall back
    to the shared name classifier otherwise.
    """
    kset = set(known)
    if constraints is not None:
        seen: set = set()
        out: Dict[str, Tuple[str, str]] = {}
        for n, nc in constraints.per_net.items():
            p = nc.diff_partner
            if not p or n in seen or p in seen or p not in kset or n not in kset:
                continue
            seen.update((n, p))
            out[f"{n}|{p}"] = (n, p)
        if out:
            return out
    cats = categorise_nets(known)
    bases: Dict[str, Dict[str, str]] = {}
    for n in sorted(kset):
        if cats.get(n) != "differential":
            continue
        pol = None
        base = None
        if n.upper().endswith("P") and len(n) > 1:
            base, pol = n[:-1], "P"
        elif n.upper().endswith("N") and len(n) > 1:
            base, pol = n[:-1], "N"
        elif n.endswith("+") or n.endswith("-"):
            base, pol = n[:-1], "P" if n.endswith("+") else "N"
        if pol is None:
            continue
        partner = base + ("N" if pol == "P" else "P")
        if partner in kset and cats.get(partner) == "differential":
            bases.setdefault(base, {})[pol] = n
    return {b: (d["P"], d["N"]) for b, d in bases.items() if "P" in d and "N" in d}


def _tolerance(board: BoardIR, constraints: Optional[ConstraintsSet],
               net: str, partner: str) -> float:
    tol = 5.0
    if constraints is not None:
        nc = constraints.per_net.get(net) or constraints.per_net.get(partner)
        if nc is not None and nc.max_skew_mil:
            tol = float(nc.max_skew_mil)
    return max(1.0, tol)


def _seg_obstacles(board: BoardIR, result: RouteResult, net: str, layer: int):
    """(geom, required_clearance) for every foreign copper item on ``layer``."""
    r = board.rules
    obs: List[Tuple[object, float]] = []
    # foreign tracks (our own net is fine: same-net overlap is legal)
    for s in result.tracks:
        if s.net == net or s.layer != layer or len(s.pts) < 2:
            continue
        geom = LineString(s.pts).buffer(float(s.width) * 0.5, quad_segs=4)
        obs.append((geom, r.clearance_track_track))
    for s in board.fixed_tracks:
        if s.net == net or s.layer != layer or len(s.pts) < 2:
            continue
        geom = LineString(s.pts).buffer(float(s.width) * 0.5, quad_segs=4)
        obs.append((geom, r.clearance_track_track))
    # foreign pads on this layer
    for p in board.pads:
        if p.net == net or layer not in p.layers:
            continue
        obs.append((p.shape_geom, r.clearance_pad_track))
    # foreign vias spanning this layer
    for v in list(result.vias) + list(board.fixed_vias):
        if v.net == net or not v.spans_layer(layer, board.num_layers):
            continue
        obs.append((Point(v.x, v.y).buffer(float(v.diameter) * 0.5, quad_segs=8),
                    r.clearance_via_track))
    # keepouts / board edge
    for ko in board.keepouts:
        if layer in ko.layers and ko.net != net:
            req = ko.clearance_override if ko.clearance_override is not None else r.clearance_keepout
            obs.append((ko.geom, req))
    return obs


def _outline_ok(board: BoardIR, coords: Sequence[Tuple[float, float]],
                half_width: float) -> bool:
    if board.outline.is_empty:
        return True
    req = board.rules.clearance_copper_edge
    exterior = board.outline.exterior
    half = half_width + 1.0  # conservative tube around every new vertex
    for x, y in coords:
        p = Point(x, y)
        if not board.outline.covers(p):
            return False
        if exterior.distance(p) < half + req:
            return False
    return True


def _trombone(a: Tuple[float, float], b: Tuple[float, float],
              swing: float, target_add: float,
              side: int = SIDE_LEFT) -> Optional[List[Tuple[float, float]]]:
    """45-degree dogleg trombone between ``a`` and ``b``.

    Each tooth is two 45-degree doglegs (up then down) with a plateau; the
    centreline gain over the original straight is ``n * 2s * (sqrt(2)-1)``.
    Only 45-degree geometry is emitted, matching the board's routing style.

    ``side`` is +1 (left of a->b, the original behaviour) or -1 (right): the
    same shape mirrored about the straight, so the gain does not depend on it.
    """
    x0, y0 = a
    x1, y1 = b
    L = math.hypot(x1 - x0, y1 - y0)
    if L < MIN_STRAIGHT_MIL:
        return None
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy * side, ux * side
    best: Optional[List[Tuple[float, float]]] = None
    best_add = 0.0
    for n in range(1, 9):
        max_swing = min(MAX_SWING_MIL, L / (2.0 * n) - SEG_MARGIN_MIL)
        if max_swing <= 0.5:
            break
        for k in range(1, 25):
            s = max_swing * k / 24
            add = n * 2.0 * s * (math.sqrt(2.0) - 1.0)
            if add > target_add + 0.5:
                continue
            step = L / n
            pts = [a]
            for j in range(n):
                bx = x0 + ux * (j * step + s)
                by = y0 + uy * (j * step + s)
                cx = x0 + ux * ((j + 1) * step - s)
                cy = y0 + uy * ((j + 1) * step - s)
                # Down-dogleg: 45 degrees back to the baseline exactly at the
                # tooth end (2026-12-19 fix: it used to end at +s one run short
                # of the tooth end, so every tooth lay on one shoulder and the
                # real gain was 2s(sqrt(2)-1) for the whole span, not per tooth).
                ex = x0 + ux * (j + 1) * step
                ey = y0 + uy * (j + 1) * step
                pts.append((bx + nx * s, by + ny * s))
                pts.append((cx + nx * s, cy + ny * s))
                pts.append((ex, ey))
            # The last down-dogleg lands on ``b`` itself: do not emit a zero-length leg.
            if math.hypot(b[0] - pts[-1][0], b[1] - pts[-1][1]) > JOIN_TOL_MIL:
                pts.append(b)
            if add > best_add:
                best_add = add
                best = pts
    return best


def _coords_legal(coords: Sequence[Tuple[float, float]], layer: int,
                  width: float, obstacles: Sequence[Tuple[object, float]],
                  board: BoardIR) -> bool:
    """Read-only geometry pre-screen; ExactDRC is the real referee."""
    half = float(width) * 0.5
    if not _outline_ok(board, coords, half):
        return False
    geom = LineString(coords).buffer(half, quad_segs=4)
    for obs, req in obstacles:
        # allow tiny numerical touching; the required clearance is strict
        if geom.distance(obs) < req - 0.05:
            return False
    return True


def _polyline_length(pts: Sequence[Tuple[float, float]]) -> float:
    return sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(pts, pts[1:]))


# --- skew rule: pad-escape stubs ---------------------------------------------
PadCentres = Dict[str, List[Tuple[float, float]]]


def pad_centres(board: BoardIR) -> PadCentres:
    """``net -> [(x, y), ...]``: the centres of the board's pads, by net.

    The same ``board.pads`` the v2 ruler reads: ``x`` and ``y`` of every pad,
    whatever its shape, size, layer or type.
    """
    out: PadCentres = {}
    for p in board.pads:
        if p.net:
            out.setdefault(p.net, []).append((float(p.x), float(p.y)))
    return out


def is_escape_stub(track: TrackSeg, centres: PadCentres) -> bool:
    """True for a pad-escape stub: a track the skew rule leaves out.

    The v2 ruler's ``_is_fanout_stub``, track by track: the whole polyline is
    at most ``ESCAPE_STUB_MAX_MIL`` long and its first or its last vertex is
    within ``PAD_TOUCH_TOL_MIL`` of the centre of a pad of the track's own
    net.  Either end is enough (a track with both ends on pads is a stub
    too), the other end may be anywhere, and a pad is its centre alone.
    ``centres`` is :func:`pad_centres` of the board.
    """
    pts = track.pts
    if not pts or _polyline_length(pts) > ESCAPE_STUB_MAX_MIL:
        return False
    near = centres.get(track.net)
    if not near:
        return False
    for x, y in near:
        for p in (pts[0], pts[-1]):
            if math.hypot(x - p[0], y - p[1]) <= PAD_TOUCH_TOL_MIL:
                return True
    return False


def measure_nets(tracks: Sequence[TrackSeg], nets: Iterable[str],
                 centres: PadCentres) -> Tuple[Dict[str, Tuple[float, float]], set]:
    """One pass over ``tracks`` for the nets named in ``nets``.

    Returns ``{net: (total length, length the skew rule counts)}`` in mil and
    the indices of the pad-escape stubs among ``tracks``.  Every track counts
    in the total; a stub (:func:`is_escape_stub`) counts in the first number
    only.  A net without tracks is absent from the dict.
    """
    wanted = set(nets)
    out: Dict[str, Tuple[float, float]] = {}
    stubs: set = set()
    for i, s in enumerate(tracks):
        if s.net not in wanted:
            continue
        length = float(s.length_mil)
        total, counted = out.get(s.net, (0.0, 0.0))
        if is_escape_stub(s, centres):
            stubs.add(i)
        else:
            counted += length
        out[s.net] = (total + length, counted)
    return out, stubs


def pair_lengths(board: BoardIR, tracks: Sequence[TrackSeg], pnet: str, nnet: str,
                 centres: Optional[PadCentres] = None) -> Dict[str, Any]:
    """P / N lengths of one differential pair in mil, under both skew rules.

    * ``p_total_mil`` / ``n_total_mil`` — every track of the branch (the rule
      before 2026-12-19).
    * ``p_net_mil`` / ``n_net_mil`` — the same without the pad-escape stubs:
      the main lines, which is what the v2 ruler measures and what decides
      whether a pair is tuned.
    * ``total_skew_mil`` / ``net_skew_mil`` — ``abs(P - N)`` of each.
    """
    if centres is None:
        centres = pad_centres(board)
    measured, _ = measure_nets(tracks, (pnet, nnet), centres)
    p_total, p_net = measured.get(pnet, (0.0, 0.0))
    n_total, n_net = measured.get(nnet, (0.0, 0.0))
    return {"p_total_mil": p_total, "n_total_mil": n_total,
            "p_net_mil": p_net, "n_net_mil": n_net,
            "total_skew_mil": abs(p_total - n_total),
            "net_skew_mil": abs(p_net - n_net)}


class _Obstacles:
    """One ``_seg_obstacles`` list together with its bounding boxes.

    ``near`` returns the items whose box meets the straight's box grown by
    ``reach``; ``_coords_legal`` then runs on that list only.  A meander on
    the straight, copper included, stays within the straight's box grown by
    the swing cap plus the half width, so with ``reach`` = that + the largest
    required clearance its verdict is the same as on the full list.
    """

    __slots__ = ("items", "bounds", "max_req")

    def __init__(self, items: List[Tuple[object, float]]):
        self.items = items
        self.bounds = [geom.bounds for geom, _ in items]
        self.max_req = max((req for _, req in items), default=0.0)

    def near(self, a: Tuple[float, float], b: Tuple[float, float],
             reach: float) -> List[Tuple[object, float]]:
        x0, y0 = min(a[0], b[0]) - reach, min(a[1], b[1]) - reach
        x1, y1 = max(a[0], b[0]) + reach, max(a[1], b[1]) + reach
        return [item for item, (bx0, by0, bx1, by1) in zip(self.items, self.bounds)
                if bx0 <= x1 and bx1 >= x0 and by0 <= y1 and by1 >= y0]


def _shapes(a: Tuple[float, float], b: Tuple[float, float], target_add: float,
            side: int, span: float):
    """``_trombone``'s shapes from ``target_add`` downwards: ``(added, pts)``, largest first.

    ``_trombone`` answers a target with the one shape of largest gain at or
    below ``target_add + 0.5``; asking again just below that gain yields the
    next smaller shape, and so on down to ``MIN_ADD_MIL``.
    """
    t = target_add
    while True:
        pts = _trombone(tuple(a), tuple(b), MAX_SWING_MIL, t, side)
        if not pts:
            return
        added = _polyline_length(pts) - span
        if added < MIN_ADD_MIL:
            return
        yield added, pts
        t = added - 0.5 - 1e-9      # the shape just yielded is out; take the next smaller one


def _side_room(coords: Sequence[Tuple[float, float]], half_width: float,
               obstacles: Sequence[Tuple[object, float]], board: BoardIR) -> float:
    """Room a legal meander leaves to the nearest obstacle (mil), capped.

    Capped at ``SIDE_ROOM_CAP_MIL``: more free room than a reserve band
    counts as "equally far" on both sides.  The board edge counts too, with
    the distance ``_outline_ok`` demands of every vertex.
    """
    room = SIDE_ROOM_CAP_MIL
    geom = LineString(coords).buffer(half_width, quad_segs=4)
    for obs, req in obstacles:
        room = min(room, geom.distance(obs) - req)
    if not board.outline.is_empty:
        need = half_width + 1.0 + board.rules.clearance_copper_edge
        exterior = board.outline.exterior
        for x, y in coords:
            room = min(room, exterior.distance(Point(x, y)) - need)
    return room


def _joint_open(d_in: Sequence[float], d_out: Sequence[float]) -> bool:
    """True when the corner between an incoming and an outgoing leg is not acute.

    The corner's inside angle is 180 degrees minus the turn between the two
    directions, so it is 90 degrees or more exactly when the dot product is
    not negative (a fold-back, dot -1, is the worst corner there is).
    """
    return d_in[0] * d_out[0] + d_in[1] * d_out[1] >= -1e-9


def _preferred(left: Dict, right: Dict) -> Tuple[Dict, Dict]:
    """A straight is legal on both sides: which one to try first."""
    if left["added"] > right["added"] + 1e-6:
        return left, right
    if right["added"] > left["added"] + 1e-6:
        return right, left
    if left["acute"] != right["acute"]:
        return (left, right) if left["acute"] < right["acute"] else (right, left)
    if right["room"] > left["room"] + SIDE_TIE_MIL:
        return right, left
    return left, right                 # equal room (or no obstacle at all): left, as before


class _BranchStraights:
    """The straights of the short branch while one pair is being tuned.

    A straight is one sub-segment between two stored vertices of one TrackSeg
    (what v1 used too; collinear vertices are not merged).  Once a straight
    carries a meander it is spent: neither it nor the legs and plateaus that
    meander is made of are candidates again, so meanders are never stacked.
    What each straight can do on each side is cached for the pair and only
    extended downwards when a later round asks for less.

    Pad-escape stubs take no meander: the tracks whose indices are in
    ``stubs`` (:func:`measure_nets`) are skipped, however long their straights
    are.  A meander there would make the track longer than 30 mil, so the
    ruler would count the whole track as a main line from then on.
    """

    def __init__(self, tracks: List[TrackSeg], net: str, board: BoardIR,
                 result: RouteResult, obstacles_cache: Dict[tuple, _Obstacles],
                 stubs: Optional[Iterable[int]] = None):
        self.tracks = tracks            # the live list apply_human_diff edits
        self.net = net
        self.board = board
        self.result = result
        self.obstacles_cache = obstacles_cache
        self.stubs = frozenset(stubs or ())
        self._state: Dict[int, Dict] = {}

    # -- bookkeeping ---------------------------------------------------------
    def _track_state(self, idx: int) -> Dict:
        st = self._state.get(idx)
        if st is None:
            st = self._state[idx] = {"covered": None,    # one flag per sub-segment
                                     "straights": {},    # sub-segment index -> cached facts
                                     "failed": {},       # (index, side) -> add that failed ExactDRC
                                     "meanders": []}     # where the applied meanders lie
        return st

    def _make_straight(self, idx: int, i: int, seg: TrackSeg) -> Dict:
        a, b = seg.pts[i], seg.pts[i + 1]
        ckey = (seg.layer, seg.net)
        obstacles = self.obstacles_cache.get(ckey)
        if obstacles is None:
            obstacles = self.obstacles_cache[ckey] = _Obstacles(_seg_obstacles(
                self.board, replace(self.result, tracks=self.tracks), seg.net, seg.layer))
        span = math.hypot(b[0] - a[0], b[1] - a[1])
        width = float(seg.width)
        return {"a": tuple(a), "b": tuple(b), "span": span, "layer": seg.layer,
                "width": width, "ux": (b[0] - a[0]) / span, "uy": (b[1] - a[1]) / span,
                "near": obstacles.near(a, b, MAX_SWING_MIL + width * 0.5
                                       + obstacles.max_req + SIDE_ROOM_CAP_MIL + 1.0),
                "sides": {}}

    def _side(self, entry: Dict, st: Dict, i: int, side: int, target_add: float):
        """Largest legal meander on one straight and side: add <= target_add + 0.5.

        The shapes are walked from the largest one downwards and the first
        legal one is the answer.  What a pair's rounds find out is kept for
        the pair, whatever order the targets come in: ``legal`` maps a gain
        to its points, and every shape of gain between ``floor`` and
        ``ceiling`` has been screened (so it is in ``legal`` or refused).  A
        gain ExactDRC refused (``failed``) takes this straight and side out
        from that gain upwards.
        """
        below = st["failed"].get((i, side))
        limit = target_add if below is None else min(target_add, below - 0.5 - 1e-9)
        state = entry["sides"].get(side)
        if state is None:
            state = entry["sides"][side] = {"legal": {}, "floor": float("inf"),
                                            "ceiling": -float("inf")}
        legal, floor, ceiling = state["legal"], state["floor"], state["ceiling"]
        best = max((g for g in legal
                    if g <= limit + 0.5 and (below is None or g < below - 1e-9)),
                   default=None)
        if limit + 0.5 <= ceiling and best is not None and best >= floor:
            return best, legal[best]       # the window is screened; above ``best`` all refused
        if limit + 0.5 > ceiling or floor == float("inf"):
            top = limit                    # the window reaches higher than screened so far
        else:
            top = min(limit, floor - 0.5 - 1e-9)   # only under the floor is unscreened
        first = None
        for added, pts in _shapes(entry["a"], entry["b"], top, side, entry["span"]):
            if first is None:
                first = added
            if not floor <= added <= ceiling and _coords_legal(
                    pts, entry["layer"], entry["width"], entry["near"], self.board):
                legal[added] = pts
            if added in legal:
                # walked downwards: every larger shape in the window was refused
                if added <= ceiling or ceiling == -float("inf"):
                    state["floor"] = min(floor, added)
                    state["ceiling"] = max(ceiling, first)
                return added, pts
        state["floor"] = 0.0               # nothing legal down to MIN_ADD_MIL
        state["ceiling"] = max(ceiling, first) if first is not None else ceiling
        return (best, legal[best]) if best is not None else None

    def _acute(self, idx: int, i: int, entry: Dict, side: int) -> int:
        """Acute corners the meander's first / last leg makes with what joins it."""
        pts = self.tracks[idx].pts
        ux, uy, nx, ny = entry["ux"], entry["uy"], -entry["uy"], entry["ux"]
        count = 0
        first = (ux + side * nx, uy + side * ny)       # direction of the up-leg at ``a``
        last = (ux - side * nx, uy - side * ny)        # direction of the down-leg into ``b``
        if i > 0:
            d_in = None
            for m in self._track_state(idx)["meanders"]:
                if m["i1"] == i - 1:                  # the meander's own last down-leg
                    d_in = (m["ux"] - m["side"] * m["nx"], m["uy"] - m["side"] * m["ny"])
                    break
            if d_in is None:
                d_in = _direction(pts[i - 1], pts[i])
            if d_in is not None and not _joint_open(d_in, first):
                count += 1
        if i + 2 < len(pts):
            d_out = None
            for m in self._track_state(idx)["meanders"]:
                if m["i0"] == i + 1:                  # the meander's own first up-leg
                    d_out = (m["ux"] + m["side"] * m["nx"], m["uy"] + m["side"] * m["ny"])
                    break
            if d_out is None:
                d_out = _direction(pts[i + 1], pts[i + 2])
            if d_out is not None and not _joint_open(last, d_out):
                count += 1
        return count

    # -- what a round sees ---------------------------------------------------
    def candidates(self, target_add: float) -> List[Dict]:
        """Legal (straight, side) options for a round that aims at ``target_add``, best first.

        By gain first, then by the straight's TrackSeg order and its position
        in the polyline.  Where a straight is legal on both sides the
        preferred side comes first (``_preferred``) and the other one after
        every straight's preferred side, as the fallback if ExactDRC refuses.
        """
        primary: List[Dict] = []
        secondary: List[Dict] = []
        for idx, seg in enumerate(self.tracks):
            if seg.net != self.net or seg.locked or idx in self.stubs:
                continue
            st = self._track_state(idx)
            pts = seg.pts
            for i in range(len(pts) - 1):
                covered = st["covered"]
                if covered is not None and covered[i]:
                    continue
                entry = st["straights"].get(i)
                if entry is None:
                    if math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) < MIN_STRAIGHT_MIL:
                        continue
                    entry = st["straights"][i] = self._make_straight(idx, i, seg)
                options = []
                for side in (SIDE_LEFT, SIDE_RIGHT):
                    res = self._side(entry, st, i, side, target_add)
                    if res is None:
                        continue
                    added, pts_m = res
                    options.append({"idx": idx, "i": i, "side": side, "added": added,
                                    "pts": pts_m, "span": entry["span"],
                                    "ux": entry["ux"], "uy": entry["uy"],
                                    "acute": self._acute(idx, i, entry, side),
                                    "room": _side_room(pts_m, entry["width"] * 0.5,
                                                       entry["near"], self.board)})
                if not options:
                    continue
                if len(options) == 1:
                    primary.append(options[0])
                else:
                    first, second = _preferred(options[0], options[1])
                    primary.append(first)
                    secondary.append(second)

        def order(c: Dict):
            return (-round(c["added"], 6), c["idx"], c["i"])

        primary.sort(key=order)
        secondary.sort(key=order)
        return primary + secondary

    def trial(self, result: RouteResult, cand: Dict) -> RouteResult:
        """``result`` with only this meander spliced in (for the single-net ExactDRC)."""
        tracks = list(self.tracks)
        tracks[cand["idx"]] = self._spliced(cand["idx"], cand["i"], cand["pts"])
        return replace(result, tracks=tracks, drc_report=None)

    def mark_failed(self, cand: Dict) -> None:
        """ExactDRC refused this meander: nothing adding as much on this side again."""
        key = (cand["i"], cand["side"])
        st = self._track_state(cand["idx"])
        st["failed"][key] = min(cand["added"], st["failed"].get(key, float("inf")))

    def apply(self, cand: Dict) -> Dict:
        """Splice the meander in for good; returns its record for the report."""
        idx, i, pts = cand["idx"], cand["i"], cand["pts"]
        seg = self.tracks[idx]
        st = self._track_state(idx)
        teeth = (len(pts) - 1) // 3
        shift = len(pts) - 2                       # sub-segments added to the polyline
        covered = st["covered"] or [False] * (len(seg.pts) - 1)
        st["covered"] = covered[:i] + [True] * (len(pts) - 1) + covered[i + 1:]
        st["straights"] = {(k + shift if k > i else k): v for k, v in st["straights"].items()}
        st["failed"] = {(k + shift if k > i else k, s): v
                        for (k, s), v in st["failed"].items()}
        for m in st["meanders"]:
            if m["i0"] > i:
                m["i0"] += shift
                m["i1"] += shift
        st["meanders"].append({"i0": i, "i1": i + len(pts) - 2,
                               "ux": cand["ux"], "uy": cand["uy"],
                               "nx": -cand["uy"], "ny": cand["ux"],
                               "side": cand["side"]})
        self.tracks[idx] = self._spliced(idx, i, pts)
        a, b = seg.pts[i], seg.pts[i + 1]
        ux, uy = cand["ux"], cand["uy"]
        swing = abs(-(pts[1][0] - a[0]) * uy + (pts[1][1] - a[1]) * ux)
        layer_name = (self.board.layers[seg.layer].name
                      if 0 <= seg.layer < len(self.board.layers) else str(seg.layer))
        return {"layer": int(seg.layer), "layer_name": layer_name,
                "straight_mil": round(cand["span"], 2),
                "side": "left" if cand["side"] > 0 else "right",
                "added_mil": round(cand["added"], 2), "teeth": teeth,
                "swing_mil": round(swing, 2), "acute_corners": cand["acute"],
                "from": [round(a[0], 2), round(a[1], 2)],
                "to": [round(b[0], 2), round(b[1], 2)]}

    def _spliced(self, idx: int, i: int, pts: Sequence[Tuple[float, float]]) -> TrackSeg:
        """The straight replaced by its meander; every other sub-segment kept."""
        seg = self.tracks[idx]
        return replace(seg, pts=tuple(seg.pts[:i]) + tuple(pts) + tuple(seg.pts[i + 2:]))


def _direction(p: Tuple[float, float], q: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    """Unit vector p->q, or None for a degenerate (repeated vertex) sub-segment."""
    length = math.hypot(q[0] - p[0], q[1] - p[1])
    if length < JOIN_TOL_MIL:
        return None
    return ((q[0] - p[0]) / length, (q[1] - p[1]) / length)


def _record_pair_details(report: Dict, pairs: Dict[str, Tuple[str, str]],
                         board: BoardIR, constraints: Optional[ConstraintsSet],
                         result: RouteResult,
                         before: Dict[str, Tuple[float, float, float, float]],
                         no_space_bases: set,
                         meanders: Optional[Dict[str, List[Dict]]] = None,
                         centres: Optional[PadCentres] = None) -> None:
    """Fill the B3 report fields from ``result`` (report-only, no routing).

    ``before`` maps base -> the pair's lengths on the input tracks,
    ``(P main, N main, P total, N total)``; a pair missing there had no
    branch length recorded, so it is taken as untouched and measured here.
    ``result`` is the result actually being returned, so a whole-board
    rollback naturally reports the original skews/statuses.

    ``meanders`` maps base -> the records of the meanders that are on
    ``result``; each entry of ``pair_details`` carries its own list
    (``meanders``) and its length (``meander_segments``).

    Skew rule: ``skew_before`` / ``skew_after`` and ``pairs_within_tol_*``
    follow the v2 ruler — pad-escape stubs are left out (:func:`pair_lengths`).
    The total-length rule (every track counted) is reported next to it, per
    pair in ``total_length_skew_*`` and in ``total_length_pairs_within_tol_*``.
    """
    if centres is None:
        centres = pad_centres(board)
    now, _ = measure_nets(result.tracks, {n for pr in pairs.values() for n in pr}, centres)
    within_before = 0
    within_after = 0
    total_before = 0
    total_after = 0
    all_stubs = 0
    details: List[Dict] = []
    for base, (pnet, nnet) in sorted(pairs.items()):
        tp_a, np_a = now.get(pnet, (0.0, 0.0))
        tn_a, nn_a = now.get(nnet, (0.0, 0.0))
        np_b, nn_b, tp_b, tn_b = before.get(base, (np_a, nn_a, tp_a, tn_a))
        tol = _tolerance(board, constraints, pnet, nnet)
        sb = abs(np_b - nn_b)                # initial main-line skew, even if input was rolled back
        sa = abs(np_a - nn_a)                # the same on the returned tracks
        tsb, tsa = abs(tp_b - tn_b), abs(tp_a - tn_a)     # every track counted
        valid = tp_a > 0.0 and tn_a > 0.0
        if valid and sb <= tol:
            within_before += 1
        if valid and sa <= tol:
            within_after += 1
        if valid and tsb <= tol:
            total_before += 1
        if valid and tsa <= tol:
            total_after += 1
        if valid and np_a <= 0.0 and nn_a <= 0.0:
            all_stubs += 1                   # no main line on either side: net skew 0
        if not valid:
            status = "invalid"
        elif sb <= tol:
            status = "within"
        elif base in no_space_bases:
            status = "no_space"
        else:
            status = "tuned"
        used = list((meanders or {}).get(base, ()))
        details.append({
            "pair": base, "tol_mil": tol,
            "skew_before": round(sb, 2), "skew_after": round(sa, 2),
            "net_skew_before": round(sb, 2), "net_skew_after": round(sa, 2),
            "total_length_skew_before": round(tsb, 2),
            "total_length_skew_after": round(tsa, 2),
            "net_length_mil": [round(np_a, 2), round(nn_a, 2)],
            "escape_stub_mil": [round(tp_a - np_a, 2), round(tn_a - nn_a, 2)],
            "status": status, "meanders": used, "meander_segments": len(used)})
    report["pairs_within_tol_before"] = within_before
    report["pairs_within_tol_after"] = within_after
    report["pairs_no_space"] = len(no_space_bases)
    report["pair_details"] = details
    report["total_length_pairs_within_tol_before"] = total_before
    report["total_length_pairs_within_tol_after"] = total_after
    report["pairs_all_escape_stubs"] = all_stubs


def apply_human_diff(
    board: BoardIR,
    result: RouteResult,
    enabled: Optional[bool] = True,
    constraints: Optional[ConstraintsSet] = None,
) -> Tuple[RouteResult, Dict]:
    """Return a skew-tuned RouteResult plus telemetry (input immutable).

    Report-only fields (blueprint B3; they observe the same tracks, never
    change routing — the returned RouteResult / SES is byte-identical):

    * ``pairs_within_tol_before`` — pairs whose initial skew is within their
      own tolerance (``_tolerance``: customer ``max_skew_mil`` else 5 mil,
      floored at 1 mil).  The skew is the v2 ruler's (:func:`pair_lengths`):
      pad-escape stubs are left out, a pair with no main line on either side
      has skew 0.  A pair with a missing/zero-length branch is NOT counted as
      within.
    * ``pairs_within_tol_after`` — pairs within tolerance on the result that
      is actually returned.  Whole-board ExactDRC rollback returns the
      original (untuned) result, so then it equals ``pairs_within_tol_before``.
    * ``total_length_pairs_within_tol_before`` / ``..._after`` — the same two
      counts with every track counted (the rule before 2026-12-19).  Report
      only; nothing is tuned by them.
    * ``pairs_all_escape_stubs`` — pairs whose two branches are made of
      pad-escape stubs only: no main line to compare, skew 0, so they are in
      the two ``pairs_within_tol_*`` counts.  The v2 ruler has no sample for
      such a pair (its ratio is 0/0).
    * ``pairs_no_space`` — pairs that needed tuning (initial skew > tolerance,
      the ``pairs_skinny`` set) but got no legal meander at all: either no
      straight of the short branch's main line takes a meander on either side
      or every candidate failed the single-net ExactDRC, leaving
      ``pair_added <= 0``.  A short branch without any main line is one of
      these.  This is the code's real "no serpentine space" case and equals
      the pre-existing ``pairs_reverted`` counter.
    * ``pair_details`` — one dict per detected diff pair, in the loop's sorted
      order: ``{"pair": base, "tol_mil": tol, "skew_before": ...,
      "skew_after": ..., "status": ...}``.  ``pair`` is the loop's ``base`` key
      (``"P|N"`` with customer ``diff_partner`` constraints, else the shared
      name prefix).  ``skew_before/after`` are abs(P-N) main-line lengths in
      mil before/after processing (the v2 ruler's skew; the same numbers are
      repeated as ``net_skew_before/after``).  ``status``: ``within`` (initial
      skew <= tol, untouched), ``tuned`` (was skinny, at least one legal
      meander added), ``no_space`` (was skinny, no legal meander added),
      ``invalid`` (a P or N branch has no length — skipped by the algorithm).
      On whole-board rollback every entry reflects the returned (original)
      tracks, so a would-be ``tuned`` becomes ``no_space`` while the
      pre-rollback edit count stays in ``pairs_tuned``.
    * ``total_length_skew_before`` / ``total_length_skew_after`` (in every
      ``pair_details`` entry) — abs(P-N) with every track counted, the rule
      before 2026-12-19.  ``net_length_mil`` and ``escape_stub_mil`` are the
      returned tracks' ``[P, N]`` lengths that count and that were left out.
    * ``meanders`` / ``meander_segments`` (in every ``pair_details`` entry) —
      the meanders on the returned tracks of that pair, in the order they were
      added, and how many there are.  One record per meander: ``layer`` /
      ``layer_name`` and ``straight_mil`` (the straight it replaced), ``side``
      (``"left"`` / ``"right"`` of the stored direction), ``added_mil`` (what
      it added), plus ``teeth``, ``swing_mil``, ``acute_corners`` and ``from``
      / ``to`` for locating it.  Empty for ``within``, ``invalid`` and
      ``no_space`` pairs, and on whole-board rollback (nothing of the edits is
      in the returned tracks then).
    """
    active = is_human_diff_enabled(enabled)
    t0 = time.perf_counter()
    report: Dict = {
        "enabled": active, "applied": False, "reverted": False, "reason": "",
        "pairs_total": 0, "pairs_skinny": 0, "pairs_tuned": 0,
        "pairs_reverted": 0, "skew_before": {}, "skew_after": {},
        "drc_before": {}, "drc_after": {}, "elapsed_sec": 0.0,
        "pairs_within_tol_before": 0, "pairs_within_tol_after": 0,
        "pairs_no_space": 0, "pair_details": [],
        "total_length_pairs_within_tol_before": 0,
        "total_length_pairs_within_tol_after": 0, "pairs_all_escape_stubs": 0,
    }
    if not active or not result.tracks:
        report["reason"] = "disabled" if not active else "no_tracks"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    board_before = judge_board(board, result)
    report["drc_before"] = board_before

    pairs = _diff_pairs(list(board.nets.keys()), constraints)
    report["pairs_total"] = len(pairs)
    if not pairs:
        report["reason"] = "no-diff-pairs"
        _record_pair_details(report, pairs, board, constraints, result, {}, set())
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    # The skew rule of the v2 ruler: what a net's main lines measure, its
    # pad-escape stubs left out (is_escape_stub).  ``length`` is what the
    # loop tunes by; ``total_length`` (every track) is only reported.
    centres = pad_centres(board)
    measured, stub_indices = measure_nets(
        result.tracks, {net for pr in pairs.values() for net in pr}, centres)
    length = {net: m[1] for net, m in measured.items()}
    total_length = {net: m[0] for net, m in measured.items()}

    new_tracks = list(result.tracks)
    obstacles_cache: Dict[tuple, _Obstacles] = {}
    tuned = 0
    reverted = 0
    initial: Dict[str, Tuple[float, float, float, float]] = {}   # base -> input lengths
    skinny_bases: set = set()           # pairs whose main-line skew is over tolerance
    no_space_bases: set = set()          # skinny pairs with no legal meander
    meanders_by_base: Dict[str, List[Dict]] = {}   # base -> meanders on new_tracks
    for base, (pnet, nnet) in sorted(pairs.items()):
        lp, ln = length.get(pnet, 0.0), length.get(nnet, 0.0)
        tp, tn = total_length.get(pnet, 0.0), total_length.get(nnet, 0.0)
        initial[base] = (lp, ln, tp, tn)
        if tp <= 0 or tn <= 0:
            continue               # a branch is not routed: nothing to tune or judge
        tol = _tolerance(board, constraints, pnet, nnet)
        skew = abs(lp - ln)
        if skew <= tol:
            continue
        report["pairs_skinny"] += 1
        report["skew_before"][base] = round(skew, 2)
        skinny_bases.add(base)
        short = pnet if lp < ln else nnet
        before_net = judge_net(board, result, short)
        pair_added = 0.0
        used: List[Dict] = []

        # Round after round take the meander that adds most of what is still
        # missing, each time on a straight not used before (both sides tried,
        # best straight first), until the pair is within tolerance, the
        # per-pair cap is reached or nothing legal is left.
        straights = _BranchStraights(new_tracks, short, board, result, obstacles_cache,
                                     stub_indices)
        for _round in range(20):
            remaining = abs(length.get(pnet, 0.0) - length.get(nnet, 0.0)) - tol
            cap_left = MAX_TOTAL_ADD_MIL - pair_added
            if remaining <= 1e-9 or cap_left < MIN_ADD_MIL:
                break
            # Aim at what is missing plus 0.5.  The shapes come in steps, so
            # the largest legal one may fall short of ``remaining``; then the
            # window is widened in 1 mil steps, but never past what would
            # over-add more than the tolerance or ``CHASE_MAX_MIL``.
            extra = 0.0
            extra_max = max(0.0, min(CHASE_MAX_MIL, tol - 1.0))
            cands: List[Dict] = []
            while True:
                target = min(remaining + 0.5 + extra, cap_left - 0.5)
                cands = straights.candidates(target)
                reached = bool(cands) and cands[0]["added"] >= remaining - 1e-9
                widest = (extra >= extra_max - 1e-9
                          or remaining + 0.5 + extra >= cap_left - 0.5)
                if reached or widest:
                    break
                extra = min(extra + 1.0, extra_max)
            accepted: Optional[Dict] = None
            for cand in cands:
                after = judge_net(board, straights.trial(result, cand), short)
                if not drc_regressed(before_net, after):
                    accepted = cand
                    break
                straights.mark_failed(cand)
            if accepted is None:
                break
            used.append(straights.apply(accepted))     # edits new_tracks in place
            added = accepted["added"]
            length[short] = length.get(short, 0.0) + added
            pair_added += added

        if pair_added <= 0.0:
            reverted += 1
            no_space_bases.add(base)   # report-only classification
            continue
        tuned += 1
        meanders_by_base[base] = used
        report["skew_after"][base] = round(
            abs(length.get(pnet, 0.0) - length.get(nnet, 0.0)), 2)

    report["pairs_tuned"] = tuned
    report["pairs_reverted"] = reverted
    if tuned:
        out = replace(result, tracks=new_tracks, drc_report=None)
        after = judge_board(board, out)
        report["drc_after"] = after
        if drc_regressed(board_before, after):
            report["reverted"] = True
            report["reason"] = "ExactDRC board regression — all diff edits rolled back"
            # Whole-board rollback: measure on the original result actually
            # returned; every pair is left as it came in (status no_space for
            # the skinny ones, even though pairs_tuned keeps the edit count).
            _record_pair_details(report, pairs, board, constraints, result,
                                 initial, set(skinny_bases), {}, centres)
            report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
            return result, report
        report["applied"] = True
        report["reason"] = ("ok — %d/%d diff pairs skew-tuned, %d unfixable pairs "
                            "rolled back; ExactDRC no-worse" % (tuned, report["pairs_skinny"], reverted))
    else:
        report["drc_after"] = board_before
        report["reason"] = "no-legal-meander" if report["pairs_skinny"] else "all-pairs-within-tol"
    out = replace(result, tracks=new_tracks, drc_report=None) if tuned else result
    _record_pair_details(report, pairs, board, constraints, out,
                         initial, no_space_bases, meanders_by_base, centres)
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return out, report
