"""V2 战线 1 · 布后总线平行熨平 (opt-in, default OFF).

Env: ``GPUROUTER_V2_BUS_IRON=1`` enables; unset / ``0`` leaves routing
byte-for-byte unchanged.  Single switch, no fragmentation sub-flags.

Goal
----
Same-layer parallel bus members already run near each other, but their
spacing wobbles and their edges carry unnecessary little jogs.  This pass:

1. **Straightens** bus-member chains by collapsing collinear vertices and
   removing tiny off-45/90 jogs (45°/90° doglegs) while keeping the chain's
   exact start/end anchors;
2. **Aligns** near-parallel same-layer neighbours onto equally spaced lanes at
   ``track_w + clearance`` via a small rigid lateral shift of whole chains.

Every candidate edit is gated by:

* exact start/end anchor preservation (connectivity / dangling unchanged);
* strictly 0°/45°/90° output segments (no acute corners introduced);
* a conservative local clearance judge (``_LocalJudge``);
* and the LOCKED ``exact_drc.check_board_drc`` with **no regression** on any
  authoritative judge key (clearance / dangling / unconnected / connection).
  Any regression rolls back the offending batch atomically.

Nothing in this module edits the three locked files; ``check_board_drc`` is
called read-only, exactly like the other ``human_*`` passes.
"""
from __future__ import annotations

import math
import os
import re
import statistics
import time
from collections import defaultdict
from dataclasses import replace
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.ir import BoardIR, RouteResult, TrackSeg, ViaInst
from ..drc.exact_drc import check_board_drc  # LOCKED — read-only call
from .human_common import drc_regressed, judge_board
from .post_smooth import SmoothConfig, _LocalJudge

ENV_FLAG = "GPUROUTER_V2_BUS_IRON"

#: Bus grouping must match ``benchmarks/human_likeness_eval._bus_key_v2``.
_GND_RE = re.compile(r"(?:^|[_])(?:GND|VSS|AGND|DGND|PGND)(?:[_\d]|$)", re.I)
_POWER_RE = re.compile(
    r"(?:VCC|VDD|VIN|AVDD|DVDD|VBAT|VPP|VDDA|VCCA|VDDIO|VCCIO|"
    r"(?:\+\d+(?:\.\d+)?V)|(?:V\d+V\d))",
    re.I,
)

MIN_GROUP_MEMBERS = 3
MIN_SEG_LEN_MIL = 18.0
MAX_SEG_LEN_MIL = 2500.0
ANGLE_TOL_DEG = 12.0
OVERLAP_MIN = 0.50
MAX_SHIFT_MIL = 24.0
MAX_TARGET_GAP_MIL = 32.0
MAX_CANDIDATES_PER_GROUP = 80
MAX_GROUPS = 60
MAX_GROUP_SEGS = 400
DIRECTIONS_DEG: Tuple[float, ...] = (0.0, 45.0, 90.0, 135.0)
JOIN_TOL_MIL = 0.05
ANGLE_TOL_45_DEG = 6.0
JOG_MAX_LEG_MIL = 60.0
MAX_DRC_CALLS = 200


def enabled() -> bool:
    """Switch is read at call time; only the literal ``1`` enables."""
    return (os.environ.get(ENV_FLAG, "0") or "").strip() == "1"


def _diff_base(net: str, known: Set[str]) -> Optional[Tuple[str, str]]:
    if not net:
        return None
    for suffix in ("P", "N"):
        if net.upper().endswith(suffix) and len(net) > 1:
            base = net[:-1]
            partner = base + ("N" if suffix == "P" else "P")
            if partner in known:
                return base, partner
    m = re.search(r"([+-])", net)
    if m:
        base = net[:m.start()] + net[m.end():]
        sign = m.group(1)
        partner = net[:m.start()] + ("-" if sign == "+" else "+") + net[m.end():]
        if partner in known:
            return base, partner
    return None


def bus_key(net: str, known: Set[str]) -> Optional[str]:
    """Mirror ``human_likeness_eval._bus_key_v2`` (differential pairs excluded)."""
    if not net:
        return None
    if _diff_base(net, known):
        return None
    base = re.sub(r"\d+$", "", net)
    return base or net


def _angle_deg(p0: Tuple[float, float], p1: Tuple[float, float]) -> float:
    return math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 180.0


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _nearest_dir(ang: float) -> float:
    return min(DIRECTIONS_DEG, key=lambda d: _angle_diff(ang, d))


def _deviation_45(ang: float) -> float:
    return min(_angle_diff(ang, k * 45.0) for k in range(4))


def _dir_vec(deg: float) -> Tuple[float, float]:
    rad = math.radians(deg)
    return math.cos(rad), math.sin(rad)


def _normal_vec(deg: float) -> Tuple[float, float]:
    ux, uy = _dir_vec(deg)
    return -uy, ux


def _is_45_90(pts: Sequence[Tuple[float, float]]) -> bool:
    """True iff every segment is 0/45/90 within a small numerical tolerance."""
    for a, b in zip(pts[:-1], pts[1:]):
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-6:
            continue
        if _deviation_45(_angle_deg(a, b)) > ANGLE_TOL_45_DEG:
            return False
    return True


def _turn_angle(p0, p1, p2) -> float:
    dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
    dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
    n1, n2 = math.hypot(dx1, dy1), math.hypot(dy2, dy2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cross = dx1 * dy2 - dy1 * dx2
    dot = dx1 * dx2 + dy1 * dy2
    return math.degrees(math.atan2(abs(cross), dot))


def _projection_overlap(a: Tuple[Tuple[float, float], Tuple[float, float]],
                        b: Tuple[Tuple[float, float], Tuple[float, float]]) -> Tuple[float, float]:
    """Return ``(overlap_len, midpoint_t_on_a)`` along a's axis."""
    (ax, ay), (bx, by) = a
    la = math.hypot(bx - ax, by - ay)
    if la < 1e-6:
        return 0.0, 0.0
    ux, uy = (bx - ax) / la, (by - ay) / la
    p0 = (b[0][0] - ax) * ux + (b[0][1] - ay) * uy
    p1 = (b[1][0] - ax) * ux + (b[1][1] - ay) * uy
    lo, hi = min(p0, p1), max(p0, p1)
    o0, o1 = max(lo, 0.0), min(hi, la)
    if o1 <= o0:
        return 0.0, 0.0
    return o1 - o0, (o0 + o1) * 0.5


def _joined_chains(tracks: Sequence[TrackSeg]) -> Dict[Tuple[str, int, float], List[Tuple[List[Tuple[float, float]], List[int]]]]:
    """Join end-to-end segments of equal width into polylines, keeping indices.

    Multi-point polylines keep all of their interior vertices: a chain's
    geometry must be the true union of its constituent segments, otherwise
    straightening would replace a bent route with a bare endpoint-to-endpoint
    chord and break ExactDRC connectivity.
    """
    groups: Dict[Tuple[str, int, float], List[int]] = defaultdict(list)
    for i, s in enumerate(tracks):
        if s.locked or len(s.pts) < 2:
            continue
        groups[(s.net, s.layer, round(s.width, 4))].append(i)
    chains: Dict[Tuple[str, int, float], List[Tuple[List[Tuple[float, float]], List[int]]]] = {}
    tol2 = JOIN_TOL_MIL ** 2
    for key, segs in groups.items():
        remaining = list(range(len(segs)))
        result: List[Tuple[List[Tuple[float, float]], List[int]]] = []
        while remaining:
            k = remaining.pop(0)
            s0 = tracks[segs[k]]
            chain = [tuple(p) for p in s0.pts]
            indices = [segs[k]]
            progressed = True
            while progressed and remaining:
                progressed = False
                ex, ey = chain[-1]
                for j in list(remaining):
                    s = tracks[segs[j]]
                    a, b = s.pts[0], s.pts[-1]
                    if (a[0] - ex) ** 2 + (a[1] - ey) ** 2 <= tol2:
                        chain.extend(tuple(p) for p in s.pts[1:])
                    elif (b[0] - ex) ** 2 + (b[1] - ey) ** 2 <= tol2:
                        chain.extend(tuple(p) for p in s.pts[-2::-1])
                    else:
                        continue
                    indices.append(segs[j])
                    remaining.remove(j)
                    progressed = True
                    break
            if len(chain) >= 2:
                result.append((chain, indices))
        chains[key] = result
    return chains


def _no_new_acute_corner(orig: Sequence[Tuple[float, float]],
                         new_pts: Sequence[Tuple[float, float]]) -> bool:
    """Reject a straightening if it introduces an acute fold-back corner.

    A collinear merge can turn two gentle 45° turns into a single ~180° hairpin
    (short legs on opposite sides of a 45° elbow).  Count genuine acute corners
    on both chains with the evaluator's leg-length guard and require no increase.
    """
    def _count(pts: Sequence[Tuple[float, float]]) -> int:
        n = 0
        for p0, p1, p2 in zip(pts[:-2], pts[1:-1], pts[2:]):
            a = _turn_angle(p0, p1, p2)
            l1 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            l2 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if l1 >= 2.0 and l2 >= 2.0 and a < 174.0 and (180.0 - a) < 45.0:
                n += 1
        return n
    return _count(new_pts) <= _count(orig)


def _acute_delta(old_pts: Sequence[Tuple[float, float]],
                 new_pts: Sequence[Tuple[float, float]]) -> int:
    """Change in genuine acute corners restricted to edited vertices' windows."""
    def _count(pts: Sequence[Tuple[float, float]]) -> int:
        n = 0
        for p0, p1, p2 in zip(pts[:-2], pts[1:-1], pts[2:]):
            a = _turn_angle(p0, p1, p2)
            l1 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            l2 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if l1 >= 2.0 and l2 >= 2.0 and a < 174.0 and (180.0 - a) < 45.0:
                n += 1
        return n
    old_set = {(round(p[0], 3), round(p[1], 3)) for p in old_pts}
    new_set = {(round(p[0], 3), round(p[1], 3)) for p in new_pts}
    affected = old_set | new_set
    def _local(pts: Sequence[Tuple[float, float]]) -> int:
        n = 0
        for p0, p1, p2 in zip(pts[:-2], pts[1:-1], pts[2:]):
            if (round(p1[0], 3), round(p1[1], 3)) not in affected:
                continue
            a = _turn_angle(p0, p1, p2)
            l1 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            l2 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if l1 >= 2.0 and l2 >= 2.0 and a < 174.0 and (180.0 - a) < 45.0:
                n += 1
        return n
    return _local(new_pts) - _local(old_pts)


def _acute_count(tracks: Sequence[TrackSeg]) -> int:
    """Authoritative acute-corner count, matching ``human_likeness_eval`` exactly.

    ``_joined_polylines`` joins segments sharing an exact endpoint, then also
    counts native >=3-point polylines; ``_is_genuine_acute_corner`` skips
    corners adjacent to <2 mil stubs and near-180° collinear reversals.
    """
    total = 0
    chains: List[Sequence[Tuple[float, float]]] = []
    grouped: Dict[Tuple[str, int], List[Tuple[float, float, float, float]]] = defaultdict(list)
    for s in tracks:
        if len(s.pts) < 2:
            continue
        grouped[(s.net, s.layer)].append(
            (s.pts[0][0], s.pts[0][1], s.pts[-1][0], s.pts[-1][1]))
    tol2 = JOIN_TOL_MIL ** 2
    for segs_list in grouped.values():
        remaining = list(range(len(segs_list)))
        while remaining:
            start = remaining.pop(0)
            x0, y0, x1, y1 = segs_list[start]
            chain = [(x0, y0), (x1, y1)]
            progressed = True
            while progressed and remaining:
                progressed = False
                ex, ey = chain[-1]
                for j in list(remaining):
                    ax, ay, bx, by = segs_list[j]
                    if (ax - ex) ** 2 + (ay - ey) ** 2 <= tol2:
                        chain.append((bx, by))
                    elif (bx - ex) ** 2 + (by - ey) ** 2 <= tol2:
                        chain.append((ax, ay))
                    else:
                        continue
                    remaining.remove(j)
                    progressed = True
                    break
            if len(chain) >= 3:
                chains.append(tuple(chain))
    for s in tracks:
        if len(s.pts) >= 3:
            chains.append(tuple(s.pts))
    for pts in chains:
        for p0, p1, p2 in zip(pts[:-2], pts[1:-1], pts[2:]):
            a = _turn_angle(p0, p1, p2)
            l1 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            l2 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if l1 < 1e-9 or l2 < 1e-9:
                continue
            if l1 >= 2.0 and l2 >= 2.0 and a < 174.0 and (180.0 - a) < 45.0:
                total += 1
    return total


def _acute_count_quantized(tracks: Sequence[TrackSeg], resolution: float = 1000.0) -> int:
    """Acute count after SES export quantises coordinates to ``1/resolution`` mil."""
    q = [replace(s, pts=tuple((round(p[0] * resolution) / resolution,
                               round(p[1] * resolution) / resolution) for p in s.pts))
         for s in tracks]
    return _acute_count(q)


def _straighten_chain(pts: List[Tuple[float, float]],
                      protect: Optional[Set[Tuple[float, float]]] = None) -> Tuple[List[Tuple[float, float]], int]:
    """Collapse collinear vertices and remove tiny off-45/90 jogs, keeping ends.

    ``protect`` is a set of interior vertices that carry a branch / pad / via
    junction.  They are never dropped: removing a T-junction point leaves the
    attached branch dangling off the new straight line and regresses the
    ExactDRC unconnected count.
    """
    prot = protect or set()
    out: List[Tuple[float, float]] = [pts[0]]
    removed = 0
    i = 1
    while i < len(pts) - 1:
        prev, cur, nxt = out[-1], pts[i], pts[i + 1]
        a1 = _angle_deg(prev, cur)
        a2 = _angle_deg(cur, nxt)
        turn = _turn_angle(prev, cur, nxt)
        d1 = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
        d2 = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
        if (round(cur[0], 2), round(cur[1], 2)) in prot:
            out.append(cur)
            i += 1
            continue
        # Collinear / near-collinear interior vertex: drop it, except for tiny
        # reversal stubs (both legs < 3 mil, turn > 177°) — those are SES
        # numerical fold-backs, and removing them can promote the far endpoint
        # into a genuine acute corner in the evaluator.
        if turn < 3.0 or turn > 177.0:
            if turn > 177.0 and d1 < 3.0 and d2 < 3.0:
                out.append(cur)
                i += 1
                continue
            removed += 1
            i += 1
            continue
        # A tiny jog off the 45/90 grid between two long 45/90 legs: remove it
        # by connecting prev directly to nxt when its legs are short.  Require
        # every intermediate segment of the jog to be short, so a genuine
        # long detour is never mistaken for a numerical stub.
        if (d1 <= JOG_MAX_LEG_MIL and d2 <= JOG_MAX_LEG_MIL
                and _deviation_45(a1) > ANGLE_TOL_45_DEG
                and _deviation_45(a2) > ANGLE_TOL_45_DEG
                and _deviation_45(_angle_deg(prev, nxt)) <= ANGLE_TOL_45_DEG
                and all(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
                        <= JOG_MAX_LEG_MIL for k in range(1, i))):
            removed += 1
            i += 1
            continue
        out.append(cur)
        i += 1
    out.append(pts[-1])
    # Collapse consecutive zero-length vertices.
    dedup = [out[0]]
    for p in out[1:]:
        if math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > 1e-4:
            dedup.append(p)
    if not _no_new_acute_corner(pts, dedup):
        return pts, 0
    return dedup, removed


def _junction_index(board: BoardIR, tracks: Sequence[TrackSeg]
                    ) -> Dict[Tuple[str, int], Dict[Tuple[float, float], Set[int]]]:
    """Map ``(net, layer) -> rounded vertex -> track indices touching it``."""
    touch: Dict[Tuple[str, int], Dict[Tuple[float, float], Set[int]]] = defaultdict(
        lambda: defaultdict(set))
    for i, s in enumerate(tracks):
        for p in s.pts:
            touch[(s.net, s.layer)][(round(p[0], 2), round(p[1], 2))].add(i)
    return touch


def _chain_protected(chain_indices: Sequence[int], net: str, layer: int,
                     touch: Dict[Tuple[str, int], Dict[Tuple[float, float], Set[int]]]
                     ) -> Set[Tuple[float, float]]:
    """Vertices of this chain that another track also touches exactly.

    A T-junction vertex must survive straightening; dropping it leaves the
    branch dangling and regresses ExactDRC's unconnected count.
    """
    own = set(chain_indices)
    return {p for p, owners in touch.get((net, layer), {}).items()
            if owners - own}


def _contact_protected(chain_pts: Sequence[Tuple[float, float]],
                       contacts: Sequence[Tuple[float, float]],
                       half: float) -> Set[Tuple[float, float]]:
    """Chain vertices within ``half`` width of an external contact point.

    Same-net copper that merely overlaps the chain (rather than sharing an
    exact vertex) also carries connectivity; dropping the vertex that keeps
    that overlap alive disconnects the net.
    """
    keep: Set[Tuple[float, float]] = set()
    for v in chain_pts[1:-1]:
        for c in contacts:
            if math.hypot(v[0] - c[0], v[1] - c[1]) <= half:
                keep.add((round(v[0], 2), round(v[1], 2)))
                break
    return keep


def _point_to_polyline_dist(p: Tuple[float, float],
                            pts: Sequence[Tuple[float, float]]) -> float:
    """Shortest Euclidean distance from ``p`` to the polyline ``pts``."""
    best = float("inf")
    px, py = p
    for a, b in zip(pts[:-1], pts[1:]):
        ax, ay = a
        bx, by = b
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
        d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
        if d < best:
            best = d
    return best


def _contact_index(board: BoardIR, tracks: Sequence[TrackSeg],
                   vias: Sequence[ViaInst] = (),
                   ) -> Dict[Tuple[str, int], List[Tuple[float, float, int]]]:
    """Index same-net contact points by ``(net, layer)``.

    Each entry is ``(x, y, owner_track_index)``; vias and pads use ``-1``.
    """
    idx: Dict[Tuple[str, int], List[Tuple[float, float, int]]] = defaultdict(list)
    for i, s in enumerate(tracks):
        for p in (s.pts[0], s.pts[-1]):
            idx[(s.net, s.layer)].append((float(p[0]), float(p[1]), i))
    all_vias = list(getattr(board, "fixed_vias", ()) or ()) + list(vias)
    for v in all_vias:
        end = (board.num_layers - 1) if v.end_layer < 0 else v.end_layer
        for layer in range(min(v.start_layer, end), max(v.start_layer, end) + 1):
            idx[(v.net, int(layer))].append((float(v.x), float(v.y), -1))
    for pad in getattr(board, "pads", ()) or ():
        for layer in pad.layers:
            idx[(pad.net, int(layer))].append((float(pad.x), float(pad.y), -1))
    return idx


def _external_contact_points(
    contact_idx: Dict[Tuple[str, int], List[Tuple[float, float, int]]],
    chain_indices: Sequence[int],
    net: str,
    layer: int,
    width: float,
    old_pts: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Same-net, same-layer points that currently rely on the chain's copper.

    External track endpoints, vias and pads whose centre sits within half a
    track width of the chain's centreline are the ones straightening could
    disconnect; any chain vertex close to one of them must be kept.
    """
    own = set(chain_indices)
    half = width * 0.5 + 0.05
    xs = [p[0] for p in old_pts]
    ys = [p[1] for p in old_pts]
    x0, x1 = min(xs) - half, max(xs) + half
    y0, y1 = min(ys) - half, max(ys) + half
    contacts: List[Tuple[float, float]] = []
    for px, py, owner in contact_idx.get((net, layer), ()):
        if owner in own:
            continue
        if px < x0 or px > x1 or py < y0 or py > y1:
            continue
        if _point_to_polyline_dist((px, py), old_pts) <= half:
            contacts.append((px, py))
    return contacts


def _bus_groups(tracks: Sequence[TrackSeg], known: Set[str]) -> Dict[str, Dict[int, List[int]]]:
    """Index candidate segments by ``(bus_key, layer)``."""
    groups: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i, s in enumerate(tracks):
        if s.locked or len(s.pts) < 2:
            continue
        key = bus_key(s.net, known)
        if key is None:
            continue
        for j in range(len(s.pts) - 1):
            p0, p1 = s.pts[j], s.pts[j + 1]
            length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if MIN_SEG_LEN_MIL <= length <= MAX_SEG_LEN_MIL:
                groups[key][s.layer].append(i)
    return groups


def _cluster_segments(
    seg_indices: Sequence[int],
    tracks: Sequence[TrackSeg],
    target_gap: float,
) -> List[Dict]:
    """Group near-parallel overlapping segments into alignment clusters."""
    items: List[Dict] = []
    for idx in seg_indices:
        s = tracks[idx]
        for j in range(len(s.pts) - 1):
            p0, p1 = s.pts[j], s.pts[j + 1]
            length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if length < MIN_SEG_LEN_MIL or length > MAX_SEG_LEN_MIL:
                continue
            ang = _angle_deg(p0, p1)
            if _deviation_45(ang) > ANGLE_TOL_45_DEG:
                continue
            items.append({
                "idx": idx, "net": s.net, "width": float(s.width),
                "a": (float(p0[0]), float(p0[1])), "b": (float(p1[0]), float(p1[1])),
                "ang": ang, "dir": _nearest_dir(ang), "len": length,
                "mid": ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5),
            })
    clusters: List[Dict] = []
    used: Set[int] = set()
    order = sorted(range(len(items)),
                   key=lambda k: (-items[k]["len"], items[k]["dir"],
                                  items[k]["mid"][0], items[k]["mid"][1], items[k]["idx"]))
    for seed_pos in order:
        if seed_pos in used:
            continue
        seed = items[seed_pos]
        d = seed["dir"]
        ux, uy = _dir_vec(d)
        nx, ny = _normal_vec(d)
        ox, oy = seed["mid"]
        cluster = [seed]
        used.add(seed_pos)
        for k in order:
            if k in used:
                continue
            it = items[k]
            if it["net"] == seed["net"] or _angle_diff(it["ang"], d) > ANGLE_TOL_DEG:
                continue
            ov, _ = _projection_overlap((seed["a"], seed["b"]), (it["a"], it["b"]))
            if ov / max(seed["len"], it["len"]) < OVERLAP_MIN:
                continue
            lat = (it["mid"][0] - ox) * nx + (it["mid"][1] - oy) * ny
            if abs(lat) > MAX_TARGET_GAP_MIL * 3.0:
                continue
            cluster.append(it)
            used.add(k)
        nets = {it["net"] for it in cluster}
        if len(nets) < MIN_GROUP_MEMBERS:
            continue
        lanes: Dict[int, List[Dict]] = defaultdict(list)
        for it in cluster:
            lat = (it["mid"][0] - ox) * nx + (it["mid"][1] - oy) * ny
            lane = int(round(lat / max(target_gap, 1.0)))
            lanes[lane].append(it)
        if len(lanes) < MIN_GROUP_MEMBERS:
            continue
        clusters.append({
            "dir": d, "u": (ux, uy), "n": (nx, ny), "origin": (ox, oy),
            "pitch": max(target_gap, 1.0), "lanes": dict(sorted(lanes.items())),
            "items": cluster,
        })
    return clusters


def _straighten_candidate(
    seg: TrackSeg,
    direction_deg: float,
    axis_offset: float,
    origin: Tuple[float, float],
    max_shift: float,
) -> Optional[Tuple[float, float]]:
    """Return a small 45/90 rigid shift aligning seg to a lane."""
    p0, p1 = seg.pts[0], seg.pts[-1]
    if not _is_45_90(seg.pts):
        return None
    ang = _angle_deg(p0, p1)
    if _deviation_45(ang) > ANGLE_TOL_DEG:
        return None
    ux, uy = _dir_vec(direction_deg)
    nx, ny = _normal_vec(direction_deg)
    ox, oy = origin
    cur = ((p0[0] + p1[0]) * 0.5 - ox) * nx + ((p0[1] + p1[1]) * 0.5 - oy) * ny
    delta = axis_offset - cur
    if abs(delta) > max_shift or abs(delta) < 0.4:
        return None
    dx, dy = nx * delta, ny * delta
    snapped = (round(dx, 3), round(dy, 3))
    if math.hypot(*snapped) > max_shift:
        return None
    return snapped


def _apply_candidate(seg: TrackSeg, shift: Tuple[float, float]) -> TrackSeg:
    dx, dy = shift
    return replace(seg, pts=tuple((round(p[0] + dx, 4), round(p[1] + dy, 4)) for p in seg.pts))


def _try_cluster(
    board: BoardIR,
    tracks: List[TrackSeg],
    vias: Sequence[ViaInst],
    cluster: Dict,
    judge: _LocalJudge,
    baseline: Dict[str, int],
    cfg: SmoothConfig,
) -> Tuple[List[TrackSeg], int, Set[str]]:
    """Build equal-spaced candidate edits for one cluster and ExactDRC-gate it."""
    lanes = cluster["lanes"]
    lane_keys = sorted(lanes)
    pitch = cluster["pitch"]
    origin = cluster["origin"]
    dir_deg = cluster["dir"]
    # Lane indices are measured from the seed segment's midpoint (origin), so
    # the equal-spacing grid is anchored at the seed lane: lane k sits at
    # k * pitch.  Anchoring at the median lane instead would shift the whole
    # bundle sideways and every cluster would fail the ExactDRC gate.
    target_offset = {k: k * pitch for k in lane_keys}

    edits: List[Tuple[int, Tuple[float, float]]] = []
    for lane in lane_keys:
        by_net: Dict[str, List[int]] = defaultdict(list)
        for it in lanes[lane]:
            by_net[it["net"]].append(it["idx"])
        for net, idxs in sorted(by_net.items()):
            if len(edits) >= MAX_CANDIDATES_PER_GROUP:
                break
            shifts = []
            for idx in idxs:
                cand = _straighten_candidate(
                    tracks[idx], dir_deg, target_offset[lane], origin, MAX_SHIFT_MIL)
                if cand is not None:
                    shifts.append(cand)
            if not shifts:
                continue
            shift = (round(statistics.fmean(x for x, _ in shifts), 3),
                     round(statistics.fmean(y for _, y in shifts), 3))
            if abs(shift[0]) < 0.4 and abs(shift[1]) < 0.4:
                continue
            excluded = [tracks[i] for i in idxs]
            ok = True
            for i in idxs:
                cand = _apply_candidate(tracks[i], shift)
                if not _is_45_90(cand.pts) or not judge.legal_polyline(
                        cand.net, cand.layer, cand.pts, cand.width, cfg, exclude=excluded):
                    ok = False
                    break
            if ok:
                for i in idxs:
                    edits.append((i, shift))

    if not edits:
        return tracks, 0, set()

    shift_by_idx: Dict[int, Tuple[float, float]] = dict(edits)
    trial_tracks = list(tracks)
    for idx, shift in shift_by_idx.items():
        trial_tracks[idx] = _apply_candidate(tracks[idx], shift)
    trial = replace(RouteResult(board_name=board.name, tracks=trial_tracks, vias=list(vias)),
                    drc_report=None)
    after = judge_board(board, trial)
    if drc_regressed(baseline, after):
        return tracks, 0, set()
    return trial_tracks, len(shift_by_idx), {tracks[i].net for i in shift_by_idx}


def apply_human_bus_iron(
    board: BoardIR,
    result: RouteResult,
    enabled_flag: Optional[bool] = None,
) -> Tuple[RouteResult, Dict]:
    """Return a bus-ironed ``RouteResult`` plus telemetry (input immutable)."""
    t0 = time.perf_counter()
    on = enabled() if enabled_flag is None else bool(enabled_flag)
    report: Dict = {
        "enabled": on, "applied": False, "reverted": False, "reason": "",
        "groups_scanned": 0, "clusters_found": 0, "chains_straightened": 0,
        "vertices_removed": 0, "segments_shifted": 0, "redundant_removed": 0,
        "nets_changed": 0,
        "drc_calls": 0, "drc_before": {}, "drc_after": {}, "elapsed_sec": 0.0,
    }
    if not on or not result.tracks:
        report["reason"] = "disabled" if not on else "no_tracks"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return result, report

    before = judge_board(board, result)
    report["drc_before"] = before
    report["drc_calls"] += 1
    known = {n for n in board.nets if n}
    rules = board.rules
    target_gap = max(float(rules.track_width_default) + float(rules.clearance_track_track), 1.0)
    cfg = SmoothConfig(enabled=True)
    judge = _LocalJudge(board, result)
    tracks = list(result.tracks)
    drc_calls = 1
    shifted = 0
    chains_straightened = 0
    vertices_removed = 0
    nets_changed: Set[str] = set()

    # Stage 0: remove redundant bus-member copper — exact duplicate segments
    # and tiny (<3 mil) reversal stubs whose endpoints are shared junctions.
    # These are zero-width self-overlap artifacts that inflate the evaluator's
    # bundle_spacing_cv and corner density without carrying any connectivity.
    def _seg_key(s: TrackSeg):
        return (s.net, s.layer, round(s.width, 3),
                tuple(sorted((tuple(round(z, 2) for z in s.pts[0]),
                              tuple(round(z, 2) for z in s.pts[-1])))))
    endpoint_count: Dict[Tuple[str, int, float, float], int] = defaultdict(int)
    for s in result.tracks:
        for p in (s.pts[0], s.pts[-1]):
            endpoint_count[(s.net, s.layer, round(p[0], 2), round(p[1], 2))] += 1
    dedup_tracks: List[TrackSeg] = []
    seen: Set = set()
    redundant_removed = 0
    for s in result.tracks:
        k = _seg_key(s)
        is_dup = k in seen
        if is_dup:
            seen.add(k)
        is_rev = (len(s.pts) == 2 and s.length_mil < 3.0
                  and endpoint_count[(s.net, s.layer, round(s.pts[0][0], 2),
                                      round(s.pts[0][1], 2))] > 2
                  and endpoint_count[(s.net, s.layer, round(s.pts[-1][0], 2),
                                      round(s.pts[-1][1], 2))] > 2)
        if is_dup or is_rev:
            redundant_removed += 1
            continue
        seen.add(k)
        dedup_tracks.append(s)
    if redundant_removed:
        trial = replace(result, tracks=dedup_tracks, drc_report=None)
        after = judge_board(board, trial)
        report["drc_calls"] += 1
        if not drc_regressed(before, after) and _acute_count_quantized(
                dedup_tracks, board.resolution or 1000.0) <= _acute_count_quantized(
                result.tracks, board.resolution or 1000.0):
            tracks = dedup_tracks
            drc_calls += 1
        else:
            redundant_removed = 0
            report["redundant_reverted"] = True

    # Stage 1: deterministic chain straightening (collinear + tiny off-45/90 jogs)
    # gated by the exact DRC once per batch of up to MAX_DRC_CALLS checks.
    straight_edits: List[Tuple[List[int], List[Tuple[float, float]], Tuple[TrackSeg, ...]]] = []
    seen_rep: Set[int] = set()
    touch = _junction_index(board, tracks)
    contact_idx = _contact_index(board, tracks, result.vias)
    for (net, layer, width), chain_list in sorted(_joined_chains(tracks).items()):
        if bus_key(net, known) is None:
            continue
        for raw, indices in chain_list:
            rep = indices[0]
            if rep in seen_rep:
                continue
            protect = _chain_protected(indices, net, layer, touch)
            old_pts = [tuple(p) for i in indices for p in tracks[i].pts]
            contacts = _external_contact_points(
                contact_idx, indices, net, layer, width, old_pts)
            protect |= _contact_protected(raw, contacts, width * 0.5 + 0.05)
            pts, removed = _straighten_chain(raw, protect=protect)
            if removed and _is_45_90(pts) and (len(pts) == len(raw) - removed or len(indices) == 1):
                seen_rep.add(rep)
                straight_edits.append((indices, pts, tuple(tracks[i] for i in indices)))
    if straight_edits:
        # Greedy incremental acceptance with exact evaluator acute-counter and
        # local clearance judge.  Each edit must leave the authoritative acute
        # count no worse than before it was applied, so a SES reversal stub can
        # never be promoted into a genuine fold-back corner.
        # Replacing a joined chain: put the cleaned polyline on its first
        # constituent segment and drop the remaining ones, preserving net/layer/
        # width and exact chain endpoints.
        trial_tracks = list(tracks)
        base_acute = _acute_count(tracks)
        base_acute_q = _acute_count_quantized(tracks)
        accepted_chains = 0
        accepted_vertices = 0
        accepted_nets: Set[str] = set()
        # Track edits by segment identity, not list index: dropping the other
        # segments of a chain compacts the list and shifts every later index.
        consumed: Set[int] = set()
        for indices, pts, orig_segs in straight_edits:
            if any(id(seg) in consumed for seg in orig_segs):
                continue
            s = orig_segs[0]
            cand_tracks = [t for t in trial_tracks
                           if not any(t is seg for seg in orig_segs[1:])]
            rep_idx = next((k for k, t in enumerate(cand_tracks) if t is s), None)
            if rep_idx is None:
                continue
            cand_tracks[rep_idx] = replace(s, pts=tuple(pts))
            if (_acute_count(cand_tracks) <= base_acute
                    and _acute_count_quantized(cand_tracks) <= base_acute_q
                    and judge.legal_polyline(s.net, s.layer, pts, s.width, cfg,
                                             exclude=list(orig_segs))):
                trial_tracks = cand_tracks
                base_acute = _acute_count(trial_tracks)
                base_acute_q = _acute_count_quantized(trial_tracks)
                accepted_chains += 1
                accepted_vertices += len(orig_segs) - 1
                accepted_nets.add(s.net)
                consumed.update(id(seg) for seg in orig_segs)
        if trial_tracks != tracks:
            trial = replace(result, tracks=trial_tracks, drc_report=None)
            after = judge_board(board, trial)
            report["drc_calls"] += 1
            if not drc_regressed(before, after):
                tracks = trial_tracks
                chains_straightened = accepted_chains
                vertices_removed = accepted_vertices
                nets_changed.update(accepted_nets)
            else:
                report["straight_reverted"] = True

    # Stage 2: equal-spacing lane alignment of near-parallel bus clusters.
    groups = _bus_groups(tracks, known)
    scanned = 0
    clusters_total = 0
    for bus in sorted(groups):
        if scanned >= MAX_GROUPS or drc_calls >= MAX_DRC_CALLS:
            break
        for layer in sorted(groups[bus]):
            idxs = groups[bus][layer]
            if len(idxs) < MIN_GROUP_MEMBERS or len(idxs) > MAX_GROUP_SEGS:
                continue
            scanned += 1
            clusters = _cluster_segments(idxs, tracks, target_gap)
            clusters_total += len(clusters)
            for cl in clusters:
                if drc_calls >= MAX_DRC_CALLS:
                    break
                cur = replace(RouteResult(board_name=board.name, tracks=tracks, vias=list(result.vias)),
                              drc_report=None)
                local_judge = _LocalJudge(board, cur)
                new_tracks, nshift, touched = _try_cluster(
                    board, tracks, result.vias, cl, local_judge, before, cfg)
                drc_calls += 1
                if nshift:
                    tracks = new_tracks
                    shifted += nshift
                    nets_changed.update(touched)

    out = replace(result, tracks=tracks, drc_report=None)
    after = judge_board(board, out)
    report["drc_calls"] += 1
    report["drc_after"] = after
    # Guard against promoting SES numerical reversal stubs into genuine acute
    # fold-back corners: if the authoritative corner metric regresses, fall
    # back to the original copper (zero tolerance for worse geometry).
    if _acute_count(tracks) > _acute_count(result.tracks):
        report.update({
            "reverted": True, "reason": "acute corner regression — all edits rolled back",
            "segments_shifted": 0, "chains_straightened": 0, "vertices_removed": 0,
            "redundant_removed": 0, "nets_changed": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        })
        return result, report
    res_q = board.resolution or 1000.0
    if (_acute_count(tracks) > _acute_count(result.tracks)
            or _acute_count_quantized(tracks, res_q) > _acute_count_quantized(result.tracks, res_q)):
        report.update({
            "reverted": True, "reason": "acute corner regression — all bus-iron edits rolled back",
            "segments_shifted": 0, "chains_straightened": 0, "vertices_removed": 0,
            "redundant_removed": 0, "nets_changed": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        })
        return result, report
    if drc_regressed(before, after):
        report.update({
            "reverted": True, "reason": "ExactDRC regression — all bus-iron edits rolled back",
            "segments_shifted": 0, "chains_straightened": 0, "vertices_removed": 0,
            "redundant_removed": 0, "nets_changed": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        })
        return result, report

    report.update({
        "groups_scanned": scanned,
        "clusters_found": clusters_total,
        "chains_straightened": chains_straightened,
        "vertices_removed": vertices_removed,
        "segments_shifted": shifted,
        "redundant_removed": redundant_removed,
        "nets_changed": len(nets_changed),
        "applied": bool(shifted or chains_straightened or redundant_removed),
        "reason": ("ok — %d redundant stubs removed, %d chains straightened, %d segments aligned; "
                   "ExactDRC no-worse" % (redundant_removed, chains_straightened, shifted))
                  if report["applied"] else "no legal alignment candidate",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    })
    return out, report


__all__ = ["ENV_FLAG", "enabled", "apply_human_bus_iron", "bus_key"]
