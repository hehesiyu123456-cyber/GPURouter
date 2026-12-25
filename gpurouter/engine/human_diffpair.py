"""Package B · differential-pair shadow attraction field + serpentine reserve band.

Switch: ``GPUROUTER_HR_DIFF=1`` (read only inside :func:`enabled`, never at
import time).  Everything in this module runs on the CPU over plain mil-space
geometry: nothing here imports pathfinder / pipeline / cupy, nothing here reads
a GPU object, and nothing here is read from the environment at import time.
The integration worker wires it into ``pathfinder.py`` (serial pre-stage, P
first then N); see ``scratch/pkgB_20261218/human_diffpair.md``.

Units: mil everywhere.  Grid pitch (mil / cell) is always an explicit
argument; in the engine it is ``sfield.pitch``.

Grid convention (must match ``ExactStaticField``): cell ``(gy, gx)`` has its
centre at ``(ox + gx * pitch, oy + gy * pitch)``.  ``origin`` is ``(ox, oy)``
and ``bounds`` is ``(nx, ny)`` — the same keyword names and order as
``human_bundle.ring_field``.  In the engine pass ``origin=(sfield.ox,
sfield.oy)``, ``bounds=(sfield.nx, sfield.ny)``.  Without ``bounds`` the grid
is the bounding box of the given geometry grown by the band that is being
computed (nothing is clipped); coordinates below ``origin`` are then an error.

Copper input (duck-typed, all of these are accepted wherever a function takes
segments or a branch):
  * a task-like object with ``.tracks`` (e.g. ``ConnTask``) and optionally
    ``.net``; every track is read through ``.layer`` and ``.pts``
  * an object with ``.layer`` and ``.pts`` (a polyline, e.g. ``TrackSeg``) and
    optionally ``.width`` — split into consecutive straight sub-segments
  * an object with ``.layer .x0 .y0 .x1 .y1`` (and optional ``.width``)
  * ``(layer, x0, y0, x1, y1)`` or ``(layer, x0, y0, x1, y1, width)``
  * a dict with those keys
Zero-length pieces are dropped.  The direction ``(x0, y0) -> (x1, y1)`` and
the vertex order of a polyline are kept exactly as given: ``human_diff`` (the
2026-12-19 v2) meanders one sub-segment between two *stored* vertices at a
time, on the left or the right of that direction, and which side it tries
first depends on the neighbouring sub-segments (see :func:`preferred_side`).
Every function is deterministic: no set or dict iteration order is relied
upon (layers and spans are sorted explicitly).

Skew rule (2026-12-19, the v2 ruler's; see :func:`is_escape_stub`): a
pad-escape stub — a track at most 30 mil long with an end on a pad of its own
net — is left out of both branch lengths, and only the main-line skew decides
whether a pair gets a plan and a reserve band.  The caller hands the pads to
:func:`pair_reserve` as ``pads`` (the board, its pads, or ``(net, x, y)``
tuples); without them no track is taken for a stub and the total lengths
decide, as before that date.
"""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

#: Master switch.  Read at call time only.
ENV_SWITCH = "GPUROUTER_HR_DIFF"

# --- mirrored from gpurouter/engine/human_diff.py (2026-12-19 v2) -----------
# Deliberately NOT imported: importing that module pulls in gpurouter/__init__
# (and therefore cupy).  tests/test_human_diffpair_skew.py re-reads the source
# text and asserts these values and the lines they come from still match.
MIN_STRAIGHT_MIL = 8.0     # ignore tiny fanout stubs
MAX_SWING_MIL = 42.0       # trombone half-amplitude
MAX_TOTAL_ADD_MIL = 120.0  # per-pair cap: stop adding once this much was added
SEG_MARGIN_MIL = 4.0       # endpoint margin when selecting a sub-span
JOIN_TOL_MIL = 0.05
MIN_ADD_MIL = 1.0          # a meander adding less than this is noise, not tuning
CHASE_MAX_MIL = 2.0        # how far a round may widen its window when shapes fall short
SIDE_TIE_MIL = 0.05        # left/right room difference smaller than this is a tie
SIDE_ROOM_CAP_MIL = 2.0 * MAX_SWING_MIL   # free room beyond this counts as equally far
SIDE_LEFT = 1              # offset along (-uy, ux): the side v1 always used
SIDE_RIGHT = -1
#: human_diff.is_escape_stub() — the v2 ruler's skew rule (2026-12-19): a
#: track whose whole polyline is this long or shorter and has an end this
#: close to the centre of a pad of its own net is a pad-escape stub, which the
#: P/N skew leaves out.  human_diff meanders main lines only; so does the plan.
ESCAPE_STUB_MAX_MIL = 30.0
PAD_TOUCH_TOL_MIL = 2.0

#: human_diff._tolerance(): max(1.0, nc.max_skew_mil or 5.0)
DEFAULT_TOLERANCE_MIL = 5.0
#: human_diff._trombone(): `for n in range(1, 9)`
MAX_TEETH = 8
#: human_diff._trombone(): `if max_swing <= 0.5: break`
MIN_SWING_MIL = 0.5
#: human_diff._trombone(): `for k in range(1, 25)`
SWING_STEPS = 24
#: human_diff.apply_human_diff(): `for _round in range(20)`
MAX_ROUNDS = 20
#: human_diff.apply_human_diff(): `if remaining <= 1e-9 ...: break`
ROUND_EPS = 1e-9

#: A vertex may sit this far (mil) off the straight line of its neighbours and
#: still count as collinear when straight runs are merged.
COLLINEAR_TOL_MIL = 1e-3

#: Blueprint multipliers.
SHADOW_MULT_RING = 0.6
SHADOW_MULT_OTHER = 1.3
RESERVE_MULT = 3.0
#: Reserve band width: ~2 x MAX_SWING_MIL (blueprint).
RESERVE_BAND_WIDTH_MIL = 2.0 * MAX_SWING_MIL

_EPS = 1e-9
#: Row block used for the distance masks, so a long 45-degree run never
#: allocates more than this many grid rows at a time.
_CHUNK_ROWS = 128

Seg6 = Tuple[int, float, float, float, float, float]
#: (ox, oy, ny, nx, pitch)
_Grid = Tuple[float, float, int, int, float]

__all__ = [
    "ENV_SWITCH", "enabled",
    "MIN_STRAIGHT_MIL", "MAX_SWING_MIL", "MAX_TOTAL_ADD_MIL", "SEG_MARGIN_MIL",
    "JOIN_TOL_MIL", "MIN_ADD_MIL", "CHASE_MAX_MIL", "SIDE_TIE_MIL",
    "SIDE_ROOM_CAP_MIL", "SIDE_LEFT", "SIDE_RIGHT",
    "ESCAPE_STUB_MAX_MIL", "PAD_TOUCH_TOL_MIL",
    "DEFAULT_TOLERANCE_MIL", "MAX_TEETH", "MIN_SWING_MIL", "SWING_STEPS", "MAX_ROUNDS",
    "ROUND_EPS",
    "SHADOW_MULT_RING", "SHADOW_MULT_OTHER", "RESERVE_MULT",
    "RESERVE_BAND_WIDTH_MIL",
    "copper_segments", "branch_length", "branch_net_length", "path_length",
    "straight_spans",
    "longest_straight", "pair_tolerance", "pair_gap",
    "ring_field", "shadow_ring_dist", "shadow_field",
    "pad_centres", "is_escape_stub",
    "pair_skew", "trombone_points", "polyline_length", "trombone_added_length",
    "best_trombone", "min_span_for_gain", "branch_straights",
    "snake_estimate", "snake_plan", "reserve_straights", "preferred_side",
    "reserve_band", "choose_side", "band_applies",
    "pair_reserve", "TaskMultOverlay",
    "entry_shadow_field", "entry_reserve_band", "entry_choose_side",
    "entry_pair_reserve",
]


# ---------------------------------------------------------------------------
# switch
# ---------------------------------------------------------------------------
def enabled() -> bool:
    """True only when ``GPUROUTER_HR_DIFF`` is exactly ``"1"``."""
    return os.environ.get(ENV_SWITCH, "0") == "1"


# ---------------------------------------------------------------------------
# copper input normalisation (direction preserved)
# ---------------------------------------------------------------------------
def _width(value: Any, default_width: float) -> float:
    try:
        w = float(value)
    except (TypeError, ValueError):
        return float(default_width)
    return w if w > 0.0 else float(default_width)


def _items(source: Any) -> Sequence[Any]:
    """The raw track-like items behind ``source``.

    A task-like object (``.tracks``, no ``.layer``) stands for its tracks; a
    single track, dict or bare ``(layer, x0, y0, x1, y1[, width])`` tuple is
    one item; anything else is iterated.
    """
    if source is None:
        return ()
    if hasattr(source, "tracks") and not hasattr(source, "layer"):
        source = source.tracks
    if isinstance(source, dict) or hasattr(source, "layer"):
        return (source,)
    try:
        seq = tuple(source)
    except TypeError:
        return (source,)
    if len(seq) in (5, 6) and isinstance(seq[0], (int, np.integer)):
        return (seq,)                      # a bare segment tuple
    return seq


def _iter_raw(source: Any, default_width: float) -> Iterator[Seg6]:
    """Yield ``(layer, x0, y0, x1, y1, width)`` pieces in input order."""
    items = _items(source)
    for it in items:
        if isinstance(it, dict):
            w = _width(it.get("width", default_width), default_width)
            cand = [(int(it["layer"]), float(it["x0"]), float(it["y0"]),
                     float(it["x1"]), float(it["y1"]), w)]
        elif hasattr(it, "layer"):
            layer = int(it.layer)
            w = _width(getattr(it, "width", default_width), default_width)
            if hasattr(it, "pts"):
                pts = list(it.pts)
                cand = [(layer, float(a[0]), float(a[1]), float(b[0]), float(b[1]), w)
                        for a, b in zip(pts, pts[1:])]
            else:
                cand = [(layer, float(it.x0), float(it.y0), float(it.x1), float(it.y1), w)]
        else:
            seq = tuple(it)
            if len(seq) < 5:
                raise ValueError("segment needs at least (layer, x0, y0, x1, y1)")
            w = _width(seq[5] if len(seq) >= 6 else default_width, default_width)
            cand = [(int(seq[0]), float(seq[1]), float(seq[2]),
                     float(seq[3]), float(seq[4]), w)]
        for c in cand:
            if math.hypot(c[3] - c[1], c[4] - c[2]) > _EPS:
                yield c


def copper_segments(source: Any, layer: Optional[int] = None,
                    default_width: float = 0.0) -> List[Seg6]:
    """Straight pieces of ``source`` as ``[(layer, x0, y0, x1, y1, width), ...]``.

    Input order and direction are preserved.  ``layer`` keeps one layer only.
    """
    want = None if layer is None else int(layer)
    return [s for s in _iter_raw(source, float(default_width))
            if want is None or s[0] == want]


def _norm_segments(segments: Any, default_width: float = 0.0) -> List[Seg6]:
    """Like :func:`copper_segments` but sorted by ``(layer, x0, y0, x1, y1,
    width)``, so the result never depends on input order."""
    out = copper_segments(segments, default_width=float(default_width))
    out.sort(key=lambda s: (s[0], s[1], s[2], s[3], s[4], s[5]))
    return out


def _polylines(source: Any) -> List[Tuple[int, float, List[Tuple[float, float]]]]:
    """``[(layer, width, pts), ...]`` — one entry per track, in input order."""
    out: List[Tuple[int, float, List[Tuple[float, float]]]] = []
    for it in _items(source):
        if isinstance(it, dict):
            pts = [(float(it["x0"]), float(it["y0"])), (float(it["x1"]), float(it["y1"]))]
            out.append((int(it["layer"]), _width(it.get("width", 0.0), 0.0), pts))
        elif hasattr(it, "layer"):
            if hasattr(it, "pts"):
                pts = [(float(p[0]), float(p[1])) for p in it.pts]
            else:
                pts = [(float(it.x0), float(it.y0)), (float(it.x1), float(it.y1))]
            out.append((int(it.layer), _width(getattr(it, "width", 0.0), 0.0), pts))
        else:
            seq = tuple(it)
            if len(seq) < 5:
                raise ValueError("segment needs at least (layer, x0, y0, x1, y1)")
            out.append((int(seq[0]), _width(seq[5] if len(seq) >= 6 else 0.0, 0.0),
                        [(float(seq[1]), float(seq[2])), (float(seq[3]), float(seq[4]))]))
    return out


def straight_spans(source: Any, min_straight_mil: float = MIN_STRAIGHT_MIL,
                   layer: Optional[int] = None, merge_collinear: bool = True
                   ) -> List[Tuple[int, float, float, float, float, float, float]]:
    """Straight pieces of ``source``, longest first.

    With ``merge_collinear`` (default) consecutive collinear vertices of one
    track are merged into a single run — the geometric straight length of an
    un-simplified polyline.  With ``merge_collinear=False`` every sub-segment
    between two stored vertices is a piece of its own, which is what
    ``human_diff`` (2026-12-19 v2) calls a straight and meanders; use
    :func:`branch_straights` when their positions are needed too.
    Direction ``(x0, y0) -> (x1, y1)`` is the stored one.  Entries are
    ``(layer, x0, y0, x1, y1, width, length)``; pieces shorter than
    ``min_straight_mil`` are dropped (``human_diff`` does the same).  Ties are
    broken by geometry, never by input order.
    """
    want = None if layer is None else int(layer)
    min_len = float(min_straight_mil)
    runs: List[Tuple[int, float, float, float, float, float, float]] = []
    for li, width, pts in _polylines(source):
        if (want is not None and li != want) or len(pts) < 2:
            continue
        clean: List[Tuple[float, float]] = [pts[0]]
        for p in pts[1:]:
            if math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > _EPS:
                clean.append(p)
        if len(clean) < 2:
            continue
        start = 0
        for i in range(1, len(clean)):
            if i == len(clean) - 1 or not merge_collinear:
                keep = True
            else:
                ax, ay = clean[start]
                bx, by = clean[i]
                cx, cy = clean[i + 1]
                ux, uy = bx - ax, by - ay
                vx, vy = cx - ax, cy - ay
                base = math.hypot(ux, uy)
                straight = (abs(ux * vy - uy * vx) <= COLLINEAR_TOL_MIL * base
                            and vx * ux + vy * uy > base * base + _EPS)
                keep = not straight
            if keep:
                ax, ay = clean[start]
                bx, by = clean[i]
                length = math.hypot(bx - ax, by - ay)
                if length >= min_len - _EPS:
                    runs.append((li, ax, ay, bx, by, width, length))
                start = i
    runs.sort(key=lambda r: (-round(r[6], 6), r[0], min(r[1], r[3]), min(r[2], r[4]),
                             max(r[1], r[3]), max(r[2], r[4]), r[1], r[2]))
    return runs


def longest_straight(source: Any, min_straight_mil: float = MIN_STRAIGHT_MIL,
                     layer: Optional[int] = None, merge_collinear: bool = True) -> float:
    """Length (mil) of the longest straight piece, ``0.0`` when there is none
    (see :func:`straight_spans` for ``merge_collinear``)."""
    runs = straight_spans(source, min_straight_mil, layer, merge_collinear)
    return float(runs[0][6]) if runs else 0.0


def path_length(segments: Any, layer: Optional[int] = None) -> float:
    """Total centreline length (mil) of ``segments``, optionally one layer."""
    return sum(math.hypot(s[3] - s[1], s[4] - s[2])
               for s in copper_segments(segments, layer))


def branch_length(source: Any) -> float:
    """Length of one branch with every track counted (mil).

    ``apply_human_diff`` sums ``float(s.length_mil)`` over the tracks of the
    net, on every layer; a track's ``length_mil`` is its polyline length.  So
    this sums ``.length_mil`` when a track has it and the polyline length
    otherwise.  ``source`` is a task-like object (``.tracks``) or tracks.

    Since 2026-12-19 the P/N skew leaves pad-escape stubs out; the length it
    counts is :func:`branch_net_length`.  This one is the total, which
    ``human_diff`` only reports (``total_length_*``).
    """
    total = 0.0
    for it in _items(source):
        lm = getattr(it, "length_mil", None)
        if lm is not None:
            try:
                total += float(lm)
                continue
            except (TypeError, ValueError):
                pass
        total += path_length(it)
    return total


# ---------------------------------------------------------------------------
# pad-escape stubs: the v2 ruler's skew rule (human_diff.is_escape_stub)
# ---------------------------------------------------------------------------
PadCentres = Dict[str, List[Tuple[float, float]]]


def pad_centres(pads: Any = None) -> Optional[PadCentres]:
    """``net -> [(x, y), ...]`` pad centres for :func:`is_escape_stub`, or ``None``.

    ``pads`` is what the caller knows about pads: ``None`` — nothing, so no
    track is a stub and every length is the total; a board-like object
    (``.pads``: ``human_diff`` and the v2 ruler read the same ``board.pads``);
    one pad-like object (``.net``, ``.x``, ``.y``) or a sequence of them or of
    ``(net, x, y)`` tuples; or a mapping that is already this function's result.
    """
    if pads is None:
        return None
    if isinstance(pads, dict):
        return pads
    if hasattr(pads, "pads") and not hasattr(pads, "x"):
        pads = pads.pads
    if hasattr(pads, "x"):
        pads = (pads,)                      # one pad
    out: PadCentres = {}
    for pd in pads:
        if isinstance(pd, dict):
            net, x, y = pd.get("net", ""), pd["x"], pd["y"]
        elif hasattr(pd, "x"):
            net, x, y = getattr(pd, "net", ""), pd.x, pd.y
        else:
            seq = tuple(pd)
            net, x, y = seq[0], seq[1], seq[2]
        if net:
            out.setdefault(str(net), []).append((float(x), float(y)))
    return out


def _item_pts(it: Any) -> List[Tuple[float, float]]:
    """One track-like item's vertices, stored order, locked or not."""
    if isinstance(it, dict):
        return [(float(it["x0"]), float(it["y0"])), (float(it["x1"]), float(it["y1"]))]
    if hasattr(it, "layer"):
        if hasattr(it, "pts"):
            return [(float(p[0]), float(p[1])) for p in it.pts]
        return [(float(it.x0), float(it.y0)), (float(it.x1), float(it.y1))]
    seq = tuple(it)
    if len(seq) < 5:
        raise ValueError("segment needs at least (layer, x0, y0, x1, y1)")
    return [(float(seq[1]), float(seq[2])), (float(seq[3]), float(seq[4]))]


def _track_net(it: Any, default_net: str = "") -> str:
    """Net of one track-like item: its own, else the branch's (a task's)."""
    net = it.get("net") if isinstance(it, dict) else getattr(it, "net", None)
    return str(net) if net else str(default_net or "")


def _polyline_is_escape_stub(pts: Sequence[Tuple[float, float]], net: str,
                              centres: Optional[PadCentres]) -> bool:
    """``human_diff.is_escape_stub`` on a bare polyline."""
    if centres is None or not pts or polyline_length(pts) > ESCAPE_STUB_MAX_MIL:
        return False
    near = centres.get(net)
    if not near:
        return False
    for x, y in near:
        for p in (pts[0], pts[-1]):
            if math.hypot(x - p[0], y - p[1]) <= PAD_TOUCH_TOL_MIL:
                return True
    return False


def is_escape_stub(track: Any, pads: Any = None, net: str = "") -> bool:
    """True for a pad-escape stub: a track the P/N skew leaves out.

    ``human_diff.is_escape_stub`` and the v2 ruler's ``_is_fanout_stub``, on
    one track-like item (any form this module accepts, locked or not): the
    whole polyline is at most ``ESCAPE_STUB_MAX_MIL`` long and its first or
    its last vertex is within ``PAD_TOUCH_TOL_MIL`` of the centre of a pad of
    the track's own net.  Either end is enough (both ends on pads is a stub
    too), the other end may be anywhere, and a pad is its centre alone.  The
    net is the item's own when it has one, else ``net``.  ``pads`` as for
    :func:`pair_reserve`.
    """
    return _polyline_is_escape_stub(_item_pts(track), _track_net(track, net),
                                    pad_centres(pads))


def _stub_flags(source: Any, centres: Optional[PadCentres]) -> List[bool]:
    """Per track of ``source``, in :func:`_items` order: is it a pad-escape stub.

    A task-like ``source`` (``.tracks``) lends its ``.net`` to tracks that
    have none of their own.
    """
    if centres is None:
        return []
    default_net = str(getattr(source, "net", "") or "")
    return [_polyline_is_escape_stub(_item_pts(it), _track_net(it, default_net), centres)
            for it in _items(source)]


def branch_net_length(source: Any, pads: Any = None) -> float:
    """Length of one branch the way the P/N skew counts it.

    :func:`branch_length` without the pad-escape stubs (:func:`is_escape_stub`),
    in mil.  Without ``pads`` it is :func:`branch_length`.
    """
    centres = pad_centres(pads)
    if centres is None:
        return branch_length(source)
    flags = _stub_flags(source, centres)
    total = 0.0
    for k, it in enumerate(_items(source)):
        if not flags[k]:
            total += branch_length(it)
    return total


def _per_net_entry(per_net: Any, p_net: str, n_net: str) -> Any:
    """``human_diff._tolerance`` lookup: ``per_net.get(p) or per_net.get(n)``."""
    if per_net is None or not p_net:
        return None
    nc = per_net.get(p_net)
    return nc if nc else per_net.get(n_net)


def pair_tolerance(per_net: Any = None, p_net: str = "", n_net: str = "") -> float:
    """Skew tolerance (mil) with ``human_diff._tolerance``'s rule.

    Customer ``max_skew_mil`` of P (else of N) when it is non-zero, else 5 mil;
    never below 1 mil.  ``per_net`` is anything with ``.get(name)`` whose
    entries carry ``.max_skew_mil`` (``constraints.per_net``).
    """
    tol = DEFAULT_TOLERANCE_MIL
    nc = _per_net_entry(per_net, p_net, n_net)
    skew = getattr(nc, "max_skew_mil", 0.0)
    if skew:
        tol = float(skew)
    return max(1.0, tol)


def pair_gap(per_net: Any = None, p_net: str = "", n_net: str = "",
             clearance_track_track: float = 0.0) -> float:
    """Intra-pair copper gap (mil) for :func:`shadow_field`.

    ``diff_gap_mil`` of P (else of N) when it is positive, else the generic
    track-to-track clearance the caller passes (``board.rules
    .clearance_track_track``).
    """
    gap = 0.0
    nc = _per_net_entry(per_net, p_net, n_net)
    raw = getattr(nc, "diff_gap_mil", 0.0)
    if raw:
        gap = float(raw)
    return gap if gap > 0.0 else float(clearance_track_track)


# ---------------------------------------------------------------------------
# grid helpers
# ---------------------------------------------------------------------------
def _resolve_grid(segs: Sequence[Seg6], pitch: float, origin: Tuple[float, float],
                  bounds: Optional[Tuple[int, int]], pad: float) -> _Grid:
    """``(ox, oy, ny, nx, pitch)``.

    With ``bounds`` the grid is used verbatim (cells outside are clipped).
    Without it the grid starts at ``origin`` and reaches the geometry's bbox
    grown by ``pad`` on the far sides, so nothing is clipped.
    """
    xmin = min(min(s[1], s[3]) for s in segs)
    xmax = max(max(s[1], s[3]) for s in segs)
    ymin = min(min(s[2], s[4]) for s in segs)
    ymax = max(max(s[2], s[4]) for s in segs)
    ox, oy = float(origin[0]), float(origin[1])
    if bounds is not None:
        nx, ny = int(bounds[0]), int(bounds[1])
    else:
        if math.floor(xmin - pad) < ox or math.floor(ymin - pad) < oy:
            raise ValueError("geometry lies below origin and no bounds were given; "
                             "pass bounds=(nx, ny) or a lower origin")
        nx = int(math.ceil((xmax + pad - ox) / pitch)) + 1
        ny = int(math.ceil((ymax + pad - oy) / pitch)) + 1
    return ox, oy, max(1, ny), max(1, nx), pitch


def _window(xmin: float, xmax: float, ymin: float, ymax: float,
            grid: _Grid) -> Optional[Tuple[np.ndarray, np.ndarray, int, int]]:
    ox, oy, ny, nx, pitch = grid
    gx0 = max(0, int(math.floor((xmin - ox) / pitch)))
    gx1 = min(nx - 1, int(math.ceil((xmax - ox) / pitch)))
    gy0 = max(0, int(math.floor((ymin - oy) / pitch)))
    gy1 = min(ny - 1, int(math.ceil((ymax - oy) / pitch)))
    if gx1 < gx0 or gy1 < gy0:
        return None
    xs = ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * pitch
    ys = oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * pitch
    return xs, ys, gy0, gx0


def _cells(grid: _Grid, xmin: float, xmax: float, ymin: float, ymax: float,
           test: Any) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Cells with centre inside the window and ``test(rx, ry)`` true.

    ``rx`` is ``(1, ncols)`` and ``ry`` is ``(nrows_in_block, 1)``, both in
    mil relative to whatever origin the caller used for the window, so the
    predicate broadcasts.  Rows are evaluated in blocks of ``_CHUNK_ROWS``.
    Returns ``[(ys, xs), ...]`` of absolute int64 indices.
    """
    win = _window(xmin, xmax, ymin, ymax, grid)
    if win is None:
        return []
    xs, ys, gy0, gx0 = win
    parts: List[Tuple[np.ndarray, np.ndarray]] = []
    rx = xs[None, :]
    for r0 in range(0, ys.size, _CHUNK_ROWS):
        ry = ys[r0:r0 + _CHUNK_ROWS, None]
        ly, lx = np.nonzero(test(rx, ry))
        if ly.size:
            parts.append((ly + r0 + gy0, lx + gx0))
    return parts


def _dedup(parts: Sequence[Tuple[np.ndarray, np.ndarray]], nx: int
           ) -> Tuple[np.ndarray, np.ndarray]:
    ys = np.concatenate([p[0] for p in parts]).astype(np.int64)
    xs = np.concatenate([p[1] for p in parts]).astype(np.int64)
    lin = np.unique(ys * nx + xs)
    return (lin // nx).astype(np.int32), (lin % nx).astype(np.int32)


# ---------------------------------------------------------------------------
# shared ring field (common signature across the three Package-B modules)
# ---------------------------------------------------------------------------
def ring_field(
    segments: Sequence[Any],
    ring_dist: float,
    ring_halfwidth: float,
    mult_ring: float,
    mult_other: float,
    pitch: float,
    origin: Tuple[float, float] = (0.0, 0.0),
    bounds: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Cells whose centre lies in the annulus ``|d - ring_dist| <= ring_halfwidth``.

    ``segments`` are centrelines ``(layer, x0, y0, x1, y1[, width])`` in mil at
    any angle; ``d`` is the Euclidean distance from the cell centre to the
    nearest point of the segment (clamped projection, i.e. a capsule).  The
    inner radius is clamped at 0.  Layers never mix: each layer only gets the
    cells of its own segments.  Boundary comparison is inclusive with a 1e-9
    tolerance.  ``origin=(ox, oy)`` and ``bounds=(nx, ny)`` are the engine grid
    (see the module docstring).

    Returns ``{'ring': {layer: (ys, xs)}, 'mult_ring': float, 'mult_other':
    float}`` — ``(ys, xs)`` are sorted, de-duplicated int32 index arrays.
    Cells outside the returned ring are the "other" cells and carry
    ``mult_other``.
    """
    pitch = float(pitch)
    if not (pitch > 0.0):
        raise ValueError("pitch must be > 0")
    hw = float(ring_halfwidth)
    if hw < 0.0:
        raise ValueError("ring_halfwidth must be >= 0")
    r_out = float(ring_dist) + hw
    r_in = max(0.0, float(ring_dist) - hw)
    segs = _norm_segments(segments)
    out: Dict[str, Any] = {"ring": {}, "mult_ring": float(mult_ring),
                           "mult_other": float(mult_other)}
    if not segs or r_out <= 0.0:
        return out
    grid = _resolve_grid(segs, pitch, origin, bounds, r_out)
    per_layer: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for layer, x0, y0, x1, y1, _w in segs:
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy

        def test(rx: np.ndarray, ry: np.ndarray, x0: float = x0, y0: float = y0,
                 dx: float = dx, dy: float = dy, l2: float = l2) -> np.ndarray:
            t = (rx - x0) * dx + (ry - y0) * dy
            t /= l2
            np.clip(t, 0.0, 1.0, out=t)
            d = np.hypot(rx - (x0 + t * dx), ry - (y0 + t * dy))
            return (d >= r_in - _EPS) & (d <= r_out + _EPS)

        parts = _cells(grid, min(x0, x1) - r_out, max(x0, x1) + r_out,
                       min(y0, y1) - r_out, max(y0, y1) + r_out, test)
        if parts:
            per_layer.setdefault(layer, []).extend(parts)
    for layer in sorted(per_layer):
        out["ring"][layer] = _dedup(per_layer[layer], grid[3])
    return out


# ---------------------------------------------------------------------------
# 1 · shadow attraction field for N
# ---------------------------------------------------------------------------
def shadow_ring_dist(p_width_mil: float, gap_mil: float, n_width_mil: float) -> float:
    """Ring centre distance from the P centreline.

    The N centreline sits one intra-pair gap away from the P copper edge:
    ``0.5 * w_P + gap + 0.5 * w_N`` measured from the P centreline (the
    definition the task recommends).  With ``gap = clearance_track_track`` and
    equal widths this is the same line ``human_bundle.attract_field`` uses.
    """
    return 0.5 * float(p_width_mil) + float(gap_mil) + 0.5 * float(n_width_mil)


def shadow_field(p_segments: Any, gap_mil: float, pitch: float, *,
                 p_width_mil: float = 0.0, n_width_mil: float = 0.0,
                 ring_halfwidth: Optional[float] = None,
                 mult_ring: float = SHADOW_MULT_RING,
                 mult_other: float = SHADOW_MULT_OTHER,
                 origin: Tuple[float, float] = (0.0, 0.0),
                 bounds: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """Cost field for routing N next to an already committed P.

    ``p_segments`` is P's committed copper (a task, its tracks, centrelines
    per layer; a per-segment width wins over ``p_width_mil``).  Ring cells get
    ``mult_ring`` (0.6), every other cell gets ``mult_other`` (1.3).  The ring
    centre is :func:`shadow_ring_dist` from the P centreline, on both sides and
    around the end caps.

    Ring half-width defaults to **one pitch** (not the half pitch
    ``human_bundle`` uses): the inner half of this ring is usually inside P's
    clearance halo, which is illegal for N anyway, so one pitch leaves about
    one legal cell row on the outside however P falls between grid rows.

    Segments with different widths are grouped by width so each group uses its
    own ring radius; the per-layer union is de-duplicated.  Return shape is
    exactly :func:`ring_field`'s.
    """
    pitch = float(pitch)
    if not (pitch > 0.0):
        raise ValueError("pitch must be > 0")
    hw = pitch if ring_halfwidth is None else float(ring_halfwidth)
    segs = _norm_segments(p_segments, default_width=float(p_width_mil))
    if not segs:
        return {"ring": {}, "mult_ring": float(mult_ring), "mult_other": float(mult_other)}
    groups: Dict[float, List[Seg6]] = {}
    for s in segs:
        if not (s[5] > 0.0):
            raise ValueError("shadow_field needs a positive P width "
                             "(per-segment width or p_width_mil)")
        groups.setdefault(s[5], []).append(s)
    r_max = max(shadow_ring_dist(w, gap_mil, n_width_mil) for w in groups)
    _ox, _oy, ny, nx, _p = _resolve_grid(segs, pitch, origin, bounds, r_max + hw)
    merged: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for w in sorted(groups):
        f = ring_field(groups[w], shadow_ring_dist(w, gap_mil, n_width_mil), hw,
                       mult_ring, mult_other, pitch, origin=(origin[0], origin[1]),
                       bounds=(nx, ny))
        for layer, (ys, xs) in f["ring"].items():
            merged.setdefault(layer, []).append((ys, xs))
    ring = {layer: _dedup(merged[layer], nx) for layer in sorted(merged)}
    return {"ring": ring, "mult_ring": float(mult_ring), "mult_other": float(mult_other)}


# ---------------------------------------------------------------------------
# 2 · skew + serpentine estimate (human_diff.py conventions)
# ---------------------------------------------------------------------------
def pair_skew(p_length_mil: float, n_length_mil: float,
              tolerance_mil: float = DEFAULT_TOLERANCE_MIL, *,
              p_total_mil: Optional[float] = None,
              n_total_mil: Optional[float] = None) -> Dict[str, Any]:
    """Current P/N skew, human_diff.py style.

    ``p_length_mil`` / ``n_length_mil`` are what the skew rule counts — each
    branch without its pad-escape stubs (:func:`branch_net_length`) — and
    ``p_total_mil`` / ``n_total_mil`` every track of it (:func:`branch_length`).
    Without the totals the two are taken as the same (no pad known), which is
    the call as it was before 2026-12-19.

    Mirrors ``apply_human_diff``: a pair with a non-positive *total* branch
    length is skipped, ``skew = |L_P - L_N|``, tolerance = ``max(1.0,
    max_skew_mil)``, and tuning happens only when ``skew > tolerance``.  A
    branch may have no main line at all (every track a stub): its length is
    then 0, and a pair with none on either side has skew 0.  The tolerance
    comes from :func:`pair_tolerance`; ``p_escape_stub_mil`` / ``n_escape_stub_mil``
    and ``total_skew_mil`` are report only.
    """
    lp = float(p_length_mil)
    ln = float(n_length_mil)
    tp = lp if p_total_mil is None else float(p_total_mil)
    tn = ln if n_total_mil is None else float(n_total_mil)
    tol = max(1.0, float(tolerance_mil))
    valid = tp > 0.0 and tn > 0.0
    skew = abs(lp - ln) if valid else 0.0
    short: Optional[str] = None
    if valid and skew > _EPS:
        short = "P" if lp < ln else "N"
    return {
        "p_len_mil": lp,
        "n_len_mil": ln,
        "skew_mil": skew,
        "tolerance_mil": tol,
        "short": short,
        "needs_tuning": bool(valid and skew > tol),
        "valid": bool(valid),
        "reason": "" if valid else "missing-branch",
        "p_total_mil": tp,
        "n_total_mil": tn,
        "total_skew_mil": abs(tp - tn) if valid else 0.0,
        "p_escape_stub_mil": max(0.0, tp - lp),
        "n_escape_stub_mil": max(0.0, tn - ln),
    }


def trombone_points(a: Tuple[float, float], b: Tuple[float, float],
                    teeth: int, swing: float,
                    side: int = SIDE_LEFT) -> List[Tuple[float, float]]:
    """Polyline emitted by ``human_diff._trombone`` for ``(a, b, n, s, side)``.

    Mirrors the point emission operation for operation: every tooth ``j``
    contributes three points — the top of the 45-degree rise at ``j*step + s``
    (lateral ``+s``), the end of the plateau at ``(j+1)*step - s`` (lateral
    ``+s``) and the foot of the 45-degree fall at ``(j+1)*step``, back on the
    baseline.  The last foot lands on ``b``, and the end point is appended only
    when it is more than ``JOIN_TOL_MIL`` away.  ``side`` is ``SIDE_LEFT`` (+1,
    the original behaviour) or ``SIDE_RIGHT`` (-1): the same shape mirrored
    about the straight.  The polyline is therefore ``1 + 3n`` points long and
    gains ``n * 2 * s * (sqrt(2) - 1)`` over the straight line, whichever side
    it swings to.  ``tests/test_human_diffpair_skew.py`` compares it with
    ``human_diff._trombone`` itself, point by point, on both sides.
    """
    n = int(teeth)
    if n < 1:
        raise ValueError("teeth must be >= 1")
    side = int(side)
    if side not in (SIDE_LEFT, SIDE_RIGHT):
        raise ValueError("side must be SIDE_LEFT (+1) or SIDE_RIGHT (-1)")
    x0, y0 = a
    x1, y1 = b
    L = math.hypot(x1 - x0, y1 - y0)
    if L <= _EPS:
        return [a, b]
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy * side, ux * side
    step = L / n
    pts: List[Tuple[float, float]] = [a]
    for j in range(n):
        bx = x0 + ux * (j * step + swing)
        by = y0 + uy * (j * step + swing)
        cx = x0 + ux * ((j + 1) * step - swing)
        cy = y0 + uy * ((j + 1) * step - swing)
        ex = x0 + ux * (j + 1) * step
        ey = y0 + uy * (j + 1) * step
        pts.append((bx + nx * swing, by + ny * swing))
        pts.append((cx + nx * swing, cy + ny * swing))
        pts.append((ex, ey))
    # The last down-dogleg lands on ``b`` itself: do not emit a zero-length leg.
    if math.hypot(b[0] - pts[-1][0], b[1] - pts[-1][1]) > JOIN_TOL_MIL:
        pts.append(b)
    return pts


def polyline_length(pts: Sequence[Tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
               for i in range(len(pts) - 1))


def trombone_added_length(span_mil: float, teeth: int, swing: float,
                          side: int = SIDE_LEFT) -> float:
    """Length the emitted trombone adds, measured on its polyline (so
    ``n * 2 * s * (sqrt(2) - 1)`` up to rounding); what ``apply_human_diff``
    books into the net length."""
    L = float(span_mil)
    pts = trombone_points((0.0, 0.0), (L, 0.0), teeth, swing, side)
    return max(0.0, polyline_length(pts) - L)


def best_trombone(span_mil: float, target_add: float,
                  *, swing_cap_mil: float = MAX_SWING_MIL) -> Optional[Dict[str, Any]]:
    """``human_diff._trombone``'s shape search, operation for operation.

    For ``n = 1..8`` (breaking out as soon as
    ``min(MAX_SWING, L/(2n) - SEG_MARGIN) <= 0.5``) and ``k = 1..24`` with
    ``s = s_max(n) * k / 24``, the gain ``add = n * 2 * s * (sqrt(2)-1)`` is
    skipped when it exceeds ``target_add + 0.5`` and the largest remaining one
    wins with a strict ``>`` (the first maximum in ``(n, k)`` order).  The gain
    does not depend on the side, so this is both sides' answer.

    Returns ``{'teeth', 'swing_mil', 'add_mil'}``, or ``None`` when the
    straight is shorter than ``MIN_STRAIGHT_MIL`` or no shape fits.
    ``swing_cap_mil`` below ``MAX_SWING_MIL`` narrows the search to meanders
    that stay within that swing (used to tell what a side blocked by the
    partner can still add).
    """
    L = float(span_mil)
    if L < MIN_STRAIGHT_MIL:
        return None
    best: Optional[Dict[str, Any]] = None
    for n in range(1, MAX_TEETH + 1):
        max_swing = min(swing_cap_mil, L / (2.0 * n) - SEG_MARGIN_MIL)
        if max_swing <= MIN_SWING_MIL:
            break  # human_diff breaks out of the tooth loop here
        for k in range(1, SWING_STEPS + 1):
            s = max_swing * k / 24
            add = n * 2.0 * s * (math.sqrt(2.0) - 1.0)   # human_diff's expression, verbatim
            if add > target_add + 0.5:
                continue
            if best is None or add > best["add_mil"]:
                best = {"teeth": n, "swing_mil": s, "add_mil": add}
    return best


def _legal_gain(span_mil: float, target_add: float,
                swing_cap_mil: float = MAX_SWING_MIL) -> float:
    """What a straight adds for a round aiming at ``target_add``: the largest
    shape's gain, or 0 when there is none adding at least ``MIN_ADD_MIL``
    (``human_diff._shapes`` stops below that)."""
    shape = best_trombone(span_mil, target_add, swing_cap_mil=swing_cap_mil)
    if shape is None or shape["add_mil"] < MIN_ADD_MIL:
        return 0.0
    return shape["add_mil"]


def _aim(remaining: float, tolerance_mil: float, cap_left: float,
         gain_for: Any) -> Dict[str, float]:
    """One round's window of ``apply_human_diff`` (2026-12-19 v2).

    The round aims at ``min(remaining + 0.5 + extra, cap_left - 0.5)`` with
    ``gain_for(target)`` the largest legal gain of the straight(s) it looks
    at.  When the shapes fall short of ``remaining`` the window is widened in
    1 mil steps, never past ``CHASE_MAX_MIL`` or ``tolerance - 1``.
    Returns ``{'target_mil', 'extra_mil', 'added_mil', 'reached'}``.
    """
    extra = 0.0
    extra_max = max(0.0, min(CHASE_MAX_MIL, tolerance_mil - 1.0))
    while True:
        target = min(remaining + 0.5 + extra, cap_left - 0.5)
        added = float(gain_for(target))
        reached = added > 0.0 and added >= remaining - ROUND_EPS
        widest = (extra >= extra_max - ROUND_EPS
                  or remaining + 0.5 + extra >= cap_left - 0.5)
        if reached or widest:
            return {"target_mil": target, "extra_mil": extra,
                    "added_mil": added, "reached": reached}
        extra = min(extra + 1.0, extra_max)


def min_span_for_gain(gain_mil: float, tolerance_mil: float = DEFAULT_TOLERANCE_MIL,
                      pair_added_mil: float = 0.0) -> Optional[float]:
    """Shortest straight (mil) on which one v2 meander tops up ``gain_mil``.

    The shape must gain at least ``max(gain, MIN_ADD_MIL)`` and fit the round's
    window (``gain + 1 mil``, plus the chase), so: ``2n(s + margin)`` with the
    fewest teeth whose swing stays within ``MAX_SWING_MIL``.  15 mil needs
    44.2, 34.79 mil (one tooth at full swing) 92, 115 mil 309.6.  ``None``
    when no single meander can: more than 8 teeth at full swing (278.35 mil),
    or more than the pair cap leaves (``MAX_TOTAL_ADD_MIL - pair_added_mil``).

    This is the along-track length one straight needs; ``human_diff``
    nevertheless replaces the *entire* straight it meanders, which is why the
    reserve band covers whole straights and is not cut to this length.
    """
    need = float(gain_mil)
    if need <= 0.0:
        return 0.0
    cap_left = MAX_TOTAL_ADD_MIL - float(pair_added_mil)
    if cap_left < max(need, MIN_ADD_MIL):
        return None
    k = 2.0 * (math.sqrt(2.0) - 1.0)
    full = max(need, MIN_ADD_MIL * (1.0 + 1e-6))     # just clear of the MIN_ADD floor
    if full >= cap_left:
        # the window ends at the cap exactly: stay a hair inside it (rounding)
        full = cap_left - 1e-10
    teeth = min(MAX_TEETH, int(math.ceil(full / (k * MAX_SWING_MIL) - 1e-12)))
    span = 2.0 * teeth * (full / (teeth * k) + SEG_MARGIN_MIL)
    tol = max(1.0, float(tolerance_mil))
    while True:
        L = span
        if _aim(need, tol, cap_left, lambda target: _legal_gain(L, target))["reached"]:
            return span
        if full / (teeth * k) > MAX_SWING_MIL:
            return None
        span *= 1.05                      # rounding on a boundary: a touch longer
        if span > 2.0 * MAX_TEETH * (MAX_SWING_MIL + SEG_MARGIN_MIL) + 1.0:
            return None


# ---------------------------------------------------------------------------
# straights: what human_diff (v2) calls a straight
# ---------------------------------------------------------------------------
def _direction(p: Tuple[float, float], q: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    """Unit vector p->q, or None for a degenerate (repeated vertex) sub-segment
    (``human_diff._direction``)."""
    length = math.hypot(q[0] - p[0], q[1] - p[1])
    if length < JOIN_TOL_MIL:
        return None
    return ((q[0] - p[0]) / length, (q[1] - p[1]) / length)


def _acute_count(ux: float, uy: float, side: int,
                 d_in: Optional[Tuple[float, float]],
                 d_out: Optional[Tuple[float, float]]) -> int:
    """Acute corners the meander's first / last leg makes with what joins the
    straight (``human_diff._BranchStraights._acute`` before any meander was
    applied).  A corner is open when the dot product of the two directions is
    not negative (``_joint_open``)."""
    nx, ny = -uy, ux
    first = (ux + side * nx, uy + side * ny)       # direction of the up-leg at ``a``
    last = (ux - side * nx, uy - side * ny)        # direction of the down-leg into ``b``
    count = 0
    if d_in is not None and d_in[0] * first[0] + d_in[1] * first[1] < -1e-9:
        count += 1
    if d_out is not None and last[0] * d_out[0] + last[1] * d_out[1] < -1e-9:
        count += 1
    return count


def _track_pts(tr: Any) -> Optional[Tuple[int, float, List[Tuple[float, float]]]]:
    """One track as ``(layer, width, pts)`` with the stored vertex order; ``None``
    for a locked track (``human_diff`` skips those)."""
    if getattr(tr, "locked", False):
        return None
    if isinstance(tr, dict):
        li = int(tr["layer"])
        w = _width(tr.get("width", 0.0), 0.0)
        pts = [(float(tr["x0"]), float(tr["y0"])), (float(tr["x1"]), float(tr["y1"]))]
    elif hasattr(tr, "layer"):
        li = int(tr.layer)
        w = _width(getattr(tr, "width", 0.0), 0.0)
        if hasattr(tr, "pts"):
            pts = [(float(p[0]), float(p[1])) for p in tr.pts]
        else:
            pts = [(float(tr.x0), float(tr.y0)), (float(tr.x1), float(tr.y1))]
    else:
        seq = tuple(tr)
        if len(seq) < 5:
            raise ValueError("segment needs at least (layer, x0, y0, x1, y1)")
        li = int(seq[0])
        w = _width(seq[5] if len(seq) >= 6 else 0.0, 0.0)
        pts = [(float(seq[1]), float(seq[2])), (float(seq[3]), float(seq[4]))]
    return li, w, pts


def branch_straights(source: Any, min_straight_mil: float = MIN_STRAIGHT_MIL,
                     layer: Optional[int] = None, *,
                     pads: Any = None) -> List[Dict[str, Any]]:
    """The straights of one branch the way ``human_diff`` (2026-12-19 v2) sees
    them: every sub-segment between two *stored* vertices of the branch's
    tracks — collinear vertices are **not** merged — that is at least
    ``min_straight_mil`` long, locked tracks skipped, in (track, position)
    order.

    With ``pads`` (as for :func:`pair_reserve`) tracks that are pad-escape
    stubs (:func:`is_escape_stub`) are skipped too, however long their
    straights are: ``human_diff`` meanders main lines only.  Without ``pads``
    they are candidates, as before.

    Each entry is ``{'track', 'index', 'layer', 'width', 'a', 'b', 'span',
    'ux', 'uy', 'd_in', 'd_out'}``; ``d_in`` / ``d_out`` are the directions
    of the neighbouring sub-segments (``None`` at the ends of a polyline).
    """
    want = None if layer is None else int(layer)
    centres = pad_centres(pads)
    default_net = str(getattr(source, "net", "") or "")
    out: List[Dict[str, Any]] = []
    for ti, tr in enumerate(_items(source)):
        got = _track_pts(tr)
        if got is None:
            continue
        li, w, pts = got
        if want is not None and li != want:
            continue
        if centres is not None and _polyline_is_escape_stub(
                pts, _track_net(tr, default_net), centres):
            continue
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            span = math.hypot(b[0] - a[0], b[1] - a[1])
            if span < float(min_straight_mil):
                continue
            out.append({"track": ti, "index": i, "layer": li, "width": w,
                        "a": a, "b": b, "span": span,
                        "ux": (b[0] - a[0]) / span, "uy": (b[1] - a[1]) / span,
                        "d_in": _direction(pts[i - 1], a) if i > 0 else None,
                        "d_out": _direction(b, pts[i + 2]) if i + 2 < len(pts) else None})
    return out


# ---------------------------------------------------------------------------
# estimates (human_diff v2)
# ---------------------------------------------------------------------------
def snake_estimate(skew_mil: float, tolerance_mil: float = DEFAULT_TOLERANCE_MIL,
                   straight_len_mil: Optional[float] = None, *,
                   pair_added_mil: float = 0.0) -> Dict[str, Any]:
    """What one straight of the short branch does for the skew in one v2 round.

    ``skew_mil`` is the main-line skew (pad-escape stubs left out, as
    ``apply_human_diff`` judges it) and ``straight_len_mil`` the length of a
    straight of the main line — a stub's straight is never meandered.
    ``pair_added_mil`` is what
    the pair has already been given (0 while routing).  The round's window is
    :func:`_aim`'s; there is no longer a per-round ceiling of
    ``MAX_SWING_MIL + 0.5`` — only the pair cap ``MAX_TOTAL_ADD_MIL``.

    Returned lengths (mil):
      * ``required_add_mil``   — ``max(0, skew - tolerance)``
      * ``capped_add_mil``     — required, capped at what the pair cap leaves
      * ``cap_left_mil``       — ``MAX_TOTAL_ADD_MIL - pair_added_mil``
      * ``min_span_mil``       — shortest straight that tops it up in one
                                meander (:func:`min_span_for_gain`), or ``None``
      * ``add_mil``            — what the meander on this straight adds
      * ``teeth`` / ``swing_mil`` / ``across_mil`` — its shape (``across`` is
                                the swing: the meander never reaches further
                                out than that, whichever side it goes)
      * ``target_mil`` / ``extra_mil`` — the window that produced it
      * ``along_span_mil``    — the straight consumed (all of it)
      * ``along_min_mil``     — minimal straight for this shape, ``2n(s + margin)``
      * ``across_worst_mil``  — widest swing any shape could use on this
                                straight (one-tooth swing cap)
      * ``tunable``           — a meander adding at least ``MIN_ADD_MIL`` fits
      * ``covers_required``   — it tops the skew up on its own (otherwise the
                                rest has to come from another straight)
    ``reason`` is ``within-tolerance``, ``pair-cap``, ``no-candidate-span``,
    ``span-too-short``, ``no-feasible-tooth``, ``falls-short`` or ``ok``.
    """
    tol = max(1.0, float(tolerance_mil))
    required = max(0.0, float(skew_mil) - tol)
    cap_left = MAX_TOTAL_ADD_MIL - float(pair_added_mil)
    out: Dict[str, Any] = {
        "required_add_mil": required,
        "capped_add_mil": min(required, max(0.0, cap_left)),
        "cap_left_mil": cap_left,
        "min_span_mil": min_span_for_gain(required, tol, float(pair_added_mil)),
        "tunable": False,
        "covers_required": False,
        "reason": "",
        "teeth": 0,
        "swing_mil": 0.0,
        "add_mil": 0.0,
        "target_mil": 0.0,
        "extra_mil": 0.0,
        "along_span_mil": 0.0,
        "along_min_mil": 0.0,
        "across_mil": 0.0,
        "across_worst_mil": 0.0,
    }
    if required <= ROUND_EPS:
        out["reason"] = "within-tolerance"
        return out
    if cap_left < MIN_ADD_MIL:
        out["reason"] = "pair-cap"
        return out
    if straight_len_mil is None:
        out["reason"] = "no-candidate-span"
        return out
    L = float(straight_len_mil)
    out["along_span_mil"] = L
    if L < MIN_STRAIGHT_MIL:
        out["reason"] = "span-too-short"
        return out
    out["across_worst_mil"] = max(0.0, min(MAX_SWING_MIL, L / 2.0 - SEG_MARGIN_MIL))
    aim = _aim(required, tol, cap_left, lambda target: _legal_gain(L, target))
    if aim["added_mil"] <= 0.0:
        out["reason"] = "no-feasible-tooth"
        return out
    shape = best_trombone(L, aim["target_mil"])
    assert shape is not None
    out["target_mil"] = aim["target_mil"]
    out["extra_mil"] = aim["extra_mil"]
    out["add_mil"] = shape["add_mil"]
    out["teeth"] = shape["teeth"]
    out["swing_mil"] = shape["swing_mil"]
    out["across_mil"] = shape["swing_mil"]
    out["along_min_mil"] = 2.0 * shape["teeth"] * (shape["swing_mil"] + SEG_MARGIN_MIL)
    out["tunable"] = True
    out["covers_required"] = bool(aim["reached"])
    out["reason"] = "ok" if aim["reached"] else "falls-short"
    return out


def snake_plan(p_length_mil: float, n_length_mil: float,
               tolerance_mil: float = DEFAULT_TOLERANCE_MIL,
               straights: Sequence[Any] = (), *,
               pair_added_mil: float = 0.0, branch: Any = None,
               partner: Any = None, clearance_mil: float = 0.0) -> Dict[str, Any]:
    """Replay ``apply_human_diff`` (2026-12-19 v2) for one pair on its straights.

    ``p_length_mil`` / ``n_length_mil`` are the main-line lengths (pad-escape
    stubs left out: :func:`branch_net_length`) — the skew this replays is the
    v2 ruler's — and ``straights`` must be the short branch's main-line ones
    (:func:`branch_straights` with ``pads``).  A short branch without a main
    line (length 0) has no straight to meander, so the plan is empty however
    long its stubs' straights are.

    Round after round the meander that adds most of what is still missing is
    taken, each time on a straight not used before — all straights of the
    short branch compete, the gain is the same on both sides — until the pair
    is within tolerance, the pair cap ``MAX_TOTAL_ADD_MIL`` is reached, 20
    rounds have passed or nothing is left.  Every meander is assumed legal
    (no obstacles are known while routing), so this is what v2 does on a
    blank board; ``tests/test_human_diffpair_skew.py`` checks that against
    ``apply_human_diff`` itself.

    ``straights`` are :func:`branch_straights` entries of the short branch (or
    plain lengths).  Give ``branch`` (that same source) as well and the side
    each round tries first is worked out the way v2 sees the branch at that
    moment — the legs of the meanders already "applied" are what a later
    straight is joined to (:func:`preferred_side`); ``partner`` is the other
    net of the pair, whose copper may cut a side short.  Without ``branch``
    the stored neighbours are used and never updated.

    Returns ``{'short', 'tolerance_mil', 'required_add_mil', 'rounds',
    'straights_used', 'segments', 'added_mil', 'remaining_mil', 'done',
    'cap_hit', 'cap_left_mil', 'min_span_mil', 'across_max_mil',
    'along_total_mil'}``; each round is ``{'straight', 'span_mil', 'add_mil',
    'teeth', 'swing_mil', 'target_mil', 'extra_mil', 'side', 'label',
    'side_reason', 'capped'}`` with ``side`` +1 (left of the stored direction)
    or -1, and ``capped`` true when the pair cap set that round's window.
    """
    tol = max(1.0, float(tolerance_mil))
    spans = [float(s["span"]) if isinstance(s, dict) else float(s) for s in straights]
    length = {"P": float(p_length_mil), "N": float(n_length_mil)}
    short = "P" if length["P"] < length["N"] else "N"
    required = abs(length["P"] - length["N"]) - tol
    spent = [False] * len(spans)
    rounds: List[Dict[str, Any]] = []
    pair_added = float(pair_added_mil)
    remaining = required
    cap_left = MAX_TOTAL_ADD_MIL - pair_added
    # the branch's pieces (one per stored sub-segment), to splice meanders into
    pieces: Optional[List[List[Optional[Tuple[float, float]]]]] = None
    if branch is not None:
        pieces = []
        for tr in _items(branch):
            tp = _track_pts(tr)
            if tp is None:
                continue
            pts = tp[2]
            pieces.append([_direction(pts[j], pts[j + 1]) for j in range(len(pts) - 1)])
    applied: List[Tuple[int, int, int]] = []     # (track, original index, legs it added)
    p_segs = _norm_segments(partner) if partner is not None else []

    def now_index(st: Dict[str, Any]) -> int:
        ti, i0 = int(st["track"]), int(st["index"])
        return i0 + sum(d for t, j0, d in applied if t == ti and j0 < i0)

    for _round in range(MAX_ROUNDS):
        remaining = abs(length["P"] - length["N"]) - tol
        cap_left = MAX_TOTAL_ADD_MIL - pair_added
        if remaining <= ROUND_EPS or cap_left < MIN_ADD_MIL:
            break
        extra = 0.0
        extra_max = max(0.0, min(CHASE_MAX_MIL, tol - 1.0))
        while True:
            target = min(remaining + 0.5 + extra, cap_left - 0.5)
            gains = [0.0 if spent[k] else _legal_gain(spans[k], target)
                     for k in range(len(spans))]
            top = max(gains) if gains else 0.0
            reached = top > 0.0 and top >= remaining - ROUND_EPS
            widest = (extra >= extra_max - ROUND_EPS
                      or remaining + 0.5 + extra >= cap_left - 0.5)
            if reached or widest:
                break
            extra = min(extra + 1.0, extra_max)
        pick = None
        for k, g in enumerate(gains):
            # v2 order: gain (rounded to 1e-6) first, then track order and position
            if g > 0.0 and (pick is None or round(g, 6) > round(gains[pick], 6)):
                pick = k
        if pick is None:
            break
        shape = best_trombone(spans[pick], target)
        st = straights[pick] if isinstance(straights[pick], dict) else None
        d_in: Any = _UNSET
        d_out: Any = _UNSET
        if st is not None and pieces is not None:
            row = pieces[int(st["track"])]
            i = now_index(st)
            d_in = row[i - 1] if i > 0 else None
            d_out = row[i + 1] if i + 1 < len(row) else None
        if st is not None:
            pref = preferred_side(st, p_segs, clearance_mil, target_add=target,
                                  d_in=d_in, d_out=d_out)
        else:
            pref = {"side": SIDE_LEFT, "label": "left", "reason": "no-geometry"}
        rounds.append({"straight": pick, "span_mil": spans[pick],
                       "add_mil": gains[pick], "teeth": shape["teeth"],
                       "swing_mil": shape["swing_mil"], "target_mil": target,
                       "extra_mil": extra, "side": pref["side"], "label": pref["label"],
                       "side_reason": pref["reason"],
                       "capped": bool(remaining + 0.5 + extra >= cap_left - 0.5)})
        spent[pick] = True
        length[short] = length[short] + gains[pick]
        pair_added += gains[pick]
        if st is not None and pieces is not None:
            # splice the meander in: its legs are what the next straight is joined to
            ux, uy = float(st["ux"]), float(st["uy"])
            nx, ny = -uy, ux
            sd = pref["side"]
            up = (ux + sd * nx, uy + sd * ny)
            down = (ux - sd * nx, uy - sd * ny)
            plateau = ((ux, uy) if spans[pick] / shape["teeth"] - 2.0 * shape["swing_mil"]
                       >= JOIN_TOL_MIL else None)
            row = pieces[int(st["track"])]
            row[now_index(st):now_index(st) + 1] = [up, plateau, down] * shape["teeth"]
            applied.append((int(st["track"]), int(st["index"]), 3 * shape["teeth"] - 1))
    used = [r["straight"] for r in rounds]
    return {
        "short": short,
        "tolerance_mil": tol,
        "required_add_mil": max(0.0, required),
        "rounds": rounds,
        "straights_used": used,
        "segments": len(rounds),
        "added_mil": pair_added - float(pair_added_mil),
        "remaining_mil": max(0.0, remaining),
        "done": bool(remaining <= ROUND_EPS),
        # the pair cap set the window of a round and the skew is still not closed
        "cap_hit": bool(remaining > ROUND_EPS and any(r["capped"] for r in rounds)),
        "cap_left_mil": cap_left,
        "min_span_mil": min_span_for_gain(max(0.0, required), tol, float(pair_added_mil)),
        "across_max_mil": max([r["swing_mil"] for r in rounds], default=0.0),
        "along_total_mil": float(sum(r["span_mil"] for r in rounds)),
    }


def reserve_straights(plan: Dict[str, Any], max_segments: int = 2) -> List[int]:
    """Straights (indices into the branch's straight list) the reserve band
    should cover: the ones the plan meanders first, at most ``max_segments``.
    One straight usually tops the skew up; two is the estimate when it cannot
    (each is meandered whole, so each needs its own band)."""
    return [int(k) for k in plan.get("straights_used", ())[:max(0, int(max_segments))]]


_UNSET = object()


def preferred_side(straight: Dict[str, Any], partner: Any = (),
                   clearance_mil: float = 0.0, *, target_add: Optional[float] = None,
                   d_in: Any = _UNSET, d_out: Any = _UNSET) -> Dict[str, Any]:
    """Which side ``human_diff`` (v2) tries first on ``straight``.

    ``_preferred``'s order, as far as the partner's copper tells: the side
    that can add more for this round's ``target_add`` (the partner's copper
    within a full swing cuts the swing a meander on that side may use), then
    the side without an acute corner, then the roomier one, and left on a tie.
    Room to *other* nets is not known while routing, so a room tie is assumed;
    pass a free-cell map to :func:`pair_reserve` to decide those by free cells
    instead.

    ``d_in`` / ``d_out`` override the directions of the neighbouring pieces
    (``None`` = none): :func:`snake_plan` passes the legs of the meanders it
    has already "applied", as v2 sees them once they are spliced in.

    Returns ``{'side' (+1 / -1), 'label', 'reason', 'acute_left',
    'acute_right', 'gain_left', 'gain_right'}``.
    """
    layer, w = int(straight["layer"]), float(straight["width"])
    ax, ay = straight["a"]
    bx, by = straight["b"]
    seg6 = (layer, float(ax), float(ay), float(bx), float(by), w)
    cap = {SIDE_LEFT: MAX_SWING_MIL, SIDE_RIGHT: MAX_SWING_MIL}
    # how far a meander's centreline may swing before its copper (plus the
    # clearance) touches the partner's copper on that side
    for o_min, o_max, _len, pw in _partner_pieces(seg6, _norm_segments(partner)):
        if o_max > _EPS:
            cap[SIDE_LEFT] = min(cap[SIDE_LEFT], o_min - 0.5 * pw - 0.5 * w - float(clearance_mil))
        if o_min < -_EPS:
            cap[SIDE_RIGHT] = min(cap[SIDE_RIGHT], -o_max - 0.5 * pw - 0.5 * w - float(clearance_mil))
    goal = MAX_TOTAL_ADD_MIL if target_add is None else float(target_add)
    gain = {side: _legal_gain(float(straight["span"]), goal, cap[side])
            for side in (SIDE_LEFT, SIDE_RIGHT)}
    d_in = straight.get("d_in") if d_in is _UNSET else d_in
    d_out = straight.get("d_out") if d_out is _UNSET else d_out
    acute = {side: _acute_count(straight["ux"], straight["uy"], side, d_in, d_out)
             for side in (SIDE_LEFT, SIDE_RIGHT)}
    if gain[SIDE_LEFT] > gain[SIDE_RIGHT] + 1e-6:
        side, reason = SIDE_LEFT, "more-gain"
    elif gain[SIDE_RIGHT] > gain[SIDE_LEFT] + 1e-6:
        side, reason = SIDE_RIGHT, "more-gain"
    elif acute[SIDE_LEFT] != acute[SIDE_RIGHT]:
        side = SIDE_LEFT if acute[SIDE_LEFT] < acute[SIDE_RIGHT] else SIDE_RIGHT
        reason = "fewer-acute-corners"
    else:
        side, reason = SIDE_LEFT, "left-on-a-tie"
    return {"side": side, "label": "left" if side > 0 else "right", "reason": reason,
            "acute_left": acute[SIDE_LEFT], "acute_right": acute[SIDE_RIGHT],
            "gain_left": gain[SIDE_LEFT], "gain_right": gain[SIDE_RIGHT]}


def _partner_pieces(span: Sequence[float], partner: Sequence[Seg6]
                    ) -> List[Tuple[float, float, float, float]]:
    """Where ``partner`` copper lies relative to ``span``.

    Span coordinates: ``t`` along the span's stored direction (``0..L``) and
    ``o`` across it, positive towards the span's left normal ``(-uy, ux)``.
    Every partner piece on the span's layer is clipped to ``t`` in ``[0, L]``
    (exact for straight pieces — no sampling, so a short run lying entirely
    inside a long partner is still seen) and reported as ``(o_min, o_max,
    length_inside, width)``.
    """
    layer, x0, y0, x1, y1 = span[0], span[1], span[2], span[3], span[4]
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy, ux
    out: List[Tuple[float, float, float, float]] = []
    for o in partner:
        if o[0] != layer:
            continue
        ta = (o[1] - x0) * ux + (o[2] - y0) * uy
        tb = (o[3] - x0) * ux + (o[4] - y0) * uy
        oa = (o[1] - x0) * nx + (o[2] - y0) * ny
        ob = (o[3] - x0) * nx + (o[4] - y0) * ny
        dt = tb - ta
        if abs(dt) <= _EPS:
            if ta < -_EPS or ta > L + _EPS:
                continue
            lo, hi = 0.0, 1.0
        else:
            s0, s1 = (0.0 - ta) / dt, (L - ta) / dt
            lo, hi = max(0.0, min(s0, s1)), min(1.0, max(s0, s1))
            if hi < lo:
                continue
        o_lo, o_hi = oa + lo * (ob - oa), oa + hi * (ob - oa)
        full = math.hypot(o[3] - o[1], o[4] - o[2])
        out.append((min(o_lo, o_hi), max(o_lo, o_hi), (hi - lo) * full, o[5]))
    return out


def _side_balance(pieces: Sequence[Tuple[float, float, float, float]]) -> float:
    """How much partner copper lies left of the span minus right of it
    (lateral reach times length): positive → partner on the left, negative →
    on the right, ~0 → no evidence."""
    left = sum(max(0.0, p[1]) * p[2] for p in pieces)
    right = sum(max(0.0, -p[0]) * p[2] for p in pieces)
    return left - right


def _auto_side(p_segs: Sequence[Seg6], n_segs: Sequence[Seg6]) -> Tuple[str, str]:
    """Outer side = the side of P's travel direction where N is NOT.

    Left normal of a segment direction ``u`` is ``(-uy, ux)``.  The balance of
    N's copper relative to P's segments decides: N on the left → outer side is
    ``'right'``; N on the right (or no usable evidence) → outer side is
    ``'left'``.
    """
    total = sum(_side_balance(_partner_pieces(sp, n_segs)) for sp in p_segs)
    if total > _EPS:
        return "right", "opposite-to-N"
    if total < -_EPS:
        return "left", "opposite-to-N"
    return "left", "default-left"


def reserve_band(p_segments: Any, n_segments: Any, along_mil: float, pitch: float, *,
                 side: Optional[str] = None,
                 meander_net: str = "both", band_width_mil: float = RESERVE_BAND_WIDTH_MIL,
                 clearance_mil: float = 0.0, mult: float = RESERVE_MULT,
                 min_straight_mil: float = MIN_STRAIGHT_MIL,
                 p_net: str = "", n_net: str = "",
                 straights: Optional[Sequence[Any]] = None,
                 origin: Tuple[float, float] = (0.0, 0.0),
                 bounds: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """Soft reserve band beside the finished pair (multiplier ``mult`` = 3).

    Geometry rules (all deterministic):
      * ``side`` is relative to each straight's own stored direction (left
        normal ``(-uy, ux)``): ``'left'`` / ``'right'`` are explicit;
        ``None`` (default) takes, **per straight**, the side on which the
        partner net's copper does *not* lie, i.e. the outer side of the pair,
        even when P and N were routed in opposite directions; ``'flip'`` is
        the exact opposite of the automatic choice (the far side of the
        partner).  The pair-level label in ``out['side']`` is the automatic
        side measured on P's copper (see :func:`_auto_side`).
      * ``straights`` pins down what to cover, straight by straight — this is
        how :func:`pair_reserve` follows ``human_diff`` (v2): a list of
        ``(track_index, sub_index, side)`` into the ``meander_net`` branch
        (``'P'`` or ``'N'``), in that order, each used whole, each on the
        given side (``+1`` left of the stored direction, ``-1`` right, or
        ``None`` for the automatic rule); every one of them whole — the
        ``along_mil`` budget does not apply.  Without it the candidates are
        all of the pair's straights (P and/or N, per ``meander_net``), longest
        first (ties broken by geometry, never by input order), and the
        ``along_mil`` budget is applied **per layer** and consumed greedily: a
        straight shorter than the remaining budget is used whole, a longer
        one is used centred on the straight.
      * A straight is what ``human_diff`` (v2) meanders: one sub-segment
        between two stored vertices, at least ``min_straight_mil`` long
        (collinear vertices are not merged — :func:`branch_straights`).
      * The band's inner edge sits ``0.5 * width + clearance_mil`` from the
        straight's centreline.  When the partner net's copper reaches the
        chosen side of that straight (its pieces are clipped exactly to the
        straight's along range, no sampling), the inner edge is pushed out to
        ``farthest reach of the partner there + 0.5 * partner_width +
        clearance_mil``, so the band never overlaps the pair and its *outer*
        edge lands ``band_width_mil`` beyond the pair's outer copper.
      * Band cells are those whose centre satisfies ``t0 <= t <= t0 + used``
        along the straight and ``inner <= o <= inner + band_width_mil``
        across it (inclusive, 1e-9 tolerance).  Layers never mix.

    Returns ``{'band'/'ring': {layer: (ys, xs)}, 'mult'/'mult_ring',
    'mult_other' (1.0), 'side', 'side_reason', 'along_mil', 'band_width_mil',
    'spans', 'picked', 'skipped', 'owner_nets', 'meander_net', 'pitch'}``.
    ``ring`` is the same dict object as ``band``, so the result can be pushed
    through the same overlay code path as :func:`shadow_field`; ``picked`` is
    ``[(tag, track_index, sub_index, side), ...]`` for the straights covered.
    """
    pitch = float(pitch)
    if not (pitch > 0.0):
        raise ValueError("pitch must be > 0")
    if side is not None and side not in ("left", "right", "flip"):
        raise ValueError("side must be 'left', 'right', 'flip' or None")
    if meander_net not in ("P", "N", "both"):
        raise ValueError("meander_net must be 'P', 'N' or 'both'")
    if straights is not None and meander_net == "both":
        raise ValueError("straights needs meander_net='P' or 'N' (the branch that meanders)")
    if not p_net and not isinstance(p_segments, dict) and hasattr(p_segments, "net"):
        p_net = str(getattr(p_segments, "net"))
    if not n_net and not isinstance(n_segments, dict) and hasattr(n_segments, "net"):
        n_net = str(getattr(n_segments, "net"))
    p_segs, n_segs = copper_segments(p_segments), copper_segments(n_segments)
    band_w = float(band_width_mil)
    band: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    out: Dict[str, Any] = {
        "band": band, "ring": band, "mult": float(mult), "mult_ring": float(mult),
        "mult_other": 1.0, "side": side or "", "side_reason": "",
        "along_mil": 0.0, "band_width_mil": band_w, "spans": [], "picked": [], "skipped": [],
        "owner_nets": tuple(n for n in (p_net, n_net) if n),
        "meander_net": meander_net, "pitch": pitch,
    }
    if not p_segs and not n_segs:
        out["side"], out["side_reason"] = (side or "left"), "no-copper"
        return out
    if side is None:
        auto, why = _auto_side(p_segs, n_segs)
        out["side"], out["side_reason"] = auto, why
    else:
        out["side"], out["side_reason"] = side, "explicit"
    if (straights is None and float(along_mil) <= 0.0) or band_w <= 0.0:
        return out

    if side == "flip":
        # a straight without evidence takes the automatic default, then flipped below
        auto, _why = _auto_side(p_segs, n_segs)
        default_sign = 1.0 if auto == "left" else -1.0
    else:
        default_sign = 1.0 if out["side"] == "left" else -1.0
    # (straight, partner segments, tag) — the tag keeps P / N identity even when
    # P and N hold an identical straight.
    cand: List[Tuple[Dict[str, Any], List[Seg6], str]] = []
    if meander_net in ("P", "both"):
        cand.extend((c, n_segs, "P") for c in branch_straights(p_segments, min_straight_mil))
    if meander_net in ("N", "both"):
        cand.extend((c, p_segs, "N") for c in branch_straights(n_segments, min_straight_mil))
    seen = set()
    uniq: List[Tuple[Dict[str, Any], List[Seg6], str]] = []
    for c in cand:
        r = c[0]
        (ax, ay), (bx, by) = r["a"], r["b"]
        key = (c[2], r["layer"], round(min(ax, bx), 6), round(min(ay, by), 6),
               round(max(ax, bx), 6), round(max(ay, by), 6))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    fixed: Dict[Tuple[int, int], int] = {}
    if straights is not None:
        order: Dict[Tuple[int, int], int] = {}
        for pos, item in enumerate(straights):
            key = (int(item[0]), int(item[1]))
            order.setdefault(key, pos)
            if len(item) > 2 and item[2] is not None:
                fixed[key] = int(item[2])
        uniq = [c for c in uniq if (c[0]["track"], c[0]["index"]) in order]
        uniq.sort(key=lambda c: order[(c[0]["track"], c[0]["index"])])
    else:
        uniq.sort(key=lambda c: (-round(c[0]["span"], 6), c[0]["layer"],
                                 min(c[0]["a"][0], c[0]["b"][0]),
                                 min(c[0]["a"][1], c[0]["b"][1]),
                                 max(c[0]["a"][0], c[0]["b"][0]),
                                 max(c[0]["a"][1], c[0]["b"][1]), c[2],
                                 c[0]["a"][0], c[0]["a"][1]))
    if not uniq:
        return out
    all_segs = p_segs + n_segs
    span_x = (max(max(s[1], s[3]) for s in all_segs) - min(min(s[1], s[3]) for s in all_segs))
    span_y = (max(max(s[2], s[4]) for s in all_segs) - min(min(s[2], s[4]) for s in all_segs))
    grid = _resolve_grid(all_segs, pitch, origin, bounds,
                         band_w + float(clearance_mil) + math.hypot(span_x, span_y) + 1.0)
    remaining_by_layer: Dict[int, float] = {}
    per_layer: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for st, partner, tag in uniq:
        layer, w, L = st["layer"], st["width"], st["span"]
        (x0, y0), (x1, y1) = st["a"], st["b"]
        if straights is not None:
            used = L                         # pinned down: every straight whole, no budget
        else:
            remaining = remaining_by_layer.get(layer, float(along_mil))
            if remaining <= _EPS:
                continue
            used = min(L, remaining)
            remaining_by_layer[layer] = remaining - used
        ux, uy = st["ux"], st["uy"]
        pieces = _partner_pieces((layer, x0, y0, x1, y1, w), partner)
        tot = _side_balance(pieces)
        forced = fixed.get((st["track"], st["index"]))
        if forced is not None:               # the side human_diff tries first here
            sign = float(forced)
        elif side in ("left", "right"):
            sign = 1.0 if side == "left" else -1.0
        elif tot > _EPS:
            sign = -1.0                       # partner on the left -> right
        elif tot < -_EPS:
            sign = 1.0                        # partner on the right -> left
        else:
            sign = default_sign
        if side == "flip":
            sign = -sign
        span_side = "left" if sign > 0.0 else "right"
        nx_v, ny_v = -uy * sign, ux * sign
        inner = 0.5 * w + float(clearance_mil)
        # partner copper on the chosen side: how far out it reaches there
        reach, reach_w = 0.0, 0.0
        for o_min, o_max, _len, pw in pieces:
            r = o_max if sign > 0.0 else -o_min
            if r > reach:
                reach, reach_w = r, pw
        if reach > _EPS:
            inner = max(inner, reach + 0.5 * reach_w + float(clearance_mil))
        outer = inner + band_w
        t0 = 0.5 * (L - used)
        pad = outer
        cx0, cy0 = x0 + ux * t0, y0 + uy * t0
        cx1, cy1 = x0 + ux * (t0 + used), y0 + uy * (t0 + used)

        def test(rx: np.ndarray, ry: np.ndarray, x0: float = x0, y0: float = y0,
                 ux: float = ux, uy: float = uy, nx_v: float = nx_v,
                 ny_v: float = ny_v, t0: float = t0, used: float = used,
                 inner: float = inner, outer: float = outer) -> np.ndarray:
            ax = rx - x0
            ay = ry - y0
            t = ax * ux + ay * uy
            o = ax * nx_v + ay * ny_v
            return ((t >= t0 - _EPS) & (t <= t0 + used + _EPS)
                    & (o >= inner - _EPS) & (o <= outer + _EPS))

        parts = _cells(grid, min(cx0, cx1) - pad, max(cx0, cx1) + pad,
                       min(cy0, cy1) - pad, max(cy0, cy1) + pad, test)
        if parts:
            per_layer.setdefault(layer, []).extend(parts)
        out["spans"].append((layer, x0, y0, x1, y1, used, inner, outer, tag, span_side))
        out["picked"].append((tag, st["track"], st["index"], int(sign)))
        out["along_mil"] += used
    for layer in sorted(per_layer):
        band[layer] = _dedup(per_layer[layer], grid[3])
    return out


def _count_free(band: Dict[int, Tuple[np.ndarray, np.ndarray]], free: Any) -> int:
    if free is None:
        return 0
    total = 0
    for layer in sorted(band):
        ys, xs = band[layer]
        if isinstance(free, dict):
            arr = free.get(layer)
        else:
            arr = free
        if arr is None:
            continue
        arr = np.asarray(arr)
        ok = (ys < arr.shape[0]) & (xs < arr.shape[1])
        if not bool(ok.any()):
            continue
        total += int(np.count_nonzero(arr[ys[ok], xs[ok]]))
    return total


def choose_side(p_segments: Any, n_segments: Any, along_mil: float, pitch: float,
                free: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """Pick the band side with more free cells; ties go to the outer side.

    The two candidates are the automatic outer side (``side=None``) and its
    exact opposite (``side='flip'``), so the comparison stays valid even when
    P and N were routed in opposite directions.  ``free`` is optional and may
    be a 2-D bool array ``(ny, nx)`` (True = free, used for every layer) or
    ``{layer: 2-D bool array}``.  With ``free=None`` both sides score 0 and the
    outer side wins.

    Returns ``{'side', 'reason', 'free_outer', 'free_inner', 'band'}`` where
    ``side`` is ``'outer'`` or ``'inner'`` and ``band`` is the chosen
    :func:`reserve_band` result.
    """
    kwargs.pop("side", None)
    outer = reserve_band(p_segments, n_segments, along_mil, pitch, side=None, **kwargs)
    inner = reserve_band(p_segments, n_segments, along_mil, pitch, side="flip", **kwargs)
    fo = _count_free(outer["band"], free)
    fi = _count_free(inner["band"], free)
    if fi > fo:
        side, reason = "inner", "more-free-cells"
    else:
        side, reason = "outer", "tie-outer-side" if fi == fo else "more-free-cells"
    return {"side": side, "reason": reason, "free_outer": fo, "free_inner": fi,
            "band": inner if side == "inner" else outer}


def band_applies(band: Dict[str, Any], net: str) -> bool:
    """True when ``net`` must pay the reserve multiplier.

    The band only taxes tasks that do NOT belong to the pair: a net listed in
    ``band['owner_nets']`` (P or N of this pair) is exempt, so the pair can be
    ripped up and re-routed under its own band.
    """
    if not band or not net:
        return False
    return net not in tuple(band.get("owner_nets", ()))


def pair_reserve(p: Any, n: Any, pitch: float, *,
                 tolerance_mil: Optional[float] = None, per_net: Any = None,
                 free: Any = None, max_segments: int = 2,
                 band_width_mil: float = RESERVE_BAND_WIDTH_MIL,
                 clearance_mil: float = 0.0,
                 origin: Tuple[float, float] = (0.0, 0.0),
                 bounds: Optional[Tuple[int, int]] = None,
                 pads: Any = None) -> Dict[str, Any]:
    """The whole "P/N 布完后" step for ``human_diff`` (v2): skew → plan → band.

    ``p`` / ``n`` are the two routed tasks (or their tracks).  ``tolerance_mil``
    defaults to :func:`pair_tolerance` looked up in ``per_net``.

    ``pads`` (2026-12-19) is what tells a pad-escape stub from a main line:
    the board (``.pads``), its pads, ``(net, x, y)`` tuples, or ``None``.  The
    skew is then the v2 ruler's — :func:`branch_net_length`, stubs left out —
    and only a pair whose *main-line* skew is over its tolerance gets a plan
    and a band: a pair that is within tolerance on its main lines and out of
    it on the total length (the whole difference in pad escapes) gets none.
    Without ``pads`` no track is a stub and the total lengths decide, as
    before that date.

    1. :func:`snake_plan` replays v2 on the short branch's main-line
       straights: which straights it meanders, in what order, adding what, and
       on which side.
    2. The band covers the first ``max_segments`` (default 2) of those
       straights, **each whole** — v2 replaces the entire straight it
       meanders, so a band that covered only part of it would leave the
       straight unusable.  One straight tops the skew up when it is at least
       ``plan['min_span_mil']`` long; two is the estimate when one cannot.
       This is the along-track length of the band: the sum of those straights.
    3. Each straight's band goes on the side v2 tries first there: the side
       that can add more, else the one without an acute corner, else left on
       a tie.  With a ``free`` map the side is switched when the other one has
       more free cells — a meander on a blocked side is not legal and v2 then
       takes the other side.

    Returns ``{'skew', 'plan', 'meander', 'band', 'reason'}``; ``band`` is
    ``None`` when nothing should be reserved.  ``skew`` is :func:`pair_skew`'s
    (main-line skew, with the total-length numbers next to it).  ``reason``
    is ``missing-branch``, ``within-tolerance``, ``no-straight`` (nothing
    ≥ 8 mil between two stored vertices on the short branch), ``no-main-straight``
    (the short branch's straights are all on pad-escape stubs, so there is
    nothing on its main line to meander; only with ``pads``),
    ``no-feasible-straight``, ``pair-cap``, ``no-band-cells`` or ``ok``.
    """
    p_net = str(getattr(p, "net", "") or "")
    n_net = str(getattr(n, "net", "") or "")
    if tolerance_mil is None:
        tolerance_mil = pair_tolerance(per_net, p_net, n_net)
    lp, ln = branch_length(p), branch_length(n)                  # every track
    centres = pad_centres(pads)
    mp, mn = branch_net_length(p, centres), branch_net_length(n, centres)   # what the skew counts
    skew = pair_skew(mp, mn, tolerance_mil, p_total_mil=lp, n_total_mil=ln)
    out: Dict[str, Any] = {"skew": skew, "plan": None, "meander": None,
                           "band": None, "reason": ""}
    if not skew["valid"]:
        out["reason"] = "missing-branch"
        return out
    if not skew["needs_tuning"]:
        out["reason"] = "within-tolerance"
        return out
    short_src, partner_src = (p, n) if skew["short"] == "P" else (n, p)
    strs = branch_straights(short_src, pads=centres)     # main-line straights only
    plan = snake_plan(mp, mn, skew["tolerance_mil"], strs, branch=short_src,
                      partner=partner_src, clearance_mil=clearance_mil)
    out["plan"] = plan
    if not strs:
        # With pads: the branch does have straights of 8 mil and more, every
        # one of them on a pad-escape stub.  Nothing on its main line to meander.
        out["reason"] = ("no-main-straight" if centres is not None and branch_straights(short_src)
                         else "no-straight")
        return out
    if not plan["rounds"]:
        out["reason"] = "pair-cap" if plan["cap_left_mil"] < MIN_ADD_MIL else "no-feasible-straight"
        return out
    kw: Dict[str, Any] = dict(band_width_mil=band_width_mil, clearance_mil=clearance_mil,
                              p_net=p_net, n_net=n_net, origin=origin, bounds=bounds)
    choices: List[Dict[str, Any]] = []
    for rnd in plan["rounds"][:max(0, int(max_segments))]:
        st = strs[rnd["straight"]]
        choice = {"straight": rnd["straight"], "track": st["track"], "index": st["index"],
                  "span_mil": st["span"], "layer": st["layer"],
                  "side": rnd["side"], "label": rnd["label"], "reason": rnd["side_reason"]}
        if free is not None:
            # v2 drops to the other side when the first one's meander is not
            # legal (it then adds less): take that as "clearly fewer free cells"
            counts = {}
            for s in (SIDE_LEFT, SIDE_RIGHT):
                trial = reserve_band(p, n, st["span"], pitch, meander_net=skew["short"],
                                     straights=[(st["track"], st["index"], s)], **kw)
                counts[s] = _count_free(trial["band"], free)
            choice["free_left"], choice["free_right"] = counts[SIDE_LEFT], counts[SIDE_RIGHT]
            other = SIDE_RIGHT if rnd["side"] == SIDE_LEFT else SIDE_LEFT
            if counts[other] > counts[rnd["side"]]:
                choice.update(side=other, label="right" if other < 0 else "left",
                              reason="more-free-cells")
        choices.append(choice)
    out["meander"] = {"straights": choices, "segments": len(choices),
                      "more_segments": plan["segments"] - len(choices)}
    along = sum(c["span_mil"] for c in choices)
    band = reserve_band(p, n, along, pitch, meander_net=skew["short"],
                        straights=[(c["track"], c["index"], c["side"]) for c in choices], **kw)
    out["band"] = band
    out["reason"] = "ok" if band["band"] else "no-band-cells"
    return out


# ---------------------------------------------------------------------------
# reference bookkeeping for the two overlays (array-agnostic, CPU-testable)
# ---------------------------------------------------------------------------
class TaskMultOverlay:
    """Undo bookkeeping for the per-task cost overlays the hooks need.

    It only indexes the arrays it is given, so the integration worker can hand
    it the engine's grids (NumPy or CuPy — both support ``plane[ys, xs]``):

    * ``mult`` — ``(nl, ny, nx)`` float grid, all 1.0 at rest.  The effective
      per-cell multiplier is ``mult[cell] * other``; :meth:`push_field` writes
      the ring cells and :meth:`pop_field` restores exactly the values it
      overwrote, so fields must be popped in reverse order (they are: one task
      is routed at a time).  ``other`` is the product of the active
      ``mult_other`` values (1.3 while N is routed under a shadow field).
    * ``reserve_cnt`` — ``(nl, ny, nx)`` int16 grid, all 0 at rest.  A band
      adds 1 to its cells and removing it subtracts 1, so bands may be
      removed in **any** order and overlapping bands are counted, not
      multiplied.  A cell pays ``reserve_mult`` while its count is positive.

    The kernel side this mirrors is written up in the report (§1.5).
    """

    def __init__(self, mult: Any, reserve_cnt: Any = None,
                 reserve_mult: float = RESERVE_MULT) -> None:
        self.mult = mult
        self.reserve_cnt = reserve_cnt
        self.reserve_mult = float(reserve_mult)
        self.other = 1.0
        self._stack: List[Dict[str, Any]] = []

    # -- fields: strict LIFO -------------------------------------------------
    def push_field(self, field: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        ring = (field or {}).get("ring") or {}
        mult_ring = float((field or {}).get("mult_ring", 1.0))
        mult_other = float((field or {}).get("mult_other", 1.0))
        if not (mult_other > 0.0) or not (mult_ring > 0.0):
            raise ValueError("mult_ring and mult_other must be > 0")
        rec: Dict[str, Any] = {"other": self.other, "cells": []}
        cells: List[Tuple[int, Any, Any, Any]] = rec["cells"]
        for layer in sorted(ring):
            ys, xs = ring[layer]
            if len(ys) == 0:
                continue
            li = int(layer)
            cells.append((li, ys, xs, self.mult[li][ys, xs].copy()))
        ratio = mult_ring / mult_other
        for li, ys, xs, saved in cells:
            self.mult[li][ys, xs] = saved * ratio
        self.other = self.other * mult_other
        self._stack.append(rec)
        return rec

    def pop_field(self, rec: Optional[Dict[str, Any]] = None) -> None:
        if rec is not None and (not self._stack or self._stack[-1] is not rec):
            raise ValueError("fields must be popped in reverse order (LIFO)")
        rec = self._stack.pop()
        for li, ys, xs, saved in reversed(rec["cells"]):
            self.mult[li][ys, xs] = saved
        self.other = rec["other"]

    @contextmanager
    def field(self, field: Optional[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
        """``with ov.field(f): route(N)`` — popped even when routing raises."""
        rec = self.push_field(field)
        try:
            yield rec
        finally:
            self.pop_field(rec)

    # -- bands: counting, any order -----------------------------------------
    def _cnt(self) -> Any:
        if self.reserve_cnt is None:
            raise ValueError("no reserve_cnt grid was given")
        return self.reserve_cnt

    def push_band(self, band: Optional[Dict[str, Any]]) -> Tuple[Tuple[int, Any, Any], ...]:
        cells = (band or {}).get("ring") or (band or {}).get("band") or {}
        cnt = self._cnt()
        tok: List[Tuple[int, Any, Any]] = []
        for layer in sorted(cells):
            ys, xs = cells[layer]
            if len(ys) == 0:
                continue
            li = int(layer)
            cnt[li][ys, xs] += 1
            tok.append((li, ys, xs))
        return tuple(tok)

    def pop_band(self, tok: Sequence[Tuple[int, Any, Any]]) -> None:
        cnt = self._cnt()
        for li, ys, xs in tok:
            cnt[li][ys, xs] -= 1

    def clear_bands(self) -> None:
        """Drop every band at once (end of the routing stage)."""
        self._cnt()[:] = 0


# ---------------------------------------------------------------------------
# entry points (switch-checked; return None when the switch is off)
# ---------------------------------------------------------------------------
def entry_shadow_field(*args: Any, **kwargs: Any) -> Optional[Dict[str, Any]]:
    """Entry point for :func:`shadow_field`.  ``None`` when the switch is off
    (arguments are not inspected and nothing is computed)."""
    if not enabled():
        return None
    return shadow_field(*args, **kwargs)


def entry_reserve_band(*args: Any, **kwargs: Any) -> Optional[Dict[str, Any]]:
    """Entry point for :func:`reserve_band`.  ``None`` when the switch is off."""
    if not enabled():
        return None
    return reserve_band(*args, **kwargs)


def entry_choose_side(*args: Any, **kwargs: Any) -> Optional[Dict[str, Any]]:
    """Entry point for :func:`choose_side`.  ``None`` when the switch is off."""
    if not enabled():
        return None
    return choose_side(*args, **kwargs)


def entry_pair_reserve(*args: Any, **kwargs: Any) -> Optional[Dict[str, Any]]:
    """Entry point for :func:`pair_reserve`.  ``None`` when the switch is off
    (the two tasks are not read at all).  Pass the board as ``pads=board``
    for the v2 ruler's skew rule (pad-escape stubs left out); without it the
    total lengths decide."""
    if not enabled():
        return None
    return pair_reserve(*args, **kwargs)
