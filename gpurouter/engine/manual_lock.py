"""Keep-Manual-Routes (人机协同锁线) helper module.

Supports:
- Extracting pre-routed manual tracks/vias and locked nets from a ``BoardIR``,
  EasyEDA JSON snapshot dict (``pre_routed_tracks``, ``pre_routed_vias``,
  ``locked_nets``), or Specctra ``.dsn`` ``(wiring ...)`` section.
- Registering manual tracks/vias into ``board.fixed_tracks`` / ``board.fixed_vias``
  so ``ExactStaticField``, PathFinder, post-smoothing, and ExactDRC all enforce
  them as hard clearance obstacles (zero collisions with auto-routed traces).
- Computing which pad pairs / nets are already electrically connected by manual
  copper so PathFinder skips re-routing already-completed connections.
- Verifying byte-for-geometry preservation of manual tracks & vias in the
  exported ``.ses`` / ``RouteResult``.
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from shapely.geometry import LineString, Point

from ..core.ir import BoardIR, Pad, RouteResult, TrackSeg, ViaInst


@dataclass
class ManualLockSummary:
    """Summary of manual copper locked for collaborative routing."""

    locked_track_count: int = 0
    locked_via_count: int = 0
    locked_nets: List[str] = field(default_factory=list)
    fully_connected_nets: List[str] = field(default_factory=list)
    covered_pairs_count: int = 0
    source: str = "board_fixed"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "locked_track_count": self.locked_track_count,
            "locked_via_count": self.locked_via_count,
            "locked_nets": list(self.locked_nets),
            "fully_connected_nets": list(self.fully_connected_nets),
            "covered_pairs_count": self.covered_pairs_count,
            "source": self.source,
        }


def _track_sig(seg: TrackSeg) -> Tuple:
    pts = tuple((round(float(x), 3), round(float(y), 3)) for x, y in seg.pts)
    rev = tuple(reversed(pts))
    canon = pts if pts <= rev else rev
    return (str(seg.net), int(seg.layer), round(float(seg.width), 3), canon)


def _via_sig(v: ViaInst) -> Tuple:
    return (
        str(v.net),
        round(float(v.x), 3),
        round(float(v.y), 3),
        round(float(v.diameter), 3),
        round(float(v.drill), 3),
        int(v.start_layer),
        int(v.end_layer),
    )


def _coerce_track(item: Any, default_width: float = 8.0) -> Optional[TrackSeg]:
    if isinstance(item, TrackSeg):
        return TrackSeg(
            net=str(item.net or ""),
            layer=int(item.layer),
            pts=tuple((float(p[0]), float(p[1])) for p in item.pts),
            width=float(item.width or default_width),
            locked=True,
            source_tag="fixed",
        )
    if isinstance(item, Mapping):
        raw_pts = item.get("pts")
        if not raw_pts and all(k in item for k in ("startX", "startY", "endX", "endY")):
            raw_pts = [(item["startX"], item["startY"]), (item["endX"], item["endY"])]
        if not raw_pts or len(raw_pts) < 2:
            return None
        pts = tuple((float(p[0]), float(p[1])) for p in raw_pts)
        width = float(item.get("width") or item.get("lineWidth") or default_width)
        return TrackSeg(
            net=str(item.get("net") or ""),
            layer=int(item.get("layer", 0)),
            pts=pts,
            width=width,
            locked=True,
            source_tag="fixed",
        )
    return None


def _coerce_via(item: Any, default_dia: float = 24.0, default_drill: float = 12.0, num_layers: int = 2) -> Optional[ViaInst]:
    if isinstance(item, ViaInst):
        return ViaInst(
            net=str(item.net or ""),
            x=float(item.x),
            y=float(item.y),
            diameter=float(item.diameter or default_dia),
            drill=float(item.drill or default_drill),
            start_layer=int(item.start_layer),
            end_layer=int(item.end_layer if item.end_layer >= 0 else num_layers - 1),
            padstack=str(item.padstack or "via0"),
            locked=True,
            source_tag="fixed",
        )
    if isinstance(item, Mapping):
        if "x" not in item or "y" not in item:
            return None
        end_l = item.get("end_layer")
        return ViaInst(
            net=str(item.get("net") or ""),
            x=float(item["x"]),
            y=float(item["y"]),
            diameter=float(item.get("diameter") or default_dia),
            drill=float(item.get("drill") or item.get("holeDiameter") or default_drill),
            start_layer=int(item.get("start_layer", 0)),
            end_layer=int(num_layers - 1 if end_l is None or int(end_l) < 0 else end_l),
            padstack=str(item.get("padstack") or "via0"),
            locked=True,
            source_tag="fixed",
        )
    return None


def extract_manual_copper(
    board: BoardIR,
    raw_data: Optional[Mapping[str, Any]] = None,
    dsn_path: Optional[str] = None,
) -> Tuple[List[TrackSeg], List[ViaInst], Set[str]]:
    """Collect manual/pre-routed copper from board, raw snapshot, or DSN wiring."""
    tracks: List[TrackSeg] = []
    vias: List[ViaInst] = []
    locked_nets: Set[str] = set()
    nl = max(1, int(getattr(board, "num_layers", 2) or 2))
    r = board.rules

    for seg in getattr(board, "fixed_tracks", ()) or ():
        t = _coerce_track(seg, r.track_width_default)
        if t is not None and len(t.pts) >= 2:
            tracks.append(t)
            if t.net:
                locked_nets.add(t.net)
    for v in getattr(board, "fixed_vias", ()) or ():
        vi = _coerce_via(v, r.via_diameter_default, r.via_drill_default, nl)
        if vi is not None:
            vias.append(vi)
            if vi.net:
                locked_nets.add(vi.net)

    if isinstance(raw_data, Mapping):
        for n in raw_data.get("locked_nets") or ():
            if n:
                locked_nets.add(str(n))
        for item in raw_data.get("pre_routed_tracks") or ():
            t = _coerce_track(item, r.track_width_default)
            if t is not None:
                tracks.append(t)
                if t.net:
                    locked_nets.add(t.net)
        for item in raw_data.get("pre_routed_vias") or ():
            vi = _coerce_via(item, r.via_diameter_default, r.via_drill_default, nl)
            if vi is not None:
                vias.append(vi)
                if vi.net:
                    locked_nets.add(vi.net)

    if dsn_path:
        from ..io.dsn_io import load_dsn

        dsn_board = load_dsn(dsn_path, keep_existing_wiring=True)
        for seg in dsn_board.fixed_tracks:
            t = _coerce_track(seg, r.track_width_default)
            if t is not None:
                tracks.append(t)
                if t.net:
                    locked_nets.add(t.net)
        for v in dsn_board.fixed_vias:
            vi = _coerce_via(v, r.via_diameter_default, r.via_drill_default, nl)
            if vi is not None:
                vias.append(vi)
                if vi.net:
                    locked_nets.add(vi.net)

    # Deduplicate while preserving order.
    seen_t: Set[Tuple] = set()
    uniq_t: List[TrackSeg] = []
    for t in tracks:
        sig = _track_sig(t)
        if sig not in seen_t:
            seen_t.add(sig)
            uniq_t.append(t)
    seen_v: Set[Tuple] = set()
    uniq_v: List[ViaInst] = []
    for v in vias:
        sig = _via_sig(v)
        if sig not in seen_v:
            seen_v.add(sig)
            uniq_v.append(v)

    return uniq_t, uniq_v, locked_nets


def apply_manual_locks_to_board(
    board: BoardIR,
    tracks: Optional[Sequence[Any]] = None,
    vias: Optional[Sequence[Any]] = None,
    locked_nets: Optional[Iterable[str]] = None,
    source: str = "manual_lock",
) -> ManualLockSummary:
    """Register pre-routed manual tracks/vias onto ``board.fixed_*`` as locked obstacles."""
    nl = max(1, int(getattr(board, "num_layers", 2) or 2))
    r = board.rules
    lock_set = {str(n) for n in (locked_nets or ()) if n}

    existing_t = {_track_sig(t) for t in board.fixed_tracks}
    existing_v = {_via_sig(v) for v in board.fixed_vias}

    # Mark existing board copper locked if requested.
    for seg in board.fixed_tracks:
        if seg.locked or seg.net in lock_set or source == "manual_lock":
            seg.locked = True
            seg.source_tag = "fixed"
    for v in board.fixed_vias:
        if v.locked or v.net in lock_set or source == "manual_lock":
            v.locked = True
            v.source_tag = "fixed"

    for item in tracks or ():
        t = _coerce_track(item, r.track_width_default)
        if t is None:
            continue
        sig = _track_sig(t)
        if sig not in existing_t:
            existing_t.add(sig)
            board.fixed_tracks.append(t)
        if t.net:
            lock_set.add(t.net)

    for item in vias or ():
        vi = _coerce_via(item, r.via_diameter_default, r.via_drill_default, nl)
        if vi is None:
            continue
        sig = _via_sig(vi)
        if sig not in existing_v:
            existing_v.add(sig)
            board.fixed_vias.append(vi)
        if vi.net:
            lock_set.add(vi.net)

    comps = compute_connected_pad_components(board, board.fixed_tracks, board.fixed_vias)
    fully_conn: List[str] = []
    covered_pairs = 0
    for net, pids in board.routable_nets().items():
        net_comps = comps.get(net, [])
        pid_set = set(pids)
        for comp in net_comps:
            in_net = comp & pid_set
            if len(in_net) >= 2:
                covered_pairs += len(in_net) - 1
            if len(in_net) == len(pid_set):
                fully_conn.append(net)

    return ManualLockSummary(
        locked_track_count=len(board.fixed_tracks),
        locked_via_count=len(board.fixed_vias),
        locked_nets=sorted(lock_set),
        fully_connected_nets=sorted(fully_conn),
        covered_pairs_count=covered_pairs,
        source=source,
    )


def compute_connected_pad_components(
    board: BoardIR,
    fixed_tracks: Sequence[TrackSeg],
    fixed_vias: Sequence[ViaInst],
    tol_mil: float = 0.25,
) -> Dict[str, List[Set[int]]]:
    """Union-find connected components of pads linked by manual copper per net."""
    if not fixed_tracks and not fixed_vias:
        return {}
    nl = max(1, int(getattr(board, "num_layers", 2) or 2))
    pads_by_net: Dict[str, List[Pad]] = collections.defaultdict(list)
    for p in getattr(board, "pads", ()) or ():
        if p.net:
            pads_by_net[p.net].append(p)
    tracks_by_net: Dict[str, List[TrackSeg]] = collections.defaultdict(list)
    for t in fixed_tracks:
        if t.net and len(t.pts) >= 2:
            tracks_by_net[t.net].append(t)
    vias_by_net: Dict[str, List[ViaInst]] = collections.defaultdict(list)
    for v in fixed_vias:
        if v.net:
            vias_by_net[v.net].append(v)

    result: Dict[str, List[Set[int]]] = {}
    affected_nets = set(tracks_by_net.keys()) | set(vias_by_net.keys())
    for net in affected_nets:
        pads = pads_by_net.get(net, [])
        if len(pads) < 2:
            continue
        tlist = tracks_by_net.get(net, [])
        vlist = vias_by_net.get(net, [])
        n_p, n_t, n_v = len(pads), len(tlist), len(vlist)
        total = n_p + n_t + n_v
        parent = list(range(total))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        t_geoms = [
            LineString(t.pts).buffer(max(0.1, float(t.width) * 0.5) + tol_mil, cap_style="round", join_style="round", quad_segs=6)
            for t in tlist
        ]
        v_geoms = [Point(float(v.x), float(v.y)).buffer(max(0.1, float(v.diameter) * 0.5) + tol_mil, quad_segs=8) for v in vlist]
        v_spans = [v.normalized_span(nl) for v in vlist]

        # Track <-> Track (same layer)
        for i in range(n_t):
            for j in range(i + 1, n_t):
                if tlist[i].layer == tlist[j].layer and t_geoms[i].intersects(t_geoms[j]):
                    _union(n_p + i, n_p + j)

        # Via <-> Via (overlapping spans)
        for i in range(n_v):
            lo_a, hi_a = v_spans[i]
            for j in range(i + 1, n_v):
                lo_b, hi_b = v_spans[j]
                if lo_a <= hi_b and lo_b <= hi_a and v_geoms[i].intersects(v_geoms[j]):
                    _union(n_p + n_t + i, n_p + n_t + j)

        # Track <-> Via
        for i, t in enumerate(tlist):
            for j, (lo, hi) in enumerate(v_spans):
                if lo <= t.layer <= hi and t_geoms[i].intersects(v_geoms[j]):
                    _union(n_p + i, n_p + n_t + j)

        # Pad <-> Track / Via
        for pi, p in enumerate(pads):
            p_layers = set(p.layers)
            for ti, t in enumerate(tlist):
                if t.layer in p_layers and p.shape_geom.intersects(t_geoms[ti]):
                    _union(pi, n_p + ti)
            for vi, (lo, hi) in enumerate(v_spans):
                if any(lo <= li <= hi for li in p_layers) and p.shape_geom.intersects(v_geoms[vi]):
                    _union(pi, n_p + n_t + vi)

        groups: Dict[int, Set[int]] = collections.defaultdict(set)
        for pi, p in enumerate(pads):
            groups[_find(pi)].add(p.pad_id)
        result[net] = [g for g in groups.values() if len(g) >= 2]
    return result


def compute_covered_pin_pairs(
    board: BoardIR,
    fixed_tracks: Sequence[TrackSeg],
    fixed_vias: Sequence[ViaInst],
) -> Dict[str, List[Set[int]]]:
    """Alias returning connected pad clusters per net already covered by manual copper."""
    return compute_connected_pad_components(board, fixed_tracks, fixed_vias)


def is_pair_covered_by_manual(
    net_name: str,
    pad_a: int,
    pad_b: int,
    components_by_net: Mapping[str, Sequence[Set[int]]],
) -> bool:
    """True when ``pad_a`` and ``pad_b`` already belong to one manual copper component."""
    for comp in components_by_net.get(net_name, ()):
        if pad_a in comp and pad_b in comp:
            return True
    return False


def verify_manual_preserved(
    manual_tracks: Sequence[TrackSeg],
    manual_vias: Sequence[ViaInst],
    route_result: RouteResult,
    tol_mil: float = 0.05,
    board: Optional[BoardIR] = None,
) -> Dict[str, Any]:
    """Verify every manual track & via is preserved intact in ``route_result``.

    ``board`` is optional but recommended when ``route_result`` is the raw
    engine output: production SES export merges ``board.fixed_tracks`` /
    ``board.fixed_vias`` via ``result.all_tracks(board, include_fixed=True)``,
    so locked copper is absent from ``result.tracks`` until re-import.  Passing
    ``board`` makes verification match the exported SES exactly, without
    double-counting if the SES has already been re-imported.
    """
    seen_tracks: Set[Tuple[Any, ...]] = set()
    out_tracks: List[TrackSeg] = []
    for t in (
        list(getattr(route_result, "tracks", ()) or ())
        + list(getattr(route_result, "fixed_tracks", ()) or ())
        + (list(getattr(board, "fixed_tracks", ()) or ()) if board is not None else [])
    ):
        sig = (str(t.net), int(t.layer), tuple(t.pts), float(t.width))
        if sig not in seen_tracks:
            seen_tracks.add(sig)
            out_tracks.append(t)
    seen_vias: Set[Tuple[Any, ...]] = set()
    out_vias: List[ViaInst] = []
    for v in (
        list(getattr(route_result, "vias", ()) or ())
        + list(getattr(route_result, "fixed_vias", ()) or ())
        + (list(getattr(board, "fixed_vias", ()) or ()) if board is not None else [])
    ):
        sig = (str(v.net), round(float(v.x), 4), round(float(v.y), 4), float(v.diameter), float(v.drill))
        if sig not in seen_vias:
            seen_vias.add(sig)
            out_vias.append(v)

    by_key: Dict[Tuple[str, int], List[TrackSeg]] = collections.defaultdict(list)
    for t in out_tracks:
        by_key[(str(t.net), int(t.layer))].append(t)

    def _pts_close(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        return math.hypot(a[0] - b[0], a[1] - b[1]) <= tol_mil

    def _track_matches(m: TrackSeg) -> bool:
        cands = by_key.get((str(m.net), int(m.layer)), [])
        for c in cands:
            if abs(float(c.width) - float(m.width)) > max(0.05, tol_mil):
                continue
            if len(c.pts) == len(m.pts):
                if all(_pts_close(p, q) for p, q in zip(m.pts, c.pts)):
                    return True
                if all(_pts_close(p, q) for p, q in zip(m.pts, reversed(c.pts))):
                    return True
            # Also match if the manual segment is preserved as an exact sub-run.
            if len(c.pts) > len(m.pts) and len(m.pts) == 2:
                line = LineString(c.pts)
                if (
                    line.distance(Point(m.pts[0])) <= tol_mil
                    and line.distance(Point(m.pts[1])) <= tol_mil
                ):
                    return True
        return False

    missing_tracks = [i for i, m in enumerate(manual_tracks) if not _track_matches(m)]

    def _via_matches(m: ViaInst) -> bool:
        for c in out_vias:
            if (
                str(c.net) == str(m.net)
                and math.hypot(c.x - m.x, c.y - m.y) <= tol_mil
                and abs(c.diameter - m.diameter) <= max(0.25, tol_mil)
                and abs(c.drill - m.drill) <= max(0.25, tol_mil)
            ):
                return True
        return False

    missing_vias = [i for i, m in enumerate(manual_vias) if not _via_matches(m)]

    return {
        "ok": (len(missing_tracks) == 0 and len(missing_vias) == 0),
        "tracks_expected": len(manual_tracks),
        "tracks_preserved": len(manual_tracks) - len(missing_tracks),
        "missing_track_indices": missing_tracks,
        "vias_expected": len(manual_vias),
        "vias_preserved": len(manual_vias) - len(missing_vias),
        "missing_via_indices": missing_vias,
    }


__all__ = [
    "ManualLockSummary",
    "apply_manual_locks_to_board",
    "compute_connected_pad_components",
    "compute_covered_pin_pairs",
    "extract_manual_copper",
    "is_pair_covered_by_manual",
    "verify_manual_preserved",
]
