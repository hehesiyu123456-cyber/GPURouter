"""S3-1 · Post-Route Trace Smoothing & Via Reduction (safety-first).

Turns orthogonal staircases produced by the grid wavefront into shorter 45°
miters / rubber-band shortcuts and removes redundant same-net via pairs, while
guaranteeing the zero-short / zero-dangling red lines:

* every candidate edit is checked with local Shapely geometry against foreign
  copper, drill barrels, keepouts and the board edge (with an extra safety
  margin above the native DRC rule);
* junction vertices that may carry other same-net copper are never removed;
* the whole batch is finally re-judged by the *locked* ``ExactDRC`` referee.
  If any clearance / dangling count regresses, the batch is rolled back.

No裁判文件 is imported for editing — ``check_board_drc`` is only called as a
read-only referee.
"""
from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, Point, box
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from ..core.ir import BoardIR, DRCReport, RouteResult, TrackSeg, ViaInst
from ..drc.exact_drc import check_board_drc
from ._drc_reuse import mark_reusable, reusable_report

Mil = float
XY = Tuple[float, float]


@dataclass(frozen=True)
class SmoothConfig:
    """Tunable, conservative defaults. Every edit must stay legal."""

    enabled: bool = True
    merge_chains: bool = True                # join touching same-net segments first
    miter_corners: bool = True
    rubber_band: bool = True
    reduce_via_pairs: bool = True
    safety_margin_mil: float = 0.35       # extra margin above the native rule
    miter_fraction: float = 0.55          # fraction of the shorter leg cut off
    max_miter_cut_mil: float = 40.0
    max_shortcut_span_mil: float = 3000.0
    max_via_pair_span_mil: float = 2500.0
    max_passes: int = 3
    angle_tol_mil: float = 2.0            # grid quantisation tolerance
    verify_exact_drc: bool = True         # mandatory for release artefacts


@dataclass
class SmoothReport:
    """Telemetry of a smoothing pass (settled into ``RouteResult.telemetry``)."""

    enabled: bool = False
    applied: bool = False
    reverted: bool = False
    reason: str = ""
    original_length_mil: float = 0.0
    smoothed_length_mil: float = 0.0
    original_vias: int = 0
    smoothed_vias: int = 0
    original_tracks: int = 0
    smoothed_tracks: int = 0
    shortcuts: int = 0
    miters: int = 0
    vias_removed: int = 0
    reverted_nets: List[str] = field(default_factory=list)
    partial_rollback: bool = False
    per_net_rollback_rounds: int = 0
    gated: Dict[str, int] = field(default_factory=dict)
    diff_skew: Dict[str, object] = field(default_factory=dict)
    drc_before: Dict[str, int] = field(default_factory=dict)
    drc_after: Dict[str, int] = field(default_factory=dict)
    drc_judge: Dict[str, object] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def __post_init__(self) -> None:
        if not self.drc_judge:
            _, self.drc_judge = _drc_verdict({}, {})

    @property
    def length_reduction_pct(self) -> float:
        if self.original_length_mil <= 0.0:
            return 0.0
        delta = 100.0 * (self.original_length_mil - self.smoothed_length_mil) / self.original_length_mil
        return 0.0 if abs(delta) < 1e-9 else round(delta, 3)

    @property
    def via_reduction_pct(self) -> float:
        if self.original_vias <= 0:
            return 0.0
        return round(100.0 * (self.original_vias - self.smoothed_vias) / self.original_vias, 3)

    def as_dict(self) -> dict:
        d = {
            "enabled": self.enabled,
            "applied": self.applied,
            "reverted": self.reverted,
            "partial_rollback": self.partial_rollback,
            "reverted_nets": list(self.reverted_nets),
            "per_net_rollback_rounds": self.per_net_rollback_rounds,
            "reason": self.reason,
            "length_before_mm": round(self.original_length_mil * 0.0254, 3),
            "length_after_mm": round(self.smoothed_length_mil * 0.0254, 3),
            "length_reduction_pct": self.length_reduction_pct,
            "vias_before": self.original_vias,
            "vias_after": self.smoothed_vias,
            "via_reduction_pct": self.via_reduction_pct,
            "tracks_before": self.original_tracks,
            "tracks_after": self.smoothed_tracks,
            "shortcuts": self.shortcuts,
            "miters": self.miters,
            "vias_removed": self.vias_removed,
            "gated": self.gated,
            "diff_skew": self.diff_skew,
            "drc_before": self.drc_before,
            "drc_after": self.drc_after,
            "drc_judge": self.drc_judge,
            "elapsed_sec": round(self.elapsed_sec, 3),
        }
        return d


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _batch_track_geoms(segs: Sequence[TrackSeg]) -> List[BaseGeometry]:
    """GEOS-equivalent vectorised ``TrackSeg.to_geom()`` for hot passes.

    ``shapely.buffer`` on an object array calls the same GEOS routine as the
    per-segment method, but avoids tens of thousands of Python-level calls on
    large boards. Fallback handles the degenerate 1-point case.
    """
    if not segs:
        return []
    out: List[Optional[BaseGeometry]] = [None] * len(segs)
    idx = [i for i, s in enumerate(segs) if len(s.pts) >= 2]
    if idx:
        lines = np.empty(len(idx), dtype=object)
        for k, i in enumerate(idx):
            lines[k] = LineString(segs[i].pts)
        radii = np.asarray([segs[i].width * 0.5 for i in idx], dtype=np.float64)
        buffered = shapely.buffer(lines, radii, quad_segs=8, cap_style="round", join_style="round")
        for k, i in enumerate(idx):
            out[i] = buffered[k]
    for i, s in enumerate(segs):
        if out[i] is None:
            out[i] = s.to_geom()
    return out  # type: ignore[return-value]


def _batch_circle_geoms(
    xs: Sequence[float],
    ys: Sequence[float],
    radii: Sequence[float],
    quad_segs: int = 12,
) -> List[BaseGeometry]:
    """GEOS-equivalent vectorised ``Point(x, y).buffer(r, quad_segs=...)``."""
    if not xs:
        return []
    pts = shapely.points(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
    return list(shapely.buffer(pts, np.asarray(radii, dtype=np.float64), quad_segs=quad_segs))


def _dist(a: XY, b: XY) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _unit(from_p: XY, to_p: XY) -> Optional[XY]:
    dx, dy = to_p[0] - from_p[0], to_p[1] - from_p[1]
    L = math.hypot(dx, dy)
    if L <= 1e-9:
        return None
    return (dx / L, dy / L)


def _is_axis_aligned(a: XY, b: XY, tol: float = 2.0) -> bool:
    return abs(a[0] - b[0]) <= tol or abs(a[1] - b[1]) <= tol


def _is_45_deg(a: XY, b: XY, tol: float = 2.0) -> bool:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return dx <= tol or dy <= tol or abs(dx - dy) <= tol


def _snap_axis(u: XY) -> XY:
    """Snap a near-axis unit vector to the exact X/Y direction."""
    if abs(u[0]) >= abs(u[1]):
        return (1.0 if u[0] >= 0 else -1.0, 0.0)
    return (0.0, 1.0 if u[1] >= 0 else -1.0)


def _polyline_geom(pts: Sequence[XY], width: float) -> BaseGeometry:
    if len(pts) < 2:
        return Point(pts[0]).buffer(width * 0.5, quad_segs=8)
    return LineString(pts).buffer(width * 0.5, cap_style="round", join_style="round", quad_segs=8)


def _raw_length(pts: Sequence[XY]) -> float:
    if len(pts) < 2:
        return 0.0
    a = np.asarray(pts, dtype=np.float64)
    return float(np.hypot(np.diff(a[:, 0]), np.diff(a[:, 1])).sum())


def _drc_counts(rep: Optional[DRCReport]) -> Dict[str, int]:
    if rep is None:
        return {}
    return {
        "total": int(rep.total),
        "clearance": int(rep.counts.get("Clearance Error", 0)
                         + rep.counts.get("Clearance Error in the same footprint", 0)),
        "dangling": int(rep.sub_counts.get("Dangling Copper", 0)),
        "unconnected": int(rep.sub_counts.get("Unconnected Pin", 0)),
    }


# ---------------------------------------------------------------------------
# F1 — one shared,口径一致 ExactDRC rollback verdict.
#
# The locked referee only judges clearance / dangling / unconnected.  Warning
# (and any other) categories stay in the report as telemetry but MUST NOT
# trigger a rollback.  Both the rollback decision and its reason string are
# derived from the exact same verdict dict so the narrative can never disagree
# with drc_before / drc_after.
# ---------------------------------------------------------------------------

_DRC_VERDICT_KEYS = ("clearance", "dangling", "unconnected")


def _drc_verdict(before: Dict[str, int], after: Dict[str, int]
                 ) -> Tuple[Dict[str, int], Dict[str, object]]:
    """Return ``(deltas, verdict)`` for the three judge keys only."""
    deltas = {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in _DRC_VERDICT_KEYS}
    total_b, total_a = int(before.get("total", 0)), int(after.get("total", 0))
    counted_b = sum(int(before.get(k, 0)) for k in _DRC_VERDICT_KEYS)
    counted_a = sum(int(after.get(k, 0)) for k in _DRC_VERDICT_KEYS)
    verdict: Dict[str, object] = {
        "judge_keys": list(_DRC_VERDICT_KEYS),
        "deltas": dict(deltas),
        "regressed": any(d > 0 for d in deltas.values()),
        "warnings_counted": False,
        "other_before": max(0, total_b - counted_b),
        "other_after": max(0, total_a - counted_a),
        "total_before": total_b,
        "total_after": total_a,
    }
    return deltas, verdict


def _per_net_judge_counts(rep: Optional[DRCReport]) -> Dict[str, Dict[str, int]]:
    """Count the three judge keys per net from ``rep.violations``."""
    out: Dict[str, Dict[str, int]] = {}
    if rep is None:
        return out
    for v in getattr(rep, "violations", ()) or ():
        if v.category.startswith("Clearance Error"):
            key = "clearance"
            nets = (v.net_a, v.net_b)
        elif v.sub_type == "Dangling Copper":
            key = "dangling"
            nets = (v.net_a,)
        elif v.sub_type == "Unconnected Pin":
            key = "unconnected"
            nets = (v.net_a,)
        else:
            continue
        for net in nets:
            if not net:
                continue
            bucket = out.setdefault(net, {"clearance": 0, "dangling": 0, "unconnected": 0})
            bucket[key] += 1
    return out


def _offending_nets(before: Optional[DRCReport], after: Optional[DRCReport]) -> List[str]:
    """Return sorted nets whose judge-key violations increased from ``before`` to ``after``."""
    if after is None:
        return []
    cb = _per_net_judge_counts(before)
    ca = _per_net_judge_counts(after)
    offenders: List[str] = []
    for net, a_counts in ca.items():
        b_counts = cb.get(net, {})
        if any(a_counts.get(k, 0) > b_counts.get(k, 0) for k in _DRC_VERDICT_KEYS):
            offenders.append(net)
    return sorted(offenders)


def _drc_verdict_reason(before: Dict[str, int], after: Dict[str, int],
                        deltas: Dict[str, int], verdict: Dict[str, object]) -> str:
    """Render the shared verdict, stating exactly what was and was not judged."""
    counts = "; ".join(
        f"{k} {before.get(k, 0)}->{after.get(k, 0)} ({int(deltas.get(k, 0)):+d})"
        for k in _DRC_VERDICT_KEYS
    )
    return (
        "judge keys=clearance/dangling/unconnected; " + counts
        + f"; warnings/other categories NOT judged "
          f"(other {verdict['other_before']}->{verdict['other_after']}, "
          f"total {verdict['total_before']}->{verdict['total_after']})"
    )


# ---------------------------------------------------------------------------
# Local obstacle index
# ---------------------------------------------------------------------------

@dataclass
class _Obstacle:
    geom: BaseGeometry
    net: str
    kind: str              # 'copper' | 'drill' | 'keepout'
    owner: object = None   # TrackSeg / ViaInst / Pad to exclude, if any
    owner_kind: str = ""   # 'track' | 'via' | 'pad' | 'keepout'


class _LocalJudge:
    """Per-layer spatial index enforcing a conservative clearance bound."""

    def __init__(self, board: BoardIR, result: RouteResult) -> None:
        self.board = board
        r = board.rules
        self.req = max(
            r.clearance_pad_track, r.clearance_track_track, r.clearance_via_track,
            r.clearance_via_via, r.clearance_hole_track, r.clearance_hole_hole,
            r.clearance_keepout,
        )
        # Per-obstacle-kind rule lookup: a single max() bound would inflate a
        # track-to-track test by the hole-to-hole / keepout rule and freeze the
        # whole smoothing pass on fine-pitch boards.
        self.req_by_kind: Dict[str, float] = {
            "track": r.clearance_track_track,
            "pad": r.clearance_pad_track,
            "via": r.clearance_via_track,
            "drill": r.clearance_hole_track,
            "keepout": r.clearance_keepout,
        }
        self.edge_safe = board.outline.buffer(-(r.clearance_copper_edge - 0.08)) if not board.outline.is_empty else None
        if self.edge_safe is not None and not self.edge_safe.is_empty:
            shapely.prepare(self.edge_safe)
            self._edge_bounds: Optional[Tuple[float, float, float, float]] = self.edge_safe.bounds
        else:
            self._edge_bounds = None
        self._edge_safe_shrunk: Dict[float, Tuple[Optional[BaseGeometry], Optional[Tuple[float, float, float, float]]]] = {}
        self.by_layer: Dict[int, List[_Obstacle]] = {i: [] for i in range(board.num_layers)}

        all_tracks = list(board.fixed_tracks) + list(result.tracks)
        track_geoms = _batch_track_geoms(all_tracks)
        self.track_geom_by_id: Dict[int, BaseGeometry] = {}
        for seg, geom in zip(all_tracks, track_geoms):
            self.track_geom_by_id[id(seg)] = geom
            if seg.layer in self.by_layer:
                self.by_layer[seg.layer].append(
                    _Obstacle(geom, seg.net, "copper", seg, "track"))
        all_vias = list(board.fixed_vias) + list(result.vias)
        via_coppers = _batch_circle_geoms(
            [v.x for v in all_vias],
            [v.y for v in all_vias],
            [v.diameter * 0.5 for v in all_vias],
            quad_segs=12,
        )
        drill_indices = [k for k, v in enumerate(all_vias) if v.drill > 0]
        via_drill_list: List[Optional[BaseGeometry]] = [None] * len(all_vias)
        if drill_indices:
            vd_geoms = _batch_circle_geoms(
                [all_vias[k].x for k in drill_indices],
                [all_vias[k].y for k in drill_indices],
                [all_vias[k].drill * 0.5 for k in drill_indices],
                quad_segs=12,
            )
            for k, dg in zip(drill_indices, vd_geoms):
                via_drill_list[k] = dg
        for via, copper, drill in zip(all_vias, via_coppers, via_drill_list):
            end = board.num_layers - 1 if via.end_layer < 0 else via.end_layer
            for li in range(min(via.start_layer, end), max(via.start_layer, end) + 1):
                if li not in self.by_layer:
                    continue
                self.by_layer[li].append(_Obstacle(copper, via.net, "copper", via, "via"))
                if drill is not None:
                    self.by_layer[li].append(_Obstacle(drill, via.net, "drill", via, "drill"))
        pad_drill_idx = [k for k, p in enumerate(board.pads) if p.drill_diameter > 0]
        pad_drills: Dict[int, BaseGeometry] = {}
        if pad_drill_idx:
            pd_geoms = _batch_circle_geoms(
                [board.pads[k].x for k in pad_drill_idx],
                [board.pads[k].y for k in pad_drill_idx],
                [board.pads[k].drill_diameter * 0.5 for k in pad_drill_idx],
                quad_segs=10,
            )
            for k, dg in zip(pad_drill_idx, pd_geoms):
                pad_drills[k] = dg
        for k, pad in enumerate(board.pads):
            drill = pad_drills.get(k)
            for li in pad.layers:
                if li not in self.by_layer:
                    continue
                self.by_layer[li].append(_Obstacle(pad.shape_geom, pad.net, "copper", pad, "pad"))
                if drill is not None:
                    self.by_layer[li].append(_Obstacle(drill, pad.net, "drill", pad, "drill"))
        for ko in board.keepouts:
            for li in ko.layers:
                if li in self.by_layer:
                    self.by_layer[li].append(
                        _Obstacle(ko.geom, ko.net or "__KEEPOUT__", "keepout", ko, "keepout"))

        # Precompute (geom, net, is_drill, owner_id, base_req) tuples for fast inner loops.
        self.trees: Dict[int, Tuple[STRtree, List[Tuple[BaseGeometry, str, bool, int, float]]]] = {}
        req_by_kind = self.req_by_kind
        default_req = self.req
        for li, obs in self.by_layer.items():
            if obs:
                geoms = [o.geom for o in obs]
                fast_obs = [
                    (
                        o.geom,
                        o.net,
                        o.kind == "drill",
                        id(o.owner),
                        req_by_kind.get(o.owner_kind or o.kind, default_req),
                    )
                    for o in obs
                ]
                self.trees[li] = (STRtree(geoms), fast_obs)

        # Same-net attachment anchors: removing an interior vertex is forbidden
        # if another same-net primitive touches it.
        # Any same-net copper touching a candidate interior vertex may carry a
        # tee junction, even if it passes through the vertex as an *interior*
        # point of the other primitive. Index full geometries, not just ends.
        # STRtrees are built lazily per net on first `is_junction` query.
        self.attach: Dict[str, List[Tuple[int, BaseGeometry]]] = {}
        for seg, geom in zip(all_tracks, track_geoms):
            if seg.net:
                self.attach.setdefault(seg.net, []).append((id(seg), geom))
        for via, copper in zip(all_vias, via_coppers):
            if via.net:
                self.attach.setdefault(via.net, []).append((id(via), copper))
        for pad in board.pads:
            if pad.net:
                self.attach.setdefault(pad.net, []).append((id(pad), pad.shape_geom))
        self.attach_trees: Dict[str, Tuple[STRtree, List[Tuple[int, BaseGeometry]]]] = {}

    def _get_edge_safe_shrunk(
        self, radius: float
    ) -> Tuple[Optional[BaseGeometry], Optional[Tuple[float, float, float, float]]]:
        key = round(radius, 3)
        entry = self._edge_safe_shrunk.get(key)
        if entry is None:
            if self.edge_safe is None or self.edge_safe.is_empty:
                entry = (None, None)
            else:
                s = self.edge_safe.buffer(-radius)
                if s is not None and not s.is_empty:
                    shapely.prepare(s)
                    entry = (s, s.bounds)
                else:
                    entry = (None, None)
            self._edge_safe_shrunk[key] = entry
        return entry

    def is_junction(self, net: str, p: XY, own: TrackSeg, tol: float = 0.5) -> bool:
        """True when *another* same-net primitive meets the candidate vertex."""
        entry = self.attach_trees.get(net)
        if entry is None:
            entries = self.attach.get(net)
            if not entries:
                return False
            entry = (STRtree([g for _, g in entries]), entries)
            self.attach_trees[net] = entry
        tree, items = entry
        pt = Point(p)
        own_id = id(own)
        cand = tree.query(pt, predicate="dwithin", distance=tol * 2.0 + 1e-6)
        if len(cand) == 0:
            return False
        probe: Optional[BaseGeometry] = None
        for idx in cand.tolist():
            owner_id, geom = items[idx]
            if owner_id == own_id:
                continue
            if probe is None:
                probe = pt.buffer(tol, quad_segs=6)
            if geom.distance(probe) <= tol:
                return True
        return False

    def legal(
        self,
        net: str,
        layer: int,
        geom: BaseGeometry,
        cfg: SmoothConfig,
        exclude: Iterable[object] = (),
        ignore_drills: Iterable[object] = (),
    ) -> bool:
        if self.edge_safe is not None and not self.edge_safe.is_empty:
            if not self.edge_safe.covers(geom):
                return False
        tree_entry = self.trees.get(layer)
        if tree_entry is None:
            return True
        tree, obs = tree_entry
        ex = {id(o) for o in exclude}
        ig = {id(o) for o in ignore_drills}
        margin = cfg.safety_margin_mil - 0.08
        query_dist = max(0.0, self.req + margin) + 1e-6
        candidates = tree.query(geom, predicate="dwithin", distance=query_dist)
        for idx in candidates.tolist():
            o_geom, o_net, is_drill, owner_id, base_req = obs[idx]
            if owner_id in ex:
                continue
            if is_drill and owner_id in ig:
                continue
            # ExactDRC likewise exempts same-net copper/drill pairs (except
            # same-net drill-to-drill, which never involves a track candidate).
            if o_net == net:
                continue
            if geom.distance(o_geom) < base_req + margin:
                return False
        return True

    def legal_polyline(
        self,
        net: str,
        layer: int,
        pts: Sequence[XY],
        width: float,
        cfg: SmoothConfig,
        exclude: Iterable[object] = (),
        ignore_drills: Iterable[object] = (),
    ) -> bool:
        """Exact equivalent of ``legal(net, layer, _polyline_geom(pts, width), ...)``
        that queries with the unbuffered centerline and only constructs the
        buffered polygon inside the ~0.01*r polygonisation band.
        """
        if len(pts) < 2:
            return self.legal(net, layer, _polyline_geom(pts, width), cfg, exclude, ignore_drills)
        r = width * 0.5
        line = LineString(pts)
        buffered: Optional[BaseGeometry] = None

        if self.edge_safe is not None and not self.edge_safe.is_empty:
            edge_shrunk, es_bounds = self._get_edge_safe_shrunk(r)
            lx0, ly0, lx1, ly1 = line.bounds
            if self._edge_bounds is not None:
                ex0, ey0, ex1, ey1 = self._edge_bounds
                if lx0 - r < ex0 or lx1 + r > ex1 or ly0 - r < ey0 or ly1 + r > ey1:
                    return False
            if not (
                edge_shrunk is not None
                and es_bounds is not None
                and lx0 >= es_bounds[0]
                and lx1 <= es_bounds[2]
                and ly0 >= es_bounds[1]
                and ly1 <= es_bounds[3]
                and edge_shrunk.covers(line)
            ):
                if not self.edge_safe.covers(line):
                    return False
                buffered = _polyline_geom(pts, width)
                if not self.edge_safe.covers(buffered):
                    return False

        tree_entry = self.trees.get(layer)
        if tree_entry is None:
            return True
        tree, obs = tree_entry
        ex = {id(o) for o in exclude}
        ig = {id(o) for o in ignore_drills}
        margin = cfg.safety_margin_mil - 0.08
        query_dist = max(0.0, self.req + margin) + r + 1e-6
        candidates = tree.query(line, predicate="dwithin", distance=query_dist)
        if len(candidates) == 0:
            return True
        r_inner = r * 0.99
        for idx in candidates.tolist():
            o_geom, o_net, is_drill, owner_id, base_req = obs[idx]
            if owner_id in ex:
                continue
            if is_drill and owner_id in ig:
                continue
            if o_net == net:
                continue
            threshold = base_req + margin
            d_line = line.distance(o_geom)
            if d_line >= threshold + r:
                continue
            if d_line < threshold + r_inner:
                return False
            if buffered is None:
                buffered = _polyline_geom(pts, width)
            if buffered.distance(o_geom) < threshold:
                return False
        return True


# ---------------------------------------------------------------------------
# Chain merging — required because C3 emits many 2-point segments in sequence
# ---------------------------------------------------------------------------

def build_dense_regions(board: BoardIR, expand_mil: float = 40.0) -> List[BaseGeometry]:
    """BGA/QFN/fine-pitch connector keep-out boxes where corners stay frozen.

    Specctra DSN imports place every pad under a single synthetic component
    (e.g. ``"u1"``).  If a component's bounding box would swallow >60% of the
    board outline, cluster only its actual tight-pitch pad pairs instead of
    freezing the entire board.
    """
    by_component: Dict[str, List] = {}
    for p in board.pads:
        by_component.setdefault(p.component, []).append(p)
    board_area = board.outline.area if (board.outline is not None and not board.outline.is_empty) else 0.0
    regions: List[BaseGeometry] = []
    for pads in by_component.values():
        if len(pads) < 4:
            continue
        xs_all = [p.bbox[0] for p in pads] + [p.bbox[2] for p in pads]
        ys_all = [p.bbox[1] for p in pads] + [p.bbox[3] for p in pads]
        comp_box = box(min(xs_all), min(ys_all), max(xs_all), max(ys_all))
        is_synthetic_whole_board = board_area > 0.0 and comp_box.area > 0.6 * board_area
        if is_synthetic_whole_board:
            # Cluster tight-pitch pads (c2c < 22 mil) so only real fine-pitch
            # packages/connectors are frozen, leaving open routing channels free.
            centers = [Point(p.x, p.y) for p in pads]
            tree = STRtree(centers)
            adj: Dict[int, set[int]] = {}
            for i, p in enumerate(pads):
                cands = tree.query(centers[i], predicate="dwithin", distance=22.0)
                for raw_j in cands:
                    j = int(raw_j)
                    if j <= i:
                        continue
                    q = pads[j]
                    if math.hypot(p.x - q.x, p.y - q.y) < 22.0:
                        adj.setdefault(i, set()).add(j)
                        adj.setdefault(j, set()).add(i)
            seen: set[int] = set()
            for start in sorted(adj):
                if start in seen:
                    continue
                stack = [start]
                comp_idx: List[int] = []
                seen.add(start)
                while stack:
                    cur = stack.pop()
                    comp_idx.append(cur)
                    for nxt in adj.get(cur, ()):
                        if nxt not in seen:
                            seen.add(nxt)
                            stack.append(nxt)
                if len(comp_idx) >= 4:
                    cxs = [pads[k].bbox[0] for k in comp_idx] + [pads[k].bbox[2] for k in comp_idx]
                    cys = [pads[k].bbox[1] for k in comp_idx] + [pads[k].bbox[3] for k in comp_idx]
                    regions.append(box(min(cxs), min(cys), max(cxs), max(cys)).buffer(expand_mil))
            continue

        tight = False
        for p in pads[:24]:
            for q in pads[:24]:
                if p.pad_id >= q.pad_id:
                    continue
                if math.hypot(p.x - q.x, p.y - q.y) < 22.0:
                    tight = True
                    break
            if tight:
                break
        if tight:
            regions.append(comp_box.buffer(expand_mil))
    return regions


def _grid_key(p: XY) -> Tuple[float, float]:
    return (round(float(p[0]), 3), round(float(p[1]), 3))


def _merge_chains(tracks: Sequence[TrackSeg]) -> List[TrackSeg]:
    """Join degree-1 end-to-end runs of identical net/layer/width into polylines.

    Branch points (degree > 2), locked copper and foreign-net junctions are
    deliberately left untouched, so electrical topology cannot change.
    """
    groups: Dict[Tuple[str, int, float, bool], List[int]] = {}
    for i, s in enumerate(tracks):
        if not s.net or len(s.pts) < 2:
            continue
        groups.setdefault((s.net, s.layer, round(s.width, 4), s.locked), []).append(i)

    merged: Dict[int, TrackSeg] = {}
    drop: set[int] = set()
    for indices in groups.values():
        endpoints: Dict[Tuple[float, float], List[int]] = {}
        for i in indices:
            endpoints.setdefault(_grid_key(tracks[i].pts[0]), []).append(i)
            endpoints.setdefault(_grid_key(tracks[i].pts[-1]), []).append(i)
        visited: set[int] = set()
        for start in indices:
            if start in visited:
                continue
            chain: List[XY] = [tuple(p) for p in tracks[start].pts]
            visited.add(start)
            # Extend from the tail while the junction is a simple 2-degree join.
            while len(endpoints.get(_grid_key(chain[-1]), ())) == 2:
                a, b = endpoints[_grid_key(chain[-1])]
                nxt = b if a in visited and b not in visited else (a if b in visited and a not in visited else None)
                if nxt is None or nxt in visited:
                    break
                pts = [tuple(p) for p in tracks[nxt].pts]
                if _grid_key(pts[0]) != _grid_key(chain[-1]):
                    pts.reverse()
                chain.extend(pts[1:])
                visited.add(nxt)
                drop.add(nxt)
            # Extend backwards as well.
            while len(endpoints.get(_grid_key(chain[0]), ())) == 2:
                a, b = endpoints[_grid_key(chain[0])]
                nxt = b if a in visited and b not in visited else (a if b in visited and a not in visited else None)
                if nxt is None or nxt in visited:
                    break
                pts = [tuple(p) for p in tracks[nxt].pts]
                if _grid_key(pts[-1]) != _grid_key(chain[0]):
                    pts.reverse()
                chain = pts[:-1] + chain
                visited.add(nxt)
                drop.add(nxt)
            # Deduplicate consecutive identical/near-identical vertices left by
            # grid backtracking / C3 segment splits (keeps endpoints intact).
            cleaned: List[XY] = [chain[0]]
            for pt in chain[1:]:
                if _dist(cleaned[-1], pt) > 0.05:
                    cleaned.append(pt)
            # Strip sub-1-mil out-and-back hairline spikes and negligible
            # collinear micro-kinks introduced when joining pad-snap stubs.
            # Endpoints (chain[0], chain[-1]) are strictly preserved.
            changed = True
            while changed and len(cleaned) >= 3:
                changed = False
                pruned: List[XY] = [cleaned[0]]
                idx = 1
                while idx < len(cleaned) - 1:
                    prev_pt = pruned[-1]
                    cur_pt = cleaned[idx]
                    next_pt = cleaned[idx + 1]
                    ax, ay = cur_pt[0] - prev_pt[0], cur_pt[1] - prev_pt[1]
                    bx, by = next_pt[0] - cur_pt[0], next_pt[1] - cur_pt[1]
                    la = math.hypot(ax, ay)
                    lb = math.hypot(bx, by)
                    chord = _dist(prev_pt, next_pt)
                    drop_spike = False
                    if la <= 0.05:
                        drop_spike = True
                    elif chord > 0.05 and min(la, lb) <= 3.0:
                        if (ax * bx + ay * by) < -0.5 * la * lb:
                            # Out-and-back hairpin spike (> 120 deg reversal)
                            drop_spike = True
                        elif min(la, lb) <= 1.0:
                            # Sub-1-mil micro-kink virtually on the straight chord
                            cross = abs((cur_pt[0] - prev_pt[0]) * (next_pt[1] - prev_pt[1])
                                        - (cur_pt[1] - prev_pt[1]) * (next_pt[0] - prev_pt[0]))
                            perp = cross / chord
                            if perp <= 0.25:
                                drop_spike = True
                        else:
                            # Short non-45 pad-exit tail (<=3 mil)
                            da = abs(math.degrees(math.atan2(ay, ax)) % 90.0)
                            da = min(da, 90.0 - da)
                            db = abs(math.degrees(math.atan2(by, bx)) % 90.0)
                            db = min(db, 90.0 - db)
                            turn = math.degrees(math.atan2(
                                abs(ax * by - ay * bx), ax * bx + ay * by))
                            if (da > 6.0 or db > 6.0) and turn > 6.0 and chord <= 3.0 and len(cleaned) <= 10:
                                drop_spike = True
                    if drop_spike:
                        changed = True
                        idx += 1
                        continue
                    pruned.append(cur_pt)
                    idx += 1
                if _dist(pruned[-1], cleaned[-1]) > 0.05:
                    pruned.append(cleaned[-1])
                elif len(pruned) >= 2:
                    pruned[-1] = cleaned[-1]
                else:
                    pruned.append(cleaned[-1])
                cleaned = pruned
            if len(cleaned) >= 2:
                chain = cleaned
            rep = tracks[start]
            if len(chain) != len(rep.pts) or tuple(chain) != tuple(rep.pts):
                merged[start] = TrackSeg(
                    net=rep.net, layer=rep.layer, pts=tuple(chain), width=rep.width,
                    locked=rep.locked, source_tag=rep.source_tag,
                )
    out: List[TrackSeg] = []
    for i, s in enumerate(tracks):
        if i in drop:
            continue
        out.append(merged.get(i, s))
    return out


# ---------------------------------------------------------------------------
# 45-degree miter / rubber-band shortcut
# ---------------------------------------------------------------------------

def _smooth_one_track(
    seg: TrackSeg,
    judge: _LocalJudge,
    cfg: SmoothConfig,
    allow_miter: bool = True,
    allow_shortcut: bool = True,
    short_span_limit_mil: Optional[float] = None,
) -> Tuple[TrackSeg, int, int]:
    do_shortcut = allow_shortcut and cfg.rubber_band
    do_miter = allow_miter and cfg.miter_corners
    if len(seg.pts) < 3 or seg.locked or (not do_shortcut and not do_miter):
        return seg, 0, 0
    pts: List[XY] = [tuple(p) for p in seg.pts]
    span_limit = short_span_limit_mil or cfg.max_shortcut_span_mil
    shortcuts, miters = 0, 0
    for _ in range(cfg.max_passes):
        changed = False
        i = 1
        while i < len(pts) - 1:
            p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
            d01 = _dist(p0, p1)
            d12 = _dist(p1, p2)
            old_len = d01 + d12
            new_pts: Optional[List[XY]] = None
            kind = ""
            junc: Optional[bool] = None

            if do_shortcut:
                d02 = _dist(p0, p2)
                if (d02 + 1e-6 < old_len
                        and d02 <= span_limit
                        and _is_45_deg(p0, p2, cfg.angle_tol_mil)):
                    junc = judge.is_junction(seg.net, p1, seg)
                    if not junc:
                        chord = [p0, p2]
                        if judge.legal_polyline(
                            seg.net, seg.layer, chord, seg.width,
                            cfg, exclude=(seg,),
                        ):
                            new_pts, kind = chord, "shortcut"

            if new_pts is None and do_miter:
                if (_is_axis_aligned(p0, p1, cfg.angle_tol_mil)
                        and _is_axis_aligned(p1, p2, cfg.angle_tol_mil)):
                    u0, u2 = _unit(p1, p0), _unit(p1, p2)
                    if u0 is not None and u2 is not None:
                        u0, u2 = _snap_axis(u0), _snap_axis(u2)
                        if abs(u0[0] * u2[0] + u0[1] * u2[1]) < 1e-6:  # 90-degree corner only
                            cut = min(d01, d12) * cfg.miter_fraction
                            cut = min(cut, cfg.max_miter_cut_mil)
                            if cut > 0.5:
                                q1 = (p1[0] + u0[0] * cut, p1[1] + u0[1] * cut)
                                q2 = (p1[0] + u2[0] * cut, p1[1] + u2[1] * cut)
                                new_local_len = _dist(p0, q1) + _dist(q1, q2) + _dist(q2, p2)
                                if new_local_len + 1e-6 < old_len:
                                    if junc is None:
                                        junc = judge.is_junction(seg.net, p1, seg)
                                    if not junc and judge.legal_polyline(
                                        seg.net, seg.layer,
                                        (p0, q1, q2, p2), seg.width,
                                        cfg, exclude=(seg,),
                                    ):
                                        new_pts, kind = [q1, q2], "miter"

            if new_pts is None:
                i += 1
                continue
            # ``new_pts`` describes only the replaced local corner — keep the
            # untouched head and tail of the polyline intact.
            pts = pts[:i] + new_pts + pts[i + 1:]
            changed = True
            if kind == "shortcut":
                shortcuts += 1
            else:
                miters += 1
            # A miter inserts one extra vertex; re-examine from the previous corner.
            i = max(1, i - 1)
        if not changed:
            break
    if pts == [tuple(p) for p in seg.pts] or len(pts) < 2:
        return seg, shortcuts, miters
    out = TrackSeg(
        net=seg.net, layer=seg.layer, pts=tuple(pts), width=seg.width,
        locked=seg.locked, source_tag=seg.source_tag,
    )
    return out, shortcuts, miters


# ---------------------------------------------------------------------------
# Differential-pair 45-degree trombone length tuning
# ---------------------------------------------------------------------------

def _net_length(tracks: Sequence[TrackSeg], net: str) -> float:
    return sum(s.length_mil for s in tracks if s.net == net)


def _trombone_points(p0: XY, p1: XY, amplitude: float, side: float = 1.0) -> List[XY]:
    """45-degree trapezoid bump on a straight segment (no arcs).

    Extra length of one bump is ``2a(sqrt(2) - 1) = 0.828a``.
    """
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 4.0 * amplitude + 20.0:
        return []
    ux, uy = dx / L, dy / L
    px, py = -uy * side, ux * side
    a = amplitude
    # Leave enough straight runway on both sides for a 45-degree rise/fall.
    s0 = L * 0.5 - a
    pts = [
        p0,
        (p0[0] + ux * s0, p0[1] + uy * s0),
        (p0[0] + ux * (s0 + a) + px * a, p0[1] + uy * (s0 + a) + py * a),
        (p0[0] + ux * (L - s0 - a) + px * a, p0[1] + uy * (L - s0 - a) + py * a),
        (p0[0] + ux * (L - s0), p0[1] + uy * (L - s0)),
        p1,
    ]
    return pts


#: Trombone amplitude window demanded by the SI spec (45-degree trapezoid).
TROMBONE_AMP_MIN_MIL = 8.0
TROMBONE_AMP_MAX_MIL = 25.0
TROMBONE_AMP_STEPS = (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0)
TROMBONE_GAIN = 0.828          # extra length per mil of amplitude
TROMBONE_MIN_SEG_MIL = 40.0    # shortest straight run worth bending
TROMBONE_SAFETY_MARGIN_MIL = 0.05   # the exact-DRC referee is the final arbiter


def tune_diff_skew(
    board: BoardIR,
    result: RouteResult,
    constraints: object,
    judge: _LocalJudge,
    cfg: SmoothConfig,
    max_bumps: int = 10,
) -> Tuple[List[TrackSeg], Dict[str, object]]:
    """Insert legal 45-degree trombones (8-25 mil) on the shorter branch."""
    nc_map = getattr(constraints, "per_net", {}) or {}
    tracks = list(result.tracks)
    probe_cfg = cfg
    if cfg.safety_margin_mil > TROMBONE_SAFETY_MARGIN_MIL:
        probe_cfg = dataclasses.replace(cfg, safety_margin_mil=TROMBONE_SAFETY_MARGIN_MIL)
    stats = {
        "pairs": 0, "pairs_ok": 0, "trombones": 0,
        "amplitude_range_mil": [TROMBONE_AMP_MIN_MIL, TROMBONE_AMP_MAX_MIL],
        "skew_before": {}, "skew_after": {}, "fail_reason": {},
        "lmin_mil": 4.0 * TROMBONE_AMP_MIN_MIL + 20.0,
    }
    lmin = 4.0 * TROMBONE_AMP_MIN_MIL + 20.0   # 52 mil hard gate, unchanged
    seen: set[str] = set()
    for net, nc in nc_map.items():
        partner = getattr(nc, "diff_partner", "")
        if not partner or net in seen or partner not in nc_map:
            continue
        seen.update((net, partner))
        tol = max(1.0, float(getattr(nc, "max_skew_mil", 5.0) or 5.0))
        len_a, len_b = _net_length(tracks, net), _net_length(tracks, partner)
        if len_a <= 0.0 or len_b <= 0.0:
            continue
        key = f"{net}|{partner}"
        short_net = net if len_a < len_b else partner
        short_len = min(len_a, len_b)
        stats["pairs"] += 1
        stats["skew_before"][key] = round(abs(len_a - len_b), 2)
        # Diagnostic counters: why no bump was applied on the short branch.
        # max_piece covers ALL pieces of the short branch, including ones that
        # never reached the candidate loop because of the 40 mil segment gate;
        # this is the number the real-board re-router needs to see.  Computed
        # ONCE for both the already-pass and failing branches so the two can
        # never drift apart in 口径.
        max_piece = max(
            (_dist(p0, p1)
             for s in tracks if s.net == short_net
             for p0, p1 in zip(s.pts, s.pts[1:])),
            default=0.0,
        )
        skew_before = round(abs(len_a - len_b), 2)
        if abs(len_a - len_b) <= tol:
            stats["pairs_ok"] += 1
            stats["skew_after"][key] = round(abs(len_a - len_b), 2)
            # Already-passing pairs share the exact field shape of failing
            # pairs.  The candidate/reject counters are structurally zero
            # (not-applicable) because the candidate loop is never entered.
            stats["fail_reason"][key] = {
                "reason": "already-pass",
                "short_net": short_net,
                "short_branch_len_mil": round(short_len, 2),
                "max_piece_len_mil": round(max_piece, 2),
                "lmin_mil": lmin,
                "tol_mil": round(tol, 2),
                "candidate_segments": 0,
                "geometry_gate_rejects": 0,
                "local_drc_rejects": 0,
                "legal_bumps": 0,
                "applied_trombones": 0,
                "skew_before_mil": skew_before,
                "skew_after_mil": round(abs(len_a - len_b), 2),
            }
            continue
        geometry_gate = 0
        local_reject = 0
        legal_bumps = 0
        applied_pairs = 0
        for _ in range(max_bumps):
            skew_now = abs(_net_length(tracks, net) - _net_length(tracks, partner))
            if skew_now <= tol:
                break
            need_amp = skew_now / TROMBONE_GAIN
            amps = sorted(
                (a for a in TROMBONE_AMP_STEPS
                 if TROMBONE_AMP_MIN_MIL <= a <= TROMBONE_AMP_MAX_MIL),
                key=lambda a: abs(a - need_amp),
            )[:4]
            candidates = [
                (i, s) for i, s in enumerate(tracks)
                if s.net == short_net and not s.locked
                and s.length_mil >= TROMBONE_MIN_SEG_MIL
            ]
            candidates.sort(key=lambda kv: -kv[1].length_mil)
            best_choice = None      # (resulting_skew, idx, new_seg, added)
            for idx, seg in candidates[:16]:
                for k in range(len(seg.pts) - 1):
                    p0, p1 = seg.pts[k], seg.pts[k + 1]
                    piece = _dist(p0, p1)
                    max_piece = max(max_piece, piece)
                    if piece < lmin:
                        geometry_gate += 1
                        continue
                    for amp in amps:
                        for side in (1.0, -1.0):
                            bump = _trombone_points(p0, p1, amp, side)
                            if not bump:
                                geometry_gate += 1
                                continue
                            new_pts = tuple(seg.pts[:k]) + tuple(bump) + tuple(seg.pts[k + 2:])
                            cand = TrackSeg(seg.net, seg.layer, new_pts, seg.width,
                                            seg.locked, "trombone")
                            # Only the inserted trapezoid is new copper: the rest
                            # of the segment is untouched and was already legal.
                            if not judge.legal_polyline(seg.net, seg.layer, bump, seg.width,
                                                        probe_cfg, exclude=(seg,)):
                                local_reject += 1
                                continue
                            legal_bumps += 1
                            added = TROMBONE_GAIN * amp
                            resulting = abs(skew_now - added)
                            if best_choice is None or resulting < best_choice[0]:
                                best_choice = (resulting, idx, cand, added)
                            if resulting <= tol:
                                break
                        if best_choice is not None and best_choice[0] <= tol:
                            break
                    if best_choice is not None and best_choice[0] <= tol:
                        break
                if best_choice is not None and best_choice[0] <= tol:
                    break
            if best_choice is None:
                break
            resulting, idx, cand, added = best_choice
            if resulting >= skew_now:
                break  # no legal bump improves the skew; stop honestly
            tracks[idx] = cand
            stats["trombones"] += 1
            applied_pairs += 1
        skew = abs(_net_length(tracks, net) - _net_length(tracks, partner))
        stats["skew_after"][key] = round(skew, 2)
        if skew <= tol:
            stats["pairs_ok"] += 1
        # Classify the outcome.  Never relabel a failing pair as passing:
        # pairs_ok/pairs and skew_after are authoritative; fail_reason only
        # explains why no (more) trombone was applied.
        if skew <= tol:
            reason = "already-pass"        # target satisfied (with or without bumps)
        elif not candidates:
            reason = "no-space"            # short branch has no usable segment
        elif legal_bumps and not applied_pairs:
            reason = "no-improvement"      # legal bumps exist but none reduce skew
        elif local_reject and not legal_bumps:
            reason = "rule-conflict"       # local judge denied every candidate
        elif geometry_gate and not legal_bumps:
            reason = "short-leg-fragment < Lmin"  # pieces too short for a bump
        elif applied_pairs:
            reason = "short-leg-fragment < Lmin"  # bumps helped but skew remains
        else:
            reason = "no-space"
        stats["fail_reason"][key] = {
            "reason": reason,
            "short_net": short_net,
            "short_branch_len_mil": round(short_len, 2),
            "max_piece_len_mil": round(max_piece, 2),
            "lmin_mil": lmin,
            "tol_mil": round(tol, 2),
            "candidate_segments": len(candidates),
            "geometry_gate_rejects": geometry_gate,
            "local_drc_rejects": local_reject,
            "legal_bumps": legal_bumps,
            "applied_trombones": applied_pairs,
            "skew_before_mil": stats["skew_before"][key],
            "skew_after_mil": round(skew, 2),
        }
    return tracks, stats


# ---------------------------------------------------------------------------
# Redundant same-net via-pair removal (A -> B -> A)
# ---------------------------------------------------------------------------

def _via_span(v: ViaInst, nl: int) -> Tuple[int, int]:
    end = nl - 1 if v.end_layer < 0 else v.end_layer
    return min(v.start_layer, end), max(v.start_layer, end)


def _track_touches(seg: TrackSeg, xy: XY, tol: float = 1.0) -> bool:
    """Cheap endpoint-only test.

    Router-emitted tracks always terminate at their vias. Buffering every
    segment here made the O(vias^2) via-pair scan take >15 min on hs (thousands
    of geometry objects). Interior taps are deliberately ignored: the worst
    case is simply that a redundant pair is not removed, never an illegal edit.
    """
    x, y = xy
    tol2 = tol * tol
    p0 = seg.pts[0]
    dx = p0[0] - x
    dy = p0[1] - y
    if dx * dx + dy * dy <= tol2:
        return True
    p1 = seg.pts[-1]
    dx = p1[0] - x
    dy = p1[1] - y
    return dx * dx + dy * dy <= tol2


def _reduce_via_pairs(
    board: BoardIR,
    result: RouteResult,
    judge: _LocalJudge,
    cfg: SmoothConfig,
) -> Tuple[List[TrackSeg], List[ViaInst], int]:
    """Collapse `A --via1-- B --via2-- A` detours into one A-layer segment.

    The previous implementation searched for a bridge on the *outer* layer and
    moved it to the inner one, which is the opposite of the emitted topology
    and therefore never matched. Here the short B-layer bridge plus both vias
    are deleted and the two A-layer continuations are joined directly.
    """
    if not cfg.reduce_via_pairs or len(result.vias) < 2:
        return result.tracks, result.vias, 0

    nl = board.num_layers
    tracks: List[TrackSeg] = list(result.tracks)
    vias: List[ViaInst] = list(result.vias)
    removed_vias: set[int] = set()
    removed_tracks: set[int] = set()

    # Spatial hash indices (1.0 mil cells, 3x3 lookup covers Euclidean r <= 1.0
    # with zero false negatives). Replaces O(V^2 * L * T) scans with O(V * L).
    floor = math.floor
    track_grid: Dict[Tuple[str, int], Dict[Tuple[int, int], List[Tuple[int, TrackSeg]]]] = {}

    def _index_track(order_idx: int, seg: TrackSeg) -> None:
        grid = track_grid.setdefault((seg.net, seg.layer), {})
        p0, p1 = seg.pts[0], seg.pts[-1]
        c0 = (floor(p0[0]), floor(p0[1]))
        grid.setdefault(c0, []).append((order_idx, seg))
        c1 = (floor(p1[0]), floor(p1[1]))
        if c1 != c0:
            grid.setdefault(c1, []).append((order_idx, seg))

    for order_idx, seg in enumerate(tracks):
        _index_track(order_idx, seg)
    next_order_idx = len(tracks)

    def _tracks_touching(net: str, layer: int, xy: XY) -> List[TrackSeg]:
        grid = track_grid.get((net, layer))
        if not grid:
            return []
        cx, cy = floor(xy[0]), floor(xy[1])
        found: List[Tuple[int, TrackSeg]] = []
        seen_ord: Optional[set[int]] = None
        for dx in (-1, 0, 1):
            gx = cx + dx
            for dy in (-1, 0, 1):
                bucket = grid.get((gx, cy + dy))
                if not bucket:
                    continue
                for ord_i, seg in bucket:
                    if id(seg) in removed_tracks:
                        continue
                    if not _track_touches(seg, xy):
                        continue
                    if found:
                        if seen_ord is None:
                            seen_ord = {found[0][0]}
                        if ord_i in seen_ord:
                            continue
                        seen_ord.add(ord_i)
                    found.append((ord_i, seg))
        if len(found) > 1:
            found.sort(key=lambda t: t[0])
        return [seg for _, seg in found]

    via_spans: List[Tuple[int, int]] = [_via_span(v, nl) for v in vias]
    all_vias_grid: Dict[Tuple[int, int], List[int]] = {}
    via_span_grid: Dict[Tuple[str, int, int], Dict[Tuple[int, int], List[int]]] = {}
    for k, v in enumerate(vias):
        cell = (floor(v.x), floor(v.y))
        all_vias_grid.setdefault(cell, []).append(k)
        if not v.locked and v.net:
            lo, hi = via_spans[k]
            if hi - lo >= 1:
                via_span_grid.setdefault((v.net, lo, hi), {}).setdefault(cell, []).append(k)

    pads_by_net: Dict[str, List] = {}
    for p in board.pads:
        if p.net:
            pads_by_net.setdefault(p.net, []).append(p)
    pad_trees: Dict[str, STRtree] = {}

    def attachments(v_idx: int, v: ViaInst, allowed: set, lo: int, hi: int) -> bool:
        """Block removal if any copper/pad not participating would be orphaned."""
        x, y = v.x, v.y
        xy = (x, y)
        cx, cy = floor(x), floor(y)
        for li in range(lo, hi + 1):
            grid = track_grid.get((v.net, li))
            if not grid:
                continue
            for dx in (-1, 0, 1):
                gx = cx + dx
                for dy in (-1, 0, 1):
                    bucket = grid.get((gx, cy + dy))
                    if not bucket:
                        continue
                    for _, seg in bucket:
                        sid = id(seg)
                        if sid in allowed or sid in removed_tracks:
                            continue
                        if _track_touches(seg, xy):
                            return True
        pads = pads_by_net.get(v.net)
        if pads:
            if len(pads) > 16:
                ptree = pad_trees.get(v.net)
                if ptree is None:
                    ptree = STRtree([p.shape_geom for p in pads])
                    pad_trees[v.net] = ptree
                pt = Point(xy)
                for pidx in ptree.query(pt, predicate="dwithin", distance=0.61).tolist():
                    if pads[pidx].shape_geom.distance(pt) <= 0.6:
                        return True
            else:
                pt = None
                for p in pads:
                    bx0, by0, bx1, by1 = p.bbox
                    if x < bx0 - 0.6 or x > bx1 + 0.6 or y < by0 - 0.6 or y > by1 + 0.6:
                        continue
                    if pt is None:
                        pt = Point(xy)
                    if p.shape_geom.distance(pt) <= 0.6:
                        return True
        for dx in (-1, 0, 1):
            gx = cx + dx
            for dy in (-1, 0, 1):
                vbucket = all_vias_grid.get((gx, cy + dy))
                if not vbucket:
                    continue
                for k in vbucket:
                    if k == v_idx or k in removed_vias:
                        continue
                    other = vias[k]
                    odx = x - other.x
                    ody = y - other.y
                    if odx * odx + ody * ody <= 1.0:
                        return True
        return False

    for i, v1 in enumerate(vias):
        if i in removed_vias or v1.locked or not v1.net:
            continue
        lo1, hi1 = via_spans[i]
        if hi1 - lo1 < 1:
            continue
        vgrid = via_span_grid.get((v1.net, lo1, hi1))
        if not vgrid:
            continue
        p1 = (v1.x, v1.y)
        common = range(lo1, hi1 + 1)

        # Find only candidate partner vias j > i reachable via a shared track
        # touching v1 on some layer in [lo1..hi1].
        touching_v1: Dict[int, List[TrackSeg]] = {}
        cand_js: set[int] = set()
        for lb in common:
            t_list = _tracks_touching(v1.net, lb, p1)
            touching_v1[lb] = t_list
            for seg in t_list:
                if seg.locked:
                    continue
                for ep in (seg.pts[0], seg.pts[-1]):
                    ecx, ecy = floor(ep[0]), floor(ep[1])
                    for dx in (-1, 0, 1):
                        gx = ecx + dx
                        for dy in (-1, 0, 1):
                            vbucket = vgrid.get((gx, ecy + dy))
                            if not vbucket:
                                continue
                            for j in vbucket:
                                if j > i and j not in removed_vias:
                                    cand_js.add(j)
        if not cand_js:
            continue

        for j in sorted(cand_js):
            if j in removed_vias:
                continue
            v2 = vias[j]
            p2 = (v2.x, v2.y)
            span = _dist(p1, p2)
            if span <= 1.0 or span > cfg.max_via_pair_span_mil:
                continue
            done = False
            for lb in common:
                bridges = [
                    seg for seg in touching_v1[lb]
                    if not seg.locked and id(seg) not in removed_tracks
                    and _track_touches(seg, p2)
                ]
                for bridge in bridges:
                    for la in common:
                        if la == lb:
                            continue
                        cont1 = [
                            seg for seg in touching_v1[la]
                            if seg is not bridge and not seg.locked
                            and id(seg) not in removed_tracks
                        ]
                        if not cont1:
                            continue
                        cont2 = [
                            seg for seg in _tracks_touching(v1.net, la, p2)
                            if seg is not bridge and not seg.locked
                            and id(seg) not in removed_tracks
                        ]
                        if not cont2:
                            continue
                        allowed = {id(bridge), id(cont1[0]), id(cont2[0])}
                        if attachments(i, v1, allowed, lo1, hi1) or attachments(j, v2, allowed, lo1, hi1):
                            continue
                        width = min(bridge.width, cont1[0].width, cont2[0].width)
                        connector = TrackSeg(
                            net=v1.net, layer=la, pts=(p1, p2), width=width,
                            locked=False, source_tag="via_pair_reduced",
                        )
                        if not judge.legal(
                            v1.net, la, connector.to_geom(), cfg,
                            exclude=(bridge, cont1[0], cont2[0]),
                            ignore_drills=(v1, v2),
                        ):
                            continue
                        # Keep both continuations: the new A-layer segment joins
                        # their ends at the former via positions. Only the
                        # short B-layer bridge and the two barrels disappear.
                        removed_tracks.add(id(bridge))
                        tracks.append(connector)
                        _index_track(next_order_idx, connector)
                        next_order_idx += 1
                        removed_vias.update((i, j))
                        done = True
                        break
                    if done:
                        break
                if done:
                    break
            if done:
                break

    if not removed_vias:
        return result.tracks, result.vias, 0
    new_tracks = [seg for seg in tracks if id(seg) not in removed_tracks]
    new_vias = [v for k, v in enumerate(vias) if k not in removed_vias]
    return new_tracks, new_vias, len(removed_vias)


# ---------------------------------------------------------------------------
# v2.1 Fix 3 — Safe, geometry-verified redundant via elimination
# ---------------------------------------------------------------------------

def _seg_distance_to_point(seg: TrackSeg, x: float, y: float) -> float:
    """Exact distance from point (x, y) to the polyline segments of ``seg``."""
    pts = seg.pts
    if len(pts) == 1:
        return math.hypot(pts[0][0] - x, pts[0][1] - y)
    best2 = float("inf")
    for k in range(len(pts) - 1):
        ax, ay = pts[k]
        bx, by = pts[k + 1]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 <= 1e-12:
            t = 0.0
        else:
            t = ((x - ax) * dx + (y - ay) * dy) / l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        px = ax + t * dx
        py = ay + t * dy
        d2 = (x - px) ** 2 + (y - py) ** 2
        if d2 < best2:
            best2 = d2
    return math.sqrt(best2)


def _pad_covers_layer(pads: Sequence[object], layer: int) -> bool:
    return any(layer in (getattr(p, "layers", ()) or ()) for p in pads)


def eliminate_redundant_vias(
    board: BoardIR,
    result: RouteResult,
    judge: Optional[_LocalJudge] = None,
    cfg: Optional[SmoothConfig] = None,
    max_passes: int = 3,
) -> Tuple[List[TrackSeg], List[ViaInst], int]:
    """Remove provably redundant vias without sacrificing connectivity or DRC.

    Runs up to ``max_passes`` convergent iterations of three conservative passes:
      A. **Orphan / single-effective-layer vias**: unlocked vias not on a
         ``pour_net`` that touch 0 tracks (and do not bridge pads on distinct
         layers) or touch tracks on only 1 layer ``L`` with every touching pad
         already present on ``L`` (and no interior track taps on other layers).
      B. **Pad-aware & bridge-fallback via-pair collapse**: ``A --v1-- B --v2-- A``
         detours where either endpoint may sit on a same-net pad as long as that
         pad covers layer ``A`` (so the pad stays connected on ``A`` when both
         vias disappear). Tries straight chord ``(p1, p2)`` first, then the
         existing ``bridge.pts`` moved onto ``A`` if straight is blocked.
      C. **Single-via endpoint bypass**: ``track1(A) --v-- track2(B) -> pad(A)``
         where moving ``track2`` onto ``A`` is locally DRC-legal and keeps the
         pad connected on ``A``.

    All candidate replacements are verified against ``_LocalJudge``; callers
    also verify the final batch under locked ``ExactDRC`` (with per-net
    rollback).
    """
    cfg = cfg or SmoothConfig()
    if not cfg.reduce_via_pairs or not result.vias:
        return list(result.tracks), list(result.vias), 0

    nl = board.num_layers
    pour_nets = set(getattr(board, "pour_nets", ()) or ())
    tracks: List[TrackSeg] = list(result.tracks)
    vias: List[ViaInst] = list(result.vias)
    total_removed = 0

    pads_by_net: Dict[str, List] = {}
    for p in board.pads:
        if p.net:
            pads_by_net.setdefault(p.net, []).append(p)
    pad_trees: Dict[str, STRtree] = {}

    def _pads_at(net: str, xy: XY, tol: float = 0.6) -> List:
        pads = pads_by_net.get(net)
        if not pads:
            return []
        pt = Point(xy)
        if len(pads) > 16:
            tree = pad_trees.get(net)
            if tree is None:
                tree = STRtree([p.shape_geom for p in pads])
                pad_trees[net] = tree
            out = []
            for pidx in tree.query(pt, predicate="dwithin", distance=tol + 0.05).tolist():
                if pads[pidx].shape_geom.distance(pt) <= tol:
                    out.append(pads[pidx])
            return out
        x, y = xy
        out = []
        for p in pads:
            bx0, by0, bx1, by1 = p.bbox
            if x < bx0 - tol or x > bx1 + tol or y < by0 - tol or y > by1 + tol:
                continue
            if p.shape_geom.distance(pt) <= tol:
                out.append(p)
        return out

    floor = math.floor

    for _pass in range(max(1, int(max_passes))):
        if not vias:
            break
        cur_res = RouteResult(
            board_name=result.board_name, tracks=tracks, vias=vias,
            unrouted_pairs=list(result.unrouted_pairs),
        )
        active_judge = judge if (_pass == 0 and judge is not None) else _LocalJudge(board, cur_res)

        removed_vias: set[int] = set()
        removed_tracks: set[int] = set()

        # Full-geometry STRtree per net for interior-tap-safe queries.
        tracks_by_net: Dict[str, List[TrackSeg]] = {}
        for seg in tracks:
            if seg.net and len(seg.pts) >= 2:
                tracks_by_net.setdefault(seg.net, []).append(seg)
        geom_trees: Dict[str, Tuple[STRtree, List[TrackSeg]]] = {}

        def _all_tracks_touching(net: str, xy: XY, tol: float = 1.0) -> List[TrackSeg]:
            """Return every alive same-net track touching ``xy`` (endpoints OR interior)."""
            entry = geom_trees.get(net)
            if entry is None:
                tlist = tracks_by_net.get(net, [])
                if not tlist:
                    return []
                lines = [LineString(s.pts) for s in tlist]
                entry = (STRtree(lines), tlist)
                geom_trees[net] = entry
            tree, tlist = entry
            pt = Point(xy)
            out: List[TrackSeg] = []
            for idx in tree.query(pt, predicate="dwithin", distance=tol + 0.05).tolist():
                seg = tlist[idx]
                if id(seg) in removed_tracks:
                    continue
                if _seg_distance_to_point(seg, xy[0], xy[1]) <= tol + seg.width * 0.5 * 0.05:
                    out.append(seg)
            return out

        def _end_tracks_touching(net: str, layer: int, xy: XY, tol: float = 1.0) -> List[TrackSeg]:
            return [
                s for s in _all_tracks_touching(net, xy, tol)
                if s.layer == layer and _track_touches(s, xy, tol)
            ]

        all_vias_grid: Dict[Tuple[int, int], List[int]] = {}
        for k, v in enumerate(vias):
            all_vias_grid.setdefault((floor(v.x), floor(v.y)), []).append(k)

        def _other_via_at(v_idx: int, xy: XY, tol: float = 1.0) -> bool:
            cx, cy = floor(xy[0]), floor(xy[1])
            tol2 = tol * tol
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for k in all_vias_grid.get((cx + dx, cy + dy), ()):
                        if k == v_idx or k in removed_vias:
                            continue
                        ov = vias[k]
                        if (ov.x - xy[0]) ** 2 + (ov.y - xy[1]) ** 2 <= tol2:
                            return True
            return False

        def _all_tracks_copper_touching(net: str, xy: XY, radius: float) -> List[TrackSeg]:
            """Return every alive same-net track whose copper touches a circle of ``radius`` at ``xy``."""
            entry = geom_trees.get(net)
            if entry is None:
                tlist = tracks_by_net.get(net, [])
                if not tlist:
                    return []
                lines = [LineString(s.pts) for s in tlist]
                entry = (STRtree(lines), tlist)
                geom_trees[net] = entry
            tree, tlist = entry
            pt = Point(xy)
            out: List[TrackSeg] = []
            # Query conservatively with radius + generous max half-width margin.
            for idx in tree.query(pt, predicate="dwithin", distance=radius + 60.0).tolist():
                seg = tlist[idx]
                if id(seg) in removed_tracks:
                    continue
                if _seg_distance_to_point(seg, xy[0], xy[1]) <= radius + seg.width * 0.5 + 0.5:
                    out.append(seg)
            return out

        def _pads_copper_at(net: str, xy: XY, radius: float) -> List:
            return _pads_at(net, xy, tol=radius + 0.5)

        def _extra_attachment_blocks(
            v_idx: int, v: ViaInst, allowed_ids: set[int], target_layer: Optional[int],
        ) -> bool:
            """True if removing ``v`` would orphan an unparticipating track, via, or pad.

            Checks the via's **full copper radius** (``diameter/2``) so a
            track or pad electrically joined through the annular ring is never
            silently severed.  A same-net pad at ``v`` does NOT block removal
            when ``target_layer`` is in ``pad.layers``, because the replacement
            copper on ``target_layer`` keeps that pad connected on its own layer!
            """
            xy = (v.x, v.y)
            vr = max(1.0, float(v.diameter) * 0.5)
            if _other_via_at(v_idx, xy):
                return True
            for seg in _all_tracks_copper_touching(v.net, xy, vr):
                if id(seg) not in allowed_ids:
                    return True
            if target_layer is not None:
                for p in _pads_copper_at(v.net, xy, vr):
                    if target_layer not in (getattr(p, "layers", ()) or ()):
                        return True
            else:
                if _pads_copper_at(v.net, xy, vr):
                    return True
            return False

        # --- Pass A: orphan / single-effective-layer vias ---
        for i, v in enumerate(vias):
            if i in removed_vias or v.locked or not v.net or v.net in pour_nets:
                continue
            xy = (v.x, v.y)
            vr = max(1.0, float(v.diameter) * 0.5)
            if _other_via_at(i, xy):
                continue
            touching = _all_tracks_copper_touching(v.net, xy, vr)
            tpads = _pads_copper_at(v.net, xy, vr)
            track_layers = {s.layer for s in touching}
            if len(track_layers) == 0:
                # Keep only if bridging two distinct pads with disjoint layers.
                if len(tpads) >= 2:
                    shared = set(getattr(tpads[0], "layers", ()) or ())
                    for p in tpads[1:]:
                        shared &= set(getattr(p, "layers", ()) or ())
                    if not shared:
                        continue
                removed_vias.add(i)
            elif len(track_layers) == 1:
                only_layer = next(iter(track_layers))
                # Safe iff every pad touching the copper ring already covers `only_layer`.
                if all(only_layer in (getattr(p, "layers", ()) or ()) for p in tpads):
                    removed_vias.add(i)

        # --- Pass B: pad-aware & bridge-fallback A -> B -> A collapse ---
        def _register_new_track(seg: TrackSeg) -> None:
            tracks.append(seg)
            tracks_by_net.setdefault(seg.net, []).append(seg)
            # Invalidate lazy STRtree for this net so subsequent queries see it.
            geom_trees.pop(seg.net, None)

        def _try_candidate_paths(
            net: str, layer: int, p1: XY, p2: XY, bridge_pts: Sequence[XY],
            width: float, exclude: Sequence[object], ignore_drills: Sequence[object],
        ) -> Optional[Tuple[XY, ...]]:
            # 1) Direct straight chord (shortest, cleanest)
            straight = (p1, p2)
            if active_judge.legal_polyline(
                net, layer, straight, width, cfg,
                exclude=exclude, ignore_drills=ignore_drills,
            ):
                return straight
            # 2) Existing bridge polyline moved onto layer `layer`
            if len(bridge_pts) > 2:
                bpts = tuple(bridge_pts)
                if active_judge.legal_polyline(
                    net, layer, bpts, width, cfg,
                    exclude=exclude, ignore_drills=ignore_drills,
                ):
                    return bpts
            return None

        # Precompute endpoint -> via indices map for fast partner lookup.
        via_spans = [_via_span(v, nl) for v in vias]
        for i, v1 in enumerate(vias):
            if i in removed_vias or v1.locked or not v1.net or v1.net in pour_nets:
                continue
            lo1, hi1 = via_spans[i]
            if hi1 - lo1 < 1:
                continue
            p1 = (v1.x, v1.y)
            t1_all = _all_tracks_touching(v1.net, p1)
            if not t1_all:
                continue
            pads1 = _pads_at(v1.net, p1)
            # Find unlocked candidate bridge tracks starting/ending at v1.
            bridges_at_v1 = [
                s for s in t1_all
                if not s.locked and id(s) not in removed_tracks and _track_touches(s, p1)
            ]
            collapsed = False
            for bridge in bridges_at_v1:
                if id(bridge) in removed_tracks:
                    continue
                lb = bridge.layer
                if not (lo1 <= lb <= hi1):
                    continue
                span = bridge.length_mil
                if span <= 1.0 or span > cfg.max_via_pair_span_mil:
                    continue
                # Find partner via j at the other endpoint of `bridge`.
                ep0, ep1 = bridge.pts[0], bridge.pts[-1]
                other_ep = ep1 if _dist(ep0, p1) <= _dist(ep1, p1) else ep0
                ocx, ocy = floor(other_ep[0]), floor(other_ep[1])
                partner_js: List[int] = []
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for j in all_vias_grid.get((ocx + dx, ocy + dy), ()):
                            if j == i or j in removed_vias:
                                continue
                            vj = vias[j]
                            if vj.locked or vj.net != v1.net:
                                continue
                            if (vj.x - other_ep[0]) ** 2 + (vj.y - other_ep[1]) ** 2 <= 1.0:
                                loj, hij = via_spans[j]
                                if loj == lo1 and hij == hi1:
                                    partner_js.append(j)
                for j in partner_js:
                    if j in removed_vias:
                        continue
                    v2 = vias[j]
                    p2 = (v2.x, v2.y)
                    pads2 = _pads_at(v1.net, p2)
                    # Try every layer `la != lb` spanned by both vias.
                    for la in range(lo1, hi1 + 1):
                        if la == lb:
                            continue
                        cont1 = [
                            s for s in _end_tracks_touching(v1.net, la, p1)
                            if s is not bridge and not s.locked and id(s) not in removed_tracks
                        ]
                        cont2 = [
                            s for s in _end_tracks_touching(v1.net, la, p2)
                            if s is not bridge and not s.locked and id(s) not in removed_tracks
                        ]
                        # Each end must be anchored on layer `la` by either a
                        # continuation track or a same-net pad covering `la`.
                        anchor1_ok = bool(cont1) or (pads1 and _pad_covers_layer(pads1, la))
                        anchor2_ok = bool(cont2) or (pads2 and _pad_covers_layer(pads2, la))
                        if not (anchor1_ok and anchor2_ok):
                            continue
                        allowed: set[int] = {id(bridge)}
                        exclude_list: List[object] = [bridge]
                        widths = [bridge.width]
                        if cont1:
                            allowed.add(id(cont1[0]))
                            exclude_list.append(cont1[0])
                            widths.append(cont1[0].width)
                        if cont2:
                            allowed.add(id(cont2[0]))
                            exclude_list.append(cont2[0])
                            widths.append(cont2[0].width)
                        # Block if any extra track, via, or non-`la` pad is attached
                        # to either endpoint OR taps the interior of `bridge`!
                        if _extra_attachment_blocks(i, v1, allowed, la):
                            continue
                        if _extra_attachment_blocks(j, v2, allowed, la):
                            continue
                        # Check interior of `bridge` against any third via/pad.
                        br_line = LineString(bridge.pts)
                        br_pad_cands = False
                        bx0, by0, bx1, by1 = br_line.bounds
                        br_r = max(1.0, bridge.width * 0.5 + 0.5)
                        for p in pads_by_net.get(v1.net, ()):
                            if p in pads1 or p in pads2:
                                continue
                            if lb not in (getattr(p, "layers", ()) or ()):
                                continue
                            pbx0, pby0, pbx1, pby1 = p.bbox
                            if pbx1 < bx0 - br_r or pbx0 > bx1 + br_r or pby1 < by0 - br_r or pby0 > by1 + br_r:
                                continue
                            if br_line.distance(p.shape_geom) <= br_r:
                                br_pad_cands = True
                                break
                        if br_pad_cands:
                            continue
                        br_via_tap = False
                        for k_v, ov in enumerate(vias):
                            if k_v == i or k_v == j or k_v in removed_vias:
                                continue
                            if ov.net != v1.net:
                                continue
                            ovr = max(1.0, ov.diameter * 0.5) + br_r
                            if ov.x < bx0 - ovr or ov.x > bx1 + ovr or ov.y < by0 - ovr or ov.y > by1 + ovr:
                                continue
                            if _seg_distance_to_point(bridge, ov.x, ov.y) <= ovr:
                                br_via_tap = True
                                break
                        if br_via_tap:
                            continue
                        width = min(widths)
                        cand_pts = _try_candidate_paths(
                            v1.net, la, p1, p2, bridge.pts, width,
                            exclude=exclude_list, ignore_drills=(v1, v2),
                        )
                        if cand_pts is None:
                            continue
                        connector = TrackSeg(
                            net=v1.net, layer=la, pts=cand_pts, width=width,
                            locked=False, source_tag="via_pair_reduced",
                        )
                        removed_tracks.add(id(bridge))
                        _register_new_track(connector)
                        removed_vias.update((i, j))
                        collapsed = True
                        break
                    if collapsed:
                        break
                if collapsed:
                    break

        # --- Pass C: single-via endpoint bypass (track(la) --via-- track(lb) -> pad(la)) ---
        for i, v in enumerate(vias):
            if i in removed_vias or v.locked or not v.net or v.net in pour_nets:
                continue
            p = (v.x, v.y)
            if _other_via_at(i, p):
                continue
            if _pads_at(v.net, p):
                continue
            touching = _all_tracks_touching(v.net, p)
            if len(touching) != 2:
                continue
            s1, s2 = touching
            if s1.layer == s2.layer or s1.locked or s2.locked:
                continue
            if id(s1) in removed_tracks or id(s2) in removed_tracks:
                continue
            if not (_track_touches(s1, p) and _track_touches(s2, p)):
                continue
            # Try moving either track onto the other's layer if its far end sits
            # on a pad covering that target layer (and nothing else).
            moved = False
            for src, dst in ((s2, s1), (s1, s2)):
                target_layer = dst.layer
                far_pt = src.pts[-1] if _dist(src.pts[0], p) <= _dist(src.pts[-1], p) else src.pts[0]
                far_pads = _pads_at(v.net, far_pt)
                if not far_pads or not _pad_covers_layer(far_pads, target_layer):
                    continue
                # Ensure `far_pt` has no other track on src.layer or via requiring src.layer.
                if _other_via_at(-1, far_pt):
                    continue
                far_tracks = [t for t in _all_tracks_touching(v.net, far_pt) if t is not src]
                if any(t.layer != target_layer for t in far_tracks):
                    continue
                if not active_judge.legal_polyline(
                    v.net, target_layer, src.pts, src.width, cfg,
                    exclude=(src, dst), ignore_drills=(v,),
                ):
                    continue
                repl = TrackSeg(
                    net=src.net, layer=target_layer, pts=src.pts, width=src.width,
                    locked=False, source_tag="via_bypass_reduced",
                )
                removed_tracks.add(id(src))
                _register_new_track(repl)
                removed_vias.add(i)
                moved = True
                break
            if moved:
                continue

        if not removed_vias:
            break
        tracks = [seg for seg in tracks if id(seg) not in removed_tracks]
        vias = [v for k, v in enumerate(vias) if k not in removed_vias]
        total_removed += len(removed_vias)

    return tracks, vias, total_removed


# ---------------------------------------------------------------------------
# Final monotone DRC legalization (removal only — never inject copper)
# ---------------------------------------------------------------------------

def _build_static_legalize_cache(board: BoardIR) -> dict:
    """Precompute immutable board geometries once per ``enforce_zero_clearance`` call."""
    nl = board.num_layers
    pad_drill_pads = [p for p in board.pads if p.drill_diameter > 0]
    pad_hole_nets: List[str] = [p.net or f"__H{p.pad_id}" for p in pad_drill_pads]
    pad_hole_xy: List[Tuple[float, float, float]] = [
        (p.x, p.y, p.drill_diameter * 0.5) for p in pad_drill_pads
    ]
    pad_hole_geoms = _batch_circle_geoms(
        [p.x for p in pad_drill_pads],
        [p.y for p in pad_drill_pads],
        [p.drill_diameter * 0.5 for p in pad_drill_pads],
        quad_segs=10,
    )

    fixed_vias = board.fixed_vias
    fv_drill_geoms = _batch_circle_geoms(
        [v.x for v in fixed_vias],
        [v.y for v in fixed_vias],
        [v.drill * 0.5 for v in fixed_vias],
        quad_segs=12,
    )
    fv_copper_geoms = _batch_circle_geoms(
        [v.x for v in fixed_vias],
        [v.y for v in fixed_vias],
        [v.diameter * 0.5 for v in fixed_vias],
        quad_segs=12,
    )

    static_drills: List[Tuple[str, float, float, BaseGeometry]] = [
        (net, x, y, g) for net, (x, y, _), g in zip(pad_hole_nets, pad_hole_xy, pad_hole_geoms)
    ]
    for v, dg in zip(fixed_vias, fv_drill_geoms):
        static_drills.append((v.net, v.x, v.y, dg))

    static_copper: Dict[int, List[Tuple[str, BaseGeometry]]] = {li: [] for li in range(nl)}
    for p in board.pads:
        pnet = p.net or f"__P{p.pad_id}"
        for li in p.layers:
            if li in static_copper:
                static_copper[li].append((pnet, p.shape_geom))
    if board.fixed_tracks:
        fixed_geoms = _batch_track_geoms(board.fixed_tracks)
        for seg, geom in zip(board.fixed_tracks, fixed_geoms):
            if seg.layer in static_copper:
                static_copper[seg.layer].append((seg.net, geom))
    for v, cg in zip(fixed_vias, fv_copper_geoms):
        end = nl - 1 if v.end_layer < 0 else v.end_layer
        for li in range(min(v.start_layer, end), max(v.start_layer, end) + 1):
            if li in static_copper:
                static_copper[li].append((v.net, cg))

    ko_by_layer: Dict[int, List[BaseGeometry]] = {}
    ko_all_geoms: List[BaseGeometry] = []
    ko_all_layers: List[set] = []
    for ko in board.keepouts:
        ko_all_geoms.append(ko.geom)
        ko_all_layers.append(set(ko.layers))
        for li in ko.layers:
            ko_by_layer.setdefault(li, []).append(ko.geom)
    ko_trees = {li: STRtree(geoms) for li, geoms in ko_by_layer.items() if geoms}
    ko_all_tree = STRtree(ko_all_geoms) if ko_all_geoms else None

    return {
        "pad_hole_nets": pad_hole_nets,
        "pad_hole_xy": pad_hole_xy,
        "pad_hole_geoms": pad_hole_geoms,
        "static_drills": static_drills,
        "static_copper": static_copper,
        "ko_by_layer": ko_by_layer,
        "ko_trees": ko_trees,
        "ko_all_geoms": ko_all_geoms,
        "ko_all_layers": ko_all_layers,
        "ko_all_tree": ko_all_tree,
    }


def _drill_clearance_offenders(
    board: BoardIR,
    tracks: List[TrackSeg],
    vias: List[ViaInst],
    eps_mil: float = 0.08,
    seg_geoms: Optional[List[BaseGeometry]] = None,
    via_copper: Optional[List[BaseGeometry]] = None,
    via_drills: Optional[List[Optional[BaseGeometry]]] = None,
    _static_cache: Optional[dict] = None,
) -> Tuple[set, set]:
    """Exact `Hole to *` audit for routed copper, returning ``(track_ids, via_ids)``.

    ExactDRC measures `Hole to Pad` / `Hole to Track` / `Hole to Via` from the
    DRILL barrel, which on fine-pitch boards is stricter than the annular copper
    ring.  These classes MUST be resolved by exact geometry: a ``DRCViolation``
    only carries the midpoint of two centroids, which for a large pad can sit
    hundreds of mil away from both primitives and therefore cannot be mapped
    back to the offender by proximity.
    """
    r = board.rules
    req = r.clearance_hole_track - eps_mil
    nl = board.num_layers

    if via_drills is None:
        via_drills = _batch_circle_geoms(
            [v.x for v in vias], [v.y for v in vias], [v.drill * 0.5 for v in vias], quad_segs=12
        ) if vias else []
    if via_copper is None:
        via_copper = _batch_circle_geoms(
            [v.x for v in vias], [v.y for v in vias], [v.diameter * 0.5 for v in vias], quad_segs=12
        ) if vias else []
    routed_geoms = seg_geoms if seg_geoms is not None else _batch_track_geoms(tracks)

    if _static_cache is None:
        _static_cache = _build_static_legalize_cache(board)

    drills: List[Tuple[str, float, float, BaseGeometry]] = list(_static_cache["static_drills"])
    resolved_via_drills: List[BaseGeometry] = []
    for v, dg in zip(vias, via_drills):
        g = dg if dg is not None else v.drill_geom()
        resolved_via_drills.append(g)
        drills.append((v.net, v.x, v.y, g))
    dtree = STRtree([g for _, _, _, g in drills]) if drills else None

    static_copper: Dict[int, List[Tuple[str, BaseGeometry]]] = _static_cache["static_copper"]
    copper: Dict[int, List[Tuple[str, BaseGeometry]]] = {
        li: list(static_copper[li]) for li in range(nl)
    }
    for seg, geom in zip(tracks, routed_geoms):
        if seg.layer in copper:
            copper[seg.layer].append((seg.net, geom))
    for v, cg in zip(vias, via_copper):
        end = nl - 1 if v.end_layer < 0 else v.end_layer
        for li in range(min(v.start_layer, end), max(v.start_layer, end) + 1):
            if li in copper:
                copper[li].append((v.net, cg))
    ctrees = {li: (STRtree([g for _, g in items]) if items else None) for li, items in copper.items()}

    bad_tracks: set = set()
    bad_vias: set = set()

    # 1) routed track copper grazing a foreign barrel (`Hole to Track`)
    if dtree is not None and routed_geoms:
        pairs = dtree.query(routed_geoms, predicate="dwithin", distance=req)
        if pairs.size:
            for i, idx in zip(pairs[0].tolist(), pairs[1].tolist()):
                if i in bad_tracks:
                    continue
                dnet, _, _, dgeom = drills[idx]
                if dnet == tracks[i].net:
                    continue
                if routed_geoms[i].distance(dgeom) < req:
                    bad_tracks.add(i)

    # 2) routed via barrel grazing foreign copper (`Hole to Pad/Track/Via`)
    if vias:
        vias_by_layer: Dict[int, List[int]] = {}
        for j, via in enumerate(vias):
            end = nl - 1 if via.end_layer < 0 else via.end_layer
            for li in range(min(via.start_layer, end), max(via.start_layer, end) + 1):
                if ctrees.get(li) is not None:
                    vias_by_layer.setdefault(li, []).append(j)
        for li, v_indices in vias_by_layer.items():
            tree = ctrees[li]
            assert tree is not None
            c_items = copper[li]
            q_geoms = [resolved_via_drills[j] for j in v_indices]
            pairs = tree.query(q_geoms, predicate="dwithin", distance=req)
            if pairs.size:
                for local_k, cidx in zip(pairs[0].tolist(), pairs[1].tolist()):
                    j = v_indices[local_k]
                    if j in bad_vias:
                        continue
                    cnet, cgeom = c_items[cidx]
                    if cnet == vias[j].net:
                        continue
                    if resolved_via_drills[j].distance(cgeom) < req:
                        bad_vias.add(j)

        # 3) the other direction: routed via ring grazing someone else's barrel
        if dtree is not None:
            rem_j = [j for j in range(len(vias)) if j not in bad_vias]
            if rem_j:
                rem_cg = [via_copper[j] for j in rem_j]
                pairs = dtree.query(rem_cg, predicate="dwithin", distance=req)
                if pairs.size:
                    for local_k, didx in zip(pairs[0].tolist(), pairs[1].tolist()):
                        j = rem_j[local_k]
                        if j in bad_vias:
                            continue
                        dnet, dx, dy, dgeom = drills[didx]
                        via = vias[j]
                        if dnet == via.net:
                            continue
                        ddx = dx - via.x
                        ddy = dy - via.y
                        if ddx * ddx + ddy * ddy < 0.0025:
                            continue  # own barrel
                        if via_copper[j].distance(dgeom) < req:
                            bad_vias.add(j)

    return bad_tracks, bad_vias


def enforce_zero_clearance(
    board: BoardIR,
    result: RouteResult,
    max_passes: int = 8,
    probe_radius_mil: float = 45.0,
) -> Tuple[RouteResult, dict]:
    """Drop exact-DRC-illegal copper until no clearance / dangling violation remains.

    Removal is monotone: it can never create a new short. Disconnected pads are
    reported honestly as `Unconnected Pin` instead of being patched with
    conflicting wire. This is the last guard before any SES is exported.
    """
    tracks = list(result.tracks)
    vias = list(result.vias)
    unrouted = [tuple(p) for p in result.unrouted_pairs]
    removed_tracks: List[str] = []
    removed_vias: int = 0
    rounds = 0

    # Build static board caches and routed geometries ONCE before the pass loop;
    # tracks and vias are only ever popped, never mutated.
    static_cache = _build_static_legalize_cache(board)
    seg_geoms = _batch_track_geoms(tracks)
    via_copper = _batch_circle_geoms(
        [v.x for v in vias], [v.y for v in vias], [v.diameter * 0.5 for v in vias], quad_segs=12
    ) if vias else []
    via_drills: List[Optional[BaseGeometry]] = [None] * len(vias)
    drill_v_idx = [j for j, v in enumerate(vias) if v.drill > 0]
    if drill_v_idx:
        vd_geoms = _batch_circle_geoms(
            [vias[j].x for j in drill_v_idx],
            [vias[j].y for j in drill_v_idx],
            [vias[j].drill * 0.5 for j in drill_v_idx],
            quad_segs=12,
        )
        for j, dg in zip(drill_v_idx, vd_geoms):
            via_drills[j] = dg
    spans: List[Tuple[int, int]] = []
    for v in vias:
        vend = board.num_layers - 1 if v.end_layer < 0 else v.end_layer
        spans.append((min(v.start_layer, vend), max(v.start_layer, vend)))

    ko_req = board.rules.clearance_keepout - 0.08
    hole_req = board.rules.clearance_hole_hole - 0.08
    ko_trees: Dict[int, STRtree] = static_cache["ko_trees"]
    ko_by_layer: Dict[int, List[BaseGeometry]] = static_cache["ko_by_layer"]
    ko_all_tree: Optional[STRtree] = static_cache["ko_all_tree"]
    ko_all_geoms: List[BaseGeometry] = static_cache["ko_all_geoms"]
    ko_all_layers: List[set] = static_cache["ko_all_layers"]
    pad_hole_nets: List[str] = static_cache["pad_hole_nets"]
    pad_hole_xy: List[Tuple[float, float, float]] = static_cache["pad_hole_xy"]
    pad_hole_geoms: List[BaseGeometry] = static_cache["pad_hole_geoms"]
    n_pad_holes = len(pad_hole_geoms)

    def _drop_indices(drop_t_idx: Iterable[int], drop_v_idx: Iterable[int]) -> None:
        nonlocal removed_vias
        for i in sorted(drop_t_idx, reverse=True):
            removed_tracks.append(tracks[i].net)
            tracks.pop(i)
            seg_geoms.pop(i)
        for j in sorted(drop_v_idx, reverse=True):
            vias.pop(j)
            via_copper.pop(j)
            via_drills.pop(j)
            spans.pop(j)
            removed_vias += 1

    for _ in range(max_passes):
        # Locked copper is exempt inside ExactDRC, but SES export/import drops
        # the lock flag. Enforce the keepout rule here for *all* copper so the
        # on-disk SES passes the same referee with identical semantics.
        locked_ko_conflicts: set[int] = set()
        bad_vias: set[int] = set()
        if ko_trees and tracks:
            tracks_by_layer: Dict[int, List[int]] = {}
            for i, seg in enumerate(tracks):
                if seg.layer in ko_trees:
                    tracks_by_layer.setdefault(seg.layer, []).append(i)
            for li, t_indices in tracks_by_layer.items():
                ktree = ko_trees[li]
                kgeoms = ko_by_layer[li]
                q_geoms = [seg_geoms[i] for i in t_indices]
                pairs = ktree.query(q_geoms, predicate="dwithin", distance=ko_req)
                if pairs.size:
                    for local_k, kidx in zip(pairs[0].tolist(), pairs[1].tolist()):
                        ti = t_indices[local_k]
                        if ti in locked_ko_conflicts:
                            continue
                        if seg_geoms[ti].distance(kgeoms[kidx]) < ko_req:
                            locked_ko_conflicts.add(ti)

        if ko_all_tree is not None and vias:
            pairs = ko_all_tree.query(via_copper, predicate="dwithin", distance=ko_req)
            if pairs.size:
                for j, kidx in zip(pairs[0].tolist(), pairs[1].tolist()):
                    if j in bad_vias:
                        continue
                    lo, hi = spans[j]
                    klayers = ko_all_layers[kidx]
                    if any(l in klayers for l in range(lo, hi + 1)):
                        if via_copper[j].distance(ko_all_geoms[kidx]) < ko_req:
                            bad_vias.add(j)

        # Hole-to-hole audit via bulk STRtree over drill CENTRES + Euclidean filter.
        active_via_holes = [j for j in range(len(vias)) if j not in bad_vias and via_drills[j] is not None]
        if active_via_holes:
            hole_nets: List[str] = list(pad_hole_nets)
            hole_geoms: List[BaseGeometry] = list(pad_hole_geoms)
            hole_xy: List[Tuple[float, float, float]] = list(pad_hole_xy)
            via_idx_of_hole: List[int] = []
            for j, v in enumerate(vias):
                dg = via_drills[j]
                if dg is not None:
                    hole_nets.append(v.net)
                    hole_geoms.append(dg)
                    hole_xy.append((v.x, v.y, 0.5 * v.drill))
                    via_idx_of_hole.append(j)
            h_xs = np.asarray([x for x, _, _ in hole_xy], dtype=np.float64)
            h_ys = np.asarray([y for _, y, _ in hole_xy], dtype=np.float64)
            hole_tree = STRtree(shapely.points(h_xs, h_ys))
            max_hole_r = max((r for _, _, r in hole_xy), default=0.0)
            query_r = hole_req + 2.0 * max_hole_r + 0.01
            q_xs = np.asarray([vias[j].x for j in active_via_holes], dtype=np.float64)
            q_ys = np.asarray([vias[j].y for j in active_via_holes], dtype=np.float64)
            pairs = hole_tree.query(shapely.points(q_xs, q_ys), predicate="dwithin", distance=query_r)
            if pairs.size:
                for local_k, k in zip(pairs[0].tolist(), pairs[1].tolist()):
                    j = active_via_holes[local_k]
                    if j in bad_vias:
                        continue
                    via = vias[j]
                    dg = via_drills[j]
                    if dg is None:
                        continue
                    hx, hy, hr = hole_xy[k]
                    dx = via.x - hx
                    dy = via.y - hy
                    r_sum = 0.5 * via.drill + hr + hole_req
                    if dx * dx + dy * dy >= r_sum * r_sum:
                        continue
                    if k < n_pad_holes:
                        if hole_nets[k] != via.net and dg.distance(hole_geoms[k]) < hole_req:
                            bad_vias.add(j)
                        continue
                    other_j = via_idx_of_hole[k - n_pad_holes]
                    if other_j <= j:
                        continue
                    if spans[j][0] > spans[other_j][1] or spans[other_j][0] > spans[j][1]:
                        continue
                    if dg.distance(hole_geoms[k]) < hole_req:
                        bad_vias.add(j)  # keep the later via, drop this one

        if locked_ko_conflicts or bad_vias:
            _drop_indices(locked_ko_conflicts, bad_vias)
            rounds += 1
            continue

        # Exact `Hole to *` audit.  The referee measures these from the drill
        # barrel, and a violation record only carries a centroid midpoint that
        # cannot be mapped back to the offender, so resolve them geometrically.
        bad_trk_drills, bad_via_drills = _drill_clearance_offenders(
            board, tracks, vias,
            seg_geoms=seg_geoms, via_copper=via_copper, via_drills=via_drills,
            _static_cache=static_cache,
        )
        if bad_trk_drills or bad_via_drills:
            _drop_indices(bad_trk_drills, bad_via_drills)
            rounds += 1
            continue

        # S5-C: reuse the upstream report only when its strong-equality key
        # still matches this exact geometry. ``rounds == 0`` alone only proves
        # this pass dropped nothing; it cannot prove the report describes the
        # same copper (it may be stale or from a different judge 口径).
        judged_geometry = RouteResult(
            board_name=result.board_name, tracks=tracks, vias=vias,
            unrouted_pairs=unrouted,
        )
        rep = reusable_report(board, judged_geometry, result.drc_report)
        if rep is None:
            rep = check_board_drc(board, judged_geometry)
        bad = [
            v for v in rep.violations
            if v.category.startswith("Clearance Error") or v.sub_type == "Dangling Copper"
        ]
        if not bad:
            break
        rounds += 1
        drop_t: set[int] = set()
        drop_v: set[int] = set()

        # Cached proximity indices for mapping referee violations back onto
        # concrete primitives. Query order is sorted so the deterministic
        # "first offender wins" behaviour is unchanged.
        track_tree = STRtree(seg_geoms) if seg_geoms else None
        via_probe: List[Tuple[int, BaseGeometry]] = []
        for j, via in enumerate(vias):
            via_probe.append((j, via_copper[j]))
            if via_drills[j] is not None:
                via_probe.append((j, via_drills[j]))
        via_tree = STRtree([g for _, g in via_probe]) if via_probe else None

        for v in bad:
            pt = Point(v.x, v.y)
            if v.sub_type == "Dangling Copper":
                for i, seg in enumerate(tracks):
                    if seg.net == v.net_a and any(_dist(p, (v.x, v.y)) <= 1.0 for p in seg.pts):
                        drop_t.add(i)
                        break
                for j, via in enumerate(vias):
                    if via.net == v.net_a and _dist((via.x, via.y), (v.x, v.y)) <= 1.0:
                        drop_v.add(j)
                continue

            # Keepout violations report the midpoint of two centroids, which
            # can be far away from the actual trace. Resolve the offending
            # (track, keepout) pair directly by geometric distance instead.
            if v.sub_type == "Slot Region to Copper":
                for i, (seg, g) in enumerate(zip(tracks, seg_geoms)):
                    if v.net_a and seg.net != v.net_a:
                        continue
                    ktree = ko_trees.get(seg.layer)
                    if ktree is None:
                        continue
                    kgeoms = ko_by_layer[seg.layer]
                    for kidx in ktree.query(g, predicate="dwithin", distance=ko_req).tolist():
                        if g.distance(kgeoms[kidx]) < ko_req:
                            drop_t.add(i)
                            break
                continue
            radius = probe_radius_mil
            best = None
            if track_tree is not None:
                for raw_idx in sorted(track_tree.query(pt, predicate="dwithin", distance=radius).tolist()):
                    seg = tracks[raw_idx]
                    if v.net_a and seg.net != v.net_a and seg.net != v.net_b:
                        continue
                    d = seg_geoms[raw_idx].distance(pt)
                    if d <= radius and (best is None or d < best[0]):
                        best = (d, raw_idx)
            if best is not None:
                drop_t.add(best[1])
            elif via_tree is not None:
                for raw_idx in sorted(via_tree.query(pt, predicate="dwithin", distance=radius).tolist()):
                    j, geom = via_probe[raw_idx]
                    via = vias[j]
                    # A via can be on either side of the pair, so accept net_b too.
                    if v.net_a and via.net != v.net_a and via.net != v.net_b:
                        continue
                    if geom.distance(pt) <= radius:
                        drop_v.add(j)
                        break

        if not drop_t and not drop_v:
            break
        _drop_indices(drop_t, drop_v)
        # Honest bookkeeping: the affected nets now have one fewer routed edge.
        for net in set(removed_tracks):
            pids = board.nets.get(net, [])
            if len(pids) >= 2:
                pair = (net, pids[0], pids[1])
                if pair not in unrouted:
                    unrouted.append(pair)

    out = RouteResult(
        board_name=result.board_name, tracks=tracks, vias=vias,
        unrouted_pairs=unrouted, drc_report=None, telemetry=dict(result.telemetry),
    )
    return out, {
        "rounds": rounds,
        "tracks_removed": len(removed_tracks),
        "vias_removed": removed_vias,
        "nets_affected": sorted(set(removed_tracks)),
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def smooth_route(
    board: BoardIR,
    result: RouteResult,
    cfg: Optional[SmoothConfig] = None,
    constraints: Optional[object] = None,
    dense_regions: Optional[Sequence[BaseGeometry]] = None,
    fpc_mode: bool = False,
    baseline_drc: Optional[DRCReport] = None,
    enable_diff_skew: bool = True,
) -> Tuple[RouteResult, SmoothReport]:
    """Return a legally smoothed copy of ``result`` (input is never mutated).

    The function always returns a result that is no worse than the input under
    the locked ExactDRC referee.

    F1: ``baseline_drc`` (when supplied by the caller, e.g. the pipeline's
    already-computed S6-2 baseline) is accepted only if it used the same
    ``check_board_drc`` defaults as the re-judge below.  Otherwise ``before``
    is recomputed here.  This removes the stale/stale-口径 drift that made a
    no-op batch report ``reverted=true`` while ``drc_before == drc_after``.
    ``applied`` now means "geometry changed and was accepted"; "no change"
    and "true regression rollback" are distinct reason codes.
    """
    cfg = cfg or SmoothConfig()
    t0 = time.perf_counter()
    report = SmoothReport(enabled=cfg.enabled)
    report.original_tracks = len(result.tracks)
    report.original_vias = len(result.vias)
    report.original_length_mil = sum(s.length_mil for s in result.tracks)

    if not cfg.enabled:
        report.reason = "disabled"
        report.smoothed_length_mil = report.original_length_mil
        report.elapsed_sec = time.perf_counter() - t0
        return result, report

    if cfg.verify_exact_drc:
        # F1: only the caller's explicitly supplied baseline (the pipeline's
        # S6-2 single adjudication) may be reused, and only if it declares the
        # exact same judge parameters.  A generic ``result.drc_report`` from a
        # different call site (CLI include_fixed=False, stale SES import, ...)
        # is NEVER silently treated as the before-judgement basis.
        # S5-C: additionally require a strong-equality key match against this
        # exact result geometry; an old basis with identical counters but
        # different copper must be re-judged.
        before = reusable_report(board, result, baseline_drc)
        if before is None:
            before = check_board_drc(board, result)
            mark_reusable(before, board, result)
    else:
        before = None
    report.drc_before = _drc_counts(before)

    # 2026-12-25 Q3: the permissive _merge_chains join creates non-45 pad-exit
    # tails that dragged 45/90 compliance down (M1 84.3% -> 70.9%). Keeping the
    # PathFinder chains intact preserves corners and lets the legal smoothed
    # shortcut/miter passes improve compliance with zero DRC regression.
    base_tracks = list(result.tracks)
    base = RouteResult(
        board_name=result.board_name, tracks=base_tracks, vias=list(result.vias),
        unrouted_pairs=list(result.unrouted_pairs),
    )
    judge = _LocalJudge(board, base)
    dense = list(dense_regions) if dense_regions is not None else build_dense_regions(board)
    dense_tree = STRtree(dense) if dense else None
    dense_hits: set[int] = set()
    if dense_tree is not None and base_tracks:
        base_geoms = [judge.track_geom_by_id.get(id(s)) or s.to_geom() for s in base_tracks]
        hits = dense_tree.query(base_geoms, predicate="intersects")
        if hits.size:
            dense_hits = set(hits[0].tolist())
    nc_map = getattr(constraints, "per_net", {}) or {}
    gated = {"tier4": 0, "dense": 0, "fpc": 0}
    new_tracks: List[TrackSeg] = []
    for idx, seg in enumerate(base_tracks):
        nc = nc_map.get(seg.net)
        tier = int(getattr(nc, "si_tier", 3) or 3)
        allow_miter, allow_shortcut = True, True
        span_limit: Optional[float] = None
        if tier == 4:
            allow_miter = allow_shortcut = False
            gated["tier4"] += 1
        if idx in dense_hits:
            allow_miter = allow_shortcut = False
            gated["dense"] += 1
        if fpc_mode and allow_shortcut:
            allow_shortcut = False
            span_limit = 40.0
            gated["fpc"] += 1
        if not allow_miter and not allow_shortcut:
            new_tracks.append(seg)
            continue
        out, ns, nm = _smooth_one_track(seg, judge, cfg, allow_miter, allow_shortcut, span_limit)
        new_tracks.append(out)
        report.shortcuts += ns
        report.miters += nm
    if constraints is not None and enable_diff_skew:
        pre_trombone = list(new_tracks)
        tuned, skew_stats = tune_diff_skew(board, RouteResult(
            board_name=result.board_name, tracks=new_tracks, vias=list(result.vias)
        ), constraints, judge, cfg)
        if cfg.verify_exact_drc and skew_stats.get("trombones"):
            probe = RouteResult(
                board_name=result.board_name, tracks=tuned, vias=list(result.vias),
                unrouted_pairs=list(result.unrouted_pairs),
            )
            tuned_drc = _drc_counts(check_board_drc(board, probe))
            ref = report.drc_before or {}
            t_deltas, t_verdict = _drc_verdict(ref, tuned_drc)
            if t_verdict["regressed"]:
                tuned = pre_trombone
                skew_stats["trombones"] = 0
                skew_stats["reverted"] = True
                skew_stats["revert_reason"] = (
                    "ExactDRC regression — trombones rolled back; "
                    + _drc_verdict_reason(ref, tuned_drc, t_deltas, t_verdict)
                )
        new_tracks = tuned
        report.diff_skew = skew_stats

    # Feed the already-smoothed geometry into the redundant-via elimination pass
    # (builds a fresh local obstacle index on the smoothed/tuned copper so every
    # check sees exact post-smooth geometry, including interior-tap protection).
    geometry_stage = RouteResult(
        board_name=result.board_name,
        tracks=new_tracks,
        vias=list(result.vias),
        unrouted_pairs=list(result.unrouted_pairs),
    )
    new_tracks, new_vias, nrem = eliminate_redundant_vias(
        board, geometry_stage, judge=None, cfg=cfg, max_passes=6,
    )
    report.vias_removed = nrem
    report.gated = gated

    candidate = RouteResult(
        board_name=result.board_name,
        tracks=new_tracks,
        vias=new_vias,
        unrouted_pairs=list(result.unrouted_pairs),
        drc_report=None,
        telemetry=dict(result.telemetry),
    )
    report.smoothed_length_mil = sum(s.length_mil for s in candidate.tracks)
    report.smoothed_tracks = len(candidate.tracks)
    report.smoothed_vias = len(candidate.vias)

    unchanged = (
        before is not None
        and len(candidate.tracks) == len(result.tracks)
        and len(candidate.vias) == len(result.vias)
        and candidate.tracks == list(result.tracks)
        and candidate.vias == list(result.vias)
    )
    if not cfg.verify_exact_drc:
        after = None
    elif unchanged:
        after = before
    else:
        after = check_board_drc(board, candidate)
    report.drc_after = _drc_counts(after)
    b, a = report.drc_before, report.drc_after
    reverted_nets_set: set[str] = set()
    if cfg.verify_exact_drc and before is not None and after is not None:
        deltas, verdict = _drc_verdict(b, a)
        report.drc_judge = verdict
        if verdict["regressed"]:
            # v2.1 Fix 1: per-net safe acceptance / rollback.
            # Instead of discarding smoothing on every clean net because of one
            # offending net, revert ONLY the offending net(s) back to their
            # pre-smooth copper and re-verify iteratively.
            orig_tracks_by_net: Dict[str, List[TrackSeg]] = {}
            orig_vias_by_net: Dict[str, List[ViaInst]] = {}
            for s in result.tracks:
                orig_tracks_by_net.setdefault(s.net, []).append(s)
            for v in result.vias:
                orig_vias_by_net.setdefault(v.net, []).append(v)

            cand_tracks = list(candidate.tracks)
            cand_vias = list(candidate.vias)
            cur_after = after
            cur_verdict = verdict
            cur_deltas = deltas
            rounds = 0
            max_isolation_rounds = 6
            while cur_verdict["regressed"] and rounds < max_isolation_rounds:
                offenders = [
                    n for n in _offending_nets(before, cur_after)
                    if n not in reverted_nets_set
                ]
                if not offenders:
                    break
                rounds += 1
                reverted_nets_set.update(offenders)
                cand_tracks = [s for s in cand_tracks if s.net not in reverted_nets_set]
                cand_vias = [v for v in cand_vias if v.net not in reverted_nets_set]
                for n in sorted(reverted_nets_set):
                    cand_tracks.extend(orig_tracks_by_net.get(n, ()))
                    cand_vias.extend(orig_vias_by_net.get(n, ()))
                candidate = RouteResult(
                    board_name=result.board_name,
                    tracks=cand_tracks,
                    vias=cand_vias,
                    unrouted_pairs=list(result.unrouted_pairs),
                    drc_report=None,
                    telemetry=dict(result.telemetry),
                )
                cur_after = check_board_drc(board, candidate)
                cur_deltas, cur_verdict = _drc_verdict(b, _drc_counts(cur_after))

            if not cur_verdict["regressed"]:
                # Per-net isolation succeeded: keep all clean smoothed nets!
                after = cur_after
                a = _drc_counts(after)
                deltas, verdict = cur_deltas, cur_verdict
                report.drc_after = a
                report.drc_judge = verdict
                report.partial_rollback = True
                report.reverted_nets = sorted(reverted_nets_set)
                report.per_net_rollback_rounds = rounds
                report.smoothed_length_mil = sum(s.length_mil for s in candidate.tracks)
                report.smoothed_tracks = len(candidate.tracks)
                report.smoothed_vias = len(candidate.vias)
                report.vias_removed = max(0, report.original_vias - report.smoothed_vias)
                # Keep diff_skew telemetry honest for any reverted diff-pair net.
                if report.diff_skew and isinstance(report.diff_skew, dict):
                    skew_after_map = report.diff_skew.get("skew_after")
                    if isinstance(skew_after_map, dict):
                        for key in list(skew_after_map.keys()):
                            if "|" in key:
                                na, nb = key.split("|", 1)
                                if na in reverted_nets_set or nb in reverted_nets_set:
                                    skew_after_map[key] = round(
                                        abs(_net_length(candidate.tracks, na)
                                            - _net_length(candidate.tracks, nb)),
                                        2,
                                    )
            else:
                # Per-net isolation could not clear the regression: fall back to
                # conservative whole-board rollback.
                report.reverted = True
                report.reverted_nets = sorted(reverted_nets_set)
                report.per_net_rollback_rounds = rounds
                report.reason = (
                    "ExactDRC regression — batch rolled back; "
                    + _drc_verdict_reason(b, _drc_counts(cur_after), cur_deltas, cur_verdict)
                )
                report.smoothed_length_mil = report.original_length_mil
                report.smoothed_tracks = report.original_tracks
                report.smoothed_vias = report.original_vias
                report.shortcuts = report.miters = report.vias_removed = 0
                report.drc_after = dict(report.drc_before)
                report.elapsed_sec = time.perf_counter() - t0
                return result, report
    else:
        deltas, verdict = _drc_verdict(b, a)
        report.drc_judge = verdict

    # S5-C: mark the final judgement so the downstream legaliser can reuse it
    # only while ``candidate``'s geometry is byte-for-byte unchanged.
    mark_reusable(after, board, candidate)

    # Did this pass actually change any geometry?  "no change" is NOT a
    # rollback: it means every edit was gated / rejected locally, or the input
    # was already clean.  Keep applied=false but never claim a regression.
    changed = (
        not unchanged
        and (
            candidate.tracks != list(result.tracks)
            or candidate.vias != list(result.vias)
        )
    )
    if not changed:
        report.applied = False
        report.reverted = False
        same_deltas, same_verdict = _drc_verdict(b, b)
        report.reason = (
            "no-change — no legal edit applied (all candidates gated/rejected "
            "or geometry already optimal); "
            + _drc_verdict_reason(b, b, same_deltas, same_verdict)
        )
    elif report.partial_rollback:
        report.applied = True
        reverted_list = ", ".join(report.reverted_nets)
        report.reason = (
            f"ok (per-net rollback) — reverted {len(report.reverted_nets)} offending "
            f"net(s): [{reverted_list}]; "
            + _drc_verdict_reason(b, a, deltas, verdict)
        )
    else:
        report.applied = True
        report.reason = (
            "ok — edits applied and judged no-worse; "
            + _drc_verdict_reason(b, a, deltas, verdict)
        )

    candidate.drc_report = after if after is not None else result.drc_report
    telemetry = dict(result.telemetry)
    telemetry["post_smooth"] = report.as_dict()
    candidate.telemetry = telemetry
    report.elapsed_sec = time.perf_counter() - t0
    return candidate, report


__all__ = ["SmoothConfig", "SmoothReport", "eliminate_redundant_vias", "smooth_route"]
