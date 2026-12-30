"""BoardOracle: read-only same-layer constraint queries over a BoardSnapshot.

Deliverable 3 of the open-framework AI-algorithm SDK surface.  The oracle is a
pure read-only querier built on top of the immutable :class:`BoardSnapshot`
(``gpurouter.arena_sdk.snapshot``) and the open geometry layer (Shapely).
It never mutates the board and never imports closed engine modules.

Fixed external contract (method names and signatures are API — do not rename):

- ``get_net_rules(net)`` -> per-net width / clearance rule dict;
- ``query_obstacles(bbox, layer, exclude_net=None)`` -> obstacle dict list;
- ``check_segment_clearance(net, layer, p0, p1, width)`` -> clearance verdict;
- ``check_via_clearance(net, x, y, drill, pad)`` -> clearance verdict.

All returns are flat JSON-serializable plain data; all lengths are mil
(fields carry the ``_mil`` suffix, verdicts additionally carry
``"units": "mil"``); results are deterministic (stable iteration order +
explicit tie-breaks); errors for invalid arguments raise ``ValueError``.

Clearance semantics (edge-to-edge Shapely distances, mirroring core.ir):

- segment copper vs foreign copper: required = the query net's effective
  clearance from the per-net rule table;
- via copper vs pad/track/pour copper: ``max(clearance_via_track, net rule)``;
  via copper vs via copper: ``max(clearance_via_via, net rule)``;
- drill barrel vs copper: ``clearance_hole_track``; drill vs drill:
  ``clearance_hole_hole`` (absolute manufacturing rules);
- keepouts: ``max(clearance_keepout or override, net rule)`` for the kinds the
  keepout blocks (segment/via copper: ``all``/``wire``/``via``; drill barrel:
  ``all``/``via``/``hole``);
- board edge: ``clearance_copper_edge`` against the outline boundary;
- same-net copper is never an obstacle (uniform ``exclude_net`` semantics;
  same-net hole-hole manufacturing rules remain with the ExactDRC referee).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shapely.geometry import LineString, Point, Polygon, box as shp_box
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree

from .snapshot import BoardSnapshot, RulesSnapshot

_EPS = 1e-9          # floating-point tolerance for "touching is ok"
_RND = 3             # mil rounding for measured / required / margin / positions
#: Extra probe horizon (mil) beyond the largest rule distance.  The verdict
#: (``ok``) only ever depends on obstacles within the rule distances, but the
#: informational binding fields report the closest relevant obstacle within
#: this horizon so callers get a usable "what will I meet first" signal.
LOOKAHEAD_MIL = 100.0

BLOCKER_PAD = "pad"
BLOCKER_POUR = "pour"
BLOCKER_TRACK = "track"
BLOCKER_VIA = "via"
BLOCKER_KEEPOUT = "keepout"
BLOCKER_BOARD_EDGE = "board_edge"


@dataclass
class _Entry:
    """Internal obstacle record (never exported)."""
    otype: str                                   # pad | track | via | pour | keepout
    net: str
    layer: int
    geom: BaseGeometry                           # copper surface
    drill_geom: Optional[BaseGeometry] = None    # hole surface when present
    meta: Dict[str, Any] = dc_field(default_factory=dict)
    keepout_kind: str = ""
    override: Optional[float] = None


@dataclass
class _Bucket:
    """Per-layer obstacle index (read-only after __init__)."""
    entries: List[_Entry] = dc_field(default_factory=list)
    tree: Optional[STRtree] = None


def _r(v: float) -> float:
    return round(float(v), _RND)


def _pt(seq: Sequence[float], what: str) -> Tuple[float, float]:
    try:
        x, y = float(seq[0]), float(seq[1])
    except (TypeError, ValueError, IndexError):
        raise ValueError(f"{what} must be a [x, y] pair of finite numbers") from None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"{what} must be finite numbers, got {seq!r}")
    return (x, y)


def _rings_to_geom(rings: Any) -> Optional[BaseGeometry]:
    """Rebuild a Shapely polygon from snapshot ring tuples (polygon list)."""
    polys = []
    for poly in rings or ():
        if not poly:
            continue
        polys.append(Polygon(poly[0], poly[1:]))
    if not polys:
        return None
    return unary_union(polys) if len(polys) > 1 else polys[0]


class BoardOracle:
    """Read-only constraint querier over one immutable :class:`BoardSnapshot`.

    Raises ``ValueError`` on invalid arguments (bad layer index, malformed
    bbox / points / widths).  Instances are safe to reuse; all internal
    indexes are built once in ``__init__`` and never mutated afterwards.
    """

    def __init__(self, snapshot: BoardSnapshot) -> None:
        if not isinstance(snapshot, BoardSnapshot):
            raise TypeError("BoardOracle expects a BoardSnapshot")
        self._snap = snapshot
        self._rules: RulesSnapshot = snapshot.rules
        self._buckets: Dict[int, _Bucket] = {}
        self._build_index()
        self._edge = self._build_edge()
        self._rule_cache: Dict[str, Dict[str, Any]] = {}
        # STRtree bbox queries only see overlapping boxes; clearance checks
        # must also see obstacles NEAR the probe.  Pad every probe bbox by the
        # largest rule distance (so every possible violation is seen) plus the
        # lookahead horizon (so ok-cases carry a meaningful nearest-obstacle
        # signal).  Obstacles beyond this radius never affect ``ok``.
        self._probe_pad = max(
            self._rules.clearance_pad_track,
            self._rules.clearance_track_track,
            self._rules.clearance_via_track,
            self._rules.clearance_via_via,
            self._rules.clearance_hole_track,
            self._rules.clearance_hole_hole,
            self._rules.clearance_keepout,
            self._rules.clearance_copper_edge,
            max((row.effective_clearance_mil for row in snapshot.net_rules), default=0.0),
        ) + LOOKAHEAD_MIL

    # ------------------------------------------------------------------ #
    # index construction (read-only, once)
    # ------------------------------------------------------------------ #

    def _build_index(self) -> None:
        snap = self._snap
        buckets: Dict[int, _Bucket] = {li: _Bucket() for li in range(snap.num_layers)}

        for pad in snap.pads:
            geom = _rings_to_geom(pad.shape_rings)
            if geom is None or geom.is_empty:
                continue
            drill = (Point(pad.x, pad.y).buffer(pad.drill_diameter * 0.5, quad_segs=12)
                     if pad.drill_diameter > 0 else None)
            meta = {
                "pad_id": pad.pad_id, "ref": pad.ref, "component": pad.component,
                "pin_number": pad.pin_number, "layers": list(pad.layers),
                "bbox": [round(v, _RND) for v in pad.bbox],
            }
            for li in pad.layers:
                if li in buckets:
                    buckets[li].entries.append(_Entry(
                        BLOCKER_PAD, pad.net, li, geom, drill_geom=drill, meta=meta))

        for idx, track in enumerate(snap.tracks):
            geom = self._track_geom(track.pts, track.width_mil)
            if geom is None or geom.is_empty:
                continue
            meta = {
                "index": idx, "width_mil": track.width_mil,
                "bbox": [round(v, _RND) for v in _geom_bbox(track.pts, track.width_mil)],
            }
            if track.layer in buckets:
                buckets[track.layer].entries.append(_Entry(
                    BLOCKER_TRACK, track.net, track.layer, geom, meta=meta))

        num_layers = snap.num_layers
        for idx, via in enumerate(snap.vias):
            ring = Point(via.x, via.y).buffer(via.diameter_mil * 0.5, quad_segs=12)
            barrel = (Point(via.x, via.y).buffer(via.drill_mil * 0.5, quad_segs=12)
                      if via.drill_mil > 0 else None)
            hi = num_layers - 1 if via.end_layer < 0 else via.end_layer
            lo, hi = min(via.start_layer, hi), max(via.start_layer, hi)
            meta = {
                "index": idx, "diameter_mil": via.diameter_mil, "drill_mil": via.drill_mil,
                "start_layer": via.start_layer, "end_layer": via.end_layer,
                "bbox": [round(v, _RND) for v in ring.bounds],
            }
            for li in range(lo, hi + 1):
                if li in buckets:
                    buckets[li].entries.append(_Entry(
                        BLOCKER_VIA, via.net, li, ring, drill_geom=barrel, meta=meta))

        for idx, pour in enumerate(snap.pours):
            geom = _rings_to_geom(pour.shape_rings)
            if geom is None or geom.is_empty:
                continue
            meta = {
                "index": idx, "bbox": [round(v, _RND) for v in pour.bbox],
            }
            if pour.layer in buckets:
                buckets[pour.layer].entries.append(_Entry(
                    BLOCKER_POUR, pour.net, pour.layer, geom, meta=meta))

        for idx, keep in enumerate(snap.keepouts):
            geom = _rings_to_geom(keep.shape_rings)
            if geom is None or geom.is_empty:
                continue
            meta = {
                "index": idx, "kind": keep.kind, "layers": list(keep.layers),
                "bbox": [round(v, _RND) for v in keep.bbox],
            }
            for li in keep.layers:
                if li in buckets:
                    buckets[li].entries.append(_Entry(
                        BLOCKER_KEEPOUT, keep.net, li, geom, meta=meta,
                        keepout_kind=keep.kind, override=keep.clearance_override))

        for li, bucket in buckets.items():
            if bucket.entries:
                bucket.tree = STRtree([e.geom for e in bucket.entries])
            self._buckets[li] = bucket

    def _build_edge(self) -> Optional[BaseGeometry]:
        outline = _rings_to_geom(self._snap.outline_rings)
        if outline is None or outline.is_empty:
            return None
        return outline.boundary

    @staticmethod
    def _track_geom(pts: Tuple[Tuple[float, float], ...], width: float) -> Optional[BaseGeometry]:
        if not pts:
            return None
        if len(pts) == 1:
            return Point(pts[0]).buffer(width * 0.5, quad_segs=8)
        return LineString(pts).buffer(
            width * 0.5, cap_style="round", join_style="round", quad_segs=8)

    # ------------------------------------------------------------------ #
    # contract 1: get_net_rules
    # ------------------------------------------------------------------ #

    def get_net_rules(self, net: str) -> Dict[str, Any]:
        """Per-net width / clearance rules (JSON-ready, mil).

        Unknown nets fall back to the board-wide defaults with
        ``"source": "board_defaults"``; table hits carry
        ``"source": "per_net"``.
        """
        net = str(net)
        cached = self._rule_cache.get(net)
        if cached is not None:
            return dict(cached)

        row = self._snap.rule_for(net)
        rules = self._rules
        if row is None:
            base = rules.clearance_track_track
            target = rules.track_width_default
            out: Dict[str, Any] = {
                "net": net,
                "role": "signal",
                "priority": 50,
                "min_width_mil": rules.track_width_min,
                "target_width_mil": target,
                "neck_width_mil": round(max(rules.track_width_min, min(target, 8.0)), _RND),
                "max_neck_length_mil": 45.0,
                "clearance_mil": base,
                "extra_clearance_mil": 0.0,
                "effective_clearance_mil": base,
                "diff_partner": "",
                "diff_gap_mil": 0.0,
                "si_tier": 3,
                "target_z0_ohm": 0.0,
                "max_skew_mil": 0.0,
                "crosstalk_3w_mil": 0.0,
                "min_parallel_vias": 1,
                "preferred_layers": [],
                "pour_instead_of_route": False,
                "forbid_via_layer_change": False,
                "source": "board_defaults",
            }
        else:
            out = {
                "net": row.net,
                "role": row.role,
                "priority": row.priority,
                "min_width_mil": row.min_width_mil,
                "target_width_mil": row.target_width_mil,
                "neck_width_mil": row.neck_width_mil,
                "max_neck_length_mil": row.max_neck_length_mil,
                "clearance_mil": row.clearance_mil,
                "extra_clearance_mil": row.extra_clearance_mil,
                "effective_clearance_mil": row.effective_clearance_mil,
                "diff_partner": row.diff_partner,
                "diff_gap_mil": row.diff_gap_mil,
                "si_tier": row.si_tier,
                "target_z0_ohm": row.target_z0_ohm,
                "max_skew_mil": row.max_skew_mil,
                "crosstalk_3w_mil": row.crosstalk_3w_mil,
                "min_parallel_vias": row.min_parallel_vias,
                "preferred_layers": list(row.preferred_layers),
                "pour_instead_of_route": row.pour_instead_of_route,
                "forbid_via_layer_change": row.forbid_via_layer_change,
                "source": "per_net",
            }
        out["units"] = "mil"
        self._rule_cache[net] = dict(out)
        return out

    def _required_for_net(self, net: str) -> float:
        info = self.get_net_rules(net)
        req = float(info.get("effective_clearance_mil") or 0.0)
        if req <= 0.0:
            req = self._rules.clearance_track_track
        return req

    # ------------------------------------------------------------------ #
    # contract 2: query_obstacles
    # ------------------------------------------------------------------ #

    def query_obstacles(
        self,
        bbox: Sequence[float],
        layer: int,
        exclude_net: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Obstacles overlapping ``bbox`` on ``layer`` (deterministic order).

        Each obstacle is a flat JSON dict: ``type`` (pad | track | via | pour |
        keepout), ``net``, layer information, ``bbox`` and type-specific ids.
        ``exclude_net`` (non-empty) removes that net's copper from the result;
        unconnected pads (net ``""``) stay visible unless excluded explicitly.
        """
        x0, y0, x1, y1 = self._bbox4(bbox)
        li = self._check_layer(layer)
        excl = None if exclude_net is None else str(exclude_net)
        box = shp_box(x0, y0, x1, y1)

        out: List[Dict[str, Any]] = []
        for entry in self._near(li, box):
            if excl and entry.net == excl:
                continue
            out.append(self._obstacle_dict(entry, layer))
        out.sort(key=lambda d: (d["type"], d["net"], tuple(d["bbox"])))
        return out

    # ------------------------------------------------------------------ #
    # contract 3: check_segment_clearance
    # ------------------------------------------------------------------ #

    def check_segment_clearance(
        self,
        net: str,
        layer: int,
        p0: Sequence[float],
        p1: Sequence[float],
        width: float,
    ) -> Dict[str, Any]:
        """Edge-to-edge clearance verdict for a straight trace on ``layer``.

        Returns exactly ``{ok, min_clearance_mil, required_mil, margin_mil,
        blocker_type, blocker_net, blocker_pos}`` (plus ``"units": "mil"``).
        ``ok`` is True when every foreign obstacle keeps the query net's
        required clearance (margin >= 0, touching tolerated within 1e-9);
        otherwise the binding (most negative margin) blocker is reported with
        its nearest surface point.
        """
        a = _pt(p0, "p0")
        b = _pt(p1, "p1")
        w = self._check_width(width)
        li = self._check_layer(layer)
        net = "" if net is None else str(net)
        base_req = 0.0 if not net else self._required_for_net(net)

        seg = LineString([a, b])
        copper = (seg.buffer(w * 0.5, cap_style="round", join_style="round", quad_segs=8)
                  if w > 0 else seg)

        cands: List[Tuple[float, float, str, str, int, BaseGeometry]] = []
        for entry in self._near_padded(li, copper):
            if net and entry.net == net:
                continue
            self._segment_candidates(cands, copper, entry, base_req, li)
        self._edge_candidates(cands, copper, li)
        return self._binding(cands, copper)

    def _segment_candidates(self, cands, copper, entry, base_req, layer) -> None:
        rules = self._rules
        if entry.otype == BLOCKER_KEEPOUT:
            if entry.keepout_kind not in ("all", "wire"):
                return
            req = max(base_req, self._keepout_required(entry))
            cands.append((copper.distance(entry.geom), req, BLOCKER_KEEPOUT,
                          entry.net, layer, entry.geom))
            return
        cands.append((copper.distance(entry.geom), base_req, entry.otype,
                      entry.net, layer, entry.geom))
        if entry.drill_geom is not None:
            cands.append((copper.distance(entry.drill_geom), rules.clearance_hole_track,
                          entry.otype, entry.net, layer, entry.drill_geom))

    # ------------------------------------------------------------------ #
    # contract 4: check_via_clearance
    # ------------------------------------------------------------------ #

    def check_via_clearance(
        self,
        net: str,
        x: float,
        y: float,
        drill: float,
        pad: float,
    ) -> Dict[str, Any]:
        """Clearance verdict for a via at ``(x, y)`` with ``drill`` / ``pad`` diameters.

        Same return structure as :meth:`check_segment_clearance`.  The via is
        probed against every layer it touches (full stack in this query):
        copper ring vs foreign copper (via rules), drill barrel vs copper
        (``clearance_hole_track``), barrel vs foreign drills
        (``clearance_hole_hole``), keepouts of kinds ``all``/``via``/``hole``,
        and the board edge (copper ring only).
        """
        cx = float(x)
        cy = float(y)
        if not (math.isfinite(cx) and math.isfinite(cy)):
            raise ValueError(f"via center must be finite numbers, got ({x!r}, {y!r})")
        d = self._check_nonneg(drill, "drill")
        p = self._check_positive(pad, "pad")
        net = "" if net is None else str(net)
        base_req = 0.0 if not net else self._required_for_net(net)

        ring = Point(cx, cy).buffer(p * 0.5, quad_segs=12)
        barrel = Point(cx, cy).buffer(d * 0.5, quad_segs=12) if d > 0 else None

        cands: List[Tuple[float, float, str, str, int, BaseGeometry]] = []
        for li in sorted(self._buckets):
            for entry in self._near_padded(li, ring):
                if net and entry.net == net:
                    continue
                self._via_candidates(cands, ring, barrel, entry, base_req, li)
        self._edge_candidates(cands, ring, -1)
        return self._binding(cands, ring)

    def _via_candidates(self, cands, ring, barrel, entry, base_req, layer) -> None:
        """Collect via-specific candidate checks for one obstacle entry.

        The drill barrel is strictly inside the copper ring, so a single
        STRtree pass over the ring bbox already sees every barrel candidate.
        """
        rules = self._rules
        if entry.otype == BLOCKER_KEEPOUT:
            req = max(base_req, self._keepout_required(entry))
            if entry.keepout_kind in ("all", "via"):
                cands.append((ring.distance(entry.geom), req, BLOCKER_KEEPOUT,
                              entry.net, layer, entry.geom))
            if barrel is not None and entry.keepout_kind in ("all", "via", "hole"):
                cands.append((barrel.distance(entry.geom), req, BLOCKER_KEEPOUT,
                              entry.net, layer, entry.geom))
            return
        # via copper ring vs foreign copper
        via_rule = rules.clearance_via_via if entry.otype == BLOCKER_VIA \
            else rules.clearance_via_track
        cands.append((ring.distance(entry.geom), max(via_rule, base_req),
                      entry.otype, entry.net, layer, entry.geom))
        if barrel is not None:
            # drill barrel vs foreign copper (hole rule) and foreign drills (hole-hole)
            cands.append((barrel.distance(entry.geom), rules.clearance_hole_track,
                          entry.otype, entry.net, layer, entry.geom))
            if entry.drill_geom is not None:
                cands.append((barrel.distance(entry.drill_geom), rules.clearance_hole_hole,
                              entry.otype, entry.net, layer, entry.drill_geom))

    # ------------------------------------------------------------------ #
    # shared internals
    # ------------------------------------------------------------------ #

    def _keepout_required(self, entry: _Entry) -> float:
        ovr = entry.override
        return float(ovr) if ovr is not None else self._rules.clearance_keepout

    def _edge_candidates(self, cands, copper, layer) -> None:
        edge = self._edge
        if edge is None or edge.is_empty:
            return
        cands.append((copper.distance(edge), self._rules.clearance_copper_edge,
                      BLOCKER_BOARD_EDGE, "", layer, edge))

    def _binding(self, cands, query_geom) -> Dict[str, Any]:
        if not cands:
            return {
                "ok": True,
                "min_clearance_mil": None,
                "required_mil": None,
                "margin_mil": None,
                "blocker_type": None,
                "blocker_net": None,
                "blocker_pos": None,
                "units": "mil",
            }
        best = min(cands, key=lambda c: (c[0] - c[1], c[2], c[3], c[4]))
        dist, req, otype, bnet, _layer, geom = best
        margin = dist - req
        point = nearest_points(query_geom, geom)[1]
        pos: List[float] = [_r(point.x), _r(point.y)]
        return {
            "ok": bool(margin >= -_EPS),
            "min_clearance_mil": _r(dist),
            "required_mil": _r(req),
            "margin_mil": _r(margin),
            "blocker_type": otype,
            "blocker_net": (bnet if bnet else None),
            "blocker_pos": pos,
            "units": "mil",
        }

    def _near(self, layer: int, geom: BaseGeometry) -> List[_Entry]:
        bucket = self._buckets.get(layer)
        if bucket is None or bucket.tree is None:
            return []
        idx = bucket.tree.query(geom)
        return [bucket.entries[i] for i in idx]

    def _near_padded(self, layer: int, geom: BaseGeometry) -> List[_Entry]:
        """Candidates near ``geom``: bbox padded by the largest rule distance."""
        bucket = self._buckets.get(layer)
        if bucket is None or bucket.tree is None:
            return []
        minx, miny, maxx, maxy = geom.bounds
        pad = self._probe_pad
        probe = shp_box(minx - pad, miny - pad, maxx + pad, maxy + pad)
        idx = bucket.tree.query(probe)
        return [bucket.entries[i] for i in idx]

    def _obstacle_dict(self, entry: _Entry, layer: int) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "type": entry.otype,
            "net": entry.net,
            "layer": layer,
            "bbox": list(entry.meta.get("bbox") or [round(v, _RND) for v in entry.geom.bounds]),
            "units": "mil",
        }
        if entry.otype == BLOCKER_PAD:
            out["layers"] = list(entry.meta["layers"])
            out["pad_id"] = entry.meta["pad_id"]
            out["ref"] = entry.meta["ref"]
            out["component"] = entry.meta["component"]
            out["pin_number"] = entry.meta["pin_number"]
        elif entry.otype == BLOCKER_TRACK:
            out["index"] = entry.meta["index"]
            out["width_mil"] = entry.meta["width_mil"]
        elif entry.otype == BLOCKER_VIA:
            out["start_layer"] = entry.meta["start_layer"]
            out["end_layer"] = entry.meta["end_layer"]
            out["diameter_mil"] = entry.meta["diameter_mil"]
            out["drill_mil"] = entry.meta["drill_mil"]
            out["index"] = entry.meta["index"]
        elif entry.otype == BLOCKER_POUR:
            out["index"] = entry.meta["index"]
        elif entry.otype == BLOCKER_KEEPOUT:
            out["layers"] = list(entry.meta["layers"])
            out["kind"] = entry.meta["kind"]
            out["index"] = entry.meta["index"]
        return out

    # ------------------------------------------------------------------ #
    # validation helpers
    # ------------------------------------------------------------------ #

    def _check_layer(self, layer: int) -> int:
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise ValueError(f"layer must be an int index, got {layer!r}")
        if not (0 <= layer < self._snap.num_layers):
            raise ValueError(
                f"layer {layer} out of range (0..{self._snap.num_layers - 1})")
        return layer

    @staticmethod
    def _check_width(width: float) -> float:
        try:
            w = float(width)
        except (TypeError, ValueError):
            raise ValueError(f"width must be a number, got {width!r}") from None
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"width must be a finite non-negative mil value, got {width!r}")
        return w

    @staticmethod
    def _check_nonneg(value: float, what: str) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{what} must be a number, got {value!r}") from None
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"{what} must be a finite non-negative mil value, got {value!r}")
        return v

    @staticmethod
    def _check_positive(value: float, what: str) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{what} must be a number, got {value!r}") from None
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"{what} must be a finite positive mil value, got {value!r}")
        return v

    def _bbox4(self, bbox: Sequence[float]) -> Tuple[float, float, float, float]:
        try:
            x0, y0, x1, y1 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            raise ValueError("bbox must be exactly [x0, y0, x1, y1] numbers") from None
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            raise ValueError(f"bbox must be finite numbers, got {bbox!r}")
        if x1 < x0 or y1 < y0:
            raise ValueError(f"bbox must satisfy x1>=x0 and y1>=y0, got {bbox!r}")
        return (x0, y0, x1, y1)


def _geom_bbox(pts: Tuple[Tuple[float, float], ...], width: float) -> Tuple[float, ...]:
    if not pts:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    half = width * 0.5
    return (min(xs) - half, min(ys) - half, max(xs) + half, max(ys) + half)


__all__ = [
    "BLOCKER_BOARD_EDGE",
    "BLOCKER_KEEPOUT",
    "BLOCKER_PAD",
    "BLOCKER_POUR",
    "BLOCKER_TRACK",
    "BLOCKER_VIA",
    "BoardOracle",
]
