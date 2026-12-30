"""BoardSnapshot: immutable read-only board IR for external AI routing algorithms.

Deliverable 2 of the open-framework AI-algorithm SDK surface.  A
``BoardSnapshot`` is a frozen, plain-data projection of the open public
contracts (``gpurouter.core.ir.BoardIR`` + ``gpurouter.core.constraints``),
built once from an existing open board loader (``gpurouter.io``) so external
algorithms receive a ready-made board and pay zero DSN/SES parsing cost.

Contract rules (language-neutral, enforced by tests):

- All coordinates, lengths and areas are in **mil** (``units == "mil"``);
  origin bottom-left, Y axis up (same convention as ``core.ir``).
- Every object is immutable (``frozen`` dataclasses + tuples +
  ``MappingProxyType`` views); tampering raises ``FrozenInstanceError`` /
  ``TypeError``.
- ``to_dict()`` / ``to_json()`` emit flat JSON-serializable plain data with
  deterministic key order (``sort_keys=True``); ``from_dict()`` rebuilds an
  equal snapshot, so JSON is a loss-less round trip.
- Exact pad / keepout / pour / outline geometry is carried as polygon ring
  vertex tuples (no Shapely objects in the payload); derived scalars are
  rounded (3 decimals mil, 6 decimals ratios) while raw geometry coordinates
  stay exact.
- Ratsnest (flight lines) is a deterministic minimum spanning tree per
  routable net over pad centers (Kruskal, tie-broken by pad ids).
- Differential pairs mirror the open ``build_rules_preview`` inference.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

from gpurouter.core.constraints import ConstraintsSet, NetConstraint
from gpurouter.core.ir import BoardIR

SNAPSHOT_SCHEMA = "gpurouter.board_snapshot/1"
UNITS = "mil"


def _polygons_of_geom(geom: Any) -> Tuple[Tuple[Tuple[Tuple[float, float], ...], ...], ...]:
    """Flatten a Shapely polygonal geometry into ``polygon -> rings -> (x, y)``.

    Ring 0 of each polygon is the exterior; following rings are holes.  All
    vertex pairs keep their exact float values (JSON round trip is loss-less).
    Non-polygonal geometry yields an empty tuple.
    """
    if geom is None or getattr(geom, "is_empty", True):
        return ()
    gtype = geom.geom_type
    if gtype == "Polygon":
        parts = [geom]
    elif gtype in ("MultiPolygon", "GeometryCollection"):
        parts = [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]
    else:
        return ()
    out: List[Tuple[Tuple[Tuple[float, float], ...], ...]] = []
    for part in parts:
        rings: List[Tuple[Tuple[float, float], ...]] = []
        for ring in (part.exterior, *part.interiors):
            rings.append(tuple((float(x), float(y)) for x, y in ring.coords))
        out.append(tuple(rings))
    return tuple(out)


def _r(v: float, nd: int = 3) -> float:
    """Deterministic rounding for derived scalar fields (mil)."""
    return round(float(v), nd)


def _bbox_of(geom: Any) -> Tuple[float, float, float, float]:
    x0, y0, x1, y1 = geom.bounds
    return (float(x0), float(y0), float(x1), float(y1))


@dataclass(frozen=True)
class LayerSnapshot:
    """One copper layer of the stack (physical facts + open direction pref)."""
    index: int
    name: str
    easyeda_id: int
    kind: str                 # 'signal' | 'plane' | 'mixed'
    copper_oz: float
    dielectric_mil: float
    er: float
    thickness_mil: float
    direction: str            # 'H' | 'V' | 'ANY' (from ConstraintsSet.layer_prefs)


@dataclass(frozen=True)
class PadSnapshot:
    """Exact pad record: center, extent, layers, net, drill, exact outline."""
    pad_id: int
    ref: str
    component: str
    pin_number: str
    net: str                  # "" when unconnected
    x: float
    y: float
    layers: Tuple[int, ...]
    bbox: Tuple[float, float, float, float]   # exact geometry bounds (x0, y0, x1, y1)
    width_mil: float
    height_mil: float
    drill_diameter: float
    rotation_deg: float
    padstack_name: str
    is_smd: bool
    is_through_hole: bool
    shape_rings: Tuple[Tuple[Tuple[float, float], ...], ...]  # exact outline polygons


@dataclass(frozen=True)
class TrackSnapshot:
    """Fixed (pre-routed) copper polyline on one layer."""
    net: str
    layer: int
    pts: Tuple[Tuple[float, float], ...]
    width_mil: float
    locked: bool
    source_tag: str           # 'fixed' | 'fanout' | 'routed' | 'neckdown'
    length_mil: float


@dataclass(frozen=True)
class ViaSnapshot:
    """Fixed via instance (copper ring + drill barrel)."""
    net: str
    x: float
    y: float
    diameter_mil: float
    drill_mil: float
    start_layer: int
    end_layer: int            # -1 sentinel preserved as in core.ir
    padstack: str
    locked: bool
    source_tag: str


@dataclass(frozen=True)
class KeepoutSnapshot:
    """Keepout / cutout / forbidden region (exact outline carried)."""
    layers: Tuple[int, ...]
    net: str                  # "" blocks all nets
    kind: str                 # 'all' | 'wire' | 'via' | 'hole'
    clearance_override: Optional[float]
    bbox: Tuple[float, float, float, float]
    shape_rings: Tuple[Tuple[Tuple[float, float], ...], ...]


@dataclass(frozen=True)
class PourSnapshot:
    """Net-bound copper pour / plane region (exact outline carried)."""
    net: str
    layer: int
    bbox: Tuple[float, float, float, float]
    area_mil2: float
    coverage_ratio: float
    shape_rings: Tuple[Tuple[Tuple[float, float], ...], ...]


@dataclass(frozen=True)
class FlightLineSnapshot:
    """One ratsnest connection (straight mils line between two pad centers)."""
    net: str
    pad_a: int
    pad_b: int
    ref_a: str
    ref_b: str
    x0: float
    y0: float
    x1: float
    y1: float
    length_mil: float


@dataclass(frozen=True)
class NetRulesSnapshot:
    """Per-net width / clearance rule table row (from the open ConstraintsSet)."""
    net: str
    role: str
    priority: int
    min_width_mil: float
    target_width_mil: float
    neck_width_mil: float
    max_neck_length_mil: float
    clearance_mil: float
    extra_clearance_mil: float
    effective_clearance_mil: float
    diff_partner: str
    diff_gap_mil: float
    si_tier: int
    target_z0_ohm: float
    max_skew_mil: float
    crosstalk_3w_mil: float
    min_parallel_vias: int
    preferred_layers: Tuple[int, ...]
    pour_instead_of_route: bool
    forbid_via_layer_change: bool
    use_plane_via: bool
    repel_from_roles: Tuple[str, ...]
    repel_distance_mil: float


@dataclass(frozen=True)
class RulesSnapshot:
    """Board-wide baseline design rules (mil) — projection of GlobalDesignRules."""
    clearance_pad_track: float
    clearance_track_track: float
    clearance_via_track: float
    clearance_via_via: float
    clearance_hole_track: float
    clearance_hole_hole: float
    clearance_keepout: float
    clearance_copper_edge: float
    track_width_default: float
    track_width_min: float
    power_width_default: float
    via_diameter_default: float
    via_drill_default: float
    via_padstack_default: str


@dataclass(frozen=True)
class BoardSnapshot:
    """Immutable read-only board snapshot (external-algorithm handoff artifact).

    Build with :meth:`from_board` / :meth:`from_board_file`; serialize with
    :meth:`to_dict` / :meth:`to_json`; rebuild with :meth:`from_dict`.
    """
    schema: str
    units: str
    name: str
    source_path: str
    source_format: str
    num_layers: int
    width_mil: float
    height_mil: float
    bbox: Tuple[float, float, float, float]
    outline_rings: Tuple[Tuple[Tuple[Tuple[float, float], ...], ...], ...]
    layers: Tuple[LayerSnapshot, ...]
    rules: RulesSnapshot
    pads: Tuple[PadSnapshot, ...]
    tracks: Tuple[TrackSnapshot, ...]
    vias: Tuple[ViaSnapshot, ...]
    keepouts: Tuple[KeepoutSnapshot, ...]
    pours: Tuple[PourSnapshot, ...]
    nets: Mapping[str, Tuple[int, ...]]
    net_rules: Tuple[NetRulesSnapshot, ...]
    diff_pairs: Tuple[Tuple[str, str], ...]
    ratsnest: Tuple[FlightLineSnapshot, ...]
    summary: Mapping[str, Any]
    pad_map: Mapping[int, PadSnapshot]
    net_rule_map: Mapping[str, NetRulesSnapshot]

    # ------------------------------------------------------------------ #
    # constructors
    # ------------------------------------------------------------------ #

    @classmethod
    def from_board(
        cls,
        board: BoardIR,
        constraints: Optional[ConstraintsSet] = None,
        source_path: str = "",
    ) -> "BoardSnapshot":
        """Freeze an open ``BoardIR`` (plus its open constraint table) into a snapshot."""
        cs = constraints or ConstraintsSet.from_board_defaults(board)

        bounds = board.outline.bounds if not board.outline.is_empty else (0.0, 0.0, 0.0, 0.0)
        bbox = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
        width = float(bbox[2] - bbox[0])
        height = float(bbox[3] - bbox[1])

        layers = tuple(
            LayerSnapshot(
                index=spec.index,
                name=spec.name,
                easyeda_id=spec.easyeda_id,
                kind=spec.kind,
                copper_oz=float(spec.copper_oz),
                dielectric_mil=float(spec.dielectric_mil),
                er=float(spec.er),
                thickness_mil=_r(spec.thickness_mil),
                direction=(cs.layer_prefs[spec.index].direction
                           if spec.index in cs.layer_prefs else "ANY"),
            )
            for spec in board.layers
        )

        rules = RulesSnapshot(
            clearance_pad_track=_r(board.rules.clearance_pad_track),
            clearance_track_track=_r(board.rules.clearance_track_track),
            clearance_via_track=_r(board.rules.clearance_via_track),
            clearance_via_via=_r(board.rules.clearance_via_via),
            clearance_hole_track=_r(board.rules.clearance_hole_track),
            clearance_hole_hole=_r(board.rules.clearance_hole_hole),
            clearance_keepout=_r(board.rules.clearance_keepout),
            clearance_copper_edge=_r(board.rules.clearance_copper_edge),
            track_width_default=_r(board.rules.track_width_default),
            track_width_min=_r(board.rules.track_width_min),
            power_width_default=_r(board.rules.power_width_default),
            via_diameter_default=_r(board.rules.via_diameter_default),
            via_drill_default=_r(board.rules.via_drill_default),
            via_padstack_default=str(board.rules.via_padstack_default),
        )

        pads = tuple(
            PadSnapshot(
                pad_id=int(p.pad_id),
                ref=str(p.ref),
                component=str(p.component),
                pin_number=str(p.pin_number),
                net=str(p.net),
                x=float(p.x),
                y=float(p.y),
                layers=tuple(int(li) for li in p.layers),
                bbox=_bbox_of(p.shape_geom),
                width_mil=_r(p.shape_geom.bounds[2] - p.shape_geom.bounds[0]),
                height_mil=_r(p.shape_geom.bounds[3] - p.shape_geom.bounds[1]),
                drill_diameter=_r(p.drill_diameter),
                rotation_deg=_r(p.rotation_deg),
                padstack_name=str(p.padstack_name),
                is_smd=bool(p.is_smd),
                is_through_hole=bool(p.is_through_hole),
                shape_rings=_polygons_of_geom(p.shape_geom),
            )
            for p in sorted(board.pads, key=lambda q: (q.pad_id, q.ref))
        )

        tracks = tuple(
            TrackSnapshot(
                net=str(t.net),
                layer=int(t.layer),
                pts=tuple((float(x), float(y)) for x, y in t.pts),
                width_mil=_r(t.width),
                locked=bool(t.locked),
                source_tag=str(t.source_tag),
                length_mil=_r(t.length_mil),
            )
            for t in board.fixed_tracks
        )

        vias = tuple(
            ViaSnapshot(
                net=str(v.net),
                x=float(v.x),
                y=float(v.y),
                diameter_mil=_r(v.diameter),
                drill_mil=_r(v.drill),
                start_layer=int(v.start_layer),
                end_layer=int(v.end_layer),
                padstack=str(v.padstack),
                locked=bool(v.locked),
                source_tag=str(v.source_tag),
            )
            for v in board.fixed_vias
        )

        keepouts = tuple(
            KeepoutSnapshot(
                layers=tuple(int(li) for li in k.layers),
                net=str(k.net),
                kind=str(k.kind),
                clearance_override=(None if k.clearance_override is None else _r(k.clearance_override)),
                bbox=_bbox_of(k.geom),
                shape_rings=_polygons_of_geom(k.geom),
            )
            for k in board.keepouts
        )

        pours = tuple(
            PourSnapshot(
                net=str(pr.net),
                layer=int(pr.layer),
                bbox=_bbox_of(pr.geom),
                area_mil2=_r(pr.area_mil2 if pr.area_mil2 > 0 else pr.geom.area),
                coverage_ratio=round(
                    float(pr.coverage_ratio if pr.coverage_ratio > 0
                          else (pr.geom.area / (width * height) if width > 0 and height > 0 else 0.0)), 6),
                shape_rings=_polygons_of_geom(pr.geom),
            )
            for pr in board.pour_regions
        )

        nets: Dict[str, Tuple[int, ...]] = {
            net: tuple(sorted(int(pid) for pid in pids))
            for net, pids in board.nets.items()
        }

        net_rules = tuple(
            cls._rule_row(cs.per_net[net]) for net in sorted(cs.per_net)
        )
        rule_map = {row.net: row for row in net_rules}

        diff_pairs = cls._diff_pairs(board, cs)
        ratsnest = cls._ratsnest(board, pads)

        pads_smd = sum(1 for p in pads if p.is_smd)
        pads_th = sum(1 for p in pads if p.is_through_hole)
        summary: Dict[str, Any] = {
            "schema": SNAPSHOT_SCHEMA,
            "units": UNITS,
            "pads_total": len(pads),
            "pads_smd": pads_smd,
            "pads_th": pads_th,
            "nets_total": len(nets),
            "nets_routable": len(board.routable_nets()),
            "connections": board.connection_count(),
            "tracks_fixed": len(tracks),
            "vias_fixed": len(vias),
            "keepouts": len(keepouts),
            "pours": len(pours),
            "flight_lines": len(ratsnest),
            "flight_length_mil": _r(sum(f.length_mil for f in ratsnest)),
            "diff_pairs": len(diff_pairs),
        }

        return cls(
            schema=SNAPSHOT_SCHEMA,
            units=UNITS,
            name=str(board.name),
            source_path=str(source_path or board.source_path or ""),
            source_format=str(board.source_format),
            num_layers=int(board.num_layers),
            width_mil=_r(width),
            height_mil=_r(height),
            bbox=bbox,
            outline_rings=_polygons_of_geom(board.outline),
            layers=layers,
            rules=rules,
            pads=pads,
            tracks=tracks,
            vias=vias,
            keepouts=keepouts,
            pours=pours,
            nets=MappingProxyType(nets),
            net_rules=net_rules,
            diff_pairs=diff_pairs,
            ratsnest=ratsnest,
            summary=MappingProxyType(summary),
            pad_map=MappingProxyType({p.pad_id: p for p in pads}),
            net_rule_map=MappingProxyType(rule_map),
        )

    @classmethod
    def from_board_file(cls, path: str) -> "BoardSnapshot":
        """Load through the existing open board loaders and freeze.

        ``.json`` -> EasyEDA ``board.json`` loader; ``.dsn`` -> Specctra DSN
        loader.  External algorithms therefore never parse DSN/SES themselves.
        """
        from gpurouter.io import load_dsn, load_easyeda_json

        ext = os.path.splitext(str(path))[1].lower()
        if ext == ".json":
            board = load_easyeda_json(str(path))
        elif ext == ".dsn":
            board = load_dsn(str(path))
        else:
            raise ValueError(
                f"unsupported board file extension {ext!r} (expected .json or .dsn)")
        return cls.from_board(board, source_path=os.path.abspath(str(path)))

    # ------------------------------------------------------------------ #
    # accessors
    # ------------------------------------------------------------------ #

    def rule_for(self, net: str) -> Optional[NetRulesSnapshot]:
        """Per-net rule row, or ``None`` when the net has no table entry."""
        return self.net_rule_map.get(str(net))

    def pad_by_id(self, pad_id: int) -> Optional[PadSnapshot]:
        return self.pad_map.get(int(pad_id))

    # ------------------------------------------------------------------ #
    # serialization
    # ------------------------------------------------------------------ #

    def to_dict(self) -> Dict[str, Any]:
        """Plain-JSON dict with deterministic key order (pairs with :meth:`from_dict`)."""
        return {
            "schema": self.schema,
            "units": self.units,
            "name": self.name,
            "source_path": self.source_path,
            "source_format": self.source_format,
            "num_layers": self.num_layers,
            "width_mil": self.width_mil,
            "height_mil": self.height_mil,
            "bbox": list(self.bbox),
            "outline_rings": _rings_out(self.outline_rings),
            "layers": [_obj_dict(li) for li in self.layers],
            "rules": _obj_dict(self.rules),
            "pads": [_pad_out(p) for p in self.pads],
            "tracks": [_track_out(t) for t in self.tracks],
            "vias": [_obj_dict(v) for v in self.vias],
            "keepouts": [_keepout_out(k) for k in self.keepouts],
            "pours": [_pour_out(pr) for pr in self.pours],
            "nets": {net: list(pids) for net, pids in sorted(self.nets.items())},
            "net_rules": [_rule_out(row) for row in self.net_rules],
            "diff_pairs": [list(pair) for pair in self.diff_pairs],
            "ratsnest": [_obj_dict(f) for f in self.ratsnest],
            "summary": dict(self.summary),
        }

    def to_json(self, indent: int = 2) -> str:
        """Deterministic JSON text (sorted keys, ``ensure_ascii=False``)."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BoardSnapshot":
        """Rebuild an equal snapshot from :meth:`to_dict` output."""
        layers = tuple(LayerSnapshot(**_tupleize(d)) for d in data["layers"])
        pads = tuple(
            PadSnapshot(
                pad_id=int(d["pad_id"]), ref=str(d["ref"]), component=str(d["component"]),
                pin_number=str(d["pin_number"]), net=str(d["net"]),
                x=float(d["x"]), y=float(d["y"]),
                layers=_int_tuple(d["layers"]), bbox=_float4(d["bbox"]),
                width_mil=float(d["width_mil"]), height_mil=float(d["height_mil"]),
                drill_diameter=float(d["drill_diameter"]), rotation_deg=float(d["rotation_deg"]),
                padstack_name=str(d["padstack_name"]),
                is_smd=bool(d["is_smd"]), is_through_hole=bool(d["is_through_hole"]),
                shape_rings=_rings_in(d["shape_rings"]),
            )
            for d in data["pads"]
        )
        tracks = tuple(
            TrackSnapshot(
                net=str(d["net"]), layer=int(d["layer"]),
                pts=tuple((float(px), float(py)) for px, py in d["pts"]),
                width_mil=float(d["width_mil"]), locked=bool(d["locked"]),
                source_tag=str(d["source_tag"]), length_mil=float(d["length_mil"]),
            )
            for d in data["tracks"]
        )
        vias = tuple(ViaSnapshot(**_tupleize(d)) for d in data["vias"])
        keepouts = tuple(
            KeepoutSnapshot(
                layers=_int_tuple(d["layers"]), net=str(d["net"]), kind=str(d["kind"]),
                clearance_override=(None if d["clearance_override"] is None
                                    else float(d["clearance_override"])),
                bbox=_float4(d["bbox"]), shape_rings=_rings_in(d["shape_rings"]),
            )
            for d in data["keepouts"]
        )
        pours = tuple(
            PourSnapshot(
                net=str(d["net"]), layer=int(d["layer"]), bbox=_float4(d["bbox"]),
                area_mil2=float(d["area_mil2"]), coverage_ratio=float(d["coverage_ratio"]),
                shape_rings=_rings_in(d["shape_rings"]),
            )
            for d in data["pours"]
        )
        net_rules = tuple(_rule_in(d) for d in data["net_rules"])
        ratsnest = tuple(FlightLineSnapshot(**_tupleize(d)) for d in data["ratsnest"])
        nets = {str(k): tuple(int(pid) for pid in v) for k, v in data["nets"].items()}
        rule_map = {row.net: row for row in net_rules}
        return cls(
            schema=str(data["schema"]),
            units=str(data["units"]),
            name=str(data["name"]),
            source_path=str(data["source_path"]),
            source_format=str(data["source_format"]),
            num_layers=int(data["num_layers"]),
            width_mil=float(data["width_mil"]),
            height_mil=float(data["height_mil"]),
            bbox=_float4(data["bbox"]),
            outline_rings=_rings_in(data["outline_rings"]),
            layers=layers,
            rules=RulesSnapshot(**_tupleize(data["rules"])),
            pads=pads,
            tracks=tracks,
            vias=vias,
            keepouts=keepouts,
            pours=pours,
            nets=MappingProxyType(nets),
            net_rules=net_rules,
            diff_pairs=tuple((str(a), str(b)) for a, b in data["diff_pairs"]),
            ratsnest=ratsnest,
            summary=MappingProxyType(dict(data["summary"])),
            pad_map=MappingProxyType({p.pad_id: p for p in pads}),
            net_rule_map=MappingProxyType(rule_map),
        )

    # ------------------------------------------------------------------ #
    # internal builders
    # ------------------------------------------------------------------ #

    @staticmethod
    def _rule_row(nc: NetConstraint) -> NetRulesSnapshot:
        return NetRulesSnapshot(
            net=str(nc.net),
            role=str(nc.role),
            priority=int(nc.priority),
            min_width_mil=_r(nc.min_width_mil),
            target_width_mil=_r(nc.target_width_mil),
            neck_width_mil=_r(nc.neck_width_mil),
            max_neck_length_mil=_r(nc.max_neck_length_mil),
            clearance_mil=_r(nc.clearance_mil),
            extra_clearance_mil=_r(nc.extra_clearance_mil),
            effective_clearance_mil=_r(nc.effective_clearance_mil),
            diff_partner=str(nc.diff_partner),
            diff_gap_mil=_r(nc.diff_gap_mil),
            si_tier=int(nc.si_tier),
            target_z0_ohm=_r(nc.target_z0_ohm),
            max_skew_mil=_r(nc.max_skew_mil),
            crosstalk_3w_mil=_r(nc.crosstalk_3w_mil),
            min_parallel_vias=int(nc.min_parallel_vias),
            preferred_layers=tuple(int(li) for li in nc.preferred_layers),
            pour_instead_of_route=bool(nc.pour_instead_of_route),
            forbid_via_layer_change=bool(nc.forbid_via_layer_change),
            use_plane_via=bool(nc.use_plane_via),
            repel_from_roles=tuple(str(r) for r in nc.repel_from_roles),
            repel_distance_mil=_r(nc.repel_distance_mil),
        )

    @staticmethod
    def _diff_pairs(board: BoardIR, cs: ConstraintsSet) -> Tuple[Tuple[str, str], ...]:
        """Mirror the open ``build_rules_preview`` differential-pair inference."""
        seen = set()
        pairs: List[Tuple[str, str]] = []
        for net in sorted(board.routable_nets()):
            nc = cs.per_net.get(net)
            partner = (getattr(nc, "diff_partner", "") or "") if nc is not None else ""
            if not partner or partner not in board.nets:
                continue
            key = tuple(sorted((net, partner)))
            if key in seen:
                continue
            seen.add(key)
            pairs.append(key)  # type: ignore[arg-type]
        return tuple(pairs)

    @staticmethod
    def _ratsnest(board: BoardIR, pads: Tuple[PadSnapshot, ...]) -> Tuple[FlightLineSnapshot, ...]:
        """Deterministic per-net minimum spanning tree over pad centers.

        Kruskal over edges sorted by ``(length, pad_a, pad_b)`` so the same
        netlist always yields byte-identical flight lines.
        """
        pad_by_id = {p.pad_id: p for p in pads}
        lines: List[FlightLineSnapshot] = []
        for net in sorted(board.routable_nets()):
            pids = sorted(board.routable_nets()[net])
            if len(pids) < 2:
                continue
            edges: List[Tuple[float, int, int]] = []
            for i, a in enumerate(pids):
                pa = pad_by_id.get(a)
                if pa is None:
                    continue
                for b in pids[i + 1:]:
                    pb = pad_by_id.get(b)
                    if pb is None:
                        continue
                    d = math.hypot(pa.x - pb.x, pa.y - pb.y)
                    edges.append((d, a, b))
            edges.sort()
            parent: Dict[int, int] = {pid: pid for pid in pids}

            def find(node: int) -> int:
                while parent[node] != node:
                    parent[node] = parent[parent[node]]
                    node = parent[node]
                return node

            taken = 0
            need = len(pids) - 1
            for d, a, b in edges:
                ra, rb = find(a), find(b)
                if ra == rb:
                    continue
                parent[ra] = rb
                pa, pb = pad_by_id[a], pad_by_id[b]
                lines.append(FlightLineSnapshot(
                    net=net, pad_a=a, pad_b=b, ref_a=pa.ref, ref_b=pb.ref,
                    x0=pa.x, y0=pa.y, x1=pb.x, y1=pb.y, length_mil=_r(d),
                ))
                taken += 1
                if taken >= need:
                    break
        return tuple(lines)


# ---------------------------------------------------------------------- #
# plain-data conversion helpers (shared by to_dict / from_dict)
# ---------------------------------------------------------------------- #

def _obj_dict(obj: Any) -> Dict[str, Any]:
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


def _tupleize(d: Mapping[str, Any]) -> Dict[str, Any]:
    """Mapping -> plain dict for ``**`` unpacking of scalar-only dataclasses."""
    return {key: val for key, val in d.items()}


def _rings_out(rings: Any) -> List[Any]:
    """Nested ring tuples -> nested lists (JSON-ready), coordinates exact."""
    out: List[Any] = []
    for poly in rings:
        out.append([[[float(x), float(y)] for x, y in ring] for ring in poly])
    return out


def _rings_in(rings: Any) -> Tuple[Tuple[Tuple[Tuple[float, float], ...], ...], ...]:
    out: List[Tuple[Tuple[Tuple[float, float], ...], ...]] = []
    if rings is None:
        return ()
    for poly in rings:
        pr: List[Tuple[Tuple[float, float], ...]] = []
        for ring in poly:
            pr.append(tuple((float(x), float(y)) for x, y in ring))
        out.append(tuple(pr))
    return tuple(out)


def _float4(seq: Any) -> Tuple[float, float, float, float]:
    a, b, c, d = (float(v) for v in seq)
    return (a, b, c, d)


def _int_tuple(seq: Any) -> Tuple[int, ...]:
    return tuple(int(v) for v in seq)


def _pad_out(p: PadSnapshot) -> Dict[str, Any]:
    d = _obj_dict(p)
    d["layers"] = list(p.layers)
    d["bbox"] = list(p.bbox)
    d["shape_rings"] = _rings_out(p.shape_rings)
    return d


def _track_out(t: TrackSnapshot) -> Dict[str, Any]:
    d = _obj_dict(t)
    d["pts"] = [[float(x), float(y)] for x, y in t.pts]
    return d


def _keepout_out(k: KeepoutSnapshot) -> Dict[str, Any]:
    d = _obj_dict(k)
    d["layers"] = list(k.layers)
    d["bbox"] = list(k.bbox)
    d["shape_rings"] = _rings_out(k.shape_rings)
    return d


def _pour_out(pr: PourSnapshot) -> Dict[str, Any]:
    d = _obj_dict(pr)
    d["bbox"] = list(pr.bbox)
    d["shape_rings"] = _rings_out(pr.shape_rings)
    return d


def _rule_out(row: NetRulesSnapshot) -> Dict[str, Any]:
    d = _obj_dict(row)
    d["preferred_layers"] = list(row.preferred_layers)
    d["repel_from_roles"] = list(row.repel_from_roles)
    return d


def _rule_in(d: Mapping[str, Any]) -> NetRulesSnapshot:
    return NetRulesSnapshot(
        net=str(d["net"]), role=str(d["role"]), priority=int(d["priority"]),
        min_width_mil=float(d["min_width_mil"]),
        target_width_mil=float(d["target_width_mil"]),
        neck_width_mil=float(d["neck_width_mil"]),
        max_neck_length_mil=float(d["max_neck_length_mil"]),
        clearance_mil=float(d["clearance_mil"]),
        extra_clearance_mil=float(d["extra_clearance_mil"]),
        effective_clearance_mil=float(d["effective_clearance_mil"]),
        diff_partner=str(d["diff_partner"]), diff_gap_mil=float(d["diff_gap_mil"]),
        si_tier=int(d["si_tier"]), target_z0_ohm=float(d["target_z0_ohm"]),
        max_skew_mil=float(d["max_skew_mil"]),
        crosstalk_3w_mil=float(d["crosstalk_3w_mil"]),
        min_parallel_vias=int(d["min_parallel_vias"]),
        preferred_layers=_int_tuple(d["preferred_layers"]),
        pour_instead_of_route=bool(d["pour_instead_of_route"]),
        forbid_via_layer_change=bool(d["forbid_via_layer_change"]),
        use_plane_via=bool(d["use_plane_via"]),
        repel_from_roles=tuple(str(r) for r in d["repel_from_roles"]),
        repel_distance_mil=float(d["repel_distance_mil"]),
    )


__all__ = [
    "SNAPSHOT_SCHEMA",
    "UNITS",
    "BoardSnapshot",
    "FlightLineSnapshot",
    "KeepoutSnapshot",
    "LayerSnapshot",
    "NetRulesSnapshot",
    "PadSnapshot",
    "PourSnapshot",
    "RulesSnapshot",
    "TrackSnapshot",
    "ViaSnapshot",
]
