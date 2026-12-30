"""Core Intermediate Representation (BoardIR & RouteResult).

Clean-room commercial-ready data contracts shared between the GPU routing
microkernel and all external plugins (EasyEDA bridge, Specctra DSN/SES,
ComfyUI workbench, SPICE parasitic simulator, and LicenseGuard).

Units: all coordinates and dimensions are in **mils** (1 mil = 0.0254 mm),
origin bottom-left, Y-axis pointing up.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry


@dataclass(frozen=True)
class LayerSpec:
    """Physical copper layer descriptor."""
    index: int                  # 0 .. N-1 (0 = TopLayer, N-1 = BottomLayer)
    name: str                   # Specctra canonical name: TopLayer, Inner1.., BottomLayer
    easyeda_id: int             # EasyEDA Pro copper layer ID (1=Top, 15..=Inner, 2=Bottom)
    kind: str = "signal"        # 'signal' | 'plane' | 'mixed'
    copper_oz: float = 1.0      # 1 oz = 1.378 mil thickness
    dielectric_mil: float = 4.5 # dielectric thickness to nearest reference plane
    er: float = 4.4             # FR-4 relative permittivity

    @property
    def thickness_mil(self) -> float:
        return self.copper_oz * 1.378


def build_standard_stackup(num_layers: int) -> List[LayerSpec]:
    """Build standard EasyEDA/Specctra copper layer table for 1..32 layers."""
    if num_layers < 1 or num_layers > 32:
        raise ValueError(f"Unsupported layer count: {num_layers} (expected 1..32)")
    if num_layers == 1:
        return [LayerSpec(0, "TopLayer", 1, copper_oz=1.0)]
    specs: List[LayerSpec] = [LayerSpec(0, "TopLayer", 1, copper_oz=1.0)]
    for i in range(1, num_layers - 1):
        specs.append(LayerSpec(i, f"Inner{i}", 14 + i, copper_oz=0.5))
    specs.append(LayerSpec(num_layers - 1, "BottomLayer", 2, copper_oz=1.0))
    return specs


@dataclass
class Pad:
    """Physical component pad with exact per-layer geometry."""
    pad_id: int
    ref: str                              # Unique "Comp.Pin" or DSN ref
    component: str
    pin_number: str
    net: str                              # "" if unconnected
    x: float
    y: float
    layers: Tuple[int, ...]               # Layer indices (0..N-1) where copper exists
    shape_geom: BaseGeometry              # Exact Shapely Polygon in board coords (mil)
    drill_diameter: float = 0.0           # >0 for through-hole plated/NPTH pads
    rotation_deg: float = 0.0
    padstack_name: str = ""

    @property
    def is_smd(self) -> bool:
        return len(self.layers) == 1 and self.drill_diameter <= 0.0

    @property
    def is_through_hole(self) -> bool:
        return len(self.layers) > 1 or self.drill_diameter > 0.0

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return self.shape_geom.bounds


@dataclass
class TrackSeg:
    """Single copper polyline or segment on a single layer."""
    net: str
    layer: int                            # Layer index (0..N-1)
    pts: Tuple[Tuple[float, float], ...]  # >= 2 vertices in mil
    width: float                          # Trace width in mil
    locked: bool = False
    source_tag: str = "routed"            # 'fixed' | 'fanout' | 'routed' | 'neckdown'

    def to_geom(self) -> BaseGeometry:
        if len(self.pts) < 2:
            return Point(self.pts[0]).buffer(self.width * 0.5, quad_segs=8)
        return LineString(self.pts).buffer(self.width * 0.5, cap_style="round", join_style="round", quad_segs=8)

    @property
    def length_mil(self) -> float:
        if len(self.pts) < 2:
            return 0.0
        arr = np.asarray(self.pts, dtype=np.float64)
        return float(np.sum(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))))


# P2-B (opt-in): memoise the pure circle geometries recomputed tens of
# thousands of times per M4 run (cProfile: drill_geom 59k calls / 1.33s,
# copper_geom 26k calls / 0.60s).  Key is (id, x, y, radius) so an in-place
# field change always misses; OFF leaves the original methods untouched.
import os as _os
from functools import lru_cache as _lru_cache

# v2.3 §4.1: id()-keyed geometry cache retired (non-deterministic).
_CPP_GEOM_CACHE = False


@_lru_cache(maxsize=16384)
def _cached_circle(obj_id: int, x: float, y: float, radius: float, segs: int):
    return Point(x, y).buffer(radius, quad_segs=segs)


@dataclass
class ViaInst:
    """Physical via instance spanning start_layer .. end_layer."""
    net: str
    x: float
    y: float
    diameter: float                       # Outer copper annular ring diameter (mil)
    drill: float                          # Finished hole diameter (mil)
    start_layer: int = 0
    end_layer: int = -1                   # Resolved to num_layers - 1 on insertion
    padstack: str = "via0"
    locked: bool = False
    source_tag: str = "routed"

    def normalized_span(self, num_layers: int) -> Tuple[int, int]:
        """Return inclusive ``(lo, hi)`` copper layers, normalizing ``end_layer < 0``.

        ``end_layer < 0`` is the engine-wide sentinel for "last layer" and is
        resolved to ``num_layers - 1``; explicit ``end_layer`` values are kept
        verbatim (only start/end order is normalized).
        """
        hi = num_layers - 1 if self.end_layer < 0 else self.end_layer
        return (min(self.start_layer, hi), max(self.start_layer, hi))

    def spans_layer(self, layer_idx: int, num_layers: Optional[int] = None) -> bool:
        """True if this via carries copper on ``layer_idx``.

        ``end_layer < 0`` means the last layer.  When ``num_layers`` is given,
        it is normalized to ``num_layers - 1`` exactly; otherwise the legacy
        "from start_layer upward" interpretation is preserved for callers that
        do not know the stackup.  Reading the sentinel literally used to make
        an unresolved via span only its start layer.
        """
        if self.end_layer < 0 and num_layers is None:
            return layer_idx >= self.start_layer
        hi = (num_layers - 1 if self.end_layer < 0 else self.end_layer) if num_layers else self.end_layer
        lo = min(self.start_layer, hi)
        hi = max(self.start_layer, hi)
        return lo <= layer_idx <= hi

    def copper_geom(self) -> BaseGeometry:
        if _CPP_GEOM_CACHE:
            return _cached_circle(id(self), self.x, self.y, self.diameter * 0.5, 12)
        return Point(self.x, self.y).buffer(self.diameter * 0.5, quad_segs=12)

    def drill_geom(self) -> BaseGeometry:
        if _CPP_GEOM_CACHE:
            return _cached_circle(id(self), self.x, self.y, self.drill * 0.5, 12)
        return Point(self.x, self.y).buffer(self.drill * 0.5, quad_segs=12)


@dataclass
class PourRegion:
    """Net-bound copper pour / inner-plane region used for plane-aware routing."""
    net: str
    layer: int
    geom: BaseGeometry
    area_mil2: float = 0.0
    coverage_ratio: float = 0.0     # region area / board outline area


@dataclass
class Keepout:
    """Keepout / mounting hole / cutout / foreign copper obstacle."""
    layers: Tuple[int, ...]               # Applicable layer indices
    geom: BaseGeometry                    # Shapely Polygon / MultiPolygon
    net: str = ""                         # "" = blocks all nets (e.g. NPTH hole / board cutout)
    kind: str = "all"                     # 'all' | 'wire' | 'via' | 'hole'
    clearance_override: Optional[float] = None


@dataclass
class GlobalDesignRules:
    """Board-wide baseline design rules (mils), aligned to EasyEDA Pro native DRC."""
    clearance_pad_track: float = 6.05
    clearance_track_track: float = 6.05
    clearance_via_track: float = 6.05
    clearance_via_via: float = 6.05
    clearance_hole_track: float = 7.00      # EasyEDA native: >= 6.9 mil (0.175 mm)
    clearance_hole_hole: float = 12.00      # EasyEDA native: >= 11.8 mil (0.30 mm), even same-net!
    clearance_keepout: float = 12.00        # EasyEDA native: Slot/Cutout to Track >= 11.8 mil
    clearance_copper_edge: float = 10.20
    track_width_default: float = 10.0
    track_width_min: float = 5.0
    power_width_default: float = 20.0
    via_diameter_default: float = 24.02
    via_drill_default: float = 12.01
    via_padstack_default: str = "via0"

    # ------------------------------------------------------------------
    # ExactDRC-aligned via placement radii.
    #
    # The referee audits a via TWICE: once through its annular copper ring
    # (`Via to *` -> clearance_via_track / clearance_via_via) and once through
    # its drill barrel (`Hole to *` -> clearance_hole_track).  On fine-pitch
    # boards the *drill* term is the stricter of the two, so any via-legality
    # test that only looks at the copper ring lets a `Hole to Pad` violation
    # escape all the way into the exported SES.
    # ------------------------------------------------------------------

    def via_center_block_mil(self, copper_clearance: float = 0.0,
                             diameter: float = 0.0, drill: float = 0.0) -> float:
        """Distance a *foreign* via centre must keep from a copper edge.

        ``copper_clearance`` is the rule for the copper-to-copper pair being
        tested (pad_track / track_track / via_via); the drill term is always
        ``clearance_hole_track`` because ExactDRC measures `Hole to <anything>`
        from the barrel edge.
        """
        d = diameter if diameter > 0 else self.via_diameter_default
        h = drill if drill > 0 else self.via_drill_default
        cu = copper_clearance if copper_clearance > 0 else max(
            self.clearance_via_track, self.clearance_via_via)
        return max(cu + 0.5 * d, self.clearance_hole_track + 0.5 * h)

    def via_center_block_from_drill_mil(self, diameter: float = 0.0) -> float:
        """Distance a foreign via centre must keep from an existing drill edge."""
        d = diameter if diameter > 0 else self.via_diameter_default
        return self.clearance_hole_track + 0.5 * d

    def via_center_block_drill_to_drill_mil(self, drill: float = 0.0) -> float:
        """Centre-to-centre distance two via drills must keep (enforced even same-net)."""
        h = drill if drill > 0 else self.via_drill_default
        return self.clearance_hole_hole + 0.5 * h


@dataclass
class BoardIR:
    """Canonical board intermediate representation."""
    name: str
    source_path: str = ""
    source_format: str = "unknown"        # 'easyeda_json' | 'dsn'
    host_cad: str = "EasyEDA Pro"
    host_version: str = "4.1.71"
    resolution: int = 1000                # SES integer scale per mil
    outline: Polygon = field(default_factory=Polygon)
    layers: List[LayerSpec] = field(default_factory=list)
    rules: GlobalDesignRules = field(default_factory=GlobalDesignRules)
    pads: List[Pad] = field(default_factory=list)
    nets: Dict[str, List[int]] = field(default_factory=dict)  # net_name -> [pad_id, ...]
    fixed_tracks: List[TrackSeg] = field(default_factory=list)
    fixed_vias: List[ViaInst] = field(default_factory=list)
    keepouts: List[Keepout] = field(default_factory=list)
    pour_regions: List[PourRegion] = field(default_factory=list)
    pour_nets: set = field(default_factory=set)   # nets with >=35% board-area copper
    placement_meta: List[Tuple[str, float, float, str, float]] = field(default_factory=list)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        return self.outline.bounds

    @property
    def width_mil(self) -> float:
        x0, _, x1, _ = self.bounds
        return x1 - x0

    @property
    def height_mil(self) -> float:
        _, y0, _, y1 = self.bounds
        return y1 - y0

    def layer_by_name(self, name: str) -> Optional[LayerSpec]:
        for spec in self.layers:
            if spec.name == name:
                return spec
        return None

    def layer_by_easyeda_id(self, lid: int) -> Optional[LayerSpec]:
        for spec in self.layers:
            if spec.easyeda_id == lid:
                return spec
        return None

    def routable_nets(self) -> Dict[str, List[int]]:
        return {n: pids for n, pids in self.nets.items() if n and len(pids) >= 2}

    def connection_count(self) -> int:
        return sum(len(pids) - 1 for pids in self.routable_nets().values())

    def summary_dict(self) -> dict:
        rn = self.routable_nets()
        return {
            "name": self.name,
            "source_format": self.source_format,
            "layers": [l.name for l in self.layers],
            "size_mil": (round(self.width_mil, 2), round(self.height_mil, 2)),
            "size_mm": (round(self.width_mil * 0.0254, 2), round(self.height_mil * 0.0254, 2)),
            "pads_total": len(self.pads),
            "pads_smd": sum(1 for p in self.pads if p.is_smd),
            "pads_th": sum(1 for p in self.pads if p.is_through_hole),
            "nets_routable": len(rn),
            "connections": self.connection_count(),
            "fixed_tracks": len(self.fixed_tracks),
            "fixed_vias": len(self.fixed_vias),
            "keepouts": len(self.keepouts),
            "pour_nets": sorted(self.pour_nets),
        }


@dataclass
class DRCViolation:
    """Single geometric or connectivity violation."""
    category: str                         # 'Connection Error' | 'Clearance Error' | 'Edge Clearance'
    sub_type: str                         # 'Unconnected Pin' | 'Dangling Endpoint' | 'Track to Via' | ...
    net_a: str
    net_b: str
    layer: str
    x: float
    y: float
    measured_mil: float = 0.0
    required_mil: float = 0.0
    detail: str = ""


@dataclass
class DRCReport:
    """Structured offline exact DRC & connectivity report."""
    passed: bool
    total: int
    counts: Dict[str, int]
    sub_counts: Dict[str, int]
    violations: List[DRCViolation] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def summary_dict(self) -> dict:
        return {
            "passed": self.passed,
            "total": self.total,
            "counts": dict(self.counts),
            "sub_counts": dict(self.sub_counts),
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


@dataclass
class RouteResult:
    """Canonical output emitted by the routing engine and consumed by plugins."""
    board_name: str
    tracks: List[TrackSeg] = field(default_factory=list)
    vias: List[ViaInst] = field(default_factory=list)
    unrouted_pairs: List[Tuple[str, int, int]] = field(default_factory=list)
    drc_report: Optional[DRCReport] = None
    telemetry: Dict[str, object] = field(default_factory=dict)

    def all_tracks(self, board: BoardIR, include_fixed: bool = True) -> List[TrackSeg]:
        return (list(board.fixed_tracks) + list(self.tracks)) if include_fixed else list(self.tracks)

    def all_vias(self, board: BoardIR, include_fixed: bool = True) -> List[ViaInst]:
        return (list(board.fixed_vias) + list(self.vias)) if include_fixed else list(self.vias)
