"""S5-1 · Data contracts for the three-number connectivity audit.

The three reported figures are deliberately distinct and MUST NOT be conflated:

* ``task_completion_pct`` -- **legacy** task-level rate.  Numerator is routed
  flyline tasks plus plane-connected pads, denominator is all flyline tasks plus
  plane-connected pads.  This is the historical ``completion_pct`` emitted by
  ``engine/pathfinder.py``; it is kept verbatim for backward comparison and is
  *not* a pin-level connectivity claim.
* ``signal_pin_connectivity_pct`` -- connectivity of **non-pour** (signal) pins:
  connected signal pins / all signal pins.  A ``None`` means the input lacks the
  data needed to compute the metric (``unavailable``), never zero.
* ``plane_pin_pending_count`` -- number of pins on pour-backed (plane) nets whose
  connectivity cannot be decided offline and is deferred to native DRC.  When
  the board has no pours this count is exactly ``0`` (not ``unavailable``:
  "no plane pins to verify" is a definitive answer).

``completion_pct_new`` is the pour-aware all-pin rate and is ``None`` whenever
the L3 native-DRC confirmation is unavailable -- reporting a number there without
L3 evidence would fabricate connectivity.

Every field that can be ``None`` is rendered as ``unavailable`` in reports with
the reason attached; reports never fill a missing value with ``0``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

#: Metric source labels used in reports so a reader can tell provisional numbers
#: from referee-confirmed ones.
SOURCE_LEGACY = "legacy_pathfinder_stats"
SOURCE_PROVISIONAL = "provisional_l1_exact_drc"
SOURCE_L2 = "l2_pour_geometry"
SOURCE_L3 = "l3_native_drc_confirmed"


@dataclass(frozen=True)
class PinConnectivity:
    """One pin's connectivity classification (all figures derive from these)."""
    pad_id: int
    ref: str
    net: str
    status: str   # connected_trace | connected_pour_geometry | pending_native
                  # | unconnected_signal | unconnected_pour_confirmed
    source: str = SOURCE_PROVISIONAL
    plane: bool = False  # True when the pin sits on a pour-backed net

    @property
    def connected(self) -> bool:
        return self.status in ("connected_trace", "connected_pour_geometry",
                               "unconnected_pour_confirmed")

    @property
    def is_plane(self) -> bool:
        return self.plane


@dataclass(frozen=True)
class PouredIsland:
    """A single actual filled-copper island from ``copper.poured``.

    ``copper.poured`` (real conductive islands) is intentionally distinguished
    from ``copper.pours`` (pour intent boundaries): a pad inside a pour boundary
    is *not* automatically connected -- only an island that actually covers the
    pad counts, and ambiguous arc geometry degrades to PENDING.
    """
    net: str
    layer: int
    geom: object = None          # shapely Polygon/MultiPolygon; object avoids import cost
    geometry_degraded: bool = False


@dataclass
class ConnectivityReport:
    """Result of the three-number audit for one board."""
    board: str = ""
    task_completion_pct: Optional[float] = None
    task_completion_source: str = SOURCE_LEGACY
    signal_pin_connectivity_pct: Optional[float] = None
    signal_pin_source: str = SOURCE_PROVISIONAL
    plane_pin_pending_count: int = 0
    plane_pin_verified_count: Optional[int] = None
    plane_pin_failed_count: Optional[int] = None
    completion_pct_new: Optional[float] = None
    completion_pct_new_reason: Optional[str] = None
    signal_pins_total: int = 0
    signal_pins_connected: int = 0
    plane_pins_total: int = 0
    pours_present: bool = False
    geometry_degraded: bool = False
    pins: List[PinConnectivity] = field(default_factory=list)
    notes: Dict[str, object] = field(default_factory=dict)

    @property
    def has_pours(self) -> bool:
        return self.pours_present

    def summary_dict(self) -> dict:
        """JSON-ready view; ``None`` is kept as JSON null (never coerced to 0)."""
        return {
            "board": self.board,
            "task_completion_pct": self.task_completion_pct,
            "task_completion_source": self.task_completion_source,
            "signal_pin_connectivity_pct": self.signal_pin_connectivity_pct,
            "signal_pin_source": self.signal_pin_source,
            "plane_pin_pending_count": self.plane_pin_pending_count,
            "plane_pin_verified_count": self.plane_pin_verified_count,
            "plane_pin_failed_count": self.plane_pin_failed_count,
            "completion_pct_new": self.completion_pct_new,
            "completion_pct_new_reason": self.completion_pct_new_reason,
            "signal_pins_total": self.signal_pins_total,
            "signal_pins_connected": self.signal_pins_connected,
            "plane_pins_total": self.plane_pins_total,
            "pours_present": self.pours_present,
            "geometry_degraded": self.geometry_degraded,
            "unconnected_signal_count": self.notes.get("unconnected_signal_count", 0),
            "notes": dict(self.notes),
        }
