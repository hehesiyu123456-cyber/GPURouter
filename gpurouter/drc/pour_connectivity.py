"""S5-1 · Three-number connectivity audit over ExactDRC output.

This module is a **read-only consumer** of the locked ``exact_drc`` referee:
it never changes ``check_board_drc`` and never re-implements connectivity.  It
classifies the referee's ``Unconnected Pin`` violations by net against
``BoardIR.pour_nets``:

* non-pour net unconnected islands  -> real signal defect (UNCONNECTED_SIGNAL);
* pour-net unconnected islands      -> PENDING_NATIVE (offline referee does not
  model poured copper, so a native-DRC confirmation is required before calling
  these pins connected or failed).

A pin that is not reported unconnected by ExactDRC is counted as connected via
traces.  The historical task-level completion (from pathfinder stats) is carried
through unchanged and merely relabelled ``legacy``.

The three figures are therefore deliberately *not* the same number:
    task_completion_pct          legacy task/flyline level (may include plane pads)
    signal_pin_connectivity_pct  connected non-pour pins / all non-pour pins
    plane_pin_pending_count      pour-net pins awaiting native DRC confirmation

``completion_pct_new`` stays ``None`` until native DRC confirms the plane pins;
callers may attach it via ``attach_native_confirmation`` when L3 data exists.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

from ..core.ir import BoardIR, DRCReport
from .connectivity_types import (
    SOURCE_LEGACY,
    SOURCE_PROVISIONAL,
    ConnectivityReport,
    PinConnectivity,
)
from .exact_drc import check_board_drc  # noqa: F401  (documented read-only source)


def _is_plane_net(board: BoardIR, net: str) -> bool:
    """True when the net is pour-backed by the board's *intent* or actual copper."""
    if net in getattr(board, "pour_nets", ()):
        return True
    return any(getattr(island, "net", None) == net
               for island in getattr(board, "poured_islands", ()))


def _island_size(detail: str) -> int:
    """Parse the pin count from an ExactDRC ``Pad ... island (N pins)`` detail."""
    try:
        marker = "island ("
        start = detail.index(marker) + len(marker)
        end = detail.index(" pins)", start)
        return max(1, int(detail[start:end]))
    except (ValueError, IndexError):
        return 1


def _island_ref(detail: str) -> Optional[str]:
    """Parse the representative pad ref from an ExactDRC island detail."""
    try:
        return detail.split("Pad ", 1)[1].split(" island", 1)[0]
    except IndexError:
        return None


def audit_connectivity(
    board: BoardIR,
    drc_report: DRCReport,
    legacy_completion_pct: Optional[float] = None,
    routed_nets: Optional[Iterable[str]] = None,
) -> ConnectivityReport:
    """Produce the three-number report from a locked ExactDRC result.

    ``routed_nets`` is optional; when supplied it lets the audit distinguish
    "connected because a trace touched a second pad" from "simply not listed as
    unconnected".  The locked referee already provides the latter via absence of
    an ``Unconnected Pin`` violation, which is sufficient for a provisional
    signal-pin figure.
    """
    report = ConnectivityReport(board=board.name)
    report.task_completion_pct = legacy_completion_pct
    report.task_completion_source = SOURCE_LEGACY
    report.signal_pin_source = SOURCE_PROVISIONAL

    pour_nets = set(getattr(board, "pour_nets", ()) or ())
    report.pours_present = bool(pour_nets or getattr(board, "poured_islands", ()))
    report.geometry_degraded = bool(getattr(board, "pour_geometry_degraded", False))

    # ExactDRC emits one violation per disconnected island, naming its
    # representative pad and the island size.  Track the representative pins
    # explicitly so pins in the reference (largest) island stay "connected".
    unconnected_refs: Dict[str, set] = {}
    unconnected_by_net: Dict[str, int] = {}
    for v in drc_report.violations:
        if v.sub_type != "Unconnected Pin":
            continue
        n = _island_size(v.detail)
        unconnected_by_net[v.net_a] = unconnected_by_net.get(v.net_a, 0) + n
        ref = _island_ref(v.detail)
        if ref:
            unconnected_refs.setdefault(v.net_a, set()).add(ref)

    # All pads on routable nets belong to either the signal or plane group.
    routable = board.routable_nets()
    for net, pad_ids in routable.items():
        is_plane = _is_plane_net(board, net)
        refs = unconnected_refs.get(net, set())
        for pid in pad_ids:
            pad = board.pads[pid]
            unconnected = pad.ref in refs
            if is_plane:
                status = "pending_native" if unconnected else "connected_trace"
            else:
                status = "unconnected_signal" if unconnected else "connected_trace"
            report.pins.append(PinConnectivity(
                pad_id=pid, ref=pad.ref, net=net, status=status,
                source=SOURCE_PROVISIONAL, plane=is_plane,
            ))

    signal = [p for p in report.pins if not p.is_plane]
    planes = [p for p in report.pins if p.is_plane]
    report.signal_pins_total = len(signal)
    report.signal_pins_connected = sum(1 for p in signal if p.connected)
    report.signal_pin_connectivity_pct = (
        round(100.0 * report.signal_pins_connected / report.signal_pins_total, 2)
        if report.signal_pins_total else None
    )
    report.plane_pins_total = len(planes)
    report.plane_pin_pending_count = sum(1 for p in planes if p.status == "pending_native")
    # L3 not wired in yet: these must stay None (unavailable), never 0.
    report.plane_pin_verified_count = None
    report.plane_pin_failed_count = None
    report.completion_pct_new = None
    report.completion_pct_new_reason = "L3 native DRC confirmation unavailable"
    report.notes["unconnected_signal_count"] = sum(
        _island_size(v.detail) for v in drc_report.violations
        if v.sub_type == "Unconnected Pin" and not _is_plane_net(board, v.net_a)
    )
    report.notes["unconnected_pin_violations"] = sum(
        1 for v in drc_report.violations if v.sub_type == "Unconnected Pin"
    )
    return report


def attach_native_confirmation(
    report: ConnectivityReport,
    verified_per_net: Optional[Dict[str, int]] = None,
    failed_per_net: Optional[Dict[str, int]] = None,
) -> ConnectivityReport:
    """Attach L3 native-DRC confirmation and fill ``completion_pct_new``.

    Only call this with a fresh, pour-aware native DRC result.  Plane pins not
    mentioned by the native DRC remain PENDING (never silently marked good).
    """
    verified_per_net = dict(verified_per_net or {})
    failed_per_net = dict(failed_per_net or {})
    confirmed_total = 0
    failed_total = 0
    pending_total = 0
    new_pins = []
    for pin in report.pins:
        if not pin.is_plane:
            new_pins.append(pin)
            continue
        net = pin.net
        if net in failed_per_net:
            status = "unconnected_pour_confirmed"
            failed_total += 1
        elif net in verified_per_net:
            status = "connected_pour_geometry"
            confirmed_total += 1
        else:
            status = "pending_native"
            pending_total += 1
        new_pins.append(PinConnectivity(
            pin.pad_id, pin.ref, net, status, source="l3_native_drc_confirmed",
            plane=pin.plane,
        ))
    report.pins = new_pins
    report.plane_pin_pending_count = pending_total
    report.plane_pin_verified_count = confirmed_total
    report.plane_pin_failed_count = failed_total
    if pending_total == 0:
        connected = report.signal_pins_connected + confirmed_total
        total = report.signal_pins_total + report.plane_pins_total
        report.completion_pct_new = round(100.0 * connected / total, 2) if total else None
        report.completion_pct_new_reason = None
    else:
        report.completion_pct_new = None
        report.completion_pct_new_reason = f"{pending_total} plane pins still pending native DRC"
    return report


def audit_pour_connectivity(
    board: BoardIR,
    result=None,
    legacy_completion_pct: Optional[float] = None,
    include_fixed: bool = False,
) -> ConnectivityReport:
    """Convenience wrapper: run the locked referee, then classify its output.

    ``result`` is a ``RouteResult`` (or ``None`` for a copper-only board).  The
    DRC call mirrors the report runner (``include_fixed=False`` judges the GPU
    route itself) but never mutates either input.
    """
    drc = check_board_drc(board, result, include_fixed=include_fixed)
    return audit_connectivity(board, drc, legacy_completion_pct=legacy_completion_pct)
