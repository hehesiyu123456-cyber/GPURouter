# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Structured ExactDRC JSON report (deliverable 4 of the AI-algorithm SDK).

Read-only outer wrapper around the frozen referee entry point
``gpurouter.drc.check_board_drc``: it runs the referee once and maps the
plain-data ``DRCReport`` / ``DRCViolation`` dataclasses (``gpurouter.core.ir``)
into a flat, language-neutral JSON document.  The referee module itself is
never modified and no Python object leaks into the payload.

Contract rules (enforced by tests):

- Flat JSON-serializable plain data only; deterministic key order via
  ``sort_keys=True``; all lengths / positions in **mil** (``units == "mil"``).
- Every violation entry carries: ``type`` (referee sub_type), ``category``,
  ``layer``, ``pos`` ``[x, y]``, ``net_a`` / ``net_b``, ``actual_mil``,
  ``required_mil``, ``deficit_mil``, ``element_ids``, ``detail``.
- ``element_ids`` is always ``null``: the source dataclass carries no element
  ids and nothing is invented.
- ``deficit_mil`` equals ``required_mil - actual_mil`` whenever the referee
  measured a real clearance (``required_mil > 0``); connectivity violations
  carry no geometry measurement in the dataclass (both fields default to
  ``0.0``), so their ``deficit_mil`` is ``null`` instead of a fabricated zero.
- Fields absent from the dataclasses are ``null`` — values are never invented.
- Per-net hotspots: violation count, heaviest deficit, involved types;
  ordered by count (desc) then net id; ``top_hotspots`` truncates (``None``
  keeps every net).

Same-net semantics of the referee (verified read-only against the locked
``exact_drc.py`` and pinned by tests; also emitted as ``same_net_semantics``):

- same-net copper-to-copper (track / via ring / pad) is exempt;
- same-net drill-to-drill IS audited when at least one hole belongs to a
  non-locked (routed) via, required = ``clearance_hole_hole``; identical hole
  centres (centroid distance < 0.05 mil) are exempt;
- same-net drill-to-copper is exempt;
- same-net keepout-to-copper is audited when the copper is routed;
- board edge applies to routed (non-locked) tracks only and is reported under
  category ``Clearance Error`` with sub_type ``Copper to Board Edge`` (the
  category ``Edge Clearance`` is never emitted by this referee).
- the arena_sdk ``BoardOracle`` treats ALL same-net copper (hole pairs
  included) as non-obstacles for placement heuristics; this ExactDRC JSON is
  the compliance authority.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from gpurouter.core.ir import BoardIR, DRCReport, RouteResult

DRC_REPORT_SCHEMA = "gpurouter.arena_sdk.drc_report/1"
UNITS = "mil"

#: Default hotspot truncation.
TOP_HOTSPOTS_DEFAULT = 10

#: Referee same-net / scope semantics, emitted verbatim into every report.
SAME_NET_SEMANTICS: Dict[str, str] = {
    "same_net_copper_pairs": "exempt (track / via ring / pad copper of one net is never checked against itself)",
    "same_net_hole_to_hole": (
        "audited when at least one hole belongs to a non-locked (routed) via; "
        "required = rules.clearance_hole_hole; identical hole centres "
        "(centroid distance < 0.05 mil) exempt"
    ),
    "same_net_hole_to_copper": "exempt",
    "same_net_keepout_to_copper": (
        "audited when the copper is routed (non-locked); required = rules.clearance_keepout"
    ),
    "board_edge_scope": (
        "routed (non-locked) tracks only; reported as category 'Clearance Error' with "
        "sub_type 'Copper to Board Edge'; the category 'Edge Clearance' is never emitted"
    ),
    "width_rules": "ExactDRC audits connectivity and clearances only; trace width is not a referee rule",
    "oracle_note": (
        "arena_sdk BoardOracle treats all same-net copper (hole pairs included) as "
        "non-obstacles for placement heuristics; this ExactDRC JSON report is the "
        "compliance authority"
    ),
}

_VIOLATION_KEYS = (
    "actual_mil",
    "category",
    "deficit_mil",
    "detail",
    "element_ids",
    "layer",
    "net_a",
    "net_b",
    "pos",
    "required_mil",
    "type",
)


def _deficit_mil(required: float, actual: float) -> Optional[float]:
    """``required - actual`` for real clearance measurements, else ``None``.

    Connectivity violations carry no geometry measurement (the dataclass
    defaults both fields to ``0.0``); reporting a fabricated ``0.0`` deficit
    for them would read as "clearance fine", so they stay ``null``.
    """
    if required > 0.0:
        return round(required - actual, 3)
    return None


def _violation_dict(v: Any) -> Dict[str, Any]:
    return {
        "type": v.sub_type,
        "category": v.category,
        "layer": v.layer,
        "pos": [round(v.x, 3), round(v.y, 3)],
        "net_a": v.net_a,
        "net_b": v.net_b,
        "actual_mil": round(v.measured_mil, 3),
        "required_mil": round(v.required_mil, 3),
        "deficit_mil": _deficit_mil(round(v.required_mil, 3), round(v.measured_mil, 3)),
        "element_ids": None,
        "detail": v.detail,
    }


def _hotspots(violation_entries: List[Dict[str, Any]], top: Optional[int]) -> List[Dict[str, Any]]:
    """Per-net violation hotspots ordered by count desc, then net id."""
    agg: Dict[str, Dict[str, Any]] = {}
    for entry in violation_entries:
        net = entry["net_a"]
        bucket = agg.setdefault(
            net,
            {"net": net, "violation_count": 0, "max_deficit_mil": None, "types": set()},
        )
        bucket["violation_count"] += 1
        deficit = bucket["max_deficit_mil"]
        new_deficit = entry["deficit_mil"]
        if new_deficit is not None and (deficit is None or new_deficit > deficit):
            bucket["max_deficit_mil"] = new_deficit
        bucket["types"].add(entry["type"])
    out = [
        {
            "net": b["net"],
            "violation_count": b["violation_count"],
            "max_deficit_mil": b["max_deficit_mil"],
            "types": sorted(b["types"]),
        }
        for b in agg.values()
    ]
    out.sort(key=lambda h: (-h["violation_count"], h["net"]))
    if top is not None:
        out = out[: max(0, int(top))]
    return out


def map_drc_report(report: DRCReport, top_hotspots: Optional[int] = TOP_HOTSPOTS_DEFAULT) -> Dict[str, Any]:
    """Map one ``DRCReport`` dataclass into the flat JSON document (pure)."""
    violations = [_violation_dict(v) for v in report.violations]
    return {
        "schema": DRC_REPORT_SCHEMA,
        "units": UNITS,
        "passed": bool(report.passed),
        "total": int(report.total),
        "elapsed_ms": round(report.elapsed_ms, 3),
        "counts": {k: int(report.counts[k]) for k in sorted(report.counts)},
        "sub_counts": {k: int(report.sub_counts[k]) for k in sorted(report.sub_counts)},
        "violations": violations,
        "hotspots": _hotspots(violations, top_hotspots),
        "same_net_semantics": dict(SAME_NET_SEMANTICS),
    }


def exact_drc_report(
    board: BoardIR,
    result: Optional[RouteResult] = None,
    include_fixed: bool = True,
    include_same_footprint: bool = False,
    touch_tol_mil: float = 0.05,
    clearance_eps_mil: float = 0.08,
    top_hotspots: Optional[int] = TOP_HOTSPOTS_DEFAULT,
) -> Dict[str, Any]:
    """Run the frozen ExactDRC referee once and return its flat JSON report.

    Pure CPU, offline, read-only with respect to the referee: the locked
    ``gpurouter.drc.exact_drc`` module is imported lazily and called through
    its public entry point; arguments pass through unchanged.
    """
    from gpurouter.drc.exact_drc import check_board_drc

    report = check_board_drc(
        board,
        result,
        include_fixed=include_fixed,
        include_same_footprint=include_same_footprint,
        touch_tol_mil=touch_tol_mil,
        clearance_eps_mil=clearance_eps_mil,
    )
    return map_drc_report(report, top_hotspots=top_hotspots)


def drc_report_to_json(report: DRCReport, top_hotspots: Optional[int] = TOP_HOTSPOTS_DEFAULT) -> str:
    """Deterministic JSON string for one ``DRCReport`` (``sort_keys=True``).

    Two serializations of the same report are byte-identical; two fresh runs
    of the referee differ only in ``elapsed_ms`` (a timing field).
    """
    return json.dumps(
        map_drc_report(report, top_hotspots=top_hotspots),
        ensure_ascii=False,
        sort_keys=True,
    )
