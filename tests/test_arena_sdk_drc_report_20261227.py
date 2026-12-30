"""arena_sdk deliverable 4: structured ExactDRC JSON report contract tests.

Pure CPU, fully offline.  Covers:
1. violating synthetic board (short / insufficient clearance / width-starved
   stub) -> per-violation field completeness, deficit = required - actual,
   counts consistency, exact per-net hotspots;
2. clean board -> 0 violations, valid JSON;
3. deterministic key order (same report -> byte-identical JSON; fresh referee
   runs differ only in elapsed_ms);
4. the same-net verdict (phase-2 open question, settled read-only against the
   locked referee and pinned here by real referee runs):
   - same-net copper pairs (even overlapping / 2 mil apart) are exempt;
   - same-net hole-to-hole IS audited when at least one hole belongs to a
     non-locked via (required = clearance_hole_hole = 12 mil default);
   - same-net hole-to-copper is exempt.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from shapely.geometry import box

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpurouter.arena_sdk import (
    DRC_REPORT_SCHEMA,
    UNITS,
    drc_report_to_json,
    exact_drc_report,
    map_drc_report,
)
from gpurouter.core.ir import (
    BoardIR,
    DRCReport,
    GlobalDesignRules,
    Pad,
    RouteResult,
    TrackSeg,
    ViaInst,
    build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc

_VIOLATION_KEYS = {
    "actual_mil", "category", "deficit_mil", "detail", "element_ids", "layer",
    "net_a", "net_b", "pos", "required_mil", "type",
}


def _pad(pid, ref, comp, pin, net, x, y, w=24.0, h=24.0):
    return Pad(pad_id=pid, ref=ref, component=comp, pin_number=pin, net=net,
               x=x, y=y, layers=(0,), shape_geom=box(x - w / 2.0, y - h / 2.0,
                                                     x + w / 2.0, y + h / 2.0),
               drill_diameter=0.0, rotation_deg=0.0, padstack_name="pad0")


def _board(name):
    b = BoardIR(name=name, source_format="easyeda_json")
    b.outline = box(0.0, 0.0, 800.0, 600.0)
    b.layers = build_standard_stackup(2)
    b.rules = GlobalDesignRules()
    return b


def _seg(net, pts, width=10.0, layer=0):
    return TrackSeg(net=net, layer=layer, pts=tuple(pts), width=width,
                    locked=False, source_tag="routed")


def _violating_board():
    """Short + insufficient clearance + width-starved stub, all real copper.

    Expected referee output (hand-derived, pinned by the tests below):
    - A x B straight crossing at (400, 300): Track to Track 0.0 / 6.05;
    - B x C straight crossing: Track to Track 0.0 / 6.05;
    - C x D parallel runs 3 mil apart: Track to Track 3.0 / 6.05;
    - D.1 / D.2 pads 3 mil from the C run: Pad to Track 3.0 / 6.05 (x2);
    - the 2.0 mil wide A stub produces NOTHING (ExactDRC has no width rule).
    """
    b = _board("drc-report-violating")
    b.pads = [
        _pad(0, "A.1", "A", "1", "A", 100.0, 300.0),
        _pad(1, "A.2", "A", "2", "A", 700.0, 300.0),
        _pad(2, "B.1", "B", "1", "B", 400.0, 40.0),
        _pad(3, "B.2", "B", "2", "B", 400.0, 560.0),
        _pad(4, "C.1", "C", "1", "C", 100.0, 470.0),
        _pad(5, "C.2", "C", "2", "C", 750.0, 470.0),
        _pad(6, "D.1", "D", "1", "D", 600.0, 483.0, 10.0, 10.0),
        _pad(7, "D.2", "D", "2", "D", 700.0, 483.0, 10.0, 10.0),
    ]
    b.nets = {"A": [0, 1], "B": [2, 3], "C": [4, 5], "D": [6, 7]}
    result = RouteResult(board_name=b.name, tracks=[
        _seg("A", ((100.0, 300.0), (700.0, 300.0))),
        _seg("A", ((700.0, 300.0), (760.0, 300.0)), width=2.0),
        _seg("B", ((400.0, 40.0), (400.0, 560.0))),
        _seg("C", ((100.0, 470.0), (750.0, 470.0))),
        _seg("D", ((560.0, 483.0), (700.0, 483.0))),
    ])
    return b, result


@pytest.fixture(scope="module")
def violating_report() -> DRCReport:
    b, result = _violating_board()
    return check_board_drc(b, result, include_fixed=False)


def test_violating_board_counts_and_field_completeness(violating_report) -> None:
    doc = map_drc_report(violating_report)
    assert doc["schema"] == DRC_REPORT_SCHEMA
    assert doc["units"] == UNITS
    assert doc["passed"] is False
    assert doc["total"] == 5
    assert doc["counts"] == {"Clearance Error": 5}
    assert doc["sub_counts"] == {"Pad to Track": 2, "Track to Track": 3}
    assert len(doc["violations"]) == 5
    for entry in doc["violations"]:
        assert set(entry) == _VIOLATION_KEYS
        assert entry["element_ids"] is None
        assert entry["category"] == "Clearance Error"
        assert entry["required_mil"] > 0.0
        assert entry["deficit_mil"] == round(entry["required_mil"] - entry["actual_mil"], 3)
        assert isinstance(entry["pos"], list) and len(entry["pos"]) == 2


def test_violating_board_entries_and_hotspots(violating_report) -> None:
    doc = map_drc_report(violating_report)
    by_key = {(e["net_a"], e["net_b"], e["type"], e["actual_mil"]): e
              for e in doc["violations"]}
    short_ab = by_key[("A", "B", "Track to Track", 0.0)]
    assert short_ab["required_mil"] == 6.05 and short_ab["deficit_mil"] == 6.05
    gap_cd = by_key[("C", "D", "Track to Track", 3.0)]
    assert gap_cd["required_mil"] == 6.05 and gap_cd["deficit_mil"] == 3.05
    pad_tracks = [e for e in doc["violations"] if e["type"] == "Pad to Track"]
    assert {e["net_a"] for e in pad_tracks} == {"D"}
    assert all(e["actual_mil"] == 3.0 and e["deficit_mil"] == 3.05 for e in pad_tracks)
    # Width-starved stub: no fabricated width violation, net A keeps exactly
    # its single crossing violation.
    assert all("width" not in e["type"].lower() for e in doc["violations"])
    assert doc["hotspots"] == [
        {"net": "D", "violation_count": 2, "max_deficit_mil": 3.05,
         "types": ["Pad to Track"]},
        {"net": "A", "violation_count": 1, "max_deficit_mil": 6.05,
         "types": ["Track to Track"]},
        {"net": "B", "violation_count": 1, "max_deficit_mil": 6.05,
         "types": ["Track to Track"]},
        {"net": "C", "violation_count": 1, "max_deficit_mil": 3.05,
         "types": ["Track to Track"]},
    ]


def test_top_hotspots_truncation(violating_report) -> None:
    full = map_drc_report(violating_report, top_hotspots=None)
    assert len(full["hotspots"]) == 4
    cut = map_drc_report(violating_report, top_hotspots=2)
    assert cut["hotspots"] == full["hotspots"][:2]


def test_clean_board_zero_violations_json() -> None:
    b = _board("drc-report-clean")
    b.pads = [_pad(0, "A.1", "A", "1", "A", 200.0, 300.0),
              _pad(1, "A.2", "A", "2", "A", 500.0, 300.0)]
    b.nets = {"A": [0, 1]}
    result = RouteResult(board_name=b.name,
                         tracks=[_seg("A", ((200.0, 300.0), (500.0, 300.0)))])
    doc = exact_drc_report(b, result)
    assert doc["passed"] is True and doc["total"] == 0
    assert doc["violations"] == [] and doc["hotspots"] == []
    assert doc["counts"] == {} and doc["sub_counts"] == {}
    # Flat JSON round trip works and key order is sorted.
    text = json.dumps(doc, ensure_ascii=False, sort_keys=True)
    assert list(json.loads(text)) == sorted(json.loads(text))


def test_key_order_byte_determinism(violating_report) -> None:
    # Same report object -> byte-identical JSON (sorted keys, flat data).
    assert drc_report_to_json(violating_report) == drc_report_to_json(violating_report)
    # Fresh referee runs on the same input differ only in elapsed_ms.
    b, result = _violating_board()
    doc1 = exact_drc_report(b, result)
    doc2 = exact_drc_report(b, result)
    assert doc1["total"] == doc2["total"] == 5

    def strip_timing(node):
        if isinstance(node, dict):
            return {k: strip_timing(v) for k, v in node.items() if k != "elapsed_ms"}
        if isinstance(node, list):
            return [strip_timing(x) for x in node]
        return node

    assert strip_timing(doc1) == strip_timing(doc2)


# --------------------------------------------------------------------------- #
# same-net verdict: real referee runs pinning the phase-2 open question
# --------------------------------------------------------------------------- #

def _same_net_hole_board(via_locked: bool):
    b = _board("same-net-holes")
    b.pads = [_pad(0, "G.1", "G", "1", "GND", 100.0, 500.0),
              _pad(1, "G.2", "G", "2", "GND", 700.0, 500.0)]
    b.nets = {"GND": [0, 1]}
    track = _seg("GND", ((100.0, 500.0), (700.0, 500.0)))
    if via_locked:
        track.locked = True
    vias = [ViaInst(net="GND", x=390.0, y=500.0, diameter=24.0, drill=12.0,
                    start_layer=0, end_layer=1, padstack="via0", locked=via_locked),
            ViaInst(net="GND", x=410.0, y=500.0, diameter=24.0, drill=12.0,
                    start_layer=0, end_layer=1, padstack="via0", locked=via_locked)]
    return b, RouteResult(board_name=b.name, tracks=[track], vias=vias)


def test_same_net_hole_hole_audited_when_either_via_unlocked() -> None:
    """Two same-net via drills 8 mil apart (rule 12): the referee flags them."""
    b, result = _same_net_hole_board(via_locked=False)
    doc = exact_drc_report(b, result)
    assert doc["total"] == 1
    entry = doc["violations"][0]
    assert entry["type"] == "Hole to Hole"
    assert entry["net_a"] == "GND" and entry["net_b"] == "GND"
    assert entry["actual_mil"] == 8.0
    assert entry["required_mil"] == 12.0
    assert entry["deficit_mil"] == 4.0
    assert doc["sub_counts"] == {"Hole to Hole": 1}


def test_same_net_hole_hole_exempt_when_both_vias_locked() -> None:
    b, result = _same_net_hole_board(via_locked=True)
    doc = exact_drc_report(b, result)
    assert doc["passed"] is True and doc["total"] == 0


def test_same_net_copper_pairs_exempt_even_at_2_mil() -> None:
    """Same-net parallel runs 2 mil apart produce no clearance violation."""
    b = _board("same-net-copper")
    b.pads = [_pad(0, "P.1", "P", "1", "P", 100.0, 100.0, 16.0, 16.0),
              _pad(1, "P.2", "P", "2", "P", 700.0, 100.0, 16.0, 16.0),
              _pad(2, "P.3", "P", "3", "P", 100.0, 112.0, 16.0, 16.0)]
    b.nets = {"P": [0, 1, 2]}
    result = RouteResult(board_name=b.name, tracks=[
        _seg("P", ((100.0, 100.0), (700.0, 100.0))),
        _seg("P", ((100.0, 112.0), (700.0, 112.0))),
    ])
    doc = exact_drc_report(b, result)
    assert doc["passed"] is True and doc["total"] == 0


def test_same_net_hole_to_copper_exempt_even_overlapping() -> None:
    """A same-net drill barrel overlapping its own net's track is exempt."""
    b = _board("same-net-hole-copper")
    b.pads = [_pad(0, "Q.1", "Q", "1", "Q", 100.0, 300.0, 16.0, 16.0),
              _pad(1, "Q.2", "Q", "2", "Q", 700.0, 300.0, 16.0, 16.0)]
    b.nets = {"Q": [0, 1]}
    result = RouteResult(board_name=b.name, tracks=[
        _seg("Q", ((100.0, 300.0), (700.0, 300.0))),
    ], vias=[
        ViaInst(net="Q", x=400.0, y=310.0, diameter=24.0, drill=12.0,
                start_layer=0, end_layer=1, padstack="via0", locked=False),
    ])
    doc = exact_drc_report(b, result)
    assert doc["passed"] is True and doc["total"] == 0


def test_semantics_block_documents_the_verdict() -> None:
    doc = exact_drc_report(_board("semantics"), None)
    sem = doc["same_net_semantics"]
    assert "exempt" in sem["same_net_copper_pairs"]
    assert "clearance_hole_hole" in sem["same_net_hole_to_hole"]
    assert "non-locked (routed) via" in sem["same_net_hole_to_hole"]
    assert "exempt" in sem["same_net_hole_to_copper"]
    assert "not a referee rule" in sem["width_rules"]
    assert "compliance authority" in sem["oracle_note"]
