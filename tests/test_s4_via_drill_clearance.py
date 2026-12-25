"""S4-4 · Via drill-barrel clearance must be honoured everywhere a via is placed.

Regression suite for the M3 `Hole to Pad` red-line failure: every via-legality
test in the router used to look only at the annular copper ring, while the
locked `ExactDRC` referee measures `Hole to Pad / Track / Via` from the DRILL
barrel.  On fine-pitch boards the barrel term is the stricter of the two, so an
otherwise "legal" via could carry a clearance violation all the way into the
exported SES.
"""
from __future__ import annotations

import os
import sys

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, ViaInst,
    build_standard_stackup,
)
from gpurouter.drc import check_board_drc  # noqa: E402
from gpurouter.engine.post_smooth import (  # noqa: E402
    _drill_clearance_offenders, enforce_zero_clearance,
)

# M3-like fine-pitch rules: copper ring needs 4.07 + 7.85 = 11.92 mil, but the
# drill barrel needs 7.00 + 5.90 = 12.90 mil -> barrel is the binding term.
RULES = GlobalDesignRules(
    clearance_pad_track=3.55,
    clearance_track_track=4.07,
    clearance_via_track=4.07,
    clearance_via_via=4.07,
    clearance_hole_track=7.00,
    clearance_hole_hole=10.03,
    clearance_keepout=10.03,
    clearance_copper_edge=10.20,
    via_diameter_default=15.70,
    via_drill_default=11.80,
)


def _board() -> BoardIR:
    b = BoardIR(
        name="drill_clr", outline=Polygon([(0, 0), (2000, 0), (2000, 1200), (0, 1200)]),
        layers=build_standard_stackup(4), rules=RULES,
    )
    # A large foreign GND pad, like U8.65 on the RK3566 NAS board.
    b.pads.append(Pad(0, "U8.65", "U8", "65", "GND", 679.1, 4410.9, (0,),
                      Polygon([(574.75, 4306.55), (783.45, 4306.55),
                               (783.45, 4515.25), (574.75, 4515.25)])))
    b.pads.append(Pad(1, "U9.1", "U9", "1", "VCC3V3_DEV", 900.0, 4600.0, (0,),
                      Point(900.0, 4600.0).buffer(20)))
    b.nets = {"GND": [0], "VCC3V3_DEV": [1]}
    return b


def test_via_center_block_covers_drill_term() -> None:
    """The blocking radius must be the max of the copper and barrel terms."""
    r = RULES
    copper_only = r.clearance_via_track + 0.5 * r.via_diameter_default
    assert abs(copper_only - 11.92) < 1e-6
    assert r.via_center_block_mil(r.clearance_via_track) > copper_only
    assert abs(r.via_center_block_mil(r.clearance_via_track) - 12.90) < 1e-6
    # A foreign via ring must also clear an existing barrel.
    assert abs(r.via_center_block_from_drill_mil() - (7.00 + 0.5 * 15.70)) < 1e-6
    # Drill-to-drill stays on the hole-to-hole rule.
    assert abs(r.via_center_block_drill_to_drill_mil() - (10.03 + 0.5 * 11.80)) < 1e-6


def test_hole_to_pad_violation_is_detected_by_exact_audit() -> None:
    """A via whose ring is legal but whose barrel grazes a pad must be flagged."""
    b = _board()
    # Centre 12.75 mil above the pad's top edge (y = 4515.25):
    # ring clearance 4.90 >= 4.07 (legal), barrel clearance 6.85 < 7.00 (illegal).
    via = ViaInst("VCC3V3_DEV", 739.0, 4515.25 + 12.75,
                  RULES.via_diameter_default, RULES.via_drill_default, 0, 3)
    drc = check_board_drc(b, RouteResult(board_name=b.name, vias=[via]), include_fixed=False)
    assert drc.sub_counts.get("Hole to Pad", 0) == 1

    bad_t, bad_v = _drill_clearance_offenders(b, [], [via])
    assert bad_v == {0}
    assert not bad_t


def test_legal_via_is_not_flagged() -> None:
    """At the blocking radius the via must be clean under both terms."""
    b = _board()
    via = ViaInst("VCC3V3_DEV", 739.0, 4515.25 + 12.90 + 0.05,
                  RULES.via_diameter_default, RULES.via_drill_default, 0, 3)
    drc = check_board_drc(b, RouteResult(board_name=b.name, vias=[via]), include_fixed=False)
    assert drc.sub_counts.get("Hole to Pad", 0) == 0
    bad_t, bad_v = _drill_clearance_offenders(b, [], [via])
    assert not bad_t and not bad_v


def test_same_net_barrel_is_exempt() -> None:
    """ExactDRC exempts same-net hole-to-copper, so the audit must too."""
    b = _board()
    via = ViaInst("GND", 739.0, 4515.25 + 6.0,
                  RULES.via_diameter_default, RULES.via_drill_default, 0, 3)
    bad_t, bad_v = _drill_clearance_offenders(b, [], [via])
    assert not bad_v


def test_hole_to_track_is_detected() -> None:
    """A routed track grazing a foreign barrel must be flagged as well."""
    b = _board()
    via = ViaInst("VCC3V3_DEV", 1500.0, 600.0,
                  RULES.via_diameter_default, RULES.via_drill_default, 0, 3)
    # Track edge sits 6.85 mil from the barrel edge (needs 7.00).
    half = 0.5 * 10.0
    y = 600.0 + 0.5 * RULES.via_drill_default + 6.85 + half
    trk = TrackSeg("GND", 0, ((1400.0, y), (1600.0, y)), 10.0)
    bad_t, bad_v = _drill_clearance_offenders(b, [trk], [via])
    assert bad_t == {0}
    # The pair is symmetric, so the via is flagged too: dropping either side
    # clears the violation, and the guard stays monotone.
    assert bad_v == {0}


def test_enforce_zero_clearance_removes_offending_via() -> None:
    """The terminal guard must clear the red line, not silently break out."""
    b = _board()
    via = ViaInst("VCC3V3_DEV", 739.0, 4515.25 + 12.75,
                  RULES.via_diameter_default, RULES.via_drill_default, 0, 3)
    out, stats = enforce_zero_clearance(b, RouteResult(board_name=b.name, vias=[via]))
    assert stats["vias_removed"] == 1
    assert not out.vias
    drc = check_board_drc(b, out, include_fixed=False)
    assert drc.counts.get("Clearance Error", 0) == 0
    assert drc.sub_counts.get("Hole to Pad", 0) == 0
