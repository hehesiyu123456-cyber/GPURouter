"""S4-0 · EasyEDA loader regression tests for the reviewer-diagnosed root causes.

1. ``no-pours`` / ``no-inner-electrical`` / ``follow-rule`` regions and netted
   unlocked fills must never become routing keepouts; only an explicit routing
   ban (``no-tracks`` / ``no-wires`` / ``no-vias`` / ``no-all`` / ``cutout``) may.
2. ``_svg_tokens_to_polygon`` must not read an ``ARC`` sweep angle or an ``R``
   width/height/parameter as vertex coordinates.
3. Design rules must follow the source board's ``rules`` block (S4-0).
"""
from __future__ import annotations

import json
import os
import sys

from shapely.geometry import Point

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.io.easyeda_io import (  # noqa: E402
    _best_polygon,
    _svg_tokens_to_polygon,
    load_easyeda_json,
)


def _dump(tmp_path, rules=None, regions=(), fills=()) -> str:
    d = {
        "copperLayers": 4,
        "rules": rules or {
            "clearanceMil": 3.5,
            "clearanceTrackTrackMil": 4.02,
            "viaDrillMil": 6.0,
            "viaDiameterMil": 10.0,
            "trackWidthMil": 4.0,
        },
        "outline": {"bbox": {"minX": 0, "minY": 0, "maxX": 1000, "maxY": 800}},
        "components": [{
            "designator": "U1",
            "pads": [
                {"padNumber": "1", "net": "GND", "x": 100, "y": 100, "layer": 1,
                 "shape": ["RECT", 20, 20, 0]},
                {"padNumber": "2", "net": "SIG", "x": 200, "y": 100, "layer": 1,
                 "shape": ["RECT", 20, 20, 0]},
            ],
        }],
        "copper": {"regions": list(regions), "fills": list(fills), "pours": []},
    }
    p = os.path.join(str(tmp_path), "board.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    return p


def test_pour_only_regions_are_not_keepouts(tmp_path) -> None:
    regions = [
        {"layer": 1, "ruleTypeNames": ["no-pours"],
         "source": [100, 100, "L", 300, 100, 300, 300, 100, 300],
         "bbox": {"minX": 100, "minY": 100, "maxX": 300, "maxY": 300}},
        {"layer": 1, "ruleTypeNames": ["follow-rule"],
         "source": [400, 100, "L", 600, 100, 600, 300, 400, 300],
         "bbox": {"minX": 400, "minY": 100, "maxX": 600, "maxY": 300}},
        {"layer": 1, "ruleTypeNames": ["no-inner-electrical", "no-pours"],
         "source": [700, 100, "L", 900, 100, 900, 300, 700, 300],
         "bbox": {"minX": 700, "minY": 100, "maxX": 900, "maxY": 300}},
    ]
    b = load_easyeda_json(_dump(tmp_path, regions=regions))
    assert b.keepouts == [], [k.kind for k in b.keepouts]


def test_explicit_routing_ban_becomes_keepout(tmp_path) -> None:
    regions = [
        {"layer": 1, "ruleTypeNames": ["no-tracks"],
         "source": [100, 100, "L", 300, 100, 300, 300, 100, 300],
         "bbox": {"minX": 100, "minY": 100, "maxX": 300, "maxY": 300}},
        {"layer": 1, "ruleTypeNames": ["no-vias"],
         "source": [400, 100, "L", 600, 100, 600, 300, 400, 300],
         "bbox": {"minX": 400, "minY": 100, "maxX": 600, "maxY": 300}},
    ]
    b = load_easyeda_json(_dump(tmp_path, regions=regions))
    kinds = sorted(k.kind for k in b.keepouts)
    assert kinds == ["via", "wire"]


def test_netted_unlocked_fills_are_not_keepouts(tmp_path) -> None:
    fills = [
        {"layer": 1, "net": "GND", "locked": False,
         "source": ["R", 100, 300, 50, 40, 0, 0],
         "bbox": {"minX": 100, "minY": 260, "maxX": 150, "maxY": 300}},
        {"layer": 12, "net": "", "locked": False,
         "source": ["CIRCLE", 500, 400, 60],
         "bbox": {"minX": 440, "minY": 340, "maxX": 560, "maxY": 460}},
    ]
    b = load_easyeda_json(_dump(tmp_path, fills=fills))
    # Only the un-netted solid copper (a mounting pad) is a real obstacle.
    assert len(b.keepouts) == 1
    ko = b.keepouts[0]
    assert ko.kind == "all"
    # The circle must stay a circle, not its bounding square.
    assert abs(ko.geom.area - 3.14159 * 60 * 60) < 400.0


def test_rect_token_parameters_are_not_coordinates() -> None:
    poly = _svg_tokens_to_polygon(["R", 100.0, 300.0, 50.0, 40.0, 0, 0])
    assert poly is not None
    assert poly.bounds == (100.0, 260.0, 150.0, 300.0)


def test_rect_token_rotation_about_anchor() -> None:
    poly = _svg_tokens_to_polygon(["R", 100.0, 300.0, 30.0, 60.0, 90, 0])
    assert poly is not None
    b = poly.bounds
    assert abs((b[2] - b[0]) - 60.0) < 1e-6
    assert abs((b[3] - b[1]) - 30.0) < 1e-6
    assert abs(b[0] - 100.0) < 1e-6 and abs(b[1] - 300.0) < 1e-6


def test_arc_sweep_angle_is_not_a_vertex() -> None:
    poly = _svg_tokens_to_polygon(
        [100.0, 100.0, "ARC", -180, 200.0, 100.0, "ARC", -90, 150.0, 150.0]
    )
    assert poly is not None
    b = poly.bounds
    # The -180 / -90 sweeps must never stretch the geometry to x = -180.
    assert b[0] >= 100.0 - 1e-6
    assert b[2] <= 200.0 + 1e-6


def test_flat_pair_run_after_single_L() -> None:
    poly = _svg_tokens_to_polygon([10.0, 10.0, "L", 90.0, 10.0, 90.0, 90.0, 10.0, 90.0])
    assert poly is not None
    assert poly.bounds == (10.0, 10.0, 90.0, 90.0)


def test_best_polygon_falls_back_to_bbox_on_mismatch() -> None:
    bb = {"minX": 0.0, "minY": 0.0, "maxX": 100.0, "maxY": 100.0}
    good = _best_polygon(["R", 0.0, 100.0, 100.0, 100.0, 0, 0], bb)
    assert good is not None and abs(good.area - 10000.0) < 1e-6
    bad = _best_polygon(["R", 5000.0, 9000.0, 100.0, 100.0, 0, 0], bb)
    assert bad is not None and bad.bounds == (0.0, 0.0, 100.0, 100.0)


def test_rules_follow_source_board(tmp_path) -> None:
    b = load_easyeda_json(_dump(tmp_path))
    r = b.rules
    assert abs(r.clearance_pad_track - 3.55) < 1e-6
    assert abs(r.clearance_track_track - 4.07) < 1e-6
    assert abs(r.via_drill_default - 6.0) < 1e-6
    assert abs(r.via_diameter_default - 10.0) < 1e-6
    # Not the old hard-locked 6.05 / 12 mil values.
    assert r.clearance_pad_track < 6.05
    assert r.clearance_hole_hole <= 12.0


def test_board_has_no_author_via_field() -> None:
    import gpurouter.core.ir as ir

    assert not hasattr(ir.BoardIR, "author_vias")
    assert "author_vias" not in getattr(ir.BoardIR, "__dataclass_fields__", {})
