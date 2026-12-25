"""Unit tests for the read-only three-way human-likeness evaluator.

The tests are fast and offline: small synthetic ``LayoutModel`` objects exercise
every metric dimension, net categorisation, region selection and the Markdown
renderer.  One test asserts the locked ExactDRC call is unmodified (SHA-256).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks import human_likeness_eval as H  # noqa: E402
from benchmarks.human_likeness_eval import (  # noqa: E402
    LayoutModel, PadLite, Region, Trace, Via,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _model(tracks=None, vias=None, pads=None, components=None):
    return LayoutModel(
        label="test", source_path="test",
        tracks=tracks or [], vias=vias or [], pads=pads or [],
        components=components or {}, drc_result=None, drc_include_fixed=False,
    )


# ---------------------------------------------------------------------------
# net categorisation
# ---------------------------------------------------------------------------
def test_categorise_nets_gnd_power_diff_signal():
    nets = ["GND", "AGND", "VDD_CPU", "VCC3V3_SYS", "VIN_5V",
            "MIPI_DSI_0N", "MIPI_DSI_0P", "DP0", "DN0", "UART_TX", "$13N42"]
    c = H.categorise_nets(nets)
    assert c["GND"] == "gnd" and c["AGND"] == "gnd"
    assert c["VDD_CPU"] == "power" and c["VCC3V3_SYS"] == "power"
    assert c["MIPI_DSI_0N"] == "differential" and c["MIPI_DSI_0P"] == "differential"
    assert c["DP0"] == "differential" and c["DN0"] == "differential"
    assert c["UART_TX"] == "signal" and c["$13N42"] == "signal"


def test_diff_base_requires_real_counterpart():
    assert H._diff_base("MIPI_DSI_0P", {"MIPI_DSI_0P", "MIPI_DSI_0N"}) == ("MIPI_DSI_0", "P")
    assert H._diff_base("UART_TX", {"UART_TX"}) is None


def test_percentile_and_dist():
    d = H._dist([1.0, 2.0, 3.0, 4.0, 100.0])
    assert d["n"] == 5 and d["min"] == 1.0 and d["max"] == 100.0
    assert d["median"] == 3.0
    assert d["modal_width"] in (1.0, 2.0, 3.0, 4.0, 100.0)


# ---------------------------------------------------------------------------
# dimension 1: width
# ---------------------------------------------------------------------------
def test_width_metrics_author_bands_and_agreement():
    nets = ["VDD_CPU", "GND", "UART_TX", "MIPI_DSI_0P", "MIPI_DSI_0N"]
    tracks = []
    for w in (10, 12, 14, 16, 20):
        tracks.append(Trace("VDD_CPU", 0, ((0, 0), (100, 0)), float(w)))
    for w in (6, 6, 8):
        tracks.append(Trace("GND", 0, ((0, 10), (100, 10)), float(w)))
    for w in (5, 5, 5, 5):
        tracks.append(Trace("UART_TX", 0, ((0, 20), (100, 20)), float(w)))
    for pol in ("P", "N"):
        tracks.append(Trace(f"MIPI_DSI_0{pol}", 0, ((0, 30), (100, 30)), 4.0))
    m = _model(tracks=tracks)
    ref = H.width_metrics(m, nets, reference_bands=None)
    bands = H._build_reference_bands(ref)
    again = H.width_metrics(m, nets, reference_bands=bands)
    # p10..p90 bands exclude the extremes (10/20 power, 100-free data here),
    # so agreement is high but < 1.0; every measured category has a rate.
    assert 0.5 < again["author_agreement_overall"] <= 1.0
    for cat in again["category_order"]:
        assert again["categories"][cat]["author_agreement_rate"] is not None
    assert "power_trunk" in again["category_order"]


def test_width_metrics_neckdown_detected():
    nets = ["VDD_CPU"]
    a = Trace("VDD_CPU", 0, ((0, 0), (100, 0)), 20.0)
    b = Trace("VDD_CPU", 0, ((100, 0), (200, 0)), 6.0)
    m = _model(tracks=[a, b])
    r = H.width_metrics(m, nets, reference_bands=None)
    assert r["neckdown_count"] >= 1
    assert r["neckdown_examples"][0]["net"] == "VDD_CPU"


# ---------------------------------------------------------------------------
# dimension 2: layout
# ---------------------------------------------------------------------------
def test_joined_polylines_reconstructs_manual_corner():
    """Manual 2-point segments sharing endpoints must yield a joined corner."""
    segs = [Trace("N", 0, ((0, 0), (100, 0)), 5.0),
            Trace("N", 0, ((100, 0), (140, 40)), 5.0)]
    m = _model(tracks=segs)
    chains = H._joined_polylines(m)
    assert len(chains) == 1 and len(chains[0]) == 3


def test_geometry_metrics_angle_compliance_and_acute():
    # clean 45-degree chain: 0,0 -> 100,0 -> 140,40 (45 deg turn)
    clean = Trace("N", 0, ((0, 0), (100, 0), (140, 40)), 5.0)
    m = _model(tracks=[clean])
    r = H.geometry_metrics(m, ["N"])
    assert r["angle_compliance_rate"] == 1.0
    assert r["acute_corner_count"] == 0

    # sharp ~160-degree turn -> interior ~20 deg -> genuine acute corner
    # (segments 100mil / 26.6mil, both >= 2mil and turn < 174deg).
    sharp = Trace("N", 0, ((0, 0), (100, 0), (75, 9)), 5.0)
    m2 = _model(tracks=[sharp])
    r2 = H.geometry_metrics(m2, ["N"])
    assert r2["acute_corner_count"] == 1


def test_acute_excludes_180_colinear_point():
    # Near-180 reversal stub (a ~ 179.7deg): NOT a genuine acute corner.
    colinear = Trace("N", 0, ((0, 0), (10, 0), (0, 0.05)), 5.0)
    mc = _model(tracks=[colinear])
    rc = H.geometry_metrics(mc, ["N"])
    assert rc["corner_count"] == 1  # the turn is still counted as a corner ...
    assert rc["acute_corner_count"] == 0  # ... just not as acute

    # Genuine sharp fold-back (a ~ 149deg, both segments >= 2mil): counted acute.
    genuine = Trace("N", 0, ((0, 0), (10, 0), (5, 3)), 5.0)
    mg = _model(tracks=[genuine])
    rg = H.geometry_metrics(mg, ["N"])
    assert rg["acute_corner_count"] == 1


def test_acute_excludes_off45_degenerate_stub():
    # Same ~150deg sharp geometry, but the second segment is only 1.5mil
    # (< ACUTE_MIN_SEG_MIL): a numerical stub, not a genuine acute corner.
    stub = Trace("N", 0, ((0, 0), (10, 0), (8.7, 0.75)), 5.0)
    m = _model(tracks=[stub])
    r = H.geometry_metrics(m, ["N"])
    assert r["corner_count"] == 1
    assert r["acute_corner_count"] == 0

    # Rule metadata is present and additive.
    rule = r["acute_corner_rule"]
    assert rule["colinear_turn_tol_deg"] == 6.0
    assert rule["acute_min_seg_mil"] == 2.0
    assert rule["acute_interior_deg"] == 45.0


def test_geometry_metrics_layer_direction_and_detour_ge_one():
    traces = [Trace("N", 0, ((0, 0), (100, 0)), 5.0),
              Trace("N", 0, ((0, 5), (90, 5)), 5.0),
              Trace("M", 0, ((0, 10), (0, 110)), 5.0)]
    m = _model(tracks=traces)
    r = H.geometry_metrics(m, ["N", "M"])
    dom = r["per_layer_main_direction"]["0"]["dominant"]
    assert dom in ("horizontal", "vertical")
    assert r["detour_ratio_median"] is not None and r["detour_ratio_median"] >= 1.0


# ---------------------------------------------------------------------------
# dimension 3: vias
# ---------------------------------------------------------------------------
def test_via_metrics_per_net_gnd_and_row_regularity():
    vias = [Via("GND", 100 + 10 * i, 200, 24, 0, 7) for i in range(6)]
    vias.append(Via("VDD_CPU", 500, 500, 24, 0, 7))
    m = _model(vias=vias)
    r = H.via_metrics(m)
    assert r["via_count"] == 7
    assert r["per_net_via_count"]["GND"] == 6
    assert r["gnd_stitch_via_count"] == 6
    assert r["pad_near_row_regularity_score"] is None  # no pads supplied


def test_via_metrics_regular_row_score_near_pads():
    pads = [PadLite("U1.1", "U1", "GND", 105, 205)]
    vias = [Via("GND", 100 + 10 * i, 200, 24, 0, 7) for i in range(5)]
    m = _model(vias=vias, pads=pads)
    r = H.via_metrics(m)
    assert r["pad_near_regular_row_groups"] == 1
    assert r["pad_near_row_regularity_score"] is not None
    assert 0.0 <= r["pad_near_row_regularity_score"] <= 1.0


# ---------------------------------------------------------------------------
# dimension 4: component relation
# ---------------------------------------------------------------------------
def test_component_metrics_decap_and_stub():
    # C1 pad (100,100) on net VDD, U1 pin (130,100) same net.
    pads = [PadLite("C1.1", "C1", "VDD", 100, 100),
            PadLite("U1.1", "U1", "VDD", 130, 100)]
    # a dead stub: connected at (100,100) via pad, free end at (120,100), 20 mil.
    tracks = [Trace("VDD", 0, ((100, 100), (120, 100)), 5.0)]
    m = _model(pads=pads, tracks=tracks)
    r = H.component_metrics(m)
    assert r["decap_pairs_measured"] == 1
    assert r["decap_loop_length_mm_median"] == pytest.approx(30 * 0.0254, rel=0.01)
    assert r["stub_count"] == 1


def test_component_metrics_fanout_symmetry():
    pads = [PadLite(f"U1.{i}", "U1", f"N{i}", 100 + (i % 2) * 20, 100 + (i // 2) * 20)
            for i in range(12)]
    # 3 vias in each quadrant at the same distance from pads.
    vias = []
    for i in range(12):
        px = 100 + (i % 2) * 20
        py = 100 + (i // 2) * 20
        vias.append(Via(f"N{i}", px + (10 if px < 110 else -10), py, 24, 0, 7))
    m = _model(pads=pads, vias=vias, components={"U1": (110, 110)})
    r = H.component_metrics(m)
    assert r["fanout_components_measured"] == 1
    assert 0.0 <= r["fanout_symmetry_score"] <= 1.0


# ---------------------------------------------------------------------------
# dimension 5: differential
# ---------------------------------------------------------------------------
def test_differential_metrics_coupling_skew_via_symmetry():
    nets = ["MIPI_DSI_0P", "MIPI_DSI_0N"]
    tracks = [Trace("MIPI_DSI_0P", 0, ((0, 0), (100, 0)), 5.0),
              Trace("MIPI_DSI_0N", 0, ((0, 8), (100, 8)), 5.0)]
    vias = [Via("MIPI_DSI_0P", 50, 0, 24, 0, 7),
            Via("MIPI_DSI_0N", 50, 8, 24, 0, 7)]
    m = _model(tracks=tracks, vias=vias)
    r = H.differential_metrics(m, nets)
    assert r["pairs_measured"] == 1
    assert r["coupled_segment_fraction_mean"] == 1.0
    assert r["pn_skew_ratio_mean"] == pytest.approx(0.0)
    assert r["intra_pair_via_symmetry_rate"] == 1.0


def test_differential_metrics_skew_when_lengths_differ():
    nets = ["MIPI_DSI_0P", "MIPI_DSI_0N"]
    tracks = [Trace("MIPI_DSI_0P", 0, ((0, 0), (100, 0)), 5.0),
              Trace("MIPI_DSI_0N", 0, ((0, 8), (50, 8)), 5.0)]
    m = _model(tracks=tracks)
    r = H.differential_metrics(m, nets)
    assert r["pn_skew_ratio_mean"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# region selection / bbox / renderer / CLI surface
# ---------------------------------------------------------------------------
def test_parse_bbox_and_auto_regions():
    r = H.parse_bbox("10,20,110,120")
    assert r.as_list() == [10.0, 20.0, 110.0, 120.0] and r.kind == "user"
    with pytest.raises(ValueError):
        H.parse_bbox("1,2,3")
    with pytest.raises(ValueError):
        H.parse_bbox("5,5,5,5")

    m = _model(tracks=[Trace("BUS", 0, ((100, 100), (200, 100)), 5.0)],
               vias=[Via("GND", 500, 500, 24, 0, 7)])
    regions = H.auto_regions([m], max_regions=2)
    assert 1 <= len(regions) <= 2
    assert all(r.x1 - r.x0 > 0 and r.y1 - r.y0 > 0 for r in regions)


def test_render_markdown_and_report_placeholder():
    report = {
        "title": "unit", "board": "TEST", "generated_at_utc": "now",
        "elapsed_sec": 0.1, "dump": "x.json", "ours_ses": "o.ses",
        "competitor_ses": None,
        "models": {
            "author_manual": {"available": True, "source": "x.json", "warnings": [],
                              "width": {"categories": {"power_trunk": {"median": 10}},
                                        "author_agreement_overall": 1.0,
                                        "power_stepdown_ratio": 1.5, "neckdown_count": 0},
                              "layout": {"corner_density_per_mm": 0.2,
                                         "angle_compliance_rate": 0.99,
                                         "acute_corner_count": 3,
                                         "layer_direction_consistency_mean": 0.6,
                                         "detour_ratio_median": 1.0,
                                         "bundle_parallelism_score": 0.7},
                              "via": {"via_count": 10, "gnd_stitch_via_count": 5,
                                      "pad_near_row_regularity_score": 0.5},
                              "component_relation": {"decap_loop_length_mm_median": 1.2,
                                                     "fanout_symmetry_score": 0.8,
                                                     "stub_count": 2},
                              "differential": {"coupled_segment_fraction_mean": 0.6,
                                               "pn_skew_ratio_mean": 0.01,
                                               "intra_pair_via_symmetry_rate": 1.0},
                              "redline": {"clearance_error_count": 0,
                                          "dangling_copper_count": 0,
                                          "ses_warning_count": 0,
                                          "signal_pin_connectivity_pct": 88.0}},
            "competitor_ses": {"available": False, "reason": "not_supplied_yet",
                               "source": None},
        },
        "regions": [[1, 2, 3, 4, "via"]], "screenshots": [],
        "screenshot_error": "screenshots_disabled_by_flag",
        "notes": ["note"],
    }
    md = H.render_markdown(report)
    assert "unavailable (not_supplied_yet)" in md
    assert "| ⑥ 权威红线 | Clearance Error | 0 | unavailable" in md
    assert "human-likeness" in md or "维度" in md


def test_exact_drc_locked_file_unchanged():
    """The locked referee we call must remain byte-for-byte unchanged."""
    path = os.path.join(ROOT, "gpurouter", "drc", "exact_drc.py")
    expected = "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16"
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == expected


def test_cli_build_parser_defaults():
    ap = H.build_parser()
    args = ap.parse_args(["--dump", "x.json"])
    assert args.dump == "x.json" and args.board == "M4"
    assert args.competitor is None and args.auto_regions is True
    assert args.max_regions == 5 and args.bbox == []
