"""S5/S6 · pure input-projection primitives for the locked ExactDRC (CPU-only).

Equivalence contract (all tests call the *unmodified* locked ``check_board_drc``):

* P1 ``project_clearance_only`` — clearance violations bitwise identical to a
  full-board call (empty ``board.nets`` disables phase 1).
* P2 ``project_connectivity_only`` — Unconnected/Dangling violations bitwise
  identical to a full call for the selected net subset (rules zeroed disable
  phase 2).
* P3 ``project_roi_clearance_only`` — clearance violations inside the ROI are
  a literal, bitwise-identical subset of the full board; outside items are
  omitted; the 30% area gate and the new small-ROI / low-coverage gates fall
  back to full-board P1 with an explicit marker reason.

Fixtures cover empty nets, net subsets, ROI boundary layers/geometry, keepout,
fixed copper, same-footprint pads, and the shadow comparison interface.
Projection reports must never be written to ``result.drc_report`` or published.
Report-boundary guard tests ensure projected / artificial-zero reports are
rejected or emitted as explicit ``unavailable`` payloads.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon

_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, DRCReport, DRCViolation, GlobalDesignRules, Keepout, Pad,
    RouteResult, TrackSeg, ViaInst, build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine import _drc_local as local  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _pad(pid, ref, net, x, y, layers=(0,), component="U1", drill=0.0):
    return Pad(pid, ref, component, str(pid), net, x, y, layers,
               Point(x, y).buffer(18.0), drill_diameter=drill)


def _board(num_layers=2, with_keepout=False) -> BoardIR:
    b = BoardIR(
        name="drc_local_fixture",
        outline=Polygon([(0, 0), (2000, 0), (2000, 1400), (0, 1400)]),
        layers=build_standard_stackup(num_layers),
        rules=GlobalDesignRules(),
    )
    b.pads = [
        _pad(0, "U1.1", "N1", 100, 100),
        _pad(1, "U1.2", "N1", 900, 100),
        _pad(2, "U2.1", "N2", 100, 900),
        _pad(3, "U2.2", "N2", 900, 900),
        _pad(4, "U3.1", "N3", 1500, 700),
        _pad(5, "U3.2", "N3", 1900, 700),
        _pad(6, "NC.1", "", 60, 1300),  # unconnected pad — never routable
    ]
    b.nets = {"N1": [0, 1], "N2": [2, 3], "N3": [4, 5]}
    if with_keepout:
        b.keepouts = [Keepout((0,), Point(500, 600).buffer(60.0))]
    return b


def _result() -> RouteResult:
    return RouteResult(
        "drc_local_fixture",
        tracks=[
            # well-separated same-net copper (no clearance issue)
            TrackSeg("N1", 0, ((100, 100), (900, 100)), 10.0),
            # isolated stub on N2 → Dangling Copper
            TrackSeg("N2", 0, ((100, 900), (300, 920)), 10.0),
            # copper on bottom layer — exercises layer-loop boundary
            TrackSeg("N3", 1, ((1500, 700), (1900, 700)), 10.0),
        ],
        vias=[ViaInst("N1", 500, 500, 24.0, 12.0, 0, 1)],
        unrouted_pairs=[("N2", 2, 3)],
    )


def _field_tuple(v: DRCViolation) -> tuple:
    """Bitwise comparison key including every field the referee emits."""
    return (v.category, v.sub_type, v.net_a, v.net_b, v.layer,
            v.x, v.y, v.measured_mil, v.required_mil, v.detail)


def _violations(report, categories) -> list:
    return sorted((_field_tuple(v) for v in report.violations
                   if v.category in categories), key=repr)


def _with_clearance_conflict() -> tuple:
    """Fixture with a genuine routed clearance violation for equivalence tests."""
    b = _board()
    r = RouteResult(
        b.name,
        tracks=[
            TrackSeg("N1", 0, ((100, 100), (900, 100)), 10.0),
            TrackSeg("N2", 0, ((500, 105), (700, 105)), 10.0),  # 5 mil apart → violation
        ],
        vias=[],
        unrouted_pairs=[],
    )
    return b, r


# ---------------------------------------------------------------------------
# P1 · clearance-only equivalence
# ---------------------------------------------------------------------------

def test_p1_clearance_bitwise_equal_full_board() -> None:
    b, r = _with_clearance_conflict()
    full = check_board_drc(b, r)
    proj = local.project_clearance_only(b, r)
    assert full.counts.get("Clearance Error", 0) > 0, "fixture needs a real violation"
    assert _violations(full, local.CLEARANCE_CATEGORIES) == \
           _violations(proj, local.CLEARANCE_CATEGORIES)
    assert not any(v.category in local.CONNECTIVITY_CATEGORIES
                   for v in proj.violations), "P1 must skip phase 1"


@pytest.mark.parametrize("kwargs", [
    {"include_fixed": True},
    {"include_fixed": False},
    {"include_same_footprint": True},
    {"touch_tol_mil": 0.08, "clearance_eps_mil": 0.04},
])
def test_p1_clearance_equals_full_for_referee_parameter_variants(kwargs) -> None:
    b, r = _with_clearance_conflict()
    full = check_board_drc(b, r, **kwargs)
    proj = local.project_clearance_only(b, r, **kwargs)
    assert _violations(full, local.CLEARANCE_CATEGORIES) == \
           _violations(proj, local.CLEARANCE_CATEGORIES)


def test_p1_with_keepout_and_empty_nets() -> None:
    """Empty nets (no phase-1 output) plus keepout geometry stays identical."""
    b = _board(with_keepout=True)
    b.nets = {}
    r = RouteResult(b.name, tracks=[
        TrackSeg("N1", 0, ((450, 600), (550, 600)), 10.0),
        TrackSeg("N2", 0, ((700, 600), (800, 600)), 10.0),
    ])
    full = check_board_drc(b, r)
    proj = local.project_clearance_only(b, r)
    assert _violations(full, local.CLEARANCE_CATEGORIES) == \
           _violations(proj, local.CLEARANCE_CATEGORIES)
    assert not any(v.category in local.CONNECTIVITY_CATEGORIES for v in full.violations)
    assert not any(v.category in local.CONNECTIVITY_CATEGORIES for v in proj.violations)


def test_p1_fixed_copper_kept_when_include_fixed_true() -> None:
    """Fixed copper must survive projection (phase 2 reads all_tracks)."""
    b = _board()
    b.fixed_tracks = [TrackSeg("FIX", 0, ((1000, 200), (1200, 200)), 10.0, locked=True)]
    r = RouteResult(b.name, tracks=[
        TrackSeg("N1", 0, ((1000, 205), (1200, 205)), 10.0),
    ])
    for flag in (True, False):
        full = check_board_drc(b, r, include_fixed=flag)
        proj = local.project_clearance_only(b, r, include_fixed=flag)
        assert _violations(full, local.CLEARANCE_CATEGORIES) == \
               _violations(proj, local.CLEARANCE_CATEGORIES)


def test_p1_input_board_not_mutated() -> None:
    b, r = _with_clearance_conflict()
    before_nets = dict(b.nets)
    local.project_clearance_only(b, r)
    assert b.nets == before_nets
    assert b.rules.clearance_track_track == GlobalDesignRules().clearance_track_track


# ---------------------------------------------------------------------------
# P2 · connectivity-only equivalence
# ---------------------------------------------------------------------------

def test_p2_all_nets_connectivity_bitwise_equal_full_board() -> None:
    b, r = _board(), _result()
    full = check_board_drc(b, r)
    proj = local.project_connectivity_only(b, r)
    assert full.counts.get("Connection Error", 0) > 0, "fixture needs dangling copper"
    assert _violations(full, local.CONNECTIVITY_CATEGORIES) == \
           _violations(proj, local.CONNECTIVITY_CATEGORIES)
    assert not any(v.category in local.CLEARANCE_CATEGORIES
                   for v in proj.violations), "P2 must have zero clearance"


@pytest.mark.parametrize("nets", [
    ["N1"], ["N2"], ["N3"], ["N1", "N3"], [], ["N1", "UNKNOWN"],
])
def test_p2_net_subset_connectivity_bitwise_equal(nets) -> None:
    b, r = _board(), _result()
    full = check_board_drc(b, r)
    proj = local.project_connectivity_only(b, r, nets=nets)
    expected = [v for v in _violations(full, local.CONNECTIVITY_CATEGORIES)
                if v[2] in set(nets)]  # net_a field
    assert sorted(expected, key=repr) == \
           _violations(proj, local.CONNECTIVITY_CATEGORIES)


def test_p2_empty_nets_fixture() -> None:
    """Empty net table: both full and projected produce zero connectivity."""
    b = _board()
    b.nets = {}
    r = RouteResult(b.name, tracks=[TrackSeg("N1", 0, ((100, 100), (900, 100)), 10.0)])
    full = check_board_drc(b, r)
    proj = local.project_connectivity_only(b, r)
    assert not any(v.category in local.CONNECTIVITY_CATEGORIES for v in full.violations)
    assert _violations(full, local.CONNECTIVITY_CATEGORIES) == \
           _violations(proj, local.CONNECTIVITY_CATEGORIES)


def test_p2_unconnected_pin_island_equivalence() -> None:
    """A pad island (not just dangling copper) must be reported identically."""
    b, r = _board(), _result()
    # N1 pad 1 moved far away; only its track still near pad 0.
    b.pads[1] = _pad(1, "U1.2", "N1", 1800, 1200)
    b.nets["N1"] = [0, 1]
    full = check_board_drc(b, r)
    proj = local.project_connectivity_only(b, r, nets=["N1"])
    full_n1 = [v for v in _violations(full, local.CONNECTIVITY_CATEGORIES)
               if v[2] == "N1"]
    assert any(v[1] == "Unconnected Pin" for v in full_n1)
    assert full_n1 == _violations(proj, local.CONNECTIVITY_CATEGORIES)


def test_p2_preserves_pad_ids_and_does_not_mutate_rules() -> None:
    b, r = _board(), _result()
    orig_rules = vars(b.rules).copy()
    orig_pads = [p.pad_id for p in b.pads]
    local.project_connectivity_only(b, r, nets=["N2"])
    assert vars(b.rules) == orig_rules
    assert [p.pad_id for p in b.pads] == orig_pads
    assert b.nets == {"N1": [0, 1], "N2": [2, 3], "N3": [4, 5]}


def test_p2_projection_marker_never_published() -> None:
    b, r = _board(), _result()
    proj = local.project_connectivity_only(b, r, nets=["N1"])
    assert local.is_projected(proj)
    assert local.PROJECTED_MARKER in vars(proj)
    assert r.drc_report is None  # helper never writes back to the result


# ---------------------------------------------------------------------------
# P3 · ROI clearance-only projection
# ---------------------------------------------------------------------------

def test_p3_roi_subset_bitwise_equal_and_outside_omitted() -> None:
    """Two distant clearance violations; ROI around one keeps only that one."""
    b = _board()
    r = RouteResult(b.name, tracks=[
        TrackSeg("N1", 0, ((100, 100), (900, 100)), 10.0),
        TrackSeg("N2", 0, ((500, 105), (700, 105)), 10.0),     # violation near (600, 105)
        TrackSeg("N1", 0, ((1500, 1300), (1900, 1300)), 10.0),
        TrackSeg("N3", 0, ((1600, 1305), (1800, 1305)), 10.0),  # violation near (1700, 1305)
    ])
    full = local.project_clearance_only(b, r)
    full_list = _violations(full, local.CLEARANCE_CATEGORIES)
    assert len(full_list) >= 2, "fixture needs two distinct clearance violations"

    roi = (400, 0, 800, 400)  # covers first violation only
    proj = local.project_roi_clearance_only(b, r, roi=roi)
    got = _violations(proj, local.CLEARANCE_CATEGORIES)
    expected = [v for v in full_list if roi[0] <= v[5] <= roi[2] and roi[1] <= v[6] <= roi[3]]
    assert sorted(expected, key=repr) == got
    assert any(v[5] > 1000 for v in full_list) and not any(v[5] > 1000 for v in got)
    assert proj.counts.get("Clearance Error", 0) == len([v for v in got if v[0] == "Clearance Error"])


def test_p3_roi_layer_boundary_and_geometry_auto_bounds() -> None:
    """ROI auto-derived from changed geometry covers that geometry's violation."""
    b = _board(num_layers=4)
    r = RouteResult(b.name, tracks=[
        TrackSeg("N1", 3, ((100, 100), (900, 100)), 10.0),
        TrackSeg("N2", 3, ((500, 105), (700, 105)), 10.0),
    ])
    changed = [TrackSeg("N2", 3, ((500, 105), (700, 105)), 10.0)]
    full = local.project_clearance_only(b, r)
    proj = local.project_roi_clearance_only(b, r, changed=changed)
    assert _violations(proj, local.CLEARANCE_CATEGORIES) == \
           _violations(full, local.CLEARANCE_CATEGORIES)
    meta = getattr(proj, local.PROJECTED_MARKER)
    assert meta["mode"] == "roi_clearance_only"
    assert len(meta["roi_bounds"]) == 4


def test_p3_is_true_input_projection(monkeypatch) -> None:
    """P3 must pass ROI-reduced inputs to the locked referee, not filter after."""
    b, r = _with_clearance_conflict()
    # Add a far-away track that cannot intersect the ROI.
    r.tracks.append(TrackSeg("N3", 0, ((1500, 1200), (1900, 1200)), 10.0))
    seen = {}
    real = local.check_board_drc

    def spy(board, result=None, **kwargs):
        seen["board"] = board
        seen["result"] = result
        return real(board, result, **kwargs)

    monkeypatch.setattr(local, "check_board_drc", spy)
    local.project_roi_clearance_only(b, r, roi=(400, 0, 800, 400))
    assert len(seen["board"].pads) < len(b.pads), "pads must be ROI-filtered"
    assert not seen["board"].nets, "P3 must empty the net table like P1"
    assert len(seen["result"].tracks) < len(r.tracks), "tracks must be ROI-filtered"
    assert len(b.pads) == 7 and len(r.tracks) == 3, "original inputs unchanged"


def test_p3_roi_area_gate_falls_back_to_p1() -> None:
    b, r = _with_clearance_conflict()
    whole_board = (0, 0, 2000, 1400)  # 100% area
    proj = local.project_roi_clearance_only(b, r, roi=whole_board)
    meta = getattr(proj, local.PROJECTED_MARKER)
    assert meta["mode"] == "clearance_only"
    assert meta["fallback_reason"] == "roi_area_gate"
    p1 = local.project_clearance_only(b, r)
    assert _violations(proj, local.CLEARANCE_CATEGORIES) == \
           _violations(p1, local.CLEARANCE_CATEGORIES)


def test_p3_explicit_margin_and_empty_changed_geometry_fallback() -> None:
    b, r = _with_clearance_conflict()
    # A tiny ROI that misses every violation must NOT be trusted as a
    # "clear" ROI report; it is rejected by the small-ROI gate and falls back
    # to full-board P1 (independent review §3.3).
    proj = local.project_roi_clearance_only(b, r, roi=(10, 10, 20, 20), margin_mil=1.0)
    meta = getattr(proj, local.PROJECTED_MARKER)
    assert meta["fallback_to_full"] is True
    assert meta["fallback_reason"] == "roi_too_small"
    assert _violations(proj, local.CLEARANCE_CATEGORIES) == \
           _violations(local.project_clearance_only(b, r), local.CLEARANCE_CATEGORIES)
    with pytest.raises(ValueError):
        local.project_roi_clearance_only(b, r, changed=[])


def test_p3_no_connectivity_violations() -> None:
    b, r = _board(), _result()
    proj = local.project_roi_clearance_only(b, r, roi=(0, 0, 1000, 1000))
    assert not any(v.category in local.CONNECTIVITY_CATEGORIES for v in proj.violations)


def test_p3_tiny_roi_falls_back_instead_of_reporting_zero() -> None:
    """Negative case from independent review §3.3: tiny ROI, real violation.

    Without the small-ROI floor this ROI silently returns clearance=0 while a
    genuine conflict exists at (600, 105).  The gate must force full P1 and
    expose the reason in the marker.
    """
    b, r = _with_clearance_conflict()
    full = local.project_clearance_only(b, r)
    assert full.counts.get("Clearance Error", 0) > 0, "fixture needs a real violation"

    tiny = (10, 10, 20, 20)  # far from the conflict; used to be a false "clean"
    proj = local.project_roi_clearance_only(b, r, roi=tiny)
    meta = getattr(proj, local.PROJECTED_MARKER)
    assert meta["fallback_to_full"] is True
    assert meta["fallback_reason"] == "roi_too_small"
    assert meta["roi_bounds"] == tuple(float(v) for v in tiny)
    assert _violations(proj, local.CLEARANCE_CATEGORIES) == \
           _violations(full, local.CLEARANCE_CATEGORIES)
    assert proj.counts.get("Clearance Error", 0) > 0, "must not publish a fake 0"


def test_p3_low_coverage_roi_falls_back() -> None:
    """A reasonably sized but cropped ROI must not pass as a local projection."""
    b = _board()
    r = RouteResult(b.name, tracks=[
        TrackSeg("N1", 0, ((100, 100), (900, 100)), 10.0),
        TrackSeg("N2", 0, ((500, 105), (700, 105)), 10.0),  # conflict near (600,105)
    ])
    # 400x400 mil ROI (well above the absolute floor) but placed in an empty
    # corner, so almost no clearance participant is inside it.
    roi = (1000, 900, 1400, 1300)
    proj = local.project_roi_clearance_only(b, r, roi=roi)
    meta = getattr(proj, local.PROJECTED_MARKER)
    assert meta["fallback_to_full"] is True
    assert meta["fallback_reason"] == "roi_obstacle_coverage_too_low"
    assert _violations(proj, local.CLEARANCE_CATEGORIES) == \
           _violations(local.project_clearance_only(b, r), local.CLEARANCE_CATEGORIES)


# ---------------------------------------------------------------------------
# Safety, gates, shadow mode
# ---------------------------------------------------------------------------

def test_env_gates_default_off(monkeypatch) -> None:
    for name in (local.ENV_SHADOW, local.ENV_CLEARANCE,
                 local.ENV_CONNECTIVITY, local.ENV_ROI):
        monkeypatch.delenv(name, raising=False)
    assert not local.shadow_enabled()
    assert not any(local.is_enabled(p) for p in ("p1", "p2", "p3"))
    monkeypatch.setenv(local.ENV_SHADOW, "1")
    assert local.shadow_enabled()


def test_roi_thresholds_default_and_env_override(monkeypatch) -> None:
    """Defaults stay 2.0 / 0.25; valid env values override at call time."""
    monkeypatch.delenv(local.ENV_ROI_MIN_SIDE_FACTOR, raising=False)
    monkeypatch.delenv(local.ENV_ROI_MIN_OBSTACLE_COVERAGE, raising=False)
    assert local.roi_min_side_factor() == local.ROI_MIN_SIDE_FACTOR_DEFAULT == 2.0
    assert local.roi_min_obstacle_coverage() == local.ROI_MIN_OBSTACLE_COVERAGE_DEFAULT == 0.25

    monkeypatch.setenv(local.ENV_ROI_MIN_SIDE_FACTOR, "3.5")
    monkeypatch.setenv(local.ENV_ROI_MIN_OBSTACLE_COVERAGE, "0.60")
    assert local.roi_min_side_factor() == 3.5
    assert local.roi_min_obstacle_coverage() == 0.60
    # Boundary values are valid.
    monkeypatch.setenv(local.ENV_ROI_MIN_SIDE_FACTOR, "1.0")
    monkeypatch.setenv(local.ENV_ROI_MIN_OBSTACLE_COVERAGE, "1.0")
    assert local.roi_min_side_factor() == 1.0
    assert local.roi_min_obstacle_coverage() == 1.0


@pytest.mark.parametrize("bad", ["abc", "nan", "inf", "-inf", "0", "101", "-0.1"])
def test_roi_side_factor_invalid_env_falls_back_with_warning(monkeypatch, caplog, bad) -> None:
    monkeypatch.setenv(local.ENV_ROI_MIN_SIDE_FACTOR, bad)
    with caplog.at_level("WARNING", logger="gpurouter.engine._drc_local"):
        assert local.roi_min_side_factor() == local.ROI_MIN_SIDE_FACTOR_DEFAULT
    assert local.ENV_ROI_MIN_SIDE_FACTOR in caplog.text


@pytest.mark.parametrize("bad", ["abc", "nan", "inf", "-0.01", "1.01", "-inf"])
def test_roi_coverage_invalid_env_falls_back_with_warning(monkeypatch, caplog, bad) -> None:
    monkeypatch.setenv(local.ENV_ROI_MIN_OBSTACLE_COVERAGE, bad)
    with caplog.at_level("WARNING", logger="gpurouter.engine._drc_local"):
        assert local.roi_min_obstacle_coverage() == local.ROI_MIN_OBSTACLE_COVERAGE_DEFAULT
    assert local.ENV_ROI_MIN_OBSTACLE_COVERAGE in caplog.text


@pytest.mark.parametrize("name, getter", [
    (local.ENV_ROI_MIN_SIDE_FACTOR, local.roi_min_side_factor),
    (local.ENV_ROI_MIN_OBSTACLE_COVERAGE, local.roi_min_obstacle_coverage),
])
def test_roi_threshold_blank_env_uses_default_silently(monkeypatch, caplog, name, getter) -> None:
    monkeypatch.setenv(name, "   ")
    with caplog.at_level("WARNING", logger="gpurouter.engine._drc_local"):
        getter()
    assert name not in caplog.text


def test_roi_env_override_changes_gate_behaviour(monkeypatch) -> None:
    """Overrides must affect P3's actual fallback decision, not just accessors."""
    b, r = _board(), _result()
    # ROI with side 200 mil and padding 48 mil: passes both default gates,
    # but fails the absolute-size gate when its multiplier is raised via env.
    roi = (500, 500, 700, 700)
    monkeypatch.delenv(local.ENV_ROI_MIN_SIDE_FACTOR, raising=False)
    monkeypatch.delenv(local.ENV_ROI_MIN_OBSTACLE_COVERAGE, raising=False)
    default_report = local.project_roi_clearance_only(b, r, roi=roi)
    default_meta = getattr(default_report, local.PROJECTED_MARKER)
    assert default_meta["mode"] == "roi_clearance_only"  # both gates pass by default

    # Now raise the side floor; the absolute-size gate must trigger.
    monkeypatch.setenv(local.ENV_ROI_MIN_SIDE_FACTOR, "5")
    raised_report = local.project_roi_clearance_only(b, r, roi=roi)
    raised_meta = getattr(raised_report, local.PROJECTED_MARKER)
    assert raised_meta["fallback_reason"] == "roi_too_small"
    assert raised_meta["fallback_to_full"] is True


def test_safe_wrappers_fall_back_on_malformed_input(caplog) -> None:
    b, r = _board(), _result()
    with caplog.at_level("WARNING", logger="gpurouter.engine._drc_local"):
        assert local.project_clearance_only_safe(None, r) is None  # type: ignore[arg-type]
        assert local.project_connectivity_only_safe(b, None) is None  # type: ignore[arg-type]
        assert local.project_roi_clearance_only_safe(b, r, roi=(0, 0)) is None
    assert "falling back to whole board" in caplog.text


def test_shadow_compare_records_full_vs_projected(monkeypatch) -> None:
    b, r = _with_clearance_conflict()
    monkeypatch.setenv(local.ENV_SHADOW, "1")
    proj = local.project_clearance_only(b, r)
    rec = local.shadow_compare(b, r, "p1", projected=proj)
    assert rec["shadow_enabled"] is True
    assert rec["equivalent"] is True
    assert rec["full_violations"] == rec["projected_violations"]
    assert rec["telemetry"]["drc_local_mode"] == "clearance_only"
    assert r.drc_report is None  # shadow comparison never publishes


def test_shadow_compare_disabled_skips_full_call(monkeypatch) -> None:
    b, r = _with_clearance_conflict()
    monkeypatch.delenv(local.ENV_SHADOW, raising=False)
    rec = local.shadow_compare(b, r, "p1", projected=local.project_clearance_only(b, r))
    assert rec["shadow_enabled"] is False
    assert rec["equivalent"] is None
    assert "full_violations" not in rec


def test_shadow_compare_p2_net_subset(monkeypatch) -> None:
    b, r = _board(), _result()
    monkeypatch.setenv(local.ENV_SHADOW, "1")
    proj = local.project_connectivity_only(b, r, nets=["N2"])
    rec = local.shadow_compare(b, r, "p2", projected=proj, nets=["N2"])
    assert rec["shadow_enabled"] is True
    assert rec["equivalent"] is True
    assert all(v["net_a"] == "N2" for v in rec["projected_violations"])
    assert rec["telemetry"]["drc_local_mode"] == "connectivity_only"


def test_shadow_compare_p3_roi_filters_full_board(monkeypatch) -> None:
    """Normal ROI: full-board violations are filtered to the ROI for comparison."""
    b = _board()
    r = RouteResult(b.name, tracks=[
        TrackSeg("N1", 0, ((100, 100), (900, 100)), 10.0),
        TrackSeg("N2", 0, ((500, 105), (700, 105)), 10.0),     # conflict near (600,105)
        TrackSeg("N1", 0, ((1500, 1300), (1900, 1300)), 10.0),
        TrackSeg("N3", 0, ((1600, 1305), (1800, 1305)), 10.0),  # conflict near (1700,1305)
    ])
    monkeypatch.setenv(local.ENV_SHADOW, "1")
    roi = (400, 0, 800, 400)
    proj = local.project_roi_clearance_only(b, r, roi=roi)
    rec = local.shadow_compare(b, r, "p3", projected=proj)
    assert rec["shadow_enabled"] is True
    assert rec["fallback_to_full"] is False
    assert rec["roi_filtered"] is True
    assert rec["equivalent"] is True
    assert rec["full_violations"] == rec["projected_violations"]
    assert all(roi[0] <= v["x"] <= roi[2] and roi[1] <= v["y"] <= roi[3]
               for v in rec["full_violations"])


def test_shadow_compare_p3_fallback_is_not_fake_difference(monkeypatch) -> None:
    """Independent review §3.2: fallback to P1 must not be called a diff.

    The full-board report contains a violation outside the rejected ROI.  If
    shadow_compare filters full to the ROI but keeps the full P1 projection,
    it reports a false ``equivalent=False``.  The fallback flag must disable
    ROI filtering and record the fallback explicitly instead.
    """
    b = _board()
    r = RouteResult(b.name, tracks=[
        TrackSeg("N1", 0, ((100, 100), (900, 100)), 10.0),
        TrackSeg("N2", 0, ((500, 105), (700, 105)), 10.0),      # inside ROI
        TrackSeg("N1", 0, ((1500, 1300), (1900, 1300)), 10.0),
        TrackSeg("N3", 0, ((1600, 1305), (1800, 1305)), 10.0),  # outside ROI
    ])
    monkeypatch.setenv(local.ENV_SHADOW, "1")
    big_roi = (0, 0, 2000, 1400)  # 100% -> roi_area_gate fallback to full P1
    proj = local.project_roi_clearance_only(b, r, roi=big_roi)
    rec = local.shadow_compare(b, r, "p3", projected=proj)
    assert rec["fallback_to_full"] is True
    assert rec["roi_fallback"] == "roi_area_gate"
    assert rec["roi_filtered"] is False
    assert rec["roi_bounds"] is None
    assert rec["equivalent"] is True, "fallback compared full vs full must be equal"
    assert len(rec["full_violations"]) >= 2, "fixture needs a violation outside ROI"
    assert rec["full_violations"] == rec["projected_violations"]


def test_shadow_compare_p3_small_roi_fallback_no_fake_difference(monkeypatch) -> None:
    """The new small-ROI fallback must take the same safe shadow path."""
    b, r = _with_clearance_conflict()
    monkeypatch.setenv(local.ENV_SHADOW, "1")
    proj = local.project_roi_clearance_only(b, r, roi=(10, 10, 20, 20))
    rec = local.shadow_compare(b, r, "p3", projected=proj)
    assert rec["roi_fallback"] == "roi_too_small"
    assert rec["fallback_to_full"] is True
    assert rec["roi_filtered"] is False
    assert rec["equivalent"] is True


# ---------------------------------------------------------------------------
# Report-layer guard (integration-time protection)
# ---------------------------------------------------------------------------

def test_publishable_guard_rejects_all_projected_reports() -> None:
    """P1/P2/P3 reports must never be accepted as a formal DRC publication."""
    b, r = _board(), _result()
    reports = [
        local.project_clearance_only(b, r),
        local.project_connectivity_only(b, r, nets=["N2"]),
        local.project_roi_clearance_only(b, r, roi=(400, 0, 800, 400)),
    ]
    for rep in reports:
        assert local.is_projected(rep)
        with pytest.raises(local.ProjectedReportLeakError):
            local.assert_publishable_drc(rep)
        summary = local.publishable_drc_summary(rep)
        assert summary["available"] is False
        assert summary["status"] == local.UNAVAILABLE_MARKER
        assert summary["counts"] == {}
        assert summary["passed"] is None


def test_publishable_guard_rejects_unmarked_artificial_zero() -> None:
    """Defence in depth: losing the marker must not make P2's fake 0 publishable."""
    p2 = local.project_connectivity_only(_board(), _result(), nets=["N2"])
    clone = DRCReport(
        passed=p2.passed, total=p2.total, counts=dict(p2.counts),
        sub_counts=dict(p2.sub_counts), violations=list(p2.violations),
    )
    # Simulate the projection-mode telemetry surviving a marker-stripped copy.
    clone.telemetry = {local.TELEMETRY_KEY: "connectivity_only"}
    assert not local.is_projected(clone)
    with pytest.raises(local.ProjectedReportLeakError):
        local.assert_publishable_drc(clone)
    assert local.publishable_drc_summary(clone)["status"] == local.UNAVAILABLE_MARKER


def test_publishable_guard_allows_whole_board_report() -> None:
    b, r = _board(), _result()
    whole = check_board_drc(b, r)
    local.assert_publishable_drc(whole)
    summary = local.publishable_drc_summary(whole)
    assert summary["available"] is True
    assert summary["counts"] == whole.summary_dict()["counts"]


def test_report_writers_emit_unavailable_for_projected_reports() -> None:
    """The real JSON writers must turn a projected report into unavailable."""
    b, r = _board(), _result()
    p2 = local.project_connectivity_only(b, r, nets=["N2"])
    # CLI-style summary.
    cli_summary = local.publishable_drc_summary(p2)
    assert cli_summary["status"] == local.UNAVAILABLE_MARKER
    assert not any(cli_summary.get(k) for k in ("counts", "sub_counts"))
    # ui_server-style payload.
    from gpurouter.ui_server import _drc_payload
    payload = _drc_payload(p2)
    assert payload is not None
    assert payload["status"] == local.UNAVAILABLE_MARKER
    assert payload["available"] is False
    assert not any(payload.get(k) for k in ("counts", "sub_counts"))
    assert "clearance_error" not in payload  # never a fake clearance pass
