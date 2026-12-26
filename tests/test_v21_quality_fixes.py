"""GPURouter v2.1 Engine Quality Fixes — Unit Tests (CPU-only).

Covers:
  Fix 1: Per-net `post_smooth` accept/rollback (keeps clean nets when 1 net
         regresses; falls back to whole-board rollback when unisolable) +
         synthetic whole-board component guard in `build_dense_regions`.
  Fix 2: `--dfm-safe` HDI / fine-pitch BGA rule guard (`detect_hdi_fine_pitch`,
         `apply_dfm_safe`, `dfm_safe_overrides`) preserving native feasible
         rules while keeping `audit_board()` honest and regular boards clamped.
  Fix 3: Safe, geometry-verified `eliminate_redundant_vias` (orphan vias,
         single-effective-layer vias, pad-aware via-pair collapse, bridge
         fallback, interior-tap protection, single-via endpoint bypass).
"""
from __future__ import annotations

import os
import sys

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, DRCReport, DRCViolation, GlobalDesignRules, Pad, RouteResult,
    TrackSeg, ViaInst, build_standard_stackup,
)
from gpurouter.dfm_rules import (  # noqa: E402
    apply_dfm_safe, audit_board, detect_hdi_fine_pitch, dfm_safe_overrides,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine import post_smooth as ps  # noqa: E402
from gpurouter.engine.post_smooth import (  # noqa: E402
    SmoothConfig, build_dense_regions, eliminate_redundant_vias, smooth_route,
)


def _board(num_layers: int = 2, w: float = 1200.0, h: float = 1000.0,
           rules: GlobalDesignRules | None = None) -> BoardIR:
    return BoardIR(
        name="v21_test",
        outline=Polygon([(0, 0), (w, 0), (w, h), (0, h)]),
        layers=build_standard_stackup(num_layers),
        rules=rules or GlobalDesignRules(),
    )


def _pad(pid: int, x: float, y: float, layers, net: str,
         comp: str = "U1", r: float = 18.0) -> Pad:
    return Pad(
        pad_id=pid, ref=f"{comp}.{pid}", component=comp, pin_number=str(pid),
        net=net, x=x, y=y, layers=tuple(layers),
        shape_geom=Point(x, y).buffer(r, quad_segs=12),
    )


# ---------------------------------------------------------------------------
# Fix 1 — Per-net post_smooth accept/rollback & synthetic DSN dense guard
# ---------------------------------------------------------------------------

def test_per_net_rollback_keeps_clean_net_when_one_net_regresses(monkeypatch) -> None:
    """When only BAD_NET regresses unconnected +1, GOOD_NET keeps its smoothing."""
    b = _board(2)
    b.pads = [
        _pad(0, 100, 300, (0,), "GOOD_NET"), _pad(1, 900, 300, (0,), "GOOD_NET"),
        _pad(2, 100, 700, (0,), "BAD_NET"), _pad(3, 900, 700, (0,), "BAD_NET"),
    ]
    b.nets = {"GOOD_NET": [0, 1], "BAD_NET": [2, 3]}
    good_orig = TrackSeg("GOOD_NET", 0, ((100, 300), (100, 400), (300, 400), (300, 300), (900, 300)), 10.0)
    bad_orig = TrackSeg("BAD_NET", 0, ((100, 700), (100, 800), (300, 800), (300, 700), (900, 700)), 10.0)
    res = RouteResult(b.name, tracks=[good_orig, bad_orig])

    real_check = ps.check_board_drc

    def simulated_check(board, result=None, **kwargs):
        rep = real_check(board, result, **kwargs)
        # Simulate BAD_NET regressing whenever its smoothed geometry is present.
        has_smoothed_bad = any(
            t.net == "BAD_NET" and t.pts != bad_orig.pts
            for t in (result.tracks if result else ())
        )
        if has_smoothed_bad:
            extra = DRCViolation(
                category="Connection Error",
                sub_type="Unconnected Pin",
                net_a="BAD_NET",
                net_b="",
                layer="TopLayer",
                x=900.0,
                y=700.0,
                measured_mil=0.0,
                required_mil=0.0,
                detail="simulated BAD_NET regression",
            )
            return DRCReport(
                passed=False,
                total=rep.total + 1,
                counts={"Connection Error": rep.counts.get("Connection Error", 0) + 1},
                sub_counts={"Unconnected Pin": rep.sub_counts.get("Unconnected Pin", 0) + 1},
                violations=list(rep.violations) + [extra],
            )
        return rep

    monkeypatch.setattr(ps, "check_board_drc", simulated_check)
    out, rep = smooth_route(b, res, cfg=SmoothConfig(enabled=True, verify_exact_drc=True))
    assert rep.applied is True
    assert rep.reverted is False
    assert rep.partial_rollback is True
    assert rep.reverted_nets == ["BAD_NET"]
    assert rep.per_net_rollback_rounds == 1
    assert "per-net rollback" in rep.reason
    assert "BAD_NET" in rep.reason

    good_out = [t for t in out.tracks if t.net == "GOOD_NET"]
    bad_out = [t for t in out.tracks if t.net == "BAD_NET"]
    assert good_out[0].length_mil < good_orig.length_mil - 1.0, "clean net must stay smoothed"
    assert bad_out == [bad_orig], "offending net must revert to exact pre-smooth geometry"


def test_per_net_rollback_falls_back_when_no_net_attributable(monkeypatch) -> None:
    """If regression carries no attributable net, fall back to whole-board rollback."""
    b = _board(2)
    b.pads = [_pad(0, 100, 500, (0,), "N1"), _pad(1, 900, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    orig = TrackSeg("N1", 0, ((100, 500), (100, 600), (300, 600), (300, 500), (900, 500)), 10.0)
    res = RouteResult(b.name, tracks=[orig])
    real_check = ps.check_board_drc
    calls = {"n": 0}

    def unattributable_check(board, result=None, **kwargs):
        calls["n"] += 1
        rep = real_check(board, result, **kwargs)
        if calls["n"] >= 2:
            return DRCReport(
                passed=False, total=1,
                counts={"Connection Error": 1},
                sub_counts={"Unconnected Pin": 1},
                violations=[],
            )
        return rep

    monkeypatch.setattr(ps, "check_board_drc", unattributable_check)
    out, rep = smooth_route(b, res, cfg=SmoothConfig(enabled=True, verify_exact_drc=True))
    assert rep.reverted is True
    assert rep.applied is False
    assert "batch rolled back" in rep.reason
    assert out.tracks == [orig]


def test_build_dense_regions_handles_synthetic_whole_board_dsn_component() -> None:
    """A synthetic 'u1' spanning the whole board only freezes tight-pitch clusters."""
    b = _board(4, w=2000.0, h=2000.0)
    # Tight 2x2 cluster near (200, 200) (pitch 16 mil) + far sparse pads covering whole board.
    pads = [
        _pad(0, 200, 200, (0,), "A", comp="u1", r=4.0),
        _pad(1, 216, 200, (0,), "B", comp="u1", r=4.0),
        _pad(2, 200, 216, (0,), "C", comp="u1", r=4.0),
        _pad(3, 216, 216, (0,), "D", comp="u1", r=4.0),
        _pad(4, 1800, 1800, (0,), "E", comp="u1", r=10.0),
        _pad(5, 100, 1800, (0,), "F", comp="u1", r=10.0),
    ]
    b.pads = pads
    regions = build_dense_regions(b)
    assert len(regions) == 1
    assert regions[0].area < 0.05 * b.outline.area, "must not freeze the entire board"
    assert regions[0].contains(Point(208, 208))
    assert not regions[0].contains(Point(1500, 1500))


# ---------------------------------------------------------------------------
# Fix 2 — --dfm-safe HDI / fine-pitch BGA rule guard
# ---------------------------------------------------------------------------

def test_dfm_safe_preserves_native_rules_on_hdi_fine_pitch_bga(capsys) -> None:
    """8L board with 0.4 mm BGA pitch & 1.62 mil native rules must NOT be inflated to 3.5 mil."""
    rules = GlobalDesignRules(
        track_width_min=1.62,
        track_width_default=1.62,
        clearance_pad_track=1.62,
        clearance_track_track=1.62,
        clearance_via_track=1.62,
        clearance_via_via=1.62,
        clearance_hole_track=7.0,
        clearance_copper_edge=10.2,
        via_diameter_default=6.7,
        via_drill_default=3.35,
    )
    b = _board(8, w=1500.0, h=1500.0, rules=rules)
    # 5x5 fine-pitch BGA array (15.75 mil = 0.40 mm pitch, 5.1 mil pad gap).
    pid = 0
    for row in range(5):
        for col in range(5):
            x = 400.0 + col * 15.75
            y = 400.0 + row * 15.75
            net = f"BGA_{row}_{col}"
            b.pads.append(_pad(pid, x, y, (0,), net, comp="u1", r=5.3))
            b.nets[net] = [pid]
            pid += 1

    hdi = detect_hdi_fine_pitch(b)
    assert hdi is not None
    assert hdi["fine_pitch_pairs"] >= 16

    rep = apply_dfm_safe(b)
    assert rep["hdi_preserved"] is True
    assert rep["changes"] == []
    assert b.rules.clearance_pad_track == 1.62
    assert b.rules.track_width_default == 1.62
    assert b.rules.via_diameter_default == 6.7
    assert b.rules.via_drill_default == 3.35

    # Overrides match native rules too.
    ov = dfm_safe_overrides(b)
    assert ov["clearance_pad_track"] == 1.62
    assert ov["via_diameter_default"] == 6.7

    # Audit stays honest (still warns board is below standard 4-8L factory floor).
    assert audit_board(b).ok is False
    # Clear transparent stderr notice printed.
    err = capsys.readouterr().err
    assert "[dfm-safe] HDI fine-pitch detected" in err
    assert "preserving native rules" in err


def test_dfm_safe_still_clamps_regular_board_with_low_rules() -> None:
    """Non-HDI sparse board with sub-floor rules is still clamped up to factory floor."""
    rules = GlobalDesignRules(
        track_width_min=2.0,
        track_width_default=2.0,
        clearance_pad_track=2.0,
        clearance_track_track=2.0,
        clearance_via_track=2.0,
        clearance_via_via=2.0,
        clearance_hole_track=3.0,
        clearance_copper_edge=5.0,
        via_diameter_default=13.0,
        via_drill_default=11.0,
    )
    b = _board(4, rules=rules)
    b.pads = [_pad(0, 300, 500, (0,), "A", r=10.0), _pad(1, 330, 500, (0,), "B", r=10.0)]
    b.nets = {"A": [0], "B": [1]}
    assert detect_hdi_fine_pitch(b) is None
    rep = apply_dfm_safe(b)
    assert rep["hdi_preserved"] is False
    assert b.rules.clearance_pad_track == 3.5
    assert b.rules.track_width_default == 3.5
    assert b.rules.via_diameter_default == 17.0


# ---------------------------------------------------------------------------
# Fix 3 — Safe, ExactDRC-verified redundant via elimination
# ---------------------------------------------------------------------------

def test_eliminate_orphan_and_single_layer_vias() -> None:
    b = _board(2)
    b.pads = [_pad(0, 100, 500, (0,), "N1"), _pad(1, 900, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    tracks = [TrackSeg("N1", 0, ((100, 500), (900, 500)), 10.0)]
    vias = [
        ViaInst("N1", 500, 500, 20.0, 10.0, 0, 1),  # single-layer via on L0 track
        ViaInst("N1", 500, 700, 20.0, 10.0, 0, 1),  # pure orphan via (0 tracks)
    ]
    res = RouteResult(b.name, tracks=tracks, vias=vias)
    new_t, new_v, nrem = eliminate_redundant_vias(b, res, cfg=SmoothConfig(enabled=True))
    assert nrem == 2
    assert len(new_v) == 0
    drc = check_board_drc(b, RouteResult(b.name, tracks=new_t, vias=new_v))
    assert drc.counts.get("Clearance Error", 0) == 0
    assert drc.sub_counts.get("Dangling Copper", 0) == 0
    assert drc.sub_counts.get("Unconnected Pin", 0) == 0


def test_eliminate_pad_anchored_via_pair_and_keep_zero_drc() -> None:
    """Pad(L0) --via1-- bridge(L1) --via2-- track(L0) collapses cleanly onto L0."""
    b = _board(2)
    b.pads = [_pad(0, 200, 500, (0,), "N1"), _pad(1, 900, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    tracks = [
        TrackSeg("N1", 1, ((200, 500), (500, 500)), 10.0),  # hop on L1 from pad via
        TrackSeg("N1", 0, ((500, 500), (900, 500)), 10.0),  # continuation on L0
    ]
    vias = [
        ViaInst("N1", 200, 500, 20.0, 10.0, 0, 1),  # on L0 pad
        ViaInst("N1", 500, 500, 20.0, 10.0, 0, 1),  # off-pad
    ]
    res = RouteResult(b.name, tracks=tracks, vias=vias)
    d0 = check_board_drc(b, res)
    assert d0.counts.get("Clearance Error", 0) == 0
    assert d0.sub_counts.get("Unconnected Pin", 0) == 0

    new_t, new_v, nrem = eliminate_redundant_vias(b, res, cfg=SmoothConfig(enabled=True))
    assert nrem == 2
    assert len(new_v) == 0
    d1 = check_board_drc(b, RouteResult(b.name, tracks=new_t, vias=new_v))
    assert d1.counts.get("Clearance Error", 0) == 0
    assert d1.sub_counts.get("Dangling Copper", 0) == 0
    assert d1.sub_counts.get("Unconnected Pin", 0) == 0


def test_eliminate_redundant_vias_respects_bridge_interior_via_tap() -> None:
    """A bridge(L1) whose interior taps a 3rd via MUST NOT be collapsed away."""
    b = _board(2)
    b.pads = [
        _pad(0, 100, 500, (0,), "N1"),
        _pad(1, 900, 500, (0,), "N1"),
        _pad(2, 400, 500, (0,), "N1"),  # 3rd pad reached via bridge interior tap
    ]
    b.nets = {"N1": [0, 1, 2]}
    tracks = [
        TrackSeg("N1", 0, ((100, 500), (200, 500)), 10.0),
        TrackSeg("N1", 1, ((200, 500), (400, 600), (600, 500)), 10.0),  # bends up through 3rd via!
        TrackSeg("N1", 0, ((600, 500), (900, 500)), 10.0),
        TrackSeg("N1", 0, ((400, 600), (400, 500)), 10.0),             # branch from 3rd via to pad 2
    ]
    vias = [
        ViaInst("N1", 200, 500, 20.0, 10.0, 0, 1),
        ViaInst("N1", 600, 500, 20.0, 10.0, 0, 1),
        ViaInst("N1", 400, 600, 20.0, 10.0, 0, 1),  # taps interior of L1 bridge!
    ]
    res = RouteResult(b.name, tracks=tracks, vias=vias)
    d0 = check_board_drc(b, res)
    assert d0.sub_counts.get("Unconnected Pin", 0) == 0

    new_t, new_v, nrem = eliminate_redundant_vias(b, res, cfg=SmoothConfig(enabled=True))
    assert nrem == 0
    assert len(new_v) == 3
    d1 = check_board_drc(b, RouteResult(b.name, tracks=new_t, vias=new_v))
    assert d1.sub_counts.get("Unconnected Pin", 0) == 0
    assert d1.counts.get("Clearance Error", 0) == 0


def test_eliminate_redundant_vias_preserves_pour_net_stitching_vias() -> None:
    """Vias belonging to `board.pour_nets` are never stripped as 'orphan'."""
    b = _board(2)
    b.pour_nets = {"GND"}
    b.pads = [_pad(0, 200, 500, (0,), "GND")]
    b.nets = {"GND": [0]}
    vias = [ViaInst("GND", 600, 500, 20.0, 10.0, 0, 1)]
    res = RouteResult(b.name, tracks=[], vias=vias)
    _, new_v, nrem = eliminate_redundant_vias(b, res, cfg=SmoothConfig(enabled=True))
    assert nrem == 0
    assert len(new_v) == 1
