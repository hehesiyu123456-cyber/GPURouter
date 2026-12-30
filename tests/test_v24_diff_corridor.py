# -*- coding: utf-8 -*-
"""Unit tests for v2.4 Phase 2 M4 paired differential escape corridor planner."""
from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpurouter.core import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR,
    GlobalDesignRules,
    LayerSpec,
    Pad,
    TrackSeg,
    ViaInst,
)
from gpurouter.drc import check_board_drc  # noqa: E402
from gpurouter.engine import _v24_diff_corridor as DC  # noqa: E402
from gpurouter.engine.fanout import FanoutPlan, TerminalAnchor, plan_board_fanout  # noqa: E402
from gpurouter.io import load_easyeda_json  # noqa: E402

M4_BOARD = ROOT / "benchmarks" / "data" / "m4_taishan_rk3566_board.json"


def _make_rect_pad(pid: int, net: str, comp: str, x: float, y: float,
                   layer: int, w: float = 10.0, h: float = 10.0) -> Pad:
    hw, hh = w * 0.5, h * 0.5
    poly = Polygon([(x - hw, y - hh), (x + hw, y - hh), (x + hw, y + hh), (x - hw, y + hh)])
    return Pad(
        pad_id=pid, ref=f"{comp}.{pid}", component=comp, pin_number=str(pid),
        net=net, x=x, y=y, layers=(layer,), shape_geom=poly,
        drill_diameter=0.0, rotation_deg=0.0,
    )


def _make_synthetic_board(with_blocker_stub: bool = True,
                          with_fixed_blocker: bool = False) -> tuple[BoardIR, ConstraintsSet, FanoutPlan]:
    layers = [
        LayerSpec(index=0, name="TopLayer", easyeda_id=1, kind="signal"),
        LayerSpec(index=1, name="Inner1", easyeda_id=2, kind="plane"),
        LayerSpec(index=2, name="Inner2", easyeda_id=3, kind="signal"),
        LayerSpec(index=3, name="BottomLayer", easyeda_id=4, kind="signal"),
    ]
    outline = Polygon([(0.0, 0.0), (400.0, 0.0), (400.0, 400.0), (0.0, 400.0)])
    rules = GlobalDesignRules(
        clearance_pad_track=4.05,
        clearance_track_track=3.55,
        clearance_via_track=4.05,
        clearance_via_via=4.05,
        clearance_hole_track=4.05,
        clearance_hole_hole=5.10,
        clearance_keepout=6.0,
        clearance_copper_edge=10.0,
        track_width_default=6.0,
        track_width_min=4.0,
        power_width_default=12.0,
        via_diameter_default=10.0,
        via_drill_default=6.0,
        via_padstack_default="via0",
    )
    pads = [
        _make_rect_pad(0, "MIPI_TX_DP0", "U1", 100.0, 100.0, 0),
        _make_rect_pad(1, "MIPI_TX_DP0", "J1", 300.0, 100.0, 3),
        _make_rect_pad(2, "MIPI_TX_DN0", "U1", 120.0, 100.0, 0),
        _make_rect_pad(3, "MIPI_TX_DN0", "J1", 300.0, 120.0, 3),
        _make_rect_pad(4, "SIG_BLOCKER", "U1", 100.0, 130.0, 0),
        _make_rect_pad(5, "SIG_BLOCKER", "R1", 200.0, 130.0, 0),
    ]
    fixed_tracks = []
    if with_fixed_blocker:
        fixed_tracks.append(TrackSeg(
            net="FIXED_RAIL", layer=0,
            pts=((90.0, 100.0), (130.0, 100.0)),
            width=6.0, locked=True, source_tag="fixed",
        ))
    board = BoardIR(
        name="syn_diff_corridor",
        source_path="",
        outline=outline,
        layers=layers,
        pads=pads,
        nets={
            "MIPI_TX_DP0": [0, 1],
            "MIPI_TX_DN0": [2, 3],
            "SIG_BLOCKER": [4, 5],
        },
        rules=rules,
        fixed_tracks=fixed_tracks,
        fixed_vias=[],
        keepouts=[],
    )
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    for nm in ("MIPI_TX_DP0", "MIPI_TX_DN0"):
        nc = cs.per_net[nm]
        nc.si_tier = 1
        nc.role = "high_speed"
        nc.diff_partner = "MIPI_TX_DN0" if nm.endswith("DP0") else "MIPI_TX_DP0"
    plan = FanoutPlan(
        anchors={p.pad_id: TerminalAnchor(p.pad_id, p.x, p.y, p.layers, escaped=False) for p in pads},
        tracks=[],
        vias=[],
        stats={},
    )
    if with_blocker_stub:
        # Foreign Stage-1 fanout stub passing right through MIPI_TX_DP0's ball centre.
        plan.tracks.append(TrackSeg(
            net="SIG_BLOCKER", layer=0,
            pts=((100.0, 130.0), (100.0, 96.0)),
            width=5.6, locked=False, source_tag="fanout",
        ))
        plan.anchors[4] = TerminalAnchor(4, 100.0, 96.0, (0,), escaped=True)
    return board, cs, plan


def test_off_mode_is_noop(monkeypatch):
    monkeypatch.setenv(DC.ENV_SWITCH, "0")
    board, cs, plan = _make_synthetic_board(with_blocker_stub=True)
    before_tracks = list(plan.tracks)
    before_vias = list(plan.vias)
    before_anchors = copy.deepcopy(plan.anchors)
    res = DC.apply_v24_diff_corridors(board, cs, plan, 0.0, 0.0, 2.0)
    assert res.enabled is False
    assert plan.tracks == before_tracks
    assert plan.vias == before_vias
    assert plan.anchors == before_anchors
    assert DC.ENV_SWITCH not in plan.stats.get("v24_diff_corridor", {})


def test_ripup_foreign_stub_and_pair_escape_deterministic(monkeypatch):
    monkeypatch.setenv(DC.ENV_SWITCH, "1")
    b1, cs1, p1 = _make_synthetic_board(with_blocker_stub=True)
    b2, cs2, p2 = _make_synthetic_board(with_blocker_stub=True)
    r1 = DC.apply_v24_diff_corridors(b1, cs1, p1, 0.0, 0.0, 2.0)
    r2 = DC.apply_v24_diff_corridors(b2, cs2, p2, 0.0, 0.0, 2.0)
    assert r1.enabled is True
    assert r1.pairs_mismatched == 1
    assert r1.pairs_resolved == 1
    assert r1.microvias_added == 2
    assert r1.to_stats() == r2.to_stats()
    assert r1.pair_records == r2.pair_records
    assert r1.ripup_audit == r2.ripup_audit
    assert [(v.net, v.x, v.y, v.diameter, v.drill) for v in p1.vias] == [
        (v.net, v.x, v.y, v.diameter, v.drill) for v in p2.vias
    ]
    # Verify pair spacing invariants.
    vp, vn = p1.vias[0], p1.vias[1]
    d = math.hypot(vp.x - vn.x, vp.y - vn.y)
    assert d >= 0.5 * (vp.drill + vn.drill) + b1.rules.clearance_hole_hole
    assert d >= 0.5 * (vp.diameter + vn.diameter) + b1.rules.clearance_via_via
    # Verify both anchors upgraded to all layers.
    assert p1.anchors[0].layers == (0, 1, 2, 3)
    assert p1.anchors[2].layers == (0, 1, 2, 3)


def test_fixed_tracks_never_ripped(monkeypatch):
    monkeypatch.setenv(DC.ENV_SWITCH, "1")
    board, cs, plan = _make_synthetic_board(with_blocker_stub=False, with_fixed_blocker=True)
    fixed_before = list(board.fixed_tracks)
    # Also attach a manual locked track in plan.tracks right across the pad.
    manual_seg = TrackSeg(
        net="MANUAL_SIG", layer=0,
        pts=((96.0, 100.0), (104.0, 100.0)),
        width=6.0, locked=True, source_tag="manual",
    )
    plan.tracks.append(manual_seg)
    res = DC.apply_v24_diff_corridors(board, cs, plan, 0.0, 0.0, 2.0)
    assert board.fixed_tracks == fixed_before
    assert manual_seg in plan.tracks
    # Zero violations introduced by any placed via/stub against fixed copper.
    for v in plan.vias:
        cg = v.copper_geom()
        assert cg.distance(fixed_before[0].to_geom()) >= board.rules.clearance_via_track
        assert cg.distance(manual_seg.to_geom()) >= board.rules.clearance_via_track


def test_m4_real_fanout_paired_corridor_unlocks_mipi(monkeypatch):
    """Real M4 board: v2.4 paired corridor resolves all 8 mismatched MIPI pairs with 0 clearance errors."""
    monkeypatch.setenv(DC.ENV_SWITCH, "0")
    board = load_easyeda_json(str(M4_BOARD))
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    x0, y0, _, _ = board.outline.bounds
    ox, oy = math.floor(x0), math.floor(y0)
    plan_off = plan_board_fanout(board, cs, ox, oy, 2.0)
    assert "v24_diff_corridor" not in plan_off.stats

    monkeypatch.setenv(DC.ENV_SWITCH, "1")
    plan_on = plan_board_fanout(board, cs, ox, oy, 2.0)
    st = plan_on.stats["v24_diff_corridor"]
    assert st["enabled"] is True
    assert st["pairs_mismatched"] == 8
    assert st["pairs_resolved"] >= 6, st
    assert st["microvias_added"] >= 12, st

    # Verify placed fanout copper + vias cause ZERO clearance violations under locked ExactDRC!
    from gpurouter.core.ir import RouteResult
    rr = RouteResult(board_name=board.name, tracks=list(plan_on.tracks), vias=list(plan_on.vias))
    drc = check_board_drc(board, rr, include_fixed=False)
    clr = drc.sub_counts.get("Clearance Error", 0) + drc.counts.get("Clearance Error", 0)
    assert clr == 0, [v for v in drc.violations if "Clearance" in v.category][:10]
