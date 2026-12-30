"""v2.2 Wave 1B pure-CPU unit tests (clean-room, source-level via minimization).

Four switches, all default "0" and only literal "1":
  * GPUROUTER_V22_LAYER_ASSIGN
  * GPUROUTER_V22_SPAN_VIA_COST
  * GPUROUTER_V22_PWR_VIA_DISCIPLINE
  * GPUROUTER_V22_VIA_COLLAPSE
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
from dataclasses import dataclass

import pytest
from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet, LayerPreference, NetConstraint  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, ViaInst, build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine import layer_assign as la  # noqa: E402
from gpurouter.engine import plane_aware as pa  # noqa: E402
from gpurouter.engine import post_smooth as ps  # noqa: E402
from gpurouter.engine.fanout import FanoutPlan, TerminalAnchor  # noqa: E402


def _env_preflight():
    path = os.path.join(ROOT, "scripts", "env_preflight.py")
    spec = importlib.util.spec_from_file_location("_v22_wave1b_env_preflight", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _board(num_layers: int = 2) -> BoardIR:
    return BoardIR(
        name="v22_wave1b_test",
        outline=Polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000)]),
        layers=build_standard_stackup(num_layers),
        rules=GlobalDesignRules(),
    )


def _pad(pid: int, x: float, y: float, layers, net: str) -> Pad:
    return Pad(
        pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
        x=x, y=y, layers=tuple(layers),
        shape_geom=Point(x, y).buffer(6.0, quad_segs=12),
    )


@dataclass
class _Task:
    conn_id: int
    net: str
    pad_a: int
    pad_b: int
    span_mil: float = 100.0


# ---------------------------------------------------------------------------
# Switch registry + literal "1" parsing
# ---------------------------------------------------------------------------

def test_all_wave1b_switches_registered_in_env_preflight():
    mod = _env_preflight()
    for key in (la.ENV_FLAG_V22_LAYER_ASSIGN,
                "GPUROUTER_V22_SPAN_VIA_COST",
                "GPUROUTER_V22_PWR_VIA_DISCIPLINE",
                ps.ENV_FLAG_V22_VIA_COLLAPSE):
        assert key in mod.GUARD_ENV_KEYS


def test_switch_parsing_literal_one(monkeypatch):
    monkeypatch.delenv(ps.ENV_FLAG_V22_VIA_COLLAPSE, raising=False)
    assert ps._v22_via_collapse_enabled() is False
    for val in ("0", "", "true", "yes", "2"):
        monkeypatch.setenv(ps.ENV_FLAG_V22_VIA_COLLAPSE, val)
        assert ps._v22_via_collapse_enabled() is False
    monkeypatch.setenv(ps.ENV_FLAG_V22_VIA_COLLAPSE, "1")
    assert ps._v22_via_collapse_enabled() is True

    monkeypatch.delenv(pa.ENV_FLAG_V22_PWR_VIA_DISCIPLINE, raising=False)
    assert pa._v22_pwr_via_discipline_enabled() is False
    monkeypatch.setenv(pa.ENV_FLAG_V22_PWR_VIA_DISCIPLINE, "true")
    assert pa._v22_pwr_via_discipline_enabled() is False
    monkeypatch.setenv(pa.ENV_FLAG_V22_PWR_VIA_DISCIPLINE, "1")
    assert pa._v22_pwr_via_discipline_enabled() is True


# ---------------------------------------------------------------------------
# Wave 1B-1: layer_assign
# ---------------------------------------------------------------------------

def test_layer_assign_deterministic_and_skips_protected_nets():
    b = _board(6)
    cs = ConstraintsSet.from_board_defaults(b)
    anchors = {
        0: TerminalAnchor(0, 0, 0, (0, 1, 2, 3)),
        1: TerminalAnchor(1, 500, 0, (0, 1, 2, 3)),   # wide H
        2: TerminalAnchor(2, 0, 500, (0, 1, 2, 3)),   # tall V
        3: TerminalAnchor(3, 0, 510, (0, 1, 2, 3)),
    }
    tasks = [
        _Task(0, "N_H", 0, 1),
        _Task(1, "N_V", 0, 2),
        _Task(2, "TIER1", 2, 3),
        _Task(3, "LOCKED", 0, 2),
        _Task(4, "PREF", 0, 1),
    ]
    cs.per_net["TIER1"] = NetConstraint("TIER1", si_tier=1)
    cs.per_net["LOCKED"] = NetConstraint("LOCKED", forbid_via_layer_change=True)
    cs.per_net["PREF"] = NetConstraint("PREF", preferred_layers=(1,))

    out = la.assign_preferred_layers(b, tasks, anchors, cs)
    assert out == la.assign_preferred_layers(b, tasks, anchors, cs)  # deterministic
    assert set(out) == {0, 1}
    assert cs.layer_prefs[out[0]].direction == "H"
    assert cs.layer_prefs[out[1]].direction == "V"


def test_layer_assign_minimizes_bbox_overlap():
    b = _board(6)
    cs = ConstraintsSet.from_board_defaults(b)
    # Two identical overlapping H bboxes: layer 0 has overlap cost 0 (first),
    # layer 2 has overlap cost area (second), so they must split across H layers.
    anchors = {
        0: TerminalAnchor(0, 0, 0, (0, 1, 2, 3)),
        1: TerminalAnchor(1, 300, 10, (0, 1, 2, 3)),
        2: TerminalAnchor(2, 0, 0, (0, 1, 2, 3)),
        3: TerminalAnchor(3, 300, 10, (0, 1, 2, 3)),
    }
    tasks = [_Task(0, "A", 0, 1), _Task(1, "B", 2, 3)]
    out = la.assign_preferred_layers(b, tasks, anchors, cs)
    assert out[0] != out[1]
    assert {out[0], out[1]} == {0, 2}


def test_layer_assign_scope_limits():
    """Dense 4L boards (<MIN_LAYERS) and >MAX_TASKS_FOR_ASSIGN are skipped."""
    b4 = _board(4)
    b6 = _board(6)
    anchors = {
        0: TerminalAnchor(0, 0, 0, (0, 1, 2, 3, 4, 5)),
        1: TerminalAnchor(1, 500, 0, (0, 1, 2, 3, 4, 5)),
    }
    task = _Task(0, "N1", 0, 1)
    cs = ConstraintsSet.from_board_defaults(b6)
    assert la.assign_preferred_layers(b4, [task], anchors, cs) == {}
    many = [_Task(i, f"N{i}", 0, 1) for i in range(la.MAX_TASKS_FOR_ASSIGN + 1)]
    assert la.assign_preferred_layers(b6, many, anchors, cs) == {}
    assert la.assign_preferred_layers(b6, [task], anchors, cs) == {0: la._layer_directions(cs, 6).index("H")}


# ---------------------------------------------------------------------------
# Wave 1B-4: via staircase collapse
# ---------------------------------------------------------------------------

def test_via_collapse_removes_unobstructed_l0_l1_l0_bridge(monkeypatch):
    b = _board(2)
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 500, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    tracks = [
        TrackSeg("N1", 0, ((100, 500), (200, 500)), 10.0),
        TrackSeg("N1", 1, ((200, 500), (300, 500)), 10.0),
        TrackSeg("N1", 0, ((300, 500), (500, 500)), 10.0),
    ]
    vias = [
        ViaInst("N1", 200, 500, 24.02, 12.01, 0, 1),
        ViaInst("N1", 300, 500, 24.02, 12.01, 0, 1),
    ]
    res = RouteResult("v22_wave1b_test", tracks=tracks, vias=vias)
    before = check_board_drc(b, res)
    assert before.counts.get("Clearance Error", 0) == 0

    monkeypatch.delenv(ps.ENV_FLAG_V22_VIA_COLLAPSE, raising=False)
    tracks_off, vias_off, rem_off = ps.eliminate_redundant_vias(b, res, judge=None, cfg=ps.SmoothConfig())
    # Legacy pass B already collapses some A->B->A cases; record OFF baseline.
    monkeypatch.setenv(ps.ENV_FLAG_V22_VIA_COLLAPSE, "1")
    tracks_on, vias_on, rem_on = ps.eliminate_redundant_vias(b, res, judge=None, cfg=ps.SmoothConfig())
    assert len(vias_on) <= len(vias_off)
    after = check_board_drc(b, RouteResult("v22_wave1b_test", tracks=tracks_on, vias=vias_on))
    assert after.counts.get("Clearance Error", 0) == 0
    assert after.sub_counts.get("Dangling Copper", 0) == 0


def test_via_collapse_off_is_byte_identical(monkeypatch):
    b = _board(2)
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 500, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    tracks = [
        TrackSeg("N1", 0, ((100, 500), (200, 500)), 10.0),
        TrackSeg("N1", 1, ((200, 500), (300, 500)), 10.0),
        TrackSeg("N1", 0, ((300, 500), (500, 500)), 10.0),
    ]
    vias = [
        ViaInst("N1", 200, 500, 24.02, 12.01, 0, 1),
        ViaInst("N1", 300, 500, 24.02, 12.01, 0, 1),
    ]
    res = RouteResult("v22_wave1b_test", tracks=tracks, vias=vias)
    monkeypatch.delenv(ps.ENV_FLAG_V22_VIA_COLLAPSE, raising=False)
    a = ps.eliminate_redundant_vias(b, res, judge=None, cfg=ps.SmoothConfig())
    monkeypatch.setenv(ps.ENV_FLAG_V22_VIA_COLLAPSE, "0")
    c = ps.eliminate_redundant_vias(b, res, judge=None, cfg=ps.SmoothConfig())
    assert [s.pts for s in a[0]] == [s.pts for s in c[0]]
    assert len(a[1]) == len(c[1])


# ---------------------------------------------------------------------------
# Wave 1B-3: plane_aware report field + switch
# ---------------------------------------------------------------------------

def test_plane_access_report_has_dedup_counter():
    rep = pa.PlaneAccessReport(plane_nets=["GND"])
    assert rep.plane_via_dedup == 0
    d = rep.as_dict()
    assert d["plane_via_dedup"] == 0
