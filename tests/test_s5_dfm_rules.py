"""S5-6 · DFM-Safe 工艺底线锁单元测试.

覆盖：层数分档、底线数值、体检判定、一键适配只向上收敛、孔环换算、
派生间距同步、以及「绝不向下突破工厂底线」这一条核心承诺。
"""
from __future__ import annotations

import os
import sys

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, build_standard_stackup,
)
from gpurouter.dfm_rules import (  # noqa: E402
    DFM_FLOORS, annular_ring_mil, apply_dfm_safe, audit_board,
    dfm_safe_overrides, floor_for, tier_for,
)


def _board(layers: int, rules: GlobalDesignRules | None = None) -> BoardIR:
    b = BoardIR(
        name=f"dfm_{layers}L",
        outline=Polygon([(0, 0), (2000, 0), (2000, 1200), (0, 1200)]),
        layers=build_standard_stackup(layers),
        rules=rules or GlobalDesignRules(),
    )
    # Two foreign-net pads 8 mil apart -> above the 4-8L floor (3.5) but below 2L (5.0)
    b.pads.append(Pad(0, "U1.1", "U1", "1", "SIG_A", 500.0, 600.0, (0,), Point(500.0, 600.0).buffer(10)))
    b.pads.append(Pad(1, "U1.2", "U1", "2", "SIG_B", 528.0, 600.0, (0,), Point(528.0, 600.0).buffer(10)))
    b.nets = {"SIG_A": [0], "SIG_B": [1]}
    return b


# --- 分档 -----------------------------------------------------------------
def test_tier_for_layer_counts() -> None:
    assert tier_for(2) == "2L"
    assert tier_for(1) == "2L"
    assert tier_for(4) == "4-8L"
    assert tier_for(6) == "4-8L"
    assert tier_for(8) == "4-8L"
    assert tier_for(12) == "8L+"


def test_floor_values_match_task_book() -> None:
    """任务书写死的工厂底线必须逐条吻合。"""
    two = floor_for(2)
    assert two["track_width_min"] == 5.0
    assert two["clearance"] == 5.0

    four = floor_for(4)
    assert four["track_width_min"] == 3.5
    assert four["clearance"] == 3.5
    assert four["annular_ring"] == 3.0
    assert four["hole_to_copper"] == 6.0
    # 8 层与 4 层同档
    assert floor_for(8) == four
    # 常量表与函数一致
    assert DFM_FLOORS["2L"]["clearance"] == 5.0


def test_annular_ring_math() -> None:
    assert annular_ring_mil(24.0, 12.0) == 6.0
    assert abs(annular_ring_mil(15.7, 11.8) - 1.95) < 1e-9
    # 钻孔大于外径时不允许出现负孔环
    assert annular_ring_mil(10.0, 14.0) == 0.0


# --- 体检 -----------------------------------------------------------------
def test_audit_flags_annular_ring_below_floor() -> None:
    rules = GlobalDesignRules(via_diameter_default=15.7, via_drill_default=11.8)
    b = _board(6, rules)
    rep = audit_board(b)
    assert rep.ok is False
    assert rep.tier == "4-8L"
    rules_hit = {v["rule"] for v in rep.violations}
    assert "via_diameter_default" in rules_hit
    rec = rep.recommendations["via_diameter_default"]
    assert abs(rec - (11.8 + 2 * 3.0)) < 1e-6


def test_audit_flags_clearance_below_floor() -> None:
    rules = GlobalDesignRules(clearance_pad_track=2.0, clearance_track_track=2.0)
    b = _board(6, rules)
    rep = audit_board(b)
    assert rep.ok is False
    assert rep.recommendations["clearance_pad_track"] == 3.5
    assert rep.recommendations["clearance_track_track"] == 3.5


def test_audit_reports_measured_min_pad_gap() -> None:
    b = _board(4)
    rep = audit_board(b)
    assert "min_pad_gap" in rep.measured
    # 两焊盘中心距 28 mil，各半径 10 mil -> 缝隙 8 mil
    assert abs(rep.measured["min_pad_gap"] - 8.0) < 0.5


def test_audit_passes_when_rules_already_compliant() -> None:
    rules = GlobalDesignRules(
        clearance_pad_track=6.0, clearance_track_track=6.0,
        clearance_via_track=6.0, clearance_via_via=6.0,
        clearance_hole_track=7.0, clearance_copper_edge=10.2,
        track_width_min=6.0, track_width_default=10.0,
        via_diameter_default=24.0, via_drill_default=12.0,
    )
    b = _board(6, rules)
    rep = audit_board(b)
    assert rep.ok is True, rep.violations


# --- 一键适配 -------------------------------------------------------------
def test_apply_dfm_safe_only_raises_never_lowers() -> None:
    """核心承诺：适配只向上收敛，绝不把合规规则改小。"""
    rules = GlobalDesignRules(
        clearance_pad_track=20.0, clearance_track_track=20.0,
        clearance_via_track=20.0, clearance_via_via=20.0,
        clearance_hole_track=7.0, clearance_copper_edge=10.2,
        track_width_min=8.0, track_width_default=12.0,
        via_diameter_default=30.0, via_drill_default=12.0,
    )
    b = _board(6, rules)
    before = (rules.clearance_pad_track, rules.clearance_track_track,
              rules.track_width_min, rules.track_width_default, rules.via_diameter_default)
    rep = apply_dfm_safe(b)
    after = (rules.clearance_pad_track, rules.clearance_track_track,
             rules.track_width_min, rules.track_width_default, rules.via_diameter_default)
    for b_val, a_val in zip(before, after):
        assert a_val >= b_val - 1e-9
    assert rep["changes"] == []  # 已经全部合规，不应产生任何变更


def test_apply_dfm_safe_makes_board_compliant() -> None:
    rules = GlobalDesignRules(
        clearance_pad_track=2.0, clearance_track_track=2.0,
        clearance_via_track=2.0, clearance_via_via=2.0,
        clearance_hole_track=3.0, clearance_copper_edge=5.0,
        track_width_min=2.0, track_width_default=4.0,
        via_diameter_default=13.0, via_drill_default=11.0,
    )
    b = _board(4, rules)
    assert audit_board(b).ok is False
    rep = apply_dfm_safe(b)
    assert rep["ok"] is True
    assert rep["audit_after"]["ok"] is True
    assert audit_board(b).ok is True
    # 变更清单必须记录 from/to
    assert rep["changes"]
    for c in rep["changes"]:
        assert c["to_mil"] >= c["from_mil"] - 1e-9


def test_apply_dfm_safe_syncs_derived_clearances() -> None:
    rules = GlobalDesignRules(
        clearance_pad_track=2.0, clearance_track_track=2.0,
        clearance_via_track=1.0, clearance_via_via=1.0,
        clearance_hole_track=2.0, clearance_keepout=2.0,
    )
    b = _board(6, rules)
    apply_dfm_safe(b)
    assert rules.clearance_via_track >= rules.clearance_track_track
    assert rules.clearance_via_via >= rules.clearance_via_track
    assert rules.clearance_keepout >= rules.clearance_pad_track


def test_dfm_safe_overrides_is_floor_based() -> None:
    b = _board(2)
    ov = dfm_safe_overrides(b)
    assert ov["track_width_min"] == 5.0
    assert ov["clearance_pad_track"] == 5.0
    assert ov["clearance_hole_track"] == 6.0
    # 孔环底线要能被 via_diameter 满足
    need = b.rules.via_drill_default + 2 * 4.0
    assert abs(ov["via_diameter_default"] - need) < 1e-6
