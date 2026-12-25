"""包 B · 默认三档线宽表 / 放大与下限 / 差分对线宽 的单元测试.

纯 CPU / 小规模 / 不读真实板 / 不 import cupy / 不布线, 几秒内跑完.

覆盖 (依据 scratch/acceptance_criteria_zhinang_20261218.md 第二部分):
  * M2 (规则最小线宽 7.87 mil) 得 7.87 / 16.8 / 18.6
  * M1 (4.0) / M3 (3.6) / M4 (5.0) 三档不变
  * 任何一档不低于本板该类规则的最小线宽 (含 class_min_width_mil 覆盖)
  * 差分对不随表放大: max(4 mil, 本板最小线宽)
  * 默认表 JSON 与学规则 JSON 同字段 (钩子不用区分两种文件)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks import learn_author_rules as L  # noqa: E402


# 四块板 rules.trackWidthMinMil (只读板文件里的 rules 对象, 见 L.read_board_rule_summary)
BOARD_MIN_WIDTH_MIL = {"M1": 4.0, "M2": 7.87, "M3": 3.6, "M4": 5.0}
BASE = {"signal": 5.12, "power_branch": 10.92, "power_trunk": 12.08}


# ---------------------------------------------------------------------------
# 默认表本身
# ---------------------------------------------------------------------------
def test_default_table_base_values():
    t = L.default_width_tiers()["width_tiers"]
    assert t["signal"] == 5.12
    assert t["power_branch"] == 10.92
    assert t["power_trunk"] == 12.08


def test_default_table_json_file_matches_builtin():
    p = Path(ROOT) / L.DEFAULT_TABLE_REL_PATH
    assert p.exists(), f"默认表 JSON 不存在: {p}"
    on_disk = json.loads(p.read_text(encoding="utf-8"))
    assert on_disk["schema_version"] == "author_rules/1"
    assert on_disk["unit"] == "mil"
    for k, v in BASE.items():
        assert on_disk["width_tiers"][k] == v
    # 钩子读的是 width_tiers / netclass / layer_prefs 这几个键, 两种文件都有
    assert isinstance(on_disk["netclass"], dict)
    assert set(on_disk["netclass"]) == set(L.CLASSES)


def test_default_table_has_no_neck_width():
    """默认表不写 neck_width_mil: 钩子于是退回它自己的 base_neck_w."""
    for entry in L.default_width_tiers()["netclass"].values():
        assert "neck_width_mil" not in entry


def test_load_default_table_falls_back_to_builtin():
    got = L.load_default_table(Path(ROOT) / "benchmarks/rules/__does_not_exist__.json")
    assert got["width_tiers"]["signal"] == 5.12


# ---------------------------------------------------------------------------
# 放大规则: M2
# ---------------------------------------------------------------------------
def test_m2_scaled_tiers():
    got = L.resolve_width_tiers(L.default_width_tiers(), BOARD_MIN_WIDTH_MIL["M2"])
    assert got == {"signal": 7.87, "power_branch": 16.8, "power_trunk": 18.6}


def test_m2_scale_factor_is_min_over_signal():
    ratio = BOARD_MIN_WIDTH_MIL["M2"] / BASE["signal"]
    assert ratio == pytest.approx(1.5371, abs=1e-4)
    got = L.resolve_width_tiers(L.default_width_tiers(), BOARD_MIN_WIDTH_MIL["M2"])
    assert got["signal"] == pytest.approx(BASE["signal"] * ratio, abs=1e-4)
    assert got["power_branch"] == pytest.approx(round(BASE["power_branch"] * ratio, 1))
    assert got["power_trunk"] == pytest.approx(round(BASE["power_trunk"] * ratio, 1))


# ---------------------------------------------------------------------------
# 不放大: M1 / M3 / M4
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("board", ["M1", "M3", "M4"])
def test_other_boards_unchanged(board):
    got = L.resolve_width_tiers(L.default_width_tiers(), BOARD_MIN_WIDTH_MIL[board])
    assert got == BASE


def test_no_scale_when_min_equals_signal_tier():
    got = L.resolve_width_tiers(L.default_width_tiers(), BASE["signal"])
    assert got == BASE


def test_tier_order_preserved_after_scale():
    got = L.resolve_width_tiers(L.default_width_tiers(), 12.0)
    assert got["signal"] <= got["power_branch"] <= got["power_trunk"]


# ---------------------------------------------------------------------------
# 下限: 任何一档不得低于本板该类规则的最小线宽
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("board,lo", sorted(BOARD_MIN_WIDTH_MIL.items()))
def test_no_tier_below_rule_min(board, lo):
    got = L.resolve_width_tiers(L.default_width_tiers(), lo)
    for k, v in got.items():
        assert v >= lo, f"{board} {k}={v} 低于规则最小线宽 {lo}"


def test_class_min_width_raises_only_that_tier():
    got = L.resolve_width_tiers(L.default_width_tiers(), 4.0,
                                {"power_trunk": 20.0})
    assert got["power_trunk"] == 20.0
    assert got["signal"] == 5.12
    assert got["power_branch"] == 10.92


def test_class_min_width_cannot_be_below_rule_min():
    got = L.resolve_width_tiers(L.default_width_tiers(), 7.87,
                                {"signal": 3.0})
    assert got["signal"] == 7.87


def test_signal_tier_never_rounded_up_above_rule_min():
    """信号档放大后恰等于规则最小线宽, 不做 0.1 取整 (否则 7.87 -> 7.9)."""
    got = L.resolve_width_tiers(L.default_width_tiers(), 7.87)
    assert got["signal"] == 7.87


def test_bad_default_table_raises():
    with pytest.raises(ValueError):
        L.resolve_width_tiers({"width_tiers": {"signal": 0.0}}, 4.0)


def test_unknown_class_min_keys_ignored():
    got = L.resolve_width_tiers(L.default_width_tiers(), 4.0, {"nonsense": 99.0})
    assert got == BASE


# ---------------------------------------------------------------------------
# 差分对: max(4 mil, 本板最小线宽), 不随表放大
# ---------------------------------------------------------------------------
def test_differential_width_is_max_of_4_and_board_min():
    assert L.resolve_differential_width(4.0) == 4.0
    assert L.resolve_differential_width(3.6) == 4.0
    assert L.resolve_differential_width(5.0) == 5.0
    assert L.resolve_differential_width(7.87) == 7.87


def test_differential_width_does_not_follow_table_scale():
    """M2 的表放大了 1.537 倍, 差分对不跟着放大, 只抬到本板最小线宽本身."""
    tiers = L.resolve_width_tiers(L.default_width_tiers(), BOARD_MIN_WIDTH_MIL["M2"])
    assert tiers["signal"] > BASE["signal"]            # 表确实放大了
    assert L.resolve_differential_width(BOARD_MIN_WIDTH_MIL["M2"]) == 7.87
    # 差分档等于本板最小线宽, 不是「基准 4 mil × 放大系数」也不是别的插值
    assert L.resolve_differential_width(BOARD_MIN_WIDTH_MIL["M2"]) == \
        BOARD_MIN_WIDTH_MIL["M2"]


def test_differential_width_independent_of_default_table():
    """差分对只取决于本板最小线宽, 与默认表内容无关."""
    table = L.default_width_tiers()
    table["width_tiers"]["signal"] = 20.0
    assert L.resolve_differential_width(5.0) == 5.0
    assert L.resolve_differential_width(5.0, base_mil=4.0) == 5.0


def test_differential_width_unknown_min_falls_back_to_base():
    assert L.resolve_differential_width(0.0) == 4.0
    assert L.resolve_differential_width(None) == 4.0


# ---------------------------------------------------------------------------
# 板级解析 (默认表 + 本板规则 -> 钩子能直接读的规则 JSON)
# ---------------------------------------------------------------------------
def test_resolve_board_rules_fields():
    rules = L.resolve_board_rules(L.default_width_tiers(), 7.87,
                                  ["TopLayer", "Inner1", "Inner2", "BottomLayer"])
    assert rules["width_tiers"]["signal"] == 7.87
    assert rules["width_tiers"]["power_branch"] == 16.8
    assert rules["width_tiers"]["power_trunk"] == 18.6
    assert rules["netclass"]["differential"]["trunk_width_mil"] == 7.87
    assert rules["differential_width_mil"] == 7.87
    assert rules["layer_prefs"]["TopLayer"]["direction"] is None
    assert rules["layer_prefs"]["Inner1"]["direction"] == "H"
    assert rules["layer_prefs"]["Inner2"]["direction"] == "V"
    assert rules["layer_prefs"]["BottomLayer"]["direction"] is None


def test_resolve_board_rules_does_not_mutate_default_table():
    table = L.default_width_tiers()
    L.resolve_board_rules(table, 7.87, ["TopLayer", "BottomLayer"])
    assert table["width_tiers"]["signal"] == 5.12
    assert "layer_prefs" not in table


def test_resolve_board_rules_is_json_serialisable():
    rules = L.resolve_board_rules(L.default_width_tiers(), 5.0,
                                  ["TopLayer", "Inner1", "BottomLayer"])
    json.loads(json.dumps(rules, ensure_ascii=False))


# ---------------------------------------------------------------------------
# 四块板真实 rules 对象 (只读 rules, 不解析铜皮)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("board", sorted(BOARD_MIN_WIDTH_MIL))
def test_real_board_rule_min_width(board):
    info = L.read_board_rule_summary(Path(ROOT) / L.DEFAULT_BOARDS[board])
    assert info["track_width_min_mil"] == BOARD_MIN_WIDTH_MIL[board]


def test_real_board_rule_summary_layers():
    info = L.read_board_rule_summary(Path(ROOT) / L.DEFAULT_BOARDS["M4"])
    assert info["num_layers"] == 8
    assert info["layer_names"][0] == "TopLayer"
    assert info["layer_names"][-1] == "BottomLayer"
    assert len(info["layer_names"]) == 8
