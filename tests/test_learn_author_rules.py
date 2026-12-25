"""Unit tests for benchmarks/learn_author_rules.py (Stage C#1 rule learning).

纯 CPU / 离线: 全部用自造的小数据, 不读真实板, 不 import cupy, 不布线.

覆盖:
  * 网络分类 (电源 / 地 / 差分 / 一般信号 / 分不清的归一般信号并计数)
  * 同一网内干线 / 支线 / 颈缩的角色划分
  * 类别线宽按线长加权 (不同类别不同线宽)
  * 层主方向: 明显横向的层设 H; 占比不到 0.65 的层不设方向
  * 留一板与同板上限两个输出文件名能区分; 规则 JSON 不含网络名 (防泄题)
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


# ---------------------------------------------------------------------------
# 小数据构造
# ---------------------------------------------------------------------------
def _seg(net, layer, x0, y0, x1, y1, width):
    chord = math.hypot(x1 - x0, y1 - y0)
    return L.Seg(
        net=net, layer_index=layer, layer_name=L.layer_name(layer, 4),
        width=float(width), length=chord, p0=(x0, y0), p1=(x1, y1),
        angle_deg=math.degrees(math.atan2(abs(y1 - y0), abs(x1 - x0))),
    )


def _board(name, segs, pads=(), num_layers=4, min_width=4.0):
    return L.BoardCopper(
        board=name, source_path=f"<synthetic:{name}>", num_layers=num_layers,
        segs=list(segs), pads=list(pads), warnings=[],
        min_width_mil=min_width, rules={"trackWidthMinMil": min_width},
    )


def _pad(net, x, y, w=20.0, h=20.0):
    return L.PadRect(net=net, x=x, y=y, w=w, h=h, rotation_deg=0.0)


# 一块「电源干线 20 / 支线 10 / 信号 6 / 差分 5」的小板, 顶层明显横向.
def _synthetic_board(name="S1"):
    segs = [
        # 电源: 干线 20 mil 很长, 支线 10 mil 较短
        _seg("VCC_3V3", 0, 0, 0, 1000, 0, 20),
        _seg("VCC_3V3", 0, 1000, 0, 2000, 0, 20),
        _seg("VCC_3V3", 0, 2000, 0, 2000, 200, 10),
        # 信号: 6 mil
        _seg("SPI_CLK", 0, 0, 300, 800, 300, 6),
        _seg("SPI_MOSI", 0, 0, 320, 800, 320, 6),
        # 差分: 5 mil
        _seg("USB_DP", 0, 0, 400, 900, 400, 5),
        _seg("USB_DN", 0, 0, 420, 900, 420, 5),
        # 地: 12 mil, 放在底层, 走竖线
        _seg("GND", 3, 500, 0, 500, 600, 12),
        _seg("GND", 3, 520, 0, 520, 600, 12),
    ]
    return _board(name, segs)


# ---------------------------------------------------------------------------
# 分类
# ---------------------------------------------------------------------------
def test_classify_net_basic_classes():
    known = ["USB_DP", "USB_DN", "HDMI1P", "HDMI1N", "VCC_3V3", "GND", "SPI_CLK"]
    assert L.classify_net("GND", known)[0] == L.CLASS_GND
    assert L.classify_net("VCC_3V3", known)[0] == L.CLASS_POWER
    assert L.classify_net("5V", known)[0] == L.CLASS_POWER
    assert L.classify_net("USB_DP", known)[0] == L.CLASS_DIFF
    assert L.classify_net("USB_DN", known)[0] == L.CLASS_DIFF
    assert L.classify_net("HDMI1P", known)[0] == L.CLASS_DIFF
    assert L.classify_net("SPI_CLK", known)[0] == L.CLASS_SIGNAL


def test_classify_net_ambiguous_goes_to_signal_with_reason():
    known = ["HDMI_5V", "$1N302", "DATA_3V3"]
    assert L.classify_net("HDMI_5V", known) == (L.CLASS_SIGNAL, "conflicting_voltage_suffix")
    assert L.classify_net("$1N302", known) == (L.CLASS_SIGNAL, "anonymous_name")
    assert L.classify_net("", known) == (L.CLASS_SIGNAL, "empty_name")


def test_unclassified_nets_are_counted():
    b = _board("S", [
        _seg("$1N1", 0, 0, 0, 100, 0, 4),
        _seg("HDMI_5V", 0, 0, 10, 100, 10, 10),
        _seg("SPI_CLK", 0, 0, 20, 100, 20, 6),
    ])
    rules = L.learn_rules([b, _synthetic_board("S2")])
    counts = rules["unclassified"]["net_count_by_reason"]
    assert counts.get("anonymous_name") == 1
    assert counts.get("conflicting_voltage_suffix") == 1
    # 分不清的并入 signal, 不另开类别
    assert set(rules["classes"]) == set(L.CLASSES)


# ---------------------------------------------------------------------------
# 干线 / 支线 / 颈缩
# ---------------------------------------------------------------------------
def test_trunk_branch_split_by_length_share():
    segs = [
        _seg("VCC_3V3", 0, 0, 0, 1000, 0, 20),     # 干线, 1000 mil
        _seg("VCC_3V3", 0, 1000, 0, 1200, 0, 10),  # 支线, 200 mil
    ]
    roles = L.assign_net_roles("VCC_3V3", segs, [])
    assert roles.roles == [L.ROLE_TRUNK, L.ROLE_BRANCH]
    assert roles.trunk_level["mean_width"] == pytest.approx(20.0)


def test_neckdown_detected_at_pad():
    # 干线 20 mil 远离焊盘; 焊盘 (0,0) 处出一小段 6 mil 的颈缩再回到 10 mil 支线
    segs = [
        _seg("VCC_3V3", 0, 100, 0, 1100, 0, 20),
        _seg("VCC_3V3", 0, 0, 0, 30, 0, 6),         # 颈缩: 一端在焊盘上
        _seg("VCC_3V3", 0, 30, 0, 100, 0, 10),      # 支线, 与颈缩相连
    ]
    pads = [_pad("VCC_3V3", 0, 0)]
    roles = L.assign_net_roles("VCC_3V3", segs, pads)
    assert roles.roles == [L.ROLE_TRUNK, L.ROLE_BRANCH, L.ROLE_BRANCH]
    assert len(roles.neck_runs) == 1
    run = roles.neck_runs[0]
    assert run["width"] == pytest.approx(6.0)
    assert run["length"] == pytest.approx(30.0)


def test_long_branch_is_not_a_neckdown():
    segs = [
        _seg("VCC_3V3", 0, 0, 0, 2000, 0, 20),
        _seg("VCC_3V3", 0, 0, 0, 1000, 0, 10),      # 1000 mil > NECK_MAX_LEN_MIL
    ]
    roles = L.assign_net_roles("VCC_3V3", segs, [_pad("VCC_3V3", 0, 0)])
    assert roles.neck_runs == []
    assert roles.neck_rejected_too_long == 1


# ---------------------------------------------------------------------------
# 类别线宽 (按线长加权)
# ---------------------------------------------------------------------------
def test_class_widths_are_length_weighted_per_class():
    b = _synthetic_board()
    rules = L.learn_rules([b, _synthetic_board("S2")])
    nc = rules["netclass"]
    assert nc[L.CLASS_POWER]["trunk_width_mil"] == pytest.approx(20.0)
    assert nc[L.CLASS_POWER]["branch_width_mil"] == pytest.approx(10.0)
    assert nc[L.CLASS_SIGNAL]["trunk_width_mil"] == pytest.approx(6.0)
    assert nc[L.CLASS_DIFF]["trunk_width_mil"] == pytest.approx(5.0)
    assert nc[L.CLASS_GND]["trunk_width_mil"] == pytest.approx(12.0)


def test_width_is_length_weighted_not_segment_counted():
    # 同一档宽度里混一条很短的 21 mil 线 (落在 20 mil 档的 +10% 容差内):
    # 加权平均应几乎不受影响; 按条数平均则会是 20.5.
    segs = [
        _seg("VCC_3V3", 0, 0, 0, 1000, 0, 20),
        _seg("VCC_3V3", 0, 1000, 0, 1010, 0, 21),
    ]
    b = _board("S", segs)
    rules = L.learn_rules([b])                      # 单板, 不混入别的板的样本
    w = rules["netclass"][L.CLASS_POWER]["trunk_width_mil"]
    assert w == pytest.approx((20 * 1000 + 21 * 10) / 1010, abs=1e-3)
    assert w < 20.5                                  # 明显不是按条数平均
    # 超出 +10% 容差的更宽短段是独立一档, 但线长占比不到 TRUNK_MIN_SHARE,
    # 所以不算干线档; 它比干线档更宽, 按规则并入 trunk (不单独细分).
    segs2 = [
        _seg("VCC_3V3", 0, 0, 0, 1000, 0, 20),
        _seg("VCC_3V3", 0, 1000, 0, 1010, 0, 30),
    ]
    roles = L.assign_net_roles("VCC_3V3", segs2, [])
    assert len(roles.levels) == 2
    assert roles.trunk_level["min_width"] == pytest.approx(20.0)
    assert roles.roles == [L.ROLE_TRUNK, L.ROLE_TRUNK]
    # 干线档下界以下的才算支线
    segs3 = segs2 + [_seg("VCC_3V3", 0, 0, 0, 0, 300, 10)]
    roles3 = L.assign_net_roles("VCC_3V3", segs3, [])
    assert roles3.roles == [L.ROLE_TRUNK, L.ROLE_TRUNK, L.ROLE_BRANCH]


# ---------------------------------------------------------------------------
# 层方向
# ---------------------------------------------------------------------------
def test_layer_direction_set_when_dominant_and_strong():
    segs = [_seg("SPI_CLK", 0, 0, i * 10, 1000, i * 10, 6) for i in range(10)]
    segs += [_seg("SPI_MOSI", 0, 0, 0, 0, 100, 6)]   # 一条竖线, 远不到 35%
    b = _board("S", segs)
    st = L.layer_direction_stats(b)["TopLayer"]
    assert st["dominant_raw"] == "H"
    assert st["share_total"] > 0.9
    rules = L.learn_rules([b])
    top = rules["layer_prefs"]["TopLayer"]
    assert top["direction"] == "H"
    assert top["strength"] == pytest.approx(top["share"])
    assert top["share"] >= L.DIRECTION_MIN_SHARE


def test_layer_direction_unset_below_threshold():
    # 该层 H 占 60% < 0.65 -> 不设方向. 单板学习, 避免别的板把同名层合并进来.
    segs = [
        _seg("SPI_CLK", 0, 0, 0, 600, 0, 6),        # 600 mil H
        _seg("SPI_CLK", 0, 700, 0, 700, 400, 6),    # 400 mil V
    ]
    b = _board("S", segs)
    rules = L.learn_rules([b])
    top = rules["layer_prefs"]["TopLayer"]
    assert top["share_total"] == pytest.approx(0.6, abs=1e-3)
    assert top["direction"] is None
    assert top["strength"] == 0.0
    assert top["dominant_raw"] == "H"
    assert top["alt_direction_if_other_basis"] is None


def test_share_basis_changes_whether_direction_is_set():
    # H 500 / V 100 / D 400: total 口径 0.50 (不设方向), hv_only 口径 0.8333 (设 H)
    segs = [
        _seg("SPI_CLK", 0, 0, 0, 500, 0, 6),
        _seg("SPI_CLK", 0, 600, 0, 600, 100, 6),
        _seg("SPI_CLK", 0, 700, 0, 1100, 400, 6),
    ]
    b = _board("S", segs)
    total_rules = L.learn_rules([b], share_basis=L.SHARE_BASIS_TOTAL)
    hv_rules = L.learn_rules([b], share_basis=L.SHARE_BASIS_HV_ONLY)
    assert total_rules["layer_prefs"]["TopLayer"]["direction"] is None
    assert total_rules["layer_prefs"]["TopLayer"]["alt_direction_if_other_basis"] == "H"
    assert hv_rules["layer_prefs"]["TopLayer"]["direction"] == "H"
    assert hv_rules["layer_prefs"]["TopLayer"]["share"] == pytest.approx(0.8333, abs=1e-3)


# ---------------------------------------------------------------------------
# 防泄题 / 输出
# ---------------------------------------------------------------------------
def test_rules_json_contains_no_net_names():
    b = _synthetic_board()
    rules = L.learn_rules([b, _synthetic_board("S2")])
    blob = json.dumps(rules, ensure_ascii=False)
    for net in ("VCC_3V3", "SPI_CLK", "SPI_MOSI", "USB_DP", "USB_DN", "GND"):
        assert net not in blob


def test_leave_one_out_writes_distinct_files(tmp_path: Path):
    boards = [_synthetic_board(n) for n in ("S1", "S2", "S3")]
    results = L.run_leave_one_out(boards, tmp_path)
    for n in ("S1", "S2", "S3"):
        assert (tmp_path / f"rules_loo_holdout_{n}.json").exists()
    upper = tmp_path / "rules_all_boards_UPPER_BOUND.json"
    assert upper.exists()
    assert "UPPER_BOUND" in upper.name
    assert (tmp_path / "validation_summary.json").exists()
    assert (tmp_path / "validation_summary.md").exists()
    # 每个留出板学的都是「其余板」, 同板版本才是全学
    held = json.loads((tmp_path / "rules_loo_holdout_S1.json").read_text(encoding="utf-8"))
    assert set(held["learned_from_boards"]) == {"S2", "S3"}
    assert held["held_out_board"] == "S1"
    allr = json.loads(upper.read_text(encoding="utf-8"))
    assert set(allr["learned_from_boards"]) == {"S1", "S2", "S3"}
    assert allr["held_out_board"] is None
    assert set(results["folds"]) == {"S1", "S2", "S3"}


def test_evaluate_coverage_hits_when_rule_matches():
    b = _synthetic_board()
    rules = L.learn_rules([b, _synthetic_board("S2")])
    ev = L.evaluate(rules, b)
    # 类别规则与本板一致 -> 整板覆盖率应为 1.0
    assert ev["coverage_overall"]["within_10pct"] == pytest.approx(1.0)
    assert ev["coverage_overall"]["within_20pct"] == pytest.approx(1.0)


def test_evaluate_coverage_misses_when_rule_off():
    b = _synthetic_board()
    rules = L.learn_rules([b, _synthetic_board("S2")])
    # 把信号规则改成 12 mil: 信号 6 mil 线应全部落在 ±10%/±20% 之外
    rules["netclass"][L.CLASS_SIGNAL]["trunk_width_mil"] = 12.0
    rules["netclass"][L.CLASS_SIGNAL]["branch_width_mil"] = 12.0
    ev = L.evaluate(rules, b)
    sig = ev["coverage_by_class"][L.CLASS_SIGNAL]["trunk"]
    assert sig["within_20pct"] == pytest.approx(0.0)
    assert ev["coverage_overall"]["within_10pct"] < 1.0


def test_layer_direction_mismatch_detected():
    train = _board("T", [_seg("SPI_CLK", 0, 0, 0, 1000, 0, 6)])       # H
    test = _board("U", [_seg("SPI_CLK", 0, 0, 0, 0, 1000, 6)])       # V
    rules = L.learn_rules([train, _synthetic_board("S2")])
    ev = L.evaluate(rules, test)
    row = ev["layer_direction"]["TopLayer"]
    assert row["learned_direction"] == "H"
    assert row["author_dominant_raw"] == "V"
    assert row["status"] == "mismatch"
    assert ev["layer_direction_summary"]["layers_matching_author"] == 0


def test_layer_direction_consistent_when_both_unset():
    segs = [
        _seg("SPI_CLK", 0, 0, 0, 600, 0, 6),
        _seg("SPI_CLK", 0, 700, 0, 700, 400, 6),
    ]
    rules = L.learn_rules([_board("T", segs)])
    ev = L.evaluate(rules, _board("U", segs))
    assert ev["layer_direction"]["TopLayer"]["status"] == "consistent_both_unset"
    assert ev["layer_direction_summary"]["layers_with_learned_direction"] == 0


# ---------------------------------------------------------------------------
# 真实板加载 (只读; 数据不存在时跳过)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["M1", "M2", "M3", "M4"])
def test_load_real_board_readonly(name):
    path = Path(ROOT) / L.DEFAULT_BOARDS[name]
    if not path.exists():
        pytest.skip("board snapshot not present")
    b = L.load_board(path, name)
    assert b.board == name
    assert len(b.segs) > 0
    assert all(s.width > 0 and s.length > 0 for s in b.segs)
    assert all(0.0 <= s.angle_deg <= 90.0 for s in b.segs)
