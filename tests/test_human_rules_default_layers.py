"""包 B · 默认层方向 与 同板模式层方向 的单元测试.

纯 CPU / 小规模 / 不读真实板 / 不 import cupy / 不布线, 几秒内跑完.

覆盖:
  * 默认层方向: 按叠层奇偶交替横竖, 顶层和底层不设 (2 / 4 / 6 / 8 层板)
  * 同板模式: 层方向不看占比, 每层只在 H/V 里取较大者, 45° 段不参与,
    顶层和底层也照设; 线宽是同板学到的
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


def _seg(net, layer, num_layers, x0, y0, x1, y1, width=6.0):
    chord = math.hypot(x1 - x0, y1 - y0)
    return L.Seg(
        net=net, layer_index=layer, layer_name=L.layer_name(layer, num_layers),
        width=float(width), length=chord, p0=(x0, y0), p1=(x1, y1),
        angle_deg=math.degrees(math.atan2(abs(y1 - y0), abs(x1 - x0))),
    )


def _board(name, segs, num_layers=4, min_width=4.0):
    return L.BoardCopper(
        board=name, source_path=f"<synthetic:{name}>", num_layers=num_layers,
        segs=list(segs), pads=[], warnings=[],
        min_width_mil=min_width, rules={"trackWidthMinMil": min_width},
    )


def _stack(n):
    return [L.layer_name(i, n) for i in range(n)]


# ---------------------------------------------------------------------------
# 默认层方向: 奇偶交替 + 顶层底层不设
# ---------------------------------------------------------------------------
def test_default_direction_two_layer_board_has_no_inner():
    got = L.default_layer_directions(["TopLayer", "BottomLayer"])
    assert got == {"TopLayer": None, "BottomLayer": None}


def test_default_direction_four_layer_board():
    got = L.default_layer_directions(_stack(4))
    assert got == {"TopLayer": None, "Inner1": "H", "Inner2": "V", "BottomLayer": None}


def test_default_direction_eight_layer_board():
    got = L.default_layer_directions(_stack(8))
    assert got == {
        "TopLayer": None,
        "Inner1": "H", "Inner2": "V", "Inner3": "H", "Inner4": "V",
        "Inner5": "H", "Inner6": "V",
        "BottomLayer": None,
    }


def test_default_direction_top_and_bottom_never_set():
    for n in (2, 4, 6, 8, 10):
        names = _stack(n)
        got = L.default_layer_directions(names)
        assert got[names[0]] is None
        assert got[names[-1]] is None


def test_default_direction_inner_layers_alternate():
    for n in (4, 6, 8, 10):
        names = _stack(n)
        got = L.default_layer_directions(names)
        inner = [got[x] for x in names[1:-1]]
        assert all(d in ("H", "V") for d in inner)
        for a, b in zip(inner, inner[1:]):
            assert a != b, f"相邻内层方向应交替: {inner}"


def test_default_direction_first_inner_is_horizontal():
    got = L.default_layer_directions(_stack(6))
    assert got["Inner1"] == "H"


def test_default_direction_empty_and_single():
    assert L.default_layer_directions([]) == {}
    assert L.default_layer_directions(["TopLayer"]) == {"TopLayer": None}


def test_default_direction_is_pure():
    names = _stack(4)
    before = list(names)
    L.default_layer_directions(names)
    assert names == before


# ---------------------------------------------------------------------------
# 同板模式: 层方向不看占比, 只在 H/V 里取较大者, 顶层底层也设
# ---------------------------------------------------------------------------
def _same_board_board():
    """4 层小板: 顶层横 60 / 竖 40 (total 占比 0.6, 低于 0.65 门槛);
    Inner1 竖线比横线长; Inner2 45° 斜线占多数; 底层只有横线."""
    segs = [
        # TopLayer: H 600, V 400 -> total 占比 0.6 < 0.65, 但同板模式仍应设 H
        _seg("A", 0, 4, 0, 0, 600, 0),
        _seg("B", 0, 4, 0, 10, 0, 410),
        # Inner1: V 800 > H 200 -> V
        _seg("C", 1, 4, 0, 0, 0, 800),
        _seg("D", 1, 4, 10, 0, 210, 0),
        # Inner2: 45° 斜线 1000 (D), H 100, V 100 -> 斜线不参与, H 靠 >= 取 H
        _seg("E", 2, 4, 0, 0, 707.1, 707.1),
        _seg("F", 2, 4, 0, 20, 100, 20),
        _seg("G", 2, 4, 20, 0, 20, 100),
        # BottomLayer: 只有 H
        _seg("H", 3, 4, 0, 0, 300, 0),
    ]
    return _board("S1", segs, num_layers=4)


def test_same_board_sets_direction_below_share_gate():
    rules = L.learn_same_board_rules(_same_board_board())
    assert rules["layer_prefs"]["TopLayer"]["direction"] == "H"
    assert rules["layer_prefs"]["TopLayer"]["share_total"] < L.DIRECTION_MIN_SHARE
    assert rules["layer_prefs"]["TopLayer"]["strength"] > 0.0


def test_same_board_takes_larger_of_h_and_v():
    rules = L.learn_same_board_rules(_same_board_board())
    assert rules["layer_prefs"]["Inner1"]["direction"] == "V"


def test_same_board_diagonal_segments_do_not_count():
    """Inner2 的 D 线长最多, 但同板模式只在 H/V 里取较大者."""
    rules = L.learn_same_board_rules(_same_board_board())
    lp = rules["layer_prefs"]["Inner2"]
    assert lp["d_mil"] > lp["h_mil"] and lp["d_mil"] > lp["v_mil"]
    assert lp["direction"] in ("H", "V")
    assert lp["direction"] == "H"          # h_mil >= v_mil
    assert lp["share"] == lp["share_hv_only"]


def test_same_board_top_and_bottom_are_set_too():
    rules = L.learn_same_board_rules(_same_board_board())
    assert rules["layer_prefs"]["TopLayer"]["direction"] is not None
    assert rules["layer_prefs"]["BottomLayer"]["direction"] == "H"


def test_same_board_flags_and_basis():
    rules = L.learn_same_board_rules(_same_board_board())
    assert rules["same_board"] is True
    assert rules["direction_basis"] == L.SAME_BOARD_DIRECTION_BASIS
    assert rules["learned_from_boards"] == ["S1"]
    assert rules["held_out_board"] is None


def test_same_board_widths_come_from_this_board():
    """同板模式的线宽口径与默认模式一致: 同一个 learn_rules, 只换层方向."""
    b = _same_board_board()
    rules = L.learn_same_board_rules(b)
    ref = L.learn_rules([b], share_basis=L.SHARE_BASIS_HV_ONLY)
    assert rules["width_tiers"] == ref["width_tiers"]
    assert rules["netclass"] == ref["netclass"]
    # 层方向部分确实不同 (默认模式门槛不过, 顶层不设)
    assert ref["layer_prefs"]["TopLayer"]["direction"] is None
    assert rules["layer_prefs"]["TopLayer"]["direction"] == "H"


def test_same_board_layer_without_hv_has_no_direction():
    """整层只有 45° 斜线时 H+V 为 0, 不设方向 (不硬编).

    注意 EasyEDA 层 id 映射 (load_board 用 layer_index_map):
    id 1 -> TopLayer, id 2 -> BottomLayer, id 15 -> Inner1, id 16 -> Inner2.
    早先版本把 id 1 当成 Inner1, 结果两层其实都落在 TopLayer/BottomLayer,
    layer_prefs 里根本没有 Inner1/Inner2 键而抛 KeyError; 这里改用正确 id.
    layer_prefs 只列有铜皮的层, 因此 Inner1 (只有 45°) 会设 None;
    Inner2 无铜皮 -> 不出现在 layer_prefs (API 约定), 用 .get 断言而非 [].
    """
    segs = [_seg("A", 1, 4, 0, 0, 500, 500),   # id 15 = Inner1, 纯 45° 斜线
            _seg("B", 0, 4, 0, 0, 100, 0),     # TopLayer, 横线
            _seg("C", 3, 4, 0, 0, 100, 0)]     # BottomLayer, 横线
    rules = L.learn_same_board_rules(_board("S2", segs, num_layers=4))
    lp = rules["layer_prefs"]
    assert lp["Inner1"]["direction"] is None
    assert lp["Inner1"]["d_mil"] > 0 and lp["Inner1"]["h_mil"] == 0
    # 无铜皮层不进 layer_prefs (这一层没有观测, 不硬编方向)
    assert lp.get("Inner2") is None


def test_same_board_json_has_no_net_names():
    rules = L.learn_same_board_rules(_same_board_board())
    blob = json.dumps(rules, ensure_ascii=False)
    for net in ("SPI_CLK", "USB_DP", "VCC_3V3", "GND"):
        assert net not in blob


def test_same_board_rules_are_json_serialisable():
    rules = L.learn_same_board_rules(_same_board_board())
    json.loads(json.dumps(rules, ensure_ascii=False))


def test_run_same_board_writes_one_file_per_board(tmp_path):
    """用一块合成板走一遍 run_same_board 的写盘路径 (不读真实板)."""
    spec = tmp_path / "s1_board.json"
    n_layers = 4
    # EasyEDA 层 id (load_board 用 layer_index_map): 1=TopLayer, 15=Inner1,
    # 16=Inner2, 2=BottomLayer. 早先误把 id 1 当内层, 方向落到了 TopLayer.
    lines = [
        # TopLayer (id 1): 横线占多数 -> H (同板模式顶层也照设)
        {"layer": 1, "net": "VCC_3V3", "startX": 0, "startY": 0, "endX": 800,
         "endY": 0, "lineWidth": 20},
        {"layer": 1, "net": "SPI_CLK", "startX": 0, "startY": 50, "endX": 600,
         "endY": 50, "lineWidth": 6},
        # Inner1 (id 15): 竖线占多数 -> V
        {"layer": 15, "net": "GND", "startX": 0, "startY": 0, "endX": 0,
         "endY": 400, "lineWidth": 12},
    ]
    spec.write_text(json.dumps({
        "copperLayers": n_layers,
        "rules": {"trackWidthMinMil": 4.0},
        "copper": {"lines": lines, "arcs": []},
        "components": [],
    }), encoding="utf-8")
    res = L.run_same_board([str(spec)], tmp_path / "out")
    name = spec.stem.split("_")[0].upper()
    assert name in res["boards"]
    out = Path(res["boards"][name]["rules_path"])
    assert out.exists()
    rules = json.loads(out.read_text(encoding="utf-8"))
    assert rules["same_board"] is True
    assert rules["layer_prefs"]["TopLayer"]["direction"] == "H"
    assert rules["layer_prefs"]["Inner1"]["direction"] == "V"
    assert (tmp_path / "out" / "same_board_summary.json").exists()
