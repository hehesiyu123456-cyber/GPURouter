"""包 B（GPUROUTER_HR_ORDER）去耦识别与差分配对的纯 CPU 测试。

不 import gpurouter 包（那会连带 import cupy / GPU 上下文）；按文件路径直接
加载 gpurouter/engine/human_order.py。只跑本文件，不碰显卡。
"""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

MOD_PATH = Path(__file__).resolve().parents[1] / "gpurouter" / "engine" / "human_order.py"


def _load():
    spec = importlib.util.spec_from_file_location("human_order_under_test", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ho = _load()


# ---------------------------------------------------------------------------
# 小任务表：2 个芯片 (U1/U2)、4 个电容 (C1/C2/C3/C5)、1 个电阻 (R1)
# ---------------------------------------------------------------------------
PADS = [
    # pad_id, component, net, x, y
    (0, "U1", "VCC", 100.0, 100.0),
    (1, "U1", "GND", 100.0, 200.0),
    (2, "U1", "USB_DP", 300.0, 100.0),
    (3, "U1", "USB_DM", 300.0, 110.0),
    (4, "U1", "SIGA", 300.0, 200.0),
    (5, "U2", "VCC", 500.0, 100.0),
    (6, "U2", "USB_DP", 600.0, 100.0),
    (7, "U2", "USB_DM", 600.0, 110.0),
    (8, "U2", "SIGA", 600.0, 200.0),
    (9, "U2", "SIGB", 600.0, 300.0),
    (10, "U2", "GND", 500.0, 300.0),   # 通孔电源脚，落在 GND 平面上
    (11, "C1", "VCC", 150.0, 100.0),
    (12, "C1", "GND", 150.0, 150.0),
    (13, "C2", "VCC", 450.0, 100.0),
    (14, "C2", "GND", 450.0, 150.0),
    (15, "C5", "VCC", 140.0, 100.0),
    (16, "C3", "USB_DP", 350.0, 100.0),  # 差分线上的串联耦合电容
    (17, "C3", "USB_DM", 350.0, 110.0),
    (18, "R1", "SIGA", 400.0, 200.0),
    (19, "R1", "SIGB", 400.0, 300.0),
]

# (net, pad_a, pad_b) —— conn_id 就是下标
TASKS = [
    ("VCC", 0, 11),      # 0  C1 -> U1 电源脚            去耦 / pin
    ("VCC", 15, 0),      # 1  C5 -> U1 电源脚（最近）     去耦 / pin
    ("VCC", 15, 5),      # 2  C5 -> U2 电源脚（不是最近） 不是去耦
    ("VCC", 13, 5),      # 3  C2 -> U2 电源脚            去耦 / pin
    ("VCC", 11, 13),     # 4  电容对电容                 不是去耦
    ("GND", 12, 1),      # 5  C1 -> U1 地脚              去耦 / pin
    ("GND", 14, 10),     # 6  C2 -> 平面上的 U2 地脚      去耦 / plane_via
    ("USB_DP", 2, 16),   # 7  差分 P（耦合电容前）
    ("USB_DP", 16, 6),   # 8  差分 P（耦合电容后）
    ("USB_DM", 3, 17),   # 9  差分 N
    ("USB_DM", 17, 7),   # 10 差分 N
    ("SIGA", 4, 18),     # 11 普通信号
    ("SIGA", 18, 8),     # 12
    ("SIGB", 9, 19),     # 13
    ("VCC", 0, 5),       # 14 电源干线
    ("GND", 1, 10),      # 15 地干线
]

PLANE_PAD_IDS = {10}

PER_NET = {
    "VCC": SimpleNamespace(role="power", diff_partner=""),
    "GND": SimpleNamespace(role="ground", diff_partner=""),
    "USB_DP": SimpleNamespace(role="diff_pair", diff_partner="USB_DM"),
    "USB_DM": SimpleNamespace(role="diff_pair", diff_partner="USB_DP"),
    "SIGA": SimpleNamespace(role="signal", diff_partner=""),
    "SIGB": SimpleNamespace(role="signal", diff_partner=""),
}


def make_pads(order=None):
    rows = list(PADS)
    if order is not None:
        rows = [rows[i] for i in order]
    return {
        pid: SimpleNamespace(pad_id=pid, component=comp, net=net, x=x, y=y)
        for pid, comp, net, x, y in rows
    }


def make_tasks(order=None):
    rows = list(enumerate(TASKS))
    if order is not None:
        rows = [rows[i] for i in order]
    out = []
    for cid, (net, a, b) in rows:
        pa = PADS[a]
        pb = PADS[b]
        span = ((pa[3] - pb[3]) ** 2 + (pa[4] - pb[4]) ** 2) ** 0.5
        out.append(SimpleNamespace(
            conn_id=cid, net=net, pad_a=a, pad_b=b, priority=50, span_mil=span,
        ))
    return out


def shuffled(n, seed=7):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return idx


# ---------------------------------------------------------------------------
# 去耦识别
# ---------------------------------------------------------------------------
def test_decoupling_basic_hits_and_kinds():
    dec = ho.find_decoupling(
        make_tasks(), make_pads(), net_roles=PER_NET, plane_pad_ids=PLANE_PAD_IDS,
    )
    assert set(dec) == {0, 1, 3, 5, 6}
    assert dec[0]["kind"] == "pin"
    assert dec[5]["kind"] == "pin"
    assert dec[6]["kind"] == "plane_via"
    assert dec[6]["target_pad"] == 10
    assert dec[0]["cap_pad"] == 11
    assert dec[0]["net"] == "VCC"
    assert dec[0]["span_mil"] == pytest.approx(50.0)


def test_decoupling_rejects_non_nearest_cap_to_chip():
    # 任务 2：C5 -> U2 电源脚，但同网最近的芯片脚是 U1.1（40 mil < 360 mil）
    dec = ho.find_decoupling(
        make_tasks(), make_pads(), net_roles=PER_NET, plane_pad_ids=PLANE_PAD_IDS,
    )
    assert 2 not in dec
    loose = ho.find_decoupling(
        make_tasks(), make_pads(), net_roles=PER_NET, plane_pad_ids=PLANE_PAD_IDS,
        require_nearest=False,
    )
    assert 2 in loose and loose[2]["kind"] == "pin"


def test_decoupling_rejects_cap_to_cap_and_trunks():
    dec = ho.find_decoupling(
        make_tasks(), make_pads(), net_roles=PER_NET, plane_pad_ids=PLANE_PAD_IDS,
    )
    for cid in (4, 14, 15):          # 电容对电容 / 电源干线 / 地干线
        assert cid not in dec


def test_decoupling_power_only_excludes_series_caps_on_diff_nets():
    # 任务 7：C3 串联耦合电容 -> U1，role 是 diff_pair，不是电源网
    strict = ho.find_decoupling(
        make_tasks(), make_pads(), net_roles=PER_NET, plane_pad_ids=PLANE_PAD_IDS,
    )
    assert 7 not in strict
    loose = ho.find_decoupling(
        make_tasks(), make_pads(), net_roles=PER_NET, plane_pad_ids=PLANE_PAD_IDS,
        power_only=False,
    )
    assert 7 in loose and loose[7]["kind"] == "pin"
    # 不给 net_roles 时不做 role 过滤
    no_roles = ho.find_decoupling(
        make_tasks(), make_pads(), plane_pad_ids=PLANE_PAD_IDS,
    )
    assert 7 in no_roles


def test_decoupling_plane_via_by_proximity():
    # 另一端不在 plane_pad_ids 里，但坐标上有同网平面过孔 -> plane_via
    plane_vias = [SimpleNamespace(net="GND", x=500.0, y=300.0)]
    dec = ho.find_decoupling(
        make_tasks(), make_pads(), net_roles=PER_NET, plane_pad_ids=set(),
        plane_vias=plane_vias, plane_via_tol_mil=1.0,
    )
    assert dec[6]["kind"] == "plane_via"
    # 过孔挪远（> tol）就不再算平面。任务 6 的另一端仍是 U2 的地脚，所以回落成 pin，
    # 而不是消失（上一版这里写成 `6 not in far`，是测试写错了）。
    far = ho.find_decoupling(
        make_tasks(), make_pads(), net_roles=PER_NET, plane_pad_ids=set(),
        plane_vias=[SimpleNamespace(net="GND", x=520.0, y=300.0)],
        plane_via_tol_mil=1.0,
    )
    assert far[6]["kind"] == "pin"
    # 另一端换成磁珠 L1 的焊盘（既不是芯片脚，也不在 plane_pad_ids 里），并且去掉地干线
    # 让它没有别的路可走：附近有同网平面过孔才算 plane_via，挪远了就一条都不认。
    bead_pads = make_pads()
    bead_pads[10] = SimpleNamespace(pad_id=10, component="L1", net="GND", x=500.0, y=300.0)
    tasks = [t for t in make_tasks() if t.conn_id != 15]
    near = ho.find_decoupling(
        tasks, bead_pads, net_roles=PER_NET, plane_pad_ids=set(),
        plane_vias=[SimpleNamespace(net="GND", x=500.0, y=300.0)],
        plane_via_tol_mil=1.0,
    )
    assert near[6]["kind"] == "plane_via"
    far = ho.find_decoupling(
        tasks, bead_pads, net_roles=PER_NET, plane_pad_ids=set(),
        plane_vias=[SimpleNamespace(net="GND", x=520.0, y=300.0)],
        plane_via_tol_mil=1.0,
    )
    assert 6 not in far


def test_decoupling_max_span_filter():
    dec = ho.find_decoupling(
        make_tasks(), make_pads(), net_roles=PER_NET, plane_pad_ids=PLANE_PAD_IDS,
        max_span_mil=100.0,
    )
    assert set(dec) == {0, 1, 3, 5}      # 任务 6 跨 158 mil，被滤掉


def test_decoupling_independent_of_input_order():
    a = ho.find_decoupling(make_tasks(), make_pads(), net_roles=PER_NET,
                          plane_pad_ids=PLANE_PAD_IDS)
    b = ho.find_decoupling(make_tasks(shuffled(len(TASKS), 3)),
                          make_pads(shuffled(len(PADS), 5)),
                          net_roles=PER_NET, plane_pad_ids=PLANE_PAD_IDS)
    assert list(a) == list(b) == sorted(a)
    assert a == b


# ---------------------------------------------------------------------------
# 差分配对
# ---------------------------------------------------------------------------
def test_diff_pairs_from_constraints_partner():
    pairs = ho.find_diff_pairs(make_tasks(), per_net=PER_NET, pads=make_pads())
    assert pairs == [(7, 9), (8, 10)]


def test_diff_pairs_p_always_first():
    pairs = ho.find_diff_pairs(make_tasks(), per_net=PER_NET, pads=make_pads())
    tasks = {t.conn_id: t for t in make_tasks()}
    for p, n in pairs:
        assert tasks[p].net == "USB_DP"
        assert tasks[n].net == "USB_DM"


def test_diff_pairs_name_fallback_matches_human_diff():
    # 没有 per_net 时回退到 human_diff 的名字规则：USB_DP/USB_DM 不以 P/N 结尾，
    # human_diff 也配不出来 -> 空；CLK_P/CLK_N 可以配出来。
    assert ho.find_diff_pairs(make_tasks(), per_net=None, pads=make_pads()) == []
    tasks = [
        SimpleNamespace(conn_id=0, net="CLK_P", pad_a=0, pad_b=1, span_mil=10.0),
        SimpleNamespace(conn_id=1, net="CLK_N", pad_a=2, pad_b=3, span_mil=10.0),
        SimpleNamespace(conn_id=2, net="RST_N", pad_a=4, pad_b=5, span_mil=10.0),
    ]
    assert ho.find_diff_pairs(tasks, per_net=None) == [(0, 1)]
    assert ho.diff_pair_nets(["CLK_P", "CLK_N", "RST_N"]) == [("CLK_P", "CLK_N")]


def test_diff_pairs_ambiguous_polarity():
    # 分不出极性的名字（长度不同、结尾也不是 P/N）默认取字典序小的当 P
    per_net = {
        "FOO_A": SimpleNamespace(role="diff_pair", diff_partner="FOO_LONG_B"),
        "FOO_LONG_B": SimpleNamespace(role="diff_pair", diff_partner="FOO_A"),
    }
    tasks = [
        SimpleNamespace(conn_id=0, net="FOO_A", pad_a=0, pad_b=1, span_mil=5.0),
        SimpleNamespace(conn_id=1, net="FOO_LONG_B", pad_a=2, pad_b=3, span_mil=5.0),
    ]
    assert ho.find_diff_pairs(tasks, per_net=per_net) == [(0, 1)]
    assert ho.find_diff_pairs(tasks, per_net=per_net, ambiguous="skip") == []


def test_diff_pairs_independent_of_input_order():
    a = ho.find_diff_pairs(make_tasks(), per_net=PER_NET, pads=make_pads())
    b = ho.find_diff_pairs(make_tasks(shuffled(len(TASKS), 11)),
                           per_net=PER_NET, pads=make_pads(shuffled(len(PADS), 13)))
    assert a == b


def test_categorise_nets_mirrors_human_common():
    cats = ho.categorise_nets(["VCC", "GND", "CLK_P", "CLK_N", "SIGA"])
    assert cats["GND"] == "gnd"
    assert cats["VCC"] == "power"
    assert cats["CLK_P"] == "differential"
    assert cats["CLK_N"] == "differential"
    assert cats["SIGA"] == "signal"


# ---------------------------------------------------------------------------
# B2 去耦直连走廊场原型（2026-12-22，纯函数）
# ---------------------------------------------------------------------------
def test_decap_corridor_field_covers_the_straight_segment():
    import numpy as np
    f = ho.decap_corridor_field((10.0, 10.0), (90.0, 10.0), 2.0, layers=(0, 1),
                                half_width_mil=4.0, origin=(0.0, 0.0), bounds=(100, 100))
    assert set(f) == {"ring", "mult_ring", "mult_other"}
    assert f["mult_ring"] == ho.CORRIDOR_MULT < 1.0 and f["mult_other"] == 1.0
    assert sorted(f["ring"]) == [0, 1]
    ys, xs = f["ring"][0]
    px = xs * 2.0
    py = ys * 2.0
    # every cell is within half_width of the segment, and every grid cell on it is present
    assert np.all(np.abs(py - 10.0) <= 4.0 + 1e-6)
    assert np.all((px >= 10.0 - 4.0 - 1e-6) & (px <= 90.0 + 4.0 + 1e-6))
    # the centre row (y=10) spans x=10..90 in 2 mil steps
    row = set(px[np.isclose(py, 10.0)].tolist())
    assert {10.0, 50.0, 90.0} <= row
    # cells far from the segment are not in the corridor
    assert not np.any((np.abs(py - 10.0) > 4.0 + 1e-6))


def test_decap_corridor_field_zero_length_and_bounds():
    f = ho.decap_corridor_field((20.0, 20.0), (20.0, 20.0), 2.0, half_width_mil=3.0,
                                origin=(0.0, 0.0), bounds=(50, 50))
    ys, xs = f["ring"][0]
    assert len(ys) > 0 and ys.min() >= 0 and ys.max() < 50 and xs.min() >= 0 and xs.max() < 50
    # a corridor entirely outside the bounds is empty
    g = ho.decap_corridor_field((200.0, 200.0), (220.0, 200.0), 2.0, half_width_mil=3.0,
                                origin=(0.0, 0.0), bounds=(50, 50))
    assert g["ring"] == {}
