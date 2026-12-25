"""包 B（GPUROUTER_HR_ORDER）顺序预阶段、入口开关、串联回路、环形场的纯 CPU 测试。

不 import gpurouter 包（那会连带 import cupy / GPU 上下文）；按文件路径直接
加载 gpurouter/engine/human_order.py。只跑本文件，不碰显卡，几秒内跑完。
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

MOD_PATH = Path(__file__).resolve().parents[1] / "gpurouter" / "engine" / "human_order.py"


def _load(name="human_order_under_test_prestage"):
    spec = importlib.util.spec_from_file_location(name, MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ho = _load()


# ---------------------------------------------------------------------------
# 小任务表：2 个芯片 (U1/U2)、4 个电容 (C1/C2/C3/C5)、1 个电阻 (R1)
# （和 test_human_order_decoupling_20261218.py 同一张板）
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
    ("VCC", 15, 0),      # 1  C5 -> U1 电源脚            去耦 / pin
    ("VCC", 15, 5),      # 2  C5 -> U2 电源脚（不是最近） 其余
    ("VCC", 13, 5),      # 3  C2 -> U2 电源脚            去耦 / pin
    ("VCC", 11, 13),     # 4  电容对电容                 其余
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


def board(pad_rows, task_rows, priority=50):
    """``pad_rows``: (pad_id, component, net, x, y)；``task_rows``: (net, pad_a, pad_b)。"""
    pads = {
        pid: SimpleNamespace(pad_id=pid, component=comp, net=net, x=x, y=y)
        for pid, comp, net, x, y in pad_rows
    }
    tasks = []
    for cid, (net, a, b) in enumerate(task_rows):
        pa, pb = pads[a], pads[b]
        tasks.append(SimpleNamespace(
            conn_id=cid, net=net, pad_a=a, pad_b=b, priority=priority,
            span_mil=math.hypot(pa.x - pb.x, pa.y - pb.y),
        ))
    return tasks, pads


def shuffled(items, seed):
    """打乱次序：给列表、映射（按键）都可以。"""
    items = list(items)
    random.Random(seed).shuffle(items)
    return items


def make_tasks(order=None):
    """conn_id 固定等于在 TASKS 里的下标；``order`` 只打乱列表次序，不重新编号。"""
    tasks, _pads = board(PADS, TASKS)
    return tasks if order is None else [tasks[i] for i in order]


def make_pads(order=None):
    rows = PADS if order is None else [PADS[i] for i in order]
    return board(rows, [])[1]


def identify(tasks=None, pads=None, roles=None):
    tasks = make_tasks() if tasks is None else tasks
    pads = make_pads() if pads is None else pads
    dec = ho.find_decoupling(tasks, pads, net_roles=PER_NET if roles is None else roles,
                             plane_pad_ids=PLANE_PAD_IDS)
    pairs = ho.find_diff_pairs(tasks, per_net=PER_NET if roles is None else roles, pads=pads)
    return dec, pairs


def engine_key(tasks):
    """pathfinder.py 首轮 dirty_ids 的排序键（原样照抄）。"""
    return lambda cid: (-tasks[cid].priority, tasks[cid].net, tasks[cid].span_mil, cid)


DECOUPLED = {0, 1, 3, 5, 6}
PAIRS = [(7, 9), (8, 10)]
PRESTAGE = [1, 0, 3, 5, 6, 7, 9, 8, 10]          # 去耦（短回路先）→ P 紧挨 N
REST = [15, 11, 12, 13, 4, 2, 14]                # 其余网络按引擎原顺序
ENGINE_ORDER = [5, 6, 15, 11, 12, 13, 9, 10, 7, 8, 1, 0, 3, 4, 2, 14]


# ---------------------------------------------------------------------------
# 1. 三类任务的顺序和排除清单
# ---------------------------------------------------------------------------
def test_prestage_order_segments_and_exclusion():
    dec, pairs = identify()
    assert set(dec) == DECOUPLED and pairs == PAIRS
    plan = ho.prestage_plan(make_tasks(), dec, pairs)
    assert plan["prestage_order"] == PRESTAGE
    assert plan["segments"]["decoupling"] == [1, 0, 3, 5, 6]      # 短回路先布
    assert plan["segments"]["diff_pairs"] == [[7, 9], [8, 10]]    # P 紧挨着 N
    assert plan["segments"]["bus_groups"] == []                   # 没给总线组
    assert plan["counts"] == {"decoupling": 5, "diff_pairs": 2, "bus_groups": 0,
                              "prestage": 9}
    assert plan["exclude"] == frozenset(PRESTAGE)
    assert plan["exclude_ids"] == sorted(PRESTAGE)
    assert plan["p_of_n"] == {9: 7, 10: 8}
    assert plan["n_of_p"] == {7: 9, 8: 10}
    assert plan["segment_of"] == {
        1: "decoupling", 0: "decoupling", 3: "decoupling", 5: "decoupling",
        6: "decoupling", 7: "diff_p", 8: "diff_p", 9: "diff_n", 10: "diff_n",
    }
    # P 必须紧挨在 N 前面
    for p, n in plan["segments"]["diff_pairs"]:
        assert plan["prestage_order"].index(n) == plan["prestage_order"].index(p) + 1
    # 其余网络一个都不进预阶段
    assert not (set(plan["prestage_order"]) & set(REST))


def test_hook_simulation_rest_keeps_engine_order(monkeypatch):
    """照接入说明的伪代码走一遍：预阶段先串行布，剩下的保持引擎原顺序进批量。"""
    monkeypatch.setenv(ho.ENV_ORDER, "1")
    tasks = make_tasks()
    plan = ho.order_prestage(tasks, make_pads(), per_net=PER_NET, plane_pad_ids=PLANE_PAD_IDS)
    assert sorted(plan["overrides"]) == sorted(DECOUPLED)
    for cid, ov in plan["overrides"].items():                 # 去耦最高优先级
        tasks[cid].priority = max(tasks[cid].priority, ov["priority"])
    assert {tasks[c].priority for c in plan["overrides"]} == {ho.DECAP_PRIORITY}

    dirty = sorted(range(len(tasks)), key=engine_key(tasks))  # dirty_ids 初值
    prestage = plan["prestage_order"]
    rest = [c for c in dirty if c not in plan["exclude"]]
    assert prestage == PRESTAGE
    assert rest == REST
    assert sorted(prestage + rest) == list(range(len(tasks)))   # 每个任务恰好出现一次

    # _batch_eligible 挂上排除清单后的样子
    def batch_eligible(cid):
        if plan["exclude"] and cid in plan["exclude"]:
            return False
        return True

    assert [c for c in dirty if batch_eligible(c)] == rest
    # 开关关着时连优先级都不抬，引擎原顺序如下；抽掉预阶段那几个就是 REST
    plain = sorted(range(len(TASKS)), key=engine_key(TASKS_OBJ := board(PADS, TASKS)[0]))
    assert plain == ENGINE_ORDER
    assert [c for c in plain if c not in plan["exclude"]] == REST


def test_bus_segment_only_when_both_switches_on(monkeypatch):
    groups = [[11, 12], [13, 2]]
    monkeypatch.delenv(ho.ENV_BUNDLE, raising=False)

    monkeypatch.setenv(ho.ENV_ORDER, "1")          # 只开 HR_ORDER
    single = ho.order_prestage(make_tasks(), make_pads(), per_net=PER_NET,
                               plane_pad_ids=PLANE_PAD_IDS, bundle_groups=groups)
    assert single["bundle_enabled"] is False
    assert single["segments"]["bus_groups"] == []
    assert single["prestage_order"] == PRESTAGE
    assert not ({11, 12, 13, 2} & single["exclude"])     # 总线任务跟其余网络一起走批量

    monkeypatch.setenv(ho.ENV_BUNDLE, "1")         # 两个都开
    both = ho.order_prestage(make_tasks(), make_pads(), per_net=PER_NET,
                             plane_pad_ids=PLANE_PAD_IDS, bundle_groups=groups)
    assert both["bundle_enabled"] is True
    assert both["segments"]["bus_groups"] == [[11, 12], [13, 2]]
    assert both["prestage_order"] == PRESTAGE + [11, 12, 13, 2]
    assert both["counts"]["prestage"] == 13
    assert both["exclude"] == frozenset(PRESTAGE + [11, 12, 13, 2])

    monkeypatch.setenv(ho.ENV_ORDER, "0")          # 只开 HR_BUNDLE：整个预阶段不做
    assert ho.order_prestage(make_tasks(), make_pads(), per_net=PER_NET,
                             bundle_groups=groups) is None


def test_claimed_members_drop_out_of_later_segments():
    dec, pairs = identify()
    plan = ho.prestage_plan(make_tasks(), dec, pairs,
                            [[6, 7, 11, 999], [9, 12], [4, 4, 777]])
    # 6 被去耦占了、7/9 被差分占了、999/777 不在任务表里
    assert plan["segments"]["bus_groups"] == [[11], [12], [4]]
    assert plan["prestage_order"] == PRESTAGE + [11, 12, 4]

    # 差分对有一个成员被去耦占掉 -> 整对不预置
    dec2 = dict(dec)
    dec2[7] = {"kind": "pin"}
    plan2 = ho.prestage_plan(make_tasks(), dec2, pairs)
    assert plan2["segments"]["diff_pairs"] == [[8, 10]]
    assert plan2["segments"]["decoupling"] == [1, 7, 0, 3, 5, 6]
    assert 9 not in plan2["exclude"]


def test_unknown_and_duplicate_ids_are_ignored():
    plan = ho.prestage_plan(make_tasks(), {}, [(7, 9), (7, 9), (7, 999), (999, 9), (9, 9), (8, 10)],
                            [[11, 11, 404], [12]])
    assert plan["segments"]["diff_pairs"] == [[7, 9], [8, 10]]
    assert plan["segments"]["bus_groups"] == [[11], [12]]
    assert len(set(plan["prestage_order"])) == len(plan["prestage_order"]) == plan["counts"]["prestage"]


def test_decoupling_given_as_plain_ids():
    plan = ho.prestage_plan(make_tasks(), {6, 0, 3}, [])
    assert plan["segments"]["decoupling"] == [0, 3, 6]      # (span_mil, 网名, conn_id)
    assert plan["decoupling"] == {0: {}, 3: {}, 6: {}}
    assert "overrides" not in plan                           # 只有入口才附带覆盖值


PAIR_PADS = [
    (0, "U1", "A_P", 0.0, 0.0), (1, "U2", "A_P", 100.0, 0.0),
    (2, "U1", "A_N", 0.0, 10.0), (3, "U2", "A_N", 100.0, 10.0),
    (4, "U1", "B_P", 0.0, 20.0), (5, "U2", "B_P", 300.0, 20.0),
    (6, "U1", "B_N", 0.0, 30.0), (7, "U2", "B_N", 300.0, 30.0),
    (8, "U1", "C_P", 0.0, 40.0), (9, "U2", "C_P", 50.0, 40.0),
    (10, "U1", "C_N", 0.0, 50.0), (11, "U2", "C_N", 50.0, 50.0),
]
PAIR_TASKS = [("A_P", 0, 1), ("A_N", 2, 3), ("B_P", 4, 5),
              ("B_N", 6, 7), ("C_P", 8, 9), ("C_N", 10, 11)]
PAIR_PRIO = {"A_P": 90, "A_N": 90, "B_P": 95, "B_N": 95, "C_P": 90, "C_N": 90}


def pair_roles():
    return {n: SimpleNamespace(role="diff_pair",
                               diff_partner=n[:-1] + ("N" if n.endswith("P") else "P"))
            for n in PAIR_PRIO}


def test_pair_order_follows_engine_key():
    """对与对之间用引擎自己的键按 P 任务排：优先级高的先，同优先级按网名。"""
    tasks, pads = board(PAIR_PADS, PAIR_TASKS)
    for t in tasks:
        t.priority = PAIR_PRIO[t.net]
    pairs = ho.find_diff_pairs(tasks, per_net=pair_roles(), pads=pads)
    assert sorted(pairs) == [(0, 1), (2, 3), (4, 5)]
    plan = ho.prestage_plan(tasks, {}, pairs)
    assert plan["segments"]["diff_pairs"] == [[2, 3], [0, 1], [4, 5]]   # B(95)、A、C
    assert plan["prestage_order"] == [2, 3, 0, 1, 4, 5]
    # 配不上对的差分任务（N 网多出来的那根）不进预阶段
    tasks.append(SimpleNamespace(conn_id=12, net="B_N", pad_a=6, pad_b=7, priority=95, span_mil=1.0))
    pairs = ho.find_diff_pairs(tasks, per_net=pair_roles(), pads=pads)
    assert sorted(pairs) == [(0, 1), (2, 3), (4, 5)]
    assert 12 not in {c for pr in pairs for c in pr}


def test_shuffled_inputs_same_plan():
    tasks, pads = make_tasks(), make_pads()
    dec, pairs = identify(tasks, pads)
    a = ho.prestage_plan(tasks, dec, pairs, [[11, 12], [13, 2]])
    for seed in (1, 2, 3, 4, 5):
        t2 = make_tasks(shuffled(range(len(TASKS)), seed))
        p2 = make_pads(shuffled(range(len(PADS)), seed))
        roles = dict(shuffled(PER_NET.items(), seed))
        d2, pr2 = identify(t2, p2, roles)
        b = ho.prestage_plan(t2, d2, shuffled(pr2, seed), [[11, 12], [13, 2]])
        assert b == a
        assert list(d2) == list(dec) and d2 == dec
        assert sorted(pr2) == sorted(pairs)


def test_same_output_under_different_hash_seeds():
    """换 PYTHONHASHSEED 起子进程各算一遍：输出逐字节相同（不依赖 set/dict 遍历顺序）。"""
    code = (
        "import importlib.util, sys\n"
        "def load(p, n):\n"
        "    s = importlib.util.spec_from_file_location(n, p)\n"
        "    m = importlib.util.module_from_spec(s)\n"
        "    s.loader.exec_module(m)\n"
        "    return m\n"
        "t = load(sys.argv[2], 'fixture_mod')\n"
        "tasks, pads = t.make_tasks(), t.make_pads()\n"
        "dec = t.ho.find_decoupling(tasks, pads, net_roles=t.PER_NET, plane_pad_ids=t.PLANE_PAD_IDS)\n"
        "pairs = t.ho.find_diff_pairs(tasks, per_net=t.PER_NET, pads=pads)\n"
        "plan = t.ho.prestage_plan(tasks, dec, pairs, [[11, 12]])\n"
        "ov = t.ho.decoupling_overrides(dec)\n"
        "print(repr((dec, pairs, sorted(plan.items()), ov)))\n"
    )
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    outs = set()
    for seed in ("0", "1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
        run = subprocess.run(
            [sys.executable, "-c", code, str(MOD_PATH), str(Path(__file__).resolve())],
            capture_output=True, text=True, env=env, check=True, creationflags=flags,
        )
        outs.add(run.stdout.strip())
    assert len(outs) == 1


def test_polarity_is_decided_by_the_name_suffix():
    """约束表只说谁和谁成对；谁是 P 按网名定，不随表的遍历顺序变。"""
    per_net = {
        "DM_CLK_N": SimpleNamespace(role="diff_pair", diff_partner="DP_CLK_P"),
        "AUDIO_M": SimpleNamespace(role="diff_pair", diff_partner="AUDIO_P"),
        "DP_CLK_P": SimpleNamespace(role="diff_pair", diff_partner="DM_CLK_N"),
        "AUDIO_P": SimpleNamespace(role="diff_pair", diff_partner="AUDIO_M"),
        "MISO": SimpleNamespace(role="diff_pair", diff_partner="MOSI"),     # 看不出极性 -> 字典序
        "MOSI": SimpleNamespace(role="diff_pair", diff_partner="MISO"),
    }
    assert ho.diff_pair_nets(per_net, per_net) == [
        ("AUDIO_P", "AUDIO_M"), ("DP_CLK_P", "DM_CLK_N"), ("MISO", "MOSI")]
    assert ho.diff_pair_nets(per_net, per_net, ambiguous="skip") == [
        ("AUDIO_P", "AUDIO_M"), ("DP_CLK_P", "DM_CLK_N")]
    assert ho._polarity("X+", "YN") == ("X+", "YN")      # 记号混用也按结尾判
    assert ho._polarity("Y-", "X+") == ("X+", "Y-")
    assert ho._polarity("XA", "XB") is None
    assert ho._polarity("USB_DP", "USB_DM") == ("USB_DP", "USB_DM")


# ---------------------------------------------------------------------------
# 2. 开关：关着时入口返回空、不读输入；开着时不改输入
# ---------------------------------------------------------------------------
class Boom(Exception):
    pass


class Poison:
    """一被读就炸：证明入口没碰它。"""

    def _boom(self, what):
        raise Boom(what)

    def __iter__(self):
        self._boom("iterated")

    def __len__(self):
        self._boom("len()")

    def keys(self):
        self._boom("keys()")

    def get(self, *_a, **_k):
        self._boom("get()")

    def __getitem__(self, _k):
        self._boom("getitem")


@pytest.mark.parametrize("value", ["0", "", "true", "1 ", "01", "yes", " 1", "on"])
def test_entry_switch_off_returns_empty_without_reading_inputs(monkeypatch, value):
    monkeypatch.setenv(ho.ENV_ORDER, value)
    assert ho.enabled() is False
    assert ho.order_prestage(Poison(), pads=Poison(), per_net=Poison()) is None
    assert ho.decoupling_task_overrides(Poison(), Poison(), per_net=Poison()) == {}
    # HR_BUNDLE 开着也不会把预阶段带起来
    monkeypatch.setenv(ho.ENV_BUNDLE, "1")
    assert ho.order_prestage(Poison(), bundle_groups=[[1, 2]]) is None


def test_entry_switch_unset_is_off(monkeypatch):
    monkeypatch.delenv(ho.ENV_ORDER, raising=False)
    monkeypatch.delenv(ho.ENV_BUNDLE, raising=False)
    assert ho.enabled() is False and ho.bundle_enabled() is False
    assert ho.order_prestage(Poison()) is None
    assert ho.decoupling_task_overrides(Poison()) == {}


def test_entry_switch_on_really_reads(monkeypatch):
    monkeypatch.setenv(ho.ENV_ORDER, "1")
    assert ho.enabled() is True
    with pytest.raises(Boom):
        ho.order_prestage(Poison(), make_pads())
    with pytest.raises(Boom):
        ho.decoupling_task_overrides(Poison(), make_pads())


def test_pure_functions_ignore_the_switch(monkeypatch):
    monkeypatch.setenv(ho.ENV_ORDER, "0")
    tasks, pads = make_tasks(), make_pads()
    assert set(ho.find_decoupling(tasks, pads, net_roles=PER_NET, plane_pad_ids=PLANE_PAD_IDS)) == DECOUPLED
    assert ho.find_diff_pairs(tasks, per_net=PER_NET, pads=pads) == PAIRS
    assert ho.prestage_plan(tasks, DECOUPLED, PAIRS)["prestage_order"] == PRESTAGE
    assert len(ho.decoupling_overrides({0: {}})) == 1
    assert ho.decap_via_cost(38.0) == pytest.approx(13.3)


def test_entry_on_leaves_inputs_untouched(monkeypatch):
    monkeypatch.setenv(ho.ENV_ORDER, "1")
    monkeypatch.setenv(ho.ENV_BUNDLE, "1")
    tasks, pads = make_tasks(), make_pads()
    groups = [[11, 12]]
    before = copy.deepcopy((tasks, pads, PER_NET, groups))
    plan = ho.order_prestage(tasks, pads, per_net=PER_NET, plane_pad_ids=PLANE_PAD_IDS,
                             bundle_groups=groups)
    assert (tasks, pads, PER_NET, groups) == before
    # 返回值和输入不共用对象：改计划不会改到任务表
    plan["segments"]["decoupling"].append(99)
    plan["segments"]["bus_groups"][0].append(99)
    assert (tasks, pads, PER_NET, groups) == before
    assert plan["overrides"][0] == {"priority": ho.DECAP_PRIORITY,
                                    "via_cost_mult": ho.DECAP_VIA_COST_MULT,
                                    "kind": "pin", "hops": 1}
    assert sorted(plan["overrides"]) == sorted(DECOUPLED)
    # decoupling_task_overrides 和 plan['overrides'] 算出来一样
    again = ho.decoupling_task_overrides(tasks, pads, per_net=PER_NET,
                                         plane_pad_ids=PLANE_PAD_IDS)
    assert again == plan["overrides"]
    assert (tasks, pads) == before[:2]


def test_entry_accepts_generators_and_precomputed_results(monkeypatch):
    monkeypatch.setenv(ho.ENV_ORDER, "1")
    ref = ho.order_prestage(make_tasks(), make_pads(), per_net=PER_NET,
                            plane_pad_ids=PLANE_PAD_IDS)
    # 任务表给生成器：只吃一次，去耦和差分都得识别出来
    gen = ho.order_prestage(
        (t for t in make_tasks()), list(make_pads().values()), per_net=PER_NET,
        plane_pad_ids=iter(PLANE_PAD_IDS), plane_vias=iter(()), known_nets=iter(PER_NET),
    )
    assert gen == ref
    monkeypatch.setenv(ho.ENV_BUNDLE, "1")
    gen = ho.order_prestage((t for t in make_tasks()), make_pads(), per_net=PER_NET,
                            plane_pad_ids=PLANE_PAD_IDS, bundle_groups=(g for g in [[11, 12]]))
    assert gen["segments"]["bus_groups"] == [[11, 12]]

    # 传了现成的识别结果就不再识别
    dec, pairs = identify()
    pre = ho.order_prestage(make_tasks(), make_pads(), per_net=PER_NET, decoupling=dec,
                            diff_pairs=(pr for pr in pairs))
    assert pre["prestage_order"] == PRESTAGE
    assert pre["decoupling"] == dec
    # find_kwargs 透传给 find_decoupling
    tight = ho.order_prestage(make_tasks(), make_pads(), per_net=PER_NET,
                              plane_pad_ids=PLANE_PAD_IDS, max_span_mil=100)
    assert tight["segments"]["decoupling"] == [1, 0, 3, 5]
    assert set(tight["overrides"]) == {0, 1, 3, 5}


# ---------------------------------------------------------------------------
# 3. 去耦任务的优先级与 via_cost
# ---------------------------------------------------------------------------
def test_decap_via_cost_rules():
    assert (ho.DECAP_PRIORITY, ho.DECAP_VIA_COST_MULT) == (100, 0.35)   # 待调的默认值
    assert ho.decap_via_cost(38.0) == pytest.approx(13.3)
    assert ho.decap_via_cost(38.0, 0.5) == 19.0
    assert ho.decap_via_cost(38.0, 1.0) == 38.0
    assert ho.decap_via_cost(38.0, 5.0) == 38.0       # 只降不升
    assert ho.decap_via_cost(38.0, -0.5) == 0.0       # 夹到 [0, 1]
    assert ho.decap_via_cost(1.0e7) == 1.0e7          # forbid_via_layer_change 的哨兵不动
    assert ho.decap_via_cost(1.0e6, 0.35) == 1.0e6


def test_decoupling_overrides_sorted_with_kind_and_hops():
    ov = ho.decoupling_overrides({"6": {"kind": "plane_via"}, 3: {"kind": "pin"},
                                  "0": {"kind": "pin", "hops": 2}})
    assert list(ov) == [0, 3, 6]
    assert ov == {
        0: {"priority": 100, "via_cost_mult": 0.35, "kind": "pin", "hops": 2},
        3: {"priority": 100, "via_cost_mult": 0.35, "kind": "pin", "hops": 1},
        6: {"priority": 100, "via_cost_mult": 0.35, "kind": "plane_via", "hops": 1},
    }
    assert ho.decoupling_overrides({}) == {}
    custom = ho.decoupling_overrides({"5": {}}, priority=99, via_cost_mult=0.5)
    assert custom == {5: {"priority": 99, "via_cost_mult": 0.5, "kind": "", "hops": 1}}


# ---------------------------------------------------------------------------
# 4. 串联回路：MST 任务表里电容挂在电容上、或中间隔着磁珠
# ---------------------------------------------------------------------------
def power_roles(*nets):
    return {n: SimpleNamespace(role="power", diff_partner="") for n in nets}


ROW_PADS = [                               # U1.VDD -- C1 -- C2 -- C3（一排电容）
    (0, "U1", "VDD", 0.0, 0.0),
    (1, "C1", "VDD", 60.0, 0.0),
    (2, "C2", "VDD", 100.0, 0.0),
    (3, "C3", "VDD", 140.0, 0.0),
]
ROW_TASKS = [("VDD", 0, 1), ("VDD", 1, 2), ("VDD", 2, 3)]     # 60 / 40 / 40


def test_chain_caps_in_row_cover_whole_loop():
    tasks, pads = board(ROW_PADS, ROW_TASKS)
    dec = ho.find_decoupling(tasks, pads, net_roles=power_roles("VDD"))
    assert {c: (i["kind"], i["cap_pad"], i["target_pad"], i["hops"]) for c, i in dec.items()} == {
        0: ("pin", 1, 0, 1), 1: ("pin", 2, 0, 1), 2: ("pin", 3, 0, 1)}
    assert [dec[c]["dist_to_target_mil"] for c in (0, 1, 2)] == pytest.approx([60.0, 100.0, 140.0])
    assert [dec[c]["loop_mil"] for c in (0, 1, 2)] == pytest.approx([60.0, 100.0, 140.0])
    assert [dec[c]["span_mil"] for c in (0, 1, 2)] == pytest.approx([60.0, 40.0, 40.0])
    assert ho.prestage_plan(tasks, dec, [])["prestage_order"] == [0, 1, 2]   # 芯片脚往外
    # max_hops=1：只认直连（上一版的行为），挂在电容上的那两个电容的边不算
    old = ho.find_decoupling(tasks, pads, net_roles=power_roles("VDD"), max_hops=1)
    assert set(old) == {0} and old[0]["hops"] == 1


BEAD_PADS = [                              # U1.AVDD -- L1(磁珠) -- C1 -- C2
    (0, "U1", "AVDD", 0.0, 0.0),
    (1, "L1", "AVDD", 30.0, 0.0),
    (2, "C1", "AVDD", 60.0, 0.0),
    (3, "C2", "AVDD", 100.0, 0.0),
]
BEAD_TASKS = [("AVDD", 0, 1), ("AVDD", 1, 2), ("AVDD", 2, 3)]     # 30 / 30 / 40


def test_chain_through_bead_routes_pin_outward():
    tasks, pads = board(BEAD_PADS, BEAD_TASKS)
    roles = power_roles("AVDD")
    dec = ho.find_decoupling(tasks, pads, net_roles=roles)
    assert {c: (i["hops"], i["cap_pad"], i["target_pad"], i["kind"]) for c, i in dec.items()} == {
        0: (2, 2, 0, "pin"), 1: (1, 2, 0, "pin"), 2: (1, 3, 0, "pin")}
    assert [dec[c]["dist_to_target_mil"] for c in (0, 1, 2)] == pytest.approx([30.0, 60.0, 100.0])
    assert [dec[c]["loop_mil"] for c in (0, 1, 2)] == pytest.approx([60.0, 60.0, 100.0])
    # 预阶段：芯片脚 -> 磁珠 -> C1 -> C2
    assert ho.prestage_plan(tasks, dec, [])["prestage_order"] == [0, 1, 2]
    assert ho.find_decoupling(tasks, pads, net_roles=roles, max_hops=1) == {}   # 没有直连边
    assert set(ho.find_decoupling(tasks, pads, net_roles=roles, max_hops=2)) == {0, 1, 2}
    # 单条边超过 max_span_mil 就不再往下走
    assert ho.find_decoupling(tasks, pads, net_roles=roles, max_span_mil=25) == {}


TRUNK_PADS = [                             # U1 -- C1 ……(1000 mil 干线)…… U2 -- C2
    (0, "U1", "VCC", 0.0, 0.0),
    (1, "C1", "VCC", 50.0, 0.0),
    (2, "U2", "VCC", 1000.0, 0.0),
    (3, "C2", "VCC", 1050.0, 0.0),
]
TRUNK_TASKS = [("VCC", 0, 1), ("VCC", 0, 2), ("VCC", 2, 3)]


def test_chain_never_claims_a_trunk():
    tasks, pads = board(TRUNK_PADS, TRUNK_TASKS)
    dec = ho.find_decoupling(tasks, pads, net_roles=power_roles("VCC"))
    assert set(dec) == {0, 2}
    assert all(i["kind"] == "pin" for i in dec.values())


FAR_PADS = [                               # C1 离 U2 很远，但挨着 C2，C2 挨着 U1
    (0, "C1", "VCC", 0.0, 0.0),
    (1, "C2", "VCC", 10.0, 0.0),
    (2, "U1", "VCC", 50.0, 0.0),
    (3, "U2", "VCC", 500.0, 0.0),
]
FAR_TASKS = [("VCC", 0, 3), ("VCC", 0, 1), ("VCC", 1, 2)]     # 500 / 10 / 40


def test_long_direct_edge_yields_to_nearer_chain():
    tasks, pads = board(FAR_PADS, FAR_TASKS)
    dec = ho.find_decoupling(tasks, pads, net_roles=power_roles("VCC"))
    # 任务 0（C1 -> 500 mil 外的 U2）不是最近的路，不算；C1 的回路是 C1 -> C2 -> U1
    assert set(dec) == {1, 2}
    assert (dec[1]["cap_pad"], dec[1]["target_pad"], dec[1]["hops"]) == (0, 2, 1)
    assert dec[1]["loop_mil"] == pytest.approx(50.0)
    assert dec[1]["dist_to_target_mil"] == pytest.approx(50.0)
    assert dec[2]["dist_to_target_mil"] == pytest.approx(40.0)
    assert ho.prestage_plan(tasks, dec, [])["prestage_order"] == [2, 1]   # 先 U1 -> C2，再 C2 -> C1


def test_chain_takes_plane_target_and_prefers_it_on_a_tie():
    base = [(0, "C1", "GND", 0.0, 0.0), (1, "L1", "GND", 20.0, 0.0),
            (2, "U1", "GND", 70.0, 0.0), (3, "TP1", "GND", 20.0, 50.0)]
    rows = [("GND", 0, 1), ("GND", 1, 2), ("GND", 1, 3)]      # 磁珠往右到芯片脚、往上到平面，等长
    roles = power_roles("GND")
    # 平面目标优先：整条链记成 plane_via，往芯片脚去的那条边不认
    tasks, pads = board(base, rows)
    dec = ho.find_decoupling(tasks, pads, net_roles=roles, plane_pad_ids={3})
    assert {c: (i["kind"], i["target_pad"]) for c, i in dec.items()} == {
        0: ("plane_via", 3), 2: ("plane_via", 3)}
    # 平面那个焊盘不在 plane_pad_ids 里 -> 只剩芯片脚这条路
    dec = ho.find_decoupling(tasks, pads, net_roles=roles)
    assert {c: (i["kind"], i["target_pad"], i["hops"]) for c, i in dec.items()} == {
        0: ("pin", 2, 1), 1: ("pin", 2, 2)}
    assert ho.prestage_plan(tasks, dec, [])["prestage_order"] == [1, 0]
    # 平面焊盘旁边有同网平面过孔，也算平面目标
    dec = ho.find_decoupling(tasks, pads, net_roles=roles,
                             plane_vias=[SimpleNamespace(net="GND", x=20.0, y=50.0)])
    assert dec[0]["kind"] == "plane_via" and 1 not in dec


def test_chain_needs_power_like_role_and_task_edges():
    tasks, pads = board(BEAD_PADS, BEAD_TASKS)
    # 网的角色不是电源类：直连和串联都不认
    signal = {"AVDD": SimpleNamespace(role="diff_pair", diff_partner="")}
    assert ho.find_decoupling(tasks, pads, net_roles=signal) == {}
    # 没给 net_roles 就不过滤
    assert set(ho.find_decoupling(tasks, pads)) == {0, 1, 2}
    # 没有焊盘表 / 中间断开（拿掉磁珠到芯片脚那条任务）就到不了目标
    assert ho.find_decoupling(tasks, None, net_roles=power_roles("AVDD")) == {}
    cut = board(BEAD_PADS, BEAD_TASKS[1:])
    assert ho.find_decoupling(cut[0], cut[1], net_roles=power_roles("AVDD")) == {}


def test_chain_independent_of_input_order():
    tasks, pads = board(BEAD_PADS, BEAD_TASKS)
    ref = ho.find_decoupling(tasks, pads, net_roles=power_roles("AVDD"))
    for seed in (1, 2, 3):
        assert ho.find_decoupling(shuffled(tasks, seed), dict(shuffled(pads.items(), seed)),
                                  net_roles=power_roles("AVDD")) == ref


LONG_PADS = [                              # 一长排 6 个电容；离芯片脚最远的那个编号最小
    (0, "U1", "VDD", 0.0, 0.0),
    (1, "C9", "VDD", 260.0, 0.0),
    (2, "C8", "VDD", 220.0, 0.0),
    (3, "C7", "VDD", 180.0, 0.0),
    (4, "C6", "VDD", 140.0, 0.0),
    (5, "C5", "VDD", 100.0, 0.0),
    (6, "C4", "VDD", 60.0, 0.0),
]
LONG_TASKS = [("VDD", 0, 6), ("VDD", 6, 5), ("VDD", 5, 4), ("VDD", 4, 3), ("VDD", 3, 2), ("VDD", 2, 1)]


def test_long_cap_row_is_covered_whatever_the_ids():
    """max_hops 只限制「每个电容自己认几条边」；一长排电容由各电容分着认，不受它限制。"""
    tasks, pads = board(LONG_PADS, LONG_TASKS)
    roles = power_roles("VDD")
    for hops in (2, 3, 8):
        dec = ho.find_decoupling(tasks, pads, net_roles=roles, max_hops=hops)
        assert set(dec) == set(range(6))
        assert all(i["kind"] == "pin" and i["target_pad"] == 0 for i in dec.values())
        order = ho.prestage_plan(tasks, dec, [])["prestage_order"]
        # 从芯片脚一级级往外布：离终点的距离单调变大
        dists = [dec[c]["dist_to_target_mil"] for c in order]
        assert dists == [60.0, 100.0, 140.0, 180.0, 220.0, 260.0]
    # 只认直连时，挂在电容上的那 5 条边都不算
    assert set(ho.find_decoupling(tasks, pads, net_roles=roles, max_hops=1)) == {0}
    ref = ho.find_decoupling(tasks, pads, net_roles=roles)
    for seed in (1, 2):
        assert ho.find_decoupling(shuffled(tasks, seed), dict(shuffled(pads.items(), seed)),
                                  net_roles=roles) == ref


def test_cap_already_on_the_plane_claims_nothing():
    """C1 的地焊盘自己坐在平面上：回路长度是 0，不替别的任务认边。"""
    pads = [(0, "C1", "GND", 0.0, 0.0), (1, "C2", "GND", 20.0, 0.0), (2, "U1", "GND", 60.0, 0.0)]
    tasks, padmap = board(pads, [("GND", 0, 1), ("GND", 1, 2)])
    via = [SimpleNamespace(net="GND", x=0.5, y=0.0)]            # 贴着 C1 的平面过孔
    dec = ho.find_decoupling(tasks, padmap, net_roles=power_roles("GND"), plane_vias=via)
    # 任务 0：C2 -> 平面上的 C1，是 C2 自己的 plane_via 回路；任务 1：C2 -> U1 直连
    assert {c: (i["kind"], i["cap_pad"], i["target_pad"]) for c, i in dec.items()} == {
        0: ("plane_via", 1, 0), 1: ("pin", 1, 2)}
    assert (dec[0]["hops"], dec[0]["loop_mil"]) == (1, pytest.approx(20.0))
    assert set(ho.find_decoupling(tasks, padmap, net_roles=power_roles("GND"),
                                  plane_pad_ids={0})) == {0, 1}
    assert set(ho.find_decoupling(tasks, padmap, net_roles=power_roles("GND"), max_hops=1)) == {1}


def test_big_single_net_finishes_quickly():
    """一张网 8100 个焊盘、约 1.5 万条任务：每个电容各跑一遍最短路时要几十秒，
    多源最短路一遍算完。给一个很宽的上限，只防退化。"""
    side = 90
    pads = []
    for gy in range(side):
        for gx in range(side):
            comp = "U1" if (gx % 10 == 5 and gy % 10 == 5) else "C1"
            pads.append((gy * side + gx, comp, "GND",
                         gx * 40.0 + (gy % 7) * 0.3, gy * 40.0 + (gx % 5) * 0.2))
    rows = []
    for gy in range(side):
        for gx in range(side):
            me = gy * side + gx
            if gx > 0 and (gx + gy) % 7:
                rows.append(("GND", me - 1, me))
            if gy > 0:
                rows.append(("GND", me - side, me))
    tasks, padmap = board(pads, rows)
    vias = [SimpleNamespace(net="GND", x=x + 0.5, y=y) for _p, _c, _n, x, y in pads[::3]]
    assert len(pads) == side * side and len(tasks) > 14000   # 实际 14876 条
    t0 = time.perf_counter()
    dec = ho.find_decoupling(tasks, padmap, net_roles=power_roles("GND"), plane_vias=vias)
    plan = ho.prestage_plan(tasks, dec, [])
    elapsed = time.perf_counter() - t0
    assert len(dec) > 5000 and len(plan["prestage_order"]) == len(dec)
    assert elapsed < 10.0, elapsed


def test_anchors_override_pad_coordinates():
    """引擎里任务的跨度按 fanout 锚点算：给了 anchors 就按锚点的位置算距离。"""
    pads = {0: SimpleNamespace(pad_id=0, component="U1", net="VCC", x=0.0, y=0.0),
            1: SimpleNamespace(pad_id=1, component="C1", net="VCC", x=100.0, y=0.0)}
    # 焊盘隔 100 mil，但 C1 逃逸后的锚点挪到了 (10, 0)
    anchors = {1: SimpleNamespace(pad_id=1, x=10.0, y=0.0)}
    task = SimpleNamespace(conn_id=0, net="VCC", pad_a=1, pad_b=0)     # 没有 span_mil
    dec = ho.find_decoupling([task], pads, net_roles=power_roles("VCC"), anchors=anchors)
    assert dec[0]["span_mil"] == pytest.approx(10.0)
    assert ho.find_decoupling([task], pads, net_roles=power_roles("VCC"))[0]["span_mil"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 5. 预阶段之后的轮次：P、N 还挨着
# ---------------------------------------------------------------------------
def test_pair_adjacent_order_keeps_rest_in_place():
    pairs = [(7, 9), (8, 10)]
    assert ho.pair_adjacent_order([9, 11, 7, 12, 10, 8, 13], pairs) == [7, 9, 11, 12, 8, 10, 13]
    assert ho.pair_adjacent_order([8, 7, 10, 9], pairs) == [8, 10, 7, 9]
    # 只有一半在清单里：原地不动
    assert ho.pair_adjacent_order([7, 11], pairs) == [7, 11]
    assert ho.pair_adjacent_order([9, 11], pairs) == [9, 11]
    assert ho.pair_adjacent_order([11, 12], pairs) == [11, 12]
    assert ho.pair_adjacent_order([11, 12], []) == [11, 12]
    # 不规整的配对输入：自配、不存在的 id、一个 id 配两对，都跳过
    assert ho.pair_adjacent_order([11, 7, 12], [(7, 7), (7, 999), (7, 11), (11, 12)]) == [7, 11, 12]
    # 用在引擎的串行分支上：重排后每个 P 的下一条就是它的 N，其余任务相对次序不变
    tasks = make_tasks()
    dirty = sorted([9, 4, 8, 10, 7, 15], key=engine_key(tasks))
    assert dirty == [15, 9, 10, 7, 8, 4]
    order = ho.pair_adjacent_order(dirty, PAIRS)
    assert order == [15, 7, 9, 8, 10, 4]
    assert [c for c in order if c not in {7, 8, 9, 10}] == [c for c in dirty if c not in {7, 8, 9, 10}]


# ---------------------------------------------------------------------------
# 6. 环形代价场（三个模块统一的签名）
# ---------------------------------------------------------------------------
def ref_ring(segs, ring_dist, half, pitch, origin=(0.0, 0.0)):
    """逐格暴力算的参考实现（窗口按线段自动放大到装得下整个环），只用来对照。"""
    ox, oy = origin
    r_out = ring_dist + half
    gx0 = math.floor((min(min(s[1], s[3]) for s in segs) - r_out - ox) / pitch) - 1
    gx1 = math.ceil((max(max(s[1], s[3]) for s in segs) + r_out - ox) / pitch) + 1
    gy0 = math.floor((min(min(s[2], s[4]) for s in segs) - r_out - oy) / pitch) - 1
    gy1 = math.ceil((max(max(s[2], s[4]) for s in segs) + r_out - oy) / pitch) + 1
    out = {}
    for layer, x0, y0, x1, y1 in segs:
        cells = set()
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                x, y = ox + gx * pitch, oy + gy * pitch
                dx, dy = x1 - x0, y1 - y0
                if dx == 0.0 and dy == 0.0:
                    d = math.hypot(x - x0, y - y0)
                else:
                    t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)))
                    d = math.hypot(x - x0 - t * dx, y - y0 - t * dy)
                if ring_dist - half - 1e-9 <= d <= ring_dist + half + 1e-9:
                    cells.add((gy, gx))
        out.setdefault(layer, set()).update(cells)
    return out


def as_cells(field, layer):
    ys, xs = field["ring"][layer]
    assert ys.dtype == np.int32 and xs.dtype == np.int32
    cells = list(zip(ys.tolist(), xs.tolist()))
    assert cells == sorted(cells) and len(set(cells)) == len(cells)   # 有序、不重复
    return set(cells)


def test_ring_field_matches_brute_force():
    segs = [
        (0, 0.0, 0.0, 100.0, 0.0),            # 横
        (0, 40.0, -60.0, 40.0, 60.0),         # 竖，和横的有交叉（要去重）
        (1, 10.0, 10.0, 70.0, 50.0),          # 斜，任意角度；另在一层
        (1, 90.0, 90.0, 90.0, 90.0),          # 退化成一个点
        (2, 0.0, 0.0, 100.0, 0.0, 6.0),       # 6 元组：多出来的线宽忽略
    ]
    for ring_dist, half, pitch in ((20.0, 2.5, 5.0), (0.0, 3.0, 2.0), (12.3, 7.0, 1.7)):
        field = ho.ring_field(segs, ring_dist, half, 0.6, 1.3, pitch)
        assert (field["mult_ring"], field["mult_other"]) == (0.6, 1.3)
        ref = ref_ring([s[:5] for s in segs], ring_dist, half, pitch)
        assert set(field["ring"]) == set(ref)
        for layer in ref:
            assert as_cells(field, layer) == ref[layer]


def test_ring_field_hand_counted_and_scaling():
    # 横线 0..100，环在 20 mil 处、半宽 2.5，格距 5：
    #   直段两侧 y = ±20，x 从 -10 到 110（两端封口处各多 2 格）：各 25 格 = 50；
    #   两端封口是圆弧，往里各行也各有几格：y=±15 各 4、y=±10 各 4、y=±5 各 2、y=0 各 1 = 22。
    field = ho.ring_field([(0, 0.0, 0.0, 100.0, 0.0)], 20.0, 2.5, 1.0, 1.0, 5.0)
    cells = as_cells(field, 0)
    assert len(cells) == 72
    assert {(4, gx) for gx in range(-2, 23)} <= cells and {(-4, gx) for gx in range(-2, 23)} <= cells
    assert {(3, -3), (3, -2), (3, 22), (3, 23), (-3, -3), (-3, -2), (-3, 22), (-3, 23),
            (2, -4), (2, -3), (2, 23), (2, 24), (-2, -4), (-2, -3), (-2, 23), (-2, 24),
            (1, -4), (1, 24), (-1, -4), (-1, 24), (0, -4), (0, 24)} <= cells
    assert {(4, -3), (4, 23), (4, -4), (3, 10), (3, -1), (2, -2), (1, -3), (0, -3), (0, 10),
            (1, 23), (3, 24), (2, 25), (5, 10), (-5, 10)}.isdisjoint(cells)
    # 格距放大一倍：格子中心重合的那些一定还在环里
    coarse = ho.ring_field([(0, 0.0, 0.0, 100.0, 0.0)], 20.0, 2.5, 1.0, 1.0, 10.0)
    assert {(2 * gy, 2 * gx) for gy, gx in as_cells(coarse, 0)} <= cells
    # 原点平移：同一根线按 (ox, oy) = (-50, -25) 摆，下标整体平移 10 / 5 格
    moved = ho.ring_field([(0, 0.0, 0.0, 100.0, 0.0)], 20.0, 2.5, 1.0, 1.0, 5.0,
                          origin=(-50.0, -25.0))
    assert as_cells(moved, 0) == {(gy + 5, gx + 10) for gy, gx in cells}
    # ring_dist = 0：正好压在中心线上的格子也要算（内半径夹到 0）
    on_line = as_cells(ho.ring_field([(0, 0.0, 0.0, 100.0, 0.0)], 0.0, 2.0, 1.0, 1.0, 5.0), 0)
    assert {(0, gx) for gx in range(0, 21)} <= on_line and (1, 10) not in on_line


def test_ring_field_bounds_empty_and_errors():
    seg = [(0, 0.0, 0.0, 100.0, 0.0)]
    full = as_cells(ho.ring_field(seg, 20.0, 2.5, 1.0, 1.0, 5.0), 0)
    # bounds=(nx, ny)：只留得下网格内的格子
    small = as_cells(ho.ring_field(seg, 20.0, 2.5, 1.0, 1.0, 5.0, bounds=(21, 9)), 0)
    assert small == {(gy, gx) for gy, gx in full if 0 <= gx < 21 and 0 <= gy < 9}
    assert ho.ring_field(seg, 20.0, 2.5, 1.0, 1.0, 5.0, bounds=(21, 4))["ring"] == {}   # 两行环带都在网格外
    # 环带缩到半径 0 以外（没有格子）
    empty = ho.ring_field([], 20.0, 2.5, 0.6, 1.3, 5.0)
    assert empty == {"ring": {}, "mult_ring": 0.6, "mult_other": 1.3}
    assert ho.ring_field(seg, 20.0, 2.5, 1.0, 1.0, 5.0, origin=(1.0e6, 0.0), bounds=(5, 5))["ring"] == {}
    assert list(ho.ring_field(seg, 20.0, 2.5, 1.0, 1.0, 5.0)["ring"]) == [0]   # 层不串
    with pytest.raises(ValueError):
        ho.ring_field(seg, 20.0, 2.5, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        ho.ring_field(seg, 20.0, -1.0, 1.0, 1.0, 5.0)
    with pytest.raises(ValueError):
        ho.ring_field([(0, 0.0, 0.0, 10.0)], 20.0, 2.5, 1.0, 1.0, 5.0)


# ---------------------------------------------------------------------------
# 7. 模块卫生：顶层只 import 标准库和 numpy，import 时不读环境变量
# ---------------------------------------------------------------------------
def test_module_hygiene():
    tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"))
    std = {"__future__", "math", "os", "re", "heapq", "typing", "numpy"}
    banned = {"cupy", "torch", "pathfinder", "pipeline", "shapely", "kernels",
              "human_bundle", "human_diffpair", "human_diff", "human_common"}
    imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Assign):
            pass                                    # 常量和 __all__
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            pass                                    # 函数体下面单独查
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            pass                                    # 模块 docstring
        else:
            raise AssertionError(f"模块顶层不该有 {type(node).__name__}")
    assert imports <= std
    # 整个文件里都没有别的模块的 import
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not {a.name.split(".")[0] for a in node.names} & banned
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in banned
            assert node.level == 0                  # 不用相对 import
    # import 时不读环境变量：os.environ 只出现在函数体里
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            for sub in ast.walk(node):
                assert not (isinstance(sub, ast.Attribute) and sub.attr == "environ")
    for name in ho.__all__:
        assert hasattr(ho, name)
