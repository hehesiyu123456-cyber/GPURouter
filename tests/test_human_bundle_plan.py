"""human_bundle 的整组重布计划与开关测试。纯 CPU。"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple

SRC = str(Path(__file__).resolve().parents[1])
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from gpurouter.engine import human_bundle as hb  # noqa: E402


@dataclass
class FakeTrack:
    layer: int
    pts: Tuple[Tuple[float, float], ...]
    width: float = 6.0


@dataclass
class FakeTask:
    conn_id: int
    net: str
    pad_a: int = 0
    pad_b: int = 1
    tracks: List[FakeTrack] = field(default_factory=list)
    vias: List[object] = field(default_factory=list)


def _g(gid, conn_ids):
    return {"gid": gid, "conn_ids": list(conn_ids)}


# --- plan_group_reroute ---------------------------------------------------


def test_single_dirty_member_rips_whole_group():
    groups = [_g("signal|DATA|L0|C0", [1, 3, 0, 2])]
    p = hb.plan_group_reroute([3], groups, {})
    assert p["ripup"] == [1, 3, 0, 2]      # 组内投影次序
    assert p["order"] == p["ripup"]
    assert p["covered"] == [3]
    assert p["fallback"] == []
    assert p["triggered"] == ["signal|DATA|L0|C0"]
    assert p["exhausted"] == []
    assert p["counts"] == {"signal|DATA|L0|C0": 1}


def test_two_dirty_in_same_group_counted_once():
    groups = [_g("g1", [0, 1, 2])]
    p = hb.plan_group_reroute([0, 2], groups, {})
    assert p["ripup"] == [0, 1, 2]
    assert p["covered"] == [0, 2]
    assert p["counts"] == {"g1": 1}


def test_two_groups_in_one_round():
    groups = [_g("g1", [0, 1, 2]), _g("g2", [5, 6, 7])]
    p = hb.plan_group_reroute([7, 1], groups, {})
    assert p["triggered"] == ["g1", "g2"]          # gid 升序
    assert p["ripup"] == [0, 1, 2, 5, 6, 7]
    assert p["covered"] == [7, 1]                  # 输入次序
    assert p["fallback"] == []


def test_two_reroute_limit_then_fallback():
    groups = [_g("g1", [0, 1, 2])]
    counts = {"g1": 2}
    p = hb.plan_group_reroute([1], groups, counts)
    assert p["ripup"] == []
    assert p["fallback"] == [1]                    # 原样留在脏名单
    assert p["exhausted"] == ["g1"]
    assert p["triggered"] == []
    assert p["counts"] == {"g1": 2}                # 不再增加


def test_second_reroute_allowed():
    groups = [_g("g1", [0, 1, 2])]
    p = hb.plan_group_reroute([1], groups, {"g1": 1})
    assert p["ripup"] == [0, 1, 2]
    assert p["counts"] == {"g1": 2}


def test_third_round_falls_back():
    groups = [_g("g1", [0, 1, 2])]
    p1 = hb.plan_group_reroute([1], groups, {})
    p2 = hb.plan_group_reroute([1], groups, p1["counts"])
    p3 = hb.plan_group_reroute([1], groups, p2["counts"])
    assert p1["counts"]["g1"] == 1
    assert p2["counts"]["g1"] == 2
    assert p3["ripup"] == [] and p3["fallback"] == [1]


def test_ungrouped_dirty_stays_single_net():
    groups = [_g("g1", [0, 1, 2])]
    p = hb.plan_group_reroute([9, 0], groups, {})
    assert p["fallback"] == [9]
    assert p["ripup"] == [0, 1, 2]


def test_fallback_keeps_input_order():
    groups = [_g("g1", [0, 1, 2])]
    p = hb.plan_group_reroute([9, 8, 7], groups, {})
    assert p["fallback"] == [9, 8, 7]


def test_input_counts_not_mutated():
    groups = [_g("g1", [0, 1, 2])]
    counts = {"g1": 0}
    before = dict(counts)
    hb.plan_group_reroute([1], groups, counts)
    assert counts == before


def test_plan_does_not_mutate_inputs():
    groups = [_g("g1", [0, 1, 2]), _g("g2", [3, 4, 5])]
    g_before = copy.deepcopy(groups)
    dirty = [0, 4]
    d_before = list(dirty)
    hb.plan_group_reroute(dirty, groups, {"g2": 1})
    assert groups == g_before
    assert dirty == d_before


def test_plan_order_independent_of_group_list_order():
    groups = [_g("g2", [5, 6, 7]), _g("g1", [0, 1, 2])]
    a = hb.plan_group_reroute([1, 6], groups, {})
    b = hb.plan_group_reroute([1, 6], list(reversed(groups)), {})
    assert a == b


def test_dirty_order_does_not_change_ripup_order():
    groups = [_g("g1", [0, 1, 2])]
    a = hb.plan_group_reroute([2, 0], groups, {})
    b = hb.plan_group_reroute([0, 2], groups, {})
    assert a["ripup"] == b["ripup"] == [0, 1, 2]


def test_empty_dirty():
    p = hb.plan_group_reroute([], [_g("g1", [0, 1, 2])], {})
    assert p["ripup"] == [] and p["fallback"] == [] and p["triggered"] == []


def test_no_groups():
    p = hb.plan_group_reroute([3, 1], [], {})
    assert p["ripup"] == [] and p["fallback"] == [3, 1]


def test_max_reroutes_zero_disables():
    p = hb.plan_group_reroute([1], [_g("g1", [0, 1, 2])], {}, max_reroutes=0)
    assert p["ripup"] == [] and p["fallback"] == [1]


def test_conn_in_two_groups_belongs_to_smallest_gid():
    # 正常情况下组两两不相交；万一相交，成员归属 gid 字典序最小的那个组，
    # 一个 conn 只会被拆一次。
    groups = [_g("g1", [0, 1, 2]), _g("g2", [1, 2, 3])]
    p = hb.plan_group_reroute([1], groups, {})
    assert p["ripup"].count(1) == 1
    assert p["ripup"] == [0, 1, 2]
    assert p["triggered"] == ["g1"]


# --- attract_segments_for -------------------------------------------------


def test_attract_segments_for_prefix_only():
    t0 = FakeTask(conn_id=0, net="A0", tracks=[FakeTrack(0, ((0.0, 0.0), (100.0, 0.0)))])
    t1 = FakeTask(conn_id=1, net="A1", tracks=[FakeTrack(1, ((0.0, 20.0), (100.0, 20.0)))])
    t2 = FakeTask(conn_id=2, net="A2", tracks=[])
    tasks = [t0, t1, t2]
    assert hb.attract_segments_for(tasks, []) == []
    assert hb.attract_segments_for(tasks, [0]) == [(0, 0.0, 0.0, 100.0, 0.0)]
    assert hb.attract_segments_for(tasks, [0, 1]) == [
        (0, 0.0, 0.0, 100.0, 0.0),
        (1, 0.0, 20.0, 100.0, 20.0),
    ]
    # t2 没铜皮 -> 不贡献段
    assert len(hb.attract_segments_for(tasks, [0, 1, 2])) == 2


def test_attract_segments_for_polyline_splits():
    t = FakeTask(conn_id=0, net="A0",
                 tracks=[FakeTrack(0, ((0.0, 0.0), (50.0, 0.0), (50.0, 50.0)))])
    assert hb.attract_segments_for([t], [0]) == [
        (0, 0.0, 0.0, 50.0, 0.0),
        (0, 50.0, 0.0, 50.0, 50.0),
    ]


def test_track_segments_layer_filter():
    t = FakeTask(conn_id=0, net="A0", tracks=[
        FakeTrack(0, ((0.0, 0.0), (10.0, 0.0))),
        FakeTrack(2, ((0.0, 5.0), (10.0, 5.0))),
    ])
    assert hb.track_segments(t, layer=2) == [(2, 0.0, 5.0, 10.0, 5.0)]
    assert len(hb.track_segments(t)) == 2


# --- 开关 ------------------------------------------------------------------


def _sample_inputs():
    tasks = [FakeTask(conn_id=i, net=f"DATA{i}", pad_a=i,
                      tracks=[FakeTrack(0, ((0.0, i * 20.0), (100.0, i * 20.0)))])
             for i in range(4)]
    anchors = {i: (0.0, i * 20.0) for i in range(4)}
    groups = [_g("signal|DATA|L0|C0", [0, 1, 2, 3])]
    segs = [(0, 0.0, 0.0, 100.0, 0.0)]
    return tasks, anchors, groups, segs


def test_switch_off_returns_none(monkeypatch):
    monkeypatch.delenv(hb.ENV_FLAG, raising=False)
    tasks, anchors, groups, segs = _sample_inputs()
    assert hb.enabled() is False
    assert hb.entry_candidate_groups(tasks) is None
    assert hb.entry_layer_groups([], tasks, anchors) is None
    assert hb.entry_attract_field(segs, 6.0, 5.0, 18.0) is None
    assert hb.entry_plan_group_reroute([0], groups, {}) is None


def test_switch_off_does_not_touch_inputs(monkeypatch):
    monkeypatch.setenv(hb.ENV_FLAG, "0")
    tasks, anchors, groups, segs = _sample_inputs()
    t_before = copy.deepcopy(tasks)
    a_before = dict(anchors)
    g_before = copy.deepcopy(groups)
    s_before = list(segs)
    counts = {"g": 1}
    c_before = dict(counts)
    dirty = [0, 1]

    assert hb.entry_candidate_groups(tasks) is None
    assert hb.entry_layer_groups([], tasks, anchors) is None
    assert hb.entry_attract_field(segs, 6.0, 5.0, 18.0) is None
    assert hb.entry_plan_group_reroute(dirty, groups, counts) is None

    assert tasks == t_before
    assert anchors == a_before
    assert groups == g_before
    assert segs == s_before
    assert counts == c_before
    assert dirty == [0, 1]


def test_switch_off_reads_nothing(monkeypatch):
    """关着时入口不读任务：传进会炸的哨兵对象也必须安静返回 None。"""

    class Boom:
        def __getattr__(self, name):
            raise AssertionError(f"关着时不应读字段 {name}")

    monkeypatch.delenv(hb.ENV_FLAG, raising=False)
    boom = Boom()
    assert hb.entry_candidate_groups([boom]) is None
    assert hb.entry_layer_groups([boom], [boom], boom) is None
    assert hb.entry_attract_field(boom, 6.0, 5.0, 18.0) is None
    assert hb.entry_plan_group_reroute(boom, boom, boom) is None


def test_switch_on_works(monkeypatch):
    monkeypatch.setenv(hb.ENV_FLAG, "1")
    tasks, anchors, groups, segs = _sample_inputs()
    assert hb.enabled() is True
    cands = hb.entry_candidate_groups(tasks)
    assert [g["gid"] for g in cands] == ["signal|DATA"]
    lg = hb.entry_layer_groups(cands, tasks, anchors)
    assert len(lg) == 1 and lg[0]["conn_ids"] == [0, 1, 2, 3]
    f = hb.entry_attract_field(segs, 6.0, 5.0, 18.0)
    assert f["mult_ring"] == 0.7
    p = hb.entry_plan_group_reroute([2], lg, {})
    assert p["ripup"] == [0, 1, 2, 3]


def test_switch_only_read_at_call_time(monkeypatch):
    monkeypatch.delenv(hb.ENV_FLAG, raising=False)
    assert hb.enabled() is False
    monkeypatch.setenv(hb.ENV_FLAG, "1")
    assert hb.enabled() is True


def test_switch_value_other_than_one_is_off(monkeypatch):
    tasks, anchors, groups, segs = _sample_inputs()
    for val in ("0", "", "2", "true", "yes"):
        monkeypatch.setenv(hb.ENV_FLAG, val)
        assert hb.enabled() is False
        assert hb.entry_candidate_groups(tasks) is None


def test_pure_functions_do_not_check_switch(monkeypatch):
    monkeypatch.delenv(hb.ENV_FLAG, raising=False)
    tasks, anchors, groups, segs = _sample_inputs()
    # 底层纯函数不查开关：关着也照常算
    assert hb.candidate_groups(tasks)
    assert hb.plan_group_reroute([0], groups, {})["ripup"] == [0, 1, 2, 3]
    assert hb.attract_field(segs, 6.0, 5.0, 18.0)["mult_ring"] == 0.7


def test_entry_pre_stage_order_switch(monkeypatch):
    monkeypatch.delenv(hb.ENV_FLAG, raising=False)
    tasks, anchors, groups, segs = _sample_inputs()
    assert hb.entry_pre_stage_order([], tasks, anchors) is None
    monkeypatch.setenv(hb.ENV_FLAG, "1")
    cands = hb.candidate_groups(tasks)
    out = hb.entry_pre_stage_order(cands, tasks, anchors)
    assert len(out) == 1 and out[0]["conn_ids"] == [0, 1, 2, 3]
