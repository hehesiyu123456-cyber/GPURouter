"""human_bundle 的同层分组与投影排序测试。纯 CPU、小规模。"""
from __future__ import annotations

import math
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


def _h_track(y, x0=0.0, x1=500.0, layer=0):
    return FakeTrack(layer=layer, pts=((x0, y), (x1, y)))


def _v_track(x, y0=0.0, y1=500.0, layer=0):
    return FakeTrack(layer=layer, pts=((x, y0), (x, y1)))


def _cands(nets):
    # pad_a 就是任务自己的编号，anchors 可以直接按编号给源端焊盘
    tasks = [FakeTask(conn_id=i, net=n, pad_a=i, pad_b=100 + i) for i, n in enumerate(nets)]
    return hb.candidate_groups(tasks), tasks


# --- bus_axis -------------------------------------------------------------


def test_bus_axis_horizontal():
    axis = hb.bus_axis([(0, 0.0, 10.0, 100.0, 10.0), (0, 0.0, 30.0, 200.0, 30.0)])
    assert axis == (1.0, 0.0)
    assert hb.bus_axis([(0, 100.0, 10.0, 0.0, 10.0)]) == (1.0, 0.0)  # 反向也一样


def test_bus_axis_vertical():
    assert hb.bus_axis([(0, 10.0, 0.0, 10.0, 100.0)]) == (0.0, 1.0)


def test_bus_axis_diagonal_45():
    ux, uy = hb.bus_axis([(0, 0.0, 0.0, 100.0, 100.0)])
    assert abs(ux - math.sqrt(0.5)) < 1e-9 and abs(uy - math.sqrt(0.5)) < 1e-9


def test_bus_axis_length_weighted():
    # 一条长横线 + 一条短竖线 -> 横线主导
    axis = hb.bus_axis([(0, 0.0, 0.0, 1000.0, 0.0), (0, 0.0, 0.0, 0.0, 50.0)])
    assert axis == (1.0, 0.0)


def test_bus_axis_empty_falls_back():
    assert hb.bus_axis([]) == (1.0, 0.0)
    assert hb.bus_axis([(0, 5.0, 5.0, 5.0, 5.0)]) == (1.0, 0.0)


# --- layer_groups ---------------------------------------------------------


def test_layer_groups_orders_by_projection():
    nets = ["DATA0", "DATA1", "DATA2", "DATA3"]
    cands, tasks = _cands(nets)
    # 横着走的一束，源端焊盘沿 y 排开；故意把 y 顺序和 conn_id 顺序错开
    ys = [300.0, 100.0, 400.0, 200.0]
    anchors = {}
    for i, t in enumerate(tasks):
        t.pad_a = i
        t.tracks = [_h_track(ys[i])]
        anchors[i] = (0.0, ys[i])
    groups = hb.layer_groups(cands, tasks, anchors)
    assert len(groups) == 1
    g = groups[0]
    assert g["axis"] == (1.0, 0.0)
    assert g["normal"] == (0.0, 1.0)
    assert g["conn_ids"] == [1, 3, 0, 2]  # y = 100, 200, 300, 400
    assert [round(p, 6) for p in g["proj"]] == [-150.0, -50.0, 50.0, 150.0]


def test_layer_groups_projection_uses_source_pad_only():
    nets = ["D0", "D1", "D2"]
    cands, tasks = _cands(nets)
    # 源端（pad_a）x 相同、y 不同；目的端（pad_b）乱放，不应影响次序
    anchors = {0: (10.0, 50.0), 1: (10.0, -50.0), 2: (10.0, 0.0),
               100: (999.0, 999.0), 101: (-999.0, 0.0), 102: (0.0, -999.0)}
    for t in tasks:
        t.tracks = [_v_track(10.0)]  # 竖着走 -> 法向是 (-1, 0)
    g = hb.layer_groups(cands, tasks, anchors)[0]
    assert g["axis"] == (0.0, 1.0)
    assert g["normal"] == (-1.0, 0.0)
    # normal·src = -x，源端 x 都是 10 -> 投影相同，退回 conn_id 次序
    assert g["conn_ids"] == [0, 1, 2]


def test_layer_groups_same_layer_filter():
    nets = ["D0", "D1", "D2", "D3"]
    cands, tasks = _cands(nets)
    tasks[0].tracks = [_h_track(0.0, layer=0)]
    tasks[1].tracks = [_h_track(20.0, layer=0)]
    tasks[2].tracks = [_h_track(40.0, layer=0)]
    tasks[3].tracks = [_h_track(60.0, layer=1)]  # 只有 1 根在 L1
    anchors = {i: (0.0, float(i) * 20.0) for i in range(4)}
    groups = hb.layer_groups(cands, tasks, anchors)
    assert len(groups) == 1
    assert groups[0]["layer"] == 0
    assert groups[0]["conn_ids"] == [0, 1, 2]


def test_layer_groups_unrouted_task_dropped():
    nets = ["D0", "D1", "D2"]
    cands, tasks = _cands(nets)
    tasks[0].tracks = [_h_track(0.0)]
    tasks[1].tracks = [_h_track(20.0)]
    tasks[2].tracks = []  # 没布通
    anchors = {i: (0.0, float(i) * 20.0) for i in range(3)}
    assert hb.layer_groups(cands, tasks, anchors) == []


def test_layer_groups_dominant_layer():
    nets = ["D0", "D1", "D2"]
    cands, tasks = _cands(nets)
    for i, t in enumerate(tasks):
        # L0 上只有一小段，L1 上是主干
        t.tracks = [_h_track(float(i) * 20.0, x0=0.0, x1=10.0, layer=0),
                    _h_track(float(i) * 20.0, x0=0.0, x1=1000.0, layer=1)]
    anchors = {i: (0.0, float(i) * 20.0) for i in range(3)}
    groups = hb.layer_groups(cands, tasks, anchors)
    assert len(groups) == 1 and groups[0]["layer"] == 1


def test_layer_groups_cap_16_chunks():
    nets = [f"DATA{i}" for i in range(20)]
    cands, tasks = _cands(nets)
    anchors = {}
    for i, t in enumerate(tasks):
        y = float(i) * 20.0
        t.tracks = [_h_track(y)]
        anchors[i] = (0.0, y)
    groups = hb.layer_groups(cands, tasks, anchors)
    assert [len(g["conn_ids"]) for g in groups] == [16, 4]
    assert groups[0]["chunk"] == 0 and groups[1]["chunk"] == 1
    assert groups[0]["conn_ids"] == list(range(16))
    assert groups[1]["conn_ids"] == list(range(16, 20))


def test_layer_groups_tail_chunk_below_min_dropped():
    nets = [f"DATA{i}" for i in range(18)]
    cands, tasks = _cands(nets)
    anchors = {}
    for i, t in enumerate(tasks):
        y = float(i) * 20.0
        t.tracks = [_h_track(y)]
        anchors[i] = (0.0, y)
    groups = hb.layer_groups(cands, tasks, anchors)
    assert [len(g["conn_ids"]) for g in groups] == [16]  # 尾块 2 根 < 3，丢弃


def test_layer_groups_exactly_16():
    nets = [f"DATA{i}" for i in range(16)]
    cands, tasks = _cands(nets)
    anchors = {}
    for i, t in enumerate(tasks):
        t.tracks = [_h_track(float(i) * 20.0)]
        anchors[i] = (0.0, float(i) * 20.0)
    groups = hb.layer_groups(cands, tasks, anchors)
    assert len(groups) == 1 and len(groups[0]["conn_ids"]) == 16


def test_layer_groups_order_independent():
    nets = [f"DATA{i}" for i in range(6)]
    cands, tasks = _cands(nets)
    for i, t in enumerate(tasks):
        t.tracks = [_h_track(float(i) * 20.0)]
    anchors = {i: (0.0, float(i) * 20.0) for i in range(6)}
    a = hb.layer_groups(cands, tasks, anchors)

    # 打乱 tasks 的传入顺序，conn_id 不变
    b = hb.layer_groups(cands, list(reversed(tasks)), anchors)
    assert a == b


def test_layer_groups_ignores_missing_candidate_members():
    nets = [f"DATA{i}" for i in range(4)]
    cands, tasks = _cands(nets)
    for i, t in enumerate(tasks):
        t.tracks = [_h_track(float(i) * 20.0)]
    anchors = {i: (0.0, float(i) * 20.0) for i in range(4)}
    # 候选组里多写了一个不存在的 conn_id
    cands[0]["conn_ids"] = list(cands[0]["conn_ids"]) + [99]
    g = hb.layer_groups(cands, tasks, anchors)[0]
    assert 99 not in g["conn_ids"]
    assert len(g["conn_ids"]) == 4


def test_group_map():
    groups = [{"gid": "b", "conn_ids": [1]}, {"gid": "a", "conn_ids": [1, 2]}]
    assert hb.group_map(groups) == {1: "a", 2: "a"}


# --- pre_stage_order（顺序预阶段，首轮之前） --------------------------------


def test_pre_stage_order_uses_pad_to_pad_axis():
    nets = ["D0", "D1", "D2", "D3"]
    cands, tasks = _cands(nets)
    # 还没布铜皮：走向来自 pad_a -> pad_b 向量（全部水平向右）
    ys = [300.0, 100.0, 400.0, 200.0]
    anchors = {}
    for i, t in enumerate(tasks):
        anchors[i] = (0.0, ys[i])            # 源端
        anchors[100 + i] = (500.0, ys[i])    # 目的端
    groups = hb.pre_stage_order(cands, tasks, anchors)
    assert len(groups) == 1
    g = groups[0]
    assert g["layer"] is None
    assert g["gid"].endswith("|PRE|C0")
    assert g["axis"] == (1.0, 0.0)
    assert g["normal"] == (0.0, 1.0)
    assert g["conn_ids"] == [1, 3, 0, 2]


def test_pre_stage_order_ignores_tracks():
    nets = ["D0", "D1", "D2"]
    cands, tasks = _cands(nets)
    anchors = {}
    for i, t in enumerate(tasks):
        anchors[i] = (0.0, i * 20.0)
        anchors[100 + i] = (500.0, i * 20.0)
        t.tracks = [_v_track(999.0)]     # 故意放一段无关的竖铜皮
    g = hb.pre_stage_order(cands, tasks, anchors)[0]
    assert g["axis"] == (1.0, 0.0)


def test_pre_stage_order_chunks_at_16():
    nets = [f"DATA{i}" for i in range(18)]
    cands, tasks = _cands(nets)
    anchors = {}
    for i, t in enumerate(tasks):
        anchors[i] = (0.0, i * 20.0)
        anchors[100 + i] = (500.0, i * 20.0)
    groups = hb.pre_stage_order(cands, tasks, anchors)
    assert [len(g["conn_ids"]) for g in groups] == [16]   # 尾块 2 根丢弃


def test_pre_stage_order_order_independent():
    nets = [f"DATA{i}" for i in range(5)]
    cands, tasks = _cands(nets)
    anchors = {}
    for i, t in enumerate(tasks):
        anchors[i] = (0.0, i * 20.0)
        anchors[100 + i] = (500.0, i * 20.0)
    a = hb.pre_stage_order(cands, tasks, anchors)
    b = hb.pre_stage_order(cands, list(reversed(tasks)), anchors)
    assert a == b
