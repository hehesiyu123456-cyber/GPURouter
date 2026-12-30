"""human_bundle 的分组测试：尾号、差分排除、不足 3 根、类别。纯 CPU。"""
from __future__ import annotations

import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple

import pytest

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


def _tasks(nets):
    return [FakeTask(conn_id=i, net=n) for i, n in enumerate(nets)]


def test_trailing_digits_stripped():
    tasks = _tasks(["DATA0", "DATA1", "DATA2", "ADDR7"])
    groups = hb.candidate_groups(tasks)
    assert [g["gid"] for g in groups] == ["signal|DATA"]
    assert groups[0]["nets"] == ["DATA0", "DATA1", "DATA2"]
    assert groups[0]["conn_ids"] == [0, 1, 2]


def test_trailing_digits_multi_digit():
    tasks = _tasks(["DQ10", "DQ11", "DQ12"])
    groups = hb.candidate_groups(tasks)
    assert groups[0]["key"] == ("signal", "DQ")


def test_no_trailing_digit_key_is_whole_name():
    tasks = _tasks(["CLK", "CLK", "CLK"])
    groups = hb.candidate_groups(tasks)
    # 同一个网络的三条任务只有 1 个不同的网络名 -> 不成组
    assert groups == []


def test_fewer_than_three_nets_not_a_group():
    tasks = _tasks(["DATA0", "DATA1", "OTHER0", "OTHER1", "OTHER2"])
    groups = hb.candidate_groups(tasks)
    assert [g["gid"] for g in groups] == ["signal|OTHER"]


def test_two_nets_never_group():
    assert hb.candidate_groups(_tasks(["D0", "D1"])) == []


def test_differential_pair_excluded():
    # 量尺审计点名：差分的 P 和 N 不能归进总线
    nets = ["MIPI_DSI_0P", "MIPI_DSI_0N", "MIPI_DSI_1", "MIPI_DSI_2", "MIPI_DSI_3"]
    tasks = _tasks(nets)
    groups = hb.candidate_groups(tasks)
    assert [g["gid"] for g in groups] == ["signal|MIPI_DSI_"]
    assert groups[0]["nets"] == ["MIPI_DSI_1", "MIPI_DSI_2", "MIPI_DSI_3"]
    assert "MIPI_DSI_0P" not in groups[0]["nets"]
    assert "MIPI_DSI_0N" not in groups[0]["nets"]


def test_differential_dp_dn_excluded():
    nets = ["DP0", "DN0", "DP1", "DN1", "SIG0", "SIG1", "SIG2"]
    groups = hb.candidate_groups(_tasks(nets))
    assert [g["gid"] for g in groups] == ["signal|SIG"]
    assert hb.bus_key("DP0", set(nets)) is None
    assert hb.bus_key("DN0", set(nets)) is None


def test_pn_without_partner_is_a_bus_member():
    # 只有 P 没有 N -> 不是差分，按普通总线成员处理
    nets = ["SPI0P", "SPI1", "SPI2", "SPI3"]
    assert hb.bus_key("SPI0P", set(nets)) == "SPI0P"
    groups = hb.candidate_groups(_tasks(nets))
    assert len(groups) == 1


def test_gnd_and_unclassified_never_group():
    nets = ["GND1", "GND2", "GND3", "$1N302", "$1N303", "$1N304",
            "HDMI_5V", "HDMI_5V1", "HDMI_5V2"]
    assert hb.candidate_groups(_tasks(nets)) == []
    assert hb.net_category("GND1", set(nets)) == "gnd"
    assert hb.net_category("$1N302", set(nets)) == "unclassified"
    assert hb.net_category("HDMI_5V", set(nets)) == "unclassified"


def test_category_is_part_of_the_key():
    nets = ["VCC_1V0", "VCC_1V1", "VCC_1V2", "SIG0", "SIG1", "SIG2"]
    groups = hb.candidate_groups(_tasks(nets))
    gids = [g["gid"] for g in groups]
    assert "signal|SIG" in gids


def test_same_net_multiple_tasks_counted_once():
    tasks = [FakeTask(conn_id=i, net="D0" if i < 5 else f"D{i - 4}") for i in range(8)]
    # nets: D0 x5, D1, D2, D3 -> 4 distinct nets -> 成组
    groups = hb.candidate_groups(tasks)
    assert len(groups) == 1
    assert len(groups[0]["conn_ids"]) == 8
    assert groups[0]["nets"] == ["D0", "D1", "D2", "D3"]


def test_candidate_groups_does_not_cap_at_16():
    tasks = _tasks([f"DATA{i}" for i in range(20)])
    groups = hb.candidate_groups(tasks)
    assert len(groups) == 1
    assert len(groups[0]["conn_ids"]) == 20


def test_order_independent():
    nets = ["DATA0", "DATA1", "DATA2", "DQ3", "DQ4", "DQ5", "MIPI_DSI_0P",
            "MIPI_DSI_0N", "MIPI_DSI_1"]
    a = hb.candidate_groups([FakeTask(conn_id=i, net=n) for i, n in enumerate(nets)])
    # 打乱输入顺序，conn_id 跟着网络名走
    b = hb.candidate_groups([FakeTask(conn_id=i, net=n) for i, n in reversed(list(enumerate(nets)))])
    assert a == b


def test_known_nets_explicit():
    # 传入的 known 决定 P/N 搭档判定
    tasks = _tasks(["A0P", "A0N", "A1", "A2", "A3"])
    g = hb.candidate_groups(tasks, known_nets=["A0P", "A0N", "A1", "A2", "A3"])[0]
    assert g["nets"] == ["A1", "A2", "A3"]
    # known 里没有 N 搭档时，A0P 不是差分；它名字没有尾号，自成一键 -> 不成组
    assert hb.bus_key("A0P", {"A1", "A2", "A3"}) == "A0P"
    g2 = hb.candidate_groups(tasks, known_nets=["A1", "A2", "A3"])[0]
    assert g2["nets"] == ["A1", "A2", "A3"]
