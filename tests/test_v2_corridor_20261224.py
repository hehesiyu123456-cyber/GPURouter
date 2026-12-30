"""v2.0 战线 3 · 化工厂管廊走廊规划 CPU 单测（2026-12-24）。

覆盖：粗管道膨胀寻路、车道排序解交叉、引导场生成、无可行宽走廊时优雅回退、
GPUROUTER_V2_CORRIDOR=0 逐字节等价守卫，以及 pathfinder 的极薄接线。
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gpurouter.engine import human_corridor as hc  # noqa: E402
from gpurouter.engine import human_overlay as hov  # noqa: E402


class _Anchor:
    def __init__(self, x, y, layers=(0,)):
        self.x, self.y, self.layers = float(x), float(y), tuple(layers)


class _Task:
    def __init__(self, cid, net, a, b, width=5.0):
        self.conn_id = int(cid)
        self.net = str(net)
        self.pad_a, self.pad_b = int(a), int(b)
        self.neck_w = float(width)
        self.tracks = []
        self.vias = []
        self.priority = 50


def _simple_case(n=4, pitch=2.0, gap=3.55, track_w=5.0, blocked=None, ny=61, nx=61):
    """一条水平多线总线：源端在 x=10 竖排，末端在 x=50 竖排，y 顺序相反以测解交叉。"""
    y0 = 10.0
    step = track_w + gap
    anchors = {}
    tasks = []
    # 源端自下而上 0..n-1，末端自上而下，逼出交叉
    for i in range(n):
        ay = y0 + i * step
        by = y0 + (n - 1 - i) * step
        anchors[i] = _Anchor(10.0, ay)
        anchors[100 + i] = _Anchor(50.0, by)
        tasks.append(_Task(i, f"BUS{i}", i, 100 + i, width=track_w))
    group = {"gid": "signal|BUS", "conn_ids": [t.conn_id for t in tasks]}
    if blocked is None:
        blocked = np.zeros((8, ny, nx), dtype=bool)
    return group, tasks, anchors, blocked


def test_corridor_width_formula():
    n, w, clr, margin = 6, 5.0, 3.55, 4.0
    assert hc.corridor_width(n, w, clr, margin) == n * w + (n - 1) * clr + margin
    with pytest.raises(ValueError):
        hc.corridor_width(0, w, clr)


def test_coarse_passable_dilates_half_width():
    blocked = np.zeros((2, 21, 21), dtype=bool)
    blocked[0, 10, 10] = True
    f = hc.COARSE_FACTOR
    p0 = hc.coarse_passable(blocked, 0.0)
    assert p0.shape == (2, 6, 6)
    assert not p0[0, 10 // f, 10 // f]
    assert p0[0, 0, 0]
    p2 = hc.coarse_passable(blocked, 2.0)
    assert not p2[0, 10 // f, 10 // f]
    assert not p2[0, 10 // f, 10 // f - 1]
    assert p2[0, 0, 4]                      # far from the dilated obstacle
    assert p2[1, 10 // f, 10 // f]          # other layer unaffected


def test_trunk_path_avoids_obstacle_and_reports_none():
    p = np.ones((11, 11), dtype=bool)
    p[3:8, 5] = False
    p[:3, 5] = False                        # only a gap at y=8..10
    path = hc.trunk_path(p, (5, 1), (5, 9))
    assert path is not None and path[0] == (5, 1) and path[-1] == (5, 9)
    assert all(p[y, x] for y, x in path)
    p[:, 5] = False
    assert hc.trunk_path(p, (5, 1), (5, 9), max_expansions=1000) is None


def test_lane_order_and_lane_polylines():
    group, tasks, anchors, _ = _simple_case()
    ordered = hc.lane_order(
        [{"conn_id": t.conn_id, "src": (anchors[t.pad_a].x, anchors[t.pad_a].y),
          "dst": (anchors[t.pad_b].x, anchors[t.pad_b].y)} for t in tasks],
        axis=(1.0, 0.0), origin=(10.0, 10.0))
    lanes = [m["lane"] for m in ordered]
    assert lanes == list(range(len(tasks)))
    # 源端 y 越大 lane 越大（法向 +y）
    assert [m["proj"] for m in ordered] == sorted(m["proj"] for m in ordered)
    # 与输入顺序无关
    rev = hc.lane_order(list(reversed([
        {"conn_id": t.conn_id, "src": (anchors[t.pad_a].x, anchors[t.pad_a].y),
         "dst": (anchors[t.pad_b].x, anchors[t.pad_b].y)} for t in tasks])),
        axis=(1.0, 0.0), origin=(10.0, 10.0))
    assert [m["conn_id"] for m in rev] == [m["conn_id"] for m in ordered]
    poly = hc.lane_polylines([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)], (1.0, 0.0), 4, 8.55)
    assert poly[0][0][1] == pytest.approx(-1.5 * 8.55)
    assert poly[3][0][1] == pytest.approx(1.5 * 8.55)
    assert poly[1][1][0] == pytest.approx(10.0)


def test_plan_corridor_success_and_lanes():
    group, tasks, anchors, blocked = _simple_case()
    plan = hc.plan_corridor(group, tasks, anchors, blocked, 2.0, (0.0, 0.0), 6.55, 5.0)
    assert plan is not None
    assert plan["layer"] == 0
    assert plan["width_mil"] == pytest.approx(4 * 5.0 + 3 * 6.55 + 4.0)
    assert len(plan["members"]) == 4
    assert [m["lane"] for m in plan["members"]] == [0, 1, 2, 3]
    assert set(plan["lanes"]) == {0, 1, 2, 3}
    assert len(plan["trunk"]) >= 2


def test_plan_corridor_graceful_fallback_when_no_wide_corridor():
    group, tasks, anchors, blocked = _simple_case()
    # 全板封死时无任何可通行粗格，必优雅回退 HR_BUNDLE
    blocked[:, :, :] = True
    assert hc.plan_corridor(group, tasks, anchors, blocked, 2.0, (0.0, 0.0), 6.55, 5.0,
                            max_expansions=2000) is None
    # 不足 3 根也不成组
    small = {"gid": "signal|BUS", "conn_ids": [0, 1]}
    assert hc.plan_corridor(small, tasks, anchors, np.zeros_like(blocked), 2.0,
                            (0.0, 0.0), 6.55, 5.0) is None


def test_corridor_field_and_avoid_field():
    group, tasks, anchors, blocked = _simple_case()
    plan = hc.plan_corridor(group, tasks, anchors, blocked, 2.0, (0.0, 0.0), 6.55, 5.0)
    assert plan is not None
    fld = hc.corridor_field(plan, 1, 2.0, (0.0, 0.0), (61, 61), 8)
    assert fld["lane"] == 1 and fld["corridor_layer"] == 0
    assert fld["other"] == pytest.approx(hc.OTHER_LAYER_MULT)
    assert fld["rings"] and len(fld["rings"]) == 1
    li, ys, xs, mult = fld["rings"][0]
    assert li == 0 and mult == pytest.approx(hc.LANE_MULT)
    assert ys.size > 0 and ys.dtype == np.int32
    # CostOverlay 接受该 rings / other 且不修改历史网格
    base = np.ones((8, 61, 61), dtype=np.float32)
    ov = hov.CostOverlay(np, base.shape)
    eff = ov.effective(base, (0, 0, 60, 60), rings=fld["rings"], other=fld["other"])
    assert np.all(base == 1.0)
    assert float(eff[0, ys[0], xs[0]]) == pytest.approx(
        hc.LANE_MULT * hc.OTHER_LAYER_MULT, rel=1e-5)
    assert float(eff[3, 0, 0]) == pytest.approx(hc.OTHER_LAYER_MULT, rel=1e-5)

    av = hc.avoid_field(plan, 2.0, (0.0, 0.0), (61, 61))
    assert av["layer"] == 0 and av["other"] == pytest.approx(hc.AVOID_MULT)
    assert av["mask"].shape == (61, 61) and av["mask"].any()


def test_env_switch_default_off_and_opt_in(monkeypatch):
    monkeypatch.delenv(hc.ENV_FLAG, raising=False)
    assert hc.enabled() is False
    for val in ("0", "true", "2", ""):
        monkeypatch.setenv(hc.ENV_FLAG, val)
        assert hc.enabled() is False
    monkeypatch.setenv(hc.ENV_FLAG, "1")
    assert hc.enabled() is True


def test_all_off_byte_identical_overlay_guard():
    """所有开关=0 时 CostOverlay 返回历史网格同一对象，且管廊零介入。"""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.delenv(hc.ENV_FLAG, raising=False)
    hist = np.arange(8 * 61 * 61, dtype=np.float32).reshape(8, 61, 61)
    ov = hov.CostOverlay(np, hist.shape)
    assert ov.effective(hist, (0, 0, 60, 60)) is hist
    assert not hc.enabled()
    monkeypatch.undo()


def test_pathfinder_thin_wiring_off_path_unchanged():
    pf = os.path.join(ROOT, "gpurouter", "engine", "pathfinder.py")
    src = open(pf, "r", encoding="utf-8").read()
    assert "from . import human_corridor as _hc" in src
    assert '_hc_on = _hc.enabled()' in src
    assert 'GPUROUTER_V2_CORRIDOR' in src
    # three locked files untouched
    locked = ("gpurouter/drc/exact_drc.py", "tests/test_framework_c0.py",
              "gpurouter/core/license_guard.py")
    expected = {
        "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
        "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
        "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
    }
    for rel in locked:
        h = hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()
        assert h == expected[rel], rel


def test_env_preflight_registers_switch():
    txt = open(os.path.join(ROOT, "scripts", "env_preflight.py"), "r", encoding="utf-8").read()
    assert '"GPUROUTER_V2_CORRIDOR"' in txt


def test_end_to_end_cpu_corridor_on_changes_routes_and_records_stats():
    """纯 CPU 合成板：HR_BUNDLE=1 无管廊 vs 有管廊，引导场实际参与并改变布线结果。"""
    import math
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import test_pkgB_wiring_fields_20261222 as h  # noqa: E402
    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.core.license_guard import DevUnrestrictedPolicy
    from gpurouter.core.plugin_bus import PluginBus
    from gpurouter.engine import pathfinder as pf
    from gpurouter.engine.fanout import plan_board_fanout
    from gpurouter.engine.plane_aware import plan_plane_access
    from gpurouter.gpu.context import ComputeContext

    def _run(cor_on):
        mp = pytest.MonkeyPatch()
        try:
            for key in ("GPUROUTER_HR_ORDER", "GPUROUTER_HR_DIFF", "GPUROUTER_FIX_TIER_PENALTY_RESTORE"):
                mp.delenv(key, raising=False)
            mp.setenv("GPUROUTER_HR_BUNDLE", "1")
            if cor_on:
                mp.setenv(hc.ENV_FLAG, "1")
            else:
                mp.delenv(hc.ENV_FLAG, raising=False)
            board = h._board()
            cs = ConstraintsSet.from_board_defaults(board)
            cs.compile_electrical(board)
            ctx = ComputeContext(prefer_gpu=False)
            x0, y0, _x1, _y1 = board.bounds
            fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
            rep = plan_plane_access(board, cs, fan)
            return pf.run_pathfinder_routing(
                board=board, constraints=cs, fanout=fan, ctx=ctx,
                license_policy=DevUnrestrictedPolicy(), bus=PluginBus(),
                pitch_mil=2.0, via_cost=h.BASE_VIA, max_iters=6,
                strict_legalize=True, plane_pad_ids=rep.plane_pad_ids)
        finally:
            mp.undo()

    off, on = _run(False), _run(True)
    c = on[3]["hr_route"]["corridor"]
    assert c["enabled"] is True and c["planned"] >= 1 and c["members"] >= hc.MIN_GROUP_MEMBERS
    assert c["fields"] >= 1
    assert h._segs(off[0], off[1]) != h._segs(on[0], on[1])


def test_corridor_only_switch_does_not_alter_baseline_path():
    """GPUROUTER_V2_CORRIDOR=1 单独开（HR_BUNDLE=0）时管廊不参与引导，基线逐字节不变。"""
    import math
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import test_pkgB_wiring_fields_20261222 as h  # noqa: E402
    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.core.license_guard import DevUnrestrictedPolicy
    from gpurouter.core.plugin_bus import PluginBus
    from gpurouter.engine import pathfinder as pf
    from gpurouter.engine.fanout import plan_board_fanout
    from gpurouter.engine.plane_aware import plan_plane_access
    from gpurouter.gpu.context import ComputeContext

    def _run(cor_on):
        mp = pytest.MonkeyPatch()
        try:
            for key in ("GPUROUTER_HR_ORDER", "GPUROUTER_HR_DIFF", "GPUROUTER_HR_BUNDLE",
                        "GPUROUTER_FIX_TIER_PENALTY_RESTORE"):
                mp.delenv(key, raising=False)
            if cor_on:
                mp.setenv(hc.ENV_FLAG, "1")
            else:
                mp.delenv(hc.ENV_FLAG, raising=False)
            board = h._board()
            cs = ConstraintsSet.from_board_defaults(board)
            cs.compile_electrical(board)
            ctx = ComputeContext(prefer_gpu=False)
            x0, y0, _x1, _y1 = board.bounds
            fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
            rep = plan_plane_access(board, cs, fan)
            return pf.run_pathfinder_routing(
                board=board, constraints=cs, fanout=fan, ctx=ctx,
                license_policy=DevUnrestrictedPolicy(), bus=PluginBus(),
                pitch_mil=2.0, via_cost=h.BASE_VIA, max_iters=6,
                strict_legalize=True, plane_pad_ids=rep.plane_pad_ids)
        finally:
            mp.undo()

    off, on = _run(False), _run(True)
    assert h._segs(off[0], off[1]) == h._segs(on[0], on[1])


def test_adaptive_sector_snaps_rescues_offset_endpoints():
    """真实密板常见：出入口重心被宽膨胀障碍挡住，需扩大端点扇区才能找到宽走廊。"""
    p = np.ones((41, 41), dtype=bool)
    # 把标准 2 格吸附半径内的端点完全围死，只在 5 格外留通道
    p[18:23, 18:23] = False
    start, goal = (20, 20), (20, 30)
    assert hc.trunk_path(p, start, goal) is None
    rescued = hc.trunk_path_with_snaps(p, start, goal, max_snap_radius=hc.SNAP_SECTOR_MAX_RADIUS)
    assert rescued is not None and rescued[0] != start
    assert all(p[y, x] for y, x in rescued)

    # 完全孤立起点时仍优雅回退 None
    p[:] = True
    p[19:22, 19:22] = False
    p[20, 20] = True
    assert hc.trunk_path_with_snaps(p, start, goal, max_snap_radius=4) is None


def test_trunk_path_with_snaps_preserves_standard_shortcut():
    """标准 2 格吸附能找到路时，自适应寻路直接返回同一路径，零额外开销。"""
    p = np.ones((11, 11), dtype=bool)
    p[3:8, 5] = False
    p[:3, 5] = False
    std = hc.trunk_path(p, (5, 1), (5, 9))
    assert std is not None
    assert hc.trunk_path_with_snaps(p, (5, 1), (5, 9)) == std


def test_diagonal_lane_order_and_offsets():
    members = [{"conn_id": i, "src": (0.0, float(i) * 10.0), "dst": (100.0, float(i) * 10.0)}
               for i in range(4)]
    ordered = hc.lane_order(members, axis=(1.0, 1.0), origin=(0.0, 0.0))
    assert [m["lane"] for m in ordered] == [0, 1, 2, 3]
    pts = [(0.0, 0.0), (100.0, 100.0)]
    lanes = hc.lane_polylines(pts, (1.0, 1.0), 4, 8.55)
    # 法向为 (-1/sqrt2, +1/sqrt2)，lane 0 应在右下，lane 3 在左上
    assert lanes[0][0][0] > 0 and lanes[0][0][1] < 0
    assert lanes[3][0][0] < 0 and lanes[3][0][1] > 0
