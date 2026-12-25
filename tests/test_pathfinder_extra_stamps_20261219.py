"""正式单测 · 布线前「逐网额外间距印章」补丁 A（线性去重）+ 补丁 B（惰性驻留）。

合入 pathfinder.py 的 2026-12-19 补丁后，此文件进源码目录 tests\\。
全程处理器上运行：numpy 后端（ComputeContext(prefer_gpu=False)），不碰显卡，
不设任何 GPUROUTER_* 开关（CUDA_VISIBLE_DEVICES 由运行方置空，本文件兜底置空）。

覆盖
- A：``_dedup_sum_lin_numpy_pair`` 与参考实现
  （``np.unique(lin_all, return_inverse=True)`` + ``np.bincount(inv, weights=cnt_all).astype(np.int16)``）
  在随机、重复密集、含 0 权重、单元素、空输入、大键值（接近 2^31，走参考回退分支）、
  板级密度（直方图分支）等输入下，键数组与和数组逐元素、dtype 完全相同。
- B：最小合成场上 ``_build_per_net_extra_stamps`` 之后 ``*_dev`` 无、``*_cpu`` 有；
  ``ensure_extra_stamps_dev`` 后 ``*_dev`` 内容等于母本经 ``xp.asarray`` 的结果；
  ``release_extra_stamps_dev`` 后 ``*_dev`` 无、``*_cpu`` 不变；再次 ensure 与第一次
  逐元素相同；重复 ensure 幂等；对没上传过的网 release 不报错；
  另用 ``ExactStaticField.__new__`` + 手工字段的轻量替身重复验证三个方法本体；
  开关全关的生产 run 里 ``stats`` **没有** ``extra_stamps_lazy`` 键（计数只住在
  ``sfield.extra_stamp_lazy_stats`` 上——合入守卫测试要求 stats 与合入前逐键相同）。
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from gpurouter.gpu.context import ComputeContext
from gpurouter.engine import pathfinder as pf


# --------------------------------------------------------------------------- #
# 补丁 A · 与参考实现逐元素、dtype 等价
# --------------------------------------------------------------------------- #

def _reference_merge(lin_all, cnt_all, nx):
    """被替换的内联参考实现（pathfinder.py 原 526-533 行的语义）。"""
    uniq, inv = np.unique(lin_all, return_inverse=True)
    summed = np.bincount(inv, weights=cnt_all).astype(np.int16)
    return uniq, summed, (uniq // nx).astype(np.int32), (uniq % nx).astype(np.int32)


def _patched_merge(lin_all, cnt_all, nx):
    uniq, summed = pf._dedup_sum_lin_numpy_pair(lin_all, cnt_all)
    return uniq, summed, (uniq // nx).astype(np.int32), (uniq % nx).astype(np.int32)


def _assert_merge_equal(lin_all, cnt_all, nx):
    ru, rs, ry, rx = _reference_merge(lin_all, cnt_all, nx)
    pu, ps, py, px = _patched_merge(lin_all, cnt_all, nx)
    assert np.array_equal(ru, pu) and ru.dtype == pu.dtype == np.int64
    assert np.array_equal(rs, ps) and ps.dtype == np.int16
    assert np.array_equal(ry, py) and py.dtype == np.int32
    assert np.array_equal(rx, px) and px.dtype == np.int32


def test_a_random_inputs_match_reference():
    rng = np.random.default_rng(20261219)
    for trial in range(10):
        grid = int(rng.integers(16, 200_001))
        n = int(rng.integers(1, 30_001))
        lin = rng.integers(0, grid, size=n).astype(np.int64)
        cnt = rng.random(size=n) * 40.0
        _assert_merge_equal(lin, cnt, int(rng.integers(2, grid + 1)))


def test_a_duplicate_dense_input_matches_reference():
    rng = np.random.default_rng(7)
    lin = rng.integers(0, 64, size=120_000).astype(np.int64)      # 每键大量重复
    cnt = rng.integers(1, 500, size=120_000).astype(np.float64)
    _assert_merge_equal(lin, cnt, 8)


def test_a_zero_weight_keys_are_kept_like_reference():
    lin = np.array([3, 7, 3, 9, 7], dtype=np.int64)
    cnt = np.array([0.0, 0.0, 0.0, 2.0, 0.0])                     # 3/7 的和恰为 0
    _assert_merge_equal(lin, cnt, 10)                             # 参考实现保留零和键


def test_a_single_element_and_empty_inputs_match_reference():
    _assert_merge_equal(np.array([0], dtype=np.int64), np.array([1.0]), 10)
    _assert_merge_equal(np.zeros((0,), dtype=np.int64), np.zeros((0,)), 10)
    _assert_merge_equal(np.array([5, 5, 5], dtype=np.int64), np.array([1.0, 1.0, 1.0]), 10)


def test_a_large_keys_near_2pow31_use_exact_reference_branch():
    """键空间接近 2^31 时直方图会膨胀成 ~16 GB，helper 必须走参考回退分支
    （等价由构造保证），而不是分配 O(max_key) 内存。"""
    rng = np.random.default_rng(31)
    hi = (1 << 31) - 1
    lin = rng.integers(hi - 500, hi + 1, size=400).astype(np.int64)
    cnt = np.ones(400, dtype=np.float64)
    _assert_merge_equal(lin, cnt, 1 << 20)
    # 回退门槛真实存在：稀疏键空间不给直方图分配
    assert int(lin.max()) + 1 > max(4 * lin.size, pf._DEDUP_HISTOGRAM_CELL_BUDGET)


def test_a_board_density_input_matches_reference_on_histogram_branch():
    """板级密度（键空间 ~6.6M、n ~2M，M4 量级）必须走线性直方图分支。"""
    rng = np.random.default_rng(4)
    grid = 6_600_000
    n = 2_000_000
    lin = rng.integers(0, grid, size=n).astype(np.int64)
    cnt = np.ones(n, dtype=np.float64)
    assert grid <= max(4 * n, pf._DEDUP_HISTOGRAM_CELL_BUDGET)    # 确认走直方图分支
    _assert_merge_equal(lin, cnt, 3000)


def test_a_real_rasterised_counts_stay_positive():
    """生产输入是每格命中数（>=1），直方图的 presence 语义与参考实现一致。"""
    rng = np.random.default_rng(11)
    lin = rng.integers(0, 4_000, size=200_000).astype(np.int64)
    cnt = rng.integers(1, 64, size=200_000).astype(np.float64)
    _assert_merge_equal(lin, cnt, 100)


# --------------------------------------------------------------------------- #
# 补丁 B · 惰性驻留（合成最小场 + __new__ 轻量替身）
# --------------------------------------------------------------------------- #

class _FakePad:
    def __init__(self, pad_id, x, y, radius, drill, layers, net):
        from shapely.geometry import Point
        self.pad_id, self.x, self.y = pad_id, x, y
        self.drill_diameter, self.layers, self.net = drill, layers, net
        self.shape_geom = Point(x, y).buffer(radius, quad_segs=8)   # 稳定对象（prep_cache 按 id 键）


class _FakeSeg:
    def __init__(self, net, layer, pts):
        from shapely.geometry import LineString
        self.net, self.layer = net, layer
        self._geom = LineString(pts)                                # to_geom 只建一次

    def to_geom(self):
        return self._geom


class _FakeVia:
    def __init__(self, net, x, y, drill, l0, l1):
        from shapely.geometry import Point
        self.net, self.x, self.y, self.drill = net, x, y, drill
        self.start_layer, self.end_layer = l0, l1
        self._geom = Point(x, y).buffer(drill * 0.9, quad_segs=8)

    def copper_geom(self):
        return self._geom


class _FakeBoard:
    num_layers = 4
    bounds = (0.0, 0.0, 160.0, 120.0)

    def __init__(self):
        self.pads = [
            _FakePad(1, 20.0, 20.0, 6.0, 4.0, (0, 1), "F1"),
            _FakePad(2, 140.0, 20.0, 6.0, 4.0, (0, 1), "S1"),
            _FakePad(3, 20.0, 100.0, 8.0, 5.0, (2, 3), "F2"),
            _FakePad(5, 80.0, 60.0, 4.0, 0.0, (0, 1, 2, 3), "F1"),
        ]
        self.fixed_tracks = [
            _FakeSeg("F1", 0, [(10.0, 40.0), (150.0, 40.0)]),
            _FakeSeg("S1", 1, [(30.0, 70.0), (60.0, 70.0), (60.0, 90.0)]),
        ]
        self.fixed_vias = [
            _FakeVia("F1", 50.0, 30.0, 4.0, 0, 1),
            _FakeVia("F2", 110.0, 80.0, 5.0, 1, 3),
        ]


class _FakeFanout:
    def __init__(self):
        self.tracks = [_FakeSeg("F2", 3, [(12.0, 12.0), (50.0, 12.0)])]
        self.vias = [_FakeVia("F1", 90.0, 110.0, 4.0, 0, 0)]


class _FakeNC:
    def __init__(self, extra_mil):
        self.extra_clearance_mil = extra_mil


class _FakeConstraints:
    def __init__(self):
        self.per_net = {"S1": _FakeNC(3.0), "S2": _FakeNC(0.0), "S3": _FakeNC(1.5)}

    def repel_pairs(self):
        return [("S1", "F1", 6.0)]

    def repel_from_roles(self):  # 兼容潜在读取；返回空
        return []


SENSITIVE_NETS = ("S1", "S3")


def _make_field():
    ctx = ComputeContext(prefer_gpu=False)
    field = pf.ExactStaticField(_FakeBoard(), _FakeFanout(), ctx, pitch_mil=2.0)
    field._build_per_net_extra_stamps(_FakeConstraints())
    return field


def _snapshot_master(field, net):
    neck = field.net_extra_neck_stamps_cpu.get(net, [])
    via = field.net_extra_via_stamps_cpu.get(net, [])
    return (
        [(li, np.array(ys), np.array(xs), np.array(c)) for li, ys, xs, c in neck],
        [(np.array(ys), np.array(xs), np.array(c)) for ys, xs, c in via],
    )


def test_b_build_leaves_stamps_on_cpu_and_dev_empty():
    field = _make_field()
    for net in SENSITIVE_NETS:
        assert net not in field.net_extra_neck_stamps_dev
        assert net not in field.net_extra_via_stamps_dev
        neck = field.net_extra_neck_stamps_cpu.get(net, [])
        assert neck, "构建后宿主母本缺失"
        for li, ys, xs, cnts in neck:
            assert isinstance(ys, np.ndarray)
            assert ys.dtype == np.int32 and xs.dtype == np.int32 and cnts.dtype == np.int16
    assert field.extra_stamp_lazy_stats["sensitive_nets"] == len(SENSITIVE_NETS)


def test_b_ensure_uploads_master_content_via_xp_asarray():
    field = _make_field()
    ctx_xp = field.ctx.xp
    for net in SENSITIVE_NETS:
        field.ensure_extra_stamps_dev(net)
        dev_neck = field.net_extra_neck_stamps_dev.get(net, [])
        cpu_neck = field.net_extra_neck_stamps_cpu.get(net, [])
        assert dev_neck, "ensure 后 _dev 里没有该网"
        assert len(dev_neck) == len(cpu_neck)
        for (li_d, ys_d, xs_d, c_d), (li_c, ys_c, xs_c, c_c) in zip(dev_neck, cpu_neck):
            assert li_d == li_c
            assert np.array_equal(np.asarray(ys_d), np.asarray(ctx_xp.asarray(ys_c)))
            assert np.array_equal(np.asarray(xs_d), np.asarray(ctx_xp.asarray(xs_c)))
            assert np.array_equal(np.asarray(c_d), np.asarray(ctx_xp.asarray(c_c)))
        dev_via = field.net_extra_via_stamps_dev.get(net, [])
        cpu_via = field.net_extra_via_stamps_cpu.get(net, [])
        assert len(dev_via) == len(cpu_via)
        for (ys_d, xs_d, c_d), (ys_c, xs_c, c_c) in zip(dev_via, cpu_via):
            assert np.array_equal(np.asarray(ys_d), np.asarray(ctx_xp.asarray(ys_c)))
            assert np.array_equal(np.asarray(xs_d), np.asarray(ctx_xp.asarray(xs_c)))
            assert np.array_equal(np.asarray(c_d), np.asarray(ctx_xp.asarray(c_c)))


def test_b_release_drops_dev_but_keeps_cpu_master():
    field = _make_field()
    net = SENSITIVE_NETS[0]
    before = _snapshot_master(field, net)
    field.ensure_extra_stamps_dev(net)
    field.release_extra_stamps_dev(net)
    assert net not in field.net_extra_neck_stamps_dev
    assert net not in field.net_extra_via_stamps_dev
    after = _snapshot_master(field, net)
    for (li_a, ys_a, xs_a, c_a), (li_b, ys_b, xs_b, c_b) in zip(before[0], after[0]):
        assert li_a == li_b
        assert np.array_equal(ys_a, ys_b) and np.array_equal(xs_a, xs_b)
        assert np.array_equal(c_a, c_b)
    assert len(before[1]) == len(after[1])


def test_b_re_ensure_reproduces_first_upload_exactly():
    field = _make_field()
    net = SENSITIVE_NETS[0]
    field.ensure_extra_stamps_dev(net)
    first_dev = [
        (li, np.array(ys), np.array(xs), np.array(c))
        for li, ys, xs, c in field.net_extra_neck_stamps_dev.get(net, [])
    ]
    field.release_extra_stamps_dev(net)
    field.ensure_extra_stamps_dev(net)
    second_dev = [
        (li, np.array(ys), np.array(xs), np.array(c))
        for li, ys, xs, c in field.net_extra_neck_stamps_dev.get(net, [])
    ]
    assert len(first_dev) == len(second_dev)
    for (li_a, ys_a, xs_a, c_a), (li_b, ys_b, xs_b, c_b) in zip(first_dev, second_dev):
        assert li_a == li_b
        assert np.array_equal(ys_a, ys_b) and np.array_equal(xs_a, xs_b)
        assert np.array_equal(c_a, c_b)


def test_b_ensure_is_idempotent():
    field = _make_field()
    net = SENSITIVE_NETS[0]
    field.ensure_extra_stamps_dev(net)
    uploads = field.extra_stamp_lazy_stats["uploads"]
    lst_first = field.net_extra_neck_stamps_dev.get(net, [])
    field.ensure_extra_stamps_dev(net)
    field.ensure_extra_stamps_dev(net)
    assert field.extra_stamp_lazy_stats["uploads"] == uploads
    assert field.net_extra_neck_stamps_dev.get(net, []) is lst_first


def test_b_release_unknown_net_is_a_noop():
    field = _make_field()
    field.release_extra_stamps_dev("S1")            # 从未 ensure 过：不报错
    field.release_extra_stamps_dev("不存在的网")
    assert field.extra_stamp_lazy_stats["releases"] == 0


def test_b_never_routed_net_stays_unuploaded():
    field = _make_field()
    field.ensure_extra_stamps_dev(SENSITIVE_NETS[0])
    other = SENSITIVE_NETS[1]
    assert other not in field.net_extra_neck_stamps_dev
    assert other not in field.net_extra_via_stamps_dev
    assert field.net_extra_neck_stamps_cpu.get(other), "未路由网的母本缺失"


# ---- ExactStaticField.__new__ + 手工字段：把方法当普通方法测 ---------------- #

def _make_bare_field():
    field = pf.ExactStaticField.__new__(pf.ExactStaticField)
    field.ctx = ComputeContext(prefer_gpu=False)
    field.net_extra_neck_stamps_dev = {}
    field.net_extra_via_stamps_dev = {}
    field.net_extra_neck_stamps_cpu = {"N1": [(2, np.array([1, 2, 3], dtype=np.int32),
                                                 np.array([4, 5, 6], dtype=np.int32),
                                                 np.array([1, 1, 2], dtype=np.int16))]}
    field.net_extra_via_stamps_cpu = {"N1": [(np.array([7], dtype=np.int32),
                                              np.array([8], dtype=np.int32),
                                              np.array([3], dtype=np.int16))]}
    field._extra_stamps_uploaded = set()
    field.extra_stamp_lazy_stats = {"sensitive_nets": 0, "uploads": 0, "releases": 0, "upload_sec": 0.0}
    return field


def test_b_bare_ensure_upload_matches_xp_asarray_of_master():
    field = _make_bare_field()
    xp = field.ctx.xp
    field.ensure_extra_stamps_dev("N1")
    neck = field.net_extra_neck_stamps_dev["N1"]
    assert len(neck) == 1
    li, ys, xs, c = neck[0]
    assert li == 2
    m_ys, m_xs, m_c = field.net_extra_neck_stamps_cpu["N1"][0][1:]
    assert np.array_equal(np.asarray(ys), np.asarray(xp.asarray(m_ys)))
    assert np.array_equal(np.asarray(xs), np.asarray(xp.asarray(m_xs)))
    assert np.array_equal(np.asarray(c), np.asarray(xp.asarray(m_c)))
    via = field.net_extra_via_stamps_dev["N1"]
    assert len(via) == 1
    assert field.extra_stamp_lazy_stats["uploads"] == 1


def test_b_bare_release_then_re_ensure_identical_and_idempotent():
    field = _make_bare_field()
    field.ensure_extra_stamps_dev("N1")
    first = [(li, np.array(ys), np.array(xs), np.array(c))
             for li, ys, xs, c in field.net_extra_neck_stamps_dev["N1"]]
    field.release_extra_stamps_dev("N1")
    assert "N1" not in field.net_extra_neck_stamps_dev
    assert "N1" not in field.net_extra_via_stamps_dev
    master_before = field.net_extra_neck_stamps_cpu["N1"]
    field.ensure_extra_stamps_dev("N1")
    second = [(li, np.array(ys), np.array(xs), np.array(c))
              for li, ys, xs, c in field.net_extra_neck_stamps_dev["N1"]]
    assert len(first) == len(second)
    for (li_a, ys_a, xs_a, c_a), (li_b, ys_b, xs_b, c_b) in zip(first, second):
        assert li_a == li_b
        assert np.array_equal(ys_a, ys_b) and np.array_equal(xs_a, xs_b)
        assert np.array_equal(c_a, c_b)
    uploads_now = field.extra_stamp_lazy_stats["uploads"]
    field.ensure_extra_stamps_dev("N1")
    field.ensure_extra_stamps_dev("N1")
    assert field.extra_stamp_lazy_stats["uploads"] == uploads_now
    field.release_extra_stamps_dev("N2")            # 未上传过的网：不报错
    assert field.extra_stamp_lazy_stats["releases"] == 1
    assert field.net_extra_neck_stamps_cpu["N1"] is master_before   # 母本引用未变、内容未动


# ---- 开关全关的生产 run：stats 不得新增任何键（守卫测试的口径） ------------- #

def test_b_production_stats_have_no_extra_stamps_lazy_key():
    """run_pathfinder_routing 的 stats 与合入前逐键相同（既有守卫测试
    test_switches_off_is_the_*_pathfinder 按这个口径比较），因此补丁 B 的
    计数只能住在 ``sfield.extra_stamp_lazy_stats``，不得进 stats。"""
    import math

    from shapely.geometry import box

    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, build_standard_stackup
    from gpurouter.core.license_guard import DevUnrestrictedPolicy
    from gpurouter.core.plugin_bus import PluginBus
    from gpurouter.engine.fanout import plan_board_fanout
    from gpurouter.engine.plane_aware import plan_plane_access

    rules = GlobalDesignRules(
        clearance_pad_track=4.0, clearance_track_track=4.0, clearance_via_track=4.0,
        clearance_via_via=4.0, clearance_hole_track=7.0, clearance_hole_hole=12.0,
        clearance_keepout=8.0, clearance_copper_edge=10.0, track_width_default=10.0,
        track_width_min=5.0, power_width_default=20.0, via_diameter_default=12.0,
        via_drill_default=6.0,
    )
    board = BoardIR(name="extra_stamps_no_stats_key", outline=box(0.0, 0.0, 520.0, 300.0),
                    layers=build_standard_stackup(4), rules=rules)
    for pid, (net, x, y) in enumerate([("SIG_A", 60.0, 40.0), ("SIG_A", 200.0, 40.0),
                                       ("SIG_B", 60.0, 260.0), ("SIG_B", 200.0, 260.0)]):
        geom = box(x - 12.0, y - 12.0, x + 12.0, y + 12.0)
        board.pads.append(Pad(pad_id=pid, ref=f"R{pid + 1}.1", component=f"R{pid + 1}",
                              pin_number="1", net=net, x=x, y=y, layers=(0,), shape_geom=geom))
        board.nets.setdefault(net, []).append(pid)
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    ctx = ComputeContext(prefer_gpu=False)
    x0, y0, _x1, _y1 = board.bounds
    fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
    rep = plan_plane_access(board, cs, fan)
    tracks, vias, unrouted, stats = pf.run_pathfinder_routing(
        board=board, constraints=cs, fanout=fan,
        ctx=ctx, license_policy=DevUnrestrictedPolicy(), bus=PluginBus(),
        pitch_mil=2.0, via_cost=38.0, max_iters=2, strict_legalize=True,
        plane_pad_ids=rep.plane_pad_ids,
    )
    assert "extra_stamps_lazy" not in stats
    assert {"total_tasks", "batch_routing", "c3_multi_width"} <= set(stats)   # 正常 stats 形状
