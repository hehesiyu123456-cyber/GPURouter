"""human_bundle 的环带代价场测试：环带距离、去重、clamp。纯 CPU。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

SRC = str(Path(__file__).resolve().parents[1])
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from gpurouter.engine import human_bundle as hb  # noqa: E402


def _dist_to_seg(px, py, x0, y0, x1, y1):
    vx, vy = x1 - x0, y1 - y0
    dd = vx * vx + vy * vy
    if dd <= 0:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * vx + (py - y0) * vy) / dd))
    return math.hypot(px - (x0 + t * vx), py - (y0 + t * vy))


def _check_ring(field, segs, lo, hi, pitch, origin=(0.0, 0.0)):
    """环带格子集合 == 网格里距离落在 [lo, hi] 的格子集合。"""
    ox, oy = origin
    got = set()
    for li, (ys, xs) in field["ring"].items():
        for y, x in zip(ys.tolist(), xs.tolist()):
            got.add((li, y, x))
    want = set()
    for li, x0, y0, x1, y1 in segs:
        for gy in range(-5, 60):
            for gx in range(-5, 60):
                px = ox + gx * pitch
                py = oy + gy * pitch
                d = _dist_to_seg(px, py, x0, y0, x1, y1)
                if lo - 1e-9 <= d <= hi + 1e-9:
                    want.add((li, gy, gx))
    assert got == want


def test_ring_basic_distance():
    pitch = 5.0
    segs = [(0, 0.0, 50.0, 200.0, 50.0)]
    f = hb.ring_field(segs, ring_dist=20.0, ring_halfwidth=2.5,
                      mult_ring=0.7, mult_other=1.0, pitch=pitch)
    assert f["mult_ring"] == 0.7 and f["mult_other"] == 1.0
    assert set(f["ring"]) == {0}
    ys, xs = f["ring"][0]
    # 所有格子到中心线的距离都在 [17.5, 22.5]
    for y, x in zip(ys.tolist(), xs.tolist()):
        d = _dist_to_seg(x * pitch, y * pitch, 0.0, 50.0, 200.0, 50.0)
        assert 17.5 - 1e-9 <= d <= 22.5 + 1e-9
    # 中心线上（距离 0）和很远处的格子都不在环里
    cells = set(zip(ys.tolist(), xs.tolist()))
    assert (10, 10) not in cells      # y=50mil 中心线本身
    assert (10, 40) not in cells      # y=200mil，d=150


def test_ring_matches_bruteforce():
    pitch = 4.0
    segs = [(0, 0.0, 0.0, 120.0, 60.0), (1, 40.0, 10.0, 40.0, 90.0)]
    f = hb.ring_field(segs, 12.0, 2.0, 0.7, 1.0, pitch)
    _check_ring(f, segs, 10.0, 14.0, pitch)


def test_ring_no_duplicates_and_sorted():
    pitch = 5.0
    # 两根重叠的线段 -> 环带格子必须去重
    segs = [(0, 0.0, 50.0, 200.0, 50.0), (0, 0.0, 50.0, 200.0, 50.0),
            (0, 10.0, 50.0, 210.0, 50.0)]
    f = hb.ring_field(segs, 20.0, 2.5, 0.7, 1.0, pitch)
    ys, xs = f["ring"][0]
    pairs = list(zip(ys.tolist(), xs.tolist()))
    assert len(pairs) == len(set(pairs))
    assert pairs == sorted(pairs)
    assert ys.dtype == np.int32 and xs.dtype == np.int32


def test_ring_multilayer_separated():
    pitch = 5.0
    segs = [(0, 0.0, 50.0, 100.0, 50.0), (3, 0.0, 50.0, 100.0, 50.0)]
    f = hb.ring_field(segs, 20.0, 2.5, 0.7, 1.0, pitch)
    assert sorted(f["ring"]) == [0, 3]


def test_ring_origin_and_bounds():
    pitch = 5.0
    # 网格原点偏到 (1000, 2000)，并裁到 40x20 格
    segs = [(0, 1000.0, 2000.0, 1100.0, 2000.0)]
    f = hb.ring_field(segs, 20.0, 2.5, 0.7, 1.0, pitch,
                      origin=(1000.0, 2000.0), bounds=(40, 20))
    ys, xs = f["ring"][0]
    assert ys.min() >= 0 and ys.max() <= 19
    assert xs.min() >= 0 and xs.max() <= 39
    # 环心在 y = ±20mil -> gy = ±4；正方向在界内，负方向被裁掉
    assert 4 in set(ys.tolist())


def test_ring_empty_segments():
    f = hb.ring_field([], 20.0, 2.5, 0.7, 1.0, 5.0)
    assert f["ring"] == {}
    assert f["mult_ring"] == 0.7


def test_ring_bad_pitch():
    try:
        hb.ring_field([(0, 0.0, 0.0, 10.0, 0.0)], 5.0, 1.0, 0.7, 1.0, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("pitch<=0 必须报错")


def test_ring_diagonal_segment():
    pitch = 5.0
    segs = [(0, 0.0, 0.0, 100.0, 100.0)]
    f = hb.ring_field(segs, 10.0, 2.5, 0.7, 1.0, pitch)
    ys, xs = f["ring"][0]
    for y, x in zip(ys.tolist(), xs.tolist()):
        d = _dist_to_seg(x * pitch, y * pitch, 0.0, 0.0, 100.0, 100.0)
        assert 7.5 - 1e-9 <= d <= 12.5 + 1e-9


def test_ring_order_independent():
    pitch = 5.0
    a = [(0, 0.0, 50.0, 200.0, 50.0), (0, 100.0, 80.0, 300.0, 120.0),
         (1, 10.0, 10.0, 90.0, 10.0)]
    f1 = hb.ring_field(a, 20.0, 2.5, 0.7, 1.0, pitch)
    f2 = hb.ring_field(list(reversed(a)), 20.0, 2.5, 0.7, 1.0, pitch)
    for li in f1["ring"]:
        assert np.array_equal(f1["ring"][li][0], f2["ring"][li][0])
        assert np.array_equal(f1["ring"][li][1], f2["ring"][li][1])


# --- clamp / attract_field ------------------------------------------------


def test_clamp():
    assert hb.clamp_attract_mult(0.7) == 0.7
    assert hb.clamp_attract_mult(0.5) == 0.6      # 下限
    assert hb.clamp_attract_mult(0.1) == 0.6
    assert hb.clamp_attract_mult(0.6) == 0.6
    assert hb.clamp_attract_mult(1.2) == 1.0      # 上限：只折扣不惩罚
    assert hb.clamp_attract_mult(1.0) == 1.0
    assert hb.clamp_attract_mult(0.7, floor=0.8) == 0.8


def test_attract_field_geometry():
    pitch = 5.0
    segs = [(0, 0.0, 50.0, 200.0, 50.0)]
    f = hb.attract_field(segs, width_mil=6.0, pitch=pitch, spacing_mil=18.0)
    # 环心 = 3 + 18 = 21mil；半厚 = 2.5mil（一个格子厚）
    assert f["ring_dist"] == 21.0
    assert f["halfwidth_mil"] == 2.5
    assert f["mult_ring"] == 0.7
    assert f["mult_other"] == 1.0
    ys, xs = f["ring"][0]
    for y, x in zip(ys.tolist(), xs.tolist()):
        d = _dist_to_seg(x * pitch, y * pitch, 0.0, 50.0, 200.0, 50.0)
        assert 18.5 - 1e-9 <= d <= 23.5 + 1e-9


def test_attract_field_default_mult_is_07_and_floored():
    segs = [(0, 0.0, 50.0, 200.0, 50.0)]
    f = hb.attract_field(segs, 6.0, 5.0, 18.0, mult_ring=0.3)
    assert f["mult_ring"] == 0.6
    f2 = hb.attract_field(segs, 6.0, 5.0, 18.0)
    assert f2["mult_ring"] == 0.7


def test_attract_field_explicit_halfwidth():
    f = hb.attract_field([(0, 0.0, 0.0, 100.0, 0.0)], 6.0, 5.0, 18.0, halfwidth_mil=10.0)
    assert f["halfwidth_mil"] == 10.0
    ys, xs = f["ring"][0]
    for y, x in zip(ys.tolist(), xs.tolist()):
        d = _dist_to_seg(x * 5.0, y * 5.0, 0.0, 0.0, 100.0, 0.0)
        assert 11.0 - 1e-9 <= d <= 31.0 + 1e-9
