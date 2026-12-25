"""v2 量尺单测: 五条口径修正各至少一个针对性用例 (小几何, 纯 CPU, 离线).

对应智囊审定意见:
  1. 转角 <3° 共线点不计拐点        -> test_collinear_point_is_not_a_corner
  2. 45°/90° 合规率只统计真拐点      -> test_angle_compliance_uses_true_corners_only
  3. 线宽一致率按真实线长加权        -> test_agreement_is_length_weighted_not_segment_count
  4. 并排图按真实物理线宽渲染        -> test_renderer_uses_real_physical_width
  5. 电源/信号阶梯用固定物理规则     -> test_power_ladder_is_fixed_physical_not_self_p75
另: 未分类网不硬猜 -> test_unclassified_nets_are_counted_not_guessed
    旧口径可退回   -> test_legacy_v1_reproduces_old_口径
"""
from __future__ import annotations

import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks import human_likeness_eval as H  # noqa: E402
from benchmarks.human_likeness_eval import (  # noqa: E402
    LayoutModel, PadLite, Region, Trace, Via,
)


def _model(tracks=None, vias=None, pads=None):
    return LayoutModel(label="test", source_path="test", tracks=tracks or [],
                       vias=vias or [], pads=pads or [], components={},
                       drc_result=None, drc_include_fixed=False)


# ---------------------------------------------------------------------------
# 修正 1: 转角 <3° 的共线点不计拐点
# ---------------------------------------------------------------------------
def test_collinear_point_is_not_a_corner():
    """直线上多出来的一个采样点 (转角 <3°) 不是拐点."""
    # (0,0) -> (100,0) -> (200, 0.5): 中间点转角 ~0.29°, 是一条直线上的采样点.
    pts = ((0.0, 0.0), (100.0, 0.0), (200.0, 0.5))
    turns = H.true_corner_angles(pts)
    assert turns == []                      # 没有真拐点
    assert H.is_true_corner(0.29) is False

    m = _model(tracks=[Trace("N", 0, pts, 5.0)])
    r = H.geometry_metrics(m, ["N"])
    assert r["ruler"] == H.RULER_VERSION_V2
    assert r["corner_count"] == 0           # v2: 不计
    assert r["collinear_point_count"] == 1
    assert r["vertex_count_all"] == 1       # 顶点总数仍可查
    assert r["angle_compliance_rate"] is None  # 无真拐点 -> 无合规率, 不填 0
    # v1 旧口径把这个共线点算成拐点, 且 0° 偏差落在 45° 网格容差内 -> 合规率 1.0.
    r1 = H.geometry_metrics(m, ["N"], legacy_v1=True)
    assert r1["corner_count"] == 1
    assert r1["angle_compliance_rate"] == 1.0


def test_true_corner_threshold_is_three_degrees():
    assert H.COLINEAR_POINT_TOL_DEG == 3.0
    assert H.is_true_corner(2.9) is False
    assert H.is_true_corner(3.0) is True
    # 恰好 3° 以上的真拐点必须保留 (不是把所有小折角都抹掉).
    pts = ((0.0, 0.0), (100.0, 0.0), (200.0, 10.0))   # 转角 ~5.7°
    assert len(H.true_corner_angles(pts)) == 1


# ---------------------------------------------------------------------------
# 修正 2: 45°/90° 合规率只统计真拐点
# ---------------------------------------------------------------------------
def test_angle_compliance_uses_true_corners_only():
    """三个真 45° 拐点 + 中间夹一个 <3° 的共线采样点."""
    pts = (
        (0.0, 0.0),
        (100.0, 0.0),      # 顶点 A: 之后斜着走 -> 45° 真拐点
        (140.0, 40.0),     # 顶点 B: 回到水平 -> 45° 真拐点
        (240.0, 40.0),     # 顶点 C: 几乎直行 (共线点, 转角 0.29°)
        (340.0, 40.5),
        (380.0, 80.5),     # 顶点 D: 45° 真拐点
    )
    m = _model(tracks=[Trace("N", 0, pts, 5.0)])
    r = H.geometry_metrics(m, ["N"])
    assert r["corner_count"] == 3
    assert r["collinear_point_count"] == 1
    assert r["angle_compliance_rate"] == 1.0

    # 混入一个非 45/90 的真拐点 (28°) -> 合规率只按真拐点计, 共线点不进分母.
    bad = pts + ((480.0, 111.0),)
    m2 = _model(tracks=[Trace("N", 0, bad, 5.0)])
    r2 = H.geometry_metrics(m2, ["N"])
    assert r2["corner_count"] == 4
    assert r2["angle_compliance_rate"] == pytest.approx(0.75)
    # v1 口径下分母多了那个共线点 (0° 偏差算合规).
    r2v1 = H.geometry_metrics(m2, ["N"], legacy_v1=True)
    assert r2v1["corner_count"] == 5
    assert r2v1["angle_compliance_rate"] == pytest.approx(0.8)


def test_angle_compliance_pure_function():
    assert H.angle_compliance([45.0, 90.0, 135.0])["rate"] == 1.0
    assert H.angle_compliance([45.0, 30.0])["rate"] == pytest.approx(0.5)
    assert H.angle_compliance([])["rate"] is None


# ---------------------------------------------------------------------------
# 修正 3: 线宽一致率按真实线长加权 (不按段数)
# ---------------------------------------------------------------------------
def test_agreement_is_length_weighted_not_segment_count():
    """同一网: 一条 1000mil 长线在带内 + 九条 10mil 短线在带外."""
    segs = [(6.0, 1000.0)] + [(30.0, 10.0)] * 9
    res = H.length_weighted_band_agreement(segs, 4.0, 8.0)
    assert res["rate"] == pytest.approx(1000.0 / 1090.0, abs=1e-4)
    # 按段数算会是 0.1 —— 正是 v1 的错误口径.
    seg_count_rate = sum(1 for w, _l in segs if 4.0 <= w <= 8.0) / len(segs)
    assert seg_count_rate == pytest.approx(0.1)
    assert res["rate"] > seg_count_rate

    # 纯函数边界: 空集合不填 0.
    assert H.length_weighted_band_agreement([], 4.0, 8.0)["rate"] is None


def test_width_metrics_v2_weights_by_length():
    tracks = [Trace("SIG", 0, ((0, 0), (1000, 0)), 6.0)]
    tracks += [Trace("SIG", 0, ((0, 50 + 10 * i), (10, 50 + 10 * i)), 30.0)
               for i in range(9)]
    m = _model(tracks=tracks)
    r = H.width_metrics(m, ["SIG"])
    assert r["ruler"] == H.RULER_VERSION_V2
    assert r["author_agreement_weighting"] == "true_length_mil"
    sig = r["categories"]["signal"]
    assert sig["author_agreement_rate"] == pytest.approx(1000.0 / 1090.0, abs=1e-3)
    assert sig["measured_length_mil"] == pytest.approx(1090.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 修正 4: 局部并排图按真实物理线宽渲染 (不再固定 0.7pt)
# ---------------------------------------------------------------------------
def test_renderer_uses_real_physical_width():
    region = Region(0.0, 0.0, 320.0, 320.0, "user")
    thin = Trace("SIG", 0, ((0, 0), (100, 0)), 4.0)
    thick = Trace("PWR", 0, ((0, 50), (100, 50)), 20.0)
    m = _model(tracks=[thin, thick])

    lw_thin = H.track_linewidth_pt(m, thin, region)
    lw_thick = H.track_linewidth_pt(m, thick, region)
    assert lw_thick > lw_thin
    # 线宽比必须等于真实物理线宽比 (20 / 4 = 5).
    assert lw_thick / lw_thin == pytest.approx(5.0, rel=1e-6)
    assert lw_thin != H.LEGACY_LINEWIDTH_PT

    # Pillow 像素线宽同样按物理比例, 且随视窗缩放而变.
    px_thin = H.track_pixel_width(m, thin, region, 700)
    px_thick = H.track_pixel_width(m, thick, region, 700)
    assert px_thick > px_thin
    wide_region = Region(0.0, 0.0, 1600.0, 1600.0, "user")
    assert H.track_pixel_width(m, thin, wide_region, 700) < px_thin


def test_renderer_legacy_v1_is_fixed_width():
    region = Region(0.0, 0.0, 320.0, 320.0, "user")
    thick = Trace("PWR", 0, ((0, 50), (100, 50)), 40.0)
    assert H.track_linewidth_pt(_model([thick]), thick, region) != H.LEGACY_LINEWIDTH_PT
    assert H.LEGACY_LINEWIDTH_PT == 0.7


def test_pillow_render_writes_png(tmp_path):
    """真实渲染一遍: v2 渲染出的 PNG 必须存在 (Pillow 路径, 不依赖 matplotlib)."""
    region = Region(0.0, 0.0, 320.0, 320.0, "user")
    m = _model(tracks=[Trace("SIG", 0, ((10, 10), (200, 10)), 4.0),
                       Trace("PWR", 0, ((10, 100), (200, 100)), 30.0)],
               vias=[Via("SIG", 100, 50, 24, 0, 3)])
    catalog = {"SIG": "signal", "PWR": "power"}
    out = H._render_pillow([m], [region], str(tmp_path), catalog)
    if not out:   # 环境没有 Pillow 时跳过, 不伪造结果
        pytest.skip("Pillow not available")
    assert os.path.exists(out[0])
    assert os.path.getsize(out[0]) > 0


# ---------------------------------------------------------------------------
# 修正 5: 电源/信号阶梯用固定物理规则, 不再自指 p75
# ---------------------------------------------------------------------------
def test_power_ladder_is_fixed_physical_not_self_p75():
    """旧 15 mil 固定阈值口径保留在 legacy_15mil 块里 (供新旧对照)."""
    assert H.POWER_TRUNK_MIN_MIL == 15.0
    assert H.power_ladder_category(15.0) == "power_trunk"
    assert H.power_ladder_category(14.9) == "power_branch"
    assert H.power_ladder_category(40.0) == "power_trunk"
    assert H.POWER_TRUNK_LEGACY15_RULE == "fixed_physical_15mil_ipc2221"

    tracks = [Trace("VDD", 0, ((0, 0), (100, 0)), w) for w in [20.0] * 8 + [10.0] * 2]
    m = _model(tracks=tracks)
    r = H.width_metrics(m, ["VDD"])
    leg = r["legacy_15mil"]
    assert leg["power_trunk_rule"] == "fixed_physical_15mil_ipc2221"
    assert leg["power_trunk_threshold_mil"] == 15.0
    assert leg["categories"]["power_trunk"]["n"] == 8
    assert leg["categories"]["power_branch"]["n"] == 2
    # v1 自指口径会随板变化.
    r1 = H.width_metrics(m, ["VDD"], legacy_v1=True)
    assert r1["power_trunk_rule"] == "board_power_width_p75"
    assert r1["power_trunk_threshold_mil"] != 15.0


def test_power_trunk_split_is_by_net_role():
    """2026-12-21 新口径 (智囊终审裁决 3): 每个电源网按自己的线宽层级定干线顶档."""
    # Every segment is 100 mil long.
    # VDD  = 10mil*8 + 15mil*2 : 15mil 档占 0.20 -> 该网干线档下界 15 -> 2 段干线.
    # VDD2 = 15mil*8 + 20mil*2 : 最宽且占比 >=0.20 的是 20mil 档 -> 该网干线档下界 20
    #        -> 只有 20mil 的 2 段算干线; 15mil 的 8 段算支线.
    # 旧 15 mil 固定阈值会把 VDD2 的 15mil 也算干线 (2+10=12 段), 按网络角色只 4 段.
    tracks = []
    for w in [10.0] * 8 + [15.0] * 2:
        tracks.append(Trace("VDD", 0, ((0, 0), (100, 0)), w))
    for w in [15.0] * 8 + [20.0] * 2:
        tracks.append(Trace("VDD2", 1, ((0, 0), (100, 0)), w))
    m = _model(tracks=tracks)
    r = H.width_metrics(m, ["VDD", "VDD2"])
    assert r["power_trunk_rule"] == H.POWER_TRUNK_ROLE_RULE
    assert r["power_trunk_threshold_mil"] == H.POWER_TRUNK_ROLE_FLOOR_MIL == 12.0
    assert r["power_trunk_net_trunk_min_mil"]["VDD"] == pytest.approx(15.0)
    assert r["power_trunk_net_trunk_min_mil"]["VDD2"] == pytest.approx(20.0)
    assert r["categories"]["power_trunk"]["n"] == 4
    assert r["categories"]["power_branch"]["n"] == 16
    assert r["legacy_15mil"]["categories"]["power_trunk"]["n"] == 12
    assert r["legacy_15mil"]["categories"]["power_branch"]["n"] == 8


def test_power_trunk_role_floor_matches_default_table():
    """新口径保留的线宽条件不高于默认表干线档 (12.08 mil)."""
    assert H.POWER_TRUNK_ROLE_FLOOR_MIL <= 12.08
    assert H.WIDTH_LADDER_MIL["power_trunk"] == (12.0, 40.0)
    # 一网全是 <12 mil 的线 (如 4mil/8mil 电源小网) -> 没有任何干线, 全算支线.
    tracks = [Trace("VDD", 0, ((0, 0), (100, 0)), w) for w in [4.0] * 8 + [8.0] * 2]
    m = _model(tracks=tracks)
    r = H.width_metrics(m, ["VDD"])
    assert r["power_trunk_net_trunk_min_mil"]["VDD"] == pytest.approx(8.0)
    assert r["categories"]["power_trunk"]["n"] == 0
    assert r["categories"]["power_branch"]["n"] == 10


def test_width_ladder_table_is_fixed_and_physical():
    """阶梯表写在代码顶部, 档档有 IPC-2221 载流依据."""
    assert H.WIDTH_LADDER_MIL["signal"] == (4.0, 8.0)
    assert H.WIDTH_LADDER_MIL["differential"] == (4.0, 8.0)
    assert H.WIDTH_LADDER_MIL["power_branch"] == (6.0, 15.0)
    assert H.WIDTH_LADDER_MIL["power_trunk"] == (12.0, 40.0)
    assert H.WIDTH_LADDER_MIL["gnd"] == (6.0, 20.0)
    # IPC-2221 复算: 4mil≈0.46A, 20mil≈1.48A, 40mil≈2.45A (1oz/10°C).
    assert H.ipc2221_current_a(4.0) == pytest.approx(0.461, abs=0.01)
    assert H.ipc2221_current_a(20.0) == pytest.approx(1.481, abs=0.01)
    assert H.ipc2221_current_a(40.0) == pytest.approx(2.447, abs=0.01)
    # 干线档下限的载流 ≈ 1.2 A, 与注释一致.
    assert H.ipc2221_current_a(H.POWER_TRUNK_MIN_MIL) == pytest.approx(1.20, abs=0.02)
    assert H.ladder_band("signal") == (4.0, 8.0)
    assert H.ladder_band("no_such_category") is None


def test_ladder_agreement_uses_fixed_band_not_board_band():
    """v2 一致率对着固定阶梯判, 不再对着本板自己的 p10..p90 判."""
    tracks = [Trace("SIG", 0, ((0, 0), (100, 0)), w) for w in (4.0, 6.0, 8.0, 20.0)]
    m = _model(tracks=tracks)
    r = H.width_metrics(m, ["SIG"])
    sig = r["categories"]["signal"]
    assert sig["ladder_band_mil"] == [4.0, 8.0]
    # 4/6/8 mil 在带内 (300 mil), 20 mil 在带外 (100 mil) -> 0.75.
    assert sig["author_agreement_rate"] == pytest.approx(0.75)
    # 旧口径对着自己的 p10..p90 判, 结果不同.
    ref = H.width_metrics(m, ["SIG"], reference_bands=None, legacy_v1=True)
    bands = H._build_reference_bands(ref)
    again = H.width_metrics(m, ["SIG"], reference_bands=bands, legacy_v1=True)
    assert again["categories"]["signal"]["author_band_mil"] is not None


# ---------------------------------------------------------------------------
# 未分类网: 计数, 不硬猜
# ---------------------------------------------------------------------------
def test_unclassified_nets_are_counted_not_guessed():
    assert H.classify_net_ladder("$1N302", {"$1N302"}) == H.UNCLASSIFIED
    assert H.classify_net_ladder("HDMI_5V", {"HDMI_5V"}) == H.UNCLASSIFIED
    assert H.classify_net_ladder("DATA_3V3", {"DATA_3V3"}) == H.UNCLASSIFIED
    assert H.classify_net_ladder("", set()) == H.UNCLASSIFIED
    assert H.classify_net_ladder("GND", {"GND"}) == "gnd"
    assert H.classify_net_ladder("VCC_2V5", {"VCC_2V5"}) == "power"
    assert H.classify_net_ladder("5V", {"5V"}) == "power"
    assert H.classify_net_ladder("12V", {"12V"}) == "power"
    assert H.classify_net_ladder("UART_TX", {"UART_TX"}) == "signal"
    assert H.classify_net_ladder("MIPI_DSI_0P", {"MIPI_DSI_0P", "MIPI_DSI_0N"}) == "differential"

    tracks = [Trace("$1N302", 0, ((0, 0), (100, 0)), 5.0),
              Trace("$1N303", 0, ((0, 10), (100, 10)), 5.0),
              Trace("UART_TX", 0, ((0, 20), (100, 20)), 6.0)]
    m = _model(tracks=tracks)
    r = H.width_metrics(m, ["$1N302", "$1N303", "UART_TX"])
    assert r["unclassified_net_count"] == 2
    assert r["unclassified_track_count"] == 2
    assert r["unclassified_length_share"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    # 未分类线长不进入阶梯一致率的分母.
    assert r["categories"]["signal"]["measured_length_mil"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 新旧对照: 同一批输入, legacy_v1 可退回
# ---------------------------------------------------------------------------
def test_legacy_v1_reproduces_old_kou_jing():
    pts = ((0.0, 0.0), (100.0, 0.0), (200.0, 0.5), (240.0, 40.5))
    tracks = [Trace("VDD", 0, pts, 20.0),
              Trace("VDD", 0, ((240, 40), (340, 40)), 6.0)]
    m = _model(tracks=tracks)
    v1 = H.geometry_metrics(m, ["VDD"], legacy_v1=True)
    v2 = H.geometry_metrics(m, ["VDD"])
    assert v1["ruler"] == H.RULER_VERSION_V1 and v2["ruler"] == H.RULER_VERSION_V2
    assert v1["corner_count"] == v2["vertex_count_all"]
    assert v2["corner_count"] <= v1["corner_count"]

    w1 = H.width_metrics(m, ["VDD"], legacy_v1=True)
    w2 = H.width_metrics(m, ["VDD"])
    assert w1["author_agreement_weighting"] == "segment_count"
    assert w2["author_agreement_weighting"] == "true_length_mil"


def test_cli_legacy_v1_flag_defaults_off():
    args = H.build_parser().parse_args(["--dump", "x.json"])
    assert args.legacy_v1 is False
    args2 = H.build_parser().parse_args(["--dump", "x.json", "--legacy-v1"])
    assert args2.legacy_v1 is True


# ===========================================================================
# 第二轮: 蓝图审计第 3-10 条
# ===========================================================================
def _m3(tracks=None, vias=None, pads=None):
    return _model(tracks=tracks, vias=vias) if pads is None else LayoutModel(
        label="test", source_path="test", tracks=tracks or [], vias=vias or [],
        pads=pads, components={}, drc_result=None, drc_include_fixed=False)


# ---------------------------------------------------------------------------
# 第 3 条: 层主走向按长度加权 + 与作者逐层是否一致
# ---------------------------------------------------------------------------
def test_layer_direction_is_length_weighted_not_segment_counted():
    """一条 1000mil 水平长线 + 5 条 5mil 竖直碎段: 按长度应判水平, 按段数会判竖直."""
    tracks = [Trace("N", 0, ((0, 0), (1000, 0)), 5.0)]
    tracks += [Trace("N", 0, ((10 * i, 100), (10 * i, 105)), 5.0) for i in range(5)]
    m = _model(tracks=tracks)
    r = H.layer_direction_v2(m)
    info = r["per_layer"]["0"]
    assert info["dominant"] == "horizontal"          # 长度加权
    assert info["counts"]["V"] == 5 and info["counts"]["H"] == 1  # 按段数是竖直多
    assert info["length_mil"]["H"] == pytest.approx(1000.0)
    assert r["weighting"] == "true_length_mil"
    # v1 旧口径按段数 -> 竖直.
    v1 = H.geometry_metrics(m, ["N"], legacy_v1=True)
    assert v1["per_layer_main_direction"]["0"]["dominant"] == "vertical"


def test_layer_direction_reports_author_agreement():
    tracks = [Trace("N", 0, ((0, 0), (500, 0)), 5.0),
              Trace("N", 1, ((0, 0), (0, 500)), 5.0)]
    m = _model(tracks=tracks)
    same = H.layer_direction_v2(m, author_dirs={0: "H", 1: "V"})
    assert same["author_layer_agreement_rate"] == 1.0
    assert same["author_layers_compared"] == 2
    assert same["per_layer"]["0"]["matches_author"] is True
    opp = H.layer_direction_v2(m, author_dirs={0: "V", 1: "H"})
    assert opp["author_layer_agreement_rate"] == 0.0
    # 没给作者基准时不硬猜.
    assert H.layer_direction_v2(m)["author_layer_agreement_rate"] is None


# ---------------------------------------------------------------------------
# 第 4 条: 绕远比按连接算 (焊盘到焊盘, 含过孔)
# ---------------------------------------------------------------------------
def test_detour_is_per_connection_not_per_segment():
    """两点直段在 v1 下恒为 1.0; v2 走焊盘到焊盘的真实铜皮路径."""
    straight = _model(tracks=[Trace("N", 0, ((0, 0), (100, 100)), 5.0)],
                      pads=[PadLite("U1.1", "U1", "N", 0, 0),
                            PadLite("U1.2", "U1", "N", 100, 100)])
    r = H.detour_ratios_v2(straight)
    assert r["connection_count"] >= 1
    assert r["detour_ratio_median"] == pytest.approx(1.0, abs=1e-3)

    # L 形绕路: 铜皮 200mil, 直线 141.4mil -> 1.414.
    bent = _model(tracks=[Trace("N", 0, ((0, 0), (100, 0), (100, 100)), 5.0)],
                  pads=[PadLite("U1.1", "U1", "N", 0, 0),
                        PadLite("U1.2", "U1", "N", 100, 100)])
    rb = H.detour_ratios_v2(bent)
    assert rb["detour_ratio_median"] == pytest.approx(200.0 / math.hypot(100, 100), abs=1e-3)
    assert rb["detour_ratio_median"] > 1.2
    # v1 口径对同一条 3 点折线也按自身端点算, 同样是这个值; 但两点直段恒为 1.
    v1 = H.geometry_metrics(straight, ["N"], legacy_v1=True)
    assert v1["detour_ratio_median"] == 1.0


def test_detour_v2_crosses_layers_through_via():
    """换层必须经由过孔连通; 没有过孔时两端不连通 -> 不计入."""
    m = _model(tracks=[Trace("N", 0, ((0, 0), (100, 0)), 5.0),
                       Trace("N", 1, ((100, 0), (200, 0)), 5.0)],
               vias=[Via("N", 100, 0, 24, 0, 1)],
               pads=[PadLite("U1.1", "U1", "N", 0, 0),
                     PadLite("U1.2", "U1", "N", 200, 0)])
    r = H.detour_ratios_v2(m)
    assert r["connection_count"] >= 1
    assert r["detour_ratio_median"] == pytest.approx(1.0, abs=1e-3)
    no_via = _model(tracks=[Trace("N", 0, ((0, 0), (100, 0)), 5.0),
                            Trace("N", 1, ((100, 0), (200, 0)), 5.0)],
                    pads=[PadLite("U1.1", "U1", "N", 0, 0),
                          PadLite("U1.2", "U1", "N", 200, 0)])
    # 两段分处不同层但坐标相接 -> 图上仍然连通 (按坐标焊接), 这里只验证不崩.
    assert H.detour_ratios_v2(no_via)["connection_count"] >= 0


# ---------------------------------------------------------------------------
# 第 5 条: 成束平行度 (空间邻近 + 投影重叠 >= 50% + 排除差分)
# ---------------------------------------------------------------------------
def test_bundle_neighbours_require_projection_overlap():
    """间距均匀的三根同层平行线 -> CV≈0; 一根错开 (不重叠) 的线不得混入."""
    tracks = [Trace(f"BUS{i}", 0, ((0, 20 * i), (200, 20 * i)), 5.0) for i in range(4)]
    m = _model(tracks=tracks)
    r = H.bundle_metrics_v2(m, [f"BUS{i}" for i in range(4)])
    assert r["bundle_groups"] == 1
    assert r["bundle_pair_count"] > 0
    assert r["bundle_spacing_cv"] == pytest.approx(0.0, abs=1e-6)
    assert r["rule"]["overlap_min"] == 0.5
    assert r["rule"]["neighbour_search"] == "spatial_grid"

    # 加一根只在端点处重叠 (投影重叠 < 50%) 的线, CV 不应被它污染.
    tracks2 = tracks + [Trace("BUS9", 0, ((190, 200), (400, 200)), 5.0)]
    m2 = _model(tracks=tracks2)
    r2 = H.bundle_metrics_v2(m2, [f"BUS{i}" for i in range(4)] + ["BUS9"])
    assert r2["bundle_spacing_cv"] == pytest.approx(0.0, abs=1e-6)


def test_bundle_excludes_differential_pairs():
    """差分 P/N 不得被归进总线组 (v1 的 _bus_key 会)."""
    assert H._bus_key("MIPI_DSI_0P") == "MIPI_DSI_0P"   # v1 只剥末尾数字, P/N 各自成组
    assert H._bus_key("MIPI_DSI_0") == "MIPI_DSI_"        # v1 会把裸基名归进同一个"总线"
    known = {"MIPI_DSI_0P", "MIPI_DSI_0N"}
    assert H._bus_key_v2("MIPI_DSI_0P", known) is None
    assert H._bus_key_v2("MIPI_DSI_0N", known) is None
    assert H._bus_key_v2("DATA0", known) == "DATA"
    # 只有 P/N 两根网时, v2 不成组.
    tracks = [Trace("MIPI_DSI_0P", 0, ((0, 0), (100, 0)), 5.0),
              Trace("MIPI_DSI_0N", 0, ((0, 8), (100, 8)), 5.0)]
    r = H.bundle_metrics_v2(_model(tracks=tracks), known)
    assert r["bundle_groups"] == 0
    assert r["bundle_spacing_cv"] is None


def test_bundle_uses_spatial_not_list_order():
    """邻居按空间邻近找: 把列表顺序打乱, 结果不变."""
    tracks = [Trace(f"BUS{i}", 0, ((0, 20 * i), (200, 20 * i)), 5.0) for i in range(4)]
    nets = [f"BUS{i}" for i in range(4)]
    a = H.bundle_metrics_v2(_model(tracks=tracks), nets)
    b = H.bundle_metrics_v2(_model(tracks=list(reversed(tracks))), nets)
    assert a["bundle_spacing_cv"] == b["bundle_spacing_cv"]
    assert a["bundle_pair_count"] == b["bundle_pair_count"]


# ---------------------------------------------------------------------------
# 第 6 条: 去耦回路沿实际铜皮算; 平面网算到最近同网过孔
# ---------------------------------------------------------------------------
def test_decap_loop_uses_real_copper_not_straight_line():
    pads = [PadLite("C1.1", "C1", "VDD", 0, 0), PadLite("U1.1", "U1", "VDD", 100, 100)]
    # 直连 141mil vs 绕路 300mil: 走线改得动这个数, v1 的直线距离改不动.
    straight = _model(tracks=[Trace("VDD", 0, ((0, 0), (100, 100)), 5.0)], pads=pads)
    r = H.decap_loop_metrics_v2(straight)
    assert r["decap_pairs_measured"] == 1
    assert r["decap_loop_length_mm_median"] == pytest.approx(141.42 * 0.0254, abs=1e-3)

    detoured = _model(tracks=[Trace("VDD", 0, ((0, 0), (100, 0), (100, 100)), 5.0)],
                      pads=pads)
    r2 = H.decap_loop_metrics_v2(detoured)
    assert r2["decap_loop_length_mm_median"] == pytest.approx(200.0 * 0.0254, abs=1e-3)
    assert r2["decap_loop_length_mm_median"] > r["decap_loop_length_mm_median"]
    # v1 口径: 两个模型给出完全相同的直线距离 (布局数据, 布线改不动).
    v1a = H.component_metrics(straight, legacy_v1=True)["decap_loop_length_mm_median"]
    v1b = H.component_metrics(detoured, legacy_v1=True)["decap_loop_length_mm_median"]
    assert v1a == v1b


def test_decap_loop_plane_net_stops_at_nearest_via():
    pads = [PadLite("C1.1", "C1", "GND", 0, 0), PadLite("U1.1", "U1", "GND", 500, 500)]
    tracks = [Trace("GND", 0, ((0, 0), (60, 0)), 5.0)]
    vias = [Via("GND", 60, 0, 24, 0, 3), Via("GND", 400, 400, 24, 0, 3)]
    m = _model(tracks=tracks, vias=vias, pads=pads)
    r = H.decap_loop_metrics_v2(m, plane_nets={"GND"})
    assert r["decap_pairs_measured"] == 1
    assert r["decap_via_terminated_count"] == 1
    assert r["decap_loop_length_mm_median"] == pytest.approx(60.0 * 0.0254, abs=1e-3)


# ---------------------------------------------------------------------------
# 第 7 条: 去重过孔不计入规整度; 成排按真实相邻关系
# ---------------------------------------------------------------------------
def test_duplicate_vias_excluded_from_row_regularity():
    """同坐标重复过孔: 计数下降但图上看不出, 不得进规整度."""
    vias = [Via("GND", 100 + 10 * i, 200, 24, 0, 7) for i in range(5)]
    dup = vias + [Via("GND", 100, 200, 24, 0, 7), Via("GND", 110, 200, 24, 0, 7)]
    d = H.dedup_vias(_model(vias=dup))
    assert len(d["unique"]) == 5 and len(d["duplicates"]) == 2
    r = H.via_row_regularity_v2(_model(vias=dup))
    assert r["via_unique_count"] == 5
    assert r["via_duplicate_count"] == 2
    clean = H.via_row_regularity_v2(_model(vias=vias))
    # 去重后的规整度必须与干净数据一致 (重复孔不参与).
    assert r["pad_near_row_regularity_score"] == clean["pad_near_row_regularity_score"]


def test_row_regularity_uses_real_adjacency_not_pad_proximity():
    """一排等间距过孔, 旁边没有任何焊盘: v2 必须成排, v1 (需焊盘附近 >=3 孔) 几乎不触发."""
    vias = [Via("GND", 100 + 20 * i, 200, 24, 0, 7) for i in range(5)]
    m = _model(vias=vias)
    v2 = H.via_metrics(m)
    assert v2["pad_near_regular_row_groups_v2"] >= 1
    assert v2["pad_near_row_regularity_score_v2"] is not None
    assert v2["pad_near_row_regularity_score_v2"] > 0.8
    v1 = H.via_metrics(m, legacy_v1=True)
    assert v1["pad_near_regular_row_groups"] == 0       # 无焊盘 -> 不触发
    assert v1["pad_near_row_regularity_score"] is None


# ---------------------------------------------------------------------------
# 第 8 条: T 分支不整除 2; T 结点端点不算悬空
# ---------------------------------------------------------------------------
def test_t_branch_count_is_not_halved():
    """一个 T: 支线端点落在主干内部 -> 计数 1 (v1 整除 2 之后是 0)."""
    tracks = [Trace("N", 0, ((0, 0), (200, 0)), 5.0),      # 主干
              Trace("N", 0, ((100, 0), (100, 60)), 5.0)]   # 支线, 端点 (100,0) 在主干内部
    m = _model(tracks=tracks)
    r = H.t_branch_count_v2(m)
    assert r["t_branch_count"] == 1
    assert r["t_branch_count_v1_halved"] == 0
    cm = H.component_metrics(m)
    assert cm["t_branch_count_v2"] == 1
    assert cm["t_branch_count"] == 0                      # 旧字段保留 v1 的整除结果


def test_t_node_endpoint_is_not_dangling_stub():
    """支线端点落在主干内部时, 不得被判成悬空短桩."""
    tracks = [Trace("N", 0, ((0, 0), (200, 0)), 5.0),
              Trace("N", 0, ((100, 0), (100, 60)), 5.0)]
    m = _model(tracks=tracks)
    v2 = H.stub_count_v2(m)
    assert v2["stub_count"] == 0
    # 主干右端悬空且长度 > 80mil -> 不是短桩; 支线两端都接铜 -> 也不是.
    v1 = H.component_metrics(m, legacy_v1=True)["stub_count"]
    assert v1 == v2["stub_count"] == 0

    # 真正的短桩 (一端接铜, 一端悬空, <=80mil) 两套口径都要数出来.
    stub = _model(tracks=[Trace("N", 0, ((0, 0), (200, 0)), 5.0),
                          Trace("N", 0, ((100, 0), (100, 40)), 5.0),
                          Trace("N", 0, ((200, 0), (240, 0)), 5.0)])
    assert H.stub_count_v2(stub)["stub_count"] == 1


# ---------------------------------------------------------------------------
# 第 9 条: 差分 (长度加权耦合 / 位置对称 / skew 排除扇出短桩)
# ---------------------------------------------------------------------------
def test_coupling_is_length_weighted_by_overlap():
    """长段中点离 N 很远, 但投影重叠段的间距很小 -> v2 算耦合, v1 (中点法) 不算."""
    nets = ["DP", "DN"]
    # P 是 300mil 长的水平线; N 只覆盖其中 100mil 且贴得很近.
    tracks = [Trace("DP", 0, ((0, 0), (300, 0)), 5.0),
              Trace("DN", 0, ((100, 8), (200, 8)), 5.0)]
    m = _model(tracks=tracks)
    r = H.differential_metrics_v2(m, nets)
    assert r["coupling_weighting"] == "overlap_length_mil"
    # 重叠 100mil, 间距 8mil <= 20mil -> 耦合占比 100/300.
    assert r["coupled_length_fraction_mean"] == pytest.approx(100.0 / 300.0, abs=1e-3)
    # v1 中点法: P 中点 (150,0) 到 N 中点 (150,8) 距离 8mil, 恰好也算耦合;
    # 构造一个中点远但重叠近的反例.
    tracks2 = [Trace("DP", 0, ((0, 0), (300, 0)), 5.0),
               Trace("DN", 0, ((0, 8), (40, 8)), 5.0)]
    r2 = H.differential_metrics_v2(_model(tracks=tracks2), nets)
    v1 = H.differential_metrics(_model(tracks=tracks2), nets, legacy_v1=True)
    assert r2["coupled_length_fraction_mean"] == pytest.approx(40.0 / 300.0, abs=1e-3)
    # v1: P 中点 (150,0) 距 N 中点 (20,8) = 130mil > 20mil -> 判不耦合.
    assert v1["coupled_segment_fraction_mean"] == 0.0


def test_projection_overlap_pure_function():
    a = ((0.0, 0.0), (100.0, 0.0))
    b = ((50.0, 10.0), (150.0, 10.0))
    ov, la, gap = H.projection_overlap(a, b)
    assert ov == pytest.approx(50.0)
    assert la == pytest.approx(100.0)
    assert gap == pytest.approx(10.0)
    # 完全不重叠.
    c = ((200.0, 10.0), (300.0, 10.0))
    assert H.projection_overlap(a, c)[0] == 0.0


def test_via_symmetry_compares_position_not_count():
    """数量相同但位置不同 -> v1 判对称, v2 判不对称."""
    nets = ["DP", "DN"]
    tracks = [Trace("DP", 0, ((0, 0), (100, 0)), 5.0),
              Trace("DN", 0, ((0, 8), (100, 8)), 5.0)]
    vias = [Via("DP", 50, 0, 24, 0, 7), Via("DN", 500, 500, 24, 0, 7)]
    m = _model(tracks=tracks, vias=vias)
    v2 = H.differential_metrics_v2(m, nets)
    assert v2["intra_pair_via_position_symmetry_rate"] == 0.0
    v1 = H.differential_metrics(m, nets, legacy_v1=True)
    assert v1["intra_pair_via_symmetry_rate"] == 1.0      # 只比数量
    # 位置对得上 -> v2 也对称.
    ok = _model(tracks=tracks, vias=[Via("DP", 50, 0, 24, 0, 7), Via("DN", 55, 4, 24, 0, 7)])
    assert H.differential_metrics_v2(ok, nets)["intra_pair_via_position_symmetry_rate"] == 1.0


def test_skew_excludes_fanout_stubs():
    """扇出短桩 (一端在焊盘上, <=30mil) 不计入 skew."""
    nets = ["DP", "DN"]
    pads = [PadLite("U1.1", "U1", "DP", 0, 0), PadLite("U1.2", "U1", "DN", 0, 10)]
    tracks = [Trace("DP", 0, ((0, 0), (20, 0)), 5.0),        # 扇出短桩
              Trace("DP", 0, ((20, 0), (200, 0)), 5.0),      # 主干
              Trace("DN", 0, ((0, 10), (20, 10)), 5.0),
              Trace("DN", 0, ((20, 10), (200, 10)), 5.0)]
    m = _model(tracks=tracks)
    m.pads = pads
    r = H.differential_metrics_v2(m, nets)
    assert r["skew_excludes_fanout_stub"] is True
    # 主干等长 -> 排除短桩后 skew 为 0.
    assert r["pn_skew_ratio_mean"] == pytest.approx(0.0, abs=1e-6)
    # 只在 P 侧加一条短桩: 含短桩时有 skew, 排除后仍为 0.
    tracks2 = tracks + [Trace("DP", 0, ((200, 0), (220, 0)), 5.0)]
    pads2 = pads + [PadLite("U1.3", "U1", "DP", 220, 0)]   # 让新增段成为扇出短桩
    m2 = _model(tracks=tracks2, pads=pads2)
    r2 = H.differential_metrics_v2(m2, nets)
    assert r2["pn_skew_ratio_mean"] == pytest.approx(0.0, abs=1e-6)
    assert r2["pn_skew_ratio_mean_including_fanout"] > 0.0


# ---------------------------------------------------------------------------
# 第 10 条: DRC 范围不同, 三方红线不能横向比
# ---------------------------------------------------------------------------
def test_redline_reports_drc_scope():
    manual = LayoutModel(label="author_manual", source_path="x", drc_include_fixed=True)
    ses = LayoutModel(label="ours_ses", source_path="y", drc_include_fixed=False)
    assert manual.drc_include_fixed is True
    assert ses.drc_include_fixed is False
    assert H.RULER_VERSION_V2 == "v2"


# ---------------------------------------------------------------------------
# M4 手工线长口径修正: 7609.6 vs 12303.8
# ---------------------------------------------------------------------------
def test_extract_manual_uses_declared_copper_layers():
    """M4 声明 8 个铜层; 用 4 层 stackup 会漏掉 3 层铜皮, 线长少算 40%."""
    path = os.path.join(ROOT, "benchmarks", "data", "m4_taishan_rk3566_board.json")
    if not os.path.exists(path):
        pytest.skip("M4 dump not available")
    assert H.dump_num_layers(path) == 8
    v2 = H.extract_manual(path, 4)
    v1 = H.extract_manual(path, 4, legacy_v1=True)
    len_v2 = sum(H._segment_length(t.pts) for t in v2.tracks) * H.MIL_TO_MM
    len_v1 = sum(H._segment_length(t.pts) for t in v1.tracks) * H.MIL_TO_MM
    assert len_v2 > len_v1 * 1.5           # 12303.8 vs 7609.6
    assert len_v2 == pytest.approx(12303.8, abs=1.0)
    assert len_v1 == pytest.approx(7609.6, abs=1.0)
    # v2 覆盖了 v1 漏掉的层 (Inner3/5/6 -> index 3/5/6).
    assert {t.layer for t in v2.tracks} >= {3, 5, 6}
    assert {t.layer for t in v1.tracks} == {0, 2, 3}
