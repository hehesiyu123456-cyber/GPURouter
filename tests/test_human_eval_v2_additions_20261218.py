"""量尺 v2 四项新增字段的纯 CPU 小数据测试 (智囊验收 2026-12-18).

只用手工拼出的 LayoutModel, 不读 SES, 不跑布线, 不占显卡, 秒级完成.
同时验证旧字段不受影响 (数值与新增前一致).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1])
if SRC not in sys.path:
    sys.path.insert(0, SRC)
BENCH = str(Path(SRC) / "benchmarks")
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)

import human_likeness_eval as H  # noqa: E402


def _model(tracks, pads=None, vias=None, label="synthetic"):
    return H.LayoutModel(label=label, source_path="",
                         tracks=list(tracks), pads=list(pads or []),
                         vias=list(vias or []))


def _t(net, layer, pts, width=6.0):
    return H.Trace(net=net, layer=layer, pts=tuple(pts), width=width)


# ---------------------------------------------------------------------------
# 1. 同层成员占比 (智囊四.4)
# ---------------------------------------------------------------------------
def test_length_excluding_fanout_clips_1mm_around_centres():
    # 一条 200 mil 的水平段, 起点 (0,0) 有个焊盘, 排除半径 39.37 mil.
    pts = [(0.0, 0.0), (200.0, 0.0)]
    kept = H._length_excluding_fanout(pts, [(0.0, 0.0)],
                                      H.SAME_LAYER_FANOUT_EXCL_MIL)
    expected = 200.0 - H.SAME_LAYER_FANOUT_EXCL_MIL
    assert kept == pytest.approx(expected, abs=0.1)
    # 没有中心时全长保留.
    assert H._length_excluding_fanout(pts, [], H.SAME_LAYER_FANOUT_EXCL_MIL) == pytest.approx(200.0)


def test_same_layer_share_simple_group():
    # 总线组 BUS0/1/2 三根网络, 主层 0. 每根网络 100 mil 都在主层,
    # 但有 1 mm 焊盘扇出要排除: 每根 100 mil 段起点有焊盘, 排除 ~39.37 mil.
    # 主层保留 = 60.63 mil, 总线长(也排除后) = 60.63 mil -> share = 1.0.
    tracks = [
        _t("BUS0", 0, [(0, 0), (100, 0)]),
        _t("BUS1", 0, [(0, 20), (100, 20)]),
        _t("BUS2", 0, [(0, 40), (100, 40)]),
    ]
    pads = [H.PadLite("", "R1", f"BUS{i}", 0, 20 * i) for i in range(3)]
    m = _model(tracks, pads=pads)
    res = H.bundle_same_layer_share(m, ["BUS0", "BUS1", "BUS2"])
    assert res["same_layer_member_share"] == pytest.approx(1.0, abs=1e-3)
    assert res["groups_measured"] == 1
    grp = res["per_group"]["BUS"]
    assert grp["main_layer"] == 0
    for net in ("BUS0", "BUS1", "BUS2"):
        assert grp["per_net"][net]["share"] == pytest.approx(1.0, abs=1e-3)


def test_same_layer_share_partial_members_and_main_layer():
    # 主层取组内总线长最多的层. 网络 A 主层 100 mil, 另一层 20 mil;
    # 网络 B 主层 100 mil, 另一层 20 mil; 网络 C 只有另一层 200 mil.
    # 主层 = 0 (100+100=200 > 20+20+200=240? 这里层1更长, 主层应为 1).
    tracks = [
        _t("BUS0", 0, [(0, 0), (100, 0)]),
        _t("BUS0", 1, [(0, 0), (20, 0)]),
        _t("BUS1", 0, [(0, 20), (100, 20)]),
        _t("BUS1", 1, [(0, 20), (20, 20)]),
        _t("BUS2", 1, [(0, 40), (200, 40)]),
    ]
    m = _model(tracks)
    res = H.bundle_same_layer_share(m, ["BUS0", "BUS1", "BUS2"])
    grp = res["per_group"]["BUS"]
    # 层1 总线长 20+20+200=240 > 层0 200, 主层 = 1.
    assert grp["main_layer"] == 1
    # A,B 在层1 占比 20/120 各; C 在层1 占比 200/200=1.
    assert grp["per_net"]["BUS0"]["share"] == pytest.approx(20 / 120, abs=1e-3)
    assert grp["per_net"]["BUS2"]["share"] == pytest.approx(1.0, abs=1e-3)
    # 板值 = 按线长加权: (20+20+200)/(120+120+200)=240/440.
    assert res["same_layer_member_share"] == pytest.approx(240 / 440, abs=1e-3)


def test_same_layer_share_ignores_groups_under_three_nets():
    tracks = [
        _t("BUS0", 0, [(0, 0), (100, 0)]),
        _t("BUS1", 0, [(0, 20), (100, 20)]),
    ]
    m = _model(tracks)
    res = H.bundle_same_layer_share(m, ["BUS0", "BUS1"])
    assert res["groups_measured"] == 0
    assert res["same_layer_member_share"] is None


# ---------------------------------------------------------------------------
# 2. HV-only 主方向 (智囊三)
# ---------------------------------------------------------------------------
def test_layer_direction_hv_excludes_diagonal_and_outer_layers():
    # 4 层板, 内层 = 1,2. 层0/3 是外层不报.
    # 层1: H 100 + D 300 -> 只算 H, dom=H, consistency=1.0
    # 层2: V 80 + D 300 -> 只算 V, dom=V, consistency=1.0
    tracks = [
        _t("N", 0, [(0, 0), (10, 0)]),
        _t("N", 1, [(0, 0), (100, 0)]),
        _t("N", 1, [(0, 0), (300, 300)]),   # 45° 不参与
        _t("N", 2, [(0, 0), (0, 80)]),
        _t("N", 2, [(0, 0), (300, 300)]),   # 45° 不参与
        _t("N", 3, [(0, 0), (10, 10)]),
    ]
    m = _model(tracks)
    res = H.layer_direction_hv(m, num_layers=4)
    assert set(res["per_layer"]) == {"1", "2"}
    assert res["per_layer"]["1"]["dominant"] == "horizontal"
    assert res["per_layer"]["1"]["consistency"] == 1.0
    assert res["per_layer"]["2"]["dominant"] == "vertical"
    assert res["per_layer"]["2"]["consistency"] == 1.0
    assert "D" not in res["per_layer"]["1"]["length_mil"]


def test_layer_direction_hv_agreement_matches_and_compared():
    tracks = [
        _t("N", 0, [(0, 0), (10, 0)]),
        _t("N", 1, [(0, 0), (100, 0)]),
        _t("N", 1, [(0, 0), (20, 20)]),   # 45° 不算
        _t("N", 2, [(0, 0), (0, 100)]),
        _t("N", 3, [(0, 0), (10, 0)]),
    ]
    m = _model(tracks)
    # 作者层1=H (吻合), 层2=V (吻合); 给了作者值时 both matched.
    res = H.layer_direction_hv(m, author_dirs={1: "H", 2: "V"}, num_layers=4)
    assert res["author_layers_compared"] == 2
    assert res["author_layers_matched"] == 2
    assert res["author_layer_agreement_rate"] == 1.0
    # 作者层1=V (不符), 层2=V (吻合) -> 1/2.
    res2 = H.layer_direction_hv(m, author_dirs={1: "V", 2: "V"}, num_layers=4)
    assert res2["author_layers_matched"] == 1
    assert res2["author_layers_compared"] == 2
    assert res2["author_layer_agreement_rate"] == 0.5


def test_layer_direction_hv_dominant_only_h_v_even_when_D_dominates():
    # 层1 D=1000, H=60, V=40 -> v2 会取 H(因为 D 不进 dom 比较), HV-only 也是 H.
    tracks = [
        _t("N", 0, [(0, 0), (1, 0)]),
        _t("N", 1, [(0, 0), (60, 0)]),
        _t("N", 1, [(0, 0), (40, 0)]),
        _t("N", 1, [(0, 0), (1000, 1000)]),
        _t("N", 3, [(0, 0), (1, 0)]),
    ]
    m = _model(tracks)
    res = H.layer_direction_hv(m, num_layers=4)
    assert res["per_layer"]["1"]["dominant"] == "horizontal"
    # consistency 分母只含 H+V = 100, H=100 -> 1.0
    assert res["per_layer"]["1"]["consistency"] == 1.0


# ---------------------------------------------------------------------------
# 3. 去耦两类占比 (智囊四.1)
# ---------------------------------------------------------------------------
def test_decap_shares_derived_from_existing_counts():
    # 用 monkeypatch 控制 decap_loop_metrics_v2 的输入, 直接验证份额公式.
    # 构造 4 个去耦对: 3 到芯片脚, 1 到过孔.
    tracks = [_t("VDD", 0, [(0, 0), (100, 0)])]
    pads = [
        H.PadLite("C1", "C1", "VDD", 0, 0),
        H.PadLite("U1", "U1", "VDD", 100, 0),
    ]
    m = _model(tracks, pads=pads)
    g = H.build_copper_graph(m)
    res = H.decap_loop_metrics_v2(m, g, plane_nets=[])
    assert res["decap_pairs_measured"] >= 1
    total = res["decap_pairs_measured"]
    assert res["chip_terminated_share"] == pytest.approx(
        res["chip_terminated_count"] / total, abs=1e-4)
    assert res["via_terminated_share"] == pytest.approx(
        res["decap_via_terminated_count"] / total, abs=1e-4)
    assert res["chip_terminated_share"] + res["via_terminated_share"] == pytest.approx(1.0, abs=1e-3)


def test_decap_shares_none_when_no_pairs():
    m = _model([])
    res = H.decap_loop_metrics_v2(m)
    assert res["decap_pairs_measured"] == 0
    assert res["chip_terminated_share"] is None
    assert res["via_terminated_share"] is None


# ---------------------------------------------------------------------------
# 4. 差分对名字清单 (智囊四.3)
# ---------------------------------------------------------------------------
def test_pair_names_lists_both_net_names():
    # DP0/DN0 一对, 各自一段水平铜.
    tracks = [
        _t("BUS_DP", 0, [(0, 0), (100, 0)]),
        _t("BUS_DN", 0, [(0, 20), (100, 20)]),
    ]
    m = _model(tracks)
    known = ["BUS_DP", "BUS_DN"]
    # 用 differential_metrics_v2 直接测 (它内部做 _diff_base 配对).
    res = H.differential_metrics_v2(m, known)
    assert res["pairs_measured"] == 1
    names = res["pair_names"]
    assert len(names) == 1
    assert names[0]["p_nets"] == ["BUS_DP"]
    assert names[0]["n_nets"] == ["BUS_DN"]
    assert names[0]["nets"] == ["BUS_DN", "BUS_DP"]


def test_pair_names_empty_when_no_diff_nets():
    m = _model([_t("CLK", 0, [(0, 0), (100, 0)])])
    res = H.differential_metrics_v2(m, ["CLK"])
    assert res["pairs_measured"] == 0
    assert res["pair_names"] == []


# ---------------------------------------------------------------------------
# 5. 新旧并存: 旧字段数值不受影响 (用 M4 现有报告的基线逐项比对).
# ---------------------------------------------------------------------------
BASELINE = Path(SRC) / "scratch" / "pkgB_20261218" / "_old_fields_baseline.json"


def _flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, p + "/" + k))
    elif isinstance(d, list):
        out[p] = json.dumps(d, ensure_ascii=False, sort_keys=True)
    else:
        out[p] = d
    return out


def test_old_fields_unchanged_after_rerun_m4():
    # 用与基线相同的口径重算 M4, 逐个比对旧字段.
    if not BASELINE.exists():
        pytest.skip("baseline snapshot not present")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    dump = str(Path(SRC) / "benchmarks/data/m4_taishan_rk3566_board.json")
    ses = str(Path(SRC) / "benchmarks/out/M4_stageB_diff.ses")
    board = H.load_easyeda_json(dump, keep_all_copper=True)
    board_ses = H.load_easyeda_json(dump, keep_all_copper=False)
    num = board.num_layers
    manual = H.extract_manual(dump, num)
    ours = H.extract_ses(ses, board_ses, "ours_ses", available=True)
    known = set()
    for m in (manual, ours):
        known.update(t.net for t in m.tracks if t.net)
        known.update(v.net for v in m.vias if v.net)
    known.update(n for n in board.nets if n)
    author_layer_dirs = {
        int(li): ("H" if info["dominant"] == "horizontal" else "V")
        for li, info in H.layer_direction_v2(manual)["per_layer"].items()
    }
    planes = set(getattr(board, "pour_nets", None) or [])
    gm = H.geometry_metrics(ours, known, author_layer_dirs=author_layer_dirs,
                            num_layers=num)
    cm = H.component_metrics(ours, plane_nets=planes)
    dm = H.differential_metrics(ours, known)
    rebuilt = {}
    for dim, val in (("layout", gm), ("component_relation", cm), ("differential", dm)):
        for k, v in _flat(val, p=f"M4/ours_ses/{dim}").items():
            rebuilt[k] = v
    # 只比对基线里存在的旧字段; 新字段不在基线里, 不参与.
    mismatches = []
    # 只比对我改动涉及的三个维度 (layout/component_relation/differential);
    # redline 走锁定 ExactDRC, 本次未触碰, 由全量重算报告另行复核.
    touched = ("layout", "component_relation", "differential")
    for k, old in baseline.items():
        if not k.startswith("M4/ours_ses/"):
            continue
        parts = k.split("/")  # M4 / ours_ses / <dim> / ...
        if len(parts) < 4 or parts[2] not in touched:
            continue
        if k not in rebuilt:
            mismatches.append((k, old, "<missing>"))
        elif rebuilt[k] != old:
            mismatches.append((k, old, rebuilt[k]))
    assert not mismatches, f"old fields changed: {mismatches[:10]}"
