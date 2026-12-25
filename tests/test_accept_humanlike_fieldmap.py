"""取数表与三态输出（通过 / 不通过 / 缺输入）的逐项验证。

这些测试只读脚本自己拼出来的最小结果目录和 v2 评测报告，纯 CPU、毫秒级，
不碰 benchmarks、不跑布线、不跑评测。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import accept_humanlike as ah  # noqa: E402

PASS, FAIL, MISSING, TBD = ah.PASS, ah.FAIL, ah.MISSING, ah.TBD
ONLY_REPORT = ah.ONLY_REPORT


# ---------------------------------------------------------------------------
# 手拼样本构造器
# ---------------------------------------------------------------------------
def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False)
    return path


def _model(width=0.90, layer_cons=0.55, decap_chip=112, decap_total=440,
           decap_med=0.5, coupling=0.80, bundle_cv=0.50, author=False,
           agreement_length=800.0, measured_length=1000.0, hv_mismatches=0,
           hv_compared=4, with_pairs=False, v3_share=None, v3_pop=100,
           v3_qual=50, plane_share=None):
    """构造一份最小的 v2 评测 report model。

    hv_compared: per_layer_main_direction_hv 里有作者主方向的层数（默认 4，M4 内层）。
    hv_mismatches: 其中 matches_author=False 的层数（默认 0，全一致）。
    """
    hv = {}
    for i in range(1, 8):
        if i <= hv_compared:
            hv[str(i)] = {"dominant": "horizontal" if i % 2 == 0 else "vertical",
                          "author_dominant": "horizontal" if i % 2 == 0 else "vertical",
                          "matches_author": True}
        else:
            hv[str(i)] = {"dominant": "horizontal", "author_dominant": None,
                          "matches_author": None}
    for n in range(hv_mismatches):
        key = str(n + 1)
        if key in hv:
            hv[key]["matches_author"] = False
    m = {
        "available": True, "source": "handmade",
        "width": {
            "author_agreement_overall": width,
            "categories": {
                # agreement_length_mil 随 width 缩放，使长度加权平均与
                # author_agreement_overall 一致（对照真实量尺口径）。
                "power_trunk": {"agreement_length_mil": round(measured_length * width, 4),
                                "measured_length_mil": measured_length},
            },
        },
        "layout": {
            "layer_direction_consistency_mean_v2": layer_cons,
            "layer_direction_author_agreement_rate": 0.8333,
            "layer_direction_author_layers_compared": 6,
            "per_layer_main_direction_v2": {
                "0": {"dominant": "horizontal", "author_dominant": "horizontal", "matches_author": True},
                "1": {"dominant": "vertical", "author_dominant": "vertical", "matches_author": True},
                "2": {"dominant": "horizontal", "author_dominant": "horizontal", "matches_author": True},
                "3": {"dominant": "vertical", "author_dominant": "vertical", "matches_author": True},
                "4": {"dominant": "horizontal", "author_dominant": "horizontal", "matches_author": True},
                "5": {"dominant": "vertical", "author_dominant": "vertical", "matches_author": True},
                "6": {"dominant": "horizontal", "author_dominant": None, "matches_author": None},
            },
            # r2 新字段（A6 同板模式用）
            "per_layer_main_direction_hv": hv,
            "layer_direction_author_agreement_rate_hv": round(
                (hv_compared - hv_mismatches) / hv_compared, 4) if hv_compared else None,
            "layer_direction_author_agreement_matched_hv": hv_compared - hv_mismatches,
            "layer_direction_author_agreement_compared_hv": hv_compared,
            "layer_direction_author_layers_matched_hv": hv_compared - hv_mismatches,
            "layer_direction_author_layers_compared_hv": hv_compared,
            "bundle_v2": {"bundle_spacing_cv": bundle_cv},
        },
        "component_relation": {
            "decap_loop_v2": {
                "chip_terminated_count": decap_chip,
                "decap_pairs_measured": decap_total,
                "decap_via_terminated_count": decap_total - decap_chip,
                "decap_loop_length_mm_median": decap_med,
            },
        },
    }
    if v3_share is not None:
        m["component_relation"]["decap_direct_v3"] = {
            "population": v3_pop, "qualified": v3_qual,
            "share": v3_share, "threshold_l_mm": 1.02,
        }
    if plane_share is not None:
        m["component_relation"]["decap_plane_or_direct_share"] = plane_share
    m["differential"] = {
        "coupled_length_fraction_mean": coupling,
        "pairs_measured": 14,
    }
    m["redline"] = {"signal_pin_connectivity_pct": 90.0}
    if with_pairs:
        m["differential"]["pair_names"] = [
            {"base": "PAIR_A", "p_nets": ["PAIR_AP"], "n_nets": ["PAIR_AN"],
             "nets": ["PAIR_AN", "PAIR_AP"], "skew": 2.0},
            {"base": "SPK_OUT", "p_nets": ["SPK_OUTP"], "n_nets": ["SPK_OUTN"],
             "nets": ["SPK_OUTN", "SPK_OUTP"], "skew": 1.0},
        ]
    if author:
        # 作者的线宽一致率略高，去耦直连约 38.7%，回路中位数 1.0163，CV 0.4855，耦合 0.7946
        m["width"]["author_agreement_overall"] = 0.96
        m["layout"]["layer_direction_consistency_mean_v2"] = 0.60
        m["component_relation"]["decap_loop_v2"].update(
            chip_terminated_count=75, decap_pairs_measured=194,
            decap_loop_length_mm_median=1.0163)
        m["layout"]["bundle_v2"]["bundle_spacing_cv"] = 0.4855
        m["differential"]["coupled_length_fraction_mean"] = 0.7946
    return m


def _report(board="M4", ours=None, author=None, ruler="v2"):
    return {"ruler": ruler, "board": board, "board_summary": {}, "dimensions": [],
            "models": {"ours_ses": ours or _model(), "author_manual": author or _model(author=True)}}


def _result(**overrides):
    d = {
        "board": "M4", "wall_sec": 100.0, "clearance_error": 0,
        "dangling_copper": 0, "ses_warnings": 0, "via_count": 100,
        "signal_pin_connectivity_pct": 90.0,
        "routing_stats": {
            "signal_pin_connectivity_pct": 90.0,
            "c3_multi_width": {"widening_reverted_by_exact_drc": 1},
        },
        "human_diff": {
            "pairs_total": 19, "pairs_skinny": 2, "pairs_tuned": 17, "pairs_reverted": 0,
            "skew_before": {"PAIR_A|P": 20.0, "PAIR_B|P": 3.0},
            "skew_after": {"PAIR_A|P": 2.0, "PAIR_B|P": 3.0},
        },
        "human_width": {"nets_reverted": 1},
        "env": {"GPUROUTER_HR_ORDER": "1", "GPUROUTER_HR_DIFF": "1",
                "GPUROUTER_HR_BUNDLE": "1", "GPUROUTER_AUTHOR_RULES": ""},
    }
    d.update(overrides)
    return d


def _write_run(tmp_path, label, *, result=None, eval_report=None, ses_bytes=None,
               switches=None, board="M4", package="A", width_mode=None):
    d = os.path.join(str(tmp_path), label)
    os.makedirs(d, exist_ok=True)
    spec = {"dir": d, "board": board, "package": package,
            "switches": switches if switches is not None else
                        {"GPUROUTER_HR_ORDER": "1", "GPUROUTER_HR_DIFF": "1",
                         "GPUROUTER_HR_BUNDLE": "1"}}
    if width_mode:
        spec["width_mode"] = width_mode
    if result is not None:
        spec["result"] = _write_json(os.path.join(d, "run.json"), result)
    if eval_report is not None:
        spec["eval"] = _write_json(os.path.join(d, "eval.json"), eval_report)
    if ses_bytes is not None:
        with open(os.path.join(d, "route.ses"), "wb") as fh:
            fh.write(ses_bytes)
        spec["ses"] = os.path.join(d, "route.ses")
    return spec


def _rows_by_id(acc, cid):
    return [r for r in acc.rows if r.id == cid]


# ---------------------------------------------------------------------------
# 取数表 / 字段映射本身
# ---------------------------------------------------------------------------
def test_field_table_is_complete():
    ids = {e["id"] for e in ah.FIELD_TABLE}
    for need in ("A1", "A2/B1a", "A5", "A6 主方向", "A7 过孔", "B2 占比", "B3 耦合",
                 "B4 CV", "B5", "SW"):
        assert need in ids


def test_dig_deep_find_and_norm_switch():
    obj = {"a": {"b": [{"c": 7}]}, "env": {"GPUROUTER_X": 1}}
    assert ah.dig(obj, "a/b/0/c") == 7
    assert ah.dig(obj, "a/b/9/c", "d") == "d"
    assert ah.deep_find(obj, "GPUROUTER_X") == 1
    assert ah.norm_switch("path:rules.json") == "path:rules.json"
    assert ah.norm_switch(0) == "0" and ah.norm_switch(True) == "1"


def test_pick_report_selects_board_and_v2():
    run = ah.Run("x", {"dir": ".", "board": "M4"})
    all_reports = {
        "M4_v1": {"ruler": "v1-legacy", "models": {"ours_ses": {}}},
        "M4_v2": {"ruler": "v2", "models": {"ours_ses": {"available": True}}},
        "M1_v2": {"ruler": "v2", "models": {"ours_ses": {}}},
    }
    picked = run._pick_report(all_reports)
    assert picked is all_reports["M4_v2"]


# ---------------------------------------------------------------------------
# A 项
# ---------------------------------------------------------------------------
def test_a1_pass_fail_missing(tmp_path):
    ses = b"same bytes\n"
    ref = os.path.join(str(tmp_path), "reference")
    os.makedirs(ref, exist_ok=True)
    with open(os.path.join(ref, "route.ses"), "wb") as fh:
        fh.write(ses)
    good = _write_run(tmp_path, "off", result=_result(), ses_bytes=ses,
                      switches={"GPUROUTER_HR_ORDER": "0", "GPUROUTER_HR_DIFF": "0",
                                "GPUROUTER_HR_BUNDLE": "0"})
    bad = _write_run(tmp_path, "off_bad", result=_result(), ses_bytes=b"different\n",
                     switches={"GPUROUTER_ORDER": "0"})
    runs = {"off": ah.Run("off", good), "off_bad": ah.Run("off_bad", bad)}
    acc = ah.Acceptance(runs, {"a_off": "off", "reference_dir": ref},
                        dict(ah.DEFAULT_THRESHOLDS), reference_dir=ref)
    acc.check_a1()
    assert _rows_by_id(acc, "A1")[0].status == PASS
    # 换一个不同字节流、且声称开关不全 0 的运行 -> 不通过
    bad["switches"] = {"GPUROUTER_HR_ORDER": "1"}
    runs2 = {"off": ah.Run("off", bad)}
    acc2 = ah.Acceptance(runs2, {"a_off": "off", "reference_dir": ref},
                         dict(ah.DEFAULT_THRESHOLDS), reference_dir=ref)
    acc2.check_a1()
    assert _rows_by_id(acc2, "A1")[0].status == FAIL
    # 没有参照目录 -> 缺输入
    acc3 = ah.Acceptance({"off": ah.Run("off", good)}, {"a_off": "off", "reference_dir": ""},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_a1()
    assert _rows_by_id(acc3, "A1")[0].status == MISSING


def test_a2_a3_a4_pass_fail_missing(tmp_path):
    res = _result()
    run_spec = _write_run(tmp_path, "m4", result=res, eval_report=_report(ours=_model()))
    runs = {"m4": ah.Run("m4", run_spec)}
    acc = ah.Acceptance(runs, {"a_main": "m4", "baseline": "base"},
                        dict(ah.DEFAULT_THRESHOLDS))
    # 缺基线 -> A3 缺输入
    acc.check_connectivity("A3", "A", runs["m4"], None)
    assert _rows_by_id(acc, "A3")[0].status == MISSING
    # 构造基线
    base_spec = _write_run(tmp_path, "base", result=_result(signal_pin_connectivity_pct=90.0),
                           package="baseline")
    runs["base"] = ah.Run("base", base_spec)
    acc = ah.Acceptance(runs, {"a_main": "m4", "baseline": "base"},
                        dict(ah.DEFAULT_THRESHOLDS))
    acc.check_redline("A2", "A", runs["m4"])
    acc.check_connectivity("A3", "A", runs["m4"], runs["base"])
    acc.check_wall("A4", "A", runs["m4"])
    assert _rows_by_id(acc, "A2")[0].status == PASS
    assert _rows_by_id(acc, "A3")[0].status == PASS  # 下降 0
    assert _rows_by_id(acc, "A4")[0].status == PASS
    # 失败：红线非零 / 布通率下降 1pp / 超时
    res2 = _result(clearance_error=2, dangling_copper=3, ses_warnings=4,
                   signal_pin_connectivity_pct=89.0, wall_sec=1621.0)
    bad_spec = _write_run(tmp_path, "bad", result=res2, eval_report=_report())
    bad = ah.Run("bad", bad_spec)
    acc2 = ah.Acceptance({"bad": bad, "base": runs["base"]},
                         {"a_main": "bad", "baseline": "base"}, dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_redline("A2", "A", bad)
    acc2.check_connectivity("A3", "A", bad, runs["base"])
    acc2.check_wall("A4", "A", bad)
    assert _rows_by_id(acc2, "A2")[0].status == FAIL
    assert _rows_by_id(acc2, "A3")[0].status == FAIL
    assert _rows_by_id(acc2, "A4")[0].status == FAIL
    # 缺输入：字段缺失
    empty = ah.Run("empty", _write_run(tmp_path, "empty", result={}))
    acc3 = ah.Acceptance({"empty": empty}, {}, dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_redline("A2", "A", empty)
    acc3.check_wall("A4", "A", empty)
    assert _rows_by_id(acc3, "A2")[0].status == MISSING
    assert _rows_by_id(acc3, "A4")[0].status == MISSING


def test_a5_default_and_same_board_and_missing(tmp_path):
    # 2026-12-19 重判门槛：M1 0.89 / M2 0.28 / M3 0.77 / M4 0.83
    assert ah.DEFAULT_THRESHOLDS["a5_default_min_by_board"] == {
        "M1": 0.89, "M2": 0.28, "M3": 0.77, "M4": 0.83}
    assert ah.DEFAULT_THRESHOLDS["a5_avg_margin"] == 0.02
    specs = {}
    for b, w in (("M1", 0.90), ("M2", 0.30), ("M3", 0.80), ("M4", 0.85)):
        specs[b] = _write_run(tmp_path, b, result=_result(board=b), board=b,
                              eval_report=_report(board=b, ours=_model(width=w)))
    runs = {b: ah.Run(b, s) for b, s in specs.items()}
    roles = {"a_boards": {b: b for b in specs}, "control": {b: b for b in specs}}
    acc = ah.Acceptance(runs, roles, dict(ah.DEFAULT_THRESHOLDS))
    acc.check_a5()
    default_rows = [r for r in acc.rows if r.id == "A5" and "默认表模式" in r.title]
    assert len(default_rows) == 4 and all(r.status == PASS for r in default_rows)
    # M2 说明栏固定写 human_width 全回退 / 对照组等于基线
    m2 = [r for r in default_rows if "M2" in r.title][0]
    assert "human_width 在 M2 上全部回退" in m2.note and "对照组等于基线" in m2.note
    # 四板平均：ours 与 control 相同 -> 通过；表里印实测/对照组平均/门槛三个数
    avg_rows = [r for r in acc.rows if r.id == "A5" and "平均" in r.title]
    assert len(avg_rows) == 1 and avg_rows[0].status == PASS
    assert "实测" in avg_rows[0].measured and "对照组平均" in avg_rows[0].measured
    assert "门槛" in avg_rows[0].measured
    # 不通过：M1 线宽降到 0.40 (< 0.89)
    specs["M1"]["eval"] = _write_json(os.path.join(str(tmp_path), "M1", "e2.json"),
                                      _report(board="M1", ours=_model(width=0.40)))
    runs2 = {b: ah.Run(b, s) for b, s in specs.items()}
    acc2 = ah.Acceptance(runs2, roles, dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_a5()
    assert [r for r in acc2.rows if r.id == "A5" and "M1" in r.title][0].status == FAIL
    # 缺输入：没有 M4 运行
    roles3 = {"a_boards": {b: b for b in ("M1", "M2", "M3")}}
    runs3 = {b: runs[b] for b in ("M1", "M2", "M3")}
    acc3 = ah.Acceptance(runs3, roles3, dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_a5()
    assert any(r.status == MISSING for r in acc3.rows if r.id == "A5")
    # 同板模式：0.90 >= 0.86 通过；0.80 不通过；缺运行 -> 缺输入
    sb = _write_run(tmp_path, "sb", result=_result(board="M4"), board="M4",
                    package="A", width_mode="same_board",
                    eval_report=_report(board="M4", ours=_model(width=0.90)))
    acc4 = ah.Acceptance({"sb": ah.Run("sb", sb)}, {"a_same_board": "sb"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc4.check_a5_same_board()
    assert _rows_by_id(acc4, "A5")[0].status == PASS
    sb["eval"] = _write_json(os.path.join(str(tmp_path), "sb", "e2.json"),
                             _report(board="M4", ours=_model(width=0.80)))
    acc5 = ah.Acceptance({"sb": ah.Run("sb", sb)}, {"a_same_board": "sb"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc5.check_a5_same_board()
    assert _rows_by_id(acc5, "A5")[0].status == FAIL
    acc6 = ah.Acceptance({}, {}, dict(ah.DEFAULT_THRESHOLDS))
    acc6.check_a5_same_board()
    assert _rows_by_id(acc6, "A5")[0].status == MISSING


def test_a5_average_margin_override(tmp_path):
    """四板平均的余量是集中阈值 a5_avg_margin，可覆盖；实测/对照组/门槛三数都印。"""
    specs = {}
    for b in ah.DEFAULT_THRESHOLDS["boards"]:
        specs[b] = _write_run(tmp_path, b, result=_result(board=b), board=b,
                              eval_report=_report(board=b, ours=_model(width=0.80)))
    ctl_specs = {}
    for b in ah.DEFAULT_THRESHOLDS["boards"]:
        ctl_specs[b] = _write_run(tmp_path, "ctl_" + b, result=_result(board=b), board=b,
                                  package="control",
                                  eval_report=_report(board=b, ours=_model(width=0.85)))
    runs = {**{b: ah.Run(b, s) for b, s in specs.items()},
            **{("ctl_" + b): ah.Run("ctl_" + b, s) for b, s in ctl_specs.items()}}
    roles = {"a_boards": {b: b for b in specs},
             "control": {b: "ctl_" + b for b in specs}}
    # 我方 0.80 / 对照组 0.85，差 0.05：默认余量 0.02 -> 不通过（门槛 0.83）
    acc = ah.Acceptance(runs, roles, dict(ah.DEFAULT_THRESHOLDS))
    acc.check_a5()
    avg = [r for r in acc.rows if r.id == "A5" and "平均" in r.title][0]
    assert avg.status == FAIL
    assert "实测 0.8000 / 对照组平均 0.8500 / 门槛 0.8300" in avg.measured
    # 余量改 0.06 -> 门槛 0.79 -> 通过
    th = dict(ah.DEFAULT_THRESHOLDS, a5_avg_margin=0.06)
    acc2 = ah.Acceptance(runs, roles, th)
    acc2.check_a5()
    avg2 = [r for r in acc2.rows if r.id == "A5" and "平均" in r.title][0]
    assert avg2.status == PASS
    assert "门槛 0.7900" in avg2.measured


def test_a6_layer_direction_pass_fail_missing(tmp_path):
    # 新规则：一致 >= 比较层数 - 1（最多错一层）。4 层比较时 3/4 通过、2/4 不通过。
    sb = _write_run(tmp_path, "sb", result=_result(board="M4"), board="M4",
                    package="A", width_mode="same_board", eval_report=_report())
    runs = {"sb": ah.Run("sb", sb)}
    acc = ah.Acceptance(runs, {"a_same_board": "sb"}, dict(ah.DEFAULT_THRESHOLDS))
    acc.check_a6()
    match_rows = [r for r in acc.rows if r.id == "A6" and "主方向与作者一致" in r.title]
    assert match_rows and match_rows[0].status == PASS  # 4/4
    assert "比较了 4 层" in match_rows[0].note
    assert "不一致的层：无" in match_rows[0].note
    # 错 1 层 -> 3/4 >= 3 通过，说明栏点名不一致层
    sb["eval"] = _write_json(os.path.join(str(tmp_path), "sb", "e2.json"),
                             _report(ours=_model(hv_mismatches=1)))
    acc2 = ah.Acceptance({"sb": ah.Run("sb", sb)}, {"a_same_board": "sb"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_a6()
    row2 = [r for r in acc2.rows if r.id == "A6" and "主方向与作者一致" in r.title][0]
    assert row2.status == PASS and "3/4" in row2.measured
    assert "不一致的层：L1" in row2.note
    # 错 2 层 -> 2/4 < 3 不通过
    sb["eval"] = _write_json(os.path.join(str(tmp_path), "sb", "e3.json"),
                             _report(ours=_model(hv_mismatches=2)))
    acc3 = ah.Acceptance({"sb": ah.Run("sb", sb)}, {"a_same_board": "sb"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_a6()
    assert [r for r in acc3.rows if r.id == "A6" and "主方向与作者一致" in r.title][0].status == FAIL
    # 不可比：比较层数 2 < 3 -> 不可比
    sb["eval"] = _write_json(os.path.join(str(tmp_path), "sb", "e4.json"),
                             _report(ours=_model(hv_compared=2)))
    acc4 = ah.Acceptance({"sb": ah.Run("sb", sb)}, {"a_same_board": "sb"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc4.check_a6()
    row4 = [r for r in acc4.rows if r.id == "A6" and "主方向与作者一致" in r.title][0]
    assert row4.status == ah.UNCOMPARABLE and "不判" in row4.note
    # 缺输入：新字段不存在（旧字段 per_layer_main_direction_v2 有含斜线的 dominant，不许顶替）
    m5 = _model()
    for k in ("per_layer_main_direction_hv", "layer_direction_author_agreement_matched_hv",
              "layer_direction_author_agreement_compared_hv",
              "layer_direction_author_layers_matched_hv",
              "layer_direction_author_layers_compared_hv"):
        m5["layout"].pop(k, None)
    sb["eval"] = _write_json(os.path.join(str(tmp_path), "sb", "e5.json"), _report(ours=m5))
    acc5 = ah.Acceptance({"sb": ah.Run("sb", sb)}, {"a_same_board": "sb"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc5.check_a6()
    assert [r for r in acc5.rows if r.id == "A6" and "主方向与作者一致" in r.title][0].status == MISSING
    # 护栏缺对照组 -> 缺输入
    guard = [r for r in acc.rows if r.id == "A6" and "护栏" not in r.title and "层向一致性" in r.title]
    assert guard and all(r.status == MISSING for r in guard)


def test_a7_via_and_reverts(tmp_path):
    main = _write_run(tmp_path, "m", result=_result(via_count=105,
                      routing_stats={"signal_pin_connectivity_pct": 90.0,
                                     "c3_multi_width": {"widening_reverted_by_exact_drc": 0}},
                      human_width={"nets_reverted": 0}))
    base = _write_run(tmp_path, "b", result=_result(via_count=100,
                      routing_stats={"signal_pin_connectivity_pct": 90.0,
                                     "c3_multi_width": {"widening_reverted_by_exact_drc": 2}},
                      human_width={"nets_reverted": 3}), package="baseline")
    runs = {"m": ah.Run("m", main), "b": ah.Run("b", base)}
    acc = ah.Acceptance(runs, {"a_main": "m", "baseline": {"M4": "b"}},
                        dict(ah.DEFAULT_THRESHOLDS))
    acc.check_a7()
    rows = _rows_by_id(acc, "A7")
    assert len(rows) == 3
    assert all(r.status == PASS for r in rows)  # 105/100=5%<=10%，回退数下降
    # 不通过：过孔 +20%
    main["result"] = _write_json(os.path.join(str(tmp_path), "m", "r2.json"),
                                 _result(via_count=120,
                                         routing_stats={"signal_pin_connectivity_pct": 90.0,
                                                        "c3_multi_width": {"widening_reverted_by_exact_drc": 0}}))
    acc2 = ah.Acceptance({"m": ah.Run("m", main), "b": ah.Run("b", base)},
                         {"a_main": "m", "baseline": {"M4": "b"}}, dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_a7()
    assert [r for r in acc2.rows if r.id == "A7" and "过孔总数" in r.title][0].status == FAIL
    # 缺输入：没有基线
    acc3 = ah.Acceptance({"m": ah.Run("m", main)}, {"a_main": "m"}, dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_a7()
    assert any(r.status == MISSING for r in acc3.rows if r.id == "A7")


def test_a7_reverts_zero_baseline_formula(tmp_path):
    """智囊 2026-12-20 终审裁决 2：ok = (v < bv) if bv > 0 else (v == 0)。

    基线 = 0、我方 = 0 -> 通过，说明栏写「基线为 0，保持为 0」；
    基线 = 0、我方 > 0 -> 不通过；基线 > 0 仍要求严格下降（v == bv 不通过）。
    """
    main = _write_run(tmp_path, "m", result=_result(via_count=100,
                      routing_stats={"signal_pin_connectivity_pct": 90.0,
                                     "c3_multi_width": {"widening_reverted_by_exact_drc": 0}},
                      human_width={"nets_reverted": 0}))
    base = _write_run(tmp_path, "b", result=_result(via_count=100,
                      routing_stats={"signal_pin_connectivity_pct": 90.0,
                                     "c3_multi_width": {"widening_reverted_by_exact_drc": 0}},
                      human_width={"nets_reverted": 0}), package="baseline")
    acc = ah.Acceptance({"m": ah.Run("m", main), "b": ah.Run("b", base)},
                        {"a_main": "m", "baseline": {"M4": "b"}}, dict(ah.DEFAULT_THRESHOLDS))
    acc.check_a7()
    c3 = [r for r in acc.rows if r.id == "A7" and "C3 回退数" in r.title][0]
    assert c3.status == PASS and "基线为 0，保持为 0" in c3.note
    hw = [r for r in acc.rows if r.id == "A7" and "human_width" in r.title][0]
    assert hw.status == PASS and "基线为 0，保持为 0" in hw.note

    # 基线 = 0、我方 > 0 -> 不通过
    main2 = _write_run(tmp_path, "m2", result=_result(via_count=100,
                       routing_stats={"signal_pin_connectivity_pct": 90.0,
                                      "c3_multi_width": {"widening_reverted_by_exact_drc": 1}},
                       human_width={"nets_reverted": 0}))
    acc2 = ah.Acceptance({"m": ah.Run("m", main2), "b": ah.Run("b", base)},
                         {"a_main": "m", "baseline": {"M4": "b"}}, dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_a7()
    assert [r for r in acc2.rows if r.id == "A7" and "C3 回退数" in r.title][0].status == FAIL

    # 基线 > 0：要求严格下降；相等（不放宽成 <=）-> 不通过；更小 -> 通过
    base3 = _write_run(tmp_path, "b3", result=_result(via_count=100,
                       routing_stats={"signal_pin_connectivity_pct": 90.0,
                                      "c3_multi_width": {"widening_reverted_by_exact_drc": 2}},
                       human_width={"nets_reverted": 1}), package="baseline")
    main3 = _write_run(tmp_path, "m3", result=_result(via_count=100,
                       routing_stats={"signal_pin_connectivity_pct": 90.0,
                                      "c3_multi_width": {"widening_reverted_by_exact_drc": 2}},
                       human_width={"nets_reverted": 1}))
    acc3 = ah.Acceptance({"m": ah.Run("m", main3), "b": ah.Run("b", base3)},
                         {"a_main": "m", "baseline": {"M4": "b"}}, dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_a7()
    for title in ("C3 回退数", "human_width"):
        row = [r for r in acc3.rows if r.id == "A7" and title in r.title][0]
        assert row.status == FAIL and "基线为 0" not in row.note
    main4 = _write_run(tmp_path, "m4", result=_result(via_count=100,
                       routing_stats={"signal_pin_connectivity_pct": 90.0,
                                      "c3_multi_width": {"widening_reverted_by_exact_drc": 1}},
                       human_width={"nets_reverted": 0}))
    acc4 = ah.Acceptance({"m": ah.Run("m", main4), "b": ah.Run("b", base3)},
                         {"a_main": "m", "baseline": {"M4": "b"}}, dict(ah.DEFAULT_THRESHOLDS))
    acc4.check_a7()
    for title in ("C3 回退数", "human_width"):
        row = [r for r in acc4.rows if r.id == "A7" and title in r.title][0]
        assert row.status == PASS and "基线为 0" not in row.note


# ---------------------------------------------------------------------------
# B 项
# ---------------------------------------------------------------------------
def test_b1_matches_a2_to_a4(tmp_path):
    spec = _write_run(tmp_path, "b", result=_result(), eval_report=_report(), package="B")
    base = _write_run(tmp_path, "base", result=_result(), package="baseline")
    runs = {"b": ah.Run("b", spec), "base": ah.Run("base", base)}
    acc = ah.Acceptance(runs, {"b_main": "b", "baseline": {"M4": "base"}},
                        dict(ah.DEFAULT_THRESHOLDS))
    acc.check_redline("B1", "B", runs["b"])
    acc.check_connectivity("B1", "B", runs["b"], runs["base"])
    acc.check_wall("B1", "B", runs["b"])
    rows = _rows_by_id(acc, "B1")
    assert len(rows) == 3 and all(r.status == PASS for r in rows)


def test_b2_decap_v3_pass_fail_missing(tmp_path):
    """2026-12-19 重判：decap_direct_v3.share 判据 + 分母核对 + 旧口径只报告。"""
    # 字段还没到位 -> 新判据与分母核对都缺输入；旧口径/平面端接只报告，护栏照判
    spec = _write_run(tmp_path, "b", result=_result(), package="B", eval_report=_report())
    acc = ah.Acceptance({"b": ah.Run("b", spec)}, {"b_main": "b"},
                        dict(ah.DEFAULT_THRESHOLDS))
    acc.check_b2()
    rows = [r for r in acc.rows if r.id == "B2"]
    assert [r for r in rows if "新判据" in r.title][0].status == MISSING
    assert [r for r in rows if "分母核对" in r.title][0].status == MISSING
    assert [r for r in rows if "中位数" in r.title][0].status == PASS
    assert [r for r in rows if "旧口径" in r.title][0].status == ONLY_REPORT
    assert [r for r in rows if "平面端接" in r.title][0].status == ONLY_REPORT
    # 字段到位：我方 0.80 / 作者 0.85 -> >= 0.75 通过；population 都 100 -> 分母核对通过
    ours = _model(v3_share=0.80, v3_pop=100, v3_qual=80, plane_share=0.5)
    author = _model(author=True, v3_share=0.85, v3_pop=100, v3_qual=85, plane_share=0.6)
    spec["eval"] = _write_json(os.path.join(str(tmp_path), "b", "e2.json"),
                               _report(ours=ours, author=author))
    acc2 = ah.Acceptance({"b": ah.Run("b", spec)}, {"b_main": "b"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_b2()
    r2 = [r for r in acc2.rows if r.id == "B2"]
    judged = [r for r in r2 if "新判据" in r.title][0]
    assert judged.status == PASS
    assert "0.8000" in judged.measured and "0.8500" in judged.measured
    assert "population 100" in judged.measured and "qualified 80" in judged.measured
    assert [r for r in r2 if "分母核对" in r.title][0].status == PASS
    # 不通过：我方 0.70 < 作者 0.85 - 0.10 = 0.75
    ours2 = _model(v3_share=0.70, v3_pop=100, v3_qual=70)
    spec["eval"] = _write_json(os.path.join(str(tmp_path), "b", "e3.json"),
                               _report(ours=ours2, author=author))
    acc3 = ah.Acceptance({"b": ah.Run("b", spec)}, {"b_main": "b"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_b2()
    assert [r for r in acc3.rows if r.id == "B2" and "新判据" in r.title][0].status == FAIL
    # 分母相差超过一倍（我方 300 / 作者 100）-> 新判据标待定，分母核对标待定
    ours3 = _model(v3_share=0.90, v3_pop=300, v3_qual=270)
    spec["eval"] = _write_json(os.path.join(str(tmp_path), "b", "e4.json"),
                               _report(ours=ours3, author=author))
    acc4 = ah.Acceptance({"b": ah.Run("b", spec)}, {"b_main": "b"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc4.check_b2()
    assert [r for r in acc4.rows if r.id == "B2" and "新判据" in r.title][0].status == TBD
    pop_row = [r for r in acc4.rows if r.id == "B2" and "分母核对" in r.title][0]
    assert pop_row.status == TBD and "分母相差超过一倍，先查分类" in pop_row.note
    assert "300" in pop_row.measured and "100" in pop_row.measured
    # 缺输入：没有评测报告 -> 新判据、分母、护栏都缺输入
    spec5 = _write_run(tmp_path, "b5", result=_result(), package="B")
    acc5 = ah.Acceptance({"b5": ah.Run("b5", spec5)}, {"b_main": "b5"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc5.check_b2()
    rows5 = [r for r in acc5.rows if r.id == "B2"]
    assert all(r.status == MISSING for r in rows5
               if "新判据" in r.title or "分母核对" in r.title or "中位数" in r.title)


def test_b3_coupling_skew_pairmap(tmp_path):
    # 0.80 >= 0.7946 - 0.05 -> 通过
    # 新字段 pairs_within_tol_after / pairs_no_space 不存在 -> skew 达标、无空间两行缺输入
    hd = _result()["human_diff"].copy()
    spec = _write_run(tmp_path, "b", result=_result(human_diff=hd), package="B",
                      eval_report=_report())
    runs = {"b": ah.Run("b", spec)}
    acc = ah.Acceptance(runs, {"b_main": "b"}, dict(ah.DEFAULT_THRESHOLDS))
    acc.check_b3()
    rows = _rows_by_id(acc, "B3")
    assert [r for r in rows if "耦合占比" in r.title][0].status == PASS
    skew_row = [r for r in rows if "skew 达标" in r.title][0]
    nospace_row = [r for r in rows if "蛇形空间" in r.title][0]
    assert skew_row.status == MISSING and "pairs_within_tol_after" in skew_row.note
    assert nospace_row.status == MISSING and "pairs_no_space" in nospace_row.note
    # 旧口径不会被顶替：说明栏明确写「不用 ... 顶替」
    assert "顶替" in skew_row.note and "重算" not in skew_row.note
    # 新字段到位：14/19 不通过、2 对无空间不通过
    hd2 = dict(hd, pairs_within_tol_before=9, pairs_within_tol_after=14, pairs_no_space=2)
    spec2 = _write_run(tmp_path, "b2", result=_result(human_diff=hd2), package="B",
                       eval_report=_report())
    acc2 = ah.Acceptance({"b2": ah.Run("b2", spec2)}, {"b_main": "b2"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_b3()
    assert [r for r in acc2.rows if "skew 达标" in r.title][0].status == FAIL
    assert [r for r in acc2.rows if "蛇形空间" in r.title][0].status == FAIL
    # 17/19 达标、1 对无空间 -> 都通过
    hd3 = dict(hd, pairs_within_tol_before=10, pairs_within_tol_after=17, pairs_no_space=1)
    spec3 = _write_run(tmp_path, "b3", result=_result(human_diff=hd3), package="B",
                       eval_report=_report())
    acc3 = ah.Acceptance({"b3": ah.Run("b3", spec3)}, {"b_main": "b3"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_b3()
    assert [r for r in acc3.rows if "skew 达标" in r.title][0].status == PASS
    assert [r for r in acc3.rows if "蛇形空间" in r.title][0].status == PASS
    # 显式兜底开关 -> 用旧口径，说明栏标注是假设
    th = dict(ah.DEFAULT_THRESHOLDS, b3_allow_fallback=True)
    acc4 = ah.Acceptance({"b": ah.Run("b", spec)}, {"b_main": "b"}, th)
    acc4.check_b3()
    fb = [r for r in acc4.rows if "skew 达标" in r.title][0]
    assert fb.status != MISSING and "假设" in fb.note
    # 缺输入：没有 human_diff 也没有 post_smooth
    spec5 = _write_run(tmp_path, "b5", result={"board": "M4"}, package="B", eval_report=_report())
    acc5 = ah.Acceptance({"b5": ah.Run("b5", spec5)}, {"b_main": "b5"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc5.check_b3()
    assert [r for r in acc5.rows if "skew 达标" in r.title][0].status == MISSING
    assert [r for r in acc5.rows if "蛇形空间" in r.title][0].status == MISSING


def test_b4_bundle_cv_and_member(tmp_path):
    # 我方 0.50 <= 作者 0.4855 + 0.1 -> 通过；同层成员字段缺 -> 缺输入
    spec = _write_run(tmp_path, "b", result=_result(), package="B", eval_report=_report())
    runs = {"b": ah.Run("b", spec)}
    acc = ah.Acceptance(runs, {"b_main": "b"}, dict(ah.DEFAULT_THRESHOLDS))
    acc.check_b4()
    assert [r for r in acc.rows if r.id == "B4" and "CV" in r.title][0].status == PASS
    assert [r for r in acc.rows if r.id == "B4" and "同层成员" in r.title][0].status == MISSING
    # 补字段：我方 0.82，作者 0.85 -> floor=min(0.8,0.80)=0.80 -> 通过
    m = _model()
    m["layout"]["bundle_v2"]["bundle_same_layer_member_share"] = 0.82
    ma = _model(author=True)
    ma["layout"]["bundle_v2"]["bundle_same_layer_member_share"] = 0.85
    spec["eval"] = _write_json(os.path.join(str(tmp_path), "b", "e2.json"),
                               _report(ours=m, author=ma))
    acc2 = ah.Acceptance({"b": ah.Run("b", spec)}, {"b_main": "b"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_b4()
    assert [r for r in acc2.rows if r.id == "B4" and "同层成员" in r.title][0].status == PASS
    # 作者值低：0.70 -> floor=min(0.8,0.65)=0.65，我方 0.60 -> 不通过
    m["layout"]["bundle_v2"]["bundle_same_layer_member_share"] = 0.60
    ma["layout"]["bundle_v2"]["bundle_same_layer_member_share"] = 0.70
    spec["eval"] = _write_json(os.path.join(str(tmp_path), "b", "e3.json"),
                               _report(ours=m, author=ma))
    acc3 = ah.Acceptance({"b": ah.Run("b", spec)}, {"b_main": "b"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_b4()
    assert [r for r in acc3.rows if r.id == "B4" and "同层成员" in r.title][0].status == FAIL


def test_b3_pair_map_three_categories(tmp_path):
    """对应表三类：共有 / 仅 human_diff / 仅量尺，后两类各写不匹配原因。"""
    hd = _result()["human_diff"].copy()
    hd["pair_details"] = [
        {"pair": "EDP_TX_D0|P", "skew_before": 20.0, "skew_after": 2.0,
         "tol_mil": 5.0, "status": "ok"},
        {"pair": "HDMI_TX0N_PORT|HDMI_TX0P_PORT", "skew_before": 10.0,
         "skew_after": 9.0, "tol_mil": 5.0, "status": "no-space"},
        {"pair": "USB3_HOST1_DP|USB3_HOST1_DM", "skew_before": 8.0,
         "skew_after": 7.0, "tol_mil": 5.0, "status": "no-space"},
    ]
    m = _model(with_pairs=True)
    m["differential"]["pair_names"] = [
        {"base": "EDP_TX_D0", "p_nets": ["EDP_TX_D0P"], "n_nets": ["EDP_TX_D0N"],
         "nets": ["EDP_TX_D0N", "EDP_TX_D0P"], "skew": 2.0},
        {"base": "SPK_OUT", "p_nets": ["SPK_OUTP"], "n_nets": ["SPK_OUTN"],
         "nets": ["SPK_OUTN", "SPK_OUTP"], "skew": 1.0},
    ]
    spec = _write_run(tmp_path, "b", result=_result(human_diff=hd), package="B",
                      eval_report=_report(ours=m))
    r = ah.Run("b", spec)
    acc = ah.Acceptance({"b": r}, {"b_main": "b"}, dict(ah.DEFAULT_THRESHOLDS))
    sn = ah.skew_numbers(ah.Metrics(r), 5.0)
    acc._pair_map(r, sn)
    counts = acc.pair_map["counts"]
    assert counts["shared"] == 1
    assert counts["human_diff_only"] == 2  # HDMI_TX0N_PORT / USB3_HOST1_DP|DM
    assert counts["ruler_only"] == 1       # SPK_OUT
    for row in acc.pair_map["rows"]:
        if row["category"] != "共有":
            assert "后缀" in row["reason"]
    shared = [x for x in acc.pair_map["rows"] if x["category"] == "共有"][0]
    assert shared["ruler_pair"] == "EDP_TX_D0" and shared["ruler_skew"] == 2.0
    # Markdown 渲染含三类表头与原因列
    md = ah.render_markdown(acc)
    assert "共有 1 对；仅 human_diff 2 对；仅量尺 1 对" in md
    assert "SPK_OUT" in md and "不匹配原因" in md
    # 缺输入：量尺侧没有 pair_names
    m2 = _model()
    spec["eval"] = _write_json(os.path.join(str(tmp_path), "b", "e2.json"),
                               _report(ours=m2))
    acc2 = ah.Acceptance({"b": ah.Run("b", spec)}, {"b_main": "b"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_b3()
    assert [r for r in acc2.rows if "对应表" in r.title][0].status == MISSING
    # 缺输入：运行侧没有差分对名字
    hd2 = {k: v for k, v in hd.items() if k not in ("pair_details", "skew_before", "skew_after")}
    spec2 = _write_run(tmp_path, "b2", result=_result(human_diff=hd2), package="B",
                       eval_report=_report(ours=_model(with_pairs=True)))
    acc3 = ah.Acceptance({"b2": ah.Run("b2", spec2)}, {"b_main": "b2"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_b3()
    assert [r for r in acc3.rows if "对应表" in r.title][0].status == MISSING


def test_b5_fallback_per_switch_and_missing(tmp_path):
    """HR_ORDER 按 decap_direct_v3.share 判；B5 三态 + 重复运行门槛按指标各自算。"""
    full_ev = _model(decap_chip=85, decap_total=194, decap_med=0.5,
                     coupling=0.80, bundle_cv=0.50, v3_share=0.40)
    full = _write_run(tmp_path, "full", result=_result(), package="B",
                      eval_report=_report(ours=full_ev))
    # 关 HR_ORDER：v3 share 0.40 -> 0.30，相对降 25% >5%、绝对降 0.10>0.02 -> 回落
    off_ev = _model(decap_chip=60, decap_total=194, decap_med=2.0,
                    coupling=0.80, bundle_cv=0.50, v3_share=0.30)
    off = _write_run(tmp_path, "off_order", result=_result(), package="B",
                     eval_report=_report(ours=off_ev))
    runs = {"full": ah.Run("full", full), "off_order": ah.Run("off_order", off)}
    roles = {"b_main": "full", "b_off": {"GPUROUTER_HR_ORDER": "off_order"}}
    acc = ah.Acceptance(runs, roles, dict(ah.DEFAULT_THRESHOLDS))
    acc.check_b5()
    order_rows = [r for r in acc.rows if r.id == "B5" and "HR_ORDER" in r.title]
    assert order_rows
    own = [r for r in order_rows if "decap_direct_v3.share" in r.title][0]
    assert own.status == PASS
    # 旧口径占比与回路中位数不是 own 指标，不参与判定但仍报数
    assert not any("旧口径" in r.title for r in order_rows if r.id == "B5")
    assert any(i["metric"] == "decap_median_mm" for i in acc.b5_info)
    assert any(i["metric"] == "decap_chip_share" for i in acc.b5_info)
    # 缺输入：没有 b_off
    acc2 = ah.Acceptance({"full": ah.Run("full", full)}, {"b_main": "full"},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_b5()
    assert _rows_by_id(acc2, "B5")[0].status == MISSING
    # 重复运行：两次差值的 2 倍抬高门槛 -> 原本 PASS 的回落变成 FAIL
    rep_ev = _model(decap_chip=100, decap_total=194, decap_med=0.5,
                    coupling=0.80, bundle_cv=0.50, v3_share=0.60)
    rep = _write_run(tmp_path, "repeat", result=_result(), package="B",
                     eval_report=_report(ours=rep_ev))
    runs3 = {"full": ah.Run("full", full), "off_order": ah.Run("off_order", off),
             "repeat": ah.Run("repeat", rep)}
    roles3 = dict(roles, repeat="repeat")
    acc3 = ah.Acceptance(runs3, roles3, dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_b5()
    assert [r for r in acc3.rows if "HR_ORDER" in r.title and "decap_direct_v3.share" in r.title][0].status == FAIL
    thr = acc3.b5_thresholds["per_metric"]["decap_direct_v3_share"]
    assert thr["rel"] > ah.DEFAULT_THRESHOLDS["b5_rel_min"]
    assert thr["abs"] > ah.DEFAULT_THRESHOLDS["b5_abs_min"]


def test_b5_hr_order_same_seed_params(tmp_path):
    """HR_ORDER 全开/单关除该开关外须同种子同参数，不同在 SW 行标出来。"""
    full_spec = _write_run(tmp_path, "full", result=_result(), package="B",
                           eval_report=_report(ours=_model(v3_share=0.4)))
    full_spec["seed"] = 42
    full_spec["params"] = {"pitch_mil": 2.0, "max_iters": 8}
    full_spec["switches"] = {"GPUROUTER_HR_ORDER": "1", "GPUROUTER_HR_BUNDLE": "1"}
    off_spec = _write_run(tmp_path, "off", result=_result(), package="B",
                          eval_report=_report(ours=_model(v3_share=0.3)))
    off_spec["seed"] = 42
    off_spec["params"] = {"pitch_mil": 2.0, "max_iters": 8}
    off_spec["switches"] = {"GPUROUTER_HR_ORDER": "0", "GPUROUTER_HR_BUNDLE": "1"}
    runs = {"full": ah.Run("full", full_spec), "off": ah.Run("off", off_spec)}
    roles = {"b_main": "full", "b_off": {"GPUROUTER_HR_ORDER": "off"}}
    acc = ah.Acceptance(runs, roles, dict(ah.DEFAULT_THRESHOLDS))
    acc.check_b5_pair_conditions()
    pair = [r for r in acc.rows if "HR_ORDER 回落配对" in r.title][0]
    assert pair.status == PASS
    # 改种子 -> FAIL
    off_spec["seed"] = 7
    runs2 = {"full": ah.Run("full", full_spec), "off": ah.Run("off", off_spec)}
    acc2 = ah.Acceptance(runs2, roles, dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_b5_pair_conditions()
    pair2 = [r for r in acc2.rows if "HR_ORDER 回落配对" in r.title][0]
    assert pair2.status == FAIL and "种子" in pair2.note
    # 改一个非 HR_ORDER 的开关 -> FAIL
    off_spec["seed"] = 42
    off_spec["switches"]["GPUROUTER_HR_BUNDLE"] = "0"
    runs3 = {"full": ah.Run("full", full_spec), "off": ah.Run("off", off_spec)}
    acc3 = ah.Acceptance(runs3, roles, dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_b5_pair_conditions()
    pair3 = [r for r in acc3.rows if "HR_ORDER 回落配对" in r.title][0]
    assert pair3.status == FAIL and "GPUROUTER_HR_BUNDLE" in pair3.note


def test_switch_record_check_pass_fail_missing(tmp_path):
    # 声称的状态必须与运行自己 env 里记录的逐项一致（包括未声称但在记录里出现的开关）
    spec = _write_run(tmp_path, "s", result=_result(),
                      switches={"GPUROUTER_HR_ORDER": "1", "GPUROUTER_HR_DIFF": "1",
                                "GPUROUTER_HR_BUNDLE": "1", "GPUROUTER_AUTHOR_RULES": ""})
    acc = ah.Acceptance({"s": ah.Run("s", spec)}, {}, dict(ah.DEFAULT_THRESHOLDS))
    acc.check_switch_records()
    assert _rows_by_id(acc, "SW")[0].status == PASS
    spec["switches"]["GPUROUTER_HR_ORDER"] = "0"  # 与运行记录 1 对不上
    acc2 = ah.Acceptance({"s": ah.Run("s", spec)}, {}, dict(ah.DEFAULT_THRESHOLDS))
    acc2.check_switch_records()
    assert _rows_by_id(acc2, "SW")[0].status == FAIL
    spec2 = _write_run(tmp_path, "s2", result=_result(), switches={})
    acc3 = ah.Acceptance({"s2": ah.Run("s2", spec2)}, {}, dict(ah.DEFAULT_THRESHOLDS))
    acc3.check_switch_records()
    assert _rows_by_id(acc3, "SW")[0].status == MISSING
    acc4 = ah.Acceptance({"n": ah.Run("n", {"dir": str(tmp_path / "none")})}, {},
                         dict(ah.DEFAULT_THRESHOLDS))
    acc4.check_switch_records()
    assert _rows_by_id(acc4, "SW")[0].status == MISSING


def test_manifest_cli_and_outputs(tmp_path):
    """端到端：manifest -> Markdown / JSON，缺输入不崩溃、JSON 可回读。"""
    ref_dir = os.path.join(str(tmp_path), "reference")
    os.makedirs(ref_dir, exist_ok=True)
    with open(os.path.join(ref_dir, "r.ses"), "wb") as fh:
        fh.write(b"ses\n")
    off = _write_run(tmp_path, "off", result=_result(), ses_bytes=b"ses\n",
                     switches={"GPUROUTER_HR_ORDER": "0"},
                     eval_report=_report())
    base = _write_run(tmp_path, "base", result=_result(), package="baseline",
                      switches={"GPUROUTER_HR_ORDER": "0"}, eval_report=_report())
    manifest = {
        "runs": {**{"off": off, "base": base}},
        "roles": {"a_off": "off", "a_main": "off", "reference_dir": ref_dir,
                  "baseline": {"M4": "base"}},
    }
    mf = _write_json(str(tmp_path / "manifest.json"), manifest)
    md_path = str(tmp_path / "out.md")
    js_path = str(tmp_path / "out.json")
    rc = ah.main(["--manifest", mf, "--out-md", md_path, "--out-json", js_path])
    assert rc == 0
    md = open(md_path, encoding="utf-8").read()
    js = json.load(open(js_path, encoding="utf-8"))
    assert "总判定" in md and "| 编号 |" in md
    assert "取数表" in md
    assert js["schema"] == "accept_humanlike/1"
    assert js["rows"] and js["verdict"]["text"]
    assert any(r["id"] == "A1" for r in js["rows"])
    # 阈值覆盖
    thf = _write_json(str(tmp_path / "th.json"), {"a4_max_wall_sec": 10.0})
    rc2 = ah.main(["--manifest", mf, "--thresholds-json", thf,
                   "--out-json", str(tmp_path / "out2.json")])
    assert rc2 == 0
    js2 = json.load(open(str(tmp_path / "out2.json"), encoding="utf-8"))
    assert js2["thresholds"]["a4_max_wall_sec"] == 10.0
    assert [r for r in js2["rows"] if r["id"] == "A4"][0]["status"] == FAIL


def test_empty_invocation_never_crashes(tmp_path):
    """完全空输入：所有项都缺输入，不抛异常。"""
    md = ah.render_markdown(ah.Acceptance({}, {}, dict(ah.DEFAULT_THRESHOLDS)))
    assert "缺输入" in md and "总判定" in md
    rc = ah.main(["--out-md", str(tmp_path / "empty.md")])
    assert rc == 0


def test_bundle_member_share_accepts_ruler_field_name_20261222():
    """量尺实际输出 layout.bundle_v2.same_layer_member_share；候选表必须含它。"""
    cands = ah.CANDIDATE_FIELDS["bundle_member_share"]
    assert "same_layer_member_share" in cands
    assert cands[0] == "same_layer_member_share"


def test_b_baseline_role_is_optional_20261222():
    """包 B 基线角色可选；未设时退回共享基线，设置后按名取运行。"""
    src = open(ah.__file__, encoding="utf-8").read()
    assert 'self.roles.get("b_baseline")' in src
    assert 'or base' in src
