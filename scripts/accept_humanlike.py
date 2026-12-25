#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""包 A / 包 B 验收脚本（只读现成结果，不重跑布线、不重跑评测）。

输入：一次或多次端到端运行的结果目录（每个带标签和声称的开关状态）、可选的参照
目录（开关全 0 的 SES 参照）、基线目录和对照组目录，以及调用方传入的 v2 评测报告。
输出：一张逐条「通过 / 不通过 / 缺输入 / 待定 / 不可比 / 仅报数」的表（Markdown + JSON），
表下一行总判定。

判据来源：
  * 蓝图验收单 scratch/blueprint_humanlike_zhinang.md 第 60-77 行；
  * 智囊 2026-12-18 22:48 的裁决 scratch/acceptance_criteria_zhinang_20261218.md
    「二、落地清单」，以及后续「三、23:58 补充」「四、A5 重判 00:50」
    「五、B2 重判 02:05」。后者覆盖前者的对应条目。

铁律：
  * 只读。不 import cupy / torch，不触发任何 GPU 内核，不写别人的文件。
  * 缺任何输入都不崩溃：对应的行写「缺输入」并说明缺哪个文件 / 哪个字段。
  * 阈值全部集中在 DEFAULT_THRESHOLDS，可用 --thresholds-json / --set 覆盖。

用法（最简）：
  python scripts/accept_humanlike.py --manifest runs.json --out-md acc.md --out-json acc.json

manifest 结构见 scratch/pkgB_20261218/acceptance.md。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 阈值（唯一一处；命令行 --thresholds-json / --set 可覆盖）
# ---------------------------------------------------------------------------
DEFAULT_THRESHOLDS: Dict[str, Any] = {
    # 通用
    "boards": ["M1", "M2", "M3", "M4"],
    "main_board": "M4",
    # A3 / B1 引脚布通率允许的下降（百分点）
    "a3_max_drop_pp": 0.5,
    # A4 / B1 整板时间上限（秒）
    "a4_max_wall_sec": 1620.0,
    # A5 默认线宽表模式：各板 v2 长度加权线宽一致率下限
    # 2026-12-19 00:50 智囊重判：逐板取真实对照组减 0.05、四舍五入到两位。
    "a5_default_min_by_board": {"M1": 0.89, "M2": 0.28, "M3": 0.77, "M4": 0.83},
    # A5 四板长度加权平均：不低于对照组平均减该余量（不用单板的 0.05，
    # 否则四板都过时它必然成立、这条线多余）。
    "a5_avg_margin": 0.02,
    # A5 同板模式（只在 M4 上验）
    "a5_same_board_min": 0.86,
    "a5_same_board_board": "M4",
    # A6 同板模式（2026-12-18 23:58 智囊补充）：最多错一层，即一致层数 >= 比较层数 - 1。
    # 比较层数少于 a6_min_compared 层不判，标「不可比」。
    "a6_allowed_mismatch": 1,
    "a6_min_compared": 3,
    # A6 护栏：长度加权层向一致性不低于对照组减该值
    "a6_consistency_margin": 0.05,
    # A7 过孔总数增幅上限
    "a7_max_via_increase": 0.10,
    # B2 去耦（2026-12-19 02:05 重判）：decap_direct_v3.share 我方不低于作者减该值（百分点）。
    # 旧的「到芯片脚直连占比」判据不再判，只报告。
    "b2_max_share_gap_pp": 10.0,
    # B2 分母核对：两边 population 相差超过该倍数（一倍=2.0）时不直接判，标待定先查分类。
    "b2_pop_max_ratio": 2.0,
    # B2 护栏：去耦实铜回路中位数不超过作者值的倍数
    "b2_max_median_ratio": 1.2,
    # B3 耦合占比不低于作者值减该值
    "b3_coupling_margin": 0.05,
    # B3 skew 达标对数下限 / 期望总对数 / 没有蛇形空间的对上限
    "b3_skew_ok_min": 17,
    "b3_expected_pairs": 19,
    "b3_nospace_max": 1,
    # B3 skew 达标对数直接用 human_diff 报告 pairs_within_tol_after（每类自己的 max_skew_mil）。
    # 下面的 5 mil 只用于显式 --set b3_allow_fallback=true 时的兜底（口径是假设，说明栏会写明）。
    "b3_skew_tol_mil": 5.0,
    "b3_allow_fallback": False,
    # B4 成束间距 CV 不超过作者值加该值
    "b4_cv_margin": 0.1,
    # B4 同层成员占比门槛 = min(b4_member_min, 作者值 - b4_member_author_margin)
    "b4_member_min": 0.8,
    "b4_member_author_margin": 0.05,
    # B5 「看得到回落」：朝变差方向，且相对变化 >= b5_rel_min 且绝对变化 >= b5_abs_min
    "b5_rel_min": 0.05,
    "b5_abs_min": 0.02,
    # B5 有同配置重复运行时，门槛取 max(上面两个值, 两次差值 * 该系数)
    "b5_repeat_factor": 2.0,
    # B5 其他指标超过该相对变化就标出来，留给人在报告里说明原因
    "b5_flag_rel": 0.05,
}

# 判定用到的开关名（manifest 里可以再加，脚本只对出现过的名字做核对）
KNOWN_SWITCHES: Tuple[str, ...] = (
    "GPUROUTER_HUMAN_WIDTH",
    "GPUROUTER_HUMAN_CLEAN",
    "GPUROUTER_HUMAN_DIFF",
    "GPUROUTER_TRUE_WIDTH",
    "GPUROUTER_AUTHOR_RULES",
    "GPUROUTER_HR_ORDER",
    "GPUROUTER_HR_DIFF",
    "GPUROUTER_HR_BUNDLE",
)

# B5：每个开关只按它对应的指标判。方向是「关掉开关后变差」的方向。
B5_SWITCH_METRICS: Dict[str, List[Tuple[str, str]]] = {
    # 2026-12-19 02:05 重判：HR_ORDER 改看 decap_direct_v3.share（关掉去耦优先应下降）。
    "GPUROUTER_HR_ORDER": [("decap_direct_v3_share", "lower")],
    "GPUROUTER_HR_DIFF": [
        ("coupling", "lower"),
        ("skew_ok_pairs", "lower"),
        ("nospace_pairs", "higher"),
    ],
    "GPUROUTER_HR_BUNDLE": [("bundle_cv", "higher"), ("bundle_member_share", "lower")],
}

# 全部 B5 指标（自己的指标判，其他指标只报数）
B5_ALL_METRICS: Tuple[str, ...] = (
    "decap_direct_v3_share",
    "decap_chip_share",
    "decap_median_mm",
    "coupling",
    "skew_ok_pairs",
    "nospace_pairs",
    "bundle_cv",
    "bundle_member_share",
)

METRIC_LABEL: Dict[str, str] = {
    "decap_direct_v3_share": "decap_direct_v3.share（非铺铜去耦直连芯片脚占比）",
    "decap_chip_share": "旧口径 到芯片脚直连占比（只报告）",
    "decap_median_mm": "去耦实铜回路中位数 mm",
    "coupling": "v2 长度加权耦合占比",
    "skew_ok_pairs": "human_diff 后 skew 达标对数",
    "nospace_pairs": "没有蛇形空间的对数",
    "bundle_cv": "v2 成束间距 CV",
    "bundle_member_share": "总线组内同层成员占比",
}

PASS = "通过"
FAIL = "不通过"
MISSING = "缺输入"
TBD = "待定"
UNCOMPARABLE = "不可比"
ONLY_REPORT = "仅报数"

# 取数表：每个检查项从哪个文件、哪个字段读。写进输出，测试里逐项核对。
FIELD_TABLE: List[Dict[str, str]] = [
    {"id": "A1", "file": "运行目录/*.ses 或 运行结果 JSON",
     "field": "ses_sha256 / ses_path",
     "how": "对运行目录的 SES 与参照目录的 SES 各算 SHA-256 比对（结果 JSON 里有记录值时同时核对记录值）"},
    {"id": "A2/B1a", "file": "运行结果 JSON", "field": "clearance / dangling / ses_warnings（pkgA 臂）或 clearance_error / dangling_copper / ses_warnings（ledger）或 row.gpu.*",
     "how": "三项都取运行自己留下的数；不取评测报告里的红线列"},
    {"id": "A3/B1b", "file": "运行结果 JSON", "field": "signal_pin_connectivity_pct（或 row.gpu.signal_pin_connectivity_pct / row.connectivity.signal_pin_connectivity_pct）",
     "how": "与基线目录同字段相减，下降不超过 a3_max_drop_pp 个百分点"},
    {"id": "A4/B1c", "file": "运行结果 JSON", "field": "wall_sec（缺则 row.gpu.elapsed_sec）",
     "how": "整板不超过 a4_max_wall_sec 秒"},
    {"id": "A5", "file": "v2 评测报告 human_likeness_<板>.json", "field": "models.ours_ses.width.author_agreement_overall；models.ours_ses.width.categories.*.agreement_length_mil / measured_length_mil",
     "how": "默认表模式逐板门槛 M1 0.89 / M2 0.28 / M3 0.77 / M4 0.83（2026-12-19 重判：对照组减 0.05）；四板平均 >= 对照组平均 - a5_avg_margin(=0.02)，表里印实测/对照组平均/门槛三个数；M2 说明栏固定写 human_width 全回退、对照组等于基线；同板模式只在 M4 判 0.86"},
    {"id": "A6 主方向", "file": "r2 v2 评测报告 human_likeness_<板>.json",
     "field": "models.ours_ses.layout.per_layer_main_direction_hv（逐层 dominant/author_dominant/matches_author）；汇总 layer_direction_author_agreement_matched_hv / layer_direction_author_agreement_compared_hv（或 layer_direction_author_layers_matched_hv / _compared_hv）",
     "how": "同板模式：一致层数 >= 比较层数 - 1（最多错一层）；比较层数 < 3 标不可比；说明栏点名不一致层；取不到新字段写缺输入，不拿含斜线的旧字段顶替"},
    {"id": "A6 护栏", "file": "v2 评测报告", "field": "models.ours_ses.layout.layer_direction_consistency_mean_v2",
     "how": "不低于对照组同字段减 a6_consistency_margin"},
    {"id": "A7 过孔", "file": "运行结果 JSON", "field": "via_count（或 row.gpu.via_count）", "how": "不超过基线 via_count * (1 + a7_max_via_increase)"},
    {"id": "A7 C3 回退", "file": "运行结果 JSON", "field": "routing_stats.c3_multi_width.widening_reverted_by_exact_drc（深搜 c3_multi_width）",
     "how": "基线 > 0 时要求严格下降（v < bv）；基线 = 0 时我方保持 0 即通过（v == 0），说明栏注明「基线为 0，保持为 0」（智囊 2026-12-20 终审裁决 2：ok = (v < bv) if bv > 0 else (v == 0)）"},
    {"id": "A7 human_width", "file": "运行结果 JSON", "field": "human_width.nets_reverted（深搜 human_width）",
     "how": "同上：基线 > 0 时要求严格下降，基线 = 0 时我方保持 0 即通过；包 A 主运行关闭 human_width 时该字段本来就不存在"},
    {"id": "B2 占比", "file": "v2 评测报告", "field": "models.ours_ses / author_manual .component_relation.decap_direct_v3.{population,qualified,share,threshold_l_mm}",
     "how": "2026-12-19 重判：我方 share >= 作者 share - b2_max_share_gap_pp 个百分点；两个 share 连同各自 population/qualified 都印；分母相差超过 b2_pop_max_ratio 倍标待定先查分类；量尺字段未到位写缺输入"},
    {"id": "B2 分母核对", "file": "v2 评测报告", "field": "models.*.component_relation.decap_direct_v3.population",
     "how": "两边 population 相差超过 b2_pop_max_ratio（默认 2）倍时不直接判，标待定并写「分母相差超过一倍，先查分类」"},
    {"id": "B2 旧口径", "file": "v2 评测报告", "field": "component_relation.decap_loop_v2.chip_terminated_count / decap_pairs_measured；作者同字段",
     "how": "只报告不判（原「到芯片脚直连占比」判据已废）"},
    {"id": "B2 平面端接", "file": "v2 评测报告", "field": "models.*.component_relation.decap_plane_or_direct_share",
     "how": "只报告不判；分母是全部去耦电容，铺铜直连和焊盘旁打孔都算平面端接"},
    {"id": "B2 护栏", "file": "v2 评测报告", "field": "models.ours_ses.component_relation.decap_loop_v2.decap_loop_length_mm_median；作者同字段",
     "how": "我方不超过作者值 * b2_max_median_ratio"},
    {"id": "B3 耦合", "file": "v2 评测报告", "field": "models.ours_ses.differential.coupled_length_fraction_mean；作者同字段",
     "how": "不低于作者值减 b3_coupling_margin"},
    {"id": "B3 skew", "file": "运行结果 JSON 的 human_diff 报告", "field": "human_diff.pairs_within_tol_after（达标对数，按每类 max_skew_mil 判）；总数 human_diff.pairs_total",
     "how": "直接用报告里的达标对数，>= b3_skew_ok_min；字段暂缺则写缺输入，不用 5 mil 或 post_smooth 顶替；显式 --set b3_allow_fallback=true 才走旧口径并标注假设"},
    {"id": "B3 无空间", "file": "运行结果 JSON 的 human_diff 报告", "field": "human_diff.pairs_no_space",
     "how": "不超过 b3_nospace_max；字段暂缺则写缺输入，不用 pairs_reverted / post_smooth 顶替"},
    {"id": "B3 对应表", "file": "运行结果 JSON + r2 v2 评测报告", "field": "human_diff.pair_details[].pair（或 skew_before/skew_after 的键）；models.ours_ses.differential.pair_names[].base",
     "how": "共有对正常对照（含量尺 skew）；仅 human_diff / 仅量尺各自单列并写「命名后缀规则不同」的原因；任一侧名字取不到写缺输入"},
    {"id": "B4 CV", "file": "v2 评测报告", "field": "models.ours_ses.layout.bundle_v2.bundle_spacing_cv；作者同字段",
     "how": "不超过作者值加 b4_cv_margin"},
    {"id": "B4 同层成员", "file": "v2 评测报告", "field": "models.ours_ses.layout.<总线组内同层成员占比新字段>；作者同字段",
     "how": "不低于 min(b4_member_min, 作者值 - b4_member_author_margin)；取不到写缺输入"},
    {"id": "B5", "file": "全开运行 + 单关运行（+ 同配置重复运行）", "field": "上面各指标字段；HR_ORDER 对应 decap_direct_v3.share",
     "how": "朝变差方向且相对变化 >= b5_rel_min 且绝对变化 >= b5_abs_min；有重复运行时门槛按指标取两次差值 * b5_repeat_factor 与默认值中较大的；HR_ORDER 两次跑法须同种子同参数"},
    {"id": "SW", "file": "运行结果 JSON 的 env / switches / env_switches，或运行目录 run_env.json", "field": "各 GPUROUTER_* 开关值；manifest 的 seed / params",
     "how": "与调用方声称的开关状态逐项比对；HR_ORDER 全开/单关对除该开关外种子/开关/参数须相同，不同标出来"},
]

# 量尺正在补的字段：字段名还没定，脚本按候选名找，找不到就写缺输入。
CANDIDATE_FIELDS: Dict[str, Tuple[str, ...]] = {
    # A6 同板模式主方向：2026-12-18 23:58 新字段（r2 报告）。
    # layout.per_layer_main_direction_hv：逐层只算 H/V 的主方向与作者对照；
    # 同层的汇总数在 layout 上直接用下面三个名字读（见 _hv_layer_match）：
    #   layer_direction_author_agreement_rate_hv
    #   layer_direction_author_agreement_matched_hv / layer_direction_author_layers_matched_hv
    #   layer_direction_author_agreement_compared_hv / layer_direction_author_layers_compared_hv
    # 老字段 per_layer_main_direction_v2 含斜线占比（只用于护栏/报数），不拿来判同板主方向。
    "hv_only_layer_dir": (
        "per_layer_main_direction_hv",
        "per_layer_main_direction_hv_only",
        "per_layer_direction_hv",
    ),
    # 总线组内同层成员占比
    "bundle_member_share": (
        # 2026-12-22: 量尺 benchmarks/human_likeness_eval.py 实际输出的是
        # layout.bundle_v2.same_layer_member_share；旧候选名都取不到，导致 B4/B5
        # 的「总线组内同层成员占比」一直误写缺输入。
        "same_layer_member_share",
        "bundle_same_layer_member_share",
        "bundle_member_same_layer_share",
        "bundle_same_layer_share",
        "bundle_member_share",
    ),
    # 差分对名字清单（量尺正在补；取不到就写缺输入）
    "diff_pair_list": (
        "pair_names", "diff_pair_names", "pair_list", "pairs_detail", "per_pair",
        "pairs_v2", "differential_pairs", "pair_names_v2",
        # 注意：不要把 "pairs" 放进来 —— 它可能是整数 counts（如 pairs_measured）。
    ),
    # 去耦直连占比（量尺显式给出时优先用）
    "decap_chip_share": (
        "chip_terminated_share",
        "chip_terminated_ratio",
        "chip_terminated_fraction",
    ),
    "decap_via_share": (
        "via_terminated_share",
        "via_terminated_ratio",
        "via_terminated_fraction",
    ),
}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dig(obj: Any, path: str, default: Any = None) -> Any:
    """按 'a/b/c' 取值；任何一层缺失或类型不对都返回 default。"""
    cur = obj
    for key in path.split("/"):
        if key == "":
            continue
        if isinstance(cur, dict):
            if key not in cur:
                return default
            cur = cur[key]
        elif isinstance(cur, list):
            try:
                cur = cur[int(key)]
            except (ValueError, IndexError):
                return default
        else:
            return default
    return cur


def deep_find(obj: Any, key: str) -> Any:
    """广度优先找第一个名为 key 的键（结果 JSON 的形状各家不同，只能深搜）。"""
    queue: List[Any] = [obj]
    seen = 0
    while queue and seen < 200000:
        cur = queue.pop(0)
        seen += 1
        if isinstance(cur, dict):
            if key in cur:
                return cur[key]
            queue.extend(v for v in cur.values() if isinstance(v, (dict, list)))
        elif isinstance(cur, list):
            queue.extend(v for v in cur if isinstance(v, (dict, list)))
    return None


def _first_of(obj: Any, paths: Sequence[str]) -> Tuple[Any, Optional[str]]:
    for p in paths:
        v = dig(obj, p)
        if v is not None:
            return v, p
    return None, None


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return ("%." + str(nd) + "f") % v
    return str(v)


def norm_switch(value: Any) -> Optional[str]:
    """把开关值归一成 '0' / '1' / 'path:<值>'；认不出来返回 None。"""
    if value is None:
        return "0"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return "1" if float(value) != 0 else "0"
    s = str(value).strip()
    low = s.lower()
    if low in ("", "0", "off", "false", "no", "none", "unset"):
        return "0"
    if low in ("1", "on", "true", "yes"):
        return "1"
    if low.startswith("path:"):
        return s
    # 规则 JSON 路径之类：非空即「开」
    return "path:" + s


class Row:
    def __init__(self, cid: str, package: str, title: str, measured: str,
                 expected: str, source: str, status: str, note: str = ""):
        self.id = cid
        self.package = package
        self.title = title
        self.measured = measured
        self.expected = expected
        self.source = source
        self.status = status
        self.note = note

    def as_dict(self) -> Dict[str, str]:
        return {
            "id": self.id, "package": self.package, "title": self.title,
            "measured": self.measured, "expected": self.expected,
            "source": self.source, "status": self.status, "note": self.note,
        }


class Run:
    """一次端到端运行的结果目录。"""

    def __init__(self, label: str, spec: Dict[str, Any]):
        self.label = label
        self.dir = spec.get("dir") or ""
        self.board = spec.get("board") or ""
        self.package = spec.get("package") or ""
        self.width_mode = spec.get("width_mode") or ""
        self.dump = spec.get("dump") or ""
        self.seed: Any = spec.get("seed")  # manifest 可声明随机种子，用于回落配对核对
        self.params: Dict[str, Any] = dict(spec.get("params") or {})  # 除开关外的运行参数
        self.claimed: Dict[str, Any] = dict(spec.get("switches") or {})
        self.errors: List[str] = []
        self.result: Optional[Dict[str, Any]] = None
        self.result_path = ""
        self.ses_path = ""
        self.ses_sha: Optional[str] = None
        self.ses_sha_recorded: Optional[str] = None
        self.recorded: Dict[str, Any] = {}
        self.recorded_source = ""
        self.eval: Optional[Dict[str, Any]] = None
        self.eval_path = ""
        self._load(spec)

    # -- 载入 ---------------------------------------------------------------
    def _load(self, spec: Dict[str, Any]) -> None:
        if not self.dir or not os.path.isdir(self.dir):
            self.errors.append("运行目录不存在：%s" % (self.dir or "<未给>"))
            return
        # 运行结果 JSON
        cand = spec.get("result")
        if cand:
            p = cand if os.path.isabs(cand) else os.path.join(self.dir, cand)
            if os.path.isfile(p):
                self.result_path = p
            else:
                self.errors.append("指定的结果 JSON 不存在：%s" % p)
        else:
            self.result_path = self._find_result_json()
        if self.result_path:
            try:
                self.result = _read_json(self.result_path)
            except Exception as exc:  # noqa: BLE001
                self.errors.append("结果 JSON 读不出来 %s：%s" % (self.result_path, exc))
        # SES
        ses = spec.get("ses")
        if ses:
            p = ses if os.path.isabs(ses) else os.path.join(self.dir, ses)
            if os.path.isfile(p):
                self.ses_path = p
            else:
                self.errors.append("指定的 SES 不存在：%s" % p)
        else:
            self.ses_path = self._find_ses()
        if self.ses_path:
            try:
                self.ses_sha = _sha256(self.ses_path)
            except Exception as exc:  # noqa: BLE001
                self.errors.append("SES 读不出来 %s：%s" % (self.ses_path, exc))
        if self.result is not None:
            rec = self.result.get("ses_sha256")
            if isinstance(rec, str) and rec:
                self.ses_sha_recorded = rec
        # 运行自己留下的开关记录
        self._load_recorded_switches(spec)
        # v2 评测报告
        ev = spec.get("eval")
        if ev:
            p = ev if os.path.isabs(ev) else os.path.join(self.dir, ev)
            if os.path.isfile(p):
                self.eval_path = p
                try:
                    self.eval = self._pick_report(_read_json(p))
                except Exception as exc:  # noqa: BLE001
                    self.errors.append("评测报告读不出来 %s：%s" % (p, exc))
            else:
                self.errors.append("指定的评测报告不存在：%s" % p)
        if not self.board and self.result is not None:
            b = self.result.get("board")
            if isinstance(b, str):
                self.board = b.split("_")[0]
        # 没有显式给 eval 时，在运行目录和结果文件同目录里找一份 v2 评测报告。
        if self.eval is None:
            self._find_eval()

    @staticmethod
    def _looks_like_eval(d: Any) -> bool:
        """评测报告（单份或 all_reports）都不当运行结果用。"""
        if not isinstance(d, dict):
            return False
        if "models" in d or "ruler" in d:
            return True
        # all_reports.json: 每个值都是带 models 的报告
        vals = [v for v in d.values() if isinstance(v, dict)]
        return bool(vals) and all("models" in v for v in vals)

    def _find_eval(self) -> None:
        """在运行目录里找 v2 评测报告（单份或 all_reports.json）。"""
        search_dirs = [self.dir]
        if self.result_path:
            rd = os.path.dirname(self.result_path)
            if rd not in search_dirs:
                search_dirs.append(rd)
        for d in search_dirs:
            try:
                names = sorted(n for n in os.listdir(d) if n.lower().endswith(".json"))
            except OSError:
                continue
            for n in names:
                p = os.path.join(d, n)
                if p == self.result_path:
                    continue
                try:
                    raw = _read_json(p)
                except Exception:  # noqa: BLE001
                    continue
                picked = self._pick_report(raw)
                if picked is not None:
                    self.eval_path = p
                    self.eval = picked
                    return

    def _find_result_json(self) -> str:
        try:
            names = sorted(os.listdir(self.dir))
        except OSError:
            return ""
        prefer = ("run.json", "result.json", "full_off_ledger.json")
        ordered = [n for n in prefer if n in names]
        ordered += [n for n in names if n.lower().endswith(".json") and n not in ordered]
        for name in ordered:
            p = os.path.join(self.dir, name)
            if not os.path.isfile(p):
                continue
            try:
                d = _read_json(p)
            except Exception:  # noqa: BLE001
                continue
            if self._looks_like_eval(d):
                continue  # 这是评测报告（单份或 all_reports），不是运行结果
            if "wall_sec" in d or "row" in d or "status" in d or "gpu" in d:
                return p
        return ""

    def _find_ses(self) -> str:
        if self.result is not None:
            p = self.result.get("ses_path")
            if isinstance(p, str) and p and os.path.isfile(p):
                return p
            if isinstance(p, str) and p:
                alt = os.path.join(self.dir, os.path.basename(p.replace("\\", "/")))
                if os.path.isfile(alt):
                    return alt
        try:
            names = sorted(n for n in os.listdir(self.dir) if n.lower().endswith(".ses"))
        except OSError:
            return ""
        if not names:
            return ""
        names.sort(key=lambda n: (0 if n.endswith("_smoothed.ses") else 1, n))
        return os.path.join(self.dir, names[0])

    def _load_recorded_switches(self, spec: Dict[str, Any]) -> None:
        rec: Dict[str, Any] = {}
        src = ""
        if self.result is not None:
            for key in ("env", "switches", "env_switches", "environment"):
                v = self.result.get(key)
                if isinstance(v, dict) and any(str(k).startswith("GPUROUTER_") for k in v):
                    rec, src = dict(v), "%s:%s" % (
                        os.path.basename(self.result_path), key)
                    break
            if not rec:
                v = dig(self.result, "row/env")
                if isinstance(v, dict) and any(str(k).startswith("GPUROUTER_") for k in v):
                    rec, src = dict(v), "%s:row.env" % os.path.basename(self.result_path)
        if not rec:
            p = os.path.join(self.dir, "run_env.json")
            if os.path.isfile(p):
                try:
                    v = _read_json(p)
                except Exception as exc:  # noqa: BLE001
                    self.errors.append("run_env.json 读不出来：%s" % exc)
                    v = None
                if isinstance(v, dict):
                    inner = v.get("env") if isinstance(v.get("env"), dict) else v
                    if any(str(k).startswith("GPUROUTER_") for k in inner):
                        rec, src = dict(inner), "run_env.json"
        self.recorded = rec
        self.recorded_source = src

    def _pick_report(self, d: Any) -> Any:
        """既接受单份报告，也接受 all_reports.json（按板 + v2 挑）。"""
        if isinstance(d, dict) and "models" in d:
            return d
        if isinstance(d, dict):
            board = self.board or ""
            for key in sorted(d):
                v = d[key]
                if not isinstance(v, dict) or "models" not in v:
                    continue
                if board and not str(key).upper().startswith(board.upper()):
                    continue
                if str(v.get("ruler", "")).startswith("v2"):
                    return v
            for key in sorted(d):
                v = d[key]
                if isinstance(v, dict) and "models" in v and str(v.get("ruler", "")).startswith("v2"):
                    return v
        return None

    # -- 取数 ---------------------------------------------------------------
    def result_value(self, paths: Sequence[str], deep_key: Optional[str] = None
                     ) -> Tuple[Any, str]:
        if self.result is None:
            return None, ""
        v, p = _first_of(self.result, paths)
        if v is not None:
            return v, "%s:%s" % (os.path.basename(self.result_path), p)
        if deep_key:
            v = deep_find(self.result, deep_key)
            if v is not None:
                return v, "%s:深搜 %s" % (os.path.basename(self.result_path), deep_key)
        return None, ""

    def eval_value(self, model: str, path: str) -> Tuple[Any, str]:
        if self.eval is None:
            return None, ""
        m = dig(self.eval, "models/%s" % model)
        if not isinstance(m, dict) or not m.get("available"):
            return None, ""
        v = dig(m, path)
        if v is None:
            return None, ""
        return v, "%s:models.%s.%s" % (os.path.basename(self.eval_path), model, path)

    def eval_candidate(self, model: str, section: str, kind: str) -> Tuple[Any, str]:
        """在 section 里按候选字段名找量尺正在补的新字段。"""
        if self.eval is None:
            return None, ""
        m = dig(self.eval, "models/%s" % model)
        if not isinstance(m, dict) or not m.get("available"):
            return None, ""
        sec = dig(m, section)
        if not isinstance(sec, dict):
            return None, ""
        for name in CANDIDATE_FIELDS.get(kind, ()):
            if name in sec:
                return sec[name], "%s:models.%s.%s.%s" % (
                    os.path.basename(self.eval_path), model, section, name)
        return None, ""


# ---------------------------------------------------------------------------
# 指标取数（一次运行一份，供 A/B 各项和 B5 共用）
# ---------------------------------------------------------------------------
class Metrics:
    """name -> (值, 来源)。取不到就是 (None, 原因)。"""

    def __init__(self, run: Run):
        self.run = run
        self.values: Dict[str, Optional[float]] = {}
        self.sources: Dict[str, str] = {}
        self.reasons: Dict[str, str] = {}
        self._collect()

    def put(self, name: str, value: Optional[float], source: str, reason: str = "") -> None:
        self.values[name] = value
        self.sources[name] = source
        if value is None:
            self.reasons[name] = reason or "取不到数"

    def get(self, name: str) -> Optional[float]:
        return self.values.get(name)

    def src(self, name: str) -> str:
        return self.sources.get(name, "")

    def why(self, name: str) -> str:
        return self.reasons.get(name, "取不到数")

    def _collect(self) -> None:
        r = self.run
        ev = "v2 评测报告"
        # --- 红线 / 布通率 / 时间 / 过孔：来自运行结果 JSON ---
        v, s = r.result_value(["clearance", "clearance_error",
                               "row/gpu/clearance_error"])
        self.put("clearance", _num(v), s, "运行结果 JSON 里没有 clearance / clearance_error")
        v, s = r.result_value(["dangling", "dangling_copper",
                               "row/gpu/dangling_copper"])
        self.put("dangling", _num(v), s, "运行结果 JSON 里没有 dangling / dangling_copper")
        v, s = r.result_value(["ses_warnings", "row/gpu/ses_warnings"])
        self.put("ses_warnings", _num(v), s, "运行结果 JSON 里没有 ses_warnings")
        v, s = r.result_value(["signal_pin_connectivity_pct",
                               "row/gpu/signal_pin_connectivity_pct",
                               "row/connectivity/signal_pin_connectivity_pct"])
        if v is None:
            v2, s2 = r.eval_value("ours_ses", "redline/signal_pin_connectivity_pct")
            if v2 is not None:
                v, s = v2, s2
        self.put("pin_connectivity_pct", _num(v), s,
                 "运行结果 JSON 和评测报告里都没有 signal_pin_connectivity_pct")
        v, s = r.result_value(["wall_sec", "row/gpu/elapsed_sec"])
        self.put("wall_sec", _num(v), s, "运行结果 JSON 里没有 wall_sec")
        v, s = r.result_value(["via_count", "row/gpu/via_count"])
        self.put("via_count", _num(v), s, "运行结果 JSON 里没有 via_count")
        # --- A7 的两个回退数 ---
        c3, s = r.result_value([], deep_key="c3_multi_width")
        if isinstance(c3, dict):
            self.put("c3_reverted", _num(c3.get("widening_reverted_by_exact_drc")),
                     s + ".widening_reverted_by_exact_drc",
                     "c3_multi_width 里没有 widening_reverted_by_exact_drc")
        else:
            self.put("c3_reverted", None, "", "运行结果 JSON 里没有 c3_multi_width")
        hw, s = r.result_value([], deep_key="human_width")
        if isinstance(hw, dict):
            self.put("human_width_nets_reverted", _num(hw.get("nets_reverted")),
                     s + ".nets_reverted", "human_width 报告里没有 nets_reverted")
        else:
            self.put("human_width_nets_reverted", None, "",
                     "运行结果 JSON 里没有 human_width 报告（该运行没开 human_width 后处理）")
        # --- B3 skew：human_diff 报告优先 ---
        hd, s_hd = r.result_value([], deep_key="human_diff")
        ds, s_ds = r.result_value(["row/gpu/post_smooth/diff_skew",
                                   "post_smooth/diff_skew"], deep_key="diff_skew")
        self.skew_source = ""
        if isinstance(hd, dict) and hd.get("pairs_total") is not None:
            self.skew_source = s_hd
            self.human_diff = hd
            self.diff_skew = ds if isinstance(ds, dict) else None
        else:
            self.human_diff = None
            self.diff_skew = ds if isinstance(ds, dict) else None
            self.skew_source = s_ds if isinstance(ds, dict) else ""
        # --- 评测报告里的像人度指标 ---
        if r.eval is None:
            for name in ("width_agreement", "decap_chip_share", "decap_direct_v3_share",
                         "decap_median_mm", "coupling", "bundle_cv", "bundle_member_share",
                         "layer_consistency", "decap_pairs", "chip_count"):
                self.put(name, None, "", "没有传入该运行的 v2 评测报告")
            return
        v, s = r.eval_value("ours_ses", "width/author_agreement_overall")
        self.put("width_agreement", _num(v), s, "评测报告 models.ours_ses.width.author_agreement_overall 缺失")
        v, s = r.eval_value("ours_ses", "layout/layer_direction_consistency_mean_v2")
        self.put("layer_consistency", _num(v), s,
                 "评测报告 models.ours_ses.layout.layer_direction_consistency_mean_v2 缺失")
        # 去耦
        share, s_share = r.eval_candidate("ours_ses", "component_relation/decap_loop_v2",
                                          "decap_chip_share")
        if share is None:
            chip, s1 = r.eval_value("ours_ses",
                                    "component_relation/decap_loop_v2/chip_terminated_count")
            tot, s2 = r.eval_value("ours_ses",
                                   "component_relation/decap_loop_v2/decap_pairs_measured")
            if chip is not None and tot:
                share = float(chip) / float(tot)
                s_share = s1 + " / " + s2
        self.put("decap_chip_share", _num(share), s_share,
                 "评测报告去耦 chip_terminated_count / decap_pairs_measured 取不到")
        # 2026-12-19 02:05 新口径：component_relation.decap_direct_v3.share
        v, s = r.eval_value("ours_ses", "component_relation/decap_direct_v3/share")
        self.put("decap_direct_v3_share", _num(v), s,
                 "评测报告 models.ours_ses.component_relation.decap_direct_v3.share 取不到（量尺正在加）")
        v, s = r.eval_value("ours_ses",
                            "component_relation/decap_loop_v2/decap_loop_length_mm_median")
        self.put("decap_median_mm", _num(v), s,
                 "评测报告 models.ours_ses.component_relation.decap_loop_v2.decap_loop_length_mm_median 缺失")
        v, s = r.eval_value("ours_ses",
                            "component_relation/decap_loop_v2/decap_pairs_measured")
        self.put("decap_pairs", _num(v), s, "评测报告 decap_pairs_measured 缺失")
        v, s = r.eval_value("ours_ses",
                            "component_relation/decap_loop_v2/chip_terminated_count")
        self.put("chip_count", _num(v), s, "评测报告 chip_terminated_count 缺失")
        # 差分耦合
        v, s = r.eval_value("ours_ses", "differential/coupled_length_fraction_mean")
        self.put("coupling", _num(v), s,
                 "评测报告 models.ours_ses.differential.coupled_length_fraction_mean 缺失")
        # 成束
        v, s = r.eval_value("ours_ses", "layout/bundle_v2/bundle_spacing_cv")
        self.put("bundle_cv", _num(v), s,
                 "评测报告 models.ours_ses.layout.bundle_v2.bundle_spacing_cv 缺失")
        v, s = r.eval_candidate("ours_ses", "layout/bundle_v2", "bundle_member_share")
        if v is None:
            v, s = r.eval_candidate("ours_ses", "layout", "bundle_member_share")
        self.put("bundle_member_share", _num(v), s,
                 "量尺还没有「总线组内同层成员占比」字段（正在补，字段名未定）")


def skew_numbers(m: Metrics, tol_mil: float, allow_fallback: bool = False) -> Dict[str, Any]:
    """skew 达标对数 / 总对数 / 没有蛇形空间的对数，附来源。

    口径（2026-12-18 23:58 智囊补充）：直接用 human_diff 报告的
    pairs_within_tol_before / pairs_within_tol_after / pairs_no_space（每类按自己的
    max_skew_mil 判），不用 5 mil 或 post_smooth 的数重算。字段现在还没有，
    取不到就写缺输入；只有 allow_fallback=True（显式 --set b3_allow_fallback=true）
    时才退回旧口径，并在 note 里写明是假设。
    """
    out: Dict[str, Any] = {
        "ok": None, "total": None, "nospace": None, "source": "",
        "note": "", "detail": {}, "assumption": False,
    }
    hd = getattr(m, "human_diff", None)
    if isinstance(hd, dict) and hd.get("pairs_within_tol_after") is not None:
        # 新字段优先：human_diff 自己按每类 max_skew_mil 判定的达标对数
        after = _num(hd.get("pairs_within_tol_after"))
        before = _num(hd.get("pairs_within_tol_before"))
        total = _num(hd.get("pairs_total"))
        nospace = _num(hd.get("pairs_no_space"))
        out["ok"] = int(after) if after is not None else None
        out["total"] = int(total) if total is not None else None
        out["nospace"] = int(nospace) if nospace is not None else None
        out["source"] = m.skew_source + ":pairs_within_tol_after / pairs_no_space"
        out["note"] = ("human_diff 报告直接给出：达标 %s 对（调前 %s），按每类 max_skew_mil 判；"
                       "pairs_no_space=%s" % (
                           _fmt(after, 0), _fmt(before, 0),
                           _fmt(nospace, 0)))
        out["detail"] = {"pair_details": hd.get("pair_details")}
        return out
    if not allow_fallback:
        out["note"] = ("human_diff 报告没有 pairs_within_tol_after / pairs_no_space 字段；"
                       "不用 5 mil 或 post_smooth 的数顶替（如需兜底请显式 --set b3_allow_fallback=true）")
        return out
    # ---- 显式兜底：旧口径（假设，说明栏会写明） ----
    out["assumption"] = True
    if isinstance(hd, dict):
        total = _num(hd.get("pairs_total"))
        skinny = _num(hd.get("pairs_skinny")) or 0.0
        after = hd.get("skew_after") if isinstance(hd.get("skew_after"), dict) else {}
        fixed = sum(1 for v in after.values() if (_num(v) is not None and _num(v) <= tol_mil))
        reverted = _num(hd.get("pairs_no_space"))
        if reverted is None:
            reverted = _num(hd.get("pairs_reverted"))
        if total is not None:
            out["total"] = int(total)
            out["ok"] = int(total - skinny + fixed)
            out["nospace"] = int(reverted) if reverted is not None else None
            out["source"] = m.skew_source
            out["note"] = ("【假设口径，显式兜底】human_diff 没有 pairs_within_tol_after，"
                           "按 skew_after<=%s mil 重算：未超差 %d 对 + 调后达标 %d 对；"
                           "no_space=%s" % (_fmt(tol_mil, 2), int(total - skinny), fixed,
                                            _fmt(reverted, 0)))
            out["detail"] = {"skew_after": after, "skew_before": hd.get("skew_before"),
                             "pairs_tuned": hd.get("pairs_tuned"),
                             "pair_details": hd.get("pair_details")}
        return out
    ds = getattr(m, "diff_skew", None)
    if isinstance(ds, dict):
        pairs = _num(ds.get("pairs"))
        ok = _num(ds.get("pairs_ok"))
        fr = ds.get("fail_reason") if isinstance(ds.get("fail_reason"), dict) else {}
        nospace = sum(1 for v in fr.values()
                      if isinstance(v, dict) and v.get("reason") == "no-space")
        if pairs is not None:
            out["total"] = int(pairs)
            out["ok"] = int(ok) if ok is not None else None
            out["nospace"] = nospace
            out["source"] = m.skew_source + "（post_smooth 的数，是 human_diff 之前的）"
            out["note"] = ("【假设口径，显式兜底】运行结果里没有 human_diff 报告，"
                           "只能用 post_smooth.diff_skew：pairs_ok / pairs，fail_reason=='no-space' 计数")
            out["detail"] = {"fail_reason": fr, "skew_after": ds.get("skew_after")}
        return out
    return out


# ---------------------------------------------------------------------------
# 验收主体
# ---------------------------------------------------------------------------
class Acceptance:
    def __init__(self, runs: Dict[str, Run], roles: Dict[str, Any],
                 thresholds: Dict[str, Any], reference_dir: str = ""):
        self.runs = runs
        self.roles = roles
        self.th = thresholds
        self.reference_dir = reference_dir
        self.rows: List[Row] = []
        self.extra: Dict[str, Any] = {}
        self.metrics: Dict[str, Metrics] = {lb: Metrics(r) for lb, r in runs.items()}
        self.b5_info: List[Dict[str, Any]] = []
        self.pair_map: Dict[str, Any] = {}

    # -- 角色解析 -----------------------------------------------------------
    def role_run(self, role: str, board: Optional[str] = None) -> Optional[Run]:
        v = self.roles.get(role)
        if isinstance(v, dict):
            if board is None:
                return None
            v = v.get(board)
        if not v:
            return None
        return self.runs.get(v)

    def a_boards(self) -> Dict[str, Run]:
        out: Dict[str, Run] = {}
        v = self.roles.get("a_boards")
        if isinstance(v, dict):
            for b, lb in v.items():
                if lb in self.runs:
                    out[b] = self.runs[lb]
        for lb, r in self.runs.items():
            if r.package != "A":
                continue
            mode = r.width_mode or self.width_mode_of(r)
            if mode == "same_board":
                continue
            b = r.board or ""
            if b and b not in out:
                out[b] = r
        return out

    def width_mode_of(self, r: Run) -> str:
        if r.width_mode:
            return r.width_mode
        val = r.claimed.get("GPUROUTER_AUTHOR_RULES",
                            r.recorded.get("GPUROUTER_AUTHOR_RULES"))
        n = norm_switch(val)
        return "same_board" if n not in ("0", None) else "default"

    def a_same_board(self) -> Optional[Run]:
        lb = self.roles.get("a_same_board")
        if lb and lb in self.runs:
            return self.runs[lb]
        for r in self.runs.values():
            if r.package == "A" and self.width_mode_of(r) == "same_board":
                return r
        return None

    def a_off(self) -> Optional[Run]:
        lb = self.roles.get("a_off")
        if lb and lb in self.runs:
            return self.runs[lb]
        for r in self.runs.values():
            if r.package not in ("A", "off"):
                continue
            if r.claimed and all(norm_switch(v) == "0" for v in r.claimed.values()):
                return r
        return None

    def a_main(self) -> Optional[Run]:
        lb = self.roles.get("a_main")
        if lb and lb in self.runs:
            return self.runs[lb]
        # 先挑主板的；没有主板标记时退回第一个非同板包 A 运行。
        fallback: Optional[Run] = None
        for r in self.runs.values():
            if r.package == "A" and self.width_mode_of(r) != "same_board":
                if r.claimed and all(norm_switch(v) == "0" for v in r.claimed.values()):
                    continue
                if r.board == self.th["main_board"]:
                    return r
                if fallback is None:
                    fallback = r
        return fallback

    def b_main(self) -> Optional[Run]:
        lb = self.roles.get("b_main")
        if lb and lb in self.runs:
            return self.runs[lb]
        for r in self.runs.values():
            if r.package == "B":
                return r
        return None

    # -- 行 -----------------------------------------------------------------
    def add(self, cid: str, package: str, title: str, measured: str, expected: str,
            source: str, status: str, note: str = "") -> Row:
        row = Row(cid, package, title, measured, expected, source, status, note)
        self.rows.append(row)
        return row

    def missing(self, cid: str, package: str, title: str, why: str,
                expected: str = "", source: str = "") -> Row:
        return self.add(cid, package, title, "—", expected, source, MISSING, why)

    # -- 各检查项 -----------------------------------------------------------
    def check_switch_records(self) -> None:
        for lb, r in sorted(self.runs.items()):
            if not r.claimed:
                self.missing("SW", "运行", "开关记录核对 · %s" % lb,
                             "调用方没有声明该运行的开关状态（manifest 的 switches）")
                continue
            if not r.recorded:
                self.missing("SW", "运行", "开关记录核对 · %s" % lb,
                             "运行自己没有留下开关记录（结果 JSON 的 env / switches，或 run_env.json）")
                continue
            mismatch, unrecorded, ok = [], [], []
            for name in sorted(set(list(r.claimed) + list(r.recorded))):
                if not str(name).startswith("GPUROUTER_"):
                    continue
                if name not in r.recorded:
                    unrecorded.append(name)
                    continue
                a, b = norm_switch(r.claimed.get(name)), norm_switch(r.recorded.get(name))
                if a == b:
                    ok.append(name)
                else:
                    mismatch.append("%s 声称 %s / 记录 %s" % (name, a, b))
            if mismatch:
                status, note = FAIL, "对不上：" + "；".join(mismatch)
            elif unrecorded:
                status, note = MISSING, "运行记录里没有这些开关：%s" % "、".join(unrecorded)
            else:
                status, note = PASS, "一致的开关：%s" % "、".join(ok)
            self.add("SW", "运行", "开关记录核对 · %s" % lb,
                     "%d 项一致 / %d 项对不上 / %d 项记录缺失" % (len(ok), len(mismatch), len(unrecorded)),
                     "声称的开关状态与运行自己的记录一致", r.recorded_source, status, note)

    def check_b5_pair_conditions(self) -> None:
        """HR_ORDER 全开/单关两次跑法必须同种子同参数（智囊 2026-12-19 02:05）。

        manifest 用 run 的 seed / params 字段声明；除 GPUROUTER_HR_ORDER 外，
        其他开关和参数必须相同，否则在 SW 行标出来。
        """
        full = self.b_main()
        offs = self.roles.get("b_off") if isinstance(self.roles.get("b_off"), dict) else {}
        label = offs.get("GPUROUTER_HR_ORDER") or offs.get("HR_ORDER")
        if not label or full is None:
            return  # 没有这一对运行就不判；B5 自己会写缺输入
        off = self.runs.get(label)
        if off is None:
            return
        title = "HR_ORDER 回落配对：同种子同参数（全开 %s vs 单关 %s）" % (full.label, off.label)
        diffs: List[str] = []
        if full.seed != off.seed:
            diffs.append("种子 %s vs %s" % (_fmt(full.seed), _fmt(off.seed)))
        # 除 HR_ORDER 外的开关逐项比对
        sw_a = {k: norm_switch(v) for k, v in full.claimed.items()
                if str(k) != "GPUROUTER_HR_ORDER"}
        sw_b = {k: norm_switch(v) for k, v in off.claimed.items()
                if str(k) != "GPUROUTER_HR_ORDER"}
        for k in sorted(set(sw_a) | set(sw_b)):
            if sw_a.get(k) != sw_b.get(k):
                diffs.append("开关 %s=%s vs %s" % (k, _fmt(sw_a.get(k)), _fmt(sw_b.get(k))))
        for k in sorted(set(full.params) | set(off.params)):
            if full.params.get(k) != off.params.get(k):
                diffs.append("参数 %s=%s vs %s" % (k, _fmt(full.params.get(k)),
                                                  _fmt(off.params.get(k))))
        if diffs:
            self.add("SW", "运行", title,
                     "%d 项不同" % len(diffs), "除 HR_ORDER 外种子/开关/参数全同",
                     "manifest: seed/params/switches", FAIL, "；".join(diffs))
        else:
            note = ("manifest 未声明 seed/params，只核对了开关；建议补 seed/params 再做回落验证"
                    if full.seed is None and off.seed is None and not full.params and not off.params
                    else "种子 %s；参数一致" % _fmt(full.seed))
            self.add("SW", "运行", title,
                     "一致（开关 %d 项）" % len(sw_a), "除 HR_ORDER 外种子/开关/参数全同",
                     "manifest: seed/params/switches", PASS, note)

    def check_redline(self, cid: str, package: str, run: Optional[Run]) -> None:
        if run is None:
            self.missing(cid, package, "红线：Clearance 0 / Dangling 0 / SES warnings 0",
                         "没有指定该包的运行（manifest 的 roles）")
            return
        m = self.metrics[run.label]
        vals = [m.get("clearance"), m.get("dangling"), m.get("ses_warnings")]
        src = "；".join(m.src(k) for k in ("clearance", "dangling", "ses_warnings") if m.src(k))
        if any(v is None for v in vals):
            why = "；".join(m.why(k) for k in ("clearance", "dangling", "ses_warnings")
                            if m.get(k) is None)
            self.missing(cid, package, "红线：Clearance 0 / Dangling 0 / SES warnings 0",
                         why, "三项都为 0", src)
            return
        ok = all(v == 0 for v in vals)
        self.add(cid, package, "红线：Clearance 0 / Dangling 0 / SES warnings 0",
                 "Clearance %d / Dangling %d / warnings %d" % tuple(int(v) for v in vals),
                 "三项都为 0", src, PASS if ok else FAIL,
                 "运行 %s" % run.label)

    def check_connectivity(self, cid: str, package: str, run: Optional[Run],
                           baseline: Optional[Run]) -> None:
        title = "引脚布通率比基线下降不超过 %.2f 个百分点" % self.th["a3_max_drop_pp"]
        if run is None:
            self.missing(cid, package, title, "没有指定该包的运行（manifest 的 roles）")
            return
        m = self.metrics[run.label]
        v = m.get("pin_connectivity_pct")
        if v is None:
            self.missing(cid, package, title, m.why("pin_connectivity_pct"), title, m.src("pin_connectivity_pct"))
            return
        if baseline is None:
            self.missing(cid, package, title,
                         "没有基线目录（roles.baseline），只有本次 %.2f%%，无法算下降" % v,
                         title, m.src("pin_connectivity_pct"))
            return
        bm = self.metrics[baseline.label].get("pin_connectivity_pct")
        if bm is None:
            self.missing(cid, package, title,
                         "基线 %s 里取不到 signal_pin_connectivity_pct：%s"
                         % (baseline.label, self.metrics[baseline.label].why("pin_connectivity_pct")),
                         title, m.src("pin_connectivity_pct"))
            return
        drop = bm - v
        ok = drop <= self.th["a3_max_drop_pp"] + 1e-9
        self.add(cid, package, title,
                 "本次 %.2f%% / 基线 %.2f%% / 下降 %.2f 个百分点" % (v, bm, drop),
                 "下降 <= %.2f" % self.th["a3_max_drop_pp"],
                 "%s；基线 %s" % (m.src("pin_connectivity_pct"),
                                 self.metrics[baseline.label].src("pin_connectivity_pct")),
                 PASS if ok else FAIL, "运行 %s vs 基线 %s" % (run.label, baseline.label))

    def check_wall(self, cid: str, package: str, run: Optional[Run]) -> None:
        title = "整板不超过 %d 秒" % int(self.th["a4_max_wall_sec"])
        if run is None:
            self.missing(cid, package, title, "没有指定该包的运行（manifest 的 roles）")
            return
        m = self.metrics[run.label]
        v = m.get("wall_sec")
        if v is None:
            self.missing(cid, package, title, m.why("wall_sec"), title, m.src("wall_sec"))
            return
        ok = v <= self.th["a4_max_wall_sec"] + 1e-9
        self.add(cid, package, title, "%.2f 秒" % v,
                 "<= %d" % int(self.th["a4_max_wall_sec"]), m.src("wall_sec"),
                 PASS if ok else FAIL, "运行 %s" % run.label)

    def check_a1(self) -> None:
        run = self.a_off()
        if run is None:
            self.missing("A1", "A", "开关全 0 时 SES 与参照逐字节一致",
                         "没有「开关全 0」的运行（roles.a_off，或 package=A 且声称开关全 0 的运行）")
            return
        if run.ses_sha is None:
            self.missing("A1", "A", "开关全 0 时 SES 与参照逐字节一致",
                         "运行目录里没有可读的 SES：%s" % "; ".join(run.errors) or run.dir)
            return
        ref_sha, ref_path, why = self._reference_sha(run)
        if ref_sha is None:
            self.add("A1", "A", "开关全 0 时 SES 与参照逐字节一致",
                     "本次 SES sha256 %s" % run.ses_sha[:16] + "…", "与参照一致",
                     "%s" % os.path.basename(run.ses_path), MISSING, why)
            return
        ok = ref_sha == run.ses_sha
        note = "运行 %s" % run.label
        if run.claimed:
            nonzero = [k for k, v in run.claimed.items() if norm_switch(v) != "0"]
            if nonzero:
                ok = False
                note += "；声称的开关不全为 0：%s" % "、".join(sorted(nonzero))
        if run.ses_sha_recorded and run.ses_sha_recorded != run.ses_sha:
            note += "；结果 JSON 记录的 ses_sha256 与文件实际值不一致（%s）" % run.ses_sha_recorded[:16]
            ok = False
        self.add("A1", "A", "开关全 0 时 SES 与参照逐字节一致",
                 "本次 %s / 参照 %s" % (run.ses_sha[:16] + "…", ref_sha[:16] + "…"),
                 "两个 SHA-256 相同", "%s vs %s" % (os.path.basename(run.ses_path),
                                                  os.path.basename(ref_path)),
                 PASS if ok else FAIL, note)

    def _reference_sha(self, run: Run) -> Tuple[Optional[str], str, str]:
        ref_dir = self.reference_dir or self.roles.get("reference_dir") or ""
        if not ref_dir:
            return None, "", "没有给参照目录（--reference 或 roles.reference_dir）"
        if not os.path.isdir(ref_dir):
            return None, "", "参照目录不存在：%s" % ref_dir
        base = os.path.basename(run.ses_path.replace("\\", "/"))
        cands = [os.path.join(ref_dir, base)]
        try:
            names = sorted(n for n in os.listdir(ref_dir) if n.lower().endswith(".ses"))
        except OSError:
            names = []
        cands += [os.path.join(ref_dir, n) for n in names]
        for p in cands:
            if os.path.isfile(p):
                try:
                    return _sha256(p), p, ""
                except Exception as exc:  # noqa: BLE001
                    return None, p, "参照 SES 读不出来 %s：%s" % (p, exc)
        return None, "", "参照目录里没有 SES：%s" % ref_dir

    def check_a5(self) -> None:
        boards = self.th["boards"]
        mins = self.th["a5_default_min_by_board"]
        margin = self.th["a5_avg_margin"]
        got = self.a_boards()
        weighted: List[Tuple[str, float, float]] = []  # (board, in, total)
        for b in boards:
            title = "v2 长度加权线宽一致率（默认表模式）%s 不低于 %.2f" % (b, mins.get(b, 0.0))
            # 智囊 2026-12-19：M2 不豁免也不单独设线，说明栏固定写口径说明。
            note = ("运行 %s" % got[b].label) if b in got else ""
            # 智囊 2026-12-20 终审裁决 3：2026-12-21 起电源干线按网络角色判定，同一把新尺子
            # 量我方/基线/作者参照；旧 15 mil 口径数字并列在各评测报告 width.legacy_15mil 块里。
            if note:
                note += ("；电源干线按网络角色（新尺子量我方/基线/作者，"
                         "旧 15 mil 数字见评测报告 width.legacy_15mil）")
            if b == "M2":
                m2_note = ("human_width 在 M2 上全部回退，对照组等于基线，"
                           "M2 的分数只反映不带后处理的结果")
                note = (note + "；" + m2_note) if note else m2_note
            r = got.get(b)
            if r is None:
                why = "没有 %s 的默认表模式运行（roles.a_boards 或 package=A 的运行）" % b
                self.missing("A5", "A", title,
                             (why + "；" + note) if note else why,
                             ">= %.2f" % mins.get(b, 0.0))
                continue
            m = self.metrics[r.label]
            v = m.get("width_agreement")
            if v is None:
                why = m.why("width_agreement")
                self.missing("A5", "A", title,
                             (why + "；" + note) if note else why,
                             ">= %.2f" % mins.get(b, 0.0), m.src("width_agreement"))
                continue
            ok = v >= mins.get(b, 0.0) - 1e-9
            self.add("A5", "A", title, "%.4f" % v, ">= %.2f" % mins.get(b, 0.0),
                     m.src("width_agreement"), PASS if ok else FAIL, note)
            w_in, w_tot = self._width_lengths(r)
            if w_in is not None and w_tot:
                weighted.append((b, w_in, w_tot))
        # 四板按长度加权的平均：我方 >= 对照组平均 - a5_avg_margin
        title = "四板线宽一致率按长度加权平均不低于对照组平均减 %.2f" % margin
        expected = "我方平均 >= 对照组平均 - %.2f" % margin
        if len(weighted) < len(boards):
            have = "、".join(b for b, _, _ in weighted) or "无"
            self.missing("A5", "A", title,
                         "四板里只有这些板取到了线宽一致率和线长：%s（缺 %s）"
                         % (have, "、".join(b for b in boards if b not in [x[0] for x in weighted])),
                         expected)
            return
        ours_avg = sum(i for _, i, _ in weighted) / sum(t for _, _, t in weighted)
        ctl = self._control_width_average(boards)
        if ctl is None:
            # 对照组仍可读出逐板值，尽量把对照组的线宽一致率报出来（便于追溯取数）。
            ctl_parts = []
            for b in boards:
                cr = self.role_run("control", b)
                cv = (self.metrics[cr.label].get("width_agreement")
                      if cr is not None else None)
                ctl_parts.append("%s %s" % (b, _fmt(cv)))
            self.add("A5", "A", title,
                     "我方 %.4f / 对照组平均 —（逐板 %s）/ 门槛 —" % (ours_avg, "、".join(ctl_parts)),
                     expected, "；".join(m.src("width_agreement")
                                        for m in [self.metrics[got[b].label] for b in boards]),
                     MISSING, "对照组平均取不到（roles.control 缺板，或对照组没传评测报告）")
            return
        floor = ctl - margin
        ok = ours_avg >= floor - 1e-9
        self.add("A5", "A", title,
                 "实测 %.4f / 对照组平均 %.4f / 门槛 %.4f" % (ours_avg, ctl, floor),
                 expected, "各板评测报告 width.categories.*.agreement_length_mil / measured_length_mil",
                 PASS if ok else FAIL, "按 measured_length_mil 加权；余量 %.2f" % margin)

    def _width_lengths(self, r: Run) -> Tuple[Optional[float], Optional[float]]:
        if r.eval is None:
            return None, None
        cats = dig(r.eval, "models/ours_ses/width/categories")
        if not isinstance(cats, dict):
            return None, None
        total = 0.0
        inside = 0.0
        for info in cats.values():
            if not isinstance(info, dict):
                continue
            t = _num(info.get("measured_length_mil"))
            i = _num(info.get("agreement_length_mil"))
            if t is None:
                continue
            total += t
            inside += i if i is not None else 0.0
        return inside, total

    def _control_width_average(self, boards: Sequence[str]) -> Optional[float]:
        tot = 0.0
        ins = 0.0
        for b in boards:
            r = self.role_run("control", b)
            if r is None:
                return None
            i, t = self._width_lengths(r)
            if i is None or not t:
                return None
            ins += i
            tot += t
        return ins / tot if tot else None

    def check_a5_same_board(self) -> None:
        b = self.th["a5_same_board_board"]
        title = "v2 长度加权线宽一致率（同板模式）%s 不低于 %.2f" % (b, self.th["a5_same_board_min"])
        r = self.a_same_board()
        if r is None:
            self.missing("A5", "A", title,
                         "没有同板模式的运行（roles.a_same_board，或 package=A 且 GPUROUTER_AUTHOR_RULES 非空）",
                         ">= %.2f" % self.th["a5_same_board_min"])
            return
        if (r.board or b) != b:
            self.missing("A5", "A", title, "同板模式只在 %s 上验，传入的运行是 %s" % (b, r.board),
                         ">= %.2f" % self.th["a5_same_board_min"])
            return
        m = self.metrics[r.label]
        v = m.get("width_agreement")
        if v is None:
            self.missing("A5", "A", title, m.why("width_agreement"),
                         ">= %.2f" % self.th["a5_same_board_min"], m.src("width_agreement"))
            return
        ok = v >= self.th["a5_same_board_min"] - 1e-9
        self.add("A5", "A", title, "%.4f" % v, ">= %.2f" % self.th["a5_same_board_min"],
                 m.src("width_agreement"), PASS if ok else FAIL, "运行 %s" % r.label)

    def check_a6(self) -> None:
        # 同板模式：2026-12-18 23:58 规则改为「最多错一层」，用 r2 新字段
        # per_layer_main_direction_hv 的 H/V 主方向口径；默认模式只报数不判。
        b = self.th["a5_same_board_board"]
        allow = int(self.th["a6_allowed_mismatch"])
        min_cmp = int(self.th["a6_min_compared"])
        title = "同板模式（%s）内层主方向与作者一致（最多错 %d 层）" % (b, allow)
        expected = "一致层数 >= 比较层数 - %d；比较层数 < %d 标不可比" % (allow, min_cmp)
        r = self.a_same_board()
        if r is None:
            self.missing("A6", "A", title, "没有同板模式的运行（roles.a_same_board）", expected)
        else:
            res = self._hv_layer_match(r)
            if res is None:
                self.missing("A6", "A", title,
                             "量尺 r2 报告没有「只在 H/V 里取主方向」的新字段"
                             "（layout.per_layer_main_direction_hv 及三个汇总字段）；"
                             "不拿含斜线的旧字段顶替", expected)
            else:
                matched, compared, src, detail, bad = res
                note = "比较了 %d 层；不一致的层：%s；逐层：%s" % (
                    compared, "、".join(bad) if bad else "无", detail)
                if compared < min_cmp:
                    self.add("A6", "A", title, "%d/%d 层" % (matched, compared),
                             expected, src, UNCOMPARABLE,
                             note + "；比较层数少于 %d 层，不判" % min_cmp)
                else:
                    ok = matched >= compared - allow
                    self.add("A6", "A", title, "%d/%d 层" % (matched, compared),
                             "一致 >= %d/%d（比较层数 %d - %d）" % (compared - allow, compared, compared, allow),
                             src, PASS if ok else FAIL, note)
        # 护栏：各板层向一致性
        boards = self.th["boards"]
        got = self.a_boards()
        for bd in boards:
            t = ("%s 长度加权层向一致性不低于对照组减 %.2f" % (bd, self.th["a6_consistency_margin"]))
            rr = got.get(bd)
            if rr is None:
                self.missing("A6", "A", t, "没有 %s 的运行（roles.a_boards）" % bd)
                continue
            m = self.metrics[rr.label]
            v = m.get("layer_consistency")
            if v is None:
                self.missing("A6", "A", t, m.why("layer_consistency"), "—", m.src("layer_consistency"))
                continue
            ctl = self.role_run("control", bd)
            cv = self.metrics[ctl.label].get("layer_consistency") if ctl else None
            if cv is None:
                self.add("A6", "A", t, "本板 %.4f / 对照组 —" % v,
                         ">= 对照组 - %.2f" % self.th["a6_consistency_margin"],
                         m.src("layer_consistency"), MISSING,
                         "对照组 %s 的层向一致性取不到" % (ctl.label if ctl else "缺"))
                continue
            floor = cv - self.th["a6_consistency_margin"]
            ok = v >= floor - 1e-9
            self.add("A6", "A", t, "本板 %.4f / 对照组 %.4f" % (v, cv), ">= %.4f" % floor,
                     m.src("layer_consistency"), PASS if ok else FAIL,
                     "运行 %s vs 对照组 %s" % (rr.label, ctl.label))

    def _hv_layer_match(self, r: Run) -> Optional[Tuple[int, int, str, str, List[str]]]:
        """读 r2 新字段，返回 (一致层数, 比较层数, 来源, 逐层串, 不一致层名列表)。

        新字段：layout.per_layer_main_direction_hv（逐层）、
        layer_direction_author_agreement_matched_hv / _compared_hv（或
        layer_direction_author_layers_matched_hv / _compared_hv，汇总）。
        缺这些字段就返回 None（缺输入），不拿旧字段顶替。
        """
        if r.eval is None:
            return None
        m = dig(r.eval, "models/ours_ses")
        if not isinstance(m, dict) or not m.get("available"):
            return None
        lay = m.get("layout")
        if not isinstance(lay, dict):
            return None
        # 逐层字段：优先 r2 的 per_layer_main_direction_hv
        per, src = None, ""
        val, s = r.eval_candidate("ours_ses", "layout", "hv_only_layer_dir")
        if isinstance(val, dict) and "per_layer" in val:
            per, src = val["per_layer"], s + ".per_layer"
        elif isinstance(val, dict):
            per, src = val, s
        # 汇总字段（可选，用于交叉核对）
        def _pick(*names: str) -> Tuple[Any, str]:
            for n in names:
                if n in lay:
                    return lay[n], "%s:models.ours_ses.layout.%s" % (os.path.basename(r.eval_path), n)
            return None, ""
        matched_sum, s_m = _pick("layer_direction_author_agreement_matched_hv",
                                 "layer_direction_author_layers_matched_hv")
        compared_sum, s_c = _pick("layer_direction_author_agreement_compared_hv",
                                  "layer_direction_author_layers_compared_hv")
        if per is None:
            # 连逐层字段都没有 -> 缺输入
            return None
        matched = compared = 0
        parts: List[str] = []
        bad: List[str] = []
        for layer, info in sorted(per.items(), key=lambda kv: str(kv[0])):
            if not isinstance(info, dict):
                continue
            a = info.get("author_dominant")
            d = info.get("dominant")
            if a is None or d is None:
                continue
            compared += 1
            same = bool(info.get("matches_author")) if "matches_author" in info else (a == d)
            matched += 1 if same else 0
            parts.append("L%s %s/%s%s" % (layer, d, a, "" if same else " ✗"))
            if not same:
                bad.append("L%s" % layer)
        if compared == 0:
            return None
        # 用汇总字段交叉核对（一致则附注来源，不一致以逐层为准并在说明里提示）
        if _num(compared_sum) is not None and int(_num(compared_sum)) != compared:
            parts.append("（逐层比较 %d 层，汇总字段 %s=%s，口径不一致）" % (
                compared, s_c.split(".")[-1], compared_sum))
        if _num(matched_sum) is not None and int(_num(matched_sum)) != matched:
            parts.append("（逐层一致 %d 层，汇总字段 %s=%s，口径不一致）" % (
                matched, s_m.split(".")[-1], matched_sum))
        return matched, compared, src or (s_m + " / " + s_c), "，".join(parts), bad

    def check_a7(self) -> None:
        run = self.a_main()
        base = self.role_run("baseline", self.th["main_board"])
        title = "过孔总数增幅不超过 %d%%" % int(round(self.th["a7_max_via_increase"] * 100))
        if run is None:
            self.missing("A7", "A", title, "没有包 A 主运行（roles.a_main）")
        else:
            m = self.metrics[run.label]
            v = m.get("via_count")
            if v is None:
                self.missing("A7", "A", title, m.why("via_count"), "—", m.src("via_count"))
            elif base is None:
                self.add("A7", "A", title, "本次 %d / 基线 —" % int(v), "—",
                         m.src("via_count"), MISSING, "没有基线目录（roles.baseline），无法算增幅")
            else:
                bv = self.metrics[base.label].get("via_count")
                if bv is None:
                    self.add("A7", "A", title, "本次 %d / 基线 —" % int(v), "—",
                             m.src("via_count"), MISSING,
                             "基线 %s 里取不到 via_count" % base.label)
                else:
                    inc = (v - bv) / bv if bv else None
                    ok = inc is not None and inc <= self.th["a7_max_via_increase"] + 1e-9
                    self.add("A7", "A", title,
                             "本次 %d / 基线 %d / 增幅 %s" % (int(v), int(bv),
                                                          "—" if inc is None else "%.2f%%" % (inc * 100)),
                             "<= %d%%" % int(round(self.th["a7_max_via_increase"] * 100)),
                             m.src("via_count"), PASS if ok else FAIL,
                             "运行 %s vs 基线 %s" % (run.label, base.label))
        for key, cid, name in (("c3_reverted", "A7", "C3 回退数下降"),
                               ("human_width_nets_reverted", "A7", "human_width 的 nets_reverted 下降")):
            if run is None:
                self.missing(cid, "A", name, "没有包 A 主运行（roles.a_main）")
                continue
            m = self.metrics[run.label]
            v = m.get(key)
            if v is None:
                self.missing(cid, "A", name, m.why(key), "比基线下降", m.src(key))
                continue
            if base is None:
                self.add(cid, "A", name, "本次 %d / 基线 —" % int(v), "比基线下降",
                         m.src(key), MISSING, "没有基线目录（roles.baseline），无法比下降")
                continue
            bv = self.metrics[base.label].get(key)
            if bv is None:
                self.add(cid, "A", name, "本次 %d / 基线 —" % int(v), "比基线下降",
                         m.src(key), MISSING,
                         "基线 %s 里取不到该字段：%s" % (base.label, self.metrics[base.label].why(key)))
                continue
            # 智囊 2026-12-20 终审（msg_4dc97e9f6d34，裁决 2）：原来的严格小于在基线为 0 时
            # 永远过不了（0 < 0 为假），是判定公式的缺陷。确切公式：
            #   ok = (v < bv) if bv > 0 else (v == 0)
            # 基线 > 0 仍要求严格下降（不放宽成 v <= bv）；基线为 0 时我方保持 0 就算通过，
            # 说明栏注明「基线为 0，保持为 0」。
            ok = (v < bv) if bv > 0 else (v == 0)
            note = ("运行 %s vs 基线 %s" % (run.label, base.label))
            if bv == 0:
                note += "；基线为 0，保持为 0"
            self.add(cid, "A", name, "本次 %d / 基线 %d" % (int(v), int(bv)), "比基线下降",
                     m.src(key), PASS if ok else FAIL, note)

    # -- 包 B ---------------------------------------------------------------
    def author_value(self, run: Optional[Run], path: str) -> Tuple[Any, str]:
        if run is None:
            return None, ""
        return run.eval_value("author_manual", path)

    def check_b2(self) -> None:
        run = self.b_main()
        t1 = "B2 新判据：decap_direct_v3.share 我方不低于作者减 %d 个百分点" % int(
            self.th["b2_max_share_gap_pp"])
        t2 = "去耦实铜回路中位数不超过作者值的 %.1f 倍" % self.th["b2_max_median_ratio"]
        t3 = "去耦到芯片脚直连占比（旧口径，只报告不判）"
        t4 = "去耦平面端接占比（decap_plane_or_direct_share，只报告不判）"
        tpop = "去耦总体分母核对（两边 population 相差不超过一倍）"
        if run is None:
            for t in (t1, t2, t3, t4, tpop):
                self.missing("B2", "B", t, "没有包 B 主运行（roles.b_main）")
            return
        m = self.metrics[run.label]

        def _v3(model: str) -> Dict[str, Any]:
            """读 component_relation.decap_direct_v3 的四个字段；返回 {} 表示取不到。"""
            d = dig(run.eval, "models/%s/component_relation/decap_direct_v3" % model) \
                if run.eval is not None else None
            return d if isinstance(d, dict) else {}

        o3, a3 = _v3("ours_ses"), _v3("author_manual")
        o3_src = "%s:models.ours_ses.component_relation.decap_direct_v3" % os.path.basename(run.eval_path)
        a3_src = "%s:models.author_manual.component_relation.decap_direct_v3" % os.path.basename(run.eval_path)
        o_share = _num(o3.get("share"))
        a_share = _num(a3.get("share"))
        o_pop = _num(o3.get("population"))
        a_pop = _num(a3.get("population"))
        o_qual = _num(o3.get("qualified"))
        a_qual = _num(a3.get("qualified"))
        detail = ("我方 share %s（population %s / qualified %s）/ 作者 share %s（population %s / qualified %s）；"
                  "L_mm 我方 %s / 作者 %s"
                  % (_fmt(o_share), _fmt(o_pop, 0), _fmt(o_qual, 0),
                     _fmt(a_share), _fmt(a_pop, 0), _fmt(a_qual, 0),
                     _fmt(_num(o3.get("threshold_l_mm"))), _fmt(_num(a3.get("threshold_l_mm")))))
        # --- tpop：分母核对。相差超过一倍 -> 待定，不直接判 t1 ---
        pop_bad = False
        if o_pop is None or a_pop is None:
            self.missing("B2", "B", tpop,
                         "decap_direct_v3.population 取不到（我方 %s / 作者 %s）"
                         % (_fmt(o_pop, 0), _fmt(a_pop, 0)),
                         "两边 population 相差不超过一倍", o3_src + "；" + a3_src)
        else:
            hi, lo = max(o_pop, a_pop), min(o_pop, a_pop)
            ratio = hi / lo if lo else float("inf")
            pop_bad = ratio > self.th["b2_pop_max_ratio"] + 1e-9
            note = ("我方 population %s / 作者 population %s，相差 %.2f 倍"
                    % (_fmt(o_pop, 0), _fmt(a_pop, 0), ratio))
            if pop_bad:
                note += "；分母相差超过一倍，先查分类"
                self.add("B2", "B", tpop, note,
                         "两边 population 相差不超过 %.1f 倍" % self.th["b2_pop_max_ratio"],
                         o3_src + "；" + a3_src, TBD, note)
            else:
                self.add("B2", "B", tpop, note,
                         "两边 population 相差不超过 %.1f 倍" % self.th["b2_pop_max_ratio"],
                         o3_src + "；" + a3_src, PASS, note)
        # --- t1：新判据（分母相差超过一倍时不直接判，标待定） ---
        if o_share is None or a_share is None:
            why = "decap_direct_v3.share 取不到（量尺正在加字段）"
            self.missing("B2", "B", t1, why, "我方 share >= 作者 share - %d 个百分点"
                         % int(self.th["b2_max_share_gap_pp"]), o3_src + "；" + a3_src)
        elif pop_bad:
            self.add("B2", "B", t1, detail,
                     "我方 share >= 作者 share - %d 个百分点" % int(self.th["b2_max_share_gap_pp"]),
                     o3_src + "；" + a3_src, TBD, "分母相差超过一倍，先查分类")
        else:
            floor = a_share - self.th["b2_max_share_gap_pp"] / 100.0
            ok = o_share >= floor - 1e-9
            self.add("B2", "B", t1, detail,
                     "我方 share >= %.4f（作者 %.4f - %.0f 个百分点）"
                     % (floor, a_share, self.th["b2_max_share_gap_pp"]),
                     o3_src + "；" + a3_src, PASS if ok else FAIL, "运行 %s" % run.label)
        # --- t3：旧口径「到芯片脚直连占比」只报告不判 ---
        ours = m.get("decap_chip_share")
        au_cnt, acsrc = run.eval_value("author_manual",
                                       "component_relation/decap_loop_v2/chip_terminated_count")
        au_tot, atsrc = run.eval_value("author_manual",
                                       "component_relation/decap_loop_v2/decap_pairs_measured")
        au_share = (_num(au_cnt) / _num(au_tot)) if (_num(au_cnt) is not None and _num(au_tot)) else None
        self.add("B2", "B", t3,
                 "我方 %s / 作者 %s（只报告，不判）" % (_fmt(ours), _fmt(au_share)),
                 "只报告", "%s；作者 %s / %s" % (m.src("decap_chip_share"), acsrc, atsrc),
                 ONLY_REPORT, "旧口径不再判，2026-12-19 重判")
        # --- t4：plane-or-direct 占比只报告不判 ---
        os4, as4 = (dig(run.eval, "models/ours_ses/component_relation/decap_plane_or_direct_share")
                    if run.eval is not None else None), \
                   (dig(run.eval, "models/author_manual/component_relation/decap_plane_or_direct_share")
                    if run.eval is not None else None)
        self.add("B2", "B", t4,
                 "我方 %s / 作者 %s（只报告，不判）" % (_fmt(_num(os4)), _fmt(_num(as4))),
                 "只报告", "%s:models.*.component_relation.decap_plane_or_direct_share"
                 % os.path.basename(run.eval_path), ONLY_REPORT,
                 "分母为全部去耦电容，铺铜直连和焊盘旁打孔都算平面端接")
        # --- t2：护栏不变 ---
        om = m.get("decap_median_mm")
        am, asrc = run.eval_value("author_manual",
                                  "component_relation/decap_loop_v2/decap_loop_length_mm_median")
        am = _num(am)
        if om is None or am is None:
            why = m.why("decap_median_mm") if om is None else "评测报告里作者列的 decap_loop_v2 中位数取不到"
            self.missing("B2", "B", t2, why, "我方 <= 作者 * %.1f" % self.th["b2_max_median_ratio"],
                         m.src("decap_median_mm"))
        else:
            limit = am * self.th["b2_max_median_ratio"]
            ok = om <= limit + 1e-9
            self.add("B2", "B", t2, "我方 %.4f mm / 作者 %.4f mm" % (om, am),
                     "我方 <= %.4f mm" % limit,
                     "%s；作者 %s" % (m.src("decap_median_mm"), asrc),
                     PASS if ok else FAIL, "护栏，运行 %s" % run.label)

    def check_b3(self) -> None:
        run = self.b_main()
        t1 = "v2 差分长度加权耦合占比不低于作者值减 %.2f" % self.th["b3_coupling_margin"]
        if run is None:
            for t in (t1, "human_diff 后 skew 达标对数", "没有蛇形空间的对数", "human_diff 与量尺的差分对对应表"):
                self.missing("B3", "B", t, "没有包 B 主运行（roles.b_main）")
            return
        m = self.metrics[run.label]
        ours = m.get("coupling")
        au, asrc = run.eval_value("author_manual", "differential/coupled_length_fraction_mean")
        au = _num(au)
        if ours is None or au is None:
            why = m.why("coupling") if ours is None else "评测报告里作者列的耦合占比取不到"
            self.missing("B3", "B", t1, why, "—", m.src("coupling"))
        else:
            floor = au - self.th["b3_coupling_margin"]
            ok = ours >= floor - 1e-9
            self.add("B3", "B", t1, "我方 %.4f / 作者 %.4f" % (ours, au), ">= %.4f" % floor,
                     "%s；作者 %s" % (m.src("coupling"), asrc),
                     PASS if ok else FAIL, "运行 %s" % run.label)
        sn = skew_numbers(m, self.th["b3_skew_tol_mil"], bool(self.th.get("b3_allow_fallback")))
        exp = int(self.th["b3_expected_pairs"])
        t2 = "human_diff 后 skew 达标不少于 %d/%d" % (self.th["b3_skew_ok_min"], exp)
        if sn["ok"] is None:
            self.missing("B3", "B", t2, sn["note"],
                         ">= %d/%d" % (self.th["b3_skew_ok_min"], exp), sn["source"])
        else:
            ok = sn["ok"] >= self.th["b3_skew_ok_min"]
            note = sn["note"]
            if sn["total"] != exp:
                note += "；实测总对数 %d，与期望的 %d 不同" % (sn["total"], exp)
            self.add("B3", "B", t2, "%d/%d" % (sn["ok"], sn["total"]),
                     ">= %d/%d" % (self.th["b3_skew_ok_min"], exp), sn["source"],
                     PASS if ok else FAIL, note)
        t3 = "没有蛇形空间的对不超过 %d" % self.th["b3_nospace_max"]
        if sn["nospace"] is None:
            self.missing("B3", "B", t3, sn["note"],
                         "<= %d" % self.th["b3_nospace_max"], sn["source"])
        else:
            ok = sn["nospace"] <= self.th["b3_nospace_max"]
            self.add("B3", "B", t3, "%d 对" % sn["nospace"], "<= %d" % self.th["b3_nospace_max"],
                     sn["source"], PASS if ok else FAIL, sn["note"])
        # 对应表
        self._pair_map(run, sn)

    def _pair_map(self, run: Run, sn: Dict[str, Any]) -> None:
        """human_diff 与量尺的差分对对应表（2026-12-18 23:58 格式）。

        分三类：共有（正常对照，含量尺 skew）、只有 human_diff 认得出的、只有量尺认得出的；
        后两类逐对写一句不匹配原因（两边命名后缀规则不同）。配对规则两边都不改。
        """
        t = "human_diff 与量尺的差分对对应表（共有 / 仅 human_diff / 仅量尺）"
        m = self.metrics[run.label]
        hd = getattr(m, "human_diff", None)
        names, rsrc = run.eval_candidate("ours_ses", "differential", "diff_pair_list")
        # 运行侧的对名：优先 human_diff.pair_details / skew_before / skew_after；
        # 新字段 pair_details 每项含 pair 字段。
        hd_pairs: Dict[str, Dict[str, Any]] = {}
        hsrc = ""
        if isinstance(hd, dict):
            details = hd.get("pair_details")
            if isinstance(details, list):
                for it in details:
                    if isinstance(it, dict):
                        key = str(it.get("pair") or it.get("base") or it.get("name") or "")
                        if key:
                            hd_pairs[key] = it
                    else:
                        hd_pairs[str(it)] = {}
                hsrc = m.skew_source + ":pair_details"
            if not hd_pairs:
                for k in list((hd.get("skew_before") or {})) + list((hd.get("skew_after") or {})):
                    hd_pairs.setdefault(k, {})
                hsrc = m.skew_source + ":skew_before/skew_after"
        if not hd_pairs:
            ds = getattr(m, "diff_skew", None)
            if isinstance(ds, dict):
                for k in (ds.get("skew_after") or {}):
                    hd_pairs.setdefault(k, {})
                hsrc = m.skew_source + ":post_smooth.diff_skew.skew_after"
        if not hd_pairs:
            self.missing("B3", "B", t,
                         "运行结果的 human_diff 报告里取不到差分对名字"
                         "（pair_details / skew_before / skew_after 都没有）")
            return
        if names is None:
            self.missing("B3", "B", t,
                         "量尺报告没有 differential.pair_names 差分对名字清单；"
                         "运行侧有 %d 对，量尺侧取不到" % len(hd_pairs))
            return
        # 量尺侧：pair_names 是 list，每项 {base, p_nets, n_nets, nets}
        ruler_pairs: Dict[str, Dict[str, Any]] = {}
        if isinstance(names, dict):
            for k, v in names.items():
                ruler_pairs[str(k)] = v if isinstance(v, dict) else {"value": v}
        elif isinstance(names, list):
            for item in names:
                if isinstance(item, dict):
                    key = str(item.get("base") or item.get("pair") or item.get("name") or item)
                    ruler_pairs[key] = item
                else:
                    ruler_pairs[str(item)] = {}
        def _base(key: str) -> str:
            for sep in ("|", "/", " "):
                if sep in key:
                    return key.split(sep)[0]
            return key
        hd_bases = {_base(k): k for k in hd_pairs}
        hd_used: set = set()
        ruler_used: set = set()
        rows: List[Dict[str, Any]] = []
        # 共有：按 base 名对照
        for base, key in sorted(hd_bases.items()):
            hit = None
            for rk in ruler_pairs:
                if _base(rk) == base or base in rk or rk in base:
                    hit = rk
                    break
            if hit is not None:
                hd_used.add(key)
                ruler_used.add(hit)
                rinfo = ruler_pairs[hit]
                rows.append({
                    "category": "共有", "human_diff_pair": key, "ruler_pair": hit,
                    "ruler_skew": rinfo.get("skew"),
                    "human_diff_skew": (hd_pairs[key].get("skew_after")
                                        if isinstance(hd_pairs[key], dict) else None),
                    "reason": "",
                })
        # 仅 human_diff 认得出
        for key in sorted(k for k in hd_pairs if k not in hd_used):
            rows.append({
                "category": "仅 human_diff", "human_diff_pair": key, "ruler_pair": None,
                "ruler_skew": None,
                "human_diff_skew": (hd_pairs[key].get("skew_after")
                                    if isinstance(hd_pairs[key], dict) else None),
                "reason": "名字后缀规则不同（human_diff 用 _P/_N 或 _PORT/_DM 后缀，量尺命名未收录）",
            })
        # 仅量尺认得出
        for rk in sorted(k for k in ruler_pairs if k not in ruler_used):
            rows.append({
                "category": "仅量尺", "human_diff_pair": None, "ruler_pair": rk,
                "ruler_skew": (ruler_pairs[rk] or {}).get("skew"),
                "human_diff_skew": None,
                "reason": "名字后缀规则不同（量尺 P/N 后缀与 human_diff 不一致，human_diff 未收录）",
            })
        shared = sum(1 for r in rows if r["category"] == "共有")
        hd_only = sum(1 for r in rows if r["category"] == "仅 human_diff")
        ruler_only = sum(1 for r in rows if r["category"] == "仅量尺")
        self.pair_map = {
            "source": rsrc + "；运行侧 " + hsrc,
            "rows": rows,
            "counts": {"shared": shared, "human_diff_only": hd_only,
                       "ruler_only": ruler_only},
        }
        note = ("共有 %d 对正常对照；仅 human_diff %d 对、仅量尺 %d 对分别单列并写了"
                "「命名后缀规则不同」的原因；量尺那 %d 对的 skew 已按同口径报出"
                % (shared, hd_only, ruler_only, len(ruler_pairs)))
        self.add("B3", "B", t, note, "逐对对应，单列不匹配原因",
                 rsrc + "；" + hsrc, PASS, "")

    def check_b4(self) -> None:
        run = self.b_main()
        t1 = "v2 成束间距 CV 不超过作者值加 %.2f" % self.th["b4_cv_margin"]
        t2 = "总线组内同层成员占比不低于 min(%.2f, 作者值 - %.2f)" % (
            self.th["b4_member_min"], self.th["b4_member_author_margin"])
        if run is None:
            self.missing("B4", "B", t1, "没有包 B 主运行（roles.b_main）")
            self.missing("B4", "B", t2, "没有包 B 主运行（roles.b_main）")
            return
        m = self.metrics[run.label]
        ours = m.get("bundle_cv")
        au, asrc = run.eval_value("author_manual", "layout/bundle_v2/bundle_spacing_cv")
        au = _num(au)
        if ours is None or au is None:
            why = m.why("bundle_cv") if ours is None else "评测报告里作者列的成束 CV 取不到"
            self.missing("B4", "B", t1, why, "—", m.src("bundle_cv"))
        else:
            limit = au + self.th["b4_cv_margin"]
            ok = ours <= limit + 1e-9
            self.add("B4", "B", t1, "我方 %.4f / 作者 %.4f" % (ours, au), "<= %.4f" % limit,
                     "%s；作者 %s" % (m.src("bundle_cv"), asrc), PASS if ok else FAIL,
                     "运行 %s" % run.label)
        om = m.get("bundle_member_share")
        if om is None:
            self.missing("B4", "B", t2,
                         "量尺还没有「总线组内同层成员占比」字段（正在补，字段名未定）",
                         "—", m.src("bundle_member_share"))
            return
        au2, asrc2 = run.eval_candidate("author_manual", "layout/bundle_v2", "bundle_member_share")
        if au2 is None:
            au2, asrc2 = run.eval_candidate("author_manual", "layout", "bundle_member_share")
        au2 = _num(au2)
        if au2 is None:
            self.add("B4", "B", t2, "我方 %.4f / 作者 —" % om, "—", m.src("bundle_member_share"),
                     MISSING, "评测报告里作者列的同层成员占比取不到")
            return
        floor = min(self.th["b4_member_min"], au2 - self.th["b4_member_author_margin"])
        ok = om >= floor - 1e-9
        self.add("B4", "B", t2, "我方 %.4f / 作者 %.4f" % (om, au2), ">= %.4f" % floor,
                 "%s；作者 %s" % (m.src("bundle_member_share"), asrc2),
                 PASS if ok else FAIL, "运行 %s" % run.label)

    def _b5_thresholds(self) -> Tuple[float, float, str, Dict[str, Tuple[float, float]]]:
        """返回 (默认相对门槛, 默认绝对门槛, 说明, 每个指标的 (相对, 绝对) 门槛)。

        智囊补充：有同配置重复运行时，每个指标各自取「两次差值 × b5_repeat_factor」
        与默认门槛中较大的那个，避免一个高噪声指标把其他指标的门槛一起抬高。
        """
        rel0 = self.th["b5_rel_min"]
        abs0 = self.th["b5_abs_min"]
        note = "门槛：相对 >= %.0f%%、绝对 >= %.2f" % (rel0 * 100, abs0)
        per: Dict[str, Tuple[float, float]] = {n: (rel0, abs0) for n in B5_ALL_METRICS}
        rep = self.role_run("repeat")
        if rep is not None:
            full = self.b_main()
            if full is not None:
                pairs: List[Tuple[str, float, float]] = []
                for name in B5_ALL_METRICS:
                    a = self._metric_view(self.metrics[full.label], name)[0]
                    b = self._metric_view(self.metrics[rep.label], name)[0]
                    if a is None or b is None:
                        continue
                    pairs.append((name, a, b))
                if pairs:
                    k = self.th["b5_repeat_factor"]
                    for name, a, b in pairs:
                        d = abs(a - b)
                        r = (d / abs(a)) if a else (float("inf") if d else 0.0)
                        per[name] = (max(rel0, r * k), max(abs0, d * k))
                    mx_rel = max(per[n][0] for n, _, _ in pairs)
                    mx_abs = max(per[n][1] for n, _, _ in pairs)
                    note = ("门槛按指标各自取「同配置两次差值 × %.1f」与默认值中较大的："
                            "相对 >= %.2f%% ~ %.2f%%、绝对 >= %.4f ~ %.4f"
                            "（重复运行 %s vs %s）"
                            % (k, rel0 * 100, mx_rel * 100, abs0, mx_abs,
                               full.label, rep.label))
                else:
                    note += "；给了重复运行 %s，但两次之间没有可比的指标，门槛仍用默认值" % rep.label
            else:
                note += "；给了重复运行但没有包 B 主运行，门槛仍用默认值"
        else:
            note += "；没有给同配置重复运行（roles.repeat），门槛用默认值"
        return rel0, abs0, note, per

    def _metric_view(self, m: Metrics, name: str) -> Tuple[Optional[float], str, str]:
        if name in ("skew_ok_pairs", "nospace_pairs"):
            sn = skew_numbers(m, self.th["b3_skew_tol_mil"], bool(self.th.get("b3_allow_fallback")))
            v = sn["ok"] if name == "skew_ok_pairs" else sn["nospace"]
            return (None if v is None else float(v)), sn["source"], sn["note"]
        return m.get(name), m.src(name), m.why(name)

    def check_b5(self) -> None:
        full = self.b_main()
        rel_t, abs_t, thr_note, per_metric = self._b5_thresholds()
        self.b5_thresholds = {"rel": rel_t, "abs": abs_t, "note": thr_note,
                              "per_metric": {k: {"rel": v[0], "abs": v[1]}
                                             for k, v in per_metric.items()}}
        offs = self.roles.get("b_off") if isinstance(self.roles.get("b_off"), dict) else {}
        if not offs:
            self.missing("B5", "B", "单关开关的回落对比",
                         "没有给「单独关掉一个开关」的运行（roles.b_off）")
            return
        if full is None:
            self.missing("B5", "B", "单关开关的回落对比", "没有包 B 主运行（roles.b_main）")
            return
        mf = self.metrics[full.label]
        for switch, label in sorted(offs.items()):
            sw = str(switch)
            if not sw.startswith("GPUROUTER_"):
                sw = "GPUROUTER_" + sw
            off_run = self.runs.get(label)
            if off_run is None:
                self.missing("B5", "B", "关 %s 的回落" % switch, "roles.b_off 指向的运行 %s 不在 runs 里" % label)
                continue
            mo = self.metrics[off_run.label]
            own = B5_SWITCH_METRICS.get(sw, [])
            own_names = {n for n, _ in own}
            for name in B5_ALL_METRICS:
                fv, fsrc, fwhy = self._metric_view(mf, name)
                ov, osrc, owhy = self._metric_view(mo, name)
                title = "关 %s · %s" % (sw, METRIC_LABEL[name])
                m_rel, m_abs = per_metric.get(name, (rel_t, abs_t))
                if fv is None or ov is None:
                    why = "全开取不到：%s" % fwhy if fv is None else "单关取不到：%s" % owhy
                    self.missing("B5", "B", title, why, "朝变差方向且相对 >= %.2f%%、绝对 >= %.4f"
                                 % (m_rel * 100, m_abs), "%s；%s" % (fsrc, osrc))
                    continue
                delta = ov - fv
                rel = (abs(delta) / abs(fv)) if fv else (float("inf") if delta else 0.0)
                worse = None
                if name in own_names:
                    direction = dict(own)[name]
                    worse = (delta < 0) if direction == "lower" else (delta > 0)
                info = {
                    "switch": sw, "metric": name, "label": METRIC_LABEL[name],
                    "full": fv, "off": ov, "delta": delta, "rel": rel,
                    "own": name in own_names, "worse": worse,
                    "full_source": fsrc, "off_source": osrc,
                    "rel_threshold": m_rel, "abs_threshold": m_abs,
                    "flagged": rel >= self.th["b5_flag_rel"],
                }
                self.b5_info.append(info)
                if name not in own_names:
                    continue
                ok = bool(worse) and rel >= m_rel and abs(delta) >= m_abs
                self.add("B5", "B", title,
                         "全开 %s → 单关 %s（差 %s，相对 %s）"
                         % (_fmt(fv), _fmt(ov), _fmt(delta), "—" if rel == float("inf") else "%.2f%%" % (rel * 100)),
                         "朝变差方向且相对 >= %.2f%%、绝对 >= %.4f" % (m_rel * 100, m_abs),
                         "%s；%s" % (fsrc, osrc), PASS if ok else FAIL,
                         "全开 %s vs 单关 %s；开关 %s" % (full.label, off_run.label, sw))
        flagged = [i for i in self.b5_info if i["flagged"] and not i["own"]]
        if flagged:
            self.extra["b5_flagged"] = [
                "%s：%s %s → %s（相对 %.2f%%），报告里要说明原因"
                % (i["switch"], i["label"], _fmt(i["full"]), _fmt(i["off"]), i["rel"] * 100)
                for i in flagged]

    # -- 汇总 ---------------------------------------------------------------
    def run_all(self) -> None:
        for fn in (self.check_switch_records, self.check_b5_pair_conditions, self.check_a1):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self.missing(fn.__name__, "—", "脚本内部出错", "%s: %s" % (fn.__name__, exc))
        a_main = self.a_main()
        base = self.role_run("baseline", self.th["main_board"])
        try:
            self.check_redline("A2", "A", a_main)
            self.check_connectivity("A3", "A", a_main, base)
            self.check_wall("A4", "A", a_main)
            self.check_a5()
            self.check_a5_same_board()
            self.check_a6()
            self.check_a7()
        except Exception as exc:  # noqa: BLE001
            self.missing("A", "A", "包 A 检查出错", "脚本内部出错：%s" % exc)
        b_main = self.b_main()
        # 2026-12-22: 包 B 跑的是 M4-202（202 任务），基线必须是同板 M4-202；
        # 若调用方给了 roles.b_baseline 就用它，否则退回原共享基线（不改旧行为）。
        b_base = self.runs.get(str(self.roles.get("b_baseline") or "")) or base
        try:
            self.check_redline("B1", "B", b_main)
            self.check_connectivity("B1", "B", b_main, b_base)
            self.check_wall("B1", "B", b_main)
            self.check_b2()
            self.check_b3()
            self.check_b4()
            self.check_b5()
        except Exception as exc:  # noqa: BLE001
            self.missing("B", "B", "包 B 检查出错", "脚本内部出错：%s" % exc)

    def verdict(self) -> Dict[str, Any]:
        counts = {PASS: 0, FAIL: 0, MISSING: 0, TBD: 0, UNCOMPARABLE: 0, ONLY_REPORT: 0}
        for r in self.rows:
            counts[r.status] = counts.get(r.status, 0) + 1
        if counts[FAIL]:
            text = "不通过（有 %d 项不通过）" % counts[FAIL]
        elif counts[MISSING] or counts[TBD]:
            text = "待定（有 %d 项缺输入、%d 项待定，没有不通过项）" % (counts[MISSING], counts[TBD])
        else:
            text = "通过"
        if counts[UNCOMPARABLE]:
            text += "；另有 %d 项不可比" % counts[UNCOMPARABLE]
        if counts[ONLY_REPORT]:
            text += "；另有 %d 项仅报数" % counts[ONLY_REPORT]
        return {"counts": counts, "text": text}


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def render_markdown(acc: Acceptance) -> str:
    L: List[str] = []
    L.append("# 包 A / 包 B 验收表")
    L.append("")
    L.append("| 编号 | 包 | 检查项 | 实测 | 阈值 / 期望 | 取数（文件:字段） | 判定 | 说明 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in acc.rows:
        cells = [r.id, r.package, r.title, r.measured, r.expected, r.source, r.status, r.note]
        cells = [str(c).replace("|", "\\|").replace("\n", " ") for c in cells]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    v = acc.verdict()
    L.append("**总判定：%s**（通过 %d / 不通过 %d / 缺输入 %d / 待定 %d / 不可比 %d / 仅报数 %d）"
             % (v["text"], v["counts"].get(PASS, 0), v["counts"].get(FAIL, 0),
                v["counts"].get(MISSING, 0), v["counts"].get(TBD, 0),
                v["counts"].get(UNCOMPARABLE, 0), v["counts"].get(ONLY_REPORT, 0)))
    L.append("")
    if acc.b5_info:
        L.append("## B5 其他指标（只报数，不判）")
        L.append("")
        L.append("| 开关 | 指标 | 全开 | 单关 | 差 | 相对 | 变化超过 %.0f%% |" % (acc.th["b5_flag_rel"] * 100))
        L.append("|---|---|---|---|---|---|---|")
        for i in acc.b5_info:
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                i["switch"], i["label"], _fmt(i["full"]), _fmt(i["off"]), _fmt(i["delta"]),
                "—" if i["rel"] == float("inf") else "%.2f%%" % (i["rel"] * 100),
                "是" if i["flagged"] else "否"))
        L.append("")
        L.append("- %s" % acc.b5_thresholds["note"])
        for s in acc.extra.get("b5_flagged", []):
            L.append("- 需说明：%s" % s)
        L.append("")
    if acc.pair_map.get("rows"):
        c = acc.pair_map.get("counts", {})
        L.append("## B3 差分对对应表（共有 / 仅 human_diff / 仅量尺）")
        L.append("")
        L.append("共有 %d 对；仅 human_diff %d 对；仅量尺 %d 对。"
                 % (c.get("shared", 0), c.get("human_diff_only", 0), c.get("ruler_only", 0)))
        L.append("")
        L.append("| 类别 | human_diff 的对 | 量尺的对 | 量尺 skew | human_diff skew | 不匹配原因 |")
        L.append("|---|---|---|---|---|---|")
        for r in acc.pair_map["rows"]:
            L.append("| %s | %s | %s | %s | %s | %s |" % (
                r.get("category", ""), r.get("human_diff_pair") or "—",
                r.get("ruler_pair") or "—", _fmt(r.get("ruler_skew")),
                _fmt(r.get("human_diff_skew")), r.get("reason") or "—"))
        L.append("")
        L.append("- 取数：%s" % acc.pair_map.get("source", "—"))
        L.append("")
    L.append("## 取数表")
    L.append("")
    L.append("| 编号 | 文件 | 字段 | 怎么算 |")
    L.append("|---|---|---|---|")
    for e in FIELD_TABLE:
        L.append("| %s | %s | %s | %s |" % (e["id"], e["file"], e["field"], e["how"]))
    L.append("")
    L.append("## 口径注记")
    L.append("")
    L.append("- A6 同板主方向用 r2 新字段 layout.per_layer_main_direction_hv（只在 H/V 里取较大者，"
             "斜线不参与），规则是「最多错一层」（一致层数 >= 比较层数 - %d）；比较层数少于 %d 层"
             "标「不可比」。护栏（各板层向一致性 >= 对照组 - %.2f）不变。"
             % (acc.th["a6_allowed_mismatch"], acc.th["a6_min_compared"],
                acc.th["a6_consistency_margin"]))
    L.append("- B2（2026-12-19 02:05 重判）判据改为 component_relation.decap_direct_v3.share："
             "我方不低于作者减 %d 个百分点，两个 share 连同各自 population/qualified 都印；"
             "两边 population 相差超过 %.1f 倍标待定、先查分类；护栏（回路中位数 <= 作者×%.1f）不变。"
             "旧「到芯片脚直连占比」和「平面端接占比」只报告不判。"
             % (acc.th["b2_max_share_gap_pp"], acc.th["b2_pop_max_ratio"],
                acc.th["b2_max_median_ratio"]))
    L.append("- B5 的 HR_ORDER 回落改看 decap_direct_v3.share（关掉去耦优先应下降），"
             "两次跑法须同种子同参数：manifest 的 seed / params 声明，除 HR_ORDER 外其它开关和参数"
             "须相同，不同在 SW 行标出来。")
    L.append("- B3 skew 达标对数直接取 human_diff.pairs_within_tol_after（每类按自己的 max_skew_mil 判），"
             "没蛇形空间取 pairs_no_space；这两个字段现在还没有，缺则对应行写「缺输入」，"
             "不用 5 mil 或 post_smooth 顶替。只有显式 --set b3_allow_fallback=true 时才退回旧口径，"
             "并在说明栏标注是假设。")
    L.append("- 量尺还在补的字段：总线组内同层成员占比取不到时对应的行写「缺输入」；"
             "差分对名字清单取不到时对应表写「缺输入」。")
    L.append("- 本脚本只读现成结果，不重跑布线，也不重跑评测。")
    return "\n".join(L) + "\n"


def build_json(acc: Acceptance) -> Dict[str, Any]:
    return {
        "schema": "accept_humanlike/1",
        "thresholds": acc.th,
        "rows": [r.as_dict() for r in acc.rows],
        "verdict": acc.verdict(),
        "b5": {"thresholds": getattr(acc, "b5_thresholds", {}), "metrics": acc.b5_info},
        "pair_map": acc.pair_map,
        "field_table": FIELD_TABLE,
        "runs": {lb: {"dir": r.dir, "board": r.board, "package": r.package,
                      "width_mode": r.width_mode or acc.width_mode_of(r),
                      "claimed": r.claimed, "recorded": r.recorded,
                      "recorded_source": r.recorded_source,
                      "result_path": r.result_path, "ses_path": r.ses_path,
                      "ses_sha256": r.ses_sha, "eval_path": r.eval_path,
                      "errors": r.errors}
                 for lb, r in acc.runs.items()},
    }


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------
def load_manifest(path: str) -> Dict[str, Any]:
    d = _read_json(path)
    if not isinstance(d, dict):
        raise SystemExit("manifest 必须是一个 JSON 对象：%s" % path)
    return d


def maybe_run_eval(run: Run, out_dir: str) -> Optional[str]:
    """可选：用 benchmarks/human_likeness_eval.py 给缺评测报告的运行补一份。"""
    if run.eval is not None or not run.ses_path:
        return None
    dump = run.dump
    if not dump:
        return "没有给 dump 路径（manifest 的 dump）"
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, "-m", "benchmarks.human_likeness_eval",
           "--board", run.board or "M4", "--dump", dump,
           "--ours", run.ses_path, "--out-dir", out_dir, "--no-screenshots"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return "评测脚本返回 %d：%s" % (p.returncode, (p.stderr or "")[-400:])
    jpath = os.path.join(out_dir, "human_likeness_%s.json" % (run.board or "M4"))
    if os.path.isfile(jpath):
        run.eval_path = jpath
        try:
            run.eval = run._pick_report(_read_json(jpath))
        except Exception as exc:  # noqa: BLE001
            return "评测报告读不出来：%s" % exc
    return None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", help="运行清单 JSON（runs / roles / thresholds）")
    ap.add_argument("--run", action="append", default=[],
                    metavar="LABEL=DIR", help="直接给一个运行目录（可重复）")
    ap.add_argument("--switches", action="append", default=[],
                    metavar="LABEL:NAME=1,NAME=0", help="声明某个运行的开关状态（可重复）")
    ap.add_argument("--package", action="append", default=[], metavar="LABEL=A|B|baseline|control")
    ap.add_argument("--role", action="append", default=[], metavar="ROLE=LABEL",
                    help="a_off / a_main / a_same_board / baseline / control / b_main / repeat")
    ap.add_argument("--b-off", action="append", default=[], metavar="SWITCH=LABEL")
    ap.add_argument("--reference", default="", help="开关全 0 的参照目录（A1 用）")
    ap.add_argument("--eval-report", action="append", default=[], metavar="LABEL=PATH")
    ap.add_argument("--eval", action="store_true",
                    help="缺评测报告时调用 benchmarks/human_likeness_eval.py 补一份（默认不调）")
    ap.add_argument("--eval-out", default="", help="--eval 的输出目录")
    ap.add_argument("--thresholds-json", help="阈值覆盖 JSON（与默认阈值逐键合并）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="单条阈值覆盖（值按 JSON 解析，解析不了当字符串）")
    ap.add_argument("--out-md", default="", help="Markdown 输出路径（缺省打印到标准输出）")
    ap.add_argument("--out-json", default="", help="JSON 输出路径")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest: Dict[str, Any] = {}
    if args.manifest:
        manifest = load_manifest(args.manifest)
    th = dict(DEFAULT_THRESHOLDS)
    th.update({k: v for k, v in (manifest.get("thresholds") or {}).items()})
    if args.thresholds_json:
        th.update(_read_json(args.thresholds_json))
    for item in args.set:
        if "=" not in item:
            raise SystemExit("--set 需要 KEY=VALUE：%s" % item)
        k, v = item.split("=", 1)
        try:
            th[k] = json.loads(v)
        except ValueError:
            th[k] = v
    runs_spec: Dict[str, Dict[str, Any]] = {
        k: dict(v) for k, v in (manifest.get("runs") or {}).items()}
    for item in args.run:
        if "=" not in item:
            raise SystemExit("--run 需要 LABEL=DIR：%s" % item)
        lb, d = item.split("=", 1)
        runs_spec.setdefault(lb, {})["dir"] = d
    for item in args.switches:
        if ":" not in item or "=" not in item:
            raise SystemExit("--switches 需要 LABEL:NAME=1,NAME=0：%s" % item)
        lb, rest = item.split(":", 1)
        sw = runs_spec.setdefault(lb, {}).setdefault("switches", {})
        for pair in rest.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                sw[k.strip()] = v.strip()
    for item in args.package:
        if "=" not in item:
            continue
        lb, v = item.split("=", 1)
        runs_spec.setdefault(lb, {})["package"] = v
    for item in args.eval_report:
        if "=" not in item:
            continue
        lb, p = item.split("=", 1)
        runs_spec.setdefault(lb, {})["eval"] = p
    roles: Dict[str, Any] = dict(manifest.get("roles") or {})
    for item in args.role:
        if "=" in item:
            k, v = item.split("=", 1)
            roles[k] = v
    for item in args.b_off:
        if "=" in item:
            k, v = item.split("=", 1)
            bo = roles.setdefault("b_off", {})
            if not isinstance(bo, dict):
                bo = {}
                roles["b_off"] = bo
            bo[k] = v
    if args.reference:
        roles["reference_dir"] = args.reference

    runs: Dict[str, Run] = {}
    for lb, spec in runs_spec.items():
        runs[lb] = Run(lb, spec)
    if args.eval:
        out_dir = args.eval_out or os.path.join(os.getcwd(), "accept_eval_out")
        for r in runs.values():
            why = maybe_run_eval(r, os.path.join(out_dir, r.label))
            if why:
                r.errors.append("--eval 补评测失败：%s" % why)

    acc = Acceptance(runs, roles, th, reference_dir=args.reference)
    acc.run_all()
    md = render_markdown(acc)
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
    else:
        sys.stdout.write(md)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(build_json(acc), fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
