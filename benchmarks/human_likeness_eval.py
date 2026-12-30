r"""只读「三方像人度指标提取 + 局部并排截图渲染」.

输入 : M1-M4 作者手工铜皮快照 (easyeda pcb dump --include-copper 口径) /
       我方 SES / 竞品 SES (可缺失优雅占位).
输出 : 6 维结构化指标表 (JSON + Markdown) + 关键局部三方并排高清 PNG.

设计红线 (不可越界):
  * 本脚本只读, 不修改任何生产源码 / 默认行为 / 网络 / GPU 状态.
  * 第 6 维权威红线列直接调用锁定的 ``gpurouter.drc.exact_drc.check_board_drc``,
    绝不修改 / 包装豁免 ``exact_drc.py`` (三道锁之一).
  * 任何无法测得的指标写 null / ``unavailable`` + 原因, 绝不填 0 冒充.
  * 竞品 SES 缺失时渲染 "unavailable" 占位画像板, 三方其余统计照常.

纯 CPU: 不 import cupy, 不触发任何 GPU 内核.

用法:
  python -m benchmarks.human_likeness_eval \
      --board M4 \
      --dump benchmarks/data/m4_taishan_rk3566_board.json \
      --ours benchmarks/out/M4_smoothed.ses \
      --competitor /path/to/competitor.ses \   # 可省略
      --out-dir benchmarks/out/human_likeness

  # 自定义关键局部 (可多次):
  ... --bbox 1100,1700,1400,2000 --bbox 400,1000,700,1300
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# --- ASCII-junction bootstrap (match the other benchmark entry points) --------
_PKG: Optional[str] = None
try:  # normal invocation from the repo root
    import gpurouter  # noqa: F401
    _PKG = str(Path(__file__).resolve().parents[1])
except ImportError:  # E:/gpurouter junction style
    import glob
    _candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
    if _candidates:
        _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
    if _PKG and _PKG not in sys.path:
        sys.path.insert(0, _PKG)

from gpurouter.core.ir import LayerSpec, build_standard_stackup  # noqa: E402
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402  (LOCKED, read-only call)
from gpurouter.drc.connectivity_types import SOURCE_LEGACY  # noqa: E402
from gpurouter.drc.pour_connectivity import audit_connectivity  # noqa: E402
from gpurouter.io.easyeda_io import load_easyeda_json  # noqa: E402
from gpurouter.io.ses_io import load_ses  # noqa: E402

MIL_TO_MM = 0.0254
UNAVAILABLE = "unavailable"

# ---------------------------------------------------------------------------
# Tunable thresholds (documented in the Markdown report)
# ---------------------------------------------------------------------------
CATEGORY_BAND_LO_PCT = 10.0      # author width band lower percentile
CATEGORY_BAND_HI_PCT = 90.0      # author width band upper percentile
NECKDOWN_RATIO = 0.60            # adjacent same-net width drop below this -> neck
ANGLE_STEP_DEG = 45.0
ANGLE_TOL_DEG = 6.0
ACUTE_INTERIOR_DEG = 45.0
COLINEAR_TURN_TOL_DEG = 6.0      # within 6° of a 180° turn = collinear reversal, not a corner
ACUTE_MIN_SEG_MIL = 2.0          # sub-2mil adjacent segments are numerical stubs
LAYER_DIR_TOL_DEG = 15.0
DETOUR_FLAG = 1.30
VIA_PAD_SEARCH_MIL = 60.0
COUPLING_DIST_MIL = 20.0
STUB_MAX_LEN_MIL = 80.0
TOUCH_TOL_MIL = 2.0
FANOUT_SEARCH_MIL = 200.0
# 智囊 2026-12-19 02:05 对 B2 的重判 (acceptance_criteria_zhinang_20261218.md 第五节):
# decap_direct_v3 的合格阈值 L。取自作者 M4 板 (benchmarks/data/m4_taishan_rk3566_board.json)
# 在「去耦电容非地端网络非铺铜网」总体内、沿实铜回路到同网络芯片电源脚的路径长度中位数,
# 由 scratch/pkgB_20261218/probe_decap_v3_L.py 于 2026-12-19 算出: 74 只样本, 原值 3.4114 mm
# (median of author M4 population loop lengths, 1mil=0.0254mm)。四块板、作者与我方共用此常数。
DECAP_DIRECT_L_MM = 3.4114
REGION_CELL_MIL = 150.0
REGION_HALF_MIL = 160.0
REGION_GAP_MIL = 220.0
# v2 第 5/7/9 条新增阈值
BUNDLE_OVERLAP_MIN = 0.50      # 邻居段在参考段上的投影重叠下限
VIA_ROW_PITCH_MIL = 60.0       # 过孔成排的真实相邻间距上限
DIFF_VIA_POS_TOL_MIL = 60.0    # 对内过孔位置对称容差
FANOUT_STUB_MAX_MIL = 30.0     # 扇出短桩长度上限 (skew 排除用)
# v2 additions (智囊验收四.4 / 三 / 四.1): 同层成员占比的扇出排除半径 = 1 mm.
SAME_LAYER_FANOUT_EXCL_MM = 1.0
SAME_LAYER_FANOUT_EXCL_MIL = SAME_LAYER_FANOUT_EXCL_MM / MIL_TO_MM  # 39.3701 mil

# ---------------------------------------------------------------------------
# v2 口径常量 (默认生效; --legacy-v1 可退回 v1 口径)
# ---------------------------------------------------------------------------
RULER_VERSION_V2 = "v2"
RULER_VERSION_V1 = "v1-legacy"

# (1) 转角 <3° 的顶点是共线点 (直线上多出来的采样点), 不算拐点.
#     v1 把每个非零长顶点都计入 corner_count, 使手工/我方的拐点密度都被
#     这类伪拐点抬高, 45°/90° 合规率的分母也被污染.
COLINEAR_POINT_TOL_DEG = 3.0

UNCLASSIFIED = "unclassified"

# (5) 固定物理线宽阶梯 -- 不再拿被测板自己的 p75 当参照.
#
# 依据: IPC-2221 外层走线载流经验式  I = k * dT^0.44 * A^0.725
#   k = 0.048 (外层), dT = 10 °C, A = 铜厚(mil) * 线宽(mil), 1 oz 铜厚 ≈ 1.4 mil.
#   由此反解各线宽的载流 (本文件 ipc2221_current_a() 可复算):
#     4 mil -> 0.46 A    6 mil -> 0.62 A    8 mil -> 0.76 A
#    10 mil -> 0.90 A   15 mil -> 1.20 A   20 mil -> 1.48 A
#    30 mil -> 1.99 A   40 mil -> 2.45 A   50 mil -> 2.88 A
# 阶梯按「网类 + 载流等级」写死, 与被测板自身分布无关:
#   signal / differential : 4-8 mil   (≤0.76 A; 4 mil 是 4 层板常规最小线宽)
#   gnd                   : 6-20 mil  (回流/散热, 允许比信号宽)
#   power_branch          : 6-15 mil  (0.62-1.20 A, 电源分支/去耦支路)
#   power_trunk           : 12-40 mil (1.00-2.45 A, 电源干线; 下限对齐默认表干线档 12.08 mil)
# 电源干线/分支的划分: 2026-12-21 起按网络角色判定 (智囊 2026-12-20 终审裁决 3):
#   每个电源网自己按线宽锚点聚类 (tol 0.10), 「线长占比 >= 0.20 的最宽一档」为该网的
#   干线档, 宽度 >= 干线档下界且 >= POWER_TRUNK_ROLE_FLOOR_MIL (12 mil, 与默认表干线档
#   对齐, 不高于 12 mil) 的段算干线, 其余算支线. 不再只看绝对线宽.
#   同一把尺子量我方 / 基线 / 作者参照.
# 旧口径 (固定 15 mil 阈值 POWER_TRUNK_MIN_MIL, 12-20 之前默认) 的数字保留在同一报告
# 的 width.legacy_15mil 块里, 供新旧对照; v1 的 p75 口径仍由 --legacy-v1 提供.
IPC2221_K_EXTERNAL = 0.048
IPC2221_DT_DEG_C = 10.0
COPPER_THICKNESS_MIL = 1.4          # 1 oz
POWER_TRUNK_MIN_MIL = 15.0          # 旧口径固定阈值 (legacy 15 mil); v2 新口径不再用它划分
POWER_TRUNK_ROLE_FLOOR_MIL = 12.0   # 新口径: 干线角色还要 >= 12 mil (对齐默认表干线档 12.08)
POWER_TRUNK_ROLE_CLUSTER_TOL = 0.10 # 每网线宽锚点聚类容差 (与 learn_author_rules 一致)
POWER_TRUNK_ROLE_MIN_SHARE = 0.20   # 一档线长占比 >= 0.20 才可能当干线档 (与 learn_author_rules 一致)
POWER_TRUNK_ROLE_RULE = "power_role_by_net_trunk_level_floor_12mil"
POWER_TRUNK_LEGACY15_RULE = "fixed_physical_15mil_ipc2221"

WIDTH_LADDER_MIL: Dict[str, Tuple[float, float]] = {
    "signal": (4.0, 8.0),
    "differential": (4.0, 8.0),
    "gnd": (6.0, 20.0),
    "power_branch": (6.0, 15.0),
    "power_trunk": (12.0, 40.0),
}


def ipc2221_current_a(width_mil: float,
                      thickness_mil: float = COPPER_THICKNESS_MIL) -> float:
    """IPC-2221 外层载流 (A), 1 oz 铜 / 10 °C 温升. 用于复核阶梯表的物理依据."""
    if width_mil <= 0 or thickness_mil <= 0:
        return 0.0
    area = width_mil * thickness_mil
    return IPC2221_K_EXTERNAL * (IPC2221_DT_DEG_C ** 0.44) * (area ** 0.725)


# ---------------------------------------------------------------------------
# Normalised read-only layout model
# ---------------------------------------------------------------------------
@dataclass
class Trace:
    net: str
    layer: int
    pts: Tuple[Tuple[float, float], ...]
    width: float
    is_arc: bool = False


@dataclass
class Via:
    net: str
    x: float
    y: float
    diameter: float = 24.0
    start_layer: int = 0
    end_layer: int = 0


@dataclass
class PadLite:
    ref: str
    component: str
    net: str
    x: float
    y: float


@dataclass
class LayoutModel:
    label: str
    source_path: str
    tracks: List[Trace] = field(default_factory=list)
    vias: List[Via] = field(default_factory=list)
    pads: List[PadLite] = field(default_factory=list)
    components: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    available: bool = True
    reason: Optional[str] = None
    # DRCRef: manual -> (None, True); SES -> (RouteResult, False)
    drc_result: Any = None
    drc_include_fixed: bool = False


# ---------------------------------------------------------------------------
# Net categorisation
# ---------------------------------------------------------------------------
_GND_RE = re.compile(r"(?:^|[_])(?:GND|VSS|AGND|DGND|PGND)(?:[_\d]|$)", re.I)
_POWER_RE = re.compile(
    r"(?:VCC|VDD|VIN|AVDD|DVDD|VBAT|VPP|VDDA|VCCA|VDDIO|VCCIO|"
    r"(?:\+\d+(?:\.\d+)?V)|(?:V\d+V\d))",
    re.I,
)


def _diff_base(net: str, known: Iterable[str]) -> Optional[Tuple[str, str]]:
    """Return ``(base, polarity)`` when ``net`` has a real P/N counterpart."""
    known_set = set(known)
    # DP0 / DN0 style first (so the trailing digit is not mistaken for a suffix id).
    m = re.search(r"(DP|DN)(\d*)$", net, re.I)
    if m:
        base = net[: m.start()]
        other = base + ("DN" if m.group(1).upper() == "DP" else "DP") + m.group(2)
        if other in known_set:
            return (base + m.group(2), "P" if m.group(1).upper() == "DP" else "N")
    m = re.search(r"([PN])(\d*)$", net)
    if m and m.start() > 0:
        base = net[: m.start()]
        other = base + ("N" if m.group(1).upper() == "P" else "P") + m.group(2)
        if other in known_set:
            return (base + m.group(2), m.group(1).upper())
    return None


def categorise_nets(nets: Iterable[str]) -> Dict[str, str]:
    """Classify nets into ``gnd / differential / power / signal`` (v1 口径)."""
    known = {n for n in nets if n}
    out: Dict[str, str] = {}
    for n in known:
        if _GND_RE.search(n):
            out[n] = "gnd"
        elif _diff_base(n, known):
            out[n] = "differential"
        elif _POWER_RE.search(n):
            out[n] = "power"
        else:
            out[n] = "signal"
    return out


# --- v2 网类判定: 分不清的记 UNCLASSIFIED, 不硬猜 ----------------------------
# 整名就是一条电源轨 (5V / 12V / 3V3 / VBUS_5V / VCC_2V5 ...) 才算 power.
_RAIL_NAME_RE = re.compile(
    r"^(?:V(?:CC|DD|IN|BAT|PP|BUS|CCIO|DDIO|CCA|DDA))?"
    r"(?:[_\-]?\d+(?:\.\d+)?V\d*|[_\-]?\d*V\d+)$",
    re.I,
)
# 以电压记号结尾 (…_5V / …_3V3) 但前缀不是电源轨词 -> 证据冲突, 不硬猜.
_TRAILING_VOLT_RE = re.compile(r"(?:^|[_\-])\d+(?:\.\d+)?V\d*$", re.I)
# EasyEDA 自动命名网 ($1N302 / $13N37726): 名字里没有任何网类证据.
_ANON_NET_RE = re.compile(r"^\$", re.I)


def classify_net_ladder(net: str, known: Iterable[str]) -> str:
    """v2 网类 -> 线宽阶梯类别.

    返回 ``gnd / differential / power / signal / unclassified``.
    三类情况一律记 ``unclassified`` 并计数, 绝不硬猜:
      * 匿名网 (``$1N302``) —— 名字里没有任何网类证据;
      * 名字以电压记号结尾但前缀不是电源轨词 (``HDMI_5V`` / ``DATA_3V3``) ——
        既像电源域又像信号, 证据冲突;
      * 空网名.
    """
    if not net:
        return UNCLASSIFIED
    if _GND_RE.search(net):
        return "gnd"
    if _diff_base(net, known):
        return "differential"
    if _POWER_RE.search(net) or _RAIL_NAME_RE.match(net):
        return "power"
    if _ANON_NET_RE.match(net) or _TRAILING_VOLT_RE.search(net):
        return UNCLASSIFIED
    return "signal"


def ladder_band(category: str) -> Optional[Tuple[float, float]]:
    """Fixed physical width band (mil) for a ladder category; None if not in table."""
    return WIDTH_LADDER_MIL.get(category)


def power_ladder_category(width_mil: float) -> str:
    """Legacy (15 mil fixed threshold) trunk / branch split, kept for comparison.

    v1 used this board's own power-width p75 (self-referential).  The old v2
    used a fixed physical threshold ``POWER_TRUNK_MIN_MIL`` (15 mil).  From
    2026-12-21 the v2 default is role-based (``power_trunk_min_width`` +
    ``POWER_TRUNK_ROLE_FLOOR_MIL``); this helper only reproduces the old
    ``legacy_15mil`` block so both numbers can be listed side by side.
    """
    return "power_trunk" if float(width_mil) >= POWER_TRUNK_MIN_MIL else "power_branch"


def _width_anchor_levels(pairs: Sequence[Tuple[float, float]],
                         tol: float = POWER_TRUNK_ROLE_CLUSTER_TOL
                         ) -> List[Dict[str, float]]:
    """Anchor clustering of (width_mil, length_mil); mirrors learn_author_rules.

    Sorted ascending by width; a width <= anchor*(1+tol) joins the same level.
    Returns levels with ``min_width`` / ``max_width`` / ``length_mil``.
    """
    by_w: Dict[float, float] = {}
    for w, ln in pairs:
        k = round(float(w), 4)
        by_w[k] = by_w.get(k, 0.0) + float(ln)
    levels: List[Dict[str, float]] = []
    anchor: Optional[float] = None
    cur: List[float] = []
    for w in sorted(by_w):
        if anchor is None or w <= anchor * (1.0 + tol) + 1e-12:
            if anchor is None:
                anchor = w
            cur.append(w)
            continue
        levels.append({"min_width": min(cur), "max_width": max(cur),
                       "length_mil": sum(by_w[x] for x in cur)})
        anchor = w
        cur = [w]
    if cur:
        levels.append({"min_width": min(cur), "max_width": max(cur),
                       "length_mil": sum(by_w[x] for x in cur)})
    return levels


def power_trunk_min_width(pairs: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Per-net trunk role lower bound (mil), by the net's own width hierarchy.

    Same definition as benchmarks.learn_author_rules.assign_net_roles:
    cluster widths; trunk level = widest level whose length share >= 0.20;
    if none qualifies, the level with the largest length.  Segments with
    width >= trunk level's min width are the net's trunk role.  Returns None
    when there are no positive-length segments.
    """
    pairs = [(float(w), float(l)) for w, l in pairs if float(l) > 0.0]
    if not pairs:
        return None
    levels = _width_anchor_levels(pairs)
    total = sum(lv["length_mil"] for lv in levels) or 1.0
    trunk: Optional[Dict[str, float]] = None
    for lv in reversed(levels):  # widest first
        if lv["length_mil"] / total >= POWER_TRUNK_ROLE_MIN_SHARE - 1e-12:
            trunk = lv
            break
    if trunk is None:
        trunk = max(levels, key=lambda lv: lv["length_mil"])
    return float(trunk["min_width"])


def length_weighted_band_agreement(
    segments: Sequence[Tuple[float, float]],
    lo: float,
    hi: float,
) -> Dict[str, Any]:
    """Share of *real track length* whose width falls inside ``[lo, hi]``.

    ``segments`` = ``(width_mil, length_mil)`` pairs.  v1 counted segments, so a
    net chopped into many short pieces outweighed one long trunk run; v2 weights
    by true physical length.
    """
    total = sum(float(length) for _w, length in segments)
    inside = sum(float(length) for w, length in segments if lo <= float(w) <= hi)
    return {
        "total_length_mil": round(total, 4),
        "in_band_length_mil": round(inside, 4),
        "rate": round(inside / total, 4) if total > 0 else None,
    }


def is_true_corner(turn_deg: float, tol_deg: float = COLINEAR_POINT_TOL_DEG) -> bool:
    """A vertex is a real corner only if the turn is >= ``tol_deg``.

    A sub-3° vertex is a collinear sampling point on a straight run (SES export
    and the manual dump both emit these), not a corner: v1 counted it, which
    inflated corner density and polluted the 45°/90° compliance denominator.
    """
    return float(turn_deg) >= float(tol_deg)


def true_corner_angles(
    pts: Sequence[Tuple[float, float]],
    tol_deg: float = COLINEAR_POINT_TOL_DEG,
) -> List[Tuple[float, float, float]]:
    """``(turn_deg, len_before, len_after)`` for each *true* corner of a chain."""
    out: List[Tuple[float, float, float]] = []
    for a, n1, n2 in _turn_angles_with_lengths(pts):
        if is_true_corner(a, tol_deg):
            out.append((a, n1, n2))
    return out


def angle_compliance(turns: Sequence[float]) -> Dict[str, Any]:
    """45°/90° compliance over a list of *true* corner turn angles."""
    compliant = 0
    for a in turns:
        dev = min(abs(a - k * ANGLE_STEP_DEG)
                  for k in range(0, int(180 // ANGLE_STEP_DEG) + 1))
        if dev <= ANGLE_TOL_DEG:
            compliant += 1
    return {
        "corner_count": len(turns),
        "compliant_count": compliant,
        "rate": round(compliant / len(turns), 4) if turns else None,
    }



def _power_subcategories(width_metrics: Dict[str, Any]) -> Tuple[float, float]:
    """Derive (trunk_threshold, branch_median) from the *reference* widths."""
    widths = width_metrics.get("power", {}).get("widths", [])
    if not widths:
        return (float("nan"), float("nan"))
    s = sorted(widths)
    k = min(len(s) - 1, int(math.ceil(0.75 * len(s))) - 1)
    return (s[k], statistics.median(s))


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * pct / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


def _dist(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "p10": None, "median": None,
                "p90": None, "max": None, "modal_width": None, "modal_share": None}
    s = sorted(float(v) for v in values)
    counts: Dict[float, int] = {}
    for v in s:
        counts[v] = counts.get(v, 0) + 1
    modal, modal_n = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))
    return {
        "n": len(s),
        "min": round(s[0], 4),
        "p10": round(_percentile(s, CATEGORY_BAND_LO_PCT), 4),
        "median": round(statistics.median(s), 4),
        "p90": round(_percentile(s, CATEGORY_BAND_HI_PCT), 4),
        "max": round(s[-1], 4),
        "modal_width": round(modal, 4),
        "modal_share": round(modal_n / len(s), 4),
    }


# ---------------------------------------------------------------------------
# Extractors (manual copper dump / SES) -> LayoutModel
# ---------------------------------------------------------------------------
def _layer_index_map(num_layers: int) -> Dict[int, int]:
    specs: List[LayerSpec] = build_standard_stackup(num_layers)
    return {spec.easyeda_id: spec.index for spec in specs}


def dump_num_layers(dump_path: str) -> Optional[int]:
    """``copperLayers`` declared by an EasyEDA copper dump, if present."""
    with open(dump_path, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    idx = raw.find("{")
    if idx < 0:
        return None
    d = json.JSONDecoder().raw_decode(raw[idx:])[0]
    for key in ("copperLayers", "layerCount", "numLayers"):
        v = d.get(key)
        if isinstance(v, int) and v > 0:
            return v
    return None


def extract_manual(dump_path: str, num_layers: int,
                   legacy_v1: bool = False) -> LayoutModel:
    """Author manual copper -> LayoutModel.

    ``legacy_v1=True`` keeps the old behaviour of trusting the caller's layer
    count: when the caller passed a 4-layer stackup for a board that actually
    declares 8 copper layers (M4), three copper layers were silently dropped and
    the manual track length came out as 7609.6 mm instead of 12303.8 mm.  v2
    reads ``copperLayers`` from the dump itself and uses it whenever present.
    """
    with open(dump_path, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    idx = raw.find("{")
    if idx < 0:
        raise ValueError(f"No JSON object in {dump_path}")
    d = json.JSONDecoder().raw_decode(raw[idx:])[0]
    if not legacy_v1:
        declared = None
        for key in ("copperLayers", "layerCount", "numLayers"):
            v = d.get(key)
            if isinstance(v, int) and v > 0:
                declared = v
                break
        if declared and declared != num_layers:
            num_layers = declared
    id_map = _layer_index_map(num_layers)
    copper = d.get("copper") or {}

    tracks: List[Trace] = []
    for ln in copper.get("lines") or []:
        lid = ln.get("layer")
        if lid not in id_map:
            continue
        p0 = (float(ln.get("startX", 0.0)), float(ln.get("startY", 0.0)))
        p1 = (float(ln.get("endX", 0.0)), float(ln.get("endY", 0.0)))
        if p0 == p1:
            continue
        tracks.append(Trace(str(ln.get("net") or ""), id_map[lid], (p0, p1),
                            float(ln.get("lineWidth") or 10.0)))
    for arc in copper.get("arcs") or []:
        lid = arc.get("layer")
        if lid not in id_map:
            continue
        p0 = (float(arc.get("startX", 0.0)), float(arc.get("startY", 0.0)))
        p1 = (float(arc.get("endX", 0.0)), float(arc.get("endY", 0.0)))
        if p0 == p1:
            continue
        tracks.append(Trace(str(arc.get("net") or ""), id_map[lid], (p0, p1),
                            float(arc.get("lineWidth") or 10.0), is_arc=True))

    vias: List[Via] = []
    for v in copper.get("vias") or []:
        vias.append(Via(str(v.get("net") or ""), float(v.get("x", 0.0)),
                        float(v.get("y", 0.0)), float(v.get("diameter") or 24.0),
                        0, num_layers - 1))

    pads: List[PadLite] = []
    for comp in d.get("components") or []:
        des = str(comp.get("designator") or "U?")
        for p in comp.get("pads") or []:
            pads.append(PadLite(f"{des}.{p.get('padNumber', '?')}", des,
                                str(p.get("net") or ""), float(p.get("x", 0.0)),
                                float(p.get("y", 0.0))))

    components: Dict[str, Tuple[float, float]] = {}
    for comp in d.get("components") or []:
        des = str(comp.get("designator") or "")
        if des:
            components[des] = (float(comp.get("x", 0.0)), float(comp.get("y", 0.0)))

    return LayoutModel(
        label="author_manual", source_path=os.path.abspath(dump_path),
        tracks=tracks, vias=vias, pads=pads, components=components,
        drc_result=None, drc_include_fixed=True,
    )


def extract_ses(ses_path: Optional[str], board: Any, label: str,
                available: bool = True, reason: Optional[str] = None) -> LayoutModel:
    if not available or not ses_path:
        return LayoutModel(label=label, source_path=str(ses_path or ""),
                           available=False, reason=reason or "file_not_found")
    result, warnings = load_ses(ses_path, board)
    tracks = [Trace(t.net, t.layer, tuple(t.pts), float(t.width)) for t in result.tracks]
    vias = [Via(v.net, float(v.x), float(v.y), float(v.diameter),
                int(v.start_layer), int(v.end_layer)) for v in result.vias]
    pads = [PadLite(p.ref, p.component, p.net, float(p.x), float(p.y)) for p in board.pads]
    components = {c[0]: (float(c[1]), float(c[2])) for c in (board.placement_meta or []) if c}
    model = LayoutModel(
        label=label, source_path=os.path.abspath(ses_path),
        tracks=tracks, vias=vias, pads=pads, components=components,
        warnings=list(warnings), drc_result=result, drc_include_fixed=False,
    )
    return model


# ---------------------------------------------------------------------------
# 6-dimension metric engine -- all pure functions over LayoutModel
# ---------------------------------------------------------------------------
def _neckdown_scan(model: LayoutModel) -> Tuple[int, List[Dict[str, Any]]]:
    """Adjacent same-net/same-layer segment width drop below NECKDOWN_RATIO."""
    by_net_layer: Dict[Tuple[str, int], List[Trace]] = {}
    for t in model.tracks:
        by_net_layer.setdefault((t.net, t.layer), []).append(t)
    necks = 0
    neck_examples: List[Dict[str, Any]] = []
    for (net, _layer), segs in by_net_layer.items():
        if not net or len(segs) < 2:
            continue
        endpoints: Dict[Tuple[float, float], List[Tuple[Trace, float]]] = {}
        for s in segs:
            p0, p1 = s.pts[0], s.pts[-1]
            endpoints.setdefault((round(p0[0], 2), round(p0[1], 2)), []).append((s, s.width))
            endpoints.setdefault((round(p1[0], 2), round(p1[1], 2)), []).append((s, s.width))
        seen = set()
        for pairs in endpoints.values():
            if len(pairs) < 2:
                continue
            for i in range(len(pairs)):
                for j in range(i + 1, len(pairs)):
                    a, b = pairs[i][0], pairs[j][0]
                    if a is b or (id(a), id(b)) in seen:
                        continue
                    seen.add((id(a), id(b)))
                    wa, wb = pairs[i][1], pairs[j][1]
                    if wa <= 0 or wb <= 0:
                        continue
                    if min(wa, wb) / max(wa, wb) < NECKDOWN_RATIO:
                        necks += 1
                        if len(neck_examples) < 12:
                            neck_examples.append({"net": net, "from_mil": round(max(wa, wb), 3),
                                                  "to_mil": round(min(wa, wb), 3)})
    return necks, neck_examples


def width_metrics(model: LayoutModel, known_nets: Iterable[str],
                  reference_bands: Optional[Dict[str, Tuple[float, float]]] = None,
                  legacy_v1: bool = False) -> Dict[str, Any]:
    """Dimension 1.  v2 (default): fixed physical ladder + length weighting.

    ``legacy_v1=True`` reproduces the old 口径 exactly (board-derived p75 trunk
    split, segment-count agreement) so the two can be compared on one input set.
    """
    cats = categorise_nets(known_nets)
    by_cat: Dict[str, List[float]] = {k: [] for k in ("gnd", "differential", "power", "signal")}
    raw_power: List[float] = []
    for t in model.tracks:
        cat = cats.get(t.net, "signal")
        by_cat.setdefault(cat, []).append(float(t.width))
        if cat == "power":
            raw_power.append(float(t.width))

    dist: Dict[str, Any] = {k: _dist(v) for k, v in by_cat.items()}
    dist["power"]["widths"] = list(raw_power)  # internal, stripped before output
    trunk_th, _ = _power_subcategories(dist)
    trunk: List[float] = []
    branch: List[float] = []
    for t in model.tracks:
        if cats.get(t.net, "signal") != "power":
            continue
        w = float(t.width)
        (trunk if w >= trunk_th else branch).append(w)
    dist["power_trunk"] = _dist(trunk)
    dist["power_branch"] = _dist(branch)
    out_order = ["power_trunk", "power_branch", "gnd", "signal", "differential"]

    bands = reference_bands or {}
    agreement: Dict[str, Any] = {}
    overall_hits = overall_total = 0
    for cat in out_order:
        info = dict(dist[cat])
        info.pop("widths", None)
        band = bands.get(cat)
        vals = by_cat.get(cat, [])
        if cat == "power_trunk":
            vals = trunk
        elif cat == "power_branch":
            vals = branch
        if band and vals:
            lo, hi = band
            hits = sum(1 for v in vals if lo <= v <= hi)
            info["author_agreement_rate"] = round(hits / len(vals), 4)
            info["author_band_mil"] = [round(lo, 4), round(hi, 4)]
            overall_hits += hits
            overall_total += len(vals)
        else:
            info["author_agreement_rate"] = None
            info["author_band_mil"] = None
        agreement[cat] = info

    necks, neck_examples = _neckdown_scan(model)
    if legacy_v1:
        return {
            "ruler": RULER_VERSION_V1,
            "categories": agreement,
            "category_order": out_order,
            "author_agreement_overall": (
                round(overall_hits / overall_total, 4) if overall_total else None
            ),
            "author_agreement_weighting": "segment_count",
            "power_stepdown_ratio": (
                round(statistics.median(trunk) / statistics.median(branch), 4)
                if trunk and branch and statistics.median(branch) > 0 else None
            ),
            "power_trunk_threshold_mil": (
                round(trunk_th, 4) if trunk_th == trunk_th else None
            ),
            "power_trunk_rule": "board_power_width_p75",
            "neckdown_count": necks,
            "neckdown_examples": neck_examples,
        }
    return width_metrics_v2(model, known_nets, necks, neck_examples)



def width_metrics_v2(model: LayoutModel, known_nets: Iterable[str],
                     necks: int = 0,
                     neck_examples: Optional[List[Dict[str, Any]]] = None
                     ) -> Dict[str, Any]:
    """v2 线宽口径: 固定物理阶梯 + 真实线长加权 + 未分类网计数.

    电源干线/支线划分 (2026-12-21 起, 智囊 2026-12-20 终审裁决 3): 按网络角色.
    每个电源网自己按线宽锚点聚类, 取「线长占比 >= 0.20 的最宽一档」为干线档,
    宽度 >= 干线档下界且 >= POWER_TRUNK_ROLE_FLOOR_MIL (12 mil) 的段算干线,
    其余算支线. 同一把尺子量我方 / 基线 / 作者参照.
    旧 15 mil 固定阈值口径的数字放在 ``legacy_15mil`` 块里, 供新旧对照.
    """
    known = {n for n in known_nets if n}
    cats = {n: classify_net_ladder(n, known) for n in known}

    # First pass: collect each power net's own (width, length) pairs for the role split.
    power_pairs: Dict[str, List[Tuple[float, float]]] = {}
    for t in model.tracks:
        cat = cats.get(t.net) or (UNCLASSIFIED if not t.net else "signal")
        if cat == "power" and t.net:
            power_pairs.setdefault(t.net, []).append(
                (float(t.width), _segment_length(t.pts)))
    net_trunk_min: Dict[str, Optional[float]] = {
        net: power_trunk_min_width(pairs) for net, pairs in power_pairs.items()
    }

    # (width_mil, length_mil) per ladder category (new role-based rule).
    segs: Dict[str, List[Tuple[float, float]]] = {
        k: [] for k in ("power_trunk", "power_branch", "gnd", "signal",
                        "differential", UNCLASSIFIED)}
    # Same, under the old fixed 15 mil rule (for the side-by-side legacy block).
    segs_legacy: Dict[str, List[Tuple[float, float]]] = {
        k: [] for k in ("power_trunk", "power_branch", "gnd", "signal",
                        "differential", UNCLASSIFIED)}
    unclassified_nets: Dict[str, int] = {}
    for t in model.tracks:
        w = float(t.width)
        ln = _segment_length(t.pts)
        cat = cats.get(t.net) or (UNCLASSIFIED if not t.net else "signal")
        if cat == "power":
            tm = net_trunk_min.get(t.net)
            is_trunk = (tm is not None and w >= tm - 1e-9
                        and w >= POWER_TRUNK_ROLE_FLOOR_MIL - 1e-9)
            cat_new = "power_trunk" if is_trunk else "power_branch"
            cat_old = power_ladder_category(w)
        else:
            cat_new = cat_old = cat
        if cat == UNCLASSIFIED:
            unclassified_nets[t.net or "<empty>"] = \
                unclassified_nets.get(t.net or "<empty>", 0) + 1
        segs.setdefault(cat_new, []).append((w, ln))
        segs_legacy.setdefault(cat_old, []).append((w, ln))

    out_order = ["power_trunk", "power_branch", "gnd", "signal", "differential"]
    agreement: Dict[str, Any] = {}
    overall_in = overall_len = 0.0
    for cat in out_order:
        items = segs.get(cat, [])
        info = _dist([w for w, _l in items])
        band = ladder_band(cat)
        info["ladder_band_mil"] = [band[0], band[1]] if band else None
        info["ipc2221_current_a_range"] = (
            [round(ipc2221_current_a(band[0]), 3), round(ipc2221_current_a(band[1]), 3)]
            if band else None)
        if band and items:
            res = length_weighted_band_agreement(items, band[0], band[1])
            info["author_agreement_rate"] = res["rate"]
            info["agreement_length_mil"] = res["in_band_length_mil"]
            info["measured_length_mil"] = res["total_length_mil"]
            overall_in += res["in_band_length_mil"]
            overall_len += res["total_length_mil"]
        else:
            info["author_agreement_rate"] = None
            info["agreement_length_mil"] = None
            info["measured_length_mil"] = None
        agreement[cat] = info

    # Legacy 15 mil block: same length-weighted agreement under the old fixed rule
    # and the old bands (power_trunk 15-40 / power_branch 6-15).
    legacy_bands = dict(WIDTH_LADDER_MIL)
    legacy_bands["power_trunk"] = (POWER_TRUNK_MIN_MIL, 40.0)
    legacy_bands["power_branch"] = (6.0, POWER_TRUNK_MIN_MIL)
    legacy_agreement: Dict[str, Any] = {}
    legacy_in = legacy_len = 0.0
    for cat in out_order:
        items = segs_legacy.get(cat, [])
        band = legacy_bands.get(cat)
        info = _dist([w for w, _l in items])
        if band and items:
            res = length_weighted_band_agreement(items, band[0], band[1])
            info["author_agreement_rate"] = res["rate"]
            info["agreement_length_mil"] = res["in_band_length_mil"]
            info["measured_length_mil"] = res["total_length_mil"]
            legacy_in += res["in_band_length_mil"]
            legacy_len += res["total_length_mil"]
        else:
            info["author_agreement_rate"] = None
            info["agreement_length_mil"] = None
            info["measured_length_mil"] = None
        legacy_agreement[cat] = info

    trunk_w = [w for w, _l in segs.get("power_trunk", [])]
    branch_w = [w for w, _l in segs.get("power_branch", [])]
    uncl_len = sum(l for _w, l in segs.get(UNCLASSIFIED, []))
    total_len = sum(l for items in segs.values() for _w, l in items)
    return {
        "ruler": RULER_VERSION_V2,
        "categories": agreement,
        "category_order": out_order,
        "author_agreement_overall": (
            round(overall_in / overall_len, 4) if overall_len > 0 else None
        ),
        "author_agreement_weighting": "true_length_mil",
        "power_stepdown_ratio": (
            round(statistics.median(trunk_w) / statistics.median(branch_w), 4)
            if trunk_w and branch_w and statistics.median(branch_w) > 0 else None
        ),
        "power_trunk_threshold_mil": POWER_TRUNK_ROLE_FLOOR_MIL,
        "power_trunk_rule": POWER_TRUNK_ROLE_RULE,
        "power_trunk_role_floor_mil": POWER_TRUNK_ROLE_FLOOR_MIL,
        "power_trunk_role_cluster_tol": POWER_TRUNK_ROLE_CLUSTER_TOL,
        "power_trunk_role_min_share": POWER_TRUNK_ROLE_MIN_SHARE,
        "power_trunk_net_trunk_min_mil": {
            k: (round(v, 4) if v is not None else None)
            for k, v in sorted(net_trunk_min.items())
        },
        "legacy_15mil": {
            "power_trunk_rule": POWER_TRUNK_LEGACY15_RULE,
            "power_trunk_threshold_mil": POWER_TRUNK_MIN_MIL,
            "categories": legacy_agreement,
            "author_agreement_overall": (
                round(legacy_in / legacy_len, 4) if legacy_len > 0 else None
            ),
            "note": "旧 15 mil 固定阈值口径; 仅作新旧对照, 不再参与验收",
        },
        "neckdown_count": necks,
        "neckdown_examples": neck_examples or [],
        "unclassified_net_count": len(unclassified_nets),
        "unclassified_track_count": sum(unclassified_nets.values()),
        "unclassified_length_mil": round(uncl_len, 4),
        "unclassified_length_share": (
            round(uncl_len / total_len, 4) if total_len > 0 else None),
        "unclassified_net_track_counts": dict(
            sorted(unclassified_nets.items(), key=lambda kv: -kv[1])[:40]),
        "unclassified_note": (
            "分不清的网记 unclassified 并计数, 不参与线宽阶梯一致率, 也不硬猜; "
            "含 EasyEDA 匿名网 ($1N302) 与电压后缀歧义网 (HDMI_5V / DATA_3V3)."),
    }


# ---------------------------------------------------------------------------
# 铜皮连通图 (v2 第 4/6/9 条共用): 把走线段 + 过孔 + 焊盘连成同网图
# ---------------------------------------------------------------------------
COPPER_JOIN_TOL_MIL = 0.5      # 端点重合容差
VIA_SPAN_LEN_MIL = 0.0         # 过孔本身不贡献平面长度, 只连接层


def _seg_endpoints(t: Trace) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    return t.pts[0], t.pts[-1]


def _pt_key(x: float, y: float, tol: float = COPPER_JOIN_TOL_MIL) -> Tuple[int, int]:
    return (int(round(x / tol)), int(round(y / tol)))


def build_copper_graph(model: LayoutModel) -> Dict[str, Any]:
    """Per-net graph over track segments, vias and pads (nodes = welded points).

    Node welding uses a 0.5mil lattice so that a SES-exported vertex and a
    manual-dump endpoint at the same place land on one node even when the two
    sources round differently.  Edges carry ``length`` (planar length in mil)
    and ``layers`` so a path can be costed across layers through vias.
    """
    nodes: Dict[str, Dict[Tuple[int, int], Tuple[float, float]]] = {}
    adj: Dict[str, Dict[Tuple[int, int], List[Tuple[Tuple[int, int], float, bool]]]] = {}

    def add_node(net: str, x: float, y: float) -> Tuple[int, int]:
        k = _pt_key(x, y)
        nodes.setdefault(net, {})[k] = (x, y)
        adj.setdefault(net, {}).setdefault(k, [])
        return k

    for t in model.tracks:
        if not t.net or len(t.pts) < 2:
            continue
        for i in range(len(t.pts) - 1):
            x0, y0 = t.pts[i]
            x1, y1 = t.pts[i + 1]
            if math.hypot(x1 - x0, y1 - y0) < 1e-9:
                continue
            a = add_node(t.net, x0, y0)
            b = add_node(t.net, x1, y1)
            length = math.hypot(x1 - x0, y1 - y0)
            adj[t.net][a].append((b, length, False))
            adj[t.net][b].append((a, length, False))

    via_nodes: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for v in model.vias:
        if not v.net:
            continue
        k = add_node(v.net, v.x, v.y)
        via_nodes.setdefault(v.net, []).append((k[0], k[1], int(v.start_layer), int(v.end_layer)))
        # A via joins every track endpoint that touches its barrel on any layer:
        # welding by coordinate is enough because the node key ignores layers.

    pad_nodes: Dict[str, List[Tuple[int, int, str, str]]] = {}
    for p in model.pads:
        if not p.net:
            continue
        k = add_node(p.net, p.x, p.y)
        pad_nodes.setdefault(p.net, []).append((k[0], k[1], p.ref, p.component))

    return {"nodes": nodes, "adj": adj, "vias": via_nodes, "pads": pad_nodes}


def _dijkstra(adj: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], float, bool]]],
              src: Tuple[int, int],
              dst: Optional[Tuple[int, int]] = None,
              ) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], Tuple[int, int]]]:
    """Shortest copper path length from ``src`` (optionally only up to ``dst``)."""
    import heapq
    dist: Dict[Tuple[int, int], float] = {src: 0.0}
    prev: Dict[Tuple[int, int], Tuple[int, int]] = {}
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        if dst is not None and u == dst:
            break
        for w, length, _via in adj.get(u, ()):
            nd = d + length
            if nd < dist.get(w, float("inf")) - 1e-12:
                dist[w] = nd
                prev[w] = u
                heapq.heappush(heap, (nd, w))
    return dist, prev


def path_length_between(graph: Dict[str, Any], net: str,
                        a: Tuple[float, float], b: Tuple[float, float]) -> Optional[float]:
    """Real copper path length (mil) between two points on the same net."""
    adj = graph["adj"].get(net)
    if not adj:
        return None
    ka, kb = _pt_key(*a), _pt_key(*b)
    if ka not in adj or kb not in adj:
        return None
    dist, _prev = _dijkstra(adj, ka, kb)
    return dist.get(kb)


def layer_direction_v2(model: LayoutModel,
                       author_dirs: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """Length-weighted per-layer dominant direction + agreement with the author.

    v1 counted *segments*, so a layer chopped into many short stubs was decided
    by the stubs.  v2 weights by real copper length and additionally reports
    whether each layer's dominant direction matches the author's.
    """
    lens: Dict[int, Dict[str, float]] = {}
    counts: Dict[int, Dict[str, int]] = {}
    for t in model.tracks:
        for i in range(len(t.pts) - 1):
            dx = t.pts[i + 1][0] - t.pts[i][0]
            dy = t.pts[i + 1][1] - t.pts[i][1]
            seg = math.hypot(dx, dy)
            if seg < 1e-9:
                continue
            ang = math.degrees(math.atan2(abs(dy), abs(dx)))
            bucket = ("H" if ang <= LAYER_DIR_TOL_DEG
                      else "V" if ang >= 90.0 - LAYER_DIR_TOL_DEG else "D")
            lens.setdefault(t.layer, {"H": 0.0, "V": 0.0, "D": 0.0})[bucket] += seg
            counts.setdefault(t.layer, {"H": 0, "V": 0, "D": 0})[bucket] += 1
    out: Dict[str, Any] = {}
    cons: List[float] = []
    matches = compared = 0
    for li in sorted(lens):
        d = lens[li]
        dom = "H" if d["H"] >= d["V"] else "V"
        total = d["H"] + d["V"] + d["D"]
        consistency = (d[dom] / total) if total > 0 else 0.0
        cons.append(consistency)
        entry = {
            "dominant": "horizontal" if dom == "H" else "vertical",
            "consistency": round(consistency, 4),
            "length_mil": {k: round(v, 3) for k, v in d.items()},
            "counts": counts[li],
        }
        if author_dirs is not None and li in author_dirs:
            agree = (author_dirs[li] == dom)
            entry["author_dominant"] = ("horizontal" if author_dirs[li] == "H" else "vertical")
            entry["matches_author"] = bool(agree)
            compared += 1
            matches += 1 if agree else 0
        else:
            entry["author_dominant"] = None
            entry["matches_author"] = None
        out[str(li)] = entry
    return {
        "per_layer": out,
        "consistency_mean": round(statistics.fmean(cons), 4) if cons else None,
        "author_layer_agreement_rate": (round(matches / compared, 4) if compared else None),
        "author_layers_compared": compared,
        "weighting": "true_length_mil",
    }


def layer_direction_hv(model: LayoutModel,
                       author_dirs: Optional[Dict[int, str]] = None,
                       num_layers: Optional[int] = None) -> Dict[str, Any]:
    """智囊验收三: 主方向只在 H/V 里取较大者, 45° 段不参与, 只统计内层.

    与 layer_direction_v2 的区别: (a) 斜线 D 段完全不参与, 不进分子也不进分母;
    (b) 只报内层 (顶层和底层不设). 内层取自 num_layers (1..N-2), 未提供时
    从模型实际出现的层号推断 (去掉最小/最大层).
    """
    lens: Dict[int, Dict[str, float]] = {}
    counts: Dict[int, Dict[str, int]] = {}
    for t in model.tracks:
        for i in range(len(t.pts) - 1):
            dx = t.pts[i + 1][0] - t.pts[i][0]
            dy = t.pts[i + 1][1] - t.pts[i][1]
            seg = math.hypot(dx, dy)
            if seg < 1e-9:
                continue
            ang = math.degrees(math.atan2(abs(dy), abs(dx)))
            if ang <= LAYER_DIR_TOL_DEG:
                bucket = "H"
            elif ang >= 90.0 - LAYER_DIR_TOL_DEG:
                bucket = "V"
            else:
                continue  # 45° 段不参与
            lens.setdefault(t.layer, {"H": 0.0, "V": 0.0})[bucket] += seg
            counts.setdefault(t.layer, {"H": 0, "V": 0})[bucket] += 1

    if num_layers and num_layers >= 3:
        inner = list(range(1, num_layers - 1))
    else:
        present = sorted(lens)
        inner = present[1:-1] if len(present) > 2 else []

    out: Dict[str, Any] = {}
    cons: List[float] = []
    matches = compared = 0
    for li in inner:
        d = lens.get(li)
        if not d or (d["H"] + d["V"]) <= 0:
            continue
        dom = "H" if d["H"] >= d["V"] else "V"
        total = d["H"] + d["V"]
        consistency = d[dom] / total
        cons.append(consistency)
        entry = {
            "dominant": "horizontal" if dom == "H" else "vertical",
            "consistency": round(consistency, 4),
            "length_mil": {"H": round(d["H"], 3), "V": round(d["V"], 3)},
            "counts": counts.get(li, {"H": 0, "V": 0}),
        }
        if author_dirs is not None and li in author_dirs:
            agree = (author_dirs[li] == dom)
            entry["author_dominant"] = (
                "horizontal" if author_dirs[li] == "H" else "vertical")
            entry["matches_author"] = bool(agree)
            compared += 1
            matches += 1 if agree else 0
        else:
            entry["author_dominant"] = None
            entry["matches_author"] = None
        out[str(li)] = entry
    return {
        "per_layer": out,
        "consistency_mean": round(statistics.fmean(cons), 4) if cons else None,
        "author_layer_agreement_rate": (round(matches / compared, 4) if compared else None),
        "author_layers_matched": matches,
        "author_layers_compared": compared,
        "weighting": "true_length_mil_hv_only",
        "inner_layers_only": True,
    }


def detour_ratios_v2(model: LayoutModel, graph: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Per-connection detour: pad-to-pad real copper path (tracks + vias) / straight line.

    v1 measured each TrackSeg against its own two endpoints, so a 2-point
    straight segment is exactly 1.0 and the number had no discriminating power.
    """
    g = graph or build_copper_graph(model)
    ratios: List[float] = []
    per_net: Dict[str, List[float]] = {}
    for net, pad_list in g["pads"].items():
        if len(pad_list) < 2:
            continue
        adj = g["adj"].get(net)
        if not adj:
            continue
        # For each pad, compare to its nearest other pad on the same net.
        for (kx, ky, _ref, _comp) in pad_list:
            src = (kx, ky)
            if src not in adj:
                continue
            dist, _prev = _dijkstra(adj, src)
            best_ratio = None
            for (ox, oy, _r2, _c2) in pad_list:
                if (ox, oy) == src:
                    continue
                d = dist.get((ox, oy))
                if d is None:
                    continue
                straight = math.hypot(ox - kx, oy - ky) * COPPER_JOIN_TOL_MIL
                if straight < 1e-6:
                    continue
                r = max(1.0, d / straight)
                if best_ratio is None or r < best_ratio:
                    best_ratio = r
            if best_ratio is not None:
                ratios.append(best_ratio)
                per_net.setdefault(net, []).append(best_ratio)
    return {
        "connection_count": len(ratios),
        "detour_ratio_median": round(statistics.median(ratios), 4) if ratios else None,
        "detour_ratio_p90": (round(_percentile(sorted(ratios), 90.0), 4) if ratios else None),
        "detour_ratio_max": round(max(ratios), 4) if ratios else None,
        "detour_gt_threshold_share": (
            round(sum(1 for r in ratios if r > DETOUR_FLAG) / len(ratios), 4)
            if ratios else None),
        "definition": "pad-to-pad real copper path (tracks+vias) / straight-line distance",
    }


def bundle_metrics_v2(model: LayoutModel, known_nets: Iterable[str]) -> Dict[str, Any]:
    """Bundle spacing CV over spatially-near, same-layer, same-group neighbours.

    v1 took the next 40 entries in list order as "neighbours" and measured the
    distance to the *infinite* line of the reference segment without checking
    projection overlap, so the number was mostly noise.  v2 requires:
      * same layer, same bus group (differential P/N excluded),
      * angle within 12°,
      * >= 50% projection overlap along the reference segment,
      * neighbours found by spatial grid, not list order.
    """
    known = {n for n in known_nets if n}
    groups: Dict[str, List[Trace]] = {}
    for t in model.tracks:
        key = _bus_key_v2(t.net, known)
        if key:
            groups.setdefault(key, []).append(t)
    cell = 60.0
    cvs: List[float] = []
    scores: List[float] = []
    pair_count = 0
    used_groups = 0
    for key, segs in groups.items():
        if len({s.net for s in segs}) < 3:
            continue
        used_groups += 1
        by_layer: Dict[int, List[Trace]] = {}
        for s in segs:
            if s.is_arc or len(s.pts) < 2:
                continue
            by_layer.setdefault(s.layer, []).append(s)
        for layer, ls in by_layer.items():
            nearest_gaps: List[float] = []
            grid: Dict[Tuple[int, int], List[Trace]] = {}
            for s in ls:
                for j in range(len(s.pts) - 1):
                    for c in _raster_cells(s.pts[j], s.pts[j + 1], cell):
                        grid.setdefault(c, []).append(s)
            for a in ls:
                ax, ay = a.pts[0]
                bx, by = a.pts[-1]
                la = math.hypot(bx - ax, by - ay)
                if la < 1e-6:
                    continue
                ux, uy = (bx - ax) / la, (by - ay) / la
                aa = math.degrees(math.atan2(by - ay, bx - ax)) % 180.0
                cands = set()
                for j in range(len(a.pts) - 1):
                    for c in _raster_cells(a.pts[j], a.pts[j + 1], cell):
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                for s in grid.get((c[0] + dx, c[1] + dy), ()):
                                    if s is not a:
                                        cands.add(id(s))
                gaps: List[float] = []
                for sid in cands:
                    b = next(s for s in ls if id(s) == sid)
                    cx, cy = b.pts[0]
                    dx2, dy2 = b.pts[-1]
                    lb = math.hypot(dx2 - cx, dy2 - cy)
                    if lb < 1e-6:
                        continue
                    ab = math.degrees(math.atan2(dy2 - cy, dx2 - cx)) % 180.0
                    diff = min(abs(ab - aa), 180.0 - abs(ab - aa))
                    if diff > 12.0:
                        continue
                    # Projection overlap of b onto a's axis.
                    p0 = (cx - ax) * ux + (cy - ay) * uy
                    p1 = (dx2 - ax) * ux + (dy2 - ay) * uy
                    lo, hi = min(p0, p1), max(p0, p1)
                    overlap = max(0.0, min(hi, la) - max(lo, 0.0))
                    if overlap / la < BUNDLE_OVERLAP_MIN:
                        continue
                    # Perpendicular gap measured at the overlap midpoint.
                    mid = (max(lo, 0.0) + min(hi, la)) / 2.0
                    mxp, myp = ax + ux * mid, ay + uy * mid
                    tpar = ((mxp - cx) * (dx2 - cx) + (myp - cy) * (dy2 - cy)) / (lb * lb)
                    qx, qy = cx + tpar * (dx2 - cx), cy + tpar * (dy2 - cy)
                    gaps.append(math.hypot(mxp - qx, myp - qy))
                    pair_count += 1
                if gaps:
                    # Spacing uniformity is a property of *adjacent* lanes: only
                    # the nearest neighbour's gap says anything about the pitch,
                    # so each reference contributes its nearest gap once.
                    nearest_gaps.append(min(gaps))
            if len(nearest_gaps) >= 3:
                mean = statistics.fmean(nearest_gaps)
                if mean > 1e-6:
                    cv = statistics.pstdev(nearest_gaps) / mean
                    cvs.append(cv)
                    scores.append(1.0 - min(cv, 1.0))
    return {
        "bundle_groups": used_groups,
        "bundle_pair_count": pair_count,
        "bundle_spacing_cv": round(statistics.fmean(cvs), 4) if cvs else None,
        "bundle_parallelism_score": round(statistics.fmean(scores), 4) if scores else None,
        "rule": {
            "overlap_min": BUNDLE_OVERLAP_MIN,
            "angle_tol_deg": 12.0,
            "neighbour_search": "spatial_grid",
            "diff_pairs_excluded": True,
        },
    }


def _length_excluding_fanout(pts: Sequence[Tuple[float, float]],
                             centres: Sequence[Tuple[float, float]],
                             excl_mil: float) -> float:
    """Polyline length with the parts within ``excl_mil`` of any centre removed.

    智囊四.4: 焊盘或过孔 1 mm 以内的扇出段不计.  We clip each segment by the
    union of intervals where it lies within the exclusion radius of a centre.
    """
    r = excl_mil
    kept = 0.0
    for p0, p1 in zip(pts, pts[1:]):
        vx, vy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(vx, vy)
        if L < 1e-9:
            continue
        ux, uy = vx / L, vy / L
        intervals: List[Tuple[float, float]] = []
        for cx, cy in centres:
            wx, wy = cx - p0[0], cy - p0[1]
            along = wx * ux + wy * uy
            perp2 = wx * wx + wy * wy - along * along
            if perp2 >= r * r:
                continue
            half = math.sqrt(r * r - perp2) / L
            t0 = max(0.0, along / L - half)
            t1 = min(1.0, along / L + half)
            if t1 > t0:
                intervals.append((t0, t1))
        intervals.sort()
        covered = 0.0
        cur_lo = cur_hi = -1.0
        for lo, hi in intervals:
            if lo > cur_hi:
                if cur_hi >= 0:
                    covered += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
            else:
                cur_hi = max(cur_hi, hi)
        if cur_hi >= 0:
            covered += cur_hi - cur_lo
        kept += L * (1.0 - min(covered, 1.0))
    return kept


def bundle_same_layer_share(model: LayoutModel,
                            known_nets: Iterable[str]) -> Dict[str, Any]:
    """智囊四.4: 总线组内同层成员占比.

    组 = 算 CV 的同一套总线组 (``_bus_key_v2``), 只算 >= 3 根网络的组.
    组主层 = 组内总线长最多的层.  每根网络值 = 它在主层上的线长 / 本网络总线长,
    焊盘或过孔 1 mm 以内的扇出段不计.  组值按网络线长加权, 板值再按组线长加权.
    """
    known = {n for n in known_nets if n}
    centres: Dict[str, List[Tuple[float, float]]] = {}
    for p in model.pads:
        if p.net:
            centres.setdefault(p.net, []).append((p.x, p.y))
    for v in model.vias:
        if v.net:
            centres.setdefault(v.net, []).append((v.x, v.y))

    groups: Dict[str, List[Trace]] = {}
    for t in model.tracks:
        key = _bus_key_v2(t.net, known)
        if key:
            groups.setdefault(key, []).append(t)

    per_group: Dict[str, Any] = {}
    board_num = board_den = 0.0
    for key, segs in groups.items():
        nets = {s.net for s in segs}
        if len(nets) < 3:
            continue
        net_total: Dict[str, float] = {}
        net_layer: Dict[str, Dict[int, float]] = {}
        for s in segs:
            if s.is_arc or len(s.pts) < 2:
                continue
            L = _length_excluding_fanout(s.pts, centres.get(s.net, []),
                                         SAME_LAYER_FANOUT_EXCL_MIL)
            if L <= 0:
                continue
            net_total[s.net] = net_total.get(s.net, 0.0) + L
            ld = net_layer.setdefault(s.net, {})
            ld[s.layer] = ld.get(s.layer, 0.0) + L
        if not net_total:
            continue
        layer_sum: Dict[int, float] = {}
        for net, ld in net_layer.items():
            for li, v in ld.items():
                layer_sum[li] = layer_sum.get(li, 0.0) + v
        main_layer = max(sorted(layer_sum), key=lambda li: layer_sum[li])
        num = den = 0.0
        per_net: Dict[str, Any] = {}
        for net in sorted(net_total):
            total = net_total[net]
            main_len = net_layer.get(net, {}).get(main_layer, 0.0)
            share = main_len / total if total > 0 else 0.0
            per_net[net] = {
                "share": round(share, 4),
                "length_mil": round(total, 3),
                "main_layer_length_mil": round(main_len, 3),
            }
            num += share * total
            den += total
        group_share = num / den if den > 0 else None
        per_group[key] = {
            "main_layer": main_layer,
            "member_nets": sorted(nets),
            "share": round(group_share, 4) if group_share is not None else None,
            "total_length_mil": round(den, 3),
            "per_net": per_net,
        }
        if group_share is not None:
            board_num += group_share * den
            board_den += den
    return {
        "same_layer_member_share": (round(board_num / board_den, 4)
                                    if board_den > 0 else None),
        "per_group": per_group,
        "groups_measured": len(per_group),
        "rule": {
            "min_nets": 3,
            "main_layer": "max total bus length within group",
            "fanout_exclusion_mm": SAME_LAYER_FANOUT_EXCL_MM,
            "weighting": "net_length_then_group_length",
            "diff_pairs_excluded": True,
        },
    }


def decap_loop_metrics_v2(model: LayoutModel, graph: Optional[Dict[str, Any]] = None,
                          plane_nets: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Real copper loop length: capacitor pad -> chip pin (or nearest same-net via).

    v1 used the straight-line pad-to-pad distance from the placement, which is
    layout data: all three columns were necessarily identical and routing could
    not move the number at all.
    """
    g = graph or build_copper_graph(model)
    planes = {n for n in (plane_nets or []) if n}
    cap_pads: Dict[str, List[PadLite]] = {}
    chip_pads: Dict[str, List[PadLite]] = {}
    for p in model.pads:
        if not p.net:
            continue
        c = p.component.upper()
        if c.startswith("C"):
            cap_pads.setdefault(p.net, []).append(p)
        elif c.startswith("U") or c.startswith("Q"):
            chip_pads.setdefault(p.net, []).append(p)
    loops: List[float] = []
    chip_loops: List[float] = []
    via_loops: List[float] = []
    via_terminated = 0
    for net, cps in cap_pads.items():
        adj = g["adj"].get(net)
        if not adj:
            continue
        vias = g["vias"].get(net, [])
        for cp in cps:
            src = _pt_key(cp.x, cp.y)
            if src not in adj:
                continue
            dist, _prev = _dijkstra(adj, src)
            if net in planes and vias:
                best = None
                for (vx, vy, _s, _e) in vias:
                    d = dist.get((vx, vy))
                    if d is not None and (best is None or d < best):
                        best = d
                if best is not None:
                    loops.append(best * MIL_TO_MM)
                    via_loops.append(best * MIL_TO_MM)
                    via_terminated += 1
                    continue
            cands = chip_pads.get(net, [])
            best = None
            for q in cands:
                d = dist.get(_pt_key(q.x, q.y))
                if d is not None and (best is None or d < best):
                    best = d
            if best is not None:
                loops.append(best * MIL_TO_MM)
                chip_loops.append(best * MIL_TO_MM)
    return {
        "decap_loop_length_mm_median": round(statistics.median(loops), 4) if loops else None,
        "decap_loop_length_mm_max": round(max(loops), 4) if loops else None,
        "decap_pairs_measured": len(loops),
        # 拆开两类终点, 否则三方中位数比的是不同样本 (手工模型里平面网常没有可达过孔).
        "chip_terminated_median_mm": (
            round(statistics.median(chip_loops), 4) if chip_loops else None),
        "chip_terminated_count": len(chip_loops),
        "via_terminated_median_mm": (
            round(statistics.median(via_loops), 4) if via_loops else None),
        "decap_via_terminated_count": via_terminated,
        # 智囊验收四.1: 两类占比, 分母 = decap_pairs_measured, 分子 = 现有两个 count.
        "chip_terminated_share": (
            round(len(chip_loops) / len(loops), 4) if loops else None),
        "via_terminated_share": (
            round(via_terminated / len(loops), 4) if loops else None),
        "definition": "real copper path (tracks+vias); plane nets stop at nearest same-net via",
    }


# ---------------------------------------------------------------------------
# decap_direct_v3 (智囊 2026-12-19 02:05 B2 重判, 第五节)
# ---------------------------------------------------------------------------
def _ground_net(net: str, known: Iterable[str]) -> bool:
    """Same ground test as decap_loop_v2 (categorise_nets -> gnd)."""
    return bool(net) and categorise_nets([net]).get(net) == "gnd"


def _decap_terminals(model: LayoutModel, plane_nets: Iterable[str],
                     known: Iterable[str]) -> List[Tuple[str, str, PadLite]]:
    """Return (component_ref, net, pad) for each decap's non-ground terminal.

    A decoupling capacitor is any component whose designator starts with 'C'.
    Its non-ground terminal is the pad whose net is not a ground net.  Nets on
    a pour plane are excluded from the v3 population (they were pad-side vias
    placed by plane_aware before routing, so routing cannot move the number).
    Both author and ours use this identical classification.
    """
    planes = {n for n in (plane_nets or []) if n}
    caps: Dict[str, List[PadLite]] = {}
    for p in model.pads:
        if p.component.upper().startswith("C"):
            caps.setdefault(p.component, []).append(p)
    out: List[Tuple[str, str, PadLite]] = []
    for comp, pads in caps.items():
        for p in pads:
            if not p.net or _ground_net(p.net, known):
                continue
            if p.net in planes:
                continue
            out.append((comp, p.net, p))
    return out


def _build_via_aware_graph(model: LayoutModel) -> Dict[str, Any]:
    """Like build_copper_graph, but add explicit via edges flagged ``via=True``.

    Track segments carry zero-length-free planar edges (``via=False``).  A via
    contributes two zero-length edges at its coordinate (one per layer side),
    marked ``via=True``; a shortest path that needs to switch layers must cross
    such an edge, which is how v3 rejects via-terminated decaps.
    """
    g = build_copper_graph(model)
    for net, vias in g.get("vias", {}).items():
        for vx, vy, _s, _e in vias:
            k = _pt_key(vx, vy)
            # via node already exists in adj; mark any path entering this
            # node as via-bearing by recording via node keys per net.
            g.setdefault("via_nodes", {}).setdefault(net, set()).add(k)
    return g


def _dijkstra_no_via(adj: Dict[Any, List[Tuple[Any, float, bool]]],
                     src: Any, via_nodes: set) -> Dict[Any, float]:
    """Shortest track-only path that never enters a via node."""
    import heapq
    dist: Dict[Any, float] = {src: 0.0}
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        for w, length, _is_via in adj.get(u, ()):
            if w in via_nodes:
                continue
            nd = d + length
            if nd < dist.get(w, float("inf")) - 1e-12:
                dist[w] = nd
                heapq.heappush(heap, (nd, w))
    return dist


def decap_direct_v3(model: LayoutModel, graph: Optional[Dict[str, Any]] = None,
                    plane_nets: Optional[Iterable[str]] = None,
                    known_nets: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """新口径去耦直连 (智囊 B2 重判): 只看非铺铜网上的去耦电容。

    population = 去耦电容非地端网络不是铺铜网的那些 (未连通/未布通也计入分母)。
    qualified  = 该焊盘经走线通到同网络芯片电源脚, 中间不过孔、不过铺铜,
                 且路径长度 <= DECAP_DIRECT_L_MM。
    """
    known = list(known_nets) if known_nets is not None else [p.net for p in model.pads]
    g = graph or _build_via_aware_graph(model)
    terminals = _decap_terminals(model, plane_nets or (), known)
    via_nodes = g.get("via_nodes", {})
    adj_all = g.get("adj", {})

    details: List[Dict[str, Any]] = []
    qualified_lengths: List[float] = []
    all_cap_count = sum(1 for p in model.pads if p.component.upper().startswith("C"))
    plane_terminated = 0

    for comp, net, pad in terminals:
        src = _pt_key(pad.x, pad.y)
        adj = adj_all.get(net, {})
        rec: Dict[str, Any] = {
            "ref": pad.ref, "component": comp, "net": net,
            "status": "unconnected", "path_length_mm": None,
        }
        if src not in adj:
            details.append(rec)
            continue
        vias_here = via_nodes.get(net, set())
        chips = [q for q in model.pads
                 if (q.component.upper().startswith("U") or
                     q.component.upper().startswith("Q")) and q.net == net]
        if not chips:
            rec["status"] = "no_pin"
            details.append(rec)
            continue
        # A via-free (track-only) path to a same-net chip pin is required.
        # _dijkstra_no_via never enters a via node, so a found path is by
        # construction free of vias and pours (plane nets are excluded above).
        dist_nv = _dijkstra_no_via(adj, src, vias_here)
        ds = [dist_nv[_pt_key(q.x, q.y)] for q in chips
              if _pt_key(q.x, q.y) in dist_nv]
        if ds:
            length_mm = min(ds) * MIL_TO_MM
            if length_mm <= DECAP_DIRECT_L_MM:
                rec["status"] = "qualified"
            else:
                rec["status"] = "too_long"
            rec["path_length_mm"] = round(length_mm, 4)
            if rec["status"] == "qualified":
                qualified_lengths.append(length_mm)
        else:
            # No via-free path: distinguish via-blocked from simply unwired.
            dist_all, _prev = _dijkstra(adj, src)
            if any(_pt_key(q.x, q.y) in dist_all for q in chips):
                rec["status"] = "via"
            else:
                rec["status"] = "unconnected"
        details.append(rec)

    population = len(terminals)
    qualified = len(qualified_lengths)
    return {
        "population": population,
        "qualified": qualified,
        "share": round(qualified / population, 4) if population else None,
        "threshold_l_mm": DECAP_DIRECT_L_MM,
        "median_qualified_path_mm": (
            round(statistics.median(qualified_lengths), 4) if qualified_lengths else None),
        "details": details,
    }


def decap_plane_or_direct_share(model: LayoutModel,
                                plane_nets: Optional[Iterable[str]] = None,
                                known_nets: Optional[Iterable[str]] = None,
                                graph: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """只报告、不判: (b) 同口径占比, 分母 = 全部去耦电容。

    铺铜直连和焊盘旁打孔都算平面端接; 分子 = 到芯片脚的那些只数。
    """
    known = list(known_nets) if known_nets is not None else [p.net for p in model.pads]
    g = graph or _build_via_aware_graph(model)
    adj_all = g.get("adj", {})
    caps: Dict[str, List[PadLite]] = {}
    for p in model.pads:
        if p.component.upper().startswith("C"):
            caps.setdefault(p.component, []).append(p)
    total = len(caps)
    reached = 0
    for comp, pads in caps.items():
        for p in pads:
            if not p.net or _ground_net(p.net, known):
                continue
            src = _pt_key(p.x, p.y)
            adj = adj_all.get(p.net, {})
            if src not in adj:
                continue
            chips = [q for q in model.pads
                     if (q.component.upper().startswith("U") or
                         q.component.upper().startswith("Q")) and q.net == p.net]
            dist, _prev = _dijkstra(adj, src)
            if any(_pt_key(q.x, q.y) in dist for q in chips):
                reached += 1
                break
    return {
        "share": round(reached / total, 4) if total else None,
        "denominator": total,
        "numerator": reached,
    }


def dedup_vias(model: LayoutModel) -> Dict[str, Any]:
    """Split vias into unique ones and coincident duplicates.

    Removing coincident vias (what human_clean does) lowers the via count but is
    invisible in a picture, so v2 reports the de-duplicated count separately and
    excludes the removed ones from the row-regularity score.
    """
    seen: Dict[Tuple[str, int, int], Via] = {}
    unique: List[Via] = []
    duplicates: List[Via] = []
    for v in model.vias:
        k = (v.net, int(round(v.x / 1.0)), int(round(v.y / 1.0)))
        if k in seen:
            duplicates.append(v)
        else:
            seen[k] = v
            unique.append(v)
    return {"unique": unique, "duplicates": duplicates}


def via_row_regularity_v2(model: LayoutModel) -> Dict[str, Any]:
    """Row regularity from *true adjacency* over de-duplicated vias.

    v1 required >= 3 vias within 60 mil of a single pad, which almost never
    fired.  v2 builds via clusters by real spatial adjacency (chained nearest
    neighbours within a pitch window) and scores each cluster's collinearity and
    pitch uniformity.
    """
    dedup = dedup_vias(model)
    vias = dedup["unique"]
    if len(vias) < 3:
        return {"pad_near_regular_row_groups": 0,
                "pad_near_row_regularity_score": None,
                "via_duplicate_count": len(dedup["duplicates"]),
                "via_unique_count": len(vias),
                "row_clusters": 0}
    cell = VIA_ROW_PITCH_MIL * 3.0
    grid: Dict[Tuple[int, int], List[int]] = {}
    for i, v in enumerate(vias):
        grid.setdefault(_grid_key(v.x, v.y, cell), []).append(i)
    parent = list(range(len(vias)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, v in enumerate(vias):
        gx, gy = _grid_key(v.x, v.y, cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((gx + dx, gy + dy), ()):
                    if j <= i:
                        continue
                    w = vias[j]
                    if math.hypot(w.x - v.x, w.y - v.y) <= VIA_ROW_PITCH_MIL:
                        ra, rb = find(i), find(j)
                        if ra != rb:
                            parent[ra] = rb
    clusters: Dict[int, List[Via]] = {}
    for i, v in enumerate(vias):
        clusters.setdefault(find(i), []).append(v)
    regularities: List[float] = []
    rows = 0
    for vs in clusters.values():
        if len(vs) < 3:
            continue
        rows += 1
        coll, cv = _collinearity([(v.x, v.y) for v in vs])
        regularities.append(0.5 * coll + 0.5 * (1.0 - min(cv, 1.0)))
    return {
        "pad_near_regular_row_groups": rows,
        "pad_near_row_regularity_score": (
            round(statistics.fmean(regularities), 4) if regularities else None),
        "via_duplicate_count": len(dedup["duplicates"]),
        "via_unique_count": len(vias),
        "row_clusters": len(clusters),
        "rule": "union-find over vias within %.1f mil; collinearity + pitch CV" % VIA_ROW_PITCH_MIL,
    }


def _raster_cells(p0: Tuple[float, float], p1: Tuple[float, float],
                  cell: float) -> List[Tuple[int, int]]:
    """Every grid cell a segment passes through (so long segments are findable)."""
    x0, y0 = p0
    x1, y1 = p1
    n = max(1, int(math.hypot(x1 - x0, y1 - y0) / cell) + 1)
    cells = set()
    for i in range(n + 1):
        f = i / n
        cells.add((int((x0 + (x1 - x0) * f) // cell), int((y0 + (y1 - y0) * f) // cell)))
    return sorted(cells)


def t_branch_count_v2(model: LayoutModel) -> Dict[str, Any]:
    """T-branch count without the v1 ``// 2`` halving, plus T-node awareness.

    A T junction is asymmetric (the trunk's own endpoint never lies inside the
    branch segment), so halving the raw count under-reported by 2x.  v2 counts
    each branch *endpoint* that lands on another same-net segment's interior,
    once.  Candidates are found by rasterising every segment into grid cells,
    because a long trunk's endpoints can sit many cells away from the junction.
    """
    cell = 50.0
    segs: List[Trace] = [t for t in model.tracks if t.net and len(t.pts) >= 2]
    seg_grid: Dict[Tuple[str, Tuple[int, int]], List[int]] = {}
    for i, t in enumerate(segs):
        for j in range(len(t.pts) - 1):
            for c in _raster_cells(t.pts[j], t.pts[j + 1], cell):
                seg_grid.setdefault((t.net, c), []).append(i)
    branches = 0
    t_nodes: List[Tuple[str, Tuple[int, int]]] = []
    for i, t in enumerate(segs):
        if len(t.pts) != 2:
            continue
        for end in (t.pts[0], t.pts[-1]):
            gx, gy = _grid_key(end[0], end[1], cell)
            found = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for idx in seg_grid.get((t.net, (gx + dx, gy + dy)), ()):
                        if idx == i:
                            continue
                        other = segs[idx]
                        for j in range(len(other.pts) - 1):
                            ax, ay = other.pts[j]
                            bx, by = other.pts[j + 1]
                            L2 = (bx - ax) ** 2 + (by - ay) ** 2
                            if L2 < 1e-9:
                                continue
                            frac = ((end[0] - ax) * (bx - ax) + (end[1] - ay) * (by - ay)) / L2
                            if 0.05 < frac < 0.95:
                                px = ax + frac * (bx - ax)
                                py = ay + frac * (by - ay)
                                if math.hypot(px - end[0], py - end[1]) <= TOUCH_TOL_MIL:
                                    found = True
                                    t_nodes.append((t.net, _pt_key(end[0], end[1])))
                                    break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                branches += 1
                break
    return {
        "t_branch_count": branches,
        "t_branch_count_v1_halved": branches // 2,
        "t_node_count": len({(n, k) for n, k in t_nodes}),
    }


def stub_count_v2(model: LayoutModel, graph: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stub count that does not flag a T-node endpoint as dangling.

    v1's stub test only asked "does this endpoint touch a pad / via / another
    endpoint", so the branch endpoint sitting in the interior of a trunk segment
    looked dead.  v2 also treats a point lying on another same-net segment's
    interior as connected.
    """
    tol = TOUCH_TOL_MIL
    cell = 50.0
    segs = [t for t in model.tracks if t.net and len(t.pts) >= 2]
    endpoint_grid: Dict[Tuple[str, Tuple[int, int]], List[Tuple[float, float, int]]] = {}
    pad_grid: Dict[Tuple[str, Tuple[int, int]], List[PadLite]] = {}
    via_grid: Dict[Tuple[str, Tuple[int, int]], List[Via]] = {}
    seg_grid: Dict[Tuple[str, Tuple[int, int]], List[int]] = {}
    for i, t in enumerate(segs):
        for p in (t.pts[0], t.pts[-1]):
            endpoint_grid.setdefault((t.net, _grid_key(p[0], p[1], cell)), []).append((p[0], p[1], i))
        for p in t.pts:
            seg_grid.setdefault((t.net, _grid_key(p[0], p[1], cell)), []).append(i)
    for p in model.pads:
        if p.net:
            pad_grid.setdefault((p.net, _grid_key(p.x, p.y, cell)), []).append(p)
    for v in model.vias:
        if v.net:
            via_grid.setdefault((v.net, _grid_key(v.x, v.y, cell)), []).append(v)

    def on_other_segment(net: str, x: float, y: float, self_idx: int) -> bool:
        gx, gy = _grid_key(x, y, cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for idx in seg_grid.get((net, (gx + dx, gy + dy)), ()):
                    if idx == self_idx:
                        continue
                    other = segs[idx]
                    for j in range(len(other.pts) - 1):
                        ax, ay = other.pts[j]
                        bx, by = other.pts[j + 1]
                        L2 = (bx - ax) ** 2 + (by - ay) ** 2
                        if L2 < 1e-9:
                            continue
                        frac = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2
                        if 0.0 <= frac <= 1.0:
                            px, py = ax + frac * (bx - ax), ay + frac * (by - ay)
                            if math.hypot(px - x, py - y) <= tol:
                                return True
        return False

    def touches(net: str, x: float, y: float, self_idx: int) -> bool:
        gx, gy = _grid_key(x, y, cell)
        for pp in pad_grid.get((net, (gx, gy)), ()):
            if math.hypot(pp.x - x, pp.y - y) <= tol:
                return True
        for vv in via_grid.get((net, (gx, gy)), ()):
            if math.hypot(vv.x - x, vv.y - y) <= tol:
                return True
        for ex, ey, idx in endpoint_grid.get((net, (gx, gy)), ()):
            if idx != self_idx and math.hypot(ex - x, ey - y) <= tol:
                return True
        return on_other_segment(net, x, y, self_idx)

    stubs = 0
    for i, t in enumerate(segs):
        p0, p1 = t.pts[0], t.pts[-1]
        dead0 = not touches(t.net, p0[0], p0[1], i)
        dead1 = not touches(t.net, p1[0], p1[1], i)
        if (dead0 ^ dead1) and _segment_length(t.pts) <= STUB_MAX_LEN_MIL:
            stubs += 1
    return {"stub_count": stubs,
            "note": "T-node endpoints count as connected (not dangling)"}


def projection_overlap(a: Sequence[Tuple[float, float]],
                       b: Sequence[Tuple[float, float]]) -> Tuple[float, float, float]:
    """``(overlap_len, a_len, mid_perp_gap)`` for two 2-point segments.

    ``mid_perp_gap`` is the perpendicular spacing measured at the middle of the
    overlap interval, which is what a coupled pair actually looks like; v1 used
    segment midpoints, so a long segment whose midpoint sits far away looked
    uncoupled.
    """
    ax, ay = a[0]
    bx, by = a[-1]
    cx, cy = b[0]
    dx, dy = b[-1]
    la = math.hypot(bx - ax, by - ay)
    lb = math.hypot(dx - cx, dy - cy)
    if la < 1e-9 or lb < 1e-9:
        return (0.0, la, float("nan"))
    ux, uy = (bx - ax) / la, (by - ay) / la
    p0 = (cx - ax) * ux + (cy - ay) * uy
    p1 = (dx - ax) * ux + (dy - ay) * uy
    lo, hi = min(p0, p1), max(p0, p1)
    overlap = max(0.0, min(hi, la) - max(lo, 0.0))
    if overlap <= 0.0:
        return (0.0, la, float("nan"))
    mid = (max(lo, 0.0) + min(hi, la)) / 2.0
    mx, my = ax + ux * mid, ay + uy * mid
    tpar = ((mx - cx) * (dx - cx) + (my - cy) * (dy - cy)) / (lb * lb)
    qx, qy = cx + tpar * (dx - cx), cy + tpar * (dy - cy)
    return (overlap, la, math.hypot(mx - qx, my - qy))


def _is_fanout_stub(model: LayoutModel, net: str, seg: Trace,
                    graph: Optional[Dict[str, Any]] = None) -> bool:
    """True if the segment is a short pad-escape stub (one end on a pad)."""
    if _segment_length(seg.pts) > FANOUT_STUB_MAX_MIL:
        return False
    for p in (seg.pts[0], seg.pts[-1]):
        for pp in model.pads:
            if pp.net == net and math.hypot(pp.x - p[0], pp.y - p[1]) <= TOUCH_TOL_MIL:
                return True
    return False


def differential_metrics_v2(model: LayoutModel, known_nets: Iterable[str],
                            graph: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """v2 差分: 长度加权耦合 (投影重叠段间距) / 位置对称过孔 / 排除扇出短桩的 skew."""
    cats = categorise_nets(known_nets)
    known = set(known_nets)
    pairs: Dict[str, Dict[str, List[Trace]]] = {}
    via_pos: Dict[str, Dict[str, List[Via]]] = {}
    for t in model.tracks:
        info = _diff_base(t.net, known)
        if info and cats.get(t.net) == "differential":
            base, pol = info
            pairs.setdefault(base, {"P": [], "N": []})[pol].append(t)
    for v in model.vias:
        info = _diff_base(v.net, known)
        if info and cats.get(v.net) == "differential":
            base, pol = info
            via_pos.setdefault(base, {"P": [], "N": []})[pol].append(v)

    coupled_fracs: List[float] = []
    skews: List[float] = []
    skews_v1: List[float] = []
    pos_sym_hits = pos_sym_total = 0
    pair_names: List[Dict[str, Any]] = []
    for base, sides in pairs.items():
        ps, ns = sides["P"], sides["N"]
        if not ps or not ns:
            continue
        n_segs = [s for s in ns if len(s.pts) >= 2]
        # 智囊验收四.3: 量到的每一对的名字 (两个网络名).
        p_nets = sorted({s.net for s in ps})
        n_nets = sorted({s.net for s in ns})
        pair_names.append({
            "base": base,
            "p_nets": p_nets,
            "n_nets": n_nets,
            "nets": sorted(p_nets + n_nets),
        })
        p_all = sum(_segment_length(s.pts) for s in ps)
        n_all = sum(_segment_length(s.pts) for s in n_segs)
        if max(p_all, n_all) > 0:
            skews_v1.append(abs(p_all - n_all) / max(p_all, n_all))
        p_main = [s for s in ps if not _is_fanout_stub(model, s.net, s)]
        n_main = [s for s in n_segs if not _is_fanout_stub(model, s.net, s)]
        p_len = sum(_segment_length(s.pts) for s in p_main)
        n_len = sum(_segment_length(s.pts) for s in n_main)
        if max(p_len, n_len) > 0:
            skews.append(abs(p_len - n_len) / max(p_len, n_len))

        # Length-weighted coupling: overlap length of P covered by an N segment
        # whose spacing at the overlap midpoint is within COUPLING_DIST_MIL.
        total = 0.0
        coupled = 0.0
        cell = COUPLING_DIST_MIL * 2.0
        n_grid: Dict[Tuple[int, int, int], List[Trace]] = {}
        for s in n_segs:
            for j in range(len(s.pts) - 1):
                for c in _raster_cells(s.pts[j], s.pts[j + 1], cell):
                    n_grid.setdefault((s.layer, c[0], c[1]), []).append(s)
        for s in ps:
            if len(s.pts) < 2:
                continue
            L = _segment_length(s.pts)
            total += L
            best_cov = 0.0
            seen_ids = set()
            for j in range(len(s.pts) - 1):
                for c in _raster_cells(s.pts[j], s.pts[j + 1], cell):
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for other in n_grid.get((s.layer, c[0] + dx, c[1] + dy), ()):
                                if id(other) in seen_ids:
                                    continue
                                seen_ids.add(id(other))
                                ov, _la, gap = projection_overlap(s.pts, other.pts)
                                if ov > 0 and gap <= COUPLING_DIST_MIL:
                                    best_cov = max(best_cov, ov)
            coupled += min(best_cov, L)
        if total > 0:
            coupled_fracs.append(coupled / total)

        # Via symmetry by position: every P via needs an N via within tolerance.
        vp = via_pos.get(base, {"P": [], "N": []})["P"]
        vn = via_pos.get(base, {"P": [], "N": []})["N"]
        if vp or vn:
            pos_sym_total += 1
            ok = True
            for a in vp:
                if not any(math.hypot(a.x - b.x, a.y - b.y) <= DIFF_VIA_POS_TOL_MIL for b in vn):
                    ok = False
                    break
            if ok:
                for b in vn:
                    if not any(math.hypot(a.x - b.x, a.y - b.y) <= DIFF_VIA_POS_TOL_MIL for a in vp):
                        ok = False
                        break
            if ok:
                pos_sym_hits += 1
    return {
        "pairs_measured": len(coupled_fracs),
        "pair_names": pair_names,
        "coupled_length_fraction_mean": (
            round(statistics.fmean(coupled_fracs), 4) if coupled_fracs else None),
        "coupling_weighting": "overlap_length_mil",
        "pn_skew_ratio_mean": round(statistics.fmean(skews), 4) if skews else None,
        "pn_skew_ratio_max": round(max(skews), 4) if skews else None,
        "pn_skew_ratio_mean_including_fanout": (
            round(statistics.fmean(skews_v1), 4) if skews_v1 else None),
        "skew_excludes_fanout_stub": True,
        "intra_pair_via_position_symmetry_rate": (
            round(pos_sym_hits / pos_sym_total, 4) if pos_sym_total else None),
        "intra_pair_via_position_tol_mil": DIFF_VIA_POS_TOL_MIL,
    }


def _turn_angles_with_lengths(
    pts: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float, float]]:
    """``(turn_deg 0..180, len_before, len_after)`` per non-degenerate vertex."""
    out: List[Tuple[float, float, float]] = []
    for i in range(1, len(pts) - 1):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x1, y2 - y1
        n1, n2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        cross = dx1 * dy2 - dy1 * dx2
        dot = dx1 * dx2 + dy1 * dy2
        a = math.degrees(math.atan2(abs(cross), dot))  # 0..180 turn
        out.append((a, n1, n2))
    return out


def _turn_angles(pts: Sequence[Tuple[float, float]]) -> List[float]:
    return [a for a, _n1, _n2 in _turn_angles_with_lengths(pts)]


def _is_genuine_acute_corner(a: float, len_before: float, len_after: float) -> bool:
    """True only for a real sharp (interior < ACUTE_INTERIOR_DEG) fold-back corner.

    Excludes two degenerate cases that SES export produces in bulk:
      * near-180° turns (collinear reversal stubs), within COLINEAR_TURN_TOL_DEG;
      * corners adjacent to sub-2mil numerical stubs (ACUTE_MIN_SEG_MIL).
    """
    if len_before < ACUTE_MIN_SEG_MIL or len_after < ACUTE_MIN_SEG_MIL:
        return False
    if a >= 180.0 - COLINEAR_TURN_TOL_DEG:
        return False
    return (180.0 - a) < ACUTE_INTERIOR_DEG


def _segment_length(pts: Sequence[Tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
               for i in range(len(pts) - 1))


def _bus_key(net: str) -> str:
    base = re.sub(r"[PN]?\d+$", "", net)
    return base or net


def _bus_key_v2(net: str, known: Iterable[str]) -> Optional[str]:
    """Bus-group key for bundle analysis; ``None`` = not a bus member.

    v1's ``_bus_key`` only stripped a trailing ``[PN]?\\d+``, so ``MIPI_DSI_0P``
    and ``MIPI_DSI_0N`` collapsed into the same "bus" as ``MIPI_DSI_0*`` signals
    and a differential pair was scored as a bundle.  v2 drops any net that has a
    real P/N counterpart.
    """
    if not net:
        return None
    if _diff_base(net, known):
        return None
    base = re.sub(r"\d+$", "", net)
    return base or net


def _joined_polylines(model: LayoutModel) -> List[Tuple[Tuple[float, float], ...]]:
    """Join same-net/same-layer 2-point segments into chains for corner analysis.

    The author's manual dump stores copper as many independent 2-point lines
    (not polylines), so without this reconstruction its corner count is always
    zero -- an unfair comparison against multi-point SES wires.  We greedily
    chain segments that share an exact endpoint (tolerance 0.05 mil).
    """
    tolsq = 0.05 ** 2
    groups: Dict[Tuple[str, int], List[Tuple[float, float, float, float, bool]]] = {}
    for t in model.tracks:
        if t.is_arc or len(t.pts) < 2:
            continue
        groups.setdefault((t.net, t.layer), []).append((t.pts[0][0], t.pts[0][1],
                                                        t.pts[-1][0], t.pts[-1][1], True))
    chains: List[Tuple[Tuple[float, float], ...]] = []
    for _key, segs in groups.items():
        remaining = list(range(len(segs)))
        while remaining:
            start = remaining[0]
            remaining.remove(start)
            x0, y0, x1, y1, _ = segs[start]
            chain = [(x0, y0), (x1, y1)]
            progressed = True
            while progressed and remaining:
                progressed = False
                ex, ey = chain[-1]
                for j in list(remaining):
                    ax, ay, bx, by, _ = segs[j]
                    if (ax - ex) ** 2 + (ay - ey) ** 2 <= tolsq:
                        chain.append((bx, by))
                    elif (bx - ex) ** 2 + (by - ey) ** 2 <= tolsq:
                        chain.append((ax, ay))
                    else:
                        continue
                    remaining.remove(j)
                    progressed = True
                    break
            if len(chain) >= 3:
                chains.append(tuple(chain))
    # Also include native polylines from SES with >=3 points.
    for t in model.tracks:
        if not t.is_arc and len(t.pts) >= 3:
            chains.append(tuple(t.pts))
    return chains


def geometry_metrics(model: LayoutModel, known_nets: Iterable[str],
                     legacy_v1: bool = False,
                     author_layer_dirs: Optional[Dict[int, str]] = None,
                     num_layers: Optional[int] = None) -> Dict[str, Any]:
    total_len_mil = sum(_segment_length(t.pts) for t in model.tracks)
    total_len_mm = total_len_mil * MIL_TO_MM

    vertices = 0      # every non-degenerate vertex (v1 denominator)
    corners = 0       # true corners
    compliant = 0
    compliant_v1 = 0  # v1 口径: 共线点也计入分子 (dev≈0 <= tol)
    acute = 0
    collinear_pts = 0
    chains = _joined_polylines(model)
    for pts in chains:
        # Adjacent segment lengths at each vertex, aligned with the turn-angle
        # output: mirror its skip of vertices with a zero-length adjacent
        # segment so the angle / length pairs stay in lock-step.
        for a, len_before, len_after in _turn_angles_with_lengths(pts):
            vertices += 1
            dev = min(abs(a - k * ANGLE_STEP_DEG)
                      for k in range(0, int(180 // ANGLE_STEP_DEG) + 1))
            if dev <= ANGLE_TOL_DEG:
                compliant_v1 += 1
            if not is_true_corner(a):
                collinear_pts += 1
                continue
            corners += 1
            if dev <= ANGLE_TOL_DEG:
                compliant += 1
            if _is_genuine_acute_corner(a, len_before, len_after):
                acute += 1

    # Per-layer dominant orientation.
    layer_dirs: Dict[int, Dict[str, int]] = {}
    for t in model.tracks:
        for i in range(len(t.pts) - 1):
            dx = t.pts[i + 1][0] - t.pts[i][0]
            dy = t.pts[i + 1][1] - t.pts[i][1]
            if math.hypot(dx, dy) < 1e-9:
                continue
            ang = math.degrees(math.atan2(abs(dy), abs(dx)))  # 0..90
            d = layer_dirs.setdefault(t.layer, {"H": 0, "V": 0, "D": 0})
            if ang <= LAYER_DIR_TOL_DEG:
                d["H"] += 1
            elif ang >= 90.0 - LAYER_DIR_TOL_DEG:
                d["V"] += 1
            else:
                d["D"] += 1
    layers_out: Dict[str, Any] = {}
    h_consistency: List[float] = []
    for li in sorted(layer_dirs):
        d = layer_dirs[li]
        dom = "H" if d["H"] >= d["V"] else "V"
        denom = d["H"] + d["V"] + d["D"]
        consistency = (d[dom] / denom) if denom else 0.0
        h_consistency.append(consistency)
        layers_out[str(li)] = {"dominant": "horizontal" if dom == "H" else "vertical",
                               "consistency": round(consistency, 4), "counts": d}

    # Detour ratio (actual / Manhattan) for non-arc polylines.
    detours: List[float] = []
    for t in model.tracks:
        if t.is_arc or len(t.pts) < 2:
            continue
        p0, p1 = t.pts[0], t.pts[-1]
        manhattan = abs(p1[0] - p0[0]) + abs(p1[1] - p0[1])
        if manhattan > 1e-6:
            ratio = _segment_length(t.pts) / manhattan
            # Euclidean path length >= Manhattan distance always; small
            # sub-1 values arise from mil rounding in SES export.
            detours.append(max(1.0, ratio))

    # Bundle parallelism + spacing uniformity for bus-like net groups.
    groups: Dict[str, List[Trace]] = {}
    for t in model.tracks:
        key = _bus_key(t.net)
        if key:
            groups.setdefault(key, []).append(t)
    bundle_scores: List[float] = []
    spacing_cvs: List[float] = []
    angle_diffs: List[float] = []
    for key, segs in groups.items():
        distinct = {s.net for s in segs}
        if len(distinct) < 3:
            continue
        sample = segs[:400]
        for layer in {s.layer for s in sample}:
            ls = [s for s in sample if s.layer == layer and not s.is_arc and len(s.pts) >= 2]
            for i in range(min(len(ls), 80)):
                a = ls[i]
                ax, ay = a.pts[0]
                bx, by = a.pts[-1]
                la = math.hypot(bx - ax, by - ay)
                if la < 1e-6:
                    continue
                aa = math.degrees(math.atan2(by - ay, bx - ax)) % 180.0
                gaps: List[float] = []
                for b in ls[i + 1:i + 40]:
                    cx, cy = b.pts[0]
                    dx, dy = b.pts[-1]
                    lb = math.hypot(dx - cx, dy - cy)
                    if lb < 1e-6:
                        continue
                    ab = math.degrees(math.atan2(dy - cy, dx - cx)) % 180.0
                    diff = min(abs(ab - aa), 180.0 - abs(ab - aa))
                    if diff > 12.0:
                        continue
                    angle_diffs.append(diff)
                    mx, my = (cx + dx) / 2.0, (cy + dy) / 2.0
                    dist = abs((mx - ax) * (-by + ay) + (my - ay) * (bx - ax)) / la
                    gaps.append(dist)
                if len(gaps) >= 3:
                    gaps_sorted = sorted(gaps)
                    mean = statistics.fmean(gaps_sorted)
                    if mean > 1e-6:
                        cv = statistics.pstdev(gaps_sorted) / mean
                        spacing_cvs.append(cv)
                        bundle_scores.append(1.0 - min(cv, 1.0))
    if legacy_v1:
        return {
            "ruler": RULER_VERSION_V1,
            "total_track_length_mm": round(total_len_mm, 3),
            "corner_density_per_mm": round(vertices / total_len_mm, 4) if total_len_mm else None,
            "corner_count": vertices,
            "angle_compliance_rate": round(compliant_v1 / vertices, 4) if vertices else None,
            "acute_corner_count": acute,
            "acute_corner_rule": {
                "colinear_turn_tol_deg": COLINEAR_TURN_TOL_DEG,
                "acute_min_seg_mil": ACUTE_MIN_SEG_MIL,
                "acute_interior_deg": ACUTE_INTERIOR_DEG,
            },
            "per_layer_main_direction": layers_out,
            "layer_direction_consistency_mean": (
                round(statistics.fmean(h_consistency), 4) if h_consistency else None
            ),
            "detour_ratio_median": round(statistics.median(detours), 4) if detours else None,
            "detour_ratio_p90": round(_percentile(sorted(detours), 90.0), 4) if detours else None,
            "detover_ratio_gt_threshold_share": (
                round(sum(1 for d in detours if d > DETOUR_FLAG) / len(detours), 4)
                if detours else None
            ),
            "bundle_parallelism_score": (
                round(statistics.fmean(bundle_scores), 4) if bundle_scores else None
            ),
            "bundle_spacing_cv": (
                round(statistics.fmean(spacing_cvs), 4) if spacing_cvs else None
            ),
            "bundle_mean_angle_diff_deg": (
                round(statistics.fmean(angle_diffs), 4) if angle_diffs else None
            ),
            "bundle_groups": sum(1 for segs in groups.values() if len({s.net for s in segs}) >= 3),
        }
    graph = build_copper_graph(model)
    lay = layer_direction_v2(model, author_dirs=author_layer_dirs)
    lay_hv = layer_direction_hv(model, author_dirs=author_layer_dirs,
                                num_layers=num_layers)
    det = detour_ratios_v2(model, graph)
    bun = bundle_metrics_v2(model, known_nets)
    bun_same = bundle_same_layer_share(model, known_nets)
    gm = {
        "ruler": RULER_VERSION_V2,
        "total_track_length_mm": round(total_len_mm, 3),
        "corner_density_per_mm": round(corners / total_len_mm, 4) if total_len_mm else None,
        "corner_count": corners,
        "angle_compliance_rate": round(compliant / corners, 4) if corners else None,
        "collinear_point_count": collinear_pts,
        "vertex_count_all": vertices,
        "corner_rule": {
            "collinear_point_tol_deg": COLINEAR_POINT_TOL_DEG,
            "note": "转角 <3° 的共线点不计拐点; 合规率分母只含真拐点",
        },
        "acute_corner_count": acute,
        "acute_corner_rule": {
            "colinear_turn_tol_deg": COLINEAR_TURN_TOL_DEG,
            "acute_min_seg_mil": ACUTE_MIN_SEG_MIL,
            "acute_interior_deg": ACUTE_INTERIOR_DEG,
        },
        # 第 3 条: 长度加权层主走向 + 与作者逐层是否一致 (旧字段并存)
        "per_layer_main_direction": layers_out,
        "layer_direction_consistency_mean": (
            round(statistics.fmean(h_consistency), 4) if h_consistency else None
        ),
        "per_layer_main_direction_v2": lay["per_layer"],
        "layer_direction_consistency_mean_v2": lay["consistency_mean"],
        "layer_direction_author_agreement_rate": lay["author_layer_agreement_rate"],
        "layer_direction_author_layers_compared": lay["author_layers_compared"],
        "layer_direction_weighting": lay["weighting"],
        # 智囊验收三: 只在 H/V 取较大者, 45° 段不参与, 只统计内层 (新字段并存).
        "per_layer_main_direction_hv": lay_hv["per_layer"],
        "layer_direction_author_agreement_rate_hv": lay_hv["author_layer_agreement_rate"],
        "layer_direction_author_layers_matched_hv": lay_hv["author_layers_matched"],
        "layer_direction_author_layers_compared_hv": lay_hv["author_layers_compared"],
        "layer_direction_consistency_mean_hv": lay_hv["consistency_mean"],
        # 第 4 条: 按连接算的绕远比 (旧字段并存)
        "detour_ratio_median": round(statistics.median(detours), 4) if detours else None,
        "detour_ratio_p90": round(_percentile(sorted(detours), 90.0), 4) if detours else None,
        "detover_ratio_gt_threshold_share": (
            round(sum(1 for d in detours if d > DETOUR_FLAG) / len(detours), 4)
            if detours else None
        ),
        "detour_ratio_v2": det,
        # 第 5 条: 空间邻近 + 投影重叠的成束间距 (旧字段并存)
        "bundle_parallelism_score": (
            round(statistics.fmean(bundle_scores), 4) if bundle_scores else None
        ),
        "bundle_spacing_cv": (
            round(statistics.fmean(spacing_cvs), 4) if spacing_cvs else None
        ),
        "bundle_mean_angle_diff_deg": (
            round(statistics.fmean(angle_diffs), 4) if angle_diffs else None
        ),
        "bundle_groups": sum(1 for segs in groups.values() if len({s.net for s in segs}) >= 3),
        "bundle_v2": bun,
    }
    # 智囊验收四.4: 新字段嵌在 layout.bundle_v2 内 (旧字段不动).
    gm["bundle_v2"]["same_layer_member_share"] = bun_same["same_layer_member_share"]
    gm["bundle_v2"]["same_layer_per_group"] = bun_same["per_group"]
    gm["bundle_v2"]["same_layer_groups_measured"] = bun_same["groups_measured"]
    gm["bundle_v2"]["same_layer_rule"] = bun_same["rule"]
    return gm


def _collinearity(points: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """Return (collinearity 0..1, spacing cv) for a small point set."""
    if len(points) < 3:
        return 0.0, 1.0
    mx = statistics.fmean(p[0] for p in points)
    my = statistics.fmean(p[1] for p in points)
    sxx = sum((p[0] - mx) ** 2 for p in points) / len(points)
    syy = sum((p[1] - my) ** 2 for p in points) / len(points)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points) / len(points)
    tr = sxx + syy
    if tr < 1e-9:
        return 0.0, 1.0
    det = sxx * syy - sxy * sxy
    disc = max(0.0, tr * tr - 4.0 * det)
    l1 = (tr + math.sqrt(disc)) / 2.0
    l2 = (tr - math.sqrt(disc)) / 2.0
    coll = max(0.0, min(1.0, 1.0 - (l2 / l1 if l1 > 0 else 1.0)))
    # Project onto the principal axis and measure gap uniformity.
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ux, uy = math.cos(ang), math.sin(ang)
    proj = sorted(p[0] * ux + p[1] * uy for p in points)
    gaps = [proj[i + 1] - proj[i] for i in range(len(proj) - 1)]
    mean = statistics.fmean(gaps) if gaps else 0.0
    cv = (statistics.pstdev(gaps) / mean) if mean > 1e-9 else 1.0
    return coll, cv


def via_metrics(model: LayoutModel, legacy_v1: bool = False) -> Dict[str, Any]:
    per_net: Dict[str, int] = {}
    for v in model.vias:
        if v.net:
            per_net[v.net] = per_net.get(v.net, 0) + 1
    gnd_stitch = sum(n for net, n in per_net.items() if _GND_RE.search(net))

    pads = model.pads
    near_by_pad: Dict[int, List[Via]] = {}
    if pads:
        cell = VIA_PAD_SEARCH_MIL
        grid: Dict[Tuple[int, int], List[int]] = {}
        for i, p in enumerate(pads):
            grid.setdefault((int(p.x // cell), int(p.y // cell)), []).append(i)
        for v in model.vias:
            gx, gy = int(v.x // cell), int(v.y // cell)
            best_i, best_d = -1, VIA_PAD_SEARCH_MIL
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for i in grid.get((gx + dx, gy + dy), ()):
                        d = math.hypot(pads[i].x - v.x, pads[i].y - v.y)
                        if d < best_d:
                            best_d, best_i = d, i
            if best_i >= 0:
                near_by_pad.setdefault(best_i, []).append(v)

    regularities: List[float] = []
    near_via_count = 0
    rows = 0
    for vs in near_by_pad.values():
        near_via_count += len(vs)
        if len(vs) < 3:
            continue
        rows += 1
        coll, cv = _collinearity([(v.x, v.y) for v in vs])
        regularities.append(0.5 * coll + 0.5 * (1.0 - min(cv, 1.0)))
    if legacy_v1:
        return {
            "via_count": len(model.vias),
            "per_net_via_count": dict(sorted(per_net.items(), key=lambda kv: -kv[1])[:80]),
            "gnd_stitch_via_count": gnd_stitch,
            "pad_near_via_count": near_via_count,
            "pad_near_regular_row_groups": rows,
            "pad_near_row_regularity_score": (
                round(statistics.fmean(regularities), 4) if regularities else None
            ),
        }
    v2 = via_row_regularity_v2(model)
    return {
        "ruler": RULER_VERSION_V2,
        "via_count": len(model.vias),
        "per_net_via_count": dict(sorted(per_net.items(), key=lambda kv: -kv[1])[:80]),
        "gnd_stitch_via_count": gnd_stitch,
        "pad_near_via_count": near_via_count,
        # 旧字段并存 (v1 口径: 需单个焊盘附近 >=3 孔, 几乎不触发)
        "pad_near_regular_row_groups": rows,
        "pad_near_row_regularity_score": (
            round(statistics.fmean(regularities), 4) if regularities else None
        ),
        # 第 7 条: 去重过孔不计入规整度; 规整度按真实相邻关系算
        "via_unique_count": v2["via_unique_count"],
        "via_duplicate_count": v2["via_duplicate_count"],
        "pad_near_regular_row_groups_v2": v2["pad_near_regular_row_groups"],
        "pad_near_row_regularity_score_v2": v2["pad_near_row_regularity_score"],
        "via_row_clusters": v2["row_clusters"],
        "via_row_rule_v2": v2["rule"],
    }


def _grid_key(x: float, y: float, cell: float) -> Tuple[int, int]:
    return (int(x // cell), int(y // cell))


def component_metrics(model: LayoutModel, legacy_v1: bool = False,
                      plane_nets: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    # --- decoupling capacitor -> chip pin loop length -----------------------
    cap_pads: Dict[str, List[PadLite]] = {}
    chip_pads: Dict[str, List[PadLite]] = {}
    for p in model.pads:
        c = p.component
        if c.upper().startswith("C") and p.net:
            cap_pads.setdefault(p.net, []).append(p)
        elif (c.upper().startswith("U") or c.upper().startswith("Q")) and p.net:
            chip_pads.setdefault(p.net, []).append(p)
    loops: List[float] = []
    for net, cps in cap_pads.items():
        chips = chip_pads.get(net, [])
        if not chips:
            continue
        for cp in cps:
            loops.append(min(math.hypot(cp.x - q.x, cp.y - q.y) for q in chips) * MIL_TO_MM)

    # --- fine-pitch / BGA fanout symmetry ------------------------------------
    pads_by_comp: Dict[str, List[PadLite]] = {}
    for p in model.pads:
        pads_by_comp.setdefault(p.component, []).append(p)
    sym_scores: List[float] = []
    fanout_components = 0
    for comp, pads in pads_by_comp.items():
        if len(pads) < 8:
            continue
        centre = model.components.get(comp)
        if centre is None:
            xs = [p.x for p in pads]
            ys = [p.y for p in pads]
            centre = (statistics.fmean(xs), statistics.fmean(ys))
        quadrants: Dict[Tuple[int, int], List[float]] = {}
        via_grid: Dict[Tuple[int, int], List[Via]] = {}
        for v in model.vias:
            via_grid.setdefault(_grid_key(v.x, v.y, 100.0), []).append(v)
        for p in pads:
            if not p.net:
                continue
            qx = 0 if p.x >= centre[0] else 1
            qy = 0 if p.y >= centre[1] else 1
            gx, gy = _grid_key(p.x, p.y, 100.0)
            best = FANOUT_SEARCH_MIL
            for dx in (-2, -1, 0, 1, 2):
                for dy in (-2, -1, 0, 1, 2):
                    for v in via_grid.get((gx + dx, gy + dy), ()):
                        if v.net == p.net:
                            best = min(best, math.hypot(v.x - p.x, v.y - p.y))
            if best < FANOUT_SEARCH_MIL:
                quadrants.setdefault((qx, qy), []).append(best)
        if len(quadrants) >= 2:
            means = [statistics.fmean(v) for v in quadrants.values() if v]
            if len(means) >= 2 and max(means) > 1e-6:
                fanout_components += 1
                sym_scores.append(min(means) / max(means))

    # --- stubs and T branches ------------------------------------------------
    tol = TOUCH_TOL_MIL
    endpoint_grid: Dict[Tuple[str, Tuple[int, int]], List[Tuple[float, float, int]]] = {}
    pad_grid: Dict[Tuple[str, Tuple[int, int]], List[PadLite]] = {}
    via_grid2: Dict[Tuple[str, Tuple[int, int]], List[Via]] = {}
    cell = 50.0
    for i, t in enumerate(model.tracks):
        if not t.net:
            continue
        for p in (t.pts[0], t.pts[-1]):
            endpoint_grid.setdefault((t.net, _grid_key(p[0], p[1], cell)), []).append((p[0], p[1], i))
    for p in model.pads:
        if p.net:
            pad_grid.setdefault((p.net, _grid_key(p.x, p.y, cell)), []).append(p)
    for v in model.vias:
        if v.net:
            via_grid2.setdefault((v.net, _grid_key(v.x, v.y, cell)), []).append(v)

    def touches(net: str, x: float, y: float, self_idx: int) -> bool:
        gx, gy = _grid_key(x, y, cell)
        for pp in pad_grid.get((net, (gx, gy)), ()):
            if math.hypot(pp.x - x, pp.y - y) <= tol:
                return True
        for vv in via_grid2.get((net, (gx, gy)), ()):
            if math.hypot(vv.x - x, vv.y - y) <= tol:
                return True
        for ex, ey, idx in endpoint_grid.get((net, (gx, gy)), ()):
            if idx != self_idx and math.hypot(ex - x, ey - y) <= tol:
                return True
        return False

    stubs = 0
    for i, t in enumerate(model.tracks):
        if not t.net or len(t.pts) < 2:
            continue
        p0, p1 = t.pts[0], t.pts[-1]
        dead0 = not touches(t.net, p0[0], p0[1], i)
        dead1 = not touches(t.net, p1[0], p1[1], i)
        if (dead0 ^ dead1) and _segment_length(t.pts) <= STUB_MAX_LEN_MIL:
            stubs += 1

    # T-branch: an endpoint sitting in the interior of another same-net segment.
    t_branches = 0
    for i, t in enumerate(model.tracks):
        if not t.net or len(t.pts) != 2:
            continue
        for end in (t.pts[0], t.pts[-1]):
            gx, gy = _grid_key(end[0], end[1], cell)
            found = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for ex, ey, idx in endpoint_grid.get((t.net, (gx + dx, gy + dy)), ()):
                        if idx == i:
                            continue
                        other = model.tracks[idx]
                        if len(other.pts) != 2:
                            continue
                        ax, ay = other.pts[0]
                        bx, by = other.pts[-1]
                        L2 = (bx - ax) ** 2 + (by - ay) ** 2
                        if L2 < 1e-9:
                            continue
                        frac = ((end[0] - ax) * (bx - ax) + (end[1] - ay) * (by - ay)) / L2
                        if 0.05 < frac < 0.95:
                            px, py = ax + frac * (bx - ax), ay + frac * (by - ay)
                            if math.hypot(px - end[0], py - end[1]) <= tol:
                                found = True
                                break
                    if found:
                        break
                if found:
                    break
            if found:
                t_branches += 1
                break
    # de-duplicate: a symmetric pair counted twice -> approximate by halving
    t_branches = t_branches // 2
    base = {
        "decap_loop_length_mm_median": round(statistics.median(loops), 4) if loops else None,
        "decap_loop_length_mm_max": round(max(loops), 4) if loops else None,
        "decap_pairs_measured": len(loops),
        "fanout_symmetry_score": (
            round(statistics.fmean(sym_scores), 4) if sym_scores else None
        ),
        "fanout_components_measured": fanout_components,
        "stub_count": stubs,
        "t_branch_count": t_branches,
    }
    if legacy_v1:
        return base
    graph = build_copper_graph(model)
    loop_v2 = decap_loop_metrics_v2(model, graph, plane_nets=plane_nets)
    tb_v2 = t_branch_count_v2(model)
    st_v2 = stub_count_v2(model, graph)
    known = [p.net for p in model.pads]
    v3_graph = _build_via_aware_graph(model)
    base.update({
        "ruler": RULER_VERSION_V2,
        # 第 6 条: 沿实际铜皮的回路长度 (旧字段并存)
        "decap_loop_v2": loop_v2,
        # 智囊 2026-12-19 B2 重判: 新口径 (只加字段, 旧字段不动)
        "decap_direct_v3": decap_direct_v3(
            model, v3_graph, plane_nets=plane_nets, known_nets=known),
        "decap_plane_or_direct_share": decap_plane_or_direct_share(
            model, plane_nets=plane_nets, known_nets=known, graph=v3_graph),
        # 第 8 条: T 分支不整除 2; T 结点端点不算悬空 (旧字段并存)
        "t_branch_count_v2": tb_v2["t_branch_count"],
        "t_branch_count_v1_halved": tb_v2["t_branch_count_v1_halved"],
        "t_node_count": tb_v2["t_node_count"],
        "stub_count_v2": st_v2["stub_count"],
        "stub_rule_v2": st_v2["note"],
    })
    return base


def differential_metrics(model: LayoutModel, known_nets: Iterable[str],
                         legacy_v1: bool = False) -> Dict[str, Any]:
    cats = categorise_nets(known_nets)
    known = set(known_nets)
    pairs: Dict[str, Dict[str, List[Trace]]] = {}
    via_counts: Dict[str, Dict[str, int]] = {}
    for t in model.tracks:
        info = _diff_base(t.net, known)
        if info and cats.get(t.net) == "differential":
            base, pol = info
            pairs.setdefault(base, {"P": [], "N": []})[pol].append(t)
    for v in model.vias:
        info = _diff_base(v.net, known)
        if info and cats.get(v.net) == "differential":
            base, pol = info
            d = via_counts.setdefault(base, {"P": 0, "N": 0})
            d[pol] += 1

    coupled_fracs: List[float] = []
    skews: List[float] = []
    sym_hits = sym_total = 0
    for base, sides in pairs.items():
        ps, ns = sides["P"], sides["N"]
        if not ps or not ns:
            continue
        n_segs = [s for s in ns if len(s.pts) >= 2]
        p_len = sum(_segment_length(s.pts) for s in ps)
        n_len = sum(_segment_length(s.pts) for s in n_segs)
        if max(p_len, n_len) > 0:
            skews.append(abs(p_len - n_len) / max(p_len, n_len))
        # Coupled length: for each P segment midpoint, nearest N segment on same layer.
        coupled = total = 0.0
        n_grid: Dict[Tuple[int, int, int], List[Trace]] = {}
        n_mid: Dict[int, Tuple[float, float]] = {}
        for s in n_segs:
            mx = statistics.fmean(p[0] for p in s.pts)
            my = statistics.fmean(p[1] for p in s.pts)
            n_mid[id(s)] = (mx, my)
            n_grid.setdefault((s.layer, int(mx // 50.0), int(my // 50.0)), []).append(s)
        for s in ps:
            if len(s.pts) < 2:
                continue
            L = _segment_length(s.pts)
            total += L
            mx = statistics.fmean(p[0] for p in s.pts)
            my = statistics.fmean(p[1] for p in s.pts)
            gx, gy = int(mx // 50.0), int(my // 50.0)
            best = float("inf")
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for other in n_grid.get((s.layer, gx + dx, gy + dy), ()):
                        omx, omy = n_mid[id(other)]
                        best = min(best, math.hypot(omx - mx, omy - my))
            if best <= COUPLING_DIST_MIL:
                coupled += L
        if total > 0:
            coupled_fracs.append(coupled / total)
        vc = via_counts.get(base, {"P": 0, "N": 0})
        sym_total += 1
        if vc["P"] == vc["N"]:
            sym_hits += 1
    out = {
        "pairs_measured": len(coupled_fracs),
        "coupled_segment_fraction_mean": (
            round(statistics.fmean(coupled_fracs), 4) if coupled_fracs else None
        ),
        "pn_skew_ratio_mean": round(statistics.fmean(skews), 4) if skews else None,
        "pn_skew_ratio_max": round(max(skews), 4) if skews else None,
        "intra_pair_via_symmetry_rate": (
            round(sym_hits / sym_total, 4) if sym_total else None
        ),
    }
    if legacy_v1:
        return out
    v2 = differential_metrics_v2(model, known_nets)
    out.update({
        "ruler": RULER_VERSION_V2,
        # 第 9 条: 长度加权耦合 / 位置对称过孔 / 排除扇出短桩的 skew (旧字段并存)
        "coupled_length_fraction_mean": v2["coupled_length_fraction_mean"],
        "coupling_weighting": v2["coupling_weighting"],
        "pn_skew_ratio_mean_v2": v2["pn_skew_ratio_mean"],
        "pn_skew_ratio_max_v2": v2["pn_skew_ratio_max"],
        "pn_skew_ratio_mean_including_fanout": v2["pn_skew_ratio_mean_including_fanout"],
        "intra_pair_via_position_symmetry_rate": v2["intra_pair_via_position_symmetry_rate"],
        "intra_pair_via_position_tol_mil": v2["intra_pair_via_position_tol_mil"],
        # 智囊验收四.3: 量到的每一对的两个网络名 (新字段并存).
        "pair_names": v2["pair_names"],
    })
    return out


def redline_metrics(board: Any, model: LayoutModel) -> Dict[str, Any]:
    """Authoritative redline column -- direct, read-only call into locked ExactDRC."""
    drc = check_board_drc(
        board,
        model.drc_result,
        include_fixed=model.drc_include_fixed,
    )
    clearance = (drc.counts.get("Clearance Error", 0)
                 + drc.counts.get("Clearance Error in the same footprint", 0))
    dangling = drc.sub_counts.get("Dangling Copper", 0)
    conn = audit_connectivity(board, drc, legacy_completion_pct=None)
    from gpurouter.drc.connectivity_types import SOURCE_PROVISIONAL  # local import for clarity
    return {
        "clearance_error_count": clearance,
        "dangling_copper_count": dangling,
        "ses_warning_count": len(model.warnings),
        "ses_warnings": model.warnings[:20],
        "exact_drc_total": drc.total,
        "exact_drc_counts": dict(sorted(drc.counts.items())),
        "signal_pin_connectivity_pct": conn.signal_pin_connectivity_pct,
        "signal_pin_source": conn.signal_pin_source or SOURCE_PROVISIONAL,
        "plane_pin_pending_count": conn.plane_pin_pending_count,
        "connection_count": board.connection_count(),
        "routed_nets": len(board.routable_nets()),
        "legacy_completion_pct": None,
        "legacy_completion_source": SOURCE_LEGACY,
        "redline_pass": clearance == 0 and dangling == 0 and not model.warnings,
        # 第 10 条: DRC 范围随模型不同, 三方红线不可横向比
        "drc_scope_include_fixed": bool(model.drc_include_fixed),
        "drc_scope_note": (
            "include_fixed=True (作者手工模型, 含固定铜皮/原板铜) 与 "
            "include_fixed=False (SES 模型, 只查本次布线) 的 DRC 范围不同, "
            "三方红线数值不可横向比较, 只能各自与自己的基线比."),
    }


# ---------------------------------------------------------------------------
# Local-region auto-selection
# ---------------------------------------------------------------------------
@dataclass
class Region:
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str

    def as_list(self) -> List[float]:
        return [round(self.x0, 2), round(self.y0, 2),
                round(self.x1, 2), round(self.y1, 2)]


def auto_regions(models: Sequence[LayoutModel], max_regions: int = 4) -> List[Region]:
    """Pick 3-5 distinct key locals: BGA/via-dense, power/wide-track, bus/net-dense."""
    viable = [m for m in models if m.available]
    if not viable:
        return []
    scores: Dict[Tuple[int, int], Dict[str, float]] = {}
    cell = REGION_CELL_MIL

    def add(x: float, y: float, key: str, w: float = 1.0) -> None:
        k = (int(x // cell), int(y // cell))
        d = scores.setdefault(k, {"via": 0.0, "power": 0.0, "bus": 0.0})
        d[key] += w

    for m in viable:
        for v in m.vias:
            add(v.x, v.y, "via", 1.0)
        for t in m.tracks:
            if not t.pts:
                continue
            mx = statistics.fmean(p[0] for p in t.pts)
            my = statistics.fmean(p[1] for p in t.pts)
            if t.width >= 12.0:
                add(mx, my, "power", t.width / 12.0)
            else:
                add(mx, my, "bus", 1.0)

    ranked = {k: max(v, key=v.get) for k, v in scores.items()}
    chosen: List[Region] = []
    for key in ("via", "power", "bus"):
        candidates = sorted((k for k, dom in ranked.items() if dom == key),
                            key=lambda k: -scores[k][key])
        for k in candidates:
            cx = (k[0] + 0.5) * cell
            cy = (k[1] + 0.5) * cell
            r = Region(cx - REGION_HALF_MIL, cy - REGION_HALF_MIL,
                       cx + REGION_HALF_MIL, cy + REGION_HALF_MIL, key)
            if all(abs(cx - ((c.x0 + c.x1) / 2.0)) > REGION_GAP_MIL or
                   abs(cy - ((c.y0 + c.y1) / 2.0)) > REGION_GAP_MIL for c in chosen):
                chosen.append(r)
                break
        if len(chosen) >= max_regions:
            break
    return chosen[:max_regions]


def parse_bbox(value: str) -> Region:
    parts = [float(v.strip()) for v in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox needs x0,y0,x1,y1")
    x0, y0, x1, y1 = parts
    if x1 <= x0 or y1 <= y0:
        raise ValueError("--bbox needs x1>x0 and y1>y0")
    return Region(x0, y0, x1, y1, "user")


# ---------------------------------------------------------------------------
# Side-by-side renderer (matplotlib preferred, Pillow fallback)
# ---------------------------------------------------------------------------
_CAT_COLOR = {
    "gnd": "#2b6cb0",
    "differential": "#6b46c1",
    "power": "#c05621",
    "power_trunk": "#9b2c2c",
    "power_branch": "#dd6b20",
    "signal": "#4a5568",
}


LEGACY_LINEWIDTH_PT = 0.7      # v1 固定线宽 (pt), 不反映真实铜宽
VIA_MARKER_SIZE_MIL = 24.0


def track_linewidth_pt(model: LayoutModel, track: Trace, region: Region) -> float:
    """matplotlib linewidth (pt) equal to the track's *real physical* width.

    The axes span ``region`` mil over the subplot box, so one mil of copper is
    ``axes_width_in / region_width_mil`` points; a fixed 0.7pt drew a 20mil power
    trunk the same thickness as a 4mil signal, hiding the width hierarchy that
    the metric is supposed to judge.
    """
    if track.width <= 0:
        return LEGACY_LINEWIDTH_PT
    axes_width_in = 4.6
    mil_per_pt = (region.x1 - region.x0) / (axes_width_in * 72.0)
    return max(0.2, float(track.width) / mil_per_pt)


def track_pixel_width(model: LayoutModel, track: Trace, region: Region,
                      panel_width_px: int, margin_px: int = 20) -> int:
    """Pillow draw width (px) equal to the track's real physical width."""
    if track.width <= 0:
        return 1
    px_per_mil = (panel_width_px - 2 * margin_px) / (region.x1 - region.x0)
    return max(1, int(round(float(track.width) * px_per_mil)))


def render_region(model: LayoutModel, region: Region, known_nets: Iterable[str],
                  ax: Any, catalog: Dict[str, str], legacy_v1: bool = False) -> None:
    """Draw one model into a matplotlib axes clipped to ``region``."""
    if not model.available:
        ax.text(0.5, 0.5, "unavailable\n(no SES supplied)", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="#718096")
        return
    for t in model.tracks:
        if len(t.pts) < 2:
            continue
        xs = [p[0] for p in t.pts]
        ys = [p[1] for p in t.pts]
        if max(xs) < region.x0 or min(xs) > region.x1 or max(ys) < region.y0 or min(ys) > region.y1:
            continue
        cat = catalog.get(t.net, "signal")
        lw = LEGACY_LINEWIDTH_PT if legacy_v1 else track_linewidth_pt(model, t, region)
        ax.plot(xs, ys, color=_CAT_COLOR.get(cat, _CAT_COLOR["signal"]),
                linewidth=lw, solid_capstyle="round")
    vx = [v.x for v in model.vias if region.x0 <= v.x <= region.x1 and region.y0 <= v.y <= region.y1]
    vy = [v.y for v in model.vias if region.x0 <= v.x <= region.x1 and region.y0 <= v.y <= region.y1]
    if vx:
        ax.scatter(vx, vy, s=10, facecolor="white", edgecolor="#1a202c", linewidths=0.5, zorder=5)


def render_screenshots(models: Sequence[LayoutModel], regions: Sequence[Region],
                       out_dir: str, known_nets: Iterable[str],
                       legacy_v1: bool = False) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    if not regions:
        return []
    catalog = categorise_nets(known_nets)
    written: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return _render_pillow(models, regions, out_dir, catalog, legacy_v1=legacy_v1)

    for idx, region in enumerate(regions):
        n = len(models)
        fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 5.0), sharex=True, sharey=True)
        if n == 1:
            axes = [axes]
        for ax, model in zip(axes, models):
            render_region(model, region, known_nets, ax, catalog, legacy_v1=legacy_v1)
            if model.available:
                subtitle = f"n_tracks={len(model.tracks)} vias={len(model.vias)}"
            else:
                subtitle = model.reason or UNAVAILABLE
            ax.set_title(f"{model.label}\n{subtitle}", fontsize=10)
            ax.set_xlim(region.x0, region.x1)
            ax.set_ylim(region.y0, region.y1)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
        fig.suptitle(f"human-likeness local #{idx + 1} [{region.kind}] "
                     f"bbox={region.as_list()} (same scale, mil)", fontsize=11)
        # Shared legend.
        handles = [plt.Line2D([0], [0], color=c, lw=2, label=k)
                   for k, c in _CAT_COLOR.items()]
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.06, 1, 0.94))
        path = os.path.join(out_dir, f"local_{idx + 1}_{region.kind}.png")
        fig.savefig(path, dpi=220)
        plt.close(fig)
        written.append(path)
    return written


# Geometry shared by both Pillow side-by-side renderers.  Each party is drawn
# into its OWN panel image, then pasted into a canvas separated by a thin rule;
# no track from one column can spill into another (panel-local clipping).
PANEL_W, PANEL_H = 700, 760          # per-column image size
PANEL_MARGIN_X = 20                  # drawing inset inside a column
PANEL_GAP = 6                        # white gutter between columns
PANEL_TOP = 46                       # band reserved for the column label
PANEL_BOTTOM = 52                    # band reserved for the bottom caption


def _panel_geometry(region: Region, panel_w: int = PANEL_W,
                    panel_h: int = PANEL_H) -> Tuple[float, float, Any]:
    """Return (px_per_mil, y_per_mil, px) for one isolated panel.

    Coordinates map the whole ``region`` exactly onto the panel's drawing box
    (panel_w - 2*margin wide, panel_h - top - bottom tall), so the column scale
    is set by the region and nothing is drawn outside this panel's own image.
    """
    span_x = panel_w - 2 * PANEL_MARGIN_X
    span_y = panel_h - PANEL_TOP - PANEL_BOTTOM
    px_per_mil = span_x / (region.x1 - region.x0)
    y_per_mil = span_y / (region.y1 - region.y0)

    def px(x: float, y: float) -> Tuple[int, int]:
        return (int(PANEL_MARGIN_X + (x - region.x0) * px_per_mil),
                int(panel_h - PANEL_BOTTOM - (y - region.y0) * y_per_mil))

    return px_per_mil, y_per_mil, px


def _paste_panels(panels: List[Any], ImageModule: Any) -> Any:
    """Paste isolated per-column images left-to-right with a thin white gutter."""
    w = PANEL_W * len(panels) + PANEL_GAP * (len(panels) - 1)
    canvas = ImageModule.new("RGB", (w, PANEL_H), "white")
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * (PANEL_W + PANEL_GAP), 0))
    return canvas


def _render_pillow(models: Sequence[LayoutModel], regions: Sequence[Region],
                   out_dir: str, catalog: Dict[str, str],
                   legacy_v1: bool = False) -> List[str]:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return []
    written: List[str] = []
    for idx, region in enumerate(regions):
        panels: List[Any] = []
        for model in models:
            panel = Image.new("RGB", (PANEL_W, PANEL_H), "white")
            draw = ImageDraw.Draw(panel)
            draw.text((12, 16),
                      model.label if model.available else UNAVAILABLE,
                      fill=(30, 30, 30))
            if not model.available:
                draw.text((12, 36), model.reason or "no SES supplied",
                          fill=(113, 128, 150))
                panels.append(panel)
                continue

            px_per_mil, _y_per_mil, px = _panel_geometry(region)
            for t in model.tracks:
                if len(t.pts) < 2:
                    continue
                # Only geometry overlapping this region; the panel image itself
                # clips anything that would extend past its own border.
                xs = [p[0] for p in t.pts]
                ys = [p[1] for p in t.pts]
                if (max(xs) < region.x0 or min(xs) > region.x1 or
                        max(ys) < region.y0 or min(ys) > region.y1):
                    continue
                c = _CAT_COLOR.get(catalog.get(t.net, "signal"), "#4a5568")
                rgb = tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
                # v2: real physical width (1 mil copper = px_per_mil pixels).
                wpx = (1 if legacy_v1 else
                       max(1, int(round(float(t.width) * px_per_mil))))
                draw.line([px(*p) for p in t.pts], fill=rgb, width=wpx)
            for v in model.vias:
                if region.x0 <= v.x <= region.x1 and region.y0 <= v.y <= region.y1:
                    x, y = px(v.x, v.y)
                    r = max(2, int(round(float(v.diameter) * px_per_mil / 2.0)))
                    draw.ellipse((x - r, y - r, x + r, y + r), outline=(0, 0, 0))
            panels.append(panel)
        canvas = _paste_panels(panels, Image)
        path = os.path.join(out_dir, f"local_{idx + 1}_{region.kind}.png")
        canvas.save(path)
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# Render-check addition (additive only): fixed per-layer colour + per-layer panels.
# Nothing here touches metric extraction, numeric report fields, or the legacy
# all-layer composite above (render_screenshots / _render_pillow stay unchanged).
# ---------------------------------------------------------------------------
# Fixed palette, indexed by *copper layer index*.  A given layer always gets the
# same colour on every board / in every region; it never depends on the net.
LAYER_COLOR_PALETTE: Tuple[str, ...] = (
    "#e6194b", "#3cb44b", "#4363d8", "#f58231",  # 0 TopLayer, 1-3 Inner
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c",  # 4-7
    "#008080", "#9a6324", "#800000", "#808000",  # 8-11
    "#000075", "#808080", "#ffd8b1", "#a9a9a9",  # 12-15
    "#ffe119", "#00ffff", "#ff7f50", "#dc143c",  # 16-19
    "#00ff7f", "#9370db", "#8b4513", "#ff69b4",  # 20-23
    "#7fcdcd", "#cd5c5c", "#6a5acd", "#2e8b57",  # 24-27
    "#d2691e", "#4682b4", "#b8860b", "#4b0082",  # 28-31
)


def layer_color(layer_index: int) -> str:
    """Fixed render colour for a copper layer index (stable across boards/nets)."""
    i = max(0, int(layer_index))
    return LAYER_COLOR_PALETTE[i % len(LAYER_COLOR_PALETTE)]


def layer_name(layer_index: int, num_layers: int) -> str:
    """Specctra-style layer name (TopLayer / InnerN / BottomLayer) for a legend."""
    i = int(layer_index)
    specs = build_standard_stackup(max(int(num_layers), i + 1))
    return specs[i].name if 0 <= i < len(specs) else f"Layer{i}"


def layer_panel_filename(region_index: int, kind: str, layer_index: int,
                         num_layers: int) -> str:
    """Deterministic per-layer panel filename (layer name is in the name)."""
    suffix = layer_name(layer_index, num_layers).replace(" ", "")
    return f"local_{region_index + 1}_{kind}_layer_{suffix}.png"


def render_screenshots_layer_panels(models: Sequence[LayoutModel],
                                    regions: Sequence[Region],
                                    out_dir: str, known_nets: Iterable[str],
                                    num_layers: int,
                                    legacy_v1: bool = False,
                                    overwrite: bool = False) -> List[str]:
    """Emit one fixed-colour, layer-named panel per copper layer per region.

    Each party is drawn into its own isolated panel image and pasted with a
    thin gutter, so a track can never cross into the next column.  The whole
    region fits the drawing box of each column (region-fitted scale); the label
    and bottom caption stay inside their own column.  Overwriting an existing
    image is refused unless ``overwrite=True`` (used for the deliberate redraw).
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return []
    os.makedirs(out_dir, exist_ok=True)
    del known_nets  # panels are coloured by layer, not by net category
    written: List[str] = []
    for idx, region in enumerate(regions):
        present = set()
        for m in models:
            if not m.available:
                continue
            for t in m.tracks:
                if len(t.pts) < 2:
                    continue
                xs = [p[0] for p in t.pts]
                ys = [p[1] for p in t.pts]
                if (max(xs) < region.x0 or min(xs) > region.x1 or
                        max(ys) < region.y0 or min(ys) > region.y1):
                    continue
                present.add(int(t.layer))
        for layer in sorted(present):
            col = layer_color(layer)
            rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
            name = layer_name(layer, num_layers)
            panels: List[Any] = []
            for model in models:
                panel = Image.new("RGB", (PANEL_W, PANEL_H), "white")
                draw = ImageDraw.Draw(panel)
                draw.text((12, 16),
                          model.label if model.available else UNAVAILABLE,
                          fill=(30, 30, 30))
                if not model.available:
                    draw.text((12, 36), model.reason or "no SES supplied",
                              fill=(113, 128, 150))
                    panels.append(panel)
                    continue

                px_per_mil, _y_per_mil, px = _panel_geometry(region)
                for t in model.tracks:
                    if int(t.layer) != layer or len(t.pts) < 2:
                        continue
                    xs = [p[0] for p in t.pts]
                    ys = [p[1] for p in t.pts]
                    if (max(xs) < region.x0 or min(xs) > region.x1 or
                            max(ys) < region.y0 or min(ys) > region.y1):
                        continue
                    wpx = track_pixel_width(model, t, region, PANEL_W)
                    draw.line([px(*p) for p in t.pts], fill=rgb, width=wpx)
                for v in model.vias:
                    if region.x0 <= v.x <= region.x1 and region.y0 <= v.y <= region.y1:
                        x, y = px(v.x, v.y)
                        r = max(2, int(round(float(v.diameter) * px_per_mil / 2.0)))
                        draw.ellipse((x - r, y - r, x + r, y + r), outline=(0, 0, 0))
                # Bottom caption stays inside this column.
                draw.text((12, PANEL_H - 42),
                          f"Layer {layer} {name}  [{col}]  real copper width",
                          fill=rgb)
                draw.text((12, PANEL_H - 24),
                          f"bbox={region.as_list()}  same scale (mil)",
                          fill=(60, 60, 60))
                panels.append(panel)
            canvas = _paste_panels(panels, Image)
            fname = layer_panel_filename(idx, region.kind, layer, num_layers)
            path = os.path.join(out_dir, fname)
            if os.path.exists(path) and not overwrite:
                raise FileExistsError(f"refusing to overwrite existing image: {path}")
            canvas.save(path)
            written.append(path)
    return written


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _build_reference_bands(metrics: Dict[str, Any]) -> Dict[str, Tuple[float, float]]:
    bands: Dict[str, Tuple[float, float]] = {}
    for cat, info in metrics["categories"].items():
        lo, hi = info.get("p10"), info.get("p90")
        if lo is not None and hi is not None:
            bands[cat] = (float(lo), float(hi))
    return bands


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dump = args.dump
    board = load_easyeda_json(dump, keep_all_copper=True)
    board_ses = load_easyeda_json(dump, keep_all_copper=False)
    num_layers = board.num_layers

    manual = extract_manual(dump, num_layers, legacy_v1=bool(getattr(args, "legacy_v1", False)))
    models = [manual]
    ses_board_map = {id(manual): board}
    ours = extract_ses(args.ours, board_ses, "ours_ses",
                       available=bool(args.ours), reason=None if args.ours else "not_supplied")
    models.append(ours)
    ses_board_map[id(ours)] = board_ses
    competitor = extract_ses(args.competitor, board_ses, "competitor_ses",
                             available=bool(args.competitor),
                             reason=None if args.competitor else "not_supplied_yet")
    models.append(competitor)
    ses_board_map[id(competitor)] = board_ses

    known_nets = set()
    for m in models:
        known_nets.update(t.net for t in m.tracks if t.net)
        known_nets.update(v.net for v in m.vias if v.net)
    known_nets.update(n for n in board.nets if n)

    legacy_v1 = bool(getattr(args, "legacy_v1", False))
    ref_width = width_metrics(manual, known_nets, reference_bands=None,
                              legacy_v1=legacy_v1)
    bands = _build_reference_bands(ref_width)

    # 第 3 条: 作者每层主方向 (长度加权) 作为对照基准, 供我方/竞品逐层比较.
    author_layer_dirs: Optional[Dict[int, str]] = None
    if not legacy_v1:
        author_layer_dirs = {
            int(li): ("H" if info["dominant"] == "horizontal" else "V")
            for li, info in layer_direction_v2(manual)["per_layer"].items()
        }
    plane_nets = set(getattr(board, "pour_nets", None) or [])

    out_models: Dict[str, Any] = {}
    for m in models:
        empty = not m.available
        if empty:
            out_models[m.label] = {
                "available": False, "reason": m.reason or UNAVAILABLE,
                "source": m.source_path or None,
                "width": None, "layout": None, "via": None,
                "component_relation": None, "differential": None, "redline": None,
            }
            continue
        b = ses_board_map[id(m)]
        wm = width_metrics(m, known_nets, reference_bands=bands, legacy_v1=legacy_v1)
        gm = geometry_metrics(m, known_nets, legacy_v1=legacy_v1,
                              author_layer_dirs=author_layer_dirs,
                              num_layers=num_layers)
        vm = via_metrics(m, legacy_v1=legacy_v1)
        cm = component_metrics(m, legacy_v1=legacy_v1, plane_nets=plane_nets)
        dm = differential_metrics(m, known_nets, legacy_v1=legacy_v1)
        rm = redline_metrics(b, m)
        out_models[m.label] = {
            "available": True,
            "source": m.source_path or None,
            "warnings": m.warnings[:20],
            "width": wm,
            "layout": gm,
            "via": vm,
            "component_relation": cm,
            "differential": dm,
            "redline": rm,
        }

    regions = [parse_bbox(v) for v in (args.bbox or [])]
    if args.auto_regions and len(regions) < args.max_regions:
        for r in auto_regions(models, args.max_regions - len(regions)):
            # de-duplicate against explicit bboxes by centre distance
            if all(abs((r.x0 + r.x1) / 2.0 - (e.x0 + e.x1) / 2.0) > REGION_GAP_MIL or
                   abs((r.y0 + r.y1) / 2.0 - (e.y0 + e.y1) / 2.0) > REGION_GAP_MIL
                   for e in regions):
                regions.append(r)

    screenshots: List[str] = []
    if not args.no_screenshots:
        try:
            screenshots = render_screenshots(models, regions, args.out_dir, known_nets,
                                             legacy_v1=legacy_v1)
        except Exception as exc:  # renderer degradation must not kill metric extraction
            screenshots = []
            render_error = f"{type(exc).__name__}: {exc}"
        else:
            render_error = None
        # Additive: per-layer fixed-colour panels alongside the unchanged composites.
        try:
            layer_panels = render_screenshots_layer_panels(
                models, regions, args.out_dir, known_nets, num_layers,
                legacy_v1=legacy_v1,
                overwrite=bool(getattr(args, "overwrite_images", False)))
        except Exception:
            layer_panels = []
    else:
        render_error = "screenshots_disabled_by_flag"
        layer_panels = []

    report = {
        "title": "三方像人度指标提取报告 (author manual / ours SES / competitor SES)",
        "schema_version": 2,
        "ruler": RULER_VERSION_V1 if legacy_v1 else RULER_VERSION_V2,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "board": args.board,
        "dump": os.path.abspath(dump),
        "ours_ses": os.path.abspath(args.ours) if args.ours else None,
        "competitor_ses": os.path.abspath(args.competitor) if args.competitor else None,
        "board_summary": board.summary_dict(),
        "dimensions": ["width", "layout", "via", "component_relation",
                       "differential", "redline"],
        "thresholds": {
            "neckdown_ratio": NECKDOWN_RATIO, "angle_step_deg": ANGLE_STEP_DEG,
            "angle_tol_deg": ANGLE_TOL_DEG, "layer_dir_tol_deg": LAYER_DIR_TOL_DEG,
            "detour_flag": DETOUR_FLAG, "via_pad_search_mil": VIA_PAD_SEARCH_MIL,
            "coupling_dist_mil": COUPLING_DIST_MIL, "stub_max_len_mil": STUB_MAX_LEN_MIL,
            "fanout_search_mil": FANOUT_SEARCH_MIL,
            "collinear_point_tol_deg": COLINEAR_POINT_TOL_DEG,
            "power_trunk_min_mil": POWER_TRUNK_ROLE_FLOOR_MIL,
            "power_trunk_rule": POWER_TRUNK_ROLE_RULE,
            "power_trunk_legacy_min_mil": POWER_TRUNK_MIN_MIL,
            "width_ladder_mil": {k: list(v) for k, v in WIDTH_LADDER_MIL.items()},
        },
        "models": out_models,
        "regions": [r.as_list() + [r.kind] for r in regions],
        "screenshots": screenshots,
        "render_check": {
            "ruler": "render_check_20261218",
            "linewidth": "real_physical_mil" if not legacy_v1 else "legacy_fixed_0.7pt",
            "layer_color": "fixed_palette_by_layer_index",
            "layer_palette": list(LAYER_COLOR_PALETTE),
            "layer_panels": layer_panels,
        },
        "screenshot_error": render_error,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "author_reference_bands_mil": {k: [round(v[0], 4), round(v[1], 4)]
                                       for k, v in bands.items()},
        "v2_fixed_ladder_mil": {k: list(v) for k, v in WIDTH_LADDER_MIL.items()},
        "notes": [
            "第 6 维权威红线列直接调用 gpurouter.drc.exact_drc.check_board_drc（锁定文件只读调用，未修改）。",
            "SES warnings = load_ses 返回的未知层名等解析警告计数。",
            "竞品 SES 缺失时该列 unavailable + reason，不填 0，不参与红线判定。",
            "布通率采用 locked ExactDRC 的 provisional 引脚口径；L3 原生 DRC 未接入时 completion_pct_new 保持 null。",
            "线宽口径 2026-12-21 变更（智囊 2026-12-20 终审裁决 3）：电源干线/支线改按网络角色判定——每个电源网按线宽锚点聚类，线长占比 >= 0.20 的最宽一档为该网干线档，宽度 >= 干线档下界且 >= 12 mil 的段算干线；同一把尺子量作者/我方/基线。旧 15 mil 固定阈值口径的数字在同一报告 width.legacy_15mil 块里并列给出。",
        ],
    }
    return report


def write_outputs(report: Dict[str, Any], out_dir: str) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    stem = f"human_likeness_{report['board']}"
    jpath = os.path.join(out_dir, stem + ".json")
    mpath = os.path.join(out_dir, stem + ".md")
    Path(jpath).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    Path(mpath).write_text(render_markdown(report), encoding="utf-8")
    return jpath, mpath


def render_markdown(report: Dict[str, Any]) -> str:
    L: List[str] = []
    L.append(f"# {report['title']}")
    L.append("")
    L.append(f"- 板卡: {report['board']} · 生成: {report['generated_at_utc']} · 耗时: {report['elapsed_sec']}s")
    L.append(f"- 手工快照: `{report['dump']}`")
    L.append(f"- 我方 SES: `{report['ours_ses']}` · 竞品 SES: `{report['competitor_ses']}`")
    L.append("")
    L.append("## 六维指标总表")
    L.append("")
    dims = [
        ("① 线宽", "width"), ("② 排布", "layout"), ("③ 过孔", "via"),
        ("④ 器件关系", "component_relation"), ("⑤ 差分", "differential"),
        ("⑥ 权威红线", "redline"),
    ]
    labels = list(report["models"].keys())
    head = "| 维度 | 关键指标 | " + " | ".join(labels) + " |"
    L.append(head)
    L.append("| --- | --- | " + " | ".join("---" for _ in labels) + " |")

    def row(dim: str, key: str, path: Sequence[str], fmt: str = "{}") -> None:
        cells = []
        for lab in labels:
            d = report["models"][lab]
            if not d.get("available"):
                cells.append(UNAVAILABLE + f" ({d.get('reason')})")
                continue
            v: Any = d.get(path[0])
            try:
                for k in path[1:]:
                    v = v[k]
                cells.append(fmt.format(v) if v is not None else UNAVAILABLE)
            except (KeyError, TypeError):
                cells.append(UNAVAILABLE)
        L.append(f"| {dim} | {key} | " + " | ".join(cells) + " |")

    row("① 线宽", "电源干线中位宽 (mil)", ["width", "categories", "power_trunk", "median"])
    row("① 线宽", "阶梯一致率 (overall)", ["width", "author_agreement_overall"])
    row("① 线宽", "阶梯一致率 (旧 15 mil 口径, 对照)", ["width", "legacy_15mil", "author_agreement_overall"])
    row("① 线宽", "电源逐级收窄率", ["width", "power_stepdown_ratio"])
    row("① 线宽", "颈缩计数", ["width", "neckdown_count"])
    if report.get("ruler") == RULER_VERSION_V2:
        row("① 线宽", "未分类网数", ["width", "unclassified_net_count"])
        row("① 线宽", "未分类线长占比", ["width", "unclassified_length_share"])
    row("② 排布", "拐点密度 (/mm)", ["layout", "corner_density_per_mm"])
    row("② 排布", "45°/90° 合规率", ["layout", "angle_compliance_rate"])
    if report.get("ruler") == RULER_VERSION_V2:
        row("② 排布", "共线点 (不计拐点)", ["layout", "collinear_point_count"])
    row("② 排布", "锐角计数", ["layout", "acute_corner_count"])
    row("② 排布", "层主走向一致性", ["layout", "layer_direction_consistency_mean"])
    row("② 排布", "绕远比中位", ["layout", "detour_ratio_median"])
    row("② 排布", "成束平行度", ["layout", "bundle_parallelism_score"])
    row("③ 过孔", "过孔总数", ["via", "via_count"])
    row("③ 过孔", "GND 缝合孔", ["via", "gnd_stitch_via_count"])
    row("③ 过孔", "焊盘成排规整度", ["via", "pad_near_row_regularity_score"])
    row("④ 器件关系", "去耦回路中位 (mm)", ["component_relation", "decap_loop_length_mm_median"])
    row("④ 器件关系", "扇出对称度", ["component_relation", "fanout_symmetry_score"])
    row("④ 器件关系", "短桩 / T 分支", ["component_relation", "stub_count"])
    row("⑤ 差分", "耦合段占比", ["differential", "coupled_segment_fraction_mean"])
    row("⑤ 差分", "P/N skew", ["differential", "pn_skew_ratio_mean"])
    row("⑤ 差分", "对内过孔对称率", ["differential", "intra_pair_via_symmetry_rate"])
    row("⑥ 权威红线", "Clearance Error", ["redline", "clearance_error_count"])
    row("⑥ 权威红线", "Dangling Copper", ["redline", "dangling_copper_count"])
    row("⑥ 权威红线", "SES warnings", ["redline", "ses_warning_count"])
    row("⑥ 权威红线", "引脚布通率 %", ["redline", "signal_pin_connectivity_pct"])
    L.append("")
    L.append("## 人眼评审局部并排截图")
    L.append("")
    if report.get("regions"):
        for i, r in enumerate(report["regions"]):
            L.append(f"- 局部 #{i + 1}: bbox={r[:4]} ({r[4]}), 同一比例尺/配色")
    else:
        L.append("- 未选取局部区域")
    for p in report.get("screenshots", []):
        L.append(f"  - `{p}`")
    if report.get("screenshot_error"):
        L.append(f"- 渲染状态: {report['screenshot_error']}")
    L.append("")
    L.append("## 口径与边界")
    L.append("")
    for n in report.get("notes", []):
        L.append(f"- {n}")
    return "\n".join(L) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default="M4", help="board tag, e.g. M4")
    ap.add_argument("--dump", required=True, help="manual copper dump JSON")
    ap.add_argument("--ours", default=None, help="our archived SES (optional)")
    ap.add_argument("--competitor", default=None, help="competitor SES (optional; graceful placeholder)")
    ap.add_argument("--out-dir", default="benchmarks/out/human_likeness", help="output dir")
    ap.add_argument("--bbox", action="append", default=[], help="explicit local bbox x0,y0,x1,y1 (mil), repeatable")
    ap.add_argument("--auto-regions", action="store_true", default=True,
                    help="auto-pick BGA/power/bus locals (default on)")
    ap.add_argument("--no-auto-regions", dest="auto_regions", action="store_false")
    ap.add_argument("--max-regions", type=int, default=5)
    ap.add_argument("--no-screenshots", action="store_true", help="skip PNG rendering")
    ap.add_argument("--overwrite-images", action="store_true", default=False,
                    help="permit overwriting existing per-layer PNGs (deliberate redraw)")
    ap.add_argument("--legacy-v1", action="store_true", default=False,
                    help="按 v1 旧口径计算 (本板 p75 电源分支 / 按段数一致率 / "
                         "共线点计拐点 / 固定 0.7pt 线宽), 便于同一批输入新旧对照")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate(args)
    jpath, mpath = write_outputs(report, args.out_dir)
    print(json.dumps({
        "json": jpath, "markdown": mpath,
        "screenshots": len(report.get("screenshots", [])),
        "redline": {k: v.get("redline", {}).get("clearance_error_count")
                    if v.get("available") else None
                    for k, v in report["models"].items()},
        "elapsed_sec": report["elapsed_sec"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
