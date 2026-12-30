r"""Stage C#1 规则学习 (离线, 纯 CPU): 从作者手工铜皮快照学两类规则.

用法 (仓库根目录, 不占显卡, 不布线):

    python -m benchmarks.learn_author_rules \
        --out-dir benchmarks/out/author_rules_20261218

    # 只算 H+V (不含 45° 斜线) 的主方向占比口径:
    python -m benchmarks.learn_author_rules --share-basis hv_only --out-dir <dir>

输出:
    rules_loo_holdout_<板>.json       留一板: 其余三块板学, 该板测 (共 4 份, 每块板被留出一次)
    rules_all_boards_UPPER_BOUND.json 四块板全学, 同板测 -- 只作上限参考, 不可用于验收
    validation_summary.json / .md     每个留出板的覆盖率与层方向一致性

学到的两类规则
--------------
(a) 网络类别级线宽 (单位 mil, 一律按真实铜皮线长加权):
    trunk_width_mil   干线宽  = 该类所有网「干线段」线宽的线长加权平均
    branch_width_mil  支线宽  = 该类所有网「支线段」线宽的线长加权平均 (没有支线则为 null)
    neck_width_mil    焊盘颈缩宽 = 该类所有「颈缩段」线宽的线长加权平均 (没有则为 null)
    neck_length_mil   颈缩长度 = 每次颈缩 (一条从焊盘出发的同宽窄线连通块) 的总长,
                     按出现次数取平均; 另给 median 与出现次数
(b) 每层主方向:
    direction  "H" / "V" / null   (null = 该层主方向占比 < DIRECTION_MIN_SHARE, 不设方向)
    share      主方向线长 / 该层总线长 (0..1) -- 也就是强度
    share_hv_only  只在 H+V 里算的占比 (备选口径, 不参与判定)

线宽角色怎么定 (同一个函数同时用于学习和验证, 写在 assign_net_roles)
----------------------------------------------------------------------
1. 同一块板同一个网的所有铜皮段 (copper.lines + copper.arcs, 弧按弧长计),
   按线宽做锚点聚类 (WIDTH_CLUSTER_TOL): 从最窄起, 宽度 <= 锚点*(1+tol) 归同一档。
2. 干线档 = 满足「线长占比 >= TRUNK_MIN_SHARE」的最宽一档; 一档都不满足时取线长最大的一档。
   宽度 >= 干线档下界的段都算 trunk (比干线更宽但占比很小的短粗段也并入 trunk, 不再细分)。
3. 比干线档窄的段都算 branch。
4. 颈缩 = branch 中「同网、同层、同宽度档、端点相连」且至少一个端点落在本网焊盘
   (焊盘外扩 PAD_MARGIN_MIL) 内的连通块; 总长超过 NECK_MAX_LEN_MIL 的不算颈缩
   (那是整条支线, 计入 branch), 被拒数量单独计数。

防泄题
------
输出 JSON 里只有类别级数字, 没有任何网络名, 也没有逐网宽度; 脚本在写盘前自检。
验收一律用留一板; 四块板全学的同板版本文件名带 UPPER_BOUND, 只作上限参考。

层方向口径
----------
与 benchmarks/human_likeness_eval.py 的 geometry_metrics 一致:
角度 = atan2(|dy|,|dx|), <= DIRECTION_TOL_DEG 记 H, >= 90-DIRECTION_TOL_DEG 记 V, 其余记 D;
占比分母 = H+V+D 的线长 (即该层总线长)。--share-basis hv_only 时分母只取 H+V。
层按名字对齐 (TopLayer / BottomLayer / InnerN, N 自顶向下数), 不同层数的板之间内层只做
「同名即同位置」的近似对齐, 报告里已标注为不可靠项。

纯 CPU: 本脚本不 import cupy, 不调用任何布线或 DRC, 只读 JSON 快照。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# 输入板 (作者手工铜皮快照, easyeda pcb dump --include-copper 口径, 只读)
# ---------------------------------------------------------------------------
DEFAULT_BOARDS: Dict[str, str] = {
    "M1": "benchmarks/data/m1_taishan_palm_board.json",
    "M2": "benchmarks/data/m2_cyberduck_board.json",
    "M3": "benchmarks/data/m3_rk3566_nas_board.json",
    "M4": "benchmarks/data/m4_taishan_rk3566_board.json",
}

# ---------------------------------------------------------------------------
# 网络类别 (类别级, 与具体网络名无关; 只用前缀/词元判定)
# ---------------------------------------------------------------------------
CLASS_GND = "gnd"
CLASS_POWER = "power"
CLASS_DIFF = "differential"
CLASS_SIGNAL = "signal"
CLASSES: Tuple[str, ...] = (CLASS_POWER, CLASS_GND, CLASS_DIFF, CLASS_SIGNAL)

# 地: 名字里带独立的地词元 (GND/VSS/AGND/DGND/PGND/GROUND)。
GND_NAME_RE = re.compile(r"(?:^|[_\-])(?:GND|VSS|AGND|DGND|PGND|GROUND)(?:[_\-\d]|$)", re.I)

# 电源词元: 常见电源轨前缀 (VCC/VDD/VIN/AVDD/DVDD/VBAT/VPP/VDDA/VCCA/VDDIO/VCCIO/VDDQ)。
POWER_TOKEN_RE = re.compile(
    r"(?:VCC|VDD|VIN|AVDD|DVDD|VBAT|VPP|VDDA|VCCA|VDDIO|VCCIO|VDDQ)", re.I)

# 整名就是一条电压轨: 5V / 12V / 3V3 / 1V2 / VBUS_5V / VCC_2V5 ...
RAIL_NAME_RE = re.compile(
    r"^(?:V(?:CC|DD|IN|BAT|PP|BUS|CCIO|DDIO|CCA|DDA))?"
    r"(?:[_\-]?\d+(?:\.\d+)?V\d*|[_\-]?\d*V\d+)$",
    re.I)
# 以电压记号结尾但前缀不是电源轨词 (HDMI_5V / DATA_3V3 / SATA_5V): 证据冲突, 不硬猜。
TRAILING_VOLT_RE = re.compile(r"(?:^|[_\-])\d+(?:\.\d+)?V\d*$", re.I)
# EasyEDA 自动命名网 ($1N302 / $13N37726): 名字里没有任何网类证据。
ANON_NET_RE = re.compile(r"^\$")

# 已知网类覆盖表 (按网络名前缀): 词元规则会误判的少数名字在这里显式纠正。
# 只写「这个名字属于哪一类」, 不写任何逐网线宽 -- 仍然是类别级规则。
CLASS_OVERRIDES: Tuple[Tuple[str, str, str], ...] = (
    # (网络名前缀, 类别, 理由)
    ("SARADC_VIN", CLASS_SIGNAL, "SAR ADC 的模拟输入, VIN 是输入信号不是电源轨"),
    ("VIN_ADC", CLASS_SIGNAL, "ADC 采样输入, 不是电源轨"),
)

# 差分对: 名字以 DP/DN 或 P/N (+可选数字) 结尾, 且存在对应的另一半。
DIFF_DP_DN_RE = re.compile(r"(DP|DN)(\d*)$", re.I)
DIFF_PN_RE = re.compile(r"([PN])(\d*)$")

# ---------------------------------------------------------------------------
# 线宽角色 / 颈缩
# ---------------------------------------------------------------------------
WIDTH_CLUSTER_TOL = 0.10     # 锚点聚类容差: 宽度 <= 锚点*(1+0.10) 视为同一档
TRUNK_MIN_SHARE = 0.20       # 一档线长占比 >= 0.20 才可能当干线
PAD_MARGIN_MIL = 5.0         # 焊盘外扩量 (再加线宽的一半) 判「端点落在焊盘上」
NECK_MAX_LEN_MIL = 400.0     # 颈缩连通块总长超过它就不算颈缩 (算支线)
ENDPOINT_TOL_MIL = 0.05      # 端点重合容差

# ---------------------------------------------------------------------------
# 层方向
# ---------------------------------------------------------------------------
DIRECTION_TOL_DEG = 15.0     # 与评测脚本 LAYER_DIR_TOL_DEG 一致
DIRECTION_MIN_SHARE = 0.65   # 主方向占比低于它不设方向 (蓝图要求)
SHARE_BASIS_TOTAL = "total"      # 分母 = H+V+D (该层总线长), 默认, 与评测脚本一致
SHARE_BASIS_HV_ONLY = "hv_only"  # 分母 = H+V, 备选口径

ROLE_TRUNK = "trunk"
ROLE_BRANCH = "branch"


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------
@dataclass
class Seg:
    net: str
    layer_index: int
    layer_name: str
    width: float
    length: float
    p0: Tuple[float, float]
    p1: Tuple[float, float]
    angle_deg: float          # atan2(|dy|,|dx|), 0..90
    is_arc: bool = False


@dataclass
class PadRect:
    net: str
    x: float
    y: float
    w: float
    h: float
    rotation_deg: float

    def contains(self, px: float, py: float, margin: float) -> bool:
        dx = px - self.x
        dy = py - self.y
        r = math.radians(self.rotation_deg)
        lx = dx * math.cos(r) + dy * math.sin(r)
        ly = -dx * math.sin(r) + dy * math.cos(r)
        return abs(lx) <= self.w / 2.0 + margin and abs(ly) <= self.h / 2.0 + margin


@dataclass
class BoardCopper:
    board: str
    source_path: str
    num_layers: int
    segs: List[Seg] = field(default_factory=list)
    pads: List[PadRect] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    min_width_mil: float = 0.0      # 板自身 design rule 的 trackWidthMinMil (路由期已知)
    rules: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 层映射 (与 gpurouter.core.ir.build_standard_stackup 同一口径, 本地实现保持脚本自包含)
# ---------------------------------------------------------------------------
def layer_index_map(num_layers: int) -> Dict[int, int]:
    """EasyEDA 铜层 id -> 层序号 (0 = 顶层, num_layers-1 = 底层)."""
    out = {1: 0, 2: num_layers - 1}
    for i in range(1, num_layers - 1):
        out[14 + i] = i
    return out


def layer_name(index: int, num_layers: int) -> str:
    if index == 0:
        return "TopLayer"
    if index == num_layers - 1:
        return "BottomLayer"
    return f"Inner{index}"


# ---------------------------------------------------------------------------
# 读板
# ---------------------------------------------------------------------------
def _arc_length(chord: float, arc_angle_deg: float) -> float:
    a = abs(float(arc_angle_deg))
    if a < 1e-6 or a >= 179.999:
        return chord
    r = chord / (2.0 * math.sin(math.radians(a) / 2.0))
    return r * math.radians(a)


def load_board(path: str | Path, board: str = "") -> BoardCopper:
    """读作者铜皮快照 (只读). 弧按弧长计, 方向按弦角计."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace")
    idx = raw.find("{")
    if idx < 0:
        raise ValueError(f"No JSON object in {p}")
    d = json.JSONDecoder().raw_decode(raw[idx:])[0]
    num_layers = int(d.get("copperLayers") or 2)
    id_map = layer_index_map(num_layers)
    copper = d.get("copper") or {}
    warnings: List[str] = []

    segs: List[Seg] = []
    for key, is_arc in (("lines", False), ("arcs", True)):
        for item in copper.get(key) or []:
            lid = item.get("layer")
            if lid not in id_map:
                warnings.append(f"unknown layer id {lid!r} skipped")
                continue
            x0 = float(item.get("startX", 0.0))
            y0 = float(item.get("startY", 0.0))
            x1 = float(item.get("endX", 0.0))
            y1 = float(item.get("endY", 0.0))
            chord = math.hypot(x1 - x0, y1 - y0)
            if chord < 1e-9:
                continue
            width = float(item.get("lineWidth") or 0.0)
            if width <= 0:
                warnings.append("segment without positive lineWidth skipped")
                continue
            length = _arc_length(chord, item.get("arcAngle", 0.0)) if is_arc else chord
            li = id_map[lid]
            segs.append(Seg(
                net=str(item.get("net") or ""),
                layer_index=li,
                layer_name=layer_name(li, num_layers),
                width=width,
                length=length,
                p0=(x0, y0), p1=(x1, y1),
                angle_deg=math.degrees(math.atan2(abs(y1 - y0), abs(x1 - x0))),
                is_arc=is_arc,
            ))

    pads: List[PadRect] = []
    for comp in d.get("components") or []:
        for pad in comp.get("pads") or []:
            try:
                w = float(pad.get("width") or 0.0)
                h = float(pad.get("height") or 0.0)
                if w <= 0 or h <= 0:
                    continue
                pads.append(PadRect(
                    net=str(pad.get("net") or ""),
                    x=float(pad.get("x", 0.0)), y=float(pad.get("y", 0.0)),
                    w=w, h=h, rotation_deg=float(pad.get("rotation") or 0.0)))
            except (TypeError, ValueError):
                warnings.append("unparsable pad skipped")

    name = board or p.stem.split("_")[0].upper()
    r_raw = d.get("rules") or {}
    min_w = float(r_raw.get("trackWidthMinMil") or 0.0)
    return BoardCopper(board=name, source_path=str(p), num_layers=num_layers,
                       segs=segs, pads=pads, warnings=warnings,
                       min_width_mil=min_w, rules=dict(r_raw))


# ---------------------------------------------------------------------------
# 网络分类
# ---------------------------------------------------------------------------
def _diff_base(net: str, known: Iterable[str]) -> Optional[str]:
    known_set = set(known)
    m = DIFF_DP_DN_RE.search(net)
    if m:
        base = net[: m.start()]
        other = base + ("DN" if m.group(1).upper() == "DP" else "DP") + m.group(2)
        if other in known_set:
            return base + m.group(2)
    m = DIFF_PN_RE.search(net)
    if m and m.start() > 0:
        base = net[: m.start()]
        other = base + ("N" if m.group(1).upper() == "P" else "P") + m.group(2)
        if other in known_set:
            return base + m.group(2)
    return None


def classify_net(net: str, known: Iterable[str]) -> Tuple[str, str]:
    """返回 (类别, 判定理由). 分不清的一律归一般信号并带理由, 供计数."""
    if not net:
        return CLASS_SIGNAL, "empty_name"
    for prefix, cls, why in CLASS_OVERRIDES:
        if net.upper().startswith(prefix.upper()):
            return cls, f"override:{why}"
    if GND_NAME_RE.search(net):
        return CLASS_GND, "gnd_token"
    if _diff_base(net, known):
        return CLASS_DIFF, "diff_pair"
    if POWER_TOKEN_RE.search(net) or RAIL_NAME_RE.match(net):
        return CLASS_POWER, "power_token_or_rail"
    if ANON_NET_RE.match(net):
        return CLASS_SIGNAL, "anonymous_name"
    if TRAILING_VOLT_RE.search(net):
        return CLASS_SIGNAL, "conflicting_voltage_suffix"
    return CLASS_SIGNAL, "default_signal"


def classify_board_nets(board: BoardCopper) -> Dict[str, Tuple[str, str]]:
    known = {s.net for s in board.segs if s.net}
    known |= {p.net for p in board.pads if p.net}
    return {n: classify_net(n, known) for n in sorted(known)}


# ---------------------------------------------------------------------------
# 线宽分档与角色
# ---------------------------------------------------------------------------
def cluster_widths(pairs: Sequence[Tuple[float, float]],
                   tol: float = WIDTH_CLUSTER_TOL) -> List[Dict[str, float]]:
    """锚点聚类. pairs = (宽度, 线长). 返回按宽度升序的档列表."""
    out: List[Dict[str, float]] = []
    anchor: Optional[float] = None
    cur: List[Tuple[float, float]] = []
    for w, ln in sorted(pairs, key=lambda t: t[0]):
        if anchor is None or w <= anchor * (1.0 + tol):
            if anchor is None:
                anchor = w
            cur.append((w, ln))
            continue
        out.append(_level_stat(anchor, cur))
        anchor = w
        cur = [(w, ln)]
    if cur and anchor is not None:
        out.append(_level_stat(anchor, cur))
    return out


def _level_stat(anchor: float, items: Sequence[Tuple[float, float]]) -> Dict[str, float]:
    tot = sum(ln for _w, ln in items)
    mean = sum(w * ln for w, ln in items) / tot if tot > 0 else anchor
    return {
        "anchor": anchor,
        "min_width": min(w for w, _ in items),
        "max_width": max(w for w, _ in items),
        "mean_width": mean,
        "length": tot,
    }


def _endpoints_key(pt: Tuple[float, float]) -> Tuple[int, int]:
    q = 1.0 / ENDPOINT_TOL_MIL
    return (int(round(pt[0] * q)), int(round(pt[1] * q)))


@dataclass
class NetRoles:
    net: str
    trunk_level: Dict[str, float]
    levels: List[Dict[str, float]]
    roles: List[str]                    # 与传入的 segs 一一对应
    neck_runs: List[Dict[str, float]]   # 每条颈缩: width / length / n_segments
    neck_rejected_too_long: int = 0


def assign_net_roles(net: str, segs: Sequence[Seg], pads: Sequence[PadRect]) -> NetRoles:
    """把一个网的铜皮段分成 trunk / branch, 并找出焊盘颈缩连通块."""
    levels = cluster_widths([(s.width, s.length) for s in segs])
    total = sum(lv["length"] for lv in levels) or 1.0
    trunk: Optional[Dict[str, float]] = None
    for lv in reversed(levels):                       # 由宽到窄
        if lv["length"] / total >= TRUNK_MIN_SHARE:
            trunk = lv
            break
    if trunk is None:
        trunk = max(levels, key=lambda lv: lv["length"])
    trunk_min = trunk["min_width"]
    roles = [ROLE_TRUNK if s.width >= trunk_min - 1e-9 else ROLE_BRANCH for s in segs]

    # --- 颈缩: branch 中同层同档相连、且端点落在焊盘上的连通块 ---
    branch_idx = [i for i, r in enumerate(roles) if r == ROLE_BRANCH]
    net_pads = [p for p in pads if p.net == net]
    neck_runs: List[Dict[str, float]] = []
    rejected = 0
    if branch_idx and net_pads:
        # 档号: 每个 branch 段所属的宽度档
        def level_of(w: float) -> int:
            for k, lv in enumerate(levels):
                if lv["min_width"] - 1e-9 <= w <= lv["max_width"] + 1e-9:
                    return k
            return -1

        buckets: Dict[Tuple[int, int], List[int]] = {}
        for i in branch_idx:
            buckets.setdefault((segs[i].layer_index, level_of(segs[i].width)), []).append(i)

        for (_layer, _lv), idxs in buckets.items():
            by_end: Dict[Tuple[int, int], List[int]] = {}
            for i in idxs:
                by_end.setdefault(_endpoints_key(segs[i].p0), []).append(i)
                by_end.setdefault(_endpoints_key(segs[i].p1), []).append(i)
            seen: set[int] = set()
            for start in idxs:
                if start in seen:
                    continue
                comp: List[int] = []
                stack = [start]
                seen.add(start)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for pt in (segs[cur].p0, segs[cur].p1):
                        for nb in by_end.get(_endpoints_key(pt), ()):
                            if nb not in seen:
                                seen.add(nb)
                                stack.append(nb)
                touches = False
                for i in comp:
                    margin = segs[i].width / 2.0 + PAD_MARGIN_MIL
                    for pt in (segs[i].p0, segs[i].p1):
                        if any(p.contains(pt[0], pt[1], margin) for p in net_pads):
                            touches = True
                            break
                    if touches:
                        break
                if not touches:
                    continue
                length = sum(segs[i].length for i in comp)
                if length > NECK_MAX_LEN_MIL:
                    rejected += 1
                    continue
                width = (sum(segs[i].width * segs[i].length for i in comp) / length
                         if length > 0 else segs[comp[0]].width)
                neck_runs.append({"width": width, "length": length, "n_segments": len(comp)})

    return NetRoles(net=net, trunk_level=trunk, levels=levels, roles=roles,
                    neck_runs=neck_runs, neck_rejected_too_long=rejected)


def board_net_roles(board: BoardCopper) -> Dict[str, NetRoles]:
    by_net: Dict[str, List[Seg]] = {}
    for s in board.segs:
        by_net.setdefault(s.net, []).append(s)
    pads_by_net: Dict[str, List[PadRect]] = {}
    for p in board.pads:
        pads_by_net.setdefault(p.net, []).append(p)
    return {n: assign_net_roles(n, ss, pads_by_net.get(n, []))
            for n, ss in sorted(by_net.items())}


# ---------------------------------------------------------------------------
# 学习
# ---------------------------------------------------------------------------
def _weighted_mean(pairs: Sequence[Tuple[float, float]]) -> Optional[float]:
    tot = sum(ln for _w, ln in pairs)
    if tot <= 0:
        return None
    return sum(w * ln for w, ln in pairs) / tot


def _width_dist(pairs: Sequence[Tuple[float, float]]) -> Dict[str, Any]:
    if not pairs:
        return {"n_segments": 0, "length_mil": 0.0, "p10": None, "median": None, "p90": None}
    ws = sorted(w for w, _ in pairs)
    tot = sum(ln for _w, ln in pairs)
    return {
        "n_segments": len(pairs),
        "length_mil": round(tot, 3),
        "p10": round(_percentile(ws, 10.0), 4),
        "median": round(statistics.median(ws), 4),
        "p90": round(_percentile(ws, 90.0), 4),
    }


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


def layer_direction_stats(board: BoardCopper) -> Dict[str, Dict[str, float]]:
    """每层按线长加权的 H/V/D 长度与占比 (层按名字)."""
    acc: Dict[str, Dict[str, float]] = {}
    for s in board.segs:
        if s.angle_deg <= DIRECTION_TOL_DEG:
            k = "H"
        elif s.angle_deg >= 90.0 - DIRECTION_TOL_DEG:
            k = "V"
        else:
            k = "D"
        d = acc.setdefault(s.layer_name, {"H": 0.0, "V": 0.0, "D": 0.0})
        d[k] += s.length
    out: Dict[str, Dict[str, float]] = {}
    for name, d in acc.items():
        total = d["H"] + d["V"] + d["D"]
        hv = d["H"] + d["V"]
        dom = "H" if d["H"] >= d["V"] else "V"
        out[name] = {
            "length_mil": round(total, 3),
            "h_mil": round(d["H"], 3),
            "v_mil": round(d["V"], 3),
            "d_mil": round(d["D"], 3),
            "h_share": round(d["H"] / total, 4) if total > 0 else 0.0,
            "v_share": round(d["V"] / total, 4) if total > 0 else 0.0,
            "d_share": round(d["D"] / total, 4) if total > 0 else 0.0,
            "dominant_raw": dom,
            "share_total": round(max(d["H"], d["V"]) / total, 4) if total > 0 else 0.0,
            "share_hv_only": round(max(d["H"], d["V"]) / hv, 4) if hv > 0 else 0.0,
        }
    return out


def _learn_scale(boards: Sequence[BoardCopper]) -> Dict[str, Any]:
    """辅助字段: 各类线宽相对「本板最小线宽 (design rule trackWidthMinMil)」的比值.

    作者的绝对线宽跟着每块板自己的制板规则走 (M2 最小 7.87 mil, M3/M4 约 4 mil),
    直接搬绝对值不可迁移; 比值跨板更稳. 路由期 board.rules.track_width_min 是已知量,
    钩子可以按 ratio * 本板最小线宽 取目标宽. 这只是辅助字段, 不参与上面的主判定.
    """
    usable = [b for b in boards if b.min_width_mil > 0]
    ratio: Dict[str, Dict[str, Optional[float]]] = {}
    for cls in CLASSES:
        row: Dict[str, Optional[float]] = {}
        for role in (ROLE_TRUNK, ROLE_BRANCH):
            num = den = 0.0
            for b in usable:
                cats = classify_board_nets(b)
                roles_by_net = board_net_roles(b)
                for net, roles in roles_by_net.items():
                    if cats.get(net, (CLASS_SIGNAL, ""))[0] != cls:
                        continue
                    segs = [s for s in b.segs if s.net == net]
                    for s, r in zip(segs, roles.roles):
                        if r == role:
                            num += s.width * s.length
                            den += s.length
            row[role] = round(num / den / _mean_min_width(usable), 4) if den > 0 and usable else None
        ratio[cls] = row
    return {
        "note": ("线宽 / 本板最小线宽 的线长加权比值; 用法 = ratio * 目标板 design rule 的 "
                 "trackWidthMinMil. 辅助字段, 主规则仍是 netclass 里的绝对 mil 值"),
        "learned_boards_min_track_mil": {b.board: b.min_width_mil for b in usable},
        "mean_min_track_mil": round(_mean_min_width(usable), 4) if usable else None,
        "ratio_over_min_track": ratio,
    }


def _mean_min_width(boards: Sequence[BoardCopper]) -> float:
    vals = [b.min_width_mil for b in boards if b.min_width_mil > 0]
    return sum(vals) / len(vals) if vals else 0.0


# ---------------------------------------------------------------------------
# 默认三档线宽表 / 默认层方向 / 板级解析 (纯函数, 不读盘, 不布线)
# ---------------------------------------------------------------------------
# 依据: scratch/acceptance_criteria_zhinang_20261218.md 第二部分
# 「默认三档线宽表 (没有作者参考时用)」与「默认层方向」.
# 这些函数只做算术, 供路由期钩子或集成脚本直接调用.
DEFAULT_TABLE_REL_PATH = "benchmarks/rules/default_width_tiers.json"
DEFAULT_SIGNAL_MIL = 5.12        # 信号档基准 (四块板全学的 signal 干线宽)
DEFAULT_POWER_BRANCH_MIL = 10.92  # 电源支线档基准
DEFAULT_POWER_TRUNK_MIL = 12.08   # 电源干线档基准
DIFF_BASE_MIL = 4.0              # 差分对基准宽 (不随表放大)
TIER_SIGNAL = "signal"
TIER_POWER_BRANCH = "power_branch"
TIER_POWER_TRUNK = "power_trunk"
TIER_KEYS: Tuple[str, ...] = (TIER_SIGNAL, TIER_POWER_BRANCH, TIER_POWER_TRUNK)
#: 板文件里只取铜层数与 rules 对象 (不整份解析, 省内存).
_COPPER_LAYERS_RE = re.compile(r'"copperLayers"\s*:\s*(\d+)')
_RULES_OBJ_RE = re.compile(r'"rules"\s*:\s*(\{[^{}]*\})')
#: 放大后非信号档取整到 0.1 mil (智囊口径: M2 得 7.87 / 16.8 / 18.6).
SCALED_TIER_ROUND_MIL = 1


def default_width_tiers() -> Dict[str, Any]:
    """静态默认三档线宽表 (与学规则脚本的规则 JSON 同字段, 钩子不用区分两种文件).

    基准值 mil: 信号 5.12 / 电源支线 10.92 / 电源干线 12.08; 差分对基准 4.0
    (差分对不随表放大, 见 resolve_differential_width).
    netclass 只写钩子会读的 trunk_width_mil / branch_width_mil; 不写 neck_width_mil,
    钩子于是退回它自己的 default_neck_w (base_neck_w), 不会被一个跨板的颈缩值污染.
    """
    return {
        "_doc": "默认三档线宽表 (没有作者参考时用); 字段与 rules_*.json 一致, 钩子无需区分",
        "schema_version": "author_rules/1",
        "unit": "mil",
        "kind": "default_table",
        "source": "scratch/acceptance_criteria_zhinang_20261218.md 第二部分 默认三档线宽表",
        "learned_from_boards": [],
        "width_tiers": {
            TIER_SIGNAL: DEFAULT_SIGNAL_MIL,
            TIER_POWER_BRANCH: DEFAULT_POWER_BRANCH_MIL,
            TIER_POWER_TRUNK: DEFAULT_POWER_TRUNK_MIL,
            "note": ("默认表基准值; 实际使用前必须过 resolve_width_tiers 按本板规则最小线宽"
                     "放大并夹到本板该类规则最小线宽之上"),
        },
        "netclass": {
            CLASS_SIGNAL: {"trunk_width_mil": DEFAULT_SIGNAL_MIL,
                           "branch_width_mil": DEFAULT_SIGNAL_MIL},
            CLASS_POWER: {"trunk_width_mil": DEFAULT_POWER_TRUNK_MIL,
                          "branch_width_mil": DEFAULT_POWER_BRANCH_MIL},
            CLASS_GND: {"trunk_width_mil": DEFAULT_POWER_BRANCH_MIL,
                        "branch_width_mil": DEFAULT_POWER_BRANCH_MIL},
            CLASS_DIFF: {"trunk_width_mil": DIFF_BASE_MIL,
                         "branch_width_mil": DIFF_BASE_MIL},
        },
        "differential_base_mil": DIFF_BASE_MIL,
        "classes": list(CLASSES),
    }


def load_default_table(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """读默认表 JSON; 读不到就返回内置的 default_width_tiers()."""
    p = Path(path) if path is not None else REPO_ROOT / DEFAULT_TABLE_REL_PATH
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default_width_tiers()
    return raw if isinstance(raw, dict) else default_width_tiers()


def _tier_base(default_table: Dict[str, Any], key: str) -> float:
    wt = default_table.get("width_tiers") if isinstance(default_table, dict) else None
    if not isinstance(wt, dict):
        wt = default_width_tiers()["width_tiers"]
    v = wt.get(key)
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"default table width_tiers[{key!r}] missing or not a number: {v!r}")
    if f <= 0:
        raise ValueError(f"default table width_tiers[{key!r}] must be > 0, got {f!r}")
    return f


def resolve_width_tiers(
    default_table: Dict[str, Any],
    rule_min_width_mil: float,
    class_min_width_mil: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """默认表 -> 这块板实际用的三档线宽 (mil). 纯函数.

    规则 (验收清单第二部分):
      1. 板的规则最小线宽 > 信号档时, 整表乘以「规则最小线宽 ÷ 信号档」;
      2. 任何一档都不得低于本板该类规则的最小线宽 (class_min_width_mil, 缺省 = 规则最小线宽);
      3. 不放大 (规则最小线宽 <= 信号档) 时三档原样返回, 一个字节都不改.

    取整: 放大后电源两档取整到 0.1 mil (M2: 7.87 -> 16.8 / 18.6);
    信号档放大后恰等于规则最小线宽本身 (7.87), 不做 0.1 取整, 否则会被抬到 7.9.
    """
    lo = float(rule_min_width_mil or 0.0)
    floors = {k: lo for k in TIER_KEYS}
    if isinstance(class_min_width_mil, dict):
        for k, v in class_min_width_mil.items():
            if k in floors:
                try:
                    floors[k] = max(lo, float(v))
                except (TypeError, ValueError):
                    continue
    sig0 = _tier_base(default_table, TIER_SIGNAL)
    ratio = lo / sig0 if lo > sig0 else 1.0
    out: Dict[str, float] = {}
    for key in TIER_KEYS:
        base = _tier_base(default_table, key)
        if ratio == 1.0:
            v = base
        elif key == TIER_SIGNAL:
            v = round(base * ratio, 4)
        else:
            v = round(base * ratio, SCALED_TIER_ROUND_MIL)
        out[key] = max(v, floors[key])
    return out


def resolve_differential_width(rule_min_width_mil: float,
                               base_mil: float = DIFF_BASE_MIL) -> float:
    """差分对线宽 (mil) = max(base_mil, 本板规则最小线宽); 不随默认表放大."""
    try:
        lo = float(rule_min_width_mil or 0.0)
    except (TypeError, ValueError):
        lo = 0.0
    return max(float(base_mil), lo)


def default_layer_directions(layer_names: Sequence[str]) -> Dict[str, Optional[str]]:
    """默认层方向: 按叠层奇偶交替横竖, 顶层和底层不设. 纯函数.

    输入 = 叠层次序的层名列表 (自顶向下). 输出 = {层名: "H" / "V" / None}.
    第一个内层 (叠层序号 1) 走 H, 之后逐层交替; 叠层序号 0 (顶层) 与
    最后一个 (底层) 恒为 None.
    """
    names = [str(n) for n in layer_names]
    out: Dict[str, Optional[str]] = {}
    last = len(names) - 1
    for i, name in enumerate(names):
        if i == 0 or i == last:
            out[name] = None
        else:
            out[name] = "H" if (i % 2 == 1) else "V"
    return out


def resolve_board_rules(
    default_table: Dict[str, Any],
    rule_min_width_mil: float,
    layer_names: Sequence[str],
    class_min_width_mil: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """默认表 + 本板规则 -> 这块板默认模式用的规则 JSON (与学规则 JSON 同字段).

    layer_prefs 每层只有 direction; share / strength 为 None / 0.0, 因为默认方向
    不是学出来的, 没有占比可言 (钩子只读 direction, 读 share 只用于遥测).
    """
    tiers = resolve_width_tiers(default_table, rule_min_width_mil, class_min_width_mil)
    diff_w = resolve_differential_width(rule_min_width_mil)
    dirs = default_layer_directions(layer_names)
    rules = json.loads(json.dumps(default_table, ensure_ascii=False))
    rules["kind"] = "default_table_resolved"
    rules["rule_min_width_mil"] = float(rule_min_width_mil or 0.0)
    rules["class_min_width_mil"] = {
        k: float(v) for k, v in (class_min_width_mil or {}).items() if k in TIER_KEYS}
    rules["width_tiers"] = dict(tiers)
    rules["width_tiers"]["note"] = (
        "已按本板规则最小线宽 %.4f mil 放大并夹到该类规则最小线宽之上" % float(rule_min_width_mil or 0.0))
    rules["netclass"] = {
        CLASS_SIGNAL: {"trunk_width_mil": tiers[TIER_SIGNAL],
                       "branch_width_mil": tiers[TIER_SIGNAL]},
        CLASS_POWER: {"trunk_width_mil": tiers[TIER_POWER_TRUNK],
                      "branch_width_mil": tiers[TIER_POWER_BRANCH]},
        CLASS_GND: {"trunk_width_mil": tiers[TIER_POWER_BRANCH],
                    "branch_width_mil": tiers[TIER_POWER_BRANCH]},
        CLASS_DIFF: {"trunk_width_mil": diff_w, "branch_width_mil": diff_w},
    }
    rules["differential_width_mil"] = diff_w
    rules["layer_prefs"] = {
        name: {"direction": d, "share": None, "strength": 0.0,
               "source": "default_stackup_parity"}
        for name, d in dirs.items()
    }
    return rules


def write_rules_json(rules: Dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def read_board_rule_summary(path: str | Path) -> Dict[str, Any]:
    """只读板文件里的 rules 与叠层 (不解析铜皮, 省内存).

    不做整份 JSON 解析: 只在原文里正则找 copperLayers 与 rules 对象,
    内存紧张时 (整机只剩几百 MB) 不会因为读一块 10 MB 的板而爆掉.
    """
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="replace")
    m_n = _COPPER_LAYERS_RE.search(raw)
    n = int(m_n.group(1)) if m_n else 2
    m_r = _RULES_OBJ_RE.search(raw)
    r_raw: Dict[str, Any] = {}
    if m_r:
        try:
            cand = json.loads(m_r.group(1))
            if isinstance(cand, dict):
                r_raw = cand
        except ValueError:
            r_raw = {}
    return {
        "num_layers": n,
        "layer_names": [layer_name(i, n) for i in range(n)],
        "rules": dict(r_raw),
        "track_width_min_mil": float(r_raw.get("trackWidthMinMil") or 0.0),
        "track_width_default_mil": float(r_raw.get("trackWidthMil") or 0.0),
        "power_width_default_mil": float(r_raw.get("powerWidthMil") or 0.0),
    }


def emit_resolved_default_tables(board_specs: Sequence[str], out_dir: Path,
                                 default_table: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """每块板一份「默认表已按本板规则解析好」的规则 JSON (钩子可直接当规则文件读)."""
    table = default_table if isinstance(default_table, dict) else default_width_tiers()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {"default_table": DEFAULT_TABLE_REL_PATH, "boards": {}}
    for spec in board_specs:
        path, name = _resolve_board_spec(spec)
        if not path.exists():
            print(f"[skip] 找不到 {path}", file=sys.stderr)
            continue
        info = read_board_rule_summary(path)
        rules = resolve_board_rules(table, info["track_width_min_mil"], info["layer_names"])
        rules["board"] = name
        rules["source_path"] = str(path)
        out_path = write_rules_json(rules, out_dir / f"rules_default_{name}.json")
        results["boards"][name] = {
            "rules_path": str(out_path),
            "rule_min_width_mil": info["track_width_min_mil"],
            "width_tiers": {k: rules["width_tiers"][k] for k in TIER_KEYS},
            "differential_width_mil": rules["differential_width_mil"],
            "layer_direction": {n: e["direction"] for n, e in rules["layer_prefs"].items()},
        }
    return results


# ---------------------------------------------------------------------------
# 同板模式 (--same-board): 线宽是同板学到的; 层方向不看占比
# ---------------------------------------------------------------------------
SAME_BOARD_DIRECTION_BASIS = "hv_only_max_no_gate"


def learn_same_board_rules(board: BoardCopper) -> Dict[str, Any]:
    """同板模式规则: 线宽来自本板自己; 层方向每层只在 H/V 里取较大者.

    与留一板 / 全学版本的差别只在层方向: 不看占比门槛 (direction_min_share 不参与),
    45° 段 (D) 不参与, 顶层和底层也照设. 线宽口径与默认模式完全一致.
    """
    rules = learn_rules([board], share_basis=SHARE_BASIS_HV_ONLY)
    stats = layer_direction_stats(board)
    layers: Dict[str, Any] = {}
    for name in sorted(stats):
        st = stats[name]
        hv = st["h_mil"] + st["v_mil"]
        dom = st["dominant_raw"] if hv > 0 else None
        layers[name] = {
            "direction": dom,
            "share": st["share_hv_only"],
            "strength": st["share_hv_only"],
            "dominant_raw": st["dominant_raw"],
            "share_total": st["share_total"],
            "share_hv_only": st["share_hv_only"],
            "alt_direction_if_other_basis": dom,
            "h_mil": st["h_mil"],
            "v_mil": st["v_mil"],
            "d_mil": st["d_mil"],
            "length_mil": st["length_mil"],
            "direction_basis": SAME_BOARD_DIRECTION_BASIS,
        }
    rules["layer_prefs"] = layers
    rules["same_board"] = True
    rules["direction_basis"] = SAME_BOARD_DIRECTION_BASIS
    rules["held_out_board"] = None
    rules["usage"] = ("同板模式: 线宽与层方向都来自 %s 自己的作者铜皮; "
                      "层方向不看占比, 每层只在 H/V 里取较大者, 顶层底层也设" % board.board)
    return rules


def _resolve_board_spec(spec: str) -> Tuple[Path, str]:
    if spec in DEFAULT_BOARDS:
        return REPO_ROOT / DEFAULT_BOARDS[spec], spec
    p = Path(spec)
    return p, p.stem.split("_")[0].upper()


def run_same_board(board_specs: Sequence[str], out_dir: Path) -> Dict[str, Any]:
    """每块板各出一份同板模式规则 JSON (一次只读一块板, 省内存)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {"direction_basis": SAME_BOARD_DIRECTION_BASIS, "boards": {}}
    for spec in board_specs:
        path, name = _resolve_board_spec(spec)
        if not path.exists():
            print(f"[skip] 找不到 {path}", file=sys.stderr)
            continue
        board = load_board(path, name)
        rules = learn_same_board_rules(board)
        out_path = write_rules_json(rules, out_dir / f"rules_same_board_{name}.json")
        results["boards"][name] = {
            "rules_path": str(out_path),
            "width_tiers": {k: rules["width_tiers"][k] for k in TIER_KEYS},
            "layer_direction": {n: e["direction"] for n, e in rules["layer_prefs"].items()},
        }
        del board, rules
    write_rules_json(results, out_dir / "same_board_summary.json")
    return results


_FIELD_DOC_PLACEHOLDER = None
def learn_rules(boards: Sequence[BoardCopper],
                share_basis: str = SHARE_BASIS_TOTAL) -> Dict[str, Any]:
    """从若干块板学类别级线宽规则与每层主方向. 纯 CPU, 只读."""
    if share_basis not in (SHARE_BASIS_TOTAL, SHARE_BASIS_HV_ONLY):
        raise ValueError(f"unknown share_basis {share_basis!r}")

    trunk_pairs: Dict[str, List[Tuple[float, float]]] = {c: [] for c in CLASSES}
    branch_pairs: Dict[str, List[Tuple[float, float]]] = {c: [] for c in CLASSES}
    neck_pairs: Dict[str, List[Tuple[float, float]]] = {c: [] for c in CLASSES}
    neck_runs: Dict[str, List[Dict[str, float]]] = {c: [] for c in CLASSES}
    neck_rejected: Dict[str, int] = {c: 0 for c in CLASSES}
    net_count: Dict[str, int] = {c: 0 for c in CLASSES}
    nets_with_branch: Dict[str, int] = {c: 0 for c in CLASSES}
    nets_with_neck: Dict[str, int] = {c: 0 for c in CLASSES}
    unclassified: Dict[str, int] = {}
    unclassified_len = 0.0
    per_board: Dict[str, Any] = {}

    for b in boards:
        cats = classify_board_nets(b)
        roles_by_net = board_net_roles(b)
        b_unclassified = 0
        for net, (cls, why) in cats.items():
            if why in ("anonymous_name", "conflicting_voltage_suffix", "empty_name"):
                b_unclassified += 1
                unclassified[why] = unclassified.get(why, 0) + 1
            net_count[cls] += 1
        for net, roles in roles_by_net.items():
            cls, why = cats.get(net, (CLASS_SIGNAL, "default_signal"))
            segs = [s for s in b.segs if s.net == net]
            if why in ("anonymous_name", "conflicting_voltage_suffix", "empty_name"):
                unclassified_len += sum(s.length for s in segs)
            if any(r == ROLE_BRANCH for r in roles.roles):
                nets_with_branch[cls] += 1
            if roles.neck_runs:
                nets_with_neck[cls] += 1
            for s, r in zip(segs, roles.roles):
                (trunk_pairs if r == ROLE_TRUNK else branch_pairs)[cls].append((s.width, s.length))
            for run in roles.neck_runs:
                neck_runs[cls].append(run)
                neck_pairs[cls].append((run["width"], run["length"]))
            neck_rejected[cls] += roles.neck_rejected_too_long
        per_board[b.board] = {
            "source_path": b.source_path,
            "num_layers": b.num_layers,
            "n_segments": len(b.segs),
            "total_length_mil": round(sum(s.length for s in b.segs), 3),
            "n_pads": len(b.pads),
            "min_track_width_rule_mil": b.min_width_mil,
            "unclassified_nets": b_unclassified,
            "warnings": sorted(set(b.warnings))[:20],
        }

    netclass: Dict[str, Any] = {}
    for cls in CLASSES:
        trunk_w = _weighted_mean(trunk_pairs[cls])
        branch_w = _weighted_mean(branch_pairs[cls])
        neck_w = _weighted_mean(neck_pairs[cls])
        runs = neck_runs[cls]
        neck_len = (sum(r["length"] for r in runs) / len(runs)) if runs else None
        neck_med = statistics.median([r["length"] for r in runs]) if runs else None
        netclass[cls] = {
            "n_nets": net_count[cls],
            "trunk_width_mil": round(trunk_w, 4) if trunk_w is not None else None,
            "branch_width_mil": round(branch_w, 4) if branch_w is not None else None,
            "neck_width_mil": round(neck_w, 4) if neck_w is not None else None,
            "neck_length_mil": round(neck_len, 4) if neck_len is not None else None,
            "neck_length_median_mil": round(neck_med, 4) if neck_med is not None else None,
            "neck_run_count": len(runs),
            "neck_rejected_too_long": neck_rejected[cls],
            "nets_with_branch": nets_with_branch[cls],
            "nets_with_neck": nets_with_neck[cls],
            "trunk_segments": _width_dist(trunk_pairs[cls]),
            "branch_segments": _width_dist(branch_pairs[cls]),
            "neck_segments": _width_dist(neck_pairs[cls]),
        }

    # 三个线宽档 (路由期最多 3 档: 信号 / 电源支线 / 电源干线), 方便钩子直接取用.
    sig = netclass[CLASS_SIGNAL]["trunk_width_mil"]
    pb = netclass[CLASS_POWER]["branch_width_mil"]
    pt = netclass[CLASS_POWER]["trunk_width_mil"]
    tiers = {
        "signal": sig,
        "power_branch": pb if pb is not None else pt,
        "power_trunk": pt,
        "note": ("power_branch 为 null 时表示作者铜皮里没观察到电源支线, 这里退回干线宽; "
                 "gnd / differential 没有单独档, 钩子按 netclass 里各自的 trunk/branch 取值"),
    }

    # 每层方向: 多块板同名层按线长合并后再判占比.
    merged: Dict[str, Dict[str, float]] = {}
    for b in boards:
        for name, st in layer_direction_stats(b).items():
            d = merged.setdefault(name, {"H": 0.0, "V": 0.0, "D": 0.0})
            d["H"] += st["h_mil"]
            d["V"] += st["v_mil"]
            d["D"] += st["d_mil"]
    layers: Dict[str, Any] = {}
    for name in sorted(merged):
        d = merged[name]
        total = d["H"] + d["V"] + d["D"]
        hv = d["H"] + d["V"]
        dom = "H" if d["H"] >= d["V"] else "V"
        share_total = max(d["H"], d["V"]) / total if total > 0 else 0.0
        share_hv = max(d["H"], d["V"]) / hv if hv > 0 else 0.0
        share = share_total if share_basis == SHARE_BASIS_TOTAL else share_hv
        layers[name] = {
            "direction": dom if share >= DIRECTION_MIN_SHARE else None,
            "share": round(share, 4),
            "strength": round(share, 4) if share >= DIRECTION_MIN_SHARE else 0.0,
            "dominant_raw": dom,
            "share_total": round(share_total, 4),
            "share_hv_only": round(share_hv, 4),
            "alt_direction_if_other_basis": (
                dom if (share_hv if share_basis == SHARE_BASIS_TOTAL else share_total)
                >= DIRECTION_MIN_SHARE else None),
            "h_mil": round(d["H"], 3),
            "v_mil": round(d["V"], 3),
            "d_mil": round(d["D"], 3),
            "length_mil": round(total, 3),
        }

    aux_scale = _learn_scale(boards)

    rules = {
        "_doc": _FIELD_DOC,
        "schema_version": "author_rules/1",
        "unit": "mil",
        "learned_from_boards": [b.board for b in boards],
        "share_basis": share_basis,
        "direction_min_share": DIRECTION_MIN_SHARE,
        "direction_tol_deg": DIRECTION_TOL_DEG,
        "width_cluster_tol": WIDTH_CLUSTER_TOL,
        "trunk_min_share": TRUNK_MIN_SHARE,
        "neck_max_len_mil": NECK_MAX_LEN_MIL,
        "pad_margin_mil": PAD_MARGIN_MIL,
        "classes": list(CLASSES),
        "netclass": netclass,
        "width_tiers": tiers,
        "layer_prefs": layers,
        "scale_hints": aux_scale,
        "unclassified": {
            "note": "分不清的网络已并入 signal 计数, 这里只统计数量",
            "net_count_by_reason": unclassified,
            "unclassified_length_mil": round(unclassified_len, 3),
        },
        "boards": per_board,
    }
    _assert_no_net_names(rules, boards)
    return rules


_FIELD_DOC = {
    "netclass.<类别>": "类别 = power / gnd / differential / signal, 由网络名前缀与词元判定 (见脚本顶部常量)",
    "netclass.<类别>.trunk_width_mil": "干线宽 (mil), 该类全部干线段线宽的线长加权平均; null = 无样本",
    "netclass.<类别>.branch_width_mil": "支线宽 (mil), 该类全部支线段线宽的线长加权平均; null = 该类没观察到支线",
    "netclass.<类别>.neck_width_mil": "焊盘颈缩宽 (mil), 该类全部颈缩段线宽的线长加权平均; null = 没观察到颈缩",
    "netclass.<类别>.neck_length_mil": "颈缩长度 (mil), 每次颈缩连通块总长的算术平均; null = 没观察到颈缩",
    "netclass.<类别>.neck_length_median_mil": "同上, 中位数 (供参考)",
    "netclass.<类别>.neck_run_count": "颈缩出现次数",
    "netclass.<类别>.neck_rejected_too_long": "超过 neck_max_len_mil 被判为支线而不是颈缩的连通块数",
    "netclass.<类别>.nets_with_branch / nets_with_neck": "该类里观察到支线 / 颈缩的网络数",
    "netclass.<类别>.trunk_segments / branch_segments / neck_segments":
        "样本量与线宽分布 (n_segments, length_mil, p10, median, p90)",
    "width_tiers": "路由期最多 3 档线宽的便捷取值: signal / power_branch / power_trunk (mil)",
    "layer_prefs.<层名>.direction": "该层主方向 'H' / 'V'; null = 占比低于 direction_min_share, 不设方向",
    "layer_prefs.<层名>.share": "主方向线长占比 (0..1), 判定用的口径由 share_basis 决定",
    "layer_prefs.<层名>.strength": "强度 = share (达标时), 未达标为 0; 钩子用它缩放 wrong_way_penalty",
    "layer_prefs.<层名>.dominant_raw": "不看门槛时线长更长的一向 (仅供参考)",
    "layer_prefs.<层名>.share_total / share_hv_only": "两种分母口径的占比: total = H+V+D, hv_only = H+V",
    "layer_prefs.<层名>.alt_direction_if_other_basis": "换另一种分母口径时该层会不会设方向 (供定夺)",
    "layer_prefs.<层名>.h_mil / v_mil / d_mil / length_mil": "该层 H/V/D 线长与总线长",
    "unclassified": "分不清的网络 (匿名网 / 电压后缀冲突) 数量, 它们已并入 signal",
    "scale_hints": ("辅助字段: 各类线宽相对本板最小线宽 (design rule trackWidthMinMil) 的比值; "
                    "作者绝对线宽随各板制板规则变化, 跨板搬绝对值不可靠, 比值口径更稳"),
    "scale_hints.ratio_over_min_track.<类别>.trunk / .branch":
        "该类干线 / 支线线宽除以学习板平均最小线宽的线长加权比值; 用法 = ratio * 目标板最小线宽",
    "boards": "每块学习板的来源路径与规模",
    "防泄题": "本文件只含类别级数字, 不含任何网络名或逐网宽度",
}


def _assert_no_net_names(rules: Dict[str, Any], boards: Sequence[BoardCopper]) -> None:
    blob = json.dumps(rules, ensure_ascii=False)
    for b in boards:
        for s in b.segs:
            if s.net and len(s.net) >= 3 and s.net in blob:
                raise AssertionError(f"net name leaked into rules JSON: {s.net!r}")


# ---------------------------------------------------------------------------
# 验证
# ---------------------------------------------------------------------------
def _coverage(pairs: Sequence[Tuple[float, float]], rule_width: Optional[float]) -> Dict[str, Any]:
    """pairs = (作者线宽, 线长). 相对误差以学到的规则宽度为基准."""
    total = sum(ln for _w, ln in pairs)
    if not pairs or rule_width is None or rule_width <= 0 or total <= 0:
        return {"total_length_mil": round(total, 3), "within_10pct": None,
                "within_20pct": None, "rule_width_mil": rule_width}
    w10 = sum(ln for w, ln in pairs if abs(w - rule_width) / rule_width <= 0.10 + 1e-12)
    w20 = sum(ln for w, ln in pairs if abs(w - rule_width) / rule_width <= 0.20 + 1e-12)
    return {
        "total_length_mil": round(total, 3),
        "rule_width_mil": round(rule_width, 4),
        "within_10pct": round(w10 / total, 4),
        "within_20pct": round(w20 / total, 4),
    }


def evaluate(rules: Dict[str, Any], board: BoardCopper) -> Dict[str, Any]:
    """用学到的规则套被留出板的作者铜皮: 长度加权覆盖率 + 每层主方向是否一致."""
    cats = classify_board_nets(board)
    roles_by_net = board_net_roles(board)
    segs_by_net: Dict[str, List[Seg]] = {}
    for s in board.segs:
        segs_by_net.setdefault(s.net, []).append(s)

    per_class: Dict[str, Dict[str, List[Tuple[float, float]]]] = {
        c: {"trunk": [], "branch": [], "all": []} for c in CLASSES}
    for net, roles in roles_by_net.items():
        cls, _why = cats.get(net, (CLASS_SIGNAL, "default_signal"))
        for s, r in zip(segs_by_net[net], roles.roles):
            per_class[cls][r].append((s.width, s.length))
            per_class[cls]["all"].append((s.width, s.length))

    nc = rules["netclass"]
    out_classes: Dict[str, Any] = {}
    all_pairs: List[Tuple[float, float]] = []
    trunk_all: List[Tuple[float, float]] = []
    branch_all: List[Tuple[float, float]] = []
    for cls in CLASSES:
        t_rule = nc[cls]["trunk_width_mil"]
        b_rule = nc[cls]["branch_width_mil"]
        b_eff = b_rule if b_rule is not None else t_rule      # 没学到支线时退回干线宽
        tp = per_class[cls]["trunk"]
        bp = per_class[cls]["branch"]
        ap = per_class[cls]["all"]
        out_classes[cls] = {
            "trunk": _coverage(tp, t_rule),
            "branch": _coverage(bp, b_eff),
            "all_vs_trunk_rule": _coverage(ap, t_rule),
            "branch_rule_used_mil": b_eff,
            "branch_rule_missing": b_rule is None,
        }
        all_pairs.extend(ap)
        trunk_all.extend(tp)
        branch_all.extend(bp)

    # 颈缩段单独看, 由 _neck_coverage 按类别规则统计.
    # 层方向一致性
    author_layers = layer_direction_stats(board)
    learned = rules["layer_prefs"]
    layer_rows: Dict[str, Any] = {}
    n_set = n_match = 0
    for name, st in sorted(author_layers.items()):
        rule = learned.get(name)
        author_dom = st["dominant_raw"]
        author_share = (st["share_total"] if rules["share_basis"] == SHARE_BASIS_TOTAL
                        else st["share_hv_only"])
        author_passes = author_share >= rules["direction_min_share"]
        if rule is None:
            layer_rows[name] = {
                "learned_direction": None, "learned_share": None,
                "author_dominant_raw": author_dom, "author_share": round(author_share, 4),
                "author_passes_gate": author_passes,
                "status": "no_learned_layer (stack mismatch)",
            }
            continue
        ld = rule["direction"]
        if ld is None:
            status = "consistent_both_unset" if not author_passes else "rule_unset_author_directional"
        else:
            n_set += 1
            if ld == author_dom:
                n_match += 1
                status = "match"
            else:
                status = "mismatch"
        layer_rows[name] = {
            "learned_direction": ld, "learned_share": rule["share"],
            "author_dominant_raw": author_dom, "author_share": round(author_share, 4),
            "author_passes_gate": author_passes,
            "status": status,
        }

    return {
        "board": board.board,
        "source_path": board.source_path,
        "learned_from_boards": rules["learned_from_boards"],
        "coverage_overall": _overall(rules, cats, roles_by_net, segs_by_net),
        "coverage_overall_scaled_by_min_track": _overall_scaled(rules, board, cats,
                                                                roles_by_net, segs_by_net),
        "coverage_by_class": out_classes,
        "layer_direction": layer_rows,
        "layer_direction_summary": {
            "layers_compared": sum(1 for r in layer_rows.values() if r["learned_share"] is not None),
            "layers_with_learned_direction": n_set,
            "layers_matching_author": n_match,
        },
        "neck_coverage": _neck_coverage(rules, board, cats, roles_by_net),
    }


def _overall(rules, cats, roles_by_net, segs_by_net) -> Dict[str, Any]:
    """整板覆盖率: 每段按自己类别与角色的规则宽度判定."""
    nc = rules["netclass"]
    total = w10 = w20 = 0.0
    for net, roles in roles_by_net.items():
        cls, _ = cats.get(net, (CLASS_SIGNAL, "default_signal"))
        t_rule = nc[cls]["trunk_width_mil"]
        b_rule = nc[cls]["branch_width_mil"]
        b_eff = b_rule if b_rule is not None else t_rule
        for s, r in zip(segs_by_net[net], roles.roles):
            rule = t_rule if r == ROLE_TRUNK else b_eff
            if rule is None or rule <= 0:
                continue
            total += s.length
            err = abs(s.width - rule) / rule
            if err <= 0.10 + 1e-12:
                w10 += s.length
            if err <= 0.20 + 1e-12:
                w20 += s.length
    if total <= 0:
        return {"total_length_mil": 0.0, "within_10pct": None, "within_20pct": None}
    return {
        "total_length_mil": round(total, 3),
        "within_10pct": round(w10 / total, 4),
        "within_20pct": round(w20 / total, 4),
    }


def _overall_scaled(rules: Dict[str, Any], board: BoardCopper,
                    cats: Dict[str, Tuple[str, str]],
                    roles_by_net: Dict[str, NetRoles],
                    segs_by_net: Dict[str, List[Seg]]) -> Dict[str, Any]:
    """辅助口径: 规则宽度换成 scale_hints.ratio * 被测板自己的最小线宽."""
    sh = rules.get("scale_hints") or {}
    ratio = sh.get("ratio_over_min_track") or {}
    base = board.min_width_mil
    if base <= 0 or not ratio:
        return {"total_length_mil": 0.0, "within_10pct": None, "within_20pct": None,
                "basis": "unavailable (board min track width unknown)"}
    total = w10 = w20 = 0.0
    for net, roles in roles_by_net.items():
        cls, _ = cats.get(net, (CLASS_SIGNAL, "default_signal"))
        for s, r in zip(segs_by_net[net], roles.roles):
            row = ratio.get(cls) or {}
            rr = row.get(ROLE_TRUNK if r == ROLE_TRUNK else ROLE_BRANCH)
            if rr is None:
                rr = row.get(ROLE_TRUNK)
            if rr is None or rr <= 0:
                continue
            rule = rr * base
            total += s.length
            err = abs(s.width - rule) / rule
            if err <= 0.10 + 1e-12:
                w10 += s.length
            if err <= 0.20 + 1e-12:
                w20 += s.length
    if total <= 0:
        return {"total_length_mil": 0.0, "within_10pct": None, "within_20pct": None}
    return {
        "total_length_mil": round(total, 3),
        "within_10pct": round(w10 / total, 4),
        "within_20pct": round(w20 / total, 4),
        "basis": "rule_width = ratio_over_min_track * 本板 trackWidthMinMil (%.4f)" % base,
    }


def _neck_coverage(rules: Dict[str, Any], board: BoardCopper,
                   cats: Dict[str, Tuple[str, str]],
                   roles_by_net: Dict[str, NetRoles]) -> Dict[str, Any]:
    nc = rules["netclass"]
    out: Dict[str, Any] = {}
    total = w10 = w20 = 0.0
    for net, roles in roles_by_net.items():
        cls, _ = cats.get(net, (CLASS_SIGNAL, "default_signal"))
        rule = nc[cls]["neck_width_mil"]
        for run in roles.neck_runs:
            if rule is None or rule <= 0:
                continue
            total += run["length"]
            err = abs(run["width"] - rule) / rule
            if err <= 0.10 + 1e-12:
                w10 += run["length"]
            if err <= 0.20 + 1e-12:
                w20 += run["length"]
    out["total_length_mil"] = round(total, 3)
    out["within_10pct"] = round(w10 / total, 4) if total > 0 else None
    out["within_20pct"] = round(w20 / total, 4) if total > 0 else None
    return out


# ---------------------------------------------------------------------------
# 留一板驱动
# ---------------------------------------------------------------------------
def run_leave_one_out(boards: Sequence[BoardCopper], out_dir: Path,
                      share_basis: str = SHARE_BASIS_TOTAL) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {"share_basis": share_basis, "folds": {}, "upper_bound": {}}

    for held in boards:
        train = [b for b in boards if b.board != held.board]
        rules = learn_rules(train, share_basis=share_basis)
        rules["held_out_board"] = held.board
        rules["usage"] = ("留一板: 用 %s 学, 在 %s 上验证" %
                          ("+".join(b.board for b in train), held.board))
        path = out_dir / f"rules_loo_holdout_{held.board}.json"
        path.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
        ev = evaluate(rules, held)
        results["folds"][held.board] = {"rules_path": str(path), "evaluation": ev}

    all_rules = learn_rules(boards, share_basis=share_basis)
    all_rules["held_out_board"] = None
    all_rules["usage"] = "四块板全学, 同板测: 只作上限参考, 不可用于验收"
    up_path = out_dir / "rules_all_boards_UPPER_BOUND.json"
    up_path.write_text(json.dumps(all_rules, ensure_ascii=False, indent=2), encoding="utf-8")
    for b in boards:
        results["upper_bound"][b.board] = {"rules_path": str(up_path),
                                           "evaluation": evaluate(all_rules, b)}

    (out_dir / "validation_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "validation_summary.md").write_text(_summary_md(results), encoding="utf-8")
    return results


def _summary_md(results: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 规则学习验证汇总 (share_basis=%s)" % results["share_basis"])
    lines.append("")
    lines.append("覆盖率 = 被留出板作者铜皮中, 线宽落在学到的类别规则宽度 ±10% / ±20% 以内的线长占比。")
    lines.append("")
    for tag, group in (("留一板 (验收)", results["folds"]),
                       ("同板全学 (上限参考, 不作验收)", results["upper_bound"])):
        lines.append(f"## {tag}")
        lines.append("")
        lines.append("| 板 | 整板 ±10% | 整板 ±20% | 整板±10%(按本板最小线宽缩放) | trunk ±10% | branch ±10% | 颈缩 ±10% | 设方向的层 | 与作者一致 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, item in group.items():
            ev = item["evaluation"]
            cov = ev["coverage_overall"]
            sc = ev["coverage_overall_scaled_by_min_track"]
            cls = ev["coverage_by_class"]
            tr = _agg_role(cls, "trunk", "within_10pct")
            br = _agg_role(cls, "branch", "within_10pct")
            nk = ev["neck_coverage"]["within_10pct"]
            ld = ev["layer_direction_summary"]
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %d | %d |" % (
                name, _pct(cov["within_10pct"]), _pct(cov["within_20pct"]),
                _pct(sc["within_10pct"]),
                _pct(tr), _pct(br), _pct(nk),
                ld["layers_with_learned_direction"], ld["layers_matching_author"]))
        lines.append("")
    return "\n".join(lines) + "\n"


def _agg_role(cls_rows: Dict[str, Any], role: str, key: str) -> Optional[float]:
    tot = 0.0
    hit = 0.0
    for row in cls_rows.values():
        c = row[role]
        if c[key] is None:
            continue
        tot += c["total_length_mil"]
        hit += c[key] * c["total_length_mil"]
    return round(hit / tot, 4) if tot > 0 else None


def _pct(v: Optional[float]) -> str:
    return "unavailable" if v is None else f"{v * 100:.1f}%"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Stage C#1: 从作者手工铜皮学类别级线宽与层方向规则")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "benchmarks/out/author_rules_20261218"))
    ap.add_argument("--boards", nargs="*", default=list(DEFAULT_BOARDS),
                    help="板名 (M1..M4) 或 JSON 路径")
    ap.add_argument("--share-basis", choices=[SHARE_BASIS_TOTAL, SHARE_BASIS_HV_ONLY],
                    default=SHARE_BASIS_TOTAL)
    ap.add_argument("--same-board", action="store_true",
                    help="同板模式: 每块板各出一份 rules_same_board_<板>.json "
                         "(线宽同板学; 层方向不看占比, 只在 H/V 里取较大者, 顶层底层也设)")
    ap.add_argument("--emit-default-table", action="store_true",
                    help="只把内置默认三档线宽表写到 --default-table-path 后退出")
    ap.add_argument("--default-table-path", default=str(REPO_ROOT / DEFAULT_TABLE_REL_PATH),
                    help="默认三档线宽表 JSON 的写出路径 (仅 --emit-default-table 用)")
    ap.add_argument("--resolve-default", action="store_true",
                    help="每块板出一份已按本板规则解析好的默认表规则 rules_default_<板>.json")
    args = ap.parse_args(argv)

    if args.emit_default_table:
        p = write_rules_json(default_width_tiers(), args.default_table_path)
        print(f"默认三档线宽表: {p}")
        return 0

    if args.resolve_default:
        out_dir = Path(args.out_dir)
        res = emit_resolved_default_tables(list(args.boards), out_dir,
                                           load_default_table(args.default_table_path))
        print(f"输出目录: {out_dir}")
        for name, item in res["boards"].items():
            print(f"{name}: {item['rules_path']}")
            print(f"   规则最小线宽: {item['rule_min_width_mil']} mil  三档: {item['width_tiers']}")
            print(f"   差分: {item['differential_width_mil']}  层向: {item['layer_direction']}")
        return 0

    if args.same_board:
        out_dir = Path(args.out_dir)
        res = run_same_board(list(args.boards), out_dir)
        print(f"输出目录: {out_dir}")
        for name, item in res["boards"].items():
            print(f"{name}: {item['rules_path']}")
            print(f"   三档: {item['width_tiers']}")
            print(f"   层向: {item['layer_direction']}")
        return 0

    boards: List[BoardCopper] = []
    for spec in args.boards:
        if spec in DEFAULT_BOARDS:
            path = REPO_ROOT / DEFAULT_BOARDS[spec]
            name = spec
        else:
            path = Path(spec)
            name = path.stem.split("_")[0].upper()
        if not path.exists():
            print(f"[skip] 找不到 {path}", file=sys.stderr)
            continue
        boards.append(load_board(path, name))

    if len(boards) < 2:
        print("至少需要两块板才能做留一板", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    results = run_leave_one_out(boards, out_dir, share_basis=args.share_basis)
    print(f"输出目录: {out_dir}")
    print((out_dir / "validation_summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
