"""human_bundle — 组级成束（开关 ``GPUROUTER_HR_BUNDLE``）的纯函数模块。

今晚只做「组级拆线重布」这一段，不做几何推挤、不做带方向维的波前、不做
连续线宽、不做负代价的平行奖励、不做全局河流布线。

模块约定（三个 human_* 模块共用）：

* 顶层只 import 标准库和 numpy；不 import pathfinder / pipeline / cupy；
  import 时不读环境变量。
* 长度单位一律 mil；格子尺寸通过显式参数 ``pitch``（mil/格）传入。
* 对任务对象只用鸭子类型，用到的字段见 ``scratch/pkgB_20261218/human_bundle.md``
  的「接入说明」。
* 入口函数在开关关着时直接返回 ``None``，不读任务、不改输入；底层纯函数
  不查开关。
* 所有函数确定性：同样输入同样输出；排序次序全部显式给出，不依赖 set /
  dict 的遍历顺序。
"""
from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 常量（模块常量，不读环境）
# ---------------------------------------------------------------------------

ENV_FLAG = "GPUROUTER_HR_BUNDLE"

#: 一个键下至少这么多根不同的网络才成组（量尺 v2 的口径：``len({net}) >= 3``）。
MIN_GROUP_MEMBERS = 3
#: 每组上限；超过按投影次序切块（见 ``layer_groups``）。
MAX_GROUP_MEMBERS = 16
#: 每组最多整组重布的次数，超过退回单网逻辑。
MAX_GROUP_REROUTES = 2
#: 同组已布成员铜外一个线距处的单元环代价乘子。
RING_MULT = 0.7
#: 环带乘子的下限（clamp 用）。
RING_MULT_FLOOR = 0.6
#: 允许成束的网络类别；gnd / differential / unclassified 一律不成组。
BUNDLE_CATEGORIES: Tuple[str, ...] = ("signal", "power")

# ---------------------------------------------------------------------------
# 网络名字解析（口径以 benchmarks/human_likeness_eval.py 的 v2 为准）
# ---------------------------------------------------------------------------

_GND_RE = re.compile(r"(?:^|[_])(?:GND|VSS|AGND|DGND|PGND)(?:[_\d]|$)", re.I)
_POWER_RE = re.compile(
    r"(?:VCC|VDD|VIN|AVDD|DVDD|VBAT|VPP|VDDA|VCCA|VDDIO|VCCIO|"
    r"(?:\+\d+(?:\.\d+)?V)|(?:V\d+V\d))",
    re.I,
)
_RAIL_NAME_RE = re.compile(
    r"^(?:V(?:CC|DD|IN|BAT|PP|BUS|CCIO|DDIO|CCA|DDA))?"
    r"(?:[_\-]?\d+(?:\.\d+)?V\d*|[_\-]?\d*V\d+)$",
    re.I,
)
_TRAILING_VOLT_RE = re.compile(r"(?:^|[_\-])\d+(?:\.\d+)?V\d*$", re.I)
_ANON_NET_RE = re.compile(r"^\$", re.I)
_DP_DN_RE = re.compile(r"(DP|DN)(\d*)$", re.I)
_PN_RE = re.compile(r"([PN])(\d*)$")
_TRAILING_DIGITS_RE = re.compile(r"\d+$")


def enabled() -> bool:
    """开关只在被调用时读：``GPUROUTER_HR_BUNDLE=1`` 才开。"""
    return os.environ.get(ENV_FLAG, "0") == "1"


def _as_known(known: Iterable[str]) -> Any:
    if isinstance(known, (set, frozenset)):
        return known
    return set(known)


def diff_base(net: str, known: Iterable[str]) -> Optional[Tuple[str, str]]:
    """``(base, polarity)``；该网络有真实的 P/N 搭档时才算差分。

    与 ``human_likeness_eval._diff_base`` 逐条对齐：先试 ``DP<n>/DN<n>``
    （免得尾号被当成后缀），再试 ``…P<n>/…N<n>``。
    """
    if not net:
        return None
    known_set = _as_known(known)
    m = _DP_DN_RE.search(net)
    if m:
        base = net[: m.start()]
        other = base + ("DN" if m.group(1).upper() == "DP" else "DP") + m.group(2)
        if other in known_set:
            return (base + m.group(2), "P" if m.group(1).upper() == "DP" else "N")
    m = _PN_RE.search(net)
    if m and m.start() > 0:
        base = net[: m.start()]
        other = base + ("N" if m.group(1).upper() == "P" else "P") + m.group(2)
        if other in known_set:
            return (base + m.group(2), m.group(1).upper())
    return None


def bus_key(net: str, known: Iterable[str]) -> Optional[str]:
    """总线名去尾号；``None`` 表示不是总线成员（空名或差分对成员）。"""
    if not net:
        return None
    if diff_base(net, known) is not None:
        return None
    base = _TRAILING_DIGITS_RE.sub("", net)
    return base or net


def net_category(net: str, known: Iterable[str]) -> str:
    """网络类别：``gnd / differential / power / signal / unclassified``。

    与 ``human_likeness_eval.classify_net_ladder`` 同口径（分不清的记
    ``unclassified``，不硬猜）。
    """
    if not net:
        return "unclassified"
    if _GND_RE.search(net):
        return "gnd"
    if diff_base(net, known) is not None:
        return "differential"
    if _POWER_RE.search(net) or _RAIL_NAME_RE.match(net):
        return "power"
    if _ANON_NET_RE.match(net) or _TRAILING_VOLT_RE.search(net):
        return "unclassified"
    return "signal"


# ---------------------------------------------------------------------------
# 几何小工具
# ---------------------------------------------------------------------------


def _anchor_xy(anchor: Any) -> Tuple[float, float]:
    """接受带 ``.x/.y`` 的锚点对象或 ``(x, y)`` 二元组。"""
    if isinstance(anchor, (tuple, list)):
        return float(anchor[0]), float(anchor[1])
    return float(anchor.x), float(anchor.y)


def _polyline_length(pts: Sequence[Sequence[float]]) -> float:
    total = 0.0
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        total += math.hypot(float(bx) - float(ax), float(by) - float(ay))
    return total


def track_segments(task: Any, layer: Optional[int] = None) -> List[Tuple[int, float, float, float, float]]:
    """把任务已布的铜皮摊平成 ``(layer, x0, y0, x1, y1)`` 中心线段列表。

    只用 ``task.tracks``，每个 ``TrackSeg`` 用 ``.layer`` 和 ``.pts``；
    顺序按 ``(layer, 首点 x, 首点 y, 末点 x, 末点 y)`` 排好，保证确定性。
    """
    out: List[Tuple[int, float, float, float, float]] = []
    for seg in getattr(task, "tracks", ()) or ():
        li = int(seg.layer)
        if layer is not None and li != int(layer):
            continue
        pts = list(getattr(seg, "pts", ()) or ())
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            out.append((li, float(ax), float(ay), float(bx), float(by)))
    out.sort()
    return out


def dominant_layer(task: Any) -> Optional[int]:
    """任务已布铜皮里长度最长的层；并列取层号小的；没铜皮返回 ``None``。"""
    lengths: Dict[int, float] = {}
    for seg in getattr(task, "tracks", ()) or ():
        li = int(seg.layer)
        lengths[li] = lengths.get(li, 0.0) + _polyline_length(list(getattr(seg, "pts", ()) or ()))
    if not lengths:
        return None
    return sorted(lengths.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


# ---------------------------------------------------------------------------
# 第 1 步：候选分组（首轮布线之前就能做）
# ---------------------------------------------------------------------------


def candidate_groups(
    tasks: Sequence[Any],
    known_nets: Optional[Iterable[str]] = None,
    min_members: int = MIN_GROUP_MEMBERS,
    categories: Sequence[str] = BUNDLE_CATEGORIES,
) -> List[Dict[str, Any]]:
    """按「网络类别 + 总线名去尾号」分组，排除差分对成员。

    * 键 = ``(category, bus_base)``；网络名去尾号的口径与量尺 v2 一致。
    * 差分对成员（存在真实 P/N 搭档）一律排除，**P 和 N 绝不归进总线**。
    * ``gnd`` 和 ``unclassified``（匿名网 ``$1N302``、证据冲突的 ``HDMI_5V``）
      不成组：匿名网去尾号后会把互不相干的网凑成一束。
    * 一个键下**不同的网络数**不足 ``min_members``（默认 3）不成组。
      同一个多脚网络的多条任务不重复计数。
    * 这一步不截 16 根上限（上限在 ``layer_groups`` 里按投影次序切块）。

    返回按 ``gid`` 升序排好的列表，每项::

        {'gid': 'signal|DATA', 'key': ('signal', 'DATA'),
         'conn_ids': [...], 'nets': [...]}

    ``conn_ids`` / ``nets`` 按 ``(net, conn_id)`` 升序，与输入顺序无关。
    """
    known = _as_known(known_nets) if known_nets is not None else {t.net for t in tasks if t.net}
    allowed = tuple(categories)
    buckets: Dict[Tuple[str, str], List[Any]] = {}
    for t in tasks:
        net = getattr(t, "net", "") or ""
        base = bus_key(net, known)
        if base is None:
            continue
        cat = net_category(net, known)
        if cat not in allowed:
            continue
        buckets.setdefault((cat, base), []).append(t)

    out: List[Dict[str, Any]] = []
    for (cat, base) in sorted(buckets):
        members = buckets[(cat, base)]
        members_sorted = sorted(members, key=lambda t: (str(t.net), int(t.conn_id)))
        nets = sorted({str(t.net) for t in members_sorted})
        if len(nets) < int(min_members):
            continue
        out.append({
            "gid": f"{cat}|{base}",
            "key": (cat, base),
            "conn_ids": [int(t.conn_id) for t in members_sorted],
            "nets": nets,
        })
    out.sort(key=lambda g: g["gid"])
    return out


# ---------------------------------------------------------------------------
# 第 2 步：同层分组 + 投影排序（首轮布完之后）
# ---------------------------------------------------------------------------


def bus_axis(segments: Sequence[Tuple[int, float, float, float, float]]) -> Tuple[float, float]:
    """总线走向（单位向量，模 180°）。

    算法（写清楚是为了让结果可复现）：

    1. 对每条中心线段按长度加权做**倍角投票**：
       ``(cos2θ, sin2θ)·len``，θ 是线段方向（模 180°）。倍角求和天然把
       往返方向算成同一个走向。
    2. 走向角 = ``0.5·atan2(Σ sin2θ, Σ cos2θ)``。
    3. 总长为 0（没有任何铜皮）时退化成 ``(1.0, 0.0)``。
    4. 定向：让 ``ux > 0``；``ux == 0`` 时让 ``uy > 0``。这样法向
       ``(-uy, ux)`` 的正负号也是固定的，投影排序与输入顺序无关。
    """
    sx = 0.0
    sy = 0.0
    for _li, x0, y0, x1, y1 in segments:
        dx = float(x1) - float(x0)
        dy = float(y1) - float(y0)
        ln = math.hypot(dx, dy)
        if ln <= 1e-12:
            continue
        c = dx / ln
        s = dy / ln
        sx += ln * (c * c - s * s)   # cos 2θ
        sy += ln * (2.0 * c * s)     # sin 2θ
    if abs(sx) <= 1e-12 and abs(sy) <= 1e-12:
        return (1.0, 0.0)
    ang = 0.5 * math.atan2(sy, sx)
    ux = math.cos(ang)
    uy = math.sin(ang)
    if ux < -1e-12 or (abs(ux) <= 1e-12 and uy < 0.0):
        ux, uy = -ux, -uy
    if abs(ux) <= 1e-12:
        ux = 0.0
    if abs(uy) <= 1e-12:
        uy = 0.0
    return (ux, uy)


def layer_groups(
    candidates: Sequence[Dict[str, Any]],
    tasks: Sequence[Any],
    anchors: Any,
    min_members: int = MIN_GROUP_MEMBERS,
    max_members: int = MAX_GROUP_MEMBERS,
) -> List[Dict[str, Any]]:
    """首轮布完后按同层成员分组，并按源端焊盘在总线法向上的投影排序。

    * 「同层」= 任务已布铜皮里长度最长的层（``dominant_layer``）；没布通的
      任务不参与。同层成员不足 ``min_members`` 根不成组。
    * 走向 ``axis`` 用该层成员已布铜皮的倍角投票（``bus_axis``）；法向
      ``normal = (-uy, ux)``。
    * 源端焊盘 = ``task.pad_a`` 对应的锚点（引擎里 source 端）。投影
      ``p = normal · (src − 源端重心)``，按 ``(p, conn_id)`` 升序排。
    * 超过 ``max_members``（默认 16）时**按投影次序切块**：前 16 根一块，
      余下的再成块；尾块不足 ``min_members`` 根的丢弃。切块而不是丢成员，
      是为了让整条总线都享受吸引场，同时把单组重布的时间封顶。

    ``anchors``：``pad_id -> 带 .x/.y 的锚点``（或 ``(x, y)``）。
    返回按 ``gid`` 升序的列表，每项::

        {'gid': 'signal|DATA|L1|C0', 'key': ('signal', 'DATA'), 'layer': 1,
         'chunk': 0, 'conn_ids': [...], 'nets': [...],
         'axis': (ux, uy), 'normal': (nx, ny), 'proj': [...]}
    """
    by_id = {int(t.conn_id): t for t in tasks}
    out: List[Dict[str, Any]] = []
    for cand in sorted(candidates, key=lambda g: str(g["gid"])):
        members = [by_id[cid] for cid in cand["conn_ids"] if cid in by_id]
        by_layer: Dict[int, List[Any]] = {}
        for t in members:
            li = dominant_layer(t)
            if li is None:
                continue
            by_layer.setdefault(int(li), []).append(t)
        for li in sorted(by_layer):
            layer_members = by_layer[li]
            if len(layer_members) < int(min_members):
                continue
            segs: List[Tuple[int, float, float, float, float]] = []
            for t in layer_members:
                segs.extend(track_segments(t, layer=li))
            axis = bus_axis(segs)
            normal = (-axis[1], axis[0])
            srcs: List[Tuple[float, float]] = []
            for t in layer_members:
                srcs.append(_anchor_xy(anchors[int(t.pad_a)]))
            cx = sum(p[0] for p in srcs) / len(srcs)
            cy = sum(p[1] for p in srcs) / len(srcs)
            keyed = []
            for t, (sx, sy) in zip(layer_members, srcs):
                proj = normal[0] * (sx - cx) + normal[1] * (sy - cy)
                keyed.append((proj, int(t.conn_id), t))
            keyed.sort(key=lambda item: (item[0], item[1]))
            chunk_size = max(1, int(max_members))
            for chunk_idx in range(0, len(keyed), chunk_size):
                chunk = keyed[chunk_idx:chunk_idx + chunk_size]
                if len(chunk) < int(min_members):
                    continue
                cat, base = cand["key"]
                out.append({
                    "gid": f"{cat}|{base}|L{li}|C{chunk_idx // chunk_size}",
                    "key": (cat, base),
                    "layer": int(li),
                    "chunk": chunk_idx // chunk_size,
                    "conn_ids": [item[1] for item in chunk],
                    "nets": sorted({str(item[2].net) for item in chunk}),
                    "axis": axis,
                    "normal": normal,
                    "proj": [float(item[0]) for item in chunk],
                })
    out.sort(key=lambda g: g["gid"])
    return out


def group_map(groups: Sequence[Dict[str, Any]]) -> Dict[int, str]:
    """``conn_id -> gid``；一个 conn 落在多个组时取 ``gid`` 字典序最小的。"""
    out: Dict[int, str] = {}
    for g in sorted(groups, key=lambda g: str(g["gid"])):
        for cid in g["conn_ids"]:
            out.setdefault(int(cid), str(g["gid"]))
    return out


def pre_stage_order(
    candidates: Sequence[Dict[str, Any]],
    tasks: Sequence[Any],
    anchors: Any,
    min_members: int = MIN_GROUP_MEMBERS,
    max_members: int = MAX_GROUP_MEMBERS,
) -> List[Dict[str, Any]]:
    """顺序预阶段（首轮之前）用的成员次序：还没有铜皮，走向改用焊盘到焊盘向量。

    ``layer_groups`` 要读已布铜皮，所以首轮之前用不了。这里对每个候选组：

    * 走向 = 组内所有成员 ``pad_a → pad_b`` 向量的倍角投票（``bus_axis``，
      权重是向量长度），法向 ``(-uy, ux)``；
    * 源端焊盘 = ``pad_a`` 的锚点，按法向投影 ``(proj, conn_id)`` 升序；
    * 同样按 ``max_members`` 切块，尾块不足 ``min_members`` 丢弃。

    字段与 ``layer_groups`` 一致，只是 ``layer`` 为 ``None``、``gid`` 带 ``PRE``。
    预阶段只在这个次序上串行布线；首轮之后真正的同层分组仍用 ``layer_groups``。
    """
    by_id = {int(t.conn_id): t for t in tasks}
    out: List[Dict[str, Any]] = []
    for cand in sorted(candidates, key=lambda g: str(g["gid"])):
        members = [by_id[cid] for cid in cand["conn_ids"] if cid in by_id]
        if len(members) < int(min_members):
            continue
        srcs = [_anchor_xy(anchors[int(t.pad_a)]) for t in members]
        dsts = [_anchor_xy(anchors[int(t.pad_b)]) for t in members]
        segs = [
            (0, s[0], s[1], d[0], d[1])
            for s, d in zip(srcs, dsts)
        ]
        axis = bus_axis(segs)
        normal = (-axis[1], axis[0])
        cx = sum(p[0] for p in srcs) / len(srcs)
        cy = sum(p[1] for p in srcs) / len(srcs)
        keyed = []
        for t, (sx, sy) in zip(members, srcs):
            proj = normal[0] * (sx - cx) + normal[1] * (sy - cy)
            keyed.append((proj, int(t.conn_id), t))
        keyed.sort(key=lambda item: (item[0], item[1]))
        chunk_size = max(1, int(max_members))
        for chunk_idx in range(0, len(keyed), chunk_size):
            chunk = keyed[chunk_idx:chunk_idx + chunk_size]
            if len(chunk) < int(min_members):
                continue
            cat, base = cand["key"]
            out.append({
                "gid": f"{cat}|{base}|PRE|C{chunk_idx // chunk_size}",
                "key": (cat, base),
                "layer": None,
                "chunk": chunk_idx // chunk_size,
                "conn_ids": [item[1] for item in chunk],
                "nets": sorted({str(item[2].net) for item in chunk}),
                "axis": axis,
                "normal": normal,
                "proj": [float(item[0]) for item in chunk],
            })
    out.sort(key=lambda g: g["gid"])
    return out


# ---------------------------------------------------------------------------
# 第 3 步：环带代价场（三个模块共用的签名）
# ---------------------------------------------------------------------------


def ring_field(
    segments: Sequence[Tuple[int, float, float, float, float]],
    ring_dist: float,
    ring_halfwidth: float,
    mult_ring: float,
    mult_other: float,
    pitch: float,
    origin: Tuple[float, float] = (0.0, 0.0),
    bounds: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """中心线外 ``ring_dist`` 处、半厚 ``ring_halfwidth`` 的单元环。

    * ``segments``：``[(layer, x0, y0, x1, y1), ...]``，mil，任意角度。
    * 格子下标按引擎口径：``gx = round((x - ox) / pitch)``，格子中心在
      ``ox + gx·pitch``。``origin`` 必须传 ``(sfield.ox, sfield.oy)``，
      ``bounds`` 传 ``(sfield.nx, sfield.ny)`` 做裁剪；不传 ``bounds`` 时
      不裁剪（可能落到网格外，由调用方负责）。
    * 环带 = 格子中心到中心线的距离落在
      ``[ring_dist - ring_halfwidth, ring_dist + ring_halfwidth]`` 的格子。
      铜皮内部（更近）和更远处都不在环里。
    * 返回 ``{'ring': {layer: (ys, xs)}, 'mult_ring': float, 'mult_other': float}``；
      ``(ys, xs)`` 是 int32 下标数组，**不重复**，按 ``(y, x)`` 字典序升序。
    """
    pitch = float(pitch)
    if pitch <= 0.0:
        raise ValueError("pitch must be > 0")
    ring_dist = float(ring_dist)
    half = float(ring_halfwidth)
    lo = ring_dist - half
    hi = ring_dist + half
    ox, oy = float(origin[0]), float(origin[1])
    per_layer: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    if hi > 0.0 and lo <= hi and segments:
        eps = 1e-9
        for li, x0, y0, x1, y1 in segments:
            li = int(li)
            x0, y0, x1, y1 = float(x0), float(y0), float(x1), float(y1)
            gx0 = int(math.floor((min(x0, x1) - hi - ox) / pitch))
            gx1 = int(math.ceil((max(x0, x1) + hi - ox) / pitch))
            gy0 = int(math.floor((min(y0, y1) - hi - oy) / pitch))
            gy1 = int(math.ceil((max(y0, y1) + hi - oy) / pitch))
            if bounds is not None:
                nx, ny = int(bounds[0]), int(bounds[1])
                gx0, gx1 = max(0, gx0), min(nx - 1, gx1)
                gy0, gy1 = max(0, gy0), min(ny - 1, gy1)
            if gx1 < gx0 or gy1 < gy0:
                continue
            xs = ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * pitch
            ys = oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * pitch
            vx = x1 - x0
            vy = y1 - y0
            dd = vx * vx + vy * vy
            px = xs[None, :] - x0
            py = ys[:, None] - y0
            if dd <= 1e-18:
                dist = np.hypot(px, py)
            else:
                tt = np.clip((px * vx + py * vy) / dd, 0.0, 1.0)
                dist = np.hypot(px - tt * vx, py - tt * vy)
            mask = (dist >= lo - eps) & (dist <= hi + eps)
            my, mx = np.nonzero(mask)
            if my.size == 0:
                continue
            per_layer.setdefault(li, []).append(
                (my.astype(np.int64) + gy0, mx.astype(np.int64) + gx0)
            )

    ring: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for li in sorted(per_layer):
        ys_all = np.concatenate([p[0] for p in per_layer[li]])
        xs_all = np.concatenate([p[1] for p in per_layer[li]])
        pairs = np.unique(np.stack([ys_all, xs_all], axis=1), axis=0)
        ring[li] = (pairs[:, 0].astype(np.int32), pairs[:, 1].astype(np.int32))
    return {"ring": ring, "mult_ring": float(mult_ring), "mult_other": float(mult_other)}


def clamp_attract_mult(mult: float, floor: float = RING_MULT_FLOOR) -> float:
    """环带乘子的 clamp：结果永远落在 ``[floor, 1.0]``。

    「下限 0.6」在这里的理解与实现：

    * 折扣是**乘子**，不是负代价，波前单调性不受影响；乘子越小折扣越狠。
    * 环带是**集合**（多根已布成员的环取并集，格子不重复），整个环带只乘
      同一个 ``mult_ring``，不做 ``0.7 × 0.7 × …`` 的叠乘，所以正常情况下
      0.7 永远碰不到 0.6 这条线。
    * clamp 是护栏：调用方传进更小的乘子、或以后有人改成叠乘、或浮点误差
      掉到 0.6 以下时，最终乘子不小于 0.6；同时上限 1.0，保证吸引场只做
      折扣、不做惩罚。
    """
    m = float(mult)
    f = float(floor)
    if m < f:
        return f
    if m > 1.0:
        return 1.0
    return m


def attract_field(
    segments: Sequence[Tuple[int, float, float, float, float]],
    width_mil: float,
    pitch: float,
    spacing_mil: float,
    halfwidth_mil: Optional[float] = None,
    origin: Tuple[float, float] = (0.0, 0.0),
    bounds: Optional[Tuple[int, int]] = None,
    mult_ring: float = RING_MULT,
    mult_other: float = 1.0,
    floor: float = RING_MULT_FLOOR,
) -> Dict[str, Any]:
    """同组已布成员铜外一个线距处的单元环，代价乘 0.7（下限 0.6）。

    * 环心距中心线 ``ring_dist = 0.5·width_mil + spacing_mil``。
      ``spacing_mil`` 必须显式传：接进引擎时取「相邻走线中心到中心的线距」
      （``clearance_track_track + 0.5·neck_w``），这样环正好落在下一根线
      该走的中心线上。**没有默认值**，避免默默用错口径。
    * 环半厚默认 ``0.5·pitch``，即一个格子厚（单元环）。
    * ``mult_ring`` 经 ``clamp_attract_mult`` 夹到 ``[0.6, 1.0]``。

    返回 ``ring_field`` 的字典，另加 ``width_mil / spacing_mil / ring_dist /
    halfwidth_mil`` 便于日志核对。
    """
    width = float(width_mil)
    spacing = float(spacing_mil)
    half = float(halfwidth_mil) if halfwidth_mil is not None else 0.5 * float(pitch)
    ring_dist = 0.5 * width + spacing
    mult = clamp_attract_mult(mult_ring, floor)
    field = ring_field(
        segments, ring_dist, half, mult, float(mult_other), float(pitch),
        origin=origin, bounds=bounds,
    )
    field["width_mil"] = width
    field["spacing_mil"] = spacing
    field["ring_dist"] = ring_dist
    field["halfwidth_mil"] = half
    return field


# ---------------------------------------------------------------------------
# 第 4 步：整组重布计划
# ---------------------------------------------------------------------------


def plan_group_reroute(
    dirty_ids: Sequence[int],
    groups: Sequence[Dict[str, Any]],
    reroute_counts: Optional[Dict[str, int]] = None,
    max_reroutes: int = MAX_GROUP_REROUTES,
) -> Dict[str, Any]:
    """本轮被判脏的 conn_id → 要整组拆掉的成员、带吸引场重布的顺序、次数。

    规则（每组最多 ``max_reroutes`` 次，默认 2）：

    * 组内任一成员在本轮 ``dirty_ids`` 里 → 整组拆掉，按组内次序（投影序）
      一根一根串行重布，后一根带前面已布成员的吸引场。
    * 该组已整组重布满 2 次 → 退回单网逻辑：组不扩，脏成员**原样留在脏
      名单里**（进 ``fallback``）。
    * 不属于任何组的脏成员同样进 ``fallback``，次序保持输入次序。

    输入的 ``reroute_counts`` **不会被改**；返回的 ``counts`` 是新字典。
    返回::

        {'ripup': [...],      # 要拆掉的 conn_id（含组里没被判脏的成员），重布次序
         'order': [...],      # 带吸引场串行重布的次序（与 ripup 同序）
         'covered': [...],    # 被整组重布吸收掉的脏 id（输入次序）
         'fallback': [...],   # 留给单网逻辑的脏 id（输入次序）
         'triggered': [gid],  # 本轮整组重布的组，gid 升序
         'exhausted': [gid],  # 已满 2 次、退回单网的组，gid 升序
         'counts': {gid: n}}  # 更新后的次数
    """
    counts: Dict[str, int] = {}
    for k, v in (reroute_counts or {}).items():
        counts[str(k)] = int(v)

    dirty = [int(c) for c in dirty_ids]
    dirty_set = set(dirty)
    by_gid = {str(g["gid"]): g for g in groups}
    cmap = group_map(groups)

    hit_gids = sorted({cmap[c] for c in dirty if c in cmap})
    triggered: List[str] = []
    exhausted: List[str] = []
    order: List[int] = []
    seen: set = set()
    for gid in hit_gids:
        if counts.get(gid, 0) >= int(max_reroutes):
            exhausted.append(gid)
            continue
        triggered.append(gid)
        for cid in by_gid[gid]["conn_ids"]:
            cid = int(cid)
            if cid in seen:
                continue
            seen.add(cid)
            order.append(cid)
        counts[gid] = counts.get(gid, 0) + 1

    order_set = set(order)
    covered = [c for c in dirty if c in order_set]
    fallback = [c for c in dirty if c not in order_set]
    return {
        "ripup": list(order),
        "order": list(order),
        "covered": covered,
        "fallback": fallback,
        "triggered": triggered,
        "exhausted": exhausted,
        "counts": counts,
    }


def attract_segments_for(tasks: Sequence[Any], conn_ids: Sequence[int]) -> List[Tuple[int, float, float, float, float]]:
    """按 ``conn_ids`` 次序收集这些任务**当前已布**的中心线段（吸引场用）。

    串行重布第 i 根时传 ``conn_ids[:i]``：只有前面已布的成员参与吸引，
    后面的成员还没铜皮。段列表按 ``(layer, x0, y0, x1, y1)`` 升序，确定性。
    """
    by_id = {int(t.conn_id): t for t in tasks}
    segs: List[Tuple[int, float, float, float, float]] = []
    for cid in conn_ids:
        t = by_id.get(int(cid))
        if t is None:
            continue
        segs.extend(track_segments(t))
    segs.sort()
    return segs


# ---------------------------------------------------------------------------
# 入口函数（开关关着时直接返回 None，不读任务、不改输入）
# ---------------------------------------------------------------------------


def entry_candidate_groups(tasks: Sequence[Any], **kwargs: Any) -> Optional[List[Dict[str, Any]]]:
    """入口：候选分组。钩在任务建好之后、首轮布线之前。"""
    if not enabled():
        return None
    return candidate_groups(tasks, **kwargs)


def entry_layer_groups(
    candidates: Sequence[Dict[str, Any]],
    tasks: Sequence[Any],
    anchors: Any,
    **kwargs: Any,
) -> Optional[List[Dict[str, Any]]]:
    """入口：同层分组。钩在首轮布完之后。"""
    if not enabled():
        return None
    return layer_groups(candidates, tasks, anchors, **kwargs)


def entry_pre_stage_order(
    candidates: Sequence[Dict[str, Any]],
    tasks: Sequence[Any],
    anchors: Any,
    **kwargs: Any,
) -> Optional[List[Dict[str, Any]]]:
    """入口：顺序预阶段的总线组成员次序（首轮之前，和 HR_ORDER 配合）。"""
    if not enabled():
        return None
    return pre_stage_order(candidates, tasks, anchors, **kwargs)


def entry_attract_field(
    segments: Sequence[Tuple[int, float, float, float, float]],
    width_mil: float,
    pitch: float,
    spacing_mil: float,
    **kwargs: Any,
) -> Optional[Dict[str, Any]]:
    """入口：环带吸引场。挂在 ``_apply_p3d_task_overlay`` 上，布完 LIFO 撤销。"""
    if not enabled():
        return None
    return attract_field(segments, width_mil, pitch, spacing_mil, **kwargs)


def entry_plan_group_reroute(
    dirty_ids: Sequence[int],
    groups: Sequence[Dict[str, Any]],
    reroute_counts: Optional[Dict[str, int]] = None,
    **kwargs: Any,
) -> Optional[Dict[str, Any]]:
    """入口：整组重布计划。钩在 ``dirty_ids`` 生成处和 ``_ripup_dirty`` 之前。"""
    if not enabled():
        return None
    return plan_group_reroute(dirty_ids, groups, reroute_counts, **kwargs)
