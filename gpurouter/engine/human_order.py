"""Stage B #1 (pkg B) — 顺序预阶段与去耦优先（开关 ``GPUROUTER_HR_ORDER``）。

本模块只做「计划」：识别去耦连接、识别差分对、给出顺序预阶段的串行顺序和
要从批量首轮排除的 conn_id 清单、给去耦任务的优先级与 via_cost 覆盖值。
它不改 pathfinder，不读任务对象以外的任何全局状态；开关只在入口函数里读，
关着时入口直接返回 ``None`` / ``{}``，不碰任务、不改输入。

顶层只 import 标准库和 numpy；不 import pathfinder / pipeline / cupy / shapely；
import 时不读环境变量。长度单位一律 mil；格子尺寸通过显式参数 ``pitch`` 传入。

同名量尺口径（与 benchmarks/human_likeness_eval.py 一致）：
  * 电容 = component 名以 ``C`` 开头；芯片 = ``U`` 或 ``Q`` 开头；
  * 去耦回路 = 电容焊盘 -> 同网芯片电源脚，或 -> 同网平面过孔（平面网优先记过孔）。
    回路沿任务图走实路：电容后面还串着电容、磁珠时，路上的每条任务都算
    （见 ``find_decoupling`` 的 ``max_hops``）；
  * 差分对 = 优先用 constraints 的 ``diff_partner``，没有再用 human_diff.py 的名字规则。
"""
from __future__ import annotations

import heapq
import math
import os
import re
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 开关（只在函数被调用时读）
# ---------------------------------------------------------------------------
ENV_ORDER = "GPUROUTER_HR_ORDER"
ENV_BUNDLE = "GPUROUTER_HR_BUNDLE"


def enabled() -> bool:
    """True 当且仅当 ``GPUROUTER_HR_ORDER=1``（其它任何值都算关）。"""
    return os.environ.get(ENV_ORDER, "0") == "1"


def bundle_enabled() -> bool:
    """True 当且仅当 ``GPUROUTER_HR_BUNDLE=1``。总线一段要求两者同时开。"""
    return os.environ.get(ENV_BUNDLE, "0") == "1"


# ---------------------------------------------------------------------------
# 待调常量（蓝图只说「最高优先级」「降低 via_cost」，具体数值待实测调参）
# ---------------------------------------------------------------------------
#: 去耦任务的优先级。待调参数。``NetConstraint.priority`` 的注释写的是 0..100，
#: ``constraints.ROLE_PRIORITY`` 里最高是 clock 的 92；客户表也能直接填 priority，
#: 所以接入时取 ``max(原值, DECAP_PRIORITY)``，「比谁都先布」再由预阶段兜底。
DECAP_PRIORITY = 100
#: 去耦任务 via_cost 的乘数（<1 即降低）。待调参数：38.0 的默认 via_cost
#: 乘 0.35 约 13.3，相当于让去耦回路更容易换层打孔。
DECAP_VIA_COST_MULT = 0.35
#: ``forbid_via_layer_change`` 任务用的哨兵代价是 1e7；凡是 >= 1e6 的基准一律不动。
VIA_COST_SENTINEL = 1.0e6
#: 去耦回路从电容数起最多认几条边。待调参数。``1`` = 只认「电容直连到目标」的
#: 单条任务；``3`` = 电容 -> 磁珠 -> 芯片脚、电容 -> 电容 -> 芯片脚 这类串联回路上
#: 每个电容自己那几条边都算。MST 任务表里只有离芯片脚最近的那个电容有直连边，
#: 其余电容挂在别的电容上，所以要 >1 才能覆盖整条回路；一长排电容不受这个数
#: 限制（每个电容只认自己往外的那条，后面的由别的电容认）。
DEFAULT_CHAIN_HOPS = 3

#: 与 human_common.categorise_nets / human_likeness_eval.py 一致的名字口径。
_CAP_PREFIXES = ("C",)
_CHIP_PREFIXES = ("U", "Q")
_POWER_LIKE_ROLES = frozenset({"power", "ground", "switch_node"})

_GND_RE = re.compile(r"(?:^|[_])(?:GND|VSS|AGND|DGND|PGND)(?:[_\d]|$)", re.I)
_POWER_RE = re.compile(
    r"(?:VCC|VDD|VIN|AVDD|DVDD|VBAT|VPP|VDDA|VCCA|VDDIO|VCCIO|"
    r"(?:\+\d+(?:\.\d+)?V)|(?:V\d+V\d))",
    re.I,
)


# ---------------------------------------------------------------------------
# 鸭子类型小工具
# ---------------------------------------------------------------------------
def _pad_of(pads: Any, pid: int) -> Any:
    """``pads`` 可以是 {pad_id: pad} 映射，也可以是按下标取 pad 的序列。"""
    if pads is None:
        return None
    if isinstance(pads, Mapping):
        return pads.get(pid)
    try:
        return pads[pid]
    except (IndexError, KeyError, TypeError):
        return None


def _pad_xy(pads: Any, anchors: Any, pid: int) -> Optional[Tuple[float, float]]:
    """焊盘的有效布线端点：优先 fanout 锚点，其次焊盘自身坐标。"""
    if anchors is not None:
        try:
            a = anchors[pid]
        except (IndexError, KeyError, TypeError):
            a = None
        if a is not None:
            return (float(a.x), float(a.y))
    p = _pad_of(pads, pid)
    if p is None:
        return None
    return (float(p.x), float(p.y))


def _pad_net(pads: Any, pid: int) -> str:
    p = _pad_of(pads, pid)
    return str(getattr(p, "net", "") or "") if p is not None else ""


def _pad_component(pads: Any, pid: int) -> str:
    p = _pad_of(pads, pid)
    return str(getattr(p, "component", "") or "") if p is not None else ""


def _starts_with_any(name: str, prefixes: Sequence[str]) -> bool:
    up = name.upper()
    return any(up.startswith(p.upper()) for p in prefixes)


def _role_of(value: Any) -> str:
    """per_net 的值可以是 NetConstraint（取 ``.role``）或直接的字符串。"""
    role = getattr(value, "role", value)
    token = str(role or "").strip().lower()
    return token or "signal"


def _partner_of(value: Any) -> str:
    partner = getattr(value, "diff_partner", "")
    return str(partner or "")


def _task_span(task: Any, pads: Any, anchors: Any) -> float:
    span = getattr(task, "span_mil", None)
    if span is not None:
        return float(span)
    a = _pad_xy(pads, anchors, int(task.pad_a))
    b = _pad_xy(pads, anchors, int(task.pad_b))
    if a is None or b is None:
        return 0.0
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _task_net(task: Any) -> str:
    return str(getattr(task, "net", "") or "")


def _task_prio(task: Any) -> int:
    """任务优先级；没有这个字段的鸭子对象按引擎的缺省 50 算。"""
    try:
        return int(getattr(task, "priority", 50))
    except (TypeError, ValueError):
        return 50


def _task_ids(tasks: Iterable[Any]) -> List[int]:
    """任务表只读一遍；返回按 conn_id 升序的 id（不依赖输入顺序）。"""
    ids = [int(t.conn_id) for t in tasks]
    ids.sort()
    return ids


# ---------------------------------------------------------------------------
# 1. 去耦识别
# ---------------------------------------------------------------------------
def _walk_key_lt(a: Sequence[float], b: Sequence[float]) -> bool:
    """``(距离, 类别序号, 终点, 下一条边的 conn_id)`` 的比较；距离按 1e-9 容差算相等。"""
    if a[0] < b[0] - 1e-9:
        return True
    if a[0] > b[0] + 1e-9:
        return False
    return (a[1], a[2], a[3]) < (b[1], b[2], b[3])


def _paths_to_targets(
    adj: Mapping[int, Sequence[Tuple[int, int, float]]],
    targets: Mapping[int, int],
) -> Tuple[Dict[int, Tuple[float, int, int]], Dict[int, Tuple[int, int, float]]]:
    """一张网的任务图上，每个焊盘到「最近的目标」怎么走。

    多源最短路：从所有目标同时出发（任务的边不分方向），一遍算完整张网。
    ``adj[焊盘] = [(对端焊盘, conn_id, 边长), ...]``；``targets[焊盘] = 类别序号``
    （小的优先：等长时平面赢过芯片脚）。返回
    ``({焊盘: (到终点的距离, 终点类别序号, 终点焊盘)}, {焊盘: (下一站焊盘, conn_id, 边长)})``。
    距离相同（容差 1e-9）时依次比类别、终点、下一条边的 conn_id，所以结果与
    邻接表的次序无关。每个电容各跑一遍最短路在大网上要几十秒，这样只要一遍。
    """
    best: Dict[int, Tuple[float, int, int, int]] = {}
    nxt: Dict[int, Tuple[int, int, float]] = {}
    heap: List[Tuple[float, int, int, int, int]] = []
    for t in sorted(targets):
        first = (0.0, targets[t], t, -1)
        best[t] = first
        heapq.heappush(heap, first + (t,))
    while heap:
        item = heapq.heappop(heap)
        pad = item[4]
        if best.get(pad) != item[:4]:
            continue  # 过期的堆项
        for other, cid, span in adj.get(pad, ()):
            cand = (item[0] + span, item[1], item[2], cid)
            cur = best.get(other)
            if cur is None or _walk_key_lt(cand, cur):
                best[other] = cand
                nxt[other] = (pad, cid, span)
                heapq.heappush(heap, cand + (other,))
    reach = {p: (k[0], k[1], k[2]) for p, k in best.items()}
    return reach, nxt


def find_decoupling(
    tasks: Iterable[Any],
    pads: Any,
    net_roles: Optional[Mapping[str, Any]] = None,
    plane_pad_ids: Optional[Iterable[int]] = None,
    plane_vias: Optional[Iterable[Any]] = None,
    anchors: Any = None,
    cap_prefixes: Sequence[str] = _CAP_PREFIXES,
    chip_prefixes: Sequence[str] = _CHIP_PREFIXES,
    require_nearest: bool = True,
    power_only: bool = True,
    plane_via_tol_mil: float = 1.0,
    max_span_mil: Optional[float] = None,
    max_hops: int = DEFAULT_CHAIN_HOPS,
) -> Dict[int, Dict[str, Any]]:
    """识别去耦连接：电容焊盘 -> 最近同网芯片电源脚或平面过孔。

    返回 ``{conn_id: info}``，按 conn_id 升序（不依赖任务表顺序）。``info``::

        {'kind': 'pin' | 'plane_via',   # 终点是芯片脚 / 平面（平面焊盘或过孔）
         'net': str, 'cap_pad': int, 'target_pad': int,
         'span_mil': float,             # 这条任务自己的跨度
         'hops': int,                   # 这条任务是电容回路上的第几条边（1 = 电容直连）
         'loop_mil': float,             # 电容到终点的整条回路长度
         'dist_to_target_mil': float}   # 这条任务靠电容那一头离终点还有多远
                                         # （预阶段按它从小到大：芯片脚先出线，再往外串）

    判定分两步：
      1. 直连（``hops == 1``）：任务一端是电容焊盘、另一端不是电容焊盘才算候选。
         * ``plane_via``：另一端焊盘在 ``plane_pad_ids`` 里，或另一端坐标
           ``plane_via_tol_mil`` 内有同网平面过孔。平面优先于芯片脚，与量尺
           ``decap_loop_metrics_v2``（平面网先找过孔）一致。
         * ``pin``：另一端是芯片（U/Q）焊盘。
         * 其它（电阻、电感、电容对电容）直连不算。
         ``require_nearest=True`` 时还要求该端点确实是同类候选里离电容最近的一个
         （容差 1e-6 mil），否则那是干线不是短回路。
      2. 沿任务图接着走（``max_hops >= 2``）：量尺量的是「电容焊盘沿实铜到最近的
         芯片脚 / 同网过孔」的整条回路。MST 任务表里只有离芯片脚最近的那个电容
         有直连边，别的电容挂在电容上，或中间隔着磁珠，所以对每个电容焊盘，在它的
         网上沿任务图（边长 = ``span_mil``）找最近的合格目标（等长时平面优先），
         从电容数起的前 ``max_hops`` 条边都记成去耦任务，``kind`` 取终点的类别
         （已经被别的电容认过的不重复认领，单条边超过 ``max_span_mil`` 的不认）。
         电容焊盘自己已经坐在平面上的（在 ``plane_pad_ids`` 里，或旁边
         ``plane_via_tol_mil`` 内有同网平面过孔）回路长度是 0，不往外认边。
         ``max_hops=1`` 关掉这一步，只认直连。
    ``power_only=True`` 且给了 ``net_roles`` 时，role 不属于
    power/ground/switch_node 的网不算（避免把串在差分线上的耦合电容当成去耦）。
    ``net_roles`` 为 None 时不做 role 过滤。
    """
    tasks = list(tasks)
    ids = _task_ids(tasks)
    by_id = {int(t.conn_id): t for t in tasks}
    plane_ids = {int(p) for p in (plane_pad_ids or ())}
    span_cap = None if max_span_mil is None else float(max_span_mil)

    def _net_ok(net: str) -> bool:
        return bool(net) and (
            not power_only or net_roles is None
            or _role_of(net_roles.get(net)) in _POWER_LIKE_ROLES
        )

    # 同网候选：芯片焊盘、平面目标（平面焊盘 + 平面过孔），按 pad_id / 坐标排序。
    plane_via_xy: Dict[str, List[Tuple[float, float]]] = {}
    for v in (plane_vias or ()):
        net = str(getattr(v, "net", "") or "")
        if not net:
            continue
        plane_via_xy.setdefault(net, []).append((float(v.x), float(v.y)))

    # 平面过孔按格子分桶：判断「这个焊盘旁边有没有同网平面过孔」只查周围 3×3 个桶，
    # 大板子上几千个过孔也不会退化成两两相算。
    via_cell = max(float(plane_via_tol_mil), 1.0) * 2.0
    via_buckets: Dict[str, Dict[Tuple[int, int], List[Tuple[float, float]]]] = {}
    for net, pts in plane_via_xy.items():
        buckets = via_buckets.setdefault(net, {})
        for vx, vy in pts:
            key = (int(math.floor(vx / via_cell)), int(math.floor(vy / via_cell)))
            buckets.setdefault(key, []).append((vx, vy))

    def _near_plane_via(pid: int, xy: Tuple[float, float], net: str) -> bool:
        if pid in plane_ids:
            return True
        buckets = via_buckets.get(net)
        if not buckets:
            return False
        bx = int(math.floor(xy[0] / via_cell))
        by = int(math.floor(xy[1] / via_cell))
        for gx in (bx - 1, bx, bx + 1):
            for gy in (by - 1, by, by + 1):
                for vx, vy in buckets.get((gx, gy), ()):
                    if math.hypot(xy[0] - vx, xy[1] - vy) <= plane_via_tol_mil:
                        return True
        return False

    chip_xy: Dict[str, List[Tuple[float, float]]] = {}
    plane_pad_xy: Dict[str, List[Tuple[float, float]]] = {}
    pad_net: Dict[int, str] = {}
    pad_is_cap: Set[int] = set()
    pad_is_chip: Set[int] = set()
    pad_is_plane: Set[int] = set()
    if pads is not None:
        pad_keys = sorted(pads.keys()) if isinstance(pads, Mapping) else range(len(pads))
        for pid in pad_keys:
            p = _pad_of(pads, pid)
            if p is None:
                continue
            net = str(getattr(p, "net", "") or "")
            if not net:
                continue
            xy = _pad_xy(pads, anchors, pid)
            if xy is None:
                continue
            pid = int(pid)
            pad_net[pid] = net
            comp = str(getattr(p, "component", "") or "")
            if _starts_with_any(comp, chip_prefixes):
                chip_xy.setdefault(net, []).append(xy)
                pad_is_chip.add(pid)
            if pid in plane_ids:
                plane_pad_xy.setdefault(net, []).append(xy)
            if _near_plane_via(pid, xy, net):
                pad_is_plane.add(pid)
            if _starts_with_any(comp, cap_prefixes):
                pad_is_cap.add(pid)
    for d in (chip_xy, plane_pad_xy, plane_via_xy):
        for net in d:
            d[net] = sorted(d[net])

    found: Dict[int, Dict[str, Any]] = {}

    def _record(
        cid: int, kind: str, net: str, cap: int, target: int,
        span: float, hops: int, loop: float, dist_to_target: float,
    ) -> None:
        found[cid] = {
            "kind": kind,
            "net": net,
            "cap_pad": cap,
            "target_pad": target,
            "span_mil": span,
            "hops": hops,
            "loop_mil": loop,
            "dist_to_target_mil": dist_to_target,
        }

    # 第 1 步：直连。
    for cid in ids:
        task = by_id[cid]
        net = _task_net(task)
        if not _net_ok(net):
            continue
        span = _task_span(task, pads, anchors)
        if span_cap is not None and span > span_cap:
            continue
        pa, pb = int(task.pad_a), int(task.pad_b)
        for cap, other in ((pa, pb), (pb, pa)):
            if not _starts_with_any(_pad_component(pads, cap), cap_prefixes):
                continue
            if _starts_with_any(_pad_component(pads, other), cap_prefixes):
                continue  # 电容对电容不是直连去耦回路
            cap_net = _pad_net(pads, cap)
            if cap_net and cap_net != net:
                continue
            cap_xy = _pad_xy(pads, anchors, cap)
            other_xy = _pad_xy(pads, anchors, other)
            if cap_xy is None or other_xy is None:
                continue
            dist = math.hypot(cap_xy[0] - other_xy[0], cap_xy[1] - other_xy[1])

            if _near_plane_via(other, other_xy, net):
                kind = "plane_via"
                cands = plane_pad_xy.get(net, []) + plane_via_xy.get(net, [])
            elif _starts_with_any(_pad_component(pads, other), chip_prefixes):
                kind = "pin"
                cands = chip_xy.get(net, [])
            else:
                continue

            if require_nearest and cands:
                nearest = min(math.hypot(cap_xy[0] - cx, cap_xy[1] - cy) for cx, cy in cands)
                if nearest < dist - 1e-6:
                    continue
            _record(cid, kind, net, cap, other, span, 1, dist, dist)
            break

    # 第 2 步：沿任务图接着走（串联的电容 / 磁珠）。
    if int(max_hops) >= 2 and pads is not None:
        adj: Dict[str, Dict[int, List[Tuple[int, int, float]]]] = {}
        for tid in ids:
            task = by_id[tid]
            net = _task_net(task)
            if not _net_ok(net):
                continue
            pa, pb = int(task.pad_a), int(task.pad_b)
            if pa == pb:
                continue
            net_adj = adj.setdefault(net, {})
            span = _task_span(task, pads, anchors)
            net_adj.setdefault(pa, []).append((pb, tid, span))
            net_adj.setdefault(pb, []).append((pa, tid, span))
        for net in sorted(adj):
            net_adj = adj[net]
            targets = {
                pid: (0 if pid in pad_is_plane else 1)
                for pid in net_adj if pid in pad_is_plane or pid in pad_is_chip
            }
            if not targets:
                continue
            reach, nxt = _paths_to_targets(net_adj, targets)
            for cap in sorted(pid for pid in pad_is_cap if pad_net.get(pid) == net):
                hit = reach.get(cap)
                if hit is None:
                    continue
                loop, rank, target = hit
                kind = "plane_via" if rank == 0 else "pin"
                edges: List[Tuple[int, float]] = []
                cur = cap
                for _step in range(int(max_hops)):
                    step = nxt.get(cur)
                    if step is None:
                        break
                    cur, cid, span = step
                    edges.append((cid, span))
                walked = 0.0
                for hops, (cid, span) in enumerate(edges, start=1):
                    before = walked
                    walked += span
                    if cid in found:
                        continue  # 别的电容（或这一条自己的直连）已经认过
                    if span_cap is not None and span > span_cap:
                        continue
                    # 离终点的距离从这条任务靠电容的那一头量：贴着芯片脚的边最小。
                    _record(cid, kind, net, cap, target, span, hops, loop, loop - before)

    return {cid: found[cid] for cid in sorted(found)}


# ---------------------------------------------------------------------------
# 2. 差分对识别（规则镜像 gpurouter/engine/human_diff.py::_diff_pairs）
# ---------------------------------------------------------------------------
def _diff_base(net: str, known: Iterable[str]) -> Optional[Tuple[str, str]]:
    """human_common._diff_base 的逐字镜像（只用于名字回退分支的类别判定）。"""
    if not net:
        return None
    for suffix in ("P", "N"):
        if net.upper().endswith(suffix) and len(net) > 1:
            base = net[:-1]
            partner = base + ("N" if suffix == "P" else "P")
            if partner in known:
                return base, partner
    m = re.search(r"([+-])", net)
    if m:
        base = net[: m.start()] + net[m.end():]
        sign = m.group(1)
        partner = net[: m.start()] + ("-" if sign == "+" else "+") + net[m.end():]
        if partner in known:
            return base, partner
    return None


def categorise_nets(nets: Iterable[str]) -> Dict[str, str]:
    """human_common.categorise_nets 的逐字镜像（本模块不 import 它）。"""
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


def _polarity(a: str, b: str) -> Optional[Tuple[str, str]]:
    """按名字定 P/N；分不出来返回 None。

    规则：
      * 两个名字只差一个字符（位置任意）：P/N、+/-、DP/DM（即 P/M）都算，
        P、+、DP 那一侧是 P；
      * 否则看结尾：一个以 DP / P / + 结尾、另一个以 DM / N / - 结尾，前者是 P；
      * 都不行返回 None，由调用方决定取字典序小的还是丢掉。
    """
    ua, ub = a.upper(), b.upper()
    if len(ua) == len(ub):
        diff = [i for i, (x, y) in enumerate(zip(ua, ub)) if x != y]
        if len(diff) == 1:
            ca, cb = ua[diff[0]], ub[diff[0]]
            if {ca, cb} in ({"P", "N"}, {"P", "M"}):
                return (a, b) if ca == "P" else (b, a)
            if {ca, cb} == {"+", "-"}:
                return (a, b) if ca == "+" else (b, a)
    ka, kb = _name_polarity(ua), _name_polarity(ub)
    if ka and kb and ka != kb:
        return (a, b) if ka == "P" else (b, a)
    return None


def _name_polarity(upper: str) -> str:
    """按结尾看一个网名是 P 侧（DP / P / +）、N 侧（DM / N / -）还是看不出来（空串）。"""
    if upper.endswith(("DP", "P", "+")):
        return "P"
    if upper.endswith(("DM", "N", "-")):
        return "N"
    return ""


def diff_pair_nets(
    known_nets: Iterable[str],
    per_net: Optional[Mapping[str, Any]] = None,
    ambiguous: str = "lex",
) -> List[Tuple[str, str]]:
    """返回 ``[(P 网名, N 网名), ...]``，按 (P, N) 升序。

    与 human_diff._diff_pairs 同规则：给了 ``per_net`` 且能配出至少一对时，
    只用 ``diff_partner`` 链接（两条网都必须在 ``known_nets`` 里，每条网只用
    一次）；否则回退到名字规则（``categorise_nets`` 判为 differential、
    ``*P/*N`` 或 ``*+/*-`` 结尾）。

    两点与 human_diff 的差别，都是为了确定性：
      * human_diff 的约束分支按 per_net 的遍历顺序定谁是 P；这里按名字定极性
        （``_polarity``），分不出来时 ``ambiguous='lex'`` 取字典序小的当 P，
        ``ambiguous='skip'`` 直接丢掉这一对。
      * 输出按 (P, N) 排序，不依赖 dict 遍历顺序。
    """
    known = {str(n) for n in known_nets if n}
    pairs: List[Tuple[str, str]] = []
    seen: set = set()
    if per_net is not None:
        for n in sorted(known):
            if n in seen or n not in per_net:
                continue
            p = _partner_of(per_net[n])
            if not p or p == n or p in seen or p not in known or n not in known:
                continue
            pol = _polarity(n, p)
            if pol is None:
                if ambiguous == "skip":
                    continue
                pol = tuple(sorted((n, p)))  # type: ignore[assignment]
            seen.update((n, p))
            pairs.append((pol[0], pol[1]))
    if pairs:
        return sorted(pairs)

    # 名字回退：逐字照搬 human_diff._diff_pairs 的后半段（含它的 +/- 怪癖：
    # 以 + 或 - 结尾时，伙伴是 base+"N" / base+"P"，不是 base+"-" / base+"+"）。
    cats = categorise_nets(known)
    bases: Dict[str, Dict[str, str]] = {}
    for n in sorted(known):
        if cats.get(n) != "differential":
            continue
        pol = None
        base = None
        if n.upper().endswith("P") and len(n) > 1:
            base, pol = n[:-1], "P"
        elif n.upper().endswith("N") and len(n) > 1:
            base, pol = n[:-1], "N"
        elif n.endswith("+") or n.endswith("-"):
            base, pol = n[:-1], "P" if n.endswith("+") else "N"
        if pol is None or base is None:
            continue
        partner = base + ("N" if pol == "P" else "P")
        if partner in known and cats.get(partner) == "differential":
            bases.setdefault(base, {})[pol] = n
    out = [(d["P"], d["N"]) for _b, d in sorted(bases.items()) if "P" in d and "N" in d]
    return sorted(out)


def find_diff_pairs(
    tasks: Iterable[Any],
    per_net: Optional[Mapping[str, Any]] = None,
    known_nets: Optional[Iterable[str]] = None,
    pads: Any = None,
    anchors: Any = None,
    ambiguous: str = "lex",
) -> List[Tuple[int, int]]:
    """按 human_diff.py 的规则识别差分对，返回 ``[(P 的 conn_id, N 的 conn_id), ...]``。

    * 网级配对用 ``diff_pair_nets``；``known_nets`` 缺省时取任务表里出现过的网。
    * 任务级配对：同一对网里 P 的每个任务配一个 N 的任务。给了 ``pads``（或
      ``anchors``）时按端点几何贪心匹配——对每个 P 任务（conn_id 升序）取
      「两端点距离之和最小」的未用 N 任务，平手取 conn_id 小的；没给坐标时
      两边都按 (span_mil, conn_id) 排序后按下标配对。
    * 配不上对的差分任务不进预阶段（留给「其余网络」）。
    * 输出按 (P 网名, N 网名, P conn_id, N conn_id) 排序，与任务表顺序无关。
    """
    tasks = list(tasks)
    by_net: Dict[str, List[Any]] = {}
    for t in tasks:
        by_net.setdefault(_task_net(t), []).append(t)
    known = sorted({n for n in by_net if n}) if known_nets is None else sorted({str(n) for n in known_nets if n})

    out: List[Tuple[int, int]] = []
    for p_net, n_net in diff_pair_nets(known, per_net=per_net, ambiguous=ambiguous):
        p_tasks = sorted(by_net.get(p_net, []), key=lambda t: int(t.conn_id))
        n_tasks = sorted(by_net.get(n_net, []), key=lambda t: int(t.conn_id))
        if not p_tasks or not n_tasks:
            continue
        if pads is None and anchors is None:
            pk = sorted(p_tasks, key=lambda t: (_task_span(t, None, None), int(t.conn_id)))
            nk = sorted(n_tasks, key=lambda t: (_task_span(t, None, None), int(t.conn_id)))
            for pt, nt in zip(pk, nk):
                out.append((int(pt.conn_id), int(nt.conn_id)))
            continue
        used: set = set()
        for pt in p_tasks:
            a = _pad_xy(pads, anchors, int(pt.pad_a))
            b = _pad_xy(pads, anchors, int(pt.pad_b))
            best = None
            best_key: Optional[Tuple[float, int]] = None
            for nt in n_tasks:
                ncid = int(nt.conn_id)
                if ncid in used:
                    continue
                c = _pad_xy(pads, anchors, int(nt.pad_a))
                d = _pad_xy(pads, anchors, int(nt.pad_b))
                if a is None or b is None or c is None or d is None:
                    cost = abs(_task_span(pt, None, None) - _task_span(nt, None, None))
                else:
                    cost = min(
                        math.hypot(a[0] - c[0], a[1] - c[1]) + math.hypot(b[0] - d[0], b[1] - d[1]),
                        math.hypot(a[0] - d[0], a[1] - d[1]) + math.hypot(b[0] - c[0], b[1] - c[1]),
                    )
                key = (cost, ncid)
                if best_key is None or key < best_key:
                    best_key, best = key, nt
            if best is None:
                break
            used.add(int(best.conn_id))
            out.append((int(pt.conn_id), int(best.conn_id)))
    by_id = {int(t.conn_id): t for t in tasks}
    out.sort(
        key=lambda pr: (_task_net(by_id[pr[0]]), _task_net(by_id[pr[1]]), pr[0], pr[1])
    )
    return out


# ---------------------------------------------------------------------------
# 3. 顺序预阶段计划
# ---------------------------------------------------------------------------
def _dec_info(decoupling: Any, cid: int) -> Mapping[str, Any]:
    """``decoupling`` 里某条任务的识别信息；键可以是 int 或 str，拿不到给空字典。"""
    if not isinstance(decoupling, Mapping):
        return {}
    info = decoupling.get(cid)
    if info is None:
        info = decoupling.get(str(cid))
    return info if isinstance(info, Mapping) else {}


def prestage_plan(
    tasks: Iterable[Any],
    decoupling: Any,
    diff_pairs: Iterable[Tuple[int, int]],
    bundle_groups: Optional[Iterable[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """顺序预阶段计划（纯函数，不查开关）。

    返回::

        {
          'prestage_order': [conn_id, ...],       # 预阶段里串行布线的顺序
          'exclude': frozenset(conn_id),          # 要从批量首轮排除的集合
          'exclude_ids': [conn_id, ...],          # 同一批，按 conn_id 升序
          'segments': {
              'decoupling': [conn_id, ...],
              'diff_pairs': [[p, n], ...],        # P 紧挨着 N
              'bus_groups': [[conn_id, ...], ...],
          },
          'counts': {'decoupling': n, 'diff_pairs': n, 'bus_groups': n, 'prestage': n},
          'p_of_n': {n: p}, 'n_of_p': {p: n},     # 差分钩子用：布 N 时取哪一根 P
          'segment_of': {conn_id: 'decoupling' | 'diff_p' | 'diff_n' | 'bus'},
        }

    规则：
      * 顺序 = 去耦 → 差分对 → 总线组。
        - 去耦按「这条任务靠电容那一头离终点还有多远」从小到大：短回路先布；
          串联回路上贴着芯片脚的那条边最小，所以是芯片脚先出线、再一级级往外
          串到电容。平手按 (span_mil, 网名, conn_id)。直连边的这个距离就是它
          自己的跨度，所以只有直连边时等于按 (span_mil, 网名, conn_id) 排。
        - 差分对每对 P 在前、N 紧跟；对与对之间用引擎自己的键
          ``(-priority, 网名, span_mil, conn_id)`` 按 P 任务排。
        - 总线组保持传入的组顺序和组内顺序，本模块不重排。
      * 一个 conn_id 最多属于一段，优先级 去耦 > 差分 > 总线；被前面占掉的
        成员从后面剔除（差分对被占掉一个成员就整对不预置）。
      * ``bundle_groups=None`` 表示不做总线这一段（单开 HR_ORDER 时就是这样）。
      * 其余网络不在输出里出现，引擎现有顺序一个不动。
    ``decoupling`` 是 ``find_decoupling`` 的结果；只给一串 conn_id 也行
    （那样去耦段就按 (span_mil, 网名, conn_id) 排）。
    """
    tasks = list(tasks)
    by_id = {int(t.conn_id): t for t in tasks}

    if isinstance(decoupling, Mapping):
        dec_src = sorted(int(c) for c in decoupling)
    else:
        dec_src = sorted({int(c) for c in (decoupling or ())})

    def _dec_key(cid: int) -> Tuple[float, float, str, int]:
        span = _task_span(by_id[cid], None, None)
        try:
            dist = float(_dec_info(decoupling, cid).get("dist_to_target_mil", span))
        except (TypeError, ValueError):
            dist = span
        return (dist, span, _task_net(by_id[cid]), cid)

    decap_ids = [cid for cid in dec_src if cid in by_id]
    decap_ids.sort(key=_dec_key)
    claimed = set(decap_ids)

    seen_pairs: Set[Tuple[int, int]] = set()
    pair_list: List[Tuple[int, int]] = []
    for pr in diff_pairs or ():
        p, n = int(pr[0]), int(pr[1])
        if p == n or p not in by_id or n not in by_id or (p, n) in seen_pairs:
            continue
        seen_pairs.add((p, n))
        pair_list.append((p, n))

    def _pair_key(pr: Tuple[int, int]) -> Tuple[int, str, float, int, str, int]:
        p, n = pr
        tp = by_id[p]
        return (-_task_prio(tp), _task_net(tp), _task_span(tp, None, None), p,
                _task_net(by_id[n]), n)

    pair_list.sort(key=_pair_key)
    pairs: List[List[int]] = []
    for p, n in pair_list:
        if p in claimed or n in claimed:
            continue
        claimed.update((p, n))
        pairs.append([p, n])

    groups: List[List[int]] = []
    if bundle_groups is not None:
        for g in bundle_groups:
            members: List[int] = []
            for cid in g:
                cid = int(cid)
                if cid in by_id and cid not in claimed and cid not in members:
                    members.append(cid)
            if members:
                claimed.update(members)
                groups.append(members)

    order: List[int] = list(decap_ids)
    for p, n in pairs:
        order.extend((p, n))
    for g in groups:
        order.extend(g)

    segment_of: Dict[int, str] = {cid: "decoupling" for cid in decap_ids}
    for p, n in pairs:
        segment_of[p] = "diff_p"
        segment_of[n] = "diff_n"
    for g in groups:
        for cid in g:
            segment_of[cid] = "bus"
    dec_map = decoupling if isinstance(decoupling, Mapping) else {cid: {} for cid in decap_ids}

    return {
        "prestage_order": order,
        "exclude": frozenset(order),
        "exclude_ids": sorted(order),
        "segments": {
            "decoupling": decap_ids,
            "diff_pairs": pairs,
            "bus_groups": groups,
        },
        "counts": {
            "decoupling": len(decap_ids),
            "diff_pairs": len(pairs),
            "bus_groups": len(groups),
            "prestage": len(order),
        },
        "p_of_n": {n: p for p, n in pairs},
        "n_of_p": {p: n for p, n in pairs},
        "segment_of": segment_of,
        "decoupling": dec_map,
    }


def pair_adjacent_order(ids: Iterable[int], diff_pairs: Iterable[Tuple[int, int]]) -> List[int]:
    """把一份待布清单重排：每对里 P 紧挨在 N 前面，其余任务的相对次序不变。

    预阶段之后的轮次里，冲突 / 没布通的任务会回到 ``dirty_ids``，引擎按键重排后
    P、N 不一定还挨着。接线时在串行分支前用它重排一次即可。一对放在它两个成员
    里先出现的那个位置；只有一半在清单里的任务原地不动。
    """
    ids = [int(c) for c in ids]
    pos = {cid: i for i, cid in enumerate(ids)}
    slot_of: Dict[int, Tuple[int, int, int]] = {}
    for pr in diff_pairs or ():
        p, n = int(pr[0]), int(pr[1])
        if p == n or p not in pos or n not in pos or p in slot_of or n in slot_of:
            continue
        info = (min(pos[p], pos[n]), p, n)
        slot_of[p] = info
        slot_of[n] = info
    out: List[int] = []
    for cid in ids:
        info = slot_of.get(cid)
        if info is None:
            out.append(cid)
        elif pos[cid] == info[0]:
            out.extend((info[1], info[2]))
    return out


# ---------------------------------------------------------------------------
# 4. 去耦任务的优先级与 via_cost 覆盖
# ---------------------------------------------------------------------------
def decap_via_cost(base_via_cost: float, mult: float = DECAP_VIA_COST_MULT) -> float:
    """去耦任务的 via_cost = 基准 × ``mult``。

    ``forbid_via_layer_change`` 的 1e7 哨兵不动；乘数夹到 [0, 1]（本模块只
    「降低」，不抬高）。
    """
    base = float(base_via_cost)
    if base >= VIA_COST_SENTINEL:
        return base
    m = min(1.0, max(0.0, float(mult)))
    return base * m


def decoupling_overrides(
    decoupling: Mapping[int, Mapping[str, Any]],
    priority: int = DECAP_PRIORITY,
    via_cost_mult: float = DECAP_VIA_COST_MULT,
) -> Dict[int, Dict[str, Any]]:
    """``{conn_id: {'priority': int, 'via_cost_mult': float, 'kind': str, 'hops': int}}``，按 conn_id 升序。

    纯函数：只读 ``decoupling``，不改任务对象。接入时：
      * 任务表建好之后把每个 conn_id 的 ``priority`` 抬到 ``max(原值, priority)``；
      * ``_route_single_task`` 里算完 ``task_via_cost`` 之后乘 ``decap_via_cost(task_via_cost, mult)``。
    """
    out: Dict[int, Dict[str, Any]] = {}
    for cid in sorted(int(c) for c in decoupling):
        info = _dec_info(decoupling, cid)
        out[cid] = {
            "priority": int(priority),
            "via_cost_mult": float(via_cost_mult),
            "kind": str(info.get("kind", "")),
            "hops": int(info.get("hops", 1) or 1),
        }
    return out


# ---------------------------------------------------------------------------
# 入口函数（查开关）
# ---------------------------------------------------------------------------
def order_prestage(
    tasks: Iterable[Any],
    pads: Any = None,
    per_net: Optional[Mapping[str, Any]] = None,
    plane_pad_ids: Optional[Iterable[int]] = None,
    plane_vias: Optional[Iterable[Any]] = None,
    anchors: Any = None,
    bundle_groups: Optional[Iterable[Sequence[int]]] = None,
    known_nets: Optional[Iterable[str]] = None,
    decoupling: Optional[Mapping[int, Mapping[str, Any]]] = None,
    diff_pairs: Optional[Iterable[Tuple[int, int]]] = None,
    **find_kwargs: Any,
) -> Optional[Dict[str, Any]]:
    """入口：开关关着返回 ``None``（不读任务、不改输入）。

    开关开着返回 ``prestage_plan(...)`` 的结果，外加 ``'enabled': True``、
    ``'bundle_enabled'`` 和 ``'overrides'``（= ``decoupling_overrides`` 的结果，
    优先级和 via_cost 覆盖值，省得接线时再识别一遍）。总线一段只在
    ``GPUROUTER_HR_ORDER`` 与 ``GPUROUTER_HR_BUNDLE`` 同时为 1 且传了
    ``bundle_groups`` 时才做。

    ``decoupling`` / ``diff_pairs`` 传了就不再识别（``find_kwargs`` 只在
    自己识别去耦时才用到）。
    """
    if not enabled():
        return None
    tasks = list(tasks)  # 生成器只吃一次；下面的识别和计划共用同一份
    if decoupling is None:
        decoupling = find_decoupling(
            tasks, pads, net_roles=per_net, plane_pad_ids=plane_pad_ids,
            plane_vias=plane_vias, anchors=anchors, **find_kwargs
        )
    if diff_pairs is None:
        diff_pairs = find_diff_pairs(tasks, per_net=per_net, known_nets=known_nets, pads=pads, anchors=anchors)
    use_bundle = bundle_groups is not None and bundle_enabled()
    plan = prestage_plan(tasks, decoupling, diff_pairs, list(bundle_groups) if use_bundle else None)
    plan["enabled"] = True
    plan["bundle_enabled"] = bool(use_bundle)
    plan["overrides"] = decoupling_overrides(decoupling)
    return plan


def decoupling_task_overrides(
    tasks: Iterable[Any],
    pads: Any = None,
    per_net: Optional[Mapping[str, Any]] = None,
    plane_pad_ids: Optional[Iterable[int]] = None,
    plane_vias: Optional[Iterable[Any]] = None,
    anchors: Any = None,
    priority: int = DECAP_PRIORITY,
    via_cost_mult: float = DECAP_VIA_COST_MULT,
    **find_kwargs: Any,
) -> Dict[int, Dict[str, Any]]:
    """入口：开关关着返回 ``{}``（不读任务、不改输入）。

    开关开着返回 ``decoupling_overrides(find_decoupling(...))``。只要优先级和
    via_cost 覆盖值时用这个；要预阶段计划就用 ``order_prestage``，它的
    ``'overrides'`` 和这里算出来的一样。
    """
    if not enabled():
        return {}
    dec = find_decoupling(
        list(tasks), pads, net_roles=per_net, plane_pad_ids=plane_pad_ids,
        plane_vias=plane_vias, anchors=anchors, **find_kwargs
    )
    return decoupling_overrides(dec, priority=priority, via_cost_mult=via_cost_mult)


# ---------------------------------------------------------------------------
# 环形代价场（三个模块统一的签名；键名与 human_bundle.ring_field 对齐。
# 本模块的预阶段用不到，留给接线的人在预阶段里给后一根留位置时用。）
# ---------------------------------------------------------------------------
def ring_field(
    segments: Sequence[Sequence[float]],
    ring_dist: float,
    ring_halfwidth: float,
    mult_ring: float,
    mult_other: float,
    pitch: float,
    origin: Tuple[float, float] = (0.0, 0.0),
    bounds: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """中心线外 ``ring_dist`` 处、半宽 ``ring_halfwidth`` 的环带格子。

    ``segments`` 是 ``[(layer, x0, y0, x1, y1), ...]`` 的中心线（mil，任意角度），
    多出来的第 6 个元素（线宽）忽略。
    返回 ``{'ring': {layer: (ys, xs)}, 'mult_ring': float, 'mult_other': float}``，
    ``(ys, xs)`` 是 int32 下标数组，按 (y, x) 字典序升序、不重复。

    格子约定与引擎 ``ExactStaticField`` 一致：格心在
    ``origin + (gx * pitch, gy * pitch)``。接线时 ``origin`` 传
    ``(sfield.ox, sfield.oy)``；``bounds`` 传 ``(sfield.nx, sfield.ny)`` 就裁掉
    越界格子，不传不裁（可能落到网格外，由调用方负责）。
    环带 = 格心到线段（两端封口的胶囊）的距离落在
    ``[ring_dist - ring_halfwidth, ring_dist + ring_halfwidth]``（含边界，容差 1e-9）。
    """
    pitch = float(pitch)
    if pitch <= 0.0:
        raise ValueError("pitch must be > 0")
    if float(ring_halfwidth) < 0.0:
        raise ValueError("ring_halfwidth must be >= 0")
    ox, oy = float(origin[0]), float(origin[1])
    nx = None if bounds is None else int(bounds[0])
    ny = None if bounds is None else int(bounds[1])
    lo = max(0.0, float(ring_dist) - float(ring_halfwidth))
    hi = float(ring_dist) + float(ring_halfwidth)
    empty = {"ring": {}, "mult_ring": float(mult_ring), "mult_other": float(mult_other)}
    if hi <= 0.0:
        return empty
    lo2, hi2 = max(0.0, lo - 1e-9) ** 2, (hi + 1e-9) ** 2

    acc_y: Dict[int, List[np.ndarray]] = {}
    acc_x: Dict[int, List[np.ndarray]] = {}
    for seg in segments:
        if len(seg) < 5:
            raise ValueError("each segment needs (layer, x0, y0, x1, y1)")
        layer, x0, y0, x1, y1 = seg[0], float(seg[1]), float(seg[2]), float(seg[3]), float(seg[4])
        gx0 = int(math.floor((min(x0, x1) - hi - ox) / pitch))
        gy0 = int(math.floor((min(y0, y1) - hi - oy) / pitch))
        gx1 = int(math.ceil((max(x0, x1) + hi - ox) / pitch))
        gy1 = int(math.ceil((max(y0, y1) + hi - oy) / pitch))
        if nx is not None:
            gx0, gx1 = max(0, gx0), min(nx - 1, gx1)
        if ny is not None:
            gy0, gy1 = max(0, gy0), min(ny - 1, gy1)
        if gx1 < gx0 or gy1 < gy0:
            continue
        xs = ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * pitch
        ys = oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * pitch
        xx = xs[None, :]
        yy = ys[:, None]
        vx, vy = x1 - x0, y1 - y0
        dd = vx * vx + vy * vy
        if dd <= 0.0:
            d2 = (xx - x0) ** 2 + (yy - y0) ** 2
        else:
            t = ((xx - x0) * vx + (yy - y0) * vy) / dd
            np.clip(t, 0.0, 1.0, out=t)
            d2 = (xx - x0 - t * vx) ** 2 + (yy - y0 - t * vy) ** 2
        ly, lx = np.nonzero((d2 >= lo2) & (d2 <= hi2))
        if ly.size == 0:
            continue
        acc_y.setdefault(int(layer), []).append((ly + gy0).astype(np.int64))
        acc_x.setdefault(int(layer), []).append((lx + gx0).astype(np.int64))

    ring: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for layer in sorted(acc_y):
        ys_all = np.concatenate(acc_y[layer])
        xs_all = np.concatenate(acc_x[layer])
        if ys_all.size == 0:
            continue
        # np.unique(axis=0) 按 (y, x) 字典序去重排序，等价于按线性下标升序。
        uniq = np.unique(np.stack([ys_all, xs_all], axis=1), axis=0)
        ring[layer] = (uniq[:, 0].astype(np.int32), uniq[:, 1].astype(np.int32))
    return {"ring": ring, "mult_ring": float(mult_ring), "mult_other": float(mult_other)}



# ---------------------------------------------------------------------------
# B2 去耦直连优化原型（2026-12-22，纯函数，尚未接进 pathfinder）
# ---------------------------------------------------------------------------
#: 走廊带（decap_corridor_field）的代价乘子：落在电容-芯片脚直连走廊里的格子乘这个数
#: （< 1 是折扣，吸引去耦任务走最短的直连路径，而不是绕行把回路拉长）。
CORRIDOR_MULT = 0.75


def decap_corridor_field(
    cap_xy: Tuple[float, float],
    target_xy: Tuple[float, float],
    pitch: float,
    layers: Iterable[int] = (0,),
    *,
    half_width_mil: float = 6.0,
    mult: float = CORRIDOR_MULT,
    origin: Tuple[float, float] = (0.0, 0.0),
    bounds: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """去耦直连走廊：电容焊盘到芯片脚（或平面过孔）直线段两侧 ``half_width_mil`` 内的格子。

    B2 根因（scratch/pkgB_20261218/b2_rootcause_probe.json）：M4_FULL 上 59 只
    ``too_long`` 里有 24 只电容到芯片脚的直线距离 <= 3.41 mm，但布出来的实铜回路超过
    3.41 mm；它们是布线可以再压的（另有 35 只直线就超了，是物理天花板）。这个走廊场
    给电容→芯片脚直线上的格子一个折扣（``mult`` < 1），让去耦任务在预阶段（HR_ORDER）
    贴着直线走，把回路压回阈值以内。

    纯函数：返回与 ``ring_field`` 相同形状的字典
    ``{'ring': {layer: (ys, xs)}, 'mult_ring': mult, 'mult_other': 1.0}``。
    格子中心到线段的距离 ``d <= half_width_mil`` 算走廊；``bounds`` 给
    ``(nx, ny)`` 时裁剪到网格内。电容与芯片脚重合（零长度线段）时退化为一个点。
    """
    pitch = float(pitch)
    if not pitch > 0.0:
        raise ValueError("pitch must be > 0")
    if half_width_mil < 0.0:
        raise ValueError("half_width_mil must be >= 0")
    out: Dict[str, Any] = {"ring": {}, "mult_ring": float(mult), "mult_other": 1.0}
    x0, y0 = float(cap_xy[0]), float(cap_xy[1])
    x1, y1 = float(target_xy[0]), float(target_xy[1])
    ox, oy = float(origin[0]), float(origin[1])
    r = float(half_width_mil)
    gx0 = int(math.floor((min(x0, x1) - r - ox) / pitch))
    gx1 = int(math.ceil((max(x0, x1) + r - ox) / pitch))
    gy0 = int(math.floor((min(y0, y1) - r - oy) / pitch))
    gy1 = int(math.ceil((max(y0, y1) + r - oy) / pitch))
    if bounds is not None:
        nx, ny = int(bounds[0]), int(bounds[1])
        gx0, gx1 = max(0, gx0), min(nx - 1, gx1)
        gy0, gy1 = max(0, gy0), min(ny - 1, gy1)
    if gx1 < gx0 or gy1 < gy0:
        return out
    xs = ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * pitch
    ys = oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * pitch
    vx, vy = x1 - x0, y1 - y0
    dd = vx * vx + vy * vy
    xx = xs[None, :]
    yy = ys[:, None]
    if dd <= 0.0:
        d2 = (xx - x0) ** 2 + (yy - y0) ** 2
    else:
        t = ((xx - x0) * vx + (yy - y0) * vy) / dd
        np.clip(t, 0.0, 1.0, out=t)
        d2 = (xx - x0 - t * vx) ** 2 + (yy - y0 - t * vy) ** 2
    my, mx = np.nonzero(d2 <= (r + 1e-9) ** 2)
    if my.size == 0:
        return out
    ys_i = (my + gy0).astype(np.int32)
    xs_i = (mx + gx0).astype(np.int32)
    for li in sorted({int(l) for l in layers}):
        out["ring"][li] = (ys_i, xs_i)
    return out


__all__ = [
    "ENV_ORDER", "ENV_BUNDLE", "DECAP_PRIORITY", "DECAP_VIA_COST_MULT",
    "VIA_COST_SENTINEL", "DEFAULT_CHAIN_HOPS",
    "enabled", "bundle_enabled",
    "find_decoupling", "diff_pair_nets", "find_diff_pairs", "categorise_nets",
    "prestage_plan", "pair_adjacent_order", "decoupling_overrides", "decap_via_cost",
    "order_prestage", "decoupling_task_overrides", "ring_field",
    "CORRIDOR_MULT", "decap_corridor_field",
]
