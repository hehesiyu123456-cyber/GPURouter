"""human_corridor — 化工厂管廊式 · 全局总线主干走廊规划（v2.0 战线 3）。

单一显式总开关 ``GPUROUTER_V2_CORRIDOR``（默认 ``0``；只有字面量 ``"1"`` 开启）。
对接已有 :mod:`human_overlay.CostOverlay`，不改波形内核、不改三道锁；全关时
本模块一字节都不参与，SES 与参照逐字节一致。

主人提出的「化工厂管廊」思想落到三段纯函数：

1. **管廊抽象**：对每条多线总线组（``N >= 3`` 条成员）按
   ``W_corridor = N * track_w + (N - 1) * clearance + margin`` 计算组宽，
   在**膨胀障碍物半宽 ``W_corridor / 2``** 的粗粒度可通行性网格上做
   8-邻域 Dijkstra，找一条所有成员都能同层并排通过的主干走廊（Trunk Path）。
   粗网格取自每层的 ``(hard_perm_cpu | (static_neck_cpu > 0))``；膨胀半径用
   ``W_corridor / 2``（保守地取在内层障碍上），保证整条走廊宽度内无障碍。
2. **出入口解交叉（Pin-Order 扇区）**：按起点/终点焊盘在走廊法向上的投影
   排序，为组内成员分配平行车道号 ``lane = 0 .. N-1``，并生成每条车道的
   中心折线（沿走廊按法向平移 ``(lane - (N-1)/2) * lane_pitch``）。
3. **管廊引导场**：为第 ``lane`` 条成员在其专属车道铺低代价吸引槽
   （``mult_lane = 0.55``），对非管廊层施加温和分层约束（``mult_other_layer = 2.2``），
   并为组外普通信号在管廊区设软避让罚分（``mult_avoid = 1.45``），
   避免零散信号斜劈切断管廊。所有乘子都通过 ``CostOverlay.effective`` 的
   ``rings`` / ``other`` 传入，历史网格只乘正数，波前单调性不变。

无可行宽走廊时优雅回退：返回 ``None`` 并留空引导场，调用方退回现有
``HR_BUNDLE`` 的吸引环逻辑，不卡死、不改变关闭路径。

模块约定（与 human_bundle 一致）：顶层只 import 标准库与 numpy，不读环境变量
（除 ``enabled()``），长度单位 mil，格子尺寸显式传 ``pitch``，全部函数确定性。
"""
from __future__ import annotations

import heapq
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "ENV_FLAG", "MIN_GROUP_MEMBERS", "MAX_GROUP_MEMBERS", "LANE_MULT",
    "OTHER_LAYER_MULT", "AVOID_MULT", "enabled", "corridor_width",
    "coarse_passable", "trunk_path", "lane_order", "lane_polylines",
    "plan_corridor", "corridor_field", "avoid_field", "trunk_path_with_snaps",
]

ENV_FLAG = "GPUROUTER_V2_CORRIDOR"

#: 与 HR_BUNDLE 同口径（量尺 v2：>= 3 条不同网络才成组）。
MIN_GROUP_MEMBERS = 3
MAX_GROUP_MEMBERS = 16
#: 管廊宽度附加余量（mil），覆盖离散化误差与网格 sagitta。
CORRIDOR_MARGIN_MIL = 4.0
#: 粗网格相对主网格的降采样倍率（每 2 格取 1 格障碍，按块 OR）。
COARSE_FACTOR = 4
#: 单个管廊在粗网格上的最大扩展节点数（护栏，防病态板卡死）。
MAX_EXPANSIONS = 400_000
#: 出入口扇区受阻时允许在粗网格上外扩的搜索半径（格），仍只受单一总开关控制。
SNAP_SECTOR_MAX_RADIUS = 12

# 引导场乘子（只做折扣/温和惩罚，均 > 0，波前保持单调）
LANE_MULT = 0.7
OTHER_LAYER_MULT = 1.0
AVOID_MULT = 1.25
#: 车道槽半厚（mil）：至少覆盖一格，且不超过半个车道间距。
LANE_HALFWIDTH_MIL = 1.0
#: 组外信号软避让的管廊外扩（mil）。
AVOID_MARGIN_MIL = 4.0


def enabled() -> bool:
    """开关只在被调用时读：``GPUROUTER_V2_CORRIDOR=1`` 才开。"""
    return os.environ.get(ENV_FLAG, "0") == "1"


def _anchor_xy(anchor: Any) -> Tuple[float, float]:
    if isinstance(anchor, (tuple, list)):
        return float(anchor[0]), float(anchor[1])
    return float(anchor.x), float(anchor.y)


def corridor_width(n_lanes: int, track_w_mil: float, clearance_mil: float,
                   margin_mil: float = CORRIDOR_MARGIN_MIL) -> float:
    """``W_corridor = N * track_w + (N - 1) * clearance + margin``。"""
    n = int(n_lanes)
    if n < 1:
        raise ValueError("n_lanes must be >= 1")
    return n * float(track_w_mil) + (n - 1) * float(clearance_mil) + float(margin_mil)


def coarse_passable(blocked: np.ndarray, half_width_cells: float) -> np.ndarray:
    """把每层的细网格障碍按 ``COARSE_FACTOR`` 聚合成粗网格，再按半宽膨胀。

    ``blocked`` 是 ``(nl, ny, nx)`` 的 bool 数组：True = 不可通行（硬禁或静态颈宽障碍）。
    膨胀用方形结构元 ``ceil(half_width_cells)`` 的二维滑窗最大值（积分图实现，
    与网格尺寸线性相关，无需 scipy）。返回 ``(nl, cy, cx)`` 的 bool 数组，
    True = 该粗格中心可容纳整条管廊半宽。
    """
    arr = np.asarray(blocked, dtype=bool)
    if arr.ndim != 3:
        raise ValueError("blocked must be (nl, ny, nx)")
    nl, ny, nx = arr.shape
    f = COARSE_FACTOR
    cy = (ny + f - 1) // f
    cx = (nx + f - 1) // f
    # 向量化块聚合：避免 cy*cx 次 Python 循环（M3 上 2000+ 次切片开销显著）
    pad_y = cy * f - ny
    pad_x = cx * f - nx
    if pad_y or pad_x:
        padded = np.pad(arr, ((0, 0), (0, pad_y), (0, pad_x)), mode="constant")
    else:
        padded = arr
    coarse = padded.reshape(nl, cy, f, cx, f).any(axis=(2, 4))
    rad = max(0, int(math.ceil(float(half_width_cells))))
    if rad == 0:
        return ~coarse
    # integral image of the blocked count per layer, then box-sum with radius rad
    pad = np.pad(coarse.astype(np.int32), ((0, 0), (rad, rad), (rad, rad)), mode="constant")
    integ = pad.cumsum(axis=1).cumsum(axis=2)
    k = 2 * rad + 1
    sums = (integ[:, k:, k:] - integ[:, :-k, k:] - integ[:, k:, :-k] + integ[:, :-k, :-k])
    return sums == 0


def trunk_path(passable: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int],
               max_expansions: int = MAX_EXPANSIONS) -> Optional[List[Tuple[int, int]]]:
    """粗网格 8-邻域 Dijkstra（单位步 = 1 格，斜步 = sqrt(2) 格）。

    ``passable`` 是 ``(cy, cx)`` bool，True = 可通行。``start`` / ``goal`` 是
    ``(y, x)`` 粗格坐标；端点若被膨胀障碍挡住，在各自 3×3 邻域内找最近可通行格。
    无路或超预算返回 ``None``（优雅回退）。
    """
    p = np.asarray(passable, dtype=bool)
    if p.ndim != 2 or p.size == 0:
        return None
    cy, cx = p.shape
    sy, sx = int(start[0]), int(start[1])
    gy, gx = int(goal[0]), int(goal[1])

    s = _snap_cell(p, sy, sx, 2)
    g = _snap_cell(p, gy, gx, 2)
    if s is None or g is None:
        return None
    return _dijkstra_path(p, s, g, max_expansions)


def _snap_cell(p: np.ndarray, y: int, x: int, radius: int) -> Optional[Tuple[int, int]]:
    """在 ``radius`` 的方形邻域内找最近可通行粗格，平局取字典序最小保证确定性。"""
    cy, cx = p.shape
    y = max(0, min(cy - 1, int(y)))
    x = max(0, min(cx - 1, int(x)))
    if p[y, x]:
        return (y, x)
    best = None
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ny, nx = y + dy, x + dx
            if 0 <= ny < cy and 0 <= nx < cx and p[ny, nx]:
                d = dy * dy + dx * dx
                cand = (d, ny, nx)
                if best is None or cand < best:
                    best = cand
    return None if best is None else (best[1], best[2])


def _dijkstra_path(p: np.ndarray, s: Tuple[int, int], g: Tuple[int, int],
                   max_expansions: int) -> Optional[List[Tuple[int, int]]]:
    """固定起终点的粗网格 8-邻域 Dijkstra（斜步禁贴角）。"""
    cy, cx = p.shape
    if s == g:
        return [s]
    dist: Dict[Tuple[int, int], float] = {s: 0.0}
    prev: Dict[Tuple[int, int], Tuple[int, int]] = {}
    # 轻微折线偏好：与父方向一致时减 0.01，避免锯齿，仍保持正代价
    heap: List[Tuple[float, int, int, int, int]] = [(0.0, s[0], s[1], 0, 0)]
    nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.41421356), (-1, 1, 1.41421356),
            (1, -1, 1.41421356), (1, 1, 1.41421356))
    expansions = 0
    while heap:
        d, y, x, dy, dx = heapq.heappop(heap)
        if d > dist.get((y, x), math.inf) + 1e-9:
            continue
        if (y, x) == g:
            out = [g]
            cur = g
            while cur != s:
                cur = prev[cur]
                out.append(cur)
            out.reverse()
            return out
        expansions += 1
        if expansions > max_expansions:
            return None
        for ny_d, nx_d, step in nbrs:
            ny, nx = y + ny_d, x + nx_d
            if not (0 <= ny < cy and 0 <= nx < cx) or not p[ny, nx]:
                continue
            # 斜步不允许贴角穿过两个正交障碍
            if ny_d and nx_d and (not p[y, nx] or not p[ny, x]):
                continue
            turn = 0.0 if (dy == 0 and dx == 0) or (ny_d == dy and nx_d == dx) else 0.02
            nd = d + step + turn
            if nd < dist.get((ny, nx), math.inf) - 1e-9:
                dist[(ny, nx)] = nd
                prev[(ny, nx)] = (y, x)
                heapq.heappush(heap, (nd, ny, nx, ny_d, nx_d))
    return None


def trunk_path_with_snaps(
    passable: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    max_expansions: int = MAX_EXPANSIONS,
    max_snap_radius: int = SNAP_SECTOR_MAX_RADIUS,
) -> Optional[List[Tuple[int, int]]]:
    """出入口扇区受阻时的自适应粗网格寻路：先标准 2 格，再逐步放宽端点吸附半径。

    保持 ``W_corridor`` 膨胀宽度与单一总开关不变，只扩大端点扇区搜索，
    应对真实密板上焊盘簇/Airbridge 把端点重心挡在膨胀障碍内的情况；
    找到即返回综合代价最小的路径（先比吸附偏移，再比路径长度），
    全无解返回 ``None``（优雅回退 HR_BUNDLE）。
    """
    p = np.asarray(passable, dtype=bool)
    if p.ndim != 2 or p.size == 0:
        return None
    # 标准口径（半径 2）未变；成功即短路，不增加任何开销
    std = trunk_path(p, start, goal, max_expansions=max_expansions)
    if std is not None and len(std) >= 2:
        return std
    # 单格伪路径（起终点吸附重合）不是走廊，继续走扇区恢复或优雅回退
    sy, sx = int(start[0]), int(start[1])
    gy, gx = int(goal[0]), int(goal[1])
    s0 = _snap_cell(p, sy, sx, 2)
    g0 = _snap_cell(p, gy, gx, 2)
    best: Optional[Tuple[float, int, List[Tuple[int, int]]]] = None
    # 按半径组合从小到大尝试，允许一侧端点扇区被更大半径救回；
    # 单对 (s, g) 的 Dijkstra 只跑一次，避免重复半径组合放大开销。
    tried: Dict[Tuple[Tuple[int, int], Tuple[int, int]], Optional[List[Tuple[int, int]]]] = {}
    s_snaps: Dict[int, Optional[Tuple[int, int]]] = {2: s0}
    g_snaps: Dict[int, Optional[Tuple[int, int]]] = {2: g0}
    for rs in range(2, max_snap_radius + 1):
        if rs > 2 and rs not in s_snaps:
            s_snaps[rs] = _snap_cell(p, sy, sx, rs)
        s = s_snaps[rs]
        if s is None:
            continue
        for rg in range(2, max_snap_radius + 1):
            if rs + rg > 2 * max_snap_radius:
                continue
            if rg not in g_snaps:
                g_snaps[rg] = _snap_cell(p, gy, gx, rg)
            g = g_snaps[rg]
            if g is None:
                continue
            if (s, g) in tried:
                path = tried[(s, g)]
            else:
                path = _dijkstra_path(p, s, g, max_expansions)
                tried[(s, g)] = path
            if path is None:
                continue
            # 起终点吸附重合形成的单格伪路径不是走廊；不纳入候选。
            if len(path) < 2 and s == g:
                continue
            cost = (abs(s[0] - sy) + abs(s[1] - sx)) ** 2 + (abs(g[0] - gy) + abs(g[1] - gx)) ** 2
            key = (cost, len(path), path)
            if best is None or key[:2] < best[:2]:
                best = key
    return None if best is None else best[2]


def lane_order(members: Sequence[Dict[str, Any]], axis: Tuple[float, float],
               origin: Tuple[float, float] = (0.0, 0.0)) -> List[Dict[str, Any]]:
    """按起点/终点焊盘在走廊法向上的投影为组内成员分配 ``lane = 0 .. N-1``。

    ``members`` 每项至少含 ``conn_id`` 与 ``src``（``(x, y)``），可含 ``dst``。
    投影符号按 ``origin`` 归零并乘走廊法向 ``(-uy, ux)``；排序键
    ``(proj, conn_id)`` 保证确定性。返回的每项带 ``lane`` 与 ``proj``。
    """
    ux, uy = float(axis[0]), float(axis[1])
    norm = math.hypot(ux, uy)
    if norm <= 1e-12:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = ux / norm, uy / norm
    nx, ny = -uy, ux
    ox, oy = float(origin[0]), float(origin[1])
    keyed: List[Tuple[float, int, Dict[str, Any]]] = []
    for m in members:
        sx, sy = _anchor_xy(m["src"])
        dx, dy = _anchor_xy(m["dst"]) if m.get("dst") is not None else (sx, sy)
        # 源端与末端投影取平均，出入口双向都不交叉
        proj = 0.5 * (nx * (sx - ox) + ny * (sy - oy) + nx * (dx - ox) + ny * (dy - oy))
        keyed.append((proj, int(m["conn_id"]), dict(m)))
    keyed.sort(key=lambda item: (item[0], item[1]))
    return [dict(item[2], lane=i, proj=float(item[0])) for i, item in enumerate(keyed)]


def lane_polylines(trunk: Sequence[Tuple[float, float]], axis: Tuple[float, float],
                   n_lanes: int, lane_pitch_mil: float,
                   lane_offsets: Optional[Sequence[float]] = None) -> Dict[int, List[Tuple[float, float]]]:
    """把主干折线按法向平移成每条车道的中心折线。

    ``lane_offsets`` 若给出（长度为 ``n_lanes``），第 ``lane`` 条车道平移该值；
    否则使用均匀偏移 ``(lane - (n_lanes - 1) / 2.0) * lane_pitch_mil``。
    """
    ux, uy = float(axis[0]), float(axis[1])
    norm = math.hypot(ux, uy)
    if norm <= 1e-12:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = ux / norm, uy / norm
    nx, ny = -uy, ux
    if lane_offsets is None:
        offsets = [(i - (n_lanes - 1) / 2.0) * float(lane_pitch_mil) for i in range(int(n_lanes))]
    else:
        offsets = [float(v) for v in lane_offsets]
    out: Dict[int, List[Tuple[float, float]]] = {}
    for i, off in enumerate(offsets):
        out[i] = [(float(x) + nx * off, float(y) + ny * off) for x, y in trunk]
    return out


def _polyline_axis(pts: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """折线首末向（模 180° 定向，使 ux > 0 / uy > 0）。"""
    if len(pts) < 2:
        return (1.0, 0.0)
    dx = float(pts[-1][0]) - float(pts[0][0])
    dy = float(pts[-1][1]) - float(pts[0][1])
    ln = math.hypot(dx, dy)
    if ln <= 1e-12:
        return (1.0, 0.0)
    ux, uy = dx / ln, dy / ln
    if ux < -1e-12 or (abs(ux) <= 1e-12 and uy < 0):
        ux, uy = -ux, -uy
    return (0.0 if abs(ux) <= 1e-12 else ux, 0.0 if abs(uy) <= 1e-12 else uy)


def _simplify_path(pts: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """去掉共线中间点，保留折角点。"""
    out: List[Tuple[float, float]] = []
    for p in pts:
        if out and abs(out[-1][0] - p[0]) < 1e-9 and abs(out[-1][1] - p[1]) < 1e-9:
            continue
        out.append((float(p[0]), float(p[1])))
    if len(out) <= 2:
        return out
    keep = [out[0]]
    for i in range(1, len(out) - 1):
        ax, ay = keep[-1]
        bx, by = out[i]
        cx, cy = out[i + 1]
        cr = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
        if abs(cr) > 1e-7:
            keep.append(out[i])
    keep.append(out[-1])
    return keep


def _dilate_cells(cells: np.ndarray, radius_cells: int, ny: int, nx: int) -> np.ndarray:
    """二维 bool 掩码膨胀（方形结构元，积分图）。"""
    arr = np.asarray(cells, dtype=bool)
    if radius_cells <= 0 or not arr.any():
        return arr
    r = int(radius_cells)
    pad = np.pad(arr.astype(np.int32), ((r, r), (r, r)), mode="constant")
    integ = pad.cumsum(axis=0).cumsum(axis=1)
    k = 2 * r + 1
    return (integ[k:, k:] - integ[:-k, k:] - integ[k:, :-k] + integ[:-k, :-k]) > 0


def plan_corridor(
    group: Dict[str, Any],
    tasks: Sequence[Any],
    anchors: Any,
    blocked: np.ndarray,
    pitch_mil: float,
    origin: Tuple[float, float],
    clearance_mil: float,
    track_w_mil: float,
    margin_mil: float = CORRIDOR_MARGIN_MIL,
    max_expansions: int = MAX_EXPANSIONS,
    coarse_cache: Optional[Dict[float, np.ndarray]] = None,
) -> Optional[Dict[str, Any]]:
    """规划一个总线组的管廊：宽走廊 + 车道排序 + 车道折线。

    ``blocked`` 是 ``(nl, ny, nx)`` bool（True = 不可通行）；``origin`` 是
    ``(sfield.ox, sfield.oy)``，``pitch_mil`` 是 ``sfield.pitch``。
    若组内成员数不足 ``MIN_GROUP_MEMBERS``、或没有任何层存在宽走廊、
    或 Dijkstra 超预算，返回 ``None``（优雅回退到 HR_BUNDLE）。
    """
    pitch = float(pitch_mil)
    if pitch <= 0.0:
        raise ValueError("pitch_mil must be > 0")
    arr = np.asarray(blocked, dtype=bool)
    nl, ny, nx = arr.shape
    conn_ids = [int(c) for c in group.get("conn_ids", ()) if int(c) < len(tasks)]
    n = len(conn_ids)
    if n < MIN_GROUP_MEMBERS:
        return None
    w = corridor_width(n, track_w_mil, clearance_mil, margin_mil)
    lane_pitch = float(track_w_mil) + float(clearance_mil)
    half_cells = (0.5 * w) / pitch
    # 粗网格上的障碍膨胀；走廊半宽按管廊宽度保守取整
    coarse_half = max(0.0, half_cells / COARSE_FACTOR - 0.5)
    cache_key = round(coarse_half, 6)
    if coarse_cache is not None and cache_key in coarse_cache:
        passable = coarse_cache[cache_key]
    else:
        passable = coarse_passable(arr, coarse_half)
        if coarse_cache is not None:
            coarse_cache[cache_key] = passable

    by_id = {int(t.conn_id): t for t in tasks}
    members = []
    for cid in conn_ids:
        t = by_id.get(cid)
        if t is None:
            continue
        a = _anchor_xy(anchors[int(t.pad_a)])
        b = _anchor_xy(anchors[int(t.pad_b)])
        members.append({"conn_id": cid, "src": a, "dst": b})
    if len(members) < MIN_GROUP_MEMBERS:
        return None
    src_c = (sum(m["src"][0] for m in members) / len(members),
             sum(m["src"][1] for m in members) / len(members))
    dst_c = (sum(m["dst"][0] for m in members) / len(members),
             sum(m["dst"][1] for m in members) / len(members))
    f = COARSE_FACTOR
    gs = (int(round((src_c[1] - origin[1]) / pitch)) // f,
          int(round((src_c[0] - origin[0]) / pitch)) // f)
    gg = (int(round((dst_c[1] - origin[1]) / pitch)) // f,
          int(round((dst_c[0] - origin[0]) / pitch)) // f)

    # 逐层尝试：优先组内已有铜皮的主层（HR_BUNDLE 已在首轮后给出，避免每层盲搜），
    # 没有主层时再按层号升序；首个找到可行宽走廊的层胜出。
    pref_layer = group.get("layer")
    layer_order = ([int(pref_layer)] if pref_layer is not None else []) + [
        li for li in range(nl) if li != pref_layer]
    best: Optional[Dict[str, Any]] = None
    for li in layer_order:
        if not 0 <= li < nl:
            continue
        coarse = trunk_path_with_snaps(passable[li], gs, gg, max_expansions=max_expansions)
        if coarse is None:
            continue
        # 粗格中心 -> 细格中心（mil）
        fine = [(origin[0] + (cy * f + 0.5 * (f - 1)) * pitch,
                 origin[1] + (cx * f + 0.5 * (f - 1)) * pitch)
                for cy, cx in coarse]
        axis = _polyline_axis(fine)
        ordered = lane_order(members, axis, origin=src_c)
        # 端点用源/末端重心，避免车道折线起点偏离管廊中心；法向偏移对齐焊盘投影
        center_proj = [m["proj"] for m in ordered]
        median_proj = sorted(center_proj)[len(center_proj) // 2]
        offsets = [p - median_proj for p in center_proj]
        lanes = lane_polylines(fine, axis, len(ordered), lane_pitch, lane_offsets=offsets)
        best = {
            "gid": str(group.get("gid", "")),
            "layer": int(li),
            "width_mil": w,
            "lane_pitch_mil": lane_pitch,
            "axis": axis,
            "trunk": _simplify_path(fine),
            "members": ordered,
            "conn_ids": [m["conn_id"] for m in ordered],
            "lanes": lanes,
        }
        break
    return best


def _segments_to_cells(
    segments: Sequence[Tuple[int, float, float, float, float]],
    halfwidth_mil: float,
    pitch_mil: float,
    origin: Tuple[float, float],
    bounds: Tuple[int, int],
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """折线段按半宽栅格化成 int32 ``(ys, xs)``，按层去重升序。"""
    pitch = float(pitch_mil)
    ox, oy = float(origin[0]), float(origin[1])
    nx, ny = int(bounds[0]), int(bounds[1])
    hw = max(0.5 * pitch, float(halfwidth_mil))
    per: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for li, x0, y0, x1, y1 in segments:
        li = int(li)
        gx0 = max(0, int(math.floor((min(x0, x1) - hw - ox) / pitch)))
        gx1 = min(nx - 1, int(math.ceil((max(x0, x1) + hw - ox) / pitch)))
        gy0 = max(0, int(math.floor((min(y0, y1) - hw - oy) / pitch)))
        gy1 = min(ny - 1, int(math.ceil((max(y0, y1) + hw - oy) / pitch)))
        if gx1 < gx0 or gy1 < gy0:
            continue
        xs = ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * pitch
        ys = oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * pitch
        px = xs[None, :] - float(x0)
        py = ys[:, None] - float(y0)
        vx, vy = float(x1) - float(x0), float(y1) - float(y0)
        dd = vx * vx + vy * vy
        if dd <= 1e-18:
            dist = np.hypot(px, py)
        else:
            tt = np.clip((px * vx + py * vy) / dd, 0.0, 1.0)
            dist = np.hypot(px - tt * vx, py - tt * vy)
        my, mx = np.nonzero(dist <= hw + 1e-9)
        if my.size:
            per.setdefault(li, []).append((my.astype(np.int64) + gy0, mx.astype(np.int64) + gx0))
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for li in sorted(per):
        keys = np.unique(np.concatenate([ys * nx + xs for ys, xs in per[li]]))
        out[li] = ((keys // nx).astype(np.int32), (keys % nx).astype(np.int32))
    return out


def corridor_field(
    corridor: Dict[str, Any],
    conn_id: int,
    pitch_mil: float,
    origin: Tuple[float, float],
    bounds: Tuple[int, int],
    nl: int,
    lane_mult: float = LANE_MULT,
    other_layer_mult: float = OTHER_LAYER_MULT,
    lane_halfwidth_mil: float = LANE_HALFWIDTH_MIL,
) -> Dict[str, Any]:
    """第 ``conn_id`` 条成员的管廊引导场（直接喂给 ``CostOverlay.effective``）。

    返回的字典含 ``rings``（``((li, ys, xs, mult), ...)``）、``other``、
    ``corridor_layer`` 与 ``lane``；非管廊层乘 ``other_layer_mult``，
    专属车道槽乘 ``lane_mult``，组外信号另用 :func:`avoid_field`。
    """
    li = int(corridor["layer"])
    lanes = corridor["lanes"]
    lane = None
    for m in corridor["members"]:
        if int(m["conn_id"]) == int(conn_id):
            lane = int(m["lane"])
            break
    if lane is None or lane not in lanes:
        return {"rings": (), "other": 1.0, "corridor_layer": li, "lane": None}
    pts = lanes[lane]
    segs = [(li, a[0], a[1], b[0], b[1]) for a, b in zip(pts[:-1], pts[1:])]
    cells = _segments_to_cells(segs, lane_halfwidth_mil, pitch_mil, origin, bounds)
    rings = tuple((c_li, ys, xs, float(lane_mult)) for c_li, (ys, xs) in cells.items())
    other = float(other_layer_mult) if nl > 1 else 1.0
    return {"rings": rings, "other": other, "corridor_layer": li, "lane": lane}


def avoid_field(
    corridor: Dict[str, Any],
    pitch_mil: float,
    origin: Tuple[float, float],
    bounds: Tuple[int, int],
    avoid_mult: float = AVOID_MULT,
    margin_mil: float = AVOID_MARGIN_MIL,
) -> Dict[str, Any]:
    """组外普通信号在管廊区的软避让罚分（``CostOverlay.effective`` 的 ``other``）。

    管廊主干按 ``0.5 * W_corridor + margin`` 膨胀成掩码，返回该掩码之外的
    ``other`` 乘子；配合 ``rings=()`` 使用，落入走廊区的普通信号会被温和推离。
    """
    li = int(corridor["layer"])
    w = float(corridor["width_mil"]) + 2.0 * float(margin_mil)
    hw = 0.5 * w
    trunk = corridor["trunk"]
    segs = [(li, a[0], a[1], b[0], b[1]) for a, b in zip(trunk[:-1], trunk[1:])]
    nx, ny = int(bounds[0]), int(bounds[1])
    mask = np.zeros((ny, nx), dtype=bool)
    if segs:
        cells = _segments_to_cells(segs, hw, pitch_mil, origin, bounds)
        if li in cells:
            ys, xs = cells[li]
            mask[ys, xs] = True
    return {"layer": li, "mask": mask, "other": float(avoid_mult)}
