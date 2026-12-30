"""10-Second Fast Probe Mode + Congestion Bottleneck Heatmap & Advice.

Provides:
- ``ProbeReport`` & ``BottleneckRegion`` dataclasses with JSON serialization.
- ``analyze_congestion_from_result(board, route_result, grid_congestion=None)``
  combining Pathfinder iteration congestion hotspots AND unrouted-net spatial
  density clustering with nearby real component designators and actionable
  Chinese layout recommendations.
- ``run_fast_probe(board, time_budget_s=10.0, ...)`` wrapping the real GPU
  PathFinder router with an early-stop wall-clock budget and ZERO post-smooth
  or full ExactDRC overhead.
"""
from __future__ import annotations

import collections
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..core.constraints import ConstraintsSet
from ..core.ir import BoardIR, RouteResult
from ..core.license_guard import DevUnrestrictedPolicy, LicensePolicy
from ..core.plugin_bus import PluginBus
from ..dfm_rules import apply_dfm_safe
from ..gpu.context import ComputeContext


@dataclass
class BottleneckRegion:
    """Single congested region on the board with actionable layout guidance."""

    x0_mil: float
    y0_mil: float
    x1_mil: float
    y1_mil: float
    overflow_count: int
    blocked_nets: List[str] = field(default_factory=list)
    nearby_components: List[str] = field(default_factory=list)
    advice_zh: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "x0_mil": round(float(self.x0_mil), 1),
            "y0_mil": round(float(self.y0_mil), 1),
            "x1_mil": round(float(self.x1_mil), 1),
            "y1_mil": round(float(self.y1_mil), 1),
            "overflow_count": int(self.overflow_count),
            "blocked_nets": list(self.blocked_nets),
            "nearby_components": list(self.nearby_components),
            "advice_zh": self.advice_zh,
        }


@dataclass
class ProbeReport:
    """Structured output of a 10-second fast layout feasibility probe."""

    elapsed_s: float
    total_tasks: int
    routed_tasks: int
    completion_pct: float
    unrouted_nets: List[str] = field(default_factory=list)
    bottlenecks: List[Dict[str, Any]] = field(default_factory=list)
    board_name: str = ""
    time_budget_s: float = 10.0
    iterations_run: int = 0
    conflicts_remaining: int = 0
    pitch_mil: float = 0.0
    summary_zh: str = ""
    board_bounds: Optional[List[float]] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "board_name": self.board_name,
            "elapsed_s": round(float(self.elapsed_s), 2),
            "time_budget_s": round(float(self.time_budget_s), 2),
            "iterations_run": int(self.iterations_run),
            "conflicts_remaining": int(self.conflicts_remaining),
            "pitch_mil": round(float(self.pitch_mil), 2),
            "total_tasks": int(self.total_tasks),
            "routed_tasks": int(self.routed_tasks),
            "completion_pct": round(float(self.completion_pct), 2),
            "unrouted_nets": list(self.unrouted_nets),
            "bottlenecks": list(self.bottlenecks),
            "summary_zh": self.summary_zh,
            "board_bounds": list(self.board_bounds) if self.board_bounds else None,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False, indent=indent)


def _component_centroids(board: BoardIR) -> Dict[str, Tuple[float, float, int]]:
    """Compute (cx, cy, pad_count) per real component designator."""
    acc: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    for p in getattr(board, "pads", ()) or ():
        comp = str(getattr(p, "component", "") or "").strip()
        if not comp:
            continue
        acc[comp].append((float(p.x), float(p.y)))
    # Filter synthetic placeholder 'u1' only if real designators exist.
    if len(acc) > 1 and "u1" in acc and any(k != "u1" for k in acc):
        acc.pop("u1", None)
    return {
        comp: (
            sum(pt[0] for pt in pts) / len(pts),
            sum(pt[1] for pt in pts) / len(pts),
            len(pts),
        )
        for comp, pts in acc.items()
    }


def _nearby_components_for_box(
    board: BoardIR,
    centroids: Dict[str, Tuple[float, float, int]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    margin_mil: float = 250.0,
    limit: int = 4,
) -> List[str]:
    """Return real component designators inside or closest to a region."""
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    pad_hits: collections.Counter = collections.Counter()
    for p in getattr(board, "pads", ()) or ():
        comp = str(getattr(p, "component", "") or "").strip()
        if not comp or (comp not in centroids):
            continue
        if (x0 - margin_mil * 0.4) <= p.x <= (x1 + margin_mil * 0.4) and (
            y0 - margin_mil * 0.4
        ) <= p.y <= (y1 + margin_mil * 0.4):
            pad_hits[comp] += 1

    ranked: List[Tuple[int, float, str]] = []
    if pad_hits:
        for comp, hits in pad_hits.items():
            px, py, _ = centroids[comp]
            dist = math.hypot(px - cx, py - cy)
            ranked.append((-hits, dist, comp))
        ranked.sort()
        return [r[2] for r in ranked[:limit]]

    # Fallback: nearest component centroids within margin or overall closest.
    dists = sorted(
        (math.hypot(px - cx, py - cy), -n_pads, comp)
        for comp, (px, py, n_pads) in centroids.items()
    )
    return [d[2] for d in dists[:limit]]


def _build_advice_zh(
    components: Sequence[str],
    overflow_count: int,
    blocked_nets: Sequence[str],
    bga_like: bool = False,
) -> str:
    n_nets = max(len(blocked_nets), 1)
    metric = f"溢出 {overflow_count} 次" if overflow_count >= n_nets else f"阻塞 {n_nets} 网"
    if len(components) >= 2:
        c0, c1 = components[0], components[1]
        if bga_like:
            return (
                f"{c0} 与 {c1} 之间高密度逃逸通道拥堵（{metric}），"
                f"建议拉大器件间距、调整扇出方向或改用更细线宽/微孔规则"
            )
        return (
            f"{c0} 与 {c1} 之间通道拥堵（{metric}），"
            f"建议拉大器件间距或旋转 {c0} 方向以打通走廊"
        )
    if len(components) == 1:
        c0 = components[0]
        if bga_like:
            return (
                f"{c0} 引脚扇出区拥堵（{metric}），"
                f"建议优化 {c0} 周围退耦电容布局或增加信号层数"
            )
        return (
            f"{c0} 周边走线拥堵（{metric}），"
            f"建议调整 {c0} 位置/旋转角度或适当放宽局部走线通道"
        )
    return f"该区域通道拥堵（{metric}），建议拉大邻近器件间距或调整局部布局"


def _is_bga_like_component(board: BoardIR, comp_name: str) -> bool:
    if not comp_name:
        return False
    cnt = sum(1 for p in getattr(board, "pads", ()) or () if p.component == comp_name)
    return cnt >= 40


def analyze_congestion_from_result(
    board: BoardIR,
    route_result: RouteResult,
    grid_congestion: Optional[Dict[str, Any]] = None,
    max_bottlenecks: int = 5,
    elapsed_s: float = 0.0,
    time_budget_s: float = 10.0,
) -> ProbeReport:
    """Build a ``ProbeReport`` from routing output + optional congestion history.

    Works seamlessly with:
    1. Pathfinder hotspot list ``hotspots: [(layer, x, y), ...]`` (or 2D
       ``overflow_map`` with ``ox``, ``oy``, ``pitch``), AND/OR
    2. Spatial clustering of ``route_result.unrouted_pairs`` pad locations.
    """
    bx0, by0, bx1, by1 = board.bounds
    bw = max(1.0, float(bx1 - bx0))
    bh = max(1.0, float(by1 - by0))
    # Target ~10x10 coarse bins clamped to [180, 600] mil so bottlenecks match
    # practical component-placement corridors on both small and RK3566 boards.
    cell_size = max(180.0, min(600.0, max(bw, bh) / 10.0))
    nx = max(1, int(math.ceil(bw / cell_size)))
    ny = max(1, int(math.ceil(bh / cell_size)))

    bin_weight: Dict[Tuple[int, int], int] = collections.defaultdict(int)
    bin_nets: Dict[Tuple[int, int], Set[str]] = collections.defaultdict(set)

    def _add_point(x: float, y: float, weight: int = 1, net: str = "") -> None:
        ix = min(nx - 1, max(0, int((float(x) - bx0) / cell_size)))
        iy = min(ny - 1, max(0, int((float(y) - by0) / cell_size)))
        bin_weight[(ix, iy)] += int(weight)
        if net:
            bin_nets[(ix, iy)].add(str(net))

    pad_by_id = {p.pad_id: p for p in getattr(board, "pads", ()) or ()}
    routing_meta = dict((getattr(route_result, "telemetry", None) or {}).get("routing") or {})

    # 1. Ingest Pathfinder congestion hotspots or 2D overflow grid if present.
    gc = grid_congestion or {}
    hotspots = gc.get("hotspots")
    if hotspots is None:
        hotspots = routing_meta.get("hotspots") or []
    for item in hotspots:
        try:
            if len(item) == 3:
                _li, hx, hy = item
                _add_point(float(hx), float(hy), weight=1, net="")
            elif len(item) == 4:
                _li, hx, hy, net_name = item
                _add_point(float(hx), float(hy), weight=1, net=str(net_name or ""))
        except (TypeError, ValueError):
            continue

    ov_map = gc.get("overflow_map")
    if ov_map is not None:
        arr = np.asarray(ov_map, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.max(axis=0)
        if arr.ndim == 2:
            g_ox = float(gc.get("ox", bx0))
            g_oy = float(gc.get("oy", by0))
            g_pitch = float(gc.get("pitch", 2.0))
            ys, xs = np.nonzero(arr > 0)
            for gy, gx in zip(ys.tolist(), xs.tolist()):
                wx = g_ox + gx * g_pitch
                wy = g_oy + gy * g_pitch
                _add_point(wx, wy, weight=max(1, int(round(arr[gy, gx]))), net="")

    # 2. Cluster unrouted net pad pairs (and corridor midpoints for short/med spans).
    unrouted_pairs = list(getattr(route_result, "unrouted_pairs", ()) or ())
    unrouted_nets_set: Set[str] = set()
    for pair in unrouted_pairs:
        if len(pair) < 3:
            continue
        net_name, pid_a, pid_b = str(pair[0]), int(pair[1]), int(pair[2])
        unrouted_nets_set.add(net_name)
        pa = pad_by_id.get(pid_a)
        pb = pad_by_id.get(pid_b)
        if pa is not None:
            _add_point(pa.x, pa.y, weight=2, net=net_name)
        if pb is not None:
            _add_point(pb.x, pb.y, weight=2, net=net_name)
        if pa is not None and pb is not None:
            mx, my = 0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y)
            _add_point(mx, my, weight=1, net=net_name)

    # Also collect nets associated with pads near hotspot-only cells.
    centroids = _component_centroids(board)

    ranked_bins = sorted(
        bin_weight.items(),
        key=lambda kv: (-kv[1], -len(bin_nets[kv[0]]), kv[0][1], kv[0][0]),
    )

    bottlenecks: List[Dict[str, Any]] = []
    for (ix, iy), score in ranked_bins[: max(1, int(max_bottlenecks))]:
        rx0 = bx0 + ix * cell_size
        ry0 = by0 + iy * cell_size
        rx1 = min(bx1, rx0 + cell_size)
        ry1 = min(by1, ry0 + cell_size)
        nets_in_bin = sorted(bin_nets[(ix, iy)])
        if not nets_in_bin:
            # Attribute hotspot cell to nets whose pads live inside the cell.
            pad_nets = sorted({
                p.net for p in getattr(board, "pads", ()) or ()
                if p.net and rx0 <= p.x <= rx1 and ry0 <= p.y <= ry1
            })
            nets_in_bin = pad_nets[:8]
        nearby = _nearby_components_for_box(board, centroids, rx0, ry0, rx1, ry1)
        bga_like = any(_is_bga_like_component(board, c) for c in nearby[:2])
        advice = _build_advice_zh(nearby, int(score), nets_in_bin, bga_like=bga_like)
        bottlenecks.append(
            BottleneckRegion(
                x0_mil=rx0,
                y0_mil=ry0,
                x1_mil=rx1,
                y1_mil=ry1,
                overflow_count=int(score),
                blocked_nets=nets_in_bin[:10],
                nearby_components=nearby,
                advice_zh=advice,
            ).as_dict()
        )

    total_tasks = int(routing_meta.get("total_tasks", 0) or 0)
    routed_tasks = int(routing_meta.get("routed_tasks", 0) or 0)
    if total_tasks <= 0:
        total_tasks = max(int(board.connection_count()), len(unrouted_pairs))
        routed_tasks = max(0, total_tasks - len(unrouted_pairs))
    completion_pct = (100.0 * routed_tasks / total_tasks) if total_tasks > 0 else 100.0

    unrouted_nets = sorted(unrouted_nets_set)
    iters_run = int(routing_meta.get("iters_run", 0) or 0)
    conflicts_rem = int(routing_meta.get("conflicts_remaining", len(unrouted_pairs)) or 0)
    pitch_mil = float(routing_meta.get("pitch_mil", 0.0) or 0.0)
    tel_elapsed = float(
        elapsed_s
        or (getattr(route_result, "telemetry", None) or {}).get("elapsed_sec", 0.0)
        or routing_meta.get("elapsed_sec", 0.0)
        or 0.0
    )

    if bottlenecks:
        top = bottlenecks[0]
        summary_zh = (
            f"快探完成（{tel_elapsed:.1f}s）：布通率 {completion_pct:.1f}% "
            f"({routed_tasks}/{total_tasks})，未布通 {len(unrouted_nets)} 网，"
            f"首要堵点：{top['advice_zh']}"
        )
    else:
        summary_zh = (
            f"快探完成（{tel_elapsed:.1f}s）：布通率 {completion_pct:.1f}% "
            f"({routed_tasks}/{total_tasks})，未发现明显通道拥堵堵点！"
        )

    return ProbeReport(
        elapsed_s=tel_elapsed,
        total_tasks=total_tasks,
        routed_tasks=routed_tasks,
        completion_pct=completion_pct,
        unrouted_nets=unrouted_nets,
        bottlenecks=bottlenecks,
        board_name=str(getattr(board, "name", "") or ""),
        time_budget_s=float(time_budget_s),
        iterations_run=iters_run,
        conflicts_remaining=conflicts_rem,
        pitch_mil=pitch_mil,
        summary_zh=summary_zh,
        board_bounds=[round(float(bx0), 1), round(float(by0), 1), round(float(bx1), 1), round(float(by1), 1)],
    )


def _auto_probe_pitch(board: BoardIR) -> float:
    """Choose a coarse-but-informative pitch so large boards finish in ~10s."""
    span = max(float(board.width_mil), float(board.height_mil))
    if span >= 2400.0:
        return 4.0
    if span >= 1600.0:
        return 3.0
    return 2.0


def run_fast_probe(
    board: BoardIR,
    time_budget_s: float = 10.0,
    pitch_mil: Optional[float] = None,
    max_iters: int = 2,
    prefer_gpu: bool = True,
    dfm_safe: bool = True,
    keep_manual_routes: bool = True,
    constraints: Optional[ConstraintsSet] = None,
    license_policy: Optional[LicensePolicy] = None,
) -> ProbeReport:
    """Run a ~10-second GPU fast probe with zero post-smooth overhead.

    Early-stops PathFinder after ``time_budget_s`` (or ``max_iters`` rounds),
    collects congestion hotspots + unrouted pairs, and returns a ``ProbeReport``.
    """
    t0 = time.perf_counter()
    budget = max(2.0, float(time_budget_s or 10.0))
    eff_pitch = float(pitch_mil) if pitch_mil and pitch_mil > 0 else _auto_probe_pitch(board)
    eff_iters = max(1, min(3, int(max_iters or 2)))

    policy = license_policy or DevUnrestrictedPolicy()
    policy.authorize_board(board)
    if dfm_safe:
        try:
            apply_dfm_safe(board)
        except Exception:  # noqa: BLE001 - probe continues even on partial mock rules
            pass

    cs = constraints or ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    if dfm_safe:
        try:
            apply_dfm_safe(board, cs)
        except Exception:  # noqa: BLE001
            pass

    x0, y0, _, _ = board.bounds
    ox, oy = math.floor(x0), math.floor(y0)
    # The probe wraps the real PathFinder pipeline, which lives in the closed
    # default engine (`gpurouter.engine`) - an optional attachment.  Import it
    # lazily so `import gpurouter.diagnostics` works in a pure open-source
    # checkout; the probe itself needs the closed engine and says so clearly.
    try:
        from ..engine.fanout import plan_board_fanout
        from ..engine.pathfinder import run_pathfinder_routing
        from ..engine.plane_aware import plan_plane_access
    except ImportError as exc:  # pure open-source checkout
        raise RuntimeError(
            "快速探测（fast probe）需要闭源默认引擎 gpurouter/engine：本检出未安装。"
            "完整默认引擎请安装 GPURouter-v*.Setup.exe，或下载 Release 附件 "
            "gpurouter-default-engine-cp312-win_amd64.zip 并解压到 gpurouter/ 目录。"
        ) from exc
    fanout = plan_board_fanout(board, cs, ox, oy, eff_pitch)
    plane_report = plan_plane_access(board, cs, fanout)

    ctx = ComputeContext(prefer_gpu=prefer_gpu)
    bus = PluginBus()
    tracks, vias, unrouted, pf_stats = run_pathfinder_routing(
        board=board,
        constraints=cs,
        fanout=fanout,
        ctx=ctx,
        license_policy=policy,
        bus=bus,
        pitch_mil=eff_pitch,
        via_cost=38.0,
        max_iters=eff_iters,
        roi_margin_mil=280.0,
        strict_legalize=False,
        plane_pad_ids=plane_report.plane_pad_ids,
        keep_manual_routes=keep_manual_routes,
        time_budget_s=max(1.5, budget - (time.perf_counter() - t0)),
    )
    elapsed_s = time.perf_counter() - t0
    pf_stats = dict(pf_stats or {})
    pf_stats["pitch_mil"] = eff_pitch
    pf_stats["elapsed_sec"] = round(elapsed_s, 3)

    res = RouteResult(
        board_name=board.name,
        tracks=tracks,
        vias=vias,
        unrouted_pairs=unrouted,
        telemetry={"elapsed_sec": round(elapsed_s, 3), "routing": pf_stats, "probe": True},
    )
    return analyze_congestion_from_result(
        board=board,
        route_result=res,
        grid_congestion={"hotspots": pf_stats.get("hotspots") or []},
        max_bottlenecks=5,
        elapsed_s=elapsed_s,
        time_budget_s=budget,
    )


__all__ = [
    "BottleneckRegion",
    "ProbeReport",
    "analyze_congestion_from_result",
    "run_fast_probe",
]
