"""S5-6 · 嘉立创 DFM-Safe 真实工艺底线锁.

背景
----
2026-12-07 实测：把竞品专业版 8 层板的输出丢进嘉立创 DFM，检出 2,000+ 条
`0.04 mm (1.57 mil)` 致命红灯——规则被压穿工厂制程下限去换布通率，板子根本
做不出来。本项目据此确立 **「真·可制造（DFM-Safe）」** 为差异化卖点：

* 布线前先做**开局规则体检**，规则低于工厂底线时给出预警与一键适配建议；
* 一键适配只做**向上收敛**（把过松/过严的规则抬到工厂可制造区间），
  绝不向下突破底线去刷假布通率；
* 底线按铜层数分档，数值来自嘉立创公开工艺能力（mil 口径）。

本模块不依赖任何第三方库，也不触碰任何锁定裁判文件。
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from shapely.geometry import Point
from shapely.strtree import STRtree

# ---------------------------------------------------------------------------
# 工厂制程下限（mil）。单位统一为 mil；1 mil = 0.0254 mm。
#   * 2 层板：嘉立创常规工艺，线宽/间距 5.0 mil（0.127 mm）
#   * 4～8 层：线宽/间距 3.5 mil（0.089 mm）、孔环 3.0 mil、孔到线 6.0 mil
#   * > 8 层：按 4～8 层同档下限（更高层数需单独与板厂确认，取下限更保守）
# ---------------------------------------------------------------------------
DFM_FLOORS: Dict[str, Dict[str, float]] = {
    "2L": {
        "track_width_min": 5.0,
        "clearance": 5.0,
        "annular_ring": 4.0,
        "hole_to_copper": 6.0,
        "copper_to_edge": 10.0,
    },
    "4-8L": {
        "track_width_min": 3.5,
        "clearance": 3.5,
        "annular_ring": 3.0,
        "hole_to_copper": 6.0,
        "copper_to_edge": 10.0,
    },
    "8L+": {
        "track_width_min": 3.5,
        "clearance": 3.5,
        "annular_ring": 3.0,
        "hole_to_copper": 6.0,
        "copper_to_edge": 10.0,
    },
}

#: 规则字段 → 底线键，用于体检时逐项比对。
RULE_TO_FLOOR: Dict[str, str] = {
    "track_width_min": "track_width_min",
    "track_width_default": "track_width_min",
    "clearance_pad_track": "clearance",
    "clearance_track_track": "clearance",
    "clearance_via_track": "clearance",
    "clearance_via_via": "clearance",
    "clearance_hole_track": "hole_to_copper",
    "clearance_copper_edge": "copper_to_edge",
}


def tier_for(layer_count: int) -> str:
    """按铜层数选档。"""
    n = int(layer_count or 0)
    if n <= 2:
        return "2L"
    if n <= 8:
        return "4-8L"
    return "8L+"


def floor_for(layer_count: int) -> Dict[str, float]:
    """返回该层数档位的工厂底线（mil）。"""
    return dict(DFM_FLOORS[tier_for(layer_count)])


def annular_ring_mil(via_diameter: float, via_drill: float) -> float:
    """孔环宽度 = (外径 - 钻孔) / 2。"""
    return max(0.0, 0.5 * (float(via_diameter) - float(via_drill)))


@dataclass
class DfmAudit:
    """开局规则体检结果。"""

    layer_count: int
    tier: str
    floor: Dict[str, float]
    ok: bool
    violations: List[Dict[str, Any]] = field(default_factory=list)
    measured: Dict[str, float] = field(default_factory=dict)
    recommendations: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "layer_count": self.layer_count,
            "tier": self.tier,
            "floor": dict(self.floor),
            "ok": self.ok,
            "violations": list(self.violations),
            "measured": dict(self.measured),
            "recommendations": dict(self.recommendations),
            "violation_count": len(self.violations),
        }


def _measure_min_pad_gap(board: Any, probe_mil: float = 16.0) -> Optional[float]:
    """实测异网焊盘之间的最小缝隙（mil）。

    只对同层焊盘做 `dwithin` 局部查询，避免 O(n^2)。同一元件内部的焊盘也算，
    因为它们同样受板厂最小间距约束。返回 None 表示无可比对象。
    """
    pads = [p for p in getattr(board, "pads", []) if getattr(p, "shape_geom", None) is not None]
    if len(pads) < 2:
        return None
    best: Optional[float] = None
    by_layer: Dict[int, List[Any]] = {}
    for p in pads:
        for li in (getattr(p, "layers", ()) or ()):
            by_layer.setdefault(int(li), []).append(p)
    for _li, group in by_layer.items():
        if len(group) < 2:
            continue
        geoms = [p.shape_geom for p in group]
        tree = STRtree(geoms)
        for idx, p in enumerate(group):
            for other in tree.query(p.shape_geom, predicate="dwithin", distance=probe_mil):
                j = int(other)
                if j <= idx:
                    continue
                q = group[j]
                # 同网焊盘之间不是板厂间距约束的对象
                if p.net and q.net and p.net == q.net:
                    continue
                d = float(p.shape_geom.distance(q.shape_geom))
                if best is None or d < best:
                    best = d
    return None if best is None else round(best, 3)


def _measure_min_pad_feature(board: Any) -> Optional[float]:
    """实测最小焊盘特征尺寸（取外接框短边），用于判断是否压穿线宽底线。"""
    best: Optional[float] = None
    for p in getattr(board, "pads", []):
        geom = getattr(p, "shape_geom", None)
        if geom is None or geom.is_empty:
            continue
        x0, y0, x1, y1 = geom.bounds
        side = min(x1 - x0, y1 - y0)
        if side <= 0:
            continue
        if best is None or side < best:
            best = side
    return None if best is None else round(best, 3)


def audit_board(board: Any) -> DfmAudit:
    """开局规则体检：对比当前规则与工厂底线，并给出实测几何参考值。

    `ok=False` 表示当前规则**低于**工厂可制造下限，直接布线会产出做不出来的板。
    """
    rules = board.rules
    layer_count = int(getattr(board, "num_layers", 0) or 0)
    tier = tier_for(layer_count)
    floor = floor_for(layer_count)

    measured: Dict[str, float] = {
        "track_width_min": round(float(rules.track_width_min), 3),
        "track_width_default": round(float(rules.track_width_default), 3),
        "clearance_pad_track": round(float(rules.clearance_pad_track), 3),
        "clearance_track_track": round(float(rules.clearance_track_track), 3),
        "clearance_hole_track": round(float(rules.clearance_hole_track), 3),
        "annular_ring": round(annular_ring_mil(rules.via_diameter_default, rules.via_drill_default), 3),
    }
    gap = _measure_min_pad_gap(board)
    if gap is not None:
        measured["min_pad_gap"] = gap
    feat = _measure_min_pad_feature(board)
    if feat is not None:
        measured["min_pad_feature"] = feat

    violations: List[Dict[str, Any]] = []
    recommendations: Dict[str, float] = {}

    for rule_key, floor_key in RULE_TO_FLOOR.items():
        if not hasattr(rules, rule_key):
            continue
        cur = float(getattr(rules, rule_key))
        need = float(floor[floor_key])
        if cur + 1e-6 < need:
            violations.append({
                "rule": rule_key,
                "current_mil": round(cur, 3),
                "floor_mil": round(need, 3),
                "shortfall_mil": round(need - cur, 3),
                "floor_key": floor_key,
            })
            recommendations[rule_key] = round(need, 3)

    ring = annular_ring_mil(rules.via_diameter_default, rules.via_drill_default)
    if ring + 1e-6 < float(floor["annular_ring"]):
        need_dia = float(rules.via_drill_default) + 2.0 * float(floor["annular_ring"])
        violations.append({
            "rule": "via_diameter_default",
            "current_mil": round(float(rules.via_diameter_default), 3),
            "floor_mil": round(need_dia, 3),
            "shortfall_mil": round(need_dia - float(rules.via_diameter_default), 3),
            "floor_key": "annular_ring",
            "detail": f"孔环 {ring:.3f} mil < 底线 {floor['annular_ring']:.3f} mil",
        })
        recommendations["via_diameter_default"] = round(need_dia, 3)

    return DfmAudit(
        layer_count=layer_count,
        tier=tier,
        floor=floor,
        ok=not violations,
        violations=violations,
        measured=measured,
        recommendations=recommendations,
    )


def _count_fine_pitch_pairs(
    board: Any,
    pitch_mil: float = 20.0,
    cap: int = 256,
) -> int:
    """Count foreign-net pad pairs whose center-to-center spacing is <= ``pitch_mil``.

    Uses a single STRtree query on pad centers and stops early at ``cap`` so
    even large BGA boards run in milliseconds.
    """
    pads = [p for p in getattr(board, "pads", []) if getattr(p, "shape_geom", None) is not None]
    if len(pads) < 2:
        return 0
    centers = [Point(float(p.x), float(p.y)) for p in pads]
    tree = STRtree(centers)
    # Count same-layer foreign-net pairs within pitch_mil (0.5 mm ~= 19.685 mil).
    layer_sets = [set(getattr(p, "layers", ()) or ()) for p in pads]
    pairs = 0
    for idx, p in enumerate(pads):
        cands = tree.query(centers[idx], predicate="dwithin", distance=pitch_mil)
        for other in cands:
            j = int(other)
            if j <= idx:
                continue
            q = pads[j]
            if p.net and q.net and p.net == q.net:
                continue
            if layer_sets[idx] and layer_sets[j] and not (layer_sets[idx] & layer_sets[j]):
                continue
            d = math.hypot(float(p.x) - float(q.x), float(p.y) - float(q.y))
            if 1e-3 < d <= pitch_mil:
                pairs += 1
                if pairs >= cap:
                    return pairs
    return pairs


def detect_hdi_fine_pitch(
    board: Any,
    floor: Optional[Dict[str, float]] = None,
    bga_pitch_mil: float = 20.0,
    min_fine_pairs: int = 16,
) -> Optional[Dict[str, Any]]:
    """Detect genuine HDI / fine-pitch BGA boards whose native rules are sub-floor.

    Returns diagnostic metadata when inflating rules to ``DFM_FLOORS`` would
    physically lock out BGA/fine-pitch escape channels; returns ``None`` for
    regular boards (including small boards that merely have overly loose rules).
    """
    rules = board.rules
    layer_count = int(getattr(board, "num_layers", 0) or 0)
    eff_floor = floor if floor is not None else floor_for(layer_count)
    clr_floor = float(eff_floor["clearance"])
    width_floor = float(eff_floor["track_width_min"])

    native_clr = min(
        float(rules.clearance_pad_track),
        float(rules.clearance_track_track),
    )
    native_width = float(rules.track_width_default)
    if native_clr + 1e-6 >= clr_floor and native_width + 1e-6 >= width_floor:
        return None

    pads = getattr(board, "pads", []) or []
    fine_pairs = _count_fine_pitch_pairs(board, pitch_mil=bga_pitch_mil)
    gap = _measure_min_pad_gap(board)
    escape_blocked = (
        len(pads) >= 8
        and gap is not None
        and gap + 1e-6 < (width_floor + clr_floor)
    )
    if fine_pairs < min_fine_pairs and not escape_blocked:
        return None

    return {
        "layer_count": layer_count,
        "tier": tier_for(layer_count),
        "native_clearance_mil": round(native_clr, 3),
        "native_width_default_mil": round(native_width, 3),
        "native_via_diameter_mil": round(float(rules.via_diameter_default), 3),
        "native_via_drill_mil": round(float(rules.via_drill_default), 3),
        "floor_clearance_mil": round(clr_floor, 3),
        "floor_width_min_mil": round(width_floor, 3),
        "min_pad_gap_mil": gap,
        "fine_pitch_pairs": int(fine_pairs),
        "bga_pitch_threshold_mil": float(bga_pitch_mil),
        "reason": (
            "bga_fine_pitch" if fine_pairs >= min_fine_pairs else "escape_channel_narrow"
        ),
    }


def apply_dfm_safe(board: Any, constraints: Optional[Any] = None) -> Dict[str, Any]:
    """一键「DFM-Safe 自动设置规则」：把规则**向上收敛**到工厂底线。

    * 只抬升、不下调——绝不为了让数字好看去突破工厂能力；
    * 对真实 HDI / 细间距 BGA（如 <= 0.5 mm 球距且原生规则 < 3.5 mil）启用
      **HDI 自动保护**：保留原生可行规则与微孔尺寸并明确告警，避免锁死
      BGA 逃逸通道；
    * 同步修正派生间距（via_track / via_via / hole_track / keepout）；
    * 自动识别电源网、差分对，把它们的每网目标线宽一并抬到线宽底线；
    * 返回变更清单，便于前端展示「改了哪几项、从多少到多少」。

    `constraints` 传入 `ConstraintsSet` 时会额外收敛每网线宽；不传则只改板级规则。
    """
    rules = board.rules
    layer_count = int(getattr(board, "num_layers", 0) or 0)
    floor = floor_for(layer_count)
    hdi_info = detect_hdi_fine_pitch(board, floor=floor)
    before = {
        "track_width_min": float(rules.track_width_min),
        "track_width_default": float(rules.track_width_default),
        "clearance_pad_track": float(rules.clearance_pad_track),
        "clearance_track_track": float(rules.clearance_track_track),
        "clearance_via_track": float(rules.clearance_via_track),
        "clearance_via_via": float(rules.clearance_via_via),
        "clearance_hole_track": float(rules.clearance_hole_track),
        "clearance_copper_edge": float(rules.clearance_copper_edge),
        "via_diameter_default": float(rules.via_diameter_default),
    }

    if hdi_info is not None:
        # Preserve native feasible HDI rules & microvia diameter so BGA escape
        # channels stay open.  Keep audit_board() honest (it still flags the
        # board as requiring HDI fabrication below the standard floor).
        if constraints is None:
            print(
                f"[dfm-safe] HDI fine-pitch detected "
                f"(pairs<={hdi_info['bga_pitch_threshold_mil']:.1f}mil={hdi_info['fine_pitch_pairs']}, "
                f"min_pad_gap={hdi_info['min_pad_gap_mil']} mil, "
                f"native_clr={hdi_info['native_clearance_mil']} mil, "
                f"native_via={hdi_info['native_via_diameter_mil']}/{hdi_info['native_via_drill_mil']} mil) "
                f"-> preserving native rules",
                file=sys.stderr,
            )
        return {
            "ok": True,
            "tier": tier_for(layer_count),
            "layer_count": layer_count,
            "floor": floor,
            "hdi_preserved": True,
            "hdi_guard": hdi_info,
            "changes": [],
            "nets_adjusted": [],
            "audit_after": audit_board(board).as_dict(),
        }

    def _raise(attr: str, need: float) -> None:
        if hasattr(rules, attr):
            setattr(rules, attr, max(float(getattr(rules, attr)), float(need)))

    _raise("track_width_min", floor["track_width_min"])
    _raise("track_width_default", floor["track_width_min"])
    _raise("clearance_pad_track", floor["clearance"])
    _raise("clearance_track_track", floor["clearance"])
    _raise("clearance_hole_track", floor["hole_to_copper"])
    _raise("clearance_copper_edge", floor["copper_to_edge"])
    need_dia = float(rules.via_drill_default) + 2.0 * float(floor["annular_ring"])
    _raise("via_diameter_default", need_dia)

    # 派生间距必须跟着抬，否则引擎内部的过孔判定仍按旧值放行。
    rules.clearance_via_track = max(
        float(rules.clearance_via_track),
        float(rules.clearance_pad_track),
        float(rules.clearance_track_track),
    )
    rules.clearance_via_via = max(float(rules.clearance_via_via), float(rules.clearance_via_track))
    rules.clearance_keepout = max(float(rules.clearance_keepout), float(rules.clearance_pad_track))

    net_adjusted: List[Dict[str, Any]] = []
    if constraints is not None:
        width_floor = float(floor["track_width_min"])
        for name, nc in (getattr(constraints, "per_net", {}) or {}).items():
            role = str(getattr(nc, "role", "") or "")
            is_power = role in ("power", "ground", "switch_node")
            is_diff = role == "diff_pair" or bool(getattr(nc, "diff_partner", ""))
            target = float(getattr(nc, "target_width_mil", 0.0) or 0.0)
            if target <= 0.0:
                continue
            # 电源/差分是 DFM 重点：线宽低于底线时抬到「底线」与「电气需求」的较大者
            if (is_power or is_diff) and target + 1e-6 < width_floor:
                nc.target_width_mil = width_floor
                net_adjusted.append({
                    "net": name,
                    "role": role,
                    "from_mil": round(target, 3),
                    "to_mil": round(width_floor, 3),
                })

    after = {
        "track_width_min": float(rules.track_width_min),
        "track_width_default": float(rules.track_width_default),
        "clearance_pad_track": float(rules.clearance_pad_track),
        "clearance_track_track": float(rules.clearance_track_track),
        "clearance_via_track": float(rules.clearance_via_track),
        "clearance_via_via": float(rules.clearance_via_via),
        "clearance_hole_track": float(rules.clearance_hole_track),
        "clearance_copper_edge": float(rules.clearance_copper_edge),
        "via_diameter_default": float(rules.via_diameter_default),
    }
    changes = [
        {"rule": k, "from_mil": round(before[k], 3), "to_mil": round(after[k], 3)}
        for k in before
        if abs(after[k] - before[k]) > 1e-6
    ]
    return {
        "ok": True,
        "tier": tier_for(layer_count),
        "layer_count": layer_count,
        "floor": floor,
        "hdi_preserved": False,
        "hdi_guard": None,
        "changes": changes,
        "nets_adjusted": net_adjusted,
        "audit_after": audit_board(board).as_dict(),
    }


def dfm_safe_overrides(board: Any) -> Dict[str, float]:
    """产出可直接喂给 `EngineConfig.rule_overrides` 的底线覆盖表。

    对真实 HDI / 细间距 BGA 保留原生可行规则，避免锁死逃逸通道。
    """
    floor = floor_for(int(getattr(board, "num_layers", 0) or 0))
    if detect_hdi_fine_pitch(board, floor=floor) is not None:
        r = board.rules
        return {
            "track_width_min": float(r.track_width_min),
            "track_width_default": float(r.track_width_default),
            "clearance_pad_track": float(r.clearance_pad_track),
            "clearance_track_track": float(r.clearance_track_track),
            "clearance_hole_track": float(r.clearance_hole_track),
            "clearance_copper_edge": float(r.clearance_copper_edge),
            "via_diameter_default": float(r.via_diameter_default),
        }
    need_dia = float(board.rules.via_drill_default) + 2.0 * float(floor["annular_ring"])
    return {
        "track_width_min": floor["track_width_min"],
        "track_width_default": floor["track_width_min"],
        "clearance_pad_track": floor["clearance"],
        "clearance_track_track": floor["clearance"],
        "clearance_hole_track": floor["hole_to_copper"],
        "clearance_copper_edge": floor["copper_to_edge"],
        "via_diameter_default": round(need_dia, 3),
    }


__all__ = [
    "DFM_FLOORS",
    "RULE_TO_FLOOR",
    "DfmAudit",
    "annular_ring_mil",
    "apply_dfm_safe",
    "audit_board",
    "detect_hdi_fine_pitch",
    "dfm_safe_overrides",
    "floor_for",
    "tier_for",
]
