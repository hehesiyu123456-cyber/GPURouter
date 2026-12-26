"""Package A · routing-time hooks (blueprint 「智囊蓝图包 A」 pathfinder part).

Two explicit opt-in switches, both default OFF:

``GPUROUTER_TRUE_WIDTH=1``
    Routing-time real trace width.  Widths are quantised to **at most three
    tiers** (signal / power branch / power trunk).  Per tier one obstacle mask,
    dilated by ``0.5 * tier_width + clearance``, is precomputed and kept in
    VRAM; ``ConnTask.neck_w`` takes the tier width, the task halo is computed
    from the copper's own width, the demand grid is written for the real width,
    and wide copper is forced back to the neck width inside BGA fields.

``GPUROUTER_AUTHOR_RULES=<rules.json>``
    Learned author rules (``benchmarks/learn_author_rules.py`` schema
    ``author_rules/1``; the fixed default table and the same-board file use the
    same fields): per-layer dominant direction is written into the existing
    ``wrong_way_penalty`` (sweep 1.3 / 1.6 / 2.0, see :func:`set_wrong_way`),
    and per-class trunk widths become the class target widths.

With both switches off every public function here is a no-op that returns its
input unchanged: no grid, array, task field, constraint or penalty is touched,
so the produced SES stays byte-identical.

Deliberately NOT implemented (blueprint deep pits, other packages):
geometric shove, direction-dimension wavefronts, continuous widths (one mask
per width would blow up VRAM), negative-cost parallel rewards, and the
ordering pre-stage.
"""
from __future__ import annotations

import collections
import copy
import json
import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.constraints import POWER_LIKE_ROLES, normalize_role
from ..gpu import vram_arena as _vram_arena
from ..core.ir import BoardIR, TrackSeg
from ..io.ses_io import simplify_polyline
from .human_common import categorise_nets

TRUE_WIDTH_ENV = "GPUROUTER_TRUE_WIDTH"
AUTHOR_RULES_ENV = "GPUROUTER_AUTHOR_RULES"

#: Blueprint sweep for the ``wrong_way_penalty`` filled in from learned directions.
WRONG_WAY_SWEEP: Tuple[float, ...] = (1.3, 1.6, 2.0)
DEFAULT_WRONG_WAY = WRONG_WAY_SWEEP[0]

#: Hard cap from the blueprint: never more than three width tiers, i.e. three
#: dilated masks next to the base (skeleton) field, which always exists.
MAX_TIERS = 3
#: C3 caps widened copper at 65 mil; the tiers use the same ceiling.
MAX_TIER_WIDTH_MIL = 65.0

#: A power task spanning at least this fraction of its net's longest task is a trunk.
TRUNK_SPAN_FRACTION = 0.5

SIGNAL_TIER = "signal"
BRANCH_TIER = "power_branch"
TRUNK_TIER = "power_trunk"

#: ``source_tag`` of the copper pieces narrowed inside a BGA field (C3 skips them).
NECK_TAG = "neckdown"

#: BGA field = one component layer carrying at least ``BGA_MIN_PADS`` small
#: ball-like SMD pads in at least ``BGA_MIN_ROWS`` x ``BGA_MIN_COLS`` grid rows.
BGA_MIN_PADS = 16
BGA_MIN_ROWS = 4
BGA_MIN_COLS = 4
BGA_MAX_PAD_MIL = 30.0
BGA_ASPECT = (0.65, 1.55)

#: A wide task that has been in this many conflict rounds goes back to the
#: skeleton width for good: where a wide trace keeps colliding there is no room
#: for it, and re-solving it at its tier width every round is what made a full
#: board take 2.3x longer per round than with the switches off.
WIDTH_CONFLICT_FALLBACK = 2

#: A task unroutable at its tier width is retried once at the skeleton width
#: instead of being left unrouted (counted in the telemetry as ``skeleton_fallback``).
SKELETON_FALLBACK = True


# ---------------------------------------------------------------------------
# switches
# ---------------------------------------------------------------------------
def true_width_enabled() -> bool:
    """True only for the literal ``GPUROUTER_TRUE_WIDTH=1``."""
    return (os.environ.get(TRUE_WIDTH_ENV, "0") or "").strip() == "1"


def author_rules_path() -> str:
    """Path from ``GPUROUTER_AUTHOR_RULES``; empty string (or ``0``) means OFF."""
    raw = (os.environ.get(AUTHOR_RULES_ENV) or "").strip()
    return "" if raw in ("", "0") else raw


def author_rules_enabled() -> bool:
    return bool(author_rules_path())


# ---------------------------------------------------------------------------
# retryfix (2026-12-20) · the endgame-retry switch shared with pathfinder.py
# ---------------------------------------------------------------------------
RETRY_RIPPED_ENV = "GPUROUTER_RETRY_RIPPED"


def retry_ripped_enabled() -> bool:
    """True only for the literal ``GPUROUTER_RETRY_RIPPED=1``.

    Gates the ``worn_out`` tier condition below: a base-tier (k == 0) task
    must not retire to the skeleton width it already has -- that no-op width
    assignment used to be counted into ``skeleton_fallback`` /
    ``fallback_conflict`` and skewed the telemetry.  OFF (default): the tier
    condition is not applied and ``worn_out`` returns exactly what it did
    before, so every guard test comparing the stats dictionaries is unchanged.
    """
    return (os.environ.get(RETRY_RIPPED_ENV, "0") or "").strip() == "1"


# ---------------------------------------------------------------------------
# wrong-way sweep (no third environment switch: set by the harness or the rules file)
# ---------------------------------------------------------------------------
_wrong_way_override: Optional[float] = None


def set_wrong_way(value: Optional[float]) -> None:
    """Pick the swept ``wrong_way_penalty`` (1.3 / 1.6 / 2.0).

    ``None`` clears the process-level choice: the rules file's optional
    ``wrong_way_penalty`` is used, else the first sweep value.
    """
    global _wrong_way_override
    _wrong_way_override = None if value is None else float(value)


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def wrong_way_value(rules: Optional["AuthorRules"] = None) -> float:
    """The ``wrong_way_penalty`` multiplier written for a learned direction."""
    v = _wrong_way_override
    if v is None and rules is not None:
        v = rules.wrong_way
    if v is None or v < 1.0:
        return DEFAULT_WRONG_WAY
    return float(v)


# ---------------------------------------------------------------------------
# rules loading
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AuthorRules:
    """Normalised author-rules JSON (learned, default table or same-board file)."""

    source: str
    width_tiers: Dict[str, float]
    class_width: Dict[str, Dict[str, float]]
    layer_direction: Dict[str, Optional[str]]
    wrong_way: Optional[float]
    raw: Dict[str, Any]

    def target_for(self, cls: str) -> Optional[float]:
        """Learned trunk width of a class (the tier table as fallback)."""
        entry = self.class_width.get(cls)
        if entry is not None and entry.get("trunk") is not None:
            return entry["trunk"]
        fallback = {"signal": SIGNAL_TIER, "differential": SIGNAL_TIER,
                    "gnd": BRANCH_TIER, "power": TRUNK_TIER}.get(cls)
        return self.width_tiers.get(fallback) if fallback else None


def parse_rules(raw: Any, source: str = "") -> Optional[AuthorRules]:
    """Normalise one rules JSON object; ``None`` when it carries nothing usable.

    An unknown ``schema_version`` is rejected, so a future incompatible file
    disables the hook instead of being half-read.
    """
    if not isinstance(raw, dict):
        return None
    if raw.get("schema_version", "author_rules/1") != "author_rules/1":
        return None

    def _pos(value: Any) -> Optional[float]:
        v = _num(value)
        return v if v is not None and v > 0.0 else None

    tiers: Dict[str, float] = {}
    wt = raw.get("width_tiers")
    if isinstance(wt, dict):
        for key in (SIGNAL_TIER, BRANCH_TIER, TRUNK_TIER):
            v = _pos(wt.get(key))
            if v is not None:
                tiers[key] = v
    class_width: Dict[str, Dict[str, float]] = {}
    nc = raw.get("netclass")
    if isinstance(nc, dict):
        for cls, entry in nc.items():
            if not isinstance(entry, dict):
                continue
            out: Dict[str, float] = {}
            for name, key in (("trunk", "trunk_width_mil"), ("branch", "branch_width_mil"),
                              ("neck", "neck_width_mil")):
                v = _pos(entry.get(key))
                if v is not None:
                    out[name] = v
            if out:
                class_width[str(cls)] = out
    layer_direction: Dict[str, Optional[str]] = {}
    prefs = raw.get("layer_prefs")
    if isinstance(prefs, dict):
        for name, entry in prefs.items():
            if isinstance(entry, dict):
                d = entry.get("direction")
                layer_direction[str(name)] = d if d in ("H", "V") else None
    if not (tiers or class_width or layer_direction):
        return None
    ww = _num(raw.get("wrong_way_penalty"))
    return AuthorRules(
        source=source, width_tiers=tiers, class_width=class_width,
        layer_direction=layer_direction,
        wrong_way=ww if (ww is not None and ww >= 1.0) else None, raw=raw,
    )


_RULES_CACHE: Dict[str, Optional[AuthorRules]] = {}


def reset_rules_cache() -> None:
    """Test helper: forget every cached rules file."""
    _RULES_CACHE.clear()


def load_rules(path: Optional[str] = None) -> Optional[AuthorRules]:
    """Load the author-rules JSON; ``None`` when the switch is off or unusable.

    A missing / malformed / foreign-schema file disables the hook instead of
    raising, so a bad path can never change routing behaviour.
    """
    p = str(path if path is not None else author_rules_path()).strip()
    if not p:
        return None
    if p in _RULES_CACHE:
        return _RULES_CACHE[p]
    parsed: Optional[AuthorRules] = None
    try:
        parsed = parse_rules(json.loads(Path(p).read_text(encoding="utf-8")), source=p)
    except (OSError, ValueError):
        parsed = None
    _RULES_CACHE[p] = parsed
    return parsed


# ---------------------------------------------------------------------------
# author rules: class target widths + layer directions
# ---------------------------------------------------------------------------
def net_classes(board: BoardIR, constraints: Any = None) -> Dict[str, str]:
    """Class per net name for the width hooks.

    Power / ground is taken from the engine's own role first (board name
    tokens or the customer table), because that is what sizes the net today;
    everything else follows the name classifier the eval / rules learner use
    (``human_common.categorise_nets``).
    """
    by_name = categorise_nets([n for n in board.nets.keys() if n])
    per_net = getattr(constraints, "per_net", None) or {}
    out = dict(by_name)
    for net, cls in by_name.items():
        nc = per_net.get(net)
        role = normalize_role(getattr(nc, "role", "signal") or "signal") if nc is not None else "signal"
        if role == "ground":
            out[net] = "gnd"
        elif role in ("power", "switch_node"):
            out[net] = "power"
        elif role == "diff_pair" or cls == "differential":
            out[net] = "differential"
        else:
            out[net] = cls
    return out


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(min(max(value, lo), hi))


def apply_author_targets(constraints: Any, board: BoardIR,
                         rules: Optional[AuthorRules]) -> Tuple[Any, Dict[str, Any]]:
    """Learned per-class trunk width -> class target width (C3 widening, ``wide_pen``).

    Returns the same object when nothing changes.  Otherwise a shallow copy
    whose ``per_net`` holds copied entries: the caller's object is untouched.
    Widths that encode an electrical requirement keep it:

    * impedance-controlled nets (``target_z0_ohm > 0``) are not touched;
    * an explicit customer minimum, or a width sized by current / voltage
      drop, stays the floor of the learned value.
    """
    info: Dict[str, Any] = {"applied": False, "changed_nets": 0, "skipped": {}}
    if rules is None:
        return constraints, info
    per_net = getattr(constraints, "per_net", None)
    if not per_net:
        return constraints, info
    r = board.rules
    lo = float(r.track_width_min)
    classes = net_classes(board, constraints)
    skipped: Dict[str, int] = collections.Counter()
    new_per_net = dict(per_net)
    by_class: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    for net, nc in per_net.items():
        cls = classes.get(net, "signal")
        learned = rules.target_for(cls)
        if learned is None:
            skipped["no_rule"] += 1
            continue
        if float(getattr(nc, "target_z0_ohm", 0.0) or 0.0) > 0.0:
            skipped["z0_controlled"] += 1
            continue
        cur = float(getattr(nc, "target_width_mil", 0.0) or 0.0)
        floor = lo
        if float(getattr(nc, "min_width_mil", 0.0) or 0.0) > lo + 1e-6:
            floor = max(floor, float(nc.min_width_mil))
        if float(getattr(nc, "current_rms_a", 0.0) or 0.0) > 0.0 or \
                float(getattr(nc, "max_voltage_drop_v", 0.0) or 0.0) > 0.0:
            floor = max(floor, cur)
        new = round(_clamp(max(learned, floor), lo, MAX_TIER_WIDTH_MIL), 2)
        if abs(new - cur) < 0.005:
            continue
        try:
            new_per_net[net] = replace(nc, target_width_mil=new)
        except TypeError:
            return constraints, info
        by_class[cls].append((cur, new))
    info["skipped"] = dict(skipped)
    if not by_class:
        return constraints, info
    cs2 = copy.copy(constraints)
    cs2.per_net = new_per_net
    info.update({
        "applied": True,
        "changed_nets": sum(len(v) for v in by_class.values()),
        "target_by_class": {
            cls: {"from": sorted({a for a, _b in v}), "to": sorted({b for _a, b in v})}
            for cls, v in by_class.items()
        },
    })
    return cs2, info


def customer_layer_set(board: BoardIR, constraints: Any) -> frozenset:
    """Indices of the layers whose preference differs from the board default.

    ``ConstraintsSet.from_board_defaults`` gives every layer direction "ANY"
    on boards with fewer than four layers and an alternating H / V otherwise,
    always at penalty 1.25; anything else was set by the customer.
    """
    prefs = getattr(constraints, "layer_prefs", {}) or {}
    out = set()
    alternating = len(board.layers) >= 4
    for lspec in board.layers:
        lp = prefs.get(lspec.index)
        dflt = (("H" if lspec.index % 2 == 0 else "V") if alternating else "ANY", 1.25)
        if lp is not None and (str(lp.direction), round(float(lp.wrong_way_penalty), 6)) != dflt:
            out.add(int(lspec.index))
    return frozenset(out)


def apply_layer_directions(board: BoardIR, h_mults: List[float], v_mults: List[float],
                           rules: Optional[AuthorRules],
                           explicit_customer: bool = False,
                           customer_layers: Any = ()) -> Dict[str, Any]:
    """Fill the learned per-layer direction into the h / v multipliers (in place).

    A layer with a learned ``H`` / ``V`` pays ``wrong_way_value(rules)`` on the
    other axis.  A layer the rules list with ``direction: null`` means "no
    direction": the board-default alternation is cleared on it.  Layers the
    rules do not mention keep whatever the constraints say, and a preference
    the customer set explicitly (``customer_layers`` / ``explicit_customer``)
    is never overridden.
    """
    info: Dict[str, Any] = {"applied": False, "wrong_way": wrong_way_value(rules), "layers": {}}
    if rules is None:
        return info
    pen = info["wrong_way"]
    for lspec in board.layers:
        i = int(lspec.index)
        if i >= len(h_mults) or i >= len(v_mults):
            continue
        if lspec.name not in rules.layer_direction or explicit_customer or i in customer_layers:
            continue
        d = rules.layer_direction[lspec.name]
        if d == "H":
            h_mults[i], v_mults[i] = 1.0, pen
        elif d == "V":
            h_mults[i], v_mults[i] = pen, 1.0
        else:
            h_mults[i], v_mults[i] = 1.0, 1.0
        info["layers"][lspec.name] = {"direction": d, "h": h_mults[i], "v": v_mults[i]}
        info["applied"] = True
    return info


# ---------------------------------------------------------------------------
# width tiers
# ---------------------------------------------------------------------------
@dataclass
class TierPlan:
    """The (at most three) routing widths and the BGA neck width per class."""

    signal_w: float
    branch_w: float
    trunk_w: float
    default_neck_w: float
    neck_by_class: Dict[str, float] = field(default_factory=dict)
    source: str = "board_rules"

    def width_of(self, tier: str) -> float:
        return {"signal": self.signal_w, "power_branch": self.branch_w,
                "power_trunk": self.trunk_w}[tier]

    @property
    def widths(self) -> List[float]:
        """Distinct tier widths, ascending, never more than ``MAX_TIERS``."""
        out: List[float] = []
        for w in (self.signal_w, self.branch_w, self.trunk_w):
            if not any(abs(w - u) < 1e-6 for u in out):
                out.append(w)
        return sorted(out)

    def neck_width(self, cls: str) -> float:
        return float(self.neck_by_class.get(cls, self.default_neck_w))


def plan_tiers(board: BoardIR, base_neck_w: float,
               rules: Optional[AuthorRules] = None) -> TierPlan:
    """Pick the three tier widths.

    With author rules: ``width_tiers`` (class widths as fallback).  Without:
    the board design rules (signal = routing skeleton width, branch = default
    track width, trunk = power width).  Every width is clamped into
    ``[track_width_min, 65 mil]`` so no tier can violate the minimum-width rule.
    """
    r = board.rules
    lo = max(float(r.track_width_min), 1.0)
    hi = MAX_TIER_WIDTH_MIL
    base = float(base_neck_w)
    # Board rules: signal = routing skeleton width; a power tier is never narrower than it.
    sig, br, tr = base, max(base, float(r.track_width_default)), max(base, float(r.power_width_default))
    source = "board_rules"
    neck_by_class: Dict[str, float] = {}
    if rules is not None:
        cw = rules.class_width
        sig = rules.width_tiers.get(SIGNAL_TIER, cw.get("signal", {}).get("trunk", sig))
        tr = rules.width_tiers.get(TRUNK_TIER, cw.get("power", {}).get("trunk", tr))
        br = rules.width_tiers.get(BRANCH_TIER) or cw.get("power", {}).get("branch") or tr
        br, tr = max(br, sig), max(tr, sig)
        source = "author_rules:" + os.path.basename(rules.source or "")
        for cls, entry in cw.items():
            neck = entry.get("neck")
            if neck is not None:
                # The BGA neck never exceeds the skeleton width: inside a field the
                # task is routed on the skeleton mask, which is built for that width.
                neck_by_class[cls] = _clamp(neck, lo, max(base, lo))
    return TierPlan(
        signal_w=_clamp(sig, lo, hi), branch_w=_clamp(br, lo, hi), trunk_w=_clamp(tr, lo, hi),
        default_neck_w=base, neck_by_class=neck_by_class, source=source,
    )


def task_tier(cls: str, role: str, span: float, net_max_span: float) -> str:
    """signal / power_branch / power_trunk for one task (blueprint tier choice)."""
    if role not in POWER_LIKE_ROLES and cls not in ("power", "gnd"):
        return SIGNAL_TIER
    if role == "ground" or cls == "gnd":
        return BRANCH_TIER
    return TRUNK_TIER if span >= TRUNK_SPAN_FRACTION * max(net_max_span, 0.0) else BRANCH_TIER


def classify_net_width_mil(
    net_name: str,
    constraints: Any,
    board: BoardIR,
    base_neck_w: float,
    plan: Optional[TierPlan] = None,
    max_safe_width: float = MAX_TIER_WIDTH_MIL,
) -> float:
    """Resolve the clamped routing target width (mil) for ``net_name``.

    Honors explicit per-net IPC-2152 / adaptive target widths stored in
    ``constraints.net_width_mil`` (clamped to ``[track_width_min, max_safe_width]``),
    falling back to the tier plan or ``base_neck_w``.
    """
    lo = max(float(board.rules.track_width_min), 1.0)
    hi = max(lo, min(float(max_safe_width), MAX_TIER_WIDTH_MIL))
    per_net_w = getattr(constraints, "net_width_mil", None) or {}
    raw = per_net_w.get(net_name)
    if raw is not None:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = 0.0
        if math.isfinite(val) and val > 0.0:
            per_net = getattr(constraints, "per_net", {}) or {}
            nc = per_net.get(net_name)
            floor = max(lo, float(getattr(nc, "min_width_mil", 0.0) or 0.0)) if nc is not None else lo
            return float(round(_clamp(max(val, floor), lo, hi), 4))
    if plan is not None:
        per_net = getattr(constraints, "per_net", {}) or {}
        nc = per_net.get(net_name)
        role = normalize_role(getattr(nc, "role", "signal") or "signal") if nc is not None else "signal"
        cls = net_classes(board, constraints).get(net_name, "signal")
        return float(round(_clamp(plan.width_of(task_tier(cls, role, 1.0, 1.0)), lo, hi), 4))
    return float(round(_clamp(base_neck_w, lo, hi), 4))


def assign_task_widths(tasks: Sequence[Any], net_tasks_map: Dict[str, List[int]],
                       board: BoardIR, constraints: Any, plan: TierPlan) -> Dict[str, Any]:
    """Write the tier width into ``ConnTask.neck_w`` (in place).

    Returns ``{"width": {cid: w}, "neck": {cid: w}, "tier": {cid: name},
    "customer_min": [cid...]}``.  When ``constraints.net_width_mil`` provides
    an explicit per-net IPC-2152 width it is honored (clamped within
    ``[track_width_min, MAX_TIER_WIDTH_MIL]``) while preserving automatic
    BGA/fine-pitch neck-down and conflict fallback.
    """
    per_net = getattr(constraints, "per_net", {}) or {}
    explicit_net_widths = getattr(constraints, "net_width_mil", None) or {}
    classes = net_classes(board, constraints)
    lo = float(board.rules.track_width_min)
    width: Dict[int, float] = {}
    neck: Dict[int, float] = {}
    tier_of: Dict[int, str] = {}
    customer_min: List[int] = []
    for net, cids in net_tasks_map.items():
        cls = classes.get(net, "signal")
        nc = per_net.get(net)
        role = normalize_role(getattr(nc, "role", "signal") or "signal") if nc is not None else "signal"
        spans = {cid: float(tasks[cid].span_mil) for cid in cids}
        max_span = max(spans.values()) if spans else 0.0
        floor = max(lo, float(getattr(nc, "min_width_mil", 0.0) or 0.0)) if nc is not None else lo
        raw_explicit = explicit_net_widths.get(net)
        explicit_w: Optional[float] = None
        if raw_explicit is not None:
            try:
                cand_w = float(raw_explicit)
                if math.isfinite(cand_w) and cand_w > 0.0:
                    explicit_w = _clamp(max(cand_w, floor), max(lo, 1.0), MAX_TIER_WIDTH_MIL)
            except (TypeError, ValueError):
                explicit_w = None
        for cid in cids:
            tier = task_tier(cls, role, spans[cid], max_span)
            w = explicit_w if explicit_w is not None else plan.width_of(tier)
            if floor > w + 1e-9:
                # An explicit customer minimum beats a learned / default tier.
                w = min(floor, MAX_TIER_WIDTH_MIL)
                customer_min.append(cid)
            w = max(w, lo)
            tasks[cid].neck_w = float(round(w, 4))
            width[cid] = tasks[cid].neck_w
            tier_of[cid] = tier
            neck[cid] = float(round(_clamp(max(plan.neck_width(cls), floor), lo, w), 4))
    return {"width": width, "neck": neck, "tier": tier_of, "customer_min": sorted(customer_min)}


def setup_true_width(sfield: Any, tasks: Sequence[Any], net_tasks_map: Dict[str, List[int]],
                     constraints: Any, base_neck_w: float,
                     rules: Optional[AuthorRules]) -> Tuple["TierContext", Dict[str, Any]]:
    """``GPUROUTER_TRUE_WIDTH`` entry point: tier widths on the tasks + tier grids."""
    plan = plan_tiers(sfield.board, base_neck_w, rules)
    info = assign_task_widths(tasks, net_tasks_map, sfield.board, constraints, plan)
    # Wave 6 automatic VRAM guard: the setup hook runs right before TierContext
    # builds its dilated bit-slice masks.  It is a pure no-op when the switch
    # is OFF, and on GPU it only arms the low-VRAM streaming levers when the
    # estimated dilation peak exceeds the safety fraction of free VRAM.
    if sfield.ctx.use_gpu:
        _vram_arena.maybe_arm_auto_guard(sfield.nl, sfield.ny, sfield.nx, sfield.ctx.xp)
    ctx = TierContext(sfield, base_neck_w, bga_fields(sfield.board))
    ctx.install(info["width"], info["neck"], info["tier"],
                net_of={cid: t.net for cid, t in enumerate(tasks)})
    summary = {
        "plan_source": plan.source,
        "signal_w": plan.signal_w, "branch_w": plan.branch_w, "trunk_w": plan.trunk_w,
        "bga_fields": [list(b) for b in ctx.boxes],
        "customer_min_tasks": info["customer_min"],
    }
    return ctx, summary


# ---------------------------------------------------------------------------
# BGA fields
# ---------------------------------------------------------------------------
def _cluster_axis(values: Sequence[float], tol: float) -> int:
    """Number of clusters of nearly-equal centres along one axis."""
    n = 0
    last = 0.0
    for v in sorted(float(x) for x in values):
        if n == 0 or v - last > tol:
            n += 1
            last = v
    return n


def bga_fields(board: BoardIR) -> List[Tuple[float, float, float, float]]:
    """Bounding boxes (mil) of every BGA ball field on the board.

    A field is one component layer carrying at least ``BGA_MIN_PADS`` SMD pads
    that are small and round (ball-like) in at least 4 x 4 grid rows.  Netless
    balls count: they are copper a wide trace must clear too.  Unlike
    ``fanout.detect_bga_arrays`` this needs no regular pitch: on M4 the
    565-ball RK3566 fails the 2-mil pitch test there and would be missed.
    """
    cached = getattr(board, "_pkgA_bga_fields", None)
    if cached is not None and cached[0] == len(board.pads):
        return list(cached[1])
    by_comp: Dict[Tuple[str, int], List[Any]] = collections.defaultdict(list)
    for p in board.pads:
        if p.is_smd and len(p.layers) == 1:
            x0, y0, x1, y1 = p.bbox
            w, h = x1 - x0, y1 - y0
            if w <= 0 or h <= 0 or w > BGA_MAX_PAD_MIL or h > BGA_MAX_PAD_MIL:
                continue
            if not (BGA_ASPECT[0] <= w / h <= BGA_ASPECT[1]):
                continue
            by_comp[(p.component, p.layers[0])].append(p)
    boxes: List[Tuple[float, float, float, float]] = []
    for comp_layer, pads in by_comp.items():
        if len(pads) < BGA_MIN_PADS:
            continue
        if (_cluster_axis([p.x for p in pads], 2.0) < BGA_MIN_ROWS
                or _cluster_axis([p.y for p in pads], 2.0) < BGA_MIN_COLS):
            continue
        bs = [p.bbox for p in pads]
        boxes.append((float(min(b[0] for b in bs)), float(min(b[1] for b in bs)),
                      float(max(b[2] for b in bs)), float(max(b[3] for b in bs))))
    boxes.sort()
    try:
        board._pkgA_bga_fields = (len(board.pads), list(boxes))  # type: ignore[attr-defined]
    except Exception:
        pass
    return boxes


# ---------------------------------------------------------------------------
# mask dilation radius
# ---------------------------------------------------------------------------
def min_static_radius(board: BoardIR, base_neck_w: float, pitch: float) -> float:
    """Smallest centre-to-copper radius the skeleton mask was built for."""
    r = board.rules
    clrs = [float(c) for c in (
        getattr(r, "clearance_track_track", 0.0), getattr(r, "clearance_pad_track", 0.0),
        getattr(r, "clearance_via_track", 0.0), getattr(r, "clearance_hole_track", 0.0),
        getattr(r, "clearance_keepout", 0.0),
    ) if float(c) > 0.0]
    return (min(clrs) if clrs else 0.0) + 0.5 * float(base_neck_w) + 0.25 * float(pitch)


def disk_offsets(k: int) -> np.ndarray:
    """Integer (dy, dx) offsets of the grid disk with radius ``k`` cells."""
    if k <= 0:
        return np.zeros((1, 2), dtype=np.int32)
    ys, xs = np.mgrid[-k:k + 1, -k:k + 1]
    keep = ys * ys + xs * xs <= k * k
    return np.asarray(list(zip(ys[keep].tolist(), xs[keep].tolist())), dtype=np.int32)


def _disk_covers(k: int, e: float, radius: float, pitch: float) -> bool:
    """Does a radius-``k`` grid-disk dilation cover the exact ``+e`` buffer?

    For a point-like obstacle, a cell ``C`` of the exact mask sits at
    ``d <= R + e`` from it.  A neighbour ``C + o`` is still in the base mask
    when ``d^2 + s^2 - 2 d s cos(phi) <= R^2`` (``s = |o|``, ``phi`` the angle
    to the obstacle); with ``d = R + e`` this reads
    ``s cos(phi) - s^2 / (2 (R + e)) >= e (2R + e) / (2 (R + e))``.  The test
    must hold in every step direction; the minimum over the directions is
    taken on a 0.01 degree grid with the sampling error added as margin.
    """
    offs = disk_offsets(k).astype(np.float64)
    s = np.hypot(offs[:, 0], offs[:, 1]) * pitch
    ang = np.arctan2(offs[:, 0], offs[:, 1])
    req = e * (2.0 * radius + e) / (2.0 * (radius + e))
    step = math.radians(0.01)
    thetas = np.arange(0.0, math.pi / 4.0 + 0.5 * step, step)
    best = ((s[None, :] * np.cos(thetas[:, None] - ang[None, :])
             - (s * s)[None, :] / (2.0 * (radius + e)))).max(axis=1)
    return bool(best.min() - float(s.max()) * step >= req)


def _base_radius(base_neck_w: float, pitch: float, base_radius: Optional[float]) -> float:
    """Radius the base mask provably covers: the built one minus 0.1 mil of slack
    for its inscribed buffer polygons; unknown -> the smallest realistic one."""
    if base_radius is not None:
        return max(float(base_radius) - 0.1, float(pitch))
    return max(0.5 * float(base_neck_w) + 0.25 * float(pitch), float(pitch))


def effective_extra(tier_w: float, base_neck_w: float, pitch: float,
                    base_radius: Optional[float] = None) -> float:
    """Extra half width (mil) a tier mask still has to add over the skeleton mask.

    The skeleton mask is built with a quarter-pitch of slack.  The part a
    diagonal step may cut at the cell nearest an obstacle (``0.5 * pitch^2 / R``)
    has to stay; the rest pays for the extra half width.  So a tier only a
    fraction of a mil wider than the skeleton needs no mask of its own.
    """
    e = 0.5 * (float(tier_w) - float(base_neck_w))
    if e <= 1e-9:
        return 0.0
    p = float(pitch)
    cut = 0.5 * p * p / _base_radius(base_neck_w, p, base_radius)
    return max(0.0, e - max(0.0, 0.25 * p - cut - 0.06))


_DILATION_CACHE: Dict[Tuple[float, float, float], int] = {}


def dilation_cells(tier_w: float, base_neck_w: float, pitch: float,
                   base_radius: Optional[float] = None) -> int:
    """Grid cells a tier mask is dilated over the skeleton mask.

    ``e = 0.5 * (tier_w - base)`` mil is the exact extra half width.  Growing
    the blocked cells by ``ceil(e / pitch)`` is NOT a superset of the exact
    buffer around a convex corner: a cell just past the corner can be farther
    than that from every blocked cell, and a wide trace centred there would
    leak clearance into the SES.  The radius returned here is the smallest
    ``k`` for which, in every step direction, some neighbour within ``k`` cells
    is provably still blocked (see :func:`_disk_covers`).  A width the
    skeleton mask already covers needs no extra dilation.
    """
    e = effective_extra(tier_w, base_neck_w, pitch, base_radius)
    if e <= 1e-9:
        return 0
    p = float(pitch)
    radius = _base_radius(base_neck_w, p, base_radius)
    key = (round(e, 6), round(radius, 6), round(p, 6))
    cached = _DILATION_CACHE.get(key)
    if cached is not None:
        return cached
    k_out = 63
    for k in range(1, 64):
        if _disk_covers(k, e, radius, p):
            k_out = k
            break
    _DILATION_CACHE[key] = k_out
    return k_out


def dilate_indices(ys: Any, xs: Any, k: int, ny: int, nx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unique (ys, xs) of a cell set grown by the grid disk of radius ``k``."""
    ys = np.asarray(ys, dtype=np.int64)
    xs = np.asarray(xs, dtype=np.int64)
    if k <= 0 or len(ys) == 0:
        return ys.astype(np.int32), xs.astype(np.int32)
    offs = disk_offsets(k)
    chunks: List[np.ndarray] = []
    for start in range(0, len(offs), 16):
        off = offs[start:start + 16]
        yy = ys[:, None] + off[None, :, 0]
        xx = xs[:, None] + off[None, :, 1]
        valid = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
        if not bool(valid.any()):
            continue
        chunks.append(yy[valid] * nx + xx[valid])
    if not chunks:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    lin = np.unique(np.concatenate(chunks))
    return (lin // nx).astype(np.int32), (lin % nx).astype(np.int32)


def dilate_binary_xp(xp: Any, mask: Any, k: int) -> Any:
    """Binary dilation of a ``(…, ny, nx)`` integer mask on the engine's array module."""
    out = xp.array(mask, copy=True) if hasattr(xp, "array") else mask.copy()
    if k <= 0:
        return out
    ny, nx = int(out.shape[-2]), int(out.shape[-1])
    for dy, dx in disk_offsets(k):
        if dy == 0 and dx == 0:
            continue
        sy0, sy1 = max(0, -dy), ny - max(0, dy)
        sx0, sx1 = max(0, -dx), nx - max(0, dx)
        if sy1 <= sy0 or sx1 <= sx0:
            continue
        out[..., max(0, dy):ny - max(0, -dy), max(0, dx):nx - max(0, -dx)] |= \
            mask[..., sy0:sy1, sx0:sx1]
    return out


def dilate_binary(mask: np.ndarray, k: int) -> np.ndarray:
    """Binary (0/1) dilation of a ``(nl, ny, nx)`` / ``(ny, nx)`` uint8 mask (NumPy)."""
    return dilate_binary_xp(np, mask, k)


#: NumPy fallback only: above this many (halo cells x disk offsets) a halo is
#: grown as a raster instead of index arrays.  0 forces the raster paths.
RASTER_MIN_CELLS = 2_000_000


def _to_cpu(arr: Any) -> np.ndarray:
    getter = getattr(arr, "get", None)
    return np.asarray(getter() if callable(getter) else arr)


# ---------------------------------------------------------------------------
# per-tier grids (VRAM resident)
# ---------------------------------------------------------------------------
class TierContext:
    """Per-tier obstacle masks and demand grids installed next to the base grids.

    ``k == 0`` (a width at or below the skeleton width) is the untouched base
    field: base static mask, base hard mask, base demand grid.  Every ``k > 0``
    owns one static mask and one hard mask dilated by ``k`` cells (a trace of
    that tier sees foreign copper buffered by ``0.5 * tier + clearance``) and
    one demand grid holding every task halo dilated by ``k`` cells (the
    conflict halo seen by a trace of that tier).  Inside a BGA field the tier
    mask equals the skeleton mask: the copper there is necked down to the
    skeleton width at commit (:meth:`neck_down`).

    Number bookkeeping: a tier mask counts +1 per (net, layer) stamp and each
    net's tier stamps carry the same ones, so the open / close mirror of
    ``_switch_open_net`` stays exact and two nets overlapping one cell never
    cancel out.  At most ``MAX_TIERS`` dilated masks exist next to the base
    field; any further radius is merged into the closest wider tier.
    """

    def __init__(self, sfield: Any, base_neck_w: float,
                 boxes: Sequence[Tuple[float, float, float, float]]) -> None:
        self.sfield = sfield
        self.board: BoardIR = sfield.board
        self.xp = sfield.ctx.xp
        self.nx, self.ny, self.nl = int(sfield.nx), int(sfield.ny), int(sfield.nl)
        self.pitch = float(sfield.pitch)
        self.ox, self.oy = float(sfield.ox), float(sfield.oy)
        self.base_neck_w = float(base_neck_w)
        self.boxes: List[Tuple[float, float, float, float]] = [
            (float(a), float(b), float(c), float(d)) for a, b, c, d in boxes
        ]
        self.base_radius = min_static_radius(self.board, self.base_neck_w, self.pitch)
        self.k_by_width: Dict[float, int] = {}
        self.neck_by_cid: Dict[int, float] = {}
        self.skeleton: set = set()
        # Tier 0 is the untouched base field and always exists.
        try:
            self._tier_cap = max(1, min(MAX_TIERS, int(os.environ.get("GPUROUTER_VRAM_TIER_CAP", str(MAX_TIERS)))))
        except (TypeError, ValueError):
            self._tier_cap = MAX_TIERS
        self.ks: List[int] = [0]
        self.neck_dev: Dict[int, Any] = {0: sfield.static_neck_dev}
        self.hard_dev: Dict[int, Any] = {0: sfield.hard_perm_dev}
        self.demand_dev: Dict[int, Any] = {}
        self.neck_stamps: Dict[int, Dict[str, List[Tuple[int, Any, Any, Any]]]] = {}
        self.extra_stamps: Dict[int, Dict[str, List[Tuple[int, Any, Any, Any]]]] = {}
        self._halo_cache: Dict[Tuple[int, int], Tuple[int, List[Tuple[int, Any, Any]]]] = {}
        self._scratch: Any = None
        self._scratch_layers: Any = None
        #: net -> dilation radii its wide tasks route on (drives the lazy extra stamps)
        self.tiers_of_net: Dict[str, set] = {}
        self.stats: Dict[str, Any] = {
            "dilation_cells": {}, "mask_cells": {}, "width_tasks": {},
            "neckdown_tasks": 0, "neckdown_segments": 0, "skeleton_fallback": 0,
            "lazy_extra_nets": 0,
        }
        in_bga = np.zeros((self.ny, self.nx), dtype=bool)
        for x0, y0, x1, y1 in self.boxes:
            gx0, gy0 = sfield.xy_to_grid(x0, y0)
            gx1, gy1 = sfield.xy_to_grid(x1, y1)
            in_bga[min(gy0, gy1):max(gy0, gy1) + 1, min(gx0, gx1):max(gx0, gx1) + 1] = True
        self.in_bga = in_bga
        self._bga_flat = in_bga.reshape(-1)

    # -- setup -------------------------------------------------------------
    def install(self, width: Dict[int, float], neck: Dict[int, float],
                tier_of: Optional[Dict[int, str]] = None,
                net_of: Optional[Dict[int, str]] = None) -> None:
        """Record the per-task width / BGA neck and build every tier they need."""
        self.neck_by_cid = dict(neck)
        counts: Dict[str, int] = collections.Counter()
        for cid, w in width.items():
            key = float(round(w, 4))
            k = self._resolve(key)
            if k > 0 and net_of is not None:
                self.tiers_of_net.setdefault(net_of[cid], set()).add(k)
            counts["%s:%g" % ((tier_of or {}).get(cid, "task"), key)] += 1
        self.stats["width_tasks"] = dict(sorted(counts.items()))
        self.stats["dilation_cells"] = {"%g" % w: k for w, k in sorted(self.k_by_width.items())}

    def _resolve(self, key: float) -> int:
        """Radius of the tier serving routing width ``key`` (never below what it needs).

        Each distinct radius gets its own mask while the blueprint cap allows;
        only past the cap (or for a width nobody planned for) is a narrower
        need folded into the smallest existing wider tier.
        """
        served = self.k_by_width.get(key)
        if served is not None and served in self.ks:
            return served
        need = dilation_cells(key, self.base_neck_w, self.pitch, self.base_radius)
        if need in self.ks:
            self.k_by_width[key] = need
            return need
        if len(self.ks) < self._tier_cap + 1 or need > max(self.ks):
            self.ks.append(need)
            self.ks.sort()
            self._build(need)
            self.k_by_width[key] = need
            self._cap_tiers()           # may raise ``need`` into a wider tier
            return self.k_by_width[key]
        served = min(k for k in self.ks if k >= need)
        self.k_by_width[key] = served
        return served

    def _cap_tiers(self) -> None:
        """Blueprint cap: at most ``MAX_TIERS`` dilated masks next to the base field.

        When one radius too many appears (e.g. customer minimum widths on top
        of the three tiers), the two closest wide tiers are merged by raising
        the narrower one, so a task is never routed on a mask smaller than the
        one its width needs.  The base field is never merged away.
        """
        while len(self.ks) > self._tier_cap + 1:
            wide = [i for i in range(len(self.ks) - 1) if self.ks[i] > 0]
            i = min(wide, key=lambda j: (self.ks[j + 1] - self.ks[j], self.ks[j]))
            lo, hi = self.ks[i], self.ks[i + 1]
            self.ks.pop(i)
            self._drop(lo)
            self.k_by_width = {w: (hi if k == lo else k) for w, k in self.k_by_width.items()}
        self.stats["tiers"] = len(self.ks)

    def _drop(self, k: int) -> None:
        for store in (self.neck_dev, self.hard_dev, self.demand_dev,
                      self.neck_stamps, self.extra_stamps):
            store.pop(k, None)
        self.stats["mask_cells"].pop(str(k), None)
        for key in [key for key in self._halo_cache if key[1] == k]:
            del self._halo_cache[key]

    def _build(self, k: int) -> None:
        sf = self.sfield
        xp = self.xp
        nl, ny, nx = self.nl, self.ny, self.nx
        in_bga = xp.asarray(self.in_bga) if self.boxes else None
        if _vram_arena.TRIM_ENABLED:
            _vram_arena.trim(xp)
        hard = dilate_binary_xp(xp, sf.hard_perm_dev, k)
        if in_bga is not None:
            hard = xp.where(in_bga[None, :, :], sf.hard_perm_dev, hard)
        self.hard_dev[k] = hard.astype(xp.uint8)
        self._in_bga_dev = in_bga
        self.neck_stamps[k] = self._dilate_stamps(sf.net_neck_stamps_dev, k)
        grid = xp.zeros((nl, ny, nx), dtype=xp.int16)
        for entries in self.neck_stamps[k].values():
            for li, ys, xs, cnts in entries:
                grid[li, ys, xs] += cnts
        self.neck_dev[k] = grid
        # A net's extra-clearance / repel stamps are huge on a real board (275 million
        # cells on M4), so they are dilated per net, on demand, for the tiers its own
        # wide tasks route on (see _lazy_extra).
        self.extra_stamps[k] = {}
        self.demand_dev[k] = xp.zeros((nl, ny, nx), dtype=xp.int16)
        self.stats["mask_cells"][str(k)] = int(xp.count_nonzero(grid))

    def _dilate_stamps(self, src: Dict[str, Any], k: int) -> Dict[str, List[Tuple[int, Any, Any, Any]]]:
        """Dilate every net's static stamps by ``k`` cells (ones per covered cell).

        Bit-sliced raster dilation: per layer up to 64 stamps share one integer
        raster (one bit per stamp, the narrowest dtype that fits), so the cost
        is one shifted-OR pass per batch instead of a per-stamp index blow-up
        (the latter needs minutes and gigabytes on M4 for k = 5).  Everything
        stays on the device arrays.  Inside a BGA field only the skeleton
        cells stay.
        """
        xp = self.xp
        ny, nx = self.ny, self.nx
        stamps: Dict[str, List[Tuple[int, Any, Any, Any]]] = {}
        by_layer: Dict[int, List[Tuple[str, Any, Any]]] = collections.defaultdict(list)
        for net, entries in src.items():
            for li, ys_d, xs_d, _cnts in entries:
                by_layer[int(li)].append((str(net), ys_d, xs_d))
        in_bga = getattr(self, "_in_bga_dev", None)
        # Explicit opt-in low-VRAM budget for giant boards: keep at most this
        # many dilated bit-slice chunks alive on the device at once, moving
        # finished chunks to the host so transient peak stays bounded.
        chunk_budget = getattr(_vram_arena, "DILATE_CHUNK_BUDGET", 0)
        stream_host = getattr(_vram_arena, "DILATE_STREAM_HOST", False)
        pending_host: List[Tuple[str, int, Any, Any, Any]] = []
        for li, items in by_layer.items():
            for start in range(0, len(items), 64):
                chunk = items[start:start + 64]
                dtype = (xp.uint8 if len(chunk) <= 8 else xp.uint16 if len(chunk) <= 16
                         else xp.uint32 if len(chunk) <= 32 else xp.uint64)
                packed = xp.zeros((ny, nx), dtype=dtype)
                for bit, (_net, ys, xs) in enumerate(chunk):
                    packed[ys, xs] |= dtype(1) << dtype(bit)
                if _vram_arena.TRIM_ENABLED:
                    _vram_arena.trim(xp)
                grown = dilate_binary_xp(xp, packed, k)
                if in_bga is not None:
                    # Inside a BGA field the tier mask is the skeleton mask.
                    grown = xp.where(in_bga, packed, grown)
                if xp is np:
                    # NumPy >= 2: one bit-unpack for the whole batch.
                    planes = np.ascontiguousarray(np.unpackbits(
                        grown.view(np.uint8), axis=1, bitorder="little").reshape(ny, nx, -1)[:, :, :len(chunk)]
                        .transpose(2, 0, 1))
                    bits = [(net, planes[bit]) for bit, (net, _ys, _xs) in enumerate(chunk)]
                else:
                    if _vram_arena.TRIM_ENABLED:
                        _vram_arena.trim(xp)
                    bits = []
                    for bit, (net, _ys, _xs) in enumerate(chunk):
                        sel = (grown >> dtype(bit)) & dtype(1)
                        if stream_host:
                            yy, xx = xp.nonzero(sel != 0)
                            yy_h, xx_h = yy.get(), xx.get()
                            del sel, yy, xx
                            bits.append((net, (yy_h, xx_h)))
                        else:
                            bits.append((net, sel))
                for net, sel in bits:
                    if stream_host and xp is not np:
                        yy, xx = sel
                        if not yy.size:
                            continue
                        if chunk_budget > 0:
                            pending_host.append((net, li, yy, xx, np.ones((int(yy.size),), dtype=np.int16)))
                        else:
                            stamps.setdefault(net, []).append((
                                li, xp.asarray(yy), xp.asarray(xx),
                                xp.ones((int(yy.size),), dtype=xp.int16),
                            ))
                        continue
                    yy, xx = xp.nonzero(sel != 0)
                    if int(yy.size):
                        entry = (
                            li, yy.astype(xp.int32), xx.astype(xp.int32),
                            xp.ones((int(yy.size),), dtype=xp.int16),
                        )
                        if chunk_budget > 0 and xp is not np:
                            pending_host.append((net, li, entry[1].get(), entry[2].get(), entry[3].get()))
                        else:
                            stamps.setdefault(net, []).append(entry)
                del grown, packed
                if chunk_budget > 0 and xp is not np:
                    _vram_arena.trim(xp)
        if pending_host:
            for net, li, yy, xx, ones in pending_host:
                stamps.setdefault(net, []).append((
                    li, xp.asarray(yy), xp.asarray(xx), xp.asarray(ones),
                ))
        return stamps

    # -- per-task views used by the pathfinder hooks -------------------------
    def k_of(self, task: Any) -> int:
        """Dilation radius (cells) of the task's tier; 0 = base grids."""
        if task.conn_id in self.skeleton:
            return 0
        return self._resolve(float(round(float(task.neck_w), 4)))

    def grids(self, task: Any, base_demand: Any) -> Tuple[Any, Any, Any]:
        """``(hard_perm, static_neck, demand_trk)`` grids for one task.

        ``base_demand`` is the pathfinder's own demand grid, used by every
        ``k == 0`` task exactly as before.
        """
        k = self.k_of(task)
        return self.hard_dev[k], self.neck_dev[k], self.demand_dev[k] if k > 0 else base_demand

    def _grown_halo(self, ys_d: Any, xs_d: Any, k: int) -> Tuple[Any, Any]:
        """Unique device indices of one layer's halo grown by ``k`` cells.

        NumPy fallback (tests, CPU runs): small halos are grown with NumPy on
        the host, huge ones as a raster.  Neither path uses ``cupy.unique``:
        its kernel cannot be compiled in this environment (NVRTC cannot find
        ``cuda_fp16.h``), which killed the first M4 run.
        """
        xp = self.xp
        n_off = len(disk_offsets(k))
        if RASTER_MIN_CELLS and int(ys_d.size) * n_off <= RASTER_MIN_CELLS:
            ys, xs = dilate_indices(_to_cpu(ys_d), _to_cpu(xs_d), k, self.ny, self.nx)
            return xp.asarray(ys), xp.asarray(xs)
        scratch = self._scratch
        if scratch is None:
            scratch = self._scratch = xp.zeros((self.ny, self.nx), dtype=xp.uint8)
        scratch.fill(0)
        scratch[ys_d, xs_d] = 1
        grown = dilate_binary_xp(xp, scratch, k)
        yy, xx = xp.nonzero(grown != 0)
        return yy.astype(xp.int32), xx.astype(xp.int32)

    def _grown_halo_layers(self, st: Any, k: int) -> List[Tuple[int, Any, Any]]:
        """``st.halo_dev`` of every layer grown by ``k`` cells, from one bit-packed raster.

        One raster holds all layers (a bit per layer), so a whole task costs one
        shifted-OR pass whatever the halo size: ~2 ms on the GPU, against tens
        of milliseconds of NumPy per layer, which matters on a full board
        (2 200 task commits x 2 tiers).
        """
        xp = self.xp
        dtype = (xp.uint8 if self.nl <= 8 else xp.uint16 if self.nl <= 16
                 else xp.uint32 if self.nl <= 32 else xp.uint64)
        scratch = self._scratch_layers
        if scratch is None or scratch.dtype != dtype:
            scratch = self._scratch_layers = xp.zeros((self.ny, self.nx), dtype=dtype)
        scratch.fill(0)
        for li, ys_d, xs_d in st.halo_dev:
            scratch[ys_d, xs_d] |= dtype(1 << int(li))
        grown = dilate_binary_xp(xp, scratch, k)
        parts: List[Tuple[int, Any, Any]] = []
        for li, ys_d, xs_d in st.halo_dev:
            yy, xx = xp.nonzero(((grown >> dtype(int(li))) & dtype(1)) != 0)
            if int(yy.size):
                parts.append((int(li), yy.astype(xp.int32), xx.astype(xp.int32)))
        return parts

    def halo_cells(self, st: Any, k: int) -> List[Tuple[int, Any, Any]]:
        """``st.halo_dev`` grown by ``k`` cells (one entry per covered cell)."""
        if k <= 0:
            return st.halo_dev
        key = (int(st.conn_id), int(k))
        cached = self._halo_cache.get(key)
        if cached is not None and cached[0] == st.halo_version:
            return cached[1]
        if RASTER_MIN_CELLS == 0 or self.xp is not np:
            parts = self._grown_halo_layers(st, k)
        else:
            parts = []
            for li, ys_d, xs_d in st.halo_dev:
                ys, xs = self._grown_halo(ys_d, xs_d, k)
                if int(ys.size):
                    parts.append((int(li), ys, xs))
        self._halo_cache[key] = (st.halo_version, parts)
        return parts

    def scatter_demand(self, task: Any, delta: int) -> None:
        """Write one task's copper demand into every ``k > 0`` tier grid."""
        for k in self.ks:
            if k == 0:
                continue
            grid = self.demand_dev[k]
            for li, ys, xs in self.halo_cells(task, k):
                grid[li, ys, xs] += delta

    def mirror_net_stamps(self, net: str, sign: int) -> None:
        """Mirror ``_switch_open_net`` on every ``k > 0`` mask.

        ``sign = -1`` opens the net (its own stamps come off, its extra
        clearance stamps go on), ``sign = +1`` closes it.
        """
        for k in self.ks:
            if k == 0:
                continue
            grid = self.neck_dev[k]
            for li, ys, xs, cnts in self.neck_stamps[k].get(net, ()):
                grid[li, ys, xs] += sign * cnts
            if k in self.tiers_of_net.get(net, ()):
                for li, ys, xs, cnts in self._lazy_extra(net, k):
                    grid[li, ys, xs] -= sign * cnts

    def _lazy_extra(self, net: str, k: int) -> List[Tuple[int, Any, Any, Any]]:
        """This net's extra-clearance stamps on tier ``k``, dilated on first use."""
        stamps = self.extra_stamps.setdefault(k, {})
        lst = stamps.get(net)
        if lst is None:
            lst = self._dilate_stamps({net: self.sfield.net_extra_neck_stamps_dev.get(net, ())}, k).get(net, [])
            stamps[net] = lst
            self.stats["lazy_extra_nets"] += 1
        return lst

    def sealed(self, terms: Any, hard_dev: Any, neck_dev: Any, hole_dev: Any,
               via_dev: Any, drl_dev: Any) -> bool:
        """True when no terminal cell of a task can be left on its own tier grids.

        A terminal cell is always passable for the wavefront, but when all its
        neighbours are blocked and no via can be placed on it, the wide solve
        can only fail, and a failed wavefront burns seconds on a full board.
        Same passability rules as the kernels (``wavefront_relax_resident``).
        """
        ny, nx = self.ny, self.nx
        for l, gx, gy in _to_cpu(terms).tolist():
            l, gx, gy = int(l), int(gx), int(gy)
            y0, y1 = max(0, gy - 1), min(ny, gy + 2)
            x0, x1 = max(0, gx - 1), min(nx, gx + 2)
            free = (_to_cpu(hard_dev[l, y0:y1, x0:x1]) == 0) & (_to_cpu(neck_dev[l, y0:y1, x0:x1]) <= 0)
            # The centre is the terminal itself (it may well be blocked in the mask: the
            # wavefront enters it anyway); what matters is whether any of its 8 neighbours is free.
            if int(free.sum()) - int(bool(free[gy - y0, gx - x0])) > 0:
                return False
            if (int(_to_cpu(hole_dev[gy, gx])) == 0 and int(_to_cpu(via_dev[gy, gx])) <= 0
                    and int(_to_cpu(drl_dev[gy, gx])) <= 0):
                return False                   # a via can be placed on the terminal
        return True

    def _terminal_fits(self, net: str, pt: Any, half: float, max_req: float, items: list,
                       tree: Any, rules: Any) -> bool:
        """Does a round trace end of radius ``half`` on ``pt`` keep every static clearance?"""
        reach = max_req + half + 0.1
        for idx in tree.query(pt, predicate="dwithin", distance=reach):
            net_b, kind, geom = items[int(idx)]
            if kind == "keepout":
                req = rules.clearance_keepout
            else:
                if net_b == net:
                    continue
                req = rules.clearance_pad_track if kind in ("pad", "via") else rules.clearance_track_track
            # ExactDRC flags a pair when ``distance + 0.08 < required``.
            if pt.distance(geom) + 0.08 < req + half:
                return False
        return True

    def terminal_state(self, task: Any, terms: Any, sfield: Any, static_cache: dict,
                       rules: Any) -> int:
        """Can the copper that would be committed legally sit on every terminal cell?

        0 = yes.  1 = not at the tier width, but at the BGA neck / skeleton width
        (the skeleton retry may still route it).  2 = not even at the skeleton
        width: any route ends in an ExactDRC eviction, and that eviction also
        removes every task with copper within 26 mil, so the task is better
        left unrouted (which is what the switch-off engine does with it).
        """
        from shapely.geometry import Point

        by_l = static_cache["by_l"]
        trees = static_cache["trees"]
        w_tier = float(task.neck_w)
        w_min = float(self.neck_by_cid.get(task.conn_id, self.base_neck_w))
        max_req = max(float(rules.clearance_keepout), float(rules.clearance_pad_track),
                      float(rules.clearance_track_track), float(rules.clearance_via_track))
        state = 0
        for l, gx, gy in _to_cpu(terms).tolist():
            l, gx, gy = int(l), int(gx), int(gy)
            tree = trees.get(l)
            if tree is None:
                continue
            inside = bool(self._bga_flat[gy * self.nx + gx]) if self.boxes else False
            widths = [w_min] if (inside or w_tier <= w_min + 1e-9) else [w_tier, w_min]
            pt = Point(*sfield.grid_to_xy(gx, gy))
            fits = [self._terminal_fits(task.net, pt, 0.5 * w, max_req, by_l[l], tree, rules)
                    for w in widths]
            if not all(fits):
                # the last entry is always the narrowest width checked (BGA neck / skeleton)
                state = max(state, 1 if fits[-1] else 2)
            if state == 2:
                break
        if state:
            self.stats["terminal_skipped_%d" % state] = self.stats.get("terminal_skipped_%d" % state, 0) + 1
        return state

    def short_vias(self, gpath: Sequence[Tuple[int, int, int]], min_centre_mil: float,
                   existing_cells: Any = ()) -> bool:
        """True when the path places two vias closer than the hole-to-hole rule.

        The wavefront cannot see the via it placed one cell ago, so when a cell
        is blocked on the wanted layer it hops through another layer for a
        single step: two vias on adjacent cells, a same-net ``Hole to Hole``
        violation.  Rare on the skeleton mask, common on a dilated tier mask;
        ExactDRC then evicts the task and every task within 26 mil of it.  At
        least one of the two must be a new via (cells that already hold an
        own-net via are reused, not drilled).
        """
        changes = [(gx, gy) for i in range(1, len(gpath))
                   if gpath[i][0] != gpath[i - 1][0] for _l, gx, gy in (gpath[i],)]
        for a, (gx, gy) in enumerate(changes):
            for hx, hy in changes[a + 1:]:
                if math.hypot(hx - gx, hy - gy) * self.pitch >= min_centre_mil:
                    continue
                if (gx, gy) not in existing_cells or (hx, hy) not in existing_cells:
                    self.stats["short_via_paths"] = self.stats.get("short_via_paths", 0) + 1
                    return True
        return False

    def can_fallback(self, task: Any) -> bool:
        return SKELETON_FALLBACK and task.conn_id not in self.skeleton and self.k_of(task) > 0

    def worn_out(self, task: Any) -> bool:
        """A wide task that has already collided in ``WIDTH_CONFLICT_FALLBACK`` rounds.

        retryfix · GPUROUTER_RETRY_RIPPED: only a task ABOVE the base tier can
        usefully retire -- for a base-tier (``k_of(task) == 0``) task the
        fallback would re-assign the very width it already has.  That no-op
        used to be counted into ``skeleton_fallback`` / ``fallback_conflict``
        (M4 202, task ``HDMITX_CEC_M0``: final neck width stayed 5.12 exactly
        because of such a phantom fallback).  OFF: the condition is not
        evaluated and the return value is the historical one.
        """
        if WIDTH_CONFLICT_FALLBACK <= 0 or task.conn_id in self.skeleton:
            return False
        if int(getattr(task, "conflict_hits", 0)) < WIDTH_CONFLICT_FALLBACK:
            return False
        if retry_ripped_enabled() and self.k_of(task) <= 0:
            return False
        return True

    def fallback_to_skeleton(self, task: Any, reason: str = "unroutable") -> None:
        """Route this task at the skeleton width from now on (see ``SKELETON_FALLBACK``)."""
        self.skeleton.add(task.conn_id)
        task.neck_w = float(self.neck_by_cid.get(task.conn_id, self.base_neck_w))
        self.stats["skeleton_fallback"] += 1
        self.stats["fallback_" + reason] = self.stats.get("fallback_" + reason, 0) + 1

    # -- BGA neck-down at commit --------------------------------------------
    def neck_down(self, task: Any, gpath: Sequence[Tuple[int, int, int]],
                  segs: List[TrackSeg]) -> List[TrackSeg]:
        """Narrow the lattice vertices inside a BGA field to the neck width."""
        tier_w = float(task.neck_w)
        neck_w = float(self.neck_by_cid.get(task.conn_id, self.base_neck_w))
        if not self.boxes or tier_w <= neck_w + 1e-6 or not segs:
            return segs
        # Quick reject: no committed segment even reaches a field.
        for seg in segs:
            xs = [p[0] for p in seg.pts]
            ys = [p[1] for p in seg.pts]
            if any(min(xs) <= x1 and max(xs) >= x0 and min(ys) <= y1 and max(ys) >= y0
                   for x0, y0, x1, y1 in self.boxes):
                break
        else:
            return segs
        bga = self._bga_flat
        out = neck_down_segments(
            task.net, segs, neck_w=neck_w, tier_w=tier_w,
            inside_cell=lambda gx, gy: bool(bga[gy * self.nx + gx]),
            inside_point=lambda x, y: any(x0 <= x <= x1 and y0 <= y <= y1
                                          for x0, y0, x1, y1 in self.boxes),
            ox=self.ox, oy=self.oy, pitch=self.pitch,
        )
        if not any(s.source_tag == NECK_TAG for s in out):
            return segs
        self.stats["neckdown_tasks"] += 1
        self.stats["neckdown_segments"] += sum(1 for s in out if s.source_tag == NECK_TAG)
        return out

    def report(self) -> Dict[str, Any]:
        out = dict(self.stats)
        out["width_tasks"] = dict(self.stats["width_tasks"])
        out["mask_cells"] = dict(self.stats["mask_cells"])
        out["dilation_cells"] = dict(self.stats["dilation_cells"])
        out["neckdown_count"] = int(self.stats.get("neckdown_tasks", 0) or 0)
        out["bga_fields_count"] = len(self.boxes)
        return out


def report(info: Dict[str, Any], tiers: Optional["TierContext"]) -> Dict[str, Any]:
    """``stats["human_route"]`` payload (JSON-serialisable) for one routing run."""
    out = dict(info)
    if tiers is not None:
        out["tiers"] = tiers.report()
    return out


def _lattice_cell(x: float, y: float, ox: float, oy: float, pitch: float
                  ) -> Optional[Tuple[int, int]]:
    """Grid cell of a point that sits (to 1e-6 mil) on a lattice vertex."""
    gx = int(round((x - ox) / pitch))
    gy = int(round((y - oy) / pitch))
    if abs(ox + gx * pitch - x) <= 1e-6 and abs(oy + gy * pitch - y) <= 1e-6:
        return gx, gy
    return None


def neck_down_segments(net: str, segs: Sequence[TrackSeg], neck_w: float, tier_w: float,
                       inside_cell: Any, inside_point: Any,
                       ox: float, oy: float, pitch: float) -> List[TrackSeg]:
    """Split path segments at BGA field borders; inside pieces take ``neck_w``.

    The unit of decision is the lattice vertex, the same cell the wavefront
    tested: every vertex inside a field, plus the one outside vertex next to
    it on each side, is neck copper.  A wide piece therefore always ends on an
    outside lattice vertex, i.e. on a cell the tier mask proved passable for
    the full width, so its round cap cannot touch a field ball.  Collinear
    runs that the pathfinder simplified away are re-expanded, so a straight
    segment that merely crosses a field is split as well.
    """
    out: List[TrackSeg] = []

    def _crosses(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (0.5 * pitch)) + 1)
        return any(inside_point(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
                   for i in range(1, n))

    for seg in segs:
        pts = [(float(p[0]), float(p[1])) for p in seg.pts]
        cells = [_lattice_cell(x, y, ox, oy, pitch) for x, y in pts]
        # (x, y, inside) along the whole polyline, lattice vertices re-expanded.
        verts: List[Tuple[float, float, bool]] = [
            (pts[0][0], pts[0][1], inside_cell(*cells[0]) if cells[0] else inside_point(*pts[0]))
        ]
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            ca, cb = cells[i], cells[i + 1]
            reached_end = False
            if ca is not None and cb is not None:
                dgx, dgy = cb[0] - ca[0], cb[1] - ca[1]
                n = max(abs(dgx), abs(dgy))
                if abs(dgx) in (0, n) and abs(dgy) in (0, n) and n >= 1:
                    sx, sy = dgx // n, dgy // n
                    for j in range(1, n):
                        gx, gy = ca[0] + sx * j, ca[1] + sy * j
                        verts.append((ox + gx * pitch, oy + gy * pitch, inside_cell(gx, gy)))
                    reached_end = True
            if not reached_end and _crosses(a, b):
                # A stub that is not on the lattice (pad centre -> first cell):
                # be conservative, the whole stub is neck copper.
                x, y, _ins = verts[-1]
                verts[-1] = (x, y, True)
                verts.append((b[0], b[1], True))
            else:
                verts.append((b[0], b[1], inside_cell(*cb) if cb else inside_point(*b)))
        ins = [v[2] for v in verts]
        n_edges = len(verts) - 1

        def _is_neck(e: int) -> bool:
            # An edge is neck copper when either end vertex is inside a field.
            return ins[e] or ins[e + 1]

        # Maximal runs of same-class edges; consecutive runs share the outside
        # vertex they meet on, so the polyline stays connected.
        e = 0
        while e < n_edges:
            f = e
            while f + 1 < n_edges and _is_neck(f + 1) == _is_neck(e):
                f += 1
            simp = simplify_polyline([(v[0], v[1]) for v in verts[e:f + 2]])
            if len(simp) >= 2:
                if _is_neck(e):
                    out.append(TrackSeg(net=net, layer=seg.layer, pts=simp, width=neck_w,
                                        locked=seg.locked, source_tag=NECK_TAG))
                else:
                    out.append(TrackSeg(net=net, layer=seg.layer, pts=simp, width=tier_w,
                                        locked=seg.locked, source_tag=seg.source_tag))
            e = f + 1
    return out


# ---------------------------------------------------------------------------
# 45-degree step pricing under the h / v multipliers (blueprint question)
# ---------------------------------------------------------------------------
def diagonal_step_cost(pitch: float, h_mult: float, v_mult: float) -> float:
    """Cost of one 45-degree step: ``pitch * sqrt(2) * (h + v) / 2``.

    This mirrors the CUDA kernels (``gpurouter/gpu/kernels.py``,
    ``wavefront_relax_resident`` / batch twin) and the CPU fallback
    (``dp = 0.5 * (hp + vp) * SQRT2``).
    """
    return float(pitch) * math.sqrt(2.0) * 0.5 * (float(h_mult) + float(v_mult))


def zigzag_cost_per_row(pitch: float, h_mult: float, v_mult: float) -> float:
    """Cost of one row of net progress made with a 45-degree zig-zag.

    Each diagonal step advances one row and one column, so a zig-zag (NE, SE,
    NE, ...) covers one row per step at ``diagonal_step_cost``.
    """
    return diagonal_step_cost(pitch, h_mult, v_mult)


def diagonal_escape_threshold() -> float:
    """``v / h`` above which a diagonal zig-zag beats a straight wrong-way run.

    A zig-zag pays ``(h + v) / sqrt(2)`` per row, a straight wrong-way step
    ``v``; the zig-zag is cheaper only when ``(h + v) / sqrt(2) < v``, i.e.
    ``v / h > 1 + sqrt(2)`` (about 2.414).
    """
    return 1.0 + math.sqrt(2.0)


def diagonal_escape_report(pitch: float, h_mult: float, v_mult: float) -> Dict[str, Any]:
    """Per-row and per-unit-length comparison used by the unit test and the report."""
    straight = float(v_mult) * float(pitch)
    zig = zigzag_cost_per_row(pitch, h_mult, v_mult)
    return {
        "h": float(h_mult), "v": float(v_mult),
        "preferred_step": float(h_mult) * float(pitch),
        "straight_wrong_way_per_row": straight,
        "zigzag_per_row": zig,
        "zigzag_over_straight": zig / straight if straight > 0 else float("inf"),
        "zigzag_cheaper": bool(zig < straight - 1e-12),
        "diagonal_per_length_over_preferred": (0.5 * (float(h_mult) + float(v_mult))
                                               / float(h_mult)),
        "threshold_v_over_h": diagonal_escape_threshold(),
    }


#: ``ViaInst.source_tag`` of the vias added by :func:`repair_borrowed_vias`.
BORROWED_VIA_TAG = "borrowed_via_repair"


def repair_borrowed_vias(tasks: Any, sfield: Any, static_cache: Any, rules: Any,
                         board: Any = None) -> Dict[str, int]:
    """TRUE_WIDTH only (package A, 2026-12-19): put a through via back where a task lost one.

    A task may change layers at a cell where it had borrowed a same-net sibling's
    via.  When the sibling is later re-routed away that cell is bare, the two copper
    halves of the first task are disconnected, and nothing re-routes it (fewer same-net
    vias is not a conflict).  For every layer-change cell of every task that has no
    same-net via, add a through via when the static copper, the static holes and the
    board outline all keep their clearance.  The caller gates this on the switch
    (``_hr_tiers is not None``) and verifies the result with the exact referee.
    """
    from shapely.geometry import Point

    from ..core.ir import ViaInst

    by_l = static_cache["by_l"]
    trees = static_cache["trees"]
    holes = static_cache.get("holes") or []
    nl = int(sfield.nl)
    via_d = float(rules.via_diameter_default)
    drill_r = 0.5 * float(rules.via_drill_default)
    half = 0.5 * via_d
    max_req = max(float(rules.clearance_keepout), float(rules.clearance_pad_track),
                  float(rules.clearance_track_track), float(rules.clearance_via_track),
                  float(getattr(rules, "clearance_hole_track", 0.0) or 0.0))
    hole_hole = float(getattr(rules, "clearance_hole_hole", 0.0) or 0.0)
    edge_req = float(getattr(rules, "clearance_copper_edge", 0.0) or 0.0)

    have: Dict[str, set] = {}
    for t in tasks:
        seen = have.setdefault(t.net, set())
        for v in t.vias:
            seen.add(sfield.xy_to_grid(v.x, v.y))
    for net, cells in (getattr(sfield, "net_fanout_via_xys", None) or {}).items():
        have.setdefault(net, set()).update(cells)
    for v in (getattr(board, "fixed_vias", None) or []):
        have.setdefault(v.net, set()).add(sfield.xy_to_grid(v.x, v.y))

    outline = getattr(board, "outline", None)
    stats = {"candidates": 0, "added": 0, "skipped_clearance": 0, "skipped_outline": 0}
    for t in tasks:
        nodes = list(getattr(t, "tree_nodes", None) or [])
        if len(nodes) < 2:
            continue
        seen = have.setdefault(t.net, set())
        for (l1, x1, y1), (l2, x2, y2) in zip(nodes, nodes[1:]):
            if l1 == l2 or (x2, y2) in seen:
                continue
            stats["candidates"] += 1
            xy = sfield.grid_to_xy(x2, y2)
            pt = Point(float(xy[0]), float(xy[1]))
            if outline is not None and not outline.is_empty:
                try:
                    exterior = outline.exterior
                except AttributeError:  # MultiPolygon
                    exterior = outline.boundary
                if not outline.covers(pt) or exterior.distance(pt) < half + edge_req + 0.1:
                    stats["skipped_outline"] += 1
                    continue
            ok = True
            for li in range(nl):
                if trees.get(li) is not None and not TierContext._terminal_fits(
                        None, t.net, pt, half, max_req, by_l.get(li) or [], trees[li], rules):
                    ok = False
                    break
            if ok:
                for h_net, h_geom in holes:
                    if h_net != t.net and pt.distance(h_geom) + 0.05 < hole_hole + drill_r:
                        ok = False
                        break
            if not ok:
                stats["skipped_clearance"] += 1
                continue
            t.vias.append(ViaInst(net=t.net, x=float(xy[0]), y=float(xy[1]), diameter=via_d,
                                  drill=float(rules.via_drill_default), start_layer=0,
                                  end_layer=nl - 1, padstack=rules.via_padstack_default,
                                  source_tag=BORROWED_VIA_TAG))
            seen.add((x2, y2))
            stats["added"] += 1
    return stats
