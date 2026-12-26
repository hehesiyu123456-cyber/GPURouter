"""Electrical & Geometric Constraints System ("粗细有讲究").

Computes target trace widths, neck-down limits, clearance overrides, and
minimum parallel via counts from electrical specs (IPC-2221 / IPC-2152
conservative thermal derating, DC voltage-drop resistance, and microstrip /
stripline characteristic impedance).

All formulas are clean-room standard physics / IPC public equations.
"""
from __future__ import annotations

import os

import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .ir import BoardIR, LayerSpec


COPPER_RHO_OHM_M = 1.724e-8     # Copper resistivity at 20 C (Ohm * m)
COPPER_TEMPCO = 0.00393         # 1 / K
MIL_TO_M = 2.54e-5

# --- Role taxonomy -----------------------------------------------------------
# Roles whose copper must be treated as a power conductor (wide trace + parallel
# via array).  `switch_node` is a DC-DC inductor chopping node: electrically a
# power conductor, geometrically a "keep it short, keep it on one layer" net.
POWER_LIKE_ROLES = frozenset({"power", "ground", "switch_node"})
# S4 SI taxonomy: tier 1 = high-speed/RF, tier 2 = power/chopper,
# tier 3 = ordinary digital, tier 4 = low-speed / space-constrained fanout.
HIGH_SPEED_TOKENS = (
    "DDR", "PCIE", "USB", "HDMI", "MIPI", "LVDS", "SATA", "ETHERNET", "ETH",
    "RF", "ANT", "CLK", "CLOCK", "DP", "DM", "HS_", "高速",
)
LOW_SPEED_TOKENS = ("GPIO", "LED", "KEY", "BUTTON", "SWITCH_")
CROSSTALK_ROLES = frozenset({"clock", "diff_pair", "switch_node", "analog_sensitive", "high_speed"})
# Roles routed like ordinary signals (no power width floor).
SIGNAL_LIKE_ROLES = frozenset({"signal", "diff_pair", "clock", "analog", "analog_sensitive"})
KNOWN_ROLES = POWER_LIKE_ROLES | SIGNAL_LIKE_ROLES
# Default negotiation priority (0..100) used when a customer table assigns a role.
ROLE_PRIORITY = {
    "signal": 50,
    "analog": 70,
    "analog_sensitive": 72,
    "power": 80,
    "switch_node": 88,
    "ground": 85,
    "diff_pair": 90,
    "clock": 92,
}


def normalize_role(role: str) -> str:
    """Return the canonical lowercase role token (unknown roles pass through).

    Args:
        role: Raw role token from a customer table / JSON override.

    Returns:
        Lowercased, whitespace-stripped token; ``"signal"`` when empty.
    """
    token = str(role or "").strip().lower()
    return token or "signal"


def is_power_like(role: str) -> bool:
    """True when the role must be sized as a power conductor."""
    return normalize_role(role) in POWER_LIKE_ROLES


def _norm_net_key(name: str) -> str:
    """Case/separator-insensitive key used for differential partner lookup."""
    # Keep '+'/'-' so differential rails such as OUT_UD+/OUT_UD- stay distinct.
    return re.sub(r"[^A-Z0-9+-]", "", str(name or "").upper())


#: Only nets carrying a known high-speed/differential token may be paired.
#: Without this gate, power rails like OUT_UD+/OUT_UD- become Tier-1 diff pairs
#: and the point-to-point routing rule strands dozens of legitimate connections.
DIFF_NAME_TOKENS = (
    "USB", "MIPI", "CSI", "DSI", "HDMI", "EDP", "LVDS", "SPDIF",
    "PCIE", "SATA", "SSRX", "SSTX", "SERDES", "DP", "DM",
)


def _classic_diff_partner(net_name: str, net_upper_map: Dict[str, str]) -> str:
    """The original strict ``*_P/_N``, ``*_DP/_DM``, ``+/-`` suffix rule."""
    up = str(net_name or "").upper()
    for suf_a, suf_b in (("_DP", "_DM"), ("_DM", "_DP"), ("_P", "_N"),
                         ("_N", "_P"), ("+", "-"), ("-", "+")):
        if up.endswith(suf_a):
            cand = up[: -len(suf_a)] + suf_b
            if cand in net_upper_map:
                return net_upper_map[cand]
    return ""


def infer_diff_partner(net_name: str, net_upper_map: Dict[str, str]) -> str:
    """Find the differential mate of ``net_name`` among board nets.

    Real boards use far more than ``*_P`` / ``*_N``: ``EDP_TX_D0P``,
    ``MIPI_CSI_DP0``, ``HDMI_TX0P_PORT``, ``USB3_HOST_SSRXP`` etc. A candidate
    is accepted only when the flipped name actually exists on the board, so
    incidental letters (``RST_N``, ``PA_18``) cannot create phantom pairs.
    """
    up = str(net_name or "").upper()
    if not up or not any(tok in up for tok in DIFF_NAME_TOKENS):
        return ""
    wanted = _norm_net_key(up)
    norm_map: Dict[str, str] = {}
    for key, actual in net_upper_map.items():
        nk = _norm_net_key(key)
        if nk:
            norm_map[nk] = actual
    if not wanted or wanted not in norm_map:
        return ""

    candidates: List[str] = []
    for suf_a, suf_b in (("DP", "DM"), ("DM", "DP"), ("DN", "DP"),
                         ("_P", "_N"), ("_N", "_P"), ("+", "-"), ("-", "+")):
        if up.endswith(suf_a):
            candidates.append(up[: -len(suf_a)] + suf_b)
    # Embedded flips (DP0/DN0, TX0P_PORT/TX0N_PORT, ...).
    for idx, ch in enumerate(wanted):
        if ch in ("P", "N"):
            candidates.append(wanted[:idx] + ("N" if ch == "P" else "P") + wanted[idx + 1:])
    for cand in candidates:
        key = _norm_net_key(cand)
        if key and key != wanted and key in norm_map:
            return norm_map[key]
    return ""


def ipc2221_width_mil(
    current_amp: float,
    temp_rise_c: float = 10.0,
    copper_oz: float = 1.0,
    is_internal: bool = False,
) -> float:
    """Minimum trace width (mil) per IPC-2221B current-carrying equation.

    I = k * (dT ^ 0.44) * (Area_mil2 ^ 0.725)
    External k = 0.048, Internal k = 0.024.
    """
    if current_amp <= 0.0:
        return 0.0
    dt = max(1.0, temp_rise_c)
    k = 0.024 if is_internal else 0.048
    area_mil2 = (current_amp / (k * (dt ** 0.44))) ** (1.0 / 0.725)
    thickness_mil = max(0.1, copper_oz * 1.378)
    return area_mil2 / thickness_mil


def voltage_drop_width_mil(
    current_amp: float,
    est_length_mil: float,
    max_drop_v: float,
    copper_oz: float = 1.0,
    ambient_c: float = 45.0,
) -> float:
    """Minimum trace width (mil) to keep DC IR drop <= max_drop_v."""
    if current_amp <= 0.0 or est_length_mil <= 0.0 or max_drop_v <= 0.0:
        return 0.0
    max_r = max_drop_v / current_amp
    rho_t = COPPER_RHO_OHM_M * (1.0 + COPPER_TEMPCO * (ambient_c - 20.0))
    thickness_m = max(0.1, copper_oz * 1.378) * MIL_TO_M
    length_m = est_length_mil * MIL_TO_M
    width_m = (rho_t * length_m) / (max_r * thickness_m)
    return width_m / MIL_TO_M


def microstrip_width_for_z0(
    target_z0_ohm: float,
    dielectric_mil: float = 4.5,
    er: float = 4.4,
    copper_oz: float = 1.0,
) -> float:
    """Solve outer-layer microstrip width (mil) for target Z0 via IPC-2141 / Hammerstad."""
    t = copper_oz * 1.378
    h = max(1.0, dielectric_mil)
    lo, hi = 2.0, 200.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        z = (87.0 / math.sqrt(er + 1.41)) * math.log((5.98 * h) / (0.8 * mid + t))
        if z > target_z0_ohm:
            lo = mid  # wider trace -> lower Z0
        else:
            hi = mid
    return 0.5 * (lo + hi)


def single_via_current_amp(
    drill_mil: float = 12.0,
    plating_mil: float = 0.8,
    temp_rise_c: float = 10.0,
) -> float:
    """Conservative single barrel current capacity (IPC-2221 internal k=0.024)."""
    mean_d = max(1.0, drill_mil - plating_mil)
    barrel_area_mil2 = math.pi * mean_d * plating_mil
    return 0.024 * (max(1.0, temp_rise_c) ** 0.44) * (barrel_area_mil2 ** 0.725)


def infer_reference_plane(board: BoardIR, net_role: str) -> Tuple[int, float]:
    """Pick the best contiguous plane layer and estimate split-gap penalty.

    Returns ``(layer_index, penalty)``. Larger coverage and fewer disjoint
    pours of the same net on one layer both improve the score.
    """
    if not board.pour_regions:
        return -1, 0.0
    if net_role in ("high_speed", "diff_pair", "clock", "ground"):
        plane_tokens = ("GND", "AGND", "DGND", "PGND")
    elif net_role == "power":
        plane_tokens = ("VCC", "VDD", "3V3", "5V", "12V", "1V8")
    else:
        plane_tokens = (net_role.upper()[:3],)
    candidates = [p for p in board.pour_regions if any(tok in p.net.upper() for tok in plane_tokens)]
    if not candidates:
        return -1, 0.0
    best_layer = -1
    best_score = -1.0
    for layer in range(board.num_layers):
        on_layer = [p for p in candidates if p.layer == layer]
        if not on_layer:
            continue
        coverage = sum(p.coverage_ratio for p in on_layer)
        score = min(1.0, coverage) / (1.0 + 0.35 * max(0, len(on_layer) - 1))
        if score > best_score:
            best_score, best_layer = score, layer
    if best_layer < 0:
        return -1, 0.0
    gaps = max(0, sum(1 for p in candidates if p.layer == best_layer) - 1)
    penalty = 0.0 if best_score >= 0.35 else (6.0 + 8.0 * gaps)
    return best_layer, penalty


@dataclass
class NetConstraint:
    """Per-net electrical + geometric routing constraint."""
    net: str
    role: str = "signal"                  # 'signal' | 'power' | 'ground' | 'diff_pair' | 'clock' | 'analog' | 'switch_node' | 'analog_sensitive'
    priority: int = 50                    # Higher routes / negotiates with stronger weight (0..100)
    min_width_mil: float = 0.0
    target_width_mil: float = 0.0
    neck_width_mil: float = 0.0           # Allowed local neck-down near fine-pitch pads
    max_neck_length_mil: float = 45.0
    clearance_mil: float = 0.0
    current_rms_a: float = 0.0
    current_peak_a: float = 0.0
    max_temp_rise_c: float = 10.0
    max_voltage_drop_v: float = 0.0
    target_z0_ohm: float = 0.0
    diff_partner: str = ""
    diff_gap_mil: float = 0.0
    length_group: str = ""
    length_tol_mil: float = 5.0
    max_length_mil: float = 0.0
    min_parallel_vias: int = 1
    preferred_layers: Tuple[int, ...] = ()
    pour_instead_of_route: bool = False
    # --- S3-2 dual-mode customer constraint extensions (defaults keep old behavior) ---
    forbid_via_layer_change: bool = False   # switch_node: never punch a via to change layer
    extra_clearance_mil: float = 0.0        # extra spacing added on top of the rule clearance
    repel_from_roles: Tuple[str, ...] = ()  # analog_sensitive: roles this net must stay away from
    repel_distance_mil: float = 0.0         # minimum keep-out distance to those roles (mil)
    use_plane_via: bool = False             # allow pad-adjacent via straight into an inner plane
    max_skew_mil: float = 0.0               # intra-pair length matching tolerance (mil)
    note: str = ""                          # free-form engineering note carried from the customer table
    # --- S4 SI classification & audit fields ---
    si_tier: int = 3                        # 1 high-speed/RF .. 4 low-speed/dense
    reference_plane_layer: int = -1         # nearest contiguous GND/power plane layer
    split_crossing_penalty: float = 0.0     # extra cost for crossing a split reference plane
    crosstalk_3w_mil: float = 0.0           # preferred centre spacing for sensitive nets
    layer_width_mil: Dict[int, float] = field(default_factory=dict)  # per-layer Z0-controlled width

    @property
    def effective_clearance_mil(self) -> float:
        """Rule clearance plus the customer-requested extra clearance (mil).

        The engine / DRC side should read this instead of ``clearance_mil`` so the
        extra spacing is applied exactly once (never accumulated across compiles).
        """
        return float(self.clearance_mil) + float(self.extra_clearance_mil)

    @property
    def is_power_like(self) -> bool:
        """True when the role is sized as a power conductor."""
        return is_power_like(self.role)


@dataclass
class LayerPreference:
    """Per-layer directional preference ('H', 'V', or 'ANY') and penalty multiplier."""
    layer: int
    direction: str = "ANY"                # 'H' | 'V' | 'ANY'
    wrong_way_penalty: float = 1.35       # >= 1.0 cost multiplier


@dataclass
class ConstraintsSet:
    """Compiled constraint table for a BoardIR."""
    per_net: Dict[str, NetConstraint] = field(default_factory=dict)
    layer_prefs: Dict[int, LayerPreference] = field(default_factory=dict)
    pour_width_threshold_mil: float = 80.0
    source: str = "board_defaults"                     # provenance tag, e.g. 'customer:xxx.csv'
    warnings: List[str] = field(default_factory=list)  # non-fatal load / match diagnostics
    net_width_mil: Dict[str, float] = field(default_factory=dict)  # explicit adaptive/IPC-2152 target widths

    @classmethod
    def from_board_defaults(cls, board: BoardIR, infer_power_names: bool = True) -> "ConstraintsSet":
        cs = cls()
        for l in board.layers:
            pref = "ANY"
            if board.num_layers >= 4:
                pref = "H" if (l.index % 2 == 0) else "V"
            cs.layer_prefs[l.index] = LayerPreference(l.index, direction=pref, wrong_way_penalty=1.25)

        power_tokens = ("VCC", "VDD", "VBUS", "3V3", "5V", "1V8", "0V9", "12V", "24V", "AVDD", "PVDD", "+5V", "+3V3")
        net_upper_map = {n.upper(): n for n in board.nets if n}
        for net_name in board.nets:
            if not net_name:
                continue
            up = net_name.upper()
            role = "signal"
            w = board.rules.track_width_default
            prio = 50
            partner = infer_diff_partner(net_name, net_upper_map)
            # Embedded P/N names still need length matching, but promoting them
            # to Tier-1 would switch on the point-to-point routing rule and can
            # strand dozens of otherwise legal connections on dense boards.
            classic_partner = _classic_diff_partner(net_name, net_upper_map)
            if up in ("GND", "AGND", "DGND", "PGND"):
                role = "ground"
                w = board.rules.power_width_default
                prio = 85
            elif classic_partner:
                role = "diff_pair"
                prio = 90
            elif infer_power_names and any(tok in up for tok in power_tokens):
                role = "power"
                w = board.rules.power_width_default
                prio = 80

            # S4 signal grading: tokens drive topology, corner shape and SI audits.
            # Precedence matters: a power rail whose name merely contains a
            # high-speed token (VCC1V8_DDR) or a +/- suffix (MIPI_DSI_VCC_LED+)
            # must stay Tier-2 power, otherwise it gets fly-by topology, a
            # bogus differential partner and T-Stub / skew audits it cannot obey.
            tier = 3
            is_power = role in ("power", "ground") or (
                infer_power_names and any(tok in up for tok in power_tokens))
            if role == "switch_node" or any(tok in up for tok in ("SW_", "LX_", "_SW", "_LX")):
                role = "switch_node"
                tier = 2
            elif is_power:
                if role not in ("power", "ground"):
                    role = "power"
                partner = ""
                w = board.rules.power_width_default
                prio = 85 if role == "ground" else 80
                tier = 2
            elif classic_partner:
                role = "diff_pair"
                tier = 1
            elif any(tok in up for tok in HIGH_SPEED_TOKENS):
                role = "high_speed"
                tier = 1
            elif any(tok in up for tok in LOW_SPEED_TOKENS):
                role = "gpio"
                tier = 4
            elif role == "signal":
                tier = 3
            if partner and classic_partner and tier == 1:
                target_z0 = 90.0 if ("USB" in up or "MIPI" in up) else 100.0
            elif tier == 1:
                target_z0 = 50.0
            else:
                target_z0 = 0.0
            if tier == 1:
                prio = max(prio, 92)
            cs.per_net[net_name] = NetConstraint(
                net=net_name,
                role=role,
                priority=prio,
                min_width_mil=board.rules.track_width_min,
                target_width_mil=w,
                neck_width_mil=max(board.rules.track_width_min, min(w, 8.0)),
                clearance_mil=board.rules.clearance_track_track,
                diff_partner=partner,
                si_tier=tier,
                target_z0_ohm=target_z0,
                max_skew_mil=5.0 if tier == 1 and partner else 0.0,
                crosstalk_3w_mil=3.0 * w if tier in (1, 2) or role in ("analog_sensitive", "clock") else 0.0,
            )
        return cs

    def apply_json_overrides(self, path: str, board: BoardIR) -> None:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        for net_name, cfg in data.get("nets", {}).items():
            nc = self.per_net.setdefault(net_name, NetConstraint(net=net_name))
            for k, v in cfg.items():
                if hasattr(nc, k):
                    setattr(nc, k, tuple(v) if isinstance(v, list) else v)
        self.compile_electrical(board)

    def compile_electrical(self, board: BoardIR) -> None:
        """Resolve currents, voltage drops, and impedances into concrete trace widths & via counts."""
        min_cu_oz = min((l.copper_oz for l in board.layers), default=1.0)
        via_cap = single_via_current_amp(board.rules.via_drill_default, temp_rise_c=10.0)
        est_diag = 0.5 * (board.width_mil + board.height_mil)

        for nc in self.per_net.values():
            nc.role = normalize_role(nc.role)
            w_req = nc.target_width_mil or board.rules.track_width_default
            # Power-like roles (incl. `switch_node`) always get at least the board's
            # power width, even when the customer table carries no current spec.
            if is_power_like(nc.role):
                w_req = max(w_req, board.rules.power_width_default)
            if nc.min_width_mil > 0.0:
                w_req = max(w_req, nc.min_width_mil)
            if nc.current_rms_a > 0.0:
                w_ipc = ipc2221_width_mil(
                    nc.current_rms_a,
                    temp_rise_c=nc.max_temp_rise_c,
                    copper_oz=min_cu_oz,
                    is_internal=(board.num_layers > 2),
                )
                w_req = max(w_req, w_ipc)
                nc.min_parallel_vias = max(nc.min_parallel_vias, int(math.ceil(nc.current_rms_a / max(0.2, via_cap))))
            if nc.max_voltage_drop_v > 0.0 and nc.current_rms_a > 0.0:
                l_est = nc.max_length_mil if nc.max_length_mil > 0 else est_diag
                w_ir = voltage_drop_width_mil(nc.current_rms_a, l_est, nc.max_voltage_drop_v, copper_oz=min_cu_oz)
                w_req = max(w_req, w_ir)
            if nc.target_z0_ohm > 0.0 and board.layers:
                top = board.layers[0]
                w_req = microstrip_width_for_z0(nc.target_z0_ohm, top.dielectric_mil, top.er, top.copper_oz)
                for layer in board.layers:
                    nc.layer_width_mil[layer.index] = microstrip_width_for_z0(
                        nc.target_z0_ohm, layer.dielectric_mil, layer.er, layer.copper_oz
                    )

            if w_req >= self.pour_width_threshold_mil:
                nc.pour_instead_of_route = True
            nc.target_width_mil = round(max(board.rules.track_width_min, w_req), 2)
            if nc.neck_width_mil <= 0.0:
                nc.neck_width_mil = max(board.rules.track_width_min, min(nc.target_width_mil, 8.0))
            else:
                nc.neck_width_mil = round(min(nc.neck_width_mil, nc.target_width_mil), 2)
            if nc.clearance_mil <= 0.0:
                nc.clearance_mil = board.rules.clearance_track_track
            nc.extra_clearance_mil = max(0.0, float(nc.extra_clearance_mil))
            nc.repel_from_roles = tuple(str(r).strip().lower() for r in (nc.repel_from_roles or ()) if str(r).strip())
            nc.repel_distance_mil = max(0.0, float(nc.repel_distance_mil))
            nc.max_skew_mil = max(0.0, float(nc.max_skew_mil))
            nc.forbid_via_layer_change = bool(nc.forbid_via_layer_change)
            nc.use_plane_via = bool(nc.use_plane_via)
            if nc.si_tier in (1, 2) and nc.reference_plane_layer < 0:
                ref, penalty = infer_reference_plane(board, nc.role)
                nc.reference_plane_layer = ref
                nc.split_crossing_penalty = penalty
            # 3W crosstalk spacing must track the FINAL width.  The first pass
            # seeds it from `track_width_default`, but impedance / IPC sizing
            # then rewrites `target_width_mil` (M1 diff pairs end up at 4.0 mil
            # from a 10.0 mil seed), which left 3W at 30 mil — 7.5x the real
            # width — and over-constrained every high-speed net.  Recompute
            # unless a customer value (from CSV/JSON) differs from the seed.
            _auto_3w = 3.0 * max(1.0, float(board.rules.track_width_default))
            if nc.si_tier == 1 or nc.role in CROSSTALK_ROLES:
                if nc.crosstalk_3w_mil <= 0.0 or abs(nc.crosstalk_3w_mil - _auto_3w) < 1e-6:
                    nc.crosstalk_3w_mil = 3.0 * max(1.0, nc.target_width_mil)
            if nc.si_tier == 1 and not nc.repel_from_roles:
                nc.repel_from_roles = ("power", "switch_node", "clock", "diff_pair")
            # A differential pair must never be told to avoid the `diff_pair`
            # role: that expands to its own mate plus EVERY other pair on the
            # board.  On M1 (13 pairs after `infer_diff_partner` started
            # recognising CSI/HDMI/USB3 naming) the resulting 3W repulsion
            # fragmented the routing space, most tasks failed their first
            # ROI attempt and fell back to `full_board_roi=True`, turning a
            # ~3-minute board into a 20-minute-plus stall.
            if normalize_role(nc.role) == "diff_pair":
                nc.repel_from_roles = tuple(
                    r for r in nc.repel_from_roles if normalize_role(r) != "diff_pair"
                )
            if (nc.si_tier == 1 or nc.role in CROSSTALK_ROLES) and nc.repel_distance_mil <= 0.0:
                nc.repel_distance_mil = nc.crosstalk_3w_mil

    def apply_ipc_widths(
        self,
        board: BoardIR,
        copper_oz: float = 1.0,
        temp_rise_c: float = 10.0,
        per_net_widths_mil: Optional[Dict[str, float]] = None,
        max_safe_width: float = 65.0,
        width_relax: Optional[Dict[str, float]] = None,
    ) -> Dict[str, object]:
        """Populate per-net IPC-2152 trace widths into ``self.per_net`` & ``self.net_width_mil``.

        Safe clamping keeps every target width inside ``[track_width_min, max_safe_width]``
        while preserving tighter customer ``min_width_mil`` floors and keeping
        ``neck_width_mil <= target_width_mil`` for BGA/fine-pitch neck-down.

        ``width_relax`` (Wave 6 opt-in) carries per-net target width ceilings in
        mil produced by the adaptive IPC relaxation loop; it never lowers a
        customer ``min_width_mil`` floor or the board's manufacturing minimum.
        """
        from ..rules.ipc_width import compute_electrical_rules, extract_widened_nets_sample

        # Wave 5 surgical guard: fine-pitch 4L boards with dense fixed pre-routed
        # copper (e.g. M6, 454 fixed tracks) can lose ~2.8pp completion when
        # IPC-2152 widens nets beyond the available fine-pitch channels.  Allow
        # an explicit opt-out pin list without changing any other board's result.
        _skip = os.environ.get("GPUROUTER_IPC_WIDTH_SKIP_BOARDS", "") or ""
        if str(board.name or "") in {x.strip() for x in _skip.split(",") if x.strip()}:
            return {"skipped": True, "board": board.name, "nets_updated": 0}

        oz = max(0.5, min(4.0, float(copper_oz or 1.0)))
        dt = max(5.0, min(60.0, float(temp_rise_c or 10.0)))
        lo = max(float(board.rules.track_width_min), 1.0)
        hi = max(lo, float(max_safe_width))

        ipc = compute_electrical_rules(board, copper_oz=oz, temp_rise_c=dt)
        net_rules = ipc.get("net_rules") or {}
        explicit_map: Dict[str, float] = {}
        for k, v in (per_net_widths_mil or {}).items():
            if not isinstance(k, str) or isinstance(v, bool):
                continue
            try:
                num = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(num) and num > 0.0:
                explicit_map[k] = num

        relax_cap: Dict[str, float] = {}
        for k, v in (width_relax or {}).items():
            if not isinstance(k, str) or isinstance(v, bool):
                continue
            try:
                num = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(num) and num > 0.0:
                relax_cap[k] = num

        applied_widths: Dict[str, float] = {}
        updated_nets = 0
        for net_name in sorted(set(self.per_net.keys()) | set(net_rules.keys()) | set(explicit_map.keys())):
            if not net_name:
                continue
            nc = self.per_net.get(net_name)
            if nc is None:
                nc = NetConstraint(net=net_name, min_width_mil=lo, clearance_mil=board.rules.clearance_track_track)
                self.per_net[net_name] = nc
            rule = net_rules.get(net_name) or {}
            raw_w = explicit_map.get(net_name)
            if raw_w is None:
                raw_w = rule.get("width_mil")
            if raw_w is None or float(raw_w) <= 0.0:
                continue
            floor = max(lo, float(nc.min_width_mil or 0.0))
            effective_hi = min(hi, relax_cap[net_name]) if net_name in relax_cap else hi
            w_clamped = round(min(max(float(raw_w), floor), max(floor, effective_hi)), 2)
            prev_w = float(nc.target_width_mil or 0.0)
            nc.target_width_mil = w_clamped
            if nc.neck_width_mil <= 0.0 or nc.neck_width_mil > w_clamped:
                nc.neck_width_mil = round(max(lo, min(w_clamped, 8.0)), 2)
            rule_clr = rule.get("clearance_mil")
            if rule_clr is not None and float(rule_clr) > 0.0:
                nc.clearance_mil = round(max(float(nc.clearance_mil or 0.0), float(rule_clr)), 2)
            if nc.si_tier == 1 or nc.role in CROSSTALK_ROLES:
                nc.crosstalk_3w_mil = round(3.0 * max(1.0, w_clamped), 2)
                if nc.repel_distance_mil > 0.0:
                    nc.repel_distance_mil = nc.crosstalk_3w_mil
            if abs(w_clamped - prev_w) >= 0.01:
                updated_nets += 1
            # Wave 6 adaptive relaxation caps the routing-time true width as
            # well as the electrical target: on fine-pitch boards the true
            # width (``net_width_mil``) is what blocks escape channels.
            applied_widths[net_name] = round(min(w_clamped, max(floor, effective_hi)), 2)

        self.net_width_mil = applied_widths
        tier_counts = {k: int((v or {}).get("count", 0)) for k, v in (ipc.get("tiers") or {}).items()}
        tier_widths = {k: float((v or {}).get("width_mil", 0.0)) for k, v in (ipc.get("tiers") or {}).items()}
        widened_sample = extract_widened_nets_sample(net_rules, applied_widths, limit=8)
        return {
            "enabled": True,
            "copper_oz": oz,
            "temp_rise_c": dt,
            "max_safe_width_mil": round(hi, 2),
            "nets_total": len(applied_widths),
            "nets_updated": updated_nets,
            "explicit_overrides": len(explicit_map),
            "width_relax_nets": dict(relax_cap),
            "tier_counts": tier_counts,
            "tier_widths_mil": tier_widths,
            "widened_nets_sample": widened_sample,
            "neckdown_count": 0,
            "neckdown_segments": 0,
            "hdi_preserved": bool(ipc.get("hdi_preserved", False)),
            "summary_zh": str(ipc.get("summary_zh", "")),
        }

    def nets_with_role(self, role: str) -> List[str]:
        """Return every net name whose normalized role equals ``role``."""
        token = normalize_role(role)
        return [name for name, nc in self.per_net.items() if normalize_role(nc.role) == token]

    def repel_pairs(self) -> List[Tuple[str, str, float]]:
        """Expand ``repel_from_roles`` into concrete (net, other_net, distance_mil) triples.

        The engine / cost-field side can consume this directly to build the
        repulsion field without re-implementing role expansion.

        Returns:
            List of ``(sensitive_net, repel_target_net, min_distance_mil)`` tuples.
        """
        by_role: Dict[str, List[str]] = {}
        for name, nc in self.per_net.items():
            by_role.setdefault(normalize_role(nc.role), []).append(name)
        out: List[Tuple[str, str, float]] = []
        for name, nc in self.per_net.items():
            dist = float(nc.repel_distance_mil)
            if dist <= 0.0 or not nc.repel_from_roles:
                continue
            for role in nc.repel_from_roles:
                for other in by_role.get(normalize_role(role), ()):
                    if other == name:
                        continue
                    # A differential pair must run COUPLED to its mate, never
                    # repel it. Tier-1 nets default to repel_from_roles that
                    # includes "diff_pair", so without this the two halves of a
                    # pair push each other apart and can neither couple nor meet
                    # the skew target.
                    if nc.diff_partner and other == nc.diff_partner:
                        continue
                    out.append((name, other, dist))
        return out

