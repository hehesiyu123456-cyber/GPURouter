"""IPC-2152 Auto Trace-Width & Electrical Rule Engine (pure Python, zero GPU).

Features:
- Semantic net classifier: ``power``, ``diff_pair``, ``clock``, ``signal``.
- IPC-2152 conservative current-to-width interpolation for ``1oz`` (35 um) and
  ``2oz`` (70 um) copper, external vs internal layers, ``dT = 10C / 20C``.
- Standard controlled impedance recommendations (50 ohm SE, 90 ohm USB diff,
  100 ohm diff pair) for 2L / 4L / 6L / 8L FR-4 stackups.
- Human-readable Chinese explanations (``reason_zh``) plus ``rule_overrides``
  directly compatible with ``gpurouter`` routing config and DFM-Safe floors.

Zero GPU / CUDA / CuPy imports.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ..dfm_rules import detect_hdi_fine_pitch, floor_for, tier_for

# ---------------------------------------------------------------------------
# Semantic net classification
# ---------------------------------------------------------------------------

CLASS_PRIORITY: Dict[str, int] = {
    "clock": 92,
    "diff_pair": 90,
    "power": 82,
    "signal": 50,
}

_DIFF_TOKENS = (
    "USB_D+", "USB_D-", "USBD+", "USBD-", "USB_DP", "USB_DM",
    "USBDP", "USBDM", "USB3_", "USB2_", "USB_",
    "HDMI", "MIPI", "CSI", "DSI", "ETH", "LVDS", "PCIE", "SATA",
    "CANH", "CANL", "CAN_H", "CAN_L", "RS485_A", "RS485_B",
    "EDP", "SERDES", "RGMII_RXC", "MDIO",
)

_DIFF_BOUNDARY_RE = re.compile(
    r"(?:^|[_\-\./])(DP|DM|DN|D\+|D\-|TXP|TXN|RXP|RXN|TX\d+P|TX\d+N|RX\d+P|RX\d+N|CANH|CANL)(?:$|[_\-\./0-9])",
    re.IGNORECASE,
)

_DIFF_PAIR_SUFFIX_RE = re.compile(r"([_\-](?:P|N)|[+\-])$", re.IGNORECASE)

_POWER_BOUNDARY_RE = re.compile(
    r"(?:^|[_\-\./])("
    r"VCC\w*|VDD\w*|AVDD\w*|DVDD\w*|PVDD\w*|VBUS\w*|VBAT\w*|"
    r"VIN\w*|VOUT\w*|VREF\w*|VPP\w*|VTT\w*|VSYS\w*|"
    r"AGND\w*|DGND\w*|PGND\w*|SGND\w*|EGND\w*|GND\w*|"
    r"3V3\w*|3V\d*|5V\w*|12V\w*|24V\w*|48V\w*|1V8\w*|1V5\w*|1V2\w*|1V0\w*|0V9\w*"
    r")(?:$|[_\-\./])",
    re.IGNORECASE,
)

_CLOCK_BOUNDARY_RE = re.compile(
    r"(?:^|[_\-\./])("
    r"\w*SCLK\w*|\w*MCLK\w*|\w*BCLK\w*|\w*PCLK\w*|\w*LRCK\w*|"
    r"\w*REFCLK\w*|\w*CLK\w*|\w*XTAL\w*|\w*OSC\w*"
    r")(?:$|[_\-\./])",
    re.IGNORECASE,
)

_GROUND_RE = re.compile(r"(?:^|[_\-\./])(A?D?P?S?E?GND\w*)(?:$|[_\-\./])", re.IGNORECASE)


def _norm_partner_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9+-]", "", str(name or "").upper())


def _has_diff_partner(net_name: str, all_upper: Mapping[str, str]) -> bool:
    up = str(net_name or "").upper()
    if not up or not all_upper:
        return False
    # Exclude obvious power/control rails from accidental +/- pairing.
    if up in ("VCC", "VDD", "GND", "AGND", "DGND", "PGND", "RESET_N", "RST_N", "EN_N", "CS_N", "WE_N", "OE_N"):
        return False
    for suf_a, suf_b in (("_P", "_N"), ("_N", "_P"), ("_DP", "_DM"), ("_DM", "_DP"),
                         ("_DP", "_DN"), ("_DN", "_DP"), ("+", "-"), ("-", "+")):
        if up.endswith(suf_a):
            cand = up[: -len(suf_a)] + suf_b
            if cand in all_upper and cand != up:
                return True
    return False


def classify_net_role(
    net_name: str,
    existing_role: str = "",
    peer_nets: Optional[Iterable[str]] = None,
) -> Tuple[str, str]:
    """Classify a net into ``power`` / ``diff_pair`` / ``clock`` / ``signal``.

    Returns ``(role, reason_zh)``.
    """
    raw = str(net_name or "").strip()
    up = raw.upper()
    hint = str(existing_role or "").strip().lower()
    if hint in ("diff_pair", "diff"):
        return "diff_pair", f"约束标注为差分对（{raw}）"
    if hint in ("clock", "clk"):
        return "clock", f"约束标注为时钟信号（{raw}）"
    if hint in ("power", "ground", "switch_node"):
        return "power", f"约束标注为电源/地网络（{raw}）"

    # Differential pairs first so USB_D+/USB_D-/CANH/CANL/ETH are never misread.
    if any(tok in up for tok in _DIFF_TOKENS):
        # Guard against pure power rails named e.g. VDD_USB or USB_5V / USB_GND.
        if _POWER_BOUNDARY_RE.search(up) and not _DIFF_BOUNDARY_RE.search(up) and not (
            "D+" in up or "D-" in up or "TXP" in up or "TXN" in up or "RXP" in up or "RXN" in up
            or up.endswith("_P") or up.endswith("_N")
        ):
            pass
        else:
            return "diff_pair", f"命中差分/高速关键词（{raw}），建议按受控阻抗与等长成对布线"

    if _DIFF_BOUNDARY_RE.search(up) and not _GROUND_RE.search(up):
        # Avoid pairing power names like 3V3_DP when unrelated; still match DP/DM/CANH/CANL.
        if any(k in up for k in ("CANH", "CANL", "TXP", "TXN", "RXP", "RXN", "USB")):
            return "diff_pair", f"命中差分端口命名（{raw}），建议按差分对间距控制"

    if peer_nets is not None:
        upper_map = {str(n).upper(): str(n) for n in peer_nets if n}
        if _has_diff_partner(raw, upper_map):
            if _DIFF_PAIR_SUFFIX_RE.search(raw) and not _POWER_BOUNDARY_RE.search(up):
                return "diff_pair", f"检测到成对差分命名 {raw}，建议等宽等距伴随走线"

    if _CLOCK_BOUNDARY_RE.search(up):
        return "clock", f"命中时钟关键词（{raw}），建议加宽隔离间距并减少过孔"

    if _POWER_BOUNDARY_RE.search(up):
        if _GROUND_RE.search(up):
            return "power", f"命中地网络关键词（{raw}），建议按载流与回流需求加宽"
        return "power", f"命中电源网络关键词（{raw}），按 IPC-2152 载流曲线自动加宽"

    return "signal", "普通信号网络，按板厂工艺与默认信号线宽布线"


# ---------------------------------------------------------------------------
# IPC-2152 conservative current-to-width interpolation
# ---------------------------------------------------------------------------

# Trace widths in mils from IPC-2152 conservative chart breakpoints.
# Key: (copper_oz, is_internal, temp_rise_c) -> list of (current_A, width_mil).
_IPC2152_TABLES: Dict[Tuple[float, bool, float], List[Tuple[float, float]]] = {
    # 1 oz (35 um) copper, external layer, dT = 10 C
    (1.0, False, 10.0): [
        (0.25, 4.0), (0.5, 6.0), (1.0, 12.0), (1.5, 22.0), (2.0, 34.0),
        (3.0, 60.0), (4.0, 92.0), (5.0, 128.0), (6.0, 166.0), (8.0, 250.0), (10.0, 345.0),
    ],
    # 1 oz (35 um) copper, external layer, dT = 20 C
    (1.0, False, 20.0): [
        (0.25, 3.0), (0.5, 4.5), (1.0, 8.5), (1.5, 14.5), (2.0, 22.0),
        (3.0, 39.0), (4.0, 58.0), (5.0, 80.0), (6.0, 104.0), (8.0, 158.0), (10.0, 220.0),
    ],
    # 1 oz (35 um) copper, internal layer, dT = 10 C (higher thermal resistance)
    (1.0, True, 10.0): [
        (0.25, 6.0), (0.5, 12.0), (1.0, 28.0), (1.5, 48.0), (2.0, 72.0),
        (3.0, 126.0), (4.0, 190.0), (5.0, 260.0), (6.0, 340.0), (8.0, 510.0), (10.0, 700.0),
    ],
    # 1 oz (35 um) copper, internal layer, dT = 20 C
    (1.0, True, 20.0): [
        (0.25, 4.5), (0.5, 8.5), (1.0, 18.0), (1.5, 31.0), (2.0, 46.0),
        (3.0, 80.0), (4.0, 120.0), (5.0, 165.0), (6.0, 214.0), (8.0, 322.0), (10.0, 445.0),
    ],
    # 2 oz (70 um) copper, external layer, dT = 10 C
    (2.0, False, 10.0): [
        (0.25, 3.0), (0.5, 4.0), (1.0, 6.5), (1.5, 11.5), (2.0, 17.5),
        (3.0, 31.0), (4.0, 47.0), (5.0, 65.0), (6.0, 84.0), (8.0, 128.0), (10.0, 176.0),
    ],
    # 2 oz (70 um) copper, external layer, dT = 20 C
    (2.0, False, 20.0): [
        (0.25, 2.5), (0.5, 3.5), (1.0, 5.0), (1.5, 7.8), (2.0, 11.5),
        (3.0, 20.0), (4.0, 30.0), (5.0, 41.0), (6.0, 54.0), (8.0, 82.0), (10.0, 112.0),
    ],
    # 2 oz (70 um) copper, internal layer, dT = 10 C
    (2.0, True, 10.0): [
        (0.25, 4.0), (0.5, 6.5), (1.0, 15.0), (1.5, 25.0), (2.0, 38.0),
        (3.0, 66.0), (4.0, 99.0), (5.0, 136.0), (6.0, 176.0), (8.0, 265.0), (10.0, 362.0),
    ],
    # 2 oz (70 um) copper, internal layer, dT = 20 C
    (2.0, True, 20.0): [
        (0.25, 3.0), (0.5, 4.8), (1.0, 10.0), (1.5, 16.5), (2.0, 24.5),
        (3.0, 42.0), (4.0, 63.0), (5.0, 86.0), (6.0, 112.0), (8.0, 168.0), (10.0, 232.0),
    ],
}


def _interp_curve(curve: List[Tuple[float, float]], current_amp: float) -> float:
    """Log-log piecewise interpolation (with safe power-law extrapolation)."""
    i_val = max(0.01, float(current_amp))
    if i_val <= curve[0][0]:
        i0, w0 = curve[0]
        i1, w1 = curve[1]
        slope = (math.log(w1) - math.log(w0)) / (math.log(i1) - math.log(i0))
        return max(1.0, w0 * ((i_val / i0) ** slope))
    if i_val >= curve[-1][0]:
        i0, w0 = curve[-2]
        i1, w1 = curve[-1]
        slope = (math.log(w1) - math.log(w0)) / (math.log(i1) - math.log(i0))
        return w1 * ((i_val / i1) ** slope)
    for (i0, w0), (i1, w1) in zip(curve, curve[1:]):
        if i0 <= i_val <= i1:
            t = (math.log(i_val) - math.log(i0)) / (math.log(i1) - math.log(i0))
            return math.exp(math.log(w0) + t * (math.log(w1) - math.log(w0)))
    return curve[-1][1]


def ipc2152_width_mil(
    current_amp: float,
    copper_oz: float = 1.0,
    temp_rise_c: float = 10.0,
    is_internal: bool = False,
) -> float:
    """Interpolate trace width (mil) from IPC-2152 tables.

    Exact lookup curves cover ``copper_oz`` in ``{1.0, 2.0}`` and
    ``temp_rise_c`` in ``{10.0, 20.0}`` for both external and internal layers,
    with smooth interpolation/scaling for intermediate values.
    """
    i_val = float(current_amp)
    if i_val <= 0.0:
        return 0.0
    oz = max(0.5, min(4.0, float(copper_oz or 1.0)))
    dt = max(5.0, min(60.0, float(temp_rise_c or 10.0)))

    # Interpolate between 10C and 20C curves first.
    def _at_oz(oz_key: float) -> float:
        w10 = _interp_curve(_IPC2152_TABLES[(oz_key, bool(is_internal), 10.0)], i_val)
        w20 = _interp_curve(_IPC2152_TABLES[(oz_key, bool(is_internal), 20.0)], i_val)
        if abs(dt - 10.0) < 1e-6:
            return w10
        if abs(dt - 20.0) < 1e-6:
            return w20
        t = (math.log(dt) - math.log(10.0)) / (math.log(20.0) - math.log(10.0))
        return math.exp(math.log(w10) + t * (math.log(w20) - math.log(w10)))

    w_1oz = _at_oz(1.0)
    w_2oz = _at_oz(2.0)
    if abs(oz - 1.0) < 1e-6:
        return round(w_1oz, 2)
    if abs(oz - 2.0) < 1e-6:
        return round(w_2oz, 2)
    t_oz = (math.log(oz) - math.log(1.0)) / (math.log(2.0) - math.log(1.0))
    return round(math.exp(math.log(w_1oz) + t_oz * (math.log(w_2oz) - math.log(w_1oz))), 2)


# ---------------------------------------------------------------------------
# Controlled impedance recommendations (standard FR-4 stackups, mil)
# ---------------------------------------------------------------------------

IMPEDANCE_TABLE: Dict[int, Dict[str, Any]] = {
    2: {
        "single_50_ohm": {"width_mil": 105.0, "spacing_mil": 10.0},
        "usb_90_ohm": {"width_mil": 12.0, "spacing_mil": 6.0},
        "diff_100_ohm": {"width_mil": 9.5, "spacing_mil": 6.0},
        "stackup_note_zh": "2 层 1.6mm FR-4 常规叠层（无紧耦合内参考面，高速线建议尽量缩短或升级 4 层板）",
    },
    4: {
        "single_50_ohm": {"width_mil": 12.6, "spacing_mil": 8.0},
        "usb_90_ohm": {"width_mil": 6.0, "spacing_mil": 6.0},
        "diff_100_ohm": {"width_mil": 4.8, "spacing_mil": 6.0},
        "stackup_note_zh": "4 层标准 FR-4 叠层（参考 7628 约 7.8 mil 介质，1oz 外层铜）",
    },
    6: {
        "single_50_ohm": {"width_mil": 5.8, "spacing_mil": 6.0},
        "usb_90_ohm": {"width_mil": 4.5, "spacing_mil": 5.5},
        "diff_100_ohm": {"width_mil": 4.0, "spacing_mil": 6.0},
        "stackup_note_zh": "6 层常规 FR-4 叠层（约 3.5~4.0 mil 介质，1oz 外层铜）",
    },
    8: {
        "single_50_ohm": {"width_mil": 4.6, "spacing_mil": 5.5},
        "usb_90_ohm": {"width_mil": 3.8, "spacing_mil": 5.0},
        "diff_100_ohm": {"width_mil": 3.5, "spacing_mil": 5.5},
        "stackup_note_zh": "8 层 HDI/多层常规 FR-4 叠层（约 3.0~3.5 mil 介质，1oz 外层铜）",
    },
}


def recommended_impedance_rules(num_layers: int, copper_oz: float = 1.0) -> Dict[str, Any]:
    """Return 50Ω SE / 90Ω USB / 100Ω diff width & spacing recs (mil)."""
    n = int(num_layers or 2)
    key = 2 if n <= 2 else (4 if n <= 4 else (6 if n <= 6 else 8))
    base = IMPEDANCE_TABLE[key]
    # 2oz copper has slightly higher sidewall capacitance -> slightly narrower (~8%)
    scale = 1.0 if float(copper_oz or 1.0) <= 1.25 else 0.92
    return {
        "stackup_class": f"{key}L",
        "single_50_ohm": {
            "width_mil": round(base["single_50_ohm"]["width_mil"] * scale, 2),
            "spacing_mil": round(base["single_50_ohm"]["spacing_mil"], 2),
        },
        "usb_90_ohm": {
            "width_mil": round(base["usb_90_ohm"]["width_mil"] * scale, 2),
            "spacing_mil": round(base["usb_90_ohm"]["spacing_mil"], 2),
        },
        "diff_100_ohm": {
            "width_mil": round(base["diff_100_ohm"]["width_mil"] * scale, 2),
            "spacing_mil": round(base["diff_100_ohm"]["spacing_mil"], 2),
        },
        "stackup_note_zh": base["stackup_note_zh"],
    }


def _default_power_current_a(net_name: str) -> float:
    up = str(net_name or "").upper()
    if any(tok in up for tok in ("24V", "12V", "VBAT", "VBUS", "VIN")):
        return 2.0
    if "5V" in up:
        return 1.5
    if any(tok in up for tok in ("3V3", "VCC", "VDD", "GND", "AGND", "DGND", "PGND")):
        return 1.0
    return 1.0


def compute_electrical_rules(
    board: Any,
    copper_oz: float = 1.0,
    temp_rise_c: float = 10.0,
    current_overrides: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Compute IPC-2152 width tiers, per-net rules, and impedance advice.

    Args:
        board: ``BoardIR`` (or any duck-typed object with ``num_layers``, ``nets``,
            ``rules``).
        copper_oz: Copper weight in oz (commonly ``1.0`` for 35 um or ``2.0`` for 70 um).
        temp_rise_c: Allowable temperature rise in Celsius (commonly ``10.0`` or ``20.0``).
        current_overrides: Optional mapping ``{net_name: current_amp}``.

    Returns:
        JSON-serializable dict containing Chinese reasons, per-net rules,
        tier summaries, impedance recommendations, and ``rule_overrides``
        compatible with ``gpurouter`` routing config.
    """
    oz = float(copper_oz or 1.0)
    dt = float(temp_rise_c or 10.0)
    layer_count = int(getattr(board, "num_layers", 0) or len(getattr(board, "layers", ()) or ()) or 2)
    tier = tier_for(layer_count)
    floor = floor_for(layer_count)
    hdi = None
    try:
        hdi = detect_hdi_fine_pitch(board, floor=floor)
    except Exception:  # noqa: BLE001 - duck-typed mocks may omit pad geometries
        hdi = None

    overrides = {str(k): float(v) for k, v in (current_overrides or {}).items() if float(v) > 0.0}
    raw_nets = getattr(board, "nets", None) or {}
    net_names = sorted(str(n) for n in raw_nets.keys() if n)
    impedance = recommended_impedance_rules(layer_count, copper_oz=oz)

    base_rules = getattr(board, "rules", None)
    eff_min_w = float(floor["track_width_min"])
    eff_min_clr = float(floor["clearance"])
    if hdi is not None and base_rules is not None:
        eff_min_w = min(eff_min_w, float(getattr(base_rules, "track_width_min", eff_min_w)))
        eff_min_clr = min(eff_min_clr, float(getattr(base_rules, "clearance_track_track", eff_min_clr)))

    # Default widths per role respecting both IPC-2152 and manufacturing floors.
    pwr_default_i = 1.0
    pwr_default_w = max(eff_min_w, ipc2152_width_mil(pwr_default_i, copper_oz=oz, temp_rise_c=dt, is_internal=False))
    pwr_internal_w = max(eff_min_w, ipc2152_width_mil(pwr_default_i, copper_oz=oz, temp_rise_c=dt, is_internal=True))
    diff_w = max(eff_min_w, float(impedance["usb_90_ohm"]["width_mil"]))
    diff_s = max(eff_min_clr, float(impedance["usb_90_ohm"]["spacing_mil"]))
    clk_w = max(eff_min_w, round(eff_min_w * 1.25, 2))
    clk_s = max(eff_min_clr, round(eff_min_clr * 1.5, 2))
    sig_w = max(eff_min_w, float(getattr(base_rules, "track_width_default", eff_min_w) or eff_min_w))
    # Keep default signal width sensible when board defaults are unconfigured.
    if sig_w > 20.0 and hdi is None:
        sig_w = eff_min_w

    net_rules: Dict[str, Dict[str, Any]] = {}
    role_buckets: Dict[str, List[str]] = {"power": [], "diff_pair": [], "clock": [], "signal": []}

    for net in net_names:
        role, reason = classify_net_role(net, peer_nets=net_names)
        role_buckets[role].append(net)
        if role == "power":
            i_amp = overrides.get(net, _default_power_current_a(net))
            w_ext = ipc2152_width_mil(i_amp, copper_oz=oz, temp_rise_c=dt, is_internal=False)
            w_int = ipc2152_width_mil(i_amp, copper_oz=oz, temp_rise_c=dt, is_internal=True)
            w_mil = round(max(eff_min_w, w_ext), 2)
            clr_mil = round(max(eff_min_clr, float(floor["clearance"]) if hdi is None else eff_min_clr), 2)
            extra = (
                f"；IPC-2152 {oz:g}oz/ΔT={dt:g}°C @ {i_amp:g}A "
                f"建议外层 {w_mil:g} mil（内层 {round(max(eff_min_w, w_int), 2):g} mil）"
            )
            net_rules[net] = {
                "role": role,
                "width_mil": w_mil,
                "internal_width_mil": round(max(eff_min_w, w_int), 2),
                "clearance_mil": clr_mil,
                "current_a": round(i_amp, 3),
                "priority": CLASS_PRIORITY["power"],
                "reason_zh": reason + extra,
            }
        elif role == "diff_pair":
            is_usb = "USB" in net.upper()
            spec = impedance["usb_90_ohm"] if is_usb else impedance["diff_100_ohm"]
            imp_label = "90Ω USB" if is_usb else "100Ω"
            w_mil = round(max(eff_min_w, float(spec["width_mil"])), 2)
            clr_mil = round(max(eff_min_clr, float(spec["spacing_mil"])), 2)
            net_rules[net] = {
                "role": role,
                "width_mil": w_mil,
                "clearance_mil": clr_mil,
                "current_a": 0.1,
                "impedance_ohm": 90 if is_usb else 100,
                "priority": CLASS_PRIORITY["diff_pair"],
                "reason_zh": f"{reason}；{layer_count}层 {imp_label} 推荐线宽/间距 {w_mil:g}/{clr_mil:g} mil",
            }
        elif role == "clock":
            w_mil = round(clk_w, 2)
            clr_mil = round(clk_s, 2)
            net_rules[net] = {
                "role": role,
                "width_mil": w_mil,
                "clearance_mil": clr_mil,
                "current_a": 0.1,
                "priority": CLASS_PRIORITY["clock"],
                "reason_zh": f"{reason}；推荐线宽 {w_mil:g} mil / 隔离间距 {clr_mil:g} mil",
            }
        else:
            i_amp = overrides.get(net, 0.0)
            w_mil = round(max(eff_min_w, ipc2152_width_mil(i_amp, oz, dt, False) if i_amp > 0 else sig_w), 2)
            clr_mil = round(eff_min_clr, 2)
            msg = reason
            if i_amp > 0:
                msg = f"按覆盖电流 {i_amp:g}A 计算（IPC-2152 {oz:g}oz/ΔT={dt:g}°C）→ {w_mil:g} mil"
            net_rules[net] = {
                "role": role,
                "width_mil": w_mil,
                "clearance_mil": clr_mil,
                "current_a": round(i_amp, 3),
                "priority": CLASS_PRIORITY["signal"],
                "reason_zh": msg,
            }

    tiers = {
        "power": {
            "label_zh": "电源/地",
            "count": len(role_buckets["power"]),
            "default_current_a": pwr_default_i,
            "width_mil": round(pwr_default_w, 2),
            "internal_width_mil": round(pwr_internal_w, 2),
            "clearance_mil": round(eff_min_clr, 2),
            "sample_nets": role_buckets["power"][:6],
            "reason_zh": f"IPC-2152 {oz:g}oz / ΔT={dt:g}°C @ 1A 外层 {pwr_default_w:g} mil / 内层 {pwr_internal_w:g} mil",
        },
        "diff_pair": {
            "label_zh": "差分对",
            "count": len(role_buckets["diff_pair"]),
            "width_mil": round(diff_w, 2),
            "clearance_mil": round(diff_s, 2),
            "sample_nets": role_buckets["diff_pair"][:6],
            "reason_zh": f"{impedance['stackup_class']} USB 90Ω 推荐 {diff_w:g}/{diff_s:g} mil；100Ω 差分推荐 {impedance['diff_100_ohm']['width_mil']:g}/{impedance['diff_100_ohm']['spacing_mil']:g} mil",
        },
        "clock": {
            "label_zh": "时钟",
            "count": len(role_buckets["clock"]),
            "width_mil": round(clk_w, 2),
            "clearance_mil": round(clk_s, 2),
            "sample_nets": role_buckets["clock"][:6],
            "reason_zh": f"加强串扰隔离：线宽 {clk_w:g} mil / 间距 {clk_s:g} mil（1.5x 常规间距）",
        },
        "signal": {
            "label_zh": "普通信号",
            "count": len(role_buckets["signal"]),
            "width_mil": round(sig_w, 2),
            "clearance_mil": round(eff_min_clr, 2),
            "sample_nets": role_buckets["signal"][:6],
            "reason_zh": f"遵循 {tier} 工艺底线，默认线宽 {sig_w:g} mil / 间距 {eff_min_clr:g} mil",
        },
    }

    rule_overrides = {
        "track_width_min": round(eff_min_w, 3),
        "track_width_default": round(sig_w, 3),
        "power_width_default": round(pwr_default_w, 3),
        "clearance_pad_track": round(eff_min_clr, 3),
        "clearance_track_track": round(eff_min_clr, 3),
    }

    hdi_note = "（已检测到 HDI 细间距 BGA，保留原生可行规则）" if hdi is not None else ""
    summary_zh = (
        f"IPC-2152（{oz:g}oz / ΔT={dt:g}°C / {layer_count}层 {tier}）："
        f"电源 {len(role_buckets['power'])} 网（{pwr_default_w:g} mil）、"
        f"差分 {len(role_buckets['diff_pair'])} 网（{diff_w:g}/{diff_s:g} mil）、"
        f"时钟 {len(role_buckets['clock'])} 网（{clk_w:g}/{clk_s:g} mil）、"
        f"信号 {len(role_buckets['signal'])} 网（{sig_w:g} mil）{hdi_note}"
    )

    return {
        "ok": True,
        "layer_count": layer_count,
        "tier": tier,
        "copper_oz": oz,
        "temp_rise_c": dt,
        "floor": floor,
        "hdi_preserved": hdi is not None,
        "hdi_guard": hdi,
        "tiers": tiers,
        "impedance": impedance,
        "net_rules": net_rules,
        "rule_overrides": rule_overrides,
        "summary_zh": summary_zh,
    }


def extract_widened_nets_sample(
    net_rules: Mapping[str, Mapping[str, Any]],
    applied_widths: Mapping[str, float],
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """Return top widened power/diff_pair/clock nets with their target widths (mil)."""
    priority_roles = {"power": 0, "diff_pair": 1, "clock": 2}
    rows: List[Tuple[int, float, str, Dict[str, Any]]] = []
    for net_name, width_mil in applied_widths.items():
        meta = net_rules.get(net_name) or {}
        role = str(meta.get("role") or "signal")
        if role not in priority_roles:
            continue
        w = round(float(width_mil), 2)
        rows.append((
            priority_roles[role],
            -w,
            str(net_name),
            {
                "net": str(net_name),
                "role": role,
                "width_mil": w,
                "clearance_mil": round(float(meta.get("clearance_mil") or 0.0), 2),
            },
        ))
    # Sort widest first within each priority tier (power/diff/clock).
    rows.sort(key=lambda item: (item[1], item[0], item[2]))
    return [item[3] for item in rows[: max(1, int(limit or 8))]]


__all__ = [
    "CLASS_PRIORITY",
    "IMPEDANCE_TABLE",
    "classify_net_role",
    "compute_electrical_rules",
    "extract_widened_nets_sample",
    "ipc2152_width_mil",
    "recommended_impedance_rules",
]
