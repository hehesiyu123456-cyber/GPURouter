"""Shared helpers for Stage B human-likeness opt-in post-processors.

NOT production code yet — staged here while the implementation is validated.
Will be copied into gpurouter/engine/human_common.py.
"""
from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from gpurouter.core.ir import BoardIR, DRCReport, RouteResult, TrackSeg, ViaInst
from gpurouter.drc.exact_drc import check_board_drc  # LOCKED — read-only call
from gpurouter.engine._drc_local import project_roi_clearance_only

# ---------------------------------------------------------------------------
# Net classification (mirrors benchmarks/human_likeness_eval.py exactly).
# ---------------------------------------------------------------------------
_GND_RE = re.compile(r"(?:^|[_])(?:GND|VSS|AGND|DGND|PGND)(?:[_\d]|$)", re.I)
_POWER_RE = re.compile(
    r"(?:VCC|VDD|VIN|AVDD|DVDD|VBAT|VPP|VDDA|VCCA|VDDIO|VCCIO|"
    r"(?:\+\d+(?:\.\d+)?V)|(?:V\d+V\d))",
    re.I,
)


def _diff_base(net: str, known: Iterable[str]) -> Optional[Tuple[str, str]]:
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
        base = net[:m.start()] + net[m.end():]
        sign = m.group(1)
        partner = net[:m.start()] + ("-" if sign == "+" else "+") + net[m.end():]
        if partner in known:
            return base, partner
    return None


def categorise_nets(nets: Iterable[str]) -> Dict[str, str]:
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


# Author-derived reference bands from M4 manual copper (p10/p90, mil).
# Used only to decide whether a target is "human-like"; never hardcoded into
# production default behaviour (all passes are opt-in).
AUTHOR_BANDS_MIL: Dict[str, Tuple[float, float]] = {
    "power_trunk": (10.0, 15.0),
    "power_branch": (4.1, 8.0),
    "gnd": (6.0, 10.0),
    "signal": (4.0, 5.6),
    "differential": (3.5, 4.0),
}
POWER_TRUNK_THRESHOLD_MIL = 10.0  # author 75th percentile of power widths

# Preferred target widths inside the bands (round, common-manufacturer values).
TARGET_WIDTH_MIL: Dict[str, float] = {
    "power_trunk": 12.0,
    "power_branch": 6.0,
    "gnd": 8.0,
    "signal": 5.0,
    "differential": 3.8,
}

# The metric splits power trunk/branch at 10 mil (author 75pct).  Aim for the
# trunk band on every power net segment above the threshold and the branch
# band below it; never leave a power segment above 15 mil (main violation).
POWER_TRUNK_FIX_MIL = 12.0
POWER_BRANCH_FIX_MIL = 6.0
POWER_TRUNK_UPPER_FIX_MIL = 15.0  # only narrow grossly over-wide power trunk

_DRC_KEYS = ("Clearance Error", "Clearance Error in the same footprint",
             "Dangling Copper", "Unconnected Pin")


def drc_key_counts(rep: DRCReport) -> Dict[str, int]:
    """The three authoritative judge keys (+ clearance combined)."""
    c = rep.counts
    s = rep.sub_counts
    return {
        "clearance": int(c.get("Clearance Error", 0)
                         + c.get("Clearance Error in the same footprint", 0)),
        "dangling": int(s.get("Dangling Copper", 0)),
        "unconnected": int(s.get("Unconnected Pin", 0)),
        "connection": int(c.get("Connection Error", 0)),
    }


def drc_regressed(before: Dict[str, int], after: Dict[str, int]) -> bool:
    """True iff any authoritative judge counter increased."""
    return any(after.get(k, 0) > before.get(k, 0)
               for k in ("clearance", "dangling", "unconnected", "connection"))


def net_subset_board(board: BoardIR, net: str) -> BoardIR:
    """Project a board to a single net while preserving pad list indices."""
    wanted = {net}
    return replace(
        board,
        nets={net: board.nets[net]} if net in board.nets else {},
        fixed_tracks=[s for s in board.fixed_tracks if s.net == net],
        fixed_vias=[v for v in board.fixed_vias if v.net == net],
    )


def net_subset_result(result: RouteResult, net: str) -> RouteResult:
    return replace(
        result,
        tracks=[s for s in result.tracks if s.net == net],
        vias=[v for v in result.vias if v.net == net],
        unrouted_pairs=[p for p in result.unrouted_pairs if p and p[0] == net],
        drc_report=None,
    )


def judge_net(board: BoardIR, result: RouteResult, net: str) -> Dict[str, int]:
    """Call the LOCKED ExactDRC on an isolated single-net projection."""
    bs = net_subset_board(board, net)
    rs = net_subset_result(result, net)
    return drc_key_counts(check_board_drc(bs, rs, include_fixed=False))


def judge_board(board: BoardIR, result: RouteResult) -> Dict[str, int]:
    return drc_key_counts(check_board_drc(board, result, include_fixed=False))


def judge_clearance_roi(board: BoardIR, result: RouteResult,
                        changed_tracks: Sequence[TrackSeg],
                        changed_vias: Sequence[ViaInst] = ()) -> int:
    """Exact clearance within an ROI around changed copper (read-only referee).

    Uses the LOCKED ExactDRC via the existing ROI projection sidecar.  Returns
    the number of clearance violations in the ROI; used only for gating, never
    published as a DRC verdict.
    """
    items = list(changed_tracks) + list(changed_vias)
    if not items:
        return 0
    rep = project_roi_clearance_only(board, result, changed=items)
    return int(rep.counts.get("Clearance Error", 0)
               + rep.counts.get("Clearance Error in the same footprint", 0))


def net_length(tracks: Sequence[TrackSeg], net: str) -> float:
    total = 0.0
    for s in tracks:
        if s.net != net:
            continue
        for i in range(len(s.pts) - 1):
            x0, y0 = s.pts[i]
            x1, y1 = s.pts[i + 1]
            total += math.hypot(x1 - x0, y1 - y0)
    return total
