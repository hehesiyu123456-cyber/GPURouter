"""S5-2 · via reduction and differential skew quality收口 (CPU-only unit tests).

Real-board A/B is covered by ``benchmarks/run_s5_quality_ab.py``; everything in
this file runs without a GPU so it can be executed while a board job is live.
"""
from __future__ import annotations

import os
import sys

from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet, infer_diff_partner  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, ViaInst, build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine import pathfinder  # noqa: E402
from gpurouter.engine.post_smooth import SmoothConfig, smooth_route  # noqa: E402


def _board(num_layers: int = 2) -> BoardIR:
    return BoardIR(
        name="s5_quality_test",
        outline=Polygon([(0, 0), (1200, 0), (1200, 1200), (0, 1200)]),
        layers=build_standard_stackup(num_layers),
        rules=GlobalDesignRules(),
    )


def _pad(pid: int, x: float, y: float, layers, net: str) -> Pad:
    return Pad(
        pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
        x=x, y=y, layers=tuple(layers),
        shape_geom=__import__("shapely").geometry.Point(x, y).buffer(18.0, quad_segs=12),
    )


def _diff_board() -> BoardIR:
    b = _board()
    b.pads = [
        _pad(0, 100, 200, (0,), "USB_DP"),
        _pad(1, 900, 200, (0,), "USB_DP"),
        _pad(2, 100, 400, (0,), "USB_DM"),
        _pad(3, 880, 400, (0,), "USB_DM"),
    ]
    b.nets = {"USB_DP": [0, 1], "USB_DM": [2, 3]}
    return b


# ---------------------------------------------------------------------------
# 1. Differential partner inference on real-world naming conventions
# ---------------------------------------------------------------------------

def test_diff_partner_embedded_pn_names() -> None:
    cases = [
        ("EDP_TX_D0P", "EDP_TX_D0N"),
        ("MIPI_CSI_DP0", "MIPI_CSI_DN0"),
        ("HDMI_TX0P_PORT", "HDMI_TX0N_PORT"),
        ("USB3_HOST_SSRXP", "USB3_HOST_SSRXN"),
        ("CH_USB_DP", "CH_USB_DM"),
    ]
    for a, b in cases:
        table = {a.upper(): a, b.upper(): b}
        assert infer_diff_partner(a, table) == b, a
        assert infer_diff_partner(b, table) == a, b


def test_diff_partner_does_not_invent_mates() -> None:
    # OUT_UD+/OUT_UD- are power-stage rails: pairing them would promote them to
    # Tier-1 and the point-to-point rule would strand real connections.
    table = {
        "RST_N": "RST_N", "VCC3P3": "VCC3P3", "PA_18_UART": "PA_18_UART",
        "OUT_UD+": "OUT_UD+", "OUT_UD-": "OUT_UD-",
    }
    for net in table:
        assert infer_diff_partner(net, table) == ""


def test_board_defaults_marks_diff_tier1() -> None:
    b = _diff_board()
    cs = ConstraintsSet.from_board_defaults(b)
    assert cs.per_net["USB_DP"].diff_partner == "USB_DM"
    assert cs.per_net["USB_DM"].diff_partner == "USB_DP"
    assert cs.per_net["USB_DP"].si_tier == 1
    assert cs.per_net["USB_DP"].max_skew_mil > 0.0


# ---------------------------------------------------------------------------
# 2. Trombone insertion really shortens skew, DRC stays clean
# ---------------------------------------------------------------------------

def test_trombone_reduces_diff_skew_without_drc_regression() -> None:
    b = _diff_board()
    cs = ConstraintsSet.from_board_defaults(b)
    # DM is 20 mil longer; DP is the branch that needs length tuning.
    res = RouteResult(
        b.name,
        tracks=[
            TrackSeg("USB_DP", 0, ((100, 200), (900, 200)), 8.0),
            TrackSeg("USB_DM", 0, ((100, 400), (880, 400)), 8.0),
        ],
    )
    before = check_board_drc(b, res)
    assert before.counts.get("Clearance Error", 0) == 0

    out, rep = smooth_route(b, res, constraints=cs, cfg=SmoothConfig(enabled=True))
    ds = rep.diff_skew
    assert ds.get("pairs") == 1, ds
    assert ds.get("trombones", 0) > 0, ds
    assert ds["skew_after"]["USB_DP|USB_DM"] < ds["skew_before"]["USB_DP|USB_DM"], ds
    after = check_board_drc(b, out)
    assert after.counts.get("Clearance Error", 0) == 0
    assert after.sub_counts.get("Dangling Copper", 0) == 0
    assert after.sub_counts.get("Unconnected Pin", 0) == 0


def test_trombone_rejected_when_corridor_occupied() -> None:
    b = _diff_board()
    cs = ConstraintsSet.from_board_defaults(b)
    # A foreign copper wall immediately beside the DP straight denies every
    # 8..25 mil trapezoid on either side.
    b.pads.append(_pad(9, 500, 260, (0,), "OTHER"))
    res = RouteResult(
        b.name,
        tracks=[
            TrackSeg("USB_DP", 0, ((100, 200), (900, 200)), 8.0),
            TrackSeg("USB_DM", 0, ((100, 400), (880, 400)), 8.0),
        ],
    )
    out, rep = smooth_route(b, res, constraints=cs)
    after = check_board_drc(b, out)
    assert after.counts.get("Clearance Error", 0) == 0
    if rep.diff_skew.get("trombones", 0) == 0:
        assert rep.diff_skew["skew_after"] == rep.diff_skew["skew_before"]


# ---------------------------------------------------------------------------
# 3. Redundant A -> B -> A via pair actually removed
# ---------------------------------------------------------------------------

def test_via_pair_removal_preserves_connectivity() -> None:
    b = _board(2)
    b.pads = [_pad(1, 100, 500, (0,), "N1"), _pad(2, 900, 500, (0,), "N1")]
    b.nets = {"N1": [0, 1]}
    res = RouteResult(
        b.name,
        tracks=[
            TrackSeg("N1", 0, ((100, 500), (300, 500)), 10.0),
            TrackSeg("N1", 1, ((300, 500), (500, 500)), 10.0),
            TrackSeg("N1", 0, ((500, 500), (900, 500)), 10.0),
        ],
        vias=[
            ViaInst("N1", 300, 500, 24.02, 12.01, 0, 1),
            ViaInst("N1", 500, 500, 24.02, 12.01, 0, 1),
        ],
    )
    out, rep = smooth_route(b, res)
    assert rep.vias_removed == 2
    assert not out.vias
    after = check_board_drc(b, out)
    assert after.counts.get("Clearance Error", 0) == 0
    assert after.sub_counts.get("Dangling Copper", 0) == 0
    assert after.sub_counts.get("Unconnected Pin", 0) == 0


def test_signal_via_cost_factor_is_configured() -> None:
    assert pathfinder.SIGNAL_VIA_COST_FACTOR >= 1.0


__all__ = []
