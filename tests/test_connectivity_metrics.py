"""S5-1 · Three-number connectivity metric tests (report/audit layer only).

Run (Windows, CuPy-safe, ASCII junction + env from gpu_env.bat):
    export TEMP='E:\\gpurouter\\.tmp' TMP='E:\\gpurouter\\.tmp' \
        CUPY_CACHE_DIR='E:\\gpurouter\\.cupy-cache'
    cd /e/gpurouter && .venv/Scripts/python.exe -m pytest \
        01-*/gpurouter/../tests/test_connectivity_metrics.py -q
"""
from __future__ import annotations

import glob
import json
import os
import sys

import pytest
from shapely.geometry import box

# ASCII junction bootstrap: discover the Chinese-named package dir without
# hard-coding non-ASCII path segments (CUDA NVRTC cannot open non-ASCII temp).
_PKG = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _PKG:
    sys.path.insert(0, os.path.dirname(os.path.dirname(_PKG[0])))
else:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, DRCReport, DRCViolation, Pad, build_standard_stackup,
)
from gpurouter.drc import (  # noqa: E402
    audit_connectivity,
    attach_native_confirmation,
)
from gpurouter.engine.si_audit import audit_si  # noqa: E402


def _make_board(with_pours: bool) -> BoardIR:
    """2-layer board: 2 signal pins on NET_S, 2 plane pins on NET_P."""
    layers = build_standard_stackup(2)
    board = BoardIR(name="synthetic", layers=layers, outline=box(0, 0, 1000, 1000))
    specs = [
        ("S1", "NET_S"), ("S2", "NET_S"),
        ("P1", "NET_P"), ("P2", "NET_P"),
    ]
    for i, (ref, net) in enumerate(specs):
        x = 100.0 + i * 50.0
        board.pads.append(Pad(
            pad_id=i, ref=ref, component="U1", pin_number=str(i + 1), net=net,
            x=x, y=100.0, layers=(0, 1),
            shape_geom=box(x - 2, 98, x + 2, 102),
        ))
        board.nets.setdefault(net, []).append(i)
    if with_pours:
        board.pour_nets = {"NET_P"}
        from gpurouter.core.ir import PourRegion
        board.pour_regions = [PourRegion("NET_P", 0, box(0, 0, 1000, 1000),
                                         area_mil2=1e6, coverage_ratio=1.0)]
    return board


def _drc_report(*violations: DRCViolation) -> DRCReport:
    rep = DRCReport(passed=False, total=len(violations), counts={}, sub_counts={})
    rep.violations = list(violations)
    rep.sub_counts["Unconnected Pin"] = len(violations)
    return rep


def _unconnected(net: str, detail: str) -> DRCViolation:
    return DRCViolation(
        category="Connection Error", sub_type="Unconnected Pin",
        net_a=net, net_b=net, layer="TopLayer", x=0.0, y=0.0, detail=detail,
    )


def test_three_numbers_signal_vs_plane_split():
    """1 signal island unconnected, 1 plane island unconnected."""
    board = _make_board(with_pours=True)
    drc = _drc_report(
        _unconnected("NET_S", "Pad S2 island (1 pins) disconnected from main net NET_S"),
        _unconnected("NET_P", "Pad P2 island (1 pins) disconnected from main net NET_P"),
    )
    conn = audit_connectivity(board, drc, legacy_completion_pct=90.0)

    d = conn.summary_dict()
    assert d["task_completion_pct"] == 90.0
    assert d["task_completion_source"] == "legacy_pathfinder_stats"
    # Signal: 1 of 2 pins connected.
    assert d["signal_pin_connectivity_pct"] == 50.0
    assert d["signal_pins_total"] == 2
    # Plane: 1 pending pin (the unconnected island); the other pin is not
    # reported unconnected, so it counts as connected via traces.
    assert d["plane_pin_pending_count"] == 1
    assert d["plane_pin_verified_count"] is None
    assert d["plane_pin_failed_count"] is None
    assert d["completion_pct_new"] is None
    assert d["completion_pct_new_reason"]
    assert d["unconnected_signal_count"] == 1


def test_no_pours_means_pending_zero():
    """A board without pours has zero plane-pending pins, not unavailable."""
    board = _make_board(with_pours=False)
    drc = _drc_report(
        _unconnected("NET_S", "Pad S2 island (1 pins) disconnected from main net NET_S"),
        _unconnected("NET_P", "Pad P2 island (1 pins) disconnected from main net NET_P"),
    )
    conn = audit_connectivity(board, drc, legacy_completion_pct=80.0)
    d = conn.summary_dict()
    assert d["pours_present"] is False
    assert d["plane_pin_pending_count"] == 0
    # With no pours, NET_P is treated as a signal net: both unconnected
    # islands are real signal defects.
    assert d["unconnected_signal_count"] == 2
    assert d["signal_pin_connectivity_pct"] == 50.0


def test_missing_legacy_completion_is_unavailable_not_zero():
    board = _make_board(with_pours=True)
    drc = _drc_report()
    conn = audit_connectivity(board, drc, legacy_completion_pct=None)
    assert conn.task_completion_pct is None


def test_attach_native_confirmation_fills_new_rate():
    board = _make_board(with_pours=True)
    drc = _drc_report(
        _unconnected("NET_P", "Pad P2 island (1 pins) disconnected from main net NET_P"),
    )
    conn = audit_connectivity(board, drc, legacy_completion_pct=90.0)
    assert conn.completion_pct_new is None

    attach_native_confirmation(conn, verified_per_net={"NET_P": 2}, failed_per_net={})
    assert conn.plane_pin_pending_count == 0
    assert conn.plane_pin_verified_count == 2
    # Signal 2/2 connected + plane 2/2 confirmed -> 100%.
    assert conn.completion_pct_new == 100.0
    assert conn.completion_pct_new_reason is None


def test_attach_native_confirmation_keeps_pending_when_unconfirmed():
    board = _make_board(with_pours=True)
    drc = _drc_report()
    conn = audit_connectivity(board, drc, legacy_completion_pct=90.0)
    attach_native_confirmation(conn, verified_per_net={}, failed_per_net={})
    assert conn.plane_pin_pending_count == 2
    assert conn.completion_pct_new is None
    assert "pending" in conn.completion_pct_new_reason


def test_diff_skew_no_pairs_is_unavailable_not_100():
    """S5-1 / F6: pairs==0 must NOT be reported as 100% pass."""
    from gpurouter.core.constraints import ConstraintsSet
    board = _make_board(with_pours=False)
    cs = ConstraintsSet.from_board_defaults(board)
    from gpurouter.core.ir import RouteResult
    result = RouteResult(board_name="synthetic")
    rep = audit_si(board, cs, result)
    assert rep["diff_pairs_total"] == 0
    assert rep["diff_skew_pass_rate_pct"] is None


def test_report_json_carries_three_numbers_and_definitions(tmp_path):
    """Report writer output includes definitions and per-board connectivity."""
    from benchmarks import run_mature_vs_manual as runner
    runner.OUT = str(tmp_path)
    runner.REPORT_JSON = os.path.join(str(tmp_path), "report.json")
    runner.REPORT_MD = os.path.join(str(tmp_path), "report.md")

    rows = [{
        "board": "M1", "title": "t", "dump": "x", "status": "done",
        "native_drc_author": {"available": False}, "native_drc_gpu": {"available": False},
        "manual": {"track_length_mm": 1.0, "via_count": 2},
        "gpu": {
            "elapsed_sec": 1.0, "completion_pct": 90.0,
            "routed_tasks": 9, "total_tasks": 10,
            "track_length_mm": 1.0, "via_count": 1,
            "clearance_error": 0, "dangling_copper": 0, "ses_warnings": 0,
            "si_audit": {"diff_pairs_total": 0, "diff_skew_pass_rate_pct": None,
                         "high_speed_split_crossings": 0, "high_speed_t_stub_count": 0,
                         "plane_direct_vias": 0},
            "signal_pin_connectivity_pct": 80.0,
            "plane_pin_pending_count": 3,
            "completion_pct_new": None,
        },
        "comparison": {"length_reduction_pct": 0.0, "via_reduction_pct": 50.0,
                       "redline_pass": True},
        "connectivity": {
            "task_completion_pct": 90.0,
            "task_completion_source": "legacy_pathfinder_stats",
            "signal_pin_connectivity_pct": 80.0,
            "plane_pin_pending_count": 3,
            "plane_pin_verified_count": None,
            "plane_pin_failed_count": None,
            "completion_pct_new": None,
            "completion_pct_new_reason": "L3 native DRC confirmation unavailable",
            "signal_pins_total": 10, "signal_pins_connected": 8,
            "plane_pins_total": 5, "pours_present": True,
            "geometry_degraded": False,
            "notes": {"unconnected_signal_count": 2},
        },
    }]
    runner.write_reports(rows)

    doc = json.load(open(runner.REPORT_JSON, encoding="utf-8"))
    defs = doc["connectivity_definitions"]
    for key in ("task_completion_pct", "signal_pin_connectivity_pct",
                "plane_pin_pending_count", "completion_pct_new",
                "relation_to_native_drc", "missing_data_policy"):
        assert key in defs
    board = doc["boards"][0]
    for key in ("task_completion_pct", "signal_pin_connectivity_pct",
                "plane_pin_pending_count", "completion_pct_new"):
        assert key in board["connectivity"]
    assert board["connectivity"]["completion_pct_new"] is None

    md = open(runner.REPORT_MD, encoding="utf-8").read()
    assert "布通率(legacy)" in md
    assert "信号引脚连通率" in md
    assert "铺铜网待验证" in md
    assert "unavailable" in md
    assert "无差分对" in md


def test_pathfinder_telemetry_plane_pending_is_unavailable_not_zero():
    """Engine telemetry must not claim a verified pending count of 0.

    The pathfinder does not model poured copper, so the pin-level pending
    count is unknown there; the report layer fills it from audit_connectivity.
    """
    src = open(os.path.join(os.path.dirname(__file__), "..", "gpurouter",
                            "engine", "pathfinder.py"), encoding="utf-8").read()
    stats_block = src.split("stats = {", 1)[1].split("return all_tracks", 1)[0]
    assert '"plane_pin_pending_count": None' in stats_block
    assert '"plane_pin_pending_count": 0' not in stats_block


def test_s5_quality_ab_diff_skew_none_renders_without_crash(tmp_path):
    """S5-2 A/B report: pairs==0 -> 无差分对, never a TypeError/0.0."""
    from benchmarks import run_s5_quality_ab as ab

    assert ab._diff_skew_text({"diff_pairs_total": 0,
                               "diff_skew_pass_rate_pct": None}) == "无差分对"
    assert ab._diff_skew_text({"diff_pairs_total": 2,
                               "diff_skew_pass_rate_pct": None}) == "无差分对"
    assert ab._diff_skew_text({"diff_pairs_total": 0,
                               "diff_skew_pass_rate_pct": 88.0}) == "无差分对"
    assert ab._diff_skew_text({"diff_pairs_total": 2,
                               "diff_skew_pass_rate_pct": 47.368}) == "47.4%"

    # Full writer path with a None rate: previously f"{None:.1f}" raised here.
    ab.OUT = str(tmp_path)
    ab.JSON_PATH = os.path.join(str(tmp_path), "s5_quality_ab.json")
    ab.MD_PATH = os.path.join(str(tmp_path), "s5_quality_ab.md")
    ab._merge_with_existing = lambda rows: rows  # isolated from on-disk results
    ab.write_report([{
        "board": "NOPAIR", "status": "done", "completion_pct": 90.0,
        "routed_tasks": 9, "total_tasks": 10, "baseline_vias": 1,
        "vias_after": 1, "manual_vias": 1, "length_after_mm": 1.0,
        "elapsed_sec": 1.0, "clearance_error": 0, "dangling_copper": 0,
        "ses_warnings": 0, "diff_pairs_total": 0,
        "diff_skew_pass_rate_pct": None,
    }])
    doc = json.load(open(ab.JSON_PATH, encoding="utf-8"))
    assert doc["boards"][0]["diff_skew_pass_rate_pct"] is None
    assert "无差分对" in open(ab.MD_PATH, encoding="utf-8").read()
