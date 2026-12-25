"""S5-9 F1+F2 · rollback-reason 口径与 diff_skew fail_reason 遥测 (CPU-only).

F1: ``applied=false`` must distinguish "no legal edit (no-change)" from a
    genuine ExactDRC regression rollback, and the reason must be derived from
    the exact same three judge counters shown in drc_before / drc_after.
    Warning / other categories must never trigger a rollback.
F2: every failing differential pair gets a fail_reason record (with short-branch
    length and Lmin) and no failing pair is ever counted as passing.

No geometry thresholds, routing defaults, referee files or DFM limits change.
"""
from __future__ import annotations

import os
import sys
from unittest.mock import patch

import pytest
from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, DRCReport, GlobalDesignRules, Pad, RouteResult, TrackSeg,
    build_standard_stackup,
)
from gpurouter.engine import post_smooth as ps  # noqa: E402
from gpurouter.engine.post_smooth import (  # noqa: E402
    SmoothConfig, SmoothReport, _drc_verdict, _drc_verdict_reason,
    smooth_route, tune_diff_skew,
)

# Every fail_reason entry (pass or fail) must carry this exact field set.
_FAIL_REASON_FIELDS = {
    "reason", "short_net", "short_branch_len_mil", "max_piece_len_mil",
    "lmin_mil", "tol_mil", "candidate_segments", "geometry_gate_rejects",
    "local_drc_rejects", "legal_bumps", "applied_trombones",
    "skew_before_mil", "skew_after_mil",
}


def _board() -> BoardIR:
    return BoardIR(
        name="s5_9_reason_test",
        outline=Polygon([(0, 0), (1600, 0), (1600, 1200), (0, 1200)]),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(),
    )


def _pad(pid: int, x: float, y: float, net: str) -> Pad:
    return Pad(
        pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
        x=x, y=y, layers=(0,),
        shape_geom=Point(x, y).buffer(18.0, quad_segs=12),
    )


def _diff_board() -> BoardIR:
    b = _board()
    b.pads = [
        _pad(0, 100, 200, "USB_DP"), _pad(1, 900, 200, "USB_DP"),
        _pad(2, 100, 400, "USB_DM"), _pad(3, 880, 400, "USB_DM"),
    ]
    b.nets = {"USB_DP": [0, 1], "USB_DM": [2, 3]}
    return b


def _report(total: int, clearance: int, dangling: int, unconnected: int,
            counts=None, sub_counts=None) -> DRCReport:
    return DRCReport(
        passed=False, total=total,
        counts=counts if counts is not None else {"Clearance Error": clearance},
        sub_counts=(sub_counts if sub_counts is not None else {
            "Dangling Copper": dangling, "Unconnected Pin": unconnected,
        }),
    )


# ---------------------------------------------------------------------------
# F1 — shared verdict: judge keys only, warnings never counted
# ---------------------------------------------------------------------------

def test_drc_verdict_uses_only_three_judge_keys() -> None:
    before = ps._drc_counts(_report(981, 0, 6, 975))
    # A warning-only increase in total must NOT be a regression.
    after = ps._drc_counts(_report(982, 0, 6, 975,
                                   counts={"Clearance Error": 0,
                                           "Copper to Board Edge": 1}))
    deltas, verdict = _drc_verdict(before, after)
    assert deltas == {"clearance": 0, "dangling": 0, "unconnected": 0}
    assert verdict["regressed"] is False
    assert verdict["warnings_counted"] is False
    assert verdict["total_before"] == 981 and verdict["total_after"] == 982
    reason = _drc_verdict_reason(before, after, deltas, verdict)
    assert "warnings/other categories NOT judged" in reason
    assert "total 981->982" in reason


def test_drc_verdict_flags_real_regression_with_counts() -> None:
    before = ps._drc_counts(_report(981, 0, 6, 975))
    after = ps._drc_counts(_report(982, 0, 7, 975))
    deltas, verdict = _drc_verdict(before, after)
    assert deltas["dangling"] == 1
    assert verdict["regressed"] is True
    reason = _drc_verdict_reason(before, after, deltas, verdict)
    assert "dangling 6->7 (+1)" in reason
    assert "judge keys=clearance/dangling/unconnected" in reason


def test_no_change_reason_is_not_a_rollback() -> None:
    """A fully gated input: applied=false but reverted=false, reason=no-change."""
    b = _board()
    b.pads = [_pad(1, 100, 500, "N1"), _pad(2, 900, 500, "N1")]
    b.nets = {"N1": [0, 1]}
    # A clean straight line with no corners; every edit is a no-op.
    res = RouteResult(b.name, tracks=[TrackSeg("N1", 0, ((100, 500), (900, 500)), 10.0)])
    out, rep = smooth_route(b, res, cfg=SmoothConfig(verify_exact_drc=True))
    assert rep.applied is False
    assert rep.reverted is False
    assert rep.reason.startswith("no-change")
    assert rep.drc_judge["regressed"] is False
    assert rep.drc_before == rep.drc_after
    assert out.tracks == res.tracks


def test_real_regression_still_rolls_back_with_explicit_reason(monkeypatch) -> None:
    """Force a dangling +1 in the after judgement: genuine rollback, reason in sync."""
    b = _board()
    b.pads = [_pad(1, 100, 500, "N1"), _pad(2, 900, 500, "N1")]
    b.nets = {"N1": [0, 1]}
    res = RouteResult(
        b.name,
        tracks=[TrackSeg("N1", 0, ((100, 500), (100, 600), (300, 600), (300, 500), (900, 500)), 10.0)],
    )
    before_counts = ps._drc_counts(ps.check_board_drc(b, res))
    regressed_counts = dict(before_counts)
    regressed_counts["dangling"] = before_counts.get("dangling", 0) + 1

    real_check = ps.check_board_drc

    def forced_check(board, result=None, **kwargs):
        rep = real_check(board, result, **kwargs)
        if result is not None and getattr(result, "drc_report", None) is None \
                and result.tracks and getattr(result.tracks[0], "source_tag", "") == "smooth":
            return _report(rep.total + 1, 0, regressed_counts["dangling"],
                           regressed_counts["unconnected"])
        return rep

    # Simpler: patch check_board_drc so only the post-edit call regresses.
    calls = {"n": 0}

    def counting_check(board, result=None, **kwargs):
        calls["n"] += 1
        rep = real_check(board, result, **kwargs)
        if calls["n"] >= 2:
            return _report(rep.total + 1, rep.counts.get("Clearance Error", 0),
                           regressed_counts["dangling"],
                           regressed_counts["unconnected"])
        return rep

    monkeypatch.setattr(ps, "check_board_drc", counting_check)
    out, rep = smooth_route(b, res, cfg=SmoothConfig(verify_exact_drc=True))
    assert rep.reverted is True
    assert rep.applied is False
    assert "batch rolled back" in rep.reason
    assert "dangling" in rep.reason
    assert rep.drc_judge["regressed"] is True
    assert out.tracks == res.tracks


def test_stale_baseline_is_not_reused() -> None:
    """A drc_report judged with different params must be recomputed, not reused."""
    b = _board()
    b.pads = [_pad(1, 100, 500, "N1"), _pad(2, 900, 500, "N1")]
    b.nets = {"N1": [0, 1]}
    fresh = ps.check_board_drc(b, RouteResult(b.name, tracks=[
        TrackSeg("N1", 0, ((100, 500), (900, 500)), 10.0)]))
    stale = _report(999, 5, 5, 5)
    # An unmarked report attached to the result must not be reused, even if
    # passed as baseline_drc without the pipeline's basis marker.
    res = RouteResult(b.name, tracks=[TrackSeg("N1", 0, ((100, 500), (900, 500)), 10.0)],
                      drc_report=stale)
    out, rep = smooth_route(b, res, cfg=SmoothConfig(verify_exact_drc=True),
                            baseline_drc=stale)
    assert rep.drc_before != ps._drc_counts(stale)
    assert rep.drc_before == ps._drc_counts(fresh)


def test_report_as_dict_includes_drc_judge() -> None:
    r = SmoothReport()
    d = r.as_dict()
    assert "drc_judge" in d
    assert d["drc_judge"]["warnings_counted"] is False


# ---------------------------------------------------------------------------
# F2 — per-pair fail_reason telemetry
# ---------------------------------------------------------------------------

def test_fail_reason_already_pass() -> None:
    b = _diff_board()
    cs = ConstraintsSet.from_board_defaults(b)
    res = RouteResult(b.name, tracks=[
        TrackSeg("USB_DP", 0, ((100, 200), (900, 200)), 8.0),
        TrackSeg("USB_DM", 0, ((100, 400), (900, 400)), 8.0),
    ])
    judge = ps._LocalJudge(b, RouteResult(b.name, tracks=res.tracks))
    _, stats = tune_diff_skew(b, res, cs, judge, SmoothConfig())
    key = "USB_DP|USB_DM"
    fr = stats["fail_reason"][key]
    assert stats["pairs_ok"] == 1
    assert fr["reason"] == "already-pass"
    assert fr["lmin_mil"] == 52.0
    assert stats["trombones"] == 0
    # already-pass records carry the exact same field set as failing ones;
    # candidate/reject counters are structurally zero (not-applicable).
    assert fr["short_branch_len_mil"] == pytest.approx(800.0)
    assert fr["max_piece_len_mil"] == pytest.approx(800.0)
    for counter in ("candidate_segments", "geometry_gate_rejects",
                    "local_drc_rejects", "legal_bumps", "applied_trombones"):
        assert fr[counter] == 0
    assert fr["skew_before_mil"] == 0.0
    assert fr["skew_after_mil"] == 0.0
    assert set(fr) == set(_FAIL_REASON_FIELDS)


def test_fail_reason_rule_conflict_stubbed_judge_rejects_all() -> None:
    """rule-conflict: local judge denies every legal-shape candidate.

    The short branch (DP) has one 200 mil piece, above Lmin=52, so candidates
    exist and reach the judge.  Stubbing ``legal_polyline`` to return False
    makes ``local_drc_rejects`` climb while ``legal_bumps`` stays 0, without
    touching any real geometry, referee or EDA dependency.
    """
    b = _diff_board()
    cs = ConstraintsSet.from_board_defaults(b)
    res = RouteResult(b.name, tracks=[
        TrackSeg("USB_DP", 0, ((100, 200), (300, 200)), 8.0),   # 200 mil short branch
        TrackSeg("USB_DM", 0, ((100, 400), (1000, 400)), 8.0),  # 900 mil long branch
    ])
    judge = ps._LocalJudge(b, RouteResult(b.name, tracks=res.tracks))
    calls = {"n": 0}

    def reject_all(*args, **kwargs) -> bool:
        calls["n"] += 1
        return False

    judge.legal_polyline = reject_all
    out_tracks, stats = tune_diff_skew(b, res, cs, judge, SmoothConfig())
    key = "USB_DP|USB_DM"
    fr = stats["fail_reason"][key]
    assert calls["n"] > 0, "stub judge must be exercised (no false pass)"
    assert fr["reason"] == "rule-conflict"
    assert fr["candidate_segments"] == 1
    assert fr["local_drc_rejects"] > 0
    assert fr["legal_bumps"] == 0
    assert fr["applied_trombones"] == 0
    assert fr["max_piece_len_mil"] == pytest.approx(200.0)
    assert stats["pairs_ok"] == 0                       # never disguised as passing
    assert stats["skew_after"][key] == stats["skew_before"][key]
    assert stats["trombones"] == 0
    assert out_tracks == res.tracks                      # no geometry mutated
    assert set(fr) == set(_FAIL_REASON_FIELDS)


def test_fail_reason_no_improvement_stubbed_judge_accepts_all() -> None:
    """no-improvement: legal bumps exist but every one worsens/keeps the skew.

    DP=200 mil, DM=203 mil -> skew 3 mil with a tight 0.5 mil tolerance.  The
    minimum legal bump gain is 8*0.828=6.624 mil, which overshoots the 3 mil
    skew, so ``resulting >= skew_now`` for all candidates.  ``legal_polyline``
    is stubbed to True (pure CPU mock) to bypass the real board geometry.
    """
    b = _diff_board()
    cs = ConstraintsSet.from_board_defaults(b)
    cs.per_net["USB_DP"].max_skew_mil = 0.5
    cs.per_net["USB_DM"].max_skew_mil = 0.5
    res = RouteResult(b.name, tracks=[
        TrackSeg("USB_DP", 0, ((100, 200), (300, 200)), 8.0),   # 200 mil short branch
        TrackSeg("USB_DM", 0, ((100, 400), (303, 400)), 8.0),  # 203 mil long branch
    ])
    judge = ps._LocalJudge(b, RouteResult(b.name, tracks=res.tracks))
    calls = {"n": 0}

    def accept_all(*args, **kwargs) -> bool:
        calls["n"] += 1
        return True

    judge.legal_polyline = accept_all
    out_tracks, stats = tune_diff_skew(b, res, cs, judge, SmoothConfig())
    key = "USB_DP|USB_DM"
    fr = stats["fail_reason"][key]
    assert calls["n"] > 0, "stub judge must be exercised (no false pass)"
    assert fr["reason"] == "no-improvement"
    assert fr["legal_bumps"] > 0
    assert fr["applied_trombones"] == 0
    assert fr["skew_before_mil"] == pytest.approx(3.0)
    assert fr["skew_after_mil"] == pytest.approx(3.0)   # unchanged: no bump applied
    assert stats["pairs_ok"] == 0
    assert stats["trombones"] == 0
    assert out_tracks == res.tracks
    assert set(fr) == set(_FAIL_REASON_FIELDS)


def test_fail_reason_short_leg_fragment_with_lengths() -> None:
    """Short branch is one 38 mil piece: below Lmin=52 -> fragment reason."""
    b = _diff_board()
    cs = ConstraintsSet.from_board_defaults(b)
    # DP = 38 mil, DM = 900 mil: DP is the short branch, single piece 38 mil.
    res = RouteResult(b.name, tracks=[
        TrackSeg("USB_DP", 0, ((100, 200), (138, 200)), 8.0),
        TrackSeg("USB_DM", 0, ((100, 400), (1000, 400)), 8.0),
    ])
    judge = ps._LocalJudge(b, RouteResult(b.name, tracks=res.tracks))
    _, stats = tune_diff_skew(b, res, cs, judge, SmoothConfig())
    key = "USB_DP|USB_DM"
    fr = stats["fail_reason"][key]
    assert fr["reason"] in ("short-leg-fragment < Lmin", "no-space")
    assert fr["short_branch_len_mil"] == pytest.approx(38.0)
    assert fr["max_piece_len_mil"] == pytest.approx(38.0)
    assert fr["lmin_mil"] == 52.0
    assert stats["pairs_ok"] == 0                 # not disguised as passing
    assert stats["skew_after"][key] == stats["skew_before"][key]
    assert stats["trombones"] == 0


def test_fail_reason_no_space_when_short_branch_below_min_seg() -> None:
    """Short branch consists only of tiny fragments -> no candidate segments."""
    b = _diff_board()
    cs = ConstraintsSet.from_board_defaults(b)
    res = RouteResult(b.name, tracks=[
        TrackSeg("USB_DP", 0, ((100, 200), (115, 200)), 8.0),
        TrackSeg("USB_DP", 0, ((200, 200), (215, 200)), 8.0),
        TrackSeg("USB_DM", 0, ((100, 400), (1000, 400)), 8.0),
    ])
    judge = ps._LocalJudge(b, RouteResult(b.name, tracks=res.tracks))
    _, stats = tune_diff_skew(b, res, cs, judge, SmoothConfig())
    fr = stats["fail_reason"]["USB_DP|USB_DM"]
    assert fr["reason"] == "no-space"
    assert fr["candidate_segments"] == 0
    assert fr["short_branch_len_mil"] == pytest.approx(30.0)
    assert stats["pairs_ok"] == 0


def test_fail_reason_recorded_in_report_dict() -> None:
    b = _diff_board()
    cs = ConstraintsSet.from_board_defaults(b)
    res = RouteResult(b.name, tracks=[
        TrackSeg("USB_DP", 0, ((100, 200), (138, 200)), 8.0),
        TrackSeg("USB_DM", 0, ((100, 400), (1000, 400)), 8.0),
    ])
    _, rep = smooth_route(b, res, constraints=cs, cfg=SmoothConfig())
    frs = rep.diff_skew["fail_reason"]
    assert "USB_DP|USB_DM" in frs
    assert frs["USB_DP|USB_DM"]["lmin_mil"] == 52.0
    assert "short_branch_len_mil" in frs["USB_DP|USB_DM"]
    as_dict = rep.as_dict()
    assert "fail_reason" in as_dict["diff_skew"]
