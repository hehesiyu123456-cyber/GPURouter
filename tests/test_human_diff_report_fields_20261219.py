"""B3 report-only fields of ``human_diff.apply_human_diff`` (pure CPU).

Verifies ``pairs_within_tol_before`` / ``pairs_within_tol_after`` /
``pairs_no_space`` / ``pair_details`` in three situations (all pairs within
tolerance, a pair with no serpentine space, a tuned pair), plus the
whole-board-rollback path.  Every assertion on pre-existing report fields is
a drift guard: those values must stay exactly as before this report-only
change.  Small boards are built the same way as ``test_stageb_diff_20261216``;
the real module is imported (no mirroring of its arithmetic).
"""
from __future__ import annotations

import importlib
import sys

import pytest

# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
from pathlib import Path as _Path
PKG = str(_Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)

from gpurouter.core.constraints import ConstraintsSet, NetConstraint  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, LayerSpec, RouteResult, TrackSeg,
)

hd = importlib.import_module("gpurouter.engine.human_diff")

REPORT_ONLY_FIELDS = ("pairs_within_tol_before", "pairs_within_tol_after",
                      "pairs_no_space", "pair_details")


def _mini_board(nets):
    rules = GlobalDesignRules(clearance_track_track=1.0, clearance_pad_track=1.0,
                              clearance_copper_edge=1.0)
    return BoardIR(
        name="mini", nets={n: [] for n in nets},
        layers=[LayerSpec(0, "TopLayer", 1), LayerSpec(1, "BottomLayer", 2)],
        rules=rules,
    )


def _seg(net, layer, a, b, width=4.0):
    return TrackSeg(net, layer, (a, b), width)


def _assert_old_fields(rep, *, pairs_total, pairs_skinny, pairs_tuned,
                       pairs_reverted, skew_before, skew_after,
                       applied, reverted):
    """Drift guard: values identical to the pre-report-change implementation."""
    assert rep["enabled"] is True
    assert rep["pairs_total"] == pairs_total
    assert rep["pairs_skinny"] == pairs_skinny
    assert rep["pairs_tuned"] == pairs_tuned
    assert rep["pairs_reverted"] == pairs_reverted
    assert rep["skew_before"] == skew_before
    assert rep["skew_after"] == skew_after
    assert rep["applied"] is applied
    assert rep["reverted"] is reverted
    assert rep["drc_before"] == {"clearance": 0, "dangling": 0,
                                 "unconnected": 0, "connection": 0}


def _statuses(rep):
    return {d["pair"]: d["status"] for d in rep["pair_details"]}


# ---------------------------------------------------------------------------
def test_all_pairs_within_tolerance():
    """Two 100/200 mil pairs, both perfectly matched: no tuning at all."""
    board = _mini_board(("A_P", "A_N", "B_P", "B_N"))
    result = RouteResult(board_name="mini", tracks=[
        _seg("A_P", 0, (10.0, 10.0), (110.0, 10.0)),
        _seg("A_N", 0, (10.0, 50.0), (110.0, 50.0)),
        _seg("B_P", 1, (10.0, 10.0), (210.0, 10.0)),
        _seg("B_N", 1, (10.0, 50.0), (210.0, 50.0)),
    ], vias=[])

    out, rep = hd.apply_human_diff(board, result, enabled=True)

    # Old fields: exactly as before the report-only change.
    _assert_old_fields(rep, pairs_total=2, pairs_skinny=0, pairs_tuned=0,
                       pairs_reverted=0, skew_before={}, skew_after={},
                       applied=False, reverted=False)
    assert out is result                       # routing untouched
    assert rep["reason"] == "all-pairs-within-tol"

    assert rep["pairs_within_tol_before"] == 2
    assert rep["pairs_within_tol_after"] == 2
    assert rep["pairs_no_space"] == 0
    # v2 (2026-12-19): every entry also lists the meanders on its branch; none here.
    # Skew rule (2026-12-19): every entry also carries the same skew under its own
    # name (net_skew_*), the total-length skew, and the two lengths of each branch.
    added = {"net_skew_before": 0.0, "net_skew_after": 0.0,
             "total_length_skew_before": 0.0, "total_length_skew_after": 0.0,
             "escape_stub_mil": [0.0, 0.0]}
    assert rep["pair_details"] == [
        {"pair": "A_", "tol_mil": 5.0, "skew_before": 0.0,
         "skew_after": 0.0, "status": "within", "meanders": [], "meander_segments": 0,
         **added, "net_length_mil": [100.0, 100.0]},
        {"pair": "B_", "tol_mil": 5.0, "skew_before": 0.0,
         "skew_after": 0.0, "status": "within", "meanders": [], "meander_segments": 0,
         **added, "net_length_mil": [200.0, 200.0]},
    ]
    assert set(rep) >= set(REPORT_ONLY_FIELDS)


def test_pair_with_no_serpentine_space():
    """One matched pair + one 20 mil-skew pair blocked by a wide foreign net.

    ``_candidate_segments`` and the single-net ExactDRC both reject any
    meander, so ``pair_added <= 0`` and the pair is left untouched: this is the
    code's genuine "no space" case, the same set that bumps ``pairs_reverted``.
    """
    board = _mini_board(("OK_P", "OK_N", "NS_P", "NS_N", "OTHER"))
    result = RouteResult(board_name="mini", tracks=[
        _seg("OK_P", 1, (10.0, 200.0), (110.0, 200.0)),
        _seg("OK_N", 1, (10.0, 240.0), (110.0, 240.0)),
        _seg("NS_P", 0, (10.0, 10.0), (30.0, 10.0)),
        _seg("NS_N", 0, (10.0, 40.0), (50.0, 40.0)),
        _seg("OTHER", 0, (10.0, 18.0), (50.0, 18.0), width=40.0),
    ], vias=[])

    out, rep = hd.apply_human_diff(board, result, enabled=True)

    # Old fields: the blocker is pre-existing clearance noise in drc_before;
    # the important guards are the pair counters and skew maps.
    assert rep["pairs_total"] == 2
    assert rep["pairs_skinny"] == 1
    assert rep["pairs_tuned"] == 0
    assert rep["pairs_reverted"] == 1
    assert rep["skew_before"] == {"NS_": 20.0}
    assert rep["skew_after"] == {}
    assert rep["applied"] is False and rep["reverted"] is False
    assert rep["reason"] == "no-legal-meander"
    assert out is result
    assert [s for s in out.tracks if s.net == "NS_P"][0].pts == result.tracks[2].pts

    assert rep["pairs_within_tol_before"] == 1
    assert rep["pairs_within_tol_after"] == 1
    assert rep["pairs_no_space"] == 1
    assert rep["pairs_no_space"] == rep["pairs_reverted"]
    assert _statuses(rep) == {"NS_": "no_space", "OK_": "within"}
    ns = [d for d in rep["pair_details"] if d["pair"] == "NS_"][0]
    # v2 (2026-12-19): a no_space pair lists no meanders (both sides were tried).
    # Skew rule (2026-12-19): no pad on this board, so net and total skew are the same.
    assert ns == {"pair": "NS_", "tol_mil": 5.0, "skew_before": 20.0,
                  "skew_after": 20.0, "status": "no_space",
                  "meanders": [], "meander_segments": 0,
                  "net_skew_before": 20.0, "net_skew_after": 20.0,
                  "total_length_skew_before": 20.0, "total_length_skew_after": 20.0,
                  "net_length_mil": [20.0, 40.0], "escape_stub_mil": [0.0, 0.0]}


def test_tuned_pair_reaches_tolerance():
    """One matched pair + one 20 mil-skew pair with room for a trombone."""
    board = _mini_board(("OK_P", "OK_N", "TU_P", "TU_N"))
    result = RouteResult(board_name="mini", tracks=[
        _seg("OK_P", 1, (10.0, 200.0), (110.0, 200.0)),
        _seg("OK_N", 1, (10.0, 240.0), (110.0, 240.0)),
        _seg("TU_P", 0, (10.0, 10.0), (210.0, 10.0)),
        _seg("TU_N", 0, (10.0, 40.0), (230.0, 40.0)),
    ], vias=[])

    out, rep = hd.apply_human_diff(board, result, enabled=True)

    # Old fields: exactly as before the report-only change.
    _assert_old_fields(rep, pairs_total=2, pairs_skinny=1, pairs_tuned=1,
                       pairs_reverted=0, skew_before={"TU_": 20.0},
                       skew_after={"TU_": 4.05}, applied=True, reverted=False)
    assert out is not result                   # only the routing result differs
    assert out.tracks[0].pts == result.tracks[0].pts   # matched pair untouched

    assert rep["pairs_within_tol_before"] == 1
    assert rep["pairs_within_tol_after"] == 2
    assert rep["pairs_no_space"] == 0
    assert _statuses(rep) == {"OK_": "within", "TU_": "tuned"}
    # pair_details skew keys mirror the loop's base names, with per-pair tol.
    assert {(d["pair"], d["tol_mil"], d["skew_before"]) for d in rep["pair_details"]} == {
        ("OK_", 5.0, 0.0), ("TU_", 5.0, 20.0)}
    tuned = [d for d in rep["pair_details"] if d["pair"] == "TU_"][0]
    assert tuned["skew_after"] == rep["skew_after"]["TU_"]
    assert tuned["skew_after"] <= tuned["tol_mil"]


def test_customer_tolerance_and_pair_name_with_constraints():
    """``pair`` is the ``P|N`` base and tol comes from max_skew_mil."""
    board = _mini_board(("HDMI_TX0_P", "HDMI_TX0_N"))
    cs = ConstraintsSet(per_net={
        "HDMI_TX0_P": NetConstraint(net="HDMI_TX0_P",
                                    diff_partner="HDMI_TX0_N", max_skew_mil=20.0),
        "HDMI_TX0_N": NetConstraint(net="HDMI_TX0_N",
                                    diff_partner="HDMI_TX0_P", max_skew_mil=20.0),
    })
    # 30 mil skew, beyond the 20 mil customer tolerance -> tuned.
    result = RouteResult(board_name="mini", tracks=[
        _seg("HDMI_TX0_P", 0, (10.0, 10.0), (200.0, 10.0)),
        _seg("HDMI_TX0_N", 0, (10.0, 40.0), (230.0, 40.0)),
    ], vias=[])

    out, rep = hd.apply_human_diff(board, result, enabled=True, constraints=cs)

    assert rep["pairs_total"] == 1
    assert rep["pairs_skinny"] == 1
    assert rep["pairs_tuned"] == 1
    assert rep["pairs_reverted"] == 0
    assert rep["pairs_within_tol_before"] == 0
    assert rep["pairs_no_space"] == 0
    detail = rep["pair_details"][0]
    assert detail["pair"] == "HDMI_TX0_P|HDMI_TX0_N"
    assert detail["tol_mil"] == 20.0
    assert detail["skew_before"] == 30.0
    assert detail["status"] == "tuned"
    assert detail["skew_after"] == rep["skew_after"]["HDMI_TX0_P|HDMI_TX0_N"]
    # A tuned pair need not necessarily end within tolerance: the meander swing
    # is capped, so a 30 mil skew on a short segment may only drop to ~27 mil.
    assert detail["skew_after"] < detail["skew_before"]
    assert rep["pairs_within_tol_after"] == (
        1 if detail["skew_after"] <= detail["tol_mil"] else 0)
    assert out is not result

    # The same skew with a 40 mil customer tolerance starts within tolerance.
    cs.per_net["HDMI_TX0_P"].max_skew_mil = 40.0
    cs.per_net["HDMI_TX0_N"].max_skew_mil = 40.0
    out2, rep2 = hd.apply_human_diff(board, result, enabled=True, constraints=cs)
    assert rep2["pairs_within_tol_before"] == 1
    assert rep2["pairs_within_tol_after"] == 1
    assert rep2["pairs_no_space"] == 0
    assert rep2["pair_details"][0]["tol_mil"] == 40.0
    assert rep2["pair_details"][0]["status"] == "within"
    assert out2 is result


def test_missing_branch_is_invalid_and_not_within():
    """A pair with a zero-length branch is skipped and never counted as within."""
    board = _mini_board(("Z_P", "Z_N"))
    result = RouteResult(board_name="mini", tracks=[
        _seg("Z_P", 0, (10.0, 10.0), (110.0, 10.0)),
    ], vias=[])

    out, rep = hd.apply_human_diff(board, result, enabled=True)

    assert rep["pairs_total"] == 1
    assert rep["pairs_skinny"] == 0
    assert rep["pairs_tuned"] == 0
    assert rep["pairs_reverted"] == 0
    assert rep["skew_before"] == {} and rep["skew_after"] == {}
    assert out is result
    assert rep["pairs_within_tol_before"] == 0
    assert rep["pairs_within_tol_after"] == 0
    assert rep["pairs_no_space"] == 0
    assert rep["pair_details"] == [
        {"pair": "Z_", "tol_mil": 5.0, "skew_before": 100.0,
         "skew_after": 100.0, "status": "invalid",
         "meanders": [], "meander_segments": 0,
         # skew rule (2026-12-19): the N branch has no track at all, so its two
         # lengths are 0 and neither rule counts the pair as within.
         "net_skew_before": 100.0, "net_skew_after": 100.0,
         "total_length_skew_before": 100.0, "total_length_skew_after": 100.0,
         "net_length_mil": [100.0, 0.0], "escape_stub_mil": [0.0, 0.0]},
    ]
    assert rep["total_length_pairs_within_tol_before"] == 0
    assert rep["total_length_pairs_within_tol_after"] == 0
    assert rep["pairs_all_escape_stubs"] == 0


def test_no_pairs_and_disabled_report_empty_new_fields(monkeypatch):
    """Early returns also carry the four fields, with zero/empty values."""
    board = _mini_board(("A", "B"))
    result = RouteResult(board_name="mini", tracks=[
        _seg("A", 0, (10.0, 10.0), (110.0, 10.0))], vias=[])
    out, rep = hd.apply_human_diff(board, result, enabled=True)
    assert out is result
    assert rep["pairs_total"] == 0 and rep["reason"] == "no-diff-pairs"
    for field in REPORT_ONLY_FIELDS:
        assert field in rep
    assert rep["pairs_within_tol_before"] == 0
    assert rep["pairs_within_tol_after"] == 0
    assert rep["pairs_no_space"] == 0
    assert rep["pair_details"] == []

    out2, rep2 = hd.apply_human_diff(board, result, enabled=False)
    assert out2 is result and rep2["reason"] == "disabled"
    for field in REPORT_ONLY_FIELDS:
        assert field in rep2
    assert rep2["pair_details"] == []


def test_whole_board_rollback_reports_returned_state(monkeypatch):
    """On board-level ExactDRC regression the new fields describe the original
    result that is actually returned: before == after and tuned -> no_space.
    The legacy skew_after map is intentionally left with the pre-rollback edit
    value (old behaviour, unchanged) — only the new fields are recomputed.
    """
    board = _mini_board(("DP", "DN"))
    result = RouteResult(board_name="mini", tracks=[
        _seg("DP", 0, (10.0, 10.0), (210.0, 10.0)),
        _seg("DN", 0, (10.0, 40.0), (230.0, 40.0)),
    ], vias=[])

    real_judge_board = hd.judge_board
    calls = []

    def fake_board_judge(b, r):
        counts = real_judge_board(b, r)
        calls.append(counts)
        if len(calls) == 2:      # board-level confirmation after tuning
            return dict(counts, clearance=counts.get("clearance", 0) + 1)
        return counts

    monkeypatch.setattr(hd, "judge_board", fake_board_judge)
    try:
        out, rep = hd.apply_human_diff(board, result, enabled=True)
    finally:
        monkeypatch.setattr(hd, "judge_board", real_judge_board)

    assert out is result                       # whole-board rollback
    assert rep["reverted"] is True and rep["applied"] is False
    assert rep["pairs_total"] == 1
    assert rep["pairs_skinny"] == 1
    assert rep["pairs_tuned"] == 1              # pre-rollback edit count preserved
    assert rep["pairs_reverted"] == 0           # old counter unchanged
    assert rep["skew_before"] == {"D": 20.0}
    assert rep["skew_after"] == {"D": 4.05}     # legacy map unchanged on rollback

    assert rep["pairs_within_tol_before"] == 0
    assert rep["pairs_within_tol_after"] == 0   # == before, per rollback state
    assert rep["pairs_no_space"] == 1
    assert rep["pair_details"] == [
        {"pair": "D", "tol_mil": 5.0, "skew_before": 20.0,
         "skew_after": 20.0, "status": "no_space",
         # v2 (2026-12-19): the entry describes the returned (original) tracks,
         # so the meanders that were rolled back are not listed either.
         "meanders": [], "meander_segments": 0,
         # skew rule (2026-12-19): the input lengths survive the rollback.
         "net_skew_before": 20.0, "net_skew_after": 20.0,
         "total_length_skew_before": 20.0, "total_length_skew_after": 20.0,
         "net_length_mil": [200.0, 220.0], "escape_stub_mil": [0.0, 0.0]},
    ]
    assert rep["total_length_pairs_within_tol_before"] == 0
    assert rep["total_length_pairs_within_tol_after"] == 0


def test_report_is_json_serialisable():
    """The acceptance script reads the report from JSON — no custom objects."""
    import json

    board = _mini_board(("TU_P", "TU_N"))
    result = RouteResult(board_name="mini", tracks=[
        _seg("TU_P", 0, (10.0, 10.0), (210.0, 10.0)),
        _seg("TU_N", 0, (10.0, 40.0), (230.0, 40.0)),
    ], vias=[])
    _, rep = hd.apply_human_diff(board, result, enabled=True)
    decoded = json.loads(json.dumps(rep))
    for field in REPORT_ONLY_FIELDS:
        assert decoded[field] == rep[field]
