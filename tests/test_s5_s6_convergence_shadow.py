"""S5/S6 · read-only shadow convergence criterion (CPU-only, no router calls).

Design §3.2 defines C1–C4 as *continue* conditions (continue iff all four
hold); the shadow recommends a stop when any one is unmet.  Missing or
uninterpretable telemetry and a disabled gate must never stop the real loop.
Nothing here imports the production pathfinder loop or runs real routing / DRC.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.engine import _convergence_shadow as cs  # noqa: E402


def _telemetry(**overrides):
    """Baseline: iteration 3, all four *continue* conditions satisfied.

    Design §3.2: continue iff C1∧C2∧C3∧C4 all hold, so this baseline must
    yield ``should_stop_shadow=False`` (status=continue).
    """
    row = {
        "iter": 3,
        "conflicts": 150,
        "prev_conflicts": 237,
        "unrouted": 228,
        "prev_unrouted": 228,
        "completion": 0.97,
        "high_priority_rescuable": 1,  # C4 continue signal present (rescue available)
    }
    row.update(overrides)
    return row


def _eval(**overrides):
    return cs.evaluate_shadow(_telemetry(**overrides))


def test_all_four_conditions_pass_yields_continue() -> None:
    # Design §3.2: all four continue signals present -> run another round.
    verdict = _eval()
    assert verdict["should_stop_shadow"] is False
    assert verdict["status"] == cs.STATUS_CONTINUE
    assert verdict["reason"] == cs.REASON_CONTINUE
    assert set(verdict["conditions"].values()) == {"pass"}
    assert verdict["metrics"]["conflicts"] == 150
    assert verdict["metrics"]["reduction"] > 0.36
    assert verdict["unknown_fields"] == []


def test_truth_table_stop_is_negation_of_continue_conjunction() -> None:
    """Full 4-bit truth table: stop == not(c1 and c2 and c3 and c4).

    C1–C4 each get an independent, non-overriding toggle from the all-pass
    baseline (iteration 3 clears the C5 floor):
      C1: remaining work (conflicts=150, unrouted=228) vs none (0/0);
      C2: 237->150 (36.7%) vs 160->150 (6.25%, below 10%);
      C3: unrouted 228->228 vs 229->228 (regression);
      C4: rescuable=1 vs 0.
    """
    import itertools

    for c1, c2, c3, c4 in itertools.product((True, False), repeat=4):
        row = {
            "iter": 3,
            "conflicts": 150,
            "prev_conflicts": 237 if c2 else 160,
            "unrouted": 228 if c3 else 229,
            "prev_unrouted": 228,
            "completion": 1.0,
            "high_priority_rescuable": 1 if c4 else 0,
        }
        # C1 toggled by the work floor: default 1 (work present) vs a floor
        # above the observed work (no sufficient work -> continue signal off).
        thresholds = cs.ShadowThresholds(absolute_work_floor=1 if c1 else 1000)
        verdict = cs.evaluate_shadow(row, thresholds)
        expected_stop = not (c1 and c2 and c3 and c4)
        assert verdict["should_stop_shadow"] is expected_stop, (c1, c2, c3, c4)
        assert verdict["status"] == (cs.STATUS_STOP if expected_stop
                                     else cs.STATUS_CONTINUE), (c1, c2, c3, c4)


def test_insufficient_marginal_benefit_stops() -> None:
    # M4 serial tail: 160 -> 150 is 6.25 %, below the late 10 % threshold.
    # C2 is a continue condition; its failure (marginal benefit too small)
    # is a stop signal.
    verdict = _eval(conflicts=150, prev_conflicts=160)
    assert verdict["should_stop_shadow"] is True
    assert verdict["status"] == cs.STATUS_STOP
    assert verdict["reason"] == cs.REASON_C2_MARGINAL
    assert verdict["conditions"]["C2_marginal_benefit"] == "fail"
    assert verdict["metrics"]["reduction_threshold"] == 0.10


def test_early_iteration_uses_five_percent_threshold() -> None:
    # 100 -> 96 is 4 %, below the early 5 % threshold -> stop signal.
    early = _eval(iter=2, conflicts=96, prev_conflicts=100)
    assert early["should_stop_shadow"] is True
    assert early["status"] == cs.STATUS_STOP
    assert early["metrics"]["reduction_threshold"] == 0.05
    # 100 -> 94 is 6 %, enough for the early continue threshold.
    ok = _eval(iter=2, conflicts=94, prev_conflicts=100)
    assert ok["should_stop_shadow"] is False
    assert ok["status"] == cs.STATUS_CONTINUE


def test_connectivity_regression_stops() -> None:
    # M4 serial tail: 228 -> 229 while conflicts drop.  C3 (no regression)
    # is a continue condition; its failure is a stop signal.
    verdict = _eval(unrouted=229, prev_unrouted=228)
    assert verdict["should_stop_shadow"] is True
    assert verdict["status"] == cs.STATUS_STOP
    assert verdict["reason"] == cs.REASON_C3_CONNECTIVITY
    assert verdict["conditions"]["C3_connectivity_no_regression"] == "fail"


def test_high_priority_rescue_available_continues() -> None:
    # C4 continue signal: an unattempted high-priority rescue (rescuable=1)
    # is available, so the round should continue; no rescue (0) is a stop.
    verdict = _eval(high_priority_rescuable=1)
    assert verdict["should_stop_shadow"] is False
    assert verdict["status"] == cs.STATUS_CONTINUE
    assert cs.evaluate_shadow(_telemetry(high_priority_rescuable=0))[
        "should_stop_shadow"] is True
    no_rescue = _eval(high_priority_rescuable=0)
    assert no_rescue["status"] == cs.STATUS_STOP
    assert no_rescue["reason"] == cs.REASON_C4_NO_RESCUABLE
    assert no_rescue["reason"] == "stop_C4_no_high_priority_rescue_available"
    assert no_rescue["conditions"]["C4_high_priority_coverage"] == "fail"


def test_absolute_quantity_still_required() -> None:
    # No remaining work (c_t == 0 and u_t == 0) fails C1's absolute floor,
    # i.e. the "continue" conjunction is broken -> stop signal.
    verdict = _eval(conflicts=0, prev_conflicts=237, unrouted=0, completion=1.0)
    assert verdict["should_stop_shadow"] is True
    assert verdict["status"] == cs.STATUS_STOP
    assert verdict["reason"] == cs.REASON_C1_ABSOLUTE
    assert verdict["conditions"]["C1_absolute"] == "fail"
    assert verdict["conditions"]["C2_marginal_benefit"] == "pass"


def test_c5_min_iteration_blocks_stop() -> None:
    # iter=1 with a broken continue conjunction (no remaining work) still
    # cannot stop because of the C5 hard floor.
    verdict = _eval(iter=1, conflicts=0, prev_conflicts=237, unrouted=0,
                    prev_unrouted=228, completion=1.0)
    assert verdict["should_stop_shadow"] is False
    assert verdict["status"] == cs.STATUS_CONTINUE
    assert verdict["reason"] == cs.REASON_MIN_ITERATION
    assert verdict["conditions"]["C1_absolute"] == "fail"


def test_missing_field_yields_unknown_not_stop() -> None:
    for missing in ("iter", "conflicts", "prev_conflicts", "unrouted",
                    "prev_unrouted", "completion", "high_priority_rescuable"):
        row = _telemetry()
        row.pop(missing)
        verdict = cs.evaluate_shadow(row)
        assert verdict["should_stop_shadow"] is False, missing
        assert verdict["status"] == cs.STATUS_UNKNOWN, missing
        assert verdict["reason"] == cs.REASON_UNKNOWN, missing
        assert missing in verdict["unknown_fields"], missing


def test_uninterpretable_values_yield_unknown_not_stop() -> None:
    bad_values = [
        {"conflicts": -1},
        {"conflicts": 3.5},
        {"conflicts": True},
        {"conflicts": float("nan")},
        {"completion": 1.5},
        {"high_priority_rescuable": None},
        {"iter": "3"},
    ]
    for overrides in bad_values:
        verdict = _eval(**overrides)
        assert verdict["should_stop_shadow"] is False, overrides
        assert verdict["status"] == cs.STATUS_UNKNOWN, overrides
        assert verdict["reason"] == cs.REASON_UNKNOWN, overrides


def test_non_mapping_and_bad_thresholds_yield_unknown() -> None:
    for telemetry in (None, [], "not telemetry"):
        verdict = cs.evaluate_shadow(telemetry)
        assert verdict["should_stop_shadow"] is False
        assert verdict["status"] == cs.STATUS_UNKNOWN
    verdict = cs.evaluate_shadow(_telemetry(), cs.ShadowThresholds(early_reduction=2.0))
    assert verdict["should_stop_shadow"] is False
    assert verdict["status"] == cs.STATUS_UNKNOWN
    assert "thresholds" in verdict["unknown_fields"]


def test_iter_alias_conflict_warns_but_keeps_canonical_value(caplog) -> None:
    """A3: both iter/iteration with different values warn; canonical wins.

    The verdict (and therefore the stop criteria) is unchanged: it is exactly
    the verdict obtained from the canonical key alone.
    """
    row = _telemetry(iter=3, iteration=5)
    with caplog.at_level("WARNING", logger="gpurouter.engine._convergence_shadow"):
        verdict = cs.evaluate_shadow(row)
    assert "alias conflict" in caplog.text
    assert "iteration=5" in caplog.text and "iter=3" in caplog.text
    assert "using canonical iteration" in caplog.text
    assert verdict["metrics"]["iteration"] == 5
    assert verdict == cs.evaluate_shadow(_telemetry(iteration=5))


def test_only_one_iter_key_or_equal_values_do_not_warn(caplog) -> None:
    import copy

    row = _telemetry(iteration=3)
    row.pop("iter")
    with caplog.at_level("WARNING", logger="gpurouter.engine._convergence_shadow"):
        cs.evaluate_shadow(row)
        cs.evaluate_shadow(_telemetry(iter=3, iteration=3))
    assert "alias conflict" not in caplog.text
    assert row == copy.deepcopy(row)


def test_evaluate_shadow_does_not_mutate_input() -> None:
    row = _telemetry()
    pristine = dict(row)
    cs.evaluate_shadow(row)
    assert row == pristine


def test_snapshot_from_iter_record_is_read_only_and_keeps_gaps_unknown() -> None:
    it_rec = {"iter": 3, "conflicts": 150, "unrouted": 228}
    prev = {"conflicts": 237, "unrouted": 228}
    snapshot = cs.snapshot_from_iter_record(it_rec, prev)
    assert snapshot["iteration"] == 3
    assert snapshot["prev_conflicts"] == 237
    assert snapshot["completion"] is None
    assert snapshot["high_priority_rescuable"] is None
    assert cs.evaluate_shadow(snapshot)["status"] == cs.STATUS_UNKNOWN
    assert it_rec == {"iter": 3, "conflicts": 150, "unrouted": 228}


def test_default_gate_off_records_nothing(monkeypatch) -> None:
    monkeypatch.delenv(cs.ENV_CONVERGENCE_SHADOW, raising=False)
    assert cs.shadow_enabled() is False
    history = []
    assert cs.record_shadow(_telemetry(), history) is None
    assert history == []


def test_gate_on_records_without_changing_verdict(monkeypatch) -> None:
    monkeypatch.setenv(cs.ENV_CONVERGENCE_SHADOW, "1")
    assert cs.shadow_enabled() is True
    history = []
    record = cs.record_shadow(_telemetry(), history)
    assert record is not None
    assert history == [record]
    # baseline has all continue conditions met -> no stop recommended
    assert record["shadow"]["should_stop_shadow"] is False
    assert record["shadow"]["status"] == cs.STATUS_CONTINUE
    # Any value other than the literal "1" leaves the gate off.
    monkeypatch.setenv(cs.ENV_CONVERGENCE_SHADOW, "true")
    assert cs.shadow_enabled() is False
    assert cs.record_shadow(_telemetry(), history) is None
    assert history == [record]
