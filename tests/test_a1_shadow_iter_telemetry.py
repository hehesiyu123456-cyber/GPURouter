"""A1 · Shadow convergence telemetry wired into ``iter_history`` / stderr only.

Gate OFF must be a byte-for-byte no-op (records and stderr line unchanged).
Gate ON adds one append-only ``_shadow`` field to each ``iter_history`` row and
a stderr suffix, without touching the production break/continue loop or any
routing statistic.  CPU-only: no router / GPU / DRC / real board is involved.

Polarity is asserted here too: C1–C4 are CONTINUE conditions and
``should_stop_shadow = not(C1 and C2 and C3 and C4)`` (above the C5 floor);
the shadow verdict is never consumed by the loop.  Full 16-row truth table:
``scratch/task_convergence_shadow_20261212/收敛判据极性修正_二次独立只读复核_20261212.md`` §2.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.engine import _convergence_shadow as cs  # noqa: E402
from gpurouter.engine import pathfinder as pf  # noqa: E402


def _it_rec(**overrides):
    row = {
        "iter": 3,
        "rerouted": 12,
        "conflicts": 150,
        "unrouted": 228,
        "p_fac": 4.0,
        "sec": 1.23,
    }
    row.update(overrides)
    return row


# --- gate OFF: output must be unchanged ------------------------------------

def test_gate_off_shadow_helper_is_noop(monkeypatch) -> None:
    monkeypatch.delenv(cs.ENV_CONVERGENCE_SHADOW, raising=False)
    it_rec = _it_rec()
    prev = {"iter": 2, "conflicts": 237, "unrouted": 228}
    assert pf._shadow_record_for_iter(it_rec, prev) is None
    assert it_rec == _it_rec()  # no field added, no mutation


def test_non_literal_one_gate_values_keep_output_unchanged(monkeypatch) -> None:
    """Only the literal ``"1"`` enables the shadow (module contract)."""
    for value in ("0", "true", "yes", "01", ""):
        monkeypatch.setenv(cs.ENV_CONVERGENCE_SHADOW, value)
        it_rec = _it_rec()
        assert pf._shadow_record_for_iter(it_rec, None) is None
        assert it_rec == _it_rec()


def test_gate_off_iter_history_row_and_stderr_line_unchanged(monkeypatch) -> None:
    monkeypatch.delenv(cs.ENV_CONVERGENCE_SHADOW, raising=False)
    it_rec = _it_rec()
    history = []
    # Mimic the exact two A1 lines from the loop with the gate off.
    shadow = pf._shadow_record_for_iter(it_rec, None)
    if shadow is not None:  # pragma: no cover - gate off must skip this
        it_rec[pf._SHADOW_TELEMETRY_KEY] = shadow
    history.append(it_rec)
    line = pf._format_iter_line(
        "M4", it_rec["iter"], it_rec["rerouted"], it_rec["conflicts"],
        it_rec["unrouted"], it_rec["sec"], shadow,
    )
    assert history == [_it_rec()]
    assert pf._SHADOW_TELEMETRY_KEY not in it_rec
    assert line == (
        "  [M4 iter 03] rerouted= 12 -> conflicts=150, unrouted=228 (1.23s)"
    )


# --- gate ON: telemetry present, routing stats untouched --------------------

def test_gate_on_adds_shadow_field_without_changing_existing_fields(monkeypatch) -> None:
    monkeypatch.setenv(cs.ENV_CONVERGENCE_SHADOW, "1")
    it_rec = _it_rec()
    prev = {"iter": 2, "conflicts": 237, "unrouted": 228}
    shadow = pf._shadow_record_for_iter(it_rec, prev)
    assert shadow is not None
    assert pf._SHADOW_TELEMETRY_KEY not in it_rec  # helper is read-only
    it_rec[pf._SHADOW_TELEMETRY_KEY] = shadow

    # All pre-A1 fields survive verbatim; only one new key is appended.
    assert set(it_rec) == set(_it_rec()) | {pf._SHADOW_TELEMETRY_KEY}
    for key, value in _it_rec().items():
        assert it_rec[key] == value
    # Shadow field is a small telemetry dict, not a routing/DRC result.
    assert set(shadow) == {
        "status", "reason", "should_stop_shadow", "conditions", "unknown_fields",
    }
    assert isinstance(shadow["should_stop_shadow"], bool)


def test_gate_on_shadow_uses_snapshot_from_iter_record(monkeypatch) -> None:
    """The wiring reuses O(1) snapshot semantics: prev row supplies prev counts."""
    monkeypatch.setenv(cs.ENV_CONVERGENCE_SHADOW, "1")
    it_rec = _it_rec(iter=3, conflicts=150, unrouted=228)
    prev = {"iter": 2, "conflicts": 237, "unrouted": 228}
    shadow = pf._shadow_record_for_iter(it_rec, prev)
    assert shadow is not None
    snapshot = cs.snapshot_from_iter_record(it_rec, prev)
    verdict = cs.evaluate_shadow(snapshot)
    # completion / high_priority_rescuable are not per-iteration engine outputs:
    # they stay None -> honest unknown, never a fabricated stop or continue.
    assert verdict["status"] == cs.STATUS_UNKNOWN
    assert shadow["status"] == verdict["status"]
    assert shadow["reason"] == verdict["reason"]
    assert shadow["conditions"] == verdict["conditions"]
    assert shadow["unknown_fields"] == verdict["unknown_fields"]
    assert shadow["should_stop_shadow"] is False
    assert {"completion", "high_priority_rescuable"} <= set(verdict["unknown_fields"])
    # Counts were carried over from the existing rows.
    assert verdict["metrics"]["iteration"] == 3
    assert verdict["metrics"]["conflicts"] == 150
    assert verdict["metrics"]["prev_conflicts"] == 237
    assert verdict["metrics"]["unrouted"] == 228
    assert verdict["metrics"]["prev_unrouted"] == 228


def test_gate_on_stderr_suffix_is_telemetry_only(monkeypatch) -> None:
    monkeypatch.setenv(cs.ENV_CONVERGENCE_SHADOW, "1")
    it_rec = _it_rec()
    shadow = pf._shadow_record_for_iter(it_rec, None)
    assert shadow is not None
    line = pf._format_iter_line(
        "M4", it_rec["iter"], it_rec["rerouted"], it_rec["conflicts"],
        it_rec["unrouted"], it_rec["sec"], shadow,
    )
    # The pre-A1 prefix is intact (UI server scrapes it with _ITER_LINE_RE).
    assert line.startswith(
        "  [M4 iter 03] rerouted= 12 -> conflicts=150, unrouted=228 (1.23s)"
    )
    assert line.endswith(
        f" shadow={shadow['status']}/{shadow['should_stop_shadow']}"
    )
    # Gate ON never turns the flag into a decision record on the loop side.
    assert "break" not in line and "stop_loop" not in line


def test_shadow_record_does_not_affect_routing_stats(monkeypatch) -> None:
    """Adding the shadow field must not perturb any existing routing stat key."""
    monkeypatch.setenv(cs.ENV_CONVERGENCE_SHADOW, "1")
    it_rec = _it_rec()
    prev = {"iter": 2, "conflicts": 237, "unrouted": 228}
    pristine = dict(it_rec)
    # A routing-stats-shaped dict pointing at the same row the engine appends
    # to iter_history (the list holds the it_rec object, not a copy).
    stats = {
        "total_tasks": 400,
        "routed_tasks": 172,
        "unrouted_tasks": 228,
        "completion_pct": 43.0,
        "pathfinder_iters": [it_rec],
        "elapsed_sec": 9.87,
    }
    stats_snapshot = {k: (list(v) if isinstance(v, list) else v)
                      for k, v in stats.items()}
    shadow = pf._shadow_record_for_iter(it_rec, prev)
    assert shadow is not None
    it_rec[pf._SHADOW_TELEMETRY_KEY] = shadow
    # Routing totals / counters / completion are unchanged: the only delta is
    # inside the per-iteration telemetry row, which is an append-only field.
    for key in ("total_tasks", "routed_tasks", "unrouted_tasks",
                "completion_pct", "elapsed_sec"):
        assert stats[key] == stats_snapshot[key]
    assert stats["pathfinder_iters"][0][pf._SHADOW_TELEMETRY_KEY] == shadow
    for key, value in pristine.items():
        assert stats["pathfinder_iters"][0][key] == value


# --- polarity re-check at the wiring point (post historical inversion + C4 nit) ---

def test_wired_shadow_keeps_correct_polarity_and_c4_reason(monkeypatch) -> None:
    """Re-verify C1-C4 polarity at A1 integration time (do not trust memory)."""
    monkeypatch.setenv(cs.ENV_CONVERGENCE_SHADOW, "1")
    # M4 tail from design §3.2: 160 -> 150 is 6.25% < 10% late threshold,
    # so C2 (a CONTINUE condition) fails and the shadow recommends stop.
    it_rec = _it_rec(conflicts=150, unrouted=228)
    prev = {"iter": 2, "conflicts": 160, "unrouted": 228}
    shadow = pf._shadow_record_for_iter(it_rec, prev)
    assert shadow is not None
    # With completion/rescuable absent the verdict is unknown, so the full
    # conjunction cannot be evaluated here; inject the anchors through a
    # snapshot built the same way but with explicit values to test polarity.
    snapshot = cs.snapshot_from_iter_record(
        it_rec, prev, completion=1.0, high_priority_rescuable=0,
    )
    verdict = cs.evaluate_shadow(snapshot)
    # should_stop_shadow = not(C1 and C2 and C3 and C4) (C5 satisfied: iter=3).
    expected = not all(
        v == "pass" for v in verdict["conditions"].values()
    )
    assert verdict["should_stop_shadow"] is expected
    assert verdict["status"] == cs.STATUS_STOP
    assert verdict["reason"] == cs.REASON_C2_MARGINAL
    assert verdict["conditions"]["C2_marginal_benefit"] == "fail"
    # C4 reason nit fixed: stop reason describes NO rescue available, matching
    # c4 = (rescuable > 0) being a continue condition.
    no_rescue = cs.evaluate_shadow(
        cs.snapshot_from_iter_record(
            _it_rec(conflicts=150, unrouted=228),
            {"iter": 2, "conflicts": 237, "unrouted": 228},
            completion=1.0, high_priority_rescuable=0,
        )
    )
    assert no_rescue["reason"] == "stop_C4_no_high_priority_rescue_available"
    assert no_rescue["conditions"]["C4_high_priority_coverage"] == "fail"
    assert no_rescue["should_stop_shadow"] is True
