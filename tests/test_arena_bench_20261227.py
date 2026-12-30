"""arena bench deliverable 5: three-tier scoring contract tests.

Pure CPU, fully offline.  Covers:
1. the five smoke scenarios (fixed ids, deterministic synthetic boards);
2. smoke end-to-end: < 5 s wall clock, full scorecard field set, gates that
   intercept a non-0/0/0 result, failure_first_cause, baseline + deltas;
3. scorecard determinism (two runs -> same bytes modulo timing fields);
4. fast / full tiers go through the public-board entry (runner.PUBLIC_BOARDS);
5. error paths: unregistered engine / baseline -> explicit JSON error object
   + exit code 2; invalid tier raises;
6. gate / failure-cause pure logic (0/0/0 interception, error, completion);
7. CLI wiring (`gpurouter arena bench`) incl. --json and unknown-tier exits;
8. regression guard: `arena run` BoardRun.as_dict() bytes stay unchanged.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.arena.bench import (
    BENCH_SCHEMA,
    DEFAULT_BASELINE_ID,
    SMOKE_CASES,
    TIERS,
    build_smoke_board,
    render_human,
    resolve_tier_cases,
    run_bench,
    scorecard_json,
)

REPO = Path(__file__).resolve().parents[1]

CASE_ENTRY_KEYS = {
    "case", "kind", "engine_id", "completion_pct", "routed_tasks", "total_tasks",
    "via_count", "corner_count", "deg45_rate", "length_mil", "wall_ms",
    "drc", "first_violation", "error",
}
DELTA_KEYS = {"available", "completion_pp", "via_count_diff", "corner_count_diff",
              "deg45_pp", "length_mil_diff", "wall_ms_ratio"}


def _strip_timing(node):
    if isinstance(node, dict):
        return {k: _strip_timing(v) for k, v in node.items()
                if k not in ("wall_ms", "wall_ms_sum", "wall_ms_total", "wall_ms_ratio")}
    if isinstance(node, list):
        return [_strip_timing(x) for x in node]
    return node


# --------------------------------------------------------------------------- #
# smoke scenarios
# --------------------------------------------------------------------------- #

def test_smoke_case_registry_is_fixed() -> None:
    assert [name for name, _ in SMOKE_CASES] == [
        "direct_connect", "via_layer_change", "obstacle_detour",
        "fine_pitch_pads", "diff_pair",
    ]


@pytest.mark.parametrize("case", [name for name, _ in SMOKE_CASES])
def test_smoke_boards_deterministic_and_routable(case) -> None:
    b1 = build_smoke_board(case)
    b2 = build_smoke_board(case)
    assert b1.summary_dict() == b2.summary_dict()
    assert b1.outline.bounds == b2.outline.bounds
    assert [(p.x, p.y) for p in b1.pads] == [(p.x, p.y) for p in b2.pads]
    assert b1.routable_nets() and b1.connection_count() >= 1
    assert b1.num_layers >= 2 and b1.width_mil > 0 and b1.height_mil > 0


def test_resolve_tier_cases_mapping() -> None:
    assert [c["case"] for c in resolve_tier_cases("smoke")] == \
        [name for name, _ in SMOKE_CASES]
    assert [c["case"] for c in resolve_tier_cases("fast")] == ["RP2040_4L_MIT"]
    from benchmarks.arena.runner import PUBLIC_BOARDS

    assert [c["case"] for c in resolve_tier_cases("full")] == sorted(PUBLIC_BOARDS)
    for spec in resolve_tier_cases("full"):
        assert (REPO / PUBLIC_BOARDS[spec["case"]]).is_file()
        assert spec["kind"] == "public_board"
    with pytest.raises(ValueError):
        resolve_tier_cases("nope")


# --------------------------------------------------------------------------- #
# smoke end-to-end
# --------------------------------------------------------------------------- #

def test_smoke_run_end_to_end_under_5s() -> None:
    t0 = time.perf_counter()
    scorecard, code = run_bench("reference-stub", tier="smoke")
    wall = time.perf_counter() - t0
    assert wall < 5.0, f"smoke tier took {wall:.2f}s"
    assert code == 2  # the stub intentionally violates clearance
    assert scorecard["schema"] == BENCH_SCHEMA
    assert scorecard["units"] == "mil"
    assert scorecard["tier"] == "smoke"
    assert scorecard["engine_id"] == "reference-stub"
    assert scorecard["baseline_id"] == DEFAULT_BASELINE_ID
    assert scorecard["max_iters"] == 2
    assert scorecard["cases"] == [name for name, _ in SMOKE_CASES]
    assert len(scorecard["results"]) == 5
    for entry in scorecard["results"]:
        assert set(entry) == CASE_ENTRY_KEYS
        assert set(entry["drc"]) == {"clearance_error", "connection_error", "edge_clearance"}
    # The stub passes direct connect / fine pitch / diff pair but crosses the
    # keepout and cannot reach a bottom-layer pad.
    ok_cases = {r["case"] for r in scorecard["results"]
                if r["drc"] == {"clearance_error": 0, "connection_error": 0,
                                "edge_clearance": 0} and r["completion_pct"] >= 100.0}
    assert {"direct_connect", "fine_pitch_pads", "diff_pair"} <= ok_cases
    assert scorecard["totals"]["cases"] == 5
    assert scorecard["totals"]["cases_ok"] == len(ok_cases)
    gates = scorecard["gates"]
    assert gates["exact_drc_zero"] is False
    assert gates["all_pass"] is False
    assert scorecard["failure_first_cause"] == "exact_drc:via_layer_change:Unconnected Pin"
    # Baseline (built-in engine, CPU) ran on the same five boards.
    assert len(scorecard["baseline_results"]) == 5
    base_direct = scorecard["baseline_results"][0]
    assert base_direct["engine_id"] == "gpurouter-default"
    assert base_direct["completion_pct"] == 100.0
    assert base_direct["drc"] == {"clearance_error": 0, "connection_error": 0,
                                  "edge_clearance": 0}
    assert len(scorecard["deltas"]) == 5
    for delta in scorecard["deltas"]:
        assert delta["available"] is True
        assert DELTA_KEYS <= set(delta)


def test_smoke_scorecard_deterministic_bytes() -> None:
    card1, _ = run_bench("reference-stub", tier="smoke")
    card2, _ = run_bench("reference-stub", tier="smoke")
    # Same card -> same bytes; two runs -> identical modulo timing fields.
    assert scorecard_json(card1) == scorecard_json(card1)
    # Deterministic construction order (sort_keys applies at dump time).
    assert list(card1) == list(card2)
    assert _strip_timing(card1) == _strip_timing(card2)


def test_smoke_render_human_summary() -> None:
    card, _ = run_bench("reference-stub", tier="smoke")
    text = render_human(card)
    assert "tier=smoke" in text and "all_pass=False" in text
    assert "failure_first_cause:" in text
    err_card = {"error": {"code": "engine_not_registered", "message": "x",
                          "available": ["reference-stub"]}}
    assert "engine_not_registered" in render_human(err_card)


# --------------------------------------------------------------------------- #
# fast / full tiers through the public-board entry
# --------------------------------------------------------------------------- #

def test_fast_tier_single_public_board() -> None:
    scorecard, code = run_bench("reference-stub", tier="fast")
    assert scorecard["tier"] == "fast"
    assert scorecard["cases"] == ["RP2040_4L_MIT"]
    assert scorecard["results"][0]["kind"] == "public_board"
    assert scorecard["max_iters"] == 6
    # The stub crosses clearance on the real board: 0/0/0 gate intercepts.
    assert scorecard["gates"]["exact_drc_zero"] is False and code == 2
    assert scorecard["failure_first_cause"].startswith("exact_drc:")
    base = scorecard["baseline_results"][0]
    assert base["engine_id"] == "gpurouter-default"
    assert base["completion_pct"] == 100.0
    assert base["drc"] == {"clearance_error": 0, "connection_error": 0,
                           "edge_clearance": 0}


def test_full_tier_all_public_boards() -> None:
    from benchmarks.arena.runner import PUBLIC_BOARDS

    scorecard, _ = run_bench("reference-stub", tier="full", max_iters=2)
    assert scorecard["tier"] == "full"
    assert scorecard["cases"] == sorted(PUBLIC_BOARDS)
    assert len(scorecard["results"]) == len(PUBLIC_BOARDS) == 2
    assert all(r["kind"] == "public_board" for r in scorecard["results"])
    assert len(scorecard["baseline_results"]) == 2


# --------------------------------------------------------------------------- #
# error paths
# --------------------------------------------------------------------------- #

def test_unregistered_engine_yields_json_error_object() -> None:
    card, code = run_bench("no-such-engine", tier="smoke")
    assert code == 2
    assert card["error"]["code"] == "engine_not_registered"
    assert "reference-stub" in card["error"]["available"]
    assert "gpurouter-default" in card["error"]["available"]
    assert "results" not in card


def test_unknown_baseline_yields_json_error_object() -> None:
    card, code = run_bench("reference-stub", tier="smoke", baseline_id="nope")
    assert code == 2
    assert card["error"]["code"] == "baseline_not_registered"


def test_invalid_tier_raises() -> None:
    with pytest.raises(ValueError):
        run_bench("reference-stub", tier="nope")
    assert "smoke" in TIERS and "fast" in TIERS and "full" in TIERS


# --------------------------------------------------------------------------- #
# gate / failure-cause pure logic
# --------------------------------------------------------------------------- #

def _entry(case, drc=(0, 0, 0), completion=100.0, error=""):
    return {"case": case, "kind": "smoke_scenario", "engine_id": "e",
            "completion_pct": completion, "routed_tasks": 1, "total_tasks": 1,
            "via_count": 0, "corner_count": 0, "deg45_rate": 1.0,
            "length_mil": 10.0, "wall_ms": 1.0,
            "drc": {"clearance_error": drc[0], "connection_error": drc[1],
                    "edge_clearance": drc[2]},
            "first_violation": "Track to Track" if any(drc) else "",
            "error": error}


def test_gate_logic_zero_drc_interception() -> None:
    from benchmarks.arena.bench import _failure_first_cause, _gates

    clean = [_entry("a"), _entry("b")]
    gates = _gates(clean)
    assert gates["all_pass"] is True
    assert _failure_first_cause(clean) is None

    dirty = [_entry("a"), _entry("b", drc=(1, 0, 0))]
    gates = _gates(dirty)
    assert gates["exact_drc_zero"] is False and gates["all_pass"] is False
    assert _failure_first_cause(dirty) == "exact_drc:b:Track to Track"

    unconnected = [_entry("a", drc=(0, 2, 0))]
    assert _failure_first_cause(unconnected) == "exact_drc:a:Track to Track" \
        or _failure_first_cause(unconnected).startswith("exact_drc:a:")

    failed = [_entry("a"), _entry("b", error="ValueError: boom")]
    assert _failure_first_cause(failed) == "run_error:b:ValueError: boom"
    assert _gates(failed)["no_errors"] is False

    incomplete = [_entry("a", completion=90.0)]
    assert _failure_first_cause(incomplete) == "completion:a:90.0"
    assert _gates(incomplete)["full_completion"] is False


# --------------------------------------------------------------------------- #
# CLI wiring
# --------------------------------------------------------------------------- #

def test_cli_parser_bench_subcommand() -> None:
    from gpurouter.cli import build_parser

    args = build_parser().parse_args([
        "arena", "bench", "--engine", "reference-stub", "--tier", "fast",
        "--json", "--out", "card.json", "--max-iters", "3",
    ])
    assert args.engine == "reference-stub"
    assert args.tier == "fast"
    assert args.json is True
    assert args.out == "card.json"
    assert args.max_iters == 3
    assert args.baseline == "gpurouter-default"
    assert args.prefer_gpu is False
    args2 = build_parser().parse_args(["arena", "bench", "--engine", "reference-stub"])
    assert args2.tier == "smoke" and args2.json is False


def test_cli_bench_json_invocation(tmp_path, capsys) -> None:
    from gpurouter.cli import build_parser, cmd_arena_bench

    out_file = tmp_path / "card.json"
    args = build_parser().parse_args([
        "arena", "bench", "--engine", "reference-stub", "--tier", "smoke",
        "--json", "--out", str(out_file),
    ])
    code = cmd_arena_bench(args)
    assert code == 2
    text = capsys.readouterr().out
    card = json.loads(text)
    assert card["schema"] == BENCH_SCHEMA
    assert list(card) == sorted(card)  # deterministic key order on stdout
    persisted = json.loads(out_file.read_text(encoding="utf-8"))
    assert _strip_timing(persisted) == _strip_timing(card)


def test_cli_bench_unknown_tier_exits(tmp_path) -> None:
    from gpurouter.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args([
            "arena", "bench", "--engine", "reference-stub", "--tier", "nope",
        ])


# --------------------------------------------------------------------------- #
# regression guard: `arena run` artifacts stay unchanged
# --------------------------------------------------------------------------- #

def test_arena_run_boardrun_as_dict_unchanged() -> None:
    from benchmarks.arena.runner import BoardRun

    run = BoardRun(board_id="b", engine_id="e", corner_count=7, length_mil=123.5,
                   first_violation="Track to Track")
    assert set(run.as_dict()) == {
        "board_id", "engine_id", "completion_pct", "routed_tasks", "total_tasks",
        "via_count", "deg45_rate", "wall_sec", "drc_counts", "drc_passed", "error",
    }
    assert "corner_count" not in run.as_dict()
