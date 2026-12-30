# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Three-tier arena bench (``gpurouter arena bench``) — deliverable 5.

Scores one registered engine on three escalating tiers, all pure CPU and
offline, emitting one unified deterministic JSON scorecard:

- ``smoke``: built-in synthetic micro suite (zero external assets, seconds
  on CPU) covering five scenarios — direct connect, via layer change,
  obstacle detour, fine-pitch pads, differential pair.  Boards are built from
  the open ``core.ir`` contracts and every engine is invoked strictly through
  the ``RoutingEnginePlugin`` protocol (``route(board, constraints, config,
  bus)``) resolved from the registry adapter layer.
- ``fast`` / ``full``: reuse the existing public-board arena entry
  (``benchmarks.arena.runner.run_engine_on_board`` over ``PUBLIC_BOARDS``).
  The existing runner has no tier split, so the documented mapping is
  ``fast`` = the single canonical public board ``RP2040_4L_MIT`` and
  ``full`` = every ``PUBLIC_BOARDS`` entry (sorted).  Only 100% routed
  boards with ExactDRC ``0 / 0 / 0`` pass the gate.

The scorecard reports per case: completion, the ExactDRC triple, via count,
corner count (direction changes; convention-independent across whole-polyline
and unit-segment engines), 45-degree compliance, routed length (mil),
wall-clock milliseconds, relative-to-baseline deltas (baseline = the built-in
engine on the same board, pure CPU) and the first failure cause (first gate /
violation type that failed).  Key order is deterministic
(``sort_keys=True``); timing fields are the only run-to-run variance.

Errors are never silent: an unregistered engine / baseline yields an explicit
JSON error object and exit code 2.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

BENCH_SCHEMA = "gpurouter.arena.bench/1"
UNITS = "mil"
TIERS: Tuple[str, ...] = ("smoke", "fast", "full")
DEFAULT_BASELINE_ID = "gpurouter-default"

#: Pathfinder round budget: smoke stays seconds-level on CPU, public tiers
#: reuse the arena CLI `run` default (6).
SMOKE_MAX_ITERS = 2
PUBLIC_MAX_ITERS = 6

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Gate names in evaluation order for `failure_first_cause`.
_GATE_ORDER: Tuple[str, ...] = ("run_error", "exact_drc_zero", "full_completion")

_DRC_ZERO = {"clearance_error": 0, "connection_error": 0, "edge_clearance": 0}

#: Documented tier assumptions, emitted verbatim into every scorecard.
TIER_NOTES: Dict[str, str] = {
    "smoke": (
        "synthetic micro suite built from the open core.ir contracts (zero external "
        "assets); engines invoked through the RoutingEnginePlugin protocol; "
        "max_iters=2 keeps the whole tier seconds-level on CPU"
    ),
    "fast": (
        "single canonical public board RP2040_4L_MIT through the existing public-board "
        "entry (runner.run_engine_on_board); the runner has no tier split, so "
        "fast=single board is the documented phase-3 assumption; max_iters=6 (arena "
        "run default)"
    ),
    "full": (
        "every PUBLIC_BOARDS entry (sorted) through the existing public-board entry; "
        "max_iters=6 (arena run default); only 100% routed + ExactDRC 0/0/0 passes"
    ),
}


# --------------------------------------------------------------------------- #
# smoke scenario builders (deterministic synthetic boards, core.ir only)
# --------------------------------------------------------------------------- #

def _mk_pad(pid: int, ref: str, comp: str, pin: str, net: str, x: float, y: float,
            layers: Tuple[int, ...], w: float = 24.0, h: float = 24.0) -> Any:
    from shapely.geometry import box as shp_box

    from gpurouter.core.ir import Pad

    return Pad(pad_id=pid, ref=ref, component=comp, pin_number=pin, net=net,
               x=x, y=y, layers=tuple(layers), shape_geom=shp_box(x - w / 2.0, y - h / 2.0,
                                                                  x + w / 2.0, y + h / 2.0),
               drill_diameter=0.0, rotation_deg=0.0, padstack_name="pad0")


def _mk_board(name: str, num_layers: int, w: float = 800.0, h: float = 600.0) -> Any:
    from shapely.geometry import Polygon

    from gpurouter.core.ir import BoardIR, GlobalDesignRules, build_standard_stackup

    board = BoardIR(name=name, source_format="easyeda_json")
    board.outline = Polygon([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    board.layers = build_standard_stackup(num_layers)
    board.rules = GlobalDesignRules()
    return board


def scenario_direct_connect() -> Any:
    """Two same-layer pads of one net, one straight segment suffices."""
    board = _mk_board("smoke-direct-connect", 2)
    board.pads = [
        _mk_pad(0, "A.1", "A", "1", "N1", 200.0, 300.0, (0,)),
        _mk_pad(1, "B.1", "B", "1", "N1", 500.0, 300.0, (0,)),
    ]
    board.nets = {"N1": [0, 1]}
    return board


def scenario_via_layer_change() -> Any:
    """Pads on opposite outer layers of a 4-layer stack: a via is mandatory."""
    board = _mk_board("smoke-via-layer-change", 4)
    board.pads = [
        _mk_pad(0, "A.1", "A", "1", "N1", 200.0, 300.0, (0,)),
        _mk_pad(1, "B.1", "B", "1", "N1", 500.0, 300.0, (3,)),
    ]
    board.nets = {"N1": [0, 1]}
    return board


def scenario_obstacle_detour() -> Any:
    """A full-height keepout wall blocks the straight line: detour required."""
    from shapely.geometry import box as shp_box

    from gpurouter.core.ir import Keepout

    board = _mk_board("smoke-obstacle-detour", 2)
    board.pads = [
        _mk_pad(0, "A.1", "A", "1", "N1", 200.0, 300.0, (0,)),
        _mk_pad(1, "B.1", "B", "1", "N1", 600.0, 300.0, (0,)),
    ]
    board.nets = {"N1": [0, 1]}
    board.keepouts = [
        Keepout(layers=(0,), geom=shp_box(380.0, 100.0, 420.0, 500.0),
                net="", kind="all", clearance_override=None),
    ]
    return board


def scenario_fine_pitch_pads() -> Any:
    """Three parallel nets on a 25 mil pitch with 16 mil pads (9 mil gaps)."""
    board = _mk_board("smoke-fine-pitch-pads", 2)
    pads: List[Any] = []
    nets: Dict[str, List[int]] = {}
    pid = 0
    for row, net in enumerate(("N1", "N2", "N3")):
        y = 200.0 + row * 25.0
        pads.append(_mk_pad(pid, f"L{row}.a", f"L{row}", "1", net, 200.0, y, (0,), 16.0, 16.0))
        pid += 1
        pads.append(_mk_pad(pid, f"L{row}.b", f"L{row}", "2", net, 600.0, y, (0,), 16.0, 16.0))
        pid += 1
        nets[net] = [pid - 2, pid - 1]
    board.pads = pads
    board.nets = nets
    return board


def scenario_diff_pair() -> Any:
    """USB_DP / USB_DM as two parallel nets 24 mil apart (8 mil pad gap)."""
    board = _mk_board("smoke-diff-pair", 2)
    board.pads = [
        _mk_pad(0, "U1.DP", "U1", "1", "USB_DP", 200.0, 324.0, (0,), 16.0, 16.0),
        _mk_pad(1, "U2.DP", "U2", "1", "USB_DP", 600.0, 324.0, (0,), 16.0, 16.0),
        _mk_pad(2, "U1.DM", "U1", "2", "USB_DM", 200.0, 300.0, (0,), 16.0, 16.0),
        _mk_pad(3, "U2.DM", "U2", "2", "USB_DM", 600.0, 300.0, (0,), 16.0, 16.0),
    ]
    board.nets = {"USB_DP": [0, 1], "USB_DM": [2, 3]}
    return board


#: The five smoke scenarios, in fixed evaluation order.
SMOKE_CASES: Tuple[Tuple[str, Callable[[], Any]], ...] = (
    ("direct_connect", scenario_direct_connect),
    ("via_layer_change", scenario_via_layer_change),
    ("obstacle_detour", scenario_obstacle_detour),
    ("fine_pitch_pads", scenario_fine_pitch_pads),
    ("diff_pair", scenario_diff_pair),
)


def build_smoke_board(case: str) -> Any:
    """Build one smoke scenario board by its fixed case id."""
    for name, builder in SMOKE_CASES:
        if name == case:
            return builder()
    raise ValueError(f"unknown smoke scenario: {case!r} (available: "
                     f"{', '.join(name for name, _ in SMOKE_CASES)})")


def resolve_tier_cases(tier: str) -> List[Dict[str, Any]]:
    """Case list for one tier (documented mapping, deterministic order)."""
    from benchmarks.arena.runner import PUBLIC_BOARDS

    if tier == "smoke":
        return [{"case": name, "kind": "smoke_scenario"} for name, _ in SMOKE_CASES]
    if tier == "fast":
        return [{"case": "RP2040_4L_MIT", "kind": "public_board",
                 "path": REPO_ROOT / PUBLIC_BOARDS["RP2040_4L_MIT"]}]
    if tier == "full":
        return [{"case": board_id, "kind": "public_board",
                 "path": REPO_ROOT / rel}
                for board_id, rel in sorted(PUBLIC_BOARDS.items())]
    raise ValueError(f"unknown tier: {tier!r} (expected one of {', '.join(TIERS)})")


# --------------------------------------------------------------------------- #
# routing + metric extraction (same contract on both case kinds)
# --------------------------------------------------------------------------- #

def _route_once(engine_id: str, board: Any, max_iters: int, prefer_gpu: bool,
                pitch_mil: float) -> Tuple[Optional[Any], str]:
    """Route one in-memory board through the registry adapter layer.

    Same invocation contract as the public-board entry: DevUnrestricted
    policy bound explicitly, framework license preflight before any engine
    code, the arena CPU grid (pitch 10 mil) and keep_manual_routes.
    """
    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.core.license_guard import DevUnrestrictedPolicy
    from gpurouter.core.plugin_bus import get_engine_registry, license_preflight
    from gpurouter.engine.pipeline import EngineConfig, create_default_bus
    from gpurouter.telemetry import get_progress

    engine = get_engine_registry().get(engine_id)
    if engine is None:
        return None, f"unknown engine id: {engine_id}"
    try:
        bus = create_default_bus()
        constraints = ConstraintsSet.from_board_defaults(board)
        config = EngineConfig(prefer_gpu=prefer_gpu, run_exact_drc=True,
                              max_iters=max_iters, keep_manual_routes=True,
                              pitch_mil=pitch_mil)
        policy = DevUnrestrictedPolicy()
        if hasattr(engine, "bind_runtime"):
            engine.bind_runtime(license_policy=policy, progress=get_progress())
        license_preflight(policy, board)
        result = engine.route(board, constraints, config, bus)
        return result, ""
    except Exception as exc:  # noqa: BLE001 - a failed case must still score
        return None, f"{type(exc).__name__}: {exc}"


def _smoke_case_entry(engine_id: str, case: str, max_iters: int, prefer_gpu: bool,
                      pitch_mil: float) -> Dict[str, Any]:
    from gpurouter.drc.exact_drc import check_board_drc

    entry: Dict[str, Any] = {
        "case": case,
        "kind": "smoke_scenario",
        "engine_id": engine_id,
        "completion_pct": 0.0,
        "routed_tasks": 0,
        "total_tasks": 0,
        "via_count": 0,
        "corner_count": 0,
        "deg45_rate": 0.0,
        "length_mil": 0.0,
        "wall_ms": 0.0,
        "drc": dict(_DRC_ZERO),
        "first_violation": "",
        "error": "",
    }
    t0 = time.perf_counter()
    board = build_smoke_board(case)
    result, error = _route_once(engine_id, board, max_iters, prefer_gpu, pitch_mil)
    entry["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    if error:
        entry["error"] = error
        return entry
    tracks = list(getattr(result, "tracks", []) or [])
    vias = list(getattr(result, "vias", []) or [])
    entry["via_count"] = len(vias)
    from benchmarks.arena.runner import _corner_count, _deg45_compliance

    entry["corner_count"] = _corner_count(tracks)
    entry["length_mil"] = round(sum(t.length_mil for t in tracks), 3)
    entry["deg45_rate"] = round(_deg45_compliance(result), 4)
    routing = dict(getattr(result, "telemetry", {}).get("routing", {}) or {})
    total = int(routing.get("total_tasks") or board.connection_count())
    routed = int(routing.get("routed_tasks")
                 or max(0, total - len(getattr(result, "unrouted_pairs", []) or [])))
    entry["total_tasks"] = total
    entry["routed_tasks"] = routed
    entry["completion_pct"] = round(100.0 * routed / total, 2) if total else 100.0
    report = check_board_drc(board, result, include_fixed=False)
    entry["drc"] = {
        "clearance_error": int(report.counts.get("Clearance Error", 0)),
        "connection_error": int(report.counts.get("Connection Error", 0)),
        "edge_clearance": int(report.counts.get("Edge Clearance", 0)),
    }
    entry["first_violation"] = report.violations[0].sub_type if report.violations else ""
    return entry


def _public_case_entry(engine_id: str, case: str, board_path: Path, max_iters: int,
                       prefer_gpu: bool, pitch_mil: float) -> Dict[str, Any]:
    """Score one public board through the existing runner entry (same gates)."""
    from benchmarks.arena.runner import run_engine_on_board

    entry: Dict[str, Any] = {
        "case": case,
        "kind": "public_board",
        "engine_id": engine_id,
        "completion_pct": 0.0,
        "routed_tasks": 0,
        "total_tasks": 0,
        "via_count": 0,
        "corner_count": 0,
        "deg45_rate": 0.0,
        "length_mil": 0.0,
        "wall_ms": 0.0,
        "drc": dict(_DRC_ZERO),
        "first_violation": "",
        "error": "",
    }
    run = run_engine_on_board(engine_id, board_path, max_iters=max_iters,
                              prefer_gpu=prefer_gpu, pitch_mil=pitch_mil)
    entry["wall_ms"] = round(run.wall_sec * 1000.0, 1)
    if run.error:
        entry["error"] = run.error
        return entry
    entry["completion_pct"] = round(run.completion_pct, 2)
    entry["routed_tasks"] = int(run.routed_tasks)
    entry["total_tasks"] = int(run.total_tasks)
    entry["via_count"] = int(run.via_count)
    entry["corner_count"] = int(run.corner_count)
    entry["length_mil"] = round(run.length_mil, 3)
    entry["deg45_rate"] = round(run.deg45_rate, 4)
    counts = dict(run.drc_counts or {})
    entry["drc"] = {
        "clearance_error": int(counts.get("Clearance Error", 0)),
        "connection_error": int(counts.get("Connection Error", 0)),
        "edge_clearance": int(counts.get("Edge Clearance", 0)),
    }
    entry["first_violation"] = run.first_violation
    return entry


def _run_case(engine_id: str, case_spec: Dict[str, Any], max_iters: int,
              prefer_gpu: bool, pitch_mil: float) -> Dict[str, Any]:
    if case_spec["kind"] == "smoke_scenario":
        return _smoke_case_entry(engine_id, case_spec["case"], max_iters, prefer_gpu, pitch_mil)
    return _public_case_entry(engine_id, case_spec["case"], Path(case_spec["path"]),
                              max_iters, prefer_gpu, pitch_mil)


# --------------------------------------------------------------------------- #
# gates, deltas, scorecard
# --------------------------------------------------------------------------- #

def _gates(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    no_errors = all(not r["error"] for r in results)
    drc_zero = no_errors and all(r["drc"] == _DRC_ZERO for r in results)
    full = no_errors and all(r["completion_pct"] >= 100.0 for r in results)
    return {
        "no_errors": no_errors,
        "exact_drc_zero": drc_zero,
        "full_completion": full,
        "all_pass": bool(no_errors and drc_zero and full),
    }


def _failure_first_cause(results: List[Dict[str, Any]]) -> Optional[str]:
    """First gate / violation type that failed, in fixed gate order."""
    for r in results:
        if r["error"]:
            return f"run_error:{r['case']}:{r['error'][:120]}"
    for r in results:
        drc = r["drc"]
        if drc != _DRC_ZERO:
            cause = r["first_violation"]
            if not cause:
                cause = next(name for name, key in (
                    ("clearance_error", "clearance_error"),
                    ("connection_error", "connection_error"),
                    ("edge_clearance", "edge_clearance"),
                ) if drc[key])
            return f"exact_drc:{r['case']}:{cause}"
    for r in results:
        if r["completion_pct"] < 100.0:
            return f"completion:{r['case']}:{r['completion_pct']}"
    return None


def _delta(candidate: Dict[str, Any], baseline: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Relative-to-baseline diffs for one case (baseline = built-in engine)."""
    if baseline is None:
        return {"available": False, "note": "baseline_id == engine_id; deltas omitted"}
    if baseline.get("error"):
        return {"available": False,
                "note": f"baseline run failed: {baseline['error'][:120]}"}
    base_wall = float(baseline["wall_ms"])
    return {
        "available": True,
        "completion_pp": round(candidate["completion_pct"] - baseline["completion_pct"], 2),
        "via_count_diff": int(candidate["via_count"] - baseline["via_count"]),
        "corner_count_diff": int(candidate["corner_count"] - baseline["corner_count"]),
        "deg45_pp": round((candidate["deg45_rate"] - baseline["deg45_rate"]) * 100.0, 2),
        "length_mil_diff": round(candidate["length_mil"] - baseline["length_mil"], 3),
        "wall_ms_ratio": round(candidate["wall_ms"] / base_wall, 3) if base_wall > 0 else None,
    }


def _totals(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = sum(1 for r in results if not r["error"] and r["drc"] == _DRC_ZERO
             and r["completion_pct"] >= 100.0)
    return {
        "cases": len(results),
        "cases_ok": ok,
        "via_count": int(sum(r["via_count"] for r in results)),
        "corner_count": int(sum(r["corner_count"] for r in results)),
        "length_mil": round(sum(r["length_mil"] for r in results), 3),
        "completion_pct_min": round(min((r["completion_pct"] for r in results), default=0.0), 2),
        "wall_ms_sum": round(sum(r["wall_ms"] for r in results), 1),
    }


def _registry_engine_ids() -> List[str]:
    from gpurouter.core.plugin_bus import get_engine_registry

    return sorted(rec.engine.engine_id for rec in get_engine_registry().engines())


def _error_scorecard(tier: str, engine_id: str, code: str, message: str,
                     available: List[str]) -> Dict[str, Any]:
    return {
        "schema": BENCH_SCHEMA,
        "units": UNITS,
        "tier": tier,
        "engine_id": engine_id,
        "error": {
            "code": code,
            "message": message,
            "available": sorted(available),
        },
    }


def run_bench(engine_id: str, tier: str = "smoke",
              baseline_id: str = DEFAULT_BASELINE_ID,
              max_iters: Optional[int] = None, prefer_gpu: bool = False,
              pitch_mil: float = 10.0,
              out_path: Optional[Path] = None) -> Tuple[Dict[str, Any], int]:
    """Run one tier and return ``(scorecard, exit_code)``.

    Exit codes: ``0`` all gates pass, ``2`` gates failed or configuration
    error (the scorecard / error object is always produced — never silent).
    ``out_path`` additionally persists the JSON scorecard (UTF-8, no BOM).
    """
    t_start = time.perf_counter()
    if tier not in TIERS:
        raise ValueError(f"unknown tier: {tier!r} (expected one of {', '.join(TIERS)})")
    engine_ids = _registry_engine_ids()
    if engine_id not in engine_ids:
        return _error_scorecard(tier, engine_id, "engine_not_registered",
                                f"未知布线引擎：{engine_id}", engine_ids), 2
    if baseline_id != engine_id and baseline_id not in engine_ids:
        return _error_scorecard(tier, engine_id, "baseline_not_registered",
                                f"未知基线引擎：{baseline_id}", engine_ids), 2
    cases = resolve_tier_cases(tier)
    if max_iters is None:
        max_iters = SMOKE_MAX_ITERS if tier == "smoke" else PUBLIC_MAX_ITERS

    results = [_run_case(engine_id, spec, max_iters, prefer_gpu, pitch_mil)
               for spec in cases]
    baseline_skipped = baseline_id == engine_id
    baseline_results: List[Dict[str, Any]] = []
    if not baseline_skipped:
        baseline_results = [_run_case(baseline_id, spec, max_iters, prefer_gpu, pitch_mil)
                            for spec in cases]
    deltas = [_delta(cand, base) for cand, base in zip(results, baseline_results)]

    scorecard: Dict[str, Any] = {
        "schema": BENCH_SCHEMA,
        "units": UNITS,
        "tier": tier,
        "engine_id": engine_id,
        "baseline_id": baseline_id,
        "baseline_skipped": baseline_skipped,
        "prefer_gpu": bool(prefer_gpu),
        "pitch_mil": float(pitch_mil),
        "max_iters": int(max_iters),
        "cases": [r["case"] for r in results],
        "results": results,
        "baseline_results": baseline_results,
        "deltas": deltas,
        "totals": _totals(results),
        "gates": _gates(results),
        "failure_first_cause": _failure_first_cause(results),
        "tier_note": TIER_NOTES[tier],
        "wall_ms_total": round((time.perf_counter() - t_start) * 1000.0, 1),
    }
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(scorecard_json(scorecard), encoding="utf-8")
    return scorecard, (0 if scorecard["gates"]["all_pass"] else 2)


def scorecard_json(scorecard: Dict[str, Any]) -> str:
    """Deterministic scorecard JSON (sorted keys; timing fields are the only
    run-to-run variance)."""
    return json.dumps(scorecard, ensure_ascii=False, sort_keys=True, indent=1)


def render_human(scorecard: Dict[str, Any]) -> str:
    """Compact human-readable summary for terminal runs (non-JSON mode)."""
    if "error" in scorecard:
        err = scorecard["error"]
        return (f"arena bench ERROR [{err['code']}]: {err['message']} "
                f"(available: {', '.join(err['available'])})")
    lines = [
        f"arena bench tier={scorecard['tier']} engine={scorecard['engine_id']} "
        f"baseline={scorecard['baseline_id']} max_iters={scorecard['max_iters']}",
        "| case | completion % | vias | corners | 45deg | length mil | ExactDRC | wall ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in scorecard["results"]:
        drc = r["drc"]
        triple = f"{drc['clearance_error']}/{drc['connection_error']}/{drc['edge_clearance']}"
        lines.append(
            f"| {r['case']} | {r['completion_pct']:.2f} | {r['via_count']} "
            f"| {r['corner_count']} | {r['deg45_rate'] * 100:.2f}% "
            f"| {r['length_mil']:.1f} | {triple} | {r['wall_ms']:.0f} |")
    gates = scorecard["gates"]
    lines.append(f"gates: exact_drc_zero={gates['exact_drc_zero']} "
                 f"full_completion={gates['full_completion']} "
                 f"no_errors={gates['no_errors']} -> all_pass={gates['all_pass']}")
    cause = scorecard.get("failure_first_cause")
    if cause:
        lines.append(f"failure_first_cause: {cause}")
    lines.append(f"wall_total_ms: {scorecard['wall_ms_total']:.0f}")
    return "\n".join(lines)
