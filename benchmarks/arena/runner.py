# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Algorithm arena runner (``gpurouter arena run``).

Runs one engine against a baseline (default: ``gpurouter-default``) on the
same public benchmark boards under identical rules, then applies the arena
hard gates from the v2.2 Plan A framework spec:

  1. ExactDRC ``0 / 0 / 0`` (clearance / connection / edge);
  2. zero external network requests + zero forbidden-client references +
     MITNC-1.0 compliance;
  3. at least one hard metric (route completion / via count / 45-degree
     compliance / end-to-end wall clock) significantly better than the
     baseline with no regression on the others.

Outputs a deterministic JSON scorecard and a Markdown comparison report
(same run id -> same bytes, safe to attach to a PR).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ARENA_DIR = Path(__file__).resolve().parent
BOARDS_DIR = ARENA_DIR / "boards"
RESULTS_DIR = ARENA_DIR / "results"
REPO_ROOT = ARENA_DIR.parents[1]

#: Public benchmark boards: id -> repo-relative board file.
PUBLIC_BOARDS: Dict[str, str] = {
    "RP2040_4L_MIT": "benchmarks/arena/boards/RP2040_4L_MIT.board.json",
    "M2": "benchmarks/data/m2_cyberduck_board.json",
}

#: Regression tolerances for gate 3 (candidate vs baseline).
BETTER_COMPLETION_PP = 0.1     # route completion, percentage points
BETTER_VIA_RATIO = 0.95        # vias at <=95% of baseline counts as better
BETTER_45_PP = 1.0             # 45-degree compliance, percentage points
BETTER_WALL_RATIO = 0.90       # wall clock at <=90% counts as better


@dataclass
class BoardRun:
    board_id: str
    engine_id: str
    completion_pct: float = 0.0
    routed_tasks: int = 0
    total_tasks: int = 0
    via_count: int = 0
    deg45_rate: float = 0.0
    wall_sec: float = 0.0
    drc_counts: Dict[str, int] = field(default_factory=dict)
    drc_passed: bool = False
    error: str = ""
    #: Phase-3 bench extras, computed on the same route run but NOT serialized
    #: in as_dict() so the `arena run` report bytes stay unchanged; the bench
    #: (bench.py) reads them as attributes.
    corner_count: int = 0
    length_mil: float = 0.0
    first_violation: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "board_id": self.board_id,
            "engine_id": self.engine_id,
            "completion_pct": self.completion_pct,
            "routed_tasks": self.routed_tasks,
            "total_tasks": self.total_tasks,
            "via_count": self.via_count,
            "deg45_rate": round(self.deg45_rate, 4),
            "wall_sec": round(self.wall_sec, 3),
            "drc_counts": dict(self.drc_counts),
            "drc_passed": self.drc_passed,
            "error": self.error,
        }


def _deg45_compliance(result: Any) -> float:
    """Fraction of routed segments that are axis-aligned or exactly 45 degrees."""
    good = total = 0
    for track in getattr(result, "tracks", []) or []:
        pts = getattr(track, "pts", ()) or ()
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            dx, dy = abs(x1 - x0), abs(y1 - y0)
            total += 1
            if dx < 1e-9 or dy < 1e-9:
                good += 1
                continue
            ang = math.degrees(math.atan2(dy, dx))
            if abs(ang - 45.0) <= 0.5:
                good += 1
    return (good / total) if total else 1.0


def _is_turn(p_prev: Any, p_mid: Any, p_next: Any) -> bool:
    """True when the path changes direction at ``p_mid`` (2D cross != 0)."""
    ux, uy = p_mid[0] - p_prev[0], p_mid[1] - p_prev[1]
    vx, vy = p_next[0] - p_mid[0], p_next[1] - p_mid[1]
    return (ux * vy - uy * vx) != 0.0


def _corner_count(tracks: Any) -> int:
    """Number of direction changes (bends) across routed tracks.

    Convention-independent so whole-polyline engines and unit-segment engines
    score on the same scale: it counts (a) direction-changing interior
    vertices of each emitted polyline and (b) direction changes where two
    distinct segments of the same (net, layer) continue through a shared
    endpoint with exactly two segment-ends.  Pads / T-junctions (!= 2 ends)
    and collinear continuations are not bends.
    """
    from collections import defaultdict

    groups: Dict[Tuple[str, int], List[Any]] = defaultdict(list)
    for t in tracks or []:
        groups[(getattr(t, "net", ""), getattr(t, "layer", 0))].append(t)
    bends = 0
    for segs in groups.values():
        # (a) interior vertices inside one polyline
        for t in segs:
            pts = tuple(getattr(t, "pts", ()) or ())
            for i in range(1, len(pts) - 1):
                if _is_turn(pts[i - 1], pts[i], pts[i + 1]):
                    bends += 1
        # (b) continuation joins between distinct segments
        ends: Dict[Tuple[float, float], List[Tuple[int, int]]] = defaultdict(list)
        for idx, t in enumerate(segs):
            pts = tuple(getattr(t, "pts", ()) or ())
            if len(pts) < 2:
                continue
            ends[(round(pts[0][0], 3), round(pts[0][1], 3))].append((idx, 0))
            ends[(round(pts[-1][0], 3), round(pts[-1][1], 3))].append((idx, -1))
        for point, items in ends.items():
            if len(items) != 2 or items[0][0] == items[1][0]:
                continue  # pads / T-junctions / degenerate self-touch

            def away(item: Tuple[int, int]) -> Tuple[float, float]:
                idx, end = item
                pts = segs[idx].pts
                p = pts[1] if end == 0 else pts[-2]
                return (p[0] - point[0], p[1] - point[1])

            ua, ub = away(items[0]), away(items[1])
            if (ua[0] * ub[1] - ua[1] * ub[0]) != 0.0:
                bends += 1
    return bends


def run_engine_on_board(engine_id: str, board_path: Path, max_iters: int,
                        prefer_gpu: bool = False,
                        pitch_mil: float = 10.0) -> BoardRun:
    """Route one public board with one registry engine (pure in-process)."""
    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.drc.exact_drc import check_board_drc

    run = BoardRun(board_id=board_path.stem.split(".")[0], engine_id=engine_id)
    try:
        from gpurouter.core.plugin_bus import get_engine_registry
        try:
            from gpurouter.engine.pipeline import EngineConfig, create_default_bus
        except ImportError:  # pure open-source checkout: bundled stub contracts
            from gpurouter.core.plugin_bus import load_open_engine_contracts
            _open_contracts = load_open_engine_contracts()
            if _open_contracts is None:
                raise
            EngineConfig, _routing_engine, create_default_bus = _open_contracts
        from gpurouter.telemetry import get_progress

        bus = create_default_bus()
        board = bus.load_board(str(board_path))
        constraints = ConstraintsSet.from_board_defaults(board)
        cfg = EngineConfig(
            prefer_gpu=prefer_gpu,
            run_exact_drc=True,
            max_iters=max_iters,
            keep_manual_routes=True,
            # Arena uses one fixed, identical engine grid for every engine so
            # the comparison stays apples-to-apples and CPU-reproducible.
            pitch_mil=pitch_mil,
        )
        # Every engine - baseline included - resolves through the registry
        # adapter layer, so the arena code itself never imports closed code.
        engine = get_engine_registry().get(engine_id)
        if engine is None:
            run.error = f"未知布线引擎：{engine_id}"
            return run
        # v3: arena runs in the documented offline dev mode - the policy is
        # bound EXPLICITLY (never a silent DevUnrestricted downgrade), and the
        # framework-level license_guard preflight runs before any engine code.
        from gpurouter.core.license_guard import DevUnrestrictedPolicy
        from gpurouter.core.plugin_bus import license_preflight

        arena_policy = DevUnrestrictedPolicy()
        if hasattr(engine, "bind_runtime"):
            engine.bind_runtime(license_policy=arena_policy, progress=get_progress())
        license_preflight(arena_policy, board)
        t0 = time.perf_counter()
        result = engine.route(board, constraints, cfg, bus)
        run.wall_sec = time.perf_counter() - t0
        report = check_board_drc(board, result, include_fixed=False)
        counts = dict(report.summary_dict().get("counts", {}))
        run.drc_counts = counts
        run.drc_passed = bool(report.passed)
        routing = dict(getattr(result, "telemetry", {}).get("routing", {}) or {})
        total = int(routing.get("total_tasks") or board.connection_count())
        routed = int(routing.get("routed_tasks") or max(0, total - len(getattr(result, "unrouted_pairs", []) or [])))
        run.total_tasks = total
        run.routed_tasks = routed
        run.completion_pct = (100.0 * routed / total) if total else 100.0
        run.via_count = len(getattr(result, "vias", []) or [])
        run.deg45_rate = _deg45_compliance(result)
        own_tracks = list(getattr(result, "tracks", []) or [])
        run.corner_count = _corner_count(own_tracks)
        run.length_mil = round(sum(t.length_mil for t in own_tracks), 3)
        run.first_violation = report.violations[0].sub_type if report.violations else ""
    except Exception as exc:  # noqa: BLE001 - arena must always produce a report
        run.error = f"{type(exc).__name__}: {exc}"
    return run


def _engine_compliance_ok(engine_id: str) -> Dict[str, Any]:
    """Gate 2: offline-only + MITNC-1.0 + zero forbidden-client references."""
    from gpurouter.core.plugin_bus import get_engine_registry

    out: Dict[str, Any] = {"ok": True, "reasons": [], "engine_id": engine_id}
    record = get_engine_registry().record(engine_id)
    if record is None:
        return {"ok": False, "reasons": ["engine not found in registry"], "engine_id": engine_id}
    origin = Path(record.origin) if record.engine.engine_id != "gpurouter-default" else None
    if origin is not None and origin.suffix == ".py" and origin.is_file():
        try:
            import sys as _sys

            if str(REPO_ROOT) not in _sys.path:
                _sys.path.insert(0, str(REPO_ROOT))
            from scripts.compliance_scan import scan_path

            hits = [h["kind"] + ": " + h["line"] for h in scan_path(origin)]
            if hits:
                out["ok"] = False
                out["reasons"] = hits
        except Exception as exc:  # noqa: BLE001
            out["ok"] = False
            out["reasons"].append(f"compliance scan failed: {type(exc).__name__}: {exc}")
    return out


def _metric_compare(cand: BoardRun, base: BoardRun) -> Dict[str, Any]:
    """Gate 3: >=1 hard metric significantly better, none regressed."""
    better: List[str] = []
    worse: List[str] = []
    if cand.error or base.error:
        return {"ok": False, "better": [], "worse": [], "reason": "run error"}
    if cand.completion_pct >= base.completion_pct + BETTER_COMPLETION_PP:
        better.append("completion_pct")
    elif cand.completion_pct < base.completion_pct:
        worse.append("completion_pct")
    if cand.via_count <= base.via_count * BETTER_VIA_RATIO:
        better.append("via_count")
    elif cand.via_count > base.via_count:
        worse.append("via_count")
    if cand.deg45_rate >= base.deg45_rate + BETTER_45_PP / 100.0:
        better.append("deg45_rate")
    elif cand.deg45_rate < base.deg45_rate - 1e-9:
        worse.append("deg45_rate")
    if base.wall_sec > 0 and cand.wall_sec <= base.wall_sec * BETTER_WALL_RATIO:
        better.append("wall_sec")
    elif base.wall_sec > 0 and cand.wall_sec > base.wall_sec:
        worse.append("wall_sec")
    ok = bool(better) and not worse
    return {"ok": ok, "better": better, "worse": worse,
            "reason": "" if ok else ("no significant improvement" if not better
                                     else "regressed: " + ", ".join(worse))}


def resolve_board_paths(board_ids: List[str]) -> List[Path]:
    paths: List[Path] = []
    for bid in board_ids:
        rel = PUBLIC_BOARDS.get(bid)
        if rel is None:
            raise SystemExit(f"未知公开板：{bid}（可用：{', '.join(sorted(PUBLIC_BOARDS))}）")
        paths.append(REPO_ROOT / rel)
    return paths


def run_arena(engine_id: str, baseline_id: str = "gpurouter-default",
              boards: Optional[List[str]] = None, max_iters: int = 6,
              prefer_gpu: bool = False, out_dir: Optional[Path] = None,
              pitch_mil: float = 10.0) -> Path:
    """Run the arena and write the deterministic scorecards; returns report dir."""
    board_paths = resolve_board_paths(boards or sorted(PUBLIC_BOARDS))
    payload: Dict[str, Any] = {
        "engine_id": engine_id,
        "baseline_id": baseline_id,
        "boards": [p.name for p in board_paths],
        "max_iters": max_iters,
        "prefer_gpu": bool(prefer_gpu),
        "pitch_mil": pitch_mil,
        "candidate_runs": [],
        "baseline_runs": [],
        "gates": {},
    }
    for path in board_paths:
        payload["candidate_runs"].append(
            run_engine_on_board(engine_id, path, max_iters=max_iters, prefer_gpu=prefer_gpu,
                                pitch_mil=pitch_mil).as_dict())
        if baseline_id != engine_id:
            payload["baseline_runs"].append(
                run_engine_on_board(baseline_id, path, max_iters=max_iters, prefer_gpu=prefer_gpu,
                                    pitch_mil=pitch_mil).as_dict())

    # ---- hard gates -------------------------------------------------------
    drc_ok = all(r["drc_passed"] for r in payload["candidate_runs"]) and \
        not any(r["error"] for r in payload["candidate_runs"])
    compliance = _engine_compliance_ok(engine_id)
    metrics_ok = True
    metric_details: List[Dict[str, Any]] = []
    if baseline_id != engine_id:
        for cand, base in zip(payload["candidate_runs"], payload["baseline_runs"]):
            cand_run = BoardRun(board_id=cand["board_id"], engine_id=cand["engine_id"], **{
                k: v for k, v in cand.items() if k not in ("board_id", "engine_id")})
            base_run = BoardRun(board_id=base["board_id"], engine_id=base["engine_id"], **{
                k: v for k, v in base.items() if k not in ("board_id", "engine_id")})
            detail = _metric_compare(cand_run, base_run)
            detail["board_id"] = cand["board_id"]
            metric_details.append(detail)
        metrics_ok = all(d["ok"] for d in metric_details)
    payload["gates"] = {
        "exact_drc_zero": drc_ok,
        "compliance": compliance,
        "improvement": {"ok": metrics_ok, "details": metric_details},
        "all_pass": bool(drc_ok and compliance["ok"] and metrics_ok),
    }

    # ---- deterministic artifacts -----------------------------------------
    seed = json.dumps({k: payload[k] for k in ("engine_id", "baseline_id", "boards",
                                               "max_iters", "prefer_gpu", "pitch_mil")},
                      sort_keys=True)
    run_id = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    target = Path(out_dir) if out_dir else RESULTS_DIR / run_id
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.json").write_text(
        json.dumps({**payload, "run_id": run_id}, ensure_ascii=False, indent=1, sort_keys=True),
        encoding="utf-8")
    (target / "report.md").write_text(render_markdown(payload, run_id), encoding="utf-8")
    print(f"arena run {run_id} -> {target}")
    print(f"gates: {payload['gates']['all_pass']}")
    return target


def render_markdown(payload: Dict[str, Any], run_id: str) -> str:
    """Deterministic Markdown comparison scorecard."""
    lines: List[str] = [
        f"# GPURouter Algorithm Arena 成绩单 · run `{run_id}`",
        "",
        f"- 待测引擎：`{payload['engine_id']}`",
        f"- 基线引擎：`{payload['baseline_id']}`",
        f"- 公开板：{', '.join('`' + b + '`' for b in payload['boards'])}",
        f"- max_iters：{payload['max_iters']} · prefer_gpu：{payload['prefer_gpu']}",
        "",
        "| 板 | 引擎 | 布通率 % | 过孔 | 45° 合规率 | 墙钟 s | ExactDRC | ",
        "|---|---|---|---|---|---|---|",
    ]
    for run in payload["candidate_runs"] + payload["baseline_runs"]:
        drc = run["drc_counts"]
        triple = (drc.get("Clearance Error", 0), drc.get("Connection Error", 0),
                  drc.get("Edge Clearance", 0))
        lines.append(
            f"| {run['board_id']} | `{run['engine_id']}` | {run['completion_pct']:.2f} "
            f"| {run['via_count']} | {run['deg45_rate'] * 100:.2f}% "
            f"| {run['wall_sec']:.3f} | {triple[0]}/{triple[1]}/{triple[2]} |")
    gates = payload["gates"]
    lines += ["", "## 硬门槛判定", ""]
    lines.append(f"- ExactDRC 0/0/0：{'PASS' if gates['exact_drc_zero'] else 'FAIL'}")
    comp = gates["compliance"]
    lines.append(f"- 零外发 / MITNC-1.0 合规：{'PASS' if comp['ok'] else 'FAIL'}"
                 + ("" if comp["ok"] else "（" + "; ".join(comp["reasons"])[:300] + "）"))
    imp = gates["improvement"]
    lines.append(f"- 硬指标显著优于基线且无回退：{'PASS' if imp['ok'] else 'FAIL'}")
    for d in imp["details"]:
        lines.append(f"  - {d['board_id']}: better={d['better'] or '[]'}"
                     f" worse={d['worse'] or '[]'} {d['reason']}")
    lines += ["", f"- **总判定：{'PASS' if gates['all_pass'] else 'FAIL'}**", ""]
    return "\n".join(lines)
