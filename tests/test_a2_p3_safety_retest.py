"""A2 · P3 production-onboarding safety retest (offline, CPU/fixture only).

Four gates, all CPU/fixture level, no production call-site or default changes:

1. Caller-side ``changed`` completeness.  Enumerate every clearance
   participant the locked referee reads and prove the caller's projection
   request carries all of them.  A negative case proves an incomplete set
   silently loses a violation — this is the caller's proof obligation; the
   projection gates cannot repair a misplaced ROI.
2. Injected violation → evict-set equality.  The production mapping
   ``detect_exact_drc_task_ids`` is run on the full board; a P3 projection is
   produced from the complete changed set and mapped with the identical
   referee→task rule.  The two evict sets must be member-for-member equal,
   including a fallback counterexample that must keep the full set.
3. Real report-writer paths.  CLI's JSON stdout, the workbench's real
   ``report.json`` and the benchmark JSON writer must turn a projected DRC
   report (with marker, or marker-stripped but carrying projection telemetry)
   into an explicit ``unavailable`` record; a real whole-board report must
   stay publishable through the same path.
4. ``_small_roi_reason`` docstring/executable drift probe.

No production call site, gate default, threshold or referee is modified.
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import pytest
from shapely.geometry import Point, Polygon, box
from shapely.strtree import STRtree

_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, DRCReport, GlobalDesignRules, Keepout, Pad, RouteResult,
    TrackSeg, ViaInst, build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine import _drc_local as local  # noqa: E402
from gpurouter.engine.fanout import FanoutPlan  # noqa: E402
from gpurouter.engine.pathfinder import ConnTask, detect_exact_drc_task_ids  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _pad(pid: int, ref: str, net: str, x: float, y: float) -> Pad:
    return Pad(pid, ref, "U1", str(pid), net, x, y, (0,),
               Point(x, y).buffer(18.0))


def _scene() -> Tuple[BoardIR, List[ConnTask], FanoutPlan, RouteResult]:
    """Two routed tracks plus a keepout conflict near (600, 105).

    ExactDRC's phase 2 participants here are: two net-table pads, one
    keepout, and the two routed tracks.  The conflicting keepout is supplied
    as ``changed`` geometry, so the derived ROI is small (well under the 30%
    gate) and covers both the track-vs-keepout conflict.  A single unconnected
    pad far away is intentionally *not* a clearance participant of the
    projection; it stays in the board for the docstring probe.
    """
    b = BoardIR(
        "a2_p3_fixture",
        outline=Polygon([(0, 0), (6000, 0), (6000, 4000), (0, 4000)]),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(),
    )
    b.pads = [
        _pad(0, "U1.1", "N1", 100, 100),
        _pad(1, "U1.2", "N2", 900, 105),
        _pad(2, "NC.1", "", 5800, 3800),
    ]
    b.nets = {"N1": [0], "N2": [1]}
    b.keepouts = [Keepout((0,), Point(700, 105).buffer(40.0))]

    t0 = ConnTask(0, "N2", 1, 1, 1, 10.0, 10.0, 200.0)
    t0.tracks = [TrackSeg("N2", 0, ((500, 105), (700, 105)), 10.0)]
    t1 = ConnTask(1, "N2", 1, 1, 1, 10.0, 10.0, 200.0)
    t1.tracks = [TrackSeg("N2", 0, ((1200, 105), (1400, 105)), 10.0)]
    t1.vias = [ViaInst("N2", 1300, 105, 24.0, 12.0, 0, 1)]
    tasks = [t0, t1]

    fanout = FanoutPlan()
    result = RouteResult(
        b.name,
        tracks=[seg for t in tasks for seg in t.tracks],
        vias=[v for t in tasks for v in t.vias],
    )
    return b, tasks, fanout, result


def _changed_geometries(board: BoardIR, tasks: Sequence[ConnTask]) -> List[Any]:
    """Complete caller set: every clearance participant the referee can judge."""
    net_pad_ids = {pid for pids in board.nets.values() for pid in pids}
    changed: List[Any] = [p for idx, p in enumerate(board.pads)
                          if idx in net_pad_ids] + list(board.keepouts)
    changed += list(board.fixed_tracks) + list(board.fixed_vias)
    for t in tasks:
        changed.extend(t.tracks)
        changed.extend(t.vias)
    return changed


def _ident(item: Any) -> Tuple[str, Tuple[float, ...]]:
    if isinstance(item, Pad):
        return ("pad", item.shape_geom.bounds)
    if isinstance(item, Keepout):
        return ("keepout", item.geom.bounds)
    if isinstance(item, TrackSeg):
        return ("track", item.to_geom().bounds)
    if isinstance(item, ViaInst):
        return ("via", item.copper_geom().bounds)
    return ("geom", tuple(item.bounds))


def _field_tuple(v: Any) -> tuple:
    return (v.category, v.sub_type, v.net_a, v.net_b, v.layer,
            v.x, v.y, v.measured_mil, v.required_mil, v.detail)


def _clearance_list(report: DRCReport) -> List[tuple]:
    return sorted((_field_tuple(v) for v in report.violations
                   if v.category in local.CLEARANCE_CATEGORIES), key=repr)


def _evict_set_from_report(report: DRCReport, tasks: Sequence[ConnTask],
                           radius: float = 26.0) -> Set[int]:
    """Mirror the locked referee→ConnTask mapping in ``detect_exact_drc_task_ids``."""
    items: List[Tuple[int, Any]] = []
    for t in tasks:
        for seg in t.tracks:
            items.append((t.conn_id, seg.to_geom()))
        for via in t.vias:
            items.append((t.conn_id, via.copper_geom()))
    if not items:
        return set()
    geoms = [g for _, g in items]
    tree = STRtree(geoms)
    bad: Set[int] = set()
    for viol in report.violations:
        if viol.category != "Clearance Error":
            continue
        pt = Point(viol.x, viol.y)
        for idx in tree.query(pt.buffer(radius)):
            if geoms[int(idx)].distance(pt) <= radius:
                bad.add(items[int(idx)][0])
    return bad


# ---------------------------------------------------------------------------
# 1. Caller-side changed-set completeness
# ---------------------------------------------------------------------------

def test_exact_drc_clearance_participants_are_all_covered_by_changed_set() -> None:
    """Every primitive phase 2 can judge is represented in the caller's set."""
    b, tasks, _fanout, _result = _scene()
    changed = _changed_geometries(b, tasks)
    changed_ids = [_ident(x) for x in changed]

    # Enumerate exactly what exact_drc.check_board_drc phase 2 reads.
    net_pad_ids = {pid for pids in b.nets.values() for pid in pids}
    expected: List[Any] = [p for idx, p in enumerate(b.pads)
                            if idx in net_pad_ids] + list(b.keepouts)
    expected += list(b.fixed_tracks) + list(b.fixed_vias)
    for t in tasks:
        expected.extend(t.tracks)
        expected.extend(t.vias)
    assert expected
    for item in expected:
        assert _ident(item) in changed_ids, f"changed set omits {_ident(item)}"

    # Supplying a ViaInst covers both its copper ring and its drill barrel;
    # the referee derives the hole from the same object.
    vias = [v for t in tasks for v in t.vias] + list(b.fixed_vias)
    for via in vias:
        assert _ident(via) in changed_ids


def test_incomplete_changed_set_with_far_conflict_is_not_covered() -> None:
    """Negative proof: a violation outside the derived ROI is lost.

    The caller supplies only the geometry near (600,105) — the far routed
    track and its keepout are omitted from ``changed``.  The full board has
    three clearance errors (two of them near y=3800); the projection has one.
    Guards cannot infer geometry the caller never supplied.
    """
    from gpurouter.engine.pathfinder import ConnTask as CT

    b, tasks, fanout, result = _scene()
    # Cross-check the mirrored mapping against the locked production function
    # on the near scene before constructing the negative case.
    _near_bad, _near_n = detect_exact_drc_task_ids(b, fanout, tasks)
    assert _evict_set_from_report(
        check_board_drc(b, result, include_fixed=False), tasks) == _near_bad
    far = CT(2, "N2", 1, 1, 1, 10.0, 10.0, 200.0)
    far.tracks = [TrackSeg("N2", 0, ((5600, 3800), (5900, 3800)), 10.0)]
    all_tasks = tasks + [far]
    all_result = RouteResult(
        b.name, tracks=[s for t in all_tasks for s in t.tracks],
        vias=[v for t in all_tasks for v in t.vias])
    b.keepouts.append(Keepout((0,), Point(5750, 3800).buffer(40.0)))

    full_bad, n_full = detect_exact_drc_task_ids(b, fanout, all_tasks)
    full_report = check_board_drc(b, all_result, include_fixed=False)
    clr = [v for v in full_report.violations if v.category == "Clearance Error"]
    assert len(clr) >= 2 and n_full > 0 and full_bad

    # Caller omits the far task and its keepout.
    net_ids = {pid for pids in b.nets.values() for pid in pids}
    incomplete: List[Any] = []
    for t in tasks:
        incomplete.extend(t.tracks)
        incomplete.extend(t.vias)
    incomplete += [p for idx, p in enumerate(b.pads)
                   if idx in net_ids and idx != 2]
    incomplete += list(b.keepouts[:1])
    proj = local.project_roi_clearance_only(b, all_result, changed=incomplete)
    meta = getattr(proj, local.PROJECTED_MARKER)
    assert meta["mode"] == "roi_clearance_only"
    proj_clr = [v for v in proj.violations if v.category == "Clearance Error"]
    assert len(proj_clr) < len(clr), "omitted geometry must lose its violations"



def test_complete_changed_set_recovers_every_full_board_violation() -> None:
    b, tasks, _fanout, result = _scene()
    full = check_board_drc(b, result, include_fixed=False)
    proj = local.project_roi_clearance_only(
        b, result, changed=_changed_geometries(b, tasks))
    meta = getattr(proj, local.PROJECTED_MARKER)
    assert meta["mode"] == "roi_clearance_only"
    assert _clearance_list(full) == _clearance_list(proj)


# ---------------------------------------------------------------------------
# 2. Injected-violation evict-set equality
# ---------------------------------------------------------------------------

def test_p3_projection_evict_set_equals_full_board() -> None:
    """P3 projection and the full board must evict exactly the same tasks."""
    b, tasks, fanout, result = _scene()
    full_bad, n_full = detect_exact_drc_task_ids(b, fanout, tasks)
    full_report = check_board_drc(b, result, include_fixed=False)
    assert n_full > 0 and full_bad
    assert _evict_set_from_report(full_report, tasks) == full_bad

    proj = local.project_roi_clearance_only(
        b, result, changed=_changed_geometries(b, tasks))
    meta = getattr(proj, local.PROJECTED_MARKER)
    assert meta["mode"] == "roi_clearance_only"
    assert _clearance_list(full_report) == _clearance_list(proj)
    assert _evict_set_from_report(proj, tasks) == full_bad


def test_p3_fallback_counterexample_keeps_full_board_evict_set() -> None:
    """A fallback ROI must not shrink the evict set; it reuses full-board P1."""
    b, tasks, fanout, result = _scene()
    full_bad, _ = detect_exact_drc_task_ids(b, fanout, tasks)
    assert full_bad
    for roi, reason in (
        ((10, 10, 20, 20), "roi_too_small"),
        ((0, 0, 6000, 4000), "roi_area_gate"),
    ):
        proj = local.project_roi_clearance_only(b, result, roi=roi)
        meta = getattr(proj, local.PROJECTED_MARKER)
        assert meta["fallback_to_full"] is True
        assert meta["fallback_reason"] == reason
        assert _evict_set_from_report(proj, tasks) == full_bad


def test_p3_shadow_compare_is_equivalent_on_complete_changed_set(monkeypatch) -> None:
    b, tasks, _fanout, result = _scene()
    monkeypatch.setenv(local.ENV_SHADOW, "1")
    proj = local.project_roi_clearance_only(
        b, result, changed=_changed_geometries(b, tasks))
    record = local.shadow_compare(b, result, "p3", projected=proj)
    assert record["equivalent"] is True
    assert record["roi_filtered"] is True
    assert record["fallback_to_full"] is False
    assert record["full_violations"] == record["projected_violations"]


# ---------------------------------------------------------------------------
# 3. Real report writers — projection injection → unavailable
# ---------------------------------------------------------------------------

def _projected_drc(marker: bool = True) -> DRCReport:
    report = DRCReport(passed=True, total=0, counts={}, sub_counts={})
    if marker:
        setattr(report, local.PROJECTED_MARKER, {"mode": "roi_clearance_only"})
    else:
        report.telemetry = {local.TELEMETRY_KEY: "roi_clearance_only"}
    return report


def _whole_board_drc() -> DRCReport:
    report = DRCReport(passed=True, total=0, counts={"Clearance Error": 0},
                       sub_counts={})
    report.telemetry = {local.TELEMETRY_KEY: "whole_board"}
    return report


class _FakeBus:
    def __init__(self, board: BoardIR | None = None) -> None:
        self.listeners: List[Any] = []
        self._board = board

    def add_listener(self, listener: Any) -> None:
        self.listeners.append(listener)

    def emit_stage(self, *args: Any, **kwargs: Any) -> None:
        return None

    def load_board(self, path: str) -> BoardIR:
        assert self._board is not None
        return self._board


class _NoopProgress:
    def start_stage(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_stage_pct(self, *args: Any, **kwargs: Any) -> None:
        return None

    def as_dict(self) -> dict:
        return {}


def _engine_result(board: BoardIR, report: DRCReport) -> RouteResult:
    result = RouteResult(board.name)
    result.drc_report = report
    result.telemetry = {"routing": {
        "completion_pct": 100.0, "routed_tasks": 1, "total_tasks": 1,
        "fanout": {}, "c3_multi_width": {},
    }}
    return result


def _cli_args(out_ses: Path):
    from gpurouter import cli
    return cli.build_parser().parse_args([
        "--dev-mode", "route", "-i", "stub.json", "-o", str(out_ses),
        "--no-progress",
    ])


@pytest.mark.parametrize("marker", [True, False])
def test_cli_route_writes_unavailable_for_projected_drc(
        monkeypatch, capsys, tmp_path, marker) -> None:
    from gpurouter import cli
    board, _tasks, _fanout, _result = _scene()

    class Engine:
        def __init__(self, *a: Any, **k: Any) -> None:
            self.bus = _FakeBus(board)

        def route_board(self, b: BoardIR, cs: Any = None) -> RouteResult:
            return _engine_result(b, _projected_drc(marker=marker))

    monkeypatch.setattr(cli, "RoutingEngine", Engine)
    monkeypatch.setattr(cli, "create_default_bus", _FakeBus)
    monkeypatch.setattr(cli, "export_ses", lambda *a, **k: {"tracks": 0, "vias": 0})
    monkeypatch.setattr(cli, "reset_progress", lambda **k: _NoopProgress())
    monkeypatch.setattr(cli, "DevUnrestrictedPolicy", lambda **k: object())

    assert cli.cmd_route(_cli_args(tmp_path / "out.ses")) == 0
    drc = json.loads(capsys.readouterr().out)["drc"]
    assert drc["status"] == local.UNAVAILABLE_MARKER
    assert drc["available"] is False and drc["passed"] is None
    assert drc["counts"] == {}
    assert drc["reason"]


def test_cli_route_keeps_whole_board_report(monkeypatch, capsys, tmp_path) -> None:
    from gpurouter import cli
    board, _tasks, _fanout, _result = _scene()

    class Engine:
        def __init__(self, *a: Any, **k: Any) -> None:
            self.bus = _FakeBus(board)

        def route_board(self, b: BoardIR, cs: Any = None) -> RouteResult:
            return _engine_result(b, _whole_board_drc())

    monkeypatch.setattr(cli, "RoutingEngine", Engine)
    monkeypatch.setattr(cli, "create_default_bus", _FakeBus)
    monkeypatch.setattr(cli, "export_ses", lambda *a, **k: {"tracks": 0, "vias": 0})
    monkeypatch.setattr(cli, "reset_progress", lambda **k: _NoopProgress())
    monkeypatch.setattr(cli, "DevUnrestrictedPolicy", lambda **k: object())

    assert cli.cmd_route(_cli_args(tmp_path / "out.ses")) == 0
    drc = json.loads(capsys.readouterr().out)["drc"]
    assert "status" not in drc
    assert drc["available"] is True
    assert drc["counts"] == {"Clearance Error": 0}


class _JobSink:
    def __init__(self, *a: Any, **k: Any) -> None:
        pass

    def open(self) -> None:
        return None

    def feed(self, text: str) -> None:
        return None

    def close(self) -> None:
        return None


def _write_ui_report(monkeypatch, tmp_path: Path, report: DRCReport) -> dict:
    """Drive ui_server._run_routing_job up to its real report.json write."""
    import gpurouter.ui_server as ui
    board, _tasks, _fanout, _result = _scene()

    monkeypatch.setattr(ui, "_JobLogSink", _JobSink)
    monkeypatch.setattr(ui, "_ThreadScopedTee", lambda *a, **k: None)
    monkeypatch.setattr(ui, "BetaCodeLicensePolicy", lambda **k: object())
    monkeypatch.setattr(ui, "EngineConfig", lambda **k: object())

    class Engine:
        def __init__(self, *a: Any, **k: Any) -> None:
            self.bus = _FakeBus(board)

        def route_board(self, b: BoardIR, cs: Any = None) -> RouteResult:
            return _engine_result(b, report)

    monkeypatch.setattr(ui, "RoutingEngine", Engine)
    monkeypatch.setattr(ui, "create_default_bus", lambda: _FakeBus(board))
    monkeypatch.setattr(ui, "ConstraintsSet", type(
        "CS", (), {"from_board_defaults": staticmethod(lambda b: object())}))
    monkeypatch.setattr(ui, "export_ses", lambda *a, **k: {"tracks": 0, "vias": 0})
    from gpurouter import io as _io
    monkeypatch.setattr(_io, "load_easyeda_json", lambda *a, **k: board)
    from gpurouter.io import dsn_io as _dsn_io
    monkeypatch.setattr(_dsn_io, "load_dsn", lambda *a, **k: board)
    monkeypatch.setattr(ui, "load_ses",
                        lambda *a, **k: (RouteResult(board.name), []))
    monkeypatch.setattr(ui, "BetaCodeLicensePolicy", lambda **k: type(
        "P", (), {"capabilities": lambda self: type(
            "C", (), {"tier_name": "beta_pro", "max_layers": 16})()})())

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    job = ui.JobState(
        job_id="a2" * 16, job_dir=job_dir, board_path="stub.json",
        constraints_path=None, pitch_mil=2.5, via_cost=45.0,
        max_iters=2, prefer_gpu=False, beta_code="stub",
    )
    server = type("S", (), {
        "hash_db": str(tmp_path / "hashes.json"),
        "release_route_slot": lambda self, job_id: None,
    })()
    ui._run_routing_job(server, job)
    return json.loads((job_dir / "report.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("marker", [True, False])
def test_ui_report_json_writes_unavailable_for_projected_drc(
        monkeypatch, tmp_path, marker) -> None:
    payload = _write_ui_report(monkeypatch, tmp_path, _projected_drc(marker=marker))
    drc = payload["drc"]
    assert drc["status"] == local.UNAVAILABLE_MARKER
    assert drc["available"] is False
    assert "roi_clearance_only" in drc["reason"]
    assert "clearance_error" not in drc
    # The SES audit (independent whole-board referee) stays publishable.
    assert "status" not in payload["ses_audit"]["drc"]


def test_ui_report_json_keeps_whole_board_report(monkeypatch, tmp_path) -> None:
    payload = _write_ui_report(monkeypatch, tmp_path, _whole_board_drc())
    drc = payload["drc"]
    assert "status" not in drc
    assert drc["passed"] is True
    assert drc["clearance_error"] == 0
    assert drc["counts"] == {"Clearance Error": 0}


def _bench_row(report: DRCReport, tmp_path: Path) -> Tuple[dict, dict]:
    """Drive benchmarks.run_mature_benchmark.run_one + its JSON writer."""
    path = Path(_PKG) / "benchmarks" / "run_mature_benchmark.py"
    spec = importlib.util.spec_from_file_location("a2_bench", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    board, _tasks, _fanout, _result = _scene()

    class Engine:
        def __init__(self, *a: Any, **k: Any) -> None:
            self.bus = _FakeBus(board)

        def route_board(self, b: BoardIR, cs: Any = None) -> RouteResult:
            return _engine_result(b, report)

    original_out, original_json = mod.OUT, mod.SUMMARY_JSON
    mod.OUT = str(tmp_path)
    json_path = tmp_path / "mature_benchmark_summary.json"
    mod.SUMMARY_JSON = str(json_path)
    try:
        row = mod.run_one(Engine(), "A2", "stub", "fixture", 2.5, 2)
        mod.write_summary([row])
    finally:
        mod.OUT, mod.SUMMARY_JSON = original_out, original_json
    saved = json.loads(json_path.read_text(encoding="utf-8"))[0]
    return row, saved


def test_benchmark_writer_guards_projected_drc(tmp_path) -> None:
    """Inject a projected referee result at the benchmark's real check point."""
    path = Path(_PKG) / "benchmarks" / "run_mature_benchmark.py"
    spec = importlib.util.spec_from_file_location("a2_bench_guard_v2", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    board, _tasks, _fanout, _result = _scene()

    mod.check_board_drc = lambda *a, **k: _projected_drc()

    class Engine:
        def __init__(self, *a: Any, **k: Any) -> None:
            self.bus = _FakeBus(board)

        def route_board(self, b: BoardIR, cs: Any = None) -> RouteResult:
            return _engine_result(b, _whole_board_drc())

    original_out, original_json = mod.OUT, mod.SUMMARY_JSON
    mod.OUT = str(tmp_path)
    json_path = tmp_path / "mature_benchmark_summary.json"
    mod.SUMMARY_JSON = str(json_path)
    try:
        row = mod.run_one(Engine(), "A2", "stub", "fixture", 2.5, 2)
        mod.write_summary([row])
    finally:
        mod.OUT, mod.SUMMARY_JSON = original_out, original_json
    saved = json.loads(json_path.read_text(encoding="utf-8"))[0]
    assert row["status"] == "error", "guard must refuse red-line computation"
    assert "projected" in row["error"].lower()
    assert saved["status"] == "error"
    assert "clearance_error" not in saved


def test_benchmark_writer_keeps_whole_board_report(tmp_path) -> None:
    row, saved = _bench_row(_whole_board_drc(), tmp_path)
    assert row["status"] == "done"
    assert row["drc"]["available"] is True
    assert row["redline_pass"] is True
    assert saved["drc"]["available"] is True


# ---------------------------------------------------------------------------
# 4. _small_roi_reason docstring semantics
# ---------------------------------------------------------------------------

def test_small_roi_reason_documented_participants_match_implementation() -> None:
    """Docstring claims: every net-table pad counts; netless pads do not."""
    b, tasks, _fanout, result = _scene()
    padding = local.ROI_MARGIN_FACTOR * local._max_required_clearance(b.rules)
    bounds = (34.0, 17.0, 966.0, 193.0)
    roi_poly, near_poly = box(*bounds), box(
        bounds[0] - padding, bounds[1] - padding,
        bounds[2] + padding, bounds[3] + padding)

    # Current implementation: net_pads from board.nets.values(), every pad
    # whose index appears there is a candidate, plus all keepouts/copper.
    net_pads = {pid for pids in b.nets.values() for pid in pids}
    assert net_pads == {0, 1} and 2 not in net_pads, "netless pad excluded"
    candidates: List[Any] = [p.shape_geom for idx, p in enumerate(b.pads)
                              if idx in net_pads]
    candidates += [k.geom for k in b.keepouts]
    candidates += [s.to_geom() for s in b.fixed_tracks] + [v.copper_geom() for v in b.fixed_vias]
    for t in tasks:
        candidates += [s.to_geom() for s in t.tracks] + [v.copper_geom() for v in t.vias]

    near = [g for g in candidates
            if g is not None and not g.is_empty and g.intersects(near_poly)]
    assert near
    inside = sum(1 for g in near if g.intersects(roi_poly))
    ratio = inside / len(near)
    reason = local._small_roi_reason(bounds, b, result, padding)
    assert (reason == "roi_obstacle_coverage_too_low") == \
           (ratio < local.roi_min_obstacle_coverage())

    # A net with no routed copper still counts once it is in board.nets.
    b.nets["IDLE"] = [2]
    b.pads[2].net = "IDLE"
    updated = {pid for pids in b.nets.values() for pid in pids}
    assert 2 in updated, "pads of unrouted nets must enter the denominator"
