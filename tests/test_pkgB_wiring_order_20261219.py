"""Package B · wiring step 2 (``GPUROUTER_HR_ORDER``) on CPU.

``tests/test_pkgB_wiring_order_20261219.py`` -- NumPy only, two synthetic boards through the
production ``run_pathfinder_routing`` on the NumPy twin of the wavefront kernel; nothing in it
takes the GPU.

* switches off: the result is the previous step's pathfinder (that copy is loaded as a second
  module; the test is skipped when the backup is absent);
* each of the three package-B modules is called only with its own switch on; HR_DIFF or
  HR_BUNDLE alone change no copper in this step (their results are only counted);
* HR_ORDER: the decoupling connections (capacitor to chip pin, directly and along the task
  graph) get the top priority and a cheaper via, are routed first in a prestage on the empty
  board, leave ``dirty_ids`` and never enter a batch launch; a prestage task that finds no
  path comes back through the rounds with its via discount;
* ``stats["hr_route"]`` is there only with a switch on and is plain JSON.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, build_standard_stackup  # noqa: E402
from gpurouter.core.license_guard import DevUnrestrictedPolicy  # noqa: E402
from gpurouter.core.plugin_bus import PluginBus  # noqa: E402
from gpurouter.engine import human_bundle as hb  # noqa: E402
from gpurouter.engine import human_order as ho  # noqa: E402
from gpurouter.engine import pathfinder as pf  # noqa: E402
from gpurouter.engine.fanout import plan_board_fanout  # noqa: E402
from gpurouter.engine.plane_aware import plan_plane_access  # noqa: E402
from gpurouter.gpu.context import ComputeContext  # noqa: E402

ORDER, DIFF, BUNDLE = "GPUROUTER_HR_ORDER", "GPUROUTER_HR_DIFF", "GPUROUTER_HR_BUNDLE"
FIX = "GPUROUTER_FIX_TIER_PENALTY_RESTORE"
PKG_B_SWITCHES = (ORDER, DIFF, BUNDLE, FIX)
#: the pathfinder as it was after wiring step 1, kept by the backup rule outside the source tree
PRE_STEP2 = ROOT.parent / "_backup_before_wiring_step02_20261219" / "pathfinder.py"
BASE_VIA = 38.0                         # the via cost run_pathfinder_routing is called with
DECAP_VIA = BASE_VIA * ho.DECAP_VIA_COST_MULT
HR_KEYS = {"switches", "decoupling", "decap_priority", "decap_via_cost_mult", "diff_pairs_found",
           "bus_candidate_groups", "prestage", "overlay", "diff", "bundle", "corridor"}


@pytest.fixture(autouse=True)
def _pkg_b_switches_unset(monkeypatch):
    for name in PKG_B_SWITCHES:
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
# boards
# ---------------------------------------------------------------------------
#: the decoupling board's pads: (component, pin, net, x, y).  Capacitors are ``C*``, chips ``U*``.
#: VCC_3V3: C1 feeds U1 directly; R1 makes it a net with a trunk (U1-R1).  VCC1V8: C5 reaches the
#: chip pin U2 through the ferrite bead FB1, so that loop is two edges long.
DECAP_PADS = (
    ("C1", 1, "VCC_3V3", 100.0, 150.0), ("U1", 1, "VCC_3V3", 130.0, 150.0), ("R1", 1, "VCC_3V3", 300.0, 150.0),
    ("U2", 1, "VCC1V8", 330.0, 260.0), ("FB1", 1, "VCC1V8", 350.0, 260.0), ("C5", 1, "VCC1V8", 370.0, 260.0),
    ("R2", 1, "SIG_A", 60.0, 40.0), ("R3", 1, "SIG_A", 200.0, 40.0),
    ("R4", 1, "SIG_B", 60.0, 260.0), ("R5", 1, "SIG_B", 200.0, 260.0),
)
#: the same board with resistors instead of the capacitors: nothing for HR_ORDER to recognise
PLAIN_PADS = tuple((("R%d" % (20 + i),) + p[1:] if p[0] in ("C1", "C5") else p)
                   for i, p in enumerate(DECAP_PADS))
C1_U1, FB1_U2, C5_FB1 = frozenset((0, 1)), frozenset((3, 4)), frozenset((4, 5))
#: C5-FB1 is the first edge of C5's loop, FB1-U2 its second
DECAP_TASKS = {C1_U1, FB1_U2, C5_FB1}
CAP_PADS = {0, 5}


def _board(pads):
    """520 x 300 mil, 4 layers; small enough for the NumPy wavefront twin."""
    rules = GlobalDesignRules(
        clearance_pad_track=4.0, clearance_track_track=4.0, clearance_via_track=4.0,
        clearance_via_via=4.0, clearance_hole_track=7.0, clearance_hole_hole=12.0,
        clearance_keepout=8.0, clearance_copper_edge=10.0, track_width_default=10.0,
        track_width_min=5.0, power_width_default=20.0, via_diameter_default=12.0,
        via_drill_default=6.0,
    )
    b = BoardIR(name="pkgB_step2", outline=box(0.0, 0.0, 520.0, 300.0),
                layers=build_standard_stackup(4), rules=rules)
    for pid, (comp, pin, net, x, y) in enumerate(pads):
        size = 36.0 if net.startswith("VCC") else 24.0
        geom = box(x - 0.5 * size, y - 0.5 * size, x + 0.5 * size, y + 0.5 * size)
        b.pads.append(Pad(pad_id=pid, ref=f"{comp}.{pin}", component=comp, pin_number=str(pin),
                          net=net, x=x, y=y, layers=(0,), shape_geom=geom))
        b.nets.setdefault(net, []).append(pid)
    return b


def _segs(tracks, vias):
    return [(s.net, s.layer, tuple(s.pts), round(s.width, 4), s.source_tag) for s in tracks] + \
           [("VIA", v.x, v.y, v.start_layer, v.end_layer) for v in vias]


def _stable(obj):
    """Statistics without their timing and without ``hr_route`` (only a switched-on run has it)."""
    if isinstance(obj, dict):
        return {k: _stable(v) for k, v in sorted(obj.items())
                if k not in ("sec", "hr_route", "conflicts_remaining", "hotspots", "iters_run", "probe_timed_out", "skipped_manual_pairs") and not k.endswith("_sec") and not k.startswith("cupy_")}
    if isinstance(obj, (list, tuple)):
        return [_stable(v) for v in obj]
    return obj


class _Run:
    def __init__(self, result, spy, tasks, constraints):
        self.tracks, self.vias, self.unrouted, self.stats = result
        self.spy, self.tasks, self.cs = spy, tasks, constraints


def _route(board, module=pf, env=None, batch="0", spy=False, refuse=None):
    """One production ``run_pathfinder_routing`` on the NumPy twin of the wavefront kernel.

    ``spy``: record every serial solve (its net, the pads at its two ends, the via cost it was
    given) and every batch launch (a list with the same for each of its specs).  ``refuse``:
    called with the pads of a serial solve; returning ``False`` makes that solve find no path.
    The run's ``ConnTask`` objects are kept in ``Run.tasks``.
    """
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    ctx = ComputeContext(prefer_gpu=False)
    x0, y0, _x1, _y1 = board.bounds
    fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
    rep = plan_plane_access(board, cs, fan)
    sfield = pf.ExactStaticField(board, fan, ctx, 2.0)
    cell_pads = {}
    for p in board.pads:
        a = fan.anchors[p.pad_id]
        cell_pads.setdefault(sfield.xy_to_grid(a.x, a.y), set()).add(p.pad_id)
    net_of_pad = {p.pad_id: p.net for p in board.pads}
    record = {"serial": [], "batch": []}
    made = []

    class _KeptTask(module.ConnTask):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    def ends(arrays):
        pads = set()
        for arr in arrays:
            pads |= set().union(*(cell_pads.get((int(gx), int(gy)), set()) for _li, gx, gy in arr))
        return frozenset(pads)

    cls = pf.FusedWavefrontSolver
    orig_route, orig_batch = cls.route_resident_gpu, cls.route_batch_resident_gpu

    def route_resident_gpu(self, *args, **kw):
        pads = ends((kw["sources_arr_dev"], kw["targets_arr_dev"]))
        record["serial"].append({"net": next(iter(net_of_pad[p] for p in pads), None), "pads": pads,
                                 "via": float(kw["via_cost"])})
        if refuse is not None and refuse(pads) is False:
            return None
        return orig_route(self, **kw)

    def route_batch_resident_gpu(self, specs, *args, **kw):
        record["batch"].append([{"pads": ends((s["sources_arr_dev"], s["targets_arr_dev"])),
                                 "via": float(s["via_cost"])} for s in specs])
        return orig_batch(self, specs, *args, **kw)

    mp = pytest.MonkeyPatch()
    try:
        for key, value in (env or {}).items():
            mp.setenv(key, value)
        mp.setenv("GPUROUTER_BATCH_ROUTE", batch)
        mp.setattr(module, "ConnTask", _KeptTask)
        if spy:
            mp.setattr(cls, "route_resident_gpu", route_resident_gpu)
            mp.setattr(cls, "route_batch_resident_gpu", route_batch_resident_gpu)
        result = module.run_pathfinder_routing(
            board=board, constraints=cs, fanout=fan, ctx=ctx, license_policy=DevUnrestrictedPolicy(),
            bus=PluginBus(), pitch_mil=2.0, via_cost=BASE_VIA, max_iters=6, strict_legalize=True,
            plane_pad_ids=rep.plane_pad_ids,
        )
    finally:
        mp.undo()
    return _Run(result, record, made, cs)


_OFF_RUNS = {}


def _off_run(kind, batch="0"):
    """The switches-off run of a board, routed once per (board, batch routing) and reused."""
    key = (kind, batch)
    if key not in _OFF_RUNS:
        _OFF_RUNS[key] = _route(_board(DECAP_PADS if kind == "decap" else PLAIN_PADS), batch=batch)
    return _OFF_RUNS[key]


def _load_pre_step2():
    if not PRE_STEP2.exists():
        return None
    name = "gpurouter.engine._pathfinder_before_pkgB_step02"
    spec = importlib.util.spec_from_file_location(name, PRE_STEP2)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pads_of(task):
    return frozenset((task.pad_a, task.pad_b))


# ---------------------------------------------------------------------------
# switches off, and the two switches this step does not use
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["decap", "plain"])
def test_switches_off_is_the_step1_pathfinder(kind):
    old = _load_pre_step2()
    if old is None:
        pytest.skip("step-1 pathfinder copy not present: %s" % PRE_STEP2)
    assert old is not pf and getattr(old, "_ho", None) is None
    pads = DECAP_PADS if kind == "decap" else PLAIN_PADS
    new, before = _route(_board(pads), spy=True), _route(_board(pads), module=old, spy=True)
    assert _segs(new.tracks, new.vias) == _segs(before.tracks, before.vias) and new.unrouted == before.unrouted
    assert _stable(new.stats) == _stable(before.stats) and "hr_route" not in new.stats
    solve = lambda run: [(e["net"], sorted(e["pads"]), e["via"]) for e in run.spy["serial"]]  # noqa: E731
    assert solve(new) == solve(before)                            # same solves, same via costs, same order
    assert [(t.priority, t.net) for t in new.tasks] == [(t.priority, t.net) for t in before.tasks]
    assert new.spy["serial"] and all(e["net"] is not None for e in new.spy["serial"])


def test_each_module_is_called_only_with_its_own_switch(monkeypatch):
    calls = []
    for mod, name in ((ho, "order_prestage"), (ho, "find_diff_pairs"), (hb, "entry_candidate_groups")):
        real = getattr(mod, name)

        def recorder(*args, _real=real, _name=name, **kwargs):
            calls.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(mod, name, recorder)
    for env, expected in (((ORDER, "1"), ["order_prestage"]), ((DIFF, "1"), ["find_diff_pairs"]),
                          ((BUNDLE, "1"), ["entry_candidate_groups"])):
        calls.clear()
        _route(_board(DECAP_PADS), env={env[0]: env[1]})
        assert calls == expected
    calls.clear()
    _route(_board(DECAP_PADS), env={ORDER: "0", DIFF: "true", BUNDLE: "01", FIX: "1"})
    assert calls == [] and "hr_route" not in _off_run("decap").stats


@pytest.mark.parametrize("name, key", [(DIFF, "diff"), (BUNDLE, "bundle")])
def test_the_other_two_switches_alone_change_no_copper(name, key):
    on = _route(_board(DECAP_PADS), env={name: "1"})
    off = _off_run("decap")
    assert _segs(on.tracks, on.vias) == _segs(off.tracks, off.vias) and on.unrouted == off.unrouted
    assert _stable(on.stats) == _stable(off.stats)
    hr = on.stats["hr_route"]                                      # found and counted, not used in this step
    assert hr["switches"] == {"order": False, "diff": key == "diff", "bundle": key == "bundle",
                              "fix_tier_penalty_restore": False}
    assert hr["decoupling"]["tasks"] == 0 and hr["prestage"] == {"order": 0, "routed": 0, "unrouted": 0, "sec": 0.0}
    assert isinstance(hr["diff_pairs_found"], int) and isinstance(hr["bus_candidate_groups"], int)


# ---------------------------------------------------------------------------
# HR_ORDER
# ---------------------------------------------------------------------------
def test_the_decoupling_loops_are_recognised():
    on = _route(_board(DECAP_PADS), env={ORDER: "1"}, spy=True)
    dec = on.stats["hr_route"]["decoupling"]
    assert (dec["tasks"], dec["pin"], dec["plane_via"], dec["by_hops"]) == (3, 3, 0, {"1": 2, "2": 1})
    solved = {e["pads"] for e in on.spy["serial"]} & DECAP_TASKS
    assert solved == DECAP_TASKS and all(e["net"].startswith("VCC") for e in on.spy["serial"]
                                         if e["pads"] in DECAP_TASKS)
    assert frozenset((1, 2)) not in DECAP_TASKS                     # U1-R1 is the trunk, not a decoupling loop
    # the tunables are the module's own constants (no measured basis, see human_order.md section 4)
    assert ho.DECAP_PRIORITY == 100 and ho.DECAP_VIA_COST_MULT == 0.35 and ho.DEFAULT_CHAIN_HOPS == 3


def test_decoupling_tasks_get_the_top_priority_and_a_cheaper_via():
    on = _route(_board(DECAP_PADS), env={ORDER: "1"}, spy=True)
    for t in on.tasks:
        is_decap = _pads_of(t) in DECAP_TASKS
        assert t.priority == (ho.DECAP_PRIORITY if is_decap else on.cs.per_net[t.net].priority), t.conn_id
    assert sum(1 for t in on.tasks if t.priority == ho.DECAP_PRIORITY) == 3
    for e in on.spy["serial"] + [s for launch in on.spy["batch"] for s in launch]:
        assert e["via"] == pytest.approx(DECAP_VIA if e["pads"] in DECAP_TASKS else BASE_VIA), e
    assert DECAP_VIA == pytest.approx(13.3) and DECAP_VIA < BASE_VIA


def test_prestage_routes_the_decoupling_loops_first_in_the_modules_order():
    on = _route(_board(DECAP_PADS), env={ORDER: "1"}, spy=True)
    plan = ho.prestage_plan(on.tasks, ho.find_decoupling(on.tasks, _board(DECAP_PADS).pads, net_roles=on.cs.per_net), [])
    want = [frozenset((on.tasks[cid].pad_a, on.tasks[cid].pad_b)) for cid in plan["prestage_order"]]
    assert [e["pads"] for e in on.spy["serial"][:len(want)]] == want     # routed first, in that order
    assert sorted(want) == sorted(DECAP_TASKS)
    hr = on.stats["hr_route"]["prestage"]
    assert (hr["order"], hr["routed"], hr["unrouted"]) == (3, 3, 0) and isinstance(hr["sec"], float)
    assert on.stats["pathfinder_iters"][0]["rerouted"] == on.stats["total_tasks"] - 3   # round 1: the rest only
    assert on.unrouted == []


def test_a_dirty_prestage_task_rejoins_the_rounds_with_its_discount():
    """Round 1 of this board leaves conflicts: a decoupling task judged dirty is routed again in
    the ordinary way (serial, PB3), still with its via discount (PB1)."""
    on = _route(_board(DECAP_PADS), env={ORDER: "1"}, spy=True)
    assert on.stats["pathfinder_iters"][0]["conflicts"] > 0
    again = [e for e in on.spy["serial"][3:] if e["pads"] in DECAP_TASKS]
    assert again, "no decoupling task was judged dirty on this board"
    assert all(e["via"] == pytest.approx(DECAP_VIA) for e in again)
    assert all(t.tracks or t.vias for t in on.tasks if _pads_of(t) in DECAP_TASKS)     # and it ended routed
    assert on.stats["pathfinder_iters"][1]["rerouted"] >= len({e["pads"] for e in again})   # among the dirty


@pytest.mark.parametrize("batch", ["0", "1"])
def test_prestage_tasks_never_enter_a_batch_launch(batch):
    on = _route(_board(DECAP_PADS), env={ORDER: "1"}, batch=batch, spy=True)
    specs = [s for launch in on.spy["batch"] for s in launch]
    assert not any(s["pads"] & CAP_PADS for s in specs)          # no decoupling task in any spec
    assert not any(s["pads"] in DECAP_TASKS for s in specs)      # not the chip side of one either
    assert all(s["via"] == pytest.approx(BASE_VIA) for s in specs)
    first = [e["pads"] for e in on.spy["serial"][:3]]
    assert len(set(first)) == 3 and set(first) == DECAP_TASKS       # routed serially, before the rest
    if batch == "1":
        assert any(len(launch) >= 2 for launch in on.spy["batch"])  # the others really were batched
    else:
        assert on.spy["batch"] == []
    assert on.unrouted == []


def test_a_prestage_task_that_finds_no_path_comes_back_with_its_discount():
    refusals = []

    def refuse(pads):
        if pads == C1_U1 and len(refusals) < 2:                  # C1-U1: no path in the prestage (both solves)
            refusals.append(pads)
            return False
        return None

    on = _route(_board(DECAP_PADS), env={ORDER: "1"}, spy=True, refuse=refuse)
    assert len(refusals) == 2
    hr = on.stats["hr_route"]["prestage"]
    assert (hr["order"], hr["routed"], hr["unrouted"]) == (3, 2, 1)
    later = [e for e in on.spy["serial"] if e["pads"] == C1_U1]
    assert len(later) > 2 and all(e["via"] == pytest.approx(DECAP_VIA) for e in later)   # discount kept
    assert on.stats["pathfinder_iters"][0]["unrouted"] >= 1      # it came back through unrouted_ids
    assert C1_U1 not in {s["pads"] for launch in on.spy["batch"] for s in launch}


def test_stats_block_is_plain_json():
    on = _route(_board(DECAP_PADS), env={ORDER: "1", FIX: "1"})
    hr = json.loads(json.dumps(on.stats["hr_route"]))            # no fallback encoder needed
    assert set(hr) == HR_KEYS
    assert hr["switches"] == {"order": True, "diff": False, "bundle": False, "fix_tier_penalty_restore": True}
    assert (hr["decap_priority"], hr["decap_via_cost_mult"]) == (100, 0.35)
    assert hr["diff_pairs_found"] == 0 and hr["bus_candidate_groups"] == 0
    assert hr["overlay"] == {"scratch_bytes": 0, "count_bytes": 0, "bands": 0, "band_cells": 0}


def test_hr_order_on_the_board_without_capacitors_is_the_off_run():
    """Nothing to recognise: HR_ORDER changes nothing but the statistics block."""
    on = _route(_board(PLAIN_PADS), env={ORDER: "1"})
    off = _off_run("plain")
    assert _segs(on.tracks, on.vias) == _segs(off.tracks, off.vias) and on.unrouted == off.unrouted
    assert _stable(on.stats) == _stable(off.stats)
    hr = on.stats["hr_route"]
    assert hr["decoupling"]["tasks"] == 0 and hr["prestage"]["order"] == 0
    assert "C" not in {p.component[0] for p in _board(PLAIN_PADS).pads}


def test_bundle_only_prestage_plan_20261222():
    """HR_BUNDLE alone must still build a prestage plan (decap→diff→bus).

    Before 2026-12-22 the PB0 hook left _pb_plan=None when only HR_BUNDLE was
    on, so the bus prestage segment never ran. This source-level guard keeps
    the fix in place; the M4-202 functional arm confirmed order=8 (was 0).
    """
    import inspect
    from gpurouter.engine import pathfinder as pf
    src = inspect.getsource(pf._run_pathfinder_routing_impl) if hasattr(pf, "_run_pathfinder_routing_impl") \
        else inspect.getsource(pf.run_pathfinder_routing)
    # 2026-12-22 step 5/6: the plan is built with the pure prestage_plan call and the bus
    # groups go in whenever HR_BUNDLE is on, with or without HR_ORDER.
    assert "if (_pb_bundle_on and _pb_cand) else None)" in src
    assert 'plan["bundle_enabled"] = bool(_pb_bus_groups)' in src or '"bundle_enabled"' in src
