"""retryfix (2026-12-20) · the endgame-retry switch ``GPUROUTER_RETRY_RIPPED``.

Three opt-in endgame repairs in ``gpurouter/engine/pathfinder.py`` (+ one tier
condition in ``gpurouter/engine/human_route.py``), all default OFF:

1. **final clean retry** -- after the negotiation loop and BEFORE the S6-2
   push, a task that was routed at some point but ended empty gets ONE clean
   retry (``strict_hard_block=True``, full board, gentle ``p_fac=60``) with the
   hotspot ``history_dev`` penalties around it saved and restored;
2. **legalization push + shove dry-stop** -- a legalization task whose two
   strict re-routes both fail AFTER it was wired before the rip-up gets the
   S6-2 push once; the S6-2 push itself stops after 4 consecutive
   zero-recovery attempts instead of ripping to ``max_shoves``;
3. **``worn_out`` tier condition** -- only a task ABOVE the base width tier
   retires to the skeleton width, so a base-tier task can no longer log a
   no-op width assignment into ``skeleton_fallback`` / ``fallback_conflict``.

Switch off: byte-for-byte the pre-retryfix behaviour (no new stats key, same
copper, same unrouted list).  Switch on: every repair is additive only -- a
failure leaves the task honestly empty.

IMPORTANT for the night of 2026-12-20: this file was authored and VERIFIED
against the working copy ``E:\\gpurouter\\.tmp\\retryfix\\shadow\\`` (patched
pathfinder.py + human_route.py loaded as standalone modules).  Before the
merge, on the un-patched real package:

* the switch-off tests below PASS (the OFF path has no retry behaviour, which
  is exactly what they assert);
* the switch-on tests SKIP with ``_RETRY_RIPPED_ENABLED`` missing -- after
  merging they run only when ``GPUROUTER_RETRY_RIPPED=1`` is set in the
  environment BEFORE ``gpurouter.engine.pathfinder`` is first imported
  (the flag is read at import time, like ``_FAST_PATHFINDER``).

The three strongest switch-off guards remain tonight's borrowed suites
(``test_human_route_hooks.py::test_switches_off_is_the_pristine_pathfinder``,
``test_human_overlay_20261219.py::test_switches_off_is_the_pre_step1_pathfinder``,
``test_pkgB_wiring_order_20261219.py::test_switches_off_is_the_step1_pathfinder``);
all three were replayed against the working copy and must keep passing after
the merge.
"""
from __future__ import annotations

import math
import os
import types
from typing import Any, Callable, Dict, List, Optional

import pytest
from shapely.geometry import Point, box

from gpurouter.core.constraints import ConstraintsSet
from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, build_standard_stackup
from gpurouter.core.license_guard import DevUnrestrictedPolicy
from gpurouter.core.plugin_bus import PluginBus
from gpurouter.engine import human_route as hr
from gpurouter.engine import pathfinder as pf
from gpurouter.engine.fanout import plan_board_fanout
from gpurouter.engine.plane_aware import plan_plane_access
from gpurouter.gpu.context import ComputeContext

ENV = "GPUROUTER_RETRY_RIPPED"
#: the flag is read at import time; missing means the fix is not merged yet
PF_SWITCH = getattr(pf, "_RETRY_RIPPED_ENABLED", None)

requires_switch_off = pytest.mark.skipif(
    bool(PF_SWITCH),
    reason="开关关守卫：请在未设 %s 的进程里运行（当前 import 时开关已是开的）" % ENV)
requires_switch_on = pytest.mark.skipif(
    not PF_SWITCH,
    reason="合入前真包没有 %s 的行为（pf._RETRY_RIPPED_ENABLED 不存在或未在 import 前置 1）；"
          "合入前请在 shadow 工作副本上验证" % ENV)


# ===========================================================================
# boards (deterministic synthetic boards, NumPy twin of the wavefront, no GPU)
# ===========================================================================
def _rules():
    return GlobalDesignRules(
        clearance_pad_track=4.0, clearance_track_track=4.0, clearance_via_track=4.0,
        clearance_via_via=4.0, clearance_hole_track=7.0, clearance_hole_hole=12.0,
        clearance_keepout=8.0, clearance_copper_edge=10.0, track_width_default=10.0,
        track_width_min=5.0, power_width_default=20.0, via_diameter_default=12.0,
        via_drill_default=6.0,
    )


def _pad(b, pid, comp, pin, net, x, y, size=None, dia=None, layer=0):
    geom = (Point(x, y).buffer(0.5 * dia, quad_segs=8) if dia is not None
            else box(x - 0.5 * size, y - 0.5 * size, x + 0.5 * size, y + 0.5 * size))
    b.pads.append(Pad(pad_id=pid, ref=f"{comp}.{pin}", component=comp, pin_number=str(pin),
                      net=net, x=x, y=y, layers=(layer,), shape_geom=geom))
    if net:
        b.nets.setdefault(net, []).append(pid)


def pkgA_board():
    """520x300 mil, 4 layers: VCC_3V3 / GND / two signals and a rotated 5x5 BGA."""
    b = BoardIR(name="retryfix_pkgA", outline=box(0.0, 0.0, 520.0, 300.0),
                layers=build_standard_stackup(4), rules=_rules())
    pid = 0
    for x, y, net in ((100.0, 150.0, "VCC_3V3"), (200.0, 200.0, "VCC_3V3"), (440.0, 200.0, "VCC_3V3"),
                      (60.0, 260.0, "GND"), (180.0, 260.0, "GND"),
                      (60.0, 40.0, "SIG_A"), (200.0, 40.0, "SIG_A"),
                      (400.0, 40.0, "SIG_B"), (470.0, 40.0, "SIG_B")):
        _pad(b, pid, "R%d" % (pid + 1), 1, net, x, y, size=24.0 if net.startswith("SIG") else 36.0)
        pid += 1
    cx, cy, pitch = 330.0, 200.0, 24.0
    ang = math.radians(3.0)
    for r in range(5):
        for c in range(5):
            u, v = (c - 2) * pitch, (r - 2) * pitch
            _pad(b, pid, "U1", r * 5 + c + 1, "",
                 cx + u * math.cos(ang) - v * math.sin(ang), cy + u * math.sin(ang) + v * math.cos(ang),
                 dia=10.0)
            pid += 1
    return b


def grid_board(rows: int = 12):
    """Two columns of short nets (24 tasks -> max_shoves = 5) for the dry-stop test."""
    b = BoardIR(name="retryfix_grid", outline=box(0.0, 0.0, 600.0, 240.0),
                layers=build_standard_stackup(4), rules=_rules())
    pid = 0
    for col, (x0, x1) in enumerate(((60.0, 180.0), (380.0, 500.0))):
        for i in range(rows):
            y = 40.0 + 14.0 * i
            net = "N%02d" % (col * rows + i)
            _pad(b, pid, "C%02d" % (col * rows + i), 1, net, x0, y, size=12.0)
            _pad(b, pid + 1, "C%02d" % (col * rows + i), 2, net, x1, y, size=12.0)
            pid += 2
    return b


STALLED_NETS = ("N19", "N20", "N21", "N22", "N23")


# ===========================================================================
# one production routing with solve-refusal and conflict-injection steering
# ===========================================================================
def route(board, max_iters=6, env=None, refuse: Optional[Callable[[dict], bool]] = None,
          inject: Optional[Callable[[list, int], Optional[list]]] = None,
          per_net_prio: Optional[Dict[str, int]] = None):
    """One ``run_pathfinder_routing`` on the NumPy twin.

    ``refuse(ev) -> False`` makes that serial solve find no path; ``ev`` holds
    ``{"net", "p_fac", "strict", "index"}`` (``index`` = 1-based solve counter
    of that net in this run; one ``_route_single_task`` call may make TWO
    solver calls: the ROI solve and the automatic full-board retry).
    ``inject(tasks, call_no)`` returns extra conflicting conn_ids for the
    conflict detector's ``call_no``-th call -- used to steer "routed in round
    1, torn down in round 2".
    """
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    for net, prio in (per_net_prio or {}).items():
        cs.per_net[net].priority = prio
    ctx = ComputeContext(prefer_gpu=False)
    x0, y0, _x1, _y1 = board.bounds
    fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
    rep = plan_plane_access(board, cs, fan)
    net_of_pid = {p.pad_id: p.net for p in board.pads}
    sfield = pf.ExactStaticField(board, fan, ctx, 2.0)
    grid_net = {sfield.xy_to_grid(a.x, a.y): net_of_pid[pid] for pid, a in fan.anchors.items()
                if net_of_pid.get(pid)}

    record: Dict[str, Any] = {"solves": [], "detect_calls": 0, "net_index": {}}

    def _install_spy(mp):
        cls = pf.FusedWavefrontSolver
        orig = cls.route_resident_gpu

        def route_resident_gpu(self, *args, **kw):
            assert not args, "the pathfinder calls the solver with keyword arguments"
            src = kw["sources_arr_dev"]
            net = grid_net.get((int(src[0, 1]), int(src[0, 2])))
            record["net_index"][net] = record["net_index"].get(net, 0) + 1
            ev = {"net": net, "p_fac": float(kw.get("p_fac", -1.0)),
                  "strict": bool(kw.get("strict_hard", False)),
                  "index": record["net_index"][net]}
            record["solves"].append(ev)
            if refuse is not None and refuse(ev) is False:
                return None
            return orig(self, **kw)

        mp.setattr(cls, "route_resident_gpu", route_resident_gpu)

    def _install_inject(mp):
        orig = pf.detect_conflicting_task_ids
        calls = {"n": 0}

        def detect(board_, fan_, tasks_, cache_):
            calls["n"] += 1
            record["detect_calls"] = calls["n"]
            bad, hot = orig(board_, fan_, tasks_, cache_)
            extra = inject(tasks_, calls["n"]) if inject is not None else None
            return (set(bad) | set(extra), hot) if extra else (bad, hot)

        mp.setattr(pf, "detect_conflicting_task_ids", detect)

    full_env = dict(env or {})
    # the per-call human_route.retry_ripped_enabled() read must agree with the
    # import-time pathfinder flag
    full_env[ENV] = "1" if PF_SWITCH else "0"

    result, error = None, None
    mp = pytest.MonkeyPatch()
    try:
        for key, value in full_env.items():
            mp.setenv(key, value)
        _install_spy(mp)
        if inject is not None:
            _install_inject(mp)
        try:
            result = pf.run_pathfinder_routing(
                board=board, constraints=cs, fanout=fan, ctx=ctx,
                license_policy=DevUnrestrictedPolicy(), bus=PluginBus(),
                pitch_mil=2.0, via_cost=38.0, max_iters=max_iters, strict_legalize=True,
                plane_pad_ids=rep.plane_pad_ids,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the test
            error = exc
    finally:
        mp.undo()
    tracks, vias, unrouted, stats = result if result is not None else (None, None, None, None)
    return {"tracks": tracks, "vias": vias, "unrouted": unrouted, "stats": stats,
            "spy": record, "error": error}


def segs(tracks, vias):
    return ([(s.net, s.layer, tuple(s.pts), round(s.width, 4), s.source_tag) for s in tracks] +
            [("VIA", v.net, v.x, v.y, v.start_layer, v.end_layer) for v in vias])


def net_copper(run, net):
    all_segs = segs(run["tracks"], run["vias"])
    return ([x for x in all_segs if x[0] == net and x[0] != "VIA"],
            [x for x in all_segs if x[0] == "VIA" and x[1] == net])


def stable_stats(stats):
    import copy
    out = copy.deepcopy(stats)
    out.pop("elapsed_sec", None)
    for row in out.get("pathfinder_iters", []):
        row.pop("sec", None)
    return out


# ===========================================================================
# switch OFF: the pristine behaviour guards
# ===========================================================================
@requires_switch_off
def test_switch_off_run_has_no_retry_behaviour():
    run = route(pkgA_board())
    assert run["error"] is None
    assert run["unrouted"] == [] and run["stats"]["total_tasks"] == 5
    assert "retry_ripped" not in run["stats"]
    assert run["stats"]["push_shove"] == {"attempted": 0, "recovered": 0,
                                          "blockers_ripped": 0, "blockers_lost": 0}
    # deterministic: same inputs give the same copper again
    again = route(pkgA_board())
    assert segs(again["tracks"], again["vias"]) == segs(run["tracks"], run["vias"])
    assert stable_stats(again["stats"]) == stable_stats(run["stats"])


@requires_switch_off
def test_switch_off_worn_out_is_the_historical_predicate(monkeypatch):
    tc = _tier_context()
    monkeypatch.delenv(ENV, raising=False)
    base = types.SimpleNamespace(conn_id=1, neck_w=5.8, conflict_hits=2)
    fresh = types.SimpleNamespace(conn_id=3, neck_w=5.8, conflict_hits=0)
    assert tc.worn_out(base) is True and tc.worn_out(fresh) is False
    tc.skeleton.add(9)
    assert tc.worn_out(types.SimpleNamespace(conn_id=9, neck_w=20.0, conflict_hits=5)) is False


# ===========================================================================
# switch ON · fix 1: the endgame clean retry
# ===========================================================================
@requires_switch_on
def test_final_retry_recovers_a_ripped_task():
    base = route(pkgA_board())
    assert base["error"] is None

    def inject(tasks, call_no):
        return [t.conn_id for t in tasks if t.net == "SIG_B"] if call_no == 1 else None

    def refuse(ev):
        # round 2 solves SIG_B twice (ROI solve, then the automatic full-board
        # retry) -- both must fail so the task ends empty; the endgame clean
        # retry solves it strict_hard_block=True, which stays allowed
        return not (ev["net"] == "SIG_B" and not ev["strict"] and ev["index"] >= 2)

    on = route(pkgA_board(), inject=inject, refuse=refuse)
    assert on["error"] is None
    fr = on["stats"]["retry_ripped"]["final_retry"]
    assert fr["candidates"] == 1 and fr["recovered"] == 1 and fr["still_empty"] == 0
    assert on["unrouted"] == []
    assert net_copper(on, "SIG_B")[0], "SIG_B must carry copper again"
    for net in ("VCC_3V3", "GND", "SIG_A"):
        assert net_copper(on, net) == net_copper(base, net), net
    assert on["stats"]["push_shove"] == {"attempted": 0, "recovered": 0,
                                         "blockers_ripped": 0, "blockers_lost": 0}


@requires_switch_on
def test_final_retry_leaves_a_blocked_task_empty():
    base = route(pkgA_board())
    assert base["error"] is None

    def inject(tasks, call_no):
        return [t.conn_id for t in tasks if t.net == "SIG_B"] if call_no == 1 else None

    def refuse(ev):
        return not (ev["net"] == "SIG_B" and ev["index"] >= 2)

    on = route(pkgA_board(), inject=inject, refuse=refuse)
    assert on["error"] is None
    fr = on["stats"]["retry_ripped"]["final_retry"]
    assert fr["candidates"] == 1 and fr["recovered"] == 0 and fr["still_empty"] == 1
    assert not net_copper(on, "SIG_B")[0]
    assert len(on["unrouted"]) == 1 and on["unrouted"][0][0] == "SIG_B"
    assert on["stats"]["push_shove"]["attempted"] == 0
    for net in ("VCC_3V3", "GND", "SIG_A"):
        assert net_copper(on, net) == net_copper(base, net), net


# ===========================================================================
# switch ON · fix 2a: the legalization push
# ===========================================================================
def _legalize_steered(refuse_vcc_strict_only: bool):
    """Round 1 clean; from legalization on, a fake persistent conflict on the
    long VCC task; that task's strict re-routes are solver-refused."""

    def inject(tasks, call_no):
        if call_no < 2:
            return None
        return [max(t.conn_id for t in tasks if t.net == "VCC_3V3")]

    if refuse_vcc_strict_only:
        def refuse(ev):
            return not (ev["net"] == "VCC_3V3" and ev["strict"])
    else:
        def refuse(ev):
            return not (ev["net"] == "VCC_3V3" and (ev["strict"] or ev["p_fac"] == 120.0))

    return route(pkgA_board(), inject=inject, refuse=refuse)


@requires_switch_on
def test_legalization_push_runs_after_two_strict_failures():
    on = _legalize_steered(refuse_vcc_strict_only=True)
    assert on["error"] is None
    lp = on["stats"]["retry_ripped"]["legalize_push"]
    assert lp["attempted"] == 1 and lp["recovered"] == 1, lp
    assert lp["blockers_lost"] == 0 and lp["blockers_ripped"] >= 1
    assert on["stats"]["push_shove"]["attempted"] == 0


@requires_switch_on
def test_legalization_push_failure_leaves_the_task_empty():
    on = _legalize_steered(refuse_vcc_strict_only=False)
    assert on["error"] is None
    lp = on["stats"]["retry_ripped"]["legalize_push"]
    assert lp["attempted"] == 1 and lp["recovered"] == 0, lp
    assert lp["blockers_lost"] == 0
    assert [pair[0] for pair in on["unrouted"]].count("VCC_3V3") == 1


# ===========================================================================
# switch ON · fix 2b: the shove dry-stop protection
# ===========================================================================
@requires_switch_on
def test_shove_dry_protection_stops_the_ripup(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    prio = {net: 60 for net in STALLED_NETS}

    def inject(tasks, call_no):
        return [t.conn_id for t in tasks if t.net in STALLED_NETS] if call_no == 1 else None

    def refuse(ev):
        return not (ev["net"] in STALLED_NETS and ev["index"] >= 2)

    on = route(grid_board(), inject=inject, refuse=refuse, per_net_prio=prio)
    assert on["error"] is None
    assert on["stats"]["retry_ripped"]["shove_dry_stopped"] is True
    assert on["stats"]["push_shove"]["attempted"] == 4          # the limit, not max_shoves
    assert on["stats"]["push_shove"]["recovered"] == 0
    assert on["stats"]["push_shove"]["blockers_lost"] == 0
    fr = on["stats"]["retry_ripped"]["final_retry"]
    assert fr["candidates"] == 5 and fr["recovered"] == 0 and fr["still_empty"] == 5
    assert len(on["unrouted"]) == 5


# ===========================================================================
# switch ON · fix 3: worn_out only retires tasks above the base tier
# ===========================================================================
def _tier_context():
    """A real TierContext over the pkgA board with a base-tier and a wide task."""
    board = pkgA_board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    ctx = ComputeContext(prefer_gpu=False)
    fan = plan_board_fanout(board, cs, 0, 0, 2.0)
    sfield = pf.ExactStaticField(board, fan, ctx, 2.0).build(
        base_neck_w=5.8, base_wide_w=20.0, constraints=cs)
    tc = hr.TierContext(sfield, 5.8, [])
    # ``width`` = per-task tier width, ``neck`` = per-task SKELETON width (what
    # fallback_to_skeleton re-assigns), exactly as setup_true_width installs them
    tc.install(width={1: 5.8, 2: 20.0}, neck={1: 5.8, 2: 5.8},
               tier_of={1: "signal", 2: "power_trunk"},
               net_of={1: "SIG_A", 2: "VCC_3V3"})
    return tc


@requires_switch_on
def test_worn_out_ignores_base_tier_when_switch_on(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    tc = _tier_context()
    base = types.SimpleNamespace(conn_id=1, neck_w=5.8, conflict_hits=2)
    wide = types.SimpleNamespace(conn_id=2, neck_w=20.0, conflict_hits=2)
    assert tc.k_of(base) == 0 and tc.k_of(wide) > 0
    assert tc.worn_out(base) is False           # the no-op fallback no longer fires
    assert tc.worn_out(wide) is True            # a real wide task still retires
    tc.fallback_to_skeleton(wide, reason="conflict")
    assert tc.stats["skeleton_fallback"] == 1 and tc.stats["fallback_conflict"] == 1
    assert wide.neck_w == 5.8


@requires_switch_off
def test_worn_out_still_counts_when_switch_off(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    tc = _tier_context()
    base = types.SimpleNamespace(conn_id=1, neck_w=5.8, conflict_hits=2)
    assert tc.k_of(base) == 0
    assert tc.worn_out(base) is True            # the historical (counted) no-op
    tc.fallback_to_skeleton(base, reason="conflict")
    assert tc.stats["skeleton_fallback"] == 1 and tc.stats["fallback_conflict"] == 1
    assert base.neck_w == 5.8
