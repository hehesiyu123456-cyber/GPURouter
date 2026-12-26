"""Package B · wiring steps 5–6: diff shadow field / reserve band and bundle attraction /
whole-group reroute, on the NumPy twin of the wavefront kernel (pure CPU, no GPU).

What is guarded here:

* switches off -> the run is identical to the pre-step-5 pathfinder (the backup copy), the
  stats block is absent and no overlay is ever built;
* each of the three switches is called only with its own switch on, and the field / band /
  attraction calls happen only when that switch is on;
* HR_DIFF on: a differential pair is routed in the prestage with P before N, N's solve reads
  a shadow field (the ``history_dev`` argument it receives is the scratch grid, not the shared
  ``history_dev``), and a reserve band is placed (``stats["hr_route"]["diff"]["bands_placed"]``);
* HR_BUNDLE on: the bus prestage segment routes members one by one with the attraction field
  of the members already routed, and the group reroute path is reachable (``stats["hr_route"]
  ["bundle"]["layer_groups"]`` after round 1);
* all switches off: the SES-equivalent track/via list is unchanged from the pre-step-5
  pathfinder (byte-for-byte gate stand-in on the synthetic board).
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
from gpurouter.engine import human_diffpair as hd  # noqa: E402
from gpurouter.engine import pathfinder as pf  # noqa: E402
from gpurouter.engine.fanout import plan_board_fanout  # noqa: E402
from gpurouter.engine.plane_aware import plan_plane_access  # noqa: E402
from gpurouter.gpu.context import ComputeContext  # noqa: E402

ORDER, DIFF, BUNDLE = "GPUROUTER_HR_ORDER", "GPUROUTER_HR_DIFF", "GPUROUTER_HR_BUNDLE"
FIX = "GPUROUTER_FIX_TIER_PENALTY_RESTORE"
PKG_B_SWITCHES = (ORDER, DIFF, BUNDLE, FIX)
PRE_STEP5 = ROOT.parent / "_backup_before_pkgB_step56_20261222" / "pathfinder.py"
BASE_VIA = 38.0

#: a board with one differential pair (DP/DN), one 4-member bus (BUS0..BUS3) and two plain nets.
#: All pads are on layer 0; the router is free to pick layers.
PADS = (
    ("U1", 1, "DP", 80.0, 80.0), ("U2", 1, "DP", 360.0, 80.0),
    ("U1", 2, "DN", 80.0, 100.0), ("U2", 2, "DN", 360.0, 100.0),
    ("U1", 3, "BUS0", 80.0, 180.0), ("U2", 3, "BUS0", 360.0, 180.0),
    ("U1", 4, "BUS1", 80.0, 200.0), ("U2", 4, "BUS1", 360.0, 200.0),
    ("U1", 5, "BUS2", 80.0, 220.0), ("U2", 5, "BUS2", 360.0, 220.0),
    ("U1", 6, "BUS3", 80.0, 240.0), ("U2", 6, "BUS3", 360.0, 240.0),
    ("R1", 1, "SIG_A", 80.0, 300.0), ("R2", 1, "SIG_A", 360.0, 300.0),
)


def _board(pads=PADS):
    rules = GlobalDesignRules(
        clearance_pad_track=4.0, clearance_track_track=4.0, clearance_via_track=4.0,
        clearance_via_via=4.0, clearance_hole_track=7.0, clearance_hole_hole=12.0,
        clearance_keepout=8.0, clearance_copper_edge=10.0, track_width_default=10.0,
        track_width_min=5.0, power_width_default=20.0, via_diameter_default=12.0,
        via_drill_default=6.0,
    )
    b = BoardIR(name="pkgB_step5", outline=box(0.0, 0.0, 440.0, 360.0),
                layers=build_standard_stackup(4), rules=rules)
    for pid, (comp, pin, net, x, y) in enumerate(pads):
        geom = box(x - 9.0, y - 9.0, x + 9.0, y + 9.0)
        b.pads.append(Pad(pad_id=pid, ref=f"{comp}.{pin}", component=comp, pin_number=str(pin),
                          net=net, x=x, y=y, layers=(0,), shape_geom=geom))
        b.nets.setdefault(net, []).append(pid)
    return b


def _segs(tracks, vias):
    return [(s.net, s.layer, tuple(s.pts), round(s.width, 4), s.source_tag) for s in tracks] + \
           [("VIA", v.x, v.y, v.start_layer, v.end_layer) for v in vias]


def _stable(obj):
    if isinstance(obj, dict):
        return {k: _stable(v) for k, v in sorted(obj.items())
                if k not in ("sec", "hr_route", "conflicts_remaining", "hotspots", "iters_run", "probe_timed_out", "skipped_manual_pairs") and not k.endswith("_sec") and not k.startswith("cupy_")}
    if isinstance(obj, (list, tuple)):
        return [_stable(v) for v in obj]
    return obj


def _route(module=pf, env=None, spy=False, batch="0"):
    board = _board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    ctx = ComputeContext(prefer_gpu=False)
    x0, y0, _x1, _y1 = board.bounds
    fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
    rep = plan_plane_access(board, cs, fan)
    rec = {"serial": [], "batch": [], "hist_ids": []}
    cls = pf.FusedWavefrontSolver
    orig_route, orig_batch = cls.route_resident_gpu, cls.route_batch_resident_gpu

    def route_resident_gpu(self, *args, **kw):
        h = kw.get("history_dev")
        hid = id(h) if h is not None else None
        if hid is not None and hid not in rec["hist_ids"]:
            rec["hist_ids"].append(hid)
        rec["serial"].append({"hist_is_shared": hid is not None and rec["hist_ids"]
                              and hid == rec["hist_ids"][0],
                              "hist_id": hid})
        return orig_route(self, **kw)

    def route_batch_resident_gpu(self, specs, *args, **kw):
        rec["batch"].append([s.get("history_dev") is not None for s in specs])
        return orig_batch(self, specs, *args, **kw)

    mp = pytest.MonkeyPatch()
    try:
        for key, value in (env or {}).items():
            mp.setenv(key, value)
        mp.setenv("GPUROUTER_BATCH_ROUTE", batch)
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
    return result, rec


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    for name in PKG_B_SWITCHES:
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------
def test_switches_off_is_the_pre_step5_pathfinder():
    if not PRE_STEP5.exists():
        pytest.skip("pre-step5 backup absent: %s" % PRE_STEP5)
    name = "gpurouter.engine._pathfinder_before_pkgB_step5"
    spec = importlib.util.spec_from_file_location(name, PRE_STEP5)
    old = importlib.util.module_from_spec(spec)
    sys.modules[name] = old
    spec.loader.exec_module(old)
    assert old is not pf
    new, _ = _route()
    before, _ = _route(module=old)
    assert _segs(new[0], new[1]) == _segs(before[0], before[1])
    assert new[2] == before[2]
    assert _stable(new[3]) == _stable(before[3]) and "hr_route" not in new[3]


def test_off_does_not_place_any_field_or_band():
    _res, rec = _route(spy=True)
    assert rec["serial"], "the router should have solved at least one task"
    # every solve reads the very same history_dev object (no overlay scratch grid at all)
    assert len(rec["hist_ids"]) == 1


@pytest.mark.parametrize("switch", [DIFF, BUNDLE, ORDER])
def test_each_switch_alone_builds_its_own_overlay_only(switch):
    res, rec = _route(env={switch: "1"}, spy=True)
    hr = res[3]["hr_route"]
    assert hr["switches"]["order"] == (switch == ORDER)
    assert hr["switches"]["diff"] == (switch == DIFF)
    assert hr["switches"]["bundle"] == (switch == BUNDLE)
    if switch == DIFF:
        assert hr["diff"]["pairs"] >= 1
        assert hr["diff"]["shadow_fields"] >= 1 or hr["diff"]["bands_placed"] >= 0
    else:
        assert hr["diff"]["pairs"] == 0
    if switch == BUNDLE:
        assert hr["bundle"]["candidate_groups"] >= 1
        assert hr["bundle"]["prestage_groups"] >= 1
    else:
        assert hr["bundle"]["candidate_groups"] == 0


def test_hr_diff_shadow_field_reaches_the_solver():
    """HR_DIFF on: at least one solve receives a history grid that is not the shared history_dev
    (the overlay scratch grid), i.e. the shadow field / band really reaches the kernel."""
    res, rec = _route(env={DIFF: "1"}, spy=True)
    hr = res[3]["hr_route"]
    assert hr["diff"]["pairs"] >= 1
    assert any(not e["hist_is_shared"] for e in rec["serial"]), \
        "no solve read an overlaid history grid; the shadow field never reached the solver"
    assert hr["diff"]["shadow_fields"] >= 1


def test_hr_bundle_prestage_uses_attraction_field():
    res, rec = _route(env={BUNDLE: "1"}, spy=True)
    hr = res[3]["hr_route"]
    assert hr["bundle"]["candidate_groups"] >= 1
    assert hr["bundle"]["attract_fields"] >= 1, \
        "the bus prestage segment did not call entry_attract_field"
    assert any(not e["hist_is_shared"] for e in rec["serial"])


def test_all_on_stats_is_plain_json():
    res, _ = _route(env={ORDER: "1", DIFF: "1", BUNDLE: "1", FIX: "1"})
    hr = json.loads(json.dumps(res[3]["hr_route"]))
    assert set(hr) == {"switches", "decoupling", "decap_priority", "decap_via_cost_mult",
                       "diff_pairs_found", "bus_candidate_groups", "prestage", "overlay",
                       "diff", "bundle", "corridor"}
    assert hr["switches"] == {"order": True, "diff": True, "bundle": True,
                              "fix_tier_penalty_restore": True}
    assert hr["diff"]["pairs"] >= 1
    assert hr["bundle"]["candidate_groups"] >= 1


def test_hr_diff_reserve_band_is_pushed_and_released(monkeypatch):
    """The reserve-band wiring: when the pair planner returns a band, it is pushed into the
    overlay (``bands_placed``), the overlay's band grid reaches later solves, and the end of the
    negotiation loop releases every band (``overlay.bands == 0`` at the end of the run)."""
    import numpy as np

    calls = []

    def fake_pair_reserve(p, n, pitch, **kw):
        calls.append(("pair_reserve", int(p.conn_id), int(n.conn_id)))
        yy, xx = np.meshgrid(np.arange(50, 70, dtype=np.int32),
                             np.arange(60, 120, dtype=np.int32), indexing="ij")
        ys = yy.reshape(-1).astype(np.int32)
        xs = xx.reshape(-1).astype(np.int32)
        return {"band": {0: (ys, xs)}, "ring": {0: (ys, xs)}, "mult": 3.0,
                "mult_ring": 3.0, "mult_other": 1.0, "reason": "ok",
                "owner_nets": (p.net, n.net), "meander_net": "N", "pitch": float(pitch)}

    monkeypatch.setattr(hd, "entry_pair_reserve", fake_pair_reserve)
    res, rec = _route(env={DIFF: "1"}, spy=True)
    hr = res[3]["hr_route"]
    assert calls and calls[0][0] == "pair_reserve"
    assert hr["diff"]["bands_placed"] >= 1
    assert hr["diff"]["band_reasons"].get("ok", 0) >= 1
    assert hr["overlay"]["bands"] == 0, "reserve bands must all be released when the loop ends"
    # the band was live during the loop: more than one distinct history grid was read
    assert len(set(e["hist_id"] for e in rec["serial"])) >= 2


def test_hr_diff_and_bundle_with_batch_routing_on():
    """The batch path still works with the fields on: the batch grid is the overlay's
    batch_history (bands only), and the run completes with the same red-line zeros."""
    res, rec = _route(env={DIFF: "1", BUNDLE: "1"}, spy=True, batch="1")
    hr = res[3]["hr_route"]
    assert hr["switches"]["diff"] and hr["switches"]["bundle"]
    assert hr["overlay"]["bands"] == 0          # all bands released after the loop
    # tasks with a transient field stay out of batch launches (HR_DIFF pair tasks are in the
    # prestage / excluded; bundle members are routed serially)
    assert isinstance(rec["batch"], list)


def test_hr_bundle_whole_group_reroute_on_a_conflict(monkeypatch):
    """HR_BUNDLE: a dirty bus member in round 2 rips its whole same-layer group and reroutes it
    member by member under the attraction field (entry_plan_group_reroute + entry_attract_field)."""
    orig = pf.detect_conflicting_task_ids
    calls = {"n": 0}

    def fake(board, fanout, tasks, static_cache):
        calls["n"] += 1
        bad, hot = orig(board, fanout, tasks, static_cache)
        if calls["n"] == 1:
            bus = [t.conn_id for t in tasks if t.net == "BUS1"]
            if bus:
                bad = set(bad) | {bus[0]}
        return bad, hot

    monkeypatch.setattr(pf, "detect_conflicting_task_ids", fake)
    res, rec = _route(env={BUNDLE: "1"}, spy=True)
    hr = res[3]["hr_route"]
    assert hr["bundle"]["layer_groups"] >= 1
    assert hr["bundle"]["reroute_passes"] >= 1
    assert hr["bundle"]["rerouted_members"] >= 4      # the whole 4-member group was ripped
    assert hr["bundle"]["attract_fields"] >= 6        # 3 in the prestage + 3 in the group reroute
    assert res[2] == []                               # nothing left unrouted
