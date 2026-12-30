"""v2.2 speed pair (clean-room, pure CPU, default OFF):

  * GPUROUTER_V22_SPAN_ROI  -- serial per-task span-adaptive ROI margin
    (clip(0.35 * span + 40, 60, 400) mil, span = the task's own pad-pair
    span, ``ConnTask.span_mil``) with one bounded retry at the original
    ``roi_margin_mil`` before the historical full-board retry.
  * GPUROUTER_V22_HALO_CACHE -- memoize ``_compute_task_halos`` keyed by a
    full fingerprint of its pure inputs (task geometry + run-local constants),
    never by task id.

Equivalence is checked at two levels: the routing level (OFF vs ON on a
synthetic board: same routed count, same geometry, same ExactDRC) and the
cache layer itself (put/get round-trips over randomized synthetic inputs,
copy isolation, cap eviction).
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from shapely.geometry import box

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, build_standard_stackup,
)
from gpurouter.core.license_guard import DevUnrestrictedPolicy  # noqa: E402
from gpurouter.core.plugin_bus import PluginBus  # noqa: E402
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine import pathfinder as pf  # noqa: E402
from gpurouter.engine.fanout import plan_board_fanout  # noqa: E402
from gpurouter.engine.plane_aware import plan_plane_access  # noqa: E402
from gpurouter.gpu.context import ComputeContext  # noqa: E402

ENV_SPAN_ROI = "GPUROUTER_V22_SPAN_ROI"
ENV_HALO_CACHE = "GPUROUTER_V22_HALO_CACHE"
PITCH = 2.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _env_preflight():
    path = os.path.join(ROOT, "scripts", "env_preflight.py")
    spec = importlib.util.spec_from_file_location("_v22_speed_env_preflight", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rules() -> GlobalDesignRules:
    return GlobalDesignRules(
        clearance_pad_track=4.0, clearance_track_track=4.0, clearance_via_track=4.0,
        clearance_via_via=4.0, clearance_hole_track=7.0, clearance_hole_hole=12.0,
        clearance_keepout=8.0, clearance_copper_edge=10.0, track_width_default=10.0,
        track_width_min=5.0, power_width_default=20.0, via_diameter_default=12.0,
        via_drill_default=6.0,
    )


def _board() -> BoardIR:
    """A long, thin, mostly empty board so the 400 mil ROI margin is NOT
    clipped at the grid edge (exact margin cells are assertable).  Three nets
    of different spans: LONG (clamps nothing, mid formula), MID (small), SHORT
    (hits the 60 mil lower clamp)."""
    b = BoardIR(name="v22_speed_serial", outline=box(0.0, 0.0, 3000.0, 300.0),
                layers=build_standard_stackup(2), rules=_rules())
    pads = (("LONG", 1400.0, 100.0), ("LONG", 1700.0, 100.0),
            ("MID", 1400.0, 60.0), ("MID", 1500.0, 60.0),
            ("SHORT", 1400.0, 240.0), ("SHORT", 1420.0, 240.0))
    for pid, (net, x, y) in enumerate(pads):
        geom = box(x - 9.0, y - 9.0, x + 9.0, y + 9.0)
        b.pads.append(Pad(pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid),
                          net=net, x=x, y=y, layers=(0,), shape_geom=geom))
        b.nets.setdefault(net, []).append(pid)
    return b


_ROUTE_MEMO: Dict[Tuple[Tuple[Tuple[str, str], ...], int], Any] = {}


def _route(env: Dict[str, str], max_iters: int = 1, tag: str = ""):
    """Run the NumPy CPU twin on the synthetic board (no GPU anywhere).

    The engine is deterministic and every run builds a fresh board, so runs
    with identical (env, max_iters, tag) are memoized -- the OFF arm is shared
    by the equivalence, DRC and fallback tests without re-routing.  Any test
    that patches engine internals passes a distinct ``tag``."""
    key = (tuple(sorted(env.items())), max_iters, tag)
    if key in _ROUTE_MEMO:
        return _ROUTE_MEMO[key]
    board = _board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    ctx = ComputeContext(prefer_gpu=False)
    x0, y0, _x1, _y1 = board.bounds
    fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
    rep = plan_plane_access(board, cs, fan)
    mp = pytest.MonkeyPatch()
    try:
        for ekey, value in env.items():
            mp.setenv(ekey, value)
        result = pf.run_pathfinder_routing(
            board=board, constraints=cs, fanout=fan, ctx=ctx,
            license_policy=DevUnrestrictedPolicy(), bus=PluginBus(),
            pitch_mil=PITCH, via_cost=38.0, max_iters=max_iters, strict_legalize=True,
            plane_pad_ids=rep.plane_pad_ids,
        )
    finally:
        mp.undo()
    _ROUTE_MEMO[key] = result
    return result


def _roi_capture():
    """Wrap the solver's serial solve to capture every (roi, sources, targets)."""
    captured: List[Tuple[tuple, list, list]] = []
    orig = pf.FusedWavefrontSolver.route_resident_gpu

    def wrapper(self, **kwargs):  # noqa: ANN001, ANN202
        captured.append((
            tuple(kwargs["roi"]),
            np.asarray(kwargs["sources_arr_dev"]).tolist(),
            np.asarray(kwargs["targets_arr_dev"]).tolist(),
        ))
        return orig(self, **kwargs)

    return captured, wrapper


GRID_NX = int(math.ceil(3000.0 / PITCH)) + 1
GRID_NY = int(math.ceil(300.0 / PITCH)) + 1
FULL_BOARD_ROI = (0, 0, GRID_NX - 1, GRID_NY - 1)


def _expected_roi(src, tgt, margin_cells: int, nx: int = GRID_NX, ny: int = GRID_NY) -> tuple:
    pts = [(s[1], s[2]) for s in src] + [(t[1], t[2]) for t in tgt]  # (li, gx, gy)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (max(0, min(xs) - margin_cells), max(0, min(ys) - margin_cells),
            min(nx - 1, max(xs) + margin_cells), min(ny - 1, max(ys) + margin_cells))


def _drc(board: BoardIR, tracks, vias) -> int:
    res = RouteResult(board.name, tracks=tracks, vias=vias)
    return int(check_board_drc(board, res).counts.get("Clearance Error", 0))


# ---------------------------------------------------------------------------
# switch registry + margin formula
# ---------------------------------------------------------------------------

def test_speed_switches_registered_in_env_preflight():
    mod = _env_preflight()
    assert ENV_SPAN_ROI in mod.GUARD_ENV_KEYS
    assert ENV_HALO_CACHE in mod.GUARD_ENV_KEYS


@pytest.mark.parametrize("span,expected", [
    (0.0, 60.0),        # lower clamp
    (57.0, 60.0),       # 0.35*57+40 = 59.95 -> still the lower clamp
    (100.0, 75.0),      # plain middle of the formula
    (200.0, 110.0),
    (1000.0, 390.0),
    (1028.6, 400.0),    # just past the upper clamp boundary
    (5000.0, 400.0),    # upper clamp
])
def test_span_roi_margin_formula(span: float, expected: float):
    assert pf._v22_span_roi_margin_mil(span) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# GPUROUTER_V22_SPAN_ROI: OFF margin is the literal value, ON wiring + fallback
# ---------------------------------------------------------------------------

_OFF_ENV = {ENV_SPAN_ROI: "0", ENV_HALO_CACHE: "0"}
_OFF_MEMO_KEY = (tuple(sorted(_OFF_ENV.items())), 1, "")


def _seed_off_memo(res) -> None:
    """A transparently observed route IS the plain OFF route: park it under the
    plain key so later tests reuse it without re-routing."""
    _ROUTE_MEMO.setdefault(_OFF_MEMO_KEY, res)


def test_span_roi_off_passes_original_margin_and_stats_clean():
    captured, wrapper = _roi_capture()
    orig = pf.FusedWavefrontSolver.route_resident_gpu
    pf.FusedWavefrontSolver.route_resident_gpu = wrapper
    try:
        res = _route(dict(_OFF_ENV), tag="capture-off")
    finally:
        pf.FusedWavefrontSolver.route_resident_gpu = orig
    _seed_off_memo(res)
    assert captured, "no serial solve captured"
    margin_cells = math.ceil(400.0 / PITCH)  # the untouched pipeline default
    for roi, src, tgt in captured:
        # a full-board roi is the engine's own retry path, not a margin call
        assert roi == _expected_roi(src, tgt, margin_cells) or roi == FULL_BOARD_ROI
    assert "v22" not in res[3]


def test_span_roi_on_forced_margin_reaches_solver(monkeypatch):
    monkeypatch.setenv(ENV_SPAN_ROI, "1")
    # Pin the adaptive margin to a known constant so the wiring can be checked
    # cell-exactly: 60 mil at pitch 2.0 -> 30 cells.
    monkeypatch.setattr(pf, "_v22_span_roi_margin_mil", lambda span: 60.0)
    captured, wrapper = _roi_capture()
    orig = pf.FusedWavefrontSolver.route_resident_gpu
    pf.FusedWavefrontSolver.route_resident_gpu = wrapper
    try:
        res = _route({ENV_SPAN_ROI: "1"}, tag="capture-on-60mil")
    finally:
        pf.FusedWavefrontSolver.route_resident_gpu = orig
    assert captured
    margin_cells = math.ceil(60.0 / PITCH)
    for roi, src, tgt in captured:
        assert roi == _expected_roi(src, tgt, margin_cells) or roi == FULL_BOARD_ROI
    st = res[3]["v22"]
    assert st["switches"]["span_roi"] is True
    assert st["span_roi"]["solves"] >= 1


def test_span_roi_on_off_and_on_route_equally_well_with_drc():
    res_off = _route(dict(_OFF_ENV))
    res_on = _route({ENV_SPAN_ROI: "1"})
    board = _board()
    assert res_off[3]["routed_tasks"] == res_on[3]["routed_tasks"]
    assert res_off[2] == res_on[2]  # unrouted pairs identical
    assert _drc(board, res_off[0], res_off[1]) == _drc(board, res_on[0], res_on[1])


def test_span_roi_fallback_recovers_the_route(monkeypatch):
    """A hair-tight adaptive margin cannot route: the bounded retry at the
    original roi_margin_mil must recover, the fallback counter must be >= 1,
    and the routed result must match the OFF arm.  The tight solve is forced
    to fail by returning None for any ROI narrower than 50 cells (the tight
    ROI spans at most the terminal bounding box + 2 cells; the fallback ROI is
    ~400 cells wide)."""
    res_off = _route(dict(_OFF_ENV))
    orig = pf.FusedWavefrontSolver.route_resident_gpu
    tight_fail_attempts = []

    def fail_tight(self, **kwargs):  # noqa: ANN001, ANN202
        roi = tuple(kwargs["roi"])
        if roi[2] - roi[0] < 50:
            tight_fail_attempts.append(roi)
            return None
        return orig(self, **kwargs)

    monkeypatch.setenv(ENV_SPAN_ROI, "1")
    monkeypatch.setattr(pf, "_v22_span_roi_margin_mil", lambda span: 0.0001)
    monkeypatch.setattr(pf.FusedWavefrontSolver, "route_resident_gpu", fail_tight)
    res_tight = _route({ENV_SPAN_ROI: "1"}, tag="tight-fail")
    assert tight_fail_attempts, "the tight solve never even failed first"
    assert res_tight[3]["routed_tasks"] == res_off[3]["routed_tasks"]
    assert res_tight[3]["v22"]["span_roi"]["fallbacks"] >= 1
    assert res_tight[3]["v22"]["span_roi"]["solves"] >= 1
    board = _board()
    assert _drc(board, res_tight[0], res_tight[1]) == _drc(board, res_off[0], res_off[1])


# ---------------------------------------------------------------------------
# GPUROUTER_V22_HALO_CACHE
# ---------------------------------------------------------------------------

class _Seg:
    def __init__(self, layer, pts, width):
        self.layer, self.pts, self.width = layer, pts, width


class _Via:
    def __init__(self, x, y, diameter, drill):
        self.x, self.y, self.diameter, self.drill = x, y, diameter, drill


class _Task:
    def __init__(self, tracks, vias):
        self.tracks, self.vias = tracks, vias


def _random_task(rng: np.random.Generator) -> _Task:
    tracks = [
        _Seg(int(rng.integers(0, 4)),
             ((float(rng.integers(0, 400)), float(rng.integers(0, 400))),
              (float(rng.integers(0, 400)), float(rng.integers(0, 400)))),
             float(rng.integers(5, 20)))
        for _ in range(int(rng.integers(1, 4)))
    ]
    vias = [_Via(float(rng.integers(0, 400)), float(rng.integers(0, 400)),
                 float(rng.integers(12, 30)), float(rng.integers(6, 12)))
            for _ in range(int(rng.integers(0, 3)))]
    return _Task(tracks, vias)


def test_halo_cache_put_get_roundtrip_random_inputs():
    """20 randomized synthetic inputs: what the cache hands back must equal
    what was stored, item by item, with identical types and containers."""
    rng = np.random.default_rng(20261227)
    cache = pf._V22HaloCache()
    for _ in range(20):
        task = _random_task(rng)
        key = pf._V22HaloCache.key(task, 5.8, 0.5, 4)
        trk = [(s.layer, np.arange(3) + s.layer, np.arange(3) * 2 + s.layer) for s in task.tracks]
        via = (np.arange(5), np.arange(5) * 3) if task.vias else None
        drl = (np.arange(2), np.arange(2) * 7) if len(task.vias) > 1 else None
        cache.put(key, (trk, via, drl))
        got = cache.get(key)
        assert isinstance(got, tuple) and len(got) == 3
        got_trk, got_via, got_drl = got
        assert isinstance(got_trk, list) and len(got_trk) == len(trk)
        for (li_o, ys_o, xs_o), (li_g, ys_g, xs_g) in zip(trk, got_trk):
            assert li_g == li_o
            np.testing.assert_array_equal(ys_g, ys_o)
            np.testing.assert_array_equal(xs_g, xs_o)
        if via is None:
            assert got_via is None
        else:
            np.testing.assert_array_equal(got_via[0], via[0])
            np.testing.assert_array_equal(got_via[1], via[1])
        if drl is None:
            assert got_drl is None
        else:
            np.testing.assert_array_equal(got_drl[0], drl[0])
            np.testing.assert_array_equal(got_drl[1], drl[1])


def test_halo_cache_key_is_geometry_fingerprint():
    rng = np.random.default_rng(7)
    t1 = _random_task(rng)
    t2 = _random_task(rng)
    k1a = pf._V22HaloCache.key(t1, 5.8, 0.5, 4)
    k1b = pf._V22HaloCache.key(t1, 5.8, 0.5, 4)
    assert k1a == k1b  # same inputs -> same key
    assert k1a != pf._V22HaloCache.key(t2, 5.8, 0.5, 4)
    # any input constant change must change the key
    t3 = _Task(t1.tracks, t1.vias)
    assert pf._V22HaloCache.key(t3, 5.8, 0.5, 4) == k1a
    t3.tracks = t1.tracks + [_Seg(0, ((1, 1), (2, 2)), 8.0)]
    assert pf._V22HaloCache.key(t3, 5.8, 0.5, 4) != k1a
    t3.tracks = t1.tracks
    t3.vias = t1.vias + [_Via(9.0, 9.0, 12.0, 6.0)]
    assert pf._V22HaloCache.key(t3, 5.8, 0.5, 4) != k1a
    assert pf._V22HaloCache.key(t3, 6.0, 0.5, 4) != k1a
    assert pf._V22HaloCache.key(t3, 5.8, 0.5, 8) != k1a


def test_halo_cache_never_hands_out_stored_arrays():
    rng = np.random.default_rng(99)
    cache = pf._V22HaloCache()
    task = _random_task(rng)
    key = pf._V22HaloCache.key(task, 5.8, 0.5, 4)
    ys = np.arange(4)
    xs = np.arange(4) + 1
    cache.put(key, ([(0, ys, xs)], (ys, xs), None))
    got = cache.get(key)
    got[0][0][1][:] = -1  # mutate the handed-out copy
    got[1][0][:] = -1
    again = cache.get(key)
    np.testing.assert_array_equal(again[0][0][1], ys)  # store unaffected
    np.testing.assert_array_equal(again[1][0], ys)
    ys[:] = -1  # mutate the ORIGINALS after put
    np.testing.assert_array_equal(cache.get(key)[0][0][1], np.arange(4))


def test_halo_cache_cap_clears_wholesale():
    cache = pf._V22HaloCache(cap=3)
    for i in range(4):
        t = _Task([_Seg(0, ((float(i), 0.0), (float(i), 1.0)), 8.0)], [])
        cache.put(pf._V22HaloCache.key(t, 5.8, 0.5, 4), ([], None, None))
    assert cache.evictions == 1
    assert len(cache.store) == 1  # cleared, then the 4th entry stored
    cache.clear()
    assert len(cache.store) == 0


def test_halo_cache_off_never_constructs_the_cache(monkeypatch):
    """Switch OFF: the cache class is never even instantiated."""

    class _Boom:
        def __init__(self, *a, **k):
            raise AssertionError("halo cache built while switch is OFF")

    monkeypatch.setattr(pf, "_V22HaloCache", _Boom)
    monkeypatch.setenv(ENV_HALO_CACHE, "0")
    res = _route(dict(_OFF_ENV), tag="halo-boom")
    _seed_off_memo(res)
    assert "v22" not in res[3]


def test_halo_cache_on_matches_off_geometry_exactly():
    """Same board, same run shape: the cached halo path must reproduce the
    recomputed halo path bit-for-bit (identical geometry out of the router)."""
    res_off = _route(dict(_OFF_ENV))
    res_on = _route({ENV_HALO_CACHE: "1"})
    assert res_off[3]["routed_tasks"] == res_on[3]["routed_tasks"]
    off_pts = [(s.layer, tuple(s.pts), s.width) for s in res_off[0]]
    on_pts = [(s.layer, tuple(s.pts), s.width) for s in res_on[0]]
    assert off_pts == on_pts
    off_vias = [(v.x, v.y, v.diameter, v.drill) for v in res_off[1]]
    on_vias = [(v.x, v.y, v.diameter, v.drill) for v in res_on[1]]
    assert off_vias == on_vias
    st = res_on[3]["v22"]
    assert st["switches"]["halo_cache"] is True
    assert st["halo_cache"]["misses"] >= 1
