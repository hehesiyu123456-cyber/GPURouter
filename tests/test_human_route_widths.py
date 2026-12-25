"""Package A · ``engine/human_route.py`` pure CPU tests (width tiers, masks, BGA neck-down).

Covers blueprint items: at most three width tiers, one dilated obstacle mask per
tier ("0.5 * tier width + clearance"), BGA neck-down, hooks inert with the
switches off and changing task parameters with them on.  Everything here runs
on NumPy only; no GPU and no benchmark board is touched.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point, box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpurouter.core.constraints import ConstraintsSet, NetConstraint  # noqa: E402
from gpurouter.core.ir import (BoardIR, GlobalDesignRules, Pad,  # noqa: E402
                               TrackSeg, build_standard_stackup)
from gpurouter.engine import human_route as hr  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(hr.TRUE_WIDTH_ENV, raising=False)
    monkeypatch.delenv(hr.AUTHOR_RULES_ENV, raising=False)
    hr.reset_rules_cache()
    hr.set_wrong_way(None)
    yield
    hr.reset_rules_cache()
    hr.set_wrong_way(None)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _rules(clearance=4.0, track_min=5.0, track_default=10.0, power=20.0):
    return GlobalDesignRules(
        clearance_pad_track=clearance, clearance_track_track=clearance,
        clearance_via_track=clearance, clearance_via_via=clearance,
        clearance_hole_track=7.0, clearance_hole_hole=12.0, clearance_keepout=clearance,
        clearance_copper_edge=10.0, track_width_default=track_default,
        track_width_min=track_min, power_width_default=power,
        via_diameter_default=12.0, via_drill_default=6.0,
    )


def _board(name="pkgA_unit", w=600.0, h=400.0, rules=None, layers=4):
    b = BoardIR(name=name, outline=box(0.0, 0.0, w, h), layers=build_standard_stackup(layers),
                rules=rules or _rules())
    return b


def _add_pad(b, pid, comp, pin, net, x, y, layer=0, diameter=None, sx=None, sy=None):
    if diameter is not None:
        geom = Point(x, y).buffer(0.5 * diameter, quad_segs=8)
    else:
        geom = box(x - 0.5 * sx, y - 0.5 * sy, x + 0.5 * sx, y + 0.5 * sy)
    b.pads.append(Pad(pad_id=pid, ref=f"{comp}.{pin}", component=comp, pin_number=str(pin),
                      net=net, x=x, y=y, layers=(layer,), shape_geom=geom))
    if net:
        b.nets.setdefault(net, []).append(pid)


def _task(cid, net, span, neck_w=5.8):
    return SimpleNamespace(conn_id=cid, net=net, span_mil=span, neck_w=neck_w)


def _fake_sfield(board, nx=200, ny=200, nl=2, pitch=2.0, extra=()):
    """Minimal stand-in for ``ExactStaticField`` backed by NumPy.

    ``extra`` adds more foreign pads as ``(net, cx, cy, radius)`` in mil; the
    hard mask holds the two right-most columns (netless copper / outline).
    """
    ctx = SimpleNamespace(xp=np)
    sf = SimpleNamespace(
        board=board, ctx=ctx, nx=nx, ny=ny, nl=nl, pitch=pitch, ox=0.0, oy=0.0,
        static_neck_cpu=np.zeros((nl, ny, nx), dtype=np.int16),
        hard_perm_cpu=np.zeros((nl, ny, nx), dtype=np.uint8),
    )
    sf.static_neck_dev = sf.static_neck_cpu
    sf.hard_perm_dev = sf.hard_perm_cpu
    sf.net_neck_stamps_dev = {}
    sf.net_extra_neck_stamps_dev = {}

    def xy_to_grid(x, y):
        return (max(0, min(nx - 1, int(round((x - 0.0) / pitch)))),
                max(0, min(ny - 1, int(round((y - 0.0) / pitch)))))

    sf.xy_to_grid = xy_to_grid
    # Foreign pad of net A at (10, 10) and one of net B at (50, 40).
    for name, cx, cy, rad in tuple(extra) + (("A", 10.0, 10.0, 6.0), ("B", 50.0, 40.0, 6.0)):
        ys, xs = [], []
        for gy in range(ny):
            for gx in range(nx):
                if math.hypot(gx * pitch - cx, gy * pitch - cy) <= rad:
                    ys.append(gy)
                    xs.append(gx)
        ys_a, xs_a = np.asarray(ys, dtype=np.int32), np.asarray(xs, dtype=np.int32)
        for li in range(nl):
            sf.static_neck_cpu[li, ys_a, xs_a] += 1
        sf.net_neck_stamps_dev[name] = [
            (li, ys_a, xs_a, np.ones((len(ys_a),), dtype=np.int16)) for li in range(nl)
        ]
    sf.hard_perm_cpu[:, :, nx - 2:] = 1
    return sf


# ---------------------------------------------------------------------------
# switches (default OFF)
# ---------------------------------------------------------------------------
def test_switches_default_off_and_exact_values(monkeypatch):
    assert hr.true_width_enabled() is False
    assert hr.author_rules_path() == ""
    assert hr.author_rules_enabled() is False
    assert hr.load_rules() is None
    monkeypatch.setenv(hr.TRUE_WIDTH_ENV, "0")
    monkeypatch.setenv(hr.AUTHOR_RULES_ENV, "0")
    assert hr.true_width_enabled() is False and hr.author_rules_enabled() is False
    monkeypatch.setenv(hr.TRUE_WIDTH_ENV, "true")
    assert hr.true_width_enabled() is False
    monkeypatch.setenv(hr.TRUE_WIDTH_ENV, "1")
    monkeypatch.setenv(hr.AUTHOR_RULES_ENV, " some/rules.json ")
    assert hr.true_width_enabled() is True
    assert hr.author_rules_path() == "some/rules.json"


def test_preflight_table_lists_both_switches():
    text = (ROOT / "scripts" / "env_preflight.py").read_text(encoding="utf-8")
    for key in (hr.TRUE_WIDTH_ENV, hr.AUTHOR_RULES_ENV):
        assert '"%s"' % key in text


# ---------------------------------------------------------------------------
# rules JSON: learned / default table / same-board files share one reader
# ---------------------------------------------------------------------------
LEARNED = {
    "schema_version": "author_rules/1",
    "width_tiers": {"signal": 5.0074, "power_branch": 13.6048, "power_trunk": 12.7384},
    "netclass": {
        "power": {"trunk_width_mil": 12.7384, "branch_width_mil": 13.6048, "neck_width_mil": 8.0247},
        "gnd": {"trunk_width_mil": 10.3587, "branch_width_mil": 5.0718, "neck_width_mil": 5.3177},
        "differential": {"trunk_width_mil": 4.0061, "branch_width_mil": None, "neck_width_mil": None},
        "signal": {"trunk_width_mil": 5.0074},
    },
    "layer_prefs": {
        "TopLayer": {"direction": "H", "share": 0.51},
        "Inner1": {"direction": "V", "share": 0.7},
        "BottomLayer": {"direction": None, "share": 0.40},
    },
}


def test_parse_rules_three_sources(tmp_path):
    learned = hr.parse_rules(LEARNED, "learned")
    assert learned is not None
    assert learned.width_tiers["power_trunk"] == 12.7384
    assert learned.class_width["gnd"]["neck"] == 5.3177
    assert learned.layer_direction == {"TopLayer": "H", "Inner1": "V", "BottomLayer": None}
    assert learned.target_for("power") == 12.7384 and learned.target_for("differential") == 4.0061

    default_tbl = ROOT / "benchmarks" / "rules" / "default_width_tiers.json"
    if default_tbl.exists():
        tbl = hr.load_rules(str(default_tbl))
        assert tbl is not None and tbl.width_tiers["power_branch"] == 10.92
        assert tbl.target_for("gnd") == 10.92 and tbl.layer_direction == {}

    same_board = ROOT / "benchmarks" / "out" / "pkgB_same_board_rules_20261218" / "rules_same_board_M4.json"
    if same_board.exists():
        sb = hr.load_rules(str(same_board))
        assert sb is not None and sb.layer_direction.get("Inner3") == "V"

    for bad in ("[]", "{", '{"schema_version": "author_rules/2", "width_tiers": {"signal": 5}}',
                '{"note": "nothing usable"}'):
        p = tmp_path / "bad.json"
        p.write_text(bad, encoding="utf-8")
        assert hr.load_rules(str(p)) is None
    assert hr.load_rules(str(tmp_path / "missing.json")) is None


def test_rules_env_switch_and_cache(monkeypatch, tmp_path):
    p = tmp_path / "rules.json"
    p.write_text(json.dumps(LEARNED), encoding="utf-8")
    monkeypatch.setenv(hr.AUTHOR_RULES_ENV, str(p))
    assert hr.author_rules_enabled()
    first = hr.load_rules()
    assert first is not None and hr.load_rules() is first
    hr.reset_rules_cache()
    assert hr.load_rules() is not None


def test_wrong_way_sweep_selection(monkeypatch, tmp_path):
    assert hr.WRONG_WAY_SWEEP == (1.3, 1.6, 2.0)
    assert hr.wrong_way_value() == 1.3
    hr.set_wrong_way(1.6)
    assert hr.wrong_way_value() == 1.6
    hr.set_wrong_way(None)
    rules = hr.parse_rules(LEARNED, "x")
    assert hr.wrong_way_value(rules) == 1.3
    raw = dict(LEARNED, wrong_way_penalty=2.0)
    assert hr.wrong_way_value(hr.parse_rules(raw, "x")) == 2.0
    assert hr.wrong_way_value(hr.parse_rules(dict(LEARNED, wrong_way_penalty=0.4), "x")) == 1.3


# ---------------------------------------------------------------------------
# tier plan and task assignment
# ---------------------------------------------------------------------------
def test_plan_tiers_board_rules_without_rules_file():
    b = _board()
    base = max(b.rules.track_width_min + 0.8, 5.8)
    plan = hr.plan_tiers(b, base, None)
    assert plan.source == "board_rules"
    assert (plan.signal_w, plan.branch_w, plan.trunk_w) == (base, 10.0, 20.0)
    # a power tier is never narrower than the routing skeleton (M2: track default 7.87 < base 8.67)
    m2 = _board(rules=_rules(clearance=7.92, track_min=7.87, track_default=7.87, power=20.0))
    assert (plan2 := hr.plan_tiers(m2, max(7.87 + 0.8, 5.8), None)).widths == [8.67, 20.0]
    assert len(plan.widths) <= hr.MAX_TIERS


def test_plan_tiers_with_rules_and_clamps():
    b = _board(rules=_rules(track_min=6.5))
    base = max(6.5 + 0.8, 5.8)
    plan = hr.plan_tiers(b, base, hr.parse_rules(LEARNED, "x"))
    assert plan.source.startswith("author_rules")
    # 5.0074 is below the board minimum 6.5: clamped up, never below the rule.
    assert plan.signal_w == 6.5
    assert plan.branch_w == 13.6048 and plan.trunk_w == 12.7384
    assert plan.neck_width("power") == min(8.0247, base)
    assert plan.neck_width("signal") == base
    wide = hr.plan_tiers(_board(), 5.8, hr.parse_rules(
        {"width_tiers": {"signal": 5.0, "power_branch": 90.0, "power_trunk": 70.0}}, "x"))
    assert wide.branch_w == hr.MAX_TIER_WIDTH_MIL and wide.trunk_w == hr.MAX_TIER_WIDTH_MIL
    assert len(wide.widths) <= 3


def _task_net_map():
    tasks = [
        _task(0, "VCC", 400.0), _task(1, "VCC", 100.0), _task(2, "VCC", 250.0),   # power net
        _task(3, "GND", 300.0), _task(4, "GND", 20.0),                            # ground net
        _task(5, "CLK_P", 200.0), _task(6, "CLK_N", 200.0),                       # differential
        _task(7, "SD_IO", 80.0),                                                   # signal
    ]
    m = {"VCC": [0, 1, 2], "GND": [3, 4], "CLK_P": [5], "CLK_N": [6], "SD_IO": [7]}
    return tasks, m


def test_assign_task_widths_three_tiers():
    tasks, m = _task_net_map()
    b = _board()
    b.nets.update({net: [] for net in m})
    cs = _constraints(b)
    plan = hr.plan_tiers(b, 5.8, None)
    info = hr.assign_task_widths(tasks, m, b, cs, plan)
    # signal and differential nets -> signal tier (the skeleton width)
    assert [tasks[i].neck_w for i in (5, 6, 7)] == [5.8, 5.8, 5.8]
    assert [info["tier"][i] for i in (5, 6, 7)] == ["signal"] * 3
    # ground -> power branch tier
    assert [tasks[i].neck_w for i in (3, 4)] == [10.0, 10.0]
    assert info["tier"][3] == "power_branch"
    # power: the task(s) spanning >= half the net's longest task are trunks, the rest branches
    assert tasks[0].neck_w == 20.0 and tasks[2].neck_w == 20.0 and tasks[1].neck_w == 10.0
    assert info["tier"][0] == "power_trunk" and info["tier"][1] == "power_branch"
    assert set(info["width"].values()) == {5.8, 10.0, 20.0}
    assert info["customer_min"] == []
    # BGA neck never exceeds the task width nor the skeleton width
    assert all(info["neck"][c] <= info["width"][c] for c in info["width"])


def test_assign_task_widths_customer_minimum_is_a_floor():
    b = _board()
    tasks, m = _task_net_map()
    b.nets.update({net: [] for net in m})
    cs = _constraints(b)
    nc = cs.per_net["GND"]
    nc.min_width_mil = 30.0
    plan = hr.plan_tiers(b, 5.8, None)
    info = hr.assign_task_widths(tasks, m, b, cs, plan)
    assert tasks[3].neck_w == 30.0 and tasks[4].neck_w == 30.0
    assert info["customer_min"] == [3, 4]
    assert info["neck"][3] == 30.0


# ---------------------------------------------------------------------------
# BGA fields
# ---------------------------------------------------------------------------
def _bga_board(rows=5, cols=5, pitch=26.0, dia=12.0, cx=300.0, cy=200.0, with_nets=True):
    b = _board()
    pid = 0
    for r in range(rows):
        for c in range(cols):
            net = ""
            if with_nets and (r, c) == (0, 0):
                net = "VCC"
            if with_nets and (r, c) == (rows - 1, cols - 1):
                net = "GND"
            _add_pad(b, pid, "U1", pid, net, cx + c * pitch, cy + r * pitch, diameter=dia)
            pid += 1
    return b


def test_bga_fields_detection():
    b = _bga_board()
    boxes = hr.bga_fields(b)
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0]
    assert (x0, y0, x1, y1) == (300.0 - 6.0, 200.0 - 6.0, 300.0 + 4 * 26.0 + 6.0, 200.0 + 4 * 26.0 + 6.0)
    # Netless balls still count as the field (they are copper a wide trace must clear).
    assert len(hr.bga_fields(_bga_board(with_nets=False))) == 1
    # A two-row connector is not a BGA field; nor are big / elongated pads.
    assert hr.bga_fields(_bga_board(rows=2)) == []
    assert hr.bga_fields(_bga_board(dia=45.0)) == []
    b2 = _board()
    for i in range(25):
        _add_pad(b2, i, "U9", i, "", 100 + (i % 5) * 30, 100 + (i // 5) * 30, sx=10.0, sy=50.0)
    assert hr.bga_fields(b2) == []
    assert hr.bga_fields(_board()) == []


def test_bga_fields_find_a_ball_field_the_regular_pitch_detector_misses():
    """M4's 565-ball RK3566 fails ``detect_bga_arrays`` (irregular 2-mil clustering)."""
    from gpurouter.engine.fanout import detect_bga_arrays

    b = _board()
    pid = 0
    ang = math.radians(2.0)
    for r in range(12):
        for c in range(12):
            # A slightly rotated package: row / column centres drift by far more
            # than the detector's 2 mil clustering tolerance (as on M4's U20).
            u, v = (c - 5.5) * 26.0, (r - 5.5) * 26.0
            x = 300.0 + u * math.cos(ang) - v * math.sin(ang)
            y = 200.0 + u * math.sin(ang) + v * math.cos(ang)
            _add_pad(b, pid, "U20", pid, "", x, y, diameter=10.6)
            pid += 1
    assert detect_bga_arrays(b) == []
    assert len(hr.bga_fields(b)) == 1


# ---------------------------------------------------------------------------
# mask dilation radius
# ---------------------------------------------------------------------------
def _brute_force_covers(k, e, radius, pitch=2.0, trials=6, span=14, slack=0.1):
    """Every lattice cell within ``(radius - slack) + e`` of a point obstacle has a
    lattice neighbour within ``k`` cells that is within ``radius - slack`` of it
    (``slack`` covers the inscribed buffer polygons of the base build, so this
    still encloses every cell a trace of the wider tier must keep clear of)."""
    rng = np.random.RandomState(7)
    g = np.arange(-span, span + 1) * pitch
    for _ in range(trials):
        dx, dy = rng.uniform(0, pitch, 2)
        xx, yy = np.meshgrid(g - dx, g - dy)
        d = np.hypot(xx, yy)
        near = np.column_stack((yy[d <= radius - slack], xx[d <= radius - slack]))
        assert len(near) > 0
        for cy, cx in zip(yy[d <= radius - slack + e], xx[d <= radius - slack + e]):
            assert np.hypot(near[:, 0] - cy, near[:, 1] - cx).min() <= k * pitch + 1e-9


@pytest.mark.parametrize("radius", [6.95, 9.0, 12.755, 20.0])
@pytest.mark.parametrize("width", [10.0, 10.92, 12.08, 13.6048, 20.0, 30.0, 40.0])
def test_dilation_radius_is_a_guaranteed_superset(radius, width):
    base = 5.8
    e = hr.effective_extra(width, base, 2.0, radius)
    k = hr.dilation_cells(width, base, 2.0, radius)
    assert k >= 1 and e > 0
    _brute_force_covers(k, e, radius)


def test_dilation_radius_properties():
    base = 5.8
    assert hr.dilation_cells(base, base, 2.0, 6.95) == 0
    assert hr.dilation_cells(5.0, base, 2.0, 6.95) == 0
    ks = [hr.dilation_cells(w, base, 2.0, 6.95) for w in (8.0, 10.0, 12.08, 16.0, 20.0, 30.0)]
    assert ks == sorted(ks) and all(k >= 1 for k in ks)
    # a tier only a fraction of a mil wider than the skeleton is covered by the skeleton's own slack
    assert hr.dilation_cells(6.0, base, 2.0, 6.95) == 0 and hr.effective_extra(6.0, base, 2.0, 6.95) == 0
    assert hr.dilation_cells(6.4, base, 2.0, 6.95) >= 1
    # Without a known base radius the most conservative one is assumed.
    for w in (10.0, 12.08, 20.0):
        assert hr.dilation_cells(w, base, 2.0, None) >= hr.dilation_cells(w, base, 2.0, 6.95)


def test_plain_ceil_of_extra_distance_is_not_a_superset():
    """Documents why the radius is not ``ceil(e / pitch)``: near a convex corner a
    cell of the exact buffer can be farther than that from every blocked cell."""
    base, radius = 5.8, 12.755
    leaks = []
    for w in np.arange(9.0, 24.0, 0.5):
        e = hr.effective_extra(float(w), base, 2.0, radius)
        k = int(math.ceil(e / 2.0 - 1e-9))
        try:
            _brute_force_covers(k, e, radius)
        except AssertionError:
            leaks.append((float(w), k, hr.dilation_cells(float(w), base, 2.0, radius)))
    assert leaks, "expected at least one width where ceil(e / pitch) leaks"
    assert all(k_cons > k_ceil for _w, k_ceil, k_cons in leaks)


def test_disk_offsets_and_dilate_helpers():
    assert hr.disk_offsets(0).tolist() == [[0, 0]]
    assert len(hr.disk_offsets(1)) == 5 and len(hr.disk_offsets(2)) == 13 and len(hr.disk_offsets(3)) == 29
    ys, xs = hr.dilate_indices(np.array([5]), np.array([5]), 1, 10, 10)
    assert sorted(zip(ys.tolist(), xs.tolist())) == [(4, 5), (5, 4), (5, 5), (5, 6), (6, 5)]
    # clipped at the border, unique cells
    ys, xs = hr.dilate_indices(np.array([0, 0, 1]), np.array([0, 0, 0]), 1, 10, 10)
    assert sorted(zip(ys.tolist(), xs.tolist())) == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]
    m = np.zeros((2, 6, 6), dtype=np.uint8)
    m[:, 3, 3] = 1
    d = hr.dilate_binary(m, 1)
    assert d.sum() == 10 and d[0, 3, 3] == 1 and d[0, 0, 0] == 0


# ---------------------------------------------------------------------------
# per-tier grids
# ---------------------------------------------------------------------------
def test_tier_context_masks_stamps_and_demand():
    b = _board(layers=2)
    sf = _fake_sfield(b)
    tasks = [_task(0, "A", 100.0, 20.0), _task(1, "A", 100.0, 5.8), _task(2, "C", 100.0, 20.0)]
    ctx = hr.TierContext(sf, 5.8, [])
    ctx.install({0: 20.0, 1: 5.8, 2: 20.0}, {0: 5.8, 1: 5.8, 2: 5.8}, {0: "power_trunk", 1: "signal", 2: "power_trunk"})
    k = ctx.k_of(tasks[0])
    assert k >= 1 and ctx.k_of(tasks[1]) == 0
    assert sorted(ctx.ks) == [0, k]
    # k == 0 is the untouched base field
    assert ctx.neck_dev[0] is sf.static_neck_dev and ctx.hard_dev[0] is sf.hard_perm_dev
    base_demand = np.zeros((2, 200, 200), dtype=np.int16)
    assert ctx.grids(tasks[1], base_demand)[2] is base_demand
    assert ctx.grids(tasks[0], base_demand)[2] is ctx.demand_dev[k]
    # tier mask is a superset of the skeleton mask, hard mask too
    assert bool(np.all((sf.static_neck_cpu > 0) <= (ctx.neck_dev[k] > 0)))
    assert bool(np.all(sf.hard_perm_cpu <= ctx.hard_dev[k]))
    assert int((ctx.neck_dev[k] > 0).sum()) > int((sf.static_neck_cpu > 0).sum())
    assert int((ctx.hard_dev[k] > 0).sum()) > int((sf.hard_perm_cpu > 0).sum())
    assert ctx.stats["mask_cells"][str(k)] == int((ctx.neck_dev[k] > 0).sum())

    # Open net A on the tier mask: its own pad stops blocking, net B's stays.
    before = ctx.neck_dev[k].copy()
    ctx.mirror_net_stamps("A", -1)
    _li, ys_a, xs_a, _c = sf.net_neck_stamps_dev["A"][0]
    _li, ys_b, xs_b, _c = sf.net_neck_stamps_dev["B"][0]
    assert bool(np.all(ctx.neck_dev[k][0, ys_a, xs_a] == 0))
    assert bool(np.all(ctx.neck_dev[k][0, ys_b, xs_b] > 0))
    ctx.mirror_net_stamps("A", +1)
    assert np.array_equal(ctx.neck_dev[k], before)

    # Demand: the halo is grown by k cells, written once per cell, undone exactly.
    halo = np.zeros((2, 200, 200), dtype=bool)
    halo[:, 120:123, 150:153] = True
    ys, xs = np.nonzero(halo[0])
    tasks[2].halo_dev = [(0, ys.astype(np.int32), xs.astype(np.int32)), (1, ys.astype(np.int32), xs.astype(np.int32))]
    tasks[2].halo_version = 1
    ctx.scatter_demand(tasks[2], +1)
    grown = ctx.demand_dev[k][0] > 0
    assert int(grown.sum()) == int(np.count_nonzero(hr.dilate_binary(halo[:1].astype(np.uint8), k)[0]))
    assert int(ctx.demand_dev[k].max()) == 1
    parts = ctx.halo_cells(tasks[2], k)
    assert len(parts) == 2 and len(parts[0][1]) == int(grown.sum())
    assert len(ctx.halo_cells(tasks[2], 0)[0][1]) == 9
    ctx.scatter_demand(tasks[2], -1)
    assert int(ctx.demand_dev[k].sum()) == 0
    # A new halo version invalidates the cached dilation.
    tasks[2].halo_version = 2
    assert ctx._halo_cache[(2, k)][0] == 1
    ctx.halo_cells(tasks[2], k)
    assert ctx._halo_cache[(2, k)][0] == 2


def test_packed_stamp_build_matches_per_stamp_index_dilation():
    rng = np.random.RandomState(11)
    b = _board(layers=3)
    sf = _fake_sfield(b, nx=60, ny=50, nl=3)
    # 9 nets, several (net, layer) stamps each with overlapping halos of other nets
    sf.net_neck_stamps_dev = {}
    sf.static_neck_cpu[:] = 0
    for n in range(9):
        entries = []
        for li in rng.choice(3, size=int(rng.randint(1, 4)), replace=False):
            gy, gx = rng.randint(5, 45), rng.randint(5, 55)
            yy, xx = np.nonzero(np.hypot(*np.mgrid[0:50, 0:60] - np.array([[[gy]], [[gx]]])) <= 7.0)
            ys, xs = yy.astype(np.int32), xx.astype(np.int32)
            sf.static_neck_cpu[li, ys, xs] += 1
            entries.append((int(li), ys, xs, np.ones((len(ys),), dtype=np.int16)))
        sf.net_neck_stamps_dev["N%d" % n] = entries
    for boxes in ([], [(20.0, 20.0, 70.0, 60.0)]):
        ctx = hr.TierContext(sf, 5.8, boxes)
        ctx.install({0: 20.0}, {0: 5.8}, {0: "power_trunk"})
        k = ctx.k_of(_task(0, "N0", 100.0, 20.0))
        grid = np.asarray(ctx.neck_dev[k])
        ref = np.zeros_like(sf.static_neck_cpu)
        for net, entries in sf.net_neck_stamps_dev.items():
            got = {(li): (set(zip(ys.tolist(), xs.tolist()))) for li, ys, xs, _c in ctx.neck_stamps[k][net]}
            for li, ys, xs, _c in entries:
                dy, dx = hr.dilate_indices(ys, xs, k, 50, 60)
                cells = set(zip(dy.tolist(), dx.tolist()))
                if boxes:
                    x0, y0, x1, y1 = boxes[0]
                    base_cells = set(zip(ys.tolist(), xs.tolist()))
                    cells = {c for c in cells if not (x0 <= 2.0 * c[1] <= x1 and y0 <= 2.0 * c[0] <= y1)
                             or c in base_cells}
                assert got[li] == cells, (net, li)
                for y, x in cells:
                    ref[li, y, x] += 1
        assert np.array_equal(grid, ref)


def test_halo_grower_raster_path_matches_index_path(monkeypatch):
    """Huge halos are grown as a raster (no ``cupy.unique``); both paths give the same cells."""
    b = _board(layers=3)
    sf = _fake_sfield(b, nx=60, ny=50, nl=3)
    sf.net_neck_stamps_dev = {}
    yy, xx = np.nonzero(np.hypot(*(np.mgrid[0:50, 0:60] - np.array([[[25.0]], [[30.0]]]))) <= 9.0)
    entries = [(li, yy.astype(np.int32), xx.astype(np.int32), np.ones((len(yy),), dtype=np.int16))
               for li in (0, 2)]
    ctx = hr.TierContext(sf, 5.8, [])
    ctx.install({0: 20.0}, {0: 5.8}, {0: "power_trunk"})
    k = ctx.k_of(_task(0, "N", 100.0, 20.0))
    task = SimpleNamespace(conn_id=7, halo_version=1, halo_dev=[(li, ys, xs) for li, ys, xs, _c in entries])
    index_path = ctx.halo_cells(task, k)
    n_ref = len(hr.dilate_indices(yy, xx, k, 50, 60)[0])
    assert [(li, len(ys)) for li, ys, _xs in index_path] == [(0, n_ref), (2, n_ref)]
    # 0 forces both raster paths: all layers in one bit-packed raster, and the single-layer one
    monkeypatch.setattr(hr, "RASTER_MIN_CELLS", 0)
    try:
        packed_path = ctx.halo_cells(SimpleNamespace(conn_id=8, halo_version=1, halo_dev=task.halo_dev), k)
        single_path = [ctx._grown_halo(ys, xs, k) for _li, ys, xs in task.halo_dev]
    finally:
        monkeypatch.setattr(hr, "RASTER_MIN_CELLS", 2_000_000)
    for li, ys, xs in packed_path:
        ref = next(p_ for p_ in index_path if p_[0] == li)
        assert sorted(zip(ys.tolist(), xs.tolist())) == sorted(zip(ref[1].tolist(), ref[2].tolist()))
    assert not hasattr(hr.TierContext, "repel_need")       # dropped: see the report (cost on a full board)
    monkeypatch.setattr(hr, "RASTER_MIN_CELLS", 0)             # force the raster path
    try:
        raster_path = [ctx._grown_halo(ys, xs, k) for _li, ys, xs in task.halo_dev]
    finally:
        monkeypatch.setattr(hr, "RASTER_MIN_CELLS", 2_000_000)
    for (li, ys, xs), (yy2, xx2) in zip(index_path, raster_path):
        assert li in (0, 2)
        assert sorted(zip(ys.tolist(), xs.tolist())) == sorted(zip(yy2.tolist(), xx2.tolist()))
    assert hr.RASTER_MIN_CELLS == 2_000_000 and not hasattr(hr, "dilate_indices_xp")


def test_extra_clearance_stamps_are_dilated_lazily_only_for_wide_nets():
    """A net's extra-clearance stamps go on the tier mask only when that net has a wide task."""
    b = _board(layers=2)
    sf = _fake_sfield(b, nx=60, ny=50)
    # net A (wide) and net B (signal) each carry an extra-clearance halo around a foreign object.
    for name, cy, cx in (("A", 30.0, 20.0), ("B", 30.0, 40.0)):
        yy, xx = np.nonzero(np.hypot(*(np.mgrid[0:50, 0:60] - np.array([[[cy]], [[cx]]]))) <= 5.0)
        sf.net_extra_neck_stamps_dev[name] = [
            (li, yy.astype(np.int32), xx.astype(np.int32), np.ones((len(yy),), dtype=np.int16)) for li in (0, 1)
        ]
    ctx = hr.TierContext(sf, 5.8, [])
    tasks = [_task(0, "A", 100.0, 20.0), _task(1, "B", 100.0, 5.8)]
    ctx.install({0: 20.0, 1: 5.8}, {0: 5.8, 1: 5.8}, {0: "power_trunk", 1: "signal"},
                net_of={0: "A", 1: "B"})
    k = ctx.k_of(tasks[0])
    before = np.asarray(ctx.neck_dev[k]).copy()
    ctx.mirror_net_stamps("B", -1)
    # B's own pad stamps are mirrored like for any net, but nothing is added for it:
    # no extra-clearance stamp is dilated for a net without a wide task.
    delta_b = np.asarray(ctx.neck_dev[k]) - before
    assert not bool((delta_b > 0).any()) and ctx.stats["lazy_extra_nets"] == 0
    ctx.mirror_net_stamps("B", +1)                                       # close it again
    assert np.array_equal(np.asarray(ctx.neck_dev[k]), before)
    ctx.mirror_net_stamps("A", -1)
    after = np.asarray(ctx.neck_dev[k])
    grown = np.zeros((2, 50, 60), dtype=bool)
    ys0, xs0 = np.nonzero(np.hypot(*(np.mgrid[0:50, 0:60] - np.array([[[30.0]], [[20.0]]]))) <= 5.0)
    dy, dx = hr.dilate_indices(ys0.astype(np.int32), xs0.astype(np.int32), k, 50, 60)
    grown[:, dy, dx] = True                                   # the halo grown by the tier's own radius
    assert grown.sum() > 2 * len(ys0)
    own = np.zeros_like(grown)                                  # ... and its own pad stamps come off
    for li, ys, xs, _c in ctx.neck_stamps[k]["A"]:
        own[li, ys, xs] = True
    assert np.array_equal(after - before, grown.astype(np.int16) - own.astype(np.int16))
    assert ctx.stats["lazy_extra_nets"] == 1
    ctx.mirror_net_stamps("A", +1)
    assert np.array_equal(np.asarray(ctx.neck_dev[k]), before)


def test_tier_context_bga_fallback_and_neck_width():
    b = _bga_board()
    field = hr.bga_fields(b)[0]
    fx = 0.5 * (field[0] + field[2])
    fy = 0.5 * (field[1] + field[3])
    sf = _fake_sfield(b, extra=(("C", fx, fy, 6.0),))
    ctx = hr.TierContext(sf, 5.8, [field])
    assert bool(ctx.in_bga.any())
    task = _task(0, "VCC", 100.0, 20.0)
    ctx.install({0: 20.0}, {0: 5.8}, {0: "power_trunk"})
    k = ctx.k_of(task)
    # Inside the field the hard mask is exactly the skeleton hard mask.
    assert np.array_equal(np.asarray(ctx.hard_dev[k])[:, ctx.in_bga], sf.hard_perm_cpu[:, ctx.in_bga])
    # ... and so is the static mask (pass / blocked agree cell by cell).
    inside = ctx.in_bga
    assert bool(sf.static_neck_cpu[:, inside].any())          # the foreign pad sits in the field
    assert np.array_equal(np.asarray(ctx.neck_dev[k])[:, inside] > 0, sf.static_neck_cpu[:, inside] > 0)
    assert int((np.asarray(ctx.neck_dev[k]) > 0).sum()) > int((sf.static_neck_cpu > 0).sum())
    assert int((np.asarray(ctx.neck_dev[k])[:, ~inside] > 0).sum()) >= int((sf.static_neck_cpu[:, ~inside] > 0).sum())


def test_tier_context_caps_at_three_masks_by_raising_the_narrower_tier():
    sf = _fake_sfield(_board(layers=2))
    ctx = hr.TierContext(sf, 5.8, [])
    widths = {0: 10.0, 1: 14.0, 2: 20.0, 3: 30.0}
    need = {cid: hr.dilation_cells(w, 5.8, 2.0, ctx.base_radius) for cid, w in widths.items()}
    assert len({0, *need.values()}) > hr.MAX_TIERS            # more radii than the blueprint allows
    ctx.install(widths, {i: 5.8 for i in widths})
    assert len(ctx.ks) == hr.MAX_TIERS + 1 and ctx.ks[0] == 0
    for cid, w in widths.items():
        assert ctx.k_of(_task(cid, "VCC", 100.0, w)) >= need[cid]      # never a smaller mask than needed
        assert ctx.k_of(_task(cid, "VCC", 100.0, w)) in ctx.ks
    assert ctx.grids(_task(0, "S", 1.0, 5.8), None)[1] is sf.static_neck_dev


def test_each_distinct_radius_gets_its_own_mask_in_any_order():
    """Default table on M4: branch 10.92 needs k = 2, trunk 12.08 needs k = 3."""
    need_b = hr.dilation_cells(10.92, 5.8, 2.0, 6.95)
    need_t = hr.dilation_cells(12.08, 5.8, 2.0, 6.95)
    assert need_b < need_t
    for order in ((10.92, 12.08), (12.08, 10.92)):
        sf = _fake_sfield(_board(layers=2))
        ctx = hr.TierContext(sf, 5.8, [])
        ctx.install({i: w for i, w in enumerate(order)}, {i: 5.8 for i in range(2)})
        assert ctx.ks == [0, need_b, need_t]
        assert [ctx.k_of(_task(i, "VCC", 100.0, w)) for i, w in enumerate(order)] == list(order and [
            hr.dilation_cells(w, 5.8, 2.0, 6.95) for w in order])


def test_sealed_terminals_are_detected():
    sf = _fake_sfield(_board(layers=2), nx=60, ny=50)
    ctx = hr.TierContext(sf, 5.8, [])
    ctx.install({0: 20.0}, {0: 5.8}, {0: "power_trunk"})
    hard = np.zeros((2, 50, 60), dtype=np.uint8)
    neck = np.zeros((2, 50, 60), dtype=np.int16)
    hole = np.zeros((50, 60), dtype=np.uint8)
    via = np.zeros((50, 60), dtype=np.int16)
    drl = np.zeros((50, 60), dtype=np.int16)
    terms = [(0, 20, 20), (0, 45, 45)]
    assert ctx.sealed(terms, hard, neck, hole, via, drl) is False
    for _l, gx, gy in terms:                     # wall both terminals off and forbid vias there
        hard[0, gy - 1:gy + 2, gx - 1:gx + 2] = 1
        hole[gy, gx] = 1
    assert ctx.sealed(terms, hard, neck, hole, via, drl) is True
    neck[0] = hard[0].astype(np.int16)           # blocked by the static mask instead: same answer
    hard[:] = 0
    assert ctx.sealed(terms, hard, neck, hole, via, drl) is True
    neck[0, 19, 21] = 0                          # one free neighbour cell reopens the terminal
    assert ctx.sealed(terms, hard, neck, hole, via, drl) is False
    neck[0, 19, 21] = 1
    hole[20, 20] = 0                             # a placeable via reopens it too ...
    assert ctx.sealed(terms, hard, neck, hole, via, drl) is False
    drl[20, 20] = 1                              # ... unless a drill halo forbids the via
    assert ctx.sealed(terms, hard, neck, hole, via, drl) is True
    assert ctx.sealed([(0, 0, 0), terms[1]], hard, neck, hole, via, drl) is False    # border: open corner
    neck[0, 0:2, 0:2] = 1
    hole[0, 0] = 1
    assert ctx.sealed([(0, 0, 0), terms[1]], hard, neck, hole, via, drl) is True     # border: clamped slices


def _static_cache(b):
    from gpurouter.engine.pathfinder import _build_static_conflict_cache
    from gpurouter.engine.fanout import plan_board_fanout

    return _build_static_conflict_cache(b, plan_board_fanout(b, ConstraintsSet.from_board_defaults(b), 0, 0, 2.0))


def test_terminal_state_width_fit_on_the_terminal_cell():
    b = _board(rules=_rules())                       # pad-track clearance 4.0, track min 5.0
    _add_pad(b, 0, "U1", 1, "VCC", 200.0, 200.0, sx=20.0, sy=20.0)
    _add_pad(b, 1, "U2", 1, "SIG", 225.0, 200.0, sx=10.0, sy=10.0)      # foreign pad, edge 20 mil from the cell
    sf = _fake_sfield(b, nx=200, ny=200)
    sf.grid_to_xy = lambda gx, gy: (gx * 2.0, gy * 2.0)
    ctx = hr.TierContext(sf, 5.8, [])
    ctx.install({0: 20.0}, {0: 5.8}, {0: "power_trunk"})
    cache = _static_cache(b)
    task = _task(0, "VCC", 100.0, 20.0)
    terms = np.asarray([(0, 100, 100), (0, 90, 100)], dtype=np.int32)    # (200, 200) and (180, 200) mil
    assert ctx.terminal_state(task, terms, sf, cache, b.rules) == 0       # 20 mil of copper fits everywhere
    # move the foreign pad to 15 mil from the first terminal: not at the tier width (needs 14 + 5),
    # still fine at the skeleton width (needs 6.9 + 5)
    b.pads[1] = replace(b.pads[1], x=215.0, shape_geom=box(210.0, 195.0, 220.0, 205.0))
    assert ctx.terminal_state(task, terms, sf, _static_cache(b), b.rules) == 1
    b.pads[1] = replace(b.pads[1], x=210.0, shape_geom=box(205.0, 195.0, 215.0, 205.0))
    assert ctx.terminal_state(task, terms, sf, _static_cache(b), b.rules) == 2   # not even the skeleton fits
    # inside a BGA field the committed width is the neck, so the same cell is judged with 5.8
    ctx_b = hr.TierContext(sf, 5.8, [(100.0, 100.0, 300.0, 300.0)])
    ctx_b.install({0: 20.0}, {0: 5.8}, {0: "power_trunk"})
    assert ctx_b.terminal_state(task, terms, sf, _static_cache(b), b.rules) == 2
    b.pads[1] = replace(b.pads[1], x=215.0, shape_geom=box(210.0, 195.0, 220.0, 205.0))
    assert ctx_b.terminal_state(task, terms, sf, _static_cache(b), b.rules) == 0
    assert ctx_b.stats.get("terminal_skipped_2", 0) == 1
    # own-net copper next to the terminal never counts
    b.pads[1] = replace(b.pads[1], net="VCC", x=207.0, shape_geom=box(202.0, 195.0, 212.0, 205.0))
    assert ctx.terminal_state(task, terms, sf, _static_cache(b), b.rules) == 0


def test_short_vias_on_a_wide_tier_path():
    sf = _fake_sfield(_board(layers=4))
    ctx = hr.TierContext(sf, 5.8, [])
    # layers: 5 on layer 2, then a via, one diagonal step on layer 1, a via again, then layer 3
    hop = ([(2, 10 + i, 10) for i in range(5)] + [(1, 15, 11)] + [(3, 16 + i, 12) for i in range(5)])
    assert ctx.short_vias(hop, 12.0) is True                   # (15,11) and (16,12): 2.83 mil apart
    assert ctx.stats["short_via_paths"] == 1
    far = ([(2, 10 + i, 10) for i in range(5)] + [(1, 15 + i, 10) for i in range(8)] + [(3, 23 + i, 10) for i in range(5)])
    assert ctx.short_vias(far, 12.0) is False                  # (15,10) and (22,10): 14 mil apart
    assert ctx.short_vias([(2, 10 + i, 10) for i in range(5)], 12.0) is False     # no layer change at all
    assert ctx.short_vias(hop, 12.0, existing_cells={(15, 11), (16, 12)}) is False  # both already there
    assert ctx.short_vias(hop, 12.0, existing_cells={(15, 11)}) is True             # one new via is enough


def test_skeleton_fallback_flags():
    sf = _fake_sfield(_board(layers=2))
    ctx = hr.TierContext(sf, 5.8, [])
    t = _task(0, "VCC", 100.0, 20.0)
    ctx.install({0: 20.0}, {0: 5.8}, {0: "power_trunk"})
    assert ctx.can_fallback(t)
    ctx.fallback_to_skeleton(t, reason="conflict")
    assert t.neck_w == 5.8 and ctx.k_of(t) == 0 and not ctx.can_fallback(t)
    assert ctx.stats["skeleton_fallback"] == 1 and ctx.stats["fallback_conflict"] == 1
    # a wide task that collided in two rounds gives its width up before the next solve
    t2 = _task(1, "VCC", 100.0, 20.0)
    ctx.neck_by_cid[1] = 5.8
    assert ctx.worn_out(t2) is False
    t2.conflict_hits = 1
    assert ctx.worn_out(t2) is False
    t2.conflict_hits = 2
    assert ctx.worn_out(t2) is True and ctx.worn_out(t) is False        # already skeleton: never again
    assert ctx.grids(t, None)[1] is sf.static_neck_dev


# ---------------------------------------------------------------------------
# BGA neck-down at commit
# ---------------------------------------------------------------------------
def _seg(net, pts, width=20.0):
    return TrackSeg(net=net, layer=0, pts=tuple(pts), width=width)


def _inside_box(x0, y0, x1, y1):
    """``(inside_cell, inside_point)`` predicates for a field ``[x0, x1] x [y0, y1]`` on a 2 mil grid."""
    return ((lambda gx, gy: x0 <= gx * 2.0 <= x1 and y0 <= gy * 2.0 <= y1),
            (lambda x, y: x0 <= x <= x1 and y0 <= y <= y1))


def test_neck_down_splits_at_field_border_on_lattice_vertices():
    # Path along y = 100 mil from x = 40 to x = 300, crossing the field x in [100, 200].
    cell, point = _inside_box(100.0, 60.0, 200.0, 140.0)
    segs = [_seg("VCC", [(40.0, 100.0), (300.0, 100.0)])]
    out = hr.neck_down_segments("VCC", segs, neck_w=5.8, tier_w=20.0, inside_cell=cell,
                                inside_point=point, ox=0.0, oy=0.0, pitch=2.0)
    wide = [s for s in out if s.source_tag != hr.NECK_TAG]
    neck = [s for s in out if s.source_tag == hr.NECK_TAG]
    assert len(wide) == 2 and len(neck) == 1
    assert all(s.width == 20.0 for s in wide) and neck[0].width == 5.8
    # inside cells are gx 50..100; the wide pieces end on the outside vertices gx 49 / 101
    assert wide[0].pts[-1] == (98.0, 100.0) and neck[0].pts[0] == (98.0, 100.0)
    assert neck[0].pts[-1] == (202.0, 100.0) and wide[1].pts[0] == (202.0, 100.0)
    assert wide[0].pts[0] == (40.0, 100.0) and wide[1].pts[-1] == (300.0, 100.0)


def test_neck_down_untouched_without_field_cells():
    cell, point = _inside_box(100.0, 60.0, 200.0, 140.0)
    segs = [_seg("VCC", [(40.0, 240.0), (300.0, 240.0)])]
    # (no vertex inside -> the caller returns the input; the splitter alone finds nothing to split)
    out = hr.neck_down_segments("VCC", segs, neck_w=5.8, tier_w=20.0, inside_cell=cell,
                                inside_point=point, ox=0.0, oy=0.0, pitch=2.0)
    assert len(out) == 1 and out[0].pts == ((40.0, 240.0), (300.0, 240.0)) and out[0].width == 20.0
    assert out[0].source_tag == "routed"


def test_neck_down_is_skipped_when_the_task_is_not_wider():
    b = _bga_board()
    sf = _fake_sfield(b, nx=300, ny=300)
    field = hr.bga_fields(b)[0]
    ctx = hr.TierContext(sf, 5.8, [field])
    ctx.install({0: 5.8}, {0: 5.8}, {0: "signal"})
    t = _task(0, "SIG", 100.0, 5.8)
    segs = [_seg("SIG", [(352.0, 100.0), (352.0, 400.0)], 5.8)]
    assert ctx.neck_down(t, [(0, 176, 50), (0, 176, 200)], segs) is segs
    # a wide task whose path has no vertex inside any field: segments returned unchanged
    t2 = _task(1, "VCC", 100.0, 20.0)
    ctx.neck_by_cid[1] = 5.8
    away = [_seg("VCC", [(60.0, 60.0), (120.0, 60.0)], 20.0)]
    assert ctx.neck_down(t2, [(0, 30, 30), (0, 60, 30)], away) is away
    # crossing the field along y = 252 mil (field x in [294, 410]): wide / neck / wide
    cross = [_seg("VCC", [(60.0, 252.0), (440.0, 252.0)], 20.0)]
    out = ctx.neck_down(t2, [(0, 30, 126), (0, 220, 126)], cross)
    assert [s.width for s in out] == [20.0, 5.8, 20.0]
    assert [s.source_tag for s in out] == ["routed", hr.NECK_TAG, "routed"]
    assert out[0].pts[-1] == out[1].pts[0] == (292.0, 252.0)
    assert out[1].pts[-1] == out[2].pts[0] == (412.0, 252.0)
    assert ctx.stats["neckdown_tasks"] == 1 and ctx.stats["neckdown_segments"] == 1


def test_neck_down_exact_pad_stub_and_layer_runs():
    cell, point = _inside_box(100.0, 60.0, 200.0, 140.0)
    # First vertex is the exact pad centre (not on the lattice), just outside the field.
    segs = [_seg("VCC", [(101.5, 100.3), (140.0, 100.0), (260.0, 100.0)])]
    out = hr.neck_down_segments("VCC", segs, neck_w=5.8, tier_w=20.0, inside_cell=cell,
                                inside_point=point, ox=0.0, oy=0.0, pitch=2.0)
    assert [s.width for s in out] == [5.8, 20.0]
    assert out[0].pts[0] == (101.5, 100.3) and out[-1].pts[-1] == (260.0, 100.0)
    # Two layer runs, the via sits inside the field: both runs end necked.
    segs = [_seg("VCC", [(40.0, 100.0), (150.0, 100.0)]), _seg("VCC", [(150.0, 100.0), (300.0, 100.0)])]
    segs[1].layer = 1
    out = hr.neck_down_segments("VCC", segs, neck_w=5.8, tier_w=20.0, inside_cell=cell,
                                inside_point=point, ox=0.0, oy=0.0, pitch=2.0)
    assert [s.width for s in out] == [20.0, 5.8, 5.8, 20.0]
    assert [s.layer for s in out] == [0, 0, 1, 1]


# ---------------------------------------------------------------------------
# author rules: target widths + layer directions
# ---------------------------------------------------------------------------
def _constraints(b):
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    return cs


def test_author_targets_off_returns_same_object():
    b = _board()
    cs = _constraints(b)
    same, info = hr.apply_author_targets(cs, b, None)
    assert same is cs and info["applied"] is False


def test_author_targets_learned_widths_copy_and_keep_engineering():
    b = _board()
    _add_pad(b, 0, "R1", 1, "VCC_3V3", 50, 50, sx=30, sy=30)
    _add_pad(b, 1, "R1", 2, "VCC_3V3", 300, 50, sx=30, sy=30)
    _add_pad(b, 2, "U2", 1, "GND", 50, 350, sx=30, sy=30)
    _add_pad(b, 3, "U2", 2, "GND", 300, 350, sx=30, sy=30)
    _add_pad(b, 4, "U2", 3, "SD_IO", 50, 200, sx=20, sy=20)
    _add_pad(b, 5, "U2", 4, "SD_IO", 300, 200, sx=20, sy=20)
    _add_pad(b, 6, "U2", 5, "USB_DP", 60, 250, sx=20, sy=20)
    _add_pad(b, 7, "U2", 6, "USB_DP", 320, 250, sx=20, sy=20)
    cs = _constraints(b)
    cs.per_net["USB_DP"].target_z0_ohm = 90.0
    cs.per_net["USB_DP"].target_width_mil = 6.7
    before = {n: nc.target_width_mil for n, nc in cs.per_net.items()}
    out, info = hr.apply_author_targets(cs, b, hr.parse_rules(LEARNED, "x"))
    assert out is not cs and out.per_net is not cs.per_net
    assert {n: nc.target_width_mil for n, nc in cs.per_net.items()} == before      # caller untouched
    assert out.per_net["VCC_3V3"].target_width_mil == 12.74
    assert out.per_net["GND"].target_width_mil == 10.36
    assert out.per_net["SD_IO"].target_width_mil == 5.01
    assert out.per_net["USB_DP"].target_width_mil == 6.7                           # Z0-controlled: kept
    assert info["applied"] and info["changed_nets"] == 3 and info["skipped"].get("z0_controlled") == 1
    assert out.per_net["VCC_3V3"].role == cs.per_net["VCC_3V3"].role               # everything else copied
    assert out.layer_prefs is cs.layer_prefs


def test_author_targets_follow_the_engine_role_for_power_nets():
    """A net the engine sizes as power keeps the power rule even if its name looks like a signal."""
    b = _board()
    _add_pad(b, 0, "R1", 1, "RAIL_A", 50, 50, sx=30, sy=30)
    _add_pad(b, 1, "R1", 2, "RAIL_A", 300, 50, sx=30, sy=30)
    cs = _constraints(b)
    assert hr.categorise_nets(["RAIL_A"])["RAIL_A"] == "signal"
    cs.per_net["RAIL_A"].role = "power"
    cs.per_net["RAIL_A"].target_width_mil = 20.0
    assert hr.net_classes(b, cs)["RAIL_A"] == "power"
    out, info = hr.apply_author_targets(cs, b, hr.parse_rules(LEARNED, "x"))
    assert out.per_net["RAIL_A"].target_width_mil == 12.74
    assert "signal" not in info["target_by_class"]


def test_author_targets_customer_minimum_and_current_sized_widths_are_floors():
    b = _board()
    _add_pad(b, 0, "R1", 1, "VCC_3V3", 50, 50, sx=30, sy=30)
    _add_pad(b, 1, "R1", 2, "VCC_3V3", 300, 50, sx=30, sy=30)
    _add_pad(b, 2, "R1", 3, "GND", 50, 350, sx=30, sy=30)
    _add_pad(b, 3, "R1", 4, "GND", 300, 350, sx=30, sy=30)
    cs = _constraints(b)
    cs.per_net["VCC_3V3"].min_width_mil = 30.0       # explicit customer minimum
    cs.per_net["GND"].current_rms_a = 3.0            # width sized by current stays the floor
    sized = cs.per_net["GND"].target_width_mil
    out, _info = hr.apply_author_targets(cs, b, hr.parse_rules(LEARNED, "x"))
    assert out.per_net["VCC_3V3"].target_width_mil == 30.0
    assert out.per_net["GND"].target_width_mil == max(sized, 10.36)


def test_layer_directions_fill_wrong_way_penalty():
    b = _board(layers=4)
    h, v = [1.0] * 4, [1.0] * 4
    rules = hr.parse_rules({"layer_prefs": {"TopLayer": {"direction": "H"}, "Inner1": {"direction": "V"}}}, "x")
    info = hr.apply_layer_directions(b, h, v, rules)
    assert info["applied"] and info["wrong_way"] == 1.3
    assert (h, v) == ([1.0, 1.3, 1.0, 1.0], [1.3, 1.0, 1.0, 1.0])
    for pen in hr.WRONG_WAY_SWEEP:
        hr.set_wrong_way(pen)
        h, v = [1.0] * 4, [1.0] * 4
        hr.apply_layer_directions(b, h, v, rules)
        assert v[0] == pen and h[1] == pen
    hr.set_wrong_way(None)
    assert hr.apply_layer_directions(b, [1.0] * 4, [1.0] * 4, None)["applied"] is False


def test_layer_directions_null_clears_default_unmentioned_kept():
    b = _board(layers=4)
    cs = _constraints(b)
    h, v = [], []
    for lspec in b.layers:                       # the board-default alternation (penalty 1.25)
        lp = cs.layer_prefs.get(lspec.index)
        if lp and lp.direction == "H":
            h.append(1.0); v.append(lp.wrong_way_penalty)
        elif lp and lp.direction == "V":
            h.append(lp.wrong_way_penalty); v.append(1.0)
        else:
            h.append(1.0); v.append(1.0)
    assert h == [1.0, 1.25, 1.0, 1.25] and v == [1.25, 1.0, 1.25, 1.0]
    rules = hr.parse_rules({"layer_prefs": {"TopLayer": {"direction": None}, "Inner1": {"direction": "V"}}}, "x")
    hr.apply_layer_directions(b, h, v, rules)
    assert (h, v) == ([1.0, 1.3, 1.0, 1.25], [1.0, 1.0, 1.25, 1.0])   # Top cleared, Inner3 untouched
    h, v = [1.0, 1.25, 1.0, 1.25], [1.25, 1.0, 1.25, 1.0]
    hr.apply_layer_directions(b, h, v, rules, customer_layers={0})
    assert (h, v) == ([1.0, 1.3, 1.0, 1.25], [1.25, 1.0, 1.25, 1.0])  # customer's Top preference kept
    # a two-layer board has no default direction at all
    b2 = _board(layers=2)
    cs2 = _constraints(b2)
    h2 = [1.0, 1.0]
    v2 = [1.0, 1.0]
    for lspec in b2.layers:
        lp = cs2.layer_prefs[lspec.index]
        assert (lp.direction, lp.wrong_way_penalty) == ("ANY", 1.25)
    assert hr.customer_layer_set(b, cs) == frozenset() and hr.customer_layer_set(b2, cs2) == frozenset()
    cs2.layer_prefs[0] = replace(cs2.layer_prefs[0], direction="V", wrong_way_penalty=1.5)
    assert hr.customer_layer_set(b2, cs2) == {0}
    hr.apply_layer_directions(b2, h2, v2, hr.parse_rules({"layer_prefs": {"TopLayer": {"direction": "H"}}}, "x"),
                              customer_layers=hr.customer_layer_set(b2, cs2))
    assert (h2, v2) == ([1.0, 1.0], [1.0, 1.0])                  # nothing changed for a customer-set layer


# ---------------------------------------------------------------------------
# 45-degree step pricing (blueprint: confirm before relying on the bias penalty)
# ---------------------------------------------------------------------------
def _octile_dijkstra(h, v, n):
    """Shortest path from (0, 0) on an open 8-connected grid with the kernel's step costs."""
    import heapq

    step_d = hr.diagonal_step_cost(1.0, h, v)
    dist = {(0, 0): 0.0}
    pq = [(0.0, 0, 0)]
    while pq:
        d, y, x = heapq.heappop(pq)
        if d > dist.get((y, x), math.inf) + 1e-12:
            continue
        for dy, dx, c in ((0, 1, h), (0, -1, h), (1, 0, v), (-1, 0, v),
                          (1, 1, step_d), (1, -1, step_d), (-1, 1, step_d), (-1, -1, step_d)):
            ny, nx = y + dy, x + dx
            if 0 <= ny <= n and 0 <= nx <= n and d + c < dist.get((ny, nx), math.inf) - 1e-12:
                dist[(ny, nx)] = d + c
                heapq.heappush(pq, (d + c, ny, nx))
    return dist


@pytest.mark.parametrize("pen", [1.3, 1.6, 2.0, 1.0 + math.sqrt(2.0) - 1e-3])
def test_diagonal_zigzag_never_undercuts_the_straight_wrong_way_within_sweep(pen):
    n = 24
    dist = _octile_dijkstra(1.0, pen, n)
    # pure wrong-way displacement: the straight run wins (or ties at the threshold)
    assert math.isclose(dist[(n, 0)], n * pen, rel_tol=1e-9)
    assert hr.diagonal_escape_report(1.0, 1.0, pen)["zigzag_cheaper"] is False
    # every displacement follows the octile formula: diagonals never give a discount
    for dy in range(0, n + 1, 3):
        for dx in range(0, n + 1, 3):
            expect = min(dx, dy) * hr.diagonal_step_cost(1.0, 1.0, pen) + abs(dx - dy) * (1.0 if dx > dy else pen)
            assert math.isclose(dist[(dy, dx)], expect, rel_tol=1e-9)


def test_diagonal_threshold_is_one_plus_sqrt_two():
    assert math.isclose(hr.diagonal_escape_threshold(), 2.414213562373095, rel_tol=1e-12)
    above = hr.diagonal_escape_threshold() + 0.01
    rep = hr.diagonal_escape_report(1.0, 1.0, above)
    assert rep["zigzag_cheaper"] is True
    assert _octile_dijkstra(1.0, above, 24)[(24, 0)] < 24 * above - 1e-6
    # per unit length a 45-degree run pays the mean of the two multipliers
    assert math.isclose(rep["diagonal_per_length_over_preferred"], 0.5 * (1.0 + above), rel_tol=1e-12)


def test_diagonal_step_cost_matches_the_cpu_twin_of_the_kernel():
    from gpurouter.gpu.context import ComputeContext
    from gpurouter.gpu.kernels import FusedWavefrontSolver

    n, pitch = 30, 2.0
    solver = FusedWavefrontSolver(ComputeContext(prefer_gpu=False), 1, n + 1, n + 1, pitch)
    solver.set_layer_penalties([1.0], [1.6])
    dist, _iters, _ms = solver.solve_sssp(
        [(0, 0, 0)], np.ones((1, n + 1, n + 1), dtype=np.uint8), np.zeros((n + 1, n + 1), dtype=np.uint8),
        np.ones((1, n + 1, n + 1), dtype=np.float32), via_cost=38.0,
    )
    assert math.isclose(float(dist[0, n, 0]), n * 1.6 * pitch, rel_tol=1e-5)             # straight wrong way
    assert math.isclose(float(dist[0, 0, n]), n * pitch, rel_tol=1e-5)                   # preferred axis
    assert math.isclose(float(dist[0, n, n]), n * hr.diagonal_step_cost(pitch, 1.0, 1.6), rel_tol=1e-5)
