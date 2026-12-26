"""Package A · pathfinder hooks end to end on CPU (``GPUROUTER_TRUE_WIDTH`` / ``GPUROUTER_AUTHOR_RULES``).

A small synthetic 4-layer board with one BGA is routed through the production
``run_pathfinder_routing`` on the NumPy twin of the wavefront kernel:

* both switches off  -> byte-for-byte the pre-pkgA pathfinder (the pristine copy
  kept under ``scratch/pkgA_20261218`` is loaded as a second module and run on
  the same board; the test is skipped when that copy is absent);
* ``GPUROUTER_TRUE_WIDTH=1`` -> power / ground copper is routed at the tier
  width, BGA copper is necked down, nothing leaks into ExactDRC;
* ``GPUROUTER_AUTHOR_RULES`` -> learned layer directions and class targets.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import pytest
from shapely.geometry import Point, box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, build_standard_stackup  # noqa: E402
from gpurouter.core.license_guard import DevUnrestrictedPolicy  # noqa: E402
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402  (locked file, read-only call)
from gpurouter.engine import human_route as hr  # noqa: E402
from gpurouter.engine import pathfinder as pf  # noqa: E402
from gpurouter.engine.fanout import detect_bga_arrays, plan_board_fanout  # noqa: E402
from gpurouter.engine.plane_aware import plan_plane_access  # noqa: E402
from gpurouter.core.plugin_bus import PluginBus  # noqa: E402
from gpurouter.gpu.context import ComputeContext  # noqa: E402

PRISTINE = ROOT / "scratch" / "pkgA_20261218" / "pathfinder_before_pkgA.py"
BASE = 5.8
#: U1 ball array centre and pitch (mil); the package is rotated by 3 degrees.
U1 = (330.0, 200.0, 24.0)

def _pad(b, pid, comp, pin, net, x, y, size=None, dia=None, layer=0):
    geom = (Point(x, y).buffer(0.5 * dia, quad_segs=8) if dia is not None
            else box(x - 0.5 * size, y - 0.5 * size, x + 0.5 * size, y + 0.5 * size))
    b.pads.append(Pad(pad_id=pid, ref=f"{comp}.{pin}", component=comp, pin_number=str(pin),
                      net=net, x=x, y=y, layers=(layer,), shape_geom=geom))
    if net:
        b.nets.setdefault(net, []).append(pid)


def _board():
    """520 x 300 mil, 4 layers: VCC_3V3 / GND / two signals and one 5 x 5 BGA (U1).

    Small enough for the NumPy twin of the wavefront (it caps its sweeps), and
    laid out so the VCC_3V3 trunk between R3 and R2 has to cross the U1 ball
    field.  U1 is rotated by 3 degrees: ``fanout.detect_bga_arrays`` misses it
    (no regular 2-mil pitch), exactly like M4's 565-ball RK3566, while
    ``human_route.bga_fields`` still finds the ball field.
    """
    rules = GlobalDesignRules(
        clearance_pad_track=4.0, clearance_track_track=4.0, clearance_via_track=4.0,
        clearance_via_via=4.0, clearance_hole_track=7.0, clearance_hole_hole=12.0,
        clearance_keepout=8.0, clearance_copper_edge=10.0, track_width_default=10.0,
        track_width_min=5.0, power_width_default=20.0, via_diameter_default=12.0,
        via_drill_default=6.0,
    )
    b = BoardIR(name="pkgA_hooks", outline=box(0.0, 0.0, 520.0, 300.0),
                layers=build_standard_stackup(4), rules=rules)
    pid = 0
    for x, y, net in ((100.0, 150.0, "VCC_3V3"), (200.0, 200.0, "VCC_3V3"), (440.0, 200.0, "VCC_3V3"),
                      (60.0, 260.0, "GND"), (180.0, 260.0, "GND"),
                      (60.0, 40.0, "SIG_A"), (200.0, 40.0, "SIG_A"),
                      (400.0, 40.0, "SIG_B"), (470.0, 40.0, "SIG_B")):
        _pad(b, pid, "R%d" % (pid + 1), 1, net, x, y, size=24.0 if net.startswith("SIG") else 36.0)
        pid += 1
    cx, cy, pitch = U1
    ang = math.radians(3.0)
    for r in range(5):
        for c in range(5):
            u, v = (c - 2) * pitch, (r - 2) * pitch
            _pad(b, pid, "U1", r * 5 + c + 1, "",
                 cx + u * math.cos(ang) - v * math.sin(ang), cy + u * math.sin(ang) + v * math.cos(ang),
                 dia=10.0)
            pid += 1
    return b


def _route(board, constraints=None, max_iters=6):
    cs = constraints or ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    ctx = ComputeContext(prefer_gpu=False)
    x0, y0, _x1, _y1 = board.bounds
    fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
    rep = plan_plane_access(board, cs, fan)
    return pf.run_pathfinder_routing(
        board=board, constraints=cs, fanout=fan, ctx=ctx, license_policy=DevUnrestrictedPolicy(),
        bus=PluginBus(), pitch_mil=2.0, via_cost=38.0, max_iters=max_iters, strict_legalize=True,
        plane_pad_ids=rep.plane_pad_ids,
    )


def _segs(tracks, vias):
    return [(s.net, s.layer, tuple(s.pts), round(s.width, 4), s.source_tag) for s in tracks] + \
           [("VIA", v.x, v.y, v.start_layer, v.end_layer) for v in vias]


def _stable_stats(stats):
    out = copy.deepcopy(stats)
    for k in ("elapsed_sec", "conflicts_remaining", "hotspots", "iters_run", "probe_timed_out", "skipped_manual_pairs"):
        out.pop(k, None)
    for row in out.get("pathfinder_iters", []):
        row.pop("sec", None)
    return out


def _clearance_errors(board, tracks, vias):
    rep = check_board_drc(board, RouteResult(board_name=board.name, tracks=list(tracks), vias=list(vias)),
                          include_fixed=False)
    return [v for v in rep.violations if v.category == "Clearance Error"]


def _rules_json(tmp_path, **overrides):
    doc = {
        "schema_version": "author_rules/1",
        "width_tiers": {"signal": 6.0, "power_branch": 12.0, "power_trunk": 16.0},
        "netclass": {"power": {"trunk_width_mil": 16.0, "branch_width_mil": 12.0, "neck_width_mil": 7.0},
                     "gnd": {"trunk_width_mil": 12.0, "neck_width_mil": 6.5},
                     "signal": {"trunk_width_mil": 6.0}},
        "layer_prefs": {"TopLayer": {"direction": "H", "share": 0.7},
                        "Inner1": {"direction": "V", "share": 0.7},
                        "Inner2": {"direction": None, "share": 0.4}},
    }
    doc.update(overrides)
    p = tmp_path / "rules.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _load_pristine():
    if not PRISTINE.exists():
        return None
    name = "gpurouter.engine._pathfinder_before_pkgA"
    spec = importlib.util.spec_from_file_location(name, PRISTINE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# the board itself
# ---------------------------------------------------------------------------
def test_synthetic_board_shape():
    b = _board()
    assert b.num_layers == 4 and len(b.pads) == 34
    assert detect_bga_arrays(b) == []                 # the regular-pitch detector misses U1
    assert len(hr.bga_fields(b)) == 1                 # the hook's ball-field finder does not
    x0, y0, x1, y1 = hr.bga_fields(b)[0]
    cx, cy, pitch = U1
    half = 2 * pitch + 5.0
    assert abs(x0 - (cx - half)) < 4.0 and abs(x1 - (cx + half)) < 4.0
    assert abs(y0 - (cy - half)) < 4.0 and abs(y1 - (cy + half)) < 4.0


def test_board_routes_cleanly_with_switches_off():
    tracks, vias, unrouted, stats = _route(_board())
    assert unrouted == [] and stats["total_tasks"] == 5
    assert "human_route" not in stats
    assert not any(s.source_tag == hr.NECK_TAG for s in tracks)
    assert _clearance_errors(_board(), tracks, vias) == []


# ---------------------------------------------------------------------------
# switches off: byte-for-byte the pre-pkgA pathfinder
# ---------------------------------------------------------------------------
def test_switches_off_is_the_pristine_pathfinder():
    old = _load_pristine()
    if old is None:
        pytest.skip("pristine pre-pkgA pathfinder copy not present: %s" % PRISTINE)
    assert old is not pf and getattr(old, "_hr", None) is None
    r_new = _route(_board())
    b3 = _board()
    cs3 = ConstraintsSet.from_board_defaults(b3)
    cs3.compile_electrical(b3)
    fan3 = plan_board_fanout(b3, cs3, 0, 0, 2.0)
    tracks2, vias2, unrouted2, stats2 = old.run_pathfinder_routing(
        board=b3, constraints=cs3, fanout=fan3,
        ctx=ComputeContext(prefer_gpu=False), license_policy=DevUnrestrictedPolicy(), bus=PluginBus(),
        pitch_mil=2.0, via_cost=38.0, max_iters=6, strict_legalize=True,
        plane_pad_ids=plan_plane_access(b3, cs3, fan3).plane_pad_ids,
    )
    assert _segs(*r_new[:2]) == _segs(tracks2, vias2)
    assert r_new[2] == unrouted2
    assert _stable_stats(r_new[3]) == _stable_stats(stats2)
    # and deterministic: the same inputs give the same copper again
    assert _segs(*_route(_board())[:2]) == _segs(*r_new[:2])


def test_off_switch_values_do_not_activate_anything(monkeypatch):
    for tw, ar in (("0", ""), ("", "0"), ("true", ""), ("2", ""), ("0", "missing-file.json")):
        monkeypatch.setenv(hr.TRUE_WIDTH_ENV, tw)
        monkeypatch.setenv(hr.AUTHOR_RULES_ENV, ar)
        hr.reset_rules_cache()
        assert hr.true_width_enabled() is False and hr.load_rules() is None
        tracks, vias, unrouted, stats = _route(_board())
        assert "human_route" not in stats and unrouted == []
        assert _segs(tracks, vias) == _segs(*_route(_board())[:2])


# ---------------------------------------------------------------------------
# GPUROUTER_TRUE_WIDTH
# ---------------------------------------------------------------------------
def _inside_field(b, seg, margin):
    x0, y0, x1, y1 = hr.bga_fields(b)[0]
    return [p for p in seg.pts if x0 + margin < p[0] < x1 - margin and y0 + margin < p[1] < y1 - margin]


def test_true_width_routes_power_at_tier_width_and_necks_down_in_bga(monkeypatch):
    monkeypatch.setenv(hr.TRUE_WIDTH_ENV, "1")
    b = _board()
    tracks, vias, unrouted, stats = _route(b)
    assert unrouted == []
    info = stats["human_route"]
    tiers = info["tiers"]
    # VCC_3V3: R1-R3 branch (10 mil), R3-R2 trunk (20 mil); GND branch; signals at the skeleton width.
    assert tiers["width_tasks"] == {"power_branch:10": 2, "power_trunk:20": 1, "signal:5.8": 2}
    assert info["true_width"]["plan_source"] == "board_rules"
    assert len(info["true_width"]["bga_fields"]) == 1
    assert tiers["skeleton_fallback"] == 0
    assert tiers["dilation_cells"]["5.8"] == 0
    assert tiers["dilation_cells"]["20"] > tiers["dilation_cells"]["10"] >= 1
    assert len(tiers["mask_cells"]) == 2                               # base + one mask per wide tier
    # The trunk crosses the U1 field: that copper is necked to the skeleton width,
    # tagged, and C3 leaves it necked.
    neck = [s for s in tracks if s.source_tag == hr.NECK_TAG]
    assert neck and all(s.width == BASE and s.net == "VCC_3V3" for s in neck)
    assert tiers["neckdown_tasks"] == 1 and len(neck) == tiers["neckdown_segments"] >= 1
    assert all(_inside_field(b, s, -4.5) for s in neck)                # lies inside the field (+1 cell)
    # The wide pieces of that trunk stop on the lattice vertex before the field.
    trunk = [s for s in tracks if s.net == "VCC_3V3" and s.width >= 20.0 - 1e-6]
    assert len(trunk) >= 2
    assert all(not _inside_field(b, s, 1.0) for s in trunk)            # no wide copper inside
    assert any(s.pts[-1] == neck[0].pts[0] or s.pts[0] == neck[-1].pts[-1] for s in trunk)
    assert _clearance_errors(b, tracks, vias) == []


def test_true_width_task_parameters_change_only_with_the_switch(monkeypatch):
    seen = {}
    real = pf.ConnTask

    class _Spy(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.setdefault(self.net, []).append(self)

    monkeypatch.setattr(pf, "ConnTask", _Spy)
    _route(_board())
    off = {n: [t.neck_w for t in v] for n, v in seen.items()}
    assert {n: len(v) for n, v in off.items()} == {"VCC_3V3": 2, "GND": 1, "SIG_A": 1, "SIG_B": 1}
    assert all(w == BASE for v in off.values() for w in v)
    seen.clear()
    monkeypatch.setenv(hr.TRUE_WIDTH_ENV, "1")
    _route(_board())
    on = {n: sorted(t.neck_w for t in v) for n, v in seen.items()}
    assert on == {"SIG_A": [BASE], "SIG_B": [BASE], "GND": [10.0], "VCC_3V3": [10.0, 20.0]}


def test_true_width_fewer_c3_widenings_than_off(monkeypatch):
    off = _route(_board())[3]["c3_multi_width"]
    monkeypatch.setenv(hr.TRUE_WIDTH_ENV, "1")
    on = _route(_board())[3]["c3_multi_width"]
    assert on["segments_widened"] < off["segments_widened"]


def test_true_width_with_batch_routing_keeps_wide_tasks_on_the_serial_path(monkeypatch):
    """Wide tiers own grids the shared-grid batch kernel cannot see: serial, not batched."""
    monkeypatch.setenv("GPUROUTER_BATCH_ROUTE", "1")
    monkeypatch.setenv(hr.TRUE_WIDTH_ENV, "1")
    tracks, vias, unrouted, stats = _route(_board())
    assert unrouted == []
    batch = stats["batch_routing"]
    assert batch["enabled"] and batch["ineligible"] == 3      # VCC branch + VCC trunk + GND branch
    assert _clearance_errors(_board(), tracks, vias) == []
    assert stats["human_route"]["tiers"]["neckdown_tasks"] == 1


# ---------------------------------------------------------------------------
# GPUROUTER_AUTHOR_RULES
# ---------------------------------------------------------------------------
def test_author_rules_layer_directions_and_targets(tmp_path, monkeypatch):
    monkeypatch.setenv(hr.AUTHOR_RULES_ENV, str(_rules_json(tmp_path)))
    b = _board()
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    before = {n: nc.target_width_mil for n, nc in cs.per_net.items()}
    tracks, vias, unrouted, stats = _route(b, cs)
    assert {n: nc.target_width_mil for n, nc in cs.per_net.items()} == before     # caller untouched
    info = stats["human_route"]
    assert "tiers" not in info                                                   # widths untouched
    ld = info["layer_directions"]
    assert ld["applied"] and ld["wrong_way"] == 1.3
    assert [ld["layers"][n]["h"] for n in ("TopLayer", "Inner1", "Inner2")] == [1.0, 1.3, 1.0]
    assert [ld["layers"][n]["v"] for n in ("TopLayer", "Inner1", "Inner2")] == [1.3, 1.0, 1.0]
    assert "BottomLayer" not in ld["layers"]                                     # not mentioned: kept
    assert info["author_targets"]["target_by_class"]["power"] == {"from": [20.0], "to": [16.0]}
    assert info["author_targets"]["target_by_class"]["gnd"] == {"from": [20.0], "to": [12.0]}
    assert unrouted == [] and not any(s.source_tag == hr.NECK_TAG for s in tracks)
    # learned targets are ceilings for C3: no net ends up wider than its class target
    for s in tracks:
        assert s.width <= {"VCC_3V3": 16.0, "GND": 12.0}.get(s.net, 10.0) + 1e-6
    assert _clearance_errors(_board(), tracks, vias) == []


def test_author_rules_wrong_way_sweep(monkeypatch, tmp_path):
    monkeypatch.setenv(hr.AUTHOR_RULES_ENV, str(_rules_json(tmp_path)))
    seen = []
    real = pf.FusedWavefrontSolver.set_layer_penalties

    def _spy(self, h, v):
        seen.append((tuple(h), tuple(v)))
        return real(self, h, v)

    monkeypatch.setattr(pf.FusedWavefrontSolver, "set_layer_penalties", _spy)
    for pen in hr.WRONG_WAY_SWEEP:
        seen.clear()
        hr.set_wrong_way(pen)
        _route(_board())
        h, v = seen[-1]
        assert math.isclose(v[0], pen) and math.isclose(h[1], pen) and h[0] == 1.0 and v[1] == 1.0
    hr.set_wrong_way(None)
    seen.clear()
    _route(_board())
    assert math.isclose(seen[-1][1][0], hr.DEFAULT_WRONG_WAY)


def test_author_rules_bad_file_disables_the_hook(monkeypatch, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv(hr.AUTHOR_RULES_ENV, str(bad))
    tracks, vias, unrouted, stats = _route(_board())
    assert "human_route" not in stats and unrouted == []
    assert _segs(tracks, vias) == _segs(*_route(_board())[:2])


# ---------------------------------------------------------------------------
# both switches
# ---------------------------------------------------------------------------
def test_both_switches_learned_tiers_and_directions(tmp_path, monkeypatch):
    monkeypatch.setenv(hr.TRUE_WIDTH_ENV, "1")
    monkeypatch.setenv(hr.AUTHOR_RULES_ENV, str(_rules_json(tmp_path)))
    b = _board()
    tracks, vias, unrouted, stats = _route(b)
    assert unrouted == []
    info = stats["human_route"]
    tiers = info["tiers"]
    assert tiers["width_tasks"] == {"power_branch:12": 2, "power_trunk:16": 1, "signal:6": 2}
    assert info["true_width"]["plan_source"].startswith("author_rules")
    neck = [s for s in tracks if s.source_tag == hr.NECK_TAG]
    assert neck and all(s.width == 5.8 for s in neck)       # learned power neck 7.0 capped at the skeleton width
    assert any(s.net == "VCC_3V3" and s.width >= 16.0 for s in tracks)
    assert info["author_targets"]["target_by_class"]["power"] == {"from": [20.0], "to": [16.0]}
    assert _clearance_errors(b, tracks, vias) == []
    assert info["layer_directions"]["wrong_way"] == 1.3
