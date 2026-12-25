"""V2 战线 2 · 高密 BGA 微孔扇出单测（默认关逐字节等价守卫）。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, ViaInst  # noqa: E402
from gpurouter.engine import bga_microvia_fanout as bm  # noqa: E402
from gpurouter.engine.fanout import FanoutPlan, TerminalAnchor  # noqa: E402
from shapely.geometry import box  # noqa: E402


def _board():
    from gpurouter.core.ir import LayerSpec
    layers = [LayerSpec(index=i, name="L%d" % i, easyeda_id=i + 1)
              for i in range(8)]
    pads = []
    pid = 0
    for row in range(6):
        for col in range(6):
            x, y = row * 11.1, col * 11.1
            pads.append(Pad(pad_id=pid, ref="U1.%d" % pid, component="U1",
                            pin_number=str(pid), net="N%d" % pid if pid else "NET_DIFF",
                            x=x, y=y, layers=(0,), shape_geom=box(x - 5.3, y - 5.3,
                                                                  x + 5.3, y + 5.3)))
            pid += 1
    return BoardIR(name="microvia_test", layers=layers,
                   rules=GlobalDesignRules(), pads=pads,
                   nets={"NET_DIFF": [0, 1]})


def test_switch_default_off_and_literal_one(monkeypatch):
    monkeypatch.delenv(bm.ENV_FLAG, raising=False)
    assert bm.enabled() is False
    for val in ("0", "", "true", "2"):
        monkeypatch.setenv(bm.ENV_FLAG, val)
        assert bm.enabled() is False
    monkeypatch.setenv(bm.ENV_FLAG, "1")
    assert bm.enabled() is True


def test_env_preflight_registers_switch():
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "scripts", "env_preflight.py")
    spec = importlib.util.spec_from_file_location("_v2_env_preflight_microvia", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert bm.ENV_FLAG in mod.GUARD_ENV_KEYS


def test_detect_fine_pitch_bga_rotated_lattice():
    board = _board()
    found = bm.detect_fine_pitch_bga(board)
    assert len(found) == 1
    assert found[0][0] == "U1"
    assert 10.0 <= found[0][1] <= 12.0


def test_off_leaves_fanout_byte_identical(monkeypatch):
    monkeypatch.delenv(bm.ENV_FLAG, raising=False)
    board = _board()
    plan = FanoutPlan(anchors={0: TerminalAnchor(0, 0.0, 0.0, (0,)),
                              1: TerminalAnchor(1, 11.1, 0.0, (7,))},
                      tracks=[], vias=[], stats={"before": 1})
    rep = bm.apply_bga_microvia_fanout(
        board, None, plan, 0.0, 0.0, 2.0,
        lambda *a: True, lambda *a: None, lambda *a: None, enabled_flag=False)
    assert rep["enabled"] is False
    assert plan.vias == [] and plan.stats == {"before": 1}
    assert plan.anchors[0].layers == (0,)


def test_places_legal_microvia_and_upgrades_anchor():
    from gpurouter.core.constraints import ConstraintsSet
    board = _board()
    cs = ConstraintsSet.from_board_defaults(board)
    plan = FanoutPlan(anchors={0: TerminalAnchor(0, 0.0, 0.0, (0,)),
                              1: TerminalAnchor(1, 11.1, 0.0, (7,))},
                      tracks=[], vias=[], stats={})
    calls = []
    rep = bm.apply_bga_microvia_fanout(
        board, cs, plan, 0.0, 0.0, 2.0,
        lambda net, x, y, dia, drill: True,
        lambda li, net, geom: calls.append(("copper", li)),
        lambda net, geom: calls.append(("hole",)),
        enabled_flag=True)
    assert rep["microvias_added"] == 1
    assert len(plan.vias) == 1
    v = plan.vias[0]
    assert v.source_tag == "bga_microvia"
    assert v.start_layer == 0 and v.end_layer == 7
    assert v.drill < board.rules.via_drill_default
    assert plan.anchors[0].layers == tuple(range(8))
    assert len([c for c in calls if c[0] == "copper"]) == 8


def test_diff_priority_escape_rips_up_blocking_stub():
    """A tier-1 diff pair's escape anchor preempts a foreign surface stub."""
    import dataclasses
    from types import SimpleNamespace
    from shapely.geometry import box
    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.core.ir import TrackSeg
    from gpurouter.engine import bga_microvia_fanout as bm
    board = _board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.per_net["NET_DIFF"].si_tier = 1
    cs.per_net["NET_DIFF"].diff_partner = "N0"
    cs.per_net["N0"] = SimpleNamespace(si_tier=1, diff_partner="NET_DIFF", priority=92)
    for pad in board.pads:
        if pad.net != "NET_DIFF":
            pad.net = "N1"
    cs.per_net["N1"] = SimpleNamespace(si_tier=3, diff_partner=None, priority=50)
    board.outline = box(-200.0, -200.0, 200.0, 200.0)
    for pad in board.pads:
        pad.shape_geom = box(pad.x - 0.5, pad.y - 0.5, pad.x + 0.5, pad.y + 0.5)
    board.rules = dataclasses.replace(board.rules, clearance_pad_track=1.0,
                                      clearance_hole_track=1.0, clearance_via_track=1.0)
    blocker = TrackSeg(net="N1", layer=0, pts=((-20.0, 0.0), (12.0, 0.0)),
                       width=5.5, locked=True, source_tag="fanout")
    plan = FanoutPlan(
        anchors={i: TerminalAnchor(i, p.x, p.y, (7,) if i == 1 else (0,),
                                   escaped=(i == 1))
                 for i, p in enumerate(board.pads)},
        tracks=[blocker], vias=[], stats={},
    )
    rep = bm._diff_priority_escape(
        board, cs, plan, lambda *a: True, lambda *a: None, lambda *a: None,
        bm.MICROVIA_CANDIDATES, {"NET_DIFF", "N0"},
    )
    assert rep["diff_microvias"] == 1
    assert rep["ripped_stubs"] == 1
    assert blocker not in plan.tracks
    assert plan.anchors[0].layers == tuple(range(8))
    assert plan.vias[0].source_tag == "bga_microvia"


def test_off_leaves_diff_priority_untouched():
    from gpurouter.engine import bga_microvia_fanout as bm
    board = _board()
    plan = FanoutPlan(anchors={0: TerminalAnchor(0, 0.0, 0.0, (0,)),
                              1: TerminalAnchor(1, 11.1, 0.0, (7,))},
                      tracks=[], vias=[], stats={"before": 1})
    rep = bm._diff_priority_escape(
        board, None, plan, lambda *a: True, lambda *a: None, lambda *a: None,
        bm.MICROVIA_CANDIDATES, set(),
    )
    assert rep["diff_microvias"] == 0
    assert plan.vias == [] and plan.stats == {"before": 1}
