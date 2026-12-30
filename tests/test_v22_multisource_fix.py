"""v2.2 multisource soundness fix (2026-12-27) — pure-CPU unit tests.

Root cause being guarded: multisource seeding used to take spine cells from
ANY routed sibling copper.  When that copper was not physically part of the
component containing the current task's pad_a, the wave returned a bogus stub
that never touched pad_a, the task still counted as routed, and the pin stayed
floating (M2 VIN_ADC, M10 159 unconnected pins).

The fix adds ``seedable_extra_cells``: sibling copper is unioned with the pads
it verifiably lands on, and cells are collected only from siblings inside
pad_a's component.  GPUROUTER_V22_MULTISOURCE_NET=0 never reaches any of this.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.engine import v22_multisource_net as ms  # noqa: E402


class _SField:
    nl = 2

    @staticmethod
    def xy_to_grid(x, y):
        return int(round(x / 10)), int(round(y / 10))


class _Seg:
    def __init__(self, layer, pts):
        self.layer = layer
        self.pts = pts


class _Via:
    def __init__(self, x, y, start_layer, end_layer):
        self.x, self.y, self.start_layer, self.end_layer = x, y, start_layer, end_layer


class _Task:
    def __init__(self, tracks, vias):
        self.tracks, self.vias = tracks, vias


class _Anchor:
    def __init__(self, x, y, layers=(0, 1)):
        self.x, self.y, self.layers = x, y, tuple(layers)


def _bogus_sibling_setup():
    """M2 VIN_ADC shape: net pads P1(far) P2 P3; the only routed sibling is a
    seeded stub that spans P3..P2 but never touches P1 (= current pad_a)."""
    pad_anchor = {
        "P1": _Anchor(30, 30),
        "P2": _Anchor(150, 100),
        "P3": _Anchor(300, 200),
    }
    stub = _Task([_Seg(0, ((300, 200), (150, 100)))], [])
    tasks = [_Task([], []), stub]
    net_tasks_map = {"N1": [0, 1]}
    return pad_anchor, tasks, net_tasks_map


ROI = (0, 0, 1000, 1000)


def test_bogus_stub_pre_fix_seeded_now_blocked():
    """Pre-fix repro: the unsound sibling yielded seeds; the fix blocks it.

    Under the old ``multisource_extra_cells`` the stub's cells were handed to
    the wavefront, which then returned a 1-cell 'path' to pad P2 while pad P1
    stayed floating (the exact M2 VIN_ADC / cid44 failure).
    """
    pad_anchor, tasks, ntm = _bogus_sibling_setup()
    old = ms.multisource_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI)
    assert old == [(0, 30, 20), (0, 15, 10)]  # pre-fix behaviour: seeds exist
    got = ms.seedable_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI,
                                  pad_anchor, "P1", "P2")
    assert got == []


def test_sound_sibling_still_seeded_identically():
    """Win preserved: a sibling spanning P1..P2 (component of pad_a) yields
    exactly the same cells the old function returned."""
    pad_anchor = {
        "P1": _Anchor(100, 100),
        "P2": _Anchor(150, 100),
        "P3": _Anchor(300, 200),
    }
    trunk = _Task([_Seg(0, ((100, 100), (150, 100)))], [_Via(150, 100, 0, 1)])
    tasks = [_Task([], []), trunk]
    ntm = {"N1": [0, 1]}
    old = ms.multisource_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI)
    got = ms.seedable_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI,
                                  pad_anchor, "P1", "P3")
    assert got == old
    assert got == [(0, 10, 10), (0, 15, 10), (1, 15, 10)]


def test_seeded_stub_chain_is_seedable_through_shared_pad():
    """A sound seeded stub (its own copper lands on its pad_b, and its far end
    rides a trunk that owns pad_a's component) stays seedable for the next
    edge: pad_a == its touched pad_b, so the chain keeps its wins."""
    pad_anchor = {
        "P1": _Anchor(100, 100),
        "P2": _Anchor(150, 100),
        "P3": _Anchor(200, 150),
        "P4": _Anchor(400, 400),
    }
    trunk = _Task([_Seg(0, ((100, 100), (150, 100)))], [])
    stub = _Task([_Seg(1, ((150, 100), (200, 150)))], [])
    tasks = [_Task([], []), trunk, stub]
    ntm = {"N1": [0, 1, 2]}
    got = ms.seedable_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI,
                                  pad_anchor, "P2", "P4")
    assert (1, 20, 15) in got and (1, 15, 10) in got


def test_unanchored_fragment_blocked():
    """A sibling fragment touching neither of its pads (e.g. left over after a
    rip-up) is never seedable."""
    pad_anchor = {
        "P1": _Anchor(100, 100),
        "P2": _Anchor(500, 500),
    }
    frag = _Task([_Seg(0, ((200, 200), (250, 250)))], [])
    tasks = [_Task([], []), frag]
    ntm = {"N1": [0, 1]}
    assert ms.seedable_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI,
                                   pad_anchor, "P1", "P2") == []


def test_wrong_layer_touch_not_counted():
    """Copper passing over a pad's xy on a layer the pad is not on is not a
    touch, so a same-xy different-layer pad pair cannot be falsely merged."""
    pad_anchor = {
        "P1": _Anchor(100, 100, layers=(0,)),
        "P2": _Anchor(100, 100, layers=(1,)),
    }
    sib = _Task([_Seg(0, ((100, 100), (150, 100)))], [])
    tasks = [None, sib]
    ntm = {"N1": [0, 1]}
    got = ms.seedable_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI,
                                  pad_anchor, "P2", "P1")
    assert got == []
    got = ms.seedable_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI,
                                  pad_anchor, "P1", "P2")
    assert got == [(0, 10, 10), (0, 15, 10)]


def test_roi_confined_and_bounded():
    pad_anchor = {
        "P1": _Anchor(100, 100),
        "P2": _Anchor(150, 100),
    }
    trunk = _Task([_Seg(0, ((100, 100), (150, 100)))], [])
    tasks = [_Task([], []), trunk]
    ntm = {"N1": [0, 1]}
    got = ms.seedable_extra_cells(_SField(), "N1", tasks, ntm, 0, (0, 0, 12, 12),
                                  pad_anchor, "P1", "P2")
    assert got == [(0, 10, 10)]
    got = ms.seedable_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI,
                                  pad_anchor, "P1", "P2", max_cells=1)
    assert got == [(0, 10, 10)]


def test_no_routed_sibling_or_empty_map_returns_empty():
    pad_anchor = {"P1": _Anchor(100, 100), "P2": _Anchor(150, 100)}
    ntm = {"N1": [0]}
    assert ms.seedable_extra_cells(_SField(), "N1", [None], ntm, 0, ROI,
                                   pad_anchor, "P1", "P2") == []
    assert ms.seedable_extra_cells(_SField(), "N9", [], {}, 0, ROI,
                                   pad_anchor, "P1", "P2") == []


def test_switch_off_parsing_unchanged_and_off_path_untouched():
    """GPUROUTER_V22_MULTISOURCE_NET off: literal parsing identical, and the
    legacy ``multisource_extra_cells`` golden output unchanged (the off path
    never calls either; guarded in pathfinder by _v22_multisource_on)."""
    import importlib
    importlib.reload(ms)
    assert ms._v22_multisource_net_enabled() is False
    os.environ[ms.ENV_FLAG_V22_MULTISOURCE_NET] = "1"
    try:
        assert ms._v22_multisource_net_enabled() is True
    finally:
        os.environ.pop(ms.ENV_FLAG_V22_MULTISOURCE_NET, None)
    assert ms._v22_multisource_net_enabled() is False

    pad_anchor = {
        "P1": _Anchor(100, 100),
        "P2": _Anchor(150, 100),
        "P3": _Anchor(300, 200),
    }
    trunk = _Task([_Seg(0, ((100, 100), (150, 100)))], [_Via(150, 100, 0, 1)])
    tasks = [_Task([], []), trunk]
    ntm = {"N1": [0, 1]}
    assert ms.multisource_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI) == \
        [(0, 10, 10), (0, 15, 10), (1, 15, 10)]
    assert ms.multisource_extra_cells(_SField(), "N1", tasks, ntm, 0, ROI,
                                      max_cells=2) == \
        [(0, 10, 10), (0, 15, 10)]
    assert ms.multisource_extra_cells(_SField(), "N1", tasks, ntm, 0,
                                      (0, 0, 9, 9)) == []
    del pad_anchor


# ---------------------------------------------------------------------------
# Endgame tree guard: disconnected_task_ids (2026-12-27 M10 residual fix)
# ---------------------------------------------------------------------------

class _PadTask(_Task):
    def __init__(self, tracks, vias, pad_a, pad_b, cid=0):
        super().__init__(tracks, vias)
        self.pad_a, self.pad_b, self.conn_id = pad_a, pad_b, cid


class _Board:
    def __init__(self, nets):
        self.nets = nets


class _Fanout:
    def __init__(self, anchors):
        self.anchors = anchors


def test_disconnected_task_ids_sound_tree_clean():
    anchors = {
        "P1": _Anchor(100, 100),
        "P2": _Anchor(150, 100),
        "P3": _Anchor(200, 150),
    }
    trunk = _PadTask([_Seg(0, ((100, 100), (150, 100)))], [], "P1", "P2", 1)
    branch = _PadTask([_Seg(0, ((150, 100), (200, 150)))], [], "P2", "P3", 2)
    tasks = [_PadTask([], [], "P1", "P2", 0), trunk, branch]
    bad = ms.disconnected_task_ids(
        _SField(), tasks, {"N1": [0, 1, 2]},
        _Board({"N1": ("P1", "P2", "P3")}), _Fanout(anchors))
    assert bad == set()


def test_disconnected_task_ids_flags_lost_donor_stub():
    """The M10 residual: a seeded stub whose donor copper is gone keeps its
    pad_b but its pad_a floats — it must be reported for re-solve."""
    anchors = {
        "P1": _Anchor(100, 100),
        "P2": _Anchor(500, 500),
        "P3": _Anchor(200, 150),
    }
    trunk = _PadTask([_Seg(0, ((100, 100), (200, 150)))], [], "P1", "P3", 1)
    stub = _PadTask([_Seg(1, ((250, 250), (200, 150)))], [], "P2", "P3", 2)
    tasks = [_PadTask([], [], "P1", "P3"), trunk, stub]
    bad = ms.disconnected_task_ids(
        _SField(), tasks, {"N1": [0, 1, 2]},
        _Board({"N1": ("P1", "P2", "P3")}), _Fanout(anchors))
    assert bad == {2}


def test_disconnected_task_ids_via_bridge_and_two_pin_nets_skipped():
    anchors = {
        "P1": _Anchor(100, 100),
        "P2": _Anchor(150, 100, layers=(1,)),
    }
    hop = _PadTask([_Seg(0, ((100, 100), (150, 100)))],
                   [_Via(150, 100, 0, 1)], "P1", "P2", 1)
    tasks = [_PadTask([], [], "P1", "P2"), hop]
    bad = ms.disconnected_task_ids(
        _SField(), tasks, {"N1": [0, 1]},
        _Board({"N1": ("P1", "P2"), "N2": ("P1",)}), _Fanout(anchors))
    assert bad == set()  # via bridges the layers; <3-pin nets are skipped
