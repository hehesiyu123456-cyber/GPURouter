"""P3-d · per-task overlay pure-helper tests.

Covers the explicit default-off gate, the Tier-1 layer-penalty equivalence
helper, halo overlay apply/undo exactness, and the eligible-with-overlay gate.
No GPU, no production-path changes, no locked files touched.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

PKG = str(Path(__file__).resolve().parents[1])
SCRATCH_P3D = str(Path(__file__).resolve().parents[2] / "scratch" / "p3d_overlay")
for _p in (PKG, SCRATCH_P3D):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _fresh(monkeypatch, **env):
    for key, value in env.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, str(value))
    sys.modules.pop("p3d_overlay", None)
    return importlib.import_module("p3d_overlay")


def test_gate_default_off(monkeypatch):
    m = _fresh(monkeypatch, GPUROUTER_P3D_OVERLAY=None)
    assert m.P3D_OVERLAY_ENABLED is False
    assert m.overlay_effective(True) is False
    assert m.overlay_effective(False) is False


def test_gate_requires_both_master_and_p3d(monkeypatch):
    m = _fresh(monkeypatch, GPUROUTER_P3D_OVERLAY="1")
    assert m.P3D_OVERLAY_ENABLED is True
    assert m.overlay_effective(False) is False  # BATCH_ROUTE=0 -> inert
    assert m.overlay_effective(True) is True


def test_tier1_layer_penalties_equivalence(monkeypatch):
    m = _fresh(monkeypatch, GPUROUTER_P3D_OVERLAY="1")
    h, v = m.tier1_layer_penalties(
        h_mults=(1.0, 1.0, 1.0), v_mults=(1.0, 1.0, 1.0),
        reference_plane_layer=1, split_crossing_penalty=0.0, nl=3,
    )
    # layers 0,1,2 are all within +/-1 of reference plane 1 -> 0.82x
    assert h == (0.82, 0.82, 0.82)
    assert v == (0.82, 0.82, 0.82)

    h2, v2 = m.tier1_layer_penalties(
        h_mults=(1.0, 1.0, 1.0), v_mults=(1.0, 1.0, 1.0),
        reference_plane_layer=-1, split_crossing_penalty=30.0, nl=3,
    )
    # no plane, split penalty 30 -> 1 + 30/30 = 2.0x
    assert h2 == (2.0, 2.0, 2.0)
    assert v2 == (2.0, 2.0, 2.0)


def test_halo_overlay_apply_undo_is_exact(monkeypatch):
    m = _fresh(monkeypatch, GPUROUTER_P3D_OVERLAY="1")
    neck = np.zeros((2, 5, 5), dtype=np.int32)
    via = np.zeros((5, 5), dtype=np.int32)
    overlay = m.TaskOverlay(
        track_parts=[(0, np.array([1, 1, 2]), np.array([1, 1, 3]), np.array([1, 2, 1], dtype=np.int16))],
        via_parts=[(np.array([2, 4]), np.array([2, 4]), np.array([3, 1], dtype=np.int16))],
    )
    before_neck, before_via = neck.copy(), via.copy()
    undo = m.apply_overlay_to_grids(overlay, neck, via)
    assert neck[0, 1, 1] == 3  # duplicate offsets accumulate
    assert neck[0, 2, 3] == 1
    assert via[2, 2] == 3
    assert via[4, 4] == 1
    m.undo_overlay_from_grids(undo, neck, via)
    assert np.array_equal(neck, before_neck)
    assert np.array_equal(via, before_via)


def test_lifo_undo_restores_shared_grids(monkeypatch):
    m = _fresh(monkeypatch, GPUROUTER_P3D_OVERLAY="1")
    neck = np.zeros((1, 8, 8), dtype=np.int32)
    via = np.zeros((8, 8), dtype=np.int32)
    snapshot = (neck.copy(), via.copy())
    undo_all = []
    for ys, xs in ((np.array([1]), np.array([1])), (np.array([3]), np.array([3]))):
        ov = m.TaskOverlay(
            track_parts=[(0, ys, xs, np.array([2], dtype=np.int16))],
            via_parts=[],
        )
        undo_all.extend(m.apply_overlay_to_grids(ov, neck, via))
    assert neck[0, 1, 1] == 2 and neck[0, 3, 3] == 2
    m.undo_overlay_from_grids(undo_all, neck, via)
    assert np.array_equal(neck, snapshot[0])
    assert np.array_equal(via, snapshot[1])


def test_eligible_gate_preserves_current_when_off(monkeypatch):
    _fresh(monkeypatch, GPUROUTER_P3D_OVERLAY=None)
    import p3d_overlay as m
    # OFF: three override classes remain ineligible (current behaviour).
    assert m.eligible_with_overlay(1, 0.0, False, True) is False
    assert m.eligible_with_overlay(3, 10.0, False, True) is False
    assert m.eligible_with_overlay(3, 0.0, True, True) is False
    assert m.eligible_with_overlay(3, 0.0, False, True) is True
    # BATCH_ROUTE=0 -> always inert.
    assert m.eligible_with_overlay(1, 10.0, True, False) is False


def test_eligible_gate_opens_when_both_on(monkeypatch):
    _fresh(monkeypatch, GPUROUTER_P3D_OVERLAY="1")
    import p3d_overlay as m
    assert m.eligible_with_overlay(1, 10.0, True, True) is True
