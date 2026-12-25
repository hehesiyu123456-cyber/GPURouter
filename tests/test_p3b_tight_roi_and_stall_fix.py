"""P3-b · tight ROI + batch stagnation-guard safety tests.

Pins the two new explicit gates and their defaults:
  * ``GPUROUTER_BATCH_TIGHT_ROI`` (default 0) narrows batch_margin_mil 100 -> 50;
  * the stagnation guard uses a single-round threshold on the default path and
    a two-round threshold only under ``GPUROUTER_BATCH_ALL_ITERS=1``.

Also unit-tests the pure helpers so the roi_fallback boundary fix and the guard
polarity are verified without needing a GPU or a full board.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _fresh_pf(monkeypatch, **env):
    """Import pathfinder with a clean module state and the given env overrides."""
    defaults = {
        "GPUROUTER_BATCH_ROUTE": None,
        "GPUROUTER_BATCH_ALL_ITERS": None,
        "GPUROUTER_BATCH_TIGHT_ROI": None,
        "GPUROUTER_BATCH_TIGHT_MARGIN_MIL": None,
    }
    defaults.update(env)
    for key, value in defaults.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, str(value))
    sys.modules.pop("gpurouter.engine.pathfinder", None)
    # Engine package caches `run_pathfinder_routing` at import time; drop it too
    # so a fresh pathfinder module (and its fresh gate values) is used.
    for mod in ("gpurouter.engine", "gpurouter.engine.engine", "gpurouter.engine.pipeline"):
        sys.modules.pop(mod, None)
    return importlib.import_module("gpurouter.engine.pathfinder")


# ---------------------------------------------------------------------------
# Stagnation guard
# ---------------------------------------------------------------------------

def test_stagnation_guard_default_single_round(monkeypatch):
    """Default path: one stagnant round still breaks (byte-for-byte legacy)."""
    pf = _fresh_pf(monkeypatch)
    assert pf._BATCH_ALL_ITERS is False
    assert pf._should_break_stagnation(0, 184, 176, False) is False
    assert pf._should_break_stagnation(1, 184, 176, False) is True


def test_stagnation_guard_batch_mode_requires_two_rounds(monkeypatch):
    """BATCH_ALL_ITERS mode: a lone 4.3% drop must NOT trigger false stop."""
    pf = _fresh_pf(monkeypatch, GPUROUTER_BATCH_ALL_ITERS="1")
    assert pf._BATCH_ALL_ITERS is True
    # iter1->iter2: 184 -> 176 (4.3% drop) counts as one stagnant round.
    assert pf._should_break_stagnation(1, 184, 176, True) is False
    # A second consecutive stagnant round breaks.
    assert pf._should_break_stagnation(2, 176, 174, True) is True
    # A healthy round resets the count regardless of mode.
    assert pf._should_break_stagnation(0, 184, 100, True) is False


# ---------------------------------------------------------------------------
# Tight ROI gate / margin
# ---------------------------------------------------------------------------

def test_tight_roi_gate_default_off(monkeypatch):
    pf = _fresh_pf(monkeypatch)
    assert pf._TIGHT_ROI_ENABLED is False
    assert pf._TIGHT_ROI_MARGIN_MIL == 50.0


def test_tight_roi_margin_override_and_invalid(monkeypatch):
    pf = _fresh_pf(monkeypatch, GPUROUTER_BATCH_TIGHT_MARGIN_MIL="60")
    assert pf._TIGHT_ROI_MARGIN_MIL == 60.0
    pf = _fresh_pf(monkeypatch, GPUROUTER_BATCH_TIGHT_MARGIN_MIL="not-a-number")
    assert pf._TIGHT_ROI_MARGIN_MIL == 50.0  # falls back safely


def test_engine_batch_margin_reflects_gate(monkeypatch):
    """The batched path sees 100.0 by default and 50.0 only when opted in."""
    from shapely.geometry import Point, Polygon
    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, build_standard_stackup
    from gpurouter.engine import EngineConfig, RoutingEngine

    def _p(pid: int, x: float, y: float, layer: int, net: str) -> Pad:
        return Pad(
            pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
            x=x, y=y, layers=(layer,),
            shape_geom=Point(x, y).buffer(16.0, quad_segs=12),
        )

    def _run():
        pads = [
            _p(0, 200, 200, 0, "N_A"), _p(1, 500, 200, 0, "N_A"),
            _p(2, 200, 500, 0, "N_B"), _p(3, 500, 500, 0, "N_B"),
        ]
        board = BoardIR(
            name="p3b_margin",
            outline=Polygon([(0, 0), (800, 0), (800, 700), (0, 700)]),
            layers=build_standard_stackup(2), rules=GlobalDesignRules(),
            pads=pads, nets={"N_A": [0, 1], "N_B": [2, 3]},
        )
        cs = ConstraintsSet.from_board_defaults(board)
        engine = RoutingEngine(EngineConfig(
            pitch_mil=4.0, max_iters=1, prefer_gpu=False,
            run_exact_drc=False, strict_legalize=False, post_smooth=False,
        ))
        return engine.route_board(board, cs)

    import gpurouter.engine.pipeline as pipeline

    # Gate OFF: literal 100.0 margin (default path).  Disable the tight flag on
    # the exact function object the engine calls, regardless of import order.
    fn_globals = pipeline.run_pathfinder_routing.__globals__
    monkeypatch.setenv("GPUROUTER_BATCH_ROUTE", "1")
    monkeypatch.setitem(fn_globals, "_TIGHT_ROI_ENABLED", False)
    res = _run()
    assert res.telemetry["routing"]["batch_routing"]["batch_margin_mil"] == 100.0

    # Gate ON: patch the live function's globals so it sees the tightened margin.
    monkeypatch.setitem(fn_globals, "_TIGHT_ROI_ENABLED", True)
    monkeypatch.setitem(fn_globals, "_TIGHT_ROI_MARGIN_MIL", 50.0)
    res = _run()
    assert res.telemetry["routing"]["batch_routing"]["batch_margin_mil"] == 50.0


# ---------------------------------------------------------------------------
# roi_fallback boundary fix (pure helper)
# ---------------------------------------------------------------------------

def test_expand_cell_roi_to_anchors_covers_outside_terminal(monkeypatch):
    pf = _fresh_pf(monkeypatch)
    # ROI is [10,20]x[10,20] but terminal b sits at (25, 15) -- outside x.
    expanded = pf._expand_cell_roi_to_anchors((10, 10, 20, 20), 12, 12, 25, 15)
    assert expanded == (10, 10, 25, 20)


def test_expand_cell_roi_is_noop_when_anchors_inside(monkeypatch):
    pf = _fresh_pf(monkeypatch)
    roi = (0, 0, 30, 30)
    assert pf._expand_cell_roi_to_anchors(roi, 5, 5, 25, 25) == roi
