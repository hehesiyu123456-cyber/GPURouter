"""P3-d · BATCH_ROUTE master-gate hardening tests.

Regression guard for the pathfinder gating hazard: the P3-a stagnation-guard
relaxation (``GPUROUTER_BATCH_ALL_ITERS``) and the P3-b tight-ROI gate
(``GPUROUTER_BATCH_TIGHT_ROI``) must be INERT unless the master batch switch
``GPUROUTER_BATCH_ROUTE=1`` is on.  With BATCH_ROUTE=0 the pure serial path is
byte-for-byte unchanged: single-round stagnation guard and literal 100.0 mil
margin, regardless of the other two flags.

New file only; the three locked files are untouched.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

PKG = str(Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)


def _fresh_pf(monkeypatch, **env):
    """Import pathfinder with clean module state and the given env overrides."""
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
    for mod in ("gpurouter.engine", "gpurouter.engine.engine", "gpurouter.engine.pipeline"):
        sys.modules.pop(mod, None)
    return importlib.import_module("gpurouter.engine.pathfinder")


# ---------------------------------------------------------------------------
# Pure gate helpers
# ---------------------------------------------------------------------------

def test_both_flags_inert_when_batch_route_off(monkeypatch):
    """BATCH_ROUTE=0 + ALL_ITERS=1 + TIGHT_ROI=1 -> both still ineffective."""
    pf = _fresh_pf(
        monkeypatch,
        GPUROUTER_BATCH_ROUTE="0",
        GPUROUTER_BATCH_ALL_ITERS="1",
        GPUROUTER_BATCH_TIGHT_ROI="1",
    )
    assert pf._BATCH_ALL_ITERS is True
    assert pf._TIGHT_ROI_ENABLED is True
    assert pf._batch_all_iters_effective(False) is False
    assert pf._tight_roi_effective(False) is False


def test_both_flags_effective_when_batch_route_on(monkeypatch):
    """BATCH_ROUTE=1 + both flags=1 -> both take effect."""
    pf = _fresh_pf(
        monkeypatch,
        GPUROUTER_BATCH_ROUTE="1",
        GPUROUTER_BATCH_ALL_ITERS="1",
        GPUROUTER_BATCH_TIGHT_ROI="1",
    )
    assert pf._batch_all_iters_effective(True) is True
    assert pf._tight_roi_effective(True) is True


def test_stagnation_guard_single_round_when_batch_route_off(monkeypatch):
    """Even with ALL_ITERS=1, a lone 4.3% drop breaks when BATCH_ROUTE=0."""
    pf = _fresh_pf(
        monkeypatch,
        GPUROUTER_BATCH_ROUTE="0",
        GPUROUTER_BATCH_ALL_ITERS="1",
    )
    effective = pf._batch_all_iters_effective(False)
    # Serial path: one stagnant round still breaks (byte-for-byte legacy).
    assert pf._should_break_stagnation(1, 184, 176, effective) is True
    # Contrast: with batch ON the same 4.3% drop would NOT break.
    assert pf._should_break_stagnation(1, 184, 176, True) is False


# ---------------------------------------------------------------------------
# Engine-level margin (proves the gate is wired into the real batched path)
# ---------------------------------------------------------------------------

def _run_margin_probe():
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

    pads = [
        _p(0, 200, 200, 0, "N_A"), _p(1, 500, 200, 0, "N_A"),
        _p(2, 200, 500, 0, "N_B"), _p(3, 500, 500, 0, "N_B"),
    ]
    board = BoardIR(
        name="gate_probe",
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


def test_engine_margin_ignores_tight_flag_when_batch_route_off(monkeypatch):
    """BATCH_ROUTE=0 + TIGHT_ROI=1 -> engine margin stays literal 100.0 mil."""
    import gpurouter.engine.pipeline as pipeline

    fn_globals = pipeline.run_pathfinder_routing.__globals__
    monkeypatch.setenv("GPUROUTER_BATCH_ROUTE", "0")
    monkeypatch.setitem(fn_globals, "_TIGHT_ROI_ENABLED", True)
    monkeypatch.setitem(fn_globals, "_TIGHT_ROI_MARGIN_MIL", 50.0)
    res = _run_margin_probe()
    assert res.telemetry["routing"]["batch_routing"]["batch_margin_mil"] == 100.0


def test_engine_margin_uses_tight_flag_when_batch_route_on(monkeypatch):
    """BATCH_ROUTE=1 + TIGHT_ROI=1 -> engine margin tightens to 50.0 mil."""
    import gpurouter.engine.pipeline as pipeline

    fn_globals = pipeline.run_pathfinder_routing.__globals__
    monkeypatch.setenv("GPUROUTER_BATCH_ROUTE", "1")
    monkeypatch.setitem(fn_globals, "_TIGHT_ROI_ENABLED", True)
    monkeypatch.setitem(fn_globals, "_TIGHT_ROI_MARGIN_MIL", 50.0)
    res = _run_margin_probe()
    assert res.telemetry["routing"]["batch_routing"]["batch_margin_mil"] == 50.0
