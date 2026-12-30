"""v2.2 Wave 2 pure-CPU unit tests (clean-room, default OFF switches)."""
from __future__ import annotations

import importlib.util
import os
import sys

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, build_standard_stackup,
)
from gpurouter.drc import exact_drc  # noqa: E402
from gpurouter.engine import v22_fast_postroute as fp  # noqa: E402


def _env_preflight():
    path = os.path.join(ROOT, "scripts", "env_preflight.py")
    spec = importlib.util.spec_from_file_location("_v22_wave2_env_preflight", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _board() -> BoardIR:
    b = BoardIR(
        name="v22_wave2_test",
        outline=Polygon([(0, 0), (1000, 0), (1000, 1000), (0, 1000)]),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(),
    )
    b.pads = [
        Pad(0, "U1.1", "U1", "1", "N1", 100, 100, (0,),
            Point(100, 100).buffer(6.0, quad_segs=12)),
        Pad(1, "U1.2", "U1", "2", "N1", 500, 100, (0,),
            Point(500, 100).buffer(6.0, quad_segs=12)),
    ]
    b.nets = {"N1": [0, 1]}
    return b


def _result() -> RouteResult:
    return RouteResult(
        "v22_wave2_test",
        tracks=[TrackSeg("N1", 0, ((100, 100), (500, 100)), 10.0)],
    )


def test_wave2_switches_registered_in_env_preflight():
    mod = _env_preflight()
    for key in (fp.ENV_FLAG_V22_FAST_POSTROUTE,
                "GPUROUTER_V22_ADAPTIVE_ROI",
                "GPUROUTER_V22_FAST_BATCH"):
        assert key in mod.GUARD_ENV_KEYS


def test_fast_postroute_switch_literal_one(monkeypatch):
    monkeypatch.delenv(fp.ENV_FLAG_V22_FAST_POSTROUTE, raising=False)
    assert fp._v22_fast_postroute_enabled() is False
    for val in ("0", "", "true", "yes", "2"):
        monkeypatch.setenv(fp.ENV_FLAG_V22_FAST_POSTROUTE, val)
        assert fp._v22_fast_postroute_enabled() is False
    monkeypatch.setenv(fp.ENV_FLAG_V22_FAST_POSTROUTE, "1")
    assert fp._v22_fast_postroute_enabled() is True


def test_default_basis_drc_reuses_exact_report(monkeypatch):
    b = _board()
    res = _result()
    rep = exact_drc.check_board_drc(b, res)
    monkeypatch.delenv(fp.ENV_FLAG_V22_FAST_POSTROUTE, raising=False)
    assert fp.default_basis_drc(b, res, rep) is rep
    monkeypatch.setenv(fp.ENV_FLAG_V22_FAST_POSTROUTE, "1")
    out = fp.default_basis_drc(b, res, rep)
    assert out is not None
    assert out.counts.get("Clearance Error", 0) == 0
    assert getattr(out, "_smooth_judge_basis", "") == "default"


def test_fast_postroute_off_does_not_tag_report(monkeypatch):
    b = _board()
    res = _result()
    rep = exact_drc.check_board_drc(b, res)
    monkeypatch.delenv(fp.ENV_FLAG_V22_FAST_POSTROUTE, raising=False)
    fp.default_basis_drc(b, res, rep)
    assert getattr(rep, "_smooth_judge_basis", "") == ""
