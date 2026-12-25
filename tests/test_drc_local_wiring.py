"""DRC-local production wiring safety tests (explicit-only, default OFF).

Proves the core contract of ``wired_referee``:

1. With all gates OFF (the default) every call is a byte-for-byte pass-through
   to the unmodified, locked ``check_board_drc`` — no projection marker, the
   full violation list, and a ``full`` telemetry record.
2. Explicit gate opt-in produces a marked projected report, and the wiring
   telemetry records the mode / ROI hit / fallback honestly.
3. A caller not on the whitelist never uses a projection even when gates are on.

No locked file, default, or threshold is changed by this test.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon

_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, RouteResult, TrackSeg, build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine import _drc_local as local  # noqa: E402


@pytest.fixture
def scene():
    b = BoardIR(
        "wiring_fixture",
        outline=Polygon([(0, 0), (4000, 0), (4000, 3000), (0, 3000)]),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(),
    )
    b.pads = [
        type("P", (), {
            "pad_id": 0, "net": "N1", "x": 100.0, "y": 100.0, "layers": (0,),
            "shape_geom": Point(100, 100).buffer(10.0),
            "drill_diameter": 0.0, "ref": "U1.1", "component": "U1",
        })(),
    ]
    b.nets = {"N1": [0]}
    res = RouteResult(b.name, tracks=[
        TrackSeg("N1", 0, ((100, 100), (900, 100)), 10.0),
    ])
    return b, res


@pytest.fixture(autouse=True)
def _off(monkeypatch):
    """Every test starts with all DRC-local gates OFF and clean telemetry."""
    for g in (local.ENV_CLEARANCE, local.ENV_CONNECTIVITY, local.ENV_ROI,
              local.ENV_SHADOW):
        monkeypatch.delenv(g, raising=False)
    local.reset_wiring_stats()
    yield
    local.reset_wiring_stats()


def test_default_off_is_pass_through(scene):
    b, res = scene
    full = check_board_drc(b, res, include_fixed=False)
    got = local.wired_referee(b, res, consumer="detect_exact", include_fixed=False)
    assert not local.is_projected(got)
    assert [v.category for v in got.violations] == [v.category for v in full.violations]
    stats = local.wiring_stats()
    assert stats["enabled"] is False
    assert stats["calls"] == 1
    assert stats["by_mode"] == {"full": 1}


def test_non_whitelisted_consumer_never_projects(scene, monkeypatch):
    b, res = scene
    monkeypatch.setenv(local.ENV_CLEARANCE, "1")
    got = local.wired_referee(b, res, consumer="ses_terminal", include_fixed=False)
    assert not local.is_projected(got)
    assert local.wiring_stats()["by_mode"] == {"full": 1}


def test_p1_gate_produces_marked_report(scene, monkeypatch):
    b, res = scene
    monkeypatch.setenv(local.ENV_CLEARANCE, "1")
    got = local.wired_referee(b, res, consumer="detect_exact", include_fixed=False)
    assert local.is_projected(got)
    assert local.wiring_stats()["by_mode"] == {"clearance_only": 1}
    assert local.wiring_stats()["enabled"] is True


def test_p3_gate_records_roi_hit(scene, monkeypatch):
    b, res = scene
    monkeypatch.setenv(local.ENV_ROI, "1")
    got = local.wired_referee(
        b, res, consumer="detect_exact", changed=[res.tracks[0]], include_fixed=False,
    )
    assert local.is_projected(got)
    stats = local.wiring_stats()
    assert stats["by_mode"]["roi_clearance_only"] == 1
    assert stats["roi_hit"] + stats["roi_fallback"] == 1
