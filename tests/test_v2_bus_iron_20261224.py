"""V2 战线 1 · 布后总线平行熨平单测（默认关逐字节等价守卫）。"""
from __future__ import annotations

import os
import sys
from dataclasses import replace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg  # noqa: E402
from gpurouter.engine import human_bus_iron as hbi  # noqa: E402


def _board():
    return BoardIR(name="bus_iron_test", num_layers=2) if False else BoardIR(
        name="bus_iron_test", layers=[], rules=__import__(
            "gpurouter.core.ir", fromlist=["GlobalDesignRules"]).GlobalDesignRules(),
        nets={"BUS0": [0], "BUS1": [1], "BUS2": [2]},
    )


def _tracks():
    # Three equal-width parallel 90° bus members; one has a tiny collinear jog.
    return [
        TrackSeg("BUS0", 0, ((0.0, 0.0), (0.0, 100.0)), 5.0),
        TrackSeg("BUS1", 0, ((10.0, 0.0), (10.0, 50.0), (10.0, 100.0)), 5.0),
        TrackSeg("BUS2", 0, ((20.0, 0.0), (20.0, 100.0)), 5.0),
    ]


def test_switch_default_off_and_literal_one(monkeypatch):
    monkeypatch.delenv(hbi.ENV_FLAG, raising=False)
    assert hbi.enabled() is False
    for val in ("0", "", "true", "2"):
        monkeypatch.setenv(hbi.ENV_FLAG, val)
        assert hbi.enabled() is False
    monkeypatch.setenv(hbi.ENV_FLAG, "1")
    assert hbi.enabled() is True


def test_off_is_byte_identical(monkeypatch):
    monkeypatch.delenv(hbi.ENV_FLAG, raising=False)
    board, result = _board(), _tracks()
    before = [tuple(s.pts) for s in result]
    out, rep = hbi.apply_human_bus_iron(board, RouteResult("b", tracks=list(result)),
                                        enabled_flag=False)
    assert rep["applied"] is False
    assert rep["reason"] == "disabled"
    assert [tuple(s.pts) for s in out.tracks] == before


def test_env_preflight_registers_switch():
    # Read the repository's scripts/env_preflight.py directly: legacy tests
    # hardcode E:/gpurouter paths, which may shadow the current checkout in sys.modules.
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "scripts", "env_preflight.py")
    spec = importlib.util.spec_from_file_location("_v2_env_preflight_bus_iron", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert hbi.ENV_FLAG in mod.GUARD_ENV_KEYS


def test_bus_key_matches_evaluator():
    known = {"MIPI_DSI_0P", "MIPI_DSI_0N", "PHY_RXD0", "PHY_RXD1", "PHY_RXD2"}
    assert hbi.bus_key("MIPI_DSI_0P", known) is None
    assert hbi.bus_key("MIPI_DSI_0N", known) is None
    assert hbi.bus_key("PHY_RXD0", known) == "PHY_RXD"
    assert hbi.bus_key("PHY_RXD2", known) == "PHY_RXD"


def test_straightening_preserves_endpoints_and_45_90():
    pts = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 10.0)]
    cleaned, removed = hbi._straighten_chain(pts)
    assert removed == 1
    assert cleaned[0] == pts[0] and cleaned[-1] == pts[-1]
    assert hbi._is_45_90(cleaned)


def test_acute_regression_edit_is_rejected(monkeypatch):
    board = _board()
    result = RouteResult("bus_iron_test", tracks=_tracks())
    orig = [tuple(s.pts) for s in result.tracks]

    def fake_acute(tracks):
        # 0 on the original copper, >0 as soon as any edit is accepted.
        return 0 if [tuple(s.pts) for s in tracks] == orig else 5

    monkeypatch.setattr(hbi, "_acute_count", fake_acute)
    monkeypatch.setattr(hbi, "_acute_count_quantized",
                        lambda _t, _r=1000.0: fake_acute(_t))
    out, rep = hbi.apply_human_bus_iron(board, result, enabled_flag=True)
    assert rep["enabled"] is True
    assert rep["chains_straightened"] == 0
    assert [tuple(s.pts) for s in out.tracks] == orig


def test_multisegment_chain_straightens_and_keeps_interior_vertices():
    # Two end-to-end segments whose joined polyline has a collinear interior
    # vertex; straightening must merge them into one straight polyline.
    tracks = [
        TrackSeg("BUS0", 0, ((0.0, 0.0), (0.0, 50.0)), 5.0),
        TrackSeg("BUS0", 0, ((0.0, 50.0), (0.0, 100.0)), 5.0),
    ]
    chains = hbi._joined_chains(tracks)[("BUS0", 0, 5.0)]
    assert len(chains) == 1
    raw, indices = chains[0]
    assert raw == [(0.0, 0.0), (0.0, 50.0), (0.0, 100.0)]
    assert indices == [0, 1]
    pts, removed = hbi._straighten_chain(raw)
    assert removed == 1
    assert pts == [(0.0, 0.0), (0.0, 100.0)]


def test_straighten_protects_junction_vertices():
    pts = [(0.0, 0.0), (0.0, 50.0), (0.0, 100.0)]
    cleaned, removed = hbi._straighten_chain(pts, protect={(0.0, 50.0)})
    assert removed == 0
    assert cleaned == pts


def test_apply_reports_redundant_removed_and_straightens():
    board = _board()
    result = RouteResult("bus_iron_test", tracks=_tracks())
    out, rep = hbi.apply_human_bus_iron(board, result, enabled_flag=True)
    assert rep["redundant_removed"] == 0
    assert rep["chains_straightened"] >= 1
    # BUS1's collinear interior vertex is gone; no track lost its endpoints.
    assert sum(len(s.pts) for s in out.tracks) < sum(len(s.pts) for s in result.tracks)
    assert all(len(s.pts) <= 2 for s in out.tracks)
    assert {s.net for s in out.tracks} == {s.net for s in result.tracks}
