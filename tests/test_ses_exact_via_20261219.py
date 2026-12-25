# -*- coding: utf-8 -*-
"""GPUROUTER_SES_EXACT_VIA: drill-exact via padstacks in SES export/import.

With the switch ON (only the literal ``GPUROUTER_SES_EXACT_VIA=1``), export_ses
groups vias by ``(base, start, end, ring diameter, drill diameter)`` and writes
padstack names like ``via0_l0_2_d12120_h5120``; load_ses parses the suffix back
into diameter/drill/span regardless of the switch.  With the switch OFF (the
default), export bytes and load results must be identical to the pre-change
implementation -- the fixed reference strings below were generated with the
unmodified ses_io.py on 2026-12-19 (gen_baseline.py) and are asserted
byte-for-byte.

All tests are small synthetic CPU boards; no GPU is touched.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpurouter.core.ir import (
    BoardIR,
    Pad,
    RouteResult,
    TrackSeg,
    ViaInst,
    build_standard_stackup,
)
from gpurouter.io import ses_io
from gpurouter.io.ses_io import export_ses, load_ses, ses_exact_via_enabled
from shapely.geometry import Point

# --- env_preflight bootstrap (file-anchored, like tests/test_env_preflight.py)
_SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")
_spec = importlib.util.spec_from_file_location(
    "env_preflight_ses_exact_via", os.path.join(_SCRIPTS, "env_preflight.py"))
env_preflight = importlib.util.module_from_spec(_spec)
sys.modules["env_preflight_ses_exact_via"] = env_preflight
assert _spec.loader is not None
_spec.loader.exec_module(env_preflight)


# ---------------------------------------------------------------------------
# synthetic boards (identical builders produced the OFF byte references)
# ---------------------------------------------------------------------------
def _make_pad(pad_id, ref, component, pin, net, x, y, layers, dia, drill=0.0):
    return Pad(
        pad_id=pad_id, ref=ref, component=component, pin_number=pin, net=net,
        x=x, y=y, layers=layers,
        shape_geom=Point(x, y).buffer(dia * 0.5, quad_segs=8),
        drill_diameter=drill,
    )


def _four_layer_board(name="ses-base-a") -> BoardIR:
    """4-layer board carrying one default through via + one Top-Inner2 micro via."""
    board = BoardIR(name=name)
    board.layers = build_standard_stackup(4)
    return board


def _exact_via_result() -> RouteResult:
    """One default via (ring 16 / drill 12.01, through) + one micro via
    (ring 12.12 / drill 5.12, Top-Inner2)."""
    tracks = [
        TrackSeg(net="VA", layer=0,
                 pts=((100.0, 100.0), (200.0, 140.0), (230.0, 160.0), (260.0, 180.0)),
                 width=10.0),
        TrackSeg(net="VB", layer=1, pts=((150.0, 215.0), (450.0, 215.0)), width=5.12),
    ]
    vias = [
        ViaInst(net="VA", x=300.0, y=200.0, diameter=12.12, drill=5.12,
                start_layer=0, end_layer=2, padstack="via0"),
        ViaInst(net="VA", x=240.0, y=160.0, diameter=16.0, drill=12.01,
                start_layer=0, end_layer=3, padstack="via0"),
    ]
    return RouteResult(board_name="ses-base-a", tracks=tracks, vias=vias)


def _single_via_board_and_result():
    board = BoardIR(name="ses-base-b")
    board.layers = build_standard_stackup(4)
    via = ViaInst(net="VA", x=120.0, y=90.0, diameter=24.0, drill=12.01,
                  start_layer=0, end_layer=3, padstack="via0")
    return board, RouteResult(board_name="ses-base-b", vias=[via])


def _no_via_board_and_result():
    board = BoardIR(name="ses-base-c")
    board.layers = build_standard_stackup(4)
    track = TrackSeg(net="VB", layer=2, pts=((10.0, 20.0), (30.0, 60.0)), width=8.0)
    return board, RouteResult(board_name="ses-base-c", tracks=[track])


def _bga_micro_board() -> BoardIR:
    """4-layer board: 2x2 BGA at pitch 25.6, a 5.12/12.12 Top-Inner2 micro via
    sitting in one BGA pad, and a 5.12-wide inner trace parallel at 15.0 mil
    from the hole centre (on Inner1, plus a second one on Inner2)."""
    board = BoardIR(name="micro-bga-board")
    board.layers = build_standard_stackup(4)
    board.outline = Point(300, 200).buffer(400.0).envelope  # 600 x 400 mil
    board.pads = [
        _make_pad(0, "U1.1", "U1", "1", "VA", 300.0, 200.0, (0, 1, 2), 12.12, drill=5.12),
        _make_pad(1, "U1.2", "U1", "2", "VA", 325.6, 225.6, (0,), 12.0),
        _make_pad(2, "U1.3", "U1", "3", "VA", 180.0, 120.0, (0, 1, 2, 3), 24.0, drill=12.01),
        _make_pad(3, "U2.1", "U2", "1", "VB", 170.0, 215.0, (1, 2), 12.0),
        _make_pad(4, "U2.2", "U2", "2", "VB", 430.0, 215.0, (1, 2), 12.0),
    ]
    board.nets = {"VA": [0, 1, 2], "VB": [3, 4]}
    return board


def _bga_micro_result() -> RouteResult:
    tracks = [
        TrackSeg(net="VA", layer=0,
                 pts=((300.0, 200.0), (240.0, 160.0), (180.0, 120.0)), width=10.0),
        TrackSeg(net="VA", layer=0, pts=((300.0, 200.0), (325.6, 225.6)), width=10.0),
        # Foreign-net inner traces: 5.12 mil wide, centrelines 15.0 mil above the
        # micro-via hole centre.  With the true 5.12 drill the edge gap is
        # 15 - 2.56 - 2.56 = 9.88 >= 7.0 (clean); with the reloaded default
        # 12.01 drill it is 15 - 6.005 - 2.56 = 6.435 < 7.0 (Hole to Track).
        TrackSeg(net="VB", layer=1, pts=((150.0, 215.0), (450.0, 215.0)), width=5.12),
        TrackSeg(net="VB", layer=2, pts=((200.0, 215.0), (480.0, 215.0)), width=5.12),
    ]
    vias = [
        ViaInst(net="VA", x=300.0, y=200.0, diameter=12.12, drill=5.12,
                start_layer=0, end_layer=2, padstack="via0"),
        ViaInst(net="VA", x=240.0, y=160.0, diameter=16.0, drill=12.01,
                start_layer=0, end_layer=3, padstack="via0"),
    ]
    return RouteResult(board_name="micro-bga-board", tracks=tracks, vias=vias)


# ---------------------------------------------------------------------------
# fixed byte references produced by the UNMODIFIED implementation (2026-12-19)
# ---------------------------------------------------------------------------
BASE_A = '(session ses-base-a\n  (base_design ses-base-a)\n  (placement\n    (resolution mil 1000)\n    (component u1\n      (place u1 0 0 front 0)\n    )\n  )\n  (was_is\n  )\n  (routes \n    (resolution mil 1000)\n    (parser\n      (host_cad "EasyEDA Pro")\n      (host_version "4.1.71")\n    )\n    (library_out \n      (padstack via0_l0_2\n        (shape\n          (circle TopLayer 12120 0 0)\n        )\n        (shape\n          (circle Inner1 12120 0 0)\n        )\n        (shape\n          (circle Inner2 12120 0 0)\n        )\n      )\n      (padstack via0_l0_3\n        (shape\n          (circle TopLayer 16000 0 0)\n        )\n        (shape\n          (circle Inner1 16000 0 0)\n        )\n        (shape\n          (circle Inner2 16000 0 0)\n        )\n        (shape\n          (circle BottomLayer 16000 0 0)\n        )\n      )\n    )\n    (network_out \n      (net VA\n        (wire\n          (path TopLayer 10000\n            100000 100000\n            200000 140000\n            260000 180000\n          )\n        )\n        (via via0_l0_2 300000 200000\n        )\n        (via via0_l0_3 240000 160000\n        )\n      )\n      (net VB\n        (wire\n          (path Inner1 5120\n            150000 215000\n            450000 215000\n          )\n        )\n      )\n    )\n  )\n)\n'
BASE_B = '(session ses-base-b\n  (base_design ses-base-b)\n  (placement\n    (resolution mil 1000)\n    (component u1\n      (place u1 0 0 front 0)\n    )\n  )\n  (was_is\n  )\n  (routes \n    (resolution mil 1000)\n    (parser\n      (host_cad "EasyEDA Pro")\n      (host_version "4.1.71")\n    )\n    (library_out \n      (padstack via0\n        (shape\n          (circle TopLayer 24000 0 0)\n        )\n        (shape\n          (circle Inner1 24000 0 0)\n        )\n        (shape\n          (circle Inner2 24000 0 0)\n        )\n        (shape\n          (circle BottomLayer 24000 0 0)\n        )\n      )\n    )\n    (network_out \n      (net VA\n        (via via0 120000 90000\n        )\n      )\n    )\n  )\n)\n'
BASE_C = '(session ses-base-c\n  (base_design ses-base-c)\n  (placement\n    (resolution mil 1000)\n    (component u1\n      (place u1 0 0 front 0)\n    )\n  )\n  (was_is\n  )\n  (routes \n    (resolution mil 1000)\n    (parser\n      (host_cad "EasyEDA Pro")\n      (host_version "4.1.71")\n    )\n    (library_out \n      (padstack via0\n        (shape\n          (circle TopLayer 24020 0 0)\n        )\n        (shape\n          (circle Inner1 24020 0 0)\n        )\n        (shape\n          (circle Inner2 24020 0 0)\n        )\n        (shape\n          (circle BottomLayer 24020 0 0)\n        )\n      )\n    )\n    (network_out \n      (net VB\n        (wire\n          (path Inner2 8000\n            10000 20000\n            30000 60000\n          )\n        )\n      )\n    )\n  )\n)\n'


# ---------------------------------------------------------------------------
# switch semantics
# ---------------------------------------------------------------------------
def test_switch_is_off_by_default_and_only_literal_1_turns_it_on(monkeypatch):
    monkeypatch.delenv("GPUROUTER_SES_EXACT_VIA", raising=False)
    assert ses_exact_via_enabled() is False
    for raw in ("0", "", "on", "true", "2"):
        monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", raw)
        assert ses_exact_via_enabled() is False, raw
    monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", "1")
    assert ses_exact_via_enabled() is True


def test_exact_via_export_padstack_names_and_shapes(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", "1")
    board = _four_layer_board("ses-base-a")
    ses_path = str(tmp_path / "exact.ses")
    export_ses(ses_path, board, _exact_via_result(), include_fixed=False)
    with open(ses_path, "r", encoding="utf-8") as fh:
        text = fh.read()

    # exact padstack names: base + span + ring*1000 + drill*1000
    assert "(padstack via0_l0_2_d12120_h5120" in text
    assert "(padstack via0_l0_3_d16000_h12010" in text
    # the legacy (max-diameter, span-only) names must be gone
    assert "(padstack via0_l0_2\n" not in text
    assert "(padstack via0_l0_3\n" not in text

    # micro padstack: circles only on its own span (Top..Inner2), own diameter
    block = text.split("(padstack via0_l0_2_d12120_h5120", 1)[1]
    block = block[:block.index("\n      )")]  # cut at the padstack block close
    assert "(circle TopLayer 12120 0 0)" in block
    assert "(circle Inner1 12120 0 0)" in block
    assert "(circle Inner2 12120 0 0)" in block
    assert "BottomLayer" not in block and "16000" not in block
    # default padstack: through span, its own 16.0 ring (no max-merge with 12.12)
    block = text.split("(padstack via0_l0_3_d16000_h12010", 1)[1]
    block = block[:block.index("\n      )")]
    assert "(circle BottomLayer 16000 0 0)" in block
    assert "(circle TopLayer 16000 0 0)" in block
    assert "12120" not in block

    # via lines reference the exact padstack names
    assert "(via via0_l0_2_d12120_h5120 300000 200000" in text
    assert "(via via0_l0_3_d16000_h12010 240000 160000" in text

    # the rest of the SES structure is unchanged (library/network/resolution)
    assert text.count("(circle ") == 7  # 3 + 4 shapes, one diameter each
    assert "    (library_out \n" in text and "    (network_out \n" in text
    assert "(resolution mil 1000)" in text


def test_exact_via_roundtrip_fields(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", "1")
    board = _four_layer_board("ses-base-a")
    original = _exact_via_result()
    ses_path = str(tmp_path / "exact_rt.ses")
    export_ses(ses_path, board, original, include_fixed=False)
    loaded, warnings = load_ses(ses_path, board)
    assert warnings == []
    assert len(loaded.vias) == 2

    for orig, got in zip(original.vias, loaded.vias):
        assert got.net == orig.net
        assert got.diameter == orig.diameter  # exact float equality
        assert got.drill == orig.drill        # 5.12 and 12.01 survive the round trip
        assert (got.start_layer, got.end_layer) == (orig.start_layer, orig.end_layer)
        assert got.padstack == orig.padstack == "via0"
        assert got.x == pytest.approx(orig.x, abs=1e-9)
        assert got.y == pytest.approx(orig.y, abs=1e-9)
    assert loaded.vias[0].drill == 5.12
    assert loaded.vias[1].drill == 12.01


def test_exact_via_single_group_micro_via_still_gets_suffix(monkeypatch, tmp_path):
    """Only ONE group for the base name: exact mode must still suffix the name,
    otherwise reload would silently fall back to the default drill."""
    monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", "1")
    board = _four_layer_board("ses-single-micro")
    original = RouteResult(
        board_name="ses-single-micro",
        vias=[ViaInst(net="VA", x=300.0, y=200.0, diameter=12.12, drill=5.12,
                      start_layer=0, end_layer=2, padstack="via0")],
    )
    ses_path = str(tmp_path / "single_micro.ses")
    export_ses(ses_path, board, original, include_fixed=False)
    with open(ses_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    assert "(padstack via0_l0_2_d12120_h5120" in text
    assert "(padstack via0\n" not in text  # bare legacy name must not appear

    loaded, warnings = load_ses(ses_path, board)
    assert warnings == []
    assert len(loaded.vias) == 1
    v = loaded.vias[0]
    assert (v.diameter, v.drill) == (12.12, 5.12)
    assert (v.start_layer, v.end_layer) == (0, 2)
    assert v.padstack == "via0"


def test_exact_via_single_group_default_drill_via_still_gets_suffix(monkeypatch, tmp_path):
    """A lone plain via in exact mode: suffixed name, drill reloads to the
    board default it was exported with."""
    monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", "1")
    board = _four_layer_board("ses-single-default")
    original = RouteResult(
        board_name="ses-single-default",
        vias=[ViaInst(net="VA", x=120.0, y=90.0, diameter=16.0,
                      drill=board.rules.via_drill_default,
                      start_layer=0, end_layer=3, padstack="via0")],
    )
    ses_path = str(tmp_path / "single_default.ses")
    export_ses(ses_path, board, original, include_fixed=False)
    with open(ses_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    assert "(padstack via0_l0_3_d16000_h12010" in text
    assert "(padstack via0\n" not in text

    loaded, warnings = load_ses(ses_path, board)
    assert warnings == []
    assert len(loaded.vias) == 1
    v = loaded.vias[0]
    assert v.drill == board.rules.via_drill_default == 12.01
    assert v.diameter == 16.0
    assert (v.start_layer, v.end_layer) == (0, 3)
    assert v.padstack == "via0"


# ---------------------------------------------------------------------------
# OFF path: byte-identical export + unchanged load vs the pre-change build
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tag,reference", [("a", BASE_A), ("b", BASE_B), ("c", BASE_C)])
def test_export_off_matches_pre_change_reference_bytes(
    monkeypatch, tmp_path, tag, reference
):
    monkeypatch.delenv("GPUROUTER_SES_EXACT_VIA", raising=False)
    if tag == "a":
        board, result = _four_layer_board("ses-base-a"), _exact_via_result()
    elif tag == "b":
        board, result = _single_via_board_and_result()
    else:
        board, result = _no_via_board_and_result()
    ses_path = str(tmp_path / ("off_" + tag + ".ses"))
    export_ses(ses_path, board, result, include_fixed=False)
    with open(ses_path, "rb") as fh:
        assert fh.read() == reference.encode("utf-8")


@pytest.mark.parametrize("env_val", ["0", "1"])
def test_load_of_off_reference_ses_is_unchanged(monkeypatch, tmp_path, env_val):
    """load_ses of a legacy (pre-switch) SES must not change, switch on or off.

    The expected rows were captured from the unmodified implementation; note the
    historical 12.120000000000001 (circle*0.001) artifact is still there.
    """
    monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", env_val)
    board = _four_layer_board("ses-base-a")
    ses_path = str(tmp_path / "base_a.ses")
    with open(ses_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(BASE_A)
    loaded, warnings = load_ses(ses_path, board)
    assert warnings == []
    assert [
        (v.net, round(v.x, 9), round(v.y, 9), v.diameter, v.drill,
         v.start_layer, v.end_layer, v.padstack)
        for v in loaded.vias
    ] == [
        ("VA", 300.0, 200.0, 12.120000000000001, 12.01, 0, 2, "via0"),
        ("VA", 240.0, 160.0, 16.0, 12.01, 0, 3, "via0"),
    ]
    assert [
        (t.net, t.layer, tuple((round(x, 9), round(y, 9)) for x, y in t.pts), t.width)
        for t in loaded.tracks
    ] == [
        ("VA", 0, ((100.0, 100.0), (200.0, 140.0), (260.0, 180.0)), 10.0),
        ("VB", 1, ((150.0, 215.0), (450.0, 215.0)), 5.12),
    ]


def test_load_plain_padstack_names_keep_legacy_behaviour(monkeypatch, tmp_path):
    """Padstack names without the ``_d.._h..`` suffix keep the circle/default
    path even when the switch is ON."""
    monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", "1")
    board = _four_layer_board("legacy-board")
    ses_path = str(tmp_path / "legacy.ses")
    with open(ses_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(
            "(session legacy-board\n"
            "  (base_design legacy-board)\n"
            "  (placement\n"
            "    (resolution mil 1000)\n"
            "  )\n"
            "  (was_is\n"
            "  )\n"
            "  (routes \n"
            "    (resolution mil 1000)\n"
            "    (parser\n"
            "      (host_cad \"X\")\n"
            "      (host_version \"0\")\n"
            "    )\n"
            "    (library_out \n"
            "      (padstack via9\n"
            "        (shape\n"
            "          (circle TopLayer 18000 0 0)\n"
            "        )\n"
            "        (shape\n"
            "          (circle BottomLayer 18000 0 0)\n"
            "        )\n"
            "      )\n"
            "      (padstack via7_l1_2\n"
            "        (shape\n"
            "          (circle Inner1 14000 0 0)\n"
            "        )\n"
            "        (shape\n"
            "          (circle Inner2 15000 0 0)\n"
            "        )\n"
            "      )\n"
            "    )\n"
            "    (network_out \n"
            "      (net VA\n"
            "        (via via9 50000 60000\n"
            "        )\n"
            "        (via via7_l1_2 80000 90000\n"
            "        )\n"
            "      )\n"
            "    )\n"
            "  )\n"
            ")\n"
        )
    loaded, warnings = load_ses(ses_path, board)
    assert warnings == []
    by_ps = {v.padstack: v for v in loaded.vias}
    # plain name: diameter from circle, drill from board default, span fallback
    v9 = by_ps["via9"]
    assert v9.diameter == 18000 * (1.0 / 1000.0)
    assert v9.drill == board.rules.via_drill_default
    assert (v9.start_layer, v9.end_layer) == (0, board.num_layers - 1)
    # legacy span-only suffix: max circle diameter, span from shapes, default drill
    v7 = by_ps["via7"]
    assert v7.diameter == 15000 * (1.0 / 1000.0)
    assert v7.drill == board.rules.via_drill_default
    assert (v7.start_layer, v7.end_layer) == (1, 2)


def test_load_exact_suffix_is_independent_of_the_switch(monkeypatch, tmp_path):
    """A gauge reading an exact-via SES must get the true drill without setting
    the switch: parse the suffix with GPUROUTER_SES_EXACT_VIA unset."""
    monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", "1")
    board = _four_layer_board("ses-base-a")
    ses_path = str(tmp_path / "exact_off_read.ses")
    export_ses(ses_path, board, _exact_via_result(), include_fixed=False)
    monkeypatch.delenv("GPUROUTER_SES_EXACT_VIA", raising=False)
    loaded, warnings = load_ses(ses_path, board)
    assert warnings == []
    assert sorted((v.diameter, v.drill, v.start_layer, v.end_layer, v.padstack)
                  for v in loaded.vias) == [
        (12.12, 5.12, 0, 2, "via0"),
        (16.0, 12.01, 0, 3, "via0"),
    ]


# ---------------------------------------------------------------------------
# end-to-end: export -> load -> check_board_drc (locked module, called only)
# ---------------------------------------------------------------------------
def _hole_to_track_count(rep):
    return sum(1 for v in rep.violations
               if v.category == "Clearance Error" and v.sub_type == "Hole to Track")


@pytest.mark.parametrize("exact", [False, True])
def test_end_to_end_bga_micro_via_drill_drc(monkeypatch, tmp_path, exact):
    if exact:
        monkeypatch.setenv("GPUROUTER_SES_EXACT_VIA", "1")
    else:
        monkeypatch.delenv("GPUROUTER_SES_EXACT_VIA", raising=False)
    board = _bga_micro_board()
    result = _bga_micro_result()
    ses_path = str(tmp_path / ("e2e_" + ("on" if exact else "off") + ".ses"))
    export_ses(ses_path, board, result, include_fixed=False)
    loaded, warnings = load_ses(ses_path, board)
    assert warnings == []

    from gpurouter.drc.exact_drc import check_board_drc
    rep = check_board_drc(board, loaded, include_fixed=False)
    if exact:
        # true 5.12 drill survives: no Hole to Track anywhere, board fully clean
        assert _hole_to_track_count(rep) == 0
        assert rep.total == 0
    else:
        # drill silently falls back to via_drill_default (12.01): the hole now
        # bites both inner-layer traces -> 2 Hole to Track clearance errors
        assert _hole_to_track_count(rep) == 2
        assert rep.counts.get("Connection Error", 0) == 0  # board itself is clean
        assert rep.counts.get("Clearance Error") == 2


# ---------------------------------------------------------------------------
# env_preflight registration
# ---------------------------------------------------------------------------
class _EnvOnlyProbe:
    """Minimal probe: check_guard_defaults only reads ``env()``."""

    def __init__(self, env):
        self._env = env

    def env(self):
        return dict(self._env)


def test_env_preflight_knows_ses_exact_via():
    assert "GPUROUTER_SES_EXACT_VIA" in env_preflight.GUARD_ENV_KEYS

    unset = env_preflight.check_guard_defaults(_EnvOnlyProbe({}))
    assert unset.status == env_preflight.OK
    assert "GPUROUTER_SES_EXACT_VIA" in unset.evidence["env_snapshot"]

    off = env_preflight.check_guard_defaults(
        _EnvOnlyProbe({"GPUROUTER_SES_EXACT_VIA": "0"}))
    assert off.status == env_preflight.OK

    # the opt-in switch is an export-format toggle: turning it on is not a
    # guard violation (same treatment as GPUROUTER_TRUE_WIDTH et al.)
    on = env_preflight.check_guard_defaults(
        _EnvOnlyProbe({"GPUROUTER_SES_EXACT_VIA": "1"}))
    assert on.status == env_preflight.OK


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
