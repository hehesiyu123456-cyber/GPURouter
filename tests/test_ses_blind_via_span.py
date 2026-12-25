"""Regression tests for span-exact SES padstacks and ViaInst span normalization.

A blind via with ``end_layer=2`` must still span only layers 0..2 after an
SES export/load round-trip.  Emitting shapes on every layer used to turn it
into a through via, inventing copper on inner layers that the in-process DRC
could never see.  ``end_layer=-1`` means "last layer" and must normalize to
``num_layers - 1`` for span predicates.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpurouter.core.ir import BoardIR, RouteResult, TrackSeg, ViaInst, build_standard_stackup
from gpurouter.io.ses_io import export_ses, load_ses


def _six_layer_board() -> BoardIR:
    board = BoardIR(name="blind-via-board")
    board.layers = build_standard_stackup(6)
    return board


def _blind_via(net: str, end_layer: int, padstack: str = "via0") -> ViaInst:
    return ViaInst(
        net=net,
        x=100.0,
        y=100.0,
        diameter=24.0,
        drill=12.0,
        start_layer=0,
        end_layer=end_layer,
        padstack=padstack,
    )


def _roundtrip(tmp_path, board: BoardIR, result: RouteResult):
    ses_path = str(tmp_path / "blind.ses")
    export_ses(ses_path, board, result, include_fixed=False)
    loaded, warnings = load_ses(ses_path, board)
    assert warnings == []
    return loaded


def test_blind_via_end_layer_2_roundtrip_preserves_span(tmp_path):
    board = _six_layer_board()
    original = _blind_via("netA", end_layer=2)
    loaded = _roundtrip(tmp_path, board, RouteResult(board_name=board.name, vias=[original]))

    assert len(loaded.vias) == 1
    via = loaded.vias[0]
    assert (via.start_layer, via.end_layer) == (0, 2)
    assert {layer for layer in range(board.num_layers) if via.spans_layer(layer)} == {0, 1, 2}


def test_blind_via_does_not_emit_copper_on_unreached_layers(tmp_path):
    board = _six_layer_board()
    original = _blind_via("netA", end_layer=2)
    ses_path = str(tmp_path / "blind_shapes.ses")
    export_ses(ses_path, board, RouteResult(board_name=board.name, vias=[original]), include_fixed=False)

    with open(ses_path, "r", encoding="utf-8") as fh:
        text = fh.read()
    assert "Inner3" not in text  # layers 3, 4 and BottomLayer must carry no via copper
    assert "Inner1" in text
    assert "Inner2" in text


def test_blind_and_through_vias_keep_distinct_spans(tmp_path):
    board = _six_layer_board()
    blind = _blind_via("netA", end_layer=2, padstack="via0")
    through = _blind_via("netB", end_layer=-1, padstack="via0")
    through.x = 300.0
    loaded = _roundtrip(
        tmp_path,
        board,
        RouteResult(board_name=board.name, vias=[blind, through]),
    )

    spans = sorted((v.start_layer, v.end_layer) for v in loaded.vias)
    assert spans == [(0, 2), (0, 5)]

    # The shared base padstack name must be recovered for both vias.
    assert {v.padstack for v in loaded.vias} == {"via0"}


def test_end_layer_minus_one_normalizes_to_last_layer():
    board = _six_layer_board()
    via = _blind_via("netA", end_layer=-1)

    assert via.normalized_span(board.num_layers) == (0, 5)

    spanned = [
        layer for layer in range(board.num_layers + 1)
        if via.spans_layer(layer, num_layers=board.num_layers)
    ]
    assert spanned == list(range(board.num_layers))
    assert not via.spans_layer(board.num_layers, num_layers=board.num_layers)

    # Legacy callers without a stackup keep the historical "upward" behavior.
    assert via.spans_layer(5)
    assert via.spans_layer(6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
