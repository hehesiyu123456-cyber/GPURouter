"""S5 Task C · conservative ExactDRC intermediate-result reuse guard (CPU-only).

The reuse guard must never weaken the red lines: a cached report is accepted
only for byte-for-byte identical board+rules geometry, identical routed copper
and identical referee parameters. Any stale input forces a fresh judgement.
"""
from __future__ import annotations

import os
import sys

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, RouteResult, TrackSeg, ViaInst,
    build_standard_stackup,
)
from gpurouter.engine._drc_reuse import (  # noqa: E402
    compute_reuse_key, mark_reusable, params_fingerprint, reusable_report,
)


def _board() -> BoardIR:
    return BoardIR(
        name="s5c_reuse_test",
        outline=Polygon([(0, 0), (1600, 0), (1600, 1200), (0, 1200)]),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(),
    )


def _result() -> RouteResult:
    return RouteResult(
        "s5c_reuse_test",
        tracks=[TrackSeg("N1", 0, ((100, 500), (900, 500)), 10.0)],
        vias=[ViaInst("N1", 500, 500, 24.0, 12.0, 0, 1)],
        unrouted_pairs=[("N1", 1, 2)],
    )


def test_unmarked_report_is_never_reused() -> None:
    class Rep:
        pass

    rep = Rep()
    assert reusable_report(_board(), _result(), rep) is None


def test_marked_report_is_reused_on_identical_geometry() -> None:
    b, r = _board(), _result()

    class Rep:
        pass

    rep = mark_reusable(Rep(), b, r)
    assert reusable_report(b, _result(), rep) is rep


def test_track_geometry_change_invalidates_cache() -> None:
    b, r = _board(), _result()

    class Rep:
        pass

    rep = mark_reusable(Rep(), b, r)
    changed = _result()
    changed.tracks[0] = TrackSeg("N1", 0, ((100, 500), (901, 500)), 10.0)
    assert reusable_report(b, changed, rep) is None


def test_via_change_invalidates_cache() -> None:
    b, r = _board(), _result()

    class Rep:
        pass

    rep = mark_reusable(Rep(), b, r)
    changed = _result()
    changed.vias[0] = ViaInst("N1", 501, 500, 24.0, 12.0, 0, 1)
    assert reusable_report(b, changed, rep) is None


def test_rule_change_invalidates_cache() -> None:
    b, r = _board(), _result()

    class Rep:
        pass

    rep = mark_reusable(Rep(), b, r)
    b2 = _board()
    b2.rules.clearance_track_track += 1.0
    assert reusable_report(b2, _result(), rep) is None


def test_net_table_change_invalidates_cache() -> None:
    """Changing board.nets (which drives Unconnected Pin) must miss the cache."""
    b, r = _board(), _result()

    class Rep:
        pass

    rep = mark_reusable(Rep(), b, r)
    b2 = _board()
    b2.nets = {"N1": [0, 1, 2]}
    assert reusable_report(b2, _result(), rep) is None


def test_layer_index_change_changes_fingerprint_and_invalidates_cache() -> None:
    """A3: LayerSpec.index is in board-v2; changing it changes the key/misses."""
    from gpurouter.core.ir import LayerSpec
    from gpurouter.engine._drc_reuse import board_fingerprint

    b, r = _board(), _result()

    class Rep:
        pass

    rep = mark_reusable(Rep(), b, r)
    b2 = _board()
    orig = b2.layers[0]
    b2.layers = [LayerSpec(orig.index + 1, orig.name, orig.easyeda_id,
                           orig.kind, orig.copper_oz, orig.dielectric_mil, orig.er),
                 b2.layers[1]]
    assert board_fingerprint(b2) != board_fingerprint(b)
    assert reusable_report(b2, _result(), rep) is None


def test_layer_easyeda_id_change_changes_fingerprint_and_invalidates_cache() -> None:
    """A3: LayerSpec.easyeda_id is in board-v2; changing it changes the key/misses."""
    from gpurouter.core.ir import LayerSpec
    from gpurouter.engine._drc_reuse import board_fingerprint

    b, r = _board(), _result()

    class Rep:
        pass

    rep = mark_reusable(Rep(), b, r)
    b2 = _board()
    orig = b2.layers[0]
    b2.layers = [LayerSpec(orig.index, orig.name, orig.easyeda_id + 1,
                           orig.kind, orig.copper_oz, orig.dielectric_mil, orig.er),
                 b2.layers[1]]
    assert board_fingerprint(b2) != board_fingerprint(b)
    assert reusable_report(b2, _result(), rep) is None


def test_layer_definition_change_invalidates_cache() -> None:
    """Any layer-spec field that can affect the referee must miss the cache."""
    from gpurouter.core.ir import LayerSpec

    b, r = _board(), _result()

    class Rep:
        pass

    rep = mark_reusable(Rep(), b, r)
    for change in (
        lambda layer: LayerSpec(layer.index, "Inner9", layer.easyeda_id,
                                layer.kind, layer.copper_oz, layer.dielectric_mil, layer.er),
        lambda layer: LayerSpec(layer.index, layer.name, layer.easyeda_id,
                                "plane", layer.copper_oz, layer.dielectric_mil, layer.er),
        lambda layer: LayerSpec(layer.index, layer.name, layer.easyeda_id,
                                layer.kind, layer.copper_oz + 1.0, layer.dielectric_mil, layer.er),
        lambda layer: LayerSpec(layer.index, layer.name, layer.easyeda_id,
                                layer.kind, layer.copper_oz, layer.dielectric_mil + 1.0, layer.er),
        lambda layer: LayerSpec(layer.index, layer.name, layer.easyeda_id,
                                layer.kind, layer.copper_oz, layer.dielectric_mil, layer.er + 1.0),
    ):
        b2 = _board()
        b2.layers = [change(b2.layers[0]), b2.layers[1]]
        assert reusable_report(b2, _result(), rep) is None, "layer change reused stale report"


def test_unrouted_change_invalidates_cache() -> None:
    b, r = _board(), _result()

    class Rep:
        pass

    rep = mark_reusable(Rep(), b, r)
    changed = _result()
    changed.unrouted_pairs = []
    assert reusable_report(b, changed, rep) is None


def test_parameter_change_invalidates_cache() -> None:
    assert params_fingerprint({"include_fixed": True, "include_same_footprint": False,
                               "touch_tol_mil": 0.05, "clearance_eps_mil": 0.08}) == params_fingerprint()
    assert params_fingerprint({"include_fixed": False, "include_same_footprint": False,
                               "touch_tol_mil": 0.05, "clearance_eps_mil": 0.08}) != params_fingerprint()


def test_mark_reusable_logs_explicit_fallback_on_failure(caplog) -> None:
    """A marking failure must be logged and leave the report un-reusable."""
    from unittest.mock import patch

    class Rep:
        pass

    rep = Rep()
    with patch("gpurouter.engine._drc_reuse.compute_reuse_key",
               side_effect=RuntimeError("boom")):
        with caplog.at_level("WARNING", logger="gpurouter.engine._drc_reuse"):
            assert mark_reusable(rep, _board(), _result()) is rep
    assert "falling back to fresh adjudication" in caplog.text
    assert "boom" in caplog.text
    assert reusable_report(_board(), _result(), rep) is None


def test_key_covers_board_and_geometry_and_params() -> None:
    b, r = _board(), _result()
    key = compute_reuse_key(b, r)
    assert compute_reuse_key(b, r) == key
    assert compute_reuse_key(_board(), r) == key
    assert compute_reuse_key(b, _result()) == key
    assert compute_reuse_key(b, r, {"include_fixed": False}) != key


def test_smooth_route_reuses_marked_baseline() -> None:
    """A valid pipeline baseline removes the `smooth_route before` DRC call."""
    from unittest.mock import patch

    from gpurouter.engine import post_smooth as ps
    from gpurouter.engine.post_smooth import SmoothConfig, smooth_route

    # Minimal board with two pads on one net and a stale stamp-shaped track.
    from shapely.geometry import Point

    from gpurouter.core.ir import Pad
    b = _board()
    b.pads = [
        Pad(0, "U1.1", "U1", "1", "N1", 100, 500, (0,), Point(100, 500).buffer(18.0)),
        Pad(1, "U1.2", "U1", "2", "N1", 900, 500, (0,), Point(900, 500).buffer(18.0)),
    ]
    b.nets = {"N1": [0, 1]}
    r = RouteResult(b.name, tracks=[
        TrackSeg("N1", 0, ((100, 500), (100, 600), (300, 600), (300, 500), (900, 500)), 10.0),
    ])
    base = ps.check_board_drc(b, r)
    mark_reusable(base, b, r)

    calls = {"n": 0}
    real = ps.check_board_drc

    def counting(board, result=None, **kwargs):
        calls["n"] += 1
        return real(board, result, **kwargs)

    with patch.object(ps, "check_board_drc", counting):
        out, rep = smooth_route(b, r, cfg=SmoothConfig(verify_exact_drc=True),
                                baseline_drc=base)
    # before is reused; only the after adjudication must run.
    assert calls["n"] == 1
    assert rep.applied is True
    assert rep.reverted is False
