"""Unit tests for v2.1 P0-3 Keep-Manual-Routes (人机协同锁线)
plus `_merge_chains` sub-1-mil hairline spike polish.

CPU-only unit tests (live RTX 3070 M1/M2 verification runs separately).
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import (  # noqa: E402
    BoardIR,
    GlobalDesignRules,
    Pad,
    RouteResult,
    TrackSeg,
    ViaInst,
    build_standard_stackup,
)
from gpurouter.drc.exact_drc import check_board_drc  # noqa: E402
from gpurouter.engine.manual_lock import (  # noqa: E402
    apply_manual_locks_to_board,
    compute_connected_pad_components,
    extract_manual_copper,
    is_pair_covered_by_manual,
    verify_manual_preserved,
)
from gpurouter.engine.post_smooth import _merge_chains  # noqa: E402
from gpurouter.io.ses_io import export_ses, load_ses  # noqa: E402


def _board() -> BoardIR:
    b = BoardIR(
        name="manual_lock_test",
        outline=Polygon([(0, 0), (1200, 0), (1200, 800), (0, 800)]),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(),
    )
    b.pads = [
        Pad(0, "U1.1", "U1", "1", "NET_A", 200, 400, (0,), Point(200, 400).buffer(16.0)),
        Pad(1, "U2.1", "U2", "1", "NET_A", 800, 400, (0,), Point(800, 400).buffer(16.0)),
        Pad(2, "U1.2", "U1", "2", "NET_B", 200, 200, (0,), Point(200, 200).buffer(16.0)),
        Pad(3, "U2.2", "U2", "2", "NET_B", 800, 200, (0,), Point(800, 200).buffer(16.0)),
    ]
    b.nets = {"NET_A": [0, 1], "NET_B": [2, 3]}
    return b


def test_extract_and_apply_manual_locks_from_snapshot_dict() -> None:
    b = _board()
    raw = {
        "locked_nets": ["NET_A"],
        "pre_routed_tracks": [
            {"net": "NET_A", "layer": 0, "startX": 200, "startY": 400, "endX": 800, "endY": 400, "lineWidth": 12.0}
        ],
        "pre_routed_vias": [
            {"net": "NET_A", "x": 500, "y": 400, "diameter": 24.0, "drill": 12.0}
        ],
    }
    tracks, vias, locked = extract_manual_copper(b, raw_data=raw)
    assert len(tracks) == 1
    assert len(vias) == 1
    assert "NET_A" in locked

    summary = apply_manual_locks_to_board(b, tracks=tracks, vias=vias, locked_nets=locked)
    assert summary.locked_track_count == 1
    assert summary.locked_via_count == 1
    assert "NET_A" in summary.fully_connected_nets
    assert summary.covered_pairs_count == 1

    comps = compute_connected_pad_components(b, b.fixed_tracks, b.fixed_vias)
    assert is_pair_covered_by_manual("NET_A", 0, 1, comps) is True
    assert is_pair_covered_by_manual("NET_B", 2, 3, comps) is False


def test_manual_tracks_preserved_byte_for_geometry_in_ses_roundtrip() -> None:
    b = _board()
    manual_t = [TrackSeg("NET_A", 0, ((200.0, 400.0), (800.0, 400.0)), 12.0, locked=True, source_tag="fixed")]
    manual_v = [ViaInst("NET_A", 500.0, 400.0, 24.02, 12.01, 0, 1, locked=True, source_tag="fixed")]
    apply_manual_locks_to_board(b, tracks=manual_t, vias=manual_v)

    auto_t = [TrackSeg("NET_B", 0, ((200.0, 200.0), (800.0, 200.0)), 10.0)]
    res = RouteResult(b.name, tracks=auto_t, vias=[])

    with tempfile.NamedTemporaryFile(suffix=".ses", delete=False) as tf:
        ses_path = tf.name
    try:
        export_ses(ses_path, b, res, include_fixed=True)
        loaded, warnings = load_ses(ses_path, b)
        assert not warnings
        ver = verify_manual_preserved(manual_t, manual_v, loaded)
        assert ver["ok"] is True, ver
        assert ver["tracks_preserved"] == 1
        assert ver["vias_preserved"] == 1

        drc = check_board_drc(b, loaded, include_fixed=False)
        assert drc.counts.get("Connection Error", 0) == 0
        assert drc.counts.get("Clearance Error", 0) == 0
        assert drc.counts.get("Edge Clearance", 0) == 0
    finally:
        os.unlink(ses_path)


def test_merge_chains_strips_sub_1mil_out_and_back_hairline_spike() -> None:
    # Two segments joined at (100, 100) containing a 0.6 mil out-and-back spike
    s1 = TrackSeg("SIG", 0, ((0.0, 100.0), (100.0, 100.0), (99.4, 100.2)), 6.0)
    s2 = TrackSeg("SIG", 0, ((99.4, 100.2), (100.0, 100.0), (200.0, 100.0)), 6.0)
    merged = _merge_chains([s1, s2])
    assert len(merged) == 1
    pts = merged[0].pts
    assert pts[0] == (0.0, 100.0)
    assert pts[-1] == (200.0, 100.0)
    # Every remaining segment must be 0° / 45° / 90°
    for a, b in zip(pts, pts[1:]):
        ang = math.degrees(math.atan2(abs(b[1] - a[1]), abs(b[0] - a[0])))
        assert min(abs(ang - 0.0), abs(ang - 45.0), abs(ang - 90.0)) < 1.0
