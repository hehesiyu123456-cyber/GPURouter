"""Wave 5 CPU regression tests: report_export layer count & manual-lock preservation."""
from __future__ import annotations

import os
import sys
import tempfile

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
from gpurouter.engine.manual_lock import apply_manual_locks_to_board, verify_manual_preserved  # noqa: E402
from gpurouter.io.ses_io import export_ses, load_ses  # noqa: E402
from gpurouter.report_export import _extract_metrics, build_delivery_report_contents  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402


def _board() -> BoardIR:
    b = BoardIR(
        name="wave5_manual_test",
        outline=Polygon([(0, 0), (1200, 0), (1200, 800), (0, 800)]),
        layers=build_standard_stackup(4),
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


def test_extract_metrics_handles_board_summary_layers_list() -> None:
    b = _board()
    report = {"board": b.summary_dict(), "job_id": "job-1"}
    assert isinstance(report["board"]["layers"], list)
    m = _extract_metrics(report, "")
    assert m["layer_count"] == 4
    assert m["board_name"] == "wave5_manual_test"

    # Scalar / legacy payloads stay compatible.
    assert _extract_metrics({"board": {"num_layers": 6}}, "")["layer_count"] == 6
    assert _extract_metrics({"board": {"layers": 2}}, "")["layer_count"] == 2
    assert _extract_metrics({"board": {"layers": ["F.Cu", "B.Cu"]}}, "")["layer_count"] == 2
    assert _extract_metrics({"board": {"layers": None}}, "")["layer_count"] == 0

    # Full report builder must not raise TypeError on real BoardIR.summary_dict().
    docs = build_delivery_report_contents(report)
    assert "wave5_manual_test" in docs["html"]
    assert "wave5_manual_test" in docs["markdown"]


def test_verify_manual_preserved_accepts_raw_result_with_board_fixed_tracks() -> None:
    b = _board()
    manual_t = [
        TrackSeg("NET_A", 0, ((200.0, 400.0), (500.0, 400.0)), 12.0, locked=True, source_tag="fixed"),
        TrackSeg("NET_A", 0, ((500.0, 400.0), (800.0, 400.0)), 12.0, locked=True, source_tag="fixed"),
    ]
    manual_v = [ViaInst("NET_A", 500.0, 400.0, 24.02, 12.01, 0, 1, locked=True, source_tag="fixed")]
    apply_manual_locks_to_board(b, tracks=manual_t, vias=manual_v)

    auto_t = [TrackSeg("NET_B", 0, ((200.0, 200.0), (800.0, 200.0)), 10.0)]
    res = RouteResult(b.name, tracks=auto_t, vias=[])

    # Raw engine result: fixed copper lives only on board.fixed_*, not result.tracks.
    ver_raw = verify_manual_preserved(b.fixed_tracks, b.fixed_vias, res, board=b)
    assert ver_raw["ok"] is True, ver_raw
    assert ver_raw["tracks_preserved"] == 2
    assert ver_raw["vias_preserved"] == 1

    # Production chain: export_ses(include_fixed=True) -> load_ses -> verify -> ExactDRC.
    with tempfile.NamedTemporaryFile(suffix=".ses", delete=False) as tf:
        ses_path = tf.name
    try:
        export_ses(ses_path, b, res, include_fixed=True)
        loaded, warnings = load_ses(ses_path, board=b)
        assert not warnings
        ver = verify_manual_preserved(b.fixed_tracks, b.fixed_vias, loaded)
        assert ver["ok"] is True, ver
        assert ver["tracks_preserved"] == 2
        assert ver["vias_preserved"] == 1
        drc = check_board_drc(b, loaded, include_fixed=False)
        assert drc.counts.get("Connection Error", 0) == 0
        assert drc.counts.get("Clearance Error", 0) == 0
        assert drc.counts.get("Edge Clearance", 0) == 0
        assert drc.sub_counts.get("Dangling Copper", 0) == 0
    finally:
        os.unlink(ses_path)
