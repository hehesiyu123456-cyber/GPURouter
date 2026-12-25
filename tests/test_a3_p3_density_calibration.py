"""A2/A3 · P3 ROI threshold calibration on real offline boards (CPU, read-only).

This closes the one remaining A2 prerequisite that synthetic fixtures cannot:
``ROI_MIN_SIDE_FACTOR=2.0`` / ``ROI_MIN_OBSTACLE_COVERAGE=0.25`` and the 30%
area gate are calibrated against >=3 boards of genuinely different density,
loaded from the self-contained ``benchmarks/data`` dumps via the production
loader.  M4 additionally uses its archived routed SES so a real routed-copper
changed set is tested, not just pad geometry.

Safety boundaries (unchanged):
  - No production call site, gate default, threshold or referee is modified.
  - The locked board JSONs are read only; SHA-256 is asserted against the
    registered input manifest so calibration data cannot silently change.
  - All projections are explicit-only; defaults stay OFF.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from gpurouter.core.ir import BoardIR, RouteResult  # noqa: E402
from gpurouter.engine import _drc_local as local  # noqa: E402
from gpurouter.io.easyeda_io import load_easyeda_json  # noqa: E402
from gpurouter.io.ses_io import load_ses  # noqa: E402

DATA = Path(_PKG) / "benchmarks" / "data"
MANIFEST = DATA / "input_manifest.json"
SES_M4 = Path(_PKG) / "benchmarks" / "out" / "M4_smoothed.ses"

BOARDS: Dict[str, str] = {
    "M1": "m1_taishan_palm_board.json",
    "M2": "m2_cyberduck_board.json",
    "M3": "m3_rk3566_nas_board.json",
    "M4": "m4_taishan_rk3566_board.json",
}


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _assert_input_sha(tag: str, fname: str) -> None:
    entry = _manifest()["boards"][tag]
    assert entry["files"][fname]["sha256"] == \
        hashlib.sha256((DATA / fname).read_bytes()).hexdigest(), \
        f"{tag} board JSON changed; calibration evidence is no longer valid"


def _load(tag: str, fname: str) -> BoardIR:
    _assert_input_sha(tag, fname)
    return load_easyeda_json(str(DATA / fname), keep_locked_copper=True)


def _pad(board: BoardIR) -> float:
    return local.ROI_MARGIN_FACTOR * local._max_required_clearance(board.rules)


def _gate(board: BoardIR, result: RouteResult, geoms: list, padding: float) -> dict:
    bounds = local._roi_bounds_from_geometry(geoms, padding)
    assert bounds is not None
    ratio = local._roi_area_ratio(bounds, board)
    small = local._small_roi_reason(bounds, board, result, padding)
    reason = "roi_area_gate" if ratio > local.ROI_AREA_LIMIT_RATIO else small
    return {
        "bounds": bounds,
        "area_ratio": ratio,
        "side_factor": min(bounds[2] - bounds[0], bounds[3] - bounds[1]) / padding,
        "small_reason": small,
        "reason": reason,
        "use_roi": reason is None,
    }


def _net_pad_geoms(board: BoardIR) -> List[Any]:
    ids = {pid for pids in board.nets.values() for pid in pids}
    return [board.pads[i].shape_geom for i in sorted(ids)]


# ---------------------------------------------------------------------------
# 1. ≥3 density boards: default thresholds keep a real local ROI usable and
#    reject a whole-board "changed" set via the 30% area gate.
# ---------------------------------------------------------------------------

def test_default_thresholds_are_the_calibrated_values() -> None:
    """No env override in the test process: read the shipped defaults."""
    assert local.roi_min_side_factor() == local.ROI_MIN_SIDE_FACTOR_DEFAULT == 2.0
    assert local.roi_min_obstacle_coverage() == local.ROI_MIN_OBSTACLE_COVERAGE_DEFAULT == 0.25
    assert local.ROI_AREA_LIMIT_RATIO == 0.30
    assert local.ROI_MARGIN_FACTOR == 4.0


@pytest.mark.parametrize("tag,fname", list(BOARDS.items()))
def test_real_board_small_roi_passes_default_gates(tag: str, fname: str) -> None:
    """A single real net pad yields a legal small ROI on every density board."""
    board = _load(tag, fname)
    result = RouteResult(board.name)
    pad = _pad(board)
    geoms = [_net_pad_geoms(board)[0]]
    decision = _gate(board, result, geoms, pad)
    assert decision["use_roi"], (tag, decision)
    assert decision["area_ratio"] <= local.ROI_AREA_LIMIT_RATIO
    assert decision["side_factor"] >= local.roi_min_side_factor()
    assert decision["small_reason"] is None


@pytest.mark.parametrize("tag,fname", list(BOARDS.items()))
def test_real_board_whole_board_change_set_hits_area_gate(tag: str, fname: str) -> None:
    """If all net pads changed, the ROI covers most of the board -> P1 fallback."""
    board = _load(tag, fname)
    result = RouteResult(board.name)
    decision = _gate(board, result, _net_pad_geoms(board), _pad(board))
    assert decision["reason"] == "roi_area_gate"
    assert decision["area_ratio"] > local.ROI_AREA_LIMIT_RATIO
    assert decision["use_roi"] is False


def test_four_boards_span_distinct_densities() -> None:
    """Calibration must cover genuinely different pad densities (not clones)."""
    densities = []
    for tag, fname in BOARDS.items():
        board = _load(tag, fname)
        area = board.outline.area
        assert area > 0
        densities.append((tag, len(board.pads) / area * 1e6))
    # Four distinct board families; require >=2 orders-free distinct density
    # bands and a >4x spread so ">=3 densities" is meaningful.
    values = [d for _, d in densities]
    assert max(values) / min(values) > 4.0, densities
    # M2 sparse (~24/1e6 mil2) vs M4 dense (~485/1e6 mil2)
    by_tag = dict(densities)
    assert by_tag["M2"] < 50.0 and by_tag["M4"] > 200.0


# ---------------------------------------------------------------------------
# 2. Real routed-copper calibration: M4 archived SES.
# ---------------------------------------------------------------------------

def test_m4_real_ses_single_changed_primitive_uses_roi() -> None:
    board = _load("M4", BOARDS["M4"])
    result, warnings = load_ses(str(SES_M4), board)
    assert not warnings, warnings
    assert result.tracks and result.vias
    pad = _pad(board)
    d_track = _gate(board, result, [result.tracks[0].to_geom()], pad)
    d_via = _gate(board, result, [result.vias[0].copper_geom()], pad)
    assert d_track["use_roi"] and d_via["use_roi"], (d_track, d_via)
    assert d_track["area_ratio"] < local.ROI_AREA_LIMIT_RATIO


def test_m4_real_ses_all_routed_tracks_hit_area_gate() -> None:
    """A board-wide dirty set is rejected, not silently accepted."""
    board = _load("M4", BOARDS["M4"])
    result, _ = load_ses(str(SES_M4), board)
    decision = _gate(board, result, [t.to_geom() for t in result.tracks], _pad(board))
    assert decision["reason"] == "roi_area_gate"
    assert decision["use_roi"] is False
