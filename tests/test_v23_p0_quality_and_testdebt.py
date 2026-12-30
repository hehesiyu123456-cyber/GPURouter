"""v2.3 P0 quality & test-debt regression suite (items 2–5, pure CPU).

Covers:
* item 2 — adaptive_width / apply_ipc_widths fine-pitch escape-channel split
  (T6 132->128 regression: unwidened signal nets stay out of ``net_width_mil``
  on dense boards while widened power rails keep their IPC width).
* item 3 — ``report_export._extract_metrics`` list/int layer safety and
  ``sidebar_app`` 8765 port alignment with r4 runtime behaviour.
* item 4 — no hardcoded private ``E:/gpurouter/01-核心引擎源码_gpurouter``
  path in tests (``test_framework_c0.py`` untouched); external private assets
  are skipped explicitly when missing.
* item 5 — ``AUTO_VRAM_GUARD`` 8 GB RTX 3070 <= 6.0 GB cap and 8-heading
  ROI 512 MiB budget / automatic isotropic fallback.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpurouter.core.constraints import ConstraintsSet, _fine_pitch_escape_board  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, build_standard_stackup,
)
from gpurouter.engine import v22_dir_wavefront as dw  # noqa: E402
from gpurouter.gpu import vram_arena as va  # noqa: E402
from gpurouter.report_export import _extract_metrics  # noqa: E402
from gpurouter.sidebar_app import build_arg_parser  # noqa: E402


def _board(pitch: float = 25.6, width_default: float = 10.05,
           clearance: float = 6.03) -> BoardIR:
    """T6-shaped 6L board with a dense 25.6 mil pad cluster + power/signal nets."""
    b = BoardIR(
        name="p0_escape_t6_like",
        outline=box(0.0, 0.0, 1200.0, 1200.0),
        layers=build_standard_stackup(6),
        rules=GlobalDesignRules(
            track_width_default=width_default,
            track_width_min=5.0,
            power_width_default=20.0,
            clearance_track_track=clearance,
            clearance_pad_track=clearance,
        ),
    )
    pid = 0
    # Dense fine-pitch cluster: three pads within 2*(width+clearance) trigger
    # the escape-channel split.
    for net, x, y in (
        ("-12V_A", 100.0, 100.0),
        ("SIG_CLUSTER_1", 100.0 + pitch, 100.0),
        ("SIG_CLUSTER_2", 100.0 + 2 * pitch, 100.0),
    ):
        b.pads.append(Pad(pid, f"U1.{pid}", "U1", str(pid + 1), net, x, y,
                          (0,), box(x - 8, y - 8, x + 8, y + 8)))
        b.nets.setdefault(net, []).append(pid)
        pid += 1
    for net, x, y in (("-12V_A", 400.0, 100.0),
                      ("SIG_A", 100.0, 400.0), ("SIG_A", 400.0, 400.0),
                      ("VCC_5V", 100.0, 600.0), ("VCC_5V", 400.0, 600.0)):
        b.pads.append(Pad(pid, f"U2.{pid}", "U2", str(pid + 1), net, x, y,
                          (0,), box(x - 8, y - 8, x + 8, y + 8)))
        b.nets.setdefault(net, []).append(pid)
        pid += 1
    return b


# ---------------------------------------------------------------------------
# item 2 — adaptive_width escape-channel split
# ---------------------------------------------------------------------------

def test_fine_pitch_escape_predicate_is_geometry_only() -> None:
    assert _fine_pitch_escape_board(_board(pitch=25.6)) is True
    assert _fine_pitch_escape_board(_board(pitch=120.0)) is False


def test_dense_board_keeps_unwidened_signals_out_of_net_width_mil() -> None:
    b = _board(pitch=25.6)
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    rep = cs.apply_ipc_widths(b)
    assert rep["fine_pitch_escape_split"] is True
    # Power rails still get their IPC widening; unwidened signals stay at the
    # fine-pitch escape width (absent from net_width_mil -> 5.8 mil skeleton).
    assert cs.net_width_mil.get("-12V_A", 0.0) > b.rules.power_width_default
    assert cs.net_width_mil.get("VCC_5V", 0.0) > b.rules.power_width_default
    assert "SIG_A" not in cs.net_width_mil
    assert "SIG_CLUSTER_1" not in cs.net_width_mil
    assert "SIG_CLUSTER_2" not in cs.net_width_mil


def test_non_dense_board_keeps_legacy_all_nets_width_map() -> None:
    b = _board(pitch=120.0)
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    rep = cs.apply_ipc_widths(b)
    assert rep["fine_pitch_escape_split"] is False
    assert "SIG_A" in cs.net_width_mil
    assert "-12V_A" in cs.net_width_mil


def test_dense_board_honours_explicit_customer_widths() -> None:
    b = _board(pitch=25.6)
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    rep = cs.apply_ipc_widths(b, per_net_widths_mil={"SIG_A": 12.0})
    assert rep["explicit_overrides"] == 1
    assert cs.net_width_mil.get("SIG_A") == 12.0


# ---------------------------------------------------------------------------
# item 3 — report_export layers + sidebar 8765 port
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("meta,expected", [
    ({"layers": ["F.Cu", "B.Cu"]}, 2),
    ({"layers": 6}, 6),
    ({"layers": {"0": "F.Cu", "1": "B.Cu"}}, 2),
    ({"num_layers": 4, "layers": ["F.Cu", "B.Cu"]}, 4),
    ({"layers": None}, 0),
    ({"layers": "not-a-number"}, 0),
])
def test_report_export_layer_count_accepts_list_and_int(meta, expected) -> None:
    assert _extract_metrics({"board": meta}, "t")["layer_count"] == expected


def test_sidebar_app_port_aligned_with_r4_8765() -> None:
    assert build_arg_parser().parse_args([]).port == 8765
    assert ui_server_default_port() == 8765


def ui_server_default_port() -> int:
    from gpurouter import ui_server
    return ui_server.build_arg_parser().parse_args([]).port


# ---------------------------------------------------------------------------
# item 4 — test path hygiene
# ---------------------------------------------------------------------------

def test_tests_have_no_hardcoded_private_project_root() -> None:
    tests_dir = ROOT / "tests"
    forbidden = (
        "E:/gpurouter/" + "01-核心引擎源码_gpurouter",
        "E:\\gpurouter\\" + "01-核心引擎源码_gpurouter",
        "E:\\AI\\GPU启发式布线软件\\" + "01-核心引擎源码_gpurouter",
    )
    hits = [
        str(p.relative_to(ROOT))
        for p in sorted(tests_dir.glob("test_*.py"))
        if p.name not in ("test_framework_c0.py", "test_v23_p0_quality_and_testdebt.py")
        and any(tok in p.read_text(encoding="utf-8", errors="replace") for tok in forbidden)
    ]
    assert hits == []


# ---------------------------------------------------------------------------
# item 5 — AUTO_VRAM_GUARD 6.0 GB cap + 512 MiB 8-heading ROI fallback
# ---------------------------------------------------------------------------

class _FakeDevice:
    def __init__(self, free_bytes: int) -> None:
        self.mem_info = (free_bytes, free_bytes + 8 * 1024 ** 3)


class _FakeCupy:
    def __init__(self, free_bytes: int) -> None:
        self.cuda = type("cuda", (), {
            "Device": staticmethod(lambda: _FakeDevice(free_bytes)),
        })


def test_auto_vram_guard_cap_never_exceeds_6gb() -> None:
    assert va.AUTO_VRAM_GUARD_DEFAULT_GB == 6
    assert va.AUTO_VRAM_GUARD_MIN_GB == 1
    assert va.AUTO_VRAM_GUARD_MAX_GB == 124
    assert va.AUTO_VRAM_GUARD_CAP_GB == 6.0
    assert va.AUTO_VRAM_GUARD_MIN_CAP_MB == 1024
    assert va.AUTO_VRAM_GUARD_MAX_CAP_MB == 124 * 1024
    assert va.AUTO_VRAM_GUARD_DEFAULT_CAP_MB == 6144
    assert va.AUTO_VRAM_GUARD_CAP_MB == 6144
    assert va.clamp_vram_limit_gb(0) == 1
    assert va.clamp_vram_limit_gb(-5) == 1
    assert va.clamp_vram_limit_gb(200) == 124
    assert va.clamp_vram_limit_gb(24) == 24
    assert va.clamp_vram_limit_gb(None) == 6


def test_auto_vram_guard_arms_within_6gb_ceiling(monkeypatch) -> None:
    monkeypatch.delenv("GPUROUTER_AUTO_VRAM_GUARD", raising=False)
    monkeypatch.delenv("GPUROUTER_AUTO_VRAM_GUARD_CAP_MB", raising=False)
    monkeypatch.delenv("GPUROUTER_AUTO_VRAM_GUARD_CAP_GB", raising=False)
    monkeypatch.setattr(va, "AUTO_VRAM_GUARD", True)
    monkeypatch.setattr(va, "AUTO_VRAM_GUARD_FRACTION", 0.35)
    monkeypatch.setattr(va, "BATCH_CLONE_LIMIT", 0)
    monkeypatch.setattr(va, "DISTANCE_CAP_MB", 0)
    monkeypatch.setattr(va, "DILATE_CHUNK_BUDGET", 0)
    monkeypatch.setattr(va, "TRIM_ENABLED", False)
    state = va.maybe_arm_auto_guard(8, 6000, 6000, _FakeCupy(8 * 1024 ** 3))
    assert state["triggered"] is True
    assert state["user_override"] is False
    assert state["pool_cap_mb"] <= 6144
    assert 256 <= va.DISTANCE_CAP_MB <= 6144
    assert state["estimated_peak_bytes"] > 0


def test_auto_vram_guard_honours_lower_env_cap(monkeypatch) -> None:
    monkeypatch.setenv("GPUROUTER_AUTO_VRAM_GUARD_CAP_MB", "3072")
    monkeypatch.delenv("GPUROUTER_AUTO_VRAM_GUARD_CAP_GB", raising=False)
    import importlib
    reloaded = importlib.reload(va)
    try:
        assert reloaded.AUTO_VRAM_GUARD_CAP_MB == 3072
        monkeypatch.setattr(reloaded, "AUTO_VRAM_GUARD", True)
        monkeypatch.setattr(reloaded, "BATCH_CLONE_LIMIT", 0)
        monkeypatch.setattr(reloaded, "DISTANCE_CAP_MB", 0)
        monkeypatch.setattr(reloaded, "DILATE_CHUNK_BUDGET", 0)
        monkeypatch.setattr(reloaded, "TRIM_ENABLED", False)
        st = reloaded.maybe_arm_auto_guard(8, 6000, 6000,
                                           _FakeCupy(8 * 1024 ** 3))
        assert st["triggered"] is True
        assert st["user_override"] is True
        assert st["pool_cap_mb"] == 3072
        assert reloaded.DISTANCE_CAP_MB == 3072
    finally:
        monkeypatch.delenv("GPUROUTER_AUTO_VRAM_GUARD_CAP_MB", raising=False)
        importlib.reload(reloaded)


def test_8_heading_roi_budget_512mb_and_isotropic_fallback() -> None:
    assert dw.DIR_ROI_BUDGET_MB == 512
    assert dw.DIR_ROI_BUDGET_BYTES == 512 * 1024 * 1024
    assert dw.dir_roi_state_bytes(2, 100, 100, 4) == 2 * 9 * 100 * 100 * 4
    assert dw.dir_roi_within_budget(2, 100, 100, 4) is True
    # A 9-state buffer pair exceeding 512 MiB must fall back to isotropic.
    assert dw.dir_roi_within_budget(8, 10000, 10000, 4) is False
