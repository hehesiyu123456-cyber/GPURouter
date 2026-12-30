"""Unit tests for scratch/v22/run_v22_validate.py (pure CPU, no routing).

The driver module is loaded by file path; importing it must not import
run_wave1b_matrix (and therefore must not chdir or touch gpurouter).
"""
from __future__ import annotations

import importlib.util
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "scratch" / "v22" / "run_v22_validate.py"


def _load():
    before_cwd = os.getcwd()
    spec = importlib.util.spec_from_file_location("run_v22_validate", str(DRIVER))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert os.getcwd() == before_cwd, "driver import must not chdir"
    return mod


@pytest.fixture(scope="module")
def drv():
    return _load()


# ---------------------------------------------------------------------------
# arm definitions
# ---------------------------------------------------------------------------

def test_core_arm_is_exactly_the_eight_product_switches(drv) -> None:
    keys = drv.ARM_DEFS["core"]["keys"]
    assert len(keys) == 8
    assert set(keys) == {
        "GPUROUTER_V22_OCTILINEAR_SMOOTH", "GPUROUTER_V22_FAST_LAYER_PEN",
        "GPUROUTER_V22_LAYER_ASSIGN", "GPUROUTER_V22_SPAN_VIA_COST",
        "GPUROUTER_V22_PWR_VIA_DISCIPLINE", "GPUROUTER_V22_VIA_COLLAPSE",
        "GPUROUTER_V22_FAST_POSTROUTE", "GPUROUTER_V22_ADAPTIVE_ROI"}
    # none of the switches outside the product set leak into core
    assert not (set(keys) & set(drv.EXTRA6))


def test_all_v22_env_names_carry_the_v22_prefix(drv) -> None:
    assert all(k.startswith("GPUROUTER_V22_") for k in drv.ALL_V22)
    for extra in ("GPUROUTER_V22_SPAN_ROI", "GPUROUTER_V22_HALO_CACHE",
                  "GPUROUTER_V22_DIR_WAVEFRONT", "GPUROUTER_V22_MULTISOURCE_NET",
                  "GPUROUTER_V22_PRESTAGE_DEADLINE", "GPUROUTER_V22_FAST_BATCH"):
        assert extra in drv.ALL_V22


def test_default_matrix_board_coverage(drv) -> None:
    d = drv.ARM_DEFS
    B3 = drv.BOARDS
    for arm in ("core", "core_no_flp", "core_halo", "core_span_roi",
                "core_span_roi_halo", "core_via06", "core_via22", "off"):
        assert d[arm]["boards"] == B3, arm
    assert d["core_dir"]["boards"] == ("M2",)
    assert d["core_prestage"]["boards"] == ("M10_AMP_4L_106net",)
    assert d["core_msn"]["boards"] == ("M2", "T6_SAC1_6L_30net")
    assert d["core_pour"]["boards"] == ("M2", "T6_SAC1_6L_30net")
    for arm in ("core_widen_power", "core_widen_signal", "core_widen_none"):
        assert d[arm]["boards"] == ("T6_SAC1_6L_30net",), arm
        assert arm.startswith("core_widen_")
    # expected byte-identical arms are marked
    assert d["core_no_flp"]["same_as_core"] and d["core_halo"]["same_as_core"]
    assert not d["core_span_roi"]["same_as_core"]
    # via-cost dials and pour/postrage overrides land in EngineConfig
    assert d["core_via06"]["cfg"] == {"via_cost_scale": 0.6}
    assert d["core_via22"]["cfg"] == {"via_cost_scale": 2.2}
    assert d["core_pour"]["cfg"] == {"ignore_pour_connectivity": True}
    # widen split goes into apply_ipc_widths, EngineConfig stays untouched
    assert d["core_widen_power"]["ipc"] == {"auto_widen_power": True,
                                            "auto_widen_signal": False}
    assert d["core_widen_none"]["cfg"] is None


# ---------------------------------------------------------------------------
# env order: switches strictly after the preset
# ---------------------------------------------------------------------------

def test_switches_set_after_preset(drv) -> None:
    events: list = []

    def fake_preset(name, *a, **k):
        assert name == "humanlike"
        left = [k2 for k2 in env if k2.startswith("GPUROUTER_V22_")]
        events.append(("preset", sorted(left)))  # what is set when preset runs

    env = {"GPUROUTER_V22_SPAN_ROI": "1",     # leftover from a previous arm
           "GPUROUTER_V22_FAST_LAYER_PEN": "1",
           "GPUROUTER_BACKEND": "cpu"}
    keys = drv.ARM_DEFS["core"]["keys"]
    drv.apply_arm_env(keys, fake_preset, env)
    # preset ran first and saw NO v2.2 switch set (all cleared beforehand)
    assert events == [("preset", [])]
    for k in keys:
        assert env[k] == "1"
    assert "GPUROUTER_V22_SPAN_ROI" not in env      # cleared, not in this arm
    assert env["GPUROUTER_BACKEND"] == "cpu"        # infra key untouched
    # off arm: preset sees nothing and nothing gets set
    events.clear()
    drv.apply_arm_env((), fake_preset, env)
    assert events == [("preset", [])]
    assert not [k for k in env if k.startswith("GPUROUTER_V22_")]


# ---------------------------------------------------------------------------
# results: append per arm, resume skips finished arms
# ---------------------------------------------------------------------------

def _valid_rec(wall=1.0):
    return {"name": "M2", "arm": "core", "status": None, "wall_sec": wall,
            "completion_pct": 100.0, "clearance": 0, "dangling": 0,
            "ses_warnings": 0, "via_count": 76,
            "angle_compliance_rate": 0.9116, "corner_count": 735,
            "ses_sha256": "ab" * 32}


def test_resume_skips_valid_records_and_force_reruns(drv, tmp_path) -> None:
    out = str(tmp_path / "out")
    res = drv.load_results(out)                     # missing file -> fresh
    assert res["boards"] == {}
    assert drv.pending_arms("M2", ["core", "core_halo"], res) == ["core", "core_halo"]
    res["boards"]["M2__core"] = _valid_rec()
    drv.save_results(out, res)
    res2 = drv.load_results(out)                    # appended record survives
    assert drv.is_valid_rec(res2["boards"]["M2__core"])
    assert drv.pending_arms("M2", ["core", "core_halo"], res2) == ["core_halo"]
    assert drv.pending_arms("M2", ["core", "core_halo"], res2, force=True) == \
        ["core", "core_halo"]


def test_invalid_records_are_rerun(drv) -> None:
    assert not drv.is_valid_rec({"wall_sec": None, "status": None})
    assert not drv.is_valid_rec({"wall_sec": 1.0, "status": "error"})
    assert not drv.is_valid_rec({"wall_sec": 1.0, "status": "memory_abort"})
    assert not drv.is_valid_rec({"wall_sec": 1.0, "status": "skipped_low_memory"})
    assert drv.is_valid_rec(_valid_rec())


# ---------------------------------------------------------------------------
# comparison + flagging
# ---------------------------------------------------------------------------

def _core_rec():
    rec = _valid_rec()
    rec.update(wall_sec=100.0, ses_sha256="aa" * 32)
    return rec


def test_compare_arm_vs_core(drv) -> None:
    core = _core_rec()
    arm = dict(_core_rec(), arm="core_halo", wall_sec=104.0)
    cmpx = drv.compare_with_core(core, arm)
    assert cmpx["wall_diff_pct"] == 4.0
    assert cmpx["completion_diff"] == 0.0
    assert cmpx["via_diff"] == 0
    assert cmpx["ses_same"] is True
    assert drv.arm_flags(arm, cmpx, expect_same_as_core=True) == []


def test_flags_mark_problems(drv) -> None:
    core = _core_rec()
    bad_drc = dict(_core_rec(), arm="x", clearance=2)
    cmpx = drv.compare_with_core(core, bad_drc)
    f = drv.arm_flags(bad_drc, cmpx, False)
    assert any("ExactDRC" in x for x in f)
    drop = dict(_core_rec(), arm="x", completion_pct=99.5)
    f = drv.arm_flags(drop, drv.compare_with_core(core, drop), False)
    assert any("布通率下降" in x for x in f)
    slow = dict(_core_rec(), arm="x", wall_sec=120.0)
    f = drv.arm_flags(slow, drv.compare_with_core(core, slow), False)
    assert any("墙钟" in x for x in f)
    ses_diff = dict(_core_rec(), arm="x", ses_sha256="bb" * 32)
    f = drv.arm_flags(ses_diff, drv.compare_with_core(core, ses_diff), True)
    assert any("SES" in x for x in f)
    assert drv.arm_flags(ses_diff, drv.compare_with_core(core, ses_diff), False) == []


def test_positive_control_check(drv) -> None:
    drv_mod = drv
    res = {"boards": {}}
    for board, want in drv_mod.POSITIVE_CONTROL.items():
        rec = _valid_rec()
        rec.update(name=board, wall_sec=10.0,
                   completion_pct=want["completion_pct"],
                   via_count=want["via_count"],
                   angle_compliance_rate=want["angle_compliance_rate"],
                   corner_count=want["corner_count"])
        res["boards"][f"{board}__core"] = rec
    lines, ok = drv_mod.check_positive_control(res)
    assert ok and "结果可信" in lines[-1]
    res["boards"]["M2__core"]["via_count"] = 77
    lines, ok = drv_mod.check_positive_control(res)
    assert not ok and "不可信" in lines[-1]
    assert any("via_count 77 != 76" in ln for ln in lines)


# ---------------------------------------------------------------------------
# deadline + memory guard
# ---------------------------------------------------------------------------

def test_deadline_stops_new_arms(drv) -> None:
    dl = drv.parse_deadline("07:00")
    assert drv.past_deadline(dl, datetime(2026, 12, 27, 7, 0, 0)) is True
    assert drv.past_deadline(dl, datetime(2026, 12, 27, 6, 59, 59)) is False
    assert drv.past_deadline(None, datetime(2026, 12, 27, 23, 59)) is False
    assert drv.parse_deadline(None) is None
    with pytest.raises(ValueError):
        drv.parse_deadline("7am")


def test_memory_guard_needs_three_consecutive_lows(drv) -> None:
    g = drv.MemoryGuard(abort_below_mb=500.0, needed=3)
    assert g.observe(499.0) is False
    assert g.observe(100.0) is False
    assert g.observe(499.9) is True          # third low in a row -> abort
    g2 = drv.MemoryGuard()
    assert g2.observe(10.0) is False
    assert g2.observe(10.0) is False
    assert g2.observe(2000.0) is False       # recovery resets the streak
    assert g2.observe(10.0) is False
    assert g2.observe(10.0) is False
    assert g2.observe(10.0) is True


def test_wait_for_memory_gives_up_after_max_wait(drv) -> None:
    assert drv.wait_for_memory(1500.0, max_wait_sec=10.0,
                               free=lambda: 2000.0, sleep=lambda s: None) is True
    calls = []
    ok = drv.wait_for_memory(1500.0, max_wait_sec=0.05, poll_sec=0.0,
                             free=lambda: 100.0,
                             sleep=lambda s: calls.append(s))
    assert ok is False and calls             # polled, then gave up


def test_free_mem_mb_returns_positive_number(drv) -> None:
    val = drv.free_mem_mb()
    assert isinstance(val, float) and val > 0.0
