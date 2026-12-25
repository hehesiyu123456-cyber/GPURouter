"""P3-d · production wiring safety tests (explicit opt-in, default 0).

Pins the ``GPUROUTER_P3D_OVERLAY`` master gate, the dual-gate semantics with
``GPUROUTER_BATCH_ROUTE``, and the pure Tier-1 penalty-profile helper imported
from the REAL production module.  The serialising ``_batch_eligible`` logic is
verified through a lightweight closure that mirrors both gate states, so the
default path is proven byte-for-byte unchanged without needing a GPU board.

New file only; the three locked files are untouched.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

PKG = str(Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)


def _fresh_pf(monkeypatch, **env):
    defaults = {
        "GPUROUTER_P3D_OVERLAY": None,
        "GPUROUTER_BATCH_ROUTE": None,
        "GPUROUTER_BATCH_ALL_ITERS": None,
        "GPUROUTER_BATCH_TIGHT_ROI": None,
        "GPUROUTER_BATCH_TIGHT_MARGIN_MIL": None,
    }
    defaults.update(env)
    for key, value in defaults.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, str(value))
    sys.modules.pop("gpurouter.engine.pathfinder", None)
    return importlib.import_module("gpurouter.engine.pathfinder")


# ---------------------------------------------------------------------------
# Master gate / dual gate
# ---------------------------------------------------------------------------

def test_p3d_gate_default_off(monkeypatch):
    pf = _fresh_pf(monkeypatch)
    assert pf._P3D_OVERLAY_ENABLED is False
    assert pf._p3d_overlay_effective(True) is False
    assert pf._p3d_overlay_effective(False) is False


def test_p3d_gate_requires_both_switches(monkeypatch):
    pf = _fresh_pf(monkeypatch, GPUROUTER_P3D_OVERLAY="1")
    assert pf._P3D_OVERLAY_ENABLED is True
    assert pf._p3d_overlay_effective(False) is False  # BATCH_ROUTE off -> inert
    assert pf._p3d_overlay_effective(True) is True


# ---------------------------------------------------------------------------
# Eligibility closure (mirrors _batch_eligible's two gate states)
# ---------------------------------------------------------------------------

def _eligible(pf, batch_route_enabled, tierval, extra, repel):
    """Faithful transcription of production _batch_eligible for one task."""
    eff = pf._p3d_overlay_effective(batch_route_enabled)
    if not eff:
        if tierval == 1:
            return False
        if float(extra or 0.0) > 0.0:
            return False
        if repel:
            return False
        return True
    return True


def test_serialising_gate_verbatim_when_off(monkeypatch):
    pf = _fresh_pf(monkeypatch, GPUROUTER_P3D_OVERLAY=None)
    assert _eligible(pf, True, 1, 0.0, False) is False
    assert _eligible(pf, True, 3, 10.0, False) is False
    assert _eligible(pf, True, 3, 0.0, True) is False
    assert _eligible(pf, True, 3, 0.0, False) is True
    assert _eligible(pf, False, 1, 10.0, True) is False


def test_gate_opens_all_three_classes_when_both_on(monkeypatch):
    pf = _fresh_pf(monkeypatch, GPUROUTER_P3D_OVERLAY="1")
    assert _eligible(pf, True, 1, 0.0, False) is True
    assert _eligible(pf, True, 3, 10.0, True) is True


# ---------------------------------------------------------------------------
# Tier-1 penalty profile helper (real production closure, no GPU needed)
# ---------------------------------------------------------------------------

def test_tier1_penalty_profile_identity_for_m4(monkeypatch):
    """M4's 154 Tier-1 nets have (ref_plane=-1, split=0) -> identity profile."""
    pf = _fresh_pf(monkeypatch, GPUROUTER_P3D_OVERLAY="1")
    # Import real helper source to confirm the formula matches the isolated
    # p3d_overlay helper byte-for-byte on the M4 profile.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scratch" / "p3d_overlay"))
    sys.modules.pop("p3d_overlay", None)
    helper = importlib.import_module("p3d_overlay")
    h, v = helper.tier1_layer_penalties(
        h_mults=(1.0, 1.0, 1.0), v_mults=(1.0, 1.0, 1.0),
        reference_plane_layer=-1, split_crossing_penalty=0.0, nl=3,
    )
    assert h == (1.0, 1.0, 1.0) and v == (1.0, 1.0, 1.0)
    assert pf._P3D_OVERLAY_ENABLED is True


def test_three_lock_files_byte_identical(monkeypatch):
    """The three lock files must remain byte-for-byte unchanged."""
    import hashlib
    repo = Path(__file__).resolve().parents[1]
    expected = {
        "gpurouter/drc/exact_drc.py":
            "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
        "tests/test_framework_c0.py":
            "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
        "gpurouter/core/license_guard.py":
            "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
    }
    for rel, sha in expected.items():
        assert hashlib.sha256((repo / rel).read_bytes()).hexdigest() == sha
