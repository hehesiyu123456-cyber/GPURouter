"""Wave 6 pure-CPU unit tests: auto VRAM guard & IPC-2152 adaptive relaxation.

Both switches default OFF; the default path must stay byte-identical.
Zero GPU imports, zero network calls, three red-line locks untouched.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shapely.geometry import box  # noqa: E402

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, build_standard_stackup  # noqa: E402
from gpurouter.engine import ipc_adaptive as ia  # noqa: E402
from gpurouter.engine.pipeline import EngineConfig, RoutingEngine  # noqa: E402
from gpurouter.gpu import vram_arena as va  # noqa: E402


class _FakeDevice:
    def __init__(self, free_bytes: int) -> None:
        self._free = free_bytes

    @property
    def mem_info(self):
        return (self._free, self._free + 1024 * 1024 * 1024)


class _FakeCupy:
    def __init__(self, free_bytes: int) -> None:
        self.cuda = type("cuda", (), {
            "Device": staticmethod(lambda: _FakeDevice(free_bytes)),
        })


def _tiny_board() -> BoardIR:
    b = BoardIR(
        name="wave6_tiny",
        outline=box(0.0, 0.0, 600.0, 400.0),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(track_width_min=5.0, track_width_default=8.0, power_width_default=16.0),
    )
    for pid, (net, x, y) in enumerate((
        ("12V", 60.0, 60.0), ("12V", 240.0, 60.0),
        ("SIG_A", 60.0, 220.0), ("SIG_A", 240.0, 220.0),
    )):
        b.pads.append(Pad(pid, f"R{pid}.1", f"R{pid}", "1", net, x, y, (0,), box(x - 10, y - 10, x + 10, y + 10)))
        b.nets.setdefault(net, []).append(pid)
    return b


def test_auto_vram_guard_default_off_and_estimation(monkeypatch) -> None:
    monkeypatch.delenv("GPUROUTER_AUTO_VRAM_GUARD", raising=False)
    assert va.AUTO_VRAM_GUARD is False
    state = va.maybe_arm_auto_guard(4, 3220, 4537, _FakeCupy(8 * 1024 ** 3))
    assert state["armed"] is False
    assert state["triggered"] is False

    # Pure CPU estimation scales with grid cells and is zero for empty grids.
    small = va.estimate_dilation_peak_bytes(2, 100, 100)
    big = va.estimate_dilation_peak_bytes(4, 3220, 4537)
    assert small > 0 and big > small * 100
    assert va.estimate_dilation_peak_bytes(0, 100, 100) == 0


def test_auto_vram_guard_triggers_only_on_pressure(monkeypatch) -> None:
    monkeypatch.setenv("GPUROUTER_AUTO_VRAM_GUARD", "1")
    monkeypatch.setattr(va, "AUTO_VRAM_GUARD", True)
    monkeypatch.setattr(va, "AUTO_VRAM_GUARD_FRACTION", 0.35)
    monkeypatch.setattr(va, "BATCH_CLONE_LIMIT", 0)
    monkeypatch.setattr(va, "DISTANCE_CAP_MB", 0)
    monkeypatch.setattr(va, "DILATE_CHUNK_BUDGET", 0)
    monkeypatch.setattr(va, "TRIM_ENABLED", False)

    # Medium board on 12 GB: stays on the original fast path.
    st = va.maybe_arm_auto_guard(4, 1015, 4537, _FakeCupy(11248 * 1024 ** 2))
    assert st["triggered"] is False
    assert va.DILATE_CHUNK_BUDGET == 0

    # Giant board on 8 GB: arms the Wave 5 streaming levers automatically.
    st = va.maybe_arm_auto_guard(4, 3220, 4537, _FakeCupy(8192 * 1024 ** 2))
    assert st["triggered"] is True
    assert st["reason"] == "estimated_peak_above_free_fraction"
    assert va.BATCH_CLONE_LIMIT == 1
    assert va.DISTANCE_CAP_MB >= 256
    assert va.DILATE_CHUNK_BUDGET == 1
    assert va.DILATE_STREAM_HOST is True
    assert va.TRIM_ENABLED is True


def test_ipc_adaptive_relax_default_off_and_width_stepping(monkeypatch) -> None:
    monkeypatch.delenv("GPUROUTER_IPC_ADAPTIVE_RELAX", raising=False)
    assert ia.adaptive_relax_enabled() is False

    b = _tiny_board()
    cs = ConstraintsSet.from_board_defaults(b)
    report = cs.apply_ipc_widths(b, copper_oz=1.0, temp_rise_c=10.0)
    widened = ia.widened_nets(b, cs, report)
    assert "12V" in widened
    blocked = ia.blocked_nets_from_unrouted([("12V", 0, 1), ("SIG_A", 2, 3)], widened, b, cs)
    assert "12V" in blocked
    relax = ia.next_width_relaxation(widened, blocked, b, constraints=cs)
    assert "12V" in relax
    assert relax["12V"] < widened["12V"]
    assert relax["12V"] >= ia.nominal_width(b, cs, "12V")
    assert relax["12V"] >= float(b.rules.power_width_default)

    # Re-applying IPC widths with the relaxation cap only narrows that one net.
    cs2 = ConstraintsSet.from_board_defaults(b)
    cs2.apply_ipc_widths(b, copper_oz=1.0, temp_rise_c=10.0, width_relax=relax)
    cs2.compile_electrical(b)
    assert cs2.per_net["12V"].target_width_mil <= relax["12V"] + 0.01
    assert cs2.per_net["SIG_A"].target_width_mil == cs.per_net["SIG_A"].target_width_mil


def test_default_pipeline_has_no_wave6_telemetry(monkeypatch) -> None:
    monkeypatch.delenv("GPUROUTER_AUTO_VRAM_GUARD", raising=False)
    monkeypatch.delenv("GPUROUTER_IPC_ADAPTIVE_RELAX", raising=False)
    b = _tiny_board()
    res = RoutingEngine(EngineConfig(
        prefer_gpu=False, max_iters=2, post_smooth=False, adaptive_width=True,
    )).route_board(b)
    assert "ipc_adaptive_relax" not in res.telemetry
