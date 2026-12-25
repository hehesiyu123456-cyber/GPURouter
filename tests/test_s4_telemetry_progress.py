"""S4-5 · Telemetry and progress field tests.

Verifies the four-dimensional telemetry decomposition (CPU / RAM / GPU / VRAM
with process / other / free / total and GPU temperature), the peak statistics,
the 0.25-0.5 s throttle, the six weighted stages and the PathFinder intra-round
progress fields consumed by the CLI bar and the web workbench.
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.telemetry import (  # noqa: E402
    STAGE_NAMES, STAGE_WEIGHTS, ProgressTracker, TelemetrySampler,
)

CPU_KEYS = {"process_pct", "other_pct", "idle_pct", "total_pct", "freq_mhz", "cores"}
RAM_KEYS = {"process_mb", "other_mb", "free_mb", "total_mb", "used_pct"}
GPU_KEYS = {"available", "device_name", "util_pct", "idle_pct", "temp_c"}
VRAM_KEYS = {"process_mb", "other_mb", "free_mb", "total_mb", "used_pct"}


def test_telemetry_has_four_dimensions() -> None:
    s = TelemetrySampler()
    snap = s.sample(force=True)
    assert CPU_KEYS <= set(snap["cpu"])
    assert RAM_KEYS <= set(snap["ram"])
    assert GPU_KEYS <= set(snap["gpu"])
    assert VRAM_KEYS <= set(snap["vram"])
    # Flat aliases used by /api/status.
    for key in ("cpu_process_pct", "ram_process_mb", "gpu_util_pct",
                "gpu_temp_c", "vram_process_mb"):
        assert key in snap


def test_telemetry_cpu_parts_sum_to_100() -> None:
    s = TelemetrySampler()
    cpu = s.sample(force=True)["cpu"]
    total = cpu["process_pct"] + cpu["other_pct"] + cpu["idle_pct"]
    assert abs(total - 100.0) < 1.5, cpu


def test_telemetry_ram_parts_sum_to_total() -> None:
    s = TelemetrySampler()
    ram = s.sample(force=True)["ram"]
    total = ram["process_mb"] + ram["other_mb"] + ram["free_mb"]
    assert abs(total - ram["total_mb"]) < 1.0, ram
    assert ram["total_mb"] > 0.0


def test_telemetry_vram_parts_never_negative() -> None:
    s = TelemetrySampler()
    vram = s.sample(force=True)["vram"]
    for key in ("process_mb", "other_mb", "free_mb"):
        assert vram[key] >= 0.0
    assert vram["total_mb"] >= 0.0


def test_telemetry_throttle_and_peaks() -> None:
    s = TelemetrySampler(throttle_sec=0.3)
    assert 0.25 <= s.throttle_sec <= 0.5
    a = s.sample(force=True)
    b = s.sample()
    assert a["ts"] == b["ts"]          # throttled: cached snapshot returned
    time.sleep(0.35)
    c = s.sample()
    assert c["ts"] >= a["ts"]
    peaks = s.peaks()
    assert "cpu_process_pct" in peaks and "ram_process_mb" in peaks
    assert peaks["cpu_process_pct"] >= 0.0


def test_progress_six_weighted_stages() -> None:
    assert len(STAGE_NAMES) == 6
    assert abs(sum(STAGE_WEIGHTS.values()) - 1.0) < 1e-9
    p = ProgressTracker()
    p.start_stage("constraints")
    d = p.as_dict()
    assert d["phase"] == "constraints"
    assert d["stage_count"] == 6
    assert d["stages"] == STAGE_NAMES
    assert 0.0 <= d["overall_pct"] <= 100.0


def test_progress_is_monotone_across_stages() -> None:
    p = ProgressTracker()
    seen = []
    for name in STAGE_NAMES:
        p.start_stage(name)
        p.set_stage_pct(100.0)
        seen.append(p.as_dict()["overall_pct"])
    assert seen == sorted(seen), seen
    p.finish()
    assert p.as_dict()["overall_pct"] == 100.0


def test_pathfinder_round_progress_fields() -> None:
    p = ProgressTracker()
    p.start_stage("pathfinder")
    p.start_round(2, 12, 100)
    for i in range(10):
        p.task_done("NET_%d" % i, True)
    p.set_conflicts(42)
    d = p.as_dict()
    assert d["iteration"] == 2
    assert d["max_iters"] == 12
    assert d["routed_total"] == 100
    assert d["routed_done"] == 10
    assert d["current_net"] == "NET_9"
    assert d["conflicts"] == 42
    assert d["throughput_per_sec"] > 0.0
    assert d["eta_sec"] is not None and d["eta_sec"] >= 0.0
    assert 0.0 < d["stage_pct"] <= 100.0


def test_progress_callback_is_throttled() -> None:
    calls = []
    p = ProgressTracker(throttle_sec=0.3, on_change=lambda snap: calls.append(snap.phase))
    p.start_stage("fanout")           # forced emit
    assert calls == ["fanout"]
    for _ in range(50):
        p.set_stage_pct(1.0)          # throttled
    assert len(calls) < 10
