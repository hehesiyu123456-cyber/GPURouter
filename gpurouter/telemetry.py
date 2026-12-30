"""S4-5 · Real-time progress detail and four-dimensional performance telemetry.

Two independent, thread-safe pieces:

* :class:`TelemetrySampler` - CPU / RAM / GPU / VRAM decomposition (process vs.
  other vs. free vs. total, plus GPU temperature) with peak tracking and a
  0.25-0.5 s throttle so a UI can poll it cheaply.
* :class:`ProgressTracker` - six weighted pipeline stages plus PathFinder
  intra-round progress (current net, routed fly-lines, conflicts, throughput,
  ETA), throttled at 0.3 s.

Both are plain data sources: the CLI renders a progress bar from them, the web
workbench renders native SVG donut charts, and `/api/telemetry` + `/api/status`
serve them verbatim.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import psutil

try:
    import pynvml  # type: ignore

    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:  # pragma: no cover - hardware dependent
    pynvml = None  # type: ignore
    _NVML_OK = False

MB = 1024.0 * 1024.0

#: Six weighted pipeline stages; weights sum to 1.0.
STAGES: List[tuple] = [
    ("load", 0.05),
    ("constraints", 0.05),
    ("fanout", 0.10),
    ("pathfinder", 0.55),
    ("smooth", 0.15),
    ("drc", 0.10),
]
STAGE_NAMES = [name for name, _ in STAGES]
STAGE_WEIGHTS = {name: w for name, w in STAGES}


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(v)))


class TelemetrySampler:
    """CPU / RAM / GPU / VRAM decomposition with peaks and throttling."""

    def __init__(self, device_id: int = 0, throttle_sec: float = 0.3) -> None:
        self.device_id = device_id
        self.throttle_sec = max(0.25, min(0.5, float(throttle_sec)))
        # Reentrant: `sample()` calls `peaks()` while already holding the lock.
        self._lock = threading.RLock()
        self._proc = psutil.Process(os.getpid())
        self._last_ts = 0.0
        self._last: Dict[str, Any] = {}
        self._peaks: Dict[str, float] = {}
        # Prime the psutil delta counters so the first sample is meaningful.
        try:
            self._proc.cpu_percent(interval=None)
            psutil.cpu_percent(interval=None)
        except Exception:
            pass

    # -- public ---------------------------------------------------------
    def sample(self, force: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if not force and self._last and (now - self._last_ts) < self.throttle_sec:
                return dict(self._last)
            snap = self._collect()
            self._last = snap
            self._last_ts = now
            for key in ("cpu_process_pct", "ram_process_mb", "gpu_util_pct",
                        "gpu_temp_c", "vram_process_mb"):
                val = float(snap.get(key) or 0.0)
                prev = self._peaks.get(key)
                if prev is None or val > prev:
                    self._peaks[key] = val
            return dict(snap)

    def peaks(self) -> Dict[str, float]:
        with self._lock:
            return {k: round(v, 2) for k, v in self._peaks.items()}

    def reset_peaks(self) -> None:
        with self._lock:
            self._peaks.clear()

    # -- internals ------------------------------------------------------
    def _collect(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"ts": round(time.time(), 3)}

        # ---- CPU ------------------------------------------------------
        try:
            sys_busy = float(psutil.cpu_percent(interval=None))
        except Exception:
            sys_busy = 0.0
        try:
            proc_raw = float(self._proc.cpu_percent(interval=None))
        except Exception:
            proc_raw = 0.0
        cores = max(1, psutil.cpu_count() or 1)
        proc_pct = _clamp(proc_raw / cores)
        sys_busy = _clamp(sys_busy)
        other_pct = _clamp(sys_busy - proc_pct)
        idle_pct = _clamp(100.0 - sys_busy)
        freq_mhz = 0.0
        try:
            f = psutil.cpu_freq()
            if f is not None:
                freq_mhz = float(f.current)
        except Exception:
            pass
        out["cpu"] = {
            "process_pct": round(proc_pct, 2),
            "other_pct": round(other_pct, 2),
            "idle_pct": round(idle_pct, 2),
            "total_pct": round(sys_busy, 2),
            "freq_mhz": round(freq_mhz, 1),
            "cores": cores,
        }
        out["cpu_process_pct"] = out["cpu"]["process_pct"]

        # ---- RAM ------------------------------------------------------
        try:
            vm = psutil.virtual_memory()
            total = vm.total / MB
            free = vm.available / MB
        except Exception:
            total = free = 0.0
        try:
            rss = self._proc.memory_info().rss / MB
        except Exception:
            rss = 0.0
        other = max(0.0, total - free - rss)
        out["ram"] = {
            "process_mb": round(rss, 1),
            "other_mb": round(other, 1),
            "free_mb": round(free, 1),
            "total_mb": round(total, 1),
            "used_pct": round(100.0 * (total - free) / total, 2) if total else 0.0,
        }
        out["ram_process_mb"] = out["ram"]["process_mb"]

        # ---- GPU / VRAM ------------------------------------------------
        gpu_util = 0.0
        gpu_temp = 0.0
        vram_used = vram_total = 0.0
        device_name = "CPU"
        nvml_ok = False
        if _NVML_OK:
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
                u = pynvml.nvmlDeviceGetUtilizationRates(h)
                m = pynvml.nvmlDeviceGetMemoryInfo(h)
                gpu_util = float(u.gpu)
                vram_used = m.used / MB
                vram_total = m.total / MB
                try:
                    gpu_temp = float(pynvml.nvmlDeviceGetTemperature(
                        h, pynvml.NVML_TEMPERATURE_GPU))
                except Exception:
                    gpu_temp = 0.0
                try:
                    raw = pynvml.nvmlDeviceGetName(h)
                    device_name = raw.decode() if isinstance(raw, bytes) else str(raw)
                except Exception:
                    pass
                nvml_ok = True
            except Exception:
                nvml_ok = False
        # Process VRAM comes from NVML's per-PID accounting. Touching CuPy here
        # would create a CUDA context and fight with the routing process, so it
        # is deliberately avoided.
        vram_proc = 0.0
        if nvml_ok:
            try:
                my_pid = os.getpid()
                for proc_info in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                    if int(proc_info.pid) == my_pid:
                        vram_proc = float(proc_info.usedGpuMemory or 0) / MB
                        break
            except Exception:
                vram_proc = 0.0
        vram_proc = min(vram_proc, vram_used) if vram_used else vram_proc
        vram_free = max(0.0, vram_total - vram_used)
        vram_other = max(0.0, vram_used - vram_proc)
        out["gpu"] = {
            "available": nvml_ok,
            "device_name": device_name,
            "util_pct": round(_clamp(gpu_util), 2),
            "idle_pct": round(_clamp(100.0 - gpu_util), 2),
            "temp_c": round(gpu_temp, 1),
        }
        out["vram"] = {
            "process_mb": round(vram_proc, 1),
            "other_mb": round(vram_other, 1),
            "free_mb": round(vram_free, 1),
            "total_mb": round(vram_total, 1),
            "used_pct": round(100.0 * vram_used / vram_total, 2) if vram_total else 0.0,
        }
        out["gpu_util_pct"] = out["gpu"]["util_pct"]
        out["gpu_temp_c"] = out["gpu"]["temp_c"]
        out["vram_process_mb"] = out["vram"]["process_mb"]
        out["peaks"] = self.peaks()
        return out


@dataclass
class ProgressSnapshot:
    phase: str = "idle"
    stage_index: int = 0
    stage_count: int = len(STAGES)
    stage_pct: float = 0.0
    overall_pct: float = 0.0
    iteration: int = 0
    max_iters: int = 0
    current_net: str = ""
    routed_done: int = 0
    routed_total: int = 0
    conflicts: int = 0
    throughput_per_sec: float = 0.0
    eta_sec: Optional[float] = None
    elapsed_sec: float = 0.0
    message: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "stage_index": self.stage_index,
            "stage_count": self.stage_count,
            "stages": STAGE_NAMES,
            "stage_pct": round(self.stage_pct, 2),
            "overall_pct": round(self.overall_pct, 2),
            "iteration": self.iteration,
            "max_iters": self.max_iters,
            "current_net": self.current_net,
            "routed_done": self.routed_done,
            "routed_total": self.routed_total,
            "conflicts": self.conflicts,
            "throughput_per_sec": round(self.throughput_per_sec, 3),
            "eta_sec": None if self.eta_sec is None else round(self.eta_sec, 1),
            "elapsed_sec": round(self.elapsed_sec, 2),
            "message": self.message,
        }


class ProgressTracker:
    """Six-stage weighted progress with 0.3 s throttled intra-round updates."""

    def __init__(self, throttle_sec: float = 0.3,
                 on_change: Optional[Callable[[ProgressSnapshot], None]] = None,
                 should_stop: Optional[Callable[[], bool]] = None) -> None:
        self.throttle_sec = max(0.25, min(0.5, float(throttle_sec)))
        self._lock = threading.RLock()
        self._snap = ProgressSnapshot()
        self._t0 = time.monotonic()
        self._last_emit = 0.0
        self._on_change = on_change
        self._should_stop = should_stop
        self._round_t0 = time.monotonic()
        self._round_done = 0
        self._done_stages: Dict[str, float] = {}
        # PathFinder ETA model state: one entry per COMPLETED round.
        self._round_secs: List[float] = []
        self._round_conflicts: List[int] = []
        self._round_totals: List[int] = []
        self._stage_pct_hw = 0.0

    # -- stage control --------------------------------------------------
    def start_stage(self, name: str, message: str = "") -> None:
        with self._lock:
            self._mark_previous_done(name)
            self._snap.phase = name
            self._snap.stage_index = STAGE_NAMES.index(name) if name in STAGE_NAMES else 0
            self._snap.stage_pct = 0.0
            self._snap.message = message
            self._recompute_locked()
            self._emit_locked(force=True)

    def set_stage_pct(self, pct: float, message: str = "") -> None:
        with self._lock:
            self._snap.stage_pct = _clamp(pct)
            if message:
                self._snap.message = message
            self._recompute_locked()
            self._emit_locked()

    def should_stop(self) -> bool:
        """True when the owning job has been asked to stop (panel /api/stop)."""
        return bool(self._should_stop()) if self._should_stop is not None else False

    def finish(self, message: str = "done") -> None:
        with self._lock:
            for name in STAGE_NAMES:
                self._done_stages[name] = STAGE_WEIGHTS[name]
            self._snap.phase = "done"
            self._snap.stage_index = len(STAGE_NAMES)
            self._snap.stage_pct = 100.0
            self._snap.overall_pct = 100.0
            self._snap.message = message
            self._snap.eta_sec = 0.0
            self._snap.elapsed_sec = time.monotonic() - self._t0
            self._emit_locked(force=True)

    # -- PathFinder round progress -------------------------------------
    def start_round(self, iteration: int, max_iters: int, total_tasks: int) -> None:
        with self._lock:
            now = time.monotonic()
            # Record the duration of the round that just finished (if any) so
            # the ETA model below can use the real per-round cost instead of
            # assuming every round re-routes the whole board.
            if self._snap.iteration > 0 and self._round_t0 > 0.0:
                self._round_secs.append(max(0.0, now - self._round_t0))
                self._round_conflicts.append(int(self._snap.conflicts or 0))
            self._snap.iteration = iteration
            self._snap.max_iters = max_iters
            self._snap.routed_total = total_tasks
            self._snap.routed_done = 0
            self._round_t0 = now
            self._round_done = 0
            self._recompute_locked()
            self._emit_locked(force=True)

    def task_done(self, current_net: str = "", routed: bool = True) -> None:
        with self._lock:
            self._round_done += 1
            self._snap.routed_done = self._round_done
            if current_net:
                self._snap.current_net = current_net
            dt = max(1e-6, time.monotonic() - self._round_t0)
            self._snap.throughput_per_sec = self._round_done / dt
            self._recompute_locked()
            self._emit_locked()

    def set_conflicts(self, conflicts: int) -> None:
        with self._lock:
            self._snap.conflicts = int(conflicts)
            self._emit_locked()

    # -- read -----------------------------------------------------------
    def snapshot(self) -> ProgressSnapshot:
        with self._lock:
            self._recompute_locked()
            snap = ProgressSnapshot(**{k: getattr(self._snap, k) for k in
                                       self._snap.__dataclass_fields__})
            snap.elapsed_sec = time.monotonic() - self._t0
            return snap

    def as_dict(self) -> Dict[str, Any]:
        return self.snapshot().as_dict()

    # -- internals ------------------------------------------------------
    def _mark_previous_done(self, new_name: str) -> None:
        if new_name in STAGE_NAMES:
            idx = STAGE_NAMES.index(new_name)
            for name in STAGE_NAMES[:idx]:
                self._done_stages[name] = STAGE_WEIGHTS[name]

    def _recompute_locked(self) -> None:
        w = STAGE_WEIGHTS.get(self._snap.phase, 0.0)
        base = sum(self._done_stages.values())
        self._snap.overall_pct = _clamp(100.0 * (base + w * self._snap.stage_pct / 100.0))
        self._snap.elapsed_sec = time.monotonic() - self._t0
        if self._snap.phase == "pathfinder" and self._snap.max_iters > 0:
            round_frac = (self._snap.iteration - 1
                          + (self._snap.routed_done / max(1, self._snap.routed_total))
                          ) / self._snap.max_iters
            self._snap.stage_pct = _clamp(100.0 * round_frac)
            self._snap.overall_pct = _clamp(
                100.0 * (base + w * self._snap.stage_pct / 100.0))
            if self._snap.throughput_per_sec > 0 and self._snap.routed_total > 0:
                left = max(0, self._snap.routed_total - self._snap.routed_done)
                per_round = left / self._snap.throughput_per_sec
                rounds_left = max(0, self._snap.max_iters - self._snap.iteration)
                # v2.2 perf L1: the old model assumed every remaining round
                # re-routes the WHOLE board
                # (`rounds_left * routed_total / throughput`), which
                # over-reported the remaining time by 4-6x on big boards:
                # PathFinder only re-routes the conflicted nets from round 2
                # on, conflict counts decay, and the loop stops early on
                # stagnation. Use the observed per-round wall-clock and the
                # observed conflict decay instead.
                eta_sec: Optional[float] = None
                if self._round_secs:
                    last_sec = self._round_secs[-1]
                    c_last = (self._round_conflicts[-1]
                              if self._round_conflicts else int(self._snap.conflicts or 0))
                    if c_last <= 0:
                        eta_sec = per_round
                    else:
                        # Geometric decay ratio of the conflict count between
                        # the two most recent completed rounds.
                        ratio = 0.7
                        if len(self._round_conflicts) >= 2 and self._round_conflicts[-2] > 0:
                            ratio = min(0.95, max(0.05, c_last / float(self._round_conflicts[-2])))
                        est = 0.0
                        cc = float(c_last)
                        for _ in range(rounds_left):
                            if cc <= 0.5:
                                break
                            est += last_sec
                            cc *= ratio
                        eta_sec = per_round + est
                else:
                    # Round 1: no completed round to measure yet. Charge the
                    # rest of this round at the observed intra-round rate.
                    # The remaining rounds only re-route the conflicted nets:
                    # measured M1/M4 trajectories start near 45% of the task
                    # count and decay ~0.7 per round, so their total cost is
                    # about one more full round -- NOT `rounds_left` full
                    # rounds (that is what made the old ETA 4-6x too high).
                    round1_est = self._snap.routed_total / max(1e-6, self._snap.throughput_per_sec)
                    eta_sec = per_round + (round1_est if rounds_left >= 1 else 0.0)
                self._snap.eta_sec = eta_sec

    def _emit_locked(self, force: bool = False) -> None:
        if self._on_change is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_emit) < self.throttle_sec:
            return
        self._last_emit = now
        try:
            self._on_change(self._snap)
        except Exception:
            pass


__all__ = [
    "STAGES", "STAGE_NAMES", "STAGE_WEIGHTS",
    "ProgressSnapshot", "ProgressTracker", "TelemetrySampler",
    "get_progress", "reset_progress", "get_sampler",
]

_LOCK = threading.Lock()
_DEFAULT_TRACKER: Optional[ProgressTracker] = None
_DEFAULT_SAMPLER: Optional[TelemetrySampler] = None


def get_progress() -> ProgressTracker:
    """Process-wide progress tracker shared by CLI, engine and web workbench."""
    global _DEFAULT_TRACKER
    with _LOCK:
        if _DEFAULT_TRACKER is None:
            _DEFAULT_TRACKER = ProgressTracker()
        return _DEFAULT_TRACKER


def reset_progress(on_change: Optional[Callable[[ProgressSnapshot], None]] = None
                   ) -> ProgressTracker:
    global _DEFAULT_TRACKER
    with _LOCK:
        _DEFAULT_TRACKER = ProgressTracker(on_change=on_change)
        return _DEFAULT_TRACKER


def get_sampler() -> TelemetrySampler:
    global _DEFAULT_SAMPLER
    with _LOCK:
        if _DEFAULT_SAMPLER is None:
            _DEFAULT_SAMPLER = TelemetrySampler()
        return _DEFAULT_SAMPLER
