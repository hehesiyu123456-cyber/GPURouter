"""GPU / CPU Execution Context & Live Hardware Telemetry.

Provides:
- CuPy CUDA 12.x device initialization with clean fallback to CPU NumPy
- Live CPU %, RAM MB, GPU utilization %, and VRAM MB snapshot via `psutil` + `pynvml`
  (directly reusable by CLI telemetry and the future P2 ComfyUI monitor panel).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import psutil

try:
    import warnings
    warnings.filterwarnings("ignore", message="CUDA path could not be detected.*", category=UserWarning)
    import cupy as cp  # type: ignore
    from cupyx.scipy.ndimage import distance_transform_edt as gpu_edt  # type: ignore
    HAS_CUPY = True
except Exception:
    cp = None  # type: ignore
    gpu_edt = None  # type: ignore
    HAS_CUPY = False

from scipy.ndimage import distance_transform_edt as cpu_edt

try:
    import pynvml  # type: ignore
    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:
    pynvml = None  # type: ignore
    _NVML_OK = False


@dataclass(frozen=True)
class HardwareSnapshot:
    backend: str
    device_name: str
    cpu_percent: float
    ram_used_mb: float
    ram_total_mb: float
    gpu_util_percent: float
    vram_used_mb: float
    vram_total_mb: float

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "device_name": self.device_name,
            "cpu_percent": round(self.cpu_percent, 1),
            "ram_used_mb": round(self.ram_used_mb, 1),
            "ram_total_mb": round(self.ram_total_mb, 1),
            "gpu_util_percent": round(self.gpu_util_percent, 1),
            "vram_used_mb": round(self.vram_used_mb, 1),
            "vram_total_mb": round(self.vram_total_mb, 1),
        }


class ComputeContext:
    """Unified GPU/CPU array & EDT provider."""

    def __init__(self, prefer_gpu: bool = True, device_id: int = 0) -> None:
        env_pref = os.environ.get("GPUROUTER_BACKEND", "auto").lower()
        if env_pref == "cpu":
            prefer_gpu = False
        self.use_gpu: bool = bool(prefer_gpu and HAS_CUPY)
        self.device_id: int = device_id
        self.device_name: str = "CPU (NumPy)"
        if self.use_gpu:
            try:
                cp.cuda.Device(device_id).use()
                props = cp.cuda.runtime.getDeviceProperties(device_id)
                raw_name = props["name"]
                self.device_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            except Exception:
                self.use_gpu = False
                self.device_name = "CPU (NumPy fallback)"

    @property
    def xp(self) -> Any:
        return cp if self.use_gpu else np

    def synchronize(self) -> None:
        if self.use_gpu:
            cp.cuda.Stream.null.synchronize()

    def to_cpu(self, arr: Any) -> np.ndarray:
        if self.use_gpu and hasattr(arr, "get"):
            return arr.get()
        return np.asarray(arr)

    def edt_2d_mil(self, free_mask_2d: Any, pitch_mil: float) -> Any:
        """Exact 2D in-plane Euclidean Distance Transform in mils."""
        if self.use_gpu:
            d = gpu_edt(free_mask_2d, sampling=(pitch_mil, pitch_mil), float64_distances=False)
            return d.astype(cp.float32, copy=False)
        d_cpu = cpu_edt(np.asarray(free_mask_2d), sampling=(pitch_mil, pitch_mil))
        return d_cpu.astype(np.float32, copy=False)

    def telemetry_snapshot(self) -> HardwareSnapshot:
        vm = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=None)
        gpu_util = 0.0
        vram_used = 0.0
        vram_tot = 0.0
        if _NVML_OK:
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
                u = pynvml.nvmlDeviceGetUtilizationRates(h)
                m = pynvml.nvmlDeviceGetMemoryInfo(h)
                gpu_util = float(u.gpu)
                vram_used = m.used / (1024.0 * 1024.0)
                vram_tot = m.total / (1024.0 * 1024.0)
            except Exception:
                pass
        return HardwareSnapshot(
            backend="cuda" if self.use_gpu else "cpu",
            device_name=self.device_name,
            cpu_percent=cpu_pct,
            ram_used_mb=vm.used / (1024.0 * 1024.0),
            ram_total_mb=vm.total / (1024.0 * 1024.0),
            gpu_util_percent=gpu_util,
            vram_used_mb=vram_used,
            vram_total_mb=vram_tot,
        )
