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
    # CuPy's elementwise JIT hardcodes an -I path containing non-ASCII
    # characters on this host; NVRTC rejects those paths.  Mirror the small
    # bundled header tree into an ASCII-only temp dir and rewrite -I options.
    try:
        from cupy.cuda import compiler as _cp_compiler
        if not getattr(_cp_compiler, "_w5_nvrtc_ascii_patched", False):
            import shutil as _shutil
            import tempfile as _tempfile
            _inc = os.path.join(os.path.dirname(cp.__file__), "_core", "include")
            _cupy_hdrs = os.path.join(_inc, "cupy")
            if os.path.isdir(_cupy_hdrs):
                _tmp = _tempfile.mkdtemp(prefix="gpurouter_nvrtc_")
                _dst = os.path.join(_tmp, "cupy")
                _shutil.copytree(_cupy_hdrs, _dst)
                for _sub in ("cub", "thrust", "libcudacxx"):
                    _cccl = os.path.join(_cupy_hdrs, "_cccl", _sub)
                    if os.path.isdir(_cccl):
                        _shutil.copytree(_cccl, os.path.join(_tmp, _sub))
                _rt_hdr = os.path.join(os.path.dirname(os.path.dirname(cp.__file__)), "nvidia", "cuda_runtime", "include")
                if os.path.isfile(os.path.join(_rt_hdr, "cuda_fp16.h")):
                    _shutil.copy2(os.path.join(_rt_hdr, "cuda_fp16.h"), os.path.join(_tmp, "cuda_fp16.h"))
                _orig = _cp_compiler._compile_using_nvrtc_no_warning
                def _patched(src, options=(), *args, **kwargs):
                    fixed = []
                    for o in options:
                        s_o = str(o)
                        if s_o.startswith("-I") and any(k in s_o for k in ("cupy", "nvidia")):
                            if "cupy/_core/include" in s_o or "/cupy/" in s_o or "cupy\\" in s_o:
                                fixed.append("-I" + _tmp.replace("\\", "/"))
                                fixed.append("-I" + os.path.join(_tmp, "cub").replace("\\", "/"))
                                fixed.append("-I" + os.path.join(_tmp, "thrust").replace("\\", "/"))
                                fixed.append("-I" + os.path.join(_tmp, "libcudacxx").replace("\\", "/"))
                            elif os.path.isdir(_rt_hdr):
                                fixed.append("-I" + _rt_hdr.replace("\\", "/"))
                        else:
                            fixed.append(o)
                    return _orig(src, tuple(fixed), *args, **kwargs)
                _cp_compiler._compile_using_nvrtc_no_warning = _patched
                _cp_compiler._w5_nvrtc_ascii_patched = True
    except Exception:
        pass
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
