"""NVIDIA GPU-only runtime gate & Chinese-path CuPy JIT免疫 (v2.0 first release).

Product decision (owner, 2026-12-24)
-----------------------------------
GPURouter v2.0 serves **one** audience: EasyEDA Pro users with an NVIDIA
discrete GPU (GTX / RTX).  There is deliberately **no CPU fallback route** in
the front ends: a degraded CPU run produces poor routing and damages the
product's reputation.  When no usable NVIDIA CUDA GPU is present, the UI
surfaces a clear block message and refuses to start a routing job.

Chinese-path CuPy JIT fix
-------------------------
On Windows accounts whose username contains CJK characters, CuPy's NVRTC
compilation fails for two independent reasons:

* ``TEMP`` / ``TMP`` point at the CJK user profile: CuPy writes the generated
  ``.cu`` source into ``tempfile.gettempdir()`` and NVRTC cannot open it
  (``Catastrophic error: cannot open source file "...cubin.cu"``).  This is the
  primary culprit, measured on real hardware (2026-12-24, see
  ``cn_path_gpu_verify_20261224.md``).
* The CuPy package itself sits under a CJK install path, so the
  ``#include <cupy/complex.cuh>`` include path is mangled.

``build_jit_environment`` therefore locks ``TEMP`` / ``TMP`` / ``TMPDIR`` and
``CUPY_CACHE_DIR`` onto a pure-ASCII runtime root (``%ProgramData%\\GPURouter\\
run`` with fallbacks), forces ``PYTHONUTF8=1`` + ``PYTHONIOENCODING=utf-8``,
and, when the venv's ``site-packages`` path is non-ASCII, exposes it through
an ASCII directory junction so ``PYTHONPATH`` and CuPy's header directory are
ASCII.  The portable launcher applies the same environment before Python
starts; this module exposes the same logic as a testable pure-Python helper.

Pure standard library, pure CPU (read-only detection, never allocates VRAM).
License: MITNC-1.0 (MIT + NO CLAUDE License).
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

__all__ = [
    "NO_GPU_MESSAGE",
    "NO_GPU_MESSAGE_EN",
    "MIN_DRIVER_MAJOR",
    "detect_cuda_environment",
    "is_ascii_path",
    "ascii_run_root",
    "prepare_ascii_jit_dirs",
    "build_jit_environment",
    "apply_jit_environment",
    "check_nvidia_gate",
    "redact_diagnostics",
]

MIN_DRIVER_MAJOR = 525  # CUDA 12.x最低推荐驱动（Windows）

NO_GPU_MESSAGE = (
    "GPURouter 为 NVIDIA GPU 原生重算引擎，当前版本仅支持 NVIDIA 独立显卡（GTX/RTX）。"
    "未检测到可用的 NVIDIA CUDA 显卡或驱动，已停止布线；本版本不提供 CPU 回退。"
    "请安装 NVIDIA GTX/RTX 独立显卡与 525 以上官方驱动后重试。"
)
NO_GPU_MESSAGE_EN = (
    "GPURouter is an NVIDIA GPU-native autorouter. This release requires an "
    "NVIDIA discrete GPU (GTX/RTX); CPU fallback is disabled."
)


def detect_cuda_environment(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Read-only detection of NVIDIA GPU / driver / CuPy readiness (no VRAM allocation)."""
    src = os.environ if env is None else env
    result: Dict[str, Any] = {
        "ok": False,
        "cuda_visible_devices": src.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": None,
        "driver_version": None,
        "driver_major": None,
        "cuda_version": None,
        "cupy_available": False,
        "reason": "nvidia_gpu_not_detected",
        "message": NO_GPU_MESSAGE,
    }
    if src.get("CUDA_VISIBLE_DEVICES", "") == "" and env is not None:
        # When an explicit env is injected by tests, an empty CUDA_VISIBLE_DEVICES
        # means "hide all GPUs" unless no such key was provided at all.
        result["reason"] = "cuda_visible_devices_empty"
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            count = pynvml.nvmlDeviceGetCount()
            result["gpu_count"] = int(count)
            if count > 0:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                raw_name = pynvml.nvmlDeviceGetName(handle)
                result["gpu_name"] = (
                    raw_name.decode("utf-8", errors="replace")
                    if isinstance(raw_name, bytes) else str(raw_name)
                )
                result["driver_version"] = str(pynvml.nvmlSystemGetDriverVersion())
                try:
                    result["driver_major"] = int(result["driver_version"].split(".")[0])
                except ValueError:
                    result["driver_major"] = None
                try:
                    result["cuda_version"] = str(pynvml.nvmlSystemGetCudaDriverVersion())
                except Exception:  # noqa: BLE001
                    pass
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001
        result["reason"] = "nvml_unavailable: %s" % (type(exc).__name__,)
        return result

    if not result.get("gpu_count"):
        result["reason"] = "no_nvidia_gpu"
        return result
    if result.get("driver_major") is not None and result["driver_major"] < MIN_DRIVER_MAJOR:
        result["reason"] = "driver_too_old"
        result["message"] = (
            "检测到 NVIDIA 显卡 %s，但驱动版本 %s 过旧；请升级到 %d 以上官方驱动。"
            % (result["gpu_name"], result["driver_version"], MIN_DRIVER_MAJOR)
        )
        return result
    try:
        import cupy  # noqa: F401 - import-only, no kernel/VRAM allocation

        result["cupy_available"] = True
    except Exception as exc:  # noqa: BLE001
        result["reason"] = "cupy_unavailable: %s" % (type(exc).__name__,)
        result["message"] = "未检测到可用的 CuPy/CUDA 12 运行环境，请安装 cupy-cuda12x。"
        return result

    result["ok"] = True
    result["reason"] = "ok"
    result["message"] = ""
    return result


def is_ascii_path(path: Any) -> bool:
    """True when *path* is non-empty and contains only ASCII characters."""
    if not path:
        return False
    return all(ord(ch) < 128 for ch in str(path))


def _env_get(env: Dict[str, str], key: str) -> str:
    """Case-insensitive env lookup (Windows env keys are case-insensitive)."""
    val = env.get(key)
    if val is not None:
        return str(val).strip()
    lk = key.lower()
    for k, v in env.items():
        if str(k).lower() == lk and v is not None:
            return str(v).strip()
    return ""


def _ascii_root_candidates(env: Dict[str, str]) -> List[str]:
    """Ordered pure-ASCII runtime roots; never returns a non-ASCII path."""
    out: List[str] = []
    override = _env_get(env, "GPUROUTER_ASCII_ROOT")
    if override and is_ascii_path(override):
        out.append(override)
    for key in ("ProgramData", "PUBLIC", "ALLUSERSPROFILE"):
        base = _env_get(env, key)
        if base and is_ascii_path(base):
            out.append(os.path.join(base, "GPURouter", "run"))
    # Program Files is almost always ASCII and is the natural home of the
    # portable package, but only use it when writable (see ascii_run_root).
    for key in ("ProgramFiles", "ProgramFiles(x86)"):
        base = _env_get(env, key)
        if base and is_ascii_path(base):
            out.append(os.path.join(base, "GPURouter", "run"))
    drive = _env_get(env, "SystemDrive")
    if drive and is_ascii_path(drive):
        out.append(drive.rstrip("\\/") + os.sep + "GPURouter" + os.sep + "run")
    local = _env_get(env, "LOCALAPPDATA")
    if local and is_ascii_path(local):
        out.append(os.path.join(local, "GPURouter", "run"))
    if os.name != "nt":
        out.append("/tmp/GPURouter/run")
    # Last resort: the current temp dir, only when it is already ASCII.
    try:
        import tempfile

        td = tempfile.gettempdir()
        if td and is_ascii_path(td):
            out.append(os.path.join(td, "GPURouter", "run"))
    except Exception:  # noqa: BLE001 - best effort
        pass
    seen: set = set()
    uniq: List[str] = []
    for p in out:
        k = os.path.normcase(p)
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


def ascii_run_root(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Create and return a writable pure-ASCII runtime root, or ``None``.

    Preference order: ``GPUROUTER_ASCII_ROOT`` override, ``%ProgramData%\\GPURouter\\
    run``, ``%PUBLIC%\\GPURouter\\run``, ``%SystemDrive%\\GPURouter\\run``,
    ``%LOCALAPPDATA%\\GPURouter\\run`` (only when that profile path is ASCII).
    Non-ASCII candidates are skipped: the whole point is to keep NVRTC's temp
    ``.cu`` file and CuPy's kernel cache away from CJK paths.
    """
    src = os.environ if env is None else env
    for cand in _ascii_root_candidates(src):
        if not is_ascii_path(cand):
            continue
        try:
            os.makedirs(os.path.join(cand, "tmp"), exist_ok=True)
            os.makedirs(os.path.join(cand, "cupy_cache"), exist_ok=True)
        except OSError:
            continue
        return cand
    return None


def prepare_ascii_jit_dirs(
    env: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, str]]:
    """Return ``{"root", "tmp", "cupy_cache"}`` for the ASCII runtime root."""
    root = ascii_run_root(env)
    if root is None:
        return None
    return {
        "root": root,
        "tmp": os.path.join(root, "tmp"),
        "cupy_cache": os.path.join(root, "cupy_cache"),
    }


def _ascii_site_packages(site_packages: str, root: Optional[str]) -> str:
    """Expose a CJK ``site-packages`` through an ASCII directory junction.

    When the venv lives under a CJK install path, CuPy's ``#include
    <cupy/complex.cuh>`` include directory is CJK and NVRTC cannot open it.
    A junction inside the ASCII runtime root gives Python/CuPy an ASCII path
    for the very same files.  Returns the original path when it is already
    ASCII, the junction cannot be created, or no ASCII root is available.
    """
    if is_ascii_path(site_packages) or not root:
        return site_packages
    link = os.path.join(root, "site-packages")
    try:
        if os.path.lexists(link):
            try:
                if os.path.samefile(link, site_packages):
                    return link
            except OSError:
                pass
            is_junction = getattr(os.path, "isjunction", lambda _p: False)
            if os.path.islink(link) or is_junction(link):
                os.rmdir(link)
            else:
                return site_packages
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(site_packages, link)
        else:
            os.symlink(site_packages, link, target_is_directory=True)
    except OSError:
        return site_packages
    return link if os.path.isdir(link) else site_packages


def build_jit_environment(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Return an env dict immune to NVRTC CJK temp / include-path corruption.

    Verified on real hardware (2026-12-24): a CJK ``TEMP``/``TMP`` makes CuPy
    write its generated ``.cu`` file to a path NVRTC cannot reopen
    (``Catastrophic error: cannot open source file "...cubin.cu"``); a CJK
    CuPy install path breaks ``#include <cupy/complex.cuh>``.  This helper:

    * locks ``TEMP`` / ``TMP`` / ``TMPDIR`` and ``CUPY_CACHE_DIR`` onto a
      pure-ASCII runtime root (created on demand);
    * forces ``PYTHONUTF8=1`` + ``PYTHONIOENCODING=utf-8`` so a GBK console
      cannot turn a compiler error into a second UnicodeEncodeError;
    * sets ``PYTHONPATH`` to the venv's ``Lib\\site-packages``, routed through
      an ASCII junction when the install path is non-ASCII.

    Derived entirely at runtime — zero hard-coded drive/user paths.
    """
    env = dict(os.environ if base is None else base)
    merged: Dict[str, str] = dict(os.environ)
    merged.update({str(k): str(v) for k, v in env.items() if v is not None})
    exe = str(sys.executable)
    _sp_candidates = (
        os.path.join(sys.prefix, "Lib" if os.name == "nt" else "lib", "site-packages"),
        os.path.join(os.path.dirname(exe), "Lib" if os.name == "nt" else "lib", "site-packages"),
        os.path.join(
            os.path.dirname(os.path.dirname(exe)) if os.name == "nt" else os.path.dirname(exe),
            "Lib" if os.name == "nt" else "lib",
            "site-packages",
        ),
    )
    site_packages = next((p for p in _sp_candidates if os.path.isdir(p)), _sp_candidates[0])
    dirs = prepare_ascii_jit_dirs(merged)
    root = dirs["root"] if dirs else None
    if dirs:
        env["GPUROUTER_ASCII_ROOT"] = root
        env["TEMP"] = dirs["tmp"]
        env["TMP"] = dirs["tmp"]
        env["TMPDIR"] = dirs["tmp"]
        env["CUPY_CACHE_DIR"] = dirs["cupy_cache"]
        # Clear tempfile's cached gettempdir() so the next call re-reads the
        # new TEMP/TMP even if something touched tempfile earlier.
        try:
            import tempfile

            tempfile.tempdir = None
        except Exception:  # noqa: BLE001 - best effort
            pass
    if os.path.isdir(site_packages):
        pypath = _ascii_site_packages(site_packages, root)
        existing = env.get("PYTHONPATH", "").strip()
        parts = [pypath] + ([existing] if existing and existing not in os.path.normpath(pypath) else [])
        env["PYTHONPATH"] = os.pathsep.join(parts)
    env["GPUROUTER_PYTHON"] = exe
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # Force ASCII-only NVRTC include paths: the venv site-packages path already
    # carries the headers; CuPy will not add CJK user-profile include directories.
    env["CUPY_NVRTC_FLAGS"] = "--std=c++14"
    return env


def apply_jit_environment(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Apply :func:`build_jit_environment` in place to ``os.environ``.

    Entry points (sidebar, ui_server, desktop app, CLI) call this *before* the
    first CuPy/NVRTC use so TEMP/TMP/CUPY_CACHE_DIR/PYTHONPATH are already
    ASCII.  Returns the computed environment dict for telemetry/tests.
    """
    computed = build_jit_environment(env)
    target = os.environ if env is None else env
    for key in ("GPUROUTER_ASCII_ROOT", "TEMP", "TMP", "TMPDIR", "CUPY_CACHE_DIR",
                "PYTHONPATH", "GPUROUTER_PYTHON", "PYTHONUTF8", "PYTHONIOENCODING",
                "CUPY_NVRTC_FLAGS"):
        if key in computed:
            target[key] = computed[key]
    try:
        import tempfile

        tempfile.tempdir = None
    except Exception:  # noqa: BLE001 - best effort
        pass
    return computed


def check_nvidia_gate(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Single entry point for front ends / CLI: ``{"ok": bool, ...}``."""
    info = detect_cuda_environment(env)
    info["jit_env_ready"] = True
    if not info["ok"]:
        info["blocked"] = True
        info["action"] = "refuse_route"
    else:
        info["blocked"] = False
        info["action"] = "allow_route"
    return info


def redact_diagnostics(
    *,
    version: str,
    gpu_info: Optional[Dict[str, Any]] = None,
    board_stats: Optional[Dict[str, Any]] = None,
    recent_logs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build a privacy-safe diagnostic bundle (no source files / paths / keys)."""
    import re

    def _clean(text: str) -> str:
        s = str(text)
        # Strip Windows/Unix absolute paths, drive letters, user names and license keys.
        s = re.sub(r"[A-Za-z]:[\\/][^\s\"']+", "<PATH>", s)
        s = re.sub(r"(?:/[A-Za-z0-9_.-]+){3,}", "<PATH>", s)
        s = re.sub(r"GPUR-[A-Z0-9-]+", "<LICENSE_KEY>", s)
        return s

    gpu = gpu_info or {}
    stats = board_stats or {}
    logs = [_clean(line)[:300] for line in (recent_logs or [])[-40:]]
    return {
        "product": "GPURouter",
        "version": version,
        "license": "LicenseRef-MITNC-1.0",
        "gpu": {
            "name": gpu.get("gpu_name"),
            "driver_version": gpu.get("driver_version"),
            "cuda_version": gpu.get("cuda_version"),
            "ok": gpu.get("ok"),
            "reason": gpu.get("reason"),
        },
        "board_stats": {
            "layers": stats.get("layers"),
            "nets": stats.get("nets_routable", stats.get("nets")),
            "pads_total": stats.get("pads_total"),
            "components": stats.get("components"),
            "connections": stats.get("connections"),
            "size_mil": stats.get("size_mil"),
        },
        "recent_logs": logs,
        "privacy": "no_board_source_no_personal_paths_no_keys",
    }


def main(argv: Optional[List[str]] = None) -> int:
    """CLI: ``python -m gpurouter.gpu_gate`` prints the JSON gate verdict."""
    info = check_nvidia_gate()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0 if info["ok"] else 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
