# -*- coding: utf-8 -*-
"""Build-time CUDA C -> PTX compiler using NVRTC DLL via ctypes.

SPDX-License-Identifier: LicenseRef-MITNC-1.0

Reads CUDA C source strings from the read-only GPURouter v2.4.0 reference tree,
writes standalone `.cu` files under `crates/gpurouter-cuda/kernels/`, compiles
each `.cu` with `nvrtc64_120_0.dll` (`--gpu-architecture=compute_75`) into
`crates/gpurouter-cuda/ptx/*.ptx`, and emits `compile_log.txt` plus
`kernel_inventory.json`.

Runtime binaries NEVER load NVRTC or Python; the emitted `.ptx` files are
embedded into `gpurouter-cuda` via `include_str!` and JIT-loaded by the
system NVIDIA driver (`nvcuda.dll`).
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V24_ROOT = Path(r"PUBLIC_FIXTURE_PATH")
NVRTC_BIN = Path(
    r"PUBLIC_FIXTURE_PATH"
)
NVRTC_DLL = NVRTC_BIN / "nvrtc64_120_0.dll"

KERNELS_DIR = ROOT / "crates" / "gpurouter-cuda" / "kernels"
PTX_DIR = ROOT / "crates" / "gpurouter-cuda" / "ptx"

NVRTC_ARCH_OPTION = "--gpu-architecture=compute_61"


def resolve_nvrtc_bin() -> tuple[Path, Path]:
    candidates = [
        Path(r"E:\gpurouter\.venv\Lib\site-packages\nvidia\cuda_nvrtc\bin"),
        Path(r"PUBLIC_FIXTURE_PATH"),
        NVRTC_BIN,
    ]
    for d in candidates:
        dll = d / "nvrtc64_120_0.dll"
        if dll.is_file():
            return d, dll
    raise FileNotFoundError("Missing nvrtc64_120_0.dll in all known candidate locations")


def extract_string_const(py_path: Path, var_name: str) -> str:
    """Parse a Python module via AST and return the literal value of `var_name`."""
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == var_name:
                    val = ast.literal_eval(node.value)
                    if not isinstance(val, str):
                        raise TypeError(f"{py_path}:{var_name} is not a str")
                    return val
    raise KeyError(f"Constant {var_name!r} not found in {py_path}")


def extract_fp32_preamble(cuda_src: str) -> str:
    """Extract the `W5_FINITE_MAX` / `dist_t` / `w5_dist_in` / `w5_dist_out` block."""
    marker = 'extern "C" __global__'
    idx = cuda_src.find(marker)
    if idx < 0:
        raise RuntimeError("Could not find first kernel marker in _CUDA_SRC")
    return cuda_src[:idx].rstrip() + "\n\n"


def list_cuda_globals(cu_source: str) -> list[str]:
    return re.findall(r'extern\s+"C"\s+__global__\s*\n?\s*void\s+(\w+)\s*\(', cu_source)


def list_ptx_entries(ptx_text: str) -> list[str]:
    return re.findall(r"\.visible\s+\.entry\s+(\w+)\s*\(", ptx_text)


class NvrtcCompiler:
    def __init__(self, bin_dir: Path, dll_path: Path) -> None:
        if not dll_path.is_file():
            raise FileNotFoundError(f"Missing NVRTC DLL: {dll_path}")
        self._dll_dir_handle = os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        builtins_dll = bin_dir / "nvrtc-builtins64_129.dll"
        if builtins_dll.is_file():
            self._builtins_lib = ctypes.CDLL(str(builtins_dll))
        self.lib = ctypes.CDLL(str(dll_path))

        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_int = ctypes.c_int
        c_size_t = ctypes.c_size_t

        self.lib.nvrtcVersion.argtypes = [ctypes.POINTER(c_int), ctypes.POINTER(c_int)]
        self.lib.nvrtcVersion.restype = c_int

        self.lib.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(c_void_p),
            c_char_p,
            c_char_p,
            c_int,
            ctypes.POINTER(c_char_p),
            ctypes.POINTER(c_char_p),
        ]
        self.lib.nvrtcCreateProgram.restype = c_int

        self.lib.nvrtcCompileProgram.argtypes = [
            c_void_p,
            c_int,
            ctypes.POINTER(c_char_p),
        ]
        self.lib.nvrtcCompileProgram.restype = c_int

        self.lib.nvrtcGetProgramLogSize.argtypes = [c_void_p, ctypes.POINTER(c_size_t)]
        self.lib.nvrtcGetProgramLogSize.restype = c_int

        self.lib.nvrtcGetProgramLog.argtypes = [c_void_p, c_char_p]
        self.lib.nvrtcGetProgramLog.restype = c_int

        self.lib.nvrtcGetPTXSize.argtypes = [c_void_p, ctypes.POINTER(c_size_t)]
        self.lib.nvrtcGetPTXSize.restype = c_int

        self.lib.nvrtcGetPTX.argtypes = [c_void_p, c_char_p]
        self.lib.nvrtcGetPTX.restype = c_int

        self.lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_void_p)]
        self.lib.nvrtcDestroyProgram.restype = c_int

        self.lib.nvrtcGetErrorString.argtypes = [c_int]
        self.lib.nvrtcGetErrorString.restype = c_char_p

    def version(self) -> tuple[int, int]:
        maj, minor = ctypes.c_int(0), ctypes.c_int(0)
        rc = self.lib.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minor))
        if rc != 0:
            raise RuntimeError(f"nvrtcVersion failed: {self.err(rc)}")
        return maj.value, minor.value

    def err(self, code: int) -> str:
        s = self.lib.nvrtcGetErrorString(code)
        return s.decode("utf-8", errors="replace") if s else f"nvrtc_error_{code}"

    def compile_to_ptx(self, name: str, source: str, options: list[str]) -> tuple[str, str]:
        prog = ctypes.c_void_p()
        src_b = source.encode("utf-8")
        name_b = name.encode("utf-8")
        rc = self.lib.nvrtcCreateProgram(
            ctypes.byref(prog), src_b, name_b, 0, None, None
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram({name}) failed: {self.err(rc)}")
        try:
            opt_bytes = [o.encode("utf-8") for o in options]
            opt_arr = (ctypes.c_char_p * len(opt_bytes))(*opt_bytes)
            comp_rc = self.lib.nvrtcCompileProgram(prog, len(opt_bytes), opt_arr)

            log_size = ctypes.c_size_t(0)
            self.lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
            log_buf = ctypes.create_string_buffer(max(1, log_size.value))
            self.lib.nvrtcGetProgramLog(prog, log_buf)
            log_text = log_buf.value.decode("utf-8", errors="replace").strip()

            if comp_rc != 0:
                raise RuntimeError(
                    f"nvrtcCompileProgram({name}) failed: {self.err(comp_rc)}\n{log_text}"
                )

            ptx_size = ctypes.c_size_t(0)
            rc = self.lib.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
            if rc != 0:
                raise RuntimeError(f"nvrtcGetPTXSize({name}) failed: {self.err(rc)}")
            ptx_buf = ctypes.create_string_buffer(ptx_size.value)
            rc = self.lib.nvrtcGetPTX(prog, ptx_buf)
            if rc != 0:
                raise RuntimeError(f"nvrtcGetPTX({name}) failed: {self.err(rc)}")
            ptx_text = ptx_buf.value.decode("utf-8")
            return ptx_text, log_text
        finally:
            self.lib.nvrtcDestroyProgram(ctypes.byref(prog))


def main() -> int:
    KERNELS_DIR.mkdir(parents=True, exist_ok=True)
    PTX_DIR.mkdir(parents=True, exist_ok=True)

    from_kernels = "--from-kernels" in sys.argv[1:] or not V24_ROOT.is_dir()
    if from_kernels:
        units = [
            {
                "stem": "wavefront_core",
                "source_origin": "crates/gpurouter-cuda/kernels/wavefront_core.cu",
                "cu": (KERNELS_DIR / "wavefront_core.cu").read_text(encoding="utf-8"),
                "options": [NVRTC_ARCH_OPTION],
            },
            {
                "stem": "wavefront_dir_v22",
                "source_origin": "crates/gpurouter-cuda/kernels/wavefront_dir_v22.cu",
                "cu": (KERNELS_DIR / "wavefront_dir_v22.cu").read_text(encoding="utf-8"),
                "options": [NVRTC_ARCH_OPTION],
            },
            {
                "stem": "wavefront_dir_v24",
                "source_origin": "crates/gpurouter-cuda/kernels/wavefront_dir_v24.cu",
                "cu": (KERNELS_DIR / "wavefront_dir_v24.cu").read_text(encoding="utf-8"),
                "options": [NVRTC_ARCH_OPTION],
            },
        ]
    else:
        kernels_py = V24_ROOT / "gpurouter" / "gpu" / "kernels.py"
        v22_dir_py = V24_ROOT / "gpurouter" / "engine" / "v22_dir_wavefront.py"
        v24_dir_py = V24_ROOT / "gpurouter" / "engine" / "_v24_gpu_wavefront_cb.py"

        core_src = extract_string_const(kernels_py, "_CUDA_SRC")
        dir_v22_src = extract_string_const(v22_dir_py, "DIR_CUDA_SRC")
        dir_v24_src = extract_string_const(v24_dir_py, "_V24_DIR_KERNEL_SRC")
        preamble = extract_fp32_preamble(core_src)

        header = (
            "// SPDX-License-Identifier: LicenseRef-MITNC-1.0\n"
            "// Auto-extracted by tools/compile_ptx.py (build-time only).\n"
        )

        units = [
            {
                "stem": "wavefront_core",
                "source_origin": "gpurouter/gpu/kernels.py:_CUDA_SRC",
                "cu": header + core_src.lstrip("\n"),
                "options": [NVRTC_ARCH_OPTION],
            },
            {
                "stem": "wavefront_dir_v22",
                "source_origin": "gpurouter/engine/v22_dir_wavefront.py:DIR_CUDA_SRC",
                "cu": header + preamble + dir_v22_src.lstrip("\n"),
                "options": [NVRTC_ARCH_OPTION],
            },
            {
                "stem": "wavefront_dir_v24",
                "source_origin": "gpurouter/engine/_v24_gpu_wavefront_cb.py:_V24_DIR_KERNEL_SRC",
                "cu": header + dir_v24_src.lstrip("\n"),
                "options": [NVRTC_ARCH_OPTION],
            },
        ]

    nvrtc_bin, nvrtc_dll = resolve_nvrtc_bin()
    compiler = NvrtcCompiler(nvrtc_bin, nvrtc_dll)
    nvrtc_major, nvrtc_minor = compiler.version()
    print(f"NVRTC version: {nvrtc_major}.{nvrtc_minor} ({nvrtc_dll.name})")

    log_lines = [
        f"NVRTC version: {nvrtc_major}.{nvrtc_minor}",
        f"NVRTC DLL: {nvrtc_dll}",
        f"Architecture option: {NVRTC_ARCH_OPTION}",
        "",
    ]
    inventory = {
        "nvrtc_version": f"{nvrtc_major}.{nvrtc_minor}",
        "arch_option": NVRTC_ARCH_OPTION,
        "modules": [],
        "total_kernels": 0,
    }

    for unit in units:
        stem = unit["stem"]
        cu_path = KERNELS_DIR / f"{stem}.cu"
        ptx_path = PTX_DIR / f"{stem}.ptx"
        cu_text = unit["cu"]
        cu_path.write_text(cu_text, encoding="utf-8", newline="\n")

        expected_kernels = list_cuda_globals(cu_text)
        ptx_text, comp_log = compiler.compile_to_ptx(
            f"{stem}.cu", cu_text, unit["options"]
        )
        ptx_path.write_text(ptx_text, encoding="utf-8", newline="\n")
        ptx_entries = list_ptx_entries(ptx_text)

        missing = [k for k in expected_kernels if k not in ptx_entries]
        if missing:
            raise RuntimeError(f"{stem}.ptx missing expected entries: {missing}")

        cu_bytes = cu_path.stat().st_size
        ptx_bytes = ptx_path.stat().st_size
        ptx_sha256 = hashlib.sha256(ptx_path.read_bytes()).hexdigest()
        cu_sha256 = hashlib.sha256(cu_path.read_bytes()).hexdigest()

        print(
            f"  [OK] {stem}.cu ({cu_bytes} B) -> {stem}.ptx ({ptx_bytes} B), "
            f"{len(ptx_entries)} kernels, log={len(comp_log)} chars"
        )
        log_lines.append(f"=== {stem} ===")
        log_lines.append(f"Origin: {unit['source_origin']}")
        log_lines.append(f"Options: {' '.join(unit['options'])}")
        log_lines.append(f"CU bytes: {cu_bytes} (sha256={cu_sha256})")
        log_lines.append(f"PTX bytes: {ptx_bytes} (sha256={ptx_sha256})")
        log_lines.append(f"Kernels ({len(ptx_entries)}): {', '.join(ptx_entries)}")
        log_lines.append("Compiler log: " + (comp_log if comp_log else "<empty: 0 errors, 0 warnings>"))
        log_lines.append("")

        inventory["modules"].append(
            {
                "stem": stem,
                "origin": unit["source_origin"],
                "cu_file": f"crates/gpurouter-cuda/kernels/{stem}.cu",
                "ptx_file": f"crates/gpurouter-cuda/ptx/{stem}.ptx",
                "cu_bytes": cu_bytes,
                "cu_sha256": cu_sha256,
                "ptx_bytes": ptx_bytes,
                "ptx_sha256": ptx_sha256,
                "options": unit["options"],
                "warnings": comp_log,
                "kernels": ptx_entries,
            }
        )
        inventory["total_kernels"] += len(ptx_entries)

    (PTX_DIR / "compile_log.txt").write_text("\n".join(log_lines), encoding="utf-8", newline="\n")
    (PTX_DIR / "kernel_inventory.json").write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Total kernels compiled: {inventory['total_kernels']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
