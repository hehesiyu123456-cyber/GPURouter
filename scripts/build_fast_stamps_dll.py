"""P1-C · build gpurouter/native/_fast_stamps.dll with plain gcc -O3 -shared.

No MSVC / Python headers required (ctypes C ABI).  Usage:
  python scripts/build_fast_stamps_dll.py
Set GCC / output via env if needed: GPUROUTER_GCC, GPUROUTER_FAST_STAMPS_DLL.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "gpurouter", "native", "fast_stamps.c")


def main() -> int:
    gcc = os.environ.get("GPUROUTER_GCC", "gcc")
    if shutil.which(gcc) is None:
        print(f"gcc not found: {gcc}", file=sys.stderr)
        return 2
    out = os.environ.get(
        "GPUROUTER_FAST_STAMPS_DLL",
        os.path.join(ROOT, "gpurouter", "native", "_fast_stamps.dll"),
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = [gcc, "-O3", "-std=c99", "-shared", "-o", out, SRC]
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    if rc == 0:
        print(f"built: {out} ({os.path.getsize(out)} bytes)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
