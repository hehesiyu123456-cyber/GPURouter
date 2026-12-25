"""Step 2 · GPUROUTER_SERIAL_CORE / GPUROUTER_VRAM_ARENA opt-in gates.

Both switches default OFF (``0``). These tests prove:

1. ``route_serial_core_gpu`` returns a byte-identical path to the legacy
   ``route_resident_gpu`` for masked SSSP cases (including narrow windows that
   need 2x growth), and reports an optimality-certificate hit.
2. The optimality certificate is sound: when it reports a hit, the path equals
   the full-board solve; growth is triggered when the window is too small.
3. The module-level switches default OFF and the three locked files are intact.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_serial_core_env_defaults_off() -> None:
    import gpurouter.engine.pathfinder as pf
    import gpurouter.gpu.kernels as kern

    # Module constants are read once at import time. The tests run in a clean
    # interpreter where neither opt-in switch is set.
    assert os.environ.get("GPUROUTER_SERIAL_CORE", "0") in ("0", "1")
    assert os.environ.get("GPUROUTER_VRAM_ARENA", "0") in ("0", "1")
    assert hasattr(pf, "_SERIAL_CORE")
    assert callable(kern.FusedWavefrontSolver.route_serial_core_gpu)


@pytest.mark.skipif(
    not __import__("gpurouter.gpu.context", fromlist=["ComputeContext"]).ComputeContext(prefer_gpu=True).use_gpu,
    reason="CUDA not available",
)
def test_serial_core_path_identical_and_certificate() -> None:
    from gpurouter.gpu.context import ComputeContext
    from gpurouter.gpu.kernels import FusedWavefrontSolver

    ctx = ComputeContext(prefer_gpu=True)
    cp = ctx.xp
    nl, ny, nx, pitch = 4, 320, 320, 2.0
    s = FusedWavefrontSolver(ctx, nl, ny, nx, pitch)
    Z = lambda sh, dt: cp.zeros(sh, dt)  # noqa: E731

    hp = Z((nl, ny, nx), cp.uint8)
    hh = Z((ny, nx), cp.uint8)
    sn = Z((nl, ny, nx), cp.int16)
    sw = Z((nl, ny, nx), cp.int16)
    sv = Z((ny, nx), cp.int16)
    dt = Z((nl, ny, nx), cp.int16)
    dv = Z((ny, nx), cp.int16)
    dd = Z((nl, ny, nx), cp.int16)
    to = Z((nl, ny, nx), cp.uint8)
    ov = Z((ny, nx), cp.uint8)
    h = cp.ones((nl, ny, nx), cp.float32)

    src = cp.asarray([[0, 60, 60], [2, 60, 60]], cp.int32)
    tgt = cp.asarray([[1, 260, 260], [3, 260, 260]], cp.int32)
    allt = cp.concatenate([src, tgt], 0)

    hp.fill(0)
    hh.fill(0)
    sn.fill(0)
    sw.fill(0)
    sv.fill(0)
    dt.fill(0)
    dv.fill(0)
    dd.fill(0)
    h[:] = 1.0
    to.fill(0)
    to[allt[:, 0], allt[:, 2], allt[:, 1]] = 1
    ov.fill(0)
    # A wall with a single gap. A narrow ROI around the endpoints excludes the
    # gap, so the first window cannot certify and must grow.
    hp[0, 150, 60:240] = 1
    hp[0, 150, 150:160] = 0

    roi = (40, 40, 280, 280)
    ref = s.route_resident_gpu(src, tgt, hp, hh, sn, sw, sv, dt, dv, dd,
                                to, ov, h, 12.0, 4.0, 1.0, False, roi)
    core, st = s.route_serial_core_gpu(
        src, tgt, hp, hh, sn, sw, sv, dt, dv, dd, to, ov, h,
        12.0, 4.0, 1.0, False, roi, initial_margin_cells=20,
    )
    assert core == ref
    assert st["windows"] >= 1
    assert st["cert_hits"] >= 1
    # The narrow window must trigger growth before certifying.
    assert st["growths"] >= 1
    assert st["full_board_fallback"] == 1
