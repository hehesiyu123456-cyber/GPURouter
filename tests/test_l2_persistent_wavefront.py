"""L2 · GPUROUTER_L2_PERSISTENT opt-in equivalence gate.

The switch is default OFF (0).  When ON, the per-net wavefront runs as ONE
device-side queue-driven persistent kernel (``wf_seed_queue`` +
``wf_queue_persistent``) instead of the host's
``for it in range(eff_max_iters): launch relax`` loop.  The tests prove the
produced path is *identical* to the default path on the same inputs, so the
switch can be enabled for A/B without changing routing outcome.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _run(flag: str, cases):
    from gpurouter.gpu.context import ComputeContext
    from gpurouter.gpu.kernels import FusedWavefrontSolver

    ctx = ComputeContext(prefer_gpu=True)
    if not ctx.use_gpu:
        pytest.skip("CUDA not available")
    cp = ctx.xp
    nl, ny, nx = 4, 200, 200
    rng = np.random.default_rng(23)
    Z = lambda sh, dt: cp.zeros(sh, dt)  # noqa: E731
    hp = Z((nl, ny, nx), cp.uint8); hh = Z((ny, nx), cp.uint8)
    sn = Z((nl, ny, nx), cp.int16); sw = Z((nl, ny, nx), cp.int16); sv = Z((ny, nx), cp.int16)
    dt = Z((nl, ny, nx), cp.int16); dv = Z((ny, nx), cp.int16); dd = Z((ny, nx), cp.int16)
    to = Z((nl, ny, nx), cp.uint8); ov = Z((ny, nx), cp.uint8); h = cp.ones((nl, ny, nx), cp.float32)
    hp[rng.random((nl, ny, nx)) < 0.2] = 1
    sn[rng.random((nl, ny, nx)) < 0.08] = 1

    out = []
    os.environ["GPUROUTER_FAST_WAVEFRONT"] = "1"
    if flag:
        os.environ["GPUROUTER_L2_PERSISTENT"] = flag
    else:
        os.environ.pop("GPUROUTER_L2_PERSISTENT", None)
    try:
        for src, tgt, roi, vc, pf, sh in cases:
            s = FusedWavefrontSolver(ctx, nl, ny, nx, 2.0)
            all_t = cp.concatenate([src, tgt], 0)
            to.fill(0); to[all_t[:, 0], all_t[:, 2], all_t[:, 1]] = 1
            ov.fill(0)
            out.append(s.route_resident_gpu(src, tgt, hp, hh, sn, sw, sv, dt, dv, dd, to, ov, h,
                                            vc, pf, 1.0, sh, roi))
    finally:
        os.environ.pop("GPUROUTER_L2_PERSISTENT", None)
        os.environ.pop("GPUROUTER_FAST_WAVEFRONT", None)
    return out


def test_l2_persistent_path_identical() -> None:
    from gpurouter.gpu.context import ComputeContext
    ctx = ComputeContext(prefer_gpu=True)
    if not ctx.use_gpu:
        pytest.skip("CUDA not available")
    cp = ctx.xp
    rng = np.random.default_rng(23)
    nl, ny, nx = 4, 200, 200
    cases = []
    for _ in range(8):
        sx, sy = int(rng.integers(0, nx)), int(rng.integers(0, ny))
        dx, dy = int(rng.integers(0, nx)), int(rng.integers(0, ny))
        m = int(rng.integers(30, 120))
        roi = (max(0, min(sx, dx) - m), max(0, min(sy, dy) - m),
               min(nx - 1, max(sx, dx) + m), min(ny - 1, max(sy, dy) + m))
        src = cp.asarray([[int(l), sx, sy] for l in rng.choice(nl, 2, replace=False)], cp.int32)
        tgt = cp.asarray([[int(l), dx, dy] for l in rng.choice(nl, 2, replace=False)], cp.int32)
        cases.append((src, tgt, roi, float(rng.uniform(30, 120)), float(rng.uniform(0, 2)),
                      bool(rng.integers(0, 2))))

    legacy = _run("", cases)
    l2 = _run("1", cases)
    assert len(legacy) == len(l2) == len(cases)
    for a, b in zip(legacy, l2):
        assert a == b
    assert any(p is None for p in legacy) or all(p is not None for p in legacy)
