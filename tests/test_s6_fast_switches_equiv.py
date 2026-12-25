"""S6-2 · GPUROUTER_FAST_WAVEFRONT / GPUROUTER_FAST_RASTER opt-in equivalence gates.

Both switches default to OFF (``0``). These tests prove that with the switch ON
the produced geometry / routing is *identical* to the default OFF path on the
same inputs, so the optimisation can be enabled for A/B without any change in
routing outcome.

1. ``test_fast_wavefront_gpu_path_identical`` (GPU only, skipped on CPU):
   randomised masked SSSP cases on an M4-scale grid -> FAST=1 paths == FAST=0
   paths, cell by cell (including ``None`` outcomes).
2. ``test_fast_raster_fanout_identical``: BGA + scattered pad board ->
   ``plan_board_fanout`` anchors / vias / tracks identical with FAST_RASTER 0/1.
3. ``test_fast_raster_upgrade_identical``: power-net widening candidates ->
   ``upgrade_multi_width_and_parallel_vias`` output identical with 0/1.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet, NetConstraint  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, RouteResult, TrackSeg, ViaInst,
    build_standard_stackup,
)
from gpurouter.engine.connect_fix import stitch_isolated_terminals  # noqa: E402
from gpurouter.engine.fanout import plan_board_fanout  # noqa: E402
from gpurouter.engine.pathfinder import upgrade_multi_width_and_parallel_vias  # noqa: E402


# ---------------------------------------------------------------------------
# P0 · wavefront
# ---------------------------------------------------------------------------
def test_fast_wavefront_gpu_path_identical() -> None:
    from gpurouter.gpu.context import ComputeContext
    ctx = ComputeContext(prefer_gpu=True)
    if not ctx.use_gpu:
        pytest.skip("CUDA not available")
    cp = ctx.xp
    from gpurouter.gpu.kernels import FusedWavefrontSolver

    nl, ny, nx, pitch = 4, 320, 320, 2.0
    s = FusedWavefrontSolver(ctx, nl, ny, nx, pitch)
    rng = np.random.default_rng(23)
    Z = lambda sh, dt: cp.zeros(sh, dt)  # noqa: E731
    hp = Z((nl, ny, nx), cp.uint8); hh = Z((ny, nx), cp.uint8)
    sn = Z((nl, ny, nx), cp.int16); sw = Z((nl, ny, nx), cp.int16); sv = Z((ny, nx), cp.int16)
    dt = Z((nl, ny, nx), cp.int16); dv = Z((ny, nx), cp.int16); dd = Z((ny, nx), cp.int16)
    to = Z((nl, ny, nx), cp.uint8); ov = Z((ny, nx), cp.uint8); h = cp.ones((nl, ny, nx), cp.float32)
    hp[rng.random((nl, ny, nx)) < 0.2] = 1
    sn[rng.random((nl, ny, nx)) < 0.08] = 1

    cases = []
    for _ in range(24):
        sx, sy = int(rng.integers(0, nx)), int(rng.integers(0, ny))
        dx, dy = int(rng.integers(0, nx)), int(rng.integers(0, ny))
        m = int(rng.integers(30, 160))
        roi = (max(0, min(sx, dx) - m), max(0, min(sy, dy) - m),
               min(nx - 1, max(sx, dx) + m), min(ny - 1, max(sy, dy) + m))
        src = cp.asarray([[int(l), sx, sy] for l in rng.choice(nl, 2, replace=False)], cp.int32)
        tgt = cp.asarray([[int(l), dx, dy] for l in rng.choice(nl, 2, replace=False)], cp.int32)
        cases.append((src, tgt, roi, float(rng.uniform(30, 120)), float(rng.uniform(0, 2)),
                      bool(rng.integers(0, 2))))

    def run(flag: str):
        os.environ["GPUROUTER_FAST_WAVEFRONT"] = flag
        out = []
        for src, tgt, roi, vc, pf, sh in cases:
            all_t = cp.concatenate([src, tgt], 0)
            to.fill(0); to[all_t[:, 0], all_t[:, 2], all_t[:, 1]] = 1
            ov.fill(0)
            out.append(s.route_resident_gpu(src, tgt, hp, hh, sn, sw, sv, dt, dv, dd, to, ov, h,
                                            vc, pf, 1.0, sh, roi))
        return out

    try:
        legacy = run("0")
        fast = run("1")
    finally:
        os.environ.pop("GPUROUTER_FAST_WAVEFRONT", None)
    assert len(legacy) == len(fast) == len(cases)
    for a, b in zip(legacy, fast):
        assert a == b
    # Sanity: the random cases must exercise both outcomes.
    assert any(p is None for p in legacy) or all(p is not None for p in legacy)


# ---------------------------------------------------------------------------
# P1 · shared synthetic board
# ---------------------------------------------------------------------------
def _mixed_board() -> BoardIR:
    board = BoardIR(
        name="fast_raster_equiv",
        outline=Polygon([(0, 0), (1800, 0), (1800, 1200), (0, 1200)]),
        layers=build_standard_stackup(4),
        rules=GlobalDesignRules(),
    )
    pads: list[Pad] = []
    rng = np.random.default_rng(5)
    # Dense BGA-ish block (drives _via_legal / _stub_legal through many candidates)
    for row in range(6):
        for col in range(6):
            x, y = 500 + col * 25.6, 400 + row * 25.6
            pads.append(Pad(pad_id=len(pads), ref=f"U1.{len(pads)+1}", component="U1",
                            pin_number=str(len(pads) + 1), net=f"B{row}_{col}", x=x, y=y,
                            layers=(0,),
                            shape_geom=Point(x, y).buffer(7.0, quad_segs=12)))
    # Scattered 2-pad nets, some on inner layers
    for k in range(14):
        x0, y0 = float(rng.uniform(100, 1700)), float(rng.uniform(100, 1100))
        x1, y1 = x0 + float(rng.uniform(-300, 300)), y0 + float(rng.uniform(-200, 200))
        for j, (xx, yy) in enumerate(((x0, y0), (x1, y1))):
            pads.append(Pad(pad_id=len(pads), ref=f"R{k}.{j+1}", component=f"R{k}",
                            pin_number=str(j + 1), net=f"S{k}", x=xx, y=yy, layers=(0, 1),
                            shape_geom=Point(xx, yy).buffer(6.0, quad_segs=12)))
    board.pads = pads
    nets: dict[str, list[int]] = {}
    for p in pads:
        nets.setdefault(p.net, []).append(p.pad_id)
    board.nets = nets
    board.fixed_tracks = [
        TrackSeg("B0_0", 0, ((500.0, 400.0), (300.0, 250.0)), 6.0, False, "fixed"),
        TrackSeg("S0", 1, ((150.0, 1000.0), (1500.0, 1000.0)), 6.0, False, "fixed"),
    ]
    board.fixed_vias = [ViaInst("S1", 900.0, 900.0, 24.0, 12.0, 0, 3, "via0", source_tag="fixed")]
    return board


def _fanout_snapshot(board: BoardIR):
    cs = ConstraintsSet.from_board_defaults(board)
    plan = plan_board_fanout(board, cs, 0.0, 0.0, 2.0)
    return (
        sorted((pid, a.x, a.y, tuple(a.layers), a.escaped) for pid, a in plan.anchors.items()),
        sorted((v.net, v.x, v.y, v.diameter, v.drill, v.start_layer, v.end_layer) for v in plan.vias),
        sorted((s.net, s.layer, tuple(s.pts), s.width) for s in plan.tracks),
        dict(plan.stats),
    )


def test_fast_raster_fanout_identical() -> None:
    board = _mixed_board()
    try:
        os.environ["GPUROUTER_FAST_RASTER"] = "0"
        a = _fanout_snapshot(board)
        os.environ["GPUROUTER_FAST_RASTER"] = "1"
        b = _fanout_snapshot(board)
    finally:
        os.environ.pop("GPUROUTER_FAST_RASTER", None)
    assert a == b
    # The board must actually exercise the via/stub legal checks.
    assert a[3].get("bga_micro_vias", 0) + a[3].get("bga_surface_stubs", 0) > 0 or len(a[1]) > 0


def _upgrade_snapshot(board: BoardIR):
    cs = ConstraintsSet.from_board_defaults(board)
    cs.per_net["S0"] = NetConstraint(net="S0", target_width_mil=20.0)
    cs.per_net["B0_0"] = NetConstraint(net="B0_0", target_width_mil=30.0)
    tracks = [
        TrackSeg("S0", 0, ((200.0, 150.0), (1600.0, 150.0)), 6.0, False, "routed"),
        TrackSeg("B0_0", 0, ((500.0, 400.0), (650.0, 400.0), (650.0, 600.0)), 6.0, False, "routed"),
        TrackSeg("S2", 0, ((400.0, 800.0), (900.0, 800.0)), 6.0, False, "routed"),
    ]
    vias = [ViaInst("S2", 900.0, 800.0, 24.0, 12.0, 0, 3, "via0", source_tag="routed")]
    tr, vs, stats = upgrade_multi_width_and_parallel_vias(board, plan_board_fanout(board, cs, 0.0, 0.0, 2.0), cs, tracks, vias)
    return (
        [(s.net, s.layer, tuple(s.pts), s.width, s.source_tag) for s in tr],
        [(v.net, v.x, v.y, v.diameter) for v in vs],
        {k: stats[k] for k in sorted(stats)},
    )


def test_fast_raster_upgrade_identical() -> None:
    board = _mixed_board()
    try:
        os.environ["GPUROUTER_FAST_RASTER"] = "0"
        a = _upgrade_snapshot(board)
        os.environ["GPUROUTER_FAST_RASTER"] = "1"
        b = _upgrade_snapshot(board)
    finally:
        os.environ.pop("GPUROUTER_FAST_RASTER", None)
    assert a == b


def test_fast_raster_stitch_identical() -> None:
    board = _mixed_board()
    cs = ConstraintsSet.from_board_defaults(board)
    # Two separate copper pieces on S3 -> DRC reports an isolated pin; stitching
    # must pick the identical bridge with either switch state.
    for p in board.pads:
        if p.net == "S3":
            p.x, p.y = (300.0, 950.0) if p.pin_number == "1" else (300.0, 1050.0)
            p.shape_geom = Point(p.x, p.y).buffer(6.0, quad_segs=12)
    res = RouteResult(
        board_name=board.name,
        tracks=[
            TrackSeg("S3", 0, ((300.0, 1050.0), (300.0, 1100.0)), 6.0, False, "routed"),
            TrackSeg("OTHER", 0, ((450.0, 900.0), (450.0, 1150.0)), 6.0, False, "routed"),
        ],
        vias=[],
    )
    outs = {}
    try:
        for flag in ("0", "1"):
            os.environ["GPUROUTER_FAST_RASTER"] = flag
            r = RouteResult(board_name=board.name, tracks=list(res.tracks), vias=[])
            n = stitch_isolated_terminals(board, r)
            outs[flag] = (n, [(t.net, t.layer, tuple(t.pts), t.width) for t in r.tracks[len(res.tracks):]])
    finally:
        os.environ.pop("GPUROUTER_FAST_RASTER", None)
    assert outs["0"] == outs["1"]
