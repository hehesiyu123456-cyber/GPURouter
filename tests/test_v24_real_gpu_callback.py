# -*- coding: utf-8 -*-
"""Real RTX 3070 GPU tests for v2.4 ``FusedWavefrontGpuCallback``."""
from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

import pytest
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpurouter.core.ir import BoardIR, GlobalDesignRules, LayerSpec, Pad, RouteResult  # noqa: E402
from gpurouter.drc import check_board_drc  # noqa: E402
from gpurouter.engine._v24_gpu_wavefront_cb import (  # noqa: E402
    FusedWavefrontGpuCallback,
    GrP2WaveCell,
    attach_path_to_result,
    decode_path_word,
    encode_path_word,
)


def _gpu_used_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip().splitlines()[0]
    return float(out.strip())


def _build_4l_diagonal_via_maze(nl: int = 4, ny: int = 48, nx: int = 48, pitch: float = 2.0):
    """Build a 4L maze requiring BOTH a layer-change via AND 45-degree diagonal detour.

    - Layer 0 has a solid vertical wall at gx == 24 (y in 0..47), blocking straight X travel
      AND a diagonal-only gate on Layer 1 at y == 24 forcing a 45-degree shift.
    - Source is at (layer=0, gy=10, gx=10).
    - Target is at (layer=3, gy=34, gx=36) (forces via change + diagonal travel).
    - Via hole is ONLY allowed in a small window around (gy=16, gx=18) so any
      single-layer Manhattan greedy solver cannot solve it.
    """
    rows = []
    for l in range(nl):
        for gy in range(ny):
            for gx in range(nx):
                blocked = 0
                if l == 0 and gx == 24:
                    blocked = 1
                if l in (1, 2) and gy == 24:
                    # Leave a narrow diagonal slit around x == 26..30.
                    if not (26 <= gx <= 30):
                        blocked = 1
                # Outer margin blocked to keep board edge clearance clean.
                if gx < 4 or gx >= nx - 4 or gy < 4 or gy >= ny - 4:
                    blocked = 1
                c = GrP2WaveCell()
                c.layer = l
                c.gy = gy
                c.gx = gx
                c.heading = 0  # planar cell
                c.base_cost = pitch
                c.history_cost = 1.0
                c.demand_trk = 0
                c.demand_via = 0
                c.demand_drl = 0
                c.hard_blocked = blocked
                c.term_open = 0
                c.own_via_open = 0
                c.corridor_locked = 0
                rows.append(c)
    # Add heading-8 via transition legality rows: block vias everywhere except
    # a 3x3 window around (gy=16, gx=18) and around target (gy=34, gx=36).
    for gy in range(ny):
        for gx in range(nx):
            via_ok = (15 <= gy <= 17 and 17 <= gx <= 19)
            c = GrP2WaveCell()
            c.layer = 0
            c.gy = gy
            c.gx = gx
            c.heading = 8
            c.base_cost = 38.0
            c.history_cost = 1.0
            c.hard_blocked = 0 if via_ok else 1
            c.own_via_open = 1 if via_ok else 0
            rows.append(c)

    arr = (GrP2WaveCell * len(rows))(*rows)
    src = (ctypes.c_int32 * 1)(encode_path_word(0, 10, 10))
    tgt = (ctypes.c_int32 * 1)(encode_path_word(nl - 1, 34, 36))
    return arr, len(rows), src, tgt, pitch, nl, ny, nx


def _build_matching_board(nl: int, ny: int, nx: int, pitch: float) -> BoardIR:
    def _pad(pid: int, net: str, l: int, gx: int, gy: int) -> Pad:
        x, y = gx * pitch, gy * pitch
        poly = Polygon([(x - 2.0, y - 2.0), (x + 2.0, y - 2.0), (x + 2.0, y + 2.0), (x - 2.0, y + 2.0)])
        return Pad(
            pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid),
            net=net, x=x, y=y, layers=(l,), shape_geom=poly,
            drill_diameter=0.0, rotation_deg=0.0,
        )

    layers = [LayerSpec(index=i, name=f"L{i}", easyeda_id=i + 1, kind="signal") for i in range(nl)]
    rules = GlobalDesignRules(
        clearance_pad_track=4.0, clearance_track_track=3.5,
        clearance_via_track=4.0, clearance_via_via=4.0,
        clearance_hole_track=4.0, clearance_hole_hole=5.0,
        clearance_keepout=6.0, clearance_copper_edge=4.0,
        track_width_default=4.0, track_width_min=4.0, power_width_default=8.0,
        via_diameter_default=8.0, via_drill_default=4.0, via_padstack_default="via0",
    )
    outline = Polygon([(0.0, 0.0), (nx * pitch, 0.0), (nx * pitch, ny * pitch), (0.0, ny * pitch)])
    pads = [_pad(0, "SIG_A", 0, 10, 10), _pad(1, "SIG_A", nl - 1, 36, 34)]
    return BoardIR(
        name="maze_4l", source_path="", outline=outline, layers=layers,
        pads=pads, nets={"SIG_A": [0, 1]}, rules=rules,
        fixed_tracks=[], fixed_vias=[], keepouts=[],
    )


def test_real_rtx_multilayer_8heading_callback_and_drc():
    cb = FusedWavefrontGpuCallback(pitch_mil=2.0, directional=True, strict_hard=True, prefer_gpu=True)
    assert cb.ctx.use_gpu is True, "RTX CUDA GPU required for this test"

    arr, n_cells, src, tgt, pitch, nl, ny, nx = _build_4l_diagonal_via_maze(nl=4, ny=48, nx=48, pitch=2.0)
    cap = 4096
    out1 = (ctypes.c_int32 * cap)()
    out1_len = ctypes.c_uint32(0)
    rc1 = cb.c_callback(
        arr, n_cells, ctypes.sizeof(GrP2WaveCell),
        src, 1, tgt, 1,
        38.0, 1.0, 1.0,
        out1, ctypes.byref(out1_len), cap, None,
    )
    assert rc1 == 1, f"callback failed: {cb.stats.last_error}"
    path1 = [int(out1[i]) for i in range(int(out1_len.value))]
    assert len(path1) > 10
    assert cb.stats.directional_calls == 1
    assert cb.stats.last_via_transitions >= 1, "must perform a real layer-change via"
    assert cb.stats.last_diag_steps >= 1, "must take real 45-degree diagonal 8-heading steps"

    # Second run must be byte-identical (deterministic).
    out2 = (ctypes.c_int32 * cap)()
    out2_len = ctypes.c_uint32(0)
    rc2 = cb.c_callback(
        arr, n_cells, ctypes.sizeof(GrP2WaveCell),
        src, 1, tgt, 1,
        38.0, 1.0, 1.0,
        out2, ctypes.byref(out2_len), cap, None,
    )
    assert rc2 == 1
    path2 = [int(out2[i]) for i in range(int(out2_len.value))]
    assert path1 == path2, "non-deterministic GPU callback output"

    # Confirm start/end decoded coordinates match.
    assert decode_path_word(path1[0]) == (0, 10, 10)
    assert decode_path_word(path1[-1]) == (nl - 1, 34, 36)

    # Convert to real RouteResult tracks + vias and verify ExactDRC 0/0/0.
    board = _build_matching_board(nl, ny, nx, pitch)
    result = RouteResult(board_name=board.name)
    tracks, vias = attach_path_to_result(
        result, path1, net="SIG_A", origin_x=0.0, origin_y=0.0,
        pitch_mil=pitch, board=board,
    )
    assert len(tracks) >= 2
    assert len(vias) >= 1
    drc = check_board_drc(board, result, include_fixed=False)
    clr = drc.sub_counts.get("Clearance Error", 0) + drc.counts.get("Clearance Error", 0)
    dang = drc.sub_counts.get("Dangling Copper", 0)
    unconn = drc.sub_counts.get("Unconnected Pin", 0)
    assert clr == 0, drc.violations
    assert dang == 0, drc.violations
    assert unconn == 0, drc.violations

    used_mib = _gpu_used_mib()
    assert used_mib <= 6144.0, f"VRAM exceeded 6144 MiB: {used_mib}"
