# -*- coding: utf-8 -*-
"""Pure-CPU tests for v2.4 Rust ExactDRC end-to-end pipeline wiring."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpurouter.engine import _drc_reuse, _v24_drc_bridge as B  # noqa: E402
from gpurouter.engine import human_common as HC  # noqa: E402
from gpurouter.engine import pathfinder as PF  # noqa: E402
from gpurouter.engine import pipeline as PL  # noqa: E402
from gpurouter.io import load_easyeda_json, load_ses  # noqa: E402

GOLDEN_SES = Path(r"D:\AI\GPU启发式布线\scratch\v23_golden_freeze_20261229\run")
M2_BOARD = ROOT / "benchmarks" / "data" / "m2_cyberduck_board.json"
M2_SES = GOLDEN_SES / "M2__L1_L2_W1_W2__r1.ses"

THREE_LOCKS = {
    "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
    "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
    "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
}


@pytest.fixture
def m2():
    board = load_easyeda_json(str(M2_BOARD))
    result, _ = load_ses(str(M2_SES), board)
    return board, result


def _fresh_process(mode: str, code: str) -> str:
    env = dict(os.environ)
    env["GPUROUTER_V24_RUST_DRC"] = mode
    env["GPUROUTER_V23_DEDUP_DRC"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    p = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(ROOT),
                       env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert p.returncode == 0, (p.stdout, p.stderr)
    return p.stdout.strip()


def test_three_locks_sha256():
    for rel, want in THREE_LOCKS.items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == want, rel


def test_compliance_scan_plan_a_clean():
    p = subprocess.run([sys.executable, "-B", "scripts/compliance_scan.py", "--plan-a"],
                       cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert p.returncode == 0
    assert "verdict=CLEAN" in (p.stdout + p.stderr)


def test_mode_0_default_unchanged(m2):
    code = """
import sys
from gpurouter.io import load_easyeda_json, load_ses
from gpurouter.engine import _drc_reuse, _v24_drc_bridge as B, human_common as HC, pathfinder as PF, pipeline as PL
assert B.switch() == '0'
assert not B.install()
assert HC.check_board_drc is not getattr(_drc_reuse, '_dedup_installed_wrapper', None)
b = load_easyeda_json(r'%s')
r, _ = load_ses(r'%s', b)
v = HC.judge_board(b, r)
assert v['unconnected'] == 41 and v['clearance'] == 0
assert B.stats()['calls'] == 0 and B.stats()['rs_calls'] == 0
print('MODE0_OK')
""" % (M2_BOARD, M2_SES)
    assert _fresh_process("0", code) == "MODE0_OK"


def test_mode_1_rust_all_call_sites(m2):
    code = """
import sys, json
from gpurouter.io import load_easyeda_json, load_ses
from gpurouter.engine import _drc_reuse, _v24_drc_bridge as B, human_common as HC, pathfinder as PF, pipeline as PL
assert B.switch() == '1'
assert B.install()
assert HC.check_board_drc._v24_bridge and PF.check_board_drc._v24_bridge and PL.check_board_drc._v24_bridge
assert B.stats()['plugin_dll_sha256'] == B.SEALED_DLL_SHA256
b = load_easyeda_json(r'%s')
r, _ = load_ses(r'%s', b)
v = HC.judge_board(b, r)
assert v['unconnected'] == 41 and v['clearance'] == 0
detect, total = PF.detect_exact_drc_task_ids(b, PF.FanoutPlan(tracks=[], vias=[]), [])
s = B.stats()
assert s['rs_calls'] >= 2 and s['py_calls'] == 0 and s['fallbacks'] == []
print('MODE1_OK', s['rs_calls'], total)
""" % (M2_BOARD, M2_SES)
    assert _fresh_process("1", code).startswith("MODE1_OK")


def test_mode_shadow_0fn_0fp_with_timing(m2):
    code = """
import sys, json
from gpurouter.io import load_easyeda_json, load_ses
from gpurouter.engine import _drc_reuse, _v24_drc_bridge as B, human_common as HC, pathfinder as PF, pipeline as PL
assert B.switch() == 'shadow'
assert B.install()
assert HC.check_board_drc._v24_bridge and PF.check_board_drc._v24_bridge and PL.check_board_drc._v24_bridge
assert B.stats()['plugin_dll_sha256'] == B.SEALED_DLL_SHA256
b = load_easyeda_json(r'%s')
r, _ = load_ses(r'%s', b)
v = HC.judge_board(b, r)
assert v['unconnected'] == 41 and v['clearance'] == 0
detect, total = PF.detect_exact_drc_task_ids(b, PF.FanoutPlan(tracks=[], vias=[]), [])
s = B.stats()
assert s['py_calls'] == s['rs_calls'] == s['shadow_calls'] >= 2
assert s['fn'] == 0 and s['fp'] == 0 and s['diff_calls'] == 0 and s['fallbacks'] == []
assert s['py_ms'] > 0 and s['rs_ms'] > 0
print('SHADOW_OK', json.dumps({'calls': s['calls'], 'py_calls': s['py_calls'], 'rs_calls': s['rs_calls'], 'fn': s['fn'], 'fp': s['fp'], 'py_ms': round(s['py_ms'],2), 'rs_ms': round(s['rs_ms'],2)}))
""" % (M2_BOARD, M2_SES)
    assert _fresh_process("shadow", code).startswith("SHADOW_OK")


def test_ir_build_lossless(m2):
    board, result = m2
    ir = B.build_ir(board, result, include_fixed=False)
    assert len(ir["layers"]) == board.num_layers
    assert len(ir["pads"]) == len(board.pads)
    assert ir["rules"]["touch_tol_mil"] == 0.05
    assert ir["rules"]["clearance_eps_mil"] == 0.08
    assert ir["shapes_blob"]


def test_multipoint_dangling_collapsed_in_shadow(m2):
    """A floating multi-point TrackSeg must emit 1 Dangling Copper in Rust shadow, matching Python."""
    board, result = m2
    code = """
import json
from gpurouter.core.ir import RouteResult, TrackSeg
from gpurouter.io import load_easyeda_json, load_ses
from gpurouter.engine import _v24_drc_bridge as B, pipeline as PL
assert B.install()
b = load_easyeda_json(r'%s')
r, _ = load_ses(r'%s', b)
sample_net = next(iter(b.routable_nets().keys()))
# Add a floating 5-point polyline AND a separate floating 2-point segment
# starting at the polyline's interior vertex (must NOT be swallowed).
mp = TrackSeg(net=sample_net, layer=0,
              pts=[(50.0, 50.0), (60.0, 50.0), (70.0, 50.0), (80.0, 50.0), (90.0, 50.0)],
              width=6.0, locked=False, source_tag='routed')
dup2 = TrackSeg(net=sample_net, layer=0,
                pts=[(60.0, 50.0), (60.0, 60.0)],
                width=6.0, locked=False, source_tag='routed')
r2 = RouteResult(board_name=r.board_name, tracks=list(r.tracks) + [mp, dup2], vias=list(r.vias))
rep = PL._authoritative_drc(b, r2)
s = B.stats()
assert s['fn'] == 0 and s['fp'] == 0 and s['diff_calls'] == 0
assert 'pipeline_final' in s['by_consumer']
dangling = [v for v in rep.violations if v.sub_type == 'Dangling Copper']
assert len(dangling) == 2, dangling
print('MP_SHADOW_OK', len(dangling))
""" % (M2_BOARD, M2_SES)
    assert _fresh_process("shadow", code) == "MP_SHADOW_OK 2"


def test_degenerate_consecutive_points_stripped_in_shadow(m2):
    """V24-BUG-01: zero-length segments and duplicate vertices must never trigger ABI error 2004."""
    board, result = m2
    code_shadow = """
from gpurouter.core.ir import RouteResult, TrackSeg
from gpurouter.io import load_easyeda_json, load_ses
from gpurouter.engine import _v24_drc_bridge as B, pipeline as PL
assert B.install()
b = load_easyeda_json(r'%s')
r, _ = load_ses(r'%s', b)
p0 = next(p for p in b.pads if p.net and 0 in p.layers and p.net in b.routable_nets())
sample_net = p0.net
# 1) Pure 2-point degenerate segment on a connected pad (dropped cleanly, 0 FN/FP, no 2004)
deg2 = TrackSeg(net=sample_net, layer=0,
                pts=[(p0.x, p0.y), (p0.x, p0.y)],
                width=6.0, locked=False, source_tag='routed')
# 2) 3-point polyline with a duplicate middle vertex (collapses to 1 valid 2-point segment)
deg3 = TrackSeg(net=sample_net, layer=0,
                pts=[(50.0, 50.0), (50.0, 50.0), (70.0, 50.0)],
                width=6.0, locked=False, source_tag='routed')
# 3) 4-point polyline with consecutive near-equal interior vertices (<= 1e-9)
deg4 = TrackSeg(net=sample_net, layer=0,
                pts=[(50.0, 70.0), (60.0, 70.0), (60.0 + 5e-10, 70.0), (80.0, 70.0)],
                width=6.0, locked=False, source_tag='routed')
ir = B.build_ir(b, RouteResult(board_name=r.board_name, tracks=[deg2, deg3, deg4], vias=[]), include_fixed=False)
assert len(ir['tracks']) == 3, f"expected 3 non-degenerate rows (1 from deg3 + 2 from deg4), got {len(ir['tracks'])}"
r2 = RouteResult(board_name=r.board_name, tracks=list(r.tracks) + [deg2, deg3, deg4], vias=list(r.vias))
rep = PL._authoritative_drc(b, r2)
s = B.stats()
assert s['fallbacks'] == [], s['fallbacks']
assert s['fn'] == 0 and s['fp'] == 0 and s['diff_calls'] == 0
assert s['rs_calls'] >= 1
print('DEGEN_SHADOW_OK', len(ir['tracks']), s['rs_calls'])
""" % (M2_BOARD, M2_SES)
    out = _fresh_process("shadow", code_shadow)
    assert out.startswith("DEGEN_SHADOW_OK 3 "), out

    # Also verify a standalone floating 2-point zero-length segment never hits ABI 2004 in mode=1.
    code_m1 = """
from gpurouter.core.ir import RouteResult, TrackSeg
from gpurouter.io import load_easyeda_json, load_ses
from gpurouter.engine import _v24_drc_bridge as B, pipeline as PL
assert B.install()
b = load_easyeda_json(r'%s')
r, _ = load_ses(r'%s', b)
sample_net = next(iter(b.routable_nets().keys()))
deg2 = TrackSeg(net=sample_net, layer=0, pts=[(40.0, 40.0), (40.0, 40.0)], width=6.0, locked=False, source_tag='routed')
ir = B.build_ir(b, RouteResult(board_name=r.board_name, tracks=[deg2], vias=[]), include_fixed=False)
assert ir['tracks'] == [], ir['tracks']
PL._authoritative_drc(b, RouteResult(board_name=r.board_name, tracks=list(r.tracks) + [deg2], vias=list(r.vias)))
s = B.stats()
assert s['fallbacks'] == [], s['fallbacks']
assert s['rs_calls'] >= 1
print('DEGEN_MODE1_OK', s['rs_calls'])
""" % (M2_BOARD, M2_SES)
    out1 = _fresh_process("1", code_m1)
    assert out1.startswith("DEGEN_MODE1_OK "), out1
