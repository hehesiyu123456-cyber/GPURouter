"""Pure-CPU unit tests for v2.1 surgical fixes:
1. End-to-end adaptive per-net IPC-2152 trace width (OFF invariance, clamping,
   BGA neck-down preservation, EngineConfig/POST /api/route wiring).
2. `human_diff.py` runtime env-var fix (`GPUROUTER_HR_DIFF=1` & `GPUROUTER_HUMAN_DIFF=1`,
   explicit override, OFF invariance, diff telemetry summary).
3. `.eext` `validateSesBeforeApply` safety guard (via Node.js) + `panel.html` /
   `sidebar.html` UI checkbox & probeCard parity + LF line endings + Three Locks.

Strictly pure CPU — zero CUDA / CuPy imports.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import numpy as np
import pytest
from shapely.geometry import Point, box

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR,
    GlobalDesignRules,
    LayerSpec,
    Pad,
    RouteResult,
    TrackSeg,
    build_standard_stackup,
)
from gpurouter.engine import human_diff as hd  # noqa: E402
from gpurouter.engine import human_route as hr  # noqa: E402
from gpurouter.engine.pipeline import EngineConfig, RoutingEngine  # noqa: E402

LOCKED_HASHES = {
    "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
    "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
    "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
}


def _make_board(num_layers: int = 4) -> BoardIR:
    rules = GlobalDesignRules(
        clearance_pad_track=4.0,
        clearance_track_track=4.0,
        clearance_via_track=4.0,
        clearance_via_via=4.0,
        clearance_hole_track=7.0,
        clearance_hole_hole=12.0,
        clearance_keepout=8.0,
        clearance_copper_edge=10.0,
        track_width_default=8.0,
        track_width_min=5.0,
        power_width_default=16.0,
        via_diameter_default=12.0,
        via_drill_default=6.0,
    )
    b = BoardIR(
        name="v21_adaptive_test",
        outline=box(0.0, 0.0, 900.0, 500.0),
        layers=build_standard_stackup(num_layers),
        rules=rules,
    )
    specs = [
        ("12V", 80.0, 100.0, 260.0, 100.0),
        ("VCC_3V3", 80.0, 200.0, 260.0, 200.0),
        ("USB_D+", 80.0, 300.0, 260.0, 300.0),
        ("USB_D-", 80.0, 320.0, 260.0, 320.0),
        ("SPI_SCLK", 450.0, 120.0, 650.0, 120.0),
        ("SIG_A", 450.0, 260.0, 650.0, 260.0),
    ]
    pid = 0
    for net, x0, y0, x1, y1 in specs:
        for idx, (x, y) in enumerate(((x0, y0), (x1, y1))):
            b.pads.append(Pad(
                pad_id=pid,
                ref=f"U{pid}.1",
                component=f"U{pid}",
                pin_number=str(idx + 1),
                net=net,
                x=x,
                y=y,
                layers=(0,),
                shape_geom=box(x - 10.0, y - 10.0, x + 10.0, y + 10.0),
            ))
            b.nets.setdefault(net, []).append(pid)
            pid += 1
    return b


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Task 1: Adaptive Per-Net IPC-2152 Trace Width
# ---------------------------------------------------------------------------
def test_constraints_apply_ipc_widths_clamps_and_populates() -> None:
    b = _make_board(num_layers=4)
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    assert cs.net_width_mil == {}

    rep_1oz = cs.apply_ipc_widths(
        b,
        copper_oz=1.0,
        temp_rise_c=10.0,
        per_net_widths_mil={"SIG_A": 99.0, "USB_D+": 1.0},  # clamped hi=65, lo=min
    )
    assert rep_1oz["enabled"] is True
    assert rep_1oz["copper_oz"] == 1.0
    assert rep_1oz["nets_total"] == 6
    assert cs.net_width_mil["SIG_A"] == 65.0
    assert cs.net_width_mil["USB_D+"] == b.rules.track_width_min
    assert cs.net_width_mil["12V"] > cs.net_width_mil["VCC_3V3"]
    assert cs.per_net["12V"].target_width_mil == cs.net_width_mil["12V"]
    assert cs.per_net["12V"].neck_width_mil <= cs.per_net["12V"].target_width_mil

    # 2oz copper should give narrower 12V trunk width than 1oz
    cs2 = ConstraintsSet.from_board_defaults(b)
    cs2.compile_electrical(b)
    cs2.apply_ipc_widths(b, copper_oz=2.0, temp_rise_c=10.0)
    assert cs2.net_width_mil["12V"] < cs.net_width_mil["12V"]


def test_human_route_honors_explicit_per_net_widths_and_preserves_bga_neckdown() -> None:
    b = _make_board(num_layers=4)
    cs = ConstraintsSet.from_board_defaults(b)
    cs.compile_electrical(b)
    cs.apply_ipc_widths(b, copper_oz=1.0, temp_rise_c=10.0, per_net_widths_mil={"12V": 30.0, "SIG_A": 7.5})

    plan = hr.plan_tiers(b, base_neck_w=5.8)
    assert hr.classify_net_width_mil("12V", cs, b, 5.8, plan) == 30.0
    assert hr.classify_net_width_mil("SIG_A", cs, b, 5.8, plan) == 7.5

    tasks = [
        SimpleNamespace(conn_id=0, net="12V", span_mil=200.0, neck_w=5.8),
        SimpleNamespace(conn_id=1, net="SIG_A", span_mil=200.0, neck_w=5.8),
    ]
    info = hr.assign_task_widths(tasks, {"12V": [0], "SIG_A": [1]}, b, cs, plan)
    assert tasks[0].neck_w == 30.0
    assert tasks[1].neck_w == 7.5
    # Neck width stays <= skeleton width (5.8) for BGA fine-pitch neck-down
    assert info["neck"][0] <= 5.8
    assert info["neck"][1] <= 5.8

    # OFF invariance: empty net_width_mil keeps legacy tier assignment untouched
    cs_off = ConstraintsSet.from_board_defaults(b)
    cs_off.compile_electrical(b)
    tasks_off = [
        SimpleNamespace(conn_id=0, net="12V", span_mil=200.0, neck_w=5.8),
        SimpleNamespace(conn_id=1, net="SIG_A", span_mil=200.0, neck_w=5.8),
    ]
    hr.assign_task_widths(tasks_off, {"12V": [0], "SIG_A": [1]}, b, cs_off, plan)
    assert tasks_off[0].neck_w == plan.trunk_w
    assert tasks_off[1].neck_w == plan.signal_w


def test_pipeline_cpu_off_vs_adaptive_and_diff_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GPUROUTER_HUMAN_DIFF", raising=False)
    monkeypatch.delenv("GPUROUTER_HR_DIFF", raising=False)
    monkeypatch.delenv("GPUROUTER_TRUE_WIDTH", raising=False)

    # Pure CPU tiny board
    b = BoardIR(
        name="pipe_tiny",
        outline=box(0.0, 0.0, 500.0, 300.0),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(track_width_min=5.0, track_width_default=8.0, power_width_default=16.0),
    )
    for pid, (net, x, y) in enumerate((
        ("12V", 60.0, 60.0), ("12V", 220.0, 60.0),
        ("SIG_A", 60.0, 220.0), ("SIG_A", 220.0, 220.0),
    )):
        b.pads.append(Pad(pid, f"R{pid}.1", f"R{pid}", "1", net, x, y, (0,), box(x - 10, y - 10, x + 10, y + 10)))
        b.nets.setdefault(net, []).append(pid)

    eng_off = RoutingEngine(EngineConfig(prefer_gpu=False, max_iters=2, post_smooth=False))
    assert eng_off.config.adaptive_width is False
    assert eng_off.config.diff_length_match is None
    res_off = eng_off.route_board(b)
    assert "adaptive_width" not in res_off.telemetry
    assert "human_diff" not in res_off.telemetry
    assert "diff_length_match" not in res_off.telemetry

    # Explicit adaptive_width=True & diff_length_match=True (pure CPU)
    eng_on = RoutingEngine(EngineConfig(
        prefer_gpu=False,
        max_iters=2,
        post_smooth=False,
        adaptive_width=True,
        copper_oz=1.0,
        temp_rise_c=10.0,
        diff_length_match=True,
    ))
    res_on = eng_on.route_board(b)
    assert res_on.telemetry["adaptive_width"]["enabled"] is True
    assert res_on.telemetry["adaptive_width"]["nets_total"] == 2
    assert res_on.telemetry["diff_length_match"]["enabled"] is True
    assert "diff_pairs_detected" in res_on.telemetry["diff_length_match"]
    assert "diff_pairs_tuned" in res_on.telemetry["diff_length_match"]


# ---------------------------------------------------------------------------
# Task 2: human_diff.py runtime env-var mismatch fix
# ---------------------------------------------------------------------------
def test_human_diff_runtime_env_activation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GPUROUTER_HUMAN_DIFF", raising=False)
    monkeypatch.delenv("GPUROUTER_HR_DIFF", raising=False)
    assert hd.is_human_diff_enabled() is False

    # Matches humanlike.env key!
    monkeypatch.setenv("GPUROUTER_HR_DIFF", "1")
    assert hd.is_human_diff_enabled() is True
    assert hd.is_human_diff_enabled(False) is False

    # Setting HR_DIFF=0 turns it back off
    monkeypatch.setenv("GPUROUTER_HR_DIFF", "0")
    assert hd.is_human_diff_enabled() is False

    # Legacy env var still works
    monkeypatch.setenv("GPUROUTER_HUMAN_DIFF", "1")
    assert hd.is_human_diff_enabled() is True
    assert hd.is_human_diff_enabled(False) is False

    # Explicit True overrides env=0
    monkeypatch.setenv("GPUROUTER_HUMAN_DIFF", "0")
    monkeypatch.setenv("GPUROUTER_HR_DIFF", "0")
    assert hd.is_human_diff_enabled(True) is True

    # End-to-end apply_human_diff with enabled=None follows runtime env
    mini = BoardIR(
        name="mini_diff",
        nets={"USB_P": [], "USB_N": []},
        layers=[LayerSpec(0, "TopLayer", 1), LayerSpec(1, "BottomLayer", 2)],
        rules=GlobalDesignRules(clearance_track_track=1.0, clearance_pad_track=1.0, clearance_copper_edge=1.0),
    )
    rr = RouteResult(
        board_name="mini_diff",
        tracks=[
            TrackSeg("USB_P", 0, ((10.0, 20.0), (160.0, 20.0)), 4.0),
            TrackSeg("USB_N", 0, ((10.0, 80.0), (130.0, 80.0)), 4.0),
        ],
        vias=[],
    )
    out_off, rep_off = hd.apply_human_diff(mini, rr, enabled=None)
    assert out_off is rr and rep_off["enabled"] is False and rep_off["reason"] == "disabled"

    monkeypatch.setenv("GPUROUTER_HR_DIFF", "1")
    _out_on, rep_on = hd.apply_human_diff(mini, rr, enabled=None)
    assert rep_on["enabled"] is True and rep_on["pairs_total"] == 1
    summary = hd.summarize_diff_telemetry(rep_on)
    assert summary["diff_pairs_detected"] == 1
    assert summary["max_skew_before_mil"] == 30.0
    assert summary["max_skew_after_mil"] <= summary["max_skew_before_mil"]


# ---------------------------------------------------------------------------
# Task 3: UI parity, POST /api/route payload, .eext SES safety guard
# ---------------------------------------------------------------------------
def test_api_route_accepts_adaptive_width_and_diff_flags(tmp_path: Path) -> None:
    from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

    board_file = tmp_path / "tiny.json"
    board_file.write_text(json.dumps({
        "name": "api_tiny",
        "outline": [[0, 0], [500, 0], [500, 300], [0, 300]],
        "layers": 2,
        "pads": [
            {"id": 0, "net": "12V", "x": 60, "y": 60, "w": 20, "h": 20, "layers": [0]},
            {"id": 1, "net": "12V", "x": 200, "y": 60, "w": 20, "h": 20, "layers": [0]},
        ],
    }), encoding="utf-8")

    server = WorkbenchServer(
        ("127.0.0.1", 0),
        WorkbenchRequestHandler,
        hash_db=REPO / "gpurouter" / "core" / "beta_hashes.json",
        jobs_dir=tmp_path / "jobs",
        key_file=tmp_path / "test.key",
        force_cpu=True,
    )
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        res = _http_json(base + "/api/route", {
            "board_path": str(board_file),
            "preset": "reference",
            "adaptive_width": False,
            "copper_oz": 2.0,
            "temp_rise_c": 20.0,
            "diff_length_match": False,
            "max_iters": 1,
            "prefer_gpu": False,
        })
        assert res["ok"] is True
        assert res["adaptive_width"] is False
        assert res["copper_oz"] == 2.0
        assert res["temp_rise_c"] == 20.0
        assert res["diff_length_match"] is False
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_ui_checkboxes_probe_card_and_lf_line_endings() -> None:
    sidebar_bytes = (REPO / "gpurouter" / "web" / "sidebar.html").read_bytes()
    panel_bytes = (REPO / "gpurouter" / "web" / "panel.html").read_bytes()
    assert b"\r\n" not in sidebar_bytes, "sidebar.html must stay LF"
    assert b"\r\n" not in panel_bytes, "panel.html must stay LF"

    sidebar = sidebar_bytes.decode("utf-8")
    panel = panel_bytes.decode("utf-8")
    for name, html in (("sidebar.html", sidebar), ("panel.html", panel)):
        assert 'id="adaptiveWidthChk"' in html, name
        assert 'id="diffMatchChk"' in html, name
        assert "adaptive_width: adaptiveWidth" in html, name
        assert "diff_length_match: diffMatch" in html, name
        assert 'id="probeCard"' in html, name
        assert 'id="probeCopyBtn"' in html, name
        assert 'id="probeCloseBtn"' in html, name
        assert "data-bn-idx" in html, name
        assert "画布定位" in html, name
        assert "/api/probe/locate" in html, name
        assert "MITNC-1.0" in html, name
        assert "v21AppliedStats" in html, name

    # Packaged .eext carries the updated panel.html & validateSesBeforeApply
    eext = REPO / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext"
    with zipfile.ZipFile(eext) as zf:
        assert zf.testzip() is None
        assert zf.read("iframe/panel.html") == panel_bytes
        js = zf.read("dist/index.js").decode("utf-8")
        assert "validateSesBeforeApply" in js


def test_eext_validate_ses_safety_guard_with_node() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    bundle = REPO / "extension" / "lceda-plugin" / "dist" / "index.js"
    script = r"""
const mod = require(process.argv[1]);
const v = mod.validateSesBeforeApply;
if (typeof v !== "function") throw new Error("missing validateSesBeforeApply export");

const checks = {
  empty: v(""),
  malformed: v("(session foo (resolution mil 100))"),
  valid_no_manual: v("(session s (routes (resolution mil 100) (network_out (net N1 (wire (path F.Cu 10 0 0 100 0))))))"),
  manual_wiped_by_empty_routes: v(
    "(session s (routes (resolution mil 100) (network_out)))",
    { keepManualRoutes: true, dsnText: "(pcb p (wiring (wire (path F.Cu 10 0 0 50 0))))" }
  ),
  manual_wiped_by_flag: v(
    "(session s (routes (resolution mil 100) (network_out)))",
    { keepManualRoutes: true, expectedManualCopper: true }
  ),
  manual_preserved_false: v(
    "(session s (routes (resolution mil 100) (network_out (net N1 (wire (path F.Cu 10 0 0 100 0))))))",
    { keepManualRoutes: true, manualPreserved: false, manualLockWarning: "lost track" }
  ),
  manual_ok: v(
    "(session s (routes (resolution mil 100) (network_out (net N1 (wire (path F.Cu 10 0 0 100 0))))))",
    { keepManualRoutes: true, manualPreserved: true, dsnText: "(pcb p (wiring (wire (path F.Cu 10 0 0 50 0))))" }
  ),
};
console.log(JSON.stringify(checks));
"""
    done = subprocess.run([node, "-e", script, str(bundle)], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    res = json.loads(done.stdout)
    assert res["empty"]["ok"] is False
    assert res["malformed"]["ok"] is False
    assert res["valid_no_manual"]["ok"] is True
    assert res["manual_wiped_by_empty_routes"]["ok"] is False
    assert res["manual_wiped_by_flag"]["ok"] is False
    assert res["manual_preserved_false"]["ok"] is False
    assert "lost track" in res["manual_preserved_false"]["reason"]
    assert res["manual_ok"]["ok"] is True


def test_three_locks_unchanged() -> None:
    for rel, expected in LOCKED_HASHES.items():
        actual = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Three-lock hash mismatch for {rel}: {actual}"
