"""Writeback guards (2026-12-19): one writeback per job + readback verification.

Offline and pure-CPU: no EDA, no GPU, no daemon, no benchmarks.  The EDA CLI
bridge is replaced by a small fake that records the call order and serves a
configurable post-import board snapshot.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

REPO = Path(__file__).resolve().parents[1]
PANEL_HTML = REPO / "gpurouter" / "web" / "panel.html"

JOB_ID = "3f25d9f8341244be86a803fb0f1b2988"


class FakeBridge:
    """Minimal stand-in for gpurouter.io.lceda_bridge."""

    def __init__(self, track_count: int, via_count: int = 42) -> None:
        self.calls = []
        self.track_count = track_count
        self.via_count = via_count

    def rip_up(self, project: str) -> dict:
        self.calls.append("rip_up")
        return {"ok": True}

    def import_ses(self, project: str, ses_path: str) -> dict:
        self.calls.append("import")
        return {"ok": True}

    def pour_rebuild(self, project: str) -> dict:
        self.calls.append("pour_rebuild")
        return {"ok": True, "rebuilt": 2}

    def run_drc(self, project: str) -> dict:
        self.calls.append("drc")
        return {"ok": True}

    def dump_board(self, project: str, out_path: str, include_copper: bool = True) -> dict:
        self.calls.append("dump")
        Path(out_path).write_text(json.dumps({
            "copper": {
                "lines": [{} for _ in range(self.track_count)],
                "vias": [{} for _ in range(self.via_count)],
                "pours": [],
            },
        }), encoding="utf-8")
        return {"ok": True, "bytes": 1}


def _make_ses(jobs_dir: Path, wires: int = 83, vias: int = 42) -> Path:
    ses = jobs_dir / "routed.ses"
    ses.write_text("\n".join(["(session test)"] + ["(wire (path TopLayer 1 0 0 1 1))"] * wires
                             + ["(via (at 1 1))"] * vias), encoding="utf-8")
    return ses


def _serve(tmp_path: Path, bridge: FakeBridge, *, with_job: bool = True) -> Any:
    from gpurouter.ui_server import (
        JobState, WorkbenchRequestHandler, WorkbenchServer,
    )

    class Server(WorkbenchServer):
        pass

    server = Server(
        ("127.0.0.1", 0), WorkbenchRequestHandler,
        hash_db=REPO / "gpurouter" / "core" / "beta_hashes.json",
        jobs_dir=tmp_path, key_file=tmp_path / "test.key",
    )
    if with_job:
        job = JobState(job_id=JOB_ID, job_dir=tmp_path, board_path="",
                       constraints_path=None, pitch_mil=2.0, via_cost=38.0,
                       max_iters=12, prefer_gpu=False, beta_code="")
        job.ses_path = _make_ses(tmp_path)
        server.register_job(job)
    # Inject the fake bridge module into ui_server's import path.
    import gpurouter.io as io_pkg
    io_pkg.lceda_bridge = bridge  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


def _post(base: str, job_id: str = JOB_ID) -> Any:
    req = urllib.request.Request(
        base + "/api/lceda/push-last",
        data=json.dumps({"project": "m2_cyberduck_live_copy", "job_id": job_id}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _stop(server: Any, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_second_writeback_of_same_job_is_rejected(tmp_path: Path) -> None:
    bridge = FakeBridge(track_count=137)
    server, thread, base = _serve(tmp_path, bridge)
    try:
        status, body = _post(base)
        assert status == 200 and body["ok"] is True
        status, body = _post(base)
        assert status == 409
        assert body["ok"] is False
        assert body["code"] == "ALREADY_WRITTEN_BACK"
        assert "已经回写过" in body["message"] and "重新布线" in body["message"]
        assert "清掉画布" in body["message"]
        # No destructive EDA call on the rejected second attempt.
        assert bridge.calls.count("rip_up") == 1
    finally:
        _stop(server, thread)


def test_readback_zero_tracks_is_failure(tmp_path: Path) -> None:
    bridge = FakeBridge(track_count=0)
    server, thread, base = _serve(tmp_path, bridge)
    try:
        status, body = _post(base)
        assert status == 502
        assert body["ok"] is False
        assert body["code"] == "WRITEBACK_VERIFICATION_FAILED"
        assert "只读到 0 条走线" in body["message"]
        assert "结果文件仍在" in body["hint"] and ".ses" in body["ses_url"]
        # Pour rebuild must NOT run after a failed verification.
        assert "pour_rebuild" not in bridge.calls
        assert "dump" in bridge.calls
    finally:
        _stop(server, thread)


def test_readback_much_less_than_ses_is_failure(tmp_path: Path) -> None:
    bridge = FakeBridge(track_count=5)  # 83 in SES, far below the 80% threshold
    server, thread, base = _serve(tmp_path, bridge)
    try:
        status, body = _post(base)
        assert status == 502 and body["ok"] is False
        assert "SES 里应有" in body["message"]
        assert "pour_rebuild" not in bridge.calls
    finally:
        _stop(server, thread)


def test_readback_normal_is_success(tmp_path: Path) -> None:
    bridge = FakeBridge(track_count=137)
    server, thread, base = _serve(tmp_path, bridge)
    try:
        status, body = _post(base)
        assert status == 200 and body["ok"] is True
        assert bridge.calls == ["rip_up", "import", "dump", "pour_rebuild", "drc"]
        assert body["steps"]["readback"]["tracks"] == 137
        assert body["ses_url"].endswith(".ses")
    finally:
        _stop(server, thread)


def test_ledger_persists_across_service_restart(tmp_path: Path) -> None:
    from gpurouter.ui_server import _load_writeback_ledger, _writeback_ledger_path

    bridge = FakeBridge(track_count=137)
    server, thread, base = _serve(tmp_path, bridge)
    try:
        status, _ = _post(base)
        assert status == 200
        assert _writeback_ledger_path(tmp_path).is_file()
        assert _load_writeback_ledger(tmp_path)[JOB_ID]["state"] == "done"
    finally:
        _stop(server, thread)

    # Simulate a fresh service over the same jobs dir.
    bridge2 = FakeBridge(track_count=137)
    server2, thread2, base2 = _serve(tmp_path, bridge2)
    try:
        status, body = _post(base2)
        assert status == 409 and body["code"] == "ALREADY_WRITTEN_BACK"
        assert bridge2.calls == []  # no destructive call after a restart
    finally:
        _stop(server2, thread2)


def test_ledger_helpers_and_ses_counts(tmp_path: Path) -> None:
    from gpurouter.ui_server import (
        _ses_wire_via_counts, _snapshot_copper_counts,
        _load_writeback_ledger, _save_writeback_ledger,
    )

    ses = _make_ses(tmp_path, wires=83, vias=42)
    assert _ses_wire_via_counts(ses) == (83, 42)
    snap = tmp_path / "snap.json"
    snap.write_text(json.dumps({"copper": {"lines": [{}] * 137, "vias": [{}] * 42}}),
                    encoding="utf-8")
    assert _snapshot_copper_counts(snap) == (137, 42)
    assert _load_writeback_ledger(tmp_path) == {}
    _save_writeback_ledger(tmp_path, {JOB_ID: {"state": "done"}})
    assert _load_writeback_ledger(tmp_path)[JOB_ID]["state"] == "done"


def test_panel_disables_push_after_success_and_shows_message() -> None:
    html = PANEL_HTML.read_text(encoding="utf-8")
    assert "pushedJobId" in html
    func = html.split("function doPush()", 1)[1].split('$("pushBtn").addEventListener', 1)[0]
    assert "state.pushedJobId = state.jobId" in func
    assert "r.message" in func and "ses_url" in func
    buttons = html.split("function updateButtons()", 1)[1].split("function doPull()", 1)[0]
    assert "pushedJobId === state.jobId" in buttons
    # Reset on both new job start and adopting an existing one.
    assert html.count("state.pushedJobId = \"\";") >= 2
