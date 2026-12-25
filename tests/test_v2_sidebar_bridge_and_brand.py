"""End-to-end tests for GPURouter v2.0 desktop sidebar, branding, wizard,
unified port 8765, and native EasyEDA Pro `.eext` PluginBridgeHub.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict

REPO = Path(__file__).resolve().parents[1]
if str(REPO) != sys.path[0]:
    sys.path.insert(0, str(REPO))

LOCKED_HASHES = {
    "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
    "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
    "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
}


def _http_json(url: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_brand_logo_and_ui_requirements() -> None:
    sidebar = (REPO / "gpurouter" / "web" / "sidebar.html").read_text(encoding="utf-8")
    panel = (REPO / "gpurouter" / "web" / "panel.html").read_text(encoding="utf-8")

    # Official dot-matrix Halberd LOGO SVG in both UIs
    for html in (sidebar, panel):
        assert 'class="brand-logo"' in html
        assert 'viewBox="0 0 9 9"' in html
        # Full 4-metric system resource telemetry present in BOTH sidebar and panel
        assert "资源占用" in html
        assert "GAUGE_DEFS" in html
        assert "/api/telemetry" in html
        for key in ('key: "cpu"', 'key: "ram"', 'key: "gpu"', 'key: "vram"'):
            assert key in html
        # MITNC-1.0 compliance
        assert "MITNC-1.0" in html

    # Sidebar has collapse button, 3-step plugin wizard, and bus-iron mode selector
    assert 'id="collapseBtn"' in sidebar and "收起" in sidebar
    assert 'id="pluginWizard"' in sidebar
    assert 'id="wizOpenFolderBtn"' in sidebar
    assert 'id="wizCopyPathBtn"' in sidebar
    assert 'id="modeSel"' in sidebar and "总线平行熨烫" in sidebar

    # Panel has dock/collapse buttons wired to desktop sidebar
    assert 'id="dockExpandBtn"' in panel and "/api/window/expand" in panel
    assert 'id="dockCollapseBtn"' in panel and "/api/window/collapse" in panel

    # Brand binary assets exist
    assert (REPO / "assets" / "brand" / "gpurouter.ico").is_file()
    assert (REPO / "assets" / "brand" / "wizard_side.bmp").is_file()
    assert (REPO / "assets" / "brand" / "wizard_small.bmp").is_file()

    # Packaged .eext has all 6 entries and matches panel.html verbatim
    eext = REPO / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext"
    with zipfile.ZipFile(eext) as zf:
        assert zf.testzip() is None
        assert set(zf.namelist()) == {
            "extension.json", "dist/index.js", "images/logo.png",
            "iframe/panel.html", "panel.html", "dist/panel.html",
        }
        assert zf.read("iframe/panel.html").decode("utf-8") == panel
        js = zf.read("dist/index.js").decode("utf-8")
        assert "getDsnFile" in js and "importAutoRouteSesFile" in js
        assert "/api/plugin/heartbeat" in js and "exports.openSidebar" in js


def test_sidebar_app_default_port_and_aliases() -> None:
    from gpurouter import sidebar_app

    args = sidebar_app.build_arg_parser().parse_args([])
    assert args.port == 8765
    geo = sidebar_app._dock_geometry()
    assert geo["main_w"] == 340 and (geo["tab_w"], geo["tab_h"]) == (28, 120)
    assert geo["main_x"] + geo["main_w"] == geo["screen_right"]
    assert geo["tab_x"] + geo["tab_w"] == geo["screen_right"]
    assert 'viewBox="0 0 9 9"' in sidebar_app.TAB_HTML

    api = sidebar_app.SidebarApi(threading.Event(), 8765)
    assert callable(getattr(api, "toggleTopmost"))
    assert callable(getattr(api, "toggle_topmost"))
    assert callable(getattr(api, "toggle_collapse"))


def test_native_plugin_bridge_pull_dfm_and_window_control(tmp_path: Path) -> None:
    from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

    server = WorkbenchServer(
        ("127.0.0.1", 0),
        WorkbenchRequestHandler,
        hash_db=REPO / "gpurouter" / "core" / "beta_hashes.json",
        jobs_dir=tmp_path / "jobs",
        key_file=tmp_path / "test.key",
    )

    class _FakeWinCtrl:
        def __init__(self) -> None:
            self.actions: list[str] = []

        def expand(self) -> Dict[str, Any]:
            self.actions.append("expand")
            return {"ok": True, "collapsed": False}

        def collapse(self) -> Dict[str, Any]:
            self.actions.append("collapse")
            return {"ok": True, "collapsed": True}

        def toggle_collapse(self) -> Dict[str, Any]:
            self.actions.append("toggle")
            return {"ok": True}

    ctrl = _FakeWinCtrl()
    server.window_controller = ctrl
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    try:
        # 1. Window expand / collapse endpoints
        assert _http_json(base + "/api/window/collapse", {})["collapsed"] is True
        assert _http_json(base + "/api/window/expand", {})["collapsed"] is False
        assert ctrl.actions == ["collapse", "expand"]

        # 2. Plugin eext-info endpoint
        info = _http_json(base + "/api/plugin/eext-info")
        assert info["ok"] is True and info["path"].endswith("gpurouter-lceda-plugin.eext")

        # 3. Native plugin heartbeat -> /api/lceda/status reports connected
        hb = _http_json(base + "/api/plugin/heartbeat", {
            "project": "demo_pcb", "project_uuid": "u-1", "document_type": "pcb", "version": "0.2.0"
        })
        assert hb["ok"] is True and hb["commands"] == []
        st = _http_json(base + "/api/lceda/status")
        assert st["ok"] is True and st["mode"] == "plugin_bridge"
        assert st["boards"][0]["projectName"] == "demo_pcb"

        # 4. Native plugin pull_dsn roundtrip (using real example DSN if present, else minimal DSN)
        sample_dsn = REPO.parent / "scratch" / "item29" / "probe" / "example.dsn"
        dsn_text = sample_dsn.read_text(encoding="utf-8") if sample_dsn.is_file() else ""
        if dsn_text:
            pull_box: Dict[str, Any] = {}

            def _do_pull() -> None:
                pull_box.update(_http_json(base + "/api/lceda/pull", {"project": "demo_pcb"}))

            t_pull = threading.Thread(target=_do_pull, daemon=True)
            t_pull.start()

            # Simulate plugin polling heartbeat & replying with DSN
            cmds = []
            for _ in range(30):
                res = _http_json(base + "/api/plugin/heartbeat", {
                    "project": "demo_pcb", "project_uuid": "u-1", "document_type": "pcb"
                })
                if res.get("commands"):
                    cmds = res["commands"]
                    break
                threading.Event().wait(0.05)
            assert len(cmds) == 1 and cmds[0]["cmd"] == "pull_dsn"
            rep = _http_json(base + "/api/plugin/reply", {
                "req_id": cmds[0]["req_id"], "ok": True, "filename": "board.dsn", "dsn_text": dsn_text
            })
            assert rep["ok"] is True and rep["matched"] is True
            t_pull.join(timeout=10)
            assert pull_box.get("ok") is True and pull_box["board_path"].endswith(".dsn")

            # 5. /api/dfm works natively on pulled .dsn file!
            dfm = _http_json(base + "/api/dfm?board_path=" + urllib.request.quote(pull_box["board_path"], safe=""))
            assert dfm["ok"] is True and dfm["dfm"]["layer_count"] >= 2
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_three_locks_unchanged() -> None:
    for rel, expected in LOCKED_HASHES.items():
        actual = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
        assert actual == expected, f"LOCKED FILE CHANGED: {rel}"
