"""Offline regression tests for the 2026-12-18 EDA panel rework.

Every assertion here is pure-CPU, small and fast: no EDA, no GPU, no
benchmarks, no running sidebar window.  Complements ``test_eda_panel.py``.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict

import pytest

# --- ASCII-junction bootstrap (same as the other plugin tests) -------------
_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "extension" / "lceda-plugin"
EXT_JSON = PLUGIN / "extension.json"
EEXT = PLUGIN / "dist" / "gpurouter-lceda-plugin.eext"
PANEL_HTML = REPO / "gpurouter" / "web" / "panel.html"
SIDEBAR_HTML = REPO / "gpurouter" / "web" / "sidebar.html"
SRC_FILES = (PLUGIN / "src" / "index.ts", PLUGIN / "dist" / "index.js")

LOCKED = {
    "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
    "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
    "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
}


def _manifest() -> Dict[str, Any]:
    return json.loads(EXT_JSON.read_text(encoding="utf-8"))


def _serve() -> Any:
    from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

    server = WorkbenchServer(
        ("127.0.0.1", 0), WorkbenchRequestHandler,
        hash_db=REPO / "core" / "beta_hashes.json",
        jobs_dir=REPO / "jobs", key_file=REPO / "jobs" / "rework_test.key",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


def _request(url: str, method: str = "GET", origin: str | None = None,
             body: Any = None) -> Any:
    headers: Dict[str, str] = {}
    if origin:
        headers["Origin"] = origin
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, dict(response.headers), response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read().decode("utf-8", "replace")


# -- item 3: CORS -----------------------------------------------------------
def test_cors_allows_only_loopback_origins() -> None:
    server, thread, base = _serve()
    try:
        for port in (1, 8765, 65535, 99999):
            origin = f"http://127.0.0.1:{port}"
            status, headers, _ = _request(base + "/api/health", origin=origin)
            assert status == 200
            assert headers.get("Access-Control-Allow-Origin") == origin
            assert "GET" in headers.get("Access-Control-Allow-Methods", "")
        for origin in ("http://localhost:8765", "http://127.0.0.2:8765",
                       "http://example.com", "https://127.0.0.1:8765",
                       "http://127.0.0.1.evil.com:8765", "null"):
            status, headers, _ = _request(base + "/api/health", origin=origin)
            assert status == 200
            assert "Access-Control-Allow-Origin" not in headers, origin
        # No Origin header at all: no CORS header either.
        status, headers, _ = _request(base + "/api/health")
        assert status == 200 and "Access-Control-Allow-Origin" not in headers
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


def test_cors_preflight_is_answered() -> None:
    server, thread, base = _serve()
    try:
        status, headers, _ = _request(
            base + "/api/route", method="OPTIONS", origin="http://127.0.0.1:12345")
        assert status in (200, 204), status
        assert headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1:12345"
        assert "POST" in headers.get("Access-Control-Allow-Methods", "")
        assert "Content-Type" in headers.get("Access-Control-Allow-Headers", "")
        status, headers, _ = _request(
            base + "/api/route", method="OPTIONS", origin="http://evil.example")
        assert "Access-Control-Allow-Origin" not in headers
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


# -- item 6: activate endpoint + gate-off messaging -------------------------
def test_activate_rejects_fake_code() -> None:
    server, thread, base = _serve()
    try:
        status, _headers, body = _request(
            base + "/api/activate", method="POST", body={"code": "GPUR-FAKE-FAKE-FAKE"})
        assert status == 403
        assert json.loads(body)["ok"] is False
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


def test_default_gate_is_off_and_page_has_no_activation_entry() -> None:
    server, thread, base = _serve()
    try:
        status, _headers, body = _request(base + "/api/health")
        assert status == 200
        assert json.loads(body)["beta_gate"] is False
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)
    panel = PANEL_HTML.read_text(encoding="utf-8")
    sidebar = SIDEBAR_HTML.read_text(encoding="utf-8")
    for page in (panel, sidebar):
        # No activation UI and no invite-code prompt when the gate is off.
        assert "/api/activate" not in page
        assert "激活码" not in page and "内测邀请码" not in page
    assert "beta_gate" in panel          # gate state is tracked for gating
    assert "state.betaGate" in panel


# -- item 4: extension.json flags -------------------------------------------
def test_manifest_flags_are_on_with_official_field_names() -> None:
    data = _manifest()
    assert data["isShowAtHeaderMenu"] is True
    assert data["isAllowExternalInteractions"] is True


def test_manifest_drops_unusable_sidebar_menu_item() -> None:
    items = _manifest()["headerMenus"]["pcb"][0]["menuItems"]
    register = [item["registerFn"] for item in items]
    assert register == ["dfmSafe", "route", "openPanel", "about"]
    titles = [item["title"] for item in items]
    assert "打开/呼出右侧布线栏" not in titles
    assert "全板自动布线" in titles
    assert any("关于" in t or "About" in t for t in titles)


# -- item 1 & 8: packaged iframe page ---------------------------------------
def test_eext_has_packaged_panel_page_from_single_source() -> None:
    """The panel ships byte for byte from ``gpurouter/web/panel.html``.

    Round 3 (2026-12-19): inside the EDA dialog the page is an ordinary
    document whose own ``fetch`` reaches the loopback service (verified on
    client 4.1.126), so the ``sys_ClientUrl`` shim that used to be prepended
    is gone: a single page implementation, nothing injected.
    """
    assert EEXT.is_file()
    src = PANEL_HTML.read_bytes()
    with zipfile.ZipFile(EEXT) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert "iframe/panel.html" in names
        # The documented path plus two mirrors (package root and dist/): the
        # archive layout is pinned by the package tests; all copies are identical.
        for mirror in ("panel.html", "dist/panel.html"):
            assert mirror in names
            assert archive.read(mirror) == archive.read("iframe/panel.html")
        manifest = json.loads(archive.read("extension.json").decode("utf-8"))
        assert manifest["isShowAtHeaderMenu"] is True
        assert manifest["isAllowExternalInteractions"] is True
        page = archive.read("iframe/panel.html")
    assert page == src
    assert page.lstrip().startswith(b"<!DOCTYPE html>")
    assert b"fetch shim" not in page
    assert "sys_ClientUrl" not in page.decode("utf-8")


def test_panel_page_has_no_directory_relative_resources() -> None:
    """Opening the page from dist/ must not change any resource path."""
    html = PANEL_HTML.read_text(encoding="utf-8")
    # All styling and logic are inline; no external/relative asset references.
    assert "<link" not in html.lower()
    assert "<img" not in html.lower()
    # Static asset refs are forbidden; dynamic hrefs (the writeback SES
    # download link, built from a root-relative /api/... URL) are fine.
    assert not re.search(r"(?:src|href)\s*=\s*[\"'][A-Za-z0-9_.][^\"']*[\"']", html, re.I)
    assert "url(" not in html.lower()
    # The API base is explicit (query ?port= or the 8765 default), never
    # location.pathname / location.origin of the package directory.
    assert '"http://127.0.0.1:"' in html
    assert "location.origin" not in html.split("const BASE", 1)[1].split("const POLL_MS", 1)[0] or \
        "if (/^https?:$/.test(location.protocol)) return location.origin" in html


def test_plugin_opens_packaged_html_with_official_signature() -> None:
    for path in SRC_FILES:
        text = path.read_text(encoding="utf-8")
        assert "PANEL_IFRAME" in text
        assert '"/iframe/panel.html"' in text
        assert "PANEL_IFRAME_ID" in text and '"gpurouter-panel"' in text
        # Official method form: (htmlFileName, width, height, id, props).
        block = text.split("function openPanel", 1)[1].split("function dfmSafe", 1)[0]
        assert "openIFrame(" in block
        assert "await " in block and "openIFrame(" in block  # Promise must be awaited
        assert "PANEL_CANDIDATES" in block and "PANEL_WIDTH" in block
        assert "title" in block
        # The documented location is first. (Round 2 had dist/ first on the
        # belief that the installer dropped new files; round 3 showed every
        # file is installed and openIFrame works, the path order only matters
        # as a fallback.)
        cand = text.split("PANEL_CANDIDATES", 1)[1].split("];", 1)[0]
        assert cand.index('"/iframe/panel.html"') < cand.index('"/dist/panel.html"')
        for p in ("/dist/panel.html", "dist/panel.html", "/iframe/panel.html",
                  "iframe/panel.html", "./iframe/panel.html", "/panel.html",
                  "panel.html", "./panel.html"):
            assert f'"{p}"' in cand, p
        assert "attempts" in block and "REJECT" in block
        # Failure must be surfaced through the official dialog API.
        assert "showInformationMessage" in block
        # No external URL / shell fallback remains.
        assert "http://" not in block and "sys_Shell" not in block


# -- item 2: no fetch / XHR / node:http in the plugin -----------------------
def test_plugin_source_has_no_disabled_http_transports() -> None:
    forbidden = ("fetch(", "XMLHttpRequest", "require(\"http", "require('http", "node:http")
    for path in SRC_FILES:
        text = path.read_text(encoding="utf-8")
        # Strip comments so documentation words never trip the check.
        code = re.sub(r"//[^\n]*", "", text)
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
        for token in forbidden:
            assert token not in code, (path.name, token)


# -- item 6 + 7: gate gate + empty board ------------------------------------
def test_route_403_message_only_when_gate_off() -> None:
    # The server source must gate the invite-code message explicitly.
    text = (REPO / "gpurouter" / "ui_server.py").read_text(encoding="utf-8")
    block = text.split("# ---- 1. Beta gate", 1)[1].split("# ---- 2.", 1)[0]
    assert "self.app.require_beta_code" in block
    assert "内测码门禁拦截" in block


def test_pull_skips_empty_board_documents() -> None:
    text = (REPO / "gpurouter" / "ui_server.py").read_text(encoding="utf-8")
    assert "_snapshot_component_count" in text
    assert "_real_pcb_documents" in text
    assert "_project_args(project)" in text  # --project is mandatory with multiple windows
    assert '"--window"' in text              # per-window fallback enumeration
    block = text.split("def _handle_lceda_pull", 1)[1].split("def _handle_lceda_push", 1)[0]
    assert "skipped_empty_documents" in block
    assert "(_snapshot_component_count(out) or 0) <= 0" in block
    assert "(_snapshot_component_count(out) or 0) > 0" in block


def test_real_pcb_documents_passes_project_and_enumerates_windows() -> None:
    from gpurouter.ui_server import _real_pcb_documents

    class Bridge:
        def __init__(self) -> None:
            self.calls = []

        def _project_args(self, project):
            return ["--project", project]

        def _run(self, args, timeout=20.0):
            self.calls.append(list(args))
            if "--project" in args:
                return {"ok": True, "stdout": json.dumps({"documents": [
                    {"type": "pcb", "name": "PCB1_1"},
                    {"type": "pcb", "name": "CyberDuck_1_1_1116"},
                ]})}
            return {"ok": False, "stdout": ""}

        def health(self):
            return {"ok": True, "windows": [{"windowId": "w1"}, {"windowId": "w2"}]}

    b = Bridge()
    docs = _real_pcb_documents(b, "m2_cyberduck_live_copy")
    assert docs == ["PCB1_1", "CyberDuck_1_1_1116"]
    assert b.calls[0] == ["doc", "ls", "--project", "m2_cyberduck_live_copy", "--json"]


def test_real_pcb_documents_multiple_windows_without_project() -> None:
    from gpurouter.ui_server import _real_pcb_documents

    class Bridge:
        def _project_args(self, project):
            return []

        def _run(self, args, timeout=20.0):
            if "--window" in args:
                wid = args[args.index("--window") + 1]
                return {"ok": True, "stdout": json.dumps({"documents": [
                    {"type": "pcb", "name": f"board_{wid}"},
                ]})}
            return {"ok": False, "stdout": ""}  # ambiguous without --project

        def health(self):
            return {"ok": True, "windows": [{"windowId": "w1"}, {"windowId": "w2"}]}

    docs = _real_pcb_documents(Bridge(), "")
    assert docs == ["board_w1", "board_w2"]


def test_parse_qs_is_imported_for_dfm() -> None:
    from gpurouter import ui_server

    assert callable(ui_server.parse_qs)
    text = (REPO / "gpurouter" / "ui_server.py").read_text(encoding="utf-8")
    assert "from urllib.parse import parse_qs" in text


def test_snapshot_component_count_helper(tmp_path: Path) -> None:
    from gpurouter.ui_server import _snapshot_component_count

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"components": []}), encoding="utf-8")
    real = tmp_path / "real.json"
    real.write_text(json.dumps({"components": [{}, {}, {}]}), encoding="utf-8")
    assert _snapshot_component_count(empty) == 0
    assert _snapshot_component_count(real) == 3
    assert _snapshot_component_count(tmp_path / "missing.json") is None


# -- item 8: no test_.py files in the source tree + locks --------------------
def test_no_test_py_files_in_extension_source() -> None:
    assert not list(PLUGIN.rglob("test_*.py"))


def test_locked_files_unchanged() -> None:
    for rel, digest in LOCKED.items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel
