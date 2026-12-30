"""EDA-embedded main routing panel: `/panel` page + `openPanel` menu entry.

Offline and fast: never touches the running daemon, a GPU, or the real
``LCEDA-Pro/projects`` files.  Complements ``tests/test_s6_sidebar_plugin.py``,
which stays untouched and must keep passing.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict

import pytest

# --- ASCII-junction bootstrap (same pattern as tests/test_s6_sidebar_plugin.py) ---
# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
_PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

REPO = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO / "extension" / "lceda-plugin"
PANEL_HTML = REPO / "gpurouter" / "web" / "panel.html"
SIDEBAR_HTML = REPO / "gpurouter" / "web" / "sidebar.html"
PLUGIN_SOURCES = (
    PLUGIN_DIR / "src" / "index.ts",
    PLUGIN_DIR / "dist" / "index.js",
)

#: Every element the panel must expose (one id per key element of the spec).
REQUIRED_IDS = (
    "engineDot", "engineText", "lcedaDot", "projectLabel",   # project + connection
    "startBtn", "stopBtn", "pushBtn",                        # the three actions
    "overallPct", "stagePips", "stageName",                  # segmented progress
    "round", "net", "conflicts", "ab", "rate", "eta",        # round / net / conflicts / rate / ETA
    "cmdLog", "clearBtn", "copyBtn", "jumpBtn", "rawBtn",    # output area
    "resRate", "resTasks", "resVias", "resDrc", "nativeDrc", # results
)


def _manifest() -> Dict[str, Any]:
    return json.loads((PLUGIN_DIR / "extension.json").read_text(encoding="utf-8"))


def _panel() -> str:
    return PANEL_HTML.read_text(encoding="utf-8")


def _serve() -> Any:
    """Start a loopback ``WorkbenchServer`` and yield its base URL."""
    from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

    server = WorkbenchServer(
        ("127.0.0.1", 0),
        WorkbenchRequestHandler,
        hash_db=REPO / "core" / "beta_hashes.json",
        jobs_dir=REPO / "jobs",
        key_file=REPO / "jobs" / "test.key",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


def test_panel_route_serves_the_page() -> None:
    """`GET /panel` must return the HTML page, and `/sidebar` must be untouched."""
    server, thread, base = _serve()
    try:
        with urllib.request.urlopen(base + "/panel", timeout=10) as response:
            assert response.status == 200
            assert response.headers.get_content_type() == "text/html"
            page = response.read().decode("utf-8")
        assert "GPURouter 布线面板" in page
        assert page == _panel()
        # The existing sidebar route must still work exactly as before.
        with urllib.request.urlopen(base + "/sidebar", timeout=10) as response:
            assert response.status == 200
            assert "GPURouter 布线栏" in response.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_panel_html_has_every_key_element_id() -> None:
    """Each required element exists once, with the exact id."""
    html = _panel()
    for element_id in REQUIRED_IDS:
        assert html.count(f'id="{element_id}"') == 1, element_id


def test_panel_uses_the_same_endpoints_and_log_stream_as_the_sidebar() -> None:
    """Same interfaces, same incremental `log_after` pull, same `log_tail` fallback."""
    html = _panel()
    for endpoint in ("/api/status", "/api/health", "/api/lceda/status",
                     "/api/lceda/pull", "/api/lceda/push-last", "/api/route",
                     "/api/stop", "/api/dfm"):
        assert endpoint in html, endpoint
    assert "log_after=" in html and "log_events" in html
    assert "log_tail" in html            # fallback for a server without log_events
    assert "active_job_id" in html       # follows a job that is already running
    # No external script, no chart library, no second implementation of the backend.
    assert "script src=" not in html.lower()
    assert "chart.js" not in html.lower()


def test_panel_looks_like_the_sidebar() -> None:
    """Palette, buttons and console styling are copied from sidebar.html."""
    panel, sidebar = _panel(), SIDEBAR_HTML.read_text(encoding="utf-8")
    for token in ("--bg: #F3F3F3", "--accent: #0067C0", "--bg: #202020",
                  "--accent: #4CC2FF", "--console-bg: #FFFFFF",
                  'prefers-color-scheme: dark', "data-theme"):
        assert token in panel, token
    # No gradient / glow / ring gauge / emoji / numbered cards / big radius.
    assert "gradient" not in panel.lower()
    assert "border-radius: 1" not in panel and "border-radius: 2" not in panel
    # Only the ASCII copy-feedback checkmark is permitted (no decorative glyphs).
    # Strip the single functional checkmark used by "已复制 ✓" before the no-emoji scan.
    assert not re.search(r"[\U0001F300-\U0001FAFF☀-➿]", panel.replace(" ✓", ""))
    # Narrower than the sidebar is not allowed: it is the wide main panel.
    assert "min-width: 560px" in panel and "max-width: 720px" in panel
    # The console line markup is built the same way as in the sidebar.
    assert 'el.className = "ln lv-"' in panel and 'el.className = "ln lv-"' in sidebar


def test_plugin_source_has_the_panel_menu_item_and_openiframe_call() -> None:
    """Both the TS source and the shipped CommonJS bundle open `/panel`."""
    for path in PLUGIN_SOURCES:
        text = path.read_text(encoding="utf-8")
        assert 'PANEL_IFRAME = "/iframe/panel.html"' in text, path
        assert "function openPanel" in text, path
        assert "sys_IFrame.openIFrame" in text, path
        assert "PANEL_CANDIDATES" in text.split("function openPanel", 1)[1], path
        assert "exports.openPanel = openPanel;" in text or re.search(r"export \{ dfmSafe, route, openSidebar, openPanel, openMcpAccess, about(?:, [A-Za-z_][A-Za-z0-9_]*)* \};", text), path
    # The full-board route must open the panel after its result dialog.
    for path in PLUGIN_SOURCES:
        text = path.read_text(encoding="utf-8")
        after_dialog = text.split("GPURouter 布线完成", 1)[1]
        assert "openPanel();" in after_dialog, path


def test_manifest_registers_openpanel_and_keeps_the_four_original_items() -> None:
    """One PCB menu group; it carries the four original entries plus `openPanel`."""
    groups = _manifest()["headerMenus"]["pcb"]
    assert len(groups) == 1, "the verified layout is a single group under pcb"
    group = groups[0]
    assert group["id"] == "gpurouter"
    register = [item["registerFn"] for item in group["menuItems"]]
    # The sidebar entry was removed: sys_Shell/IPC are unavailable in the EDA
    # sandbox and there is no local control endpoint to expand the window.
    assert set(register) == {"dfmSafe", "route", "openSidebar", "openPanel", "openMcpAccess", "about"}
    assert len(register) == len(set(register)), "no duplicate menu entries"
    # Position: right after the full-board route.
    assert register.index("openPanel") == 1
    titles = [item["title"] for item in group["menuItems"]]
    assert "打开布线面板" in titles
    assert any("MCP" in t for t in titles)
    # No second group left behind.
    assert "gpurouterPanel" not in json.dumps(_manifest())


def test_plugin_source_shell_self_check_is_ok() -> None:
    """The in-repo source shell is still complete and exports activate/deactivate."""
    from gpurouter import artifact_paths

    result = artifact_paths.check_plugin_source_shell()
    assert result.ok, result.reason
    assert result.entry == "./dist/index"
    assert result.missing == ()


def test_panel_page_is_self_contained() -> None:
    """No placeholder markers and no external stylesheet in the panel."""
    html = _panel()
    assert "TODO" not in html
    assert "<link" not in html.lower()
    # The only absolute URL is the loopback fallback when the page is opened from disk.
    assert "https://" not in html
    assert html.count("http://") == 1 and "http://127.0.0.1:" in html
