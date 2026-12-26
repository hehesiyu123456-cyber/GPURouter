"""Regression tests: the sidebar must never pop a Windows error dialog.

Owner report 2026-12-19 (home PC): ``easyeda.exe`` fails to start with
0xc0000142, and the sidebar's ~1.5 s probe spawned one child -- and one
"easyeda.exe - Application Error" modal box -- every cycle.  These tests pin
the three fixes:

1. ``_run`` passes ``CREATE_NO_WINDOW`` / ``STARTF_USESHOWWINDOW`` on Windows
   and converts spawn failures (``FileNotFoundError`` / ``OSError``) into the
   bridge's normal ``{"ok": False, ...}`` payload instead of raising.
2. A failed health probe is cached for 30 s: repeated ``health`` / ``list_boards``
   calls inside that window never start another child; a success clears it.
3. The two arrows point the right way (collapse button -> right, collapsed
   tab strip -> left ``«``).

All offline, CPU-only, and fast: ``subprocess.run`` is stubbed, nothing spawns.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_ALIAS = "gpurouter_no_dialog_pkg"


def _load_repo_package():
    """Import THIS repository's ``gpurouter`` under a private alias.

    Other tests prepend an external E: checkout to ``sys.path``; the alias
    guarantees these tests exercise the files being edited here.
    """
    pkg_dir = REPO / "gpurouter"
    spec = importlib.util.spec_from_file_location(
        _ALIAS, pkg_dir / "__init__.py",
        submodule_search_locations=[str(pkg_dir)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_ALIAS] = module
    spec.loader.exec_module(module)
    return module


_pkg = _load_repo_package()
bridge = importlib.import_module(_ALIAS + ".io.lceda_bridge")
sidebar_app = importlib.import_module(_ALIAS + ".sidebar_app")
ui_server = importlib.import_module(_ALIAS + ".ui_server")


def _reset_cache():
    bridge._probe_failure_cache["result"] = None
    bridge._probe_failure_cache["at"] = 0.0


@pytest.fixture(autouse=True)
def _clean_cache():
    _reset_cache()
    yield
    _reset_cache()


# ---------------------------------------------------------------------------
# 1. spawn failures never raise, and children are hidden on Windows
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("exc", [
    FileNotFoundError(2, "No such file or directory"),
    OSError(5, "Access is denied"),
])
def test_run_converts_spawn_failure_to_failure_payload(monkeypatch, exc):
    """A child that cannot start yields ``ok=False``; no exception escapes."""
    def _boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(bridge.subprocess, "run", _boom)
    result = bridge._run(["health"], timeout=1.0)
    assert isinstance(result, dict)
    assert result["ok"] is False
    assert result["returncode"] is None
    assert result["error"]  # a non-empty reason reaches the UI label


def test_health_reports_failure_without_raising(monkeypatch):
    """The public ``health`` entry point follows the same no-raise contract."""
    def _boom(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(bridge.subprocess, "run", _boom)
    result = bridge.health()
    assert result["ok"] is False
    assert "error" in result and result["error"]


def test_child_process_kwargs_hide_window_on_windows(monkeypatch):
    """On Windows every child gets CREATE_NO_WINDOW + SW_HIDE; elsewhere {}. """
    real_name = bridge.os.name
    try:
        bridge.os.name = "nt"
        kwargs = bridge._child_process_kwargs()
        assert kwargs["creationflags"] == 0x08000000
        assert kwargs["startupinfo"].wShowWindow == 0
    finally:
        bridge.os.name = real_name

    try:
        bridge.os.name = "posix"
        assert bridge._child_process_kwargs() == {}
    finally:
        bridge.os.name = real_name


def test_run_forwards_child_process_kwargs(monkeypatch):
    """The single subprocess chokepoint actually applies the hide flags."""
    seen = {}

    def _fake_run(cmd, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

    monkeypatch.setattr(bridge.subprocess, "run", _fake_run)
    monkeypatch.setattr(bridge.os, "name", "nt")
    bridge._run(["health"], timeout=1.0)
    assert seen.get("creationflags") == 0x08000000
    assert seen.get("startupinfo") is not None


def test_quiet_windows_error_mode_calls_set_error_mode(monkeypatch):
    """SetErrorMode gets all three SEM_* bits, only on Windows."""
    seen = {}

    class _Kernel32:
        @staticmethod
        def SetErrorMode(mask):
            seen["mask"] = mask
            return 0

    class _Windll:
        kernel32 = _Kernel32()

    monkeypatch.setattr(bridge.os, "name", "nt")
    monkeypatch.setattr(bridge.ctypes, "windll", _Windll(), raising=False)
    bridge.quiet_windows_error_mode()
    assert seen["mask"] == (0x0001 | 0x0002 | 0x8000)

    seen.clear()
    monkeypatch.setattr(bridge.os, "name", "posix")
    bridge.quiet_windows_error_mode()
    assert "mask" not in seen


# ---------------------------------------------------------------------------
# 2. probe backoff: no repeated child spawn within 30 s of a failure
# ---------------------------------------------------------------------------
def test_failed_probe_is_cached_for_30_seconds(monkeypatch):
    """Repeated health/list_boards calls after a failure do not re-run the child."""
    calls = []

    def _boom(*args, **kwargs):
        calls.append(1)
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(bridge.subprocess, "run", _boom)
    first = bridge.health()
    assert first["ok"] is False
    assert len(calls) == 1

    # Several follow-up probes inside the window: still exactly one spawn.
    for _ in range(5):
        again = bridge.health()
        assert again["ok"] is False
        assert again["error"] == first["error"]
        list_boards = bridge.list_boards()
        assert list_boards["ok"] is False
    assert len(calls) == 1

    # Past the 30 s window a fresh probe is attempted (retry interval grew).
    bridge._probe_failure_cache["at"] = time.monotonic() - 31.0
    bridge.health()
    assert len(calls) == 2


def test_success_clears_failure_cache(monkeypatch):
    """One successful probe restores the normal (non-backoff) cadence."""
    def _boom(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(bridge.subprocess, "run", _boom)
    assert bridge.health()["ok"] is False
    assert bridge._probe_failure_cache["result"] is not None

    # Let the 30 s window elapse so a fresh probe is actually attempted.
    bridge._probe_failure_cache["at"] = time.monotonic() - 31.0

    payload = '{"ok": true, "status": "found", "raw": {"status": "found", "windows": []}}'
    monkeypatch.setattr(
        bridge.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0] if a else [], 0, stdout=payload, stderr=""),
    )
    assert bridge.health()["ok"] is True
    assert bridge._probe_failure_cache["result"] is None


def test_daemon_not_found_is_not_cached(monkeypatch):
    """EDA-not-open is a normal idle state, not a fault: probe every time."""
    payload = '{"ok": true, "status": "not_found", "raw": {"status": "not_found", "windows": []}}'
    calls = []

    def _probe(*args, **kwargs):
        calls.append(1)
        return subprocess.CompletedProcess(
            args[0] if args else [], 0, stdout=payload, stderr="",
        )

    monkeypatch.setattr(bridge.subprocess, "run", _probe)
    for _ in range(6):
        result = bridge.health()
        assert result["ok"] is False
        assert result["error"].startswith("daemon_not_found")

    # Every call really spawned the child -- no 30 s cache short-circuit.
    assert len(calls) == 6
    assert bridge._probe_failure_cache["result"] is None


def test_page_treats_daemon_not_found_as_not_a_real_failure():
    """applyLceda's real-failure predicate excludes daemon_not_found.

    The predicate is extracted from sidebar.html and executed with Node so
    the assertion covers the actual shipped JS, not a Python re-implementation.
    """
    import re
    import shutil
    import subprocess as _sp

    node = shutil.which("node")
    if not node:
        pytest.skip("node runtime not available")

    html = (REPO / "gpurouter" / "web" / "sidebar.html").read_text(encoding="utf-8")
    m = re.search(r"const rawError = .*?;\s*\n\s*const realFailure = ([^;]+);", html)
    assert m is not None, "realFailure predicate not found in applyLceda"
    predicate = m.group(1)

    js = (
        "function check(on, r){"
        "  const rawError = (r && (r.error || (r.health && r.health.error))) || '';"
        "  const realFailure = " + predicate + ";"
        "  return !!realFailure;"
        "}"
        "const out = ["
        "  check(false, {ok:false, error:'cli_spawn_failed: boom'}),"
        "  check(false, {ok:false, error:'timeout: ...'}),"
        "  check(false, {ok:false, health:{error:'daemon_not_found: status=x'}}),"
        "  check(false, {ok:false}),"
        "  check(true, {ok:true}),"
        "];"
        "process.stdout.write(JSON.stringify(out));"
    )
    proc = _sp.run([node, "-e", js], capture_output=True, text=True,
                   encoding="utf-8", errors="replace", timeout=10)
    assert proc.returncode == 0, proc.stderr
    import json as _json
    spawn_fail, timeout_fail, daemon_not_found, no_error, connected = _json.loads(proc.stdout)
    assert spawn_fail is True      # child spawn failure -> real failure
    assert timeout_fail is True    # timeout -> real failure
    assert daemon_not_found is False  # EDA not open -> NOT a real failure
    assert no_error is False       # no error field -> NOT a real failure
    assert connected is False      # success -> NOT a real failure


def test_page_failure_label_is_not_overwritten_and_is_humanized():
    """On a real failure the final projectLabel text stays the failure message.

    Verified window-side 2026-12-19: applyLceda wrote the reason but the second
    half of the function overwrote it with the plain "未连接" label.  This test
    executes the actual applyLceda body extracted from sidebar.html under Node
    with minimal DOM/state stubs and asserts the final text + humanized reason.
    """
    import re
    import shutil
    import subprocess as _sp

    node = shutil.which("node")
    if not node:
        pytest.skip("node runtime not available")

    html = (REPO / "gpurouter" / "web" / "sidebar.html").read_text(encoding="utf-8")
    # Extract the whole function (from its declaration to the line before the
    # next top-level function declaration).
    m = re.search(
        r"function applyLceda\(r\) \{.*?\n  \}\n\n  function applyHealth",
        html, re.S,
    )
    assert m is not None, "applyLceda body not found in sidebar.html"
    func = m.group(0)[: m.group(0).rindex("\n  }\n\n  function applyHealth") + len("\n  }")]

    js = (
        "const state = {edaOk:null, project:'', edaFailCount:0};"
        "const el = {textContent:'', title:'', className:''};"
        "const $ = () => el;"
        "const cons = {local:()=>{}};"
        "const updateButtons = () => {};"
        "const boardRows = () => [];"
        "const updateWizardConnection = () => {};"
        + func + "\n"
        "function run(r){ el.textContent=''; el.title=''; el.className='';"
        "  applyLceda(r); return {text:el.textContent, title:el.title, cls:el.className,"
        "  failCount:state.edaFailCount, project:state.project}; }"
        "const out = ["
        "  run({ok:false, error:'exit_1: dial tcp 127.0.0.1:60839'}),"
        "  run({ok:false, error:'cli_spawn_failed: boom'}),"
        "  run({ok:false, health:{error:'daemon_not_found: status=unknown'}}),"
        "  run({ok:false}),"
        "];"
        "process.stdout.write(JSON.stringify(out));"
    )
    proc = _sp.run([node, "-e", js], capture_output=True, text=True,
                   encoding="utf-8", errors="replace", timeout=10)
    assert proc.returncode == 0, proc.stderr
    import json as _json
    exit_one, spawn_fail, daemon_not_found, no_error = _json.loads(proc.stdout)

    assert exit_one["text"] == "嘉立创 EDA 检测失败：easyeda 命令退出码 1"
    assert exit_one["title"].startswith("嘉立创 EDA 检测失败：exit_1:")
    assert spawn_fail["text"] == "嘉立创 EDA 检测失败：easyeda 命令启动失败"
    assert spawn_fail["title"].startswith("嘉立创 EDA 检测失败：cli_spawn_failed:")
    # Non-real failures keep the original "未连接" label and clear the counter.
    assert daemon_not_found["text"] == "嘉立创 EDA 未连接"
    assert daemon_not_found["failCount"] == 0
    assert no_error["text"] == "嘉立创 EDA 未连接"
    assert no_error["failCount"] == 0


# ---------------------------------------------------------------------------
# 3. arrows
# ---------------------------------------------------------------------------
def test_collapse_button_chevron_points_right():
    """The docked panel collapses to the right: collapseBtn chevrons point right."""
    html = (REPO / "gpurouter" / "web" / "sidebar.html").read_text(encoding="utf-8")
    start = html.index('id="collapseBtn"')
    end = html.index("</button>", start)
    button = html[start:end]
    # Right-pointing chevrons: m13 17 5-5-5-5 / m6 17 5-5-5-5.
    assert '<path d="m13 17 5-5-5-5"/>' in button
    assert '<path d="m6 17 5-5-5-5"/>' in button
    # The old left-pointing paths must be gone.
    assert '<path d="m11 17-5-5 5-5"/>' not in button


def test_collapsed_tab_strip_has_left_arrow():
    """The thin tab strip shows a left « above GPURouter to pull the panel out."""
    source = (REPO / "gpurouter" / "sidebar_app.py").read_text(encoding="utf-8")
    assert "« GPURouter</span>" in source
    assert source.index("«") < source.index("GPURouter</span>")


def test_panel_html_has_no_collapse_arrows():
    """Confirmed: panel.html carries no « / » chevrons to fix."""
    text = (REPO / "gpurouter" / "web" / "panel.html").read_text(encoding="utf-8")
    assert "«" not in text and "»" not in text
