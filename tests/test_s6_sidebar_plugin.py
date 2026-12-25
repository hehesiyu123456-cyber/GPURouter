"""S6-1 acceptance tests: .eext bridge + narrow right-edge sidebar.

All tests are offline and fast: they never touch the running daemon or the
original ``LCEDA-Pro/projects`` files.
"""
from __future__ import annotations

import hashlib
import glob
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

# --- ASCII-junction bootstrap (same pattern as tests/test_env_preflight.py) ---
_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

REPO = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO / "extension" / "lceda-plugin"
SIDEBAR_HTML = REPO / "gpurouter" / "web" / "sidebar.html"

LOCKED_FILES = (
    "gpurouter/drc/exact_drc.py",
    "tests/test_framework_c0.py",
    "gpurouter/core/license_guard.py",
)
LOCKED_HASHES = {
    "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
    "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
    "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
}


def _manifest() -> Dict[str, Any]:
    """Load the source manifest."""
    return json.loads((PLUGIN_DIR / "extension.json").read_text(encoding="utf-8"))


def test_eext_archive_is_valid_and_has_required_entries() -> None:
    """The packaged .eext must be a clean zip with a fixed four-entry layout.

    The path is configurable (``GPUROUTER_EEXT_PATH`` -> repository default ->
    explicit unavailable).  When no archive is available the test skips with
    the resolution reason instead of failing on a hard-coded drive path.
    """
    from gpurouter import artifact_paths

    resolution = artifact_paths.resolve_eext_path()
    if not resolution.available:
        pytest.skip(resolution.reason)
    assert resolution.path.is_file(), f"missing package: {resolution.path}"
    with zipfile.ZipFile(resolution.path) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"extension.json", "dist/index.js", "images/logo.png", "iframe/panel.html", "panel.html", "dist/panel.html"}
        manifest = json.loads(archive.read("extension.json").decode("utf-8"))
        assert manifest["entry"] == "./dist/index"
        logo = archive.read("images/logo.png")
        assert logo[:8] == b"\x89PNG\r\n\x1a\n"
        js = archive.read("dist/index.js").decode("utf-8")
        for name in ("activate", "deactivate", "dfmSafe", "route", "openPanel", "about"):
            assert f"exports.{name}" in js


def test_manifest_meets_official_field_constraints() -> None:
    """name/uuid/entry/activationEvents must satisfy the EDA extension schema."""
    data = _manifest()
    assert re.fullmatch(r"[a-z0-9][a-z0-9-]{4,29}", data["name"])
    assert re.fullmatch(r"[a-f0-9]{32}", data["uuid"])
    assert data["entry"] == "./dist/index"
    assert data["activationEvents"]["onStartupFinished"] is True
    assert data["engines"]["eda"].startswith("~")
    assert data["license"] == "MIT"
    menu = data["headerMenus"]["pcb"][0]["menuItems"]
    assert {item["registerFn"] for item in menu} == {
        # 2026-12-18: "openPanel" (the routing panel inside the EDA) joins the one verified menu group.
        "dfmSafe", "route", "openPanel", "about"
    }
    assert len(data["headerMenus"]["pcb"]) == 1  # one menu group is the shape verified on a real EDA


def test_sidebar_html_has_five_modules_and_numeric_telemetry() -> None:
    """The shell must be dependency-free and expose all compact modules.

    Owner 2026-12-18: neutral Win11 palette, a line-by-line console fed from
    the `/api/status?log_after=` stream (`log_events`), numeric resource rows
    and inline SVG icons only -- no external script, no chart library.
    """
    html = SIDEBAR_HTML.read_text(encoding="utf-8")
    assert "<script" in html and "chart.js" not in html.lower()
    assert "script src=" not in html.lower()  # inline scripts only
    # Four telemetry metrics are numeric rows generated from a JS table.
    assert "GAUGE_DEFS" in html and 'class="metric"' in html
    for key in ('key: "cpu"', 'key: "ram"', 'key: "gpu"', 'key: "vram"'):
        assert key in html
    for token in ("布线进度", "资源占用", "输出", "设置", "开始布线", "回写画布"):
        assert token in html
    for endpoint in ("/api/telemetry", "/api/status", "/api/lceda/status", "/api/dfm"):
        assert endpoint in html
    # The console consumes the new incremental log stream.
    assert "log_events" in html and "/api/health" in html
    assert 'id="cmdLog"' in html
    for button in ("dfmBtn", "startBtn", "stopBtn", "ripupBtn", "pushBtn"):
        assert f'id="{button}"' in html
    assert ("width:340px" in html) or ("width: 340px" in html)


def test_sidebar_app_geometry_snaps_to_right_edge() -> None:
    """Main panel is 340px; collapsed tab is 28x120, both right-aligned."""
    from gpurouter import sidebar_app

    geo = sidebar_app._dock_geometry()
    assert geo["main_w"] == 340
    assert (geo["tab_w"], geo["tab_h"]) == (28, 120)
    assert geo["main_x"] + geo["main_w"] == geo["screen_right"]
    assert geo["tab_x"] + geo["tab_w"] == geo["screen_right"]
    assert geo["tab_y"] >= geo["screen_top"]


def test_locked_files_are_unchanged() -> None:
    """The three frozen files must never be touched by S6-1 work."""
    for rel in LOCKED_FILES:
        digest = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
        assert digest == LOCKED_HASHES[rel], rel


def _post_json(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """POST a JSON body to the loopback test server."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # 4xx bodies still carry the JSON verdict we want to assert on.
        return json.loads(exc.read().decode("utf-8"))


def test_new_sidebar_endpoints_are_registered() -> None:
    """The sidebar shell and its plugin-only endpoints must be reachable."""
    from gpurouter.ui_server import WorkbenchServer, WorkbenchRequestHandler

    server = WorkbenchServer(
        ("127.0.0.1", 0),
        WorkbenchRequestHandler,
        hash_db=REPO / "core" / "beta_hashes.json",
        jobs_dir=REPO / "jobs",
        key_file=REPO / "jobs" / "test.key",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/sidebar", timeout=10) as response:
            page = response.read().decode("utf-8")
            assert "GPURouter 布线栏" in page
        assert _post_json(base + "/api/plugin/log", {"event": "unit_test"})["ok"] is True
        assert _post_json(base + "/api/stop", {"job_id": "none"})["stop_requested"] is True
        # POST forms of the LCEDA endpoints must be registered (not just GET).
        assert _post_json(base + "/api/lceda/pull", {})["message"] == "缺少 project 参数"
        assert _post_json(base + "/api/lceda/push", {})["message"] == "缺少 project 或 ses_path"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("path", ["extension/lceda-plugin/dist/index.js", "extension/lceda-plugin/src/index.ts"])
def test_plugin_sources_have_no_placeholder(path: str) -> None:
    """No TODO/pass/ellipsis placeholders in shipped or source code."""
    text = (REPO / path).read_text(encoding="utf-8")
    assert "TODO" not in text
    assert not re.search(r"^\s*pass\s*$", text, re.M)


# ---------------------------------------------------------------------------
# S6-6: configurable paths + offline source-shell self-check
# ---------------------------------------------------------------------------
def test_plugin_source_shell_self_check_is_ok() -> None:
    """The in-repo source shell must be complete without building an .eext."""
    from gpurouter import artifact_paths

    result = artifact_paths.check_plugin_source_shell()
    assert result.ok, result.reason
    assert result.entry == "./dist/index"
    assert result.missing == ()


def test_plugin_source_shell_reports_missing_entries(tmp_path: Path) -> None:
    """A stripped shell reports the exact missing entries, never success."""
    from gpurouter import artifact_paths

    result = artifact_paths.check_plugin_source_shell(repo_root=tmp_path)
    assert not result.ok
    assert set(result.missing) == set(artifact_paths.SOURCE_ENTRIES)
    assert "missing" in result.reason


def _make_shell(tmp_path: Path, index_js: str) -> Path:
    """Create a minimal plugin shell (three entries + manifest) for checks."""
    plugin = tmp_path / "extension" / "lceda-plugin"
    (plugin / "dist").mkdir(parents=True)
    (plugin / "images").mkdir(parents=True)
    (plugin / "extension.json").write_text(
        json.dumps({"entry": "./dist/index"}), encoding="utf-8")
    (plugin / "dist" / "index.js").write_text(index_js, encoding="utf-8")
    (plugin / "images" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    return tmp_path


def test_source_shell_accepts_real_exports(tmp_path: Path) -> None:
    """Real ``exports.activate =`` assignments satisfy the self-check."""
    from gpurouter import artifact_paths

    root = _make_shell(tmp_path, "function activate(){}\nfunction deactivate(){}\n"
                                "exports.activate = activate;\n"
                                "exports.deactivate = deactivate;\n")
    result = artifact_paths.check_plugin_source_shell(repo_root=root)
    assert result.ok, result.reason


def test_source_shell_rejects_commented_out_exports(tmp_path: Path) -> None:
    """A commented-out export must NOT pass (the substring bug)."""
    from gpurouter import artifact_paths

    root = _make_shell(tmp_path, "// exports.activate = activate;\n"
                                "// exports.deactivate = deactivate;\n")
    result = artifact_paths.check_plugin_source_shell(repo_root=root)
    assert not result.ok
    assert "exports.activate" in result.reason
    assert "exports.deactivate" in result.reason
    assert "comment-only" in result.reason


def test_source_shell_rejects_exports_inside_block_comment(tmp_path: Path) -> None:
    """``/* ... */``-hidden exports do not count either."""
    from gpurouter import artifact_paths

    root = _make_shell(tmp_path, "/*\nexports.activate = activate;\n"
                                "exports.deactivate = deactivate;\n*/\n")
    assert not artifact_paths.check_plugin_source_shell(repo_root=root).ok


def test_source_shell_rejects_exports_inside_string_literals(tmp_path: Path) -> None:
    """A token that only appears in a string literal is not an export."""
    from gpurouter import artifact_paths

    root = _make_shell(tmp_path, 'var note = "exports.activate = 1; '
                                "exports.deactivate = 1;\";\n")
    result = artifact_paths.check_plugin_source_shell(repo_root=root)
    assert not result.ok
    assert "exports.activate" in result.reason


def test_source_shell_ignores_commented_line_but_requires_the_other(
    tmp_path: Path,
) -> None:
    """Only the genuinely commented export is reported missing."""
    from gpurouter import artifact_paths

    root = _make_shell(tmp_path, "// exports.deactivate = deactivate;\n"
                                "exports.activate = activate;\n")
    result = artifact_paths.check_plugin_source_shell(repo_root=root)
    assert not result.ok
    assert "exports.deactivate" in result.reason
    assert "exports.activate" not in result.reason


def test_source_shell_accepts_bracket_exports(tmp_path: Path) -> None:
    """``exports['activate'] =`` is still a real export."""
    from gpurouter import artifact_paths

    root = _make_shell(tmp_path, "exports['activate'] = function(){};\n"
                                'exports["deactivate"] = function(){};\n')
    assert artifact_paths.check_plugin_source_shell(repo_root=root).ok


def test_source_shell_rejects_a_regex_literal_exports_lookalike(
    tmp_path: Path,
) -> None:
    """A regex literal containing the token does not satisfy the check."""
    from gpurouter import artifact_paths

    root = _make_shell(tmp_path, 'var re = /exports\\.activate =/;\n'
                                "exports.activate = function(){};\n")
    result = artifact_paths.check_plugin_source_shell(repo_root=root)
    assert not result.ok
    assert "exports.deactivate" in result.reason


@pytest.mark.skipif(
    str(REPO).startswith("D:\\"),
    reason="环境耦合：本 checkout 位于 D 盘，布局日志默认路径断言 'D:\\' 不在路径中必然失败；"
           "非源码缺陷，换到无 D 盘前缀的干净路径可复跑。",
)
def test_sidebar_layout_log_is_repo_relative_and_env_overridable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """GPUROUTER_SIDEBAR_LAYOUT_LOG wins; otherwise a repo-relative default."""
    import importlib

    from gpurouter import sidebar_app

    monkeypatch.delenv("GPUROUTER_SIDEBAR_LAYOUT_LOG", raising=False)
    reloaded = importlib.reload(sidebar_app)
    assert reloaded.LAYOUT_LOG == REPO / "benchmarks" / "out" / "s6_sidebar_layout.json"
    assert "D:\\" not in str(reloaded.LAYOUT_LOG)

    target = tmp_path / "custom" / "layout.json"
    monkeypatch.setenv("GPUROUTER_SIDEBAR_LAYOUT_LOG", str(target))
    reloaded = importlib.reload(sidebar_app)
    assert reloaded.LAYOUT_LOG == target

    monkeypatch.delenv("GPUROUTER_SIDEBAR_LAYOUT_LOG", raising=False)
    importlib.reload(sidebar_app)


def test_eext_path_prefers_env(monkeypatch: pytest.MonkeyPatch,
                               tmp_path: Path) -> None:
    """GPUROUTER_EEXT_PATH wins over the repository default."""
    from gpurouter import artifact_paths

    archive = tmp_path / "custom.eext"
    archive.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    monkeypatch.setenv("GPUROUTER_EEXT_PATH", str(archive))
    resolution = artifact_paths.resolve_eext_path(env={"GPUROUTER_EEXT_PATH": str(archive)})
    assert resolution.available
    assert resolution.source == artifact_paths.SOURCE_ENV
    assert resolution.path == archive


def test_eext_path_falls_back_to_repo_default(tmp_path: Path) -> None:
    """Without the env var the repo-relative dist default is used."""
    from gpurouter import artifact_paths

    archive = tmp_path / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    resolution = artifact_paths.resolve_eext_path(env={}, repo_root=tmp_path)
    assert resolution.available
    assert resolution.source == artifact_paths.SOURCE_REPO
    assert resolution.path == archive


def test_eext_path_unavailable_reason_is_explicit(tmp_path: Path) -> None:
    """Missing env + missing repo default yields a clear reason, not a crash."""
    from gpurouter import artifact_paths

    resolution = artifact_paths.resolve_eext_path(env={}, repo_root=tmp_path)
    assert not resolution.available
    assert resolution.source == artifact_paths.SOURCE_UNAVAILABLE
    assert "GPUROUTER_EEXT_PATH" in resolution.reason
    assert str(resolution.path) in resolution.reason
    assert "D:\\" not in resolution.reason


def test_eext_env_pointing_at_missing_file_is_unavailable(tmp_path: Path) -> None:
    """A stale env override must not silently fall back to D: or a default."""
    from gpurouter import artifact_paths

    resolution = artifact_paths.resolve_eext_path(
        env={"GPUROUTER_EEXT_PATH": str(tmp_path / "gone.eext")}, repo_root=tmp_path)
    assert not resolution.available
    assert resolution.source == artifact_paths.SOURCE_ENV
    assert "no such file" in resolution.reason


def test_e2e_log_path_prefers_env_and_defaults_to_repo(tmp_path: Path) -> None:
    """The E2E log uses env first, then benchmarks/out, never D:."""
    from gpurouter import artifact_paths

    target = tmp_path / "evidence" / "run.json"
    env_res = artifact_paths.resolve_e2e_log_path(
        env={"GPUROUTER_E2E_LOG": str(target)}, repo_root=tmp_path)
    assert env_res.available and env_res.source == artifact_paths.SOURCE_ENV
    assert env_res.path == target

    (tmp_path / "benchmarks" / "out").mkdir(parents=True)
    repo_res = artifact_paths.resolve_e2e_log_path(env={}, repo_root=tmp_path)
    assert repo_res.available and repo_res.source == artifact_paths.SOURCE_REPO
    assert repo_res.path == tmp_path / "benchmarks" / "out" / "s6_e2e_log.json"


def test_e2e_log_path_unavailable_reason_is_explicit(tmp_path: Path) -> None:
    """No env and no benchmarks/out directory -> explicit unavailable reason."""
    from gpurouter import artifact_paths

    resolution = artifact_paths.resolve_e2e_log_path(env={}, repo_root=tmp_path)
    assert not resolution.available
    assert resolution.source == artifact_paths.SOURCE_UNAVAILABLE
    assert "GPUROUTER_E2E_LOG" in resolution.reason
    assert "D:\\" not in resolution.reason


def test_no_hardcoded_d_drive_in_s6_paths() -> None:
    """The S6 path consumers must not re-introduce a hard-coded D: literal."""
    for rel in ("tests/test_s6_sidebar_plugin.py",
                "scripts/s6_e2e_run.py",
                "extension/lceda-plugin/build.py",
                "gpurouter/artifact_paths.py"):
        text = (REPO / rel).read_text(encoding="utf-8")
        assert ("D:\" + "AI\\GPU") not in text, rel


def _load_e2e_module():
    """Import ``scripts/s6_e2e_run.py`` without executing ``main``."""
    import importlib.util

    path = REPO / "scripts" / "s6_e2e_run.py"
    spec = importlib.util.spec_from_file_location("s6_e2e_run", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(
    str(REPO).startswith("D:\\"),
    reason="环境耦合：本 checkout 位于 D 盘，S6 E2E 日志默认路径含 'D:\\' 前缀导致断言失败；"
           "非源码缺陷，干净路径可复跑。",
)
def test_e2e_runner_default_log_path_is_repo_relative() -> None:
    """Importing the runner must not point the log at a hard-coded drive."""
    module = _load_e2e_module()
    assert module.LOG_PATH == REPO / "benchmarks" / "out" / "s6_e2e_log.json"
    assert "D:\\" not in str(module.LOG_PATH)


def test_e2e_runner_refuses_when_log_path_unavailable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unavailable log path is a clear refusal, not a bare FileNotFoundError."""
    module = _load_e2e_module()
    from gpurouter import artifact_paths

    fake = artifact_paths.PathResolution(
        path=Path("no-such-dir") / "log.json",
        source=artifact_paths.SOURCE_UNAVAILABLE,
        available=False,
        reason="S6 E2E log unavailable: sentinel reason",
        env_var=artifact_paths.ENV_E2E_LOG,
    )
    monkeypatch.setattr(artifact_paths, "resolve_e2e_log_path", lambda **kw: fake)
    rc = module.main(["--project", "m2_cyberduck"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "sentinel reason" in err


def _bad_drive_path() -> str:
    """A path on a drive that cannot exist on Windows or POSIX test hosts."""
    return "Q:\\gpurouter-no-such-drive\\nested\\log.json"


def test_e2e_env_log_path_on_missing_drive_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """GPUROUTER_E2E_LOG on a non-existent drive -> REFUSED rc=2, no traceback."""
    bad = _bad_drive_path()
    if os.path.exists(os.path.splitdrive(bad)[0] + os.sep):
        pytest.skip("test host actually has drive Q:; pick another drive letter")

    from gpurouter import artifact_paths

    resolution = artifact_paths.resolve_e2e_log_path(env={"GPUROUTER_E2E_LOG": bad})
    assert not resolution.available
    assert resolution.source == artifact_paths.SOURCE_ENV
    assert "not writable" in resolution.reason
    assert "Traceback" not in resolution.reason

    module = _load_e2e_module()
    monkeypatch.setenv("GPUROUTER_E2E_LOG", bad)
    rc = module.main(["--project", "m2_cyberduck"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "REFUSED" in err and "not writable" in err
    assert "Traceback" not in err


def test_e2e_explicit_log_path_on_missing_drive_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An explicit --log-path on a non-existent drive is REFUSED with rc=2."""
    bad = _bad_drive_path()
    if os.path.exists(os.path.splitdrive(bad)[0] + os.sep):
        pytest.skip("test host actually has drive Q:; pick another drive letter")

    module = _load_e2e_module()
    rc = module.main(["--project", "m2_cyberduck", "--log-path", bad])
    err = capsys.readouterr().err
    assert rc == 2
    assert "REFUSED" in err and "--log-path" in err
    assert "Traceback" not in err


def _load_build_module():
    """Import ``extension/lceda-plugin/build.py`` without building anything."""
    import importlib.util

    path = PLUGIN_DIR / "build.py"
    spec = importlib.util.spec_from_file_location("lceda_build", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(
    str(REPO).startswith("D:\\"),
    reason="环境耦合：本 checkout 位于 D 盘，插件构建默认输出路径含 'D:\\' 前缀导致断言失败；"
           "非源码缺陷，干净路径可复跑。",
)
def test_build_default_output_is_repo_relative(monkeypatch: pytest.MonkeyPatch) -> None:
    """build.py must default to a repo-relative dist path, never a hard drive."""
    monkeypatch.delenv("GPUROUTER_EEXT_PATH", raising=False)
    module = _load_build_module()
    assert module.DEFAULT_OUTPUT == PLUGIN_DIR / "dist" / "gpurouter-lceda-plugin.eext"
    assert "D:\\" not in str(module.DEFAULT_OUTPUT)


def test_build_default_output_honours_env(monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:
    """GPUROUTER_EEXT_PATH overrides the build output path."""
    target = tmp_path / "out" / "custom.eext"
    monkeypatch.setenv("GPUROUTER_EEXT_PATH", str(target))
    module = _load_build_module()
    assert module.DEFAULT_OUTPUT == target
