"""v1.0 产品级「P1 像人布标准预设一键开关」CLI / EasyEDA 面板 / 守卫纯 CPU 单测。

覆盖：
- 默认 `reference`（不传 --preset）全开关 0、逐字节等价参照，且 CLI 输出结构与
  原有字段 100% 兼容；
- `--preset humanlike` 从 `config/presets/humanlike.env` 展开全部 9 个 P1 开关，
  不误开 P3 诊断开关；
- `--set GPUROUTER_*=VALUE` / 环境变量对单开关的显式覆盖（含 P3 显式开启）；
- `POST /api/route` 的 preset 校验、状态/结果 JSON 的 preset 与开关快照回显；
- EasyEDA 面板 `panel.html` 与 `.eext` 打包同步；
- 受控核心文件清单与三道锁 SHA-256 零改动。
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import threading
import zipfile
from pathlib import Path
from unittest import mock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import gpurouter.cli as cli  # noqa: E402
import gpurouter.config as preset_cfg  # noqa: E402
import gpurouter.ui_server as ui_server  # noqa: E402
from gpurouter.cli import build_parser, main  # noqa: E402

PANEL_HTML = Path(ROOT) / "gpurouter" / "web" / "panel.html"
EEXT = Path(ROOT) / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext"
PRESET_ENV = Path(ROOT) / "config" / "presets" / "humanlike.env"
PKG_PRESET_ENV = Path(ROOT) / "gpurouter" / "config" / "presets" / "humanlike.env"

# 三道锁（与 tests/test_v2_corridor_20261224.py 口径一致）
LOCKED_FILES = {
    "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
    "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
    "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
}


def _clean_env(monkeypatch):
    """Remove every GPUROUTER_* var so full-suite env crosstalk cannot leak.

    Other test modules (e.g. test_release_v2_gate / test_v2_cn_path) call
    ``gpu_gate.apply_jit_environment()``, which writes the infra keys
    ``GPUROUTER_ASCII_ROOT`` and ``GPUROUTER_PYTHON`` into ``os.environ`` and
    never removes them.  Those keys are not part of the routing-mode switch set
    (``INFRA_KEYS``), so leaving them behind breaks exact snapshot assertions
    when this module runs after them in a full pytest session.  Clearing *all*
    ``GPUROUTER_*`` keys here restores an isolated baseline for every test in
    this file while leaving non-GPUROUTER infrastructure untouched.
    """
    for key in list(os.environ):
        if key.startswith("GPUROUTER_"):
            monkeypatch.delenv(key, raising=False)


def _run_cli_route_stubbed(argv, monkeypatch, env_overrides=None):
    """Run `cmd_route` with the engine stubbed; capture env + reported payload."""
    _clean_env(monkeypatch)
    for k, v in (env_overrides or {}).items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)
    captured = {}

    class _Stop(Exception):
        pass

    class _Board:
        layers = ()
        nets = {}

        def summary_dict(self):
            return {"name": "stub", "layers": 2, "pads": 0, "nets": 0}

    class _Result:
        telemetry = {"routing": {"routed_tasks": 1, "total_tasks": 1}}
        drc_report = None
        unrouted_pairs = []

    class _FakeProgress:
        def as_dict(self):
            return {"phase": "done", "overall_pct": 100.0}

    class _FakeBus:
        def load_board(self, _path):
            return _Board()

    def _fake_engine(**kwargs):
        captured["engine_config"] = kwargs.get("config")
        captured["env_at_engine"] = preset_cfg.preset_snapshot()
        return mock.Mock(
            bus=_FakeBus(),
            route_board=lambda board, cs: _Result(),
        )

    with mock.patch.object(cli, "RoutingEngine", side_effect=_fake_engine), \
         mock.patch.object(cli, "create_default_bus", return_value=_FakeBus()), \
         mock.patch.object(cli, "reset_progress", return_value=_FakeProgress()), \
         mock.patch.object(cli, "export_ses", return_value={"tracks": 0, "vias": 0}):
        args = build_parser().parse_args(argv)
        rc = cli.cmd_route(args)
    return rc, captured


class _ServerHarness:
    """Loopback HTTP server with the routing worker stubbed (pure CPU)."""

    def __init__(self, tmp_path, default_preset="reference"):
        self.tmp_path = Path(tmp_path)
        self.server = ui_server.WorkbenchServer(
            ("127.0.0.1", 0),
            ui_server.WorkbenchRequestHandler,
            hash_db=self.tmp_path / "hashes.json",
            jobs_dir=self.tmp_path / "jobs",
            key_file=self.tmp_path / "key",
            force_cpu=True,
            default_preset=default_preset,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Accept": "application/json"}
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        status = resp.status
        conn.close()
        return status, json.loads(data)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


# ---------------------------------------------------------------------------
# 1. Parser / preset loading
# ---------------------------------------------------------------------------
def test_parser_default_preset_is_reference() -> None:
    args = build_parser().parse_args(["route", "-i", "a.json", "-o", "a.ses"])
    assert args.preset == "reference"  # CLI regression baseline stays reference; UI/extension default is humanlike
    assert getattr(args, "preset_set", None) is None
    args = build_parser().parse_args(["--preset", "humanlike", "route", "-i", "a", "-o", "b"])
    assert args.preset == "humanlike"
    args = build_parser().parse_args(["--preset", "humanlike", "--set", "GPUROUTER_HR_ORDER=0",
                                      "route", "-i", "a", "-o", "b"])
    assert args.preset_set == ["GPUROUTER_HR_ORDER=0"]


def test_preset_file_single_source_and_p1_keys() -> None:
    assert PRESET_ENV.read_bytes() == PKG_PRESET_ENV.read_bytes()
    values = preset_cfg.load_preset("humanlike")
    assert set(values) == set(preset_cfg.HUMANLIKE_KEYS)
    assert len(values) == len(preset_cfg.HUMANLIKE_KEYS)
    for key in ("GPUROUTER_TRUE_WIDTH", "GPUROUTER_NECK_BASE_6MIL", "GPUROUTER_SES_EXACT_VIA",
                "GPUROUTER_HR_ORDER", "GPUROUTER_HR_DIFF", "GPUROUTER_HR_BUNDLE",
                "GPUROUTER_FIX_TIER_PENALTY_RESTORE"):
        assert values[key] == "1"
    assert values["GPUROUTER_HR_TIME_BUDGET_SEC"] == "1200"
    assert values["GPUROUTER_AUTHOR_RULES"] == ""
    # No P3 diagnostic / tuning switch is exported by P1.
    for key in ("GPUROUTER_V2_CORRIDOR", "GPUROUTER_DIFF_COUPLE", "GPUROUTER_P3D_OVERLAY",
                "GPUROUTER_RETRY_RIPPED", "GPUROUTER_FAST_PATHFINDER", "GPUROUTER_BATCH_ROUTE",
                "GPUROUTER_DRC_LOCAL_SHADOW"):
        assert key not in values
    assert preset_cfg.load_preset("reference") == {}


def test_invalid_preset_names_are_rejected(monkeypatch) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(ValueError):
        preset_cfg.normalize_preset("diagnostic")
    with pytest.raises(ValueError):
        preset_cfg.normalize_preset("P1")
    with pytest.raises(SystemExit) as exc:
        main(["--preset", "diagnostic", "route", "-i", "a", "-o", "b"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# 2. CLI behavior & byte-identical default
# ---------------------------------------------------------------------------
def test_cli_default_matches_original_output_exactly(monkeypatch, capsys) -> None:
    """Without --preset: zero GPUROUTER_* switches, original JSON key set unchanged."""
    rc, captured = _run_cli_route_stubbed(
        ["route", "-i", "a.json", "-o", "a.ses"], monkeypatch,
        env_overrides={k: None for k in preset_cfg.HUMANLIKE_KEYS},
    )
    assert rc == 0
    assert captured["env_at_engine"] == {}
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"board", "preset", "preset_env", "ses", "telemetry", "progress", "drc"}
    assert out["preset"] == "reference"
    assert out["preset_env"] == {}
    # Original payload keys are byte-identical to the pre-preset implementation.
    out.pop("preset")
    out.pop("preset_env")
    assert out == {
        "board": {"name": "stub", "layers": 2, "pads": 0, "nets": 0},
        "ses": {"tracks": 0, "vias": 0},
        "telemetry": {"routing": {"routed_tasks": 1, "total_tasks": 1}},
        "progress": {"phase": "done", "overall_pct": 100.0},
        "drc": None,
    }


def test_cli_humanlike_expands_all_p1_switches(monkeypatch, capsys) -> None:
    rc, captured = _run_cli_route_stubbed(
        ["--preset", "humanlike", "route", "-i", "a.json", "-o", "a.ses"], monkeypatch,
    )
    assert rc == 0
    assert captured["env_at_engine"] == preset_cfg.load_preset("humanlike")
    out = json.loads(capsys.readouterr().out)
    assert out["preset"] == "humanlike"
    assert out["preset_env"] == captured["env_at_engine"]
    assert "GPUROUTER_V2_CORRIDOR" not in out["preset_env"]


def test_cli_explicit_overrides_via_set_and_env(monkeypatch, capsys) -> None:
    rc, captured = _run_cli_route_stubbed(
        ["--preset", "humanlike", "--set", "GPUROUTER_HR_ORDER=0",
         "--set", "GPUROUTER_V2_CORRIDOR=1",
         "route", "-i", "a.json", "-o", "a.ses"],
        monkeypatch,
        env_overrides={"GPUROUTER_HR_DIFF": "0"},
    )
    assert rc == 0
    env = captured["env_at_engine"]
    assert env["GPUROUTER_HR_ORDER"] == "0"
    assert env["GPUROUTER_HR_DIFF"] == "0"     # explicit env overrides preset
    assert env["GPUROUTER_HR_BUNDLE"] == "1"   # untouched P1 switch still on
    assert env["GPUROUTER_V2_CORRIDOR"] == "1" # explicit P3 opt-in allowed
    out = json.loads(capsys.readouterr().out)
    assert out["preset"] == "humanlike" and out["preset_env"] == env


def test_cli_rejects_invalid_set_syntax(monkeypatch, capsys) -> None:
    rc, _ = _run_cli_route_stubbed(
        ["--preset", "humanlike", "--set", "HR_ORDER=0", "route", "-i", "a", "-o", "b"],
        monkeypatch,
    )
    assert rc == 2
    assert "GPUROUTER_*" in capsys.readouterr().err


def test_cli_reference_clears_inherited_switches_but_keeps_backend(monkeypatch, capsys) -> None:
    rc, captured = _run_cli_route_stubbed(
        ["route", "-i", "a.json", "-o", "a.ses"], monkeypatch,
        env_overrides={"GPUROUTER_BACKEND": "cpu", "GPUROUTER_HR_BUNDLE": "1"},
    )
    assert rc == 0
    assert captured["env_at_engine"] == {"GPUROUTER_BACKEND": "cpu"}


# ---------------------------------------------------------------------------
# 3. ui_server /api/route & /api/status & /api/health
# ---------------------------------------------------------------------------
def test_ui_server_health_and_default_preset(tmp_path, monkeypatch) -> None:
    _clean_env(monkeypatch)
    h = _ServerHarness(tmp_path)
    try:
        status, health = h.request("GET", "/api/health")
        assert status == 200 and health["ok"]
        assert health["presets"] == ["reference", "humanlike"]
        assert health["default_preset"] == "reference"
        assert ui_server.build_arg_parser().parse_args([]).preset == "humanlike"
        assert ui_server.build_arg_parser().parse_args(["--preset", "humanlike"]).preset == "humanlike"
    finally:
        h.close()


def test_ui_route_rejects_bad_preset_and_bad_overrides(tmp_path, monkeypatch) -> None:
    _clean_env(monkeypatch)
    h = _ServerHarness(tmp_path)
    try:
        board = tmp_path / "b.json"
        board.write_text("{}", encoding="utf-8")
        for payload, needle in (
            ({"board_path": str(board), "preset": "diagnostic"}, "未知布线预设"),
            ({"board_path": str(board), "preset": "P3"}, "未知布线预设"),
            ({"board_path": str(board), "preset_env": ["HR_ORDER=1"]}, "JSON 对象"),
            ({"board_path": str(board), "preset_env": {"HR_ORDER": "1"}}, "GPUROUTER_*"),
            ({"board_path": str(board), "preset_env": {"GPUROUTER_HR_ORDER": [1]}}, "标量"),
        ):
            status, body = h.request("POST", "/api/route", payload)
            assert status == 400, payload
            assert needle in body["message"], body
    finally:
        h.close()


def test_ui_route_default_is_reference_and_status_echoes_snapshot(tmp_path, monkeypatch) -> None:
    """No `preset` in POST /api/route -> all switches off, echoed in status & report."""
    _clean_env(monkeypatch)
    h = _ServerHarness(tmp_path)
    seen = {"done": threading.Event()}

    def _fake_worker(server, job):
        # Mirror `_run_routing_job`'s first line: apply the job's preset to
        # os.environ before the engine reads any GPUROUTER_* switch.
        preset_cfg.apply_preset(job.preset, job.preset_env, clear_baseline=True)
        seen["job"] = job
        seen["env"] = preset_cfg.preset_snapshot()
        job.state = "done"
        job.stage = "done"
        job.finished_at = 0.0
        server.release_route_slot(job.job_id)
        seen["done"].set()

    try:
        board = tmp_path / "b.json"
        board.write_text("{}", encoding="utf-8")
        with mock.patch.object(ui_server, "_run_routing_job", side_effect=_fake_worker):
            status, body = h.request("POST", "/api/route", {"board_path": str(board)})
        assert status == 200 and body["ok"]
        assert body["preset"] == "reference"
        assert body["preset_env"] == {}
        assert seen["job"].preset == "reference"
        assert seen["job"].preset_env == {}
        assert seen["env"] == {}
        assert seen["done"].wait(timeout=5.0), "routing worker did not start"
        job_id = body["job_id"]
        status, st = h.request("GET", f"/api/status?job_id={job_id}")
        assert status == 200
        assert st["preset"] == "reference" and st["preset_env"] == {}
    finally:
        h.close()


def test_ui_route_humanlike_expands_p1_and_records_snapshot(tmp_path, monkeypatch) -> None:
    _clean_env(monkeypatch)
    h = _ServerHarness(tmp_path)
    seen = {"done": threading.Event()}

    def _fake_worker(server, job):
        # Mirror `_run_routing_job`'s first line: apply the job's preset to
        # os.environ before the engine reads any GPUROUTER_* switch.
        preset_cfg.apply_preset(job.preset, job.preset_env, clear_baseline=True)
        seen["job"] = job
        seen["env"] = preset_cfg.preset_snapshot()
        job.state = "done"
        job.stage = "done"
        job.finished_at = 0.0
        server.release_route_slot(job.job_id)
        seen["done"].set()

    try:
        board = tmp_path / "b.json"
        board.write_text("{}", encoding="utf-8")
        with mock.patch.object(ui_server, "_run_routing_job", side_effect=_fake_worker):
            status, body = h.request("POST", "/api/route", {
                "board_path": str(board), "preset": "humanlike",
            })
        assert status == 200 and body["ok"]
        expected = preset_cfg.load_preset("humanlike")
        assert body["preset"] == "humanlike"
        assert body["preset_env"] == expected
        assert seen["done"].wait(timeout=5.0), "routing worker did not start"
        assert seen["job"].preset == "humanlike"
        assert seen["job"].preset_env == expected
        assert seen["env"] == expected
        assert "GPUROUTER_V2_CORRIDOR" not in seen["env"]
        assert seen["done"].wait(timeout=5.0), "routing worker did not start"
        status, st = h.request("GET", f"/api/status?job_id={body['job_id']}")
        assert st["preset"] == "humanlike"
        assert st["preset_env"] == expected
    finally:
        h.close()


def test_ui_route_humanlike_with_single_switch_override(tmp_path, monkeypatch) -> None:
    _clean_env(monkeypatch)
    h = _ServerHarness(tmp_path)
    seen = {"done": threading.Event()}

    def _fake_worker(server, job):
        preset_cfg.apply_preset(job.preset, job.preset_env, clear_baseline=True)
        seen["env"] = preset_cfg.preset_snapshot()
        server.release_route_slot(job.job_id)
        seen["done"].set()

    try:
        board = tmp_path / "b.json"
        board.write_text("{}", encoding="utf-8")
        started = threading.Event()

        def _worker(server, job):
            _fake_worker(server, job)
            started.set()

        with mock.patch.object(ui_server, "_run_routing_job", side_effect=_worker):
            status, body = h.request("POST", "/api/route", {
                "board_path": str(board), "preset": "humanlike",
                "preset_env": {"GPUROUTER_HR_ORDER": "0", "GPUROUTER_V2_CORRIDOR": "1"},
            })
            assert started.wait(timeout=5.0), "routing worker did not start"
        assert status == 200 and body["ok"]
        assert body["preset_env"]["GPUROUTER_HR_ORDER"] == "0"
        assert body["preset_env"]["GPUROUTER_HR_BUNDLE"] == "1"
        assert body["preset_env"]["GPUROUTER_V2_CORRIDOR"] == "1"
        assert seen["env"] == body["preset_env"]
    finally:
        h.close()


def test_ui_server_default_preset_flag(tmp_path, monkeypatch) -> None:
    _clean_env(monkeypatch)
    h = _ServerHarness(tmp_path, default_preset="humanlike")
    try:
        status, health = h.request("GET", "/api/health")
        assert status == 200 and health["default_preset"] == "humanlike"
        board = tmp_path / "b.json"
        board.write_text("{}", encoding="utf-8")
        seen = {"done": threading.Event()}

        def _fake_worker(server, job):
            preset_cfg.apply_preset(job.preset, job.preset_env, clear_baseline=True)
            seen["preset"] = job.preset
            seen["env"] = job.preset_env
            server.release_route_slot(job.job_id)
            seen["done"].set()

        with mock.patch.object(ui_server, "_run_routing_job", side_effect=_fake_worker):
            status, body = h.request("POST", "/api/route", {"board_path": str(board)})
            assert seen["done"].wait(timeout=5.0)
        assert status == 200 and body["preset"] == "humanlike"
        assert seen["env"] == preset_cfg.load_preset("humanlike")
    finally:
        h.close()


# ---------------------------------------------------------------------------
# 4. EasyEDA panel & .eext package
# ---------------------------------------------------------------------------
def test_panel_has_mode_selector_and_sends_preset() -> None:
    html = PANEL_HTML.read_text(encoding="utf-8")
    assert 'id="modeSel"' in html
    # v2.0: humanlike + bus parallel ironing is the factory default in EasyEDA panel.
    assert '<option value="humanlike" selected>像人布 · 总线平行熨烫（出厂推荐）</option>' in html
    assert '<option value="reference">标准参照（回归基线）</option>' in html
    assert 'id="modeActive"' in html
    assert 'preset: mode, speed_mode: preset[0]' in html
    assert 'showActivePreset(s)' in html
    assert 'showActivePreset(started)' in html
    assert '$("modeSel").disabled = !!routing;' in html


def test_eext_ships_updated_panel_byte_for_byte() -> None:
    assert EEXT.is_file()
    src = PANEL_HTML.read_bytes()
    with zipfile.ZipFile(EEXT) as archive:
        assert archive.testzip() is None
        assert "iframe/panel.html" in archive.namelist()
        assert archive.read("iframe/panel.html") == src
        for mirror in ("panel.html", "dist/panel.html"):
            assert archive.read(mirror) == src


# ---------------------------------------------------------------------------
# 5. Controlled core manifest & three red-line locks
# ---------------------------------------------------------------------------
def test_controlled_core_manifest_up_to_date() -> None:
    manifest = json.loads(
        (Path(ROOT) / "benchmarks" / "rules" / "core_plaintext_manifest.json").read_text(encoding="utf-8")
    )
    files = set(manifest["files"])
    assert len(files) == manifest["count"]
    actual = {
        p.relative_to(ROOT).as_posix()
        for pattern in manifest["globs"]
        for p in Path(ROOT).glob(pattern)
        if p.is_file()
    }
    assert actual == files, f"missing={sorted(files - actual)} extra={sorted(actual - files)}"
    # New preset package is declarative config, not a core engine module:
    # it must stay outside the G6-1 plaintext core glob set.
    assert not any(f.startswith("gpurouter/config/") for f in actual)


def test_three_locks_sha256_unchanged() -> None:
    for rel, expected in LOCKED_FILES.items():
        got = hashlib.sha256((Path(ROOT) / rel).read_bytes()).hexdigest()
        assert got == expected, rel
