"""v2.0 release blockers: NVIDIA-only gate, CJK-path JIT fix, feedback, UI defaults (CPU-only)."""
from __future__ import annotations

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter import __version__, feedback, gpu_gate  # noqa: E402
from gpurouter.config import HUMANLIKE_KEYS, load_preset  # noqa: E402


class _FakeNVML:
    count = 1
    name = b"NVIDIA GeForce RTX 3060"
    driver = "560.94"

    def nvmlInit(self): pass
    def nvmlShutdown(self): pass
    def nvmlDeviceGetCount(self): return self.count
    def nvmlDeviceGetHandleByIndex(self, i): return object()
    def nvmlDeviceGetName(self, h): return self.name
    def nvmlSystemGetDriverVersion(self): return self.driver


def test_build_jit_environment_sets_venv_site_packages(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_gate.sys, "executable", r"C:\Users\中文名\GPURouter\.venv\Scripts\python.exe")
    monkeypatch.setattr(gpu_gate.os.path, "isdir", lambda p: True)
    env = gpu_gate.build_jit_environment({"PYTHONPATH": "",
                                          "GPUROUTER_ASCII_ROOT": str(tmp_path / "ascii_root")})
    assert env["GPUROUTER_PYTHON"] == r"C:\Users\中文名\GPURouter\.venv\Scripts\python.exe"
    assert env["PYTHONUTF8"] == "1"
    assert "Lib" in env["PYTHONPATH"] and "site-packages" in env["PYTHONPATH"]


def test_build_jit_environment_locks_temp_tmp_and_cache_to_ascii(tmp_path):
    root = tmp_path / "ascii_root"
    base = {
        "PYTHONPATH": "",
        "TEMP": r"C:\Users\中文名\AppData\Local\Temp",
        "TMP": r"C:\Users\中文名\AppData\Local\Temp",
        "GPUROUTER_ASCII_ROOT": str(root),
    }
    env = gpu_gate.build_jit_environment(base)
    for key in ("TEMP", "TMP", "TMPDIR", "CUPY_CACHE_DIR", "GPUROUTER_ASCII_ROOT"):
        assert key in env, key
        assert env[key].isascii(), (key, env[key])
    assert env["TEMP"] == env["TMP"] == env["TMPDIR"]
    assert os.path.isdir(env["TEMP"]) and os.path.isdir(env["CUPY_CACHE_DIR"])
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"


def test_apply_jit_environment_updates_os_environ(monkeypatch, tmp_path):
    root = tmp_path / "ascii_root"
    monkeypatch.setenv("GPUROUTER_ASCII_ROOT", str(root))
    monkeypatch.setenv("TEMP", r"C:\Users\中文名\AppData\Local\Temp")
    monkeypatch.setenv("TMP", r"C:\Users\中文名\AppData\Local\Temp")
    monkeypatch.delenv("CUPY_CACHE_DIR", raising=False)
    out = gpu_gate.apply_jit_environment()
    assert os.environ["TEMP"] == out["TEMP"] and os.environ["TEMP"].isascii()
    assert os.environ["TMP"] == out["TMP"] and os.environ["TMP"].isascii()
    assert os.environ["CUPY_CACHE_DIR"].isascii()
    assert os.environ["PYTHONUTF8"] == "1"
    assert os.environ["PYTHONIOENCODING"] == "utf-8"
    assert os.environ["PYTHONPATH"].isascii()
    import tempfile
    assert tempfile.gettempdir() == os.environ["TEMP"]


def test_ascii_run_root_skips_cjk_candidates(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_gate, "_ascii_root_candidates", lambda env: [
        r"C:\Users\中文名\GPURouter\run",
        str(tmp_path / "ascii_run"),
    ])
    root = gpu_gate.ascii_run_root({})
    assert root == str(tmp_path / "ascii_run")
    assert os.path.isdir(os.path.join(root, "tmp"))
    assert os.path.isdir(os.path.join(root, "cupy_cache"))
    # A list with only non-ASCII candidates yields None, never a CJK path.
    monkeypatch.setattr(gpu_gate, "_ascii_root_candidates", lambda env: [r"C:\Users\中文名\x"])
    assert gpu_gate.ascii_run_root({}) is None


@pytest.mark.skipif(os.name != "nt", reason="Windows junction test")
def test_ascii_site_packages_uses_ascii_junction(tmp_path):
    real_site = tmp_path / "中文 路径" / "site-packages"
    (real_site / "cupy").mkdir(parents=True)
    (real_site / "cupy" / "marker.txt").write_text("ok", encoding="utf-8")
    root = tmp_path / "ascii_root"
    root.mkdir()
    routed = gpu_gate._ascii_site_packages(str(real_site), str(root))
    assert routed.isascii()
    assert os.path.isdir(routed)
    assert open(os.path.join(routed, "cupy", "marker.txt"), encoding="utf-8").read() == "ok"
    # Already-ASCII paths are returned untouched.
    assert gpu_gate._ascii_site_packages(str(root), str(root)) == str(root)


def test_launcher_isolates_cjk_temp_and_cache():
    bat = open(os.path.join(ROOT, "scripts", "launch_gpurouter.bat"), encoding="utf-8").read()
    for needle in ("TEMP=", "TMP=", "TMPDIR=", "CUPY_CACHE_DIR=",
                   "PYTHONUTF8=1", "PYTHONIOENCODING=utf-8", "mklink /J", "PYTHONPATH="):
        assert needle in bat, needle
    assert "ProgramData" in bat and "GPUROUTER_ASCII_ROOT" in bat
    # No hard-coded author/user paths (C1 rule).
    assert "C:\\Users\\Mayn" not in bat and "D:\\AI\\" not in bat


def test_nvidia_gate_blocks_without_gpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    info = gpu_gate.check_nvidia_gate()
    assert info["blocked"] is True and info["action"] == "refuse_route"
    assert "NVIDIA" in info["message"] and "CPU" in info["message"]


def test_nvidia_gate_blocks_old_driver(monkeypatch):
    fake = _FakeNVML()
    fake.driver = "450.12"
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    info = gpu_gate.check_nvidia_gate()
    assert info["blocked"] is True and info["reason"] == "driver_too_old"


def test_nvidia_gate_passes_supported_gpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", _FakeNVML())
    info = gpu_gate.check_nvidia_gate()
    assert info["ok"] is True and info["blocked"] is False
    assert "RTX 3060" in info["gpu_name"]


def test_feedback_bundle_is_redacted_and_configurable(monkeypatch):
    monkeypatch.setenv("GPUROUTER_GITHUB_REPO", "example/GPURouter")
    assert "example/GPURouter" in feedback.build_issue_url()
    bundle = feedback.build_feedback_bundle(
        board_stats={"layers": 6, "nets_routable": 42, "pads_total": 210},
        recent_logs=[r"failed reading C:\Users\Mayn\secret\board.json key GPUR-ABCD-1234"],
    )
    assert bundle["version"] == __version__
    assert bundle["board_stats"]["nets"] == 42
    assert "C:\\Users\\Mayn" not in bundle["copy_text"]
    assert "GPUR-ABCD-1234" not in bundle["copy_text"]
    assert "<PATH>" in bundle["copy_text"] and "<LICENSE_KEY>" in bundle["copy_text"]
    assert "https://github.com/example/GPURouter/issues/new?template=bug-routing-failed.yml" == bundle["issue_url"]


def test_humanlike_factory_preset_enables_bus_iron():
    values = load_preset("humanlike")
    assert values["GPUROUTER_V2_BUS_IRON"] == "1"
    assert "GPUROUTER_V2_BUS_IRON" in HUMANLIKE_KEYS
    assert load_preset("reference") == {}
    for rel in ("config/presets/humanlike.env", "gpurouter/config/presets/humanlike.env"):
        assert open(os.path.join(ROOT, rel), encoding="utf-8").read() == \
               open(os.path.join(ROOT, "config/presets/humanlike.env"), encoding="utf-8").read()


def test_frontends_expose_nvidia_gate_and_feedback():
    for rel in ("gpurouter/web/sidebar.html", "gpurouter/web/panel.html"):
        html = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        assert "gpuBlock" in html and "GPUROUTER" not in html.split("gpuBlock", 1)[0][-100:]
        assert "/api/gpu/gate" in html and "/api/feedback/bundle" in html
        assert "feedbackCopyBtn" in html and "feedbackIssueBtn" in html
        assert "仅支持 NVIDIA 独立显卡" in html
        assert "claude mcp add" not in html.lower()


def test_issue_templates_and_selfcheck_exist():
    for t in ("bug-routing-failed", "bug-install", "feature-request"):
        path = os.path.join(ROOT, ".github", "ISSUE_TEMPLATE", t + ".yml")
        assert os.path.isfile(path)
        assert os.path.getsize(path) > 100
    assert os.path.isfile(os.path.join(ROOT, "scripts", "release_selfcheck.ps1"))
    assert os.path.isfile(os.path.join(ROOT, "scripts", "launch_gpurouter.bat"))
    assert "PYTHONPATH" in open(os.path.join(ROOT, "scripts", "launch_gpurouter.bat"), encoding="utf-8").read()
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert "已知限制与适用范围" in readme and "MITNC-1.0" in readme


def test_api_route_refuses_without_nvidia_gpu(tmp_path):
    from gpurouter import ui_server

    server = ui_server.WorkbenchServer(
        ("127.0.0.1", 0), ui_server.WorkbenchRequestHandler,
        hash_db=tmp_path / "hashes.json", jobs_dir=tmp_path / "jobs",
        key_file=tmp_path / "key", force_cpu=False,
    )
    import threading, http.client

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("GET", "/api/gpu/gate")
        resp = conn.getresponse()
        gate = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200 and "blocked" in gate
        conn.close()

        if gate.get("blocked"):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            conn.request("POST", "/api/route", body=json.dumps({"board_path": "x.json", "preset": "humanlike"}),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 403 and body["blocked"] is True
            conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
