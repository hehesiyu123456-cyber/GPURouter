"""v2.3.0-beta tests: user-selectable 1-124 GB VRAM limit & default-ON switches."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpurouter import __version__, cli
from gpurouter.config import (
    V23_DEFAULT_OFF_ENV,
    V23_DEFAULT_ON_ENV,
    inject_v23_default_env,
)
from gpurouter.gpu import vram_arena as va
from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer
from gpurouter.core.beta_code_verifier import DEFAULT_SALT, hash_beta_code


class _FakeDevice:
    def __init__(self, free_bytes: int) -> None:
        self.mem_info = (free_bytes, free_bytes + 2 * 1024 ** 3)


class _FakeCupy:
    def __init__(self, free_bytes: int) -> None:
        self.cuda = type("cuda", (), {
            "Device": staticmethod(lambda: _FakeDevice(free_bytes)),
        })


def test_version_bumped_to_240_beta() -> None:
    assert __version__ == "2.4.0"
    manifest = json.loads((ROOT / "extension/lceda-plugin/extension.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "2.4.0"


def test_vram_arena_user_override_gb_and_clamping(monkeypatch) -> None:
    assert va.AUTO_VRAM_GUARD is False
    assert va.AUTO_VRAM_GUARD_DEFAULT_GB == 6
    assert va.AUTO_VRAM_GUARD_MIN_GB == 1
    assert va.AUTO_VRAM_GUARD_MAX_GB == 124
    assert va.AUTO_VRAM_GUARD_MAX_CAP_MB == 126976

    # Explicit 24 GB cap is honored directly (not clamped to 6 GB or 0.35 * free).
    monkeypatch.setenv("GPUROUTER_AUTO_VRAM_GUARD", "1")
    monkeypatch.setenv("GPUROUTER_AUTO_VRAM_GUARD_CAP_GB", "24")
    monkeypatch.delenv("GPUROUTER_AUTO_VRAM_GUARD_CAP_MB", raising=False)
    monkeypatch.setattr(va, "BATCH_CLONE_LIMIT", 0)
    monkeypatch.setattr(va, "DISTANCE_CAP_MB", 0)
    monkeypatch.setattr(va, "DILATE_CHUNK_BUDGET", 0)
    monkeypatch.setattr(va, "TRIM_ENABLED", False)
    st = va.maybe_arm_auto_guard(4, 1000, 1000, _FakeCupy(6 * 1024 ** 3))
    assert st["armed"] is True
    assert st["user_override"] is True
    assert st["cap_gb"] == 24.0
    assert st["pool_cap_mb"] == 24 * 1024
    assert st["triggered"] is False
    assert st["reason"] == "within_user_cap"

    # Clamping > 124 GB -> 124 GB (126976 MiB).
    monkeypatch.setenv("GPUROUTER_AUTO_VRAM_GUARD_CAP_GB", "512")
    st2 = va.maybe_arm_auto_guard(4, 1000, 1000, _FakeCupy(6 * 1024 ** 3))
    assert st2["pool_cap_mb"] == 126976
    assert st2["cap_gb"] == 124.0

    # Clamping < 1 GB -> 1 GB (1024 MiB) and triggers when estimate > 1 GB.
    monkeypatch.setenv("GPUROUTER_AUTO_VRAM_GUARD_CAP_GB", "0")
    st3 = va.maybe_arm_auto_guard(8, 3000, 3000, _FakeCupy(8 * 1024 ** 3))
    assert st3["pool_cap_mb"] == 1024
    assert st3["cap_gb"] == 1.0
    assert st3["triggered"] is True
    assert va.DISTANCE_CAP_MB == 1024


def test_vram_arena_dynamic_disable_env(monkeypatch) -> None:
    monkeypatch.setattr(va, "AUTO_VRAM_GUARD", True)
    monkeypatch.setenv("GPUROUTER_AUTO_VRAM_GUARD", "0")
    st = va.maybe_arm_auto_guard(8, 6000, 6000, _FakeCupy(8 * 1024 ** 3))
    assert st["armed"] is False
    assert st["triggered"] is False
    assert st["reason"] == "disabled"


def test_inject_v23_default_env_respects_explicit_zero() -> None:
    env = inject_v23_default_env({"GPUROUTER_FAST_WAVEFRONT": "0"}, vram_limit_gb=12)
    for k in V23_DEFAULT_ON_ENV:
        expected = "0" if k == "GPUROUTER_FAST_WAVEFRONT" else "1"
        assert env[k] == expected, k
    for k in V23_DEFAULT_OFF_ENV:
        assert env[k] == "0", k
    assert env["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"] == "12"
    assert env["GPUROUTER_AUTO_VRAM_GUARD_CAP_MB"] == str(12 * 1024)


def test_sidebar_html_vram_control_and_i18n() -> None:
    html = (ROOT / "gpurouter/web/sidebar.html").read_text(encoding="utf-8")
    assert 'id="vramLimitGb"' in html
    assert 'min="1"' in html and 'max="124"' in html and 'value="6"' in html
    assert 'id="checkUpdateBtn"' in html
    assert 'id="quickCard"' not in html
    assert "gpurouter_vram_limit_gb" in html
    assert "显存上限 1–124 GB（默认 6 GB），请按本机显卡自行选择，超出实际显存风险自负" in html
    assert "VRAM limit 1–124 GB (default 6 GB); choose per your GPU, exceeding physical VRAM is at your own risk" in html
    assert "applyVramLimitEnv(body);" in html
    m = re.search(r'<script type="application/json" id="i18nDict">\s*(\{.*?\})\s*</script>', html, re.S)
    assert m is not None
    d = json.loads(m.group(1))
    assert set(d["zh"]) == set(d["en"])
    assert "vramLimitLbl" in d["zh"] and "vramLimitWarn" in d["zh"]

    node = shutil.which("node")
    if node:
        js = (
            "const VRAM_LIMIT_MIN_GB=1, VRAM_LIMIT_MAX_GB=124, VRAM_LIMIT_DEFAULT_GB=6;"
            "function clampVramLimitGb(raw){const n=Number(raw);if(!Number.isFinite(n))return VRAM_LIMIT_DEFAULT_GB;"
            "return Math.max(VRAM_LIMIT_MIN_GB,Math.min(VRAM_LIMIT_MAX_GB,Math.round(n)));}"
            "console.log(JSON.stringify([-3,0,1,6,24,124,999,'abc'].map(clampVramLimitGb)));"
        )
        proc = subprocess.run([node, "-e", js], capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0
        assert json.loads(proc.stdout.strip()) == [1, 1, 1, 6, 24, 124, 124, 6]


def test_ui_server_health_and_route_v23_defaults(monkeypatch) -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="gpurouter-v230-test-"))
    hash_db = tmp_dir / "beta_hashes.json"
    hash_db.write_text(json.dumps({
        "schema": "gpurouter.beta_hashes.v1",
        "salt": DEFAULT_SALT,
        "tier": "beta_pro",
        "max_layers": 16,
        "expires_utc": "2099-12-31T23:59:59Z",
        "count": 0,
        "sha256_hashes": [hash_beta_code("GPUR-TEST-TEST-TEST", salt=DEFAULT_SALT)],
    }), encoding="utf-8")
    board = tmp_dir / "tiny.json"
    board.write_text(json.dumps({"name": "tiny"}), encoding="utf-8")

    server = WorkbenchServer(
        ("127.0.0.1", 0),
        WorkbenchRequestHandler,
        hash_db=hash_db,
        jobs_dir=tmp_dir / "jobs",
        key_file=tmp_dir / "beta_license.key",
        force_cpu=True,
    )
    base = f"http://127.0.0.1:{server.server_address[1]}"
    th = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(base + "/api/health", timeout=10) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["version"] == "2.4.0"
        assert health["vram_limit_min_gb"] == 1
        assert health["vram_limit_max_gb"] == 124
        assert health["vram_limit_default_gb"] == 6
        assert health["rust_drc_ready"] is True
        assert health["rust_pf_ready"] is True

        # Stub background worker so we only verify accepted preset_env & vram_limit_gb.
        import gpurouter.ui_server as ui_mod
        monkeypatch.setattr(ui_mod, "_run_routing_job", lambda srv, job: srv.release_route_slot(job.job_id))

        def _post(payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
            req = urllib.request.Request(
                base + "/api/route",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                return exc.code, json.loads(exc.read().decode("utf-8"))

        st, body = _post({"board_path": str(board)})
        assert st == 200, body
        assert body["vram_limit_gb"] == 6
        pe = body["preset_env"]
        for k in V23_DEFAULT_ON_ENV:
            assert pe[k] == "1", k
        for k in V23_DEFAULT_OFF_ENV:
            assert pe[k] == "0", k
        assert pe["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"] == "6"
        assert pe["GPUROUTER_AUTO_VRAM_GUARD_CAP_MB"] == "6144"

        st2, body2 = _post({
            "board_path": str(board),
            "vram_limit_gb": 200,
            "preset_env": {"GPUROUTER_FAST_RASTER": "0"},
        })
        assert st2 == 200, body2
        assert body2["vram_limit_gb"] == 124
        assert body2["preset_env"]["GPUROUTER_FAST_RASTER"] == "0"
        assert body2["preset_env"]["GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"] == "124"
        assert body2["preset_env"]["GPUROUTER_AUTO_VRAM_GUARD_CAP_MB"] == "126976"

        st3, _ = _post({"board_path": str(board), "vram_limit_gb": "not-a-number"})
        assert st3 == 400
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)
        shutil.rmtree(tmp_dir, ignore_errors=True)
