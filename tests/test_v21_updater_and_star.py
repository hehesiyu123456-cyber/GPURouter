"""Pure-CPU unit & HTTP smoke tests for GPURouter v2.1 GitHub Release updater
and non-intrusive GitHub Star card.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) != sys.path[0]:
    sys.path.insert(0, str(REPO))

from gpurouter import updater  # noqa: E402


class _FakeResp:
    """Minimal file-like HTTP response supporting ``read(size)``, ``headers``, and context manager."""

    def __init__(self, payload: bytes, headers: Dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(payload)
        self.headers = headers or {"Content-Length": str(len(payload))}

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _http_json(url: str, payload: Dict[str, Any] | None = None) -> tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data is not None else "GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Version comparison
# ---------------------------------------------------------------------------


def test_version_ordering_and_prerelease() -> None:
    chain = [
        "2.0.0-alpha.1",
        "2.0.0-beta",
        "2.0.0-beta.1",
        "2.0.0-rc.1",
        "2.0.0",
        "2.1.0-beta",
        "2.1.0",
    ]
    for i in range(len(chain) - 1):
        assert updater.is_newer_version(chain[i + 1], chain[i]), f"{chain[i + 1]} should > {chain[i]}"
        assert not updater.is_newer_version(chain[i], chain[i + 1])
    # Leading v and b0 equivalence
    assert updater.parse_version("v2.0.0-beta") == updater.parse_version("2.0.0b0")
    assert updater.is_newer_version("v2.1.0-beta", "2.0.0-beta") is True
    assert updater.is_newer_version("v2.0.0-beta", "2.0.0-beta") is False
    assert updater.is_newer_version("v2.0.0", "2.0.0-beta") is True
    assert updater.is_newer_version("2.1.0-beta", "2.0.0") is True
    assert updater.is_newer_version("2.1.0", "2.1.0-beta") is True


# ---------------------------------------------------------------------------
# 2. GitHub Releases API check (mocked + offline fallback)
# ---------------------------------------------------------------------------


def test_check_for_update_selects_highest_release_and_assets() -> None:
    releases = [
        {
            "tag_name": "v2.0.0-beta",
            "html_url": "https://github.com/hehesiyu123456-cyber/GPURouter/releases/tag/v2.0.0-beta",
            "body": "Initial beta",
            "draft": False,
            "prerelease": True,
            "assets": [],
        },
        {
            "tag_name": "v2.1.0-beta",
            "html_url": "https://github.com/hehesiyu123456-cyber/GPURouter/releases/tag/v2.1.0-beta",
            "body": "IPC-2152 + 10s probe + Star/Updater cards\n" + ("x" * 900),
            "draft": False,
            "prerelease": True,
            "assets": [
                {
                    "name": "GPURouter-v2.1.0-beta-Setup.exe",
                    "browser_download_url": "https://github.com/hehesiyu123456-cyber/GPURouter/releases/download/v2.1.0-beta/GPURouter-v2.1.0-beta-Setup.exe",
                    "size": 12345678,
                },
                {
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": "https://github.com/hehesiyu123456-cyber/GPURouter/releases/download/v2.1.0-beta/SHA256SUMS.txt",
                    "size": 256,
                },
            ],
        },
        {
            "tag_name": "v9.9.9",
            "draft": True,
            "prerelease": False,
            "assets": [],
        },
    ]

    seen_req: List[urllib.request.Request] = []

    def _fake_open(req: urllib.request.Request, timeout: float = 5.0) -> _FakeResp:
        seen_req.append(req)
        return _FakeResp(json.dumps(releases).encode("utf-8"))

    res = updater.check_for_update("2.0.0-beta", include_prerelease=True, opener=_fake_open)
    assert res["error"] is None
    assert res["update_available"] is True
    assert res["latest_version"] == "v2.1.0-beta"
    assert res["installer_name"] == "GPURouter-v2.1.0-beta-Setup.exe"
    assert res["installer_size"] == 12345678
    assert res["sha256_url"] and res["sha256_url"].endswith("SHA256SUMS.txt")
    assert len(res["release_notes"]) <= 603
    assert seen_req[0].get_method() == "GET"
    assert "GPURouter-Updater/2.0.0-beta" in (seen_req[0].get_header("User-agent") or "")

    # Excluding prereleases finds nothing newer than 2.0.0-beta (draft v9.9.9 skipped)
    res_stable = updater.check_for_update("2.0.0-beta", include_prerelease=False, opener=_fake_open)
    assert res_stable["update_available"] is False
    assert res_stable["error"] is None


def test_check_for_update_offline_fallback() -> None:
    def _fail_open(req: urllib.request.Request, timeout: float = 5.0) -> _FakeResp:
        raise urllib.error.URLError("offline")

    res = updater.check_for_update("2.0.0-beta", opener=_fail_open)
    assert res["update_available"] is False
    assert res["current_version"] == "2.0.0-beta"
    assert res["latest_version"] == "2.0.0-beta"
    assert res["error"] is not None and "offline" in res["error"]


# ---------------------------------------------------------------------------
# 3. Download + SHA-256 verify (PASS & mismatch ABORT) + dry_run launch
# ---------------------------------------------------------------------------


def test_download_and_verify_sha256_pass_and_abort(tmp_path: Path) -> None:
    payload = b"MZ-fake-inno-setup-installer" * 2000
    good_sha = hashlib.sha256(payload).hexdigest()
    inst_name = "GPURouter-v2.1.0-beta-Setup.exe"
    inst_url = f"https://github.com/hehesiyu123456-cyber/GPURouter/releases/download/v2.1.0-beta/{inst_name}"
    sha_url = "https://github.com/hehesiyu123456-cyber/GPURouter/releases/download/v2.1.0-beta/SHA256SUMS.txt"

    # PASS case
    progress_calls: List[tuple[int, int, float]] = []

    def _open_ok(req: urllib.request.Request, timeout: float = 60.0) -> _FakeResp:
        if req.full_url == sha_url:
            return _FakeResp(f"{good_sha}  {inst_name}\n".encode("utf-8"))
        return _FakeResp(payload)

    res = updater.download_and_verify_installer(
        inst_url,
        inst_name,
        sha256_url=sha_url,
        progress_cb=lambda d, t, p: progress_calls.append((d, t, p)),
        dest_dir=tmp_path / "ok",
        opener=_open_ok,
    )
    assert res["ok"] is True
    assert res["verified"] is True
    assert res["sha256"] == good_sha
    assert Path(res["path"]).read_bytes() == payload
    assert progress_calls and progress_calls[-1][2] == 100.0

    launch = updater.launch_installer_upgrade(res["path"], dry_run=True)
    assert launch["ok"] is True and launch["dry_run"] is True
    assert launch["cmd"] == [res["path"], "/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"]

    # Mismatch ABORT case: must raise ValueError AND delete downloaded file!
    bad_dir = tmp_path / "bad"
    bad_sha = "0" * 64

    def _open_bad(req: urllib.request.Request, timeout: float = 60.0) -> _FakeResp:
        if req.full_url == sha_url:
            return _FakeResp(f"{bad_sha}  {inst_name}\n".encode("utf-8"))
        return _FakeResp(payload)

    with pytest.raises(ValueError, match="SHA-256"):
        updater.download_and_verify_installer(
            inst_url, inst_name, sha256_url=sha_url, dest_dir=bad_dir, opener=_open_bad
        )
    assert not (bad_dir / inst_name).exists()

    # URL security check
    with pytest.raises(ValueError):
        updater.download_and_verify_installer("http://evil.example/setup.exe", "setup.exe", dest_dir=tmp_path)


# ---------------------------------------------------------------------------
# 4. Star prompt lifecycle
# ---------------------------------------------------------------------------


def test_star_prompt_lifecycle(tmp_path: Path) -> None:
    prefs_file = tmp_path / "ui_prefs.json"
    t0 = 1_800_000_000.0

    # 0 routes -> False
    p = updater.load_ui_prefs(prefs_file)
    assert p["successful_routes_count"] == 0
    assert updater.should_show_star_prompt(p, now=t0) is False

    # 1 route -> True
    p = updater.record_route_success(prefs_file)
    assert p["successful_routes_count"] == 1
    assert updater.should_show_star_prompt(p, now=t0) is True

    # later -> snoozed 7 days (False during window, True after)
    p = updater.apply_star_action("later", prefs_path=prefs_file, now=t0)
    assert updater.should_show_star_prompt(p, now=t0 + 60) is False
    assert updater.should_show_star_prompt(p, now=t0 + 7 * 86400 + 1) is True

    # open -> permanent False
    p_open_file = tmp_path / "ui_prefs_open.json"
    updater.record_route_success(p_open_file)
    p_open = updater.apply_star_action("open", prefs_path=p_open_file, now=t0)
    assert p_open["star_clicked"] is True
    assert updater.should_show_star_prompt(p_open, now=t0 + 365 * 86400) is False

    # dismiss -> permanent False
    p_dis_file = tmp_path / "ui_prefs_dis.json"
    updater.record_route_success(p_dis_file)
    p_dis = updater.apply_star_action("dismiss", prefs_path=p_dis_file, now=t0)
    assert p_dis["star_dismissed"] is True
    assert updater.should_show_star_prompt(p_dis, now=t0 + 365 * 86400) is False

    # invalid action
    with pytest.raises(ValueError):
        updater.apply_star_action("bogus", prefs_path=prefs_file)


# ---------------------------------------------------------------------------
# 5. Live HTTP smoke on WorkbenchServer
# ---------------------------------------------------------------------------


def test_http_update_and_star_endpoints(tmp_path: Path) -> None:
    from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

    server = WorkbenchServer(
        ("127.0.0.1", 0),
        WorkbenchRequestHandler,
        hash_db=REPO / "gpurouter" / "core" / "beta_hashes.json",
        jobs_dir=tmp_path / "jobs",
        key_file=tmp_path / "test.key",
    )
    server.ui_prefs_path = tmp_path / "ui_prefs.json"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    mock_result = {
        "update_available": True,
        "current_version": "2.0.0-beta",
        "latest_version": "v2.1.0-beta",
        "release_url": "https://github.com/hehesiyu123456-cyber/GPURouter/releases/tag/v2.1.0-beta",
        "release_notes": "Wave 4 preview",
        "installer_name": "GPURouter-v2.1.0-beta-Setup.exe",
        "installer_url": "https://github.com/hehesiyu123456-cyber/GPURouter/releases/download/v2.1.0-beta/GPURouter-v2.1.0-beta-Setup.exe",
        "installer_size": 100,
        "sha256_url": None,
        "checked_at": time.time(),
        "error": None,
    }
    try:
        with patch("gpurouter.updater.check_for_update", return_value=mock_result) as mocked:
            # First check hits updater, second check uses 30-min cache, ?force=1 refreshes
            code, r1 = _http_json(base + "/api/update/check")
            assert code == 200 and r1["ok"] is True and r1["cached"] is False
            assert r1["update_available"] is True and r1["latest_version"] == "v2.1.0-beta"
            assert mocked.call_count == 1

            code, r2 = _http_json(base + "/api/update/check")
            assert code == 200 and r2["cached"] is True
            assert mocked.call_count == 1

            code, r3 = _http_json(base + "/api/update/check?force=1")
            assert code == 200 and r3["cached"] is False
            assert mocked.call_count == 2

        # Dismiss version
        code, dis = _http_json(base + "/api/update/dismiss", {"version": "v2.1.0-beta"})
        assert code == 200 and dis["dismissed_update_version"] == "v2.1.0-beta"
        code, r4 = _http_json(base + "/api/update/check")
        assert code == 200 and r4["dismissed"] is True

        # Status idle
        code, ust = _http_json(base + "/api/update/status")
        assert code == 200 and ust["state"] == "idle"

        # Reject non-https / non-github URL on /api/update/start
        code, bad1 = _http_json(base + "/api/update/start", {"installer_url": "http://github.com/a.exe"})
        assert code == 400 and bad1["ok"] is False
        code, bad2 = _http_json(base + "/api/update/start", {"installer_url": "https://evil.example/a.exe"})
        assert code == 400 and bad2["ok"] is False

        # Star endpoints
        code, st0 = _http_json(base + "/api/star/status")
        assert code == 200 and st0["show_prompt"] is False and st0["successful_routes_count"] == 0

        updater.record_route_success(server.ui_prefs_path)
        code, st1 = _http_json(base + "/api/star/status")
        assert code == 200 and st1["show_prompt"] is True and st1["successful_routes_count"] == 1

        code, act = _http_json(base + "/api/star/action", {"action": "later"})
        assert code == 200 and act["show_prompt"] is False

        # UI contains Orca-style Star & Update cards + settings buttons
        with urllib.request.urlopen(base + "/sidebar", timeout=10) as resp:
            sidebar_html = resp.read().decode("utf-8")
        assert "喜欢 GPURouter 吗？" in sidebar_html
        assert "可用更新" in sidebar_html
        assert "总线平行熨烫" in sidebar_html
        assert "checkUpdateBtn" in sidebar_html
        assert "settingsStarBtn" in sidebar_html
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)
