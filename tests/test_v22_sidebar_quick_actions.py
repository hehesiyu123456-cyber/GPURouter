"""v2.2 sidebar「快捷操作」card + `POST /api/lceda/quick` acceptance tests.

Pure CPU, fully offline:

* HTML / i18n assertions read ``gpurouter/web/sidebar.html`` directly (same
  pattern as ``tests/test_s6_sidebar_plugin.py`` and
  ``tests/test_v22_sidebar_i18n.py``).
* Server assertions start the real stdlib ``WorkbenchServer`` on an ephemeral
  loopback port (same pattern as ``tests/test_ui_server.py``) and stub the
  plugin bridge instead of talking to a real EasyEDA Pro install.
* Extension assertions check the built ``dist/index.js`` and the packaged
  ``.eext`` bytes without touching the GPU.

No routing is run, no GPU is used, no network beyond loopback.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from unittest import mock

# --- ASCII-junction bootstrap (same pattern as tests/test_env_preflight.py) ---
# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
_PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

REPO = Path(__file__).resolve().parents[1]
SIDEBAR_HTML = REPO / "gpurouter" / "web" / "sidebar.html"
PLUGIN_DIR = REPO / "extension" / "lceda-plugin"

#: The five EDA header-menu entries, in menu (and card) order.  zh text must
#: stay byte-identical to the menu titles in ``extension.json``.
MENU_ACTIONS = (
    ("quick_sidebar", "呼出/固定右侧布线栏"),
    ("quick_panel", "打开布线面板"),
    ("quick_dfm_safe", "一键 DFM-Safe 自动设规则"),
    ("quick_route", "全板自动布线"),
    ("quick_mcp_access", "AI / MCP 接入（MITNC-1.0）"),
)

DICT_RE = re.compile(
    r'<script type="application/json" id="i18nDict">\s*(\{.*?\})\s*</script>', re.S)


def _html() -> str:
    return SIDEBAR_HTML.read_text(encoding="utf-8")


def _dict() -> dict:
    m = DICT_RE.search(_html())
    assert m is not None, "i18nDict JSON block not found in sidebar.html"
    return json.loads(m.group(1))


# --- sidebar HTML: the duplicate「快捷操作」card is gone (v2.2-r4) -----------
# The five plain-text buttons duplicated the four icon scenario cards and the
# EDA header menu, so the card was removed together with its auto-expand
# wiring.  The sidebar keeps the four scenario cards + the action buttons.
def test_sidebar_has_no_duplicate_quick_card() -> None:
    html = _html()
    assert 'id="quickCard"' not in html
    assert "function updateQuickCard(" not in html
    assert "updateQuickCard(" not in html
    for btn_id in ("quickSidebarBtn", "quickPanelBtn", "quickDfmBtn",
                   "quickRouteBtn", "quickMcpBtn", "quickCloseBtn"):
        assert btn_id not in html, btn_id
    assert "quickDismissed" not in html
    # the four icon scenario cards + the action buttons stay
    for scene in ("probe", "humanlike", "patch", "speed"):
        assert f'data-scene="{scene}"' in html, scene
    for btn_id in ("startBtn", "stopBtn", "dfmBtn", "ripupBtn", "ripupKeepViasBtn"):
        assert f'id="{btn_id}"' in html, btn_id


def test_quick_i18n_keys_are_gone_and_key_sets_match() -> None:
    d = _dict()
    assert set(d["zh"]) == set(d["en"]), "zh/en key sets must stay identical"
    for key in ("quickAria", "quickHead", "quickSidebarText", "quickPanelText",
                "quickDfmText", "quickRouteText", "quickMcpText", "quickConfirmTpl"):
        assert key not in d["zh"] and key not in d["en"], key


# --- extension artifacts ------------------------------------------------------
# --- extension artifacts ------------------------------------------------------
def test_extension_sources_handle_all_five_quick_commands() -> None:
    src = (PLUGIN_DIR / "src" / "index.ts").read_text(encoding="utf-8")
    dist = (PLUGIN_DIR / "dist" / "index.js").read_text(encoding="utf-8")
    for action, _zh in MENU_ACTIONS:
        assert f'name === "{action}"' in src, f"{action} handler missing in src/index.ts"
        assert f'name === "{action}"' in dist, f"{action} handler missing in dist/index.js"
    # handlers reuse the same functions the EDA menu registers
    for fn in ("openSidebar()", "openPanel()", "dfmSafe()", "route()", "openMcpAccess()"):
        assert fn in src and fn in dist


def test_eext_ships_the_same_dist_index_js() -> None:
    eext = PLUGIN_DIR / "dist" / "gpurouter-lceda-plugin.eext"
    if not eext.is_file():
        pytest.skip("eext archive not built")
    dist_bytes = (PLUGIN_DIR / "dist" / "index.js").read_bytes()
    with zipfile.ZipFile(eext) as archive:
        assert archive.testzip() is None
        shipped = archive.read("dist/index.js")
    assert shipped == dist_bytes, ".eext must package the current dist/index.js bytes"
    text = shipped.decode("utf-8")
    for action, _zh in MENU_ACTIONS:
        assert f'name === "{action}"' in text


# --- server: POST /api/lceda/quick ---------------------------------------------
class QuickEndpointTestBase(unittest.TestCase):
    """One real WorkbenchServer on an ephemeral loopback port (CPU-only)."""

    server: Any
    base_url: str
    tmp_dir: Path
    _thread: threading.Thread
    _saved_env: Dict[str, Optional[str]]

    @classmethod
    def setUpClass(cls) -> None:
        from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer
        from gpurouter.core.beta_code_verifier import DEFAULT_SALT, hash_beta_code

        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="gpurouter-quick-test-"))
        cls._saved_env = {
            "GPUROUTER_BACKEND": os.environ.get("GPUROUTER_BACKEND"),
            "GPUROUTER_REQUIRE_BETA_CODE": os.environ.pop("GPUROUTER_REQUIRE_BETA_CODE", None),
        }
        os.environ["GPUROUTER_BACKEND"] = "cpu"
        hash_db = cls.tmp_dir / "beta_hashes.json"
        hash_db.write_text(json.dumps({
            "schema": "gpurouter.beta_hashes.v1",
            "salt": DEFAULT_SALT,
            "tier": "beta_pro",
            "max_layers": 16,
            "expires_utc": "2099-12-31T23:59:59Z",
            "count": 0,
            "sha256_hashes": [hash_beta_code("GPUR-TEST-TEST-TEST", salt=DEFAULT_SALT)],
        }, indent=2), encoding="utf-8")
        cls.server = WorkbenchServer(
            ("127.0.0.1", 0),
            WorkbenchRequestHandler,
            hash_db=hash_db,
            jobs_dir=cls.tmp_dir / "jobs",
            key_file=cls.tmp_dir / "beta_license.key",
            force_cpu=True,
        )
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls._thread = threading.Thread(
            target=cls.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        cls._thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls._thread.join(timeout=10.0)
        for key, value in cls._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def _post_json(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        req = urllib.request.Request(
            self.base_url + "/api/lceda/quick",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def _connect(self) -> None:
        """Make the bridge look connected (fresh heartbeat, real TTL logic)."""
        rep = self.server.plugin_bridge.heartbeat({
            "project": "quick-test-board",
            "project_uuid": "quick-test-uuid",
            "document_type": "pcb",
            "version": "2.2.0-test",
        })
        assert rep == [], "no commands should be queued in tests"


class TestQuickEndpointNotConnected(QuickEndpointTestBase):
    def test_unknown_action_is_rejected_with_400(self) -> None:
        status, body = self._post_json({"action": "quick_nope"})
        self.assertEqual(status, 400)
        self.assertFalse(body.get("ok"))
        self.assertEqual(body.get("error"), "unknown_action")
        self.assertIn("未知快捷操作", body.get("message", ""))

    def test_missing_action_is_rejected_with_400(self) -> None:
        status, body = self._post_json({})
        self.assertEqual(status, 400)
        self.assertEqual(body.get("error"), "unknown_action")

    def test_not_connected_returns_explicit_error_and_chinese_hint(self) -> None:
        status, body = self._post_json({"action": "quick_panel"})
        self.assertEqual(status, 503)
        self.assertFalse(body.get("ok"))
        self.assertEqual(body.get("error"), "plugin_not_connected")
        self.assertEqual(body.get("code"), "PLUGIN_NOT_CONNECTED")
        self.assertIn("嘉立创 EDA 扩展未连接", body.get("message", ""))


class TestQuickEndpointConnected(QuickEndpointTestBase):
    def setUp(self) -> None:
        self._connect()

    def test_all_five_actions_are_dispatched_verbatim(self) -> None:
        calls: list = []

        def fake_dispatch(cmd, params=None, timeout_sec=25.0):
            calls.append((cmd, dict(params or {}), timeout_sec))
            return {"ok": True, "message": "已执行"}

        with mock.patch.object(self.server.plugin_bridge, "dispatch", side_effect=fake_dispatch):
            for action, _zh in MENU_ACTIONS:
                status, body = self._post_json({"action": action})
                self.assertEqual(status, 200)
                self.assertTrue(body.get("ok"))
        self.assertEqual([c[0] for c in calls], [a for a, _zh in MENU_ACTIONS])
        for _cmd, params, timeout in calls:
            self.assertEqual(params, {})
            self.assertGreaterEqual(timeout, 30.0)

    def test_route_gets_the_longest_dispatch_budget(self) -> None:
        seen: Dict[str, float] = {}

        def fake_dispatch(cmd, params=None, timeout_sec=25.0):
            seen[cmd] = timeout_sec
            return {"ok": True}

        with mock.patch.object(self.server.plugin_bridge, "dispatch", side_effect=fake_dispatch):
            status, _body = self._post_json({"action": "quick_route"})
        self.assertEqual(status, 200)
        self.assertGreater(seen.get("quick_route", 0.0), 300.0,
                           "a full routing run needs a long dispatch timeout")

    def test_extension_error_is_passed_through_verbatim(self) -> None:
        ext_error = {"ok": False, "error": "command_failed",
                     "message": "未找到已打开的嘉立创 PCB 工程。请先在嘉立创 EDA 专业版打开 PCB 文档。"}

        def fake_dispatch(cmd, params=None, timeout_sec=25.0):
            return dict(ext_error)

        with mock.patch.object(self.server.plugin_bridge, "dispatch", side_effect=fake_dispatch):
            status, body = self._post_json({"action": "quick_dfm_safe"})
        self.assertEqual(status, 502)
        self.assertFalse(body.get("ok"))
        self.assertEqual(body.get("error"), "command_failed")
        self.assertEqual(body.get("message"), ext_error["message"])

    def test_stale_connection_is_reported_as_not_connected(self) -> None:
        """After the TTL expires the bridge must report a plain not-connected."""
        # Simulate the last heartbeat aging out without sleeping for the TTL.
        hub = self.server.plugin_bridge
        with mock.patch.object(type(hub), "is_connected", lambda _self: False):
            status, body = self._post_json({"action": "quick_route"})
        self.assertEqual(status, 503)
        self.assertEqual(body.get("error"), "plugin_not_connected")


if __name__ == "__main__":
    unittest.main()
