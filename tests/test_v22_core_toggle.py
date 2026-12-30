"""v2.2 core-toggle acceptance tests (sidebar + EDA panel + /api/health + /api/route).

Pure CPU, fully offline:

* ``/api/health`` must advertise ``capabilities.v22_core`` and the exact
  eight-key ``capabilities.v22_core_keys`` list (the single source both UIs
  read).
* A real ``WorkbenchServer`` on an ephemeral loopback port receives
  ``POST /api/route`` with ``preset_env`` carrying the eight keys; the worker
  thread applies the preset snapshot to ``os.environ`` before constructing the
  engine, so a stubbed ``RoutingEngine`` captures the effective environment
  and proves all eight keys are ``"1"`` after preset resolution (and absent
  without ``preset_env``).
* HTML assertions read ``sidebar.html`` / ``panel.html`` directly.
* The packaged ``.eext`` must ship the current ``panel.html`` bytes verbatim.

No routing is run, no GPU is used, no network beyond loopback.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

# --- ASCII-junction bootstrap (same pattern as tests/test_env_preflight.py) ---
# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
_PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

REPO = Path(__file__).resolve().parents[1]
SIDEBAR_HTML = REPO / "gpurouter" / "web" / "sidebar.html"
PANEL_HTML = REPO / "gpurouter" / "web" / "panel.html"
EEXT = REPO / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext"

#: The v2.2 core set, verbatim (must match scripts/env_preflight.py GUARD_ENV_KEYS
#: V22 entries; /api/health.capabilities.v22_core_keys is the UI source of truth).
V22_CORE_KEYS = (
    "GPUROUTER_V22_OCTILINEAR_SMOOTH",
    "GPUROUTER_V22_FAST_LAYER_PEN",
    "GPUROUTER_V22_LAYER_ASSIGN",
    "GPUROUTER_V22_SPAN_VIA_COST",
    "GPUROUTER_V22_PWR_VIA_DISCIPLINE",
    "GPUROUTER_V22_VIA_COLLAPSE",
    "GPUROUTER_V22_FAST_POSTROUTE",
    "GPUROUTER_V22_ADAPTIVE_ROI",
)

#: The v2.2 multi-source-net toggle, verbatim (must match
#: scripts/env_preflight.py GUARD_ENV_KEYS; /api/health.capabilities.v22_msn_keys
#: is the UI source of truth).
V22_MSN_KEYS = ("GPUROUTER_V22_MULTISOURCE_NET",)
#: Both toggle sets together: all nine env keys the UIs can send.
V22_ALL_KEYS: tuple = V22_CORE_KEYS + V22_MSN_KEYS

DICT_RE = re.compile(
    r'<script type="application/json" id="i18nDict">\s*(\{.*?\})\s*</script>', re.S)


def _sidebar() -> str:
    return SIDEBAR_HTML.read_text(encoding="utf-8")


def _panel() -> str:
    return PANEL_HTML.read_text(encoding="utf-8")


def _dict() -> dict:
    m = DICT_RE.search(_sidebar())
    assert m is not None, "i18nDict JSON block not found in sidebar.html"
    return json.loads(m.group(1))


# --- /api/health capabilities -------------------------------------------------
class TestHealthCapabilities(unittest.TestCase):
    server: Any = None
    base_url: str = ""
    tmp_dir: Optional[Path] = None

    @classmethod
    def setUpClass(cls) -> None:
        from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="gpurouter-v22core-hc-"))
        cls.server = WorkbenchServer(
            ("127.0.0.1", 0),
            WorkbenchRequestHandler,
            hash_db=cls.tmp_dir / "beta_hashes.json",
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
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_capabilities_advertise_v22_core_and_exact_keys(self) -> None:
        with urllib.request.urlopen(self.base_url + "/api/health", timeout=15.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        caps = health.get("capabilities")
        self.assertIsInstance(caps, dict)
        self.assertIs(caps.get("v22_core"), True)
        keys = caps.get("v22_core_keys")
        self.assertIsInstance(keys, list)
        self.assertEqual(len(keys), 8)
        self.assertEqual(sorted(keys), sorted(V22_CORE_KEYS),
                         "capabilities.v22_core_keys must be exactly the 8 core keys")

    def test_capabilities_advertise_v22_msn_and_exact_keys(self) -> None:
        with urllib.request.urlopen(self.base_url + "/api/health", timeout=15.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        caps = health.get("capabilities")
        self.assertIsInstance(caps, dict)
        self.assertIs(caps.get("v22_msn"), True)
        keys = caps.get("v22_msn_keys")
        self.assertIsInstance(keys, list)
        self.assertEqual(keys, list(V22_MSN_KEYS),
                         "capabilities.v22_msn_keys must be exactly the multi-source key")


# --- POST /api/route: effective worker environment -----------------------------
class _StubEngine:
    """RoutingEngine stand-in: capture the worker's effective env, then stop."""

    captured: List[Dict[str, str]] = []

    def __init__(self, **_kwargs: Any) -> None:
        _StubEngine.captured.append(
            {k: v for k, v in os.environ.items() if k.startswith("GPUROUTER_")})
        raise RuntimeError("v22core-stub-stop")


class TestRoutePresetEnvEffective(unittest.TestCase):
    server: Any = None
    base_url: str = ""
    tmp_dir: Optional[Path] = None

    @classmethod
    def setUpClass(cls) -> None:
        import gpurouter.ui_server as ui_server_mod
        from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

        cls.ui_server_mod = ui_server_mod
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="gpurouter-v22core-route-"))
        cls.server = WorkbenchServer(
            ("127.0.0.1", 0),
            WorkbenchRequestHandler,
            hash_db=cls.tmp_dir / "beta_hashes.json",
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
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def setUp(self) -> None:
        # Never leak a stale capture or a GPUROUTER_* leftover between requests.
        _StubEngine.captured = []
        for key in V22_ALL_KEYS:
            os.environ.pop(key, None)

    def tearDown(self) -> None:
        for key in V22_ALL_KEYS:
            os.environ.pop(key, None)

    @staticmethod
    def _fake_board() -> Path:
        board = Path(tempfile.mkdtemp(prefix="gpurouter-v22core-board-")) / "dummy.dsn"
        board.write_text("(pcb (net 0 N) )\n", encoding="utf-8")
        return board

    def _post_route(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        req = urllib.request.Request(
            self.base_url + "/api/route",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def _run_and_capture(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        board = self._fake_board()
        payload = dict(payload)
        payload["board_path"] = str(board)
        payload.setdefault("pitch_mil", 2.0)
        payload.setdefault("max_iters", 2)
        payload["prefer_gpu"] = False
        with mock.patch.object(self.ui_server_mod, "RoutingEngine", _StubEngine):
            status, body = self._post_route(payload)
            self.assertEqual(status, 200, f"/api/route must accept the job: {body}")
            self.assertTrue(body.get("ok"))
            deadline = time.time() + 30.0
            while time.time() < deadline:
                job = self.server._jobs.get(body["job_id"])
                if job is not None and job.state in ("done", "error", "cancelled"):
                    break
                time.sleep(0.05)
            else:
                self.fail("stubbed job did not reach a terminal state in 30s")
        self.assertEqual(len(_StubEngine.captured), 1,
                         "the stub engine must be constructed exactly once")
        shutil.rmtree(board.parent, ignore_errors=True)
        return status, body, _StubEngine.captured[0]

    def test_preset_env_eight_keys_survive_preset_application(self) -> None:
        preset_env = {k: "1" for k in V22_CORE_KEYS}
        # Extra key that preset_env already carries must be preserved too.
        preset_env["GPUROUTER_BACKEND"] = "cpu"
        status, body, effective = self._run_and_capture({"preset_env": preset_env})
        # 1) the accepted-response snapshot (post-normalize_preset staging env)
        responded = body.get("preset_env") or {}
        for key in V22_CORE_KEYS:
            self.assertEqual(responded.get(key), "1",
                             f"accepted response preset_env lost {key}")
        # 2) the worker's effective os.environ at engine construction time
        #    (after apply_preset(clear_baseline=True) in the job thread).
        for key in V22_CORE_KEYS:
            self.assertEqual(effective.get(key), "1",
                             f"worker environment must have {key}=1, got {effective.get(key)!r}")
        self.assertEqual(effective.get("GPUROUTER_BACKEND"), "cpu",
                         "preset_env extra keys must survive as well")

    def test_msn_only_sends_only_the_multisource_key(self) -> None:
        # Multi-source checked alone (core set unchecked): exactly one key.
        preset_env = {k: "1" for k in V22_MSN_KEYS}
        status, body, effective = self._run_and_capture({"preset_env": preset_env})
        responded = body.get("preset_env") or {}
        for key in V22_MSN_KEYS:
            self.assertEqual(responded.get(key), "1")
            self.assertEqual(effective.get(key), "1",
                             f"worker environment must have {key}=1, got {effective.get(key)!r}")
        for key in V22_CORE_KEYS:
            self.assertNotIn(key, responded,
                             f"msn-only request must not carry core key {key}")
            self.assertNotIn(key, effective,
                             f"msn-only request must not set core key {key}")

    def test_core_and_msn_together_all_nine_keys(self) -> None:
        # Both checkboxes checked: all nine keys are "1" in the worker env.
        preset_env = {k: "1" for k in V22_ALL_KEYS}
        status, body, effective = self._run_and_capture({"preset_env": preset_env})
        responded = body.get("preset_env") or {}
        for key in V22_ALL_KEYS:
            self.assertEqual(responded.get(key), "1", f"accepted response lost {key}")
            self.assertEqual(effective.get(key), "1",
                             f"worker environment must have {key}=1, got {effective.get(key)!r}")
        self.assertEqual(len([k for k in effective if k.startswith("GPUROUTER_V22_") and effective[k] == "1"]),
                         9, "both toggles together must make exactly the 9 V22 keys effective")

    def test_without_preset_env_none_of_the_keys_are_set(self) -> None:
        status, body, effective = self._run_and_capture({})
        responded = body.get("preset_env") or {}
        for key in V22_ALL_KEYS:
            self.assertNotIn(key, responded)
            self.assertNotIn(key, effective,
                             f"without preset_env {key} must stay unset, got {effective.get(key)!r}")



# --- HTML: checkbox present, default off, i18n, request wiring ------------------
class TestSidebarHtml(unittest.TestCase):
    def test_checkbox_exists_next_to_mode_sel_and_defaults_off(self) -> None:
        html = _sidebar()
        m = re.search(r'<label class="chk hidden" id="v22CoreRow"[^>]*>'
                      r'<input type="checkbox" id="v22CoreChk">', html)
        assert m is not None, "sidebar #v22CoreChk (hidden by default) not found"
        assert html.index('id="modeSel"') < m.start(), "checkbox must sit next to #modeSel"

    def test_default_constant_is_true_and_saved_off_kept_off(self) -> None:
        # Owner decision 2026-12-27: the box ships checked; a saved "0"
        # (user unchecked it once) must still win over the default.
        for html in (_sidebar(), _panel()):
            assert "const V22_CORE_DEFAULT_ON = true;" in html
            assert "const V22_CORE_DEFAULT_ON = false;" not in html
            assert 'if (saved === "0") return false;' in html
            assert 'if (saved === "1") return true;' in html
        # Multi-source nets stays default off.
        assert "const V22_MSN_DEFAULT_ON = false;" in _sidebar()
        assert "const V22_MSN_DEFAULT_ON = false;" in _panel()

    def test_i18n_zh_and_en_texts(self) -> None:
        d = _dict()
        assert set(d["zh"]) == set(d["en"]), "zh/en key sets must stay identical"
        assert d["zh"]["v22CoreText"] == "v2.2 布线改进（推荐）"
        assert d["en"]["v22CoreText"] == "v2.2 routing improvements (recommended)"
        assert d["zh"]["v22CoreTitle"].strip()
        assert d["en"]["v22CoreTitle"].strip()
        bindings = '["#v22CoreLbl", "text", "v22CoreText"]'
        assert bindings in _sidebar(), "v22CoreText must be registered in I18N_BINDINGS"

    def test_request_code_references_preset_env_and_capabilities_keys(self) -> None:
        html = _sidebar()
        assert "body.preset_env" in html
        assert "capabilities.v22_core_keys" in html
        assert "applyV22CoreEnv(body);" in html
        assert 'localStorage.getItem("gpurouter.v22core")' in html


class TestSidebarMsnHtml(unittest.TestCase):
    """Multi-source nets toggle: same structure as the core toggle, independent."""

    def test_checkbox_exists_next_to_core_row_and_defaults_off(self) -> None:
        html = _sidebar()
        m = re.search(r'<label class="chk hidden" id="v22MsnRow"[^>]*>'
                      r'<input type="checkbox" id="v22MsnChk">', html)
        assert m is not None, "sidebar #v22MsnChk (hidden by default) not found"
        assert html.index('id="v22CoreRow"') < m.start(), "msn checkbox must sit next to the core one"
        core = html.index('id="v22CoreChk"')
        assert core < html.index('id="v22MsnChk"'), "the two checkboxes must sit side by side"

    def test_default_constant_is_false_and_storage_key(self) -> None:
        html = _sidebar()
        assert "const V22_MSN_DEFAULT_ON = false;" in html
        assert 'localStorage.getItem("gpurouter.v22msn")' in html
        assert 'localStorage.setItem("gpurouter.v22msn"' in html

    def test_i18n_zh_and_en_texts_and_bindings(self) -> None:
        d = _dict()
        assert set(d["zh"]) == set(d["en"]), "zh/en key sets must stay identical"
        assert d["zh"]["v22MsnText"] == "多源子树（过孔更少）"
        assert d["en"]["v22MsnText"] == "Multi-source nets (fewer vias)"
        assert "11 块板实测布通率不降" in d["zh"]["v22MsnTitle"]
        assert d["en"]["v22MsnTitle"].strip()
        bindings = _sidebar()
        assert '["#v22MsnLbl", "text", "v22MsnText"]' in bindings, \
            "v22MsnText must be registered in I18N_BINDINGS"
        assert '["#v22MsnRow", "title", "v22MsnTitle"]' in bindings

    def test_request_code_references_msn_env_and_capabilities_keys(self) -> None:
        html = _sidebar()
        assert "capabilities.v22_msn_keys" in html
        assert "applyV22MsnEnv(body);" in html
        assert html.index("applyV22CoreEnv(body);") < html.index("applyV22MsnEnv(body);"), \
            "msn env must merge into the same request after the core set"


class TestPanelMsnHtml(unittest.TestCase):
    def test_checkbox_exists_and_defaults_off(self) -> None:
        html = _panel()
        m = re.search(r'<label class="chk hidden" id="v22MsnRow"[^>]*>'
                      r'<input type="checkbox" id="v22MsnChk">', html)
        assert m is not None, "panel #v22MsnChk (hidden by default) not found"
        assert html.index('id="v22CoreChk"') < html.index('id="v22MsnChk"')
        assert "多源子树（过孔更少）" in html
        assert "const V22_MSN_DEFAULT_ON = false;" in html
        assert 'localStorage.getItem("gpurouter.v22msn")' in html

    def test_request_code_references_msn_env_and_capabilities_keys(self) -> None:
        html = _panel()
        assert "capabilities.v22_msn_keys" in html
        assert "applyV22MsnEnv(body);" in html
        assert html.index("applyV22CoreEnv(body);") < html.index("applyV22MsnEnv(body);")


class TestPanelHtml(unittest.TestCase):
    def test_checkbox_exists_and_defaults_off(self) -> None:
        html = _panel()
        m = re.search(r'<label class="chk hidden" id="v22CoreRow"[^>]*>'
                      r'<input type="checkbox" id="v22CoreChk">', html)
        assert m is not None, "panel #v22CoreChk (hidden by default) not found"
        assert html.index('id="modeSel"') < m.start()
        assert "v2.2 布线改进（推荐）" in html

    def test_request_code_references_preset_env_and_capabilities_keys(self) -> None:
        html = _panel()
        assert "body.preset_env" in html
        assert "capabilities.v22_core_keys" in html
        assert "applyV22CoreEnv(body);" in html
        assert 'localStorage.getItem("gpurouter.v22core")' in html


# --- packaged .eext ships the exact current panel page --------------------------
def test_eext_ships_the_current_panel_html() -> None:
    if not EEXT.is_file():
        import pytest
        pytest.skip("eext archive not built")
    panel_bytes = PANEL_HTML.read_bytes()
    with zipfile.ZipFile(EEXT) as archive:
        assert archive.testzip() is None
        for name in ("iframe/panel.html", "panel.html", "dist/panel.html"):
            assert archive.read(name) == panel_bytes, \
                f".eext entry {name} must be byte-identical to gpurouter/web/panel.html"


if __name__ == "__main__":
    unittest.main()
