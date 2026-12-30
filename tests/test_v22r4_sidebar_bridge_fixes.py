"""v2.2.0-beta-r4 real-machine fixes (pure CPU, offline).

Covers the five issues the owner hit on the company PC:

1. Extension logo is the official 7x7 dot-matrix halberd (``images/logo.png``).
3. The duplicate「快捷操作」card (``quickCard``) is gone from the sidebar.
4. One connection truth: a live extension heartbeat (``ok: true``) turns the
   sidebar dot green, collapses the guide card and unlocks start / DFM / ripup
   even when the board name is empty.
5. The extension heartbeat keeps firing while a long bridge command runs
   (heartbeat guard and command guard are independent).
6. ``POST /api/window/expand`` answers ``{ok: true}`` while the desktop
   sidebar is running and the extension never opens the in-EDA panel then.

Everything here is static-source / loopback-HTTP / Node-vm based; no GPU,
no EasyEDA install, no network beyond 127.0.0.1.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest import mock

# --- ASCII-junction bootstrap (same pattern as tests/test_eda_panel.py) ---
_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

REPO = Path(__file__).resolve().parents[1]
SIDEBAR_HTML = REPO / "gpurouter" / "web" / "sidebar.html"
PANEL_HTML = REPO / "gpurouter" / "web" / "panel.html"
PLUGIN_DIR = REPO / "extension" / "lceda-plugin"
EEXT = PLUGIN_DIR / "dist" / "gpurouter-lceda-plugin.eext"
DIST_JS = PLUGIN_DIR / "dist" / "index.js"
SRC_TS = PLUGIN_DIR / "src" / "index.ts"
UI_SERVER = REPO / "gpurouter" / "ui_server.py"
SIDEBAR_APP = REPO / "gpurouter" / "sidebar_app.py"

DICT_RE = re.compile(
    r'<script type="application/json" id="i18nDict">\s*(\{.*?\})\s*</script>', re.S)


def _html() -> str:
    return SIDEBAR_HTML.read_text(encoding="utf-8")


def _dict() -> dict:
    m = DICT_RE.search(_html())
    assert m is not None, "i18nDict JSON block not found in sidebar.html"
    return json.loads(m.group(1))


# ---------------------------------------------------------------------------
# Fix 1: official 7x7 dot-matrix halberd logo inside the .eext
# ---------------------------------------------------------------------------
def test_eext_logo_is_the_official_dot_matrix_halberd() -> None:
    """The packaged logo is the 256x256 dot-matrix mark (49 dots), not the old chip."""
    assert EEXT.is_file(), f"missing {EEXT}"
    with zipfile.ZipFile(EEXT) as archive:
        assert archive.testzip() is None
        logo = archive.read("images/logo.png")
    assert logo[:8] == b"\x89PNG\r\n\x1a\n"
    # Same bytes as the extension source image.
    assert logo == (PLUGIN_DIR / "images" / "logo.png").read_bytes()
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow ships with the test venv
        import pytest
        pytest.skip("Pillow not installed")
    import io
    import numpy as np
    from scipy import ndimage

    im = Image.open(io.BytesIO(logo)).convert("RGBA")
    assert im.size == (256, 256), im.size
    arr = np.array(im)
    dark = (arr[:, :, 0] < 60) & (arr[:, :, 3] > 200)
    lbl, n_dark = ndimage.label(dark)
    assert n_dark == 15, f"official halberd has 15 dark dots, got {n_dark}"
    # Light tile with transparent rounded corners, not the old blue chip.
    assert tuple(arr[128, 4])[:3] == (248, 248, 248)
    assert int(arr[0, 0, 3]) == 0, "rounded tile corner must be transparent"
    # The 15 dark dots sit on the 9x9 grid (7 columns, ~26.2 px apart).
    cents = ndimage.center_of_mass(dark, lbl, range(1, n_dark + 1))
    xs = sorted({round(c[1]) for c in cents})
    assert len(xs) == 7 and xs[0] < 60 and xs[-1] > 200, xs
    gaps = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    assert all(24 <= g <= 28 for g in gaps), gaps


def test_extension_manifest_points_at_the_logo() -> None:
    manifest = json.loads((PLUGIN_DIR / "extension.json").read_text(encoding="utf-8"))
    assert manifest["images"]["logo"] == "./images/logo.png"


# ---------------------------------------------------------------------------
# Fix 3: the duplicate「快捷操作」card is gone
# ---------------------------------------------------------------------------
def test_sidebar_has_no_quick_card() -> None:
    html = _html()
    assert 'id="quickCard"' not in html
    assert "function updateQuickCard(" not in html
    assert "quickDismissed" not in html
    for token in ("quickSidebarBtn", "quickPanelBtn", "quickDfmBtn",
                  "quickRouteBtn", "quickMcpBtn", "quickCloseBtn",
                  "quickConfirmTpl", "quickBusyTpl"):
        assert token not in html, token
    # The four icon scenario cards and the action buttons remain.
    for scene in ("probe", "humanlike", "patch", "speed"):
        assert f'data-scene="{scene}"' in html
    for btn_id in ("startBtn", "stopBtn", "dfmBtn", "ripupBtn", "ripupKeepViasBtn"):
        assert f'id="{btn_id}"' in html
    d = _dict()
    assert set(d["zh"]) == set(d["en"])


# ---------------------------------------------------------------------------
# Fix 4: one connection truth (heartbeat connected => dot + buttons unlocked)
# ---------------------------------------------------------------------------
def test_sidebar_dot_and_buttons_keyed_on_connected_not_project() -> None:
    html = _html()
    # dot follows `on`
    assert '$("lcedaDot").className = "dot" + (on ? " on" : "");' in html
    # buttons unlock on `edaOk` alone
    assert "const ready = state.edaOk === true;" in html
    assert "const ready = state.edaOk === true && !!state.project;" not in html
    # a stable non-empty fallback project exists
    assert 'tsL("当前 PCB", "currentPcbFallback")' in html
    d = _dict()
    assert d["zh"]["currentPcbFallback"] == "当前 PCB"
    assert d["en"]["currentPcbFallback"].strip()


def test_sidebar_guide_card_auto_collapses_when_connected_even_without_project() -> None:
    html = _html()
    assert "if (!prevConnected) {" in html
    assert "state.wizardDismissed = true;" in html
    assert "setWizardOpen(false);" in html


def _run_apply_lceda(r_json: str) -> Dict[str, Any]:
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node runtime not available")
    html = _html()
    m = re.search(r"function applyLceda\(r\) \{.*?\n  \}\n\n  function applyHealth", html, re.S)
    assert m is not None, "applyLceda body not found in sidebar.html"
    func = m.group(0)[: m.group(0).rindex("\n  }\n\n  function applyHealth") + len("\n  }")]
    js = (
        "const state = {edaOk:null, project:'', edaFailCount:0, lastWiz:null, wizardDismissed:false};"
        "const els = {projectLabel:{textContent:'',title:''}, lcedaDot:{className:''},"
        " wizConnStatus:{textContent:'', classList:{add(){},remove(){}}},"
        " wizStep3:{classList:{add(){},remove(){}}}, pluginWizard:{classList:{contains(){return true;},toggle(){}}}};"
        "const $ = (id) => els[id] || {};"
        "const cons = {local:()=>{}};"
        "let btnCalls = 0; const updateButtons = () => { btnCalls += 1; };"
        "const boardRows = (r) => { const out=[]; const h=(r&&r.health)||{};"
        "  for (const raw of [r&&r.boards, h.windows, r&&r.windows]) {"
        "    const list = Array.isArray(raw) ? raw : (raw && typeof raw==='object' && Array.isArray(raw.windows)) ? raw.windows : (raw && typeof raw==='object' && Array.isArray(raw.boards)) ? raw.boards : [];"
        "    for (const row of list) { const c=row.context||{}; out.push({name: row.projectName||c.projectName||row.name||'', type: row.documentType||c.documentType||'', vis: row.pageVisibility||c.pageVisibility||''}); } }"
        "  return out; };"
        "let wizArgs = null; const updateWizardConnection = (on, project) => { wizArgs = [on, project]; };"
        "const setWizardOpen = () => {}; const setTimeout = () => 0;"
        + func + "\n"
        "function run(r){ state.edaOk = null; state.project=''; state.lastWiz=null; btnCalls=0; wizArgs=null;"
        "  els.projectLabel.textContent=''; els.lcedaDot.className='';"
        "  applyLceda(r); return {label: els.projectLabel.textContent, cls: els.lcedaDot.className,"
        "  project: state.project, edaOk: state.edaOk, btnCalls: btnCalls, wiz: wizArgs}; }"
        "const r = JSON.parse(process.argv[1]);"
        "process.stdout.write(JSON.stringify(run(r)));"
    )
    proc = subprocess.run([node, "-e", js, r_json], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=20)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_apply_lceda_connected_with_empty_project_unlocks_dot_and_buttons() -> None:
    """Heartbeat connected but no board name: dot green, buttons unlocked, project non-empty."""
    out = _run_apply_lceda(json.dumps({"ok": True, "boards": []}))
    assert out["edaOk"] is True
    assert out["cls"] == "dot on", out
    assert out["project"], "fallback project must be non-empty"
    assert out["btnCalls"] >= 1
    assert out["wiz"][0] is True
    assert out["label"] == "嘉立创 EDA 已连接 · 当前 PCB"


def test_apply_lceda_disconnected_keeps_dot_grey_and_project_empty() -> None:
    out = _run_apply_lceda(json.dumps({"ok": False, "boards": []}))
    assert out["edaOk"] is False
    assert out["cls"] == "dot"
    assert out["project"] == ""
    assert out["label"] == "嘉立创 EDA 未连接"


def test_apply_lceda_uses_plugin_meta_project_when_boards_empty() -> None:
    out = _run_apply_lceda(json.dumps({"ok": True, "boards": [], "meta": {"project": "Teensy 4.1"}}))
    assert out["project"] == "Teensy 4.1"
    assert out["cls"] == "dot on"
    assert out["label"] == "Teensy 4.1"


def test_update_buttons_unlocks_on_connected_alone() -> None:
    html = _html()
    m = re.search(r"function updateButtons\(\) \{.*?\n  \}\n", html, re.S)
    assert m is not None
    block = m.group(0)
    assert "const ready = state.edaOk === true;" in block
    assert "!!state.project" not in block
    assert '$("dfmBtn").disabled = !ready;' in block
    assert '$("ripupBtn").disabled = !ready;' in block
    assert '$("ripupKeepViasBtn").disabled = !ready;' in block
    assert '$("startBtn").disabled = !ready || routing;' in block
    assert '$("stopBtn").disabled = !routing;' in block


def test_panel_matches_the_same_connection_truth() -> None:
    panel = PANEL_HTML.read_text(encoding="utf-8")
    assert '$("lcedaDot").className = "dot" + (on ? " on" : "");' in panel
    assert "const ready = state.edaOk === true;" in panel


# ---------------------------------------------------------------------------
# Fix 5: heartbeat keeps firing while a long bridge command runs
# ---------------------------------------------------------------------------
def test_extension_heartbeat_and_command_locks_are_split() -> None:
    for path in (SRC_TS, DIST_JS):
        text = path.read_text(encoding="utf-8")
        assert "bridgeBusy" not in text, f"{path.name} still shares one lock"
        assert "heartbeatBusy" in text and "commandBusy" in text, path.name
        # the heartbeat POST happens under heartbeatBusy; command execution
        # is guarded separately and outside the heartbeat guard
        hb = text.split("async function heartbeatTick", 1)[1].split("function startBridgeLoop", 1)[0]
        assert "heartbeatBusy = true;" in hb
        assert "commandBusy = true;" in hb
        assert "heartbeatBusy = false;" in hb
        assert "commandBusy = false;" in hb
        # command loop comes after the heartbeat guard is released
        assert hb.index("heartbeatBusy = false;") < hb.index("commandBusy = true;"), path.name


def test_extension_heartbeat_keeps_posting_during_long_command() -> None:
    """Run the shipped bundle in Node: a long command must not silence heartbeats."""
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node runtime not available")
    probe = r"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.argv[2], "utf8");
let heartbeatCount = 0;
let commandStarted = false;
let commandFinished = false;
const ctx = { console, setTimeout, clearTimeout, setInterval, clearInterval,
  Promise, JSON, Math, Date, Number, String, Array, Object, Error, RegExp, Boolean,
  File: class File { constructor(parts, name) { this.parts = parts; this.name = name; } text() { return Promise.resolve(this.parts.join("")); } } };
vm.runInNewContext(code, ctx, { filename: "index.js" });
let releaseCommand = null;
const commandGate = new Promise((resolve) => { releaseCommand = resolve; });
ctx.eda = {
  // A project name is present so resolveProject() never calls getDsnFile;
  // the gated getDsnFile below is then only reached by the pull_dsn command.
  dmt_Project: { getCurrentProjectInfo: async () => ({ name: "demo_board", uuid: "u1" }) },
  pcb_ManufactureData: { getDsnFile: async () => ({ name: "Teensy 4.1.dsn", text: async () => "(pcb p (wiring (wire (path F.Cu 10 0 0 50 0))))" }) },
  sys_Message: { showToastMessage: () => {} },
  sys_Dialog: { showInformationMessage: () => {} },
  sys_ClientUrl: { request: async (url, method, body) => {
    if (url.endsWith("/api/plugin/heartbeat")) {
      heartbeatCount += 1;
      const first = heartbeatCount === 1;
      return { status: 200, text: async () => JSON.stringify({ ok: true,
        commands: first ? [{ req_id: "r1", cmd: "pull_dsn", params: {} }] : [] }) };
    }
    if (url.endsWith("/api/plugin/reply")) {
      return { status: 200, text: async () => { commandFinished = true; return JSON.stringify({ ok: true }); } };
    }
    return { status: 200, text: async () => JSON.stringify({ ok: true }) };
  } },
};
// Make exportDsnNative slow so the first heartbeat's command stays in flight.
const origGet = ctx.eda.pcb_ManufactureData.getDsnFile;
ctx.eda.pcb_ManufactureData.getDsnFile = async (name) => {
  commandStarted = true;
  await commandGate;
  return origGet(name);
};
ctx.exports.activate();
(async () => {
  // Wait for the first command to start, then trigger two more heartbeat ticks
  // by calling the loop's exported timer indirectly: wait > 2 heartbeat periods.
  for (let i = 0; i < 200 && !commandStarted; i += 1) await new Promise((r) => setTimeout(r, 5));
  if (!commandStarted) { console.log(JSON.stringify({ error: "command never started" })); process.exit(0); }
  await new Promise((r) => setTimeout(r, 2900));
  const duringCommand = heartbeatCount;
  releaseCommand();
  await new Promise((r) => setTimeout(r, 100));
  console.log(JSON.stringify({ duringCommand, commandFinished }));
  process.exit(0);
})();
"""
    script = Path(tempfile.mkdtemp()) / "hb_probe.js"
    script.write_text(probe, encoding="utf-8")
    proc = subprocess.run([node, str(script), str(DIST_JS)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=60)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in out, out
    assert out["duringCommand"] >= 3, f"heartbeat stopped during long command: {out}"
    assert out["commandFinished"] is True


# ---------------------------------------------------------------------------
# Fix 4/6: resolveProject never returns an empty name
# ---------------------------------------------------------------------------
def test_resolve_project_falls_back_to_dsn_name_then_stable_label() -> None:
    node = shutil.which("node")
    if not node:
        raise unittest.SkipTest("node runtime not available")
    probe = r"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.argv[2], "utf8");
const ctx = { console, setTimeout, clearTimeout, setInterval, clearInterval,
  Promise, JSON, Math, Date, Number, String, Array, Object, Error, RegExp, Boolean,
  File: class File { constructor(parts, name) { this.parts = parts; this.name = name; } text() { return Promise.resolve(this.parts.join("")); } } };
vm.runInNewContext(code, ctx, { filename: "index.js" });
(async () => {
  // (a) empty dmt_Project, DSN export works -> real board name
  ctx.eda = {
    dmt_Project: { getCurrentProjectInfo: async () => ({ name: "", uuid: "" }) },
    pcb_ManufactureData: { getDsnFile: async () => ({ name: "Teensy 4.1.dsn", text: async () => "(pcb)" }) },
    sys_ClientUrl: { request: async () => ({ status: 200, text: async () => JSON.stringify({ ok: true }) }) },
  };
  ctx.exports.activate();
  await new Promise((r) => setTimeout(r, 200));
  // The heartbeat carries the resolved project name.
  let sent = null;
  ctx.eda.sys_ClientUrl.request = async (url, method, body) => {
    if (url.endsWith("/api/plugin/heartbeat")) sent = JSON.parse(body).project;
    return { status: 200, text: async () => JSON.stringify({ ok: true }) };
  };
  // force another tick via activate? heartbeat is on a timer; wait one period
  await new Promise((r) => setTimeout(r, 1400));
  const fromDsn = sent;
  // (b) dmt_Project empty and DSN export fails -> stable label, never ""
  ctx.eda = {
    dmt_Project: { getCurrentProjectInfo: async () => null },
    pcb_ManufactureData: { getDsnFile: async () => null },
    sys_ClientUrl: { request: async (url, method, body) => {
      if (url.endsWith("/api/plugin/heartbeat")) sent = JSON.parse(body).project;
      return { status: 200, text: async () => JSON.stringify({ ok: true }) };
    } },
  };
  await new Promise((r) => setTimeout(r, 1400));
  console.log(JSON.stringify({ fromDsn, fallback: sent }));
  process.exit(0);
})();
"""
    script = Path(tempfile.mkdtemp()) / "proj_probe.js"
    script.write_text(probe, encoding="utf-8")
    proc = subprocess.run([node, str(script), str(DIST_JS)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=60)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["fromDsn"] == "Teensy 4.1", out
    assert out["fallback"] == "当前 PCB", out


# ---------------------------------------------------------------------------
# Fix 6: /api/window/expand returns ok:true and the extension stays on the
# desktop sidebar (no in-EDA panel) while the local service answers
# ---------------------------------------------------------------------------
class WindowExpandTestBase(unittest.TestCase):
    server: Any
    base_url: str
    tmp_dir: Path
    _thread: threading.Thread

    @classmethod
    def setUpClass(cls) -> None:
        from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer
        from gpurouter.core.beta_code_verifier import DEFAULT_SALT, hash_beta_code

        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="gpurouter-r4-test-"))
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
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def _post(self, path: str, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def _get(self, path: str) -> Tuple[int, Dict[str, Any]]:
        try:
            with urllib.request.urlopen(self.base_url + path, timeout=15.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))


class TestWindowExpandWithDesktopSidebar(WindowExpandTestBase):
    def test_expand_returns_ok_true_when_controller_registered(self) -> None:
        class FakeCtrl:
            def __init__(self) -> None:
                self.calls: list = []

            def expand(self):
                self.calls.append("expand")
                return {"ok": True, "collapsed": False, "path": "second_window"}

            def collapse(self):
                self.calls.append("collapse")
                return {"ok": True, "collapsed": True}

            def focus(self):
                self.calls.append("focus")
                return {"ok": True}

        ctrl = FakeCtrl()
        self.server.window_controller = ctrl
        try:
            status, body = self._post("/api/window/expand", {})
            self.assertEqual(status, 200, body)
            self.assertTrue(body.get("ok"))
            self.assertTrue(body.get("desktop_sidebar"))
            self.assertIn("expand", ctrl.calls)
            self.assertIn("focus", ctrl.calls)
            # /api/health reports the desktop sidebar online too
            status, health = self._get("/api/health")
            self.assertEqual(status, 200)
            self.assertTrue(health.get("desktop_sidebar"))
        finally:
            self.server.window_controller = None

    def test_expand_without_controller_reports_not_running(self) -> None:
        self.server.window_controller = None
        status, body = self._post("/api/window/expand", {})
        self.assertEqual(status, 503, body)
        self.assertFalse(body.get("ok"))
        self.assertFalse(body.get("desktop_sidebar"))

    def test_health_reports_lceda_connected_from_heartbeat(self) -> None:
        self.server.plugin_bridge.heartbeat({
            "project": "", "project_uuid": "", "document_type": "pcb", "version": "2.2.0",
        })
        status, health = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health.get("lceda_connected"))

    def test_lceda_status_connected_carries_meta_even_with_empty_project(self) -> None:
        self.server.plugin_bridge.heartbeat({
            "project": "", "project_uuid": "u1", "document_type": "pcb", "version": "2.2.0",
        })
        status, body = self._get("/api/lceda/status")
        self.assertEqual(status, 200, body)
        self.assertTrue(body.get("ok"))
        self.assertTrue(body.get("connected"))
        self.assertIn("meta", body)


def test_sidebar_app_registers_window_controller() -> None:
    src = SIDEBAR_APP.read_text(encoding="utf-8")
    assert "server.window_controller = api" in src
    assert "def focus(" in src
    assert "def toggle_collapse(" in src


def test_open_sidebar_never_opens_panel_while_service_answers() -> None:
    for path in (SRC_TS, DIST_JS):
        text = path.read_text(encoding="utf-8")
        block = text.split("async function openSidebar", 1)[1].split("async function openPanel", 1)[0]
        assert "desktopSidebar" in block, path.name
        assert "serviceUp" in block, path.name
        assert "health.desktop_sidebar" in block, path.name
        # openPanel() only remains as the last-resort branch (service really down)
        assert "return openPanel();" in block
        assert block.index("serviceUp") < block.index("return openPanel();"), path.name


if __name__ == "__main__":
    unittest.main()
