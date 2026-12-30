"""v2.2 Wave 3: 「清线保留过孔」(keep_vias) acceptance tests.

Pure CPU, fully offline:

* HTML / i18n assertions parse ``gpurouter/web/sidebar.html`` directly (same
  pattern as ``tests/test_v22_sidebar_i18n.py``).
* Server assertions start the real stdlib ``WorkbenchServer`` on an ephemeral
  loopback port and stub the plugin bridge (same pattern as
  ``tests/test_v22_sidebar_quick_actions.py``), asserting that omitting
  ``keep_vias`` reproduces the exact pre-feature request payload and reply,
  and that ``keep_vias=true`` reaches both the bridge and the CLI fallback.
* Bridge assertions mock ``lceda_bridge._run`` so no ``easyeda`` CLI runs.
* Extension assertions run the shipped ``dist/index.js`` inside a Node ``vm``
  sandbox with a stubbed ``eda`` host (same pattern as
  ``tests/test_v21_copilot_polish.py``), skipped when Node is absent.

No routing is run, no GPU is used, no network beyond loopback.

NOTE (sys.path): unlike the sibling suites, this file puts THIS repo first on
sys.path instead of preferring an ``E:/gpurouter`` checkout — the feature
under test is new, so an older checkout would not have it.
"""
from __future__ import annotations

import contextlib
import importlib.util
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
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


@contextlib.contextmanager
def _use_repo_lceda_bridge() -> Iterator[Any]:
    """Bind THIS repo's ``gpurouter.io.lceda_bridge`` and yield it.

    ``tests/test_eda_writeback_guard_20261219`` sets ``gpurouter.io.lceda_bridge``
    to a ``FakeBridge`` instance and never restores it, so for the rest of the
    pytest session a plain ``from gpurouter.io import lceda_bridge`` returns the
    fake (same sticky-pollution family as the wave6 ``triggered`` bit task 10
    hit).  The module under test here is new, so the fake shadows it entirely.
    This helper path-loads the repo module (it imports stdlib only, so loading
    it by file path is safe), points sys.modules and the parent package
    attribute at it for the duration, and restores whatever was there before.
    """
    import gpurouter.io as io_pkg

    path = REPO / "gpurouter" / "io" / "lceda_bridge.py"
    saved_module = sys.modules.get("gpurouter.io.lceda_bridge")
    real = saved_module
    if real is None or getattr(real, "__file__", "") != str(path):
        spec = importlib.util.spec_from_file_location("gpurouter.io.lceda_bridge", path)
        real = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        sys.modules["gpurouter.io.lceda_bridge"] = real
        assert spec.loader is not None
        spec.loader.exec_module(real)
    saved_attrs: Dict[Any, Any] = {}
    parents = []
    if "gpurouter.io" in sys.modules:
        parents.append(sys.modules["gpurouter.io"])
    parents.append(io_pkg)
    for pkg in parents:
        saved_attrs[id(pkg)] = getattr(pkg, "lceda_bridge", None)
        pkg.lceda_bridge = real
    try:
        yield real
    finally:
        sys.modules["gpurouter.io.lceda_bridge"] = saved_module
        for pkg in parents:
            prev = saved_attrs[id(pkg)]
            if prev is None:
                if hasattr(pkg, "lceda_bridge"):
                    delattr(pkg, "lceda_bridge")
            else:
                pkg.lceda_bridge = prev

SIDEBAR_HTML = REPO / "gpurouter" / "web" / "sidebar.html"
PLUGIN_DIR = REPO / "extension" / "lceda-plugin"

DICT_RE = re.compile(
    r'<script type="application/json" id="i18nDict">\s*(\{.*?\})\s*</script>', re.S)


def _html() -> str:
    return SIDEBAR_HTML.read_text(encoding="utf-8")


def _dict() -> dict:
    m = DICT_RE.search(_html())
    assert m is not None, "i18nDict JSON block not found in sidebar.html"
    return json.loads(m.group(1))


# --- sidebar HTML: split button + double confirm -----------------------------
def test_split_button_sits_next_to_ripup() -> None:
    html = _html()
    assert 'id="ripupBtn"' in html
    assert 'id="ripupKeepViasBtn"' in html
    assert html.index('id="ripupBtn"') < html.index('id="ripupKeepViasBtn"'), \
        "keep-vias split button must sit next to (after) #ripupBtn"
    # "清线保留过孔" is the verbatim feature name on the button face
    assert ">清线保留过孔</button>" in html


def test_both_ripup_buttons_arm_before_fire() -> None:
    html = _html()
    # Shared two-step confirm machinery (state.armed holds which variant)
    assert "function armRipup(" in html
    assert '$("ripupBtn").addEventListener("click", () => armRipup(' in html
    assert '$("ripupKeepViasBtn").addEventListener("click", () => armRipup(' in html
    # The pre-existing zh confirm string stays verbatim (other suites assert it)
    assert "确认清线？" in html
    assert "确认清线保留过孔？" in html
    assert 'setTimeout(disarm, 4000)' in html


def test_plain_ripup_payload_unchanged_and_keep_vias_adds_flag() -> None:
    html = _html()
    # plain 清线 posts exactly the pre-feature payload
    assert 'api("POST", "/api/lceda/ripup", { project: state.project, keep_locked: true })' in html
    # 清线保留过孔 posts the same payload plus keep_vias: true
    assert ('api("POST", "/api/lceda/ripup", { project: state.project, keep_locked: true, keep_vias: true })'
            in html)


def test_keep_vias_result_counts_are_rendered() -> None:
    html = _html()
    assert "ripupCountsTail(" in html
    assert "tracks_deleted" in html and "vias_kept" in html and "dangling_vias" in html
    assert "keep_vias_unsupported" in html, "must surface the old-extension error"
    # 5.4 review finding 2: only claim "vias kept" when the extension echoed
    # keep_vias back; an old extension clears vias silently.
    assert "r.keep_vias === true" in html
    assert "ripupKeepViasUnconfirmed" in html


def test_i18n_keys_exist_in_zh_and_en() -> None:
    d = _dict()
    assert set(d["zh"]) == set(d["en"]), "zh/en key sets must stay identical"
    for key in (
        "ripupKeepViasText", "ripupKeepViasTitle", "ripupKeepViasConfirm",
        "ripupKeepViasLog", "ripupKeepViasToast", "ripupKeepViasDoneLog",
        "ripupKeepViasCounts", "ripupKeepViasFailed", "ripupKeepViasUnsupported",
        "ripupKeepViasUnconfirmed",
    ):
        assert d["zh"][key].strip(), f"missing zh {key}"
        assert d["en"][key].strip(), f"missing en {key}"
    assert d["zh"]["ripupKeepViasText"] == "清线保留过孔"
    # placeholders survive both languages
    for key in ("ripupKeepViasCounts", "ripupKeepViasFailed"):
        assert "{" in d["zh"][key] and "{" in d["en"][key]


def test_bindings_and_button_disable_wired() -> None:
    html = _html()
    assert '["#ripupKeepViasBtn", "text", "ripupKeepViasText"]' in html
    assert '["#ripupKeepViasBtn", "title", "ripupKeepViasTitle"]' in html
    assert '$("ripupKeepViasBtn").disabled = !ready;' in html


# --- server: POST /api/lceda/ripup --------------------------------------------
class RipupEndpointBase(unittest.TestCase):
    """One real WorkbenchServer on an ephemeral loopback port (CPU-only)."""

    server: Any
    base_url: str
    tmp_dir: Path
    _thread: threading.Thread
    _saved_env: Dict[str, Any]

    @staticmethod
    def _import_repo_ui_server() -> "str | None":
        """Make sure the imported ``gpurouter.ui_server`` is THIS repo's.

        Some baseline suites put an ``E:/gpurouter`` checkout (or a FakeBridge)
        ahead of this repo on sys.path / in sys.modules and never restore it;
        keep_vias only exists in this tree, so a foreign import would fail for
        the wrong reason.  When a foreign module is already loaded, purge the
        cached gpurouter modules once and re-import from REPO.
        """
        import gpurouter.ui_server as ui
        if getattr(ui, "__file__", "").startswith(str(REPO)):
            return str(ui.__file__)
        saved = {name: mod for name, mod in sys.modules.items()
                 if name == "gpurouter" or name.startswith("gpurouter.")}
        for name in list(saved):
            del sys.modules[name]
        # Foreign suites that already hold class references keep working off
        # their saved objects; leave sys.modules as the re-import made it so
        # the code under test is always this repo's.
        while str(REPO) in sys.path:
            sys.path.remove(str(REPO))
        sys.path.insert(0, str(REPO))
        import gpurouter.ui_server as ui2
        if getattr(ui2, "__file__", "").startswith(str(REPO)):
            return str(ui2.__file__)
        return None

    @classmethod
    def setUpClass(cls) -> None:
        ui_server_file = cls._import_repo_ui_server()
        if ui_server_file is None:
            raise unittest.SkipTest(
                "gpurouter.ui_server resolved to a foreign checkout; "
                "keep_vias endpoint tests need this repo's server")
        from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer
        from gpurouter.core.beta_code_verifier import DEFAULT_SALT, hash_beta_code

        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="gpurouter-ripup-test-"))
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

    def _post_ripup(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        req = urllib.request.Request(
            self.base_url + "/api/lceda/ripup",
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
        rep = self.server.plugin_bridge.heartbeat({
            "project": "ripup-test-board",
            "project_uuid": "ripup-test-uuid",
            "document_type": "pcb",
            "version": "2.2.0-test",
        })
        assert rep == [], "no commands should be queued in tests"


class TestRipupEndpoint(RipupEndpointBase):
    def test_missing_project_is_rejected_with_400(self) -> None:
        status, body = self._post_ripup({})
        self.assertEqual(status, 400)
        self.assertFalse(body.get("ok"))
        self.assertIn("缺少 project", body.get("message", ""))

    def test_without_keep_vias_bridge_payload_is_exactly_as_before(self) -> None:
        self._connect()
        calls: list = []

        def fake_dispatch(cmd, params=None, timeout_sec=25.0):
            calls.append((cmd, dict(params or {}), timeout_sec))
            return {"ok": True, "cleared": True}

        with mock.patch.object(self.server.plugin_bridge, "dispatch", side_effect=fake_dispatch):
            for payload in ({"project": "b"}, {"project": "b", "keep_locked": True},
                            {"project": "b", "keep_vias": False}):
                status, body = self._post_ripup(payload)
                self.assertEqual(status, 200)
                self.assertTrue(body.get("ok"))
        self.assertEqual([c[0] for c in calls], ["ripup"] * 3)
        for _cmd, params, timeout in calls:
            # pre-feature payload, byte for byte: no keep_vias key at all
            self.assertEqual(params, {"project": "b", "keep_locked": True})
            self.assertEqual(timeout, 20.0)

    def test_keep_vias_true_reaches_the_bridge(self) -> None:
        self._connect()
        seen: Dict[str, Any] = {}

        def fake_dispatch(cmd, params=None, timeout_sec=25.0):
            seen["cmd"], seen["params"], seen["timeout"] = cmd, dict(params or {}), timeout_sec
            return {"ok": True, "cleared": True, "keep_vias": True,
                    "tracks_deleted": 3, "vias_kept": 5, "dangling_vias": 1}

        with mock.patch.object(self.server.plugin_bridge, "dispatch", side_effect=fake_dispatch):
            status, body = self._post_ripup({"project": "b", "keep_vias": True})
        self.assertEqual(status, 200)
        self.assertEqual(seen["cmd"], "ripup")
        self.assertEqual(seen["params"], {"project": "b", "keep_locked": True, "keep_vias": True})
        # extension result is passed back verbatim
        self.assertEqual(body.get("tracks_deleted"), 3)
        self.assertEqual(body.get("vias_kept"), 5)
        self.assertEqual(body.get("dangling_vias"), 1)

    def test_keep_locked_false_is_forwarded(self) -> None:
        self._connect()
        seen: Dict[str, Any] = {}

        def fake_dispatch(cmd, params=None, timeout_sec=25.0):
            seen["params"] = dict(params or {})
            return {"ok": True}

        with mock.patch.object(self.server.plugin_bridge, "dispatch", side_effect=fake_dispatch):
            status, _body = self._post_ripup({"project": "b", "keep_locked": False, "keep_vias": True})
        self.assertEqual(status, 200)
        self.assertEqual(seen["params"],
                         {"project": "b", "keep_locked": False, "keep_vias": True})

    def _force_disconnected(self) -> Any:
        hub = self.server.plugin_bridge
        return mock.patch.object(type(hub), "is_connected", lambda _self: False)

    def test_cli_fallback_without_keep_vias_reply_is_unchanged(self) -> None:
        report = {"ok": True, "stdout": "ripped", "stderr": "", "error": None,
                  "keep_locked": True, "nets": [], "elapsed_sec": 1.0}
        with self._force_disconnected(), _use_repo_lceda_bridge() as real, \
                mock.patch.object(real, "rip_up", return_value=dict(report)) as rip:
            status, body = self._post_ripup({"project": "b"})
        self.assertEqual(status, 200)
        self.assertEqual(body, report)
        args, kwargs = rip.call_args
        self.assertEqual(args, ("b",))
        self.assertFalse(kwargs.get("keep_vias", False))

    def test_keep_vias_without_extension_is_refused_not_cli_cleared(self) -> None:
        """5.4 review finding 1: CLI rip-up clears vias too, so the server must
        refuse keep_vias when no extension is connected instead of silently
        clearing everything and claiming success."""
        report = {"ok": True, "stdout": "ripped", "stderr": "", "error": None,
                  "keep_locked": True, "nets": [], "elapsed_sec": 1.0}
        with self._force_disconnected(), _use_repo_lceda_bridge() as real, \
                mock.patch.object(real, "rip_up", return_value=dict(report)) as rip:
            status, body = self._post_ripup({"project": "b", "keep_vias": True})
        self.assertEqual(status, 503)
        self.assertFalse(body.get("ok"))
        self.assertEqual(body.get("error"), "keep_vias_unsupported")
        rip.assert_not_called()
        # plain ripup through the CLI fallback still works
        with self._force_disconnected(), _use_repo_lceda_bridge() as real, \
                mock.patch.object(real, "rip_up", return_value=dict(report)):
            status, body = self._post_ripup({"project": "b"})
        self.assertEqual(status, 200)


# --- lceda_bridge.rip_up (CLI fallback, mocked _run) ---------------------------
class TestLcedaBridgeRipUp(unittest.TestCase):
    def _call(self, keep_vias: bool) -> Tuple[Dict[str, Any], Any]:
        fake = {"ok": True, "stdout": "out", "stderr": "err",
                "error": None, "elapsed_sec": 0.5}
        with _use_repo_lceda_bridge() as real:
            with mock.patch.object(real, "_run", return_value=dict(fake)) as run:
                report = real.rip_up("proj-a", keep_locked=True, keep_vias=keep_vias)
        return report, run

    def test_default_false_keeps_reply_shape_exactly(self) -> None:
        report, _run = self._call(False)
        self.assertEqual(set(report), {"ok", "stdout", "stderr", "error",
                                       "keep_locked", "nets", "elapsed_sec"})
        self.assertEqual(report["keep_locked"], True)
        self.assertEqual(report["nets"], [])

    def test_true_adds_keys_but_no_cli_flag(self) -> None:
        report, run = self._call(True)
        args = run.call_args[0][0]
        self.assertEqual(args[0:2], ["pcb", "rip-up"])
        self.assertNotIn("--keep-vias", args, "CLI has no such flag; do not invent one")
        self.assertTrue(report["keep_vias"])
        self.assertFalse(report["keep_vias_applied"])
        self.assertIn("保留过孔", report["keep_vias_note"])

    def test_missing_project_short_circuits(self) -> None:
        with _use_repo_lceda_bridge() as real:
            rep = real.rip_up("  ", keep_vias=True)
        self.assertEqual(rep, {"ok": False, "error": "missing_project", "stdout": ""})


# --- extension sources ----------------------------------------------------------
def test_extension_sources_pass_params_and_handle_keep_vias() -> None:
    src = (PLUGIN_DIR / "src" / "index.ts").read_text(encoding="utf-8")
    dist = (PLUGIN_DIR / "dist" / "index.js").read_text(encoding="utf-8")
    for text, name in ((src, "src/index.ts"), (dist, "dist/index.js")):
        assert "params.keep_vias === true" in text, f"{name}: keep_vias gate missing"
        assert "keep_vias_unsupported" in text, f"{name}: feature-detected refusal missing"
        assert "pcb_PrimitiveLine" in text
        # ripup command forwards the bridge params
        assert re.search(r'ripupNative\((params)?\)', text), f"{name}: ripupNative call shape"
    assert "await ripupNative(params)" in src and "await ripupNative(params)" in dist


def test_eext_ships_the_current_dist() -> None:
    eext = PLUGIN_DIR / "dist" / "gpurouter-lceda-plugin.eext"
    if not eext.is_file():
        pytest.skip("eext archive not built")
    import zipfile
    dist_bytes = (PLUGIN_DIR / "dist" / "index.js").read_bytes()
    with zipfile.ZipFile(eext) as archive:
        assert archive.testzip() is None
        assert archive.read("dist/index.js") == dist_bytes


# --- shipped dist/index.js behaviour under Node (same harness style as v21) -----
NODE_PROBE = r"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.argv[2], "utf8");
const calls = [];
let currentLines = [
  { primitiveId: "L1", net: "N1", startX: 10, startY: 10, endX: 20, endY: 20 },
  { primitiveId: "L2", net: "N1", startX: 30, startY: 30, endX: 40, endY: 40 },
  { primitiveId: "LK", locked: true, startX: 10, startY: 10, endX: 60, endY: 60 },
  { primitiveId: "OL", startX: 0, startY: 0, endX: 200, endY: 200 },
  { net: "N1", startX: 1, startY: 1, endX: 2, endY: 2 },
];
let failReadback = false;
let getAllCalls = 0;
const ctx = { console, setTimeout, clearTimeout, setInterval, clearInterval,
  Promise, JSON, Math, Date, Number, String, Array, Object, Error, RegExp, Boolean,
  File: class File { constructor(parts, name) { this.parts = parts; this.name = name; } text() { return Promise.resolve(this.parts.join("")); } } };
vm.runInNewContext(code, ctx, { filename: "index.js" });
if (!ctx.exports || typeof ctx.exports.ripupNative !== "function") {
  throw new Error("ripupNative export missing");
}
ctx.eda = {
  dmt_Project: { getCurrentProjectInfo: async () => ({ name: "t", uuid: "u" }) },
  pcb_ManufactureData: { getDsnFile: async () => ({ name: "b.dsn", text: async () => "(pcb p (wiring (wire (path F.Cu 10 0 0 50 0))))" }) },
  pcb_PrimitiveLine: {
    getAll: async () => {
      getAllCalls++;
      // ripupNative(keep_vias) calls getAll three times: once inside the
      // snapshot, once before deleting and once to read back what remains.
      // With failReadback armed only the readback call throws.
      if (failReadback && getAllCalls > 2) throw new Error("readback boom");
      return currentLines.slice();
    },
    delete: async (ids) => {
      calls.push("delete:" + JSON.stringify(ids));
      currentLines = currentLines.filter((l) => !ids.includes(l.primitiveId));
      return true;
    },
  },
  pcb_PrimitiveVia: { getAll: async () => [{ x: 10, y: 10 }, { x: 99, y: 99 }] },
  pcb_PrimitivePad: { getAll: async () => [{ x: 5, y: 5 }] },
  pcb_Document: { clearRouting: async (s) => { calls.push("clear:" + s); } },
  sys_Message: { showToastMessage: () => {} },
  sys_ClientUrl: { request: async (url, method, body) => {
    if (url.endsWith("/api/snapshot/save")) {
      calls.push("snapshot_save:" + JSON.parse(body).reason);
      return { status: 200, text: async () => JSON.stringify({ ok: true, snapshot: { id: "s1" } }) };
    }
    return { status: 200, text: async () => JSON.stringify({ ok: true }) };
  } },
};
(async () => {
  // 1) default call: exactly the pre-feature behaviour
  const plain = await ctx.exports.ripupNative();
  // 2) keep_vias + keep_locked: tracks with a net only; outline line and the
  //    id-less line survive, the locked track survives
  const keep = await ctx.exports.ripupNative({ keep_vias: true, keep_locked: true });
  // reset board for the next scenario
  currentLines = [
    { primitiveId: "L1", net: "N1", startX: 10, startY: 10, endX: 20, endY: 20 },
    { primitiveId: "LK", locked: true, startX: 10, startY: 10, endX: 60, endY: 60 },
  ];
  // 3) keep_locked=false: locked tracks get a best-effort second delete pass
  const keepForce = await ctx.exports.ripupNative({ keep_vias: true, keep_locked: false });
  // 4) readback failure: counts unknown instead of fabricated
  currentLines = [{ primitiveId: "L1", net: "N1", startX: 0, startY: 0, endX: 1, endY: 1 }];
  getAllCalls = 0;
  failReadback = true;
  const readbackFail = await ctx.exports.ripupNative({ keep_vias: true });
  failReadback = false;
  // 5) API missing -> refuse, never clearRouting
  const delBak = ctx.eda.pcb_PrimitiveLine.delete;
  delete ctx.eda.pcb_PrimitiveLine.delete;
  const refused = await ctx.exports.ripupNative({ keep_vias: true });
  ctx.eda.pcb_PrimitiveLine.delete = delBak;
  process.stdout.write(JSON.stringify({ calls, plain, keep, keepForce, readbackFail, refused }));
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_dist_ripup_native_behaviour_under_node(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    script = tmp_path / "ripup_probe.js"
    script.write_text(NODE_PROBE, encoding="utf-8")
    bundle = PLUGIN_DIR / "dist" / "index.js"
    done = subprocess.run([node, str(script), str(bundle)], capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=30, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    res = json.loads(done.stdout.strip().splitlines()[-1])

    calls, plain, keep, keep_force, readback_fail, refused = (
        res["calls"], res["plain"], res["keep"], res["keepForce"],
        res["readbackFail"], res["refused"])
    # 1) default: snapshot then clearRouting('all'), no per-object delete
    assert plain == {"ok": True, "cleared": True}
    assert calls.index("snapshot_save:before_ripup") < calls.index("clear:all")
    assert not any(c.startswith("delete:") for c in calls[:calls.index("clear:all")])
    # 2) keep_vias: snapshot -> delete(net-bearing unlocked ids only);
    #    clearRouting NOT called again
    clear_idx = calls.index("clear:all")
    snap2 = calls.index("snapshot_save:before_ripup", clear_idx + 1)
    snap3 = calls.index("snapshot_save:before_ripup", snap2 + 1)
    snap4 = calls.index("snapshot_save:before_ripup", snap3 + 1)
    seg_keep = calls[snap2:snap3]
    seg_force = calls[snap3:snap4]
    seg_rb = calls[snap4:]
    assert seg_keep[1].startswith("delete:"), "tracks must go through pcb_PrimitiveLine.delete"
    assert json.loads(seg_keep[1][len("delete:"):]) == ["L1", "L2"], \
        "only unlocked net-bearing tracks go in the first delete"
    assert len(seg_keep) == 2, "keep_locked=true must not attempt a locked delete"
    assert not any(c.startswith("clear:") for c in calls[clear_idx + 1:]), \
        "keep_vias must not call clearRouting('all')"
    assert keep["ok"] is True and keep["keep_vias"] is True
    assert keep["tracks_deleted"] == 2
    assert keep["vias_kept"] == 2
    assert keep["dangling_vias"] == 1, "via at (99,99) touches nothing -> dangling"
    assert keep["locked_kept"] == 1, "locked track survives and is counted"
    assert keep["skipped_no_net"] == 1, "board-outline line (no net) survives"
    assert keep["skipped_no_id"] == 1, "id-less line is skipped, not deleted blindly"
    # 3) keep_locked=false: best-effort second delete of the locked track
    assert len(seg_force) == 3
    assert json.loads(seg_force[1][len("delete:"):]) == ["L1"]
    assert json.loads(seg_force[2][len("delete:"):]) == ["LK"], \
        "keep_locked=false must attempt to delete locked tracks in a second pass"
    assert keep_force["ok"] is True
    assert keep_force["tracks_deleted"] == 2
    assert keep_force["locked_kept"] == 0
    assert not keep_force.get("locked_delete_failed")
    # 4) readback failure: counts unknown instead of fabricated
    assert readback_fail["ok"] is True
    assert readback_fail["tracks_deleted"] is None
    assert readback_fail.get("readback_failed") is True
    assert readback_fail["vias_kept"] == 2
    # 5) old EDA build without pcb_PrimitiveLine.delete: refuse without clearing
    assert refused["ok"] is False
    assert refused["error"] == "keep_vias_unsupported"
    first_delete = next(i for i, c in enumerate(calls) if c.startswith("delete:"))
    assert not any(c.startswith("clear:") for c in calls[first_delete + 1:])


if __name__ == "__main__":
    unittest.main()
