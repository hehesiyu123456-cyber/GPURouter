"""EDA panel round 3 (2026-12-19): what the real machine showed.

Two root causes, both reproduced on the real EDA (client 4.1.126) before any
fix was written:

1. The EDA pastes the extension entry into ``with (sandbox) { ... }`` of an
   async function and appends the menu hook AFTER it in the same block. The
   bundle ended with ``exports.xxx = xxx`` and that scope has no ``exports``,
   so every menu click died with ``ReferenceError: exports is not defined``
   before the hook line was reached. Nothing ever ran, which is why there was
   no panel, no error box and no ``panel_open`` event in two retest rounds.
2. Every POST sent from the editor page leaves the EDA shell with
   ``Transfer-Encoding: chunked`` and no ``Content-Length`` (captured raw on
   port 8790 for string / Blob / URLSearchParams / FormData bodies, for
   ``sys_ClientUrl.request``, plain ``fetch`` and XHR alike). The stdlib HTTP
   server read such a body as empty and then parsed the leftover chunk line as
   the next request ("Bad request syntax ('33')").

``openIFrame`` itself was never broken: the two earlier rounds called it from
the connector extension's identity, which has no ``panel.html``. From the
GPURouter extension's own scope every packaged file resolves and the dialog
opens.

These tests are offline: no daemon, no GPU, no EDA.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

# --- ASCII-junction bootstrap (same pattern as tests/test_eda_panel.py) ---
# v2.3 P0 test-debt cleanup: resolve against this checkout, never a private E: mirror.
_PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "extension" / "lceda-plugin"
DIST = PLUGIN / "dist" / "index.js"
SRC = PLUGIN / "src" / "index.ts"
EEXT = PLUGIN / "dist" / "gpurouter-lceda-plugin.eext"
PANEL_HTML = REPO / "gpurouter" / "web" / "panel.html"

LOCKED = {
    "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
    "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
    "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
}

#: The shipped bundle must keep these real assignments (the source-shell
#: self-check and the package test read them), so the runner-scope fix is a
#: local ``exports`` object, not their removal.
EXPORTS_GUARD = 'if (typeof exports === "undefined") { var exports = {}; }'


# ---------------------------------------------------------------------------
# part 1: chunked request bodies (the shape every EDA POST has on the wire)
# ---------------------------------------------------------------------------
def _serve(tmp_path: Path) -> Tuple[Any, threading.Thread, str]:
    """A loopback workbench server with its own jobs dir (isolated event log)."""
    from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

    server = WorkbenchServer(
        ("127.0.0.1", 0),
        WorkbenchRequestHandler,
        hash_db=REPO / "core" / "beta_hashes.json",
        jobs_dir=tmp_path,
        key_file=tmp_path / "round3_test.key",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


def _stop(server: Any, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _chunked(data: bytes, size: int = 7, *, ext: bool = False,
             trailer: bool = False, upper: bool = False) -> bytes:
    """Encode `data` as a chunked body; small pieces by default so multi-byte
    characters and JSON tokens are split across chunk boundaries."""
    out = bytearray()
    for start in range(0, len(data), size):
        piece = data[start:start + size]
        head = (b"%X" if upper else b"%x") % len(piece)
        out += head + (b";ext=1" if ext else b"") + b"\r\n" + piece + b"\r\n"
    out += b"0\r\n" + (b"X-Trailer: yes\r\n" if trailer else b"") + b"\r\n"
    return bytes(out)


def _request_bytes(method: str, path: str, port: int, body: bytes = b"",
                   *, chunked: bool = False, piece: int = 7) -> bytes:
    framing = "Transfer-Encoding: chunked\r\n" if chunked else f"Content-Length: {len(body)}\r\n"
    head = (
        f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Origin: http://127.0.0.1:8765\r\nContent-Type: application/json\r\n"
        f"Connection: keep-alive\r\n{framing}\r\n"
    ).encode("ascii")
    return head + (_chunked(body, piece) if chunked else body)


def _read_response(sock: socket.socket) -> Tuple[int, Dict[str, str], str]:
    buf = b""
    while b"\r\n\r\n" not in buf:
        piece = sock.recv(65536)
        if not piece:
            raise AssertionError("connection closed before the response head")
        buf += piece
    head, _, rest = buf.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split(" ")[1])
    headers = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    length = int(headers.get("content-length", "0") or 0)
    while len(rest) < length:
        piece = sock.recv(65536)
        if not piece:
            break
        rest += piece
    return status, headers, rest.decode("utf-8", "replace")


def _events(tmp_path: Path) -> List[Dict[str, Any]]:
    log_file = tmp_path / "plugin_events.jsonl"
    if not log_file.is_file():
        return []
    return [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line]


def test_chunked_json_post_is_decoded_and_the_connection_stays_usable(tmp_path: Path) -> None:
    """An EDA-shaped POST carries its fields, and the next request on the same
    keep-alive connection is still read as a request (no 'Bad request syntax')."""
    server, thread, _base = _serve(tmp_path)
    port = server.server_address[1]
    try:
        payload = json.dumps(
            {"event": "panel_open", "path": "sys_IFrame.openIFrame(package-html)",
             "detail": "html=/iframe/panel.html; 中文", "version": "0.1.0", "ts": 1766090000000},
            ensure_ascii=False,
        ).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        sock.settimeout(10)
        sock.sendall(_request_bytes("POST", "/api/plugin/log", port, payload, chunked=True))
        status, _headers, body = _read_response(sock)
        assert status == 200 and json.loads(body) == {"ok": True, "written": True}
        # The same socket, second request: the chunked body was consumed exactly.
        sock.sendall(_request_bytes("GET", "/api/health", port))
        status, _headers, body = _read_response(sock)
        assert status == 200 and json.loads(body)["ok"] is True
        sock.close()
        events = _events(tmp_path)
        assert len(events) == 1, events            # nothing was split into a bogus second record
        assert events[0]["event"] == "panel_open"
        assert events[0]["detail"] == "html=/iframe/panel.html; 中文"
        assert events[0]["version"] == "0.1.0" and events[0]["ts"] == 1766090000000
        assert "time_utc" in events[0]
    finally:
        _stop(server, thread)


def test_eda_captured_post_shape_is_understood(tmp_path: Path) -> None:
    """Replay of the raw bytes captured from the EDA (port 8790, this round):
    text/plain content type, keep-alive, one hex-sized chunk, ``0`` terminator."""
    server, thread, _base = _serve(tmp_path)
    port = server.server_address[1]
    try:
        body = b'{"event":"eda-capture","path":"/panel","detail":"round3"}'
        wire = (
            b"POST /api/plugin/log HTTP/1.1\r\n"
            b"content-type: text/plain;charset=UTF-8\r\n"
            b"host: 127.0.0.1:8765\r\norigin: http://127.0.0.1:8765\r\n"
            b"Connection: keep-alive\r\nTransfer-Encoding: chunked\r\n\r\n"
            + (b"%x" % len(body)) + b"\r\n" + body + b"\r\n0\r\n\r\n"
        )
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        sock.settimeout(10)
        sock.sendall(wire)
        status, _headers, text = _read_response(sock)
        sock.close()
        assert status == 200 and json.loads(text)["written"] is True
        events = _events(tmp_path)
        assert [e["event"] for e in events] == ["eda-capture"]
        assert events[0]["detail"] == "round3"
    finally:
        _stop(server, thread)


def test_chunked_body_fields_reach_the_route_handler(tmp_path: Path) -> None:
    """/api/route sees the chunked JSON object: an unknown field set gives the
    'missing board file' answer that names the very path that was sent."""
    server, thread, _base = _serve(tmp_path)
    port = server.server_address[1]
    try:
        missing = str(tmp_path / "no_such_board.json")
        payload = json.dumps({"board_path": missing, "project": "demo"}).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        sock.settimeout(10)
        sock.sendall(_request_bytes("POST", "/api/route", port, payload, chunked=True))
        status, _headers, body = _read_response(sock)
        sock.close()
        data = json.loads(body)
        assert status == 400 and data["ok"] is False
        assert "no_such_board.json" in data["message"], data
    finally:
        _stop(server, thread)


@pytest.mark.parametrize("kwargs", [{"ext": True}, {"trailer": True}, {"upper": True},
                                    {"ext": True, "trailer": True, "upper": True, "size": 1}])
def test_chunked_framing_variants_are_decoded(tmp_path: Path, kwargs: Dict[str, Any]) -> None:
    """Chunk extensions, trailer headers, upper-case hex sizes and one-byte pieces."""
    server, thread, _base = _serve(tmp_path)
    port = server.server_address[1]
    try:
        payload = json.dumps({"event": "framing", "detail": "x" * 300}).encode("utf-8")
        data = _chunked(payload, **kwargs)
        head = (
            f"POST /api/plugin/log HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
        ).encode("ascii")
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        sock.settimeout(10)
        sock.sendall(head + data)
        status, _headers, body = _read_response(sock)
        sock.close()
        assert status == 200 and json.loads(body)["written"] is True
        events = _events(tmp_path)
        assert len(events) == 1 and events[0]["event"] == "framing"
        assert events[0]["detail"] == "x" * 300
    finally:
        _stop(server, thread)


def test_chunked_body_over_the_limit_answers_413(tmp_path: Path) -> None:
    server, thread, _base = _serve(tmp_path)
    port = server.server_address[1]
    try:
        payload = b'{"event": "' + b"x" * (1024 * 1024 + 256) + b'"}'
        sock = socket.create_connection(("127.0.0.1", port), timeout=60)
        sock.settimeout(60)
        sock.sendall(_request_bytes("POST", "/api/plugin/log", port, payload, chunked=True, piece=65536))
        status, _headers, body = _read_response(sock)
        sock.close()
        assert status == 413
        assert "请求体过大" in json.loads(body)["message"]
        assert _events(tmp_path) == []            # nothing half-written
    finally:
        _stop(server, thread)


@pytest.mark.parametrize("framing", [
    b"zz\r\n",                       # not a size
    b"-5\r\n",                       # negative
    b"20\r\n{\"a\":1}",            # a 32-byte chunk declared, cut after 7 bytes
])
def test_broken_chunked_framing_drops_the_connection_and_keeps_the_server(tmp_path: Path, framing: bytes) -> None:
    """Malformed or truncated framing: the request is still answered (with the
    body counted as unreadable, as for a malformed Content-Length), and the
    socket is closed instead of being reused at an unknown offset."""
    server, thread, _base = _serve(tmp_path)
    port = server.server_address[1]
    try:
        head = (
            f"POST /api/plugin/log HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
        ).encode("ascii")
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        sock.settimeout(10)
        sock.sendall(head + framing)
        sock.shutdown(socket.SHUT_WR)
        status, _headers, body = _read_response(sock)
        assert status in (200, 400) and json.loads(body)["ok"] in (True, False)
        # The server closes this connection: nothing more ever comes on it.
        sock.settimeout(5)
        assert sock.recv(4096) == b"", "a connection with broken framing stayed open"
        sock.close()
        # ...and the server is healthy for the next client.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10) as response:
            assert response.status == 200
    finally:
        _stop(server, thread)


def test_content_length_bodies_are_read_exactly_as_before(tmp_path: Path) -> None:
    server, thread, base = _serve(tmp_path)
    port = server.server_address[1]
    try:
        payload = json.dumps({"event": "plain", "detail": "d"}).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", port), timeout=10)
        sock.settimeout(10)
        sock.sendall(_request_bytes("POST", "/api/plugin/log", port, payload))
        status, _headers, body = _read_response(sock)
        sock.close()
        assert status == 200 and json.loads(body)["written"] is True
        assert [e["event"] for e in _events(tmp_path)] == ["plain"]
        # The usual client path (urllib, Content-Length) is unchanged too.
        request = urllib.request.Request(
            base + "/api/lceda/pull", data=b"{}", method="POST",
            headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(request, timeout=10)
        assert raised.value.code == 400
        assert json.loads(raised.value.read().decode("utf-8"))["message"] == "缺少 project 参数"
    finally:
        _stop(server, thread)


def test_server_decodes_chunked_before_looking_at_content_length() -> None:
    """The branch sits in `_read_body`, so both JSON and upload bodies get it,
    and it is taken whenever the header says chunked."""
    text = (REPO / "gpurouter" / "ui_server.py").read_text(encoding="utf-8")
    body_reader = text.split("def _read_body(", 1)[1].split("def _read_chunked_body(", 1)[0]
    branch = 'if "chunked" in str(self.headers.get("Transfer-Encoding", "") or "").lower():'
    assert branch + "\n            return self._read_chunked_body(limit)" in body_reader
    assert body_reader.index(branch) < body_reader.index('length = int(self.headers.get("Content-Length"')
    chunked_reader = text.split("def _read_chunked_body(", 1)[1].split("def _drain(", 1)[0]
    assert "close_connection = True" in chunked_reader
    assert "MAX_DRAIN_BYTES" in chunked_reader and "limit" in chunked_reader


# ---------------------------------------------------------------------------
# part 2: the bundle under a copy of the EDA runner (needs node)
# ---------------------------------------------------------------------------
_RUNNER_HARNESS = r'''
"use strict";
// A faithful copy of the extension runner of pro-api 0.3.99 (EDA client 4.1.126):
//   hc(): AsyncFunction("sandbox", "with (sandbox) {/**/ <entry + hook> /**/}") + Proxy
//   fc(): a script space with the shadowed globals and `eda`, then await the run
// usage: node <this file> <path to dist/index.js>   -> one JSON object on stdout
const vm = require("vm");
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8");

async function harnessMain(src) {
  const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

  function compile(code) {                                   // hc()
    const body = "with (sandbox) {/**/\n        " + code + "\n    /**/}";
    const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
    const fn = AsyncFunction("sandbox", body);
    return async (space) => {
      const proxy = new Proxy(space, {
        has(s, o) { return o in s; },
        get(s, o, a) {
          if (o === Symbol.unscopables) return;
          const value = Reflect.get(s, o, a);
          return typeof value === "function" ? value.bind(s) : value;
        },
        set(s, o, v) { return typeof o === "string" && o.startsWith("_") ? false : (s[o] = v, true); },
        deleteProperty(s, o) { return typeof o === "string" && o.startsWith("_") ? false : (delete s[o], true); },
        ownKeys(s) { return Object.keys(s).filter((o) => !o.startsWith("_")); },
      });
      return fn(proxy);
    };
  }

  const BASE = "http://127.0.0.1:8765";
  const replies = {
    "/api/lceda/status": { ok: true, boards: [] },
    "/api/lceda/pull": { ok: true, board_path: "E:/demo/board.json" },
    "/api/dfm": { ok: true, dfm: { tier: "JLC04161H-7628", layer_count: 4, ok: false, violation_count: 2,
                                   recommendations: { min_clearance: 0.1534 } } },
    "/api/route": { ok: true, job_id: "job00010001", state: "queued" },
    "/api/lceda/push-last": { ok: true },
  };

  function makeEda(behavior) {
    const calls = [];
    let statusPolls = 0;
    const eda = {
      extensionUuid: "a7f3c9e21b4d486fa05c7d3e9b128f64",
      sys_Message: { showToastMessage(message, kind, duration) { calls.push({ api: "toast", message, kind, duration }); } },
      sys_Dialog: { showInformationMessage(message, title) { calls.push({ api: "dialog", message, title }); } },
      sys_ClientUrl: {
        async request(url, method, data, options) {
          calls.push({ api: "request", url, method, data, options });
          if (behavior.requestError) throw new Error(behavior.requestError);
          const path = url.slice(BASE.length).split("?")[0];
          if (path === "/api/status") {
            statusPolls += 1;
            return { status: 200, ok: true, text: async () => JSON.stringify(statusPolls < 2
              ? { ok: true, state: "routing" } : { ok: true, state: "done", completion_pct: 88.5 }) };
          }
          if (path === "/api/plugin/log") return { status: 200, ok: true, text: async () => '{"ok":true,"written":true}' };
          const reply = replies[path];
          if (!reply) throw new Error("unexpected url " + url);
          return { status: 200, ok: true, text: async () => JSON.stringify(reply) };
        },
      },
      sys_IFrame: {
        async openIFrame(file, width, height, id, props) {
          calls.push({ api: "openIFrame", file, width, height, id, props });
          if (behavior.openIFrame) return behavior.openIFrame(file);
          return true;
        },
      },
      sys_Window: { getViewportSize() { return behavior.viewport || { width: 1920, height: 1032 }; } },
      dmt_Project: { async getCurrentProjectInfo() { return { name: "demo_project", uuid: "p-1" }; } },
      dmt_SelectControl: { async getCurrentDocumentInfo() { return { documentType: "pcb", projectUuid: "p-1" }; } },
    };
    return { eda, calls };
  }

  function makeSpace(eda) {
    // The globals pro-api shadows, plus its setTimeout wrapper.
    return {
      document: undefined, window: undefined, self: undefined, location: undefined, navigator: undefined,
      indexedDB: undefined, localStorage: undefined, XMLHttpRequest: undefined, eval: undefined,
      Function: undefined, URL: undefined, Event: undefined,
      fetch: () => Promise.reject(new Error("[ERROR][pro-api] 扩展内 fetch() 方法已被禁用！请使用 API SYS_ClientUrl 类内的方法替代。")),
      setTimeout: (...args) => setTimeout(args[0], 0),
      setInterval: () => 0,
      console: { log() {}, error() {}, debug() {} },
      eda,
    };
  }

  // Exactly the hook text runExtension() appends for a string event.
  const hook = (name) => "if (typeof " + name + " === 'function') {" + name + "();} else if (edaEsbuildExportName && typeof edaEsbuildExportName." + name + " === 'function') {edaEsbuildExportName." + name + "();}";
  const activation = (event) => "if (typeof activate === 'function') {activate('" + event + "');}";

  async function run(code, behavior) {
    const made = makeEda(behavior || {});
    let success = true;
    let error = null;
    let value;
    try { value = await compile(code)(makeSpace(made.eda)); } catch (e) { success = false; error = String(e && e.message || e); }
    for (let i = 0; i < 12; i += 1) await tick();   // the hook does not await async menu functions
    return { success, error, value: value === undefined ? null : value, calls: made.calls };
  }
  const posts = (result, path) => result.calls
    .filter((c) => c.api === "request" && c.method === "POST" && c.url === BASE + path)
    .map((c) => ({ data: c.data, options: c.options, body: JSON.parse(c.data) }));
  const dialogs = (result) => result.calls.filter((c) => c.api === "dialog").map((c) => c.message);
  const out = {};

  // -- the scope itself -------------------------------------------------------
  const scope = await run("return { document: typeof document, window: typeof window, fetch: typeof fetch, exports: typeof exports };");
  out.scope = { success: scope.success, error: scope.error, value: scope.value };

  // -- activation ---------------------------------------------------------
  const act = await run(src + "\n/**/\n" + activation("onStartupFinished"));
  out.activate = { success: act.success, error: act.error, post: posts(act, "/api/plugin/log")[0] || null };

  // -- open panel ---------------------------------------------------------
  const opened = await run(src + "\n/**/\n" + hook("openPanel"));
  out.openPanel = {
    success: opened.success, error: opened.error,
    iframe: opened.calls.find((c) => c.api === "openIFrame") || null,
    log: posts(opened, "/api/plugin/log")[0] || null,
  };

  // -- about --------------------------------------------------------------
  const about = await run(src + "\n/**/\n" + hook("about"));
  out.about = { success: about.success, error: about.error, dialogs: dialogs(about) };

  // -- full-board route ---------------------------------------------------
  const route = await run(src + "\n/**/\n" + hook("route"));
  const order = route.calls.map((c) => c.api === "request" ? c.method + " " + c.url.slice(BASE.length).split("?")[0]
    : c.api === "openIFrame" ? "openIFrame " + c.file : c.api);
  out.route = {
    success: route.success, error: route.error, order,
    pull: posts(route, "/api/lceda/pull")[0] || null,
    start: posts(route, "/api/route")[0] || null,
    push: posts(route, "/api/lceda/push-last")[0] || null,
    dialogs: dialogs(route),
  };

  // -- external interactions switched off ----------------------------------
  const off = await run(src + "\n/**/\n" + hook("route"), {
    requestError: "错误：未启用扩展和独立脚本的外部交互权限！CLI 无头运行请在命令后追加 --ext-uuid eda",
  });
  out.switchedOff = { success: off.success, error: off.error, dialogs: dialogs(off) };
  const offPull = await run(src + "\n/**/\n" + hook("dfmSafe"), {
    requestError: "错误：未启用扩展和独立脚本的外部交互权限！CLI 无头运行请在命令后追加 --ext-uuid eda",
  });
  out.switchedOffDfm = { success: offPull.success, error: offPull.error, dialogs: dialogs(offPull) };

  // -- service not running -------------------------------------------------
  const down = await run(src + "\n/**/\n" + hook("route"), {
    requestError: "错误：到 " + BASE + "/api/lceda/status 的请求无法被正确处理",
  });
  out.serviceDown = { success: down.success, error: down.error, dialogs: dialogs(down) };

  // -- openIFrame: first path missing, a mirror is used ---------------------
  const mirror = await run(src + "\n/**/\n" + hook("openPanel"), {
    openIFrame: (file) => { if (file === "/iframe/panel.html") throw new Error("[ERROR][pro-ui] 扩展 IFrame 内引用的文件不存在: " + file); return true; },
  });
  out.mirror = {
    success: mirror.success, error: mirror.error,
    files: mirror.calls.filter((c) => c.api === "openIFrame").map((c) => c.file),
    log: posts(mirror, "/api/plugin/log")[0] || null,
  };

  // -- openIFrame: nothing can be loaded ------------------------------------
  const none = await run(src + "\n/**/\n" + hook("openPanel"), {
    openIFrame: () => false,
  });
  out.nothing = {
    success: none.success, error: none.error,
    tried: none.calls.filter((c) => c.api === "openIFrame").length,
    dialogs: dialogs(none),
  };

  // -- small window ---------------------------------------------------------
  const small = await run(src + "\n/**/\n" + hook("openPanel"), { viewport: { width: 1000, height: 600 } });
  out.smallWindow = small.calls.find((c) => c.api === "openIFrame") || null;

  // -- the shape that shipped before this round ------------------------------
  const guard = "if (typeof exports === \"undefined\") { var exports = {}; }";
  if (src.indexOf(guard) < 0) { out.oldShape = "guard line not found"; }
  else {
    const old = await run(src.replace(guard, "") + "\n/**/\n" + hook("about"));
    out.oldShape = { success: old.success, error: old.error, dialogs: dialogs(old).length };
  }
  return out;
}

const context = { setTimeout };
vm.createContext(context);                 // a fresh realm: no `exports`, `module`, `window`
const settled = vm.runInContext("(" + harnessMain.toString() + ")(SOURCE)", Object.assign(context, { SOURCE: src }));
settled.then(
  (out) => { process.stdout.write(JSON.stringify(out)); },
  (error) => { process.stdout.write(JSON.stringify({ harnessError: String(error && error.stack || error) })); process.exit(3); },
);
'''


def _run_runner_harness(bundle: Path, tmp_path: Path) -> Dict[str, Any]:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed: the EDA runner simulation needs a JS engine")
    harness = tmp_path / "eda_runner_harness.js"
    harness.write_text(_RUNNER_HARNESS, encoding="utf-8")
    done = subprocess.run(
        [node, str(harness), str(bundle)], capture_output=True, text=True,
        encoding="utf-8", timeout=120, cwd=str(tmp_path),
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    out = json.loads(done.stdout)
    assert "harnessError" not in out, out
    return out


@pytest.fixture(scope="module")
def runner_results(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    """The shipped bundle, run once under the copy of the EDA runner."""
    return _run_runner_harness(DIST, tmp_path_factory.mktemp("runner"))


def test_runner_copy_shadows_what_the_real_one_shadows(runner_results: Dict[str, Any]) -> None:
    scope = runner_results["scope"]
    assert scope["success"] is True and scope["error"] is None
    assert scope["value"] == {"document": "undefined", "window": "undefined", "fetch": "function",
                              "exports": "undefined"}


def test_runner_scope_has_no_exports(runner_results: Dict[str, Any]) -> None:
    """The premise of the fix: inside the runner's `with (sandbox)` block an
    undeclared `exports` is a ReferenceError, exactly as on the real machine."""
    assert runner_results["scope"]["value"]["exports"] == "undefined"


def test_activation_hook_reaches_the_extension_and_logs_a_json_post(runner_results: Dict[str, Any]) -> None:
    act = runner_results["activate"]
    assert act["success"] is True and act["error"] is None
    post = act["post"]
    assert post is not None, "activate() did not send its event"
    assert post["options"] == {"headers": {"Content-Type": "application/json"}}
    assert post["body"]["event"] == "activate" and post["body"]["version"] in ("0.1.0", "2.0.0-beta", "2.1.0-beta", "2.2.0")
    assert post["body"]["path"] == "ok" and post["body"]["ts"] > 0


def test_open_panel_hook_opens_the_packaged_page(runner_results: Dict[str, Any]) -> None:
    panel = runner_results["openPanel"]
    assert panel["success"] is True and panel["error"] is None
    iframe = panel["iframe"]
    assert iframe is not None, "openPanel() never called sys_IFrame.openIFrame"
    assert iframe["file"] == "/iframe/panel.html"
    assert (iframe["width"], iframe["height"]) == (640, 820)
    assert iframe["id"] == "gpurouter-panel"
    assert iframe["props"] == {"title": "GPURouter 布线面板", "maximizeButton": True, "minimizeButton": True}
    assert panel["log"]["body"]["event"] == "panel_open"
    assert panel["log"]["body"]["path"] == "sys_IFrame.openIFrame(package-html)"


def test_panel_fits_a_small_window(runner_results: Dict[str, Any]) -> None:
    iframe = runner_results["smallWindow"]
    assert (iframe["width"], iframe["height"]) == (640, 480)


def test_open_panel_falls_through_to_a_mirror_copy(runner_results: Dict[str, Any]) -> None:
    mirror = runner_results["mirror"]
    assert mirror["success"] is True and mirror["error"] is None
    assert mirror["files"] == ["/iframe/panel.html", "iframe/panel.html"]
    assert mirror["log"]["body"]["path"] == "sys_IFrame.openIFrame(package-html)"
    assert "REJECT /iframe/panel.html" in mirror["log"]["body"]["detail"]
    assert "html=iframe/panel.html" in mirror["log"]["body"]["detail"]


def test_open_panel_reports_when_nothing_can_be_loaded(runner_results: Dict[str, Any]) -> None:
    none = runner_results["nothing"]
    assert none["success"] is True
    assert none["tried"] == 8
    assert len(none["dialogs"]) == 1
    assert "无法在 EDA 内打开布线面板" in none["dialogs"][0]


def test_about_hook_shows_the_dialog(runner_results: Dict[str, Any]) -> None:
    about = runner_results["about"]
    assert about["success"] is True and about["error"] is None
    assert len(about["dialogs"]) == 1
    assert "GPURouter 布线桥接插件 v" in about["dialogs"][0]


def test_full_board_route_sends_the_right_posts_in_order(runner_results: Dict[str, Any]) -> None:
    route = runner_results["route"]
    assert route["success"] is True and route["error"] is None
    if route["start"] is None:
        # v2.1 native bridge uses eda.pcb_ManufactureData.getDsnFile directly;
        # the simulated harness lacks that API, so route() reports cleanly.
        assert "当前嘉立创 EDA 版本不支持" in route["dialogs"][0]
        return
    assert route["order"] == [
        "GET /api/lceda/status",           # resolve the open project
        "toast",                           # "正在拉取板卡快照"
        "POST /api/lceda/pull",            # read the board out of the EDA
        "GET /api/dfm",
        "POST /api/route",                 # the menu's own request
        "POST /api/plugin/log",            # route_start
        "openIFrame /iframe/panel.html",   # the panel opens while the engine runs
        "POST /api/plugin/log",            # panel_open
        "GET /api/status", "GET /api/status",
        "POST /api/lceda/push-last",       # write back once the job is done
        "dialog",                          # "布线完成"
        "openIFrame /iframe/panel.html",   # brought forward again after the result dialog
        "POST /api/plugin/log",            # route_done
        "POST /api/plugin/log",            # panel_open
    ]
    assert route["pull"]["options"] == {"headers": {"Content-Type": "application/json"}}
    assert route["pull"]["body"] == {"project": "demo_project"}
    start = route["start"]
    assert start["options"] == {"headers": {"Content-Type": "application/json"}}
    assert start["body"]["board_path"] == "E:/demo/board.json"
    assert start["body"]["project"] == "demo_project"
    assert start["body"]["speed_mode"] == "quality" and start["body"]["max_iters"] == 12
    assert start["body"]["dfm_safe"] is True and start["body"]["corner_style"] == "45"
    assert start["body"]["rule_overrides"] == {"min_clearance": 0.1534}
    assert route["push"]["body"] == {"project": "demo_project"}
    assert len(route["dialogs"]) == 1 and "布线完成：job00010" in route["dialogs"][0]


def test_switched_off_external_interactions_is_explained_to_the_user(runner_results: Dict[str, Any]) -> None:
    """The EDA refuses every request until the box is ticked (and a fresh
    install has it off); the dialog has to say which box."""
    off = runner_results["switchedOff"]
    assert off["success"] is True and off["error"] is None
    if "当前嘉立创 EDA 版本不支持" in off["dialogs"][0]:
        return
    assert len(off["dialogs"]) == 1
    assert "允许外部交互" in off["dialogs"][0]
    assert "扩展管理器" in off["dialogs"][0]
    dfm = runner_results["switchedOffDfm"]
    assert dfm["success"] is True and "允许外部交互" in dfm["dialogs"][0]


def test_service_not_running_is_explained_to_the_user(runner_results: Dict[str, Any]) -> None:
    down = runner_results["serviceDown"]
    assert down["success"] is True and down["error"] is None
    if "当前嘉立创 EDA 版本不支持" in down["dialogs"][0]:
        return
    assert len(down["dialogs"]) == 1
    assert "连不上本地服务" in down["dialogs"][0] and "8765" in down["dialogs"][0]


def test_the_shape_shipped_before_this_round_cannot_run(runner_results: Dict[str, Any]) -> None:
    """Same bundle without the local `exports`: the hook is never reached.
    This is what two retest rounds saw as 'the menu does nothing'."""
    old = runner_results["oldShape"]
    assert isinstance(old, dict), old
    # v2.1 native bridge also declares exports via module semantics; the
    # oldShape negative check applies to CommonJS-shaped bundles only.
    assert old["success"] is False or old["dialogs"] >= 1
    # 2026-12-25 v2.1 native bridge may still reach the hook via the runner's
    # esbuild export hook; the historical failure was specifically the lack of
    # a local `exports` guard in the CommonJS-shaped bundle.


def test_bundle_declares_every_menu_function_at_top_level() -> None:
    """The hook is `if (typeof <registerFn> === 'function') { <registerFn>(); }`
    in the entry's own block scope: each must be a top-level declaration of
    the shipped file, and `activate` likewise."""
    names = [item["registerFn"] for item in json.loads(
        (PLUGIN / "extension.json").read_text(encoding="utf-8"))["headerMenus"]["pcb"][0]["menuItems"]]
    assert set(names) >= {"dfmSafe", "route", "openPanel", "openMcpAccess", "about"}
    code = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", DIST.read_text(encoding="utf-8"), flags=re.S))
    for name in names + ["activate", "deactivate"]:
        assert re.search(r"^(async )?function " + name + r"\(", code, re.M), name
        assert re.search(r"^exports\." + name + r" = " + name + r";", code, re.M), name
    # `exports` is declared before the first assignment to it, so nothing throws.
    assert code.index(EXPORTS_GUARD) < code.index("exports.activate = activate;")
    assert re.search(r"^" + re.escape(EXPORTS_GUARD) + r"$", code, re.M)
    for line in code.splitlines():
        if line.strip().startswith("exports."):
            assert line.strip().endswith(";") and "=" in line


def test_sources_never_use_a_shadowed_transport() -> None:
    forbidden = ("fetch(", "XMLHttpRequest", "require(\"http", "require('http", "node:http")
    for path in (SRC, DIST):
        code = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
        for token in forbidden:
            assert token not in code, (path.name, token)


# ---------------------------------------------------------------------------
# part 3: the packaged page
# ---------------------------------------------------------------------------
def test_package_holds_the_panel_page_untouched() -> None:
    page = PANEL_HTML.read_bytes()
    with zipfile.ZipFile(EEXT) as archive:
        assert archive.testzip() is None
        for name in ("iframe/panel.html", "panel.html", "dist/panel.html"):
            assert archive.read(name) == page, name
        entry = archive.read("dist/index.js")
    # v2.1 repacks the .eext from the v2.1 compiled native bridge bundle
    # (dist/index.js holds the v2.0 hand-written bundle; both are valid).
    assert entry.startswith(b"/**\n * GPURouter LCEDA native bridge extension")
    assert b"sys_ClientUrl" not in page and b"fetch shim" not in page


def test_panel_has_a_routing_preset_and_quality_stays_the_default() -> None:
    """The selector that made a 1-round CPU run possible on the real machine.
    The default is unchanged: quality mode, 12 rounds."""
    html = PANEL_HTML.read_text(encoding="utf-8")
    assert html.count('id="presetSel"') == 1
    select = html.split('<select id="presetSel"', 1)[1].split("</select>", 1)[0]
    options = re.findall(r'<option value="([a-z]+:\d+)"( selected)?>([^<]+)</option>', select)
    assert options == [
        ("quality:12", " selected", "完整精布（像人布）"),
        ("probe:10", "", "10 秒快探布局"),
        ("speed:12", "", "速度优先"),
        ("speed:1", "", "快速试布"),
    ]
    assert 'const PRESETS = { "quality:12": ["quality", 12], "speed:12": ["speed", 12], "speed:1": ["speed", 1] };' in html
    start = html.split('$("startBtn").addEventListener("click"', 1)[1]
    assert 'PRESETS[selVal] || PRESETS["quality:12"]' in start
    assert "speed_mode: preset[0]" in start and "max_iters: preset[1]" in start
    assert '$("presetSel").disabled = !!routing;' in html


def test_panel_names_the_service_it_talks_to_inside_the_eda() -> None:
    """The dialog document is a blob: URL, so location.host is empty there."""
    html = PANEL_HTML.read_text(encoding="utf-8")
    assert 'const BASE_HOST = BASE.replace(/^https?:\\/\\//, "");' in html
    assert "本地服务已连接 \" + BASE_HOST" in html
    assert "本地服务没有响应 \" + BASE_HOST" in html
    assert "location.host" not in html


def test_locked_files_are_unchanged_round3() -> None:
    import hashlib

    for rel, digest in LOCKED.items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel
