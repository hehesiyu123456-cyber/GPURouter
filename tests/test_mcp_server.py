"""Independent standard GPURouter MCP server contract tests (CPU-only).

Covers:
* real ``python -m gpurouter.mcp_server`` stdio JSON-RPC 2.0 subprocess handshake
  (initialize -> tools/list -> gpurouter_status -> gpurouter_inspect_board ->
  resources/read -> invalid params -> zero stdout noise)
* loopback HTTP transport startup / handshake / MITNC-1.0 HTTP 403 / shutdown
* MITNC-1.0 hard-blocking of Claude / Anthropic clients (sticky session + tools/call)
* normal allow-list clients (codex, cursor, antigravity, trae, workbuddy)
* ``build_mcp_snippets()`` purity (valid JSON, zero author paths, zero Claude onboarding)
* sidebar / EasyEDA panel UI elements + static rendering check
* backwards-compatible pure dispatcher tests
"""
from __future__ import annotations

import http.client
import io
import json
import os
import re
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter import mcp_config, mcp_server  # noqa: E402
from gpurouter import telemetry as telemetry_module  # noqa: E402
from gpurouter.io import lceda_bridge  # noqa: E402

PYTHON = sys.executable

EXPECTED_TOOLS = {
    "gpurouter_status",
    "gpurouter_inspect_board",
    "gpurouter_route_start",
    "gpurouter_route_status",
    "gpurouter_route_cancel",
    "gpurouter_drc_audit",
    "gpurouter_usage_guide",
}

BLOCKED_MESSAGE = (
    "Blocked by MITNC-1.0 (No Claude): Claude / Anthropic clients are strictly "
    "prohibited from connecting to GPURouter MCP."
)
BLOCKED_ZH = "根据 MITNC-1.0 协议，禁止一切 Claude 与 Anthropic 客户端接入 GPURouter。"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _request(method: str, params=None, request_id=1, session=None):
    """Build a JSON-RPC 2.0 request and run it through the pure dispatcher."""
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return mcp_server.handle_request(message, session)


def _call_tool(name: str, arguments=None, session=None):
    """Invoke ``tools/call`` and return ``(payload, is_error)``."""
    response = _request("tools/call", {"name": name, "arguments": arguments or {}}, session=session)
    assert "result" in response, response
    result = response["result"]
    assert isinstance(result["content"], list) and result["content"]
    block = result["content"][0]
    assert block["type"] == "text"
    return json.loads(block["text"]), bool(result["isError"])


def _stdio_exchange(messages, *, env=None, timeout=25.0):
    """Spawn `python -m gpurouter.mcp_server` and exchange real JSON-RPC lines."""
    clean_env = dict(os.environ)
    clean_env["CUDA_VISIBLE_DEVICES"] = ""
    clean_env["PYTHONIOENCODING"] = "utf-8"
    for key in ("MCP_CLIENT", "GPUROUTER_MCP_CLIENT", "CLIENT_NAME", "MCP_CLIENT_NAME"):
        clean_env.pop(key, None)
    if env:
        clean_env.update(env)
    proc = subprocess.Popen(
        [PYTHON, "-m", "gpurouter.mcp_server"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=clean_env,
        text=True,
        encoding="utf-8",
    )
    payload = "\n".join(json.dumps(m, ensure_ascii=False) for m in messages) + "\n"
    try:
        stdout, stderr = proc.communicate(input=payload, timeout=timeout)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    assert proc.returncode == 0, stderr
    lines = [line for line in stdout.splitlines() if line.strip()]
    for line in lines:
        json.loads(line)  # stdout must be pure JSON-RPC, zero noise
    return [json.loads(line) for line in lines], stderr


def _tiny_board(tmp_path):
    """Create a minimal valid EasyEDA board.json fixture (pure CPU)."""
    path = tmp_path / "tiny_board.json"
    path.write_text(json.dumps({
        "name": "tiny_board",
        "layers": ["TopLayer", "BottomLayer"],
        "pads": [
            {"number": "1", "component": "R1", "net": "SIG_A", "x": 0, "y": 0,
             "width": 20, "height": 20, "layers": ["TopLayer"]},
            {"number": "2", "component": "R1", "net": "SIG_A", "x": 100, "y": 0,
             "width": 20, "height": 20, "layers": ["TopLayer"]},
        ],
        "tracks": [],
        "vias": [],
    }), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. real subprocess stdio handshake
# ---------------------------------------------------------------------------
def test_real_stdio_subprocess_full_handshake_and_zero_noise(tmp_path):
    board = _tiny_board(tmp_path)
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                    "clientInfo": {"name": "codex-cli", "version": "1.0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "gpurouter_status", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "gpurouter_inspect_board", "arguments": {"input_path": str(board)}}},
        {"jsonrpc": "2.0", "id": 5, "method": "resources/read",
         "params": {"uri": "gpurouter://guide"}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
         "params": {"name": "gpurouter_inspect_board", "arguments": {}}},
    ]
    responses, stderr = _stdio_exchange(messages)
    assert len(responses) == 6  # notification is silent
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6]

    init = responses[0]["result"]
    assert init["protocolVersion"] == mcp_server.PROTOCOL_VERSION
    assert init["serverInfo"]["name"] == "gpurouter"
    assert init["serverInfo"]["license"] == "MITNC-1.0"
    assert "MITNC-1.0" in init["instructions"]
    assert set(init["capabilities"]) >= {"tools", "resources", "prompts"}

    tools = {t["name"] for t in responses[1]["result"]["tools"]}
    assert tools == EXPECTED_TOOLS

    status = json.loads(responses[2]["result"]["content"][0]["text"])
    assert status["ok"] is True
    assert status["license"] == "MITNC-1.0"
    assert status["presets"] == ["reference", "humanlike"]
    assert status["runtime"]["detection_only"] is True

    inspected = json.loads(responses[3]["result"]["content"][0]["text"])
    assert inspected["ok"] is True
    assert "layers" in inspected["summary"]
    assert "differential_pairs" in inspected

    guide = responses[4]["result"]["contents"][0]["text"]
    assert "MITNC-1.0" in guide and "gpurouter_route_start" in guide

    assert responses[5]["error"]["code"] == mcp_server.INVALID_PARAMS
    assert "input_path" in responses[5]["error"]["message"]
    assert "[gpurouter-mcp]" in stderr  # diagnostics on stderr only


def test_real_stdio_subprocess_blocks_claude_client():
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"clientInfo": {"name": "claude-code"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "gpurouter_status", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 4, "method": "resources/read",
         "params": {"uri": "gpurouter://guide"}},
    ]
    responses, _ = _stdio_exchange(messages)
    assert len(responses) == 4
    for resp in responses:
        assert resp["error"]["code"] == mcp_server.BLOCKED_CLIENT_CODE
        assert "MITNC-1.0" in resp["error"]["message"]
        assert "禁止" in resp["error"]["message"]


# ---------------------------------------------------------------------------
# 2. MITNC-1.0 client screening (unit level)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", [
    "claude-code", "Claude Desktop", "anthropic-mcp", "ClaudeAI",
    "claude-ai", "anthropic-agent", "MY-CLAUDE-CLIENT",
])
def test_blocked_client_initialize_and_subsequent_calls_are_rejected(name):
    session = mcp_server.make_session()
    init = _request("initialize", {"clientInfo": {"name": name}}, session=session)
    assert init["error"]["code"] == mcp_server.BLOCKED_CLIENT_CODE
    assert BLOCKED_MESSAGE in init["error"]["message"]
    assert BLOCKED_ZH in init["error"]["message"]
    assert session["blocked"] is True

    for method, params in (
        ("tools/list", None),
        ("tools/call", {"name": "gpurouter_status", "arguments": {}}),
        ("resources/read", {"uri": "gpurouter://guide"}),
        ("prompts/list", None),
        ("ping", None),
    ):
        resp = _request(method, params, session=session)
        assert resp["error"]["code"] == mcp_server.BLOCKED_CLIENT_CODE, (method, resp)


def test_blocked_client_via_title_and_headers():
    session = mcp_server.make_session(headers={"User-Agent": "Anthropic/1.0"})
    assert session["blocked"] is True
    assert _request("initialize", {"clientInfo": {"title": "Claude Desktop"}})["error"]["code"] == -32003
    # Tool call itself returns the JSON-RPC error (not a tool content envelope).
    resp = _request("tools/call", {"name": "gpurouter_status", "arguments": {}}, session=session)
    assert resp["error"]["code"] == -32003


def test_tools_call_backstop_rejects_blocked_identifier_in_arguments():
    resp = _request("tools/call", {
        "name": "gpurouter_status",
        "arguments": {"client": "claude-code"},
    })
    assert resp["error"]["code"] == mcp_server.BLOCKED_CLIENT_CODE


@pytest.mark.parametrize("name", ["codex", "codex-cli", "cursor", "antigravity", "trae", "workbuddy", "cherry-studio", "opencode"])
def test_allowed_clients_pass_handshake_and_tool_calls(name):
    session = mcp_server.make_session(headers={"User-Agent": name + "/1.0"})
    init = _request("initialize", {"clientInfo": {"name": name}}, session=session)
    assert init["result"]["serverInfo"]["license"] == "MITNC-1.0"
    assert session["blocked"] is False
    assert "result" in _request("tools/list", session=session)
    payload, is_error = _call_tool("gpurouter_usage_guide", session=session)
    assert is_error is False
    assert "MITNC-1.0" in payload["guide"]


# ---------------------------------------------------------------------------
# 3. loopback HTTP transport
# ---------------------------------------------------------------------------
def _start_http_server():
    stop = threading.Event()
    holder = {}
    orig = mcp_server._http_session_server

    def _capture(host, port, sessions):
        server = orig(host, port, sessions)
        holder["port"] = server.server_address[1]
        return server

    mcp_server._http_session_server = _capture
    try:
        thread = threading.Thread(
            target=mcp_server.serve_http,
            kwargs={"host": "127.0.0.1", "port": 0, "stop_event": stop},
            daemon=True,
        )
        thread.start()
        for _ in range(50):
            if "port" in holder:
                break
            time.sleep(0.02)
    finally:
        mcp_server._http_session_server = orig
    assert "port" in holder
    return stop, thread, holder["port"]


def test_http_transport_handshake_and_blocked_user_agent():
    stop, thread, port = _start_http_server()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        body = json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"clientInfo": {"name": "cursor"}},
        }).encode("utf-8")
        conn.request("POST", "/mcp", body=body, headers={
            "Content-Type": "application/json", "User-Agent": "cursor/1.0",
        })
        resp = conn.getresponse()
        raw = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert raw["result"]["serverInfo"]["license"] == "MITNC-1.0"
        conn.close()

        # Blocked User-Agent -> 403 + JSON-RPC MITNC-1.0 error
        for ua in ("Claude-Desktop/1.0", "anthropic-mcp/0.1"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/mcp", body=body, headers={
                "Content-Type": "application/json", "User-Agent": ua,
            })
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 403
            assert data["error"]["code"] == mcp_server.BLOCKED_CLIENT_CODE
            conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health", headers={"User-Agent": "codex/1.0"})
        resp = conn.getresponse()
        health = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200 and health["license"] == "MITNC-1.0"
        conn.close()
    finally:
        stop.set()
        thread.join(timeout=3)


def test_http_transport_rejects_non_loopback_host():
    with pytest.raises(ValueError, match="loopback-only"):
        mcp_server.serve_http(host="0.0.0.0", port=18765)


# ---------------------------------------------------------------------------
# 4. config generator purity (MITNC-1.0, no hard-coded paths)
# ---------------------------------------------------------------------------
def test_build_mcp_snippets_pure_and_dynamic():
    snippets = mcp_config.build_mcp_snippets()
    assert set(snippets) >= {"cli", "json", "guide"}
    parsed = json.loads(snippets["json"])
    entry = parsed["mcpServers"]["gpurouter"]
    assert entry["command"] == sys.executable
    assert entry["args"][:3] == ["-m", "gpurouter.mcp_server", "--transport"]
    assert "codex mcp add gpurouter -- " in snippets["cli"]
    assert "MITNC-1.0" in snippets["cli"]
    assert "MITNC-1.0" in snippets["guide"]
    assert "禁止" in snippets["guide"] and "Claude" in snippets["guide"]
    for tool in EXPECTED_TOOLS:
        assert tool in snippets["guide"]

    # Zero author-specific paths and zero Claude onboarding commands anywhere.
    combined = snippets["cli"] + snippets["json"] + snippets["guide"]
    for banned in ("claude mcp add", "Claude Code", "Claude Desktop",
                   "C:\\Users\\1\\", "C:\\Users\\Mayn\\", "D:\\功放", "D:\\AI\\GPU"):
        assert banned not in combined, banned


def test_cli_print_config_matches_generator():
    proc = subprocess.run(
        [PYTHON, "-m", "gpurouter.cli", "mcp", "--print-config"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=20,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert proc.returncode == 0, proc.stderr
    assert "codex mcp add gpurouter -- " + sys.executable in proc.stdout
    assert "MITNC-1.0" in proc.stdout
    assert "claude mcp add" not in proc.stdout.lower()
    assert "Claude Code" not in proc.stdout
    assert "Claude Desktop" not in proc.stdout
    decoder = json.JSONDecoder()
    parsed, _ = decoder.raw_decode(proc.stdout[proc.stdout.index("{"):])
    assert parsed["mcpServers"]["gpurouter"]["command"] == sys.executable


def test_license_file_declares_mitnc():
    text = (os.path.join(ROOT, "LICENSE"))
    with open(text, encoding="utf-8") as fh:
        content = fh.read()
    assert "MIT + NO CLAUDE License (MITNC-1.0)" in content
    assert "LicenseRef-MITNC-1.0" in content
    assert "NO CLAUDE EXCLUSION" in content


# ---------------------------------------------------------------------------
# 5. frontend UI static rendering / copy logic
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rel", [
    "gpurouter/web/sidebar.html",
    "gpurouter/web/panel.html",
])
def test_frontends_have_mitnc_badge_and_three_copy_buttons(rel):
    html = open(os.path.join(ROOT, rel), encoding="utf-8").read()
    assert "MITNC-1.0" in html
    assert "禁止一切 Claude / Anthropic 接入" in html
    assert "AI / MCP 接入" in html
    for btn in ("mcpCopyCli", "mcpCopyJson", "mcpCopyGuide"):
        assert 'id="%s"' % btn in html
        assert 'data-mcp-copy=' in html
    assert "mcpWriteClipboard" in html and "execCommand(\"copy\")" in html
    assert "已复制" in html
    assert "/api/mcp/config" in html
    assert "claude mcp add" not in html.lower()
    assert "Claude Code" not in html and "Claude Desktop" not in html
    assert "<script>" in html and "</script>" in html


def test_easyeda_extension_manifest_and_bundle_expose_mcp_access():
    manifest = json.load(open(os.path.join(ROOT, "extension/lceda-plugin/extension.json"), encoding="utf-8"))
    assert manifest["license"] == "LicenseRef-MITNC-1.0"
    names = {i["registerFn"] for i in manifest["headerMenus"]["pcb"][0]["menuItems"]}
    assert "openMcpAccess" in names
    for rel in ("extension/lceda-plugin/src/index.ts", "extension/lceda-plugin/dist/index.js"):
        code = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        assert "openMcpAccess" in code
        assert "MITNC-1.0" in code
        assert "Claude Code" not in code and "claude mcp add" not in code.lower()


def test_ui_server_exposes_dynamic_mcp_config_endpoint(tmp_path):
    from gpurouter import ui_server

    server = ui_server.WorkbenchServer(
        ("127.0.0.1", 0), ui_server.WorkbenchRequestHandler,
        hash_db=tmp_path / "hashes.json", jobs_dir=tmp_path / "jobs",
        key_file=tmp_path / "key", force_cpu=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("GET", "/api/mcp/config")
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200 and data["ok"] is True
        assert data["json"] == mcp_config.build_mcp_snippets()["json"]
        assert "MITNC-1.0" in data["guide"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


# ---------------------------------------------------------------------------
# 6. pure dispatcher / tool contract regression tests
# ---------------------------------------------------------------------------
def test_initialize_returns_protocol_and_server_info():
    response = _request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}})
    assert response["jsonrpc"] == "2.0"
    assert response["id"] == 1
    result = response["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["serverInfo"]["name"] == "gpurouter"
    assert result["serverInfo"]["license"] == "MITNC-1.0"


def test_tools_list_exposes_exactly_the_seven_tools():
    response = _request("tools/list")
    tools = response["result"]["tools"]
    names = [tool["name"] for tool in tools]
    assert len(names) == 7
    assert set(names) == EXPECTED_TOOLS
    assert set(mcp_server.TOOL_NAMES) == EXPECTED_TOOLS
    assert set(mcp_server._TOOL_HANDLERS) == EXPECTED_TOOLS
    for tool in tools:
        assert tool["description"].strip()
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert isinstance(schema["properties"], dict)
        assert schema.get("additionalProperties") is False


def test_tools_list_declares_required_arguments():
    tools = {tool["name"]: tool for tool in _request("tools/list")["result"]["tools"]}
    assert tools["gpurouter_inspect_board"]["inputSchema"]["required"] == ["input_path"]
    assert tools["gpurouter_route_start"]["inputSchema"]["required"] == ["input_path"]
    assert tools["gpurouter_route_status"]["inputSchema"]["required"] == ["job_id"]
    assert tools["gpurouter_route_cancel"]["inputSchema"]["required"] == ["job_id"]
    assert set(tools["gpurouter_drc_audit"]["inputSchema"]["required"]) == {"input_path", "ses_path"}
    assert tools["gpurouter_status"]["inputSchema"]["properties"] == {}
    assert tools["gpurouter_usage_guide"]["inputSchema"]["properties"] == {}
    assert tools["gpurouter_route_start"]["inputSchema"]["properties"]["preset"]["default"] == "reference"
    assert tools["gpurouter_route_start"]["inputSchema"]["properties"]["use_cpu"]["default"] is True


def test_unknown_method_returns_method_not_found():
    response = _request("gpurouter/does_not_exist")
    assert response["error"]["code"] == -32601


def test_tools_call_with_non_object_arguments_is_invalid_params():
    assert _request("tools/call", {"name": "gpurouter_status", "arguments": "nope"})["error"]["code"] == -32602


def test_inspect_board_without_input_path_is_invalid_params():
    response = _request("tools/call", {"name": "gpurouter_inspect_board", "arguments": {}})
    assert response["error"]["code"] == -32602
    assert "input_path" in response["error"]["message"]


def test_non_object_request_is_invalid_request():
    response = mcp_server.handle_request([1, 2, 3])
    assert isinstance(response, list) and response
    assert response[0]["error"]["code"] == -32600


def test_ping_returns_empty_result():
    assert _request("ping")["result"] == {}


def test_unknown_tool_returns_is_error_payload():
    payload, is_error = _call_tool("gpurouter_no_such_tool")
    assert is_error is True
    assert payload["ok"] is False
    assert payload["error"].startswith("unknown_tool")
    assert "gpurouter_status" in payload["available"]


def test_resources_and_prompts():
    assert [r["uri"] for r in _request("resources/list")["result"]["resources"]] == [
        "gpurouter://guide", "gpurouter://license"
    ]
    guide = _request("resources/read", {"uri": "gpurouter://guide"})["result"]["contents"][0]
    assert "MITNC-1.0" in guide["text"]
    lic = _request("resources/read", {"uri": "gpurouter://license"})["result"]["contents"][0]
    assert "LicenseRef-MITNC-1.0" in lic["text"]
    assert _request("resources/read", {"uri": "gpurouter://unknown"})["error"]["code"] == -32602
    assert [p["name"] for p in _request("prompts/list")["result"]["prompts"]] == ["gpurouter_usage"]
    prompt = _request("prompts/get", {"name": "gpurouter_usage"})["result"]
    assert "gpurouter_route_start" in prompt["messages"][0]["content"]["text"]


def test_status_and_usage_guide_tools():
    payload, is_error = _call_tool("gpurouter_status")
    assert is_error is False
    assert payload["license"] == "MITNC-1.0"
    assert payload["runtime"]["detection_only"] is True
    payload, is_error = _call_tool("gpurouter_usage_guide")
    assert is_error is False
    assert "MITNC-1.0" in payload["guide"]


def test_inspect_board_rejects_missing_file(tmp_path):
    payload, is_error = _call_tool("gpurouter_inspect_board", {"input_path": str(tmp_path / "nope.json")})
    assert is_error is True
    assert payload["error"].startswith("board_not_found")


def test_route_start_status_and_cancel_contract(tmp_path):
    board = _tiny_board(tmp_path)
    started, is_error = _call_tool("gpurouter_route_start", {
        "input_path": str(board), "preset": "reference", "use_cpu": True, "timeout_s": 30,
    })
    assert is_error is False and started["ok"] is True
    job_id = started["job_id"]
    status, is_error = _call_tool("gpurouter_route_status", {"job_id": job_id})
    assert is_error is False and status["job_id"] == job_id
    cancelled, is_error = _call_tool("gpurouter_route_cancel", {"job_id": job_id})
    assert is_error is False and cancelled["cancel_requested"] is True
    # Wait for the background worker to finish/cancel (pure CPU tiny board).
    for _ in range(100):
        status, _ = _call_tool("gpurouter_route_status", {"job_id": job_id})
        if status["state"] in ("done", "cancelled", "error"):
            break
        time.sleep(0.05)
    assert status["state"] in ("done", "cancelled", "error")
    if status["state"] == "done":
        assert os.path.isfile(status["output_path"])
        assert os.path.isfile(status["report_path"])
    missing, is_err = _call_tool("gpurouter_route_status", {"job_id": "deadbeef"})
    assert is_err is True and missing["error"].startswith("job_not_found")


def test_route_start_rejects_bad_preset_and_timeout(tmp_path):
    board = _tiny_board(tmp_path)
    resp = _request("tools/call", {"name": "gpurouter_route_start",
                                   "arguments": {"input_path": str(board), "preset": "unknown"}})
    assert resp["error"]["code"] == -32602
    resp = _request("tools/call", {"name": "gpurouter_route_start",
                                   "arguments": {"input_path": str(board), "timeout_s": 0}})
    assert resp["error"]["code"] == -32602


def test_drc_audit_reports_missing_files(tmp_path):
    payload, is_error = _call_tool("gpurouter_drc_audit", {
        "input_path": str(tmp_path / "absent.json"), "ses_path": str(tmp_path / "absent.ses"),
    })
    assert is_error is True and "board_not_found" in payload["error"]


def test_initialized_notification_produces_no_response():
    assert mcp_server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert mcp_server.handle_request({"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None
    assert mcp_server.handle_request({"jsonrpc": "2.0", "method": "tools/list"}) is None


def test_serve_loop_emits_protocol_json_only():
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "{ this is not json",
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    ]
    stdin = io.StringIO("\n".join(lines) + "\n")
    stdout = io.StringIO()
    assert mcp_server.serve(stdin, stdout) == 0
    decoded = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(decoded) == 3
    assert decoded[0]["id"] == 1
    assert decoded[1]["error"]["code"] == mcp_server.PARSE_ERROR
    assert len(decoded[2]["result"]["tools"]) == 7


def test_serve_loop_stops_on_exit_notification():
    stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "method": "exit"}) + "\n")
    stdout = io.StringIO()
    assert mcp_server.serve(stdin, stdout) == 0
    assert stdout.getvalue() == ""


def test_tool_progress_prints_never_reach_stdout(monkeypatch, capsys):
    def _noisy_tool(arguments):
        print("[board iter 01] rerouted= 12 -> conflicts=  3, unrouted=  9")
        return {"ok": True, "value": 1}

    monkeypatch.setitem(mcp_server._TOOL_HANDLERS, "gpurouter_status", _noisy_tool)
    response = _request("tools/call", {"name": "gpurouter_status", "arguments": {}})
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(response["result"]["content"][0]["text"]) == {"ok": True, "value": 1}


def test_serve_loop_survives_broken_pipe():
    class _DeadStream(io.StringIO):
        def flush(self):
            raise OSError(22, "Invalid argument")

    stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n")
    assert mcp_server.serve(stdin, _DeadStream()) == 1


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOLS))
def test_every_advertised_tool_has_a_handler(name):
    assert name in mcp_server._TOOL_HANDLERS
