"""S5-5 · MCP server protocol contract tests (CPU-only, no daemon, no GPU).

Every test drives :func:`gpurouter.mcp_server.handle_request` — the pure
request-in / response-out entry point — so the suite never spawns a stdio
process, never talks to the EasyEDA daemon and never touches a GPU.

What is pinned here:

* protocol handshake shape (``protocolVersion`` / ``capabilities`` / ``serverInfo``)
* the exact tool catalogue advertised by ``tools/list``
* JSON-RPC error codes (``-32601`` method missing, ``-32602`` bad params)
* ``tools/call`` envelope (``content[]`` + ``isError``) for unknown tools
* each tool's payload contract, with the side-effecting layers stubbed
* notification silence and the stdio loop's "protocol JSON only" guarantee
"""
from __future__ import annotations

import io
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter import mcp_server  # noqa: E402
from gpurouter import telemetry as telemetry_module  # noqa: E402
from gpurouter.io import lceda_bridge  # noqa: E402

EXPECTED_TOOLS = {
    "gpurouter_lceda_status",
    "gpurouter_lceda_pull",
    "gpurouter_route",
    "gpurouter_lceda_push",
    "gpurouter_telemetry",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _request(method: str, params=None, request_id=1):
    """Build a JSON-RPC 2.0 request and run it through the pure dispatcher."""
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return mcp_server.handle_request(message)


def _call_tool(name: str, arguments=None):
    """Invoke ``tools/call`` and return ``(payload, is_error)``."""
    response = _request("tools/call", {"name": name, "arguments": arguments or {}})
    assert "result" in response, response
    result = response["result"]
    assert isinstance(result["content"], list) and result["content"]
    block = result["content"][0]
    assert block["type"] == "text"
    return json.loads(block["text"]), bool(result["isError"])


class _FakeSampler:
    """Stand-in for :class:`gpurouter.telemetry.TelemetrySampler`."""

    def __init__(self) -> None:
        self.calls = []

    def sample(self, force: bool = False):
        self.calls.append(bool(force))
        return {
            "ts": 1234.5,
            "cpu": {"total_pct": 12.5, "cores": 20},
            "ram": {"used_pct": 40.0, "process_mb": 100.0, "total_mb": 32000.0},
            "gpu": {"available": True, "util_pct": 30.0, "temp_c": 55.0},
            "vram": {"used_pct": 20.0, "process_mb": 512.0, "total_mb": 8192.0},
        }


# ---------------------------------------------------------------------------
# 1. handshake
# ---------------------------------------------------------------------------
def test_initialize_returns_protocol_and_server_info():
    response = _request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}})

    assert response["jsonrpc"] == "2.0"
    assert response["id"] == 1
    result = response["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["capabilities"] == {"tools": {}}
    assert result["serverInfo"] == {"name": "gpurouter", "version": "1.0.0"}


# ---------------------------------------------------------------------------
# 2. tool catalogue
# ---------------------------------------------------------------------------
def test_tools_list_exposes_exactly_the_five_tools():
    response = _request("tools/list")
    tools = response["result"]["tools"]

    names = [tool["name"] for tool in tools]
    assert len(names) == 5
    assert set(names) == EXPECTED_TOOLS
    for tool in tools:
        assert tool["description"].strip()
        assert tool["inputSchema"]["type"] == "object"
        assert isinstance(tool["inputSchema"]["properties"], dict)


def test_tools_list_declares_required_arguments():
    tools = {tool["name"]: tool for tool in _request("tools/list")["result"]["tools"]}

    assert tools["gpurouter_lceda_pull"]["inputSchema"]["required"] == ["project"]
    assert tools["gpurouter_route"]["inputSchema"]["required"] == ["board_path"]
    assert set(tools["gpurouter_lceda_push"]["inputSchema"]["required"]) == {"project", "ses_path"}
    assert tools["gpurouter_lceda_status"]["inputSchema"]["properties"] == {}
    assert tools["gpurouter_telemetry"]["inputSchema"]["properties"] == {}


# ---------------------------------------------------------------------------
# 3. protocol errors
# ---------------------------------------------------------------------------
def test_unknown_method_returns_method_not_found():
    response = _request("gpurouter/does_not_exist")

    assert response["error"]["code"] == -32601
    assert "gpurouter/does_not_exist" in response["error"]["message"]


def test_tools_call_with_non_object_arguments_is_invalid_params():
    response = _request("tools/call", {"name": "gpurouter_telemetry", "arguments": "nope"})

    assert response["error"]["code"] == -32602


def test_route_without_board_path_is_invalid_params():
    response = _request("tools/call", {"name": "gpurouter_route", "arguments": {}})

    assert response["error"]["code"] == -32602
    assert "board_path" in response["error"]["message"]


def test_non_object_request_is_invalid_request():
    response = mcp_server.handle_request([1, 2, 3])

    assert isinstance(response, list) and response
    assert response[0]["error"]["code"] == -32600


def test_ping_returns_empty_result():
    assert _request("ping")["result"] == {}


# ---------------------------------------------------------------------------
# 4. tools/call envelope
# ---------------------------------------------------------------------------
def test_unknown_tool_returns_is_error_payload():
    payload, is_error = _call_tool("gpurouter_no_such_tool")

    assert is_error is True
    assert payload["ok"] is False
    assert payload["error"].startswith("unknown_tool")
    assert "gpurouter_telemetry" in payload["available"]


# ---------------------------------------------------------------------------
# 5. telemetry
# ---------------------------------------------------------------------------
def test_telemetry_returns_four_dimensions(monkeypatch):
    sampler = _FakeSampler()
    monkeypatch.setattr(telemetry_module, "get_sampler", lambda: sampler)

    payload, is_error = _call_tool("gpurouter_telemetry")

    assert is_error is False
    assert sampler.calls == [True], "telemetry must force a fresh sample"
    for dimension in ("cpu", "ram", "gpu", "vram"):
        assert dimension in payload
        assert isinstance(payload[dimension], dict)
    assert payload["cpu_pct"] == 12.5
    assert payload["gpu_util_pct"] == 30.0
    assert payload["gpu_temp_c"] == 55.0
    assert payload["vram_used_pct"] == 20.0


# ---------------------------------------------------------------------------
# 6. lceda status
# ---------------------------------------------------------------------------
def test_lceda_status_aggregates_daemon_and_boards(monkeypatch):
    monkeypatch.setattr(
        lceda_bridge,
        "health",
        lambda timeout=20.0: {
            "ok": True,
            "daemon": {"port": 60832, "version": "v1.14.0", "status": "ok"},
            "windows": [
                {
                    "windowId": "w1",
                    "projectName": "board_a",
                    "documentType": "pcb",
                    "pageVisibility": "visible",
                }
            ],
        },
    )
    monkeypatch.setattr(
        lceda_bridge,
        "list_boards",
        lambda timeout=20.0: {
            "ok": True,
            "boards": [
                {
                    "projectName": "board_a",
                    "documentUuid": "uuid-a",
                    "windowId": "w1",
                    "visibility": "visible",
                }
            ],
        },
    )

    payload, is_error = _call_tool("gpurouter_lceda_status")

    assert is_error is False
    assert payload["ok"] is True
    assert payload["connected"] is True
    assert payload["daemon"]["port"] == 60832
    assert payload["board_count"] == 1
    assert payload["boards"][0]["projectName"] == "board_a"
    assert payload["boards"][0]["documentUuid"] == "uuid-a"
    assert payload["windows"][0]["documentType"] == "pcb"


def test_lceda_status_reports_disconnected_daemon(monkeypatch):
    monkeypatch.setattr(
        lceda_bridge, "health", lambda timeout=20.0: {"ok": False, "error": "daemon_not_found: status='none'"}
    )
    monkeypatch.setattr(
        lceda_bridge, "list_boards", lambda timeout=20.0: {"ok": False, "error": "daemon_not_found: status='none'"}
    )

    payload, is_error = _call_tool("gpurouter_lceda_status")

    assert is_error is True
    assert payload["ok"] is False
    assert "daemon_not_found" in payload["error"]
    assert payload["boards"] == []


# ---------------------------------------------------------------------------
# 7. push pipeline order
# ---------------------------------------------------------------------------
def test_lceda_push_runs_rip_up_import_pour_drc_in_order(monkeypatch, tmp_path):
    ses_path = tmp_path / "board.ses"
    ses_path.write_text("(session (base_design board))", encoding="utf-8")

    calls = []

    def _recorder(name, result):
        def _fake(*args, **kwargs):
            calls.append(name)
            return dict(result)

        return _fake

    monkeypatch.setattr(lceda_bridge, "rip_up", _recorder("rip_up", {"ok": True, "stdout": "ripped 42"}))
    monkeypatch.setattr(lceda_bridge, "import_ses", _recorder("import_ses", {"ok": True, "stdout": "imported"}))
    monkeypatch.setattr(
        lceda_bridge, "pour_rebuild", _recorder("pour_rebuild", {"ok": True, "rebuilt": 2, "stdout": "2 pours"})
    )
    monkeypatch.setattr(
        lceda_bridge,
        "run_drc",
        _recorder(
            "run_drc",
            {
                "ok": True,
                "passed": True,
                "total": 0,
                "counts": {},
                "violations": [],
                "raw_path": None,
            },
        ),
    )

    payload, is_error = _call_tool(
        "gpurouter_lceda_push", {"project": "board_a", "ses_path": str(ses_path)}
    )

    assert calls == ["rip_up", "import_ses", "pour_rebuild", "run_drc"]
    assert [step["step"] for step in payload["steps"]] == calls
    assert is_error is False
    assert payload["ok"] is True
    assert payload["drc"]["passed"] is True
    assert payload["drc"]["total"] == 0
    assert payload["steps"][2]["rebuilt"] == 2


def test_lceda_push_reports_missing_ses_before_touching_the_board(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(lceda_bridge, "rip_up", lambda *a, **k: calls.append("rip_up") or {"ok": True})

    payload, is_error = _call_tool(
        "gpurouter_lceda_push", {"project": "board_a", "ses_path": str(tmp_path / "absent.ses")}
    )

    assert is_error is True
    assert payload["error"].startswith("ses_not_found")
    assert calls == [], "a missing .ses must never rip up the live board"


def test_lceda_push_surfaces_failed_step(monkeypatch, tmp_path):
    ses_path = tmp_path / "board.ses"
    ses_path.write_text("(session)", encoding="utf-8")

    monkeypatch.setattr(lceda_bridge, "rip_up", lambda *a, **k: {"ok": True, "stdout": ""})
    monkeypatch.setattr(
        lceda_bridge, "import_ses", lambda *a, **k: {"ok": False, "error": "exit_1: import rejected", "stdout": ""}
    )
    monkeypatch.setattr(lceda_bridge, "pour_rebuild", lambda *a, **k: {"ok": True, "rebuilt": None, "stdout": ""})
    monkeypatch.setattr(
        lceda_bridge,
        "run_drc",
        lambda *a, **k: {"ok": True, "passed": False, "total": 3, "counts": {"Clearance Error": 3},
                         "violations": [], "raw_path": None},
    )

    payload, is_error = _call_tool(
        "gpurouter_lceda_push", {"project": "board_a", "ses_path": str(ses_path)}
    )

    assert is_error is True
    assert payload["ok"] is False
    assert payload["error"].startswith("import_ses:")
    # Every step still ran, so the operator sees the whole picture.
    assert [step["step"] for step in payload["steps"]] == [
        "rip_up",
        "import_ses",
        "pour_rebuild",
        "run_drc",
    ]
    assert payload["drc"]["total"] == 3


# ---------------------------------------------------------------------------
# 8. notifications are silent
# ---------------------------------------------------------------------------
def test_initialized_notification_produces_no_response():
    assert mcp_server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert mcp_server.handle_request({"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None
    # A request-shaped message without an id is a notification too.
    assert mcp_server.handle_request({"jsonrpc": "2.0", "method": "tools/list"}) is None


# ---------------------------------------------------------------------------
# pull
# ---------------------------------------------------------------------------
def test_lceda_pull_reports_snapshot_and_counts(monkeypatch, tmp_path):
    snapshot = tmp_path / "board_a.json"
    snapshot.write_text("{}", encoding="utf-8")

    def _fake_dump(project, out_path, include_copper=True, timeout=600.0):
        return {"ok": True, "path": out_path, "bytes": 4096, "elapsed_sec": 1.5}

    class _FakeBoard:
        name = "board_a"

        def summary_dict(self):
            return {
                "pads_total": 141,
                "nets_routable": 25,
                "connections": 97,
                "size_mil": (2683.43, 2207.86),
                "layers": ["TopLayer", "BottomLayer"],
            }

    monkeypatch.setattr(lceda_bridge, "dump_board", _fake_dump)
    monkeypatch.setattr("gpurouter.io.load_easyeda_json", lambda path, **kwargs: _FakeBoard())

    payload, is_error = _call_tool("gpurouter_lceda_pull", {"project": "board_a"})

    assert is_error is False
    assert payload["ok"] is True
    assert payload["bytes"] == 4096
    assert payload["pads"] == 141
    assert payload["nets"] == 25
    assert payload["connections"] == 97
    assert payload["path"].endswith(".json")
    assert os.path.basename(payload["path"]).startswith("board_a")


def test_lceda_pull_propagates_dump_failure(monkeypatch):
    monkeypatch.setattr(
        lceda_bridge,
        "dump_board",
        lambda *a, **k: {"ok": False, "error": "timeout: pcb dump did not finish within 600.0s"},
    )

    payload, is_error = _call_tool("gpurouter_lceda_pull", {"project": "board_a"})

    assert is_error is True
    assert payload["ok"] is False
    assert payload["error"].startswith("timeout")


# ---------------------------------------------------------------------------
# route
# ---------------------------------------------------------------------------
def test_route_rejects_missing_board_file():
    payload, is_error = _call_tool("gpurouter_route", {"board_path": "definitely/not/here.json"})

    assert is_error is True
    assert payload["error"].startswith("board_not_found")


def test_route_rejects_bad_pitch(tmp_path):
    board = tmp_path / "board.json"
    board.write_text("{}", encoding="utf-8")

    response = _request("tools/call", {"name": "gpurouter_route", "arguments": {"board_path": str(board), "pitch_mil": 0}})

    assert response["error"]["code"] == -32602


# ---------------------------------------------------------------------------
# stdio transport
# ---------------------------------------------------------------------------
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

    emitted = [line for line in stdout.getvalue().splitlines() if line.strip()]
    # initialize + parse error + tools/list; the notification is silent.
    assert len(emitted) == 3
    decoded = [json.loads(line) for line in emitted]
    assert decoded[0]["id"] == 1
    assert decoded[0]["result"]["serverInfo"]["name"] == "gpurouter"
    assert decoded[1]["error"]["code"] == mcp_server.PARSE_ERROR
    assert decoded[2]["id"] == 2
    assert len(decoded[2]["result"]["tools"]) == 5


def test_serve_loop_stops_on_exit_notification():
    stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "method": "exit"}) + "\n")
    stdout = io.StringIO()

    assert mcp_server.serve(stdin, stdout) == 0
    assert stdout.getvalue() == ""


def test_tool_progress_prints_never_reach_stdout(monkeypatch, capsys):
    """Regression: the routing engine print()s progress; stdout is protocol-only."""

    def _noisy_tool(arguments):
        print("[board iter 01] rerouted= 12 -> conflicts=  3, unrouted=  9")
        return {"ok": True, "value": 1}

    monkeypatch.setitem(mcp_server._TOOL_HANDLERS, "gpurouter_telemetry", _noisy_tool)

    response = _request("tools/call", {"name": "gpurouter_telemetry", "arguments": {}})

    captured = capsys.readouterr()
    assert captured.out == "", "tool chatter must be redirected to stderr"
    payload = json.loads(response["result"]["content"][0]["text"])
    assert payload == {"ok": True, "value": 1}
    assert response["result"]["isError"] is False


def test_serve_loop_survives_broken_pipe():
    class _DeadStream(io.StringIO):
        def flush(self):
            raise OSError(22, "Invalid argument")

    stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n")

    assert mcp_server.serve(stdin, _DeadStream()) == 1


def test_tool_names_constant_matches_handlers():
    assert set(mcp_server.TOOL_NAMES) == EXPECTED_TOOLS
    assert set(mcp_server._TOOL_HANDLERS) == EXPECTED_TOOLS


@pytest.mark.parametrize("name", sorted(EXPECTED_TOOLS))
def test_every_advertised_tool_has_a_handler(name):
    assert name in mcp_server._TOOL_HANDLERS
