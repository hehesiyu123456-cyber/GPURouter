# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""GPURouter Arena MCP server — pure-CPU AI-algorithm SDK tools (JSON-RPC 2.0).

License: MITNC-1.0 (MIT + NO CLAUDE License, ``LicenseRef-MITNC-1.0``).
NO CLAUDE: Claude / Anthropic clients are prohibited and are hard-blocked at
the protocol layer (handshake and every tool-call entry point).

This is an independent MCP service (stdio or loopback HTTP) that wraps the
open-framework AI-algorithm SDK surface in five pure-CPU tools:

``inspect_board_snapshot``   BoardSnapshot IR (field-group trimming / exclude_rings)
``query_board_oracle``       BoardOracle read-only queries (4 fixed methods)
``get_drc_report``           structured ExactDRC JSON report
``run_arena_bench``          three-tier arena bench scorecard (smoke / fast / full)
``init_arena_algorithm``     `arena init` algorithm scaffold

Wire contract (same as ``gpurouter.mcp_server``): one JSON-RPC 2.0 object per
line on stdin, one single-line JSON response per request on stdout, all
diagnostics on stderr.  ``handle_request`` is pure (dict in, dict out) so the
protocol surface is unit-testable without spawning processes.

Error mapping: every ``ValueError`` raised by a tool handler (bad arguments,
unknown field group, invalid oracle parameters, missing board file, invalid
engine name, ...) becomes JSON-RPC ``-32602`` (invalid params).  A blocked
client identity becomes ``-32003`` (HTTP: 403).

Run it::

    python -m gpurouter.arena_mcp
    python -m gpurouter.cli arena mcp --transport stdio
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional, Sequence, TextIO

from gpurouter import mcp_config
from gpurouter.mcp_server import (
    BLOCKED_CLIENT_CODE,
    BLOCKED_CLIENT_MESSAGE,
    BLOCKED_MARKERS,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    LICENSE_ID,
    LICENSE_NOTICE,
    LICENSE_SPDX,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    PROTOCOL_VERSION,
    _BlockedClient,
    _InvalidParams,
    _blocked_error,
    _check_session_block,
    _contains_blocked_marker,
    _dump,
    _error,
    _jsonable,
    _log,
    _result,
    _stdout_to_stderr,
    is_blocked_client_identity,
    make_session,
)

__all__ = [
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "TOOLS",
    "TOOL_NAMES",
    "RESOURCES",
    "SNAPSHOT_GROUPS",
    "handle_request",
    "make_session",
    "serve",
    "serve_http",
    "main",
]

#: Server identity reported in ``initialize``.
SERVER_NAME = "gpurouter-arena"
SERVER_VERSION = "1.0.0"

#: Human-readable guidance surfaced to the client after ``initialize``.
SERVER_INSTRUCTIONS = (
    "GPURouter Arena MCP — pure-CPU AI-algorithm SDK tools (MITNC-1.0 / NO CLAUDE). "
    "Recommended flow: init_arena_algorithm -> inspect_board_snapshot -> "
    "query_board_oracle -> run_arena_bench -> get_drc_report. "
    "All payloads are flat JSON in mil units; invalid arguments return JSON-RPC -32602. "
    "Blocked by MITNC-1.0 (No Claude): Claude / Anthropic clients are prohibited."
)

#: Field groups selectable through ``inspect_board_snapshot.groups``.
SNAPSHOT_GROUPS: Dict[str, Sequence[str]] = {
    "core": ("schema", "units", "name", "source_path", "source_format",
             "num_layers", "width_mil", "height_mil", "bbox"),
    "outline": ("outline_rings",),
    "layers": ("layers",),
    "rules": ("rules",),
    "pads": ("pads",),
    "tracks": ("tracks",),
    "vias": ("vias",),
    "keepouts": ("keepouts",),
    "pours": ("pours",),
    "nets": ("nets",),
    "net_rules": ("net_rules",),
    "diff_pairs": ("diff_pairs",),
    "ratsnest": ("ratsnest",),
    "summary": ("summary",),
}

#: Default group selection (everything).
DEFAULT_GROUPS: List[str] = list(SNAPSHOT_GROUPS)

#: Keys removed by ``exclude_rings=true`` (exact polygon outlines).
_RING_KEYS = ("shape_rings", "outline_rings")

#: Oracle methods exposed through ``query_board_oracle``.
ORACLE_METHODS = (
    "get_net_rules",
    "query_obstacles",
    "check_segment_clearance",
    "check_via_clearance",
)

#: Bench tiers accepted by ``run_arena_bench``.
BENCH_TIERS = ("smoke", "fast", "full")


# ---------------------------------------------------------------------------
# tool catalogue (``tools/list``)
# ---------------------------------------------------------------------------
TOOLS: List[Dict[str, Any]] = [
    {
        "name": "inspect_board_snapshot",
        "description": (
            "Load a .json (EasyEDA) or .dsn (Specctra) board and return the read-only "
            "BoardSnapshot IR as flat JSON (mil units). Optional `groups` trims the "
            "payload to the requested field groups; `exclude_rings` drops exact "
            "polygon outlines (shape_rings / outline_rings)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {
                    "type": "string",
                    "description": "Absolute or relative path to a .json / .dsn board file.",
                },
                "groups": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(SNAPSHOT_GROUPS)},
                    "description": "Field groups to include (default: all). 'core' is always included.",
                },
                "exclude_rings": {
                    "type": "boolean",
                    "default": False,
                    "description": "Drop exact polygon outlines to shrink the payload.",
                },
            },
            "required": ["input_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "query_board_oracle",
        "description": (
            "Run one read-only BoardOracle query against a board: get_net_rules, "
            "query_obstacles, check_segment_clearance or check_via_clearance. "
            "Every result is flat JSON in mil units; invalid parameters return -32602."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {
                    "type": "string",
                    "description": "Path to a .json / .dsn board file.",
                },
                "method": {
                    "type": "string",
                    "enum": list(ORACLE_METHODS),
                    "description": "BoardOracle method to call.",
                },
                "arguments": {
                    "type": "object",
                    "description": (
                        "Method arguments: get_net_rules{net}; "
                        "query_obstacles{bbox:[x0,y0,x1,y1],layer,exclude_net?}; "
                        "check_segment_clearance{net,layer,p0,p1,width}; "
                        "check_via_clearance{net,x,y,drill,pad}."
                    ),
                },
            },
            "required": ["input_path", "method"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_drc_report",
        "description": (
            "Run the frozen ExactDRC referee once and return the structured JSON "
            "report (violations with pos / layer / nets / actual vs required mil, "
            "per-net hotspots, same_net_semantics). Optionally audit a routed .ses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Board .json / .dsn path."},
                "ses_path": {
                    "type": "string",
                    "description": "Optional routed .ses to audit against the board.",
                },
                "include_fixed": {
                    "type": "boolean",
                    "description": "Audit fixed copper too (default: true without ses_path, false with it).",
                },
                "include_same_footprint": {
                    "type": "boolean",
                    "default": False,
                    "description": "Include same-footprint clearance pairs.",
                },
                "top_hotspots": {
                    "type": ["integer", "null"],
                    "default": 10,
                    "description": "Max hotspot entries (null = all, 0 = none).",
                },
            },
            "required": ["input_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_arena_bench",
        "description": (
            "Run the deterministic three-tier arena bench for one registered engine "
            "and return the JSON scorecard (smoke = built-in synthetic micro suite, "
            "fast = single public board, full = all public boards). Always pure CPU."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "engine_id": {"type": "string", "description": "Engine id to score."},
                "tier": {
                    "type": "string",
                    "enum": list(BENCH_TIERS),
                    "default": "smoke",
                    "description": "Bench tier: smoke / fast / full.",
                },
                "suite": {
                    "type": "string",
                    "enum": list(BENCH_TIERS),
                    "description": "Alias of `tier`.",
                },
                "baseline_id": {
                    "type": "string",
                    "default": "gpurouter-default",
                    "description": "Baseline engine id.",
                },
                "max_iters": {
                    "type": "integer",
                    "description": "Optional round budget override (default smoke=2, fast/full=6).",
                },
                "pitch_mil": {
                    "type": "number",
                    "default": 10.0,
                    "description": "Routing grid pitch in mil.",
                },
            },
            "required": ["engine_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "init_arena_algorithm",
        "description": (
            "Write a ready-to-run external algorithm scaffold (engine.py + README.md) "
            "into a directory. The template consumes BoardSnapshot / BoardOracle and "
            "passes `run_arena_bench` tier smoke out of the box."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "dir": {"type": "string", "description": "Target directory for the scaffold."},
                "name": {
                    "type": "string",
                    "description": "Engine id (default: derived from the directory name).",
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": "Overwrite existing scaffold files.",
                },
            },
            "required": ["dir"],
            "additionalProperties": False,
        },
    },
]

#: Fast lookup of advertised tool names.
TOOL_NAMES: List[str] = [tool["name"] for tool in TOOLS]

#: Schema documents and llms.txt exposed as MCP resources.
RESOURCES: List[Dict[str, Any]] = [
    {
        "uri": "gpurouter://schemas/%s" % (name,),
        "name": "JSON Schema %s" % (name,),
        "description": "Machine-readable JSON Schema document (Draft 2020-12).",
        "mimeType": "application/schema+json; charset=utf-8",
    }
    for name in (
        "board_snapshot.schema.json",
        "drc_report.schema.json",
        "scorecard.schema.json",
        "algorithm_contract.schema.json",
    )
] + [
    {
        "uri": "gpurouter://llms.txt",
        "name": "GPURouter AI Algorithm SDK llms.txt",
        "description": "Machine-readable entry point for the AI algorithm SDK (MITNC-1.0).",
        "mimeType": "text/plain; charset=utf-8",
    }
]


# ---------------------------------------------------------------------------
# argument helpers (every failure is a ValueError -> JSON-RPC -32602)
# ---------------------------------------------------------------------------
def _require_str(arguments: Dict[str, Any], key: str, allow_empty: bool = False) -> str:
    value = arguments.get(key)
    if value is None:
        raise ValueError("missing required argument: %s" % (key,))
    if not isinstance(value, str):
        raise ValueError("argument %r must be a string" % (key,))
    text = value if allow_empty else value.strip()
    if not allow_empty and not text:
        raise ValueError("argument %r must be a non-empty string" % (key,))
    return text


def _optional_bool(arguments: Dict[str, Any], key: str, default: bool) -> bool:
    value = arguments.get(key, default)
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
        raise ValueError("argument %r must be a boolean" % (key,))
    if isinstance(value, (int, float)):
        return bool(value)
    raise ValueError("argument %r must be a boolean" % (key,))


def _optional_int(arguments: Dict[str, Any], key: str, default: Optional[int]) -> Optional[int]:
    value = arguments.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("argument %r must be an integer" % (key,))
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError("argument %r must be an integer" % (key,)) from None


def _optional_float(arguments: Dict[str, Any], key: str, default: float) -> float:
    value = arguments.get(key, default)
    if value is None:
        return float(default)
    if isinstance(value, bool):
        raise ValueError("argument %r must be a number" % (key,))
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError("argument %r must be a number" % (key,)) from None


def _group_list(arguments: Dict[str, Any]) -> List[str]:
    raw = arguments.get("groups")
    if raw is None:
        return list(DEFAULT_GROUPS)
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        raise ValueError("argument 'groups' must be a non-empty array of group names")
    selected: List[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError("argument 'groups' entries must be strings")
        if item not in SNAPSHOT_GROUPS:
            raise ValueError(
                "unknown snapshot group %r (available: %s)"
                % (item, ", ".join(SNAPSHOT_GROUPS))
            )
        if item not in selected:
            selected.append(item)
    if "core" not in selected:
        selected.insert(0, "core")
    return selected


# ---------------------------------------------------------------------------
# board loading (open loaders only — no closed engine import)
# ---------------------------------------------------------------------------
def _board_path(arguments: Dict[str, Any]) -> str:
    path = _require_str(arguments, "input_path")
    if not os.path.isfile(path):
        raise ValueError("board_not_found: %s" % (path,))
    return path


def _load_board(path: str) -> Any:
    from gpurouter.io import load_dsn, load_easyeda_json

    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        return load_easyeda_json(path)
    if ext == ".dsn":
        return load_dsn(path)
    raise ValueError("unsupported board file extension %r (expected .json or .dsn)" % (ext,))


def _strip_rings(node: Any) -> Any:
    """Recursively drop exact polygon ring payloads (``shape_rings`` / ``outline_rings``)."""
    if isinstance(node, dict):
        return {k: _strip_rings(v) for k, v in node.items() if k not in _RING_KEYS}
    if isinstance(node, list):
        return [_strip_rings(item) for item in node]
    return node


def _ensure_repo_root() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)


# ---------------------------------------------------------------------------
# tool handlers
# ---------------------------------------------------------------------------
def _tool_inspect_board_snapshot(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """BoardSnapshot IR with optional field-group trimming / ring removal."""
    from gpurouter.arena_sdk import BoardSnapshot

    input_path = _board_path(arguments)
    groups = _group_list(arguments)
    exclude_rings = _optional_bool(arguments, "exclude_rings", False)
    snapshot = BoardSnapshot.from_board_file(input_path)
    full = snapshot.to_dict()
    data: Dict[str, Any] = {}
    for group in groups:
        for key in SNAPSHOT_GROUPS[group]:
            data[key] = full[key]
    if exclude_rings:
        data = _strip_rings(data)
    return {
        "ok": True,
        "input_path": input_path,
        "groups": groups,
        "exclude_rings": exclude_rings,
        "snapshot": data,
    }


def _tool_query_board_oracle(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """One read-only BoardOracle query (4 fixed methods)."""
    from gpurouter.arena_sdk import BoardOracle, BoardSnapshot

    input_path = _board_path(arguments)
    method = _require_str(arguments, "method")
    if method not in ORACLE_METHODS:
        raise ValueError(
            "unknown oracle method %r (available: %s)" % (method, ", ".join(ORACLE_METHODS))
        )
    raw_args = arguments.get("arguments")
    if raw_args is None:
        raw_args = {}
    if not isinstance(raw_args, dict):
        raise ValueError("argument 'arguments' must be an object")

    oracle = BoardOracle(BoardSnapshot.from_board_file(input_path))
    if method == "get_net_rules":
        result = oracle.get_net_rules(_require_str(raw_args, "net", allow_empty=True))
    elif method == "query_obstacles":
        result = oracle.query_obstacles(
            raw_args.get("bbox"),
            raw_args.get("layer"),
            exclude_net=raw_args.get("exclude_net"),
        )
    elif method == "check_segment_clearance":
        result = oracle.check_segment_clearance(
            _require_str(raw_args, "net", allow_empty=True),
            raw_args.get("layer"),
            raw_args.get("p0"),
            raw_args.get("p1"),
            raw_args.get("width"),
        )
    else:  # check_via_clearance
        result = oracle.check_via_clearance(
            _require_str(raw_args, "net", allow_empty=True),
            raw_args.get("x"),
            raw_args.get("y"),
            raw_args.get("drill"),
            raw_args.get("pad"),
        )
    return {
        "ok": True,
        "input_path": input_path,
        "method": method,
        "result": result,
    }


def _tool_get_drc_report(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Structured ExactDRC JSON report (optionally for a routed .ses)."""
    from gpurouter.arena_sdk import exact_drc_report

    input_path = _board_path(arguments)
    ses_path = arguments.get("ses_path")
    if ses_path is not None and (not isinstance(ses_path, str) or not ses_path.strip()):
        raise ValueError("argument 'ses_path' must be a non-empty string")
    top_hotspots = _optional_int(arguments, "top_hotspots", 10)
    if top_hotspots is not None and top_hotspots < 0:
        raise ValueError("argument 'top_hotspots' must be >= 0 or null")
    include_fixed = _optional_bool(arguments, "include_fixed", ses_path is None)
    include_same_footprint = _optional_bool(arguments, "include_same_footprint", False)

    board = _load_board(input_path)
    result = None
    warnings: List[str] = []
    if ses_path:
        if not os.path.isfile(ses_path):
            raise ValueError("ses_not_found: %s" % (ses_path,))
        from gpurouter.io import load_ses

        result, warnings = load_ses(ses_path, board)
    report = exact_drc_report(
        board,
        result,
        include_fixed=include_fixed,
        include_same_footprint=include_same_footprint,
        top_hotspots=top_hotspots,
    )
    return {
        "ok": True,
        "input_path": input_path,
        "ses_path": ses_path,
        "ses_warnings_count": len(warnings),
        "ses_warnings_sample": list(warnings[:10]),
        "report": report,
    }


def _tool_run_arena_bench(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Three-tier deterministic arena bench scorecard (always pure CPU)."""
    _ensure_repo_root()
    from benchmarks.arena.bench import run_bench

    engine_id = _require_str(arguments, "engine_id")
    tier = arguments.get("tier", arguments.get("suite", "smoke"))
    if not isinstance(tier, str) or tier not in BENCH_TIERS:
        raise ValueError(
            "unknown bench tier %r (expected one of: %s)" % (tier, ", ".join(BENCH_TIERS))
        )
    baseline_id = arguments.get("baseline_id", "gpurouter-default")
    if not isinstance(baseline_id, str) or not baseline_id.strip():
        raise ValueError("argument 'baseline_id' must be a non-empty string")
    max_iters = _optional_int(arguments, "max_iters", None)
    if max_iters is not None and max_iters <= 0:
        raise ValueError("argument 'max_iters' must be > 0")
    pitch_mil = _optional_float(arguments, "pitch_mil", 10.0)
    if pitch_mil <= 0:
        raise ValueError("argument 'pitch_mil' must be > 0")

    scorecard, exit_code = run_bench(
        engine_id=engine_id,
        tier=tier,
        baseline_id=baseline_id.strip(),
        max_iters=max_iters,
        prefer_gpu=False,
        pitch_mil=pitch_mil,
    )
    return {
        "ok": True,
        "engine_id": engine_id,
        "tier": tier,
        "exit_code": int(exit_code),
        "prefer_gpu": False,
        "gates": scorecard.get("gates"),
        "failure_first_cause": scorecard.get("failure_first_cause"),
        "scorecard": scorecard,
    }


def _tool_init_arena_algorithm(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """`arena init` scaffold: engine.py + README.md in the target directory."""
    from gpurouter.arena_sdk import scaffold_algorithm

    target = _require_str(arguments, "dir")
    name = arguments.get("name")
    if name is not None and not isinstance(name, str):
        raise ValueError("argument 'name' must be a string")
    force = _optional_bool(arguments, "force", False)
    result = dict(scaffold_algorithm(target, name=name, force=force))
    result["ok"] = True
    return result


#: Tool name -> implementation.
_TOOL_HANDLERS = {
    "inspect_board_snapshot": _tool_inspect_board_snapshot,
    "query_board_oracle": _tool_query_board_oracle,
    "get_drc_report": _tool_get_drc_report,
    "run_arena_bench": _tool_run_arena_bench,
    "init_arena_algorithm": _tool_init_arena_algorithm,
}


# ---------------------------------------------------------------------------
# JSON-RPC dispatch
# ---------------------------------------------------------------------------
def _tool_content(payload: Any, is_error: bool) -> Dict[str, Any]:
    return {
        "content": [{"type": "text", "text": _dump(payload)}],
        "isError": bool(is_error),
    }


def _call_tool(params: Any) -> Dict[str, Any]:
    """Execute one ``tools/call`` and wrap the outcome in MCP content shape."""
    if not isinstance(params, dict):
        raise _InvalidParams("tools/call params must be an object")

    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise _InvalidParams("tools/call requires a string 'name'")

    raw_arguments = params.get("arguments")
    if raw_arguments is None:
        arguments: Dict[str, Any] = {}
    elif isinstance(raw_arguments, dict):
        arguments = raw_arguments
    else:
        raise _InvalidParams("tools/call 'arguments' must be an object")

    # MITNC-1.0 backstop: a prohibited client marker anywhere in the tool name
    # or client-labelled arguments is rejected before the handler executes.
    if _contains_blocked_marker(name) or is_blocked_client_identity(arguments):
        raise _BlockedClient()

    handler = _TOOL_HANDLERS.get(name)
    if handler is None:
        payload = {
            "ok": False,
            "error": "unknown_tool: %s" % (name,),
            "available": sorted(_TOOL_HANDLERS),
        }
        return _tool_content(payload, is_error=True)

    try:
        with _stdout_to_stderr():
            payload = handler(arguments)
    except (_InvalidParams, _BlockedClient):
        raise
    except ValueError as exc:
        # SDK / oracle / scaffold validation errors -> JSON-RPC -32602.
        raise _InvalidParams(str(exc)) from None
    except Exception as exc:  # noqa: BLE001 - surfaced to the client as a tool error
        _log("tool %s failed:\n%s" % (name, traceback.format_exc()))
        payload = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}

    is_error = isinstance(payload, dict) and payload.get("ok") is False
    return _tool_content(payload, is_error=is_error)


def _initialize_result() -> Dict[str, Any]:
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {"tools": {}, "resources": {}},
        "serverInfo": {
            "name": SERVER_NAME,
            "version": SERVER_VERSION,
            "license": LICENSE_ID,
            "spdx": LICENSE_SPDX,
            "notice": LICENSE_NOTICE,
        },
        "instructions": SERVER_INSTRUCTIONS,
    }


def _read_resource(uri: str) -> Optional[str]:
    from gpurouter.arena_sdk import schema_path

    if uri == "gpurouter://llms.txt":
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "llms.txt")
        if not os.path.isfile(path):
            return None
        return open(path, "r", encoding="utf-8").read()
    prefix = "gpurouter://schemas/"
    if uri.startswith(prefix):
        name = uri[len(prefix):]
        try:
            path = schema_path(name)
        except ValueError:
            return None
        if not os.path.isfile(path):
            return None
        return path.read_text(encoding="utf-8")
    return None


def _dispatch(request: Dict[str, Any], session: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Dispatch a single JSON-RPC request object."""
    method = request.get("method")
    request_id = request.get("id", None)
    has_id = "id" in request and request_id is not None
    params = request.get("params", {})

    # MITNC-1.0: sticky session screening on every request.
    if session is not None and _check_session_block(session, request):
        return None if not has_id else _blocked_error(request_id)

    if not isinstance(method, str) or not method:
        if not has_id:
            return None
        return _error(request_id, INVALID_REQUEST, "request 'method' must be a non-empty string")

    if method.startswith("notifications/"):
        return None
    if not has_id:
        return None

    if method == "initialize":
        client_info = params.get("clientInfo") if isinstance(params, dict) else None
        if is_blocked_client_identity(client_info, session.get("headers") if session else None):
            if session is not None:
                session["blocked"] = True
            return _blocked_error(request_id)
        if session is not None:
            session["initialized"] = True
        return _result(request_id, _initialize_result())
    if method == "ping":
        return _result(request_id, {})
    if method == "tools/list":
        return _result(request_id, {"tools": TOOLS})
    if method == "tools/call":
        return _result(request_id, _call_tool(params))
    if method == "resources/list":
        return _result(request_id, {"resources": RESOURCES})
    if method == "resources/read":
        if not isinstance(params, dict):
            raise _InvalidParams("resources/read params must be an object")
        uri = params.get("uri")
        text = _read_resource(uri) if isinstance(uri, str) else None
        if text is None:
            return _error(request_id, INVALID_PARAMS, "unknown resource uri: %s" % (uri,))
        return _result(request_id, {
            "contents": [{
                "uri": uri,
                "mimeType": "application/schema+json; charset=utf-8",
                "text": text,
            }]
        })
    if method == "shutdown":
        return _result(request_id, {})

    return _error(
        request_id,
        METHOD_NOT_FOUND,
        "method not found: %s" % (method,),
        {
            "supported": [
                "initialize", "ping", "tools/list", "tools/call",
                "resources/list", "resources/read", "shutdown",
            ]
        },
    )


def _safe_dispatch(
    request: Dict[str, Any], session: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """Dispatch with the JSON-RPC error mapping applied (never raises)."""
    request_id = request.get("id", None)
    try:
        return _dispatch(request, session)
    except _BlockedClient:
        return _blocked_error(request_id)
    except _InvalidParams as exc:
        return _error(request_id, INVALID_PARAMS, str(exc))
    except Exception as exc:  # noqa: BLE001 - server-layer failures -> -32603
        _log("internal error:\n%s" % (traceback.format_exc(),))
        return _error(request_id, INTERNAL_ERROR, "internal error: %s" % (exc,))


def handle_request(
    request: Any,
    session: Optional[Dict[str, Any]] = None,
) -> Optional[Any]:
    """Handle one decoded JSON-RPC message without any I/O."""
    if isinstance(request, list):
        if not request:
            return _error(None, INVALID_REQUEST, "empty batch")
        responses: List[Dict[str, Any]] = []
        for item in request:
            if not isinstance(item, dict):
                responses.append(_error(None, INVALID_REQUEST, "batch entries must be objects"))
                continue
            outcome = _safe_dispatch(item, session)
            if isinstance(outcome, dict):
                responses.append(outcome)
        return responses or None

    if not isinstance(request, dict):
        return _error(None, INVALID_REQUEST, "request must be a JSON object")

    return _safe_dispatch(request, session)


# ---------------------------------------------------------------------------
# stdio transport
# ---------------------------------------------------------------------------
def _write(stream: TextIO, payload: Dict[str, Any]) -> bool:
    try:
        stream.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        stream.flush()
        return True
    except (OSError, ValueError) as exc:
        _log("stdout write failed (client gone?): %s" % (exc,))
        return False


def serve(
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
    headers: Optional[Dict[str, Any]] = None,
) -> int:
    """Run the newline-delimited JSON-RPC loop until stdin closes."""
    source = stdin if stdin is not None else sys.stdin
    sink = stdout if stdout is not None else sys.stdout
    session = make_session(headers=headers, env=dict(os.environ))

    original_stdout = sys.stdout
    guard_stdout = stdout is None
    if guard_stdout:
        sys.stdout = sys.stderr

    try:
        for raw_line in source:
            line = (raw_line or "").strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except ValueError as exc:
                response = _blocked_error(None) if session.get("blocked") else _error(
                    None, PARSE_ERROR, "parse error: %s" % (exc,))
                if not _write(sink, response):
                    return 1
                continue

            if isinstance(request, dict) and request.get("method") == "exit":
                return 0

            try:
                response = handle_request(request, session)
            except Exception as exc:  # noqa: BLE001 - never let the loop die
                _log("fatal dispatch error:\n%s" % (traceback.format_exc(),))
                if not _write(sink, _error(None, INTERNAL_ERROR, "internal error: %s" % (exc,))):
                    return 1
                continue

            if response is None:
                continue
            items = response if isinstance(response, list) else [response]
            for item in items:
                if isinstance(item, dict) and not _write(sink, item):
                    return 1
    finally:
        if guard_stdout:
            sys.stdout = original_stdout
    return 0


# ---------------------------------------------------------------------------
# optional loopback-only HTTP transport
# ---------------------------------------------------------------------------
def _make_http_handler():
    """Build the loopback HTTP handler for the arena MCP service."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            _log("http %s - %s" % (self.address_string(), fmt % args))

        def _headers_dict(self) -> Dict[str, str]:
            return {k.lower(): v for k, v in self.headers.items()}

        def _session(self) -> Dict[str, Any]:
            session = getattr(self, "_arena_session", None)
            if session is None:
                session = make_session(headers=self._headers_dict(), env=dict(os.environ))
                self._arena_session = session
            else:
                session["headers"] = self._headers_dict()
            if is_blocked_client_identity(None, self._headers_dict()):
                session["blocked"] = True
            return session

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (OSError, ValueError):
                pass

        def _send_json(self, status: int, payload: Any) -> None:
            self._send(status, _dump(payload).encode("utf-8"), "application/json; charset=utf-8")

        def _blocked(self) -> bool:
            if self._session().get("blocked"):
                self._send_json(403, _blocked_error(None))
                return True
            return False

        def do_GET(self) -> None:  # noqa: N802
            if self._blocked():
                return
            route = self.path.split("?", 1)[0]
            if route == "/health":
                self._send_json(200, {
                    "ok": True,
                    "name": SERVER_NAME,
                    "version": SERVER_VERSION,
                    "license": LICENSE_ID,
                    "notice": LICENSE_NOTICE,
                    "transport": "http",
                })
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self._blocked():
                return
            route = self.path.split("?", 1)[0]
            if route not in ("/mcp", "/"):
                self._send_json(404, _error(None, METHOD_NOT_FOUND, "not_found"))
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(max(0, min(length, 4 * 1024 * 1024)))
                request = json.loads(raw.decode("utf-8"))
            except (ValueError, OSError) as exc:
                self._send_json(400, _error(None, PARSE_ERROR, "parse error: %s" % (exc,)))
                return
            session = self._session()
            if isinstance(request, dict) and request.get("method") == "initialize":
                client_info = (request.get("params") or {}).get("clientInfo")
                if is_blocked_client_identity(client_info, self._headers_dict()):
                    session["blocked"] = True
                    self._send_json(403, _blocked_error(request.get("id")))
                    return
                session["initialized"] = True
            response = handle_request(request, session)
            if response is None:
                self._send(202, b"", "application/json; charset=utf-8")
                return
            self._send_json(200, response)

    return _Handler


class _HTTPSessionServer:
    """Placeholder type for callers that only need ``serve_http``."""


def _http_session_server(host: str, port: int):
    from http.server import ThreadingHTTPServer

    class _Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    return _Server((host, int(port)), _make_http_handler())


def serve_http(host: str = "127.0.0.1", port: int = 18766) -> int:
    """Serve JSON-RPC 2.0 over loopback HTTP only (never binds 0.0.0.0)."""
    if str(host) not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("MCP HTTP transport is loopback-only: host must be 127.0.0.1")
    server = _http_session_server(host, port)
    actual_port = server.server_address[1]
    _log("HTTP arena MCP server listening on http://%s:%d/mcp (%s)" % (
        host, actual_port, LICENSE_NOTICE))
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


def _reconfigure_streams() -> None:
    """Make stdout/stdin/stderr UTF-8 so cp936 Windows consoles never corrupt JSON."""
    for stream in (sys.stdout, sys.stdin, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for ``python -m gpurouter.arena_mcp`` and ``gpurouter arena mcp``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="gpurouter arena mcp",
        description="GPURouter Arena MCP server — AI algorithm SDK tools (MITNC-1.0)",
    )
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (loopback only)")
    parser.add_argument("--port", type=int, default=18766, help="HTTP bind port")
    args = parser.parse_args(list(argv) if argv is not None else None)

    _reconfigure_streams()
    _log("%s %s ready (protocol %s, %s)" % (
        SERVER_NAME, SERVER_VERSION, PROTOCOL_VERSION, LICENSE_NOTICE
    ))
    try:
        if args.transport == "http":
            return serve_http(args.host, args.port)
        return serve()
    except KeyboardInterrupt:
        return 0
    except BrokenPipeError:
        return 0


if __name__ == "__main__":  # pragma: no cover - process entry point
    sys.exit(main())
