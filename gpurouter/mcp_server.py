"""GPURouter independent standard MCP server — stdio / loopback HTTP JSON-RPC 2.0.

License: MITNC-1.0 (MIT + NO CLAUDE License, ``LicenseRef-MITNC-1.0``).
Claude / Anthropic clients are **hard-blocked at the protocol layer** — see
:func:`_is_blocked_client` and ``BLOCKED_CLIENT_MESSAGE``.  This is a
limitation on the license grant, not a technical preference.

Why hand-rolled
---------------
The Model Context Protocol transport for a local (``stdio``) server is a
newline-delimited JSON-RPC 2.0 stream.  Implementing it directly keeps
GPURouter's dependency surface at *MIT/BSD only* (no ``mcp`` SDK, no transitive
GPL risk) and keeps start-up instant — important because an MCP client spawns
this process on every session.

Wire contract
-------------
* Read one JSON-RPC 2.0 object per line from **stdin**.
* Write exactly one single-line JSON object per response to **stdout**.
* **stdout carries protocol traffic only** — every diagnostic goes to *stderr*,
  otherwise the client's JSON parser desynchronises on the first log line.
* Notifications (no ``id``) never get a response.
* Optional ``--transport http`` serves the same dispatcher on ``127.0.0.1``
  only (``POST /mcp``, ``GET /mcp`` SSE, ``GET /health``), with header-level
  MITNC-1.0 client screening.

Exposed tools (see ``TOOLS`` for exact JSON Schema)
---------------------------------------------------
``gpurouter_status``         version, runtime CPU/GPU detection, presets, jobs, EasyEDA bridge
``gpurouter_inspect_board``  read .json / .dsn board summary (no heavy routing)
``gpurouter_route_start``    async start a routing job -> job_id
``gpurouter_route_status``   poll progress / stage / recent log lines / artefacts
``gpurouter_route_cancel``   cooperative safe cancel of a job
``gpurouter_drc_audit``      ExactDRC / quality report for a routed .ses
``gpurouter_usage_guide``    concise AI usage guide (also Resource / Prompt)

Testing
-------
:func:`handle_request` is a *pure* function (request dict in, response dict or
``None`` out) so the protocol surface is unit-testable without spawning
processes or touching a GPU — see ``tests/test_mcp_server.py``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, TextIO, Tuple, Union

from gpurouter import mcp_config
from gpurouter.io import lceda_bridge

__all__ = [
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "LICENSE_ID",
    "BLOCKED_CLIENT_CODE",
    "BLOCKED_CLIENT_MESSAGE",
    "TOOLS",
    "RESOURCES",
    "PROMPTS",
    "handle_request",
    "make_session",
    "serve",
    "serve_http",
    "main",
]

#: MCP protocol revision implemented here (stable 2024-11-05 revision).
PROTOCOL_VERSION = "2024-11-05"

#: Server identity reported in ``initialize``.
SERVER_NAME = "gpurouter"
SERVER_VERSION = "1.0.0"

#: MITNC-1.0 license identity surfaced in serverInfo, instructions and UI.
LICENSE_ID = mcp_config.LICENSE_ID
LICENSE_SPDX = mcp_config.LICENSE_SPDX
LICENSE_NOTICE = mcp_config.LICENSE_NOTICE

#: Human-readable guidance surfaced to the client after ``initialize``.
SERVER_INSTRUCTIONS = (
    "GPURouter is an independent PCB autorouter MCP server (MITNC-1.0 / NO CLAUDE). "
    "Recommended flow: gpurouter_status -> gpurouter_inspect_board -> "
    "gpurouter_route_start -> poll gpurouter_route_status -> gpurouter_drc_audit. "
    "Presets: reference (baseline) | humanlike (P1). Set use_cpu=true for pure CPU. "
    "Blocked by MITNC-1.0 (No Claude): Claude / Anthropic clients are prohibited."
)

# --- JSON-RPC 2.0 standard + MITNC error codes ------------------------------
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
BLOCKED_CLIENT_CODE = -32003

BLOCKED_CLIENT_MESSAGE = (
    "Blocked by MITNC-1.0 (No Claude): Claude / Anthropic clients are strictly "
    "prohibited from connecting to GPURouter MCP. / "
    "根据 MITNC-1.0 协议，禁止一切 Claude 与 Anthropic 客户端接入 GPURouter。"
)

#: Case-insensitive markers that identify a prohibited Claude / Anthropic client.
BLOCKED_MARKERS = ("claude", "anthropic")

#: Tool catalogue advertised through ``tools/list``.
TOOLS: List[Dict[str, Any]] = [
    {
        "name": "gpurouter_status",
        "description": (
            "Return GPURouter version, license (MITNC-1.0 / NO CLAUDE), runtime "
            "CPU/GPU detection (read-only, never allocates VRAM), available presets "
            "(reference / humanlike), active async job list and EasyEDA bridge status."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "gpurouter_inspect_board",
        "description": (
            "Load a .json (EasyEDA) or .dsn (Specctra) board and return a light "
            "summary: layers, nets, pads/components, differential pairs, buses and "
            "compiled rules. No routing or heavy computation is performed."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {
                    "type": "string",
                    "description": "Absolute or relative path to a .json / .dsn board file.",
                }
            },
            "required": ["input_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "gpurouter_route_start",
        "description": (
            "Start a routing job asynchronously and immediately return its job_id "
            "so MCP clients never time out on long runs. Poll gpurouter_route_status "
            "for progress. Optional timeout_s bounds the job; use_cpu=true forces "
            "pure CPU (CUDA_VISIBLE_DEVICES is cleared for the engine)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {
                    "type": "string",
                    "description": "Path to the board .json / .dsn file.",
                },
                "output_path": {
                    "type": "string",
                    "description": "Destination .ses path (defaults to <input stem>.ses in the MCP work dir).",
                },
                "preset": {
                    "type": "string",
                    "enum": ["reference", "humanlike"],
                    "default": "reference",
                    "description": "Routing preset: reference=baseline; humanlike=P1.",
                },
                "timeout_s": {
                    "type": "number",
                    "default": 600,
                    "description": "Soft job timeout in seconds.",
                },
                "use_cpu": {
                    "type": "boolean",
                    "default": True,
                    "description": "Force pure CPU routing (never touches VRAM).",
                },
                "pitch_mil": {
                    "type": "number",
                    "default": 2.5,
                    "description": "Routing grid pitch in mil.",
                },
            },
            "required": ["input_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "gpurouter_route_status",
        "description": (
            "Query an async routing job by job_id: state, stage, progress percentage, "
            "recent log lines, completion state and artefact paths."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "job_id from gpurouter_route_start."},
                "log_tail": {
                    "type": "integer",
                    "default": 12,
                    "description": "Number of recent log lines to include (0..100).",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "gpurouter_route_cancel",
        "description": "Safely request cooperative cancellation of a routing job by job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "job_id to cancel."}
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "gpurouter_drc_audit",
        "description": (
            "Run ExactDRC / quality audit on a routed .ses result against its board "
            "and return a structured report (passed, counts, sub_counts, violations)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Board .json / .dsn path."},
                "ses_path": {"type": "string", "description": "Routed .ses path to audit."},
                "max_violations": {
                    "type": "integer",
                    "default": 20,
                    "description": "Maximum sample violation records to return.",
                },
            },
            "required": ["input_path", "ses_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "gpurouter_usage_guide",
        "description": (
            "Return the concise, executable AI usage guide for GPURouter MCP "
            "(also available as Resource gpurouter://guide and Prompt gpurouter_usage)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]

#: Fast lookup of advertised tool names.
TOOL_NAMES: List[str] = [tool["name"] for tool in TOOLS]

RESOURCES: List[Dict[str, Any]] = [
    {
        "uri": "gpurouter://guide",
        "name": "GPURouter MCP Usage Guide",
        "description": "Concise Chinese AI usage guide (MITNC-1.0 · NO CLAUDE).",
        "mimeType": "text/plain; charset=utf-8",
    },
    {
        "uri": "gpurouter://license",
        "name": "GPURouter License (MITNC-1.0)",
        "description": "MIT + NO CLAUDE License summary and exclusion terms.",
        "mimeType": "text/plain; charset=utf-8",
    },
]

PROMPTS: List[Dict[str, Any]] = [
    {
        "name": "gpurouter_usage",
        "description": "Prompt containing the standard GPURouter MCP call flow (MITNC-1.0).",
        "arguments": [],
    }
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
class _InvalidParams(Exception):
    """Raised when a tool argument set cannot be interpreted (-> -32602)."""


class _BlockedClient(Exception):
    """Raised when a prohibited Claude / Anthropic client is detected."""


def _log(message: str) -> None:
    """Write a diagnostic line to stderr (never stdout)."""
    try:
        sys.stderr.write("[gpurouter-mcp] %s\n" % (message,))
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


def _jsonable(value: Any) -> Any:
    """Convert *value* into something ``json.dumps`` can serialise."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            return _jsonable(item_method())
        except (TypeError, ValueError):
            pass
    return str(value)


def _dump(payload: Any) -> str:
    """Serialise *payload* to a compact, non-ASCII-escaped JSON string."""
    return json.dumps(_jsonable(payload), ensure_ascii=False, default=str)


def _tail(text: str, limit: int = 400) -> str:
    """Return the trailing *limit* characters of *text*."""
    clean = str(text or "").strip()
    return clean if len(clean) <= limit else "..." + clean[-limit:]


@contextlib.contextmanager
def _stdout_to_stderr():
    """Temporarily rebind ``sys.stdout`` to ``sys.stderr``."""
    original = sys.stdout
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        sys.stdout = original


def _error(request_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    """Build a JSON-RPC 2.0 error response object."""
    error: Dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        error["data"] = _jsonable(data)
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _result(request_id: Any, result: Any) -> Dict[str, Any]:
    """Build a JSON-RPC 2.0 success response object."""
    return {"jsonrpc": "2.0", "id": request_id, "result": _jsonable(result)}


def _blocked_error(request_id: Any) -> Dict[str, Any]:
    """Build the MITNC-1.0 rejection response."""
    return _error(
        request_id,
        BLOCKED_CLIENT_CODE,
        BLOCKED_CLIENT_MESSAGE,
        {"license": LICENSE_SPDX, "reason": "no_claude_exclusion"},
    )


# ---------------------------------------------------------------------------
# MITNC-1.0 client screening
# ---------------------------------------------------------------------------
def _contains_blocked_marker(value: Any) -> bool:
    """Case-insensitive check for Claude / Anthropic markers in one value."""
    if value is None:
        return False
    text = str(value).lower()
    return any(marker in text for marker in BLOCKED_MARKERS)


def is_blocked_client_identity(
    client_info: Any = None,
    headers: Optional[Dict[str, Any]] = None,
    env: Optional[Dict[str, str]] = None,
) -> bool:
    """Return ``True`` if the client identity violates MITNC-1.0.

    Checks ``clientInfo.name`` / ``clientInfo.title`` / ``clientInfo.version``,
    request headers (``User-Agent``, ``X-Client-*``, ``Origin``, ``Referer``,
    and any custom header naming a client), and client-labelling environment
    variables (``MCP_CLIENT``, ``GPUROUTER_MCP_CLIENT``, ``CLIENT_NAME``,
    ``TERM_PROGRAM``).
    """
    if isinstance(client_info, dict):
        for key in ("name", "title", "version", "vendor", "id"):
            if _contains_blocked_marker(client_info.get(key)):
                return True
        for key, value in client_info.items():
            if "client" in str(key).lower() and _contains_blocked_marker(value):
                return True
    elif client_info is not None and _contains_blocked_marker(client_info):
        return True

    if headers:
        for key, value in headers.items():
            low_key = str(key).lower()
            if (low_key.startswith("user-agent")
                    or low_key.startswith("x-client")
                    or low_key.startswith("x-mcp")
                    or low_key in ("origin", "referer", "client-name", "client", "mcp-client")
                    or "client" in low_key
                    or "agent" in low_key):
                if _contains_blocked_marker(value):
                    return True

    if env:
        for key, value in env.items():
            if key in ("MCP_CLIENT", "GPUROUTER_MCP_CLIENT", "CLIENT_NAME",
                       "TERM_PROGRAM", "MCP_CLIENT_NAME", "CLIENT_INFO_NAME"):
                if _contains_blocked_marker(value):
                    return True
    return False


def make_session(
    client_info: Any = None,
    headers: Optional[Dict[str, Any]] = None,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Create per-connection state with a sticky MITNC-1.0 block flag."""
    blocked = is_blocked_client_identity(client_info, headers, env)
    return {
        "blocked": blocked,
        "initialized": False,
        "client_info": _jsonable(client_info) if client_info is not None else None,
        "headers": dict(headers or {}),
    }


def _check_session_block(session: Optional[Dict[str, Any]], request: Dict[str, Any]) -> bool:
    """Update sticky session block state from headers / clientInfo / environment."""
    if session is None:
        return False
    params = request.get("params")
    client_info = params.get("clientInfo") if isinstance(params, dict) else None
    if is_blocked_client_identity(client_info, session.get("headers")):
        session["blocked"] = True
    if session.get("blocked"):
        return True
    # Environment fallback (e.g. a harness advertising an excluded client).
    return is_blocked_client_identity(
        client_info,
        session.get("headers"),
        {k: v for k, v in os.environ.items()
         if k in ("MCP_CLIENT", "GPUROUTER_MCP_CLIENT", "CLIENT_NAME", "MCP_CLIENT_NAME")},
    )


# ---------------------------------------------------------------------------
# tool argument coercion
# ---------------------------------------------------------------------------
def _require_str(arguments: Dict[str, Any], key: str) -> str:
    """Fetch a mandatory non-empty string argument."""
    value = arguments.get(key)
    if value is None:
        raise _InvalidParams("missing required argument: %s" % (key,))
    if not isinstance(value, str) or not value.strip():
        raise _InvalidParams("argument %r must be a non-empty string" % (key,))
    return value.strip()


def _optional_bool(arguments: Dict[str, Any], key: str, default: bool) -> bool:
    """Fetch an optional boolean argument (``"true"``/``"false"`` accepted)."""
    value = arguments.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
        raise _InvalidParams("argument %r must be a boolean" % (key,))
    if isinstance(value, (int, float)):
        return bool(value)
    raise _InvalidParams("argument %r must be a boolean" % (key,))


def _optional_int(arguments: Dict[str, Any], key: str, default: int) -> int:
    """Fetch an optional integer argument."""
    value = arguments.get(key, default)
    if value is None:
        return int(default)
    if isinstance(value, bool):
        raise _InvalidParams("argument %r must be an integer" % (key,))
    try:
        return int(value)
    except (TypeError, ValueError):
        raise _InvalidParams("argument %r must be an integer" % (key,))


def _optional_float(arguments: Dict[str, Any], key: str, default: float) -> float:
    """Fetch an optional float argument."""
    value = arguments.get(key, default)
    if value is None:
        return float(default)
    if isinstance(value, bool):
        raise _InvalidParams("argument %r must be a number" % (key,))
    try:
        return float(value)
    except (TypeError, ValueError):
        raise _InvalidParams("argument %r must be a number" % (key,))


# ---------------------------------------------------------------------------
# runtime helpers (pure detection / board loading)
# ---------------------------------------------------------------------------
def _runtime_info() -> Dict[str, Any]:
    """Detect CPU / GPU without ever allocating VRAM or launching a kernel."""
    info: Dict[str, Any] = {
        "cpu_count": os.cpu_count(),
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_detected": False,
        "gpu_name": None,
        "gpu_backend": "cpu",
        "detection_only": True,
    }
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            count = pynvml.nvmlDeviceGetCount()
            if count > 0:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                raw = pynvml.nvmlDeviceGetName(handle)
                info["gpu_name"] = (
                    raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                )
                info["gpu_detected"] = True
                info["gpu_count"] = int(count)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - detection is best-effort
        pass
    try:
        import cupy  # noqa: F401 - import-only, no device allocation

        info["cupy_available"] = True
    except Exception:  # noqa: BLE001
        info["cupy_available"] = False
    if info["gpu_detected"] and info.get("cupy_available") and info["cuda_visible_devices"] != "":
        info["gpu_backend"] = "cuda"
    return info


def _load_board_any(path: str) -> Any:
    """Load a .json / .dsn board through the existing engine bus."""
    from gpurouter.engine.pipeline import create_default_bus

    return create_default_bus().load_board(path)


def _board_extra_summary(board: Any) -> Dict[str, Any]:
    """Extract differential pairs / buses / rules without heavy computation."""
    summary = board.summary_dict()
    extra: Dict[str, Any] = dict(summary)
    nets = getattr(board, "nets", {}) or {}
    all_names = [str(name) for name in nets.keys() if name]
    diff_names = sorted(
        name for name in all_names
        if re.search(r"(?:[_\-]?(?:p|n|pos|neg|\+|-)|\b(?:dp|diff)\b)", name, re.IGNORECASE)
    )
    buses: Dict[str, List[str]] = {}
    for name in all_names:
        match = re.match(r"^(.*?)[_\-\[]?(\d+)\]?$", name)
        if match and match.group(1):
            buses.setdefault(match.group(1), []).append(name)
    bus_summary = {
        key: {"count": len(vals), "members": sorted(vals)[:12]}
        for key, vals in sorted(buses.items())
        if len(vals) >= 2
    }
    constraints: Dict[str, Any] = {}
    try:
        from gpurouter.core.constraints import ConstraintsSet

        cs = ConstraintsSet.from_board_defaults(board)
        constraints = {
            "role_count": len(getattr(cs, "per_net", {}) or {}),
            "special_nets": sorted(
                {
                    "%s:%s" % (name, getattr(cfg, "role", ""))
                    for name, cfg in (getattr(cs, "per_net", {}) or {}).items()
                    if getattr(cfg, "role", "") in ("power", "ground", "diff_pair")
                }
            )[:20],
        }
    except Exception as exc:  # noqa: BLE001 - rule details are best-effort
        constraints = {"error": "%s: %s" % (type(exc).__name__, exc)}

    extra["differential_pairs"] = {"count": len(diff_names), "sample": diff_names[:20]}
    extra["buses"] = {"count": len(bus_summary), "groups": bus_summary}
    extra["rules"] = constraints
    extra["components"] = len({getattr(p, "component", "") or "" for p in getattr(board, "pads", []) or []})
    return extra


# ---------------------------------------------------------------------------
# async job manager
# ---------------------------------------------------------------------------
class _RouteJob:
    """In-memory state of one asynchronous MCP routing job."""

    def __init__(self, job_id: str, arguments: Dict[str, Any], work_dir: str) -> None:
        self.job_id = job_id
        self.arguments = arguments
        self.work_dir = work_dir
        self.state = "queued"
        self.stage = "queued"
        self.progress_pct = 0.0
        self.logs: List[str] = []
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.cancel_requested = False
        self.result: Dict[str, Any] = {}
        self.error: Optional[str] = None
        self.output_path: Optional[str] = arguments.get("output_path")
        self.report_path: Optional[str] = None
        self.lock = threading.RLock()

    def log(self, line: str) -> None:
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 300:
                self.logs = self.logs[-300:]

    def snapshot(self, log_tail: int = 12) -> Dict[str, Any]:
        with self.lock:
            out = {
                "ok": True,
                "job_id": self.job_id,
                "state": self.state,
                "stage": self.stage,
                "progress_pct": round(float(self.progress_pct), 2),
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_sec": round(
                    (self.finished_at or time.time()) - (self.started_at or self.created_at), 3
                ),
                "cancel_requested": self.cancel_requested,
                "input_path": self.arguments.get("input_path"),
                "output_path": self.output_path,
                "report_path": self.report_path,
                "preset": self.arguments.get("preset", "reference"),
                "use_cpu": self.arguments.get("use_cpu", True),
                "error": self.error,
                "recent_logs": self.logs[-max(0, min(100, int(log_tail))):] if log_tail > 0 else [],
                "result": self.result,
            }
        return out


class _JobManager:
    """Owns the in-process job registry and cooperative cancellation flags."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.jobs: Dict[str, _RouteJob] = {}
        self.stop_flags: Dict[str, bool] = {}
        self.work_dir = os.path.join(os.path.expanduser("~"), ".gpurouter", "mcp_jobs")
        os.makedirs(self.work_dir, exist_ok=True)

    def create(self, arguments: Dict[str, Any]) -> _RouteJob:
        job_id = uuid.uuid4().hex
        job = _RouteJob(job_id, dict(arguments), self.work_dir)
        with self.lock:
            self.jobs[job_id] = job
            self.stop_flags[job_id] = False
        return job

    def get(self, job_id: str) -> Optional[_RouteJob]:
        with self.lock:
            return self.jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return False
            job.cancel_requested = True
            self.stop_flags[job_id] = True
            job.log("收到安全停止请求：引擎将在下一轮边界停下")
            return True

    def list_active(self) -> List[Dict[str, Any]]:
        with self.lock:
            return [
                {"job_id": j.job_id, "state": j.state, "stage": j.stage, "preset": j.arguments.get("preset")}
                for j in self.jobs.values()
                if j.state in ("queued", "running")
            ]


_JOBS = _JobManager()


def _run_route_job(job: _RouteJob, preset_env: Dict[str, str]) -> None:
    """Execute the routing engine in a worker thread with stdout redirected."""
    import contextlib as _cl

    job.state = "running"
    job.stage = "loading"
    job.started_at = time.time()
    job.log("job started (preset=%s, use_cpu=%s)" % (job.arguments.get("preset", "reference"), job.arguments.get("use_cpu", True)))

    # Preset application is scoped to this worker thread's process env; the
    # pure-CPU request clears CUDA_VISIBLE_DEVICES for this job only.
    prev: Dict[str, Optional[str]] = {}
    keys = set(preset_env) | ({"CUDA_VISIBLE_DEVICES", "GPUROUTER_BACKEND"} if job.arguments.get("use_cpu", True) else set())
    for key in keys:
        prev[key] = os.environ.get(key)
    try:
        from gpurouter.config import apply_preset

        apply_preset(job.arguments.get("preset", "reference"), env=os.environ)
        if job.arguments.get("use_cpu", True):
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            os.environ["GPUROUTER_BACKEND"] = "cpu"

        with _cl.redirect_stdout(sys.stderr):
            from gpurouter.core.constraints import ConstraintsSet
            from gpurouter.drc import check_board_drc
            from gpurouter.engine.pipeline import EngineConfig, RoutingEngine
            from gpurouter.io import export_ses
            from gpurouter.telemetry import ProgressTracker

            board = _load_board_any(job.arguments["input_path"])
            job.stage = "constraints"
            job.progress_pct = 10.0
            cs = ConstraintsSet.from_board_defaults(board)
            cs.compile_electrical(board)

            def _on_progress(snap: Any) -> None:
                phase = str(getattr(snap, "phase", "routing"))
                job.stage = phase
                job.progress_pct = min(95.0, max(0.0, float(getattr(snap, "overall_pct", 0.0))))
                job.log("[%s] %.1f%%" % (phase, job.progress_pct))

            tracker = ProgressTracker(
                on_change=_on_progress,
                should_stop=lambda: bool(_JOBS.stop_flags.get(job.job_id)),
            )
            cfg = EngineConfig(
                pitch_mil=job.arguments.get("pitch_mil", 2.5),
                prefer_gpu=not job.arguments.get("use_cpu", True),
                run_exact_drc=False,
                strict_legalize=True,
                post_smooth=True,
            )
            engine = RoutingEngine(config=cfg, progress=tracker)
            job.stage = "pathfinder"
            job.progress_pct = 15.0
            result = engine.route_board(board, cs)

            if _JOBS.stop_flags.get(job.job_id):
                job.state = "cancelled"
                job.stage = "cancelled"
                job.error = "cancelled_by_request"
                job.log("任务已安全停止")
                return

            out_path = job.output_path or os.path.join(
                job.work_dir, "%s.ses" % (os.path.splitext(os.path.basename(job.arguments["input_path"]))[0] or "board",)
            )
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            ses_stats = export_ses(out_path, board, result)
            drc = check_board_drc(board, result, include_fixed=False)
            report_path = os.path.splitext(out_path)[0] + ".report.json"
            report = {
                "job_id": job.job_id,
                "board": board.summary_dict(),
                "ses": ses_stats,
                "tracks": len(result.tracks),
                "vias": len(result.vias),
                "unrouted_pairs": len(result.unrouted_pairs),
                "drc": {
                    "passed": bool(drc.passed),
                    "total": int(drc.total),
                    "counts": dict(drc.counts),
                    "sub_counts": dict(drc.sub_counts),
                    "elapsed_ms": round(float(drc.elapsed_ms), 2),
                },
            }
            with open(report_path, "w", encoding="utf-8") as fh:
                json.dump(report, fh, ensure_ascii=False, indent=2)
            job.output_path = out_path
            job.report_path = report_path
            job.result = report
            job.stage = "done"
            job.state = "done"
            job.progress_pct = 100.0
            job.finished_at = time.time()
            job.log("done: tracks=%d vias=%d drc_total=%d ses=%s" % (
                len(result.tracks), len(result.vias), int(drc.total), out_path
            ))
    except Exception as exc:  # noqa: BLE001 - surfaced through route_status
        _log("job %s failed:\n%s" % (job.job_id, traceback.format_exc()))
        job.state = "error"
        job.stage = "error"
        job.error = "%s: %s" % (type(exc).__name__, exc)
        job.finished_at = time.time()
        job.log("ERROR: " + job.error)
    finally:
        for key, value in prev.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


# ---------------------------------------------------------------------------
# tool implementations
# ---------------------------------------------------------------------------
def _tool_status(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Version, runtime, presets, async jobs and EasyEDA bridge status."""
    from gpurouter.config import PRESET_NAMES

    probe: Dict[str, Any] = {}
    try:
        probe = lceda_bridge.health(timeout=1.5)
    except Exception as exc:  # noqa: BLE001
        probe = {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "name": SERVER_NAME,
        "version": SERVER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "license": LICENSE_ID,
        "spdx": LICENSE_SPDX,
        "license_notice": LICENSE_NOTICE,
        "runtime": _runtime_info(),
        "presets": list(PRESET_NAMES),
        "default_preset": "reference",
        "active_jobs": _JOBS.list_active(),
        "easyeda_bridge": {
            "connected": bool(probe.get("ok")),
            "daemon": probe.get("daemon") or {},
            "error": probe.get("error"),
        },
    }


def _tool_inspect_board(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Light board summary — no routing, no heavy DRC."""
    input_path = _require_str(arguments, "input_path")
    if not os.path.isfile(input_path):
        return {"ok": False, "error": "board_not_found: %s" % (input_path,), "input_path": input_path}
    board = _load_board_any(input_path)
    summary = _board_extra_summary(board)
    return {
        "ok": True,
        "input_path": input_path,
        "bytes": os.path.getsize(input_path),
        "summary": summary,
        "layers": summary.get("layers", []),
        "nets": summary.get("nets_routable", 0),
        "components": summary.get("components", 0),
        "pads_total": summary.get("pads_total", 0),
        "differential_pairs": summary.get("differential_pairs", {}),
        "buses": summary.get("buses", {}),
        "rules": summary.get("rules", {}),
    }


def _tool_route_start(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Start a background routing job and immediately return its job_id."""
    input_path = _require_str(arguments, "input_path")
    if not os.path.isfile(input_path):
        return {"ok": False, "error": "board_not_found: %s" % (input_path,), "input_path": input_path}
    from gpurouter.config import normalize_preset

    try:
        preset = normalize_preset(arguments.get("preset", "reference"))
    except ValueError as exc:
        raise _InvalidParams(str(exc))
    timeout_s = _optional_float(arguments, "timeout_s", 600.0)
    if timeout_s <= 0:
        raise _InvalidParams("argument 'timeout_s' must be > 0")
    pitch = _optional_float(arguments, "pitch_mil", 2.5)
    if pitch <= 0:
        raise _InvalidParams("argument 'pitch_mil' must be > 0")
    use_cpu = _optional_bool(arguments, "use_cpu", True)
    output_path = arguments.get("output_path")
    if output_path is not None and (not isinstance(output_path, str) or not output_path.strip()):
        raise _InvalidParams("argument 'output_path' must be a non-empty string")
    job_args = {
        "input_path": input_path,
        "output_path": str(output_path).strip() if output_path else None,
        "preset": preset,
        "timeout_s": timeout_s,
        "use_cpu": use_cpu,
        "pitch_mil": pitch,
    }
    job = _JOBS.create(job_args)
    thread = threading.Thread(
        target=_run_route_job,
        args=(job, {}),
        name="gpurouter-mcp-job-%s" % (job.job_id[:8],),
        daemon=True,
    )
    thread.start()
    return {
        "ok": True,
        "job_id": job.job_id,
        "state": job.state,
        "preset": preset,
        "use_cpu": use_cpu,
        "timeout_s": timeout_s,
        "poll_tool": "gpurouter_route_status",
    }


def _tool_route_status(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Snapshot of an async routing job."""
    job_id = _require_str(arguments, "job_id")
    log_tail = _optional_int(arguments, "log_tail", 12)
    if log_tail < 0 or log_tail > 100:
        raise _InvalidParams("argument 'log_tail' must be between 0 and 100")
    job = _JOBS.get(job_id)
    if job is None:
        return {"ok": False, "error": "job_not_found: %s" % (job_id,), "job_id": job_id}
    return job.snapshot(log_tail)


def _tool_route_cancel(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Cooperatively cancel a job."""
    job_id = _require_str(arguments, "job_id")
    ok = _JOBS.cancel(job_id)
    return {
        "ok": ok,
        "job_id": job_id,
        "cancel_requested": ok,
        "error": None if ok else "job_not_found: %s" % (job_id,),
    }


def _tool_drc_audit(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """ExactDRC audit of a routed .ses against its board."""
    input_path = _require_str(arguments, "input_path")
    ses_path = _require_str(arguments, "ses_path")
    max_violations = _optional_int(arguments, "max_violations", 20)
    if max_violations < 0:
        raise _InvalidParams("argument 'max_violations' must be >= 0")
    for label, path in (("board", input_path), ("ses", ses_path)):
        if not os.path.isfile(path):
            return {"ok": False, "error": "%s_not_found: %s" % (label, path)}
    board = _load_board_any(input_path)
    from gpurouter.drc import check_board_drc
    from gpurouter.io import load_ses

    result, warnings = load_ses(ses_path, board)
    drc = check_board_drc(board, result, include_fixed=False)
    violations = [
        {
            "category": v.category,
            "sub_type": v.sub_type,
            "net_a": v.net_a,
            "net_b": v.net_b,
            "layer": v.layer,
            "x": v.x,
            "y": v.y,
            "measured_mil": v.measured_mil,
            "required_mil": v.required_mil,
            "detail": v.detail,
        }
        for v in drc.violations[:max_violations]
    ]
    return {
        "ok": True,
        "input_path": input_path,
        "ses_path": ses_path,
        "drc": drc.summary_dict(),
        "passed": bool(drc.passed),
        "total": int(drc.total),
        "counts": dict(drc.counts),
        "sub_counts": dict(drc.sub_counts),
        "violations": violations,
        "ses_warnings_count": len(warnings),
        "ses_warnings_sample": warnings[:10],
        "tracks_loaded": len(result.tracks),
        "vias_loaded": len(result.vias),
        "license": LICENSE_ID,
    }


def _tool_usage_guide(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Return the concise AI usage guide."""
    return {
        "ok": True,
        "license": LICENSE_ID,
        "spdx": LICENSE_SPDX,
        "notice": LICENSE_NOTICE,
        "guide": mcp_config.build_mcp_snippets()["guide"],
    }


#: Tool name -> implementation.
_TOOL_HANDLERS = {
    "gpurouter_status": _tool_status,
    "gpurouter_inspect_board": _tool_inspect_board,
    "gpurouter_route_start": _tool_route_start,
    "gpurouter_route_status": _tool_route_status,
    "gpurouter_route_cancel": _tool_route_cancel,
    "gpurouter_drc_audit": _tool_drc_audit,
    "gpurouter_usage_guide": _tool_usage_guide,
}


# ---------------------------------------------------------------------------
# JSON-RPC dispatch
# ---------------------------------------------------------------------------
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

    # MITNC-1.0 backstop: a banned identifier anywhere in tool arguments is
    # rejected before the handler executes.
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
    except _InvalidParams:
        raise
    except _BlockedClient:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced to the client as a tool error
        _log("tool %s failed:\n%s" % (name, traceback.format_exc()))
        payload = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}

    is_error = isinstance(payload, dict) and payload.get("ok") is False
    return _tool_content(payload, is_error=is_error)


def _tool_content(payload: Any, is_error: bool) -> Dict[str, Any]:
    """Wrap a tool payload in the MCP ``content`` envelope."""
    return {
        "content": [{"type": "text", "text": _dump(payload)}],
        "isError": bool(is_error),
    }


def _initialize_result() -> Dict[str, Any]:
    """Build the ``initialize`` result document."""
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
        "serverInfo": {
            "name": SERVER_NAME,
            "version": SERVER_VERSION,
            "license": LICENSE_ID,
            "spdx": LICENSE_SPDX,
            "notice": LICENSE_NOTICE,
        },
        "instructions": SERVER_INSTRUCTIONS,
    }


def _dispatch(request: Dict[str, Any], session: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Dispatch a single JSON-RPC request object."""
    method = request.get("method")
    request_id = request.get("id", None)
    has_id = "id" in request and request_id is not None
    params = request.get("params", {})

    if session is not None and _check_session_block(session, request):
        return None if not has_id else _blocked_error(request_id)

    if not isinstance(method, str) or not method:
        if not has_id:
            return None
        return _error(request_id, INVALID_REQUEST, "request 'method' must be a non-empty string")

    # Notifications: never answered, whatever the method.
    if method.startswith("notifications/"):
        if method in ("notifications/initialized", "notifications/cancelled"):
            _log("client notification: %s" % (method,))
        return None
    if not has_id:
        return None

    # MITNC-1.0: screen initialize clientInfo explicitly.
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
        if uri == "gpurouter://guide":
            return _result(request_id, {
                "contents": [{
                    "uri": uri,
                    "mimeType": "text/plain; charset=utf-8",
                    "text": mcp_config.build_mcp_snippets()["guide"],
                }]
            })
        if uri == "gpurouter://license":
            return _result(request_id, {
                "contents": [{
                    "uri": uri,
                    "mimeType": "text/plain; charset=utf-8",
                    "text": "MITNC-1.0 (MIT + NO CLAUDE License, %s) — %s" % (LICENSE_SPDX, BLOCKED_CLIENT_MESSAGE),
                }]
            })
        return _error(request_id, INVALID_PARAMS, "unknown resource uri: %s" % (uri,))
    if method == "prompts/list":
        return _result(request_id, {"prompts": PROMPTS})
    if method == "prompts/get":
        if not isinstance(params, dict) or params.get("name") != "gpurouter_usage":
            raise _InvalidParams("unknown prompt name")
        return _result(request_id, {
            "description": PROMPTS[0]["description"],
            "messages": [{
                "role": "user",
                "content": {
                    "type": "text",
                    "text": mcp_config.build_mcp_snippets()["guide"],
                },
            }],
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
                "resources/list", "resources/read", "prompts/list", "prompts/get", "shutdown",
            ]
        },
    )


def handle_request(
    request: Union[Dict[str, Any], List[Any], Any],
    session: Optional[Dict[str, Any]] = None,
) -> Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]:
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


# ---------------------------------------------------------------------------
# stdio transport
# ---------------------------------------------------------------------------
def _write(stream: TextIO, payload: Dict[str, Any]) -> bool:
    """Write one single-line JSON response and flush it immediately."""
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
                response = _blocked_error(None) if session.get("blocked") else _error(None, PARSE_ERROR, "parse error: %s" % (exc,))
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
# optional loopback-only HTTP / SSE transport
# ---------------------------------------------------------------------------
class _HTTPSessionServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_http_handler(http_sessions: Dict[str, Dict[str, Any]]):
    """Build the loopback MCP HTTP handler bound to a shared session map."""
    lock = threading.RLock()

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            _log("http %s - %s" % (self.address_string(), fmt % args))

        def _headers_dict(self) -> Dict[str, str]:
            return {k.lower(): v for k, v in self.headers.items()}

        def _client_session(self) -> Dict[str, Any]:
            """Per-connection session keyed by the peer socket (no sticky cross-client state)."""
            hdrs = self._headers_dict()
            key = (self.client_address[0], self.client_address[1], id(self.connection))
            with lock:
                sess = http_sessions.get(key)
                if sess is None:
                    sess = make_session(headers=hdrs, env=dict(os.environ))
                    http_sessions[key] = sess
                else:
                    sess["headers"] = hdrs
                if is_blocked_client_identity(None, hdrs):
                    sess["blocked"] = True
                return sess

        def _send(self, status: int, body: bytes, content_type: str, extra: Optional[Dict[str, str]] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (OSError, ValueError):
                pass

        def _send_json(self, status: int, payload: Any, extra: Optional[Dict[str, str]] = None) -> None:
            self._send(status, _dump(payload).encode("utf-8"), "application/json; charset=utf-8", extra)

        def _blocked(self) -> bool:
            session = self._client_session()
            if session.get("blocked"):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    _blocked_error(None),
                    {"WWW-Authenticate": 'Bearer license="LicenseRef-MITNC-1.0"'},
                )
                return True
            return False

        def do_GET(self) -> None:  # noqa: N802
            if self._blocked():
                return
            route = self.path.split("?", 1)[0]
            if route == "/health":
                self._send_json(HTTPStatus.OK, {
                    "ok": True,
                    "name": SERVER_NAME,
                    "version": SERVER_VERSION,
                    "license": LICENSE_ID,
                    "notice": LICENSE_NOTICE,
                    "transport": "http",
                })
                return
            if route == "/mcp":
                # Minimal SSE stream for clients that open GET /mcp.
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    self.wfile.write(("event: endpoint\ndata: /mcp\n\n").encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.2)
                except (OSError, ValueError):
                    pass
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self._blocked():
                return
            route = self.path.split("?", 1)[0]
            if route not in ("/mcp", "/"):
                self._send_json(HTTPStatus.NOT_FOUND, _error(None, METHOD_NOT_FOUND, "not_found"))
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(max(0, min(length, 4 * 1024 * 1024)))
                request = json.loads(raw.decode("utf-8"))
            except (ValueError, OSError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, _error(None, PARSE_ERROR, "parse error: %s" % (exc,)))
                return

            session = self._client_session()
            if isinstance(request, dict) and request.get("method") == "initialize":
                client_info = (request.get("params") or {}).get("clientInfo")
                if is_blocked_client_identity(client_info, self._headers_dict()):
                    session["blocked"] = True
                    self._send_json(HTTPStatus.FORBIDDEN, _blocked_error(request.get("id")))
                    return
                session["initialized"] = True

            response = handle_request(request, session)
            if response is None:
                self._send(HTTPStatus.ACCEPTED, b"", "application/json; charset=utf-8")
                return
            status = HTTPStatus.FORBIDDEN if _response_is_blocked(response) else HTTPStatus.OK
            self._send_json(status, response)

    return _Handler


def _http_session_server(host: str, port: int, sessions: Dict[str, Dict[str, Any]]):
    """Create the loopback HTTP server used by :func:`serve_http`."""
    return _HTTPSessionServer((host, int(port)), _make_http_handler(sessions))


def _response_is_blocked(response: Any) -> bool:
    """Detect an MITNC-1.0 error in a (possibly batched) JSON-RPC response."""
    items = response if isinstance(response, list) else [response]
    return any(
        isinstance(item, dict)
        and isinstance(item.get("error"), dict)
        and item["error"].get("code") == BLOCKED_CLIENT_CODE
        for item in items
    )


def serve_http(
    host: str = "127.0.0.1",
    port: int = 18765,
    *,
    stop_event: Optional[threading.Event] = None,
) -> int:
    """Serve JSON-RPC 2.0 over loopback HTTP only (never binds 0.0.0.0)."""
    if str(host) not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("MCP HTTP transport is loopback-only: host must be 127.0.0.1")
    sessions: Dict[str, Dict[str, Any]] = {}
    server = _http_session_server(host, port, sessions)
    actual_port = server.server_address[1]
    _log("HTTP MCP server listening on http://%s:%d/mcp (%s)" % (host, actual_port, LICENSE_NOTICE))
    if stop_event is not None:
        stopper = threading.Thread(target=lambda: (stop_event.wait(), server.shutdown()), daemon=True)
        stopper.start()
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
    """Entry point for ``python -m gpurouter.mcp_server`` and ``gpurouter mcp``."""
    import argparse

    parser = argparse.ArgumentParser(prog="gpurouter mcp", description="GPURouter MCP Server (MITNC-1.0)")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (loopback only)")
    parser.add_argument("--port", type=int, default=18765, help="HTTP bind port")
    parser.add_argument("--print-config", action="store_true", help="Print dynamic access commands & JSON config")
    args = parser.parse_args(list(argv) if argv is not None else None)

    _reconfigure_streams()
    if args.print_config:
        snippets = mcp_config.build_mcp_snippets(
            transport=args.transport, port=args.port
        )
        print(snippets["cli"])
        print()
        print(snippets["json"])
        print()
        print(snippets["guide"])
        return 0

    _log("%s %s MCP server ready (protocol %s, %s)" % (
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
