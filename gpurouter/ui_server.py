"""Local-only Web Workbench HTTP server (`python -m gpurouter.ui_server`).

Design goals (stage S3-3 "front-end workbench + beta gate integration"):

* **Zero third-party web framework.** Only the Python standard library is used
  (`http.server`, `socketserver`, `threading`, `json`, `urllib.parse`,
  `mimetypes`, `uuid`, `pathlib`).
* **Loopback only.** The socket is always bound to `127.0.0.1`; there is no CLI
  switch to expose it on `0.0.0.0`.
* **Server-side beta gate.** The workbench page ships *no* hash database. Every
  invite-code check goes through `gpurouter.core.beta_code_verifier`, and
  `POST /api/route` refuses to start any background thread unless the code
  verifies against the salted SHA-256 database.
* **No GPL/AGPL code.** Everything below is original stdlib-only plumbing.

REST surface
------------
``GET  /``                              -> ``web/gpurouter_workbench.html``
``GET  /api/health``                    -> liveness + job counters
``GET  /api/license``                   -> current activation state
``POST /api/activate``                  -> ``{"code": "GPUR-..."}``
``POST /api/upload``                    -> ``multipart/form-data`` (max 64 MB)
``POST /api/route``                     -> starts a background routing job
``GET  /api/status?job_id=<hex32>``     -> progress / DRC / telemetry
                                           (``&log_after=<seq>``: only newer log events)
``GET  /api/canvas[?job_id=<hex32>]``   -> compact 2D canvas snapshot (S5-1)
``GET  /api/download/<job_id>.ses``     -> attachment download
``GET  /api/download/<job_id>.report.json``
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs

from .canvas_data import build_canvas_snapshot, dumps_compact
from .core.beta_code_verifier import (
    DEFAULT_HASH_FILE,
    BetaCodeLicensePolicy,
    load_saved_code,
    save_activated_code,
    verify_beta_code,
)
from . import __version__
from .config import (
    HUMANLIKE_KEYS, PRESET_NAMES, PRESET_REFERENCE,
    apply_preset, inject_v23_default_env, normalize_preset,
)
from .gpu.vram_arena import (
    AUTO_VRAM_GUARD_DEFAULT_GB,
    AUTO_VRAM_GUARD_MAX_GB,
    AUTO_VRAM_GUARD_MIN_GB,
    clamp_vram_limit_gb,
)
from .core.constraints import ConstraintsSet
from .core.license_guard import DevUnrestrictedPolicy, LicenseError
from .core.plugin_bus import DEFAULT_ENGINE_ID, get_engine_registry, load_open_engine_contracts
from .drc.exact_drc import check_board_drc
# v2.2 Plan A: the closed default engine (`gpurouter.engine`) is an optional
# attachment.  In a pure open-source checkout the local service must still
# start; the engine contracts fall back to the bundled `engines/reference_stub`
# example engine (same trio `gpurouter/__init__.py` uses).  With the official
# engine installed, this import is unchanged and nothing below takes effect.
try:
    from .engine._drc_local import (
        PROJECTED_MARKER,
        TELEMETRY_KEY,
        is_artificial_zero_drc,
        is_projected,
        unavailable_drc,
    )
    from .engine.pipeline import EngineConfig, RoutingEngine, create_default_bus
    from .engine.pathfinder import RoutingCancelled
except ImportError:  # pure open-source checkout: no gpurouter/engine
    _open_contracts = load_open_engine_contracts()
    if _open_contracts is not None:
        EngineConfig, RoutingEngine, create_default_bus = _open_contracts
    else:
        EngineConfig = RoutingEngine = create_default_bus = None

    PROJECTED_MARKER = "_drc_local_projection"
    TELEMETRY_KEY = "drc_local_mode"

    def is_projected(report):  # noqa: D401 - closed referee absent: never true
        return False

    def is_artificial_zero_drc(report):
        return False

    def unavailable_drc(reason):
        """Same 'unavailable' payload shape as `engine._drc_local` (no red line)."""
        return {
            "available": False,
            "status": "unavailable",
            "passed": None,
            "counts": {},
            "sub_counts": {},
            "reason": reason or "projected DRC unavailable for publication",
        }

    class RoutingCancelled(RuntimeError):
        """Cancellation marker fallback (closed pathfinder absent; nothing
        raises it in the open-source runtime, the job handler keeps working)."""
from .gpu.context import ComputeContext
from .io.lceda_bridge import quiet_windows_error_mode
from .io.ses_io import export_ses, load_ses
from .telemetry import ProgressTracker, TelemetrySampler, get_sampler

#: v2.2 Wave 3: named via-cost presets for ``/api/route`` -> ``via_cost_scale``.
#: ``balanced`` is the 1.0 identity, i.e. today's behaviour bit-for-bit.
VIA_COST_PRESETS: Dict[str, float] = {"low": 0.6, "balanced": 1.0, "minimal": 2.2}

#: v2.2 rule manager: structured keys accepted inside ``rule_overrides``.
#: Absent/empty -> byte-identical v2.1 behaviour; present -> mapped onto the
#: public ConstraintsSet / EngineConfig contracts (never into engine code).
STRUCTURED_RULE_OVERRIDE_KEYS = (
    "disabled_layers", "layer_directions", "net_widths_mil", "net_skip", "diff_pairs_override",
)

#: v2.2 core switch set (the nightly-verified combo): the UI checkbox
#: "v2.2 布线改进（推荐）" sends these as ``preset_env`` overrides on
#: ``POST /api/route``.  This list is the single source of truth: both the
#: sidebar and the EDA panel read it from ``GET /api/health`` ->
#: ``capabilities.v22_core_keys`` instead of keeping their own copies.
#: Names must match the ``GPUROUTER_V22_*`` entries in
#: ``scripts/env_preflight.py`` ``GUARD_ENV_KEYS``.
V22_CORE_KEYS: Tuple[str, ...] = (
    "GPUROUTER_V22_OCTILINEAR_SMOOTH",
    "GPUROUTER_V22_FAST_LAYER_PEN",
    "GPUROUTER_V22_LAYER_ASSIGN",
    "GPUROUTER_V22_SPAN_VIA_COST",
    "GPUROUTER_V22_PWR_VIA_DISCIPLINE",
    "GPUROUTER_V22_VIA_COLLAPSE",
    "GPUROUTER_V22_FAST_POSTROUTE",
    "GPUROUTER_V22_ADAPTIVE_ROI",
)

#: v2.2 multi-source-net toggle: the UI checkbox "多源子树（过孔更少）" sends
#: these as ``preset_env`` overrides on ``POST /api/route``.  Optional and
#: independent of the core set (default off): the 13-board regression arm
#: showed no route-rate regression on 11 boards with equal or fewer vias,
#: at the cost of 20-30% longer wall-clock on small/large boards, so it is
#: deliberately NOT part of the recommended core set.  Same single-source
#: rule as ``V22_CORE_KEYS``: both UIs read it from ``GET /api/health`` ->
#: ``capabilities.v22_msn_keys``.
V22_MSN_KEYS: Tuple[str, ...] = (
    "GPUROUTER_V22_MULTISOURCE_NET",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HOST = "127.0.0.1"
WEB_DIR = Path(__file__).with_name("web")
WORKBENCH_HTML = WEB_DIR / "gpurouter_workbench.html"
#: S6-1 right-edge sidebar shell (thin client; no second backend implementation).
SIDEBAR_HTML = WEB_DIR / "sidebar.html"
#: Main routing panel embedded in the EDA editor through `sys_IFrame.openIFrame`.
PANEL_HTML = WEB_DIR / "panel.html"

#: Hard ceiling for a single uploaded file.
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
#: Extra slack on top of `MAX_UPLOAD_BYTES` for multipart headers/boundaries.
UPLOAD_BODY_SLACK = 512 * 1024
#: Hard ceiling for a JSON request body.
MAX_JSON_BYTES = 1 * 1024 * 1024
#: How much of an oversized body we are willing to drain before answering 413.
MAX_DRAIN_BYTES = 1024 * 1024 * 1024
#: Number of log lines kept in memory for `log_tail`.
LOG_TAIL_LINES = 60
#: Number of log lines retained in the job ring buffer.
LOG_RING_LINES = 600
#: Newest `log_events` a single `/api/status?log_after=` answer may carry.
LOG_EVENT_BATCH = 300


def _console_log_enabled() -> bool:
    """Whether the sidebar console stream is on (``GPUROUTER_CONSOLE_LOG=1``).

    Default off, like every other switch in this project: the workbench, the
    benchmarks and the MCP server keep their exact previous behaviour. The
    companion sidebar (``gpurouter.sidebar_app``) turns it on for its own
    server process. It adds the structured log events, the stderr mirror, the
    progress narrator and the `result` statistics of `/api/status`; nothing in
    the routing core reads it.
    """
    return os.environ.get("GPUROUTER_CONSOLE_LOG", "").strip() == "1"


def beta_gate_enabled(cli_flag: bool = False) -> bool:
    """Return whether the beta-code gate is explicitly enabled.

    The gate is **off by default** for local development: the owner decided
    that invite codes are a reserved lever ("等开源再说"), not a day-to-day
    requirement. Two explicit switches turn it on -- a command-line flag
    (``--require-beta-code``) or ``GPUROUTER_REQUIRE_BETA_CODE=1``. With
    neither present (and only then) the gate stays off and a fully unlocked
    ``DevUnrestrictedPolicy`` is used for routing.

    Args:
        cli_flag: Value of the ``--require-beta-code`` argument, if any.

    Returns:
        ``True`` when the gate must be enforced, ``False`` otherwise.
    """
    return bool(cli_flag) or os.environ.get("GPUROUTER_REQUIRE_BETA_CODE", "").strip() == "1"


JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
ALLOWED_UPLOAD_SUFFIXES = (".json", ".dsn", ".csv", ".txt")

#: `pathfinder.py` prints one line per negotiation round; we scrape it so the
#: workbench gets live iteration / conflict counts *without* modifying the
#: routing core. See `REPORT_hooks` notes delivered to the team lead.
_ITER_LINE_RE = re.compile(
    r"\[(?P<board>.*?)\s+iter\s+(?P<it>\d+)\]\s*"
    r"rerouted=\s*(?P<rerouted>\d+)\s*->\s*"
    r"conflicts=\s*(?P<conflicts>\d+),\s*"
    r"unrouted=\s*(?P<unrouted>\d+)"
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _now_utc_iso() -> str:
    """Return an ISO-8601 UTC timestamp with a trailing ``Z``."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sanitize_filename(raw: str) -> str:
    """Reduce an arbitrary client filename to a safe single path component.

    Strips directory separators, drive letters, ``..`` sequences, control
    characters and every character outside ``[A-Za-z0-9._-]``.

    Args:
        raw: Filename as supplied by the HTTP client (untrusted).

    Returns:
        A safe basename, at most 180 characters long.

    Raises:
        ValueError: If nothing usable remains after sanitisation.
    """
    name = (raw or "").strip()
    name = urllib.parse.unquote(name)
    name = name.replace("\\", "/")
    name = name.split("/")[-1]
    name = name.replace(":", "_")
    while ".." in name:
        name = name.replace("..", "_")
    name = SAFE_NAME_RE.sub("_", name)
    name = name.strip("._ ")
    if not name or name in (".", ".."):
        raise ValueError("文件名非法（清洗后为空）")
    return name[:180]


def _drc_payload(report: Any, ses_warnings: int = 0) -> Optional[Dict[str, Any]]:
    """Convert a `DRCReport` into the JSON payload consumed by the workbench.

    Report-layer guard: a projected / artificial-zero DRC report must never be
    presented as a whole-board red-line pass.  Such a report becomes an
    explicit ``unavailable`` payload (never a fake clearance=0 pass).
    """
    if report is None:
        return None
    if is_projected(report):
        mode = getattr(report, PROJECTED_MARKER, {}).get("mode", "unknown")
        return unavailable_drc(f"projected DRC ({mode}) unavailable for publication")
    # Defence in depth: a marker-stripped copy may still carry projection
    # telemetry (e.g. `drc_local_mode=connectivity_only`).  Treat it as
    # unavailable instead of a whole-board clearance=0 red line.
    if is_artificial_zero_drc(report):
        telemetry = getattr(report, "telemetry", None)
        mode = telemetry.get(TELEMETRY_KEY, "unknown") if isinstance(telemetry, dict) else "unknown"
        return unavailable_drc(f"artificial-zero DRC ({mode}) unavailable for publication")
    counts = dict(getattr(report, "counts", {}) or {})
    sub_counts = dict(getattr(report, "sub_counts", {}) or {})
    return {
        "passed": bool(getattr(report, "passed", False)),
        "total": int(getattr(report, "total", 0)),
        "counts": counts,
        "sub_counts": sub_counts,
        "elapsed_ms": round(float(getattr(report, "elapsed_ms", 0.0)), 2),
        "clearance_error": int(counts.get("Clearance Error", 0)),
        "dangling_copper": int(sub_counts.get("Dangling Copper", 0)),
        "unconnected_pin": int(sub_counts.get("Unconnected Pin", 0)),
        "connection_error": int(counts.get("Connection Error", 0)),
        "warnings": int(ses_warnings),
    }


# ---------------------------------------------------------------------------
# Job state
# ---------------------------------------------------------------------------


@dataclass
class JobState:
    """Mutable state of one background routing job."""

    job_id: str
    job_dir: Path
    board_path: str
    constraints_path: Optional[str]
    pitch_mil: float
    via_cost: float
    max_iters: int
    prefer_gpu: bool
    beta_code: str
    llm_config: Optional[Dict[str, Any]] = None
    rule_overrides: Optional[Dict[str, float]] = None
    #: v2.2 rule manager structured overrides (empty -> behaviour unchanged).
    structured_rule_overrides: Optional[Dict[str, Any]] = None
    corner_style: str = "45"
    #: S5-6 DFM-Safe floor lock + dual-speed mode.
    dfm_safe: bool = True
    speed_mode: str = "quality"
    #: v2.1 P0-3 Keep-Manual-Routes.
    keep_manual_routes: bool = True
    #: v2.1 Adaptive per-net trace widths (IPC-2152) & diff-pair length matching.
    adaptive_width: bool = False
    copper_oz: float = 1.0
    temp_rise_c: float = 10.0
    per_net_widths_mil: Optional[Dict[str, float]] = None
    diff_length_match: Optional[bool] = None
    #: v2.2 Wave 3 routing controls (defaults = v2.1 behaviour).
    via_cost_scale: float = 1.0
    auto_widen_power: Optional[bool] = None
    auto_widen_signal: Optional[bool] = None
    ignore_pour_connectivity: bool = False
    adaptive_width_stats: Optional[Dict[str, Any]] = None
    diff_match_stats: Optional[Dict[str, Any]] = None
    manual_locked_tracks: int = 0
    manual_locked_vias: int = 0
    manual_preserved: Optional[bool] = None
    manual_lock_warning: str = ""
    post_smooth: bool = True
    #: S6-1 e2e escape hatch for a broken monotone guard; defaults unchanged.
    final_legalize: bool = True
    progress: Optional[ProgressTracker] = None
    #: S5-1 read-only references used by `/api/canvas`; never re-parsed.
    board: Optional[Any] = None
    result: Optional[Any] = None

    state: str = "queued"
    stage: str = "queued"
    iteration: int = 0
    conflicts: Optional[int] = None
    rerouted: Optional[int] = None
    unrouted_tasks: Optional[int] = None
    total_tasks: Optional[int] = None
    routed_tasks: Optional[int] = None
    completion_pct: Optional[float] = None
    unrouted_pairs: int = 0
    error: str = ""
    drc: Optional[Dict[str, Any]] = None
    ses_path: Optional[Path] = None
    report_path: Optional[Path] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    log_lines: List[str] = field(default_factory=list)
    #: Console stream on for this job? Fixed when the job is created, from
    #: ``GPUROUTER_CONSOLE_LOG`` (see `_console_log_enabled`).
    console_log: bool = False
    #: v1.0 routing mode preset (`reference` default / `humanlike` P1).
    preset: str = PRESET_REFERENCE
    #: v2.2 Plan A routing engine id (default engine keeps behaviour unchanged).
    engine_id: str = DEFAULT_ENGINE_ID
    #: Effective `GPUROUTER_*` switch snapshot captured when the job is created.
    preset_env: Dict[str, str] = field(default_factory=dict)
    #: S6 console stream: monotonically increasing event counter (`log_events`).
    log_seq: int = 0
    #: S6 console stream: classified, timestamped events (ring buffer).
    log_events: List[Dict[str, Any]] = field(default_factory=list)
    #: Aggregated result statistics served as the `result` key of `/api/status`
    #: (vias / tracks / routed & total tasks); `None` until the job completes.
    result_stats: Optional[Dict[str, Any]] = None
    #: Lock-free stage-change recorder attached to the job's progress tracker
    #: (see `_ProgressStageTap`); `None` when the job was built without one.
    stage_tap: Optional[Any] = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def elapsed_sec(self) -> float:
        """Wall-clock seconds since the job was created (frozen once done)."""
        end = self.finished_at if self.finished_at is not None else time.time()
        return round(max(0.0, end - self.started_at), 3)

    def log_tail(self, n: int = LOG_TAIL_LINES) -> List[str]:
        """Return the last `n` captured log lines (thread-safe entry point)."""
        with self.lock:
            return self.log_tail_unlocked(n)

    def log_tail_unlocked(self, n: int = LOG_TAIL_LINES) -> List[str]:
        """Return the last `n` log lines. Caller MUST already hold `self.lock`."""
        return list(self.log_lines[-n:])


def append_log_event(job: "JobState", level: str, text: str,
                     raw: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Append one classified, timestamped log event to the job's ring buffer.

    This is the entry point every new console producer (narrator, lifecycle
    lines, `/api/stop`) uses; the plain-text `log_lines` tail and the
    `route.log` file keep being written by `_JobLogSink` exactly as before.
    Thread-safe via `job.lock` and infallible: a failure here is silently
    ignored so it can never break the routing thread or an HTTP handler.
    """
    if not getattr(job, "console_log", False):
        return None
    try:
        with job.lock:
            job.log_seq += 1
            event = {
                "seq": job.log_seq,
                "t": time.time(),
                "level": str(level),
                "text": str(text),
                "raw": None if raw is None else str(raw),
            }
            job.log_events.append(event)
            if len(job.log_events) > LOG_RING_LINES:
                del job.log_events[: len(job.log_events) - LOG_RING_LINES]
            return event
    except Exception:  # noqa: BLE001 - logging must never break a job
        return None


def _pending_log_events(job: "JobState", log_after: int) -> List[Dict[str, Any]]:
    """Events with `seq > log_after`, oldest first, capped to the newest batch.

    Caller MUST already hold `job.lock` (same contract as `log_tail_unlocked`).
    """
    events = [event for event in job.log_events if int(event.get("seq", 0)) > log_after]
    if len(events) > LOG_EVENT_BATCH:
        del events[: len(events) - LOG_EVENT_BATCH]
    return events


#: Python traceback shapes that mark a line as an error for the console.
_TRACEBACK_MARKER = "traceback (most recent call last)"
#: `SomethingError:` / `SomeModule.Exception:` -> error line.
_EXCEPTION_COLON_RE = re.compile(r"(?:Error|Exception)\s*:")


def classify_engine_line(line: str) -> Tuple[str, str, Optional[str]]:
    """Classify one engine output line into ``(level, text, raw)``.

    Pure function: no locks, no I/O, never raises. The per-round negotiation
    line keeps the engine's own formatting as `raw` while the console gets a
    translated summary; everything else is the trimmed line itself.
    """
    match = _ITER_LINE_RE.search(line)
    if match:
        it = int(match.group("it"))
        rerouted = int(match.group("rerouted"))
        conflicts = int(match.group("conflicts"))
        unrouted = int(match.group("unrouted"))
        return (
            "round",
            f"第 {it} 轮结束 · 重布 {rerouted} 条 → 冲突 {conflicts} · 未布通 {unrouted}",
            line.strip(),
        )
    stripped = line.strip()
    lowered = stripped.lower()
    if (stripped.startswith("[error]")
            or stripped.startswith("[license-error]")
            or _TRACEBACK_MARKER in lowered
            or line.startswith('  File "')
            or _EXCEPTION_COLON_RE.search(stripped)):
        return ("err", stripped, None)
    if "exception" in lowered or "fallback" in lowered or "warning" in lowered:
        return ("warn", stripped, None)
    return ("engine", stripped, None)


class _JobLogSink:
    """Collects stdout produced by the routing thread into `route.log`.

    `pathfinder.py` writes one ``[board iter NN] rerouted=.. -> conflicts=..``
    line per negotiation round via ``print(..., flush=True)``. Rather than
    patching the routing core, the server tees the worker thread's stdout into
    this sink and scrapes the line with a regular expression.
    """

    def __init__(self, job: JobState) -> None:
        self._job = job
        self._buf = ""
        self._fh: Optional[Any] = None
        self._lock = threading.Lock()

    def open(self) -> None:
        """Create the job directory and open `route.log` for appending."""
        self._job.job_dir.mkdir(parents=True, exist_ok=True)
        self._fh = open(self._job.job_dir / "route.log", "a", encoding="utf-8", errors="replace")
        self._emit(f"# job {self._job.job_id} started {_now_utc_iso()}")

    def feed(self, text: str) -> None:
        """Feed a raw chunk of stdout text; complete lines are persisted."""
        if not text:
            return
        with self._lock:
            self._buf += text
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                self._emit(line.rstrip("\r"))

    def _emit(self, line: str) -> None:
        if self._fh is not None:
            try:
                self._fh.write(line + "\n")
                self._fh.flush()
            except OSError:
                pass
        with self._job.lock:
            self._job.log_lines.append(line)
            if len(self._job.log_lines) > LOG_RING_LINES:
                del self._job.log_lines[: len(self._job.log_lines) - LOG_RING_LINES]
        match = _ITER_LINE_RE.search(line)
        if match:
            with self._job.lock:
                self._job.iteration = int(match.group("it"))
                self._job.conflicts = int(match.group("conflicts"))
                self._job.rerouted = int(match.group("rerouted"))
                self._job.unrouted_tasks = int(match.group("unrouted"))
        # S6 console stream: one classified event per line, alongside the
        # plain-text tail above. Best-effort: a failure here must never delay
        # or swallow the engine output itself.
        try:
            if self._job.console_log:
                level, text, raw = classify_engine_line(line)
                append_log_event(self._job, level, text, raw)
        except Exception:  # noqa: BLE001 - never break the engine
            pass

    def close(self) -> None:
        """Flush any partial line and close `route.log`."""
        with self._lock:
            if self._buf:
                tail, self._buf = self._buf, ""
                self._emit(tail.rstrip("\r"))
            if self._fh is not None:
                try:
                    self._fh.close()
                finally:
                    self._fh = None


class _ThreadScopedTee:
    """`sys.stdout` replacement that mirrors one thread's output into a sink."""

    def __init__(self, original: Any, sink: _JobLogSink, thread_id: int) -> None:
        self._original = original
        self._sink = sink
        self._thread_id = thread_id

    def write(self, data: str) -> int:
        """Write through to the real stdout and tee worker-thread output."""
        if threading.get_ident() == self._thread_id:
            try:
                self._sink.feed(data)
            except Exception:  # pragma: no cover - never break the engine
                pass
        if self._original is None:  # started without a console (pythonw): the sink is the only reader
            return len(data)
        return self._original.write(data)

    def flush(self) -> None:
        """Flush the underlying stream."""
        self._original.flush()

    def isatty(self) -> bool:
        """Proxy `isatty` so libraries keep their ANSI behaviour."""
        try:
            return bool(self._original.isatty())
        except Exception:
            return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


class _ThreadScopedStderrTee(_ThreadScopedTee):
    """`sys.stderr` twin of `_ThreadScopedTee` (same design, same contract).

    The engine prints its per-round ``[board iter NN]`` diagnostic to
    `sys.stderr` (`pathfinder.py` keeps stdout reserved for machine-readable
    output), so without this mirror the console never sees the round lines and
    `job.iteration / conflicts` stay stale. Write-through for every thread;
    only the routing worker thread is mirrored into the sink.
    """


class _JobProgressListener:
    """`PluginBus` listener translating engine events into job progress."""

    def __init__(self, job: JobState) -> None:
        self._job = job

    def on_stage_start(self, stage: str, meta: Dict[str, Any]) -> None:
        """Record the pipeline stage (`fanout` / `pathfinder` / `exact_drc`)."""
        with self._job.lock:
            self._job.stage = stage
            self._job.log_lines.append(f"[stage] {stage} {json.dumps(meta, ensure_ascii=False)}")

    def on_iteration(self, iteration: int, partial: Any, metrics: Dict[str, Any]) -> bool:
        """Consume a per-iteration snapshot (currently never emitted by core)."""
        with self._job.lock:
            self._job.iteration = int(iteration)
            if isinstance(metrics, dict) and "conflicts" in metrics:
                self._job.conflicts = int(metrics["conflicts"])
        return True

    def on_complete(self, result: Any) -> None:
        """Mark the pipeline as finished (DRC is attached later by the worker)."""
        with self._job.lock:
            self._job.stage = "complete"


# ---------------------------------------------------------------------------
# S6 console narration: progress snapshots translated into human lines
# ---------------------------------------------------------------------------


#: Chinese labels for the six pipeline stages (`telemetry.STAGES`).
_NARRATOR_STAGE_LABELS = {
    "load": "读取板图",
    "constraints": "生成约束",
    "fanout": "高密扇出",
    "smooth": "顺滑与优化",
    "drc": "DRC 终审",
}
#: Chinese labels for the engine's English per-stage progress messages.
_NARRATOR_MESSAGE_LABELS = {
    "compiling electrical constraints": "整理电气约束",
    "constraints ready": "约束就绪",
    "fanout + plane access": "扇出与平面接入",
    "plane access": "平面接入",
    "fanout done": "扇出完成",
    "routing done": "寻路完成",
    "tiered smoothing + skew tuning": "分级顺滑与等长调谐",
    "final legalization": "最终合法化",
    "smoothing done": "顺滑完成",
    "SI audit + exact DRC": "SI 审查与精确 DRC",
    "exact DRC": "精确 DRC",
    "drc done": "DRC 完成",
}
#: The same labels keyed by lower-cased message (the engine mixes case, e.g. "exact DRC").
_NARRATOR_MESSAGE_LABELS_LOWER = {key.lower(): text for key, text in _NARRATOR_MESSAGE_LABELS.items()}
#: Minimum seconds between two consecutive narration tick lines.
_NARRATOR_TICK_INTERVAL = 0.6


def _narrator_initial_state() -> Dict[str, Any]:
    """Fresh narrator memory (what the previous narration pass observed)."""
    return {"phase": "", "iteration": 0, "routed_done": 0,
            "message": "", "last_tick_at": 0.0}


def narrator_lines(prev: Dict[str, Any], snap: Any, now: float,
                   finished_round: Optional[int] = None
                   ) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """Turn one `ProgressSnapshot` into console lines (pure function).

    Args:
        prev: The narrator's previous state dict (see `_narrator_initial_state`).
        snap: A `telemetry.ProgressSnapshot`.
        now: A monotonic clock reading used for the tick throttle.
        finished_round: The last round whose end line is already in the
            console (``None`` when unknown). No tick is emitted for a round
            that is over, so "正在布 …" never shows up after "第 N 轮结束".

    Returns:
        `(lines, new_state)` — the ``(level, text)`` lines to emit and the
        state the caller must hand back on the next call. Never raises and
        never emits an empty line.

    The tick bookkeeping compares against the values *as of the last emitted
    tick*, so a change that lands inside the throttle window is announced on
    the first later pass instead of being lost.
    """
    lines: List[Tuple[str, str]] = []
    state = dict(prev) if isinstance(prev, dict) else _narrator_initial_state()
    for key, value in _narrator_initial_state().items():
        state.setdefault(key, value)

    phase = str(getattr(snap, "phase", "") or "")
    iteration = int(getattr(snap, "iteration", 0) or 0)
    max_iters = int(getattr(snap, "max_iters", 0) or 0)
    routed_done = int(getattr(snap, "routed_done", 0) or 0)
    routed_total = int(getattr(snap, "routed_total", 0) or 0)
    throughput = float(getattr(snap, "throughput_per_sec", 0.0) or 0.0)
    current_net = str(getattr(snap, "current_net", "") or "")
    message = str(getattr(snap, "message", "") or "").strip()

    prev_phase = str(state.get("phase", "") or "")
    prev_iteration = int(state.get("iteration", 0) or 0)
    prev_routed_done = int(state.get("routed_done", 0) or 0)
    prev_message = str(state.get("message", "") or "")
    last_tick_at = float(state.get("last_tick_at", 0.0) or 0.0)
    stage_changed = phase != prev_phase
    tick_due = (now - last_tick_at) >= _NARRATOR_TICK_INTERVAL
    # A round whose end line is already out gets no "第 N 轮" or "正在布" line:
    # on a small board a whole round can start and end between two passes.
    round_over = finished_round is not None and finished_round >= iteration

    # -- stage change ---------------------------------------------------
    postponed = False
    if stage_changed:
        if phase in ("idle", "done"):
            # Tracker markers, not engine activity: the job's own lifecycle
            # lines (`任务开始` / `布线完成`) cover them and "开始：idle"
            # would be pure console noise. Keep the previous phase in the
            # state so a real stage change is still detected on a later pass.
            postponed = True
        elif phase == "pathfinder":
            # `start_stage("pathfinder")` runs before the first `start_round`,
            # so `max_iters` may still be 0 on the very first snapshot. Hold
            # the announcement until the round data exists instead of emitting
            # a bare "开始：pathfinder" (keep prev_phase in the state so the
            # change is re-detected on the next pass).
            if max_iters > 0 and round_over:
                lines.append(("stage", "开始：GPU 寻路"))
            elif max_iters > 0:
                lines.append(("stage", f"开始：GPU 寻路 · 第 {iteration:,}/{max_iters:,} 轮"
                                       f" · {routed_total:,} 条飞线"))
            else:
                postponed = True
        else:
            label = _NARRATOR_STAGE_LABELS.get(phase, phase)
            lines.append(("stage", "开始：" + label))

    # -- pathfinder rounds ------------------------------------------------
    if phase == "pathfinder":
        if (not stage_changed and iteration != prev_iteration and max_iters > 0
                and not round_over):
            lines.append(("stage", f"第 {iteration:,}/{max_iters:,} 轮 · {routed_total:,} 条飞线"))
        if (routed_done != prev_routed_done and routed_done > 0 and tick_due
                and not round_over):
            # No conflict count here: the line must stay short enough for the
            # 340 px console, and the live count is shown in the progress block.
            lines.append(("tick", f"正在布 {current_net} · {routed_done:,}/{routed_total:,}"
                                  f" · {throughput:.0f} 条/秒"))
            prev_routed_done = routed_done
            last_tick_at = now
    elif (message and phase not in ("idle", "done") and message != prev_message
          and tick_due):
        # -- other stages: translate the engine's English progress message --
        label = _NARRATOR_MESSAGE_LABELS_LOWER.get(message.lower(), message)
        lines.append(("tick", label))
        prev_message = message
        last_tick_at = now

    state.update({"phase": prev_phase if postponed else phase,
                  "iteration": iteration, "routed_done": prev_routed_done,
                  "message": prev_message, "last_tick_at": last_tick_at})
    return [(level, text) for level, text in lines if text], state


class _ProgressStageTap:
    """Lock-free recorder of stage changes, fed from the engine thread.

    A `ProgressTracker(on_change=...)` callback runs while the tracker lock is
    held, so this callable takes no lock of its own: it compares the phase with
    the last one it saw and appends to a deque (an atomic ``append``). The
    narrator thread drains that deque later. This is the only way a stage that
    lasts a few milliseconds (constraints, fan-out on a small board) can still
    be announced; polling for it would miss it.
    """

    def __init__(self) -> None:
        self.pending: "collections.deque[str]" = collections.deque()
        self._phase = ""

    def __call__(self, snap: Any) -> None:
        try:
            phase = str(getattr(snap, "phase", "") or "")
            if phase and phase != self._phase:
                self._phase = phase
                self.pending.append(phase)
        except Exception:  # noqa: BLE001 - never break the engine thread
            pass

    def drain(self) -> List[str]:
        """Return and clear the phases recorded since the last drain."""
        out: List[str] = []
        while True:
            try:
                out.append(self.pending.popleft())
            except IndexError:
                return out


class _JobNarrator(threading.Thread):
    """Per-job daemon thread translating progress into console lines.

    Stage changes come from the job's `_ProgressStageTap` (lock-free) and
    everything else from polling ``snapshot()`` every 0.25 s. Neither path
    holds the tracker lock while taking ``job.lock``: doing that could
    deadlock against the ``/api/status`` handler, which takes them in the
    other order. Every failure is contained; the thread can never raise into
    the routing worker or the HTTP handlers.
    """

    def __init__(self, job: JobState) -> None:
        super().__init__(name=f"gpurouter-narrator-{job.job_id[:8]}", daemon=True)
        self._job = job
        self._state = _narrator_initial_state()
        self._pathfinder_pending = False
        self._flushed = False
        self._tick_lock = threading.Lock()

    def run(self) -> None:
        """Poll until the job leaves queued/routing, then emit one final pass."""
        try:
            while True:
                time.sleep(0.25)
                try:
                    with self._job.lock:
                        job_state = self._job.state
                except Exception:  # noqa: BLE001 - job torn down
                    return
                if job_state not in ("queued", "routing"):
                    break
                self._tick()
            if not self._flushed:
                self._tick()  # the worker did not get to flush: last stage must not be lost
        except Exception:  # pragma: no cover - never propagate from a thread
            pass

    def flush(self) -> None:
        """Final pass, run by the worker right before its closing line.

        Keeps the order deterministic: the last stage lines land before
        `布线完成` / `布线失败` instead of racing with it. Never raises.
        """
        try:
            self._tick()
            self._flushed = True
        except Exception:  # noqa: BLE001 - narration is optional
            pass

    def _tick(self) -> None:
        """One narration pass: stage changes -> snapshot -> lines -> events."""
        with self._tick_lock:
            self._tick_locked()

    def _tick_locked(self) -> None:
        progress = self._job.progress
        if progress is None:
            return
        pre = self._drain_stage_tap()
        try:
            snap = progress.snapshot()
        except Exception:  # noqa: BLE001
            snap = None
        try:
            with self._job.lock:
                finished_round: Optional[int] = self._job.iteration
            if snap is None:
                lines: List[Tuple[str, str]] = []
            else:
                lines, self._state = narrator_lines(
                    self._state, snap, time.monotonic(), finished_round)
        except Exception:  # noqa: BLE001
            lines = []
        if self._pathfinder_pending and self._state.get("phase") == "pathfinder":
            self._pathfinder_pending = False  # announced by narrator_lines on this pass
        for level, text in pre + lines:
            append_log_event(self._job, level, text)

    def _drain_stage_tap(self) -> List[Tuple[str, str]]:
        """Turn the stages the tap recorded since the last pass into lines."""
        tap = getattr(self._job, "stage_tap", None)
        out: List[Tuple[str, str]] = []
        if tap is None:
            return out
        try:
            for phase in tap.drain():
                if phase in ("idle", "done"):
                    continue
                if phase == "pathfinder":
                    # `narrator_lines` announces it on this pass, as soon as
                    # the round data exists (see its postponed start).
                    self._state["phase"] = ""
                    self._pathfinder_pending = True
                    continue
                if self._pathfinder_pending:
                    # Path-finding was already over when this pass ran.
                    out.append(("stage", "开始：GPU 寻路"))
                    self._pathfinder_pending = False
                out.append(("stage", "开始：" + _NARRATOR_STAGE_LABELS.get(phase, phase)))
                self._state["phase"] = phase
        except Exception:  # noqa: BLE001
            return []
        return out


# ---------------------------------------------------------------------------
# Optional S3-2 integration points (dual-mode constraints + LLM copilot)
# ---------------------------------------------------------------------------


def _resolve_csv_constraints_loader() -> Optional[Callable[..., ConstraintsSet]]:
    """Return the S3-2 customer constraint loader (accepts both CSV and JSON)."""
    try:
        from .io.constraint_loader import load_customer_constraints

        return load_customer_constraints
    except Exception:
        return None


def _resolve_llm_copilot() -> Optional[type]:
    """Return the S3-2 BYOK LLM copilot class, or None when unavailable."""
    try:
        from .plugins.llm_copilot import LLMCopilot

        return LLMCopilot
    except Exception:
        return None


def _build_llm_constraints(llm_config: Dict[str, Any], board, base: ConstraintsSet, job_dir: Path) -> ConstraintsSet:
    """方案 B: call the LLM once, cache an offline constraint JSON in the job dir, reload it."""
    copilot_cls = _resolve_llm_copilot()
    if copilot_cls is None:
        raise ValueError("LLM 约束解析插件不可用，请改用方案 A（离线约束表）或留空。")
    cfg = dict(llm_config)
    base_url = cfg.pop("api_base", None) or cfg.pop("base_url", None) or ""
    model = str(cfg.get("model") or "")
    api_key = str(cfg.get("api_key") or "")
    if not base_url or not model or not api_key:
        raise ValueError("LLM 配置缺少 api_base / model / api_key，请改用方案 A 或补全配置。")
    copilot = copilot_cls(
        base_url=str(base_url),
        model=model,
        api_key=api_key,
        provider=str(cfg.get("provider") or "openai_compatible"),
    )
    cache = job_dir / "llm_customer_constraints.json"
    copilot.generate_constraints_file(board, base, str(cache))

    loader = _resolve_csv_constraints_loader()
    if loader is None:
        raise ValueError("离线约束加载器不可用，无法回灌 LLM 生成的约束表。")
    return loader(str(cache), board, base=base)


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


class PluginBridgeHub:
    """In-memory bidirectional bridge between the loopback server and the
    installed EasyEDA Pro `.eext` extension (zero external CLI dependency).

    The extension polls ``POST /api/plugin/heartbeat`` every ~1.2 s with the
    currently open PCB document metadata and picks up any queued commands
    (``pull_dsn``, ``push_ses``, ``ripup``, ``locate_bottleneck``,
    ``clear_bottlenecks``, ``restore_snapshot``).  Results come back on
    ``POST /api/plugin/reply`` and unblock the waiting HTTP handler.
    """

    def __init__(self, ttl_sec: float = 10.0) -> None:
        self._lock = threading.Lock()
        self._ttl = float(ttl_sec)
        self._last_seen: float = 0.0
        self._meta: Dict[str, Any] = {}
        self._queue: List[Dict[str, Any]] = []
        self._pending: Dict[str, Tuple[threading.Event, Dict[str, Any]]] = {}

    def heartbeat(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            self._last_seen = now
            self._meta = {
                "project": str(payload.get("project") or "").strip(),
                "project_uuid": str(payload.get("project_uuid") or "").strip(),
                "document_type": str(payload.get("document_type") or "pcb").strip(),
                "version": str(payload.get("version") or ""),
            }
            cmds = list(self._queue)
            self._queue.clear()
            return cmds

    def is_connected(self) -> bool:
        with self._lock:
            return self._last_seen > 0 and (time.monotonic() - self._last_seen) <= self._ttl

    def status_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            connected = self._last_seen > 0 and (time.monotonic() - self._last_seen) <= self._ttl
            meta = dict(self._meta)
        if not connected:
            return {"connected": False, "boards": [], "meta": {}}
        boards = []
        if meta.get("project"):
            boards.append({
                "projectName": meta["project"],
                "projectUuid": meta.get("project_uuid", ""),
                "documentType": meta.get("document_type") or "pcb",
                "pageVisibility": "visible",
            })
        return {"connected": True, "boards": boards, "meta": meta}

    def dispatch(self, cmd: str, params: Optional[Dict[str, Any]] = None,
                 timeout_sec: float = 25.0) -> Dict[str, Any]:
        req_id = uuid.uuid4().hex[:16]
        evt = threading.Event()
        box: Dict[str, Any] = {}
        entry = {"req_id": req_id, "cmd": cmd, "params": dict(params or {})}
        with self._lock:
            if not (self._last_seen > 0 and (time.monotonic() - self._last_seen) <= self._ttl):
                return {"ok": False, "error": "plugin_not_connected",
                        "message": "嘉立创 EDA 扩展未连接，请先在嘉立创 EDA 中打开 PCB 并确认扩展已启用。"}
            self._pending[req_id] = (evt, box)
            self._queue.append(entry)
        fired = evt.wait(timeout=max(1.0, float(timeout_sec)))
        with self._lock:
            self._pending.pop(req_id, None)
        if not fired:
            return {"ok": False, "error": "plugin_timeout",
                    "message": f"等待嘉立创 EDA 扩展响应超时（{cmd}），请确认 EDA 窗口未卡住且已勾选「允许外部交互」。"}
        return dict(box)

    def complete(self, req_id: str, reply: Dict[str, Any]) -> bool:
        with self._lock:
            item = self._pending.get(req_id)
            if item is None:
                return False
            evt, box = item
            box.clear()
            box.update(reply)
            evt.set()
            return True


#: v2.2 sidebar quick actions: command name -> plugin-bridge dispatch timeout.
#: Each entry re-triggers the same extension function the EDA header menu
#: registers; `quick_route` polls a full routing run, hence the long budget.
_QUICK_ACTION_TIMEOUTS: Dict[str, float] = {
    "quick_sidebar": 30.0,
    "quick_panel": 30.0,
    "quick_dfm_safe": 60.0,
    "quick_route": 1800.0,
    "quick_mcp_access": 30.0,
}


def _locate_eext_file() -> Optional[Path]:
    """Find the bundled `.eext` extension archive in installed or repo layout."""
    env_p = os.environ.get("GPUROUTER_EEXT_PATH", "").strip()
    candidates = []
    if env_p:
        candidates.append(Path(env_p).expanduser())
    root = Path(__file__).resolve().parents[1]
    exe_dir = Path(sys.executable).resolve().parent
    candidates.extend([
        root / "plugin" / "gpurouter-lceda-plugin.eext",
        root.parent / "plugin" / "gpurouter-lceda-plugin.eext",
        exe_dir / "plugin" / "gpurouter-lceda-plugin.eext",
        exe_dir.parent / "plugin" / "gpurouter-lceda-plugin.eext",
        root / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


class WorkbenchServer(ThreadingHTTPServer):
    """Threading HTTP server carrying the workbench configuration & job table."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        handler_cls: type,
        hash_db: Path,
        jobs_dir: Path,
        key_file: Path,
        force_cpu: bool = False,
        require_beta_code: bool = False,
        default_preset: str = "humanlike",
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.hash_db = Path(hash_db)
        self.jobs_dir = Path(jobs_dir)
        self.key_file = Path(key_file)
        self.force_cpu = bool(force_cpu)
        #: Beta-code gate: off by default, on only via --require-beta-code or
        #: GPUROUTER_REQUIRE_BETA_CODE=1 (see `beta_gate_enabled`).
        self.require_beta_code = beta_gate_enabled(require_beta_code)
        #: v1.0 default routing mode for `/api/route` requests that omit
        #: `preset`; ``reference`` keeps the all-switches-off baseline.
        self.default_preset = normalize_preset(default_preset)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        (self.jobs_dir / "uploads").mkdir(parents=True, exist_ok=True)

        self._jobs: Dict[str, JobState] = {}
        self._jobs_lock = threading.Lock()
        self._uploads: Dict[str, Path] = {}
        self._uploads_lock = threading.Lock()
        self._route_lock = threading.Lock()
        self._active_job_id: Optional[str] = None
        self._probe_lock = threading.Lock()
        self._probe_status: Dict[str, Any] = {"state": "idle", "report": None, "error": ""}
        #: v2.1 pure-local snapshot / report directory overrides (tests set these).
        self.snapshots_dir: Optional[Path] = None
        self.reports_dir: Optional[Path] = None
        self.jobs_started = 0
        self.jobs_rejected = 0
        # Telemetry-only context: never allocates device memory, so it is safe
        # to poll even while another process owns the GPU.
        self._telemetry_ctx = ComputeContext(prefer_gpu=False)
        #: S4-5 four-dimensional sampler (CPU / RAM / GPU / VRAM + peaks).
        self.sampler: TelemetrySampler = get_sampler()
        #: S5-1 preloaded board (set by `--board` or the native file dialog).
        self.preloaded_board_path: Optional[str] = None
        self._preloaded_board: Optional[Any] = None
        self._preload_lock = threading.Lock()
        self.last_job_id: Optional[str] = None
        #: S6-1 cooperative stop requests; the worker checks these between
        #: stages and the sidebar never auto-writes-back a stopped job.
        self.stop_requested_jobs: Dict[str, bool] = {}
        #: Native EasyEDA Pro `.eext` extension bridge (zero external CLI).
        self.plugin_bridge = PluginBridgeHub()
        #: Optional desktop sidebar window controller (registered by sidebar_app).
        self.window_controller: Optional[Any] = None
        #: In-app GitHub Release updater cache & download state (read-only GET only).
        self.ui_prefs_path: Optional[Path] = None
        self.update_cache_ttl_sec: float = 1800.0
        self._update_lock = threading.Lock()
        self._update_cache: Optional[Dict[str, Any]] = None
        self._update_cache_at: float = 0.0
        self._update_state: Dict[str, Any] = {
            "state": "idle",
            "progress_pct": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "latest_version": "",
            "release_url": "",
            "verified": False,
            "path": "",
            "error": "",
        }
        self._update_thread: Optional[threading.Thread] = None

    # -- job table ---------------------------------------------------------

    def register_job(self, job: JobState) -> None:
        """Insert a job into the table."""
        with self._jobs_lock:
            self._jobs[job.job_id] = job
            self.last_job_id = job.job_id

    def get_job(self, job_id: str) -> Optional[JobState]:
        """Look up a job by id, or `None`."""
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def try_acquire_route_slot(self, job_id: str) -> bool:
        """Reserve the single routing slot; returns False when one is busy."""
        with self._route_lock:
            if self._active_job_id is not None:
                return False
            self._active_job_id = job_id
            self.jobs_started += 1
            return True

    def release_route_slot(self, job_id: str) -> None:
        """Release the routing slot held by `job_id`."""
        with self._route_lock:
            if self._active_job_id == job_id:
                self._active_job_id = None
        # 2026-12-22: 停止请求按 job 计，任务收尾后清掉，避免跨任务残留。
        self.stop_requested_jobs.pop(job_id, None)

    # -- uploads -----------------------------------------------------------

    def register_upload(self, upload_id: str, path: Path) -> None:
        """Remember where an uploaded file was stored."""
        with self._uploads_lock:
            self._uploads[upload_id] = path

    def resolve_upload(self, upload_id: str) -> Optional[Path]:
        """Return the stored path of an upload, verifying it stays in-tree."""
        if not UPLOAD_ID_RE.match(upload_id or ""):
            return None
        with self._uploads_lock:
            path = self._uploads.get(upload_id)
        if path is None or not path.is_file():
            return None
        try:
            path.resolve().relative_to(self.jobs_dir.resolve())
        except ValueError:
            return None
        return path

    # -- S5-1 preloaded board --------------------------------------------

    def set_preloaded_board(self, path: Optional[str]) -> bool:
        """Load and cache a board for the empty canvas (read-only).

        Args:
            path: Path to an EasyEDA `.json` / Specctra `.dsn`; `None` clears it.

        Returns:
            True when a BoardIR was cached (or intentionally cleared).
        """
        if not path:
            with self._preload_lock:
                self.preloaded_board_path = None
                self._preloaded_board = None
            return True
        candidate = Path(path).expanduser()
        if not candidate.is_file():
            return False
        try:
            board = create_default_bus().load_board(str(candidate))
        except Exception as exc:  # noqa: BLE001 - surface to the desktop API
            print(f"[ui_server] 预载板卡失败 {candidate}: {exc}", flush=True)
            return False
        with self._preload_lock:
            self._preloaded_board = board
            self.preloaded_board_path = str(candidate)
        return True

    def preloaded_canvas_board(self) -> Optional[Any]:
        """Return the cached preloaded `BoardIR`, or `None`."""
        with self._preload_lock:
            return self._preloaded_board

    # -- lifecycle ---------------------------------------------------------

    def active_job_threads(self) -> List[threading.Thread]:
        """Return currently running routing worker threads."""
        return [t for t in threading.enumerate() if t.name.startswith("gpurouter-job-")]

    def shutdown_all(self, join_timeout: float = 3.0) -> None:
        """Stop HTTP serving and give routing threads a bounded join window."""
        try:
            self.shutdown()
        except Exception:
            pass
        try:
            self.server_close()
        except Exception:
            pass
        deadline = time.monotonic() + max(0.0, float(join_timeout))
        for thread in self.active_job_threads():
            remaining = max(0.0, deadline - time.monotonic())
            if remaining > 0.0:
                thread.join(timeout=remaining)

    # -- telemetry ---------------------------------------------------------

    def gpu_telemetry(self) -> Dict[str, Any]:
        """Return the GPU block of `/api/status` (never raises)."""
        try:
            snap = self._telemetry_ctx.telemetry_snapshot().to_dict()
        except Exception:
            return {"name": "unknown", "vram_used_mb": 0.0, "vram_total_mb": 0.0, "utilization": 0.0}
        return {
            "name": snap.get("device_name", "unknown"),
            "backend": snap.get("backend", "unknown"),
            "vram_used_mb": snap.get("vram_used_mb", 0.0),
            "vram_total_mb": snap.get("vram_total_mb", 0.0),
            "utilization": snap.get("gpu_util_percent", 0.0),
            "cpu_percent": snap.get("cpu_percent", 0.0),
            "ram_used_mb": snap.get("ram_used_mb", 0.0),
            "ram_total_mb": snap.get("ram_total_mb", 0.0),
        }

    def full_telemetry(self, force: bool = False) -> Dict[str, Any]:
        """S4-5 four-dimensional telemetry (never raises)."""
        try:
            return self.sampler.sample(force=force)
        except Exception as exc:  # pragma: no cover - defensive
            return {"error": str(exc)[:200], "cpu": {}, "ram": {}, "gpu": {}, "vram": {}}

    # -- beta gate ---------------------------------------------------------

    @property
    def beta_gate(self) -> bool:
        """Whether the beta-code gate is active for this server instance."""
        return bool(self.require_beta_code)

    def is_activated(self, provided: Optional[str] = None) -> bool:
        """Return True when routing is allowed to start.

        With the gate off (the default) every request is allowed regardless of
        any invite code; with the gate on the code must verify against the
        configured hash database.
        """
        if not self.require_beta_code:
            return True
        ok, _msg, _meta = self.verify_code(provided)
        return bool(ok)

    def make_license_policy(self, beta_code: Optional[str] = None) -> Any:
        """Build the engine license policy for a routing job.

        Gate off (default): ``DevUnrestrictedPolicy`` -- offline, fully unlocked,
        no code required. Gate on: the existing ``BetaCodeLicensePolicy`` so the
        old invite-code enforcement is preserved byte-for-byte.
        """
        if not self.require_beta_code:
            return DevUnrestrictedPolicy()
        return BetaCodeLicensePolicy(beta_code=beta_code, hash_db_path=self.hash_db)

    def effective_code(self, provided: Optional[str] = None) -> str:
        """Return the invite code to verify: explicit request code, else saved."""
        if provided is not None and str(provided).strip():
            return str(provided).strip()
        return load_saved_code(self.key_file)

    def verify_code(self, provided: Optional[str] = None) -> Tuple[bool, str, Dict[str, Any]]:
        """Verify an invite code against the configured hash database."""
        code = self.effective_code(provided)
        if not code:
            return False, "尚未输入内测邀请码，请先激活后再开始布线。", {}
        return verify_beta_code(code, self.hash_db)


# ---------------------------------------------------------------------------
# Writeback guards (LCEDA push-last)
# ---------------------------------------------------------------------------


def _validate_structured_overrides(structured: Dict[str, Any]) -> str:
    """Shape-check the rule-manager keys of ``rule_overrides``; "" = valid."""
    checks = (
        ("disabled_layers", lambda v: isinstance(v, list) and all(
            isinstance(x, (int, str)) and not isinstance(x, bool) for x in v),
         "disabled_layers 必须是层号或层名数组"),
        ("layer_directions", lambda v: isinstance(v, dict) and all(
            isinstance(k, (int, str)) and str(v[k]).upper() in ("H", "V", "ANY")
            for k in v), "layer_directions 必须是 {层: 'H'|'V'|'ANY'} 对象"),
        ("net_widths_mil", lambda v: isinstance(v, dict) and all(
            isinstance(k, str) and isinstance(v[k], (int, float)) and not isinstance(v[k], bool)
            and float(v[k]) > 0.0 for k in v),
         "net_widths_mil 必须是 {网络: 正数 mil 宽度} 对象"),
        ("net_skip", lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v),
         "net_skip 必须是网络名数组"),
        ("diff_pairs_override", lambda v: isinstance(v, list) and all(
            isinstance(x, (list, tuple)) and len(x) == 2
            and all(isinstance(y, str) for y in x) for x in v),
         "diff_pairs_override 必须是 [[正网, 负网], ...] 数组"),
    )
    for key, ok, message in checks:
        val = structured.get(key)
        if val is not None and not ok(val):
            return message
    return ""


def _writeback_ledger_path(jobs_dir: Path) -> Path:
    """Persistent idempotency ledger: one JSON object keyed by job id."""
    return jobs_dir / "writeback_ledger.json"


def _load_writeback_ledger(jobs_dir: Path) -> Dict[str, Any]:
    """Read the writeback ledger; corrupt/missing files mean an empty ledger."""
    try:
        data = json.loads(_writeback_ledger_path(jobs_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_writeback_ledger(jobs_dir: Path, ledger: Dict[str, Any]) -> None:
    """Best-effort atomic write of the ledger (survives a service restart)."""
    path = _writeback_ledger_path(jobs_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        # A failing ledger must not break the writeback itself; the in-memory
        # guard still protects the running process.
        pass


def _ses_wire_via_counts(ses_path: Path) -> Tuple[Optional[int], Optional[int]]:
    """Count ``(wire ...)`` and ``(via ...)`` records in a Specctra SES file.

    Each ``(wire`` record corresponds to one routed segment the import will
    create on the canvas; each ``(via`` record to one via.  The numbers are
    taken from the SES the engine actually wrote, so they are the exact
    expected post-import counts (independent of the CLI's optimistic "ok").
    """
    try:
        text = ses_path.read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeDecodeError):
        return None, None
    return len(re.findall(r"\(wire\b", text)), len(re.findall(r"\(via\b", text))


def _snapshot_copper_counts(path: Path) -> Tuple[Optional[int], Optional[int]]:
    """Read track/via counts from an ``easyeda pcb dump`` JSON snapshot."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    copper = data.get("copper")
    if not isinstance(copper, dict):
        return None, None
    counts: List[Optional[int]] = []
    for key in ("lines", "vias"):
        value = copper.get(key)
        counts.append(len(value) if isinstance(value, list) else None)
    return counts[0], counts[1]


def _readback_copper_counts(lceda_bridge: Any, project: str, jobs_dir: Path) -> Tuple[Optional[int], Optional[int]]:
    """Dump the live board and return (track_count, via_count).

    ``easyeda pcb dump --include-copper`` is the reliable query path: the
    retest evidence used exactly this to distinguish 137/42 tracks/vias after
    a good writeback from 0/0 after a replayed one.  A separate temp file in
    the jobs dir avoids clobbering the routing snapshot.
    """
    try:
        out = jobs_dir / ("writeback_readback_" + uuid.uuid4().hex[:8] + ".json")
        rep = lceda_bridge.dump_board(project, str(out), include_copper=True)
        if not rep.get("ok"):
            return None, None
        return _snapshot_copper_counts(out)
    except Exception:  # noqa: BLE001 - readback is a guard, never a crash
        return None, None


# ---------------------------------------------------------------------------
# Live-board document helpers (LCEDA pull)
# ---------------------------------------------------------------------------


def _snapshot_component_count(path: Path) -> Optional[int]:
    """Return the component count in an ``easyeda pcb dump`` snapshot, or None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    comps = data.get("components")
    if isinstance(comps, list):
        return len(comps)
    for key in ("componentCount", "component_count", "numComponents"):
        if isinstance(data.get(key), int):
            return int(data[key])
    return None


def _real_pcb_documents(lceda_bridge: Any, project: str) -> list:
    """Names/uuids of non-PCB-open documents from ``easyeda doc ls --json``.

    The EDA opens a default empty ``PCB1_1`` alongside the real board; the CLI
    ``doc ls`` inventory is the authoritative source of every openable PCB.
    Best effort: when the command or JSON shape is unavailable, returns [] and
    the caller keeps the original active document.
    """
    # --project is mandatory when the daemon has more than one connector
    # window: without it the CLI refuses with "2 windows connected" and the
    # empty-board branch silently degrades.  Use the bridge's own _project_args
    # helper so the flag is built exactly as everywhere else.
    args = ["doc", "ls"]
    try:
        args.extend(lceda_bridge._project_args(project))
    except Exception:  # noqa: BLE001 - keep the documented fallback
        args.extend(["--project", project])
    args.append("--json")
    payload: Dict[str, Any] = {}
    try:
        run = lceda_bridge._run(args, timeout=20.0)
        if run.get("ok"):
            parsed = json.loads(run.get("stdout") or "{}")
            if isinstance(parsed, dict):
                payload = parsed
    except Exception:  # noqa: BLE001 - CLI/JSON issues must not break a pull
        payload = {}
    rows: list = []
    for key in ("documents", "docs", "pages", "results"):
        value = payload.get(key)
        if isinstance(value, list):
            rows.extend(value)
    out: list = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        kind = str(row.get("type") or row.get("documentType") or row.get("docType") or "").lower()
        name = str(row.get("name") or row.get("documentName") or row.get("title") or "")
        uuid = str(row.get("uuid") or row.get("documentUuid") or "")
        if "pcb" in kind and (name or uuid):
            out.append(name or uuid)
    # With no --project and multiple connected windows, `doc ls` is ambiguous.
    # Enumerate each window from the live health probe and query it by window
    # id, so the caller still sees every PCB document before choosing.
    if not out and not str(project or "").strip():
        try:
            health = lceda_bridge.health()
        except Exception:  # noqa: BLE001
            health = {}
        for window in health.get("windows", []) or []:
            wid = str(window.get("windowId") or "")
            if not wid:
                continue
            try:
                per = lceda_bridge._run(["doc", "ls", "--window", wid, "--json"], timeout=20.0)
                if not per.get("ok"):
                    continue
                payload = json.loads(per.get("stdout") or "{}")
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(payload, dict):
                continue
            for key in ("documents", "docs", "pages", "results"):
                value = payload.get(key)
                if not isinstance(value, list):
                    continue
                for row in value:
                    if not isinstance(row, dict):
                        continue
                    kind = str(row.get("type") or row.get("documentType") or row.get("docType") or "").lower()
                    name = str(row.get("name") or row.get("documentName") or row.get("title") or "")
                    uuid = str(row.get("uuid") or row.get("documentUuid") or "")
                    if "pcb" in kind and (name or uuid):
                        out.append(name or uuid)
    return out


# ---------------------------------------------------------------------------
# Background routing worker
# ---------------------------------------------------------------------------


def _board_log_line(board: Any) -> str:
    """Describe the loaded board for the console (best-effort, never raises)."""
    try:
        name = str(getattr(board, "name", "") or "")
        layers = getattr(board, "layers", None)
        nets = getattr(board, "nets", None)
        layer_count = len(layers) if layers is not None else 0
        net_count = len(nets) if nets is not None else 0
        if name and layer_count and net_count:
            return f"板图：{name} · {layer_count} 层 · {net_count} 个网络"
        if name:
            return f"板图：{name}"
    except Exception:  # noqa: BLE001 - a broken attribute must not fail the job
        pass
    return "板图已读取"


def _done_log_line(completion_pct: Any, result_stats: Dict[str, Any],
                   drc: Optional[Dict[str, Any]], ses_warnings: int,
                   elapsed: float) -> str:
    """Render the `布线完成 …` console summary (pure, never raises)."""
    try:
        pct = float(completion_pct) if completion_pct is not None else 0.0
        vias = int(result_stats.get("vias", 0) or 0)
        clearance = int((drc or {}).get("clearance_error", 0) or 0)
        dangling = int((drc or {}).get("dangling_copper", 0) or 0)
        total_sec = max(0, int(round(float(elapsed))))
        minutes, seconds = total_sec // 60, total_sec % 60
        return (f"布线完成 · 布通率 {pct:.1f}% · 过孔 {vias}"
                f" · ExactDRC Clearance {clearance} / Dangling {dangling}"
                f" / SES 警告 {int(ses_warnings)} · 用时 {minutes} 分 {seconds} 秒")
    except Exception:  # noqa: BLE001
        return "布线完成"


def _run_routing_job(server: WorkbenchServer, job: JobState) -> None:
    """Execute one routing job end-to-end (runs on a daemon thread)."""
    sink = _JobLogSink(job)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    worker_ident = threading.get_ident()
    narrator: Optional[_JobNarrator] = None
    saved_env = dict(os.environ)
    rule_mgr_summary: Optional[Dict[str, Any]] = None

    def _flush_narrator() -> None:
        if narrator is not None:
            narrator.flush()

    try:
        # v1.0 preset: apply the job's resolved switch snapshot to this worker
        # thread's process environment (Python's os.environ is process-global,
        # so the single route slot keeps jobs isolated).  `reference` leaves
        # zero GPUROUTER_* variables, byte-for-byte identical to baseline.
        apply_preset(job.preset, job.preset_env, clear_baseline=True)
        append_log_event(job, "sys", "任务开始 · 任务号 " + job.job_id[:8])
        sink.open()
        job.job_dir.mkdir(parents=True, exist_ok=True)
        with job.lock:
            job.state = "routing"
            job.stage = "loading"
        sys.stdout = _ThreadScopedTee(original_stdout, sink, worker_ident)  # type: ignore[assignment]
        # The engine's per-round diagnostic goes to stderr; mirror that stream
        # too so the console shows every round and the counters stay current.
        if job.console_log:
            sys.stderr = _ThreadScopedStderrTee(original_stderr, sink, worker_ident)  # type: ignore[assignment]
            narrator = _JobNarrator(job)
            try:
                narrator.start()
            except Exception:  # noqa: BLE001 - narration is optional
                narrator = None

        # Compatibility: real WorkbenchServer instances expose
        # make_license_policy(); keep the original construction for server
        # objects that don't (e.g. the minimal stubs used by tests).
        maker = getattr(server, "make_license_policy", None)
        if callable(maker):
            policy = maker(job.beta_code)
        else:
            policy = BetaCodeLicensePolicy(beta_code=job.beta_code, hash_db_path=server.hash_db)
        cfg = EngineConfig(
            pitch_mil=job.pitch_mil,
            via_cost=job.via_cost,
            max_iters=job.max_iters,
            prefer_gpu=job.prefer_gpu,
            run_exact_drc=True,
            strict_legalize=True,
            post_smooth=job.post_smooth,
            rule_overrides=job.rule_overrides,
            corner_style=job.corner_style,
            dfm_safe=job.dfm_safe,
            speed_mode=job.speed_mode,
            keep_manual_routes=job.keep_manual_routes,
            adaptive_width=job.adaptive_width,
            copper_oz=job.copper_oz,
            temp_rise_c=job.temp_rise_c,
            per_net_widths_mil=job.per_net_widths_mil,
            diff_length_match=job.diff_length_match,
            via_cost_scale=job.via_cost_scale,
            auto_widen_power=job.auto_widen_power,
            auto_widen_signal=job.auto_widen_signal,
            ignore_pour_connectivity=job.ignore_pour_connectivity,
            final_legalize=job.final_legalize,
        )
        bus = create_default_bus()
        bus.add_listener(_JobProgressListener(job))
        # v2.2 Plan A: non-default engines dispatch through the plugin layer;
        # the default engine keeps the exact v2.1 construction (zero change).
        plugin_engine = None
        if job.engine_id and job.engine_id != DEFAULT_ENGINE_ID:
            plugin_engine = get_engine_registry().get(job.engine_id)
            if plugin_engine is None:
                raise ValueError(f"未知布线引擎：{job.engine_id}")
            append_log_event(job, "info", f"布线引擎：{job.engine_id}")
        else:
            if RoutingEngine is None:
                raise ImportError(
                    "[gpurouter] 闭源默认引擎未安装且 engines/reference_stub 回退不可用，"
                    "无法在本检出上路由默认引擎；请安装 GPURouter-v*.Setup.exe，或下载 "
                    "gpurouter-default-engine-cp312-win_amd64.zip 解压到 gpurouter/ 目录。"
                )
            engine = RoutingEngine(config=cfg, license_policy=policy, plugin_bus=bus,
                                   progress=job.progress)

        from .io import load_easyeda_json as _load_easyeda_json
        from .io.dsn_io import load_dsn as _load_dsn
        if str(job.board_path).lower().endswith(".dsn"):
            board = _load_dsn(job.board_path, keep_existing_wiring=job.keep_manual_routes)
        else:
            board = _load_easyeda_json(job.board_path, keep_locked_copper=job.keep_manual_routes)
        with job.lock:
            job.board = board
        append_log_event(job, "info", _board_log_line(board))

        constraints = ConstraintsSet.from_board_defaults(board)
        # v2.2 rule manager: map structured overrides onto the public
        # ConstraintsSet / EngineConfig contracts (closed engine untouched).
        if job.structured_rule_overrides:
            rule_mgr_summary = constraints.apply_rule_manager_overrides(
                board, job.structured_rule_overrides)
            net_widths = rule_mgr_summary.get("net_widths_mil") or {}
            if net_widths:
                merged = dict(cfg.per_net_widths_mil or {})
                merged.update({str(k): float(v) for k, v in net_widths.items()})
                cfg.per_net_widths_mil = merged
            append_log_event(job, "info",
                             "规则管理覆盖已应用：" + json.dumps(rule_mgr_summary, ensure_ascii=False))
        if job.constraints_path:
            low = job.constraints_path.lower()
            if not (low.endswith(".json") or low.endswith(".csv")):
                raise ValueError("约束文件仅支持 .json 或 .csv")
            loader = _resolve_csv_constraints_loader()
            if loader is None:
                raise ValueError("离线约束加载器不可用，请改用系统生成的默认约束。")
            constraints = loader(job.constraints_path, board, base=constraints)
        elif job.llm_config:
            constraints = _build_llm_constraints(job.llm_config, board, constraints, job.job_dir)

        if plugin_engine is not None:
            # Framework license_guard precheck (2026-12-27 adjudication): the
            # production policy from make_license_policy() -- the exact /api/route
            # caliber -- plus the job progress callback are bound explicitly
            # before ANY engine (community plugin or default adapter) is called.
            from .core.plugin_bus import license_preflight
            license_preflight(policy, board)
            bind_runtime = getattr(plugin_engine, "bind_runtime", None)
            if callable(bind_runtime):
                bind_runtime(license_policy=policy, progress=job.progress)
            result = plugin_engine.route(board, constraints, cfg, bus)
        else:
            result = engine.route_board(board, constraints)
        with job.lock:
            job.result = result

        ses_path = job.job_dir / "routed.ses"
        ses_stats = export_ses(
            str(ses_path),
            board,
            result,
            include_fixed=bool(job.keep_manual_routes and (board.fixed_tracks or board.fixed_vias)),
        )

        # Independent audit: re-import the emitted file and re-run the referee.
        audit_result, ses_warnings = load_ses(str(ses_path), board)
        audit_report = check_board_drc(board, audit_result, include_fixed=False)

        manual_locked_tracks = len(board.fixed_tracks) if job.keep_manual_routes else 0
        manual_locked_vias = len(board.fixed_vias) if job.keep_manual_routes else 0
        manual_preserved: Optional[bool] = None
        manual_lock_warning = ""
        if job.keep_manual_routes and (manual_locked_tracks or manual_locked_vias):
            from .engine.manual_lock import verify_manual_preserved

            mver = verify_manual_preserved(board.fixed_tracks, board.fixed_vias, audit_result, board=board)
            manual_preserved = bool(mver.get("ok", False))
            if not manual_preserved:
                manual_lock_warning = (
                    f"检测到人工走线/过孔未完整保留（走线 {mver.get('tracks_preserved', 0)}/{manual_locked_tracks}"
                    f" · 过孔 {mver.get('vias_preserved', 0)}/{manual_locked_vias}），已拦截自动清线回写。"
                )

        routing_stats = dict(result.telemetry.get("routing", {}) or {})
        adaptive_stats = result.telemetry.get("adaptive_width")
        diff_stats = result.telemetry.get("diff_length_match")
        # S6 result statistics for the sidebar's result KPIs (the old page read
        # `s.drc.vias`, which `_drc_payload` never carried, so vias never showed).
        result_stats = {
            "vias": len(getattr(audit_result, "vias", []) or []),
            "tracks": len(getattr(audit_result, "tracks", []) or []),
            "routed_tasks": routing_stats.get("routed_tasks"),
            "total_tasks": routing_stats.get("total_tasks"),
        }
        report: Dict[str, Any] = {
            "job_id": job.job_id,
            "created_utc": _now_utc_iso(),
            "board": board.summary_dict(),
            "board_path": job.board_path,
            "constraints_path": job.constraints_path,
            "config": {
                "pitch_mil": job.pitch_mil,
                "via_cost": job.via_cost,
                "max_iters": job.max_iters,
                "prefer_gpu": job.prefer_gpu,
                "strict_legalize": True,
                "run_exact_drc": True,
                "adaptive_width": bool(job.adaptive_width),
                "copper_oz": job.copper_oz,
                "temp_rise_c": job.temp_rise_c,
                "diff_length_match": job.diff_length_match,
            },
            "preset": job.preset,
            "preset_env": dict(job.preset_env),
            "engine_id": job.engine_id,
            "rule_manager": rule_mgr_summary,
            "adaptive_width_enabled": bool(job.adaptive_width),
            "diff_length_match_enabled": job.diff_length_match,
            "adaptive_width_stats": adaptive_stats,
            "diff_length_match_stats": diff_stats,
            "manual_locked_tracks": manual_locked_tracks,
            "manual_locked_vias": manual_locked_vias,
            "manual_preserved": manual_preserved,
            "manual_lock_warning": manual_lock_warning,
            "license": {
                "tier": policy.capabilities().tier_name,
                "max_layers": policy.capabilities().max_layers,
            },
            "ses": ses_stats,
            "telemetry": result.telemetry,
            "post_smooth": result.telemetry.get("post_smooth", routing_stats.get("post_smooth")),
            "drc": _drc_payload(result.drc_report),
            "ses_audit": {
                "warnings": len(ses_warnings),
                "warnings_sample": ses_warnings[:10],
                "tracks_loaded": len(audit_result.tracks),
                "vias_loaded": len(audit_result.vias),
                "drc": _drc_payload(audit_report, ses_warnings=len(ses_warnings)),
            },
            "unrouted_pairs": [list(p) for p in result.unrouted_pairs],
        }
        report_path = job.job_dir / "report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        with job.lock:
            job.total_tasks = routing_stats.get("total_tasks")
            job.routed_tasks = routing_stats.get("routed_tasks")
            job.completion_pct = routing_stats.get("completion_pct")
            job.unrouted_pairs = len(result.unrouted_pairs)
            job.drc = _drc_payload(audit_report, ses_warnings=len(ses_warnings))
            job.result_stats = result_stats
            job.adaptive_width_stats = adaptive_stats
            job.diff_match_stats = diff_stats
            job.manual_locked_tracks = manual_locked_tracks
            job.manual_locked_vias = manual_locked_vias
            job.manual_preserved = manual_preserved
            job.manual_lock_warning = manual_lock_warning
            job.ses_path = ses_path
            job.report_path = report_path
            job.state = "done"
            job.stage = "done"
            job.finished_at = time.time()
        _flush_narrator()
        try:
            drc_obj = job.drc or {}
            if (
                drc_obj.get("clearance_error") == 0
                and drc_obj.get("dangling_copper") == 0
                and drc_obj.get("warnings") == 0
            ):
                from .updater import record_route_success

                record_route_success(getattr(server, "ui_prefs_path", None))
        except Exception:  # noqa: BLE001 - UI preference must never break a job
            pass
        append_log_event(job, "ok", _done_log_line(
            job.completion_pct, result_stats, job.drc,
            len(ses_warnings), job.elapsed_sec()))
    except LicenseError as exc:
        with job.lock:
            job.state = "error"
            job.stage = "license"
            job.error = str(exc)
            job.finished_at = time.time()
        _flush_narrator()
        sink.feed(f"[license-error] {exc}\n")
        append_log_event(job, "err", "布线失败：" + str(exc))
    except RoutingCancelled as exc:
        # 面板「停止」：在轮次边界安全停下，不写 SES、不标 error。
        with job.lock:
            job.state = "cancelled"
            job.stage = "cancelled"
            job.error = str(exc)
            job.finished_at = time.time()
        _flush_narrator()
        sink.feed(f"[stopped] {exc}\n")
        append_log_event(job, "warn", "已安全停止：" + str(exc))
    except Exception as exc:  # noqa: BLE001 - surface every failure to the UI
        detail = traceback.format_exc()
        with job.lock:
            job.state = "error"
            job.stage = "error"
            job.error = f"{type(exc).__name__}: {exc}"
            job.finished_at = time.time()
        _flush_narrator()
        sink.feed(f"[error] {type(exc).__name__}: {exc}\n{detail}\n")
        append_log_event(job, "err",
                         "布线失败：" + f"{type(exc).__name__}: {exc}")
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        sys.stdout = original_stdout  # type: ignore[assignment]
        sys.stderr = original_stderr  # type: ignore[assignment]
        sink.close()
        server.release_route_slot(job.job_id)


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class WorkbenchRequestHandler(BaseHTTPRequestHandler):
    """REST handler for the local workbench (stdlib only, loopback only)."""

    server_version = "GPURouterWorkbench/1.0"
    protocol_version = "HTTP/1.1"

    # -- plumbing ----------------------------------------------------------

    @property
    def app(self) -> WorkbenchServer:
        """Typed accessor for the owning server instance."""
        return self.server  # type: ignore[return-value]

    def log_message(self, fmt: str, *args: Any) -> None:
        """Quiet access log: polling `/api/status` at 1 Hz must not spam stderr."""
        path = getattr(self, "path", "")
        if path.startswith("/api/status") or path.startswith("/api/canvas") or path in ("/favicon.ico",):
            return
        if sys.stderr is None:  # started without a console (pythonw): nothing to log to
            return
        sys.stderr.write(f"[ui_server] {self.address_string()} {fmt % args}\n")

    def _cors_headers(self) -> Dict[str, str]:
        """CORS for the EDA iframe: only loopback origins, any loopback port.

        ``eda.sys_ClientUrl.request`` needs the target site to allow CORS.
        The extension iframe runs on the EDA's own origin, so it sends
        ``Origin: http://127.0.0.1:<port>``.  Reflect that origin only when the
        host is exactly 127.0.0.1 (never a hostname, suffix or wildcard).
        """
        origin = str(self.headers.get("Origin", "") or "").strip()
        match = re.fullmatch(r"http://127\.0\.0\.1:\d+", origin)
        if not match:
            return {}
        return {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Methods": "GET, POST, HEAD, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Accept",
            "Vary": "Origin",
        }

    def _send_bytes(
        self,
        payload: bytes,
        status: int = HTTPStatus.OK,
        content_type: str = "application/octet-stream",
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        """Write a complete response with an explicit `Content-Length`."""
        try:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in self._cors_headers().items():
                self.send_header(key, value)
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_OPTIONS(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        """Answer the CORS preflight that sys_ClientUrl.request may send."""
        self._send_bytes(b"", status=HTTPStatus.NO_CONTENT)

    def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        """Serialise `obj` as UTF-8 JSON and send it."""
        body = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        self._send_bytes(body, status=status, content_type="application/json; charset=utf-8")

    def _send_json_compact(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        """Send whitespace-free JSON (used by the 60 fps canvas endpoint)."""
        self._send_bytes(
            json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            status=status,
            content_type="application/json; charset=utf-8",
        )

    def _read_body(self, limit: int) -> Tuple[Optional[bytes], int]:
        """Read at most `limit` bytes of the request body.

        Returns:
            `(body, content_length)`. `body` is `None` when the declared length
            exceeds `limit` (the caller must answer 413); the oversized body is
            drained so the client is not left with a broken pipe.
        """
        # Chunked framing has no Content-Length: de-chunk it first (EDA POSTs).
        if "chunked" in str(self.headers.get("Transfer-Encoding", "") or "").lower():
            return self._read_chunked_body(limit)
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            return b"", 0
        if length < 0:
            return b"", 0
        if length > limit:
            self._drain(min(length, MAX_DRAIN_BYTES))
            return None, length
        return self.rfile.read(length) if length else b"", length

    def _read_chunked_body(self, limit: int) -> Tuple[Optional[bytes], int]:
        """Read a ``Transfer-Encoding: chunked`` body; same contract as `_read_body`.

        The EDA shell (client 4.1.126) forwards every POST sent from the editor
        page with chunked framing and no ``Content-Length``, whichever API or
        body type the caller used.  Without this the body read as empty and the
        leftover chunk lines were parsed as the next request on the keep-alive
        connection ("Bad request syntax").
        """
        body = bytearray()
        total = 0
        drained = 0
        too_big = False
        line_limit = 1024
        while True:
            line = self.rfile.readline(line_limit)
            if not line.endswith(b"\n"):
                self.close_connection = True  # cut inside the body, or an oversized chunk header
                break
            # size in hex, optionally followed by ";ext=..." chunk extensions
            size_text = bytes(line).split(b";", 1)[0].strip()
            if not re.fullmatch(rb"[0-9A-Fa-f]{1,16}", size_text):
                self.close_connection = True  # framing is broken: never reuse it
                break
            size = int(size_text, 16)
            if size == 0:
                while True:  # optional trailer headers, ended by an empty line
                    trailer = self.rfile.readline(line_limit)
                    if not trailer.endswith(b"\n"):
                        self.close_connection = True
                        break
                    if trailer in (b"\r\n", b"\n"):
                        break
                break
            total += size
            if too_big or len(body) + size > limit:
                too_big = True
                if drained + size > MAX_DRAIN_BYTES:
                    self.close_connection = True
                    break
                drained += size
                self._drain(size)
            else:
                chunk = self.rfile.read(size)
                body += chunk
                if len(chunk) < size:
                    self.close_connection = True
                    break
            self.rfile.readline(line_limit)  # CRLF that closes this chunk
        return (None if too_big else bytes(body)), total

    def _drain(self, remaining: int) -> None:
        """Discard `remaining` bytes from the socket."""
        while remaining > 0:
            chunk = self.rfile.read(min(65536, remaining))
            if not chunk:
                break
            remaining -= len(chunk)

    def _read_json(self, limit: int = MAX_JSON_BYTES) -> Optional[Dict[str, Any]]:
        """Read and parse a JSON body; answers 400/413 on failure."""
        body, _ = self._read_body(limit)
        if body is None:
            mb = max(1, int(limit // (1024 * 1024)))
            self._send_json({"ok": False, "message": f"请求体过大（上限 {mb} MB）"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return None
        if not body:
            return {}
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json({"ok": False, "message": f"JSON 解析失败：{exc}"}, HTTPStatus.BAD_REQUEST)
            return None
        if not isinstance(data, dict):
            self._send_json({"ok": False, "message": "请求体必须是 JSON 对象"}, HTTPStatus.BAD_REQUEST)
            return None
        return data

    # -- GET ---------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        """Dispatch all read-only endpoints."""
        parsed = urllib.parse.urlsplit(self.path)
        route = parsed.path

        if route in ("/", "/index.html", "/gpurouter_workbench.html"):
            self._serve_workbench()
            return
        if route == "/sidebar":
            self._serve_sidebar()
            return
        if route == "/panel":
            self._serve_panel()
            return
        if route == "/favicon.ico":
            ico = Path(__file__).resolve().parents[1] / "assets" / "brand" / "favicon.ico"
            if ico.is_file():
                self._send_bytes(ico.read_bytes(), content_type="image/x-icon")
            else:
                self._send_bytes(b"", status=HTTPStatus.NO_CONTENT, content_type="image/x-icon")
            return
        if route == "/api/plugin/eext-info":
            eext = _locate_eext_file()
            self._send_json({
                "ok": eext is not None,
                "exists": eext is not None,
                "path": str(eext) if eext else "",
                "dir": str(eext.parent) if eext else "",
                "filename": eext.name if eext else "gpurouter-lceda-plugin.eext",
            })
            return
        if route == "/api/gpu/gate":
            from .gpu_gate import check_nvidia_gate

            gate = check_nvidia_gate()
            self._send_json({"ok": True, **gate})
            return
        if route == "/api/feedback/bundle":
            from .feedback import build_feedback_bundle

            self._send_json({
                "ok": True,
                **build_feedback_bundle(board_stats=self.app.last_board_stats if hasattr(self.app, "last_board_stats") else None),
            })
            return
        if route == "/api/mcp/config":
            from .mcp_config import build_mcp_snippets

            transport = parsed.query and "transport=http" in parsed.query
            snippets = build_mcp_snippets(
                transport="http" if transport else "stdio",
                port=self.server.server_address[1] if transport else None,
            )
            self._send_json({"ok": True, **snippets})
            return
        if route == "/api/health":
            from .gpu_gate import check_nvidia_gate

            gate = check_nvidia_gate()
            _vendor_rust_dir = Path(__file__).resolve().parents[1] / "vendor" / "v24_rust"
            self._send_json(
                {
                    "ok": True,
                    "version": __version__,
                    "vram_limit_min_gb": AUTO_VRAM_GUARD_MIN_GB,
                    "vram_limit_max_gb": AUTO_VRAM_GUARD_MAX_GB,
                    "vram_limit_default_gb": AUTO_VRAM_GUARD_DEFAULT_GB,
                    "rust_drc_ready": (_vendor_rust_dir / "gpurouter_drc_rs.dll").is_file(),
                    "rust_pf_ready": (_vendor_rust_dir / "gpurouter_pf_rs.dll").is_file(),
                    "gpu_gate": gate,
                    "beta_gate": self.app.beta_gate,
                    "hash_db": str(self.app.hash_db),
                    "hash_db_exists": self.app.hash_db.is_file(),
                    "jobs_dir": str(self.app.jobs_dir),
                    "jobs_started": self.app.jobs_started,
                    "jobs_rejected": self.app.jobs_rejected,
                    "active_job_id": self.app._active_job_id,
                    "presets": list(PRESET_NAMES),
                    "default_preset": self.app.default_preset,
                    # v2.2-r4: one connection truth for the sidebar/extension.
                    # `lceda_connected` mirrors the .eext heartbeat; the
                    # desktop sidebar shell is online when it registered a
                    # window controller with this server.
                    "lceda_connected": bool(self.app.plugin_bridge.is_connected()),
                    "desktop_sidebar": bool(getattr(self.app, "window_controller", None) is not None),
                    # v2.2 Wave 3: client-side feature detection.
                    "capabilities": {
                        "via_presets": True,
                        "auto_widen_split": True,
                        "ignore_pour_connectivity": True,
                        # v2.2 core set: single source of truth for the
                        # sidebar/panel "v2.2 布线改进（推荐）" checkbox.
                        "v22_core": True,
                        "v22_core_keys": list(V22_CORE_KEYS),
                        # v2.2 multi-source nets: single source of truth for
                        # the sidebar/panel "多源子树（过孔更少）" checkbox.
                        "v22_msn": True,
                        "v22_msn_keys": list(V22_MSN_KEYS),
                    },
                    "time_utc": _now_utc_iso(),
                }
            )
            return
        if route == "/api/license":
            self._handle_license()
            return
        if route == "/api/status":
            self._handle_status(parsed.query)
            return
        if route == "/api/canvas":
            self._handle_canvas(parsed.query)
            return
        if route == "/api/telemetry":
            self._handle_telemetry(parsed.query)
            return
        if route == "/api/dfm":
            self._handle_dfm(parsed.query)
            return
        if route == "/api/rules/ipc":
            self._handle_rules_ipc(parsed.query)
            return
        if route == "/api/probe/status":
            self._handle_probe_status()
            return
        if route == "/api/snapshot/list":
            self._handle_snapshot_list(parsed.query)
            return
        if route == "/api/update/check":
            self._handle_update_check(parsed.query)
            return
        if route == "/api/update/status":
            self._handle_update_status()
            return
        if route == "/api/star/status":
            self._handle_star_status()
            return
        if route == "/api/lceda/status":
            self._handle_lceda_status()
            return
        if route == "/api/lceda/pull":
            self._handle_lceda_pull()
            return
        if route == "/api/lceda/push":
            self._handle_lceda_push()
            return
        if route == "/api/engines":
            self._handle_engines()
            return
        if route == "/api/board/rules_preview":
            self._handle_rules_preview(parsed.query)
            return
        if route.startswith("/api/download/"):
            self._handle_download(route[len("/api/download/") :])
            return
        self._send_json({"ok": False, "message": f"未知路径：{route}"}, HTTPStatus.NOT_FOUND)

    # -- S5-6 DFM-Safe + v2.1 IPC-2152 ------------------------------------
    def _handle_dfm(self, query: str) -> None:
        """`GET /api/dfm?board_path=...&copper_oz=1&temp_rise_c=10` — factory-floor audit + IPC-2152 rules."""
        from .dfm_rules import audit_board
        from .io import load_easyeda_json
        from .io.dsn_io import load_dsn
        from .rules.ipc_width import compute_electrical_rules

        params = parse_qs(query or "")
        raw = (params.get("board_path") or [""])[0]
        if not raw:
            self._send_json({"ok": False, "message": "缺少 board_path 参数"},
                            HTTPStatus.BAD_REQUEST)
            return
        try:
            copper_oz = float((params.get("copper_oz") or ["1.0"])[0] or 1.0)
            temp_rise_c = float((params.get("temp_rise_c") or ["10.0"])[0] or 10.0)
        except (TypeError, ValueError):
            copper_oz, temp_rise_c = 1.0, 10.0
        path = Path(raw).expanduser()
        if not path.is_file():
            self._send_json({"ok": False, "message": f"板卡文件不存在：{path}"},
                            HTTPStatus.NOT_FOUND)
            return
        try:
            board = (
                load_dsn(str(path))
                if path.suffix.lower() == ".dsn"
                else load_easyeda_json(str(path))
            )
            rep = audit_board(board).as_dict()
            ipc_rules = compute_electrical_rules(board, copper_oz=copper_oz, temp_rise_c=temp_rise_c)
        except Exception as exc:  # noqa: BLE001 - report, never crash the server
            self._send_json({"ok": False, "message": f"DFM 体检失败：{exc}"},
                            HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json({"ok": True, "board_path": str(path), "dfm": rep, "ipc_rules": ipc_rules})

    def _handle_rules_ipc(self, query: str) -> None:
        """`GET /api/rules/ipc?board_path=...&copper_oz=1&temp_rise_c=10` — IPC-2152 auto rules."""
        from .io import load_easyeda_json
        from .io.dsn_io import load_dsn
        from .rules.ipc_width import compute_electrical_rules

        params = parse_qs(query or "")
        raw = (params.get("board_path") or [""])[0]
        if not raw:
            self._send_json({"ok": False, "message": "缺少 board_path 参数"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            copper_oz = float((params.get("copper_oz") or ["1.0"])[0] or 1.0)
            temp_rise_c = float((params.get("temp_rise_c") or ["10.0"])[0] or 10.0)
        except (TypeError, ValueError):
            self._send_json({"ok": False, "message": "copper_oz / temp_rise_c 必须为数字"}, HTTPStatus.BAD_REQUEST)
            return
        path = Path(raw).expanduser()
        if not path.is_file():
            self._send_json({"ok": False, "message": f"板卡文件不存在：{path}"}, HTTPStatus.NOT_FOUND)
            return
        try:
            board = load_dsn(str(path)) if path.suffix.lower() == ".dsn" else load_easyeda_json(str(path))
            ipc_rules = compute_electrical_rules(board, copper_oz=copper_oz, temp_rise_c=temp_rise_c)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "message": f"IPC-2152 规则计算失败：{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json({"ok": True, "board_path": str(path), "ipc_rules": ipc_rules})

    def _handle_probe_status(self) -> None:
        """`GET /api/probe/status` — latest 10s fast probe status & report."""
        with self.app._probe_lock:
            snap = dict(self.app._probe_status)
        self._send_json({"ok": True, **snap})

    # -- v2.1 GitHub Release updater & Star card endpoints ----------------
    def _handle_update_check(self, query: str) -> None:
        """`GET /api/update/check[?force=1]` — cached (30m) read-only release check."""
        from . import __version__
        from .updater import check_for_update, load_ui_prefs

        params = parse_qs(query or "")
        force = (params.get("force") or ["0"])[0].strip() in ("1", "true", "yes")
        now = time.monotonic()
        with self.app._update_lock:
            cached = self.app._update_cache
            cache_age = now - self.app._update_cache_at
        if not force and cached is not None and cache_age < float(self.app.update_cache_ttl_sec):
            result = dict(cached)
            from_cache = True
        else:
            result = check_for_update(current_version=__version__)
            with self.app._update_lock:
                # Never cache transient network errors for 30 min.
                if result.get("error") is None:
                    self.app._update_cache = dict(result)
                    self.app._update_cache_at = now
            from_cache = False
        prefs = load_ui_prefs(getattr(self.app, "ui_prefs_path", None))
        dismissed_ver = str(prefs.get("dismissed_update_version") or "").strip()
        latest_ver = str(result.get("latest_version") or "").strip()
        dismissed = bool(dismissed_ver and latest_ver and dismissed_ver == latest_ver)
        self._send_json({
            "ok": True,
            "cached": from_cache,
            "dismissed": dismissed,
            "dismissed_update_version": dismissed_ver,
            **result,
        })

    def _handle_update_status(self) -> None:
        """`GET /api/update/status` — live download / SHA-256 / launch state."""
        with self.app._update_lock:
            snap = dict(self.app._update_state)
        self._send_json({"ok": True, **snap})

    def _handle_update_start(self) -> None:
        """`POST /api/update/start` — background download + SHA-256 + optional launch."""
        from .updater import (
            download_and_verify_installer,
            is_allowed_github_url,
            launch_installer_upgrade,
        )

        data = self._read_json()
        if data is None:
            return
        with self.app._update_lock:
            cached = dict(self.app._update_cache) if self.app._update_cache else {}
            cur_state = str(self.app._update_state.get("state") or "idle")
        if cur_state in ("downloading", "verifying", "launching"):
            self._send_json(
                {"ok": False, "message": "更新正在进行中，请稍候。"},
                HTTPStatus.CONFLICT,
            )
            return

        installer_url = str(data.get("installer_url") or cached.get("installer_url") or "").strip()
        installer_name = str(data.get("installer_name") or cached.get("installer_name") or "").strip()
        sha256_url_raw = data.get("sha256_url") if "sha256_url" in data else cached.get("sha256_url")
        sha256_url = str(sha256_url_raw).strip() if sha256_url_raw else None
        latest_version = str(data.get("latest_version") or cached.get("latest_version") or "").strip()
        release_url = str(data.get("release_url") or cached.get("release_url") or "").strip()
        auto_launch = bool(data.get("auto_launch", True))
        dry_run = bool(data.get("dry_run", False))

        if not installer_url or not is_allowed_github_url(installer_url):
            self._send_json(
                {"ok": False, "message": "拒绝非 HTTPS 或非 GitHub 域名下载地址。"},
                HTTPStatus.BAD_REQUEST,
            )
            return
        if sha256_url and not is_allowed_github_url(sha256_url):
            self._send_json(
                {"ok": False, "message": "拒绝非 HTTPS 或非 GitHub 域名校验地址。"},
                HTTPStatus.BAD_REQUEST,
            )
            return
        if not installer_name:
            installer_name = installer_url.split("?")[0].rsplit("/", 1)[-1] or "GPURouter-Setup.exe"

        with self.app._update_lock:
            self.app._update_state = {
                "state": "downloading",
                "progress_pct": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": int(cached.get("installer_size") or 0),
                "latest_version": latest_version,
                "release_url": release_url,
                "verified": False,
                "path": "",
                "error": "",
            }

        def _worker() -> None:
            def _on_progress(done_bytes: int, total_bytes: int, pct: float) -> None:
                with self.app._update_lock:
                    self.app._update_state["downloaded_bytes"] = int(done_bytes)
                    if total_bytes > 0:
                        self.app._update_state["total_bytes"] = int(total_bytes)
                    self.app._update_state["progress_pct"] = float(pct)
                    if sha256_url and total_bytes > 0 and done_bytes >= total_bytes:
                        self.app._update_state["state"] = "verifying"

            try:
                dl = download_and_verify_installer(
                    installer_url=installer_url,
                    installer_name=installer_name,
                    sha256_url=sha256_url,
                    progress_cb=_on_progress,
                )
                with self.app._update_lock:
                    self.app._update_state["state"] = "verifying" if sha256_url else "ready"
                    self.app._update_state["progress_pct"] = 100.0
                    self.app._update_state["verified"] = bool(dl.get("verified"))
                    self.app._update_state["path"] = str(dl.get("path") or "")
                if auto_launch:
                    with self.app._update_lock:
                        self.app._update_state["state"] = "launching"
                    launch_installer_upgrade(dl["path"], dry_run=dry_run)
                else:
                    with self.app._update_lock:
                        self.app._update_state["state"] = "ready"
            except Exception as exc:  # noqa: BLE001
                with self.app._update_lock:
                    self.app._update_state["state"] = "error"
                    self.app._update_state["error"] = str(exc)[:300]

        th = threading.Thread(target=_worker, name="gpurouter-updater", daemon=True)
        with self.app._update_lock:
            self.app._update_thread = th
        th.start()
        self._send_json({"ok": True, "started": True, "state": "downloading", "latest_version": latest_version})

    def _handle_update_dismiss(self) -> None:
        """`POST /api/update/dismiss` — remember dismissed release version."""
        from .updater import dismiss_update_version

        data = self._read_json()
        if data is None:
            return
        with self.app._update_lock:
            cached_ver = str((self.app._update_cache or {}).get("latest_version") or "")
        version = str(data.get("version") or cached_ver).strip()
        if not version:
            self._send_json({"ok": False, "message": "缺少 version 参数"}, HTTPStatus.BAD_REQUEST)
            return
        prefs = dismiss_update_version(version, getattr(self.app, "ui_prefs_path", None))
        self._send_json({"ok": True, "dismissed_update_version": prefs["dismissed_update_version"]})

    def _handle_star_status(self) -> None:
        """`GET /api/star/status` — whether to display the non-intrusive Star card."""
        from .updater import REPO_WEB_URL, load_ui_prefs, should_show_star_prompt

        prefs = load_ui_prefs(getattr(self.app, "ui_prefs_path", None))
        self._send_json({
            "ok": True,
            "show_prompt": should_show_star_prompt(prefs),
            "repo_url": REPO_WEB_URL,
            "successful_routes_count": int(prefs.get("successful_routes_count", 0)),
            "star_clicked": bool(prefs.get("star_clicked", False)),
            "star_dismissed": bool(prefs.get("star_dismissed", False)),
            "star_snooze_until": float(prefs.get("star_snooze_until", 0.0)),
        })

    def _handle_star_action(self) -> None:
        """`POST /api/star/action` — handle open / later / dismiss."""
        from .updater import REPO_WEB_URL, apply_star_action, should_show_star_prompt

        data = self._read_json()
        if data is None:
            return
        action = str(data.get("action") or "").strip().lower()
        try:
            prefs = apply_star_action(action, getattr(self.app, "ui_prefs_path", None))
        except ValueError as exc:
            self._send_json({"ok": False, "message": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        self._send_json({
            "ok": True,
            "action": action,
            "repo_url": REPO_WEB_URL,
            "show_prompt": should_show_star_prompt(prefs),
            "successful_routes_count": int(prefs.get("successful_routes_count", 0)),
            "star_clicked": bool(prefs.get("star_clicked", False)),
            "star_dismissed": bool(prefs.get("star_dismissed", False)),
            "star_snooze_until": float(prefs.get("star_snooze_until", 0.0)),
        })

    def _handle_probe(self) -> None:
        """`POST /api/probe` — 10-second fast layout probe + congestion bottlenecks."""
        from .diagnostics.congestion_probe import run_fast_probe
        from .io import load_easyeda_json
        from .io.dsn_io import load_dsn

        data = self._read_json()
        if data is None:
            return
        board_path = self._resolve_input(data, "board_path", "board_upload_id")
        if isinstance(board_path, str):
            self._send_json({"ok": False, "message": board_path}, HTTPStatus.BAD_REQUEST)
            return
        if board_path is None:
            self._send_json({"ok": False, "message": "缺少板卡文件：请提供 board_path 或 board_upload_id。"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            time_budget_s = float(data.get("time_budget_s", 10.0) or 10.0)
        except (TypeError, ValueError):
            time_budget_s = 10.0
        time_budget_s = max(2.0, min(60.0, time_budget_s))
        keep_manual = bool(data.get("keep_manual_routes", True))
        prefer_gpu = bool(data.get("prefer_gpu", not self.app.force_cpu))
        if self.app.force_cpu:
            prefer_gpu = False
        raw_pitch = data.get("pitch_mil")
        pitch_mil = float(raw_pitch) if raw_pitch not in (None, "", 0) else None

        with self.app._probe_lock:
            self.app._probe_status = {"state": "running", "report": None, "error": ""}
        try:
            if str(board_path).lower().endswith(".dsn"):
                board = load_dsn(str(board_path), keep_existing_wiring=keep_manual)
            else:
                board = load_easyeda_json(str(board_path), keep_locked_copper=keep_manual)
            report = run_fast_probe(
                board=board,
                time_budget_s=time_budget_s,
                pitch_mil=pitch_mil,
                prefer_gpu=prefer_gpu,
                keep_manual_routes=keep_manual,
            )
            payload = report.as_dict()
            with self.app._probe_lock:
                self.app._probe_status = {"state": "done", "report": payload, "error": ""}
        except Exception as exc:  # noqa: BLE001
            with self.app._probe_lock:
                self.app._probe_status = {"state": "error", "report": None, "error": str(exc)}
            self._send_json({"ok": False, "message": f"快探失败：{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json({"ok": True, "probe": payload})

    def _handle_probe_locate(self) -> None:
        """`POST /api/probe/locate` — locate & highlight a congestion bottleneck on EasyEDA canvas."""
        data = self._read_json()
        if data is None:
            return

        def _opt_float(key: str) -> Optional[float]:
            raw = data.get(key)
            if raw is None or raw == "":
                return None
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return None
            return val if (val == val and abs(val) != float("inf")) else None

        x0 = _opt_float("x0_mil")
        y0 = _opt_float("y0_mil")
        x1 = _opt_float("x1_mil")
        y1 = _opt_float("y1_mil")
        raw_comps = data.get("components")
        if isinstance(raw_comps, (list, tuple)):
            components = [str(c).strip() for c in raw_comps if str(c or "").strip()][:12]
        elif isinstance(raw_comps, str) and raw_comps.strip():
            components = [c.strip() for c in re.split(r"[,/;\s]+", raw_comps) if c.strip()][:12]
        else:
            components = []
        label = str(data.get("label") or "").strip()[:160]

        has_box = None not in (x0, y0, x1, y1)
        center_mil: Optional[List[float]] = None
        if has_box:
            assert x0 is not None and y0 is not None and x1 is not None and y1 is not None
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            center_mil = [round(cx, 1), round(cy, 1)]
        comp_label = " / ".join(components)
        coord_parts = []
        if comp_label:
            coord_parts.append(comp_label)
        if center_mil is not None:
            coord_parts.append(f"({round(center_mil[0])}, {round(center_mil[1])}) mil")
        elif label:
            coord_parts.append(label)
        coord_text = " ".join(coord_parts) if coord_parts else "(未指定坐标)"

        payload: Dict[str, Any] = {
            "x0_mil": x0,
            "y0_mil": y0,
            "x1_mil": x1,
            "y1_mil": y1,
            "center_mil": center_mil,
            "label": label or coord_text,
            "components": components,
        }
        if not self.app.plugin_bridge.is_connected():
            self._send_json({
                "ok": True,
                "connected": False,
                "dispatched": False,
                "coord_text": coord_text,
                "payload": payload,
                "message": f"未连接嘉立创，已复制坐标：{coord_text}",
            })
            return

        reply = self.app.plugin_bridge.dispatch("locate_bottleneck", payload, timeout_sec=5.0)
        ok_dispatched = bool(reply.get("ok"))
        self._send_json({
            "ok": True,
            "connected": True,
            "dispatched": ok_dispatched,
            "coord_text": coord_text,
            "payload": payload,
            "bridge": reply,
            "message": (
                f"已发送至嘉立创画布定位：{coord_text}"
                if ok_dispatched
                else f"未完成画布定位，已复制坐标：{coord_text}"
            ),
        })

    def _handle_probe_clear(self) -> None:
        """`POST /api/probe/clear` — clear bottleneck highlight/selection in EasyEDA Pro."""
        if not self.app.plugin_bridge.is_connected():
            self._send_json({
                "ok": True,
                "connected": False,
                "dispatched": False,
                "message": "未连接嘉立创",
            })
            return
        reply = self.app.plugin_bridge.dispatch("clear_bottlenecks", {}, timeout_sec=5.0)
        self._send_json({
            "ok": True,
            "connected": True,
            "dispatched": bool(reply.get("ok")),
            "bridge": reply,
            "message": "已发送清除堵点高亮指令" if reply.get("ok") else str(reply.get("message") or "清除失败"),
        })

    # -- v2.1 pre-route snapshots & delivery report ------------------------
    def _handle_snapshot_save(self) -> None:
        """`POST /api/snapshot/save` — persist a pure-local pre-route/pre-ripup snapshot."""
        from .snapshots import save_snapshot

        data = self._read_json(limit=MAX_UPLOAD_BYTES)
        if data is None:
            return
        board_name = str(data.get("board_name") or data.get("project") or "board").strip() or "board"
        reason = str(data.get("reason") or "before_route").strip() or "before_route"
        dsn_text = str(data.get("dsn_text") or "")
        ses_text = str(data.get("ses_text") or "")
        copper_json = data.get("copper_json")
        track_count = data.get("track_count")
        via_count = data.get("via_count")
        try:
            tc_val = int(track_count) if track_count is not None else None
            vc_val = int(via_count) if via_count is not None else None
            summary = save_snapshot(
                board_name=board_name,
                reason=reason,
                dsn_text=dsn_text,
                ses_text=ses_text,
                copper_json=copper_json,
                track_count=tc_val,
                via_count=vc_val,
                snapshots_dir=self.app.snapshots_dir,
            )
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "message": f"保存快照失败：{exc}"}, HTTPStatus.BAD_REQUEST)
            return
        self._send_json({"ok": True, "snapshot": summary})

    def _handle_snapshot_list(self, query: str = "") -> None:
        """`GET /api/snapshot/list` — return sanitized local snapshot summaries."""
        from .snapshots import list_snapshots

        params = urllib.parse.parse_qs(query or "", keep_blank_values=True)
        board_name = (params.get("board_name") or [""])[0].strip() or None
        items = list_snapshots(snapshots_dir=self.app.snapshots_dir, board_name=board_name)
        self._send_json({"ok": True, "snapshots": items, "count": len(items)})

    def _handle_snapshot_restore(self) -> None:
        """`POST /api/snapshot/restore` — restore latest/specified snapshot via bridge or return import path."""
        from .snapshots import load_snapshot

        data = self._read_json()
        if data is None:
            return
        snapshot_id = str(data.get("snapshot_id") or data.get("id") or "").strip() or None
        board_name = str(data.get("board_name") or data.get("project") or "").strip() or None
        try:
            snap = load_snapshot(
                snapshot_id=snapshot_id,
                snapshots_dir=self.app.snapshots_dir,
                board_name=board_name,
            )
        except ValueError as exc:
            self._send_json({"ok": False, "message": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        if snap is None:
            self._send_json({
                "ok": False,
                "message": "暂无可恢复的本地快照（请先在连接嘉立创的情况下执行一次布线或清线）。",
            }, HTTPStatus.NOT_FOUND)
            return

        summary = snap.get("summary") or {}
        restore_payload: Dict[str, Any] = {
            "snapshot_id": summary.get("id"),
            "board_name": summary.get("board_name"),
            "format": summary.get("format"),
            "import_path": summary.get("import_path") or "",
            "ses_text": str(snap.get("ses_text") or ""),
            "dsn_text": str(snap.get("dsn_text") or ""),
            "copper_json": snap.get("copper_json"),
            "track_count": int(summary.get("track_count") or 0),
            "via_count": int(summary.get("via_count") or 0),
        }
        if not self.app.plugin_bridge.is_connected():
            imp = summary.get("import_path") or ""
            self._send_json({
                "ok": True,
                "connected": False,
                "dispatched": False,
                "snapshot": summary,
                "import_path": imp,
                "message": (
                    f"未连接嘉立创 EDA，可手动导入快照文件：{imp}"
                    if imp
                    else "未连接嘉立创 EDA，已定位本地快照。"
                ),
            })
            return

        reply = self.app.plugin_bridge.dispatch("restore_snapshot", restore_payload, timeout_sec=30.0)
        ok_dispatched = bool(reply.get("ok"))
        self._send_json({
            "ok": ok_dispatched,
            "connected": True,
            "dispatched": ok_dispatched,
            "snapshot": summary,
            "import_path": summary.get("import_path") or "",
            "bridge": reply,
            "message": str(
                reply.get("message")
                or ("已下发恢复快照指令至嘉立创画布" if ok_dispatched else "恢复快照失败")
            ),
        })

    def _handle_report_export(self) -> None:
        """`POST /api/report/export` — export offline HTML + Markdown delivery report."""
        from .report_export import export_delivery_report

        data = self._read_json()
        if data is None:
            return
        job_id = str(data.get("job_id") or self.app.last_job_id or "").strip()
        board_name = str(data.get("board_name") or data.get("project") or "").strip()
        open_folder = bool(data.get("open_folder", False))

        job_report: Optional[Dict[str, Any]] = None
        default_out: Optional[Path] = self.app.reports_dir
        job = self.app.get_job(job_id) if job_id else None
        if job is not None:
            if job.report_path and Path(job.report_path).is_file():
                try:
                    loaded = json.loads(Path(job.report_path).read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        job_report = loaded
                except (OSError, ValueError):
                    job_report = None
            if job_report is None:
                with job.lock:
                    job_report = {
                        "job_id": job.job_id,
                        "preset": job.preset,
                        "elapsed_sec": job.elapsed_sec(),
                        "completion_pct": job.completion_pct,
                        "routed_tasks": job.routed_tasks,
                        "total_tasks": job.total_tasks,
                        "result": job.result_stats,
                        "drc": job.drc,
                        "adaptive_width_stats": job.adaptive_width_stats,
                        "diff_length_match_stats": job.diff_match_stats,
                        "manual_locked_tracks": job.manual_locked_tracks,
                        "manual_locked_vias": job.manual_locked_vias,
                        "manual_preserved": job.manual_preserved,
                        "manual_lock_warning": job.manual_lock_warning,
                    }
            if default_out is None and job.job_dir and Path(job.job_dir).is_dir():
                default_out = Path(job.job_dir)
        elif isinstance(data.get("job_report"), dict):
            job_report = dict(data["job_report"])

        raw_out = str(data.get("output_dir") or "").strip()
        target_out: Optional[Path] = Path(raw_out).expanduser() if raw_out else default_out

        probe_report: Optional[Dict[str, Any]] = None
        if isinstance(data.get("probe_report"), dict):
            probe_report = dict(data["probe_report"])
        else:
            with self.app._probe_lock:
                pr = self.app._probe_status.get("report")
                if isinstance(pr, dict):
                    probe_report = dict(pr)

        try:
            exported = export_delivery_report(
                job_report=job_report,
                probe_report=probe_report,
                output_dir=target_out,
                board_name=board_name,
                open_folder=open_folder,
            )
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "message": f"导出交付报告失败：{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json(exported)

    # -- S5-5 嘉立创 EDA bridge -------------------------------------------
    def _handle_lceda_status(self) -> None:
        """`GET /api/lceda/status` — native plugin bridge first, legacy CLI fallback."""
        snap = self.app.plugin_bridge.status_snapshot()
        if snap.get("connected"):
            # `connected` is the one connection truth for the sidebar: the
            # extension heartbeat is live, so the dot is green and the four
            # action buttons unlock even when the board name is still empty.
            self._send_json({
                "ok": True,
                "connected": True,
                "mode": "plugin_bridge",
                "health": {"ok": True, "mode": "plugin_bridge", "windows": snap["boards"]},
                "boards": snap["boards"],
                "meta": snap.get("meta", {}),
            })
            return
        try:
            from .io import lceda_bridge
            health = lceda_bridge.health()
            boards = lceda_bridge.list_boards()
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "message": f"桥接模块不可用：{exc}"},
                            HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        # On clean user PCs without the internal `easyeda` CLI, report clean
        # waiting-for-plugin status rather than a scary `cli_not_found` error.
        if not health.get("ok") and str(health.get("error") or "").startswith("cli_not_found"):
            self._send_json({
                "ok": False,
                "mode": "plugin_bridge",
                "error": "daemon_not_found",
                "health": {"ok": False, "error": "daemon_not_found", "mode": "plugin_bridge"},
                "boards": [],
            })
            return
        self._send_json({"ok": bool(health.get("ok")), "health": health, "boards": boards})

    def _handle_lceda_pull(self) -> None:
        """`POST /api/lceda/pull {project}` — native plugin DSN pull first, legacy CLI fallback."""
        data = self._read_json()
        if data is None:
            return
        project = str(data.get("project") or "").strip()
        if not project:
            self._send_json({"ok": False, "message": "缺少 project 参数"},
                            HTTPStatus.BAD_REQUEST)
            return
        # Native EasyEDA Pro `.eext` bridge: zero external CLI dependency.
        if self.app.plugin_bridge.is_connected():
            reply = self.app.plugin_bridge.dispatch("pull_dsn", {"project": project}, timeout_sec=20.0)
            if not reply.get("ok") or not reply.get("dsn_text"):
                self._send_json(
                    {"ok": False, "error": reply.get("error") or "plugin_pull_failed",
                     "message": reply.get("message") or "从嘉立创 EDA 导出 DSN 失败，请确认当前已打开 PCB 视图。"},
                    HTTPStatus.BAD_GATEWAY,
                )
                return
            safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in project)[:48] or "board"
            out = self.app.jobs_dir / "uploads" / f"live_{safe}.dsn"
            out.parent.mkdir(parents=True, exist_ok=True)
            dsn_bytes = str(reply["dsn_text"]).encode("utf-8")
            out.write_bytes(dsn_bytes)
            self._send_json({
                "ok": True,
                "mode": "plugin_bridge",
                "board_path": str(out),
                "bytes": len(dsn_bytes),
                "project": project,
            })
            return
        try:
            from .io import lceda_bridge
            import tempfile
            safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in project)[:48]
            out_dir = Path(tempfile.gettempdir()) / "gpurouter"
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{safe}.json"
            rep = lceda_bridge.dump_board(project, str(out), include_copper=True)
            skipped: list = []
            if rep.get("ok") and (_snapshot_component_count(out) or 0) <= 0:
                for doc in _real_pcb_documents(lceda_bridge, project):
                    if doc == project:
                        continue
                    opened = lceda_bridge._run(
                        ["doc", "open", doc] + lceda_bridge._project_args(project),
                        timeout=30.0,
                    )
                    if not opened.get("ok"):
                        skipped.append(doc)
                        continue
                    candidate = lceda_bridge.dump_board(project, str(out), include_copper=True)
                    if not candidate.get("ok"):
                        skipped.append(doc)
                        continue
                    if (_snapshot_component_count(out) or 0) > 0:
                        rep = candidate
                        break
                    skipped.append(doc)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "message": f"拉取失败：{exc}"},
                            HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if not rep.get("ok"):
            self._send_json(rep, HTTPStatus.BAD_GATEWAY)
            return
        result = {"ok": True, "board_path": str(out), "bytes": rep.get("bytes"),
                  "project": project}
        if skipped:
            result["skipped_empty_documents"] = skipped
        self._send_json(result)

    def _handle_lceda_upload_dsn(self) -> None:
        """`POST /api/lceda/upload-dsn {project, dsn_text}` — direct DSN upload from plugin."""
        data = self._read_json(limit=MAX_UPLOAD_BYTES)
        if data is None:
            return
        dsn_text = str(data.get("dsn_text") or "")
        project = str(data.get("project") or "board").strip() or "board"
        if not dsn_text.strip():
            self._send_json({"ok": False, "message": "缺少 dsn_text 内容"}, HTTPStatus.BAD_REQUEST)
            return
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in project)[:48] or "board"
        out = self.app.jobs_dir / "uploads" / f"live_{safe}.dsn"
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = dsn_text.encode("utf-8")
        out.write_bytes(raw)
        self._send_json({"ok": True, "board_path": str(out), "bytes": len(raw), "project": project})

    def _handle_plugin_heartbeat(self) -> None:
        """`POST /api/plugin/heartbeat` — keep-alive from EasyEDA Pro `.eext`."""
        data = self._read_json()
        if data is None:
            return
        cmds = self.app.plugin_bridge.heartbeat(data)
        self._send_json({"ok": True, "commands": cmds})

    def _handle_plugin_reply(self) -> None:
        """`POST /api/plugin/reply` — deliver command result from EasyEDA Pro `.eext`."""
        data = self._read_json(limit=MAX_UPLOAD_BYTES)
        if data is None:
            return
        req_id = str(data.get("req_id") or "").strip()
        if not req_id:
            self._send_json({"ok": False, "message": "缺少 req_id"}, HTTPStatus.BAD_REQUEST)
            return
        matched = self.app.plugin_bridge.complete(req_id, data)
        self._send_json({"ok": True, "matched": matched})

    def _handle_plugin_open_folder(self) -> None:
        """`POST /api/plugin/open-folder` — open Explorer highlighting `.eext`."""
        eext = _locate_eext_file()
        if eext is None:
            self._send_json({"ok": False, "message": "未找到 gpurouter-lceda-plugin.eext"}, HTTPStatus.NOT_FOUND)
            return
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer.exe", "/select,", str(eext)])
            self._send_json({"ok": True, "path": str(eext), "dir": str(eext.parent)})
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "message": f"打开目录失败：{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_window_action(self, action: str) -> None:
        """`POST /api/window/{expand|collapse|toggle}` — control docked desktop sidebar.

        While the desktop sidebar shell is running it always answers
        ``{"ok": true, "desktop_sidebar": true, ...}`` and brings the existing
        window to the front; the `.eext` extension relies on that verdict to
        know the companion sidebar is already open (no in-EDA panel fallback).
        """
        ctrl = getattr(self.app, "window_controller", None)
        if ctrl is None:
            self._send_json(
                {"ok": False, "desktop_sidebar": False,
                 "message": "桌面侧边栏壳未运行"},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return
        try:
            if action == "expand":
                fn = getattr(ctrl, "expand", None)
            elif action == "collapse":
                fn = getattr(ctrl, "collapse", None)
            else:
                fn = getattr(ctrl, "toggle_collapse", None) or getattr(ctrl, "expand", None)
            if not callable(fn):
                res = {"ok": True, "desktop_sidebar": True, "message": "已展开侧边栏"}
            else:
                res = fn()
            out = dict(res) if isinstance(res, dict) else {"ok": True}
            out.setdefault("ok", True)
            out.setdefault("desktop_sidebar", True)
            if action == "expand" and out.get("ok"):
                # Bring the existing companion window forward instead of
                # letting the extension open a second in-EDA panel.
                focus = getattr(ctrl, "focus", None)
                if callable(focus):
                    try:
                        focus()
                    except Exception:  # noqa: BLE001 - focus is best-effort
                        pass
            self._send_json(out)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "desktop_sidebar": True,
                             "message": f"窗口控制失败：{exc}"},
                            HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_lceda_push(self) -> None:
        """`POST /api/lceda/push {project, ses_path}` — write back + native DRC."""
        data = self._read_json()
        if data is None:
            return
        project = str(data.get("project") or "").strip()
        ses_path = str(data.get("ses_path") or "").strip()
        if not project or not ses_path:
            self._send_json({"ok": False, "message": "缺少 project 或 ses_path"},
                            HTTPStatus.BAD_REQUEST)
            return
        if not Path(ses_path).is_file():
            self._send_json({"ok": False, "message": f"SES 不存在：{ses_path}"},
                            HTTPStatus.NOT_FOUND)
            return
        try:
            from .io import lceda_bridge
            steps = {}
            steps["rip_up"] = lceda_bridge.rip_up(project)
            steps["import"] = lceda_bridge.import_ses(project, ses_path)
            steps["pour_rebuild"] = lceda_bridge.pour_rebuild(project)
            steps["drc"] = lceda_bridge.run_drc(project)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "message": f"回写失败：{exc}"},
                            HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        ok = all(bool(steps[k].get("ok")) for k in ("import", "pour_rebuild"))
        self._send_json({"ok": ok, "project": project, "ses_path": ses_path, "steps": steps},
                        HTTPStatus.OK if ok else HTTPStatus.BAD_GATEWAY)

    def _serve_workbench(self) -> None:
        """Serve the single-file workbench page."""
        if not WORKBENCH_HTML.is_file():
            self._send_json(
                {"ok": False, "message": f"缺少前端文件：{WORKBENCH_HTML}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        payload = WORKBENCH_HTML.read_bytes()
        ctype = mimetypes.guess_type(str(WORKBENCH_HTML))[0] or "text/html"
        self._send_bytes(payload, content_type=f"{ctype}; charset=utf-8")

    # -- S6-1 sidebar / plugin thin endpoints ------------------------------
    def _serve_sidebar(self) -> None:
        """Serve the narrow right-edge sidebar shell."""
        if not SIDEBAR_HTML.is_file():
            self._send_json(
                {"ok": False, "message": f"缺少侧边栏文件：{SIDEBAR_HTML}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        payload = SIDEBAR_HTML.read_bytes()
        self._send_bytes(payload, content_type="text/html; charset=utf-8")

    def _serve_panel(self) -> None:
        """Serve the main routing panel embedded in the EDA editor."""
        if not PANEL_HTML.is_file():
            self._send_json(
                {"ok": False, "message": f"缺少面板文件：{PANEL_HTML}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        payload = PANEL_HTML.read_bytes()
        self._send_bytes(payload, content_type="text/html; charset=utf-8")

    def _handle_stop(self) -> None:
        """`POST /api/stop` — cooperative stop for the active routing job.

        The engine thread is not forcibly killed (that would leave a half-written
        SES). The request is recorded, the sidebar stops auto-pushing, and the
        engine stops at the next round boundary (2026-12-22 cooperative cancel
        checkpoint) instead of waiting for the whole run to finish.
        """
        data = self._read_json()
        if data is None:
            return
        job_id = str(data.get("job_id") or self.app._active_job_id or "").strip()
        if not job_id:
            self._send_json({"ok": False, "message": "当前没有正在运行的任务"},
                            HTTPStatus.BAD_REQUEST)
            return
        self.app.stop_requested_jobs[job_id] = True
        # S6 console: make the stop visible in the job's own log stream.
        stopped_job = self.app.get_job(job_id)
        if stopped_job is not None:
            append_log_event(stopped_job, "warn",
                             "收到停止请求：不再自动回写，引擎将在下一轮开始前安全停下")
        self._send_json({
            "ok": True,
            "job_id": job_id,
            "stop_requested": True,
            "message": "已请求安全停止：不再自动回写画布；引擎将在下一轮开始前停下（不写半成品 SES）。",
        })

    def _handle_lceda_ripup(self) -> None:
        """`POST /api/lceda/ripup {project, keep_locked, keep_vias}` — clear routed copper.

        ``keep_vias`` (default false) keeps every via on the board and only
        deletes routed tracks.  Omitted/false takes the exact pre-existing
        code path: same dispatch payload, same CLI fallback call, same reply.
        """
        data = self._read_json()
        if data is None:
            return
        project = str(data.get("project") or "").strip()
        if not project:
            self._send_json({"ok": False, "message": "缺少 project 参数"},
                            HTTPStatus.BAD_REQUEST)
            return
        keep_locked = bool(data.get("keep_locked", True))
        keep_vias = bool(data.get("keep_vias", False))
        if self.app.plugin_bridge.is_connected():
            params: Dict[str, Any] = {"project": project, "keep_locked": keep_locked}
            if keep_vias:
                # Only added when requested so the payload sent to an older
                # deployed extension stays byte-identical to before.
                params["keep_vias"] = True
            rep = self.app.plugin_bridge.dispatch("ripup", params, timeout_sec=20.0)
            self._send_json(rep, HTTPStatus.OK if rep.get("ok") else HTTPStatus.BAD_GATEWAY)
            return
        if keep_vias:
            # 5.4 review finding 1: the CLI rip-up clears vias too, so running
            # it here would betray the one thing keep_vias promises.  Refuse
            # instead; the extension path is the only one that can keep vias.
            self._send_json(
                {"ok": False, "error": "keep_vias_unsupported", "code": "PLUGIN_NOT_CONNECTED",
                 "message": "嘉立创 EDA 扩展未连接，「清线保留过孔」需要扩展支持（CLI 兜底会把过孔一起清掉），已取消，画布未改动。"},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return
        try:
            from .io import lceda_bridge
            report = lceda_bridge.rip_up(project, keep_locked=keep_locked, keep_vias=keep_vias)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"ok": False, "message": f"清线失败：{exc}"},
                            HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json(report, HTTPStatus.OK if report.get("ok") else HTTPStatus.BAD_GATEWAY)

    def _handle_lceda_quick(self) -> None:
        """`POST /api/lceda/quick {action}` — run an EDA-menu action via the plugin bridge.

        The desktop sidebar's「快捷操作」card re-triggers the five header-menu
        entries through the same extension functions, so the menu behaviour is
        unchanged.  Returns `plugin_not_connected` (503) when the `.eext`
        extension has not heartbeated recently, otherwise the extension's own
        result / error verbatim.
        """
        data = self._read_json()
        if data is None:
            return
        action = str(data.get("action") or "").strip()
        timeout_sec = _QUICK_ACTION_TIMEOUTS.get(action)
        if timeout_sec is None:
            self._send_json(
                {"ok": False, "error": "unknown_action", "code": "UNKNOWN_ACTION",
                 "message": "未知快捷操作，支持：" + "、".join(sorted(_QUICK_ACTION_TIMEOUTS))},
                HTTPStatus.BAD_REQUEST,
            )
            return
        if not self.app.plugin_bridge.is_connected():
            self._send_json(
                {"ok": False, "error": "plugin_not_connected", "code": "PLUGIN_NOT_CONNECTED",
                 "action": action,
                 "message": "嘉立创 EDA 扩展未连接，请先在嘉立创 EDA 中打开 PCB 并确认扩展已启用。"},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return
        rep = self.app.plugin_bridge.dispatch(action, {}, timeout_sec=timeout_sec)
        self._send_json(rep, HTTPStatus.OK if rep.get("ok") else HTTPStatus.BAD_GATEWAY)

    def _handle_lceda_push_last(self) -> None:
        """`POST /api/lceda/push-last {project}` — write back the newest job's SES.

        The writeback chain ``rip_up -> import -> pour_rebuild`` is NOT
        idempotent: the CLI's ``import-autoroute`` reports ok even when a
        replayed SES is silently skipped, leaving an empty canvas.  Two guards
        protect the user: a persistent per-job ledger rejects a second writeback
        of the same job, and the post-import canvas counts are read back and
        compared with the SES before the pour is rebuilt.
        """
        data = self._read_json()
        if data is None:
            return
        project = str(data.get("project") or "").strip()
        job_id = str(data.get("job_id") or self.app.last_job_id or "").strip()
        if not project or not job_id:
            self._send_json({"ok": False, "message": "缺少 project 或可用任务"},
                            HTTPStatus.BAD_REQUEST)
            return
        job = self.app.get_job(job_id)
        ses_path = job.ses_path if job is not None else None
        if ses_path is None or not Path(ses_path).is_file():
            self._send_json({"ok": False, "message": "当前没有可回写的 .ses，请先完成布线"},
                            HTTPStatus.NOT_FOUND)
            return

        ses_url = f"/api/download/{job_id}.ses"
        # -- guard 1: one writeback per job (persisted in the jobs dir) -------
        ledger = _load_writeback_ledger(self.app.jobs_dir)
        prior = ledger.get(job_id)
        if isinstance(prior, dict) and prior.get("state") == "done":
            self._send_json(
                {"ok": False, "error": "already_written_back", "code": "ALREADY_WRITTEN_BACK",
                 "message": "这次布线结果已经回写过，再回写会先清掉画布；要重来请先重新布线。",
                 "job_id": job_id, "ses_url": ses_url},
                HTTPStatus.CONFLICT,
            )
            return
        ledger[job_id] = {"time_utc": _now_utc_iso(), "ses_path": str(ses_path),
                          "project": project, "state": "in_progress"}
        _save_writeback_ledger(self.app.jobs_dir, ledger)

        exp_tracks, exp_vias = _ses_wire_via_counts(Path(ses_path))
        if self.app.plugin_bridge.is_connected():
            try:
                ses_text = Path(ses_path).read_text(encoding="utf-8", errors="replace")
                push_params: Dict[str, Any] = {
                    "project": project,
                    "ses_text": ses_text,
                    "keep_manual_routes": bool(getattr(job, "keep_manual_routes", True)),
                    "expected_manual_copper": bool(
                        (getattr(job, "manual_locked_tracks", 0) or 0)
                        + (getattr(job, "manual_locked_vias", 0) or 0)
                    ),
                }
                if getattr(job, "manual_preserved", None) is not None:
                    push_params["manual_preserved"] = bool(job.manual_preserved)
                if getattr(job, "manual_lock_warning", ""):
                    push_params["manual_lock_warning"] = str(job.manual_lock_warning)
                rep = self.app.plugin_bridge.dispatch(
                    "push_ses", push_params, timeout_sec=35.0
                )
                if not rep.get("ok"):
                    raise RuntimeError(str(rep.get("message") or rep.get("error") or "扩展回写失败"))
                got_tracks = rep.get("lines")
                got_vias = rep.get("vias")
                steps = {
                    "rip_up": {"ok": True},
                    "import": {"ok": True, "mode": "plugin_bridge"},
                    "readback": {"tracks": got_tracks, "vias": got_vias,
                                 "expected_tracks": exp_tracks, "expected_vias": exp_vias},
                    "pour_rebuild": {"ok": True, "poured": rep.get("poured")},
                    "drc": {"ok": True, "passed": rep.get("drc_passed"),
                            "summary": "通过" if rep.get("drc_passed") else "请查看嘉立创 DRC 面板"},
                }
                if isinstance(got_tracks, int) and exp_tracks and got_tracks <= 0:
                    raise RuntimeError("回写可能失败：导入后画布上读到 0 条走线")
                ledger = _load_writeback_ledger(self.app.jobs_dir)
                ledger[job_id] = {"time_utc": _now_utc_iso(), "ses_path": str(ses_path),
                                  "project": project, "state": "done"}
                _save_writeback_ledger(self.app.jobs_dir, ledger)
                self._send_json({"ok": True, "mode": "plugin_bridge", "project": project,
                                 "job_id": job_id, "ses_path": str(ses_path),
                                 "ses_url": ses_url, "steps": steps})
                return
            except Exception as exc:  # noqa: BLE001
                ledger = _load_writeback_ledger(self.app.jobs_dir)
                ledger[job_id] = {"time_utc": _now_utc_iso(), "ses_path": str(ses_path),
                                  "project": project, "state": "failed", "reason": str(exc)}
                _save_writeback_ledger(self.app.jobs_dir, ledger)
                self._send_json(
                    {"ok": False, "error": "writeback_verification_failed",
                     "code": "WRITEBACK_VERIFICATION_FAILED",
                     "message": str(exc),
                     "hint": "结果文件仍在，可手动导入：%s" % ses_url,
                     "job_id": job_id, "ses_path": str(ses_path), "ses_url": ses_url},
                    HTTPStatus.BAD_GATEWAY,
                )
                return
        try:
            from .io import lceda_bridge
            steps: Dict[str, Any] = {}
            steps["rip_up"] = lceda_bridge.rip_up(project)
            steps["import"] = lceda_bridge.import_ses(project, str(ses_path))
            if not bool(steps["import"].get("ok")):
                raise RuntimeError("导入命令失败：" + str(steps["import"].get("error") or "unknown"))

            # -- guard 2: read back and verify before rebuilding pours --------
            got_tracks, got_vias = _readback_copper_counts(
                lceda_bridge, project, self.app.jobs_dir)
            steps["readback"] = {"tracks": got_tracks, "vias": got_vias,
                                 "expected_tracks": exp_tracks, "expected_vias": exp_vias}
            if got_tracks is None or got_tracks <= 0:
                raise RuntimeError(
                    "回写可能失败：导入后画布上只读到 %d 条走线" % (got_tracks or 0))
            threshold = max(1, int((exp_tracks or 0) * 0.8))
            if exp_tracks is not None and got_tracks < threshold:
                raise RuntimeError(
                    "回写可能失败：导入后画布上只读到 %d 条走线，SES 里应有 %d 条"
                    % (got_tracks, exp_tracks))
            if exp_vias is not None and exp_vias > 0 and (got_vias or 0) <= 0:
                raise RuntimeError(
                    "回写可能失败：导入后画布上只读到 %d 条走线、0 个过孔，SES 里应有 %d 个过孔"
                    % (got_tracks, exp_vias))

            steps["pour_rebuild"] = lceda_bridge.pour_rebuild(project)
            steps["drc"] = lceda_bridge.run_drc(project)
            ok = all(bool(steps[k].get("ok")) for k in ("import", "pour_rebuild"))
        except Exception as exc:  # noqa: BLE001
            ledger = _load_writeback_ledger(self.app.jobs_dir)
            ledger[job_id] = {"time_utc": _now_utc_iso(), "ses_path": str(ses_path),
                              "project": project, "state": "failed", "reason": str(exc)}
            _save_writeback_ledger(self.app.jobs_dir, ledger)
            self._send_json(
                {"ok": False, "error": "writeback_verification_failed",
                 "code": "WRITEBACK_VERIFICATION_FAILED",
                 "message": str(exc),
                 "hint": "结果文件仍在，可手动导入：%s" % ses_url,
                 "job_id": job_id, "ses_path": str(ses_path), "ses_url": ses_url,
                 "steps": locals().get("steps", {})},
                HTTPStatus.BAD_GATEWAY,
            )
            return

        ledger = _load_writeback_ledger(self.app.jobs_dir)
        ledger[job_id] = {"time_utc": _now_utc_iso(), "ses_path": str(ses_path),
                          "project": project, "state": "done"}
        _save_writeback_ledger(self.app.jobs_dir, ledger)
        self._send_json({"ok": ok, "project": project, "job_id": job_id,
                         "ses_path": str(ses_path), "ses_url": ses_url, "steps": steps},
                        HTTPStatus.OK if ok else HTTPStatus.BAD_GATEWAY)

    def _handle_plugin_log(self) -> None:
        """`POST /api/plugin/log` — best-effort real-machine event breadcrumbs."""
        data = self._read_json()
        if data is None:
            return
        record = dict(data)
        record["time_utc"] = _now_utc_iso()
        try:
            log_file = self.app.jobs_dir / "plugin_events.jsonl"
            with log_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            self._send_json({"ok": False, "message": f"事件日志写入失败：{exc}"},
                            HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json({"ok": True, "written": True})

    def _handle_license(self) -> None:
        """`GET /api/license` — current activation state from key file / env."""
        ok, msg, meta = self.app.verify_code(None)
        self._send_json(
            {
                "ok": True,
                "activated": bool(ok),
                "message": msg,
                "tier": meta.get("tier", "") if ok else "",
                "max_layers": meta.get("max_layers", 0) if ok else 0,
                "expires_utc": meta.get("expires_utc", "") if ok else "",
                "hash_prefix": meta.get("hash_prefix", "") if ok else "",
            }
        )

    def _handle_telemetry(self, query: str) -> None:
        """`GET /api/telemetry[?job_id=...]` — S4-5 four-dimensional telemetry."""
        params = urllib.parse.parse_qs(query, keep_blank_values=True)
        job_id = (params.get("job_id") or [""])[0]
        payload: Dict[str, Any] = {
            "ok": True,
            "time_utc": _now_utc_iso(),
            "telemetry": self.app.full_telemetry(),
        }
        if job_id:
            if not JOB_ID_RE.match(job_id):
                self._send_json({"ok": False, "message": "job_id 非法（必须为 32 位十六进制）"},
                                HTTPStatus.BAD_REQUEST)
                return
            job = self.app.get_job(job_id)
            if job is None:
                self._send_json({"ok": False, "message": f"未找到任务：{job_id}"},
                                HTTPStatus.NOT_FOUND)
                return
            payload["job_id"] = job_id
            payload["progress"] = job.progress.as_dict() if job.progress else None
        else:
            active = self.app._active_job_id
            if active:
                job = self.app.get_job(active)
                if job is not None and job.progress is not None:
                    payload["job_id"] = active
                    payload["progress"] = job.progress.as_dict()
        self._send_json(payload)

    def _handle_status(self, query: str) -> None:
        """`GET /api/status?job_id=...[&log_after=<seq>]` — job progress snapshot.

        `log_after` (default 0) makes the answer carry only the console events
        newer than that sequence number, so the sidebar can poll the log
        incrementally instead of re-reading a whole tail.
        """
        params = urllib.parse.parse_qs(query, keep_blank_values=True)
        job_id = (params.get("job_id") or [""])[0]
        if not JOB_ID_RE.match(job_id):
            self._send_json({"ok": False, "message": "job_id 非法（必须为 32 位十六进制）"}, HTTPStatus.BAD_REQUEST)
            return
        raw_log_after = ((params.get("log_after") or ["0"])[0] or "0").strip()
        try:
            log_after = int(raw_log_after)
            if log_after < 0:
                raise ValueError(raw_log_after)
        except (TypeError, ValueError):
            self._send_json({"ok": False, "message": "log_after 非法（必须为非负整数）"},
                            HTTPStatus.BAD_REQUEST)
            return
        job = self.app.get_job(job_id)
        if job is None:
            self._send_json({"ok": False, "message": f"未找到任务：{job_id}"}, HTTPStatus.NOT_FOUND)
            return

        with job.lock:
            payload: Dict[str, Any] = {
                "ok": True,
                "job_id": job.job_id,
                "state": job.state,
                "stage": job.stage,
                "iteration": job.iteration,
                "max_iters": job.max_iters,
                "conflicts": job.conflicts,
                "rerouted": job.rerouted,
                "unrouted_tasks": job.unrouted_tasks,
                "elapsed_sec": job.elapsed_sec(),
                "completion_pct": job.completion_pct,
                "routed_tasks": job.routed_tasks,
                "total_tasks": job.total_tasks,
                "unrouted_pairs": job.unrouted_pairs,
                "drc": job.drc,
                "ses_url": f"/api/download/{job.job_id}.ses" if job.ses_path else None,
                "report_url": f"/api/download/{job.job_id}.report.json" if job.report_path else None,
                "log_tail": job.log_tail_unlocked(),
                "error": job.error,
                "beta_gate": self.app.beta_gate,
                "preset": job.preset,
                "preset_env": dict(job.preset_env),
                "adaptive_width_enabled": bool(job.adaptive_width),
                "diff_length_match_enabled": job.diff_length_match,
                "adaptive_width_stats": job.adaptive_width_stats,
                "diff_length_match_stats": job.diff_match_stats,
                "adaptive_width": job.adaptive_width_stats,
                "diff_length_match": job.diff_match_stats,
                "manual_locked_tracks": job.manual_locked_tracks,
                "manual_locked_vias": job.manual_locked_vias,
                "manual_preserved": job.manual_preserved,
                "manual_lock_warning": job.manual_lock_warning,
            }
            if job.progress is not None:
                payload["progress"] = job.progress.as_dict()
            if job.console_log:
                # Console stream fields (switch `GPUROUTER_CONSOLE_LOG=1`).
                payload["result"] = job.result_stats
                payload["log_last_seq"] = job.log_seq
                payload["log_events"] = _pending_log_events(job, log_after)
        payload["gpu"] = self.app.gpu_telemetry()
        # S4-5: phase / overall progress / current net / peak resources.
        telemetry = self.app.full_telemetry()
        payload["telemetry"] = telemetry
        payload["phase"] = (payload.get("progress") or {}).get("phase", job.stage)
        payload["overall_pct"] = (payload.get("progress") or {}).get("overall_pct", 0.0)
        payload["current_net"] = (payload.get("progress") or {}).get("current_net", "")
        payload["peaks"] = telemetry.get("peaks", {})
        self._send_json(payload)

    def _handle_canvas(self, query: str) -> None:
        """`GET /api/canvas[?job_id=...]` — compact 2D viewer snapshot (S5-1).

        With no `job_id`, the preloaded board (``--board`` / native dialog) is
        projected as pads + outline + ratsnest. With a valid `job_id`, the
        job's cached `BoardIR` and `RouteResult` are projected directly — the
        original board file is never re-parsed.
        """
        params = urllib.parse.parse_qs(query, keep_blank_values=True)
        job_id = (params.get("job_id") or [""])[0]
        board: Any = None
        result: Any = None
        progress: Optional[Dict[str, Any]] = None
        job_payload: Optional[Dict[str, Any]] = None

        if job_id:
            if not JOB_ID_RE.match(job_id):
                self._send_json(
                    {"ok": False, "message": "job_id 非法（必须为 32 位十六进制）"},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            job = self.app.get_job(job_id)
            if job is None:
                self._send_json(
                    {"ok": False, "message": f"未找到任务：{job_id}"},
                    HTTPStatus.NOT_FOUND,
                )
                return
            with job.lock:
                board = job.board
                result = job.result
                progress = job.progress.as_dict() if job.progress else None
                job_payload = {
                    "stage": job.stage,
                    "state": job.state,
                    "max_iters": job.max_iters,
                    "iteration": job.iteration,
                    "completion_pct": job.completion_pct,
                }
            if board is None:
                # Job registered but the worker has not loaded the board yet:
                # fall back to the preloaded board so the canvas is not blank.
                board = self.app.preloaded_canvas_board()
        else:
            board = self.app.preloaded_canvas_board()

        if board is None:
            payload: Dict[str, Any] = {
                "board": {"name": "", "bbox_mil": [0, 0, 0, 0], "size_mm": [0, 0]},
                "layers": [],
                "outline": [],
                "pads": [],
                "tracks": [],
                "vias": [],
                "ratsnest": [],
                "progress": {
                    "iteration": 0,
                    "max_iters": 0,
                    "completion_pct": 0.0,
                    "current_net": "",
                    "stage": "idle",
                    "eta_sec": None,
                },
                "stats": {"pads": 0, "tracks": 0, "vias": 0, "ratsnest": 0},
            }
        else:
            try:
                payload = build_canvas_snapshot(board, result, progress, job_payload)
            except Exception as exc:  # noqa: BLE001 - never 500 the canvas poll
                self._send_json(
                    {"ok": False, "message": f"画布快照生成失败：{type(exc).__name__}: {exc}"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                return

        payload["ok"] = True
        payload["job_id"] = job_id or None
        self._send_bytes(dumps_compact(payload), content_type="application/json; charset=utf-8")

    def _handle_download(self, raw_name: str) -> None:
        """`GET /api/download/<job_id>.ses|.report.json` — guarded download."""
        name = urllib.parse.unquote(raw_name)
        if "/" in name or "\\" in name or ".." in name:
            self._send_json({"ok": False, "message": "非法下载路径"}, HTTPStatus.BAD_REQUEST)
            return
        if name.endswith(".report.json"):
            job_id, kind = name[: -len(".report.json")], "report"
        elif name.endswith(".ses"):
            job_id, kind = name[: -len(".ses")], "ses"
        else:
            self._send_json({"ok": False, "message": "仅支持 .ses 与 .report.json 下载"}, HTTPStatus.BAD_REQUEST)
            return
        if not JOB_ID_RE.match(job_id):
            self._send_json({"ok": False, "message": "job_id 非法（必须为 32 位十六进制）"}, HTTPStatus.BAD_REQUEST)
            return

        job = self.app.get_job(job_id)
        if job is None:
            self._send_json({"ok": False, "message": f"未找到任务：{job_id}"}, HTTPStatus.NOT_FOUND)
            return
        target = job.ses_path if kind == "ses" else job.report_path
        if target is None or not target.is_file():
            self._send_json({"ok": False, "message": "文件尚未生成"}, HTTPStatus.NOT_FOUND)
            return
        try:
            target.resolve().relative_to(self.app.jobs_dir.resolve())
        except ValueError:
            self._send_json({"ok": False, "message": "非法下载路径"}, HTTPStatus.BAD_REQUEST)
            return

        payload = target.read_bytes()
        filename = f"gpurouter_{job_id[:8]}_{target.name}"
        self._send_bytes(
            payload,
            content_type="application/octet-stream",
            extra_headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # -- v2.2 Plan A: routing engine registry ------------------------------

    def _handle_engines(self) -> None:
        """`GET /api/engines` — enumerate the three-channel engine registry."""
        try:
            registry = get_engine_registry()
            self._send_json(
                {
                    "ok": True,
                    "default_engine_id": DEFAULT_ENGINE_ID,
                    "engines": registry.describe(),
                    "diagnostics": list(registry.diagnostics),
                }
            )
        except Exception as exc:  # noqa: BLE001 - discovery must never 500 the sidebar
            self._send_json(
                {"ok": False, "message": f"引擎枚举失败：{type(exc).__name__}: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    # -- v2.2 rule manager: read-only board rules preview -------------------

    def _handle_rules_preview(self, query: str) -> None:
        """`GET /api/board/rules_preview` — layers / nets / diff pairs summary.

        Resolves the board from the optional ``board_path`` query parameter,
        falling back to the preloaded board; without any board it returns a
        clear empty state instead of an error.
        """
        params = urllib.parse.parse_qs(query or "")
        raw_path = str((params.get("board_path") or [""])[0]).strip()
        candidate: Optional[Path] = None
        if raw_path:
            candidate = Path(raw_path).expanduser()
            if not candidate.is_file():
                self._send_json({"ok": False, "has_board": False,
                                 "message": f"板卡文件不存在：{raw_path}"}, HTTPStatus.BAD_REQUEST)
                return
        else:
            preloaded = str(getattr(self.app, "preloaded_board_path", "") or "").strip()
            if preloaded:
                candidate = Path(preloaded)
            if candidate is None or not candidate.is_file():
                self._send_json({
                    "ok": True,
                    "has_board": False,
                    "message": "尚未加载板图：先在嘉立创 EDA 打开 PCB 并拉取，或提供 board_path。",
                })
                return
        try:
            from .core.constraints import ConstraintsSet, build_rules_preview

            low = str(candidate).lower()
            if low.endswith(".dsn"):
                from .io.dsn_io import load_dsn

                board = load_dsn(str(candidate))
            else:
                from .io import load_easyeda_json

                board = load_easyeda_json(str(candidate))
            cs = ConstraintsSet.from_board_defaults(board)
            preview = build_rules_preview(board, cs)
            self._send_json({"ok": True, "has_board": True, "board_path": str(candidate),
                             "preview": preview})
        except Exception as exc:  # noqa: BLE001 - preview must never 500
            self._send_json({"ok": False, "has_board": False,
                             "message": f"规则预览失败：{type(exc).__name__}: {exc}"},
                            HTTPStatus.BAD_REQUEST)

    # -- POST --------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        """Dispatch all mutating endpoints."""
        route = urllib.parse.urlsplit(self.path).path
        if route == "/api/activate":
            self._handle_activate()
            return
        if route == "/api/upload":
            self._handle_upload()
            return
        if route == "/api/probe":
            self._handle_probe()
            return
        if route == "/api/probe/locate":
            self._handle_probe_locate()
            return
        if route == "/api/probe/clear":
            self._handle_probe_clear()
            return
        if route == "/api/snapshot/save":
            self._handle_snapshot_save()
            return
        if route == "/api/snapshot/restore":
            self._handle_snapshot_restore()
            return
        if route == "/api/report/export":
            self._handle_report_export()
            return
        if route == "/api/update/start":
            self._handle_update_start()
            return
        if route == "/api/update/dismiss":
            self._handle_update_dismiss()
            return
        if route == "/api/star/action":
            self._handle_star_action()
            return
        if route == "/api/route":
            self._handle_route()
            return
        # The LCEDA pull/push handlers historically lived under do_GET; accept
        # the documented POST form too so plugins don't need GET-with-body.
        if route == "/api/lceda/pull":
            self._handle_lceda_pull()
            return
        if route == "/api/lceda/push":
            self._handle_lceda_push()
            return
        if route == "/api/stop":
            self._handle_stop()
            return
        if route == "/api/lceda/ripup":
            self._handle_lceda_ripup()
            return
        if route == "/api/lceda/quick":
            self._handle_lceda_quick()
            return
        if route == "/api/lceda/push-last":
            self._handle_lceda_push_last()
            return
        if route == "/api/plugin/log":
            self._handle_plugin_log()
            return
        if route == "/api/plugin/heartbeat":
            self._handle_plugin_heartbeat()
            return
        if route == "/api/plugin/reply":
            self._handle_plugin_reply()
            return
        if route == "/api/plugin/open-folder":
            self._handle_plugin_open_folder()
            return
        if route == "/api/lceda/upload-dsn":
            self._handle_lceda_upload_dsn()
            return
        if route == "/api/window/expand":
            self._handle_window_action("expand")
            return
        if route == "/api/window/collapse":
            self._handle_window_action("collapse")
            return
        if route == "/api/window/toggle":
            self._handle_window_action("toggle")
            return
        self._send_json({"ok": False, "message": f"未知路径：{route}"}, HTTPStatus.NOT_FOUND)

    def _handle_activate(self) -> None:
        """`POST /api/activate` — verify and persist an invite code."""
        data = self._read_json()
        if data is None:
            return
        code = str(data.get("code", "") or "").strip()
        if not code:
            self._send_json({"ok": False, "message": "请输入内测邀请码。"}, HTTPStatus.FORBIDDEN)
            return
        ok, msg, meta = self.app.verify_code(code)
        if not ok:
            self._send_json({"ok": False, "message": msg}, HTTPStatus.FORBIDDEN)
            return
        try:
            saved = save_activated_code(code, self.app.key_file)
        except OSError as exc:
            self._send_json({"ok": False, "message": f"写入授权文件失败：{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_json(
            {
                "ok": True,
                "message": msg,
                "tier": meta.get("tier", "beta_pro"),
                "max_layers": meta.get("max_layers", 16),
                "expires_utc": meta.get("expires_utc", ""),
                "hash_prefix": meta.get("hash_prefix", ""),
                "key_file": str(saved),
            }
        )

    def _handle_upload(self) -> None:
        """`POST /api/upload` — store one `multipart/form-data` file."""
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype.lower():
            self._send_json({"ok": False, "message": "必须使用 multipart/form-data"}, HTTPStatus.BAD_REQUEST)
            return
        boundary_match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', ctype, re.IGNORECASE)
        if not boundary_match:
            self._send_json({"ok": False, "message": "缺少 multipart boundary"}, HTTPStatus.BAD_REQUEST)
            return
        boundary = (boundary_match.group(1) or boundary_match.group(2)).encode("utf-8")

        body, length = self._read_body(MAX_UPLOAD_BYTES + UPLOAD_BODY_SLACK)
        if body is None:
            self.app.jobs_rejected += 0
            self._send_json(
                {
                    "ok": False,
                    "message": f"上传文件超过上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB（请求体 {length} 字节）",
                },
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return

        parts = _parse_multipart(body, boundary)
        file_parts = [p for p in parts if p.get("filename")]
        if not file_parts:
            self._send_json({"ok": False, "message": "未找到上传文件字段"}, HTTPStatus.BAD_REQUEST)
            return

        part = file_parts[0]
        data: bytes = part["data"]
        if len(data) > MAX_UPLOAD_BYTES:
            self._send_json(
                {"ok": False, "message": f"上传文件超过上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB"},
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return

        try:
            safe_name = sanitize_filename(part["filename"])
        except ValueError as exc:
            self._send_json({"ok": False, "message": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        suffix = Path(safe_name).suffix.lower()
        if suffix not in ALLOWED_UPLOAD_SUFFIXES:
            allowed = ", ".join(ALLOWED_UPLOAD_SUFFIXES)
            self._send_json({"ok": False, "message": f"不支持的文件类型 {suffix or '(无扩展名)'}，仅允许 {allowed}"}, HTTPStatus.BAD_REQUEST)
            return

        upload_id = uuid.uuid4().hex
        target_dir = self.app.jobs_dir / "uploads" / upload_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / safe_name
        target.write_bytes(data)
        self.app.register_upload(upload_id, target)

        self._send_json(
            {
                "ok": True,
                "upload_id": upload_id,
                "path": str(target),
                "filename": safe_name,
                "bytes": len(data),
            }
        )

    def _handle_route(self) -> None:
        """`POST /api/route` — input validation, GPU/beta gates, then background routing."""
        data = self._read_json()
        if data is None:
            return

        # ---- 0. v2.2 Plan A: unknown engine id is a hard 400, decided before
        # any gate so the answer never depends on GPU presence ----
        raw_engine_id = str(data.get("engine_id") or "").strip()
        engine_id = raw_engine_id or DEFAULT_ENGINE_ID
        if engine_id != DEFAULT_ENGINE_ID and get_engine_registry().get(engine_id) is None:
            known = ", ".join(rec.engine.engine_id for rec in get_engine_registry().engines())
            self._send_json(
                {"ok": False, "message": f"未知布线引擎：{engine_id}（可用：{known}）"},
                HTTPStatus.BAD_REQUEST,
            )
            return

        # ---- 0b. NVIDIA GPU gate (loopback only; blocked = 403) ----
        from .gpu_gate import check_nvidia_gate

        gate = check_nvidia_gate()
        if gate.get("blocked"):
            self._send_json(
                {"ok": False, "blocked": True, "error": gate.get("message"), "gpu_gate": gate},
                HTTPStatus.FORBIDDEN,
            )
            return

        # ---- 1. Beta gate (on only when explicitly enabled; off by default) ----
        provided_code = data.get("beta_code")
        if self.app.require_beta_code:
            _ok, msg, meta = self.app.verify_code(provided_code)
            if not _ok:
                self.app.jobs_rejected += 1
                self._send_json(
                    {"ok": False, "message": f"[内测码门禁拦截] {msg}"},
                    HTTPStatus.FORBIDDEN,
                )
                return
        else:
            # Gate off (default): report the unlocked dev tier in the response,
            # matching the DevUnrestrictedPolicy the worker will actually use.
            caps = DevUnrestrictedPolicy().capabilities()
            meta = {"tier": caps.tier_name, "max_layers": caps.max_layers}

        # ---- 2. Resolve board & constraint paths ---------------------------
        board_path = self._resolve_input(data, "board_path", "board_upload_id")
        if isinstance(board_path, str):
            self._send_json({"ok": False, "message": board_path}, HTTPStatus.BAD_REQUEST)
            return
        if board_path is None:
            self._send_json(
                {"ok": False, "message": "缺少板卡文件：请提供 board_path 或 board_upload_id。"},
                HTTPStatus.BAD_REQUEST,
            )
            return
        constraints_path = self._resolve_input(data, "constraints_path", "constraints_upload_id")
        if isinstance(constraints_path, str):
            self._send_json({"ok": False, "message": constraints_path}, HTTPStatus.BAD_REQUEST)
            return

        try:
            pitch_mil = float(data.get("pitch_mil", 2.0) or 2.0)
            via_cost = float(data.get("via_cost", 38.0) or 38.0)
            max_iters = int(data.get("max_iters", 12) or 12)
        except (TypeError, ValueError):
            self._send_json({"ok": False, "message": "pitch_mil / via_cost / max_iters 必须为数字"}, HTTPStatus.BAD_REQUEST)
            return
        if not 0.5 <= pitch_mil <= 20.0:
            self._send_json({"ok": False, "message": "pitch_mil 必须在 0.5 ~ 20 mil 之间"}, HTTPStatus.BAD_REQUEST)
            return
        if not 1 <= max_iters <= 60:
            self._send_json({"ok": False, "message": "max_iters 必须在 1 ~ 60 之间"}, HTTPStatus.BAD_REQUEST)
            return

        # ---- v2.2 Wave 3: via-cost dial / auto-widen split / pour routing --
        # Every field is optional; absent fields leave the engine config at
        # the v2.1 defaults (scale 1.0, no widen split, pour exemption on).
        raw_via_preset = data.get("via_preset")
        via_cost_scale = 1.0
        if raw_via_preset is not None:
            if not isinstance(raw_via_preset, str) or raw_via_preset not in VIA_COST_PRESETS:
                self._send_json({"ok": False, "message": "via_preset 仅支持 'low' / 'balanced' / 'minimal'"},
                                HTTPStatus.BAD_REQUEST)
                return
            via_cost_scale = VIA_COST_PRESETS[raw_via_preset]
        raw_via_scale = data.get("via_cost_scale")
        if raw_via_scale is not None:
            try:
                scale_num = float(raw_via_scale)
            except (TypeError, ValueError):
                self._send_json({"ok": False, "message": "via_cost_scale 必须为数字"}, HTTPStatus.BAD_REQUEST)
                return
            if not (math.isfinite(scale_num) and 0.2 <= scale_num <= 5.0):
                self._send_json({"ok": False, "message": "via_cost_scale 必须在 0.2 ~ 5.0 之间"}, HTTPStatus.BAD_REQUEST)
                return
            via_cost_scale = scale_num
        auto_widen_power: Optional[bool] = None
        auto_widen_signal: Optional[bool] = None
        for _fname in ("auto_widen_power", "auto_widen_signal"):
            _fval = data.get(_fname)
            if _fval is None:
                continue
            if not isinstance(_fval, bool):
                self._send_json({"ok": False, "message": _fname + " 必须为布尔值或不传"},
                                HTTPStatus.BAD_REQUEST)
                return
            if _fname == "auto_widen_power":
                auto_widen_power = _fval
            else:
                auto_widen_signal = _fval
        raw_ignore_pour = data.get("ignore_pour_connectivity")
        if raw_ignore_pour is None:
            ignore_pour_connectivity = False
        elif isinstance(raw_ignore_pour, bool):
            ignore_pour_connectivity = raw_ignore_pour
        else:
            self._send_json({"ok": False, "message": "ignore_pour_connectivity 必须为布尔值或不传"},
                            HTTPStatus.BAD_REQUEST)
            return

        prefer_gpu = bool(data.get("prefer_gpu", not self.app.force_cpu))
        if self.app.force_cpu:
            prefer_gpu = False

        llm_config = data.get("llm_config") or None
        if llm_config is not None and not isinstance(llm_config, dict):
            self._send_json({"ok": False, "message": "llm_config 必须是 JSON 对象"}, HTTPStatus.BAD_REQUEST)
            return
        if llm_config and _resolve_llm_copilot() is None:
            self._send_json(
                {"ok": False, "message": "LLM 约束解析插件尚未就绪（阶段 S3-2），请改用方案 A 或留空。"},
                HTTPStatus.BAD_REQUEST,
            )
            return

        job_id = uuid.uuid4().hex
        job_dir = self.app.jobs_dir / job_id

        raw_overrides = data.get("rule_overrides") or {}
        rule_overrides: Optional[Dict[str, float]] = None
        structured_rule_overrides: Optional[Dict[str, Any]] = None
        if isinstance(raw_overrides, dict) and raw_overrides:
            # v2.2 rule manager: split structured keys off before numeric cleaning.
            structured: Dict[str, Any] = {}
            for key in STRUCTURED_RULE_OVERRIDE_KEYS:
                if key in raw_overrides:
                    structured[key] = raw_overrides[key]
            if structured:
                err = _validate_structured_overrides(structured)
                if err:
                    self._send_json({"ok": False, "message": err}, HTTPStatus.BAD_REQUEST)
                    return
                structured_rule_overrides = structured
            cleaned: Dict[str, float] = {}
            for key, val in raw_overrides.items():
                if key in STRUCTURED_RULE_OVERRIDE_KEYS:
                    continue
                if not isinstance(key, str) or isinstance(val, bool):
                    continue
                try:
                    num = float(val)
                except (TypeError, ValueError):
                    continue
                if num > 0.0:
                    cleaned[key] = num
            rule_overrides = cleaned or None
        corner_style = str(data.get("corner_style", "45") or "45").lower()
        if corner_style not in ("45", "90"):
            self._send_json({"ok": False, "message": "corner_style 仅支持 '45' 或 '90'"},
                            HTTPStatus.BAD_REQUEST)
            return
        speed_mode = str(data.get("speed_mode", "quality") or "quality").lower()
        if speed_mode not in ("speed", "quality"):
            self._send_json({"ok": False, "message": "speed_mode 仅支持 'speed' 或 'quality'"},
                            HTTPStatus.BAD_REQUEST)
            return
        dfm_safe = bool(data.get("dfm_safe", True))
        keep_manual_routes = bool(data.get("keep_manual_routes", True))

        # ---- 3. Routing mode preset (reference default / humanlike P1) -----
        try:
            preset = normalize_preset(data.get("preset", self.app.default_preset))
            raw_env_overrides = data.get("preset_env") or {}
            if not isinstance(raw_env_overrides, dict):
                raise ValueError("preset_env 必须是 JSON 对象")
            env_overrides: Dict[str, str] = {}
            for k, v in raw_env_overrides.items():
                if not isinstance(k, str) or not k.startswith("GPUROUTER_"):
                    raise ValueError(f"preset_env 仅支持 GPUROUTER_* 变量：{k!r}")
                if v is not None and not isinstance(v, (str, int, float, bool)):
                    raise ValueError(f"preset_env[{k!r}] 必须为标量或 null")
                env_overrides[k] = None if v is None else str(v)
            if preset != PRESET_REFERENCE:
                for key in HUMANLIKE_KEYS:
                    if key not in env_overrides and key in os.environ:
                        env_overrides[key] = os.environ[key]
            # v2.3.0-beta: optional user-selectable VRAM limit (1-124 GB, default 6 GB).
            raw_vram_gb = data.get("vram_limit_gb")
            explicit_vram_gb: Optional[int] = None
            if raw_vram_gb is not None and str(raw_vram_gb).strip() != "":
                if isinstance(raw_vram_gb, bool):
                    raise ValueError("vram_limit_gb 必须为数字（1-124）")
                try:
                    float(raw_vram_gb)
                except (TypeError, ValueError) as exc:
                    raise ValueError("vram_limit_gb 必须为数字（1-124）") from exc
                explicit_vram_gb = clamp_vram_limit_gb(raw_vram_gb)
            env_overrides = inject_v23_default_env(
                env_overrides,
                vram_limit_gb=explicit_vram_gb,
                inherited_env=os.environ,
            )
            vram_limit_gb = clamp_vram_limit_gb(
                env_overrides.get("GPUROUTER_AUTO_VRAM_GUARD_CAP_GB"),
                default=AUTO_VRAM_GUARD_DEFAULT_GB,
            )
            staging: Dict[str, str] = {}
            active_env = apply_preset(preset, env_overrides, env=staging)
        except ValueError as exc:
            self._send_json({"ok": False, "message": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        # ---- 3b. Adaptive IPC-2152 width & diff-pair length matching -------
        raw_adaptive = data.get("adaptive_width")
        adaptive_width = (preset != PRESET_REFERENCE) if raw_adaptive is None else bool(raw_adaptive)
        try:
            copper_oz = float(data.get("copper_oz", 1.0) or 1.0)
            temp_rise_c = float(data.get("temp_rise_c", 10.0) or 10.0)
        except (TypeError, ValueError):
            self._send_json({"ok": False, "message": "copper_oz / temp_rise_c 必须为数字"}, HTTPStatus.BAD_REQUEST)
            return
        if not 0.5 <= copper_oz <= 4.0:
            self._send_json({"ok": False, "message": "copper_oz 必须在 0.5 ~ 4.0 oz 之间"}, HTTPStatus.BAD_REQUEST)
            return
        if not 5.0 <= temp_rise_c <= 60.0:
            self._send_json({"ok": False, "message": "temp_rise_c 必须在 5 ~ 60 °C 之间"}, HTTPStatus.BAD_REQUEST)
            return
        raw_per_net_w = data.get("per_net_widths_mil")
        per_net_widths_mil: Optional[Dict[str, float]] = None
        if raw_per_net_w is not None:
            if not isinstance(raw_per_net_w, dict):
                self._send_json({"ok": False, "message": "per_net_widths_mil 必须是 JSON 对象"}, HTTPStatus.BAD_REQUEST)
                return
            cleaned_nw: Dict[str, float] = {}
            for nk, nv in raw_per_net_w.items():
                if not isinstance(nk, str) or isinstance(nv, bool):
                    continue
                try:
                    num = float(nv)
                except (TypeError, ValueError):
                    continue
                if num > 0.0:
                    cleaned_nw[nk] = num
            per_net_widths_mil = cleaned_nw or None
        raw_diff_match = data.get("diff_length_match")
        diff_length_match: Optional[bool] = None if raw_diff_match is None else bool(raw_diff_match)

        console_log = _console_log_enabled()
        stage_tap = _ProgressStageTap() if console_log else None
        job = JobState(
            job_id=job_id,
            job_dir=job_dir,
            board_path=str(board_path),
            constraints_path=str(constraints_path) if constraints_path else None,
            pitch_mil=pitch_mil,
            via_cost=via_cost,
            max_iters=max_iters,
            prefer_gpu=prefer_gpu,
            beta_code=self.app.effective_code(provided_code),
            llm_config=llm_config,
            rule_overrides=rule_overrides,
            structured_rule_overrides=structured_rule_overrides,
            corner_style=corner_style,
            dfm_safe=dfm_safe,
            speed_mode=speed_mode,
            keep_manual_routes=keep_manual_routes,
            adaptive_width=adaptive_width,
            copper_oz=copper_oz,
            temp_rise_c=temp_rise_c,
            per_net_widths_mil=per_net_widths_mil,
            diff_length_match=diff_length_match,
            via_cost_scale=via_cost_scale,
            auto_widen_power=auto_widen_power,
            auto_widen_signal=auto_widen_signal,
            ignore_pour_connectivity=ignore_pour_connectivity,
            post_smooth=bool(data.get("post_smooth", True)),
            final_legalize=bool(data.get("final_legalize", True)),
            progress=ProgressTracker(
                on_change=stage_tap,
                should_stop=(lambda jid=job_id: bool(self.app.stop_requested_jobs.get(jid))),
            ),
            stage_tap=stage_tap,
            console_log=console_log,
            preset=preset,
            preset_env=active_env,
            engine_id=engine_id,
        )

        if not self.app.try_acquire_route_slot(job_id):
            self._send_json(
                {"ok": False, "message": "已有布线任务正在运行，请等待其完成后再提交。"},
                HTTPStatus.CONFLICT,
            )
            return

        self.app.register_job(job)
        job_dir.mkdir(parents=True, exist_ok=True)
        worker = threading.Thread(
            target=_run_routing_job,
            args=(self.app, job),
            name=f"gpurouter-job-{job_id[:8]}",
            daemon=True,
        )
        worker.start()

        self._send_json(
            {
                "ok": True,
                "job_id": job_id,
                "state": job.state,
                "engine_id": engine_id,
                "tier": meta.get("tier", "beta_pro"),
                "max_layers": meta.get("max_layers", 16),
                "prefer_gpu": prefer_gpu,
                "preset": preset,
                "preset_env": active_env,
                "vram_limit_gb": vram_limit_gb,
                "adaptive_width": adaptive_width,
                "copper_oz": copper_oz,
                "temp_rise_c": temp_rise_c,
                "diff_length_match": diff_length_match,
                "status_url": f"/api/status?job_id={job_id}",
            }
        )

    def _resolve_input(
        self,
        data: Dict[str, Any],
        path_key: str,
        upload_key: str,
    ) -> Any:
        """Resolve a `<x>_path` / `<x>_upload_id` pair to an existing file.

        Returns:
            A `Path` on success, `None` when neither field was supplied, or a
            `str` error message when the reference is invalid.
        """
        upload_id = str(data.get(upload_key, "") or "").strip()
        raw_path = str(data.get(path_key, "") or "").strip()
        if upload_id:
            resolved = self.app.resolve_upload(upload_id)
            if resolved is None:
                return f"{upload_key} 无效或文件已丢失：{upload_id}"
            return resolved
        if raw_path:
            candidate = Path(raw_path).expanduser()
            if not candidate.is_file():
                return f"{path_key} 指向的文件不存在：{raw_path}"
            return candidate
        return None


# ---------------------------------------------------------------------------
# multipart/form-data parser (stdlib `cgi` is deprecated/removed in 3.13)
# ---------------------------------------------------------------------------


def _parse_multipart(body: bytes, boundary: bytes) -> List[Dict[str, Any]]:
    """Split a `multipart/form-data` body into parts.

    Args:
        body: Raw request body.
        boundary: Boundary token taken from the `Content-Type` header.

    Returns:
        A list of dicts with `name`, `filename`, `content_type` and `data`.
    """
    parts: List[Dict[str, Any]] = []
    delimiter = b"--" + boundary
    for segment in body.split(delimiter)[1:]:
        if segment.startswith(b"--"):
            break
        if segment.startswith(b"\r\n"):
            segment = segment[2:]
        if segment.endswith(b"\r\n"):
            segment = segment[:-2]
        head, sep, data = segment.partition(b"\r\n\r\n")
        if not sep:
            continue
        headers: Dict[str, str] = {}
        for line in head.decode("utf-8", "replace").split("\r\n"):
            if ":" in line:
                key, value = line.split(":", 1)
                headers[key.strip().lower()] = value.strip()
        disposition = headers.get("content-disposition", "")
        name_match = re.search(r'name="([^"]*)"', disposition)
        file_match = re.search(r'filename="([^"]*)"', disposition)
        parts.append(
            {
                "name": name_match.group(1) if name_match else "",
                "filename": file_match.group(1) if file_match else None,
                "content_type": headers.get("content-type", ""),
                "data": data,
            }
        )
    return parts


# ---------------------------------------------------------------------------
# Embeddable server lifecycle (used by `desktop_app`)
# ---------------------------------------------------------------------------


def create_and_start_server(
    port: int = 0,
    hash_db: Optional[Path] = None,
    jobs_dir: Optional[Path] = None,
    key_file: Optional[Path] = None,
    force_cpu: bool = False,
    board: Optional[str] = None,
    require_beta_code: bool = False,
    default_preset: str = "humanlike",
) -> Tuple[WorkbenchServer, str, threading.Thread]:
    """Create a loopback server on a free port and start serving in a thread.

    Args:
        port: Requested port; `0` asks the OS for a free ephemeral port.
        hash_db: Optional beta hash database override.
        jobs_dir: Optional job output root.
        key_file: Optional activation key path override.
        force_cpu: Force CPU routing backend.
        board: Optional board file to preload for the empty canvas.
        require_beta_code: Enable the beta-code gate (off by default).

    Returns:
        `(server, base_url, serve_thread)`; the caller owns shutdown.
    """
    if hash_db is None:
        hash_db = DEFAULT_HASH_FILE
    if jobs_dir is None:
        jobs_dir = Path.cwd() / "jobs"
    if key_file is None:
        from .core.beta_code_verifier import USER_KEY_FILE

        key_file = USER_KEY_FILE

    server = WorkbenchServer(
        (HOST, int(port)),
        WorkbenchRequestHandler,
        hash_db=Path(hash_db).expanduser(),
        jobs_dir=Path(jobs_dir).expanduser(),
        key_file=Path(key_file).expanduser(),
        force_cpu=bool(force_cpu),
        require_beta_code=bool(require_beta_code),
        default_preset=default_preset,
    )
    if board:
        server.set_preloaded_board(board)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.1},
        name="gpurouter-http",
        daemon=True,
    )
    thread.start()
    url = f"http://{HOST}:{server.server_address[1]}/"
    return server, url, thread


def wait_until_ready(url: str, timeout_sec: float = 10.0) -> bool:
    """Poll ``/api/license`` until the loopback server answers 200."""
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "api/license", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.05)
    return False


def shutdown_server(server: WorkbenchServer, join_timeout: float = 3.0) -> None:
    """Stop an embedded server and join its routing threads (bounded)."""
    server.shutdown_all(join_timeout=join_timeout)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the `python -m gpurouter.ui_server` argument parser."""
    parser = argparse.ArgumentParser(
        prog="gpurouter.ui_server",
        description="GPURouter 本地 Web 工作台（仅监听 127.0.0.1，标准库实现）",
    )
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    parser.add_argument("--hash-db", default=str(DEFAULT_HASH_FILE), help="内测码哈希库路径")
    parser.add_argument("--jobs-dir", default=str(Path.cwd() / "jobs"), help="任务输出目录")
    parser.add_argument("--key-file", default=None, help="激活码保存路径（默认 ~/.gpurouter/beta_license.key）")
    parser.add_argument("--cpu", action="store_true", help="强制 CPU 回退（不占用 GPU）")
    parser.add_argument("--board", default=None, help="预载板卡文件（空画布即显示其板框/焊盘/飞线）")
    parser.add_argument(
        "--require-beta-code", action="store_true",
        help="显式开启内测码门禁（默认关闭；也可用 GPUROUTER_REQUIRE_BETA_CODE=1 开启）",
    )
    parser.add_argument(
        "--preset", default="humanlike", choices=PRESET_NAMES,
        help="默认布线模式：reference=标准参照（默认，全开关 0）；humanlike=像人布 P1",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Start the loopback workbench server and block until interrupted."""
    quiet_windows_error_mode()  # noqa: BLE001 - best-effort, before any child starts
    from .gpu_gate import apply_jit_environment

    apply_jit_environment()
    args = build_arg_parser().parse_args(argv)

    hash_db = Path(args.hash_db).expanduser()
    jobs_dir = Path(args.jobs_dir).expanduser()
    if args.key_file:
        key_file = Path(args.key_file).expanduser()
    else:
        from .core.beta_code_verifier import USER_KEY_FILE

        key_file = USER_KEY_FILE

    server = WorkbenchServer(
        (HOST, int(args.port)),
        WorkbenchRequestHandler,
        hash_db=hash_db,
        jobs_dir=jobs_dir,
        key_file=key_file,
        force_cpu=bool(args.cpu),
        require_beta_code=bool(args.require_beta_code),
        default_preset=args.preset,
    )
    if args.board:
        server.set_preloaded_board(args.board)
    url = f"http://{HOST}:{server.server_address[1]}/"
    print(f"[ui_server] 工作台已启动：{url}", flush=True)
    print(f"[ui_server] 哈希库：{hash_db}（存在={hash_db.is_file()}）", flush=True)
    print(f"[ui_server] 任务目录：{jobs_dir}", flush=True)
    print(f"[ui_server] 授权文件：{key_file}", flush=True)
    print(f"[ui_server] 强制 CPU：{bool(args.cpu)}", flush=True)
    print(f"[ui_server] 内测码门禁：{'开启' if server.beta_gate else '关闭（默认）'}", flush=True)
    print(f"[ui_server] 布线模式：{server.default_preset}", flush=True)

    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[ui_server] 收到 Ctrl-C，正在关闭…", flush=True)
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
