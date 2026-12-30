"""LCEDA (嘉立创 EDA Pro) bridge — thin, side-effect-safe wrapper over the `easyeda` CLI.

The bridge never raises: every public function returns a plain ``dict`` and
signals failure with ``{"ok": False, "error": "<code>: <detail>"}``.  That makes
it safe to call from an MCP tool dispatcher, a Qt worker thread or a CLI where
an exception would tear down the caller.

Design notes
------------
* **No shell** — every invocation goes through :func:`subprocess.run` with an
  explicit argv list (``shell=False``).  User supplied project names / paths can
  therefore never be interpreted as shell syntax.
* **One chokepoint** — all CLI traffic funnels through :func:`_run`, so timeouts,
  decoding and error normalisation are implemented exactly once.
* **``--project`` everywhere** — the daemon can host several connector windows at
  once (measured: 3 PCBs live simultaneously), so routing by ``--window <id>``
  is fragile: window ids churn on every reconnect.  ``--project`` is a *global*
  flag of the CLI and survives that churn, so it is appended to every command.
* **Exit code is not the whole story** — ``easyeda pcb drc`` exits non-zero when
  the native verdict is ``passed:false`` while still printing a perfectly valid
  JSON report on stdout.  :func:`run_drc` therefore parses stdout regardless of
  the exit status.

Verified against ``easyeda-agent`` v1.14.0 (2024-11 help output):

============  =====================================================
sub-command   real argv shape
============  =====================================================
health        ``easyeda health``
dump          ``easyeda pcb dump [--include-copper] --out <file> --project <p>``
import-ses    ``easyeda pcb import-autoroute <file> --project <p>``
pour-rebuild  ``easyeda pcb pour-rebuild --project <p>``
drc           ``easyeda pcb drc --json --timeout <s> --project <p>``
rip-up        ``easyeda pcb rip-up --project <p>``
============  =====================================================
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

# subprocess.STARTUPINFO / CREATE_NO_WINDOW keep the easyeda CLI from ever
# flashing a console window (and, critically, a Windows Application Error
# dialog when the child fails to start) when launched from the GUI sidebar.
# These flags are Windows-only; on other platforms the mask is 0.
_CREATE_NO_WINDOW = 0x08000000
if os.name == "nt":
    _SUBPROCESS_STARTUPINFO = subprocess.STARTUPINFO()
    _SUBPROCESS_STARTUPINFO.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    _SUBPROCESS_STARTUPINFO.wShowWindow = 0  # SW_HIDE
else:
    _SUBPROCESS_STARTUPINFO = None
    _CREATE_NO_WINDOW = 0


def _child_process_kwargs() -> Dict[str, Any]:
    """Return extra ``subprocess`` kwargs that hide the child on Windows."""
    if os.name != "nt":
        return {}
    return {"startupinfo": _SUBPROCESS_STARTUPINFO, "creationflags": _CREATE_NO_WINDOW}


def quiet_windows_error_mode() -> None:
    """Disable Windows' Application Error / critical-error dialogs for this process.

    ``SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX``
    stop the OS from showing "easyeda.exe - Application Error" style modal
    boxes when a child or this process fails to start.  Best-effort and
    Windows-only; a no-op on any other platform or if the API is unavailable.
    Call once at startup, before any subprocess is launched.
    """
    if os.name != "nt":
        return
    sem = 0x0001 | 0x0002 | 0x8000
    try:
        ctypes.windll.kernel32.SetErrorMode(sem)
    except Exception:  # noqa: BLE001 - non-Windows / restricted runtime
        pass


__all__ = [
    "CLI_NAME",
    "quiet_windows_error_mode",
    "safe_project_name",
    "health",
    "list_boards",
    "dump_board",
    "import_ses",
    "pour_rebuild",
    "run_drc",
    "run_drc_summary",
    "rip_up",
]

#: JS executed by ``easyeda debug exec`` for the 32MB-truncation escape hatch.
#: The CLI has no ``--summary`` / ``--net`` / ``--region`` / pagination flags for
#: ``pcb drc`` (verified against ``easyeda pcb drc --help``).  Aggregating the
#: native verdict inside the connector keeps the transported payload at KB scale.
#: ``byNet`` is a best-effort extraction: when the connector does not expose the
#: raw violations the JS reports ``violations_available:false`` and the caller
#: must NOT invent per-violation data.
_DRC_SUMMARY_JS = (
    "(function(){"
    "var r=eda.pcb_Drc.check(false,false,false)||{};"
    "var out={passed:!!r.passed,total:(r.total==null?0:r.total),"
    "counts:(r.counts||{}),violations_available:false,"
    "by_net_counts:{},mode:'js_summary'};"
    "var v=r.violations||r.errors||[];"
    "if(v.length){out.violations_available=true;"
    "for(var i=0;i<v.length;i++){var e=v[i]||{},net=e.net||e.netName||e.net_a||'(unknown)';"
    "out.by_net_counts[net]=(out.by_net_counts[net]||0)+1;}}"
    "return JSON.stringify(out);"
    "})()"
)

#: Default executable name looked up on ``PATH``.
CLI_NAME = "easyeda"

#: Environment variable that overrides the CLI executable (absolute path).
ENV_CLI_OVERRIDE = "GPUR_EASYEDA_BIN"

#: Response size that the daemon/CLI cannot transport in one shot (32 MiB).
_MAX_RESPONSE_BYTES = 32 * 1024 * 1024

#: Substrings that identify a "payload too large" transport failure.
_TOO_LARGE_MARKERS = (
    "response_too_large",
    "response too large",
    "too large",
    "payload too large",
    "message too long",
    "max message size",
    "exceeds the maximum",
    "buffer overflow",
    "response exceeds",
    "exceeds 33554432",
)


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------
def _decode(raw: Any) -> str:
    """Best-effort decode of a ``subprocess`` payload into ``str``.

    Args:
        raw: ``bytes``, ``str`` or ``None`` as produced by ``subprocess``.

    Returns:
        The decoded text (``""`` when *raw* is ``None``).
    """
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _cli_argv_prefix() -> List[str]:
    """Resolve the executable prefix used to invoke the EasyEDA CLI.

    Honours :data:`ENV_CLI_OVERRIDE` first, then ``PATH`` lookup.  Batch shims
    (``.cmd``/``.bat``) are launched through ``cmd.exe`` — *without* enabling
    ``shell=True`` — because ``CreateProcess`` cannot exec them directly.

    Returns:
        The argv prefix, e.g. ``["C:/Users/1/.local/bin/easyeda.exe"]``.
    """
    override = str(os.environ.get(ENV_CLI_OVERRIDE, "") or "").strip()
    exe = override or (shutil.which(CLI_NAME) or CLI_NAME)
    if exe.lower().endswith((".cmd", ".bat")):
        return ["cmd.exe", "/c", exe]
    return [exe]


def _tail(text: str, limit: int = 600) -> str:
    """Return the last *limit* characters of *text*, stripped."""
    clean = (text or "").strip()
    return clean if len(clean) <= limit else "..." + clean[-limit:]


def _run(args: Sequence[Any], timeout: float = 60.0) -> Dict[str, Any]:
    """Execute one EasyEDA CLI sub-command and normalise the outcome.

    This is the single chokepoint for all CLI traffic: no ``shell=True``, UTF-8
    decoding with replacement, hard timeout, and exceptions converted to
    ``ok=False`` payloads.

    Args:
        args: argv items *after* the executable, e.g.
            ``["pcb", "dump", "--out", path]``.
        timeout: Wall-clock budget in seconds.

    Returns:
        ``{"ok", "returncode", "stdout", "stderr", "error", "elapsed_sec", "cmd"}``.
        ``ok`` is ``True`` only for exit status 0.
    """
    cmd = _cli_argv_prefix() + [str(a) for a in args]
    started = time.perf_counter()

    def _elapsed() -> float:
        return round(time.perf_counter() - started, 3)

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout),
            encoding="utf-8",
            errors="replace",
            shell=False,
            **_child_process_kwargs(),
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": None,
            "stdout": _decode(exc.stdout),
            "stderr": _decode(exc.stderr),
            "error": "timeout: %s did not finish within %.1fs" % (" ".join(args), float(timeout)),
            "elapsed_sec": _elapsed(),
            "cmd": cmd,
        }
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "error": "cli_not_found: %s (%s)" % (cmd[0], exc),
            "elapsed_sec": _elapsed(),
            "cmd": cmd,
        }
    except OSError as exc:
        return {
            "ok": False,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "error": "cli_spawn_failed: %s" % (exc,),
            "elapsed_sec": _elapsed(),
            "cmd": cmd,
        }

    ok = proc.returncode == 0
    return {
        "ok": ok,
        "returncode": proc.returncode,
        "stdout": proc.stdout or "",
        "stderr": proc.stderr or "",
        "error": None if ok else "exit_%s: %s" % (proc.returncode, _tail(proc.stderr or proc.stdout)),
        "elapsed_sec": _elapsed(),
        "cmd": cmd,
    }


def _looks_too_large(text: str) -> bool:
    """Detect a transport-level "response too large" failure in CLI output."""
    lowered = (text or "").lower()
    return any(marker in lowered for marker in _TOO_LARGE_MARKERS)


def _parse_json(text: str) -> Dict[str, Any]:
    """Parse *text* as a JSON object.

    Args:
        text: Raw stdout from the CLI.

    Returns:
        ``{"ok": True, "payload": dict}`` or ``{"ok": False, "error": str}``.
    """
    stripped = (text or "").strip()
    if not stripped:
        return {"ok": False, "error": "empty_response"}
    try:
        payload = json.loads(stripped)
    except (ValueError, TypeError) as exc:
        return {"ok": False, "error": "invalid_json: %s" % (exc,)}
    if not isinstance(payload, dict):
        return {"ok": False, "error": "unexpected_json_root: %s" % (type(payload).__name__,)}
    return {"ok": True, "payload": payload}


def _project_args(project: Optional[str]) -> List[str]:
    """Build the ``--project`` global flag (omitted when *project* is empty)."""
    name = str(project or "").strip()
    return ["--project", name] if name else []


def _stable_hash(text: str) -> str:
    """Deterministic 8-hex-char digest of *text* (process-stable, unlike hash())."""
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:8]


def safe_project_name(project: str, max_len: int = 48) -> str:
    """Turn a project name into a filesystem-safe stem.

    Chinese project names are preserved (they are valid on NTFS/ext4); only
    characters that are illegal in paths are folded to ``_``.  A short stable
    hash is appended so two distinct projects can never collide after folding.

    Args:
        project: Raw project name as known by the EasyEDA daemon.
        max_len: Maximum length of the readable part of the stem.

    Returns:
        A non-empty stem such as ``RK3566_飞牛NAS_软路由_9f2a1c33``.
    """
    raw = str(project or "").strip() or "board"
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", raw)
    stem = re.sub(r"\s+", "_", stem).strip("._ ") or "board"
    if len(stem) > max_len:
        stem = stem[:max_len].rstrip("._ ") or "board"
    return "%s_%s" % (stem, _stable_hash(raw))


def work_dir() -> str:
    """Return (and create) the shared scratch directory for this bridge.

    Returns:
        Absolute path to ``<tempdir>/gpurouter``.
    """
    path = os.path.join(tempfile.gettempdir(), "gpurouter")
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
#: Backoff for failure probes: within 30 s of a failed health probe, repeated
#: health / list_boards calls reuse the cached failure instead of spawning a
#: new ``easyeda.exe`` child (which, on a broken host, pops an error dialog
#: every time).  A successful probe clears the cache immediately.
_PROBE_FAILURE_BACKOFF_SEC = 30.0
_probe_failure_cache: Dict[str, Any] = {"at": 0.0, "result": None}


def _probe(timeout: float = 20.0) -> Dict[str, Any]:
    """Probe the daemon and keep the *full* window records for internal reuse.

    Args:
        timeout: Seconds to wait for ``easyeda health``.

    Returns:
        ``{"ok": bool, "error": str|None, "daemon": dict, "windows": list}``
        where each window also carries ``documentUuid`` so :func:`list_boards`
        can report it without a second round-trip.
    """
    # Reuse a recent failure for 30 s so no other caller (EDA panel page, etc.)
    # can spawn a new child during the backoff window.
    cached = _probe_failure_cache["result"]
    if cached is not None and time.monotonic() - _probe_failure_cache["at"] < _PROBE_FAILURE_BACKOFF_SEC:
        return dict(cached)

    run = _run(["health"], timeout=timeout)
    if not run["ok"]:
        failure = {
            "ok": False,
            "error": run["error"] or "health_failed",
            "daemon": {},
            "windows": [],
            "stderr": _tail(run.get("stderr", "")),
        }
        _probe_failure_cache["result"] = dict(failure)
        _probe_failure_cache["at"] = time.monotonic()
        return failure

    parsed = _parse_json(run["stdout"])
    if not parsed["ok"]:
        failure = {
            "ok": False,
            "error": parsed["error"],
            "daemon": {},
            "windows": [],
            "stdout_tail": _tail(run["stdout"]),
        }
        _probe_failure_cache["result"] = dict(failure)
        _probe_failure_cache["at"] = time.monotonic()
        return failure

    payload = parsed["payload"]
    found = payload.get("found") if isinstance(payload.get("found"), dict) else {}
    raw = found.get("raw") if isinstance(found.get("raw"), dict) else {}

    status = str(payload.get("status") or raw.get("status") or "").lower()
    raw_windows = raw.get("windows")
    if not isinstance(raw_windows, list):
        raw_windows = payload.get("windows") if isinstance(payload.get("windows"), list) else []

    windows: List[Dict[str, Any]] = []
    for win in raw_windows:
        if not isinstance(win, dict):
            continue
        ctx = win.get("context") if isinstance(win.get("context"), dict) else {}
        windows.append(
            {
                "windowId": str(win.get("windowId") or ""),
                "projectName": str(ctx.get("projectName") or ""),
                "documentType": str(ctx.get("documentType") or ""),
                "pageVisibility": str(ctx.get("pageVisibility") or ""),
                "documentUuid": str(ctx.get("documentUuid") or ""),
            }
        )

    daemon = {
        "port": found.get("port", raw.get("port")),
        "service": found.get("service", raw.get("service")),
        "version": raw.get("version"),
        "pid": raw.get("pid"),
        "status": raw.get("status") or status,
        "host": payload.get("host"),
        "ports": payload.get("ports"),
    }

    if status != "found" and not raw_windows:
        # The CLI itself ran fine; the user simply has not opened EDA yet.
        # That is a normal idle state, not a fault: never cache it, so the
        # next probe really runs and the sidebar reconnects as soon as EDA
        # opens (no 30 s backoff penalty).
        return {
            "ok": False,
            "error": "daemon_not_found: status=%r" % (status or "unknown",),
            "daemon": daemon,
            "windows": [],
        }

    _probe_failure_cache["result"] = None
    return {"ok": True, "error": None, "daemon": daemon, "windows": windows}


def health(timeout: float = 20.0) -> dict:
    """Probe the EasyEDA daemon and enumerate its connected editor windows.

    Args:
        timeout: Seconds to wait for ``easyeda health``.

    Returns:
        ``{"ok": bool, "daemon": {...}, "windows": [{windowId, projectName,
        documentType, pageVisibility}]}``.  On failure ``ok`` is ``False`` and
        ``error`` carries the reason (``daemon_not_found`` when the CLI ran but
        no daemon answered on the port range).
    """
    probe = _probe(timeout=timeout)
    public_windows = [
        {
            "windowId": win.get("windowId", ""),
            "projectName": win.get("projectName", ""),
            "documentType": win.get("documentType", ""),
            "pageVisibility": win.get("pageVisibility", ""),
        }
        for win in probe.get("windows", [])
    ]
    result: Dict[str, Any] = {
        "ok": bool(probe.get("ok")),
        "daemon": probe.get("daemon", {}),
        "windows": public_windows,
    }
    if not probe.get("ok"):
        result["error"] = probe.get("error") or "health_failed"
    return result


def list_boards(timeout: float = 20.0) -> dict:
    """List the PCB documents currently open in connected editor windows.

    Args:
        timeout: Seconds to wait for the underlying health probe.

    Returns:
        ``{"ok": bool, "boards": [{projectName, documentUuid, windowId,
        visibility}]}``.  Only windows whose ``documentType`` is ``"pcb"`` are
        returned, de-duplicated by ``(projectName, documentUuid)`` and ordered
        with the foreground (``visible``) board first.
    """
    probe = _probe(timeout=timeout)
    if not probe.get("ok"):
        return {"ok": False, "error": probe.get("error", "health_failed"), "boards": []}

    boards: List[Dict[str, Any]] = []
    seen = set()
    for win in probe.get("windows", []):
        if str(win.get("documentType") or "").lower() != "pcb":
            continue
        project = str(win.get("projectName") or "")
        document_uuid = str(win.get("documentUuid") or "")
        key = (project, document_uuid or str(win.get("windowId") or ""))
        if key in seen:
            continue
        seen.add(key)
        boards.append(
            {
                "projectName": project,
                "documentUuid": document_uuid,
                "windowId": str(win.get("windowId") or ""),
                "visibility": str(win.get("pageVisibility") or ""),
            }
        )

    # A foregrounded board is the one the CLI acts on when --project is omitted.
    boards.sort(key=lambda b: (b.get("visibility") != "visible", b.get("projectName") or ""))
    return {"ok": True, "boards": boards}


def dump_board(
    project: str,
    out_path: str,
    include_copper: bool = True,
    timeout: float = 600.0,
) -> dict:
    """Capture the live board geometry into a self-contained JSON snapshot.

    Args:
        project: Project name or uuid (``--project``, disambiguates windows).
        out_path: Destination JSON file.  Parent directories are created.
        include_copper: Also capture tracks/vias/pours/regions/fills.
        timeout: Seconds to wait for the dump round-trip.

    Returns:
        ``{"ok": bool, "path": str, "bytes": int}``; on failure ``ok`` is
        ``False`` and ``error`` explains why (``output_missing`` when the CLI
        reported success but wrote no file).
    """
    if not str(project or "").strip():
        return {"ok": False, "error": "missing_project", "path": out_path, "bytes": 0}
    if not str(out_path or "").strip():
        return {"ok": False, "error": "missing_out_path", "path": out_path, "bytes": 0}

    try:
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    except OSError as exc:
        return {"ok": False, "error": "mkdir_failed: %s" % (exc,), "path": out_path, "bytes": 0}

    # NOTE: the real flag is `--out`, NOT `--output` (verified via
    # `easyeda pcb dump --help`); `--out` also writes `<out>.capture.json`.
    args: List[str] = ["pcb", "dump"]
    if include_copper:
        args.append("--include-copper")
    args.extend(["--out", out_path])
    args.extend(_project_args(project))

    run = _run(args, timeout=timeout)
    if not run["ok"]:
        return {
            "ok": False,
            "error": run["error"] or "dump_failed",
            "path": out_path,
            "bytes": 0,
            "stderr": _tail(run.get("stderr", "")),
            "stdout": _tail(run.get("stdout", "")),
        }

    if not os.path.isfile(out_path):
        return {
            "ok": False,
            "error": "output_missing: %s" % (out_path,),
            "path": out_path,
            "bytes": 0,
            "stdout": _tail(run.get("stdout", "")),
        }

    try:
        size = int(os.path.getsize(out_path))
    except OSError as exc:
        return {"ok": False, "error": "stat_failed: %s" % (exc,), "path": out_path, "bytes": 0}

    return {"ok": True, "path": out_path, "bytes": size, "elapsed_sec": run.get("elapsed_sec")}


def import_ses(project: str, ses_path: str, timeout: float = 600.0) -> dict:
    """Import a routed Specctra ``.ses`` file into the live board.

    Args:
        project: Project name or uuid (``--project``).
        ses_path: Path to the ``.ses`` produced by :func:`gpurouter.io.export_ses`.
        timeout: Seconds to wait for the import round-trip.

    Returns:
        ``{"ok": bool, "stdout": str}`` plus ``error`` on failure
        (``ses_not_found`` when the file does not exist locally).
    """
    if not str(project or "").strip():
        return {"ok": False, "error": "missing_project", "stdout": ""}
    ses = str(ses_path or "").strip()
    if not ses:
        return {"ok": False, "error": "missing_ses_path", "stdout": ""}
    if not os.path.isfile(ses):
        return {"ok": False, "error": "ses_not_found: %s" % (ses,), "stdout": ""}

    # The .ses path is POSITIONAL; `--project` is a global flag.
    args: List[str] = ["pcb", "import-autoroute", ses]
    args.extend(_project_args(project))

    run = _run(args, timeout=timeout)
    return {
        "ok": bool(run["ok"]),
        "stdout": run.get("stdout", ""),
        "stderr": _tail(run.get("stderr", "")),
        "error": run.get("error"),
        "elapsed_sec": run.get("elapsed_sec"),
    }


def pour_rebuild(project: str, timeout: float = 600.0,
                 net: Optional[str] = None) -> dict:
    """Recompute (re-pour) copper pours on the live board.

    Args:
        project: Project name or uuid (``--project``).
        timeout: Seconds to wait for the re-pour round-trip.
        net: Optional single net name to scope the rebuild (``--net``).
            Omitted/empty rebuilds every pour, preserving prior behaviour.

    Returns:
        ``{"ok": bool, "rebuilt": int|None, "stdout": str}``.  ``rebuilt`` is
        parsed from the CLI's human-readable summary and stays ``None`` when the
        summary does not state a count.
    """
    if not str(project or "").strip():
        return {"ok": False, "error": "missing_project", "rebuilt": None, "stdout": ""}

    args: List[str] = ["pcb", "pour-rebuild"]
    net_name = str(net or "").strip()
    if net_name:
        args.extend(["--net", net_name])
    args.extend(_project_args(project))

    run = _run(args, timeout=timeout)
    stdout = run.get("stdout", "")
    return {
        "ok": bool(run["ok"]),
        "rebuilt": _parse_rebuilt(stdout),
        "stdout": stdout,
        "stderr": _tail(run.get("stderr", "")),
        "error": run.get("error"),
        "net": net_name or None,
        "elapsed_sec": run.get("elapsed_sec"),
    }


def _parse_rebuilt(text: str) -> Optional[int]:
    """Extract the re-poured region count from CLI output, if stated."""
    patterns = (
        r'"rebuilt"\s*:\s*(\d+)',
        r"(\d+)\s*(?:pour|pours|region|regions)\s*(?:rebuilt|re-?poured|updated)",
        r"(?:rebuilt|re-?poured)\s*(\d+)\s*(?:pour|pours|region|regions)?",
    )
    for pattern in patterns:
        match = re.search(pattern, text or "", flags=re.IGNORECASE)
        if match:
            try:
                return int(match.group(1))
            except (TypeError, ValueError):
                continue
    return None


def run_drc(project: str, timeout: float = 900.0) -> dict:
    """Run the native EasyEDA DRC and normalise the flat JSON report.

    The CLI exits non-zero whenever the native verdict is ``passed:false`` while
    still printing a valid report, so stdout is parsed regardless of exit status.

    Args:
        project: Project name or uuid (``--project``).  The PCB must be the
            foreground document for the SDK to return geometry.
        timeout: Subprocess budget in seconds; the CLI's own ``--timeout`` is
            derived from it so the inner wait can never outlive the outer one.

    Returns:
        ``{"ok": bool, "total": int, "counts": dict, "violations": list,
        "raw_path": str|None}``.  When the daemon cannot transport the report
        (>32 MiB on very large boards) ``ok`` is ``False`` and ``error`` starts
        with ``response_too_large``.
    """
    if not str(project or "").strip():
        return {
            "ok": False,
            "error": "missing_project",
            "total": 0,
            "counts": {},
            "violations": [],
            "raw_path": None,
        }

    cli_timeout = int(max(30, min(3600, float(timeout) - 30)))
    args: List[str] = ["pcb", "drc", "--json", "--timeout", str(cli_timeout)]
    args.extend(_project_args(project))

    run = _run(args, timeout=timeout)
    stdout = run.get("stdout", "")
    combined = "%s\n%s" % (stdout, run.get("stderr", ""))

    parsed = _parse_json(stdout)
    if not parsed["ok"]:
        if _looks_too_large(combined) or len(stdout.encode("utf-8", errors="replace")) > _MAX_RESPONSE_BYTES:
            return {
                "ok": False,
                "error": "response_too_large: the daemon could not transport the DRC report "
                         "in one response (>= %d bytes or transport limit hit); "
                         "use `easyeda debug exec` JS-side aggregation "
                         "(lceda_bridge.run_drc_summary) - `pcb drc` has no "
                         "--region/--net/pagination flags"
                         % (_MAX_RESPONSE_BYTES,),
                "total": 0,
                "counts": {},
                "violations": [],
                "raw_path": None,
                "stderr": _tail(run.get("stderr", "")),
            }
        return {
            "ok": False,
            "error": "%s%s" % (parsed["error"], "" if run["ok"] else " (exit %s)" % (run.get("returncode"),)),
            "total": 0,
            "counts": {},
            "violations": [],
            "raw_path": None,
            "stderr": _tail(run.get("stderr", "")),
            "stdout_tail": _tail(stdout),
        }

    payload = parsed["payload"]
    violations = payload.get("violations")
    if not isinstance(violations, list):
        violations = []

    counts = payload.get("counts")
    if not isinstance(counts, dict) or not counts:
        counts = _count_by_rule(violations)

    total = payload.get("total")
    if not isinstance(total, int):
        try:
            total = int(total)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            total = len(violations)

    return {
        "ok": True,
        "passed": bool(payload.get("passed", total == 0)),
        "total": int(total),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "violations": violations,
        "raw_path": _persist_drc_raw(project, stdout),
        "elapsed_sec": run.get("elapsed_sec"),
    }


def _count_by_rule(violations: List[Any]) -> Dict[str, int]:
    """Group violations by their ``rule`` field (fallback for older payloads)."""
    counts: Dict[str, int] = {}
    for item in violations:
        if not isinstance(item, dict):
            continue
        key = str(item.get("rule") or item.get("objType") or "Unknown")
        counts[key] = counts.get(key, 0) + 1
    return counts


def run_drc_summary(project: str, timeout: float = 900.0,
                    scope: Optional[str] = None) -> dict:
    """Run native DRC and aggregate the verdict **inside** the EDA connector.

    This is the escape hatch for boards whose full JSON report exceeds the
    daemon's 32 MiB transport limit (e.g. M4).  ``easyeda pcb drc`` has no
    ``--summary`` / pagination / ``--region`` / ``--net`` flags, so aggregation
    is performed by a JS snippet executed via ``easyeda debug exec --code``;
    only a KB-scale summary crosses the transport.

    Args:
        project: Project name or uuid (``--project``).
        timeout: Seconds to wait for the round-trip.
        scope: Informational scope label (e.g. a net or region used by a
            caller-side segmentation strategy); recorded in the result only.
            The JS itself aggregates the whole board - the CLI cannot narrow it.

    Returns:
        A dict shaped like :func:`run_drc` plus ``mode='js_summary'`` and
        ``violations_available``.  When the JS reports no per-violation data the
        caller must NOT fabricate individual violations; ``by_net_counts`` and
        an explicit ``violations_available=False`` are returned instead.
        Never raises: transport/parse failures return ``ok=False`` with an
        ``error`` code, consistent with the rest of the bridge.
    """
    if not str(project or "").strip():
        return {"ok": False, "error": "missing_project", "mode": "js_summary"}

    cli_timeout = int(max(30, min(3600, timeout - 30)))
    args: List[str] = [
        "debug", "exec", "--code", _DRC_SUMMARY_JS,
        "--timeout", str(cli_timeout),
    ]
    args.extend(_project_args(project))

    run = _run(args, timeout=timeout)
    combined = (run.get("stdout", "") or "") + "\n" + (run.get("stderr", "") or "")
    if _looks_too_large(combined):
        return {
            "ok": False,
            "error": "response_too_large: debug exec aggregation did not stay small",
            "mode": "js_summary", "scope": scope,
        }

    # `debug exec` may print the JSON string directly or wrap it in a result
    # envelope; accept both by pulling the first {...} block when needed.
    parsed = _parse_json(run.get("stdout", ""))
    if not parsed["ok"]:
        text = (run.get("stdout", "") or "").strip()
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            parsed = _parse_json(text[start:end + 1])
    if not parsed["ok"]:
        return {
            "ok": False,
            "error": "invalid_js_summary: %s" % (parsed["error"],),
            "mode": "js_summary", "scope": scope,
            "stdout": _tail(run.get("stdout", "")),
        }

    payload = dict(parsed["payload"])
    # Some connectors double-encode the JS string result.
    if isinstance(payload.get("result"), str):
        inner = _parse_json(payload["result"])
        if inner["ok"]:
            payload = dict(inner["payload"])
    payload.setdefault("mode", "js_summary")
    payload.setdefault("violations_available", False)
    payload.setdefault("by_net_counts", {})
    payload.setdefault("counts", {})
    payload.setdefault("total", 0)
    payload["scope"] = scope
    payload["response_bytes"] = len((run.get("stdout", "") or "").encode("utf-8"))
    if not run["ok"] and "error" not in payload:
        payload["error"] = run.get("error")
    payload["ok"] = bool(payload.get("ok", run["ok"]))
    return payload


def _persist_drc_raw(project: str, stdout: str) -> Optional[str]:
    """Store the untouched DRC JSON next to the other artefacts.

    Args:
        project: Project name, used to build the file stem.
        stdout: Raw JSON text emitted by the CLI.

    Returns:
        Absolute path of the persisted report, or ``None`` when writing failed.
    """
    try:
        stem = safe_project_name(project)
        out_path = os.path.join(work_dir(), "drc_%s_%d.json" % (stem, int(time.time())))
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(stdout)
        return out_path
    except OSError:
        return None


def rip_up(project: str, keep_locked: bool = True, timeout: float = 600.0,
           nets: Optional[Sequence[str]] = None, keep_vias: bool = False) -> dict:
    """Delete routed tracks and vias so the board can be re-routed.

    The CLI always preserves the board outline and locked primitives (see
    ``easyeda pcb rip-up --help``), so *keep_locked* is accepted for API
    stability and recorded in the result but cannot weaken that guarantee.

    Args:
        project: Project name or uuid (``--project``).
        keep_locked: Kept for signature compatibility; the CLI has no flag for
            it because locked copper is never touched.
        timeout: Seconds to wait for the rip-up round-trip.
        nets: Optional net names to scope the rip-up (``--net`` per name).
            Omitted/empty means all routed nets, preserving prior behaviour.
        keep_vias: When true, only tracks should be deleted and every via
            kept.  The ``easyeda pcb rip-up`` CLI has no such flag, so this
            fallback path reports ``keep_vias_applied: false`` instead of
            silently clearing vias; the plugin-bridge / extension path is the
            one that really keeps vias.  With the default false the reply
            keeps its exact previous shape (no extra keys).

    Returns:
        ``{"ok": bool, "stdout": str}`` plus ``error`` on failure.
    """
    if not str(project or "").strip():
        return {"ok": False, "error": "missing_project", "stdout": ""}

    args: List[str] = ["pcb", "rip-up"]
    for net in (str(n).strip() for n in (nets or ())):
        if net:
            args.extend(["--net", net])
    args.extend(_project_args(project))

    run = _run(args, timeout=timeout)
    report = {
        "ok": bool(run["ok"]),
        "stdout": run.get("stdout", ""),
        "stderr": _tail(run.get("stderr", "")),
        "error": run.get("error"),
        "keep_locked": bool(keep_locked),
        "nets": [str(n) for n in (nets or ())],
        "elapsed_sec": run.get("elapsed_sec"),
    }
    if keep_vias:
        report["keep_vias"] = True
        # Honest limitation: the CLI cannot scope the deletion to tracks.
        report["keep_vias_applied"] = False
        report["keep_vias_note"] = (
            "CLI 兜底路径（easyeda pcb rip-up）不支持保留过孔；"
            "本次清线走线和过孔都会被清除。连接嘉立创 EDA 扩展后再用"
            "「清线保留过孔」才能真正只删走线。")
    return report
