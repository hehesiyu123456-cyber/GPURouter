"""S6-1 real-machine closed-loop evidence runner.

Runs: health -> licence -> LCEDA status -> pcb dump --include-copper ->
POST /api/route -> poll /api/status -> POST /api/lceda/push -> health again.
Every step's raw JSON is persisted to ``s6_e2e_log.json``.

The project must be a *work copy* opened in the daemon. This script refuses to
run against any project whose name is not in the explicit allow-list.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

# Running as ``python scripts/s6_e2e_run.py`` puts scripts/ on sys.path[0];
# add the repository root so ``gpurouter`` resolves without an install step.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BASE_DEFAULT = "http://127.0.0.1:8766"
PROJECT_ALLOWLIST = {"m2_cyberduck"}
KEY_FILE = REPO_ROOT / "jobs" / "s6_e2e.key"
DUMP_PATH = REPO_ROOT / "benchmarks" / "out" / "s6_e2e_m2_cyberduck.json"

# The evidence log is configurable (``GPUROUTER_E2E_LOG`` -> repo default ->
# explicit unavailable).  ``main`` resolves it and refuses to run when the
# path is unavailable instead of silently writing to a hard-coded drive.
LOG_PATH: Path = REPO_ROOT / "benchmarks" / "out" / "s6_e2e_log.json"
LOG_REASON: str = ""


def _http(method: str, url: str, body: Optional[Dict[str, Any]] = None,
          timeout: float = 60.0) -> Dict[str, Any]:
    """Issue one HTTP call and normalise both success and failure to JSON."""
    data: Optional[bytes] = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", "replace")
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")
        status = int(exc.code)
    except Exception as exc:  # noqa: BLE001 - evidence must never crash
        return {"ok": False, "transport_error": f"{type(exc).__name__}: {exc}",
                "elapsed_sec": round(time.time() - started, 3)}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = {"raw": text[:4000]}
    if isinstance(payload, dict):
        payload = dict(payload)
        payload["_http_status"] = status
    return dict(payload, elapsed_sec=round(time.time() - started, 3)) if isinstance(payload, dict) else {"raw": payload}


class _LogRefused(Exception):
    """Raised when the evidence log cannot be written (already reported)."""


def _write_log(log: Dict[str, Any], path: Path) -> None:
    """Persist the evidence log; convert OSError into a REFUSED verdict."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(log, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    except OSError as exc:
        print(f"[e2e] REFUSED: cannot write evidence log {path}: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise _LogRefused from exc


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute the closed loop and persist every observation."""
    try:
        return _run(argv)
    except _LogRefused:
        return 2


def _run(argv: Optional[Sequence[str]] = None) -> int:
    """Body of :func:`main` (see there for the REFUSED contract)."""
    parser = argparse.ArgumentParser(prog="s6_e2e_run")
    parser.add_argument("--base", default=BASE_DEFAULT)
    parser.add_argument("--project", default="m2_cyberduck")
    parser.add_argument("--max-iters", type=int, default=2)
    parser.add_argument("--speed-mode", default="speed")
    parser.add_argument("--final-legalize", type=int, default=1,
                        help="0 disables the monotone guard (S6-2 engine bug workaround)")
    parser.add_argument("--poll-timeout", type=float, default=900.0)
    parser.add_argument("--log-path", default=None,
                        help="evidence log path; default resolves GPUROUTER_E2E_LOG "
                             "then benchmarks/out/s6_e2e_log.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    global LOG_PATH, LOG_REASON
    from gpurouter import artifact_paths

    if args.log_path:
        LOG_PATH = Path(args.log_path).expanduser()
        LOG_REASON = f"using --log-path {LOG_PATH}"
        ancestor, why = artifact_paths.writable_ancestor(LOG_PATH)
        if ancestor is None:
            print(f"[e2e] REFUSED: --log-path {LOG_PATH} is not writable: {why}",
                  file=sys.stderr)
            return 2
        LOG_REASON = f"{LOG_REASON}; {why}"
    else:
        resolution = artifact_paths.resolve_e2e_log_path()
        LOG_PATH = resolution.path
        LOG_REASON = resolution.reason
        if not resolution.available:
            print(f"[e2e] REFUSED: {resolution.reason}", file=sys.stderr)
            return 2

    if args.project not in PROJECT_ALLOWLIST:
        print(f"[e2e] REFUSED: {args.project} is not a permitted work copy", file=sys.stderr)
        return 2
    try:
        code = KEY_FILE.read_text(encoding="utf-8").strip() if KEY_FILE.is_file() else ""
    except OSError as exc:
        print(f"[e2e] REFUSED: cannot read {KEY_FILE}: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2
    if not code:
        print(f"[e2e] REFUSED: missing {KEY_FILE}", file=sys.stderr)
        return 2

    base = args.base.rstrip("/")
    log: Dict[str, Any] = {
        "meta": {
            "stage": "S6-1",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base": base,
            "project": args.project,
            "safety": "work copy only; original LCEDA-Pro/projects untouched",
            "max_iters": args.max_iters,
            "speed_mode": args.speed_mode,
            "log_path": str(LOG_PATH),
            "log_path_reason": LOG_REASON,
        },
        "steps": [],
    }

    def step(name: str, detail: str, run: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        """Record one step (raw payload + verdict) and flush the log."""
        entry: Dict[str, Any] = {"name": name, "detail": detail,
                                 "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        try:
            result = run()
            entry["result"] = result
            entry["success"] = bool(result.get("ok"))
        except Exception as exc:  # noqa: BLE001
            entry["success"] = False
            entry["result"] = {"error": f"{type(exc).__name__}: {exc}"}
        entry["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        log["steps"].append(entry)
        _write_log(log, LOG_PATH)
        print(f"[e2e] {name}: {'OK' if entry['success'] else 'FAIL'}", flush=True)
        return entry["result"]

    step("01_health", "loopback engine liveness", lambda: _http("GET", base + "/api/health"))
    step("02_license", "beta gate state", lambda: _http("GET", base + "/api/license"))
    lceda = step("03_lceda_status", "daemon + open PCB documents",
                 lambda: _http("GET", base + "/api/lceda/status", timeout=30))

    dump_result: Dict[str, Any] = {}
    def do_dump() -> Dict[str, Any]:
        """Read the live board with --include-copper via the existing bridge."""
        from gpurouter.io import lceda_bridge

        DUMP_PATH.parent.mkdir(parents=True, exist_ok=True)
        raw = lceda_bridge.dump_board(args.project, str(DUMP_PATH), include_copper=True)
        raw["endpoint_check"] = _http(
            "POST", base + "/api/lceda/pull", {"project": args.project}, timeout=90
        )
        return raw

    dump_result = step("04_pcb_dump", "easyeda pcb dump --include-copper", do_dump)
    board_path = str(dump_result.get("path") or (dump_result.get("endpoint_check") or {}).get("board_path") or "")

    started: Dict[str, Any] = {}
    if board_path:
        def do_route() -> Dict[str, Any]:
            """Start one real routing job on the dumped snapshot."""
            return _http("POST", base + "/api/route", {
                "board_path": board_path,
                "beta_code": code,
                "project": args.project,
                "pitch_mil": 2.0,
                "via_cost": 38.0,
                "max_iters": int(args.max_iters),
                "speed_mode": args.speed_mode,
                "corner_style": "45",
                "dfm_safe": True,
                "final_legalize": bool(int(args.final_legalize)),
            }, timeout=60)

        started = step("05_route_start", "POST /api/route", do_route)

    job_id = str(started.get("job_id") or "")
    if job_id:
        def do_poll() -> Dict[str, Any]:
            """Poll /api/status until done/error or timeout; keep a sparse trace."""
            deadline = time.time() + float(args.poll_timeout)
            trace: list[Dict[str, Any]] = []
            last: Dict[str, Any] = {}
            count = 0
            while time.time() < deadline:
                count += 1
                snap = _http("GET", base + "/api/status?job_id=" + job_id, timeout=30)
                if snap.get("ok"):
                    last = snap
                    if count % 5 == 1 or snap.get("state") in ("done", "error"):
                        trace.append({
                            "poll": count,
                            "state": snap.get("state"),
                            "stage": snap.get("stage"),
                            "overall_pct": (snap.get("progress") or {}).get("overall_pct"),
                            "completion_pct": snap.get("completion_pct"),
                            "conflicts": snap.get("conflicts"),
                        })
                    if snap.get("state") in ("done", "error"):
                        return {"ok": snap.get("state") == "done", "polls": count,
                                "final": snap, "trace": trace}
                time.sleep(2.0)
            return {"ok": False, "error": "poll_timeout", "polls": count,
                    "last": last, "trace": trace}

        step("06_status_poll", "GET /api/status until terminal state", do_poll)

        final = next((s["result"] for s in log["steps"] if s["name"] == "06_status_poll"), {})
        terminal = final.get("final") or {}
        ses = str(terminal.get("ses_url") or "")
        ses_path = ""
        if ses.startswith("/api/download/"):
            ses_path = str(Path(__file__).resolve().parents[1] / "jobs" / job_id / "routed.ses")
        def do_push() -> Dict[str, Any]:
            """Write the routed SES back to the very same work copy."""
            return _http("POST", base + "/api/lceda/push", {
                "project": args.project, "ses_path": ses_path,
            }, timeout=600)

        if ses_path and Path(ses_path).is_file():
            step("07_lceda_push", "POST /api/lceda/push (rip-up + import + pour + DRC)", do_push)
        else:
            log["steps"].append({
                "name": "07_lceda_push", "success": False,
                "detail": "skipped: no .ses produced by the job",
                "result": {"ses_url": ses, "ses_path": ses_path,
                           "error": str(terminal.get("error") or "no_ses")},
            })
            _write_log(log, LOG_PATH)

    step("08_health_after", "daemon/engine still healthy after writeback",
         lambda: _http("GET", base + "/api/health"))
    step("09_lceda_after", "daemon windows after writeback",
         lambda: _http("GET", base + "/api/lceda/status", timeout=30))

    log["meta"]["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log["meta"]["verdict"] = "PASS" if all(
        s.get("success") for s in log["steps"]
        if s["name"] in {"01_health", "03_lceda_status", "04_pcb_dump", "05_route_start", "06_status_poll"}
    ) else "PARTIAL"
    _write_log(log, LOG_PATH)
    print(f"[e2e] log -> {LOG_PATH} ({LOG_PATH.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
