"""S5-7 / P0-4 · same-input, byte-level SES reproducibility verification.

Runs the *existing* benchmark runner twice with identical inputs/parameters and
compares the exported SES byte-for-byte (SHA-256 + first differing byte).  The
routing algorithm and engine configuration are NOT duplicated here: both runs
delegate to :func:`benchmarks.run_mature_vs_manual.run_one`.

Outputs ``benchmarks/out/repro_<tag>.json`` (live) or
``benchmarks/out/repro_<tag>_dryrun.json`` (dry-run).  A dry-run uses mock SES
bytes, so the hash/diff/report logic can be verified without a GPU or board
dump.  Nothing in this module changes ``GPUROUTER_BATCH_ROUTE`` (its default
stays "0"); the value is only recorded in the report's environment section.

Usage::

    python benchmarks/run_reproducibility.py --board M2 --dry-run
    python benchmarks/run_reproducibility.py --board M2 --dry-run --mock-diff-at 12
    python benchmarks/run_reproducibility.py --board M2          # real 2x run
    python benchmarks/run_reproducibility.py --list-boards
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import sys
import time
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks import input_manifest  # noqa: E402

OUT = os.path.join(ROOT, "benchmarks", "out")

# Tags understood by the shared benchmark runner (benchmarks.run_mature_vs_manual).
# The concrete board paths / engine config are resolved lazily from that module,
# never copied into this harness.
KNOWN_BOARDS = ("M1", "M2", "M3", "M4", "hs_huangshan_4L", "mb1_6L")

# Environment is recorded for reproducibility evidence only; no variable is set
# or mutated by this harness.
ENV_KEYS = (
    "TEMP", "TMP", "CUPY_CACHE_DIR", "PIP_CACHE_DIR",
    "GPUROUTER_BACKEND", "GPUROUTER_BATCH_ROUTE",
    "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
)


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable without GPU / board data)
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    """Return the lowercase hex SHA-256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def first_diff_byte(a: bytes, b: bytes) -> Optional[int]:
    """Index of the first differing byte, or ``None`` when byte-identical.

    When one byte string is a prefix of the other, the reported offset is
    ``min(len(a), len(b))`` (the position where the shorter input runs out).
    """
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else None


def compare_ses(first: bytes, second: bytes) -> dict:
    """Compare two SES payloads and return the reproducibility verdict block."""
    return {
        "pass": first == second,
        "verdict": "pass" if first == second else "fail",
        "first_diff_byte": first_diff_byte(first, second),
        "ses_sha256": [sha256_bytes(first), sha256_bytes(second)],
        "ses_bytes": [len(first), len(second)],
    }


def failed_comparison(reason: str, available_shas: list) -> dict:
    """Verdict block for a run that could not produce two comparable SES files."""
    return {
        "pass": False,
        "verdict": "fail",
        "first_diff_byte": None,
        "ses_sha256": [available_shas[0] if len(available_shas) > 0 else None,
                       available_shas[1] if len(available_shas) > 1 else None],
        "ses_bytes": [],
        "reason": reason,
    }


def build_environment() -> dict:
    """Snapshot interpreter/platform and routing-relevant environment variables."""
    return {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "os": os.name,
        "cwd": os.getcwd(),
        # Record every monitored key, including unset ones (null): an unset
        # GPUROUTER_BATCH_ROUTE means the built-in default "0" applies.  This
        # harness never sets or changes these variables; it only observes them.
        "env": {k: os.environ.get(k) for k in ENV_KEYS},
    }


# ---------------------------------------------------------------------------
# Board resolution — reuse the existing runner's registry and engine config
# ---------------------------------------------------------------------------
def normalize_board(raw: str) -> str:
    """Map a case-insensitive board tag to its canonical tag."""
    key = str(raw).strip().lower()
    for tag in KNOWN_BOARDS:
        if tag.lower() == key:
            return tag
    raise ValueError(f"unknown board {raw!r}; known: {', '.join(KNOWN_BOARDS)}")


def resolve_board(tag: str) -> dict:
    """Return the board config dict from the shared benchmark runner."""
    canonical = normalize_board(tag)
    # Lazy import: dry-run / unit tests never need CuPy, Shapely or a GPU.
    from benchmarks.run_mature_vs_manual import BOARDS  # type: ignore

    for cfg in BOARDS:
        if cfg["tag"].lower() == canonical.lower():
            return dict(cfg)
    raise ValueError(f"board {canonical!r} missing from shared benchmark runner registry")


# ---------------------------------------------------------------------------
# Mock SES for --dry-run
# ---------------------------------------------------------------------------
def mock_ses_bytes(tag: str, params: dict, diff_at: Optional[int] = None) -> bytes:
    """Deterministic mock SES payload; optionally flip one byte for a fail case."""
    lines = [
        f"(session repro_mock_{tag}",
        f"  (base_design repro_mock_{tag})",
        "  (comment \"MOCK SES - NOT routing output\")",
        "  (routes",
        "    (resolution mil 1000)",
        "    (network_out",
        "      (net MOCK_NET",
        "        (wire",
        "          (path F.Cu 6",
        "            0 0 1000 0",
        "          )",
        "        )",
        "      )",
        "    )",
        "  )",
        ")",
        "",
    ]
    # Embed parameters so a config change is reflected in the mock payload.
    lines.insert(2, f"  (comment \"pitch_mil={params['pitch_mil']} "
                    f"max_iters={params['max_iters']}\")")
    data = bytearray("\n".join(lines).encode("utf-8"))
    if diff_at is not None:
        if not 0 <= diff_at < len(data):
            raise ValueError(f"--mock-diff-at {diff_at} outside mock SES ({len(data)} bytes)")
        data[diff_at] = ord("X") if data[diff_at] != ord("X") else ord("Y")
    return bytes(data)


def mock_input_sha(tag: str, params: dict) -> str:
    """Stable stand-in for an input SHA when no board dump is needed (dry-run)."""
    seed = json.dumps({"tag": tag, "mock_params": params}, sort_keys=True).encode("utf-8")
    return sha256_bytes(seed)


# ---------------------------------------------------------------------------
# Report assembly / IO
# ---------------------------------------------------------------------------
def build_report(
    *,
    tag: str,
    mode: str,
    input_info: dict,
    command: list,
    parameters: dict,
    environment: dict,
    comparison: dict,
    runs: list,
    note: Optional[str] = None,
) -> dict:
    """Assemble the full evidence JSON (all required P0-4 fields)."""
    return {
        "schema_version": 1,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode,
        "board": tag,
        "input": input_info,
        "command": command,
        "command_string": shlex.join(command),
        "parameters": parameters,
        "environment": environment,
        "runs": runs,
        "ses_sha256": comparison["ses_sha256"],
        "verdict": comparison["verdict"],
        "pass": comparison["pass"],
        "first_diff_byte": comparison["first_diff_byte"],
        "note": note or ("mock SES comparison; no routing was executed"
                         if mode == "dry-run" else
                         "two consecutive runs of benchmarks.run_mature_vs_manual.run_one"),
    }


def report_path(tag: str, mode: str, out: Optional[str] = None) -> str:
    """Default evidence path: ``out/repro_<tag>[_dryrun].json``."""
    if out:
        return os.path.abspath(out)
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]", "_", tag)
    suffix = "_dryrun" if mode == "dry-run" else ""
    return os.path.join(OUT, f"repro_{safe_tag}{suffix}.json")


def write_report(report: dict, path: str) -> str:
    """Write the report with stable formatting; return the absolute path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return os.path.abspath(path)


# ---------------------------------------------------------------------------
# Execution modes
# ---------------------------------------------------------------------------
def run_dry_run(tag: str, pitch: float, max_iters: int,
                mock_diff_at: Optional[int] = None,
                command: Optional[list] = None,
                out: Optional[str] = None) -> dict:
    """Verify hashing / diff / report fields with mock SES; never touches GPU."""
    canonical = normalize_board(tag)
    params = {"pitch_mil": pitch, "max_iters": max_iters, "runs": 2}
    first = mock_ses_bytes(canonical, params)
    second = mock_ses_bytes(canonical, params, diff_at=mock_diff_at)
    comparison = compare_ses(first, second)
    runs = [
        {"index": i + 1, "source": "mock SES", "ses_sha256": sha, "ses_bytes": n}
        for i, (sha, n) in enumerate(zip(comparison["ses_sha256"], comparison["ses_bytes"]))
    ]
    report = build_report(
        tag=canonical, mode="dry-run",
        input_info={"path": None, "sha256": mock_input_sha(canonical, params),
                    "exists": False, "mock": True},
        command=command or [sys.executable, "benchmarks/run_reproducibility.py",
                            "--board", canonical, "--dry-run"],
        parameters=dict(params, mock_diff_at=mock_diff_at, dry_run=True),
        environment=build_environment(),
        comparison=comparison, runs=runs,
    )
    path = write_report(report, report_path(canonical, "dry-run", out))
    report["report_path"] = path
    return report


def run_live(tag: str, pitch: Optional[float] = None, max_iters: Optional[int] = None,
             board_path: Optional[str] = None,
             command: Optional[list] = None,
             out: Optional[str] = None) -> dict:
    """Run the shared benchmark runner twice and compare the exported SES bytes."""
    canonical = normalize_board(tag)
    cfg = resolve_board(canonical)
    from benchmarks.run_mature_vs_manual import DATA as RUN_DATA, OUT as RUN_OUT  # type: ignore
    from benchmarks.run_mature_vs_manual import run_one  # type: ignore

    pitch = float(cfg.get("pitch_mil", 2.0) if pitch is None else pitch)
    max_iters = int(cfg.get("max_iters", 8) if max_iters is None else max_iters)
    strict_legalize = bool(cfg.get("strict_legalize", True))
    fpc_mode = bool(cfg.get("fpc_mode", False))
    params = {
        "pitch_mil": pitch, "max_iters": max_iters,
        "post_smooth": True, "strict_legalize": strict_legalize,
        "fpc_mode": fpc_mode, "runs": 2, "dry_run": False,
    }

    # S5 任务 B: resolve the input through the manifest gate.  A missing /
    # copper-less dump produces an explicit "unavailable" evidence record and
    # NEVER falls back to a legacy D: path.
    check = input_manifest.check_input(canonical)
    if board_path:
        # Explicit operator override is allowed for a freshly provisioned file.
        input_path = os.path.abspath(board_path)
        check = dict(check, path=input_path, availability=(
            "available" if os.path.isfile(input_path) else "unavailable"),
            reason=None if os.path.isfile(input_path) else f"override not found: {input_path}")
    else:
        input_path = check.get("path") or os.path.join(RUN_DATA, cfg.get("dump") or "")
    ses_path = os.path.join(RUN_OUT, f"{cfg['tag']}_smoothed.ses")
    input_info = {
        "path": input_path,
        "sha256": sha256_file(input_path) if os.path.isfile(input_path) else None,
        "exists": os.path.isfile(input_path),
        "mock": False,
        "check": check,
    }
    if check["availability"] != "available" or not input_info["exists"]:
        # Still write evidence with a null input SHA and a fail verdict; the
        # runner itself would also fail on this input.  The verdict reason is
        # explicit and the re-capture command is attached when applicable.
        note = (f"Input unavailable: {check.get('reason')}; no routing executed. "
                f"Re-capture: {check.get('recapture_command')}"
                if check.get("recapture_command") else
                f"Input unavailable: {check.get('reason') or input_path}; no routing executed.")
        report = build_report(
            tag=canonical, mode="live", input_info=input_info,
            command=command or [], parameters=params, environment=build_environment(),
            comparison=failed_comparison(f"input unavailable: {check.get('reason') or input_path}", []),
            runs=[], note=note,
        )
        path = write_report(report, report_path(canonical, "live", out))
        report["report_path"] = path
        return report

    payloads: list = []
    runs: list = []
    error: Optional[str] = None
    for index in (1, 2):
        # Remove the prior artifact so a failed run can never be hashed as if
        # it were fresh output.
        if os.path.exists(ses_path):
            os.remove(ses_path)
        t0 = time.perf_counter()
        row = run_one(cfg, pitch, max_iters, strict_legalize=strict_legalize,
                      fpc_mode=fpc_mode)
        elapsed = round(time.perf_counter() - t0, 2)
        if row.get("status") != "done" or not os.path.isfile(ses_path):
            error = (f"run {index} did not produce SES: "
                     f"status={row.get('status')} error={row.get('error')}")
            runs.append({"index": index, "status": "error", "error": error,
                         "elapsed_sec": elapsed, "ses_sha256": None, "ses_bytes": None})
            break
        with open(ses_path, "rb") as fh:
            data = fh.read()
        payloads.append(data)
        runs.append({
            "index": index, "status": "done", "ses_path": os.path.abspath(ses_path),
            "ses_sha256": sha256_bytes(data), "ses_bytes": len(data),
            "elapsed_sec": elapsed,
        })

    comparison = (compare_ses(payloads[0], payloads[1]) if len(payloads) == 2
                  else failed_comparison(error or "incomplete runs",
                                         [r.get("ses_sha256") for r in runs]))
    report = build_report(
        tag=canonical, mode="live", input_info=input_info,
        command=command or [], parameters=params, environment=build_environment(),
        comparison=comparison, runs=runs,
    )
    path = write_report(report, report_path(canonical, "live", out))
    report["report_path"] = path
    return report


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default=None, help="Board tag, e.g. M2 (26s-class lightweight)")
    ap.add_argument("--list-boards", action="store_true", help="List known board tags and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="Use deterministic mock SES bytes; no GPU / board dump needed")
    ap.add_argument("--mock-diff-at", type=int, default=None,
                    help="Dry-run only: flip the byte at this offset in the 2nd mock SES")
    ap.add_argument("--pitch", type=float, default=2.0, help="Pitch in mil (live: override runner)")
    ap.add_argument("--max-iters", type=int, default=None,
                    help="Iteration budget (live: default from shared runner config)")
    ap.add_argument("--board-path", default=None, help="Override input board dump path (live)")
    ap.add_argument("--out", default=None, help="Explicit report JSON path")
    args = ap.parse_args(argv)

    if args.list_boards:
        print("known boards: " + ", ".join(KNOWN_BOARDS))
        return 0
    if not args.board:
        ap.error("--board is required (or use --list-boards)")
    if args.mock_diff_at is not None and not args.dry_run:
        ap.error("--mock-diff-at is only valid with --dry-run")
    try:
        canonical = normalize_board(args.board)
        if args.dry_run:
            report = run_dry_run(
                canonical, args.pitch,
                args.max_iters if args.max_iters is not None else 8,
                mock_diff_at=args.mock_diff_at,
                command=[sys.executable, "benchmarks/run_reproducibility.py",
                         "--board", canonical, "--dry-run"]
                + (["--mock-diff-at", str(args.mock_diff_at)]
                   if args.mock_diff_at is not None else []),
                out=args.out,
            )
        else:
            report = run_live(
                canonical, pitch=args.pitch, max_iters=args.max_iters,
                board_path=args.board_path,
                command=[sys.executable, "benchmarks/run_reproducibility.py",
                         "--board", canonical],
                out=args.out,
            )
    except ValueError as exc:
        ap.error(str(exc))
        return 2  # pragma: no cover - argparse.error raises SystemExit

    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
