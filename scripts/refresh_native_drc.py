"""S5-2 / P0-2 · Native DRC refresh tool-chain (tool/report layer only).

Pipeline (per board), reproducing the fixed order of ``_tool_lceda_push``:

    rip-up -> import-autoroute -> pour-rebuild -> pcb drc

Every board gets a canonical ``<tag>_native_drc.json`` carrying provenance
metadata (``ses_sha256`` / ``ses_mtime`` / ``drc_mtime`` / ``available`` /
``reason``) plus a hard assertion ``drc_mtime >= ses_mtime``.  A DRC captured
before its SES is *stale*: the canonical file is NOT touched, a
``<tag>_native_drc.stale.json`` evidence file is written, and the tool exits
non-zero.  A missing/limited DRC never gets fabricated data -- ``available``
is ``False`` and ``reason`` says exactly why.

The 32 MiB transport truncation is handled by routing the DRC step through
``lceda_bridge.run_drc_summary()`` (JS-side aggregation via ``debug exec``), or
by an explicit per-net/per-region segmentation interface
(:func:`merge_segmented_summaries`) whose pieces are merged by summation.  The
CLI's ``pcb drc`` has no ``--summary``/``--net``/``--region``/pagination flags,
so those strategies are the only honest way around the limit.

This environment has no EDA daemon and no D: drive; use ``--dry-run`` to
validate inputs and ``--mock-drc`` (test-only) to exercise the metadata/assert
logic with a supplied DRC JSON.  No real EDA/long evaluation is performed here.

Run (Windows, ASCII junction + env from gpu_env.bat)::

    export TEMP='E:\\gpurouter\\.tmp' TMP='E:\\gpurouter\\.tmp' \\
        CUPY_CACHE_DIR='E:\\gpurouter\\.cupy-cache'
    cd /e/gpurouter && .venv/Scripts/python.exe \\
        01-*/scripts/refresh_native_drc.py --config <boards.json> --dry-run
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# --- ASCII-junction bootstrap (same trick as tests/test_connectivity_metrics.py)
_PKG = None
try:
    import glob
    _candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
    if _candidates:
        _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
except Exception:
    pass
if not _PKG:
    _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from gpurouter.io import lceda_bridge  # noqa: E402

# scripts/ lives directly under the gpurouter repository root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The SES / reports live one level above the repo root in the project layout
# used here; fall back to the in-repo benchmarks/out when absent.
DEFAULT_OUT_DIR = os.path.join(_REPO_ROOT, "benchmarks", "out")

#: Default six-board SES stems, resolved relative to --ses-dir.
SES_STEMS = {
    "M1": "M1_smoothed.ses",
    "M2": "M2_smoothed.ses",
    "M3": "M3_smoothed.ses",
    "M4": "M4_smoothed.ses",
    "hs_huangshan_4L": "hs_huangshan_4L_smoothed.ses",
    "mb1_6L": "mb1_6L_smoothed.ses",
}

#: Project names may be given in a boards config; left blank the operator must
#: pass --project or the tool refuses to touch a board (no guessing windows).
MODE_DIRECT = "direct_json"
MODE_JS = "js_summary"
MODE_SEGMENTED = "segmented_merge"


# ---------------------------------------------------------------------------
# metadata / freshness helpers (pure, mock-friendly)
# ---------------------------------------------------------------------------
def _sha256(path: str) -> Tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _iso_local(ns: int) -> str:
    """Format epoch nanoseconds as a local ISO-8601 timestamp."""
    seconds, nanos = divmod(int(ns), 1_000_000_000)
    dt = _dt.datetime.fromtimestamp(seconds).astimezone()
    return "%s.%06d%s" % (
        dt.strftime("%Y-%m-%dT%H:%M:%S"),
        nanos // 1000,
        dt.strftime("%z")[:3] + ":" + dt.strftime("%z")[3:],
    )


def _ses_metadata(ses_path: str) -> Dict[str, Any]:
    if not os.path.isfile(ses_path):
        return {"found": False, "path": ses_path}
    st = os.stat(ses_path)
    sha, size = _sha256(ses_path)
    return {
        "found": True,
        "path": os.path.abspath(ses_path),
        "ses_sha256": sha,
        "ses_bytes": size,
        "ses_mtime": _iso_local(st.st_mtime_ns),
        "ses_mtime_epoch_ns": int(st.st_mtime_ns),
    }


def _drc_metadata(drc_path: str) -> Dict[str, Any]:
    if not os.path.isfile(drc_path):
        return {"found": False, "path": drc_path}
    st = os.stat(drc_path)
    sha, size = _sha256(drc_path)
    return {
        "found": True,
        "path": os.path.abspath(drc_path),
        "drc_bytes": size,
        "drc_mtime": _iso_local(st.st_mtime_ns),
        "drc_mtime_epoch_ns": int(st.st_mtime_ns),
        "drc_sha256": sha,
    }


def check_freshness(ses_meta: Dict[str, Any], drc_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Assert ``drc_mtime >= ses_mtime`` using nanosecond precision.

    Returns a serialisable verdict dict (never raises)::

        {"drc_after_ses": bool, "stale": bool,
         "reason": str|None, "delta_ns": int|None}
    """
    if not ses_meta.get("found"):
        return {"drc_after_ses": False, "stale": True,
                "reason": "ses_not_found", "delta_ns": None}
    if not drc_meta.get("found"):
        return {"drc_after_ses": False, "stale": True,
                "reason": "drc_not_found", "delta_ns": None}
    delta = int(drc_meta["drc_mtime_epoch_ns"]) - int(ses_meta["ses_mtime_epoch_ns"])
    if delta >= 0:
        return {"drc_after_ses": True, "stale": False, "reason": None, "delta_ns": delta}
    return {
        "drc_after_ses": False,
        "stale": True,
        "reason": "drc_mtime_before_ses_mtime (DRC is %d ns older than SES)" % (-delta),
        "delta_ns": delta,
    }


def _validate_drc_payload(payload: Dict[str, Any], mode: str) -> Optional[str]:
    """Return a reason string when a DRC payload is malformed, else ``None``."""
    if not isinstance(payload, dict):
        return "drc_payload_not_a_dict"
    counts = payload.get("counts")
    if not isinstance(counts, dict):
        return "drc_counts_not_a_dict"
    total = payload.get("total")
    if not isinstance(total, int):
        return "drc_total_not_an_int"
    if mode in (MODE_JS, MODE_SEGMENTED) and payload.get("violations_available", False):
        # JS summaries are allowed to include per-violation data when the
        # connector actually exposes it; otherwise by_net_counts is mandatory.
        pass
    if mode in (MODE_JS, MODE_SEGMENTED) and not payload.get("violations_available", False):
        if not isinstance(payload.get("by_net_counts"), dict):
            return "js_summary_missing_by_net_counts"
    return None


def _atomically_write(path: str, payload: Dict[str, Any]) -> None:
    """Write JSON via a sibling temp file + ``os.replace`` (fresh mtime)."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _stale_evidence_path(drc_path: str) -> str:
    stem = drc_path[:-5] if drc_path.lower().endswith(".json") else drc_path
    return stem + ".stale.json"


# ---------------------------------------------------------------------------
# 32MB-truncation strategies
# ---------------------------------------------------------------------------
def merge_segmented_summaries(segments: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge per-net/per-region DRC summaries into one canonical summary.

    Each segment is a dict returned by :func:`run_drc_summary` with a ``scope``
    label and ``counts`` / ``by_net_counts`` counters.  Counts are summed; a
    segment with ``ok=False`` or ``violations_available=True`` but missing data
    makes the merge fail with an explicit ``reason`` (never guessed numbers).
    This is the interface for a future CLI ``--net``/``--region`` segmentation
    path; the current CLI has no such flags, so the JS-aggregation path is the
    production route for large boards.
    """
    merged: Dict[str, Any] = {
        "ok": True, "mode": MODE_SEGMENTED,
        "passed": True, "total": 0, "counts": {}, "by_net_counts": {},
        "violations_available": False, "scopes": [],
    }
    for i, seg in enumerate(segments):
        if not isinstance(seg, dict) or not seg.get("ok"):
            return {"ok": False, "reason": "segment_%d_failed: %s" % (
                i, (seg or {}).get("error", "invalid_segment") if isinstance(seg, dict) else "invalid_segment")}
        counts, by_net = seg.get("counts"), seg.get("by_net_counts")
        if not isinstance(counts, dict) or not isinstance(by_net, dict):
            return {"ok": False, "reason": "segment_%d_missing_counts" % i}
        for key, value in counts.items():
            merged["counts"][str(key)] = int(merged["counts"].get(str(key), 0)) + int(value)
        for key, value in by_net.items():
            merged["by_net_counts"][str(key)] = int(merged["by_net_counts"].get(str(key), 0)) + int(value)
        merged["total"] = int(merged["total"]) + int(seg.get("total", 0))
        merged["scopes"].append(seg.get("scope", "segment_%d" % i))
        merged["passed"] = merged["passed"] and bool(seg.get("passed", False))
    return merged


# ---------------------------------------------------------------------------
# core refresh routine
# ---------------------------------------------------------------------------
def refresh_board(
    tag: str,
    ses_path: str,
    project: str,
    out_path: str,
    mode: str = MODE_DIRECT,
    dry_run: bool = False,
    mock_drc: Optional[Dict[str, Any]] = None,
    segment_scopes: Optional[Sequence[str]] = None,
    health_timeout: float = 20.0,
    cli_timeout: float = 900.0,
) -> Dict[str, Any]:
    """Refresh one board's native DRC; return a serialisable result dict.

    ``mock_drc`` is strictly test-only: when supplied, no EDA call is issued and
    the supplied dict is treated as the DRC verdict (still subject to all
    freshness/validation assertions).  Production always passes ``None``.
    """
    result: Dict[str, Any] = {
        "tag": tag, "project": project, "ses_path": os.path.abspath(ses_path),
        "drc_path": os.path.abspath(out_path), "drc_mode": mode,
        "ok": False, "available": False, "reason": None,
        "steps": [], "errors": [],
    }
    ses_meta = _ses_metadata(ses_path)
    result.update(ses_meta)
    if not ses_meta["found"]:
        result["reason"] = "ses_not_found"
        return result

    # --- dry run: no EDA, no writes -- inputs only -------------------------
    if dry_run:
        result.update({
            "ok": True, "available": True, "reason": "dry_run_no_eda_call",
            "steps": [{"step": s, "ok": None, "error": "dry_run_skipped"}
                      for s in ("rip_up", "import_ses", "pour_rebuild", "drc")],
        })
        return result

    use_mock = mock_drc is not None
    if not use_mock and not project.strip():
        result["reason"] = "missing_project"
        return result

    # --- health pre-flight (read-only; skipped in mock mode) --------------
    if not use_mock:
        probe = lceda_bridge.health(timeout=health_timeout)
        result["health"] = probe
        if not probe.get("ok"):
            result["reason"] = "eda_unavailable: %s" % (probe.get("error") or "health_failed")
            return result

    # --- fixed pipeline: every step attempted, first error wins -----------
    errors: List[str] = []

    def _step(name: str, outcome: Dict[str, Any]) -> None:
        ok = bool(outcome.get("ok"))
        result["steps"].append({
            "step": name, "ok": ok, "error": outcome.get("error"),
            "stdout": (outcome.get("stdout") or "")[-600:],
        })
        if not ok:
            errors.append("%s: %s" % (name, outcome.get("error") or "failed"))

    if use_mock:
        # Test-only: no EDA daemon required.  Record the pipeline as mocked so
        # the assertion/metadata logic can be exercised in isolation.
        result["mocked"] = True
        for name in ("rip_up", "import_ses", "pour_rebuild"):
            result["steps"].append({"step": name, "ok": True, "error": None,
                                    "stdout": "mock_step"})
    else:
        _step("rip_up", lceda_bridge.rip_up(project, keep_locked=True, timeout=cli_timeout))
        _step("import_ses", lceda_bridge.import_ses(project, ses_path, timeout=cli_timeout))
        _step("pour_rebuild", lceda_bridge.pour_rebuild(project, timeout=cli_timeout))

    # --- DRC step ---------------------------------------------------------
    if use_mock:
        drc = dict(mock_drc)
        drc.setdefault("ok", True)
    elif mode == MODE_JS:
        drc = lceda_bridge.run_drc_summary(project, timeout=cli_timeout)
    elif mode == MODE_SEGMENTED:
        scopes = list(segment_scopes or [])
        if not scopes:
            drc = {"ok": False, "error": "segmented_mode_requires_scopes"}
        else:
            parts = [lceda_bridge.run_drc_summary(project, timeout=cli_timeout, scope=s)
                     for s in scopes]
            drc = merge_segmented_summaries(parts)
    else:
        drc = lceda_bridge.run_drc(project, timeout=cli_timeout)

    _step("drc", drc)
    drc_now_ns = time.time_ns()
    result["drc_mtime"] = _iso_local(drc_now_ns)
    result["drc_mtime_epoch_ns"] = drc_now_ns

    # --- transport truncation is a real failure, not a zero ---------------
    err = str(drc.get("error") or "")
    if not drc.get("ok") or "response_too_large" in err:
        if "response_too_large" in err:
            result["reason"] = "response_too_large: use --mode js_summary or segmented_merge"
        else:
            result["reason"] = errors[-1] if errors else ("drc_failed: %s" % err)
        return result

    bad = _validate_drc_payload(drc, mode)
    if bad:
        result["reason"] = bad
        return result

    # --- build canonical payload (compat fields + provenance) -------------
    payload = {
        "tag": tag,
        "project": project,
        "ses_path": result["ses_path"],
        "ses_sha256": ses_meta["ses_sha256"],
        "ses_bytes": ses_meta["ses_bytes"],
        "ses_mtime": ses_meta["ses_mtime"],
        "ses_mtime_epoch_ns": ses_meta["ses_mtime_epoch_ns"],
        "drc_mode": mode,
        "drc_path": result["drc_path"],
        "drc_mtime": result["drc_mtime"],
        "drc_mtime_epoch_ns": drc_now_ns,
        "drc_written_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": bool(drc.get("passed", False)),
        "total": int(drc["total"]),
        "counts": {str(k): int(v) for k, v in drc["counts"].items()},
        "violations": drc.get("violations", []) if mode == MODE_DIRECT else [],
        "violations_available": bool(drc.get("violations_available", mode == MODE_DIRECT)),
        "by_net_counts": dict(drc.get("by_net_counts") or {}),
        "steps": result["steps"],
        "available": True,
        "reason": None,
    }

    # Write to a temporary path first so the assertion compares the mtime of
    # the freshly-created file, not a stale predecessor.
    probe_path = out_path + ".candidate.json"
    _atomically_write(probe_path, payload)
    drc_meta = _drc_metadata(probe_path)
    freshness = check_freshness(ses_meta, drc_meta)
    payload["freshness"] = freshness
    _atomically_write(probe_path, payload)
    result["freshness"] = freshness
    result["drc_sha256"] = _drc_metadata(probe_path)["drc_sha256"]

    if freshness["stale"]:
        # NEVER overwrite canonical data with a stale DRC; keep evidence only.
        _atomically_write(_stale_evidence_path(out_path), {
            "tag": tag, "ses_path": result["ses_path"], "project": project,
            "ses_sha256": ses_meta["ses_sha256"],
            "ses_mtime": ses_meta["ses_mtime"],
            "drc_mtime": drc_meta["drc_mtime"],
            "freshness": freshness, "drc_mode": mode,
            "reason": "stale_drc_not_promoted: %s" % freshness["reason"],
            "drc": payload,
        })
        try:
            os.unlink(probe_path)
        except OSError:
            pass
        result["reason"] = "stale_drc: %s" % freshness["reason"]
        result["available"] = False
        return result

    # Fresh: move into place atomically.  os.replace keeps the candidate's mtime.
    os.replace(probe_path, out_path)
    result["ok"] = all(s["ok"] for s in result["steps"])
    result["available"] = True
    result["reason"] = errors[0] if errors else None
    return result


# ---------------------------------------------------------------------------
# config / CLI
# ---------------------------------------------------------------------------
def load_config(path: Optional[str], ses_dir: str, out_dir: str) -> List[Dict[str, Any]]:
    """Load an optional boards JSON config and materialise default entries."""
    boards: List[Dict[str, Any]] = []
    if path:
        with open(path, encoding="utf-8") as handle:
            cfg = json.load(handle)
        raw_boards = cfg.get("boards", cfg) if isinstance(cfg, dict) else cfg
        for item in raw_boards:
            if not isinstance(item, dict) or not item.get("tag"):
                continue
            tag = str(item["tag"])
            boards.append({
                "tag": tag,
                "ses_path": item.get("ses_path") or os.path.join(
                    ses_dir, SES_STEMS.get(tag, "%s_smoothed.ses" % tag)),
                "project": str(item.get("project") or ""),
                "out_path": item.get("out_path") or os.path.join(
                    out_dir, "%s_native_drc.json" % tag),
                "mode": item.get("mode", MODE_DIRECT),
                "segment_scopes": item.get("segment_scopes") or [],
            })
    else:
        for tag, stem in SES_STEMS.items():
            boards.append({
                "tag": tag,
                "ses_path": os.path.join(ses_dir, stem),
                "project": "",
                "out_path": os.path.join(out_dir, "%s_native_drc.json" % tag),
                "mode": MODE_DIRECT,
                "segment_scopes": [],
            })
    return boards


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None,
                    help="JSON config with boards: [{tag, ses_path, project, out_path, mode, segment_scopes}]")
    ap.add_argument("--ses-dir", default=os.path.join(
        os.path.dirname(_REPO_ROOT), "04-测试基准与实例工程_benchmarks", "评测结果SES"),
        help="Directory holding <tag>_smoothed.ses (used when --config is omitted)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help="Where canonical <tag>_native_drc.json files are written")
    ap.add_argument("--only", default=None, help="Refresh only boards whose tag contains this substring")
    ap.add_argument("--mode", choices=(MODE_DIRECT, MODE_JS, MODE_SEGMENTED),
                    default=None, help="Override all boards' DRC mode")
    ap.add_argument("--project", default=None, help="Override the project name for all boards")
    ap.add_argument("--dry-run", action="store_true",
                    help="Validate SES paths/metadata only; no EDA call, no writes")
    ap.add_argument("--mock-drc", default=None,
                    help="TEST ONLY: path to a JSON verdict used instead of a real DRC call")
    ap.add_argument("--health-timeout", type=float, default=20.0)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args(argv)

    mock = None
    if args.mock_drc:
        with open(args.mock_drc, encoding="utf-8") as handle:
            mock = json.load(handle)

    boards = load_config(args.config, args.ses_dir, args.out_dir)
    if args.only:
        boards = [b for b in boards if args.only.lower() in b["tag"].lower()]
    if not boards:
        print("no board matched", file=sys.stderr)
        return 2

    failures = 0
    for board in boards:
        mode = args.mode or board["mode"]
        project = args.project or board["project"]
        result = refresh_board(
            board["tag"], board["ses_path"], project, board["out_path"],
            mode=mode, dry_run=args.dry_run, mock_drc=mock,
            segment_scopes=board.get("segment_scopes"),
            health_timeout=args.health_timeout, cli_timeout=args.timeout,
        )
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)
        if not result["ok"] or not result["available"]:
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
