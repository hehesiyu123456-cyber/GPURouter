"""Pure-local pre-routing / pre-ripup board snapshot store (zero network).

Snapshots live under ``%LOCALAPPDATA%\\GPURouter\\snapshots\\`` (or
``~/.local/share/GPURouter/snapshots`` on POSIX, overridable via
``GPUROUTER_SNAPSHOTS_DIR`` or the ``snapshots_dir`` argument).

At most ``keep_latest`` (default 5) snapshots are retained automatically so
local disk usage stays bounded.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_KEEP_LATEST = 5
_SNAPSHOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{3,80}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9\u4e00-\u9fff._-]+")


def default_snapshots_dir() -> Path:
    """Resolve the local snapshots directory without creating it."""
    env_dir = (os.environ.get("GPUROUTER_SNAPSHOTS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
    if local_app:
        return Path(local_app) / "GPURouter" / "snapshots"
    return Path.home() / ".local" / "share" / "GPURouter" / "snapshots"


def _resolve_dir(snapshots_dir: Optional[str | Path]) -> Path:
    return Path(snapshots_dir).expanduser() if snapshots_dir else default_snapshots_dir()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_board_name(board_name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(board_name or "").strip()).strip("_.")
    return cleaned[:64] or "board"


def _count_ses_copper(ses_text: str) -> Tuple[int, int]:
    if not ses_text:
        return 0, 0
    paths = len(re.findall(r"\(\s*path\b", ses_text, flags=re.IGNORECASE))
    wires = paths if paths > 0 else len(re.findall(r"\(\s*wire\b", ses_text, flags=re.IGNORECASE))
    vias = len(re.findall(r"\(\s*via\b", ses_text, flags=re.IGNORECASE))
    return wires, vias


def _count_dsn_copper(dsn_text: str) -> Tuple[int, int]:
    if not dsn_text:
        return 0, 0
    m = re.search(r"\(\s*wiring\b", dsn_text, flags=re.IGNORECASE)
    if not m:
        return 0, 0
    tail = dsn_text[m.start():]
    wires = len(re.findall(r"\(\s*wire\b", tail, flags=re.IGNORECASE))
    vias = len(re.findall(r"\(\s*via\b", tail, flags=re.IGNORECASE))
    return wires, vias


def _count_copper_json(copper_json: Any) -> Tuple[int, int]:
    if not isinstance(copper_json, dict):
        return 0, 0
    tracks = copper_json.get("tracks")
    if tracks is None:
        tracks = copper_json.get("lines")
    vias = copper_json.get("vias")
    t_cnt = len(tracks) if isinstance(tracks, list) else int(copper_json.get("track_count") or copper_json.get("lines_count") or 0)
    v_cnt = len(vias) if isinstance(vias, list) else int(copper_json.get("via_count") or copper_json.get("vias_count") or 0)
    return max(0, int(t_cnt)), max(0, int(v_cnt))


def _summary_from_record(rec: Dict[str, Any], json_path: Path) -> Dict[str, Any]:
    """Build a sanitized metadata summary without heavy DSN/SES/JSON payloads."""
    snap_id = str(rec.get("id") or json_path.stem)
    ses_file = json_path.with_suffix(".ses")
    dsn_file = json_path.with_suffix(".dsn")
    has_ses = bool(rec.get("has_ses")) or ses_file.is_file()
    has_dsn = bool(rec.get("has_dsn")) or dsn_file.is_file()
    has_copper = bool(rec.get("has_copper"))
    fmt = "ses" if has_ses else ("dsn" if has_dsn else ("copper_json" if has_copper else "empty"))
    import_path = ""
    if ses_file.is_file():
        import_path = str(ses_file)
    elif dsn_file.is_file():
        import_path = str(dsn_file)
    elif json_path.is_file():
        import_path = str(json_path)
    return {
        "id": snap_id,
        "ts": str(rec.get("ts") or ""),
        "board_name": str(rec.get("board_name") or "board"),
        "reason": str(rec.get("reason") or "manual"),
        "track_count": int(rec.get("track_count") or 0),
        "via_count": int(rec.get("via_count") or 0),
        "has_ses": has_ses,
        "has_dsn": has_dsn,
        "has_copper": has_copper,
        "format": fmt,
        "import_path": import_path,
        "ses_path": str(ses_file) if ses_file.is_file() else "",
        "dsn_path": str(dsn_file) if dsn_file.is_file() else "",
    }


def _prune_snapshots(base_dir: Path, keep_latest: int) -> List[str]:
    """Keep only the newest ``keep_latest`` snapshots; return removed ids."""
    keep = max(1, int(keep_latest or DEFAULT_KEEP_LATEST))
    items: List[Tuple[str, float, Path]] = []
    for p in base_dir.glob("*.json"):
        if not _SNAPSHOT_ID_RE.match(p.stem):
            continue
        ts_val = ""
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                ts_val = str(meta.get("ts") or "")
        except (OSError, ValueError):
            ts_val = ""
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = 0.0
        items.append((ts_val, mtime, p))
    items.sort(key=lambda row: (row[0], row[1], row[2].stem), reverse=True)
    removed: List[str] = []
    for _ts, _mt, old_json in items[keep:]:
        removed.append(old_json.stem)
        for ext in (".json", ".ses", ".dsn"):
            cand = old_json.with_suffix(ext)
            try:
                if cand.is_file():
                    cand.unlink()
            except OSError:
                pass
    return removed


def save_snapshot(
    board_name: str = "board",
    reason: str = "before_route",
    *,
    dsn_text: str = "",
    ses_text: str = "",
    copper_json: Any = None,
    track_count: Optional[int] = None,
    via_count: Optional[int] = None,
    snapshots_dir: Optional[str | Path] = None,
    keep_latest: int = DEFAULT_KEEP_LATEST,
) -> Dict[str, Any]:
    """Persist a local board snapshot and prune oldest entries past ``keep_latest``."""
    base_dir = _resolve_dir(snapshots_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    dsn_str = str(dsn_text or "")
    ses_str = str(ses_text or "")
    has_copper = copper_json is not None and copper_json != {} and copper_json != []
    has_ses = bool(ses_str.strip())
    has_dsn = bool(dsn_str.strip())

    # Derive track/via counts from the richest available copper representation.
    est_t, est_v = 0, 0
    if has_copper:
        est_t, est_v = _count_copper_json(copper_json)
    elif has_ses:
        est_t, est_v = _count_ses_copper(ses_str)
    elif has_dsn:
        est_t, est_v = _count_dsn_copper(dsn_str)

    final_tracks = int(track_count) if track_count is not None else est_t
    final_vias = int(via_count) if via_count is not None else est_v

    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")[:19]
    snap_id = f"{stamp}_{uuid.uuid4().hex[:6]}"
    ts_iso = now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    record: Dict[str, Any] = {
        "id": snap_id,
        "ts": ts_iso,
        "board_name": str(board_name or "board").strip() or "board",
        "safe_board": _safe_board_name(board_name),
        "reason": str(reason or "manual").strip()[:64] or "manual",
        "track_count": max(0, final_tracks),
        "via_count": max(0, final_vias),
        "has_ses": has_ses,
        "has_dsn": has_dsn,
        "has_copper": has_copper,
    }
    if has_ses:
        record["ses_text"] = ses_str
    if has_dsn:
        record["dsn_text"] = dsn_str
    if has_copper:
        record["copper_json"] = copper_json

    json_path = base_dir / f"{snap_id}.json"
    if has_ses:
        (base_dir / f"{snap_id}.ses").write_text(ses_str, encoding="utf-8")
    if has_dsn:
        (base_dir / f"{snap_id}.dsn").write_text(dsn_str, encoding="utf-8")
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    removed = _prune_snapshots(base_dir, keep_latest=keep_latest)
    summary = _summary_from_record(record, json_path)
    summary["pruned_ids"] = removed
    return summary


def list_snapshots(
    snapshots_dir: Optional[str | Path] = None,
    board_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return newest-first sanitized snapshot summaries."""
    base_dir = _resolve_dir(snapshots_dir)
    if not base_dir.is_dir():
        return []
    want_board = str(board_name or "").strip().lower()
    rows: List[Tuple[str, float, Dict[str, Any]]] = []
    for p in base_dir.glob("*.json"):
        if not _SNAPSHOT_ID_RE.match(p.stem):
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        if want_board and str(rec.get("board_name") or "").strip().lower() != want_board:
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = 0.0
        rows.append((str(rec.get("ts") or ""), mtime, _summary_from_record(rec, p)))
    rows.sort(key=lambda item: (item[0], item[1], item[2]["id"]), reverse=True)
    return [item[2] for item in rows]


def load_snapshot(
    snapshot_id: Optional[str] = None,
    *,
    snapshots_dir: Optional[str | Path] = None,
    board_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Load a snapshot record by id, or the latest snapshot when omitted."""
    base_dir = _resolve_dir(snapshots_dir)
    if not base_dir.is_dir():
        return None

    target_id = str(snapshot_id or "").strip()
    if target_id:
        if not _SNAPSHOT_ID_RE.match(target_id):
            raise ValueError(f"非法快照 ID：{target_id!r}")
        json_path = (base_dir / f"{target_id}.json").resolve()
        if json_path.parent != base_dir.resolve() or not json_path.is_file():
            return None
        try:
            rec = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(rec, dict):
            return None
        rec["summary"] = _summary_from_record(rec, json_path)
        return rec

    summaries = list_snapshots(snapshots_dir=base_dir, board_name=board_name)
    if not summaries and board_name:
        summaries = list_snapshots(snapshots_dir=base_dir, board_name=None)
    if not summaries:
        return None
    return load_snapshot(summaries[0]["id"], snapshots_dir=base_dir)


__all__ = [
    "DEFAULT_KEEP_LATEST",
    "default_snapshots_dir",
    "list_snapshots",
    "load_snapshot",
    "save_snapshot",
]
