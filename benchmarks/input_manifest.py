"""S5 任务 B · six-board benchmark input resolution (offline, no routing).

Single source of truth for benchmark board-input availability.  This module:

* reads the checked-in ``benchmarks/data/input_manifest.json`` (sha256 / mtime /
  source provenance for the four available boards);
* resolves each board's dump to ``benchmarks/data/<dump>`` — the same relative
  path convention for M1..M4, hs and mb1;
* returns an ``unavailable`` record with an explicit reason and the
  ``easyeda pcb dump --include-copper`` re-capture command when an input is
  missing, instead of silently falling back to an out-of-repo ``D:\\`` path.

No judgement/algorithm code is imported here and no GPU work is performed.
The availability verdict is advisory: callers (benchmark harnesses) decide how
to surface it, but they must never present a missing / copper-less dump as a
valid measurement.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "benchmarks", "data")
MANIFEST_PATH = os.path.join(DATA, "input_manifest.json")

# Boards whose input must NOT be used for external reports when unavailable.
KNOWN_BOARDS = ("M1", "M2", "M3", "M4", "hs_huangshan_4L", "mb1_6L")
AVAILABLE_BOARDS = ("M1", "M2", "M3", "M4")
UNAVAILABLE_BOARDS = ("hs_huangshan_4L", "mb1_6L")

# Legacy out-of-repo paths kept ONLY for documentation/provenance.  They are
# never used as an input source by any harness once this module is loaded.
LEGACY_D_PATHS = {
    "hs_huangshan_4L": r"D:\功放\.tmp\hs-pcb-dump.json",
    "mb1_6L": r"D:\功放\eda-work\SAC1-v9\router\board.json",
}

_RECAPTURE_HINT = (
    "easyeda pcb dump --include-copper --out benchmarks/data/<tag>_board.json "
    "--project <工作副本工程名>"
)


def _read_manifest() -> dict:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path: str) -> str:
    """Lowercase hex SHA-256, read in chunks (safe for the multi-MB dumps)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_tag(tag: str, manifest: Optional[dict] = None) -> Optional[str]:
    """Resolve a tag or unambiguous prefix to a canonical manifest key.

    Exact (case-insensitive) matches win; otherwise a single unique prefix
    match is accepted (``hs`` -> ``hs_huangshan_4L``, ``mb1`` -> ``mb1_6L``).
    Ambiguous / unknown tags return None.
    """
    doc = manifest if manifest is not None else _read_manifest()
    keys = list(doc.get("boards", {}).keys())
    lowered = tag.lower()
    for key in keys:
        if key.lower() == lowered:
            return key
    matches = [k for k in keys if k.lower().startswith(lowered)]
    return matches[0] if len(matches) == 1 else None


def manifest_entry(tag: str, manifest: Optional[dict] = None) -> Optional[dict]:
    """Return the manifest board entry for ``tag`` (exact or unique prefix)."""
    doc = manifest if manifest is not None else _read_manifest()
    resolved = resolve_tag(tag, doc)
    if resolved is None:
        return None
    return doc.get("boards", {}).get(resolved)


def canonical_dump_path(tag: str, manifest: Optional[dict] = None) -> Optional[str]:
    """Repository-relative dump path for a known tag (never a D: path)."""
    entry = manifest_entry(tag, manifest)
    if not entry:
        return None
    dump = entry.get("dump")
    if not dump:
        return None
    return os.path.join(DATA, dump)


def _copper_check(path: str) -> Optional[str]:
    """Return None when the JSON has a usable ``copper`` section, else a reason.

    A dump without a ``copper`` object (or with it missing ``lines`` / ``vias``)
    is the known bad hs snapshot shape; it must be reported unavailable rather
    than parsed into a silently-degraded board.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            d = json.load(fh)
    except Exception as exc:
        return "invalid_json: %s" % str(exc)[:160]
    copper = d.get("copper")
    if not isinstance(copper, dict):
        return "missing_copper_section: dump lacks 'copper' object; re-capture with --include-copper"
    for key in ("lines", "vias"):
        if key not in copper:
            return "incomplete_copper_section: missing '%s'; re-capture with --include-copper" % key
    return None


def check_input(tag: str, manifest: Optional[dict] = None) -> dict:
    """Resolve one board input and return a serialisable availability record.

    Fields:

    ``board``, ``availability`` (``available`` / ``unavailable``), ``reason``
    (None when available), ``path`` (canonical repo path or None),
    ``legacy_path`` (documentation only), ``recapture_command`` (when a
    re-capture is required), ``copper_ok``, ``sha256``, ``sha256_expected``,
    ``sha256_match``, ``mtime_expected``, ``source``.

    For a known-available board whose file is missing on disk, availability is
    ``unavailable`` with reason ``missing_input_dump`` — the caller must not
    route around it by trying the legacy D: path.
    """
    doc = manifest if manifest is not None else _read_manifest()
    entry = manifest_entry(tag, doc)
    if entry is None:
        return {
            "board": tag,
            "availability": "unavailable",
            "reason": "unknown_board_tag",
            "path": None,
            "legacy_path": None,
            "recapture_command": None,
            "copper_ok": False,
        }

    path = canonical_dump_path(tag, doc)
    recapture = entry.get("recapture_command") or _RECAPTURE_HINT
    legacy = entry.get("legacy_path") or LEGACY_D_PATHS.get(tag)

    def unavailable(reason: str, **extra) -> dict:
        out = {
            "board": entry.get("tag", tag),
            "availability": "unavailable",
            "reason": reason,
            "path": path,
            "legacy_path": legacy,
            "recapture_command": recapture if entry.get("recapture_required") else None,
            "copper_ok": False,
        }
        out.update(extra)
        return out

    if not path or not os.path.isfile(path):
        return unavailable("missing_input_dump: %s" % (path or "<no canonical dump>"))

    files = entry.get("files") or {}
    file_meta = files.get(os.path.basename(path)) or {}
    expected_sha = file_meta.get("sha256")

    copper_reason = _copper_check(path)
    if copper_reason:
        return unavailable(copper_reason, sha256=sha256_file(path),
                           sha256_expected=expected_sha, sha256_match=None,
                           mtime_expected=file_meta.get("mtime"),
                           source=file_meta.get("source") or entry.get("source"))

    actual_sha = sha256_file(path)
    sha_match = True if expected_sha is None else (actual_sha == expected_sha)
    return {
        "board": entry.get("tag", tag),
        "availability": "available",
        "reason": None if sha_match else "sha256_mismatch: manifest=%s actual=%s"
                  % (expected_sha, actual_sha),
        "path": path,
        "legacy_path": legacy,
        "recapture_command": None,
        "copper_ok": True,
        "sha256": actual_sha,
        "sha256_expected": expected_sha,
        "sha256_match": sha_match,
        "mtime_expected": file_meta.get("mtime"),
        "source": file_meta.get("source") or entry.get("source"),
    }


def check_all(manifest: Optional[dict] = None) -> dict:
    """Check every manifest board; return a summary plus per-board records."""
    doc = manifest if manifest is not None else _read_manifest()
    rows = [check_input(tag, doc) for tag in KNOWN_BOARDS]
    ready = [r["board"] for r in rows if r["availability"] == "available"]
    missing = [r["board"] for r in rows if r["availability"] != "available"]
    return {
        "ready": ready,
        "missing": missing,
        "ready_count": len(ready),
        "total": len(rows),
        "boards": {r["board"]: r for r in rows},
    }


def dump_recapture_checklist(manifest: Optional[dict] = None) -> dict:
    """The human-readable 'missing / pending re-capture' checklist for hs/mb1."""
    doc = manifest if manifest is not None else _read_manifest()
    items = {}
    for tag in UNAVAILABLE_BOARDS:
        entry = manifest_entry(tag, doc) or {}
        items[tag] = {
            "availability": "unavailable",
            "reason": entry.get("reason") or "input not provisioned",
            "legacy_path": entry.get("legacy_path") or LEGACY_D_PATHS.get(tag),
            "canonical_path": canonical_dump_path(tag, doc),
            "recapture_required": bool(entry.get("recapture_required", True)),
            "recapture_command": entry.get("recapture_command") or _RECAPTURE_HINT,
            "note": "不可用输入不得参与对外报告；旧 dump 缺 copper 段。",
        }
    return items


def _main(argv: Optional[list] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--board", default=None, help="Check one board tag (default: all)")
    ap.add_argument("--json", action="store_true", help="Print JSON instead of text")
    args = ap.parse_args(argv)
    if args.board:
        result: Any = check_input(args.board)
    else:
        result = check_all()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if isinstance(result, dict) and "boards" in result:
            for tag, row in result["boards"].items():
                print("%-18s %-11s %s" % (tag, row["availability"], row["reason"] or ""))
            print("READY %d/%d" % (result["ready_count"], result["total"]))
        else:
            print("%-18s %-11s %s" % (result["board"], result["availability"],
                                      result["reason"] or ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
