"""S6-6 configurable artifact paths + LCEDA source-shell self-check.

The packaged ``.eext`` and the S6 E2E evidence log used to live at hard-coded
machine-specific paths.  On a machine without that drive every consumer either
crashed with a bare :class:`FileNotFoundError` or silently wrote nowhere.
This module centralises the resolution order and never falls back to a
hard-coded absolute path:

1. Environment override (``GPUROUTER_EEXT_PATH`` / ``GPUROUTER_E2E_LOG``) when
   set to a non-empty value.
2. A repository-relative default under ``extension/lceda-plugin/dist`` or
   ``benchmarks/out``.
3. An explicit *unavailable* verdict carrying a human-readable reason.

Callers decide what an unavailable verdict means: the acceptance test skips
with the reason, the E2E runner refuses with the reason.  Nothing treats a
missing artifact as success.

SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

ENV_EEXT = "GPUROUTER_EEXT_PATH"
ENV_E2E_LOG = "GPUROUTER_E2E_LOG"

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO_ROOT / "extension" / "lceda-plugin"
DEFAULT_EEXT = PLUGIN_DIR / "dist" / "gpurouter-lceda-plugin.eext"
DEFAULT_E2E_LOG = REPO_ROOT / "benchmarks" / "out" / "s6_e2e_log.json"

# Entries the packaged archive must contain; also the source-shell layout.
SOURCE_ENTRIES: Tuple[str, ...] = (
    "extension.json",
    "dist/index.js",
    "images/logo.png",
)
REQUIRED_EXPORTS: Tuple[str, ...] = ("exports.activate", "exports.deactivate")

# Names that must be *really* exported from ``dist/index.js``.  Matching is done
# on comment/string-stripped source with an anchored assignment pattern, so a
# commented-out ``// exports.deactivate = deactivate;`` never counts.
REQUIRED_EXPORT_NAMES: Tuple[str, ...] = tuple(
    token.split(".", 1)[1] for token in REQUIRED_EXPORTS)

# ``exports.activate =`` / ``exports['activate'] =`` / ``module.exports.activate =``
_EXPORT_ASSIGN_RE = re.compile(
    r"^[ \t]*(?:module[ \t]*\.[ \t]*)?exports"
    r"(?:[ \t]*\.[ \t]*([A-Za-z_$][\w$]*)|[ \t]*\[[ \t]*([\"'])"
    r"([A-Za-z_$][\w$]*)\2[ \t]*\])[ \t]*=(?!=)",
    re.MULTILINE)

# Characters after which a ``/`` starts a regex literal rather than a division.
_REGEX_PRECEDERS = set("(,=:[!&|?{};+-*%~^<>")

SOURCE_ENV = "env"
SOURCE_REPO = "repo_default"
SOURCE_UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class PathResolution:
    """One resolved artifact path plus why/how it was chosen."""

    path: Path
    source: str
    available: bool
    reason: str
    env_var: str

    def as_dict(self) -> Dict[str, Any]:
        """JSON-friendly view for evidence logs."""
        return {
            "path": str(self.path),
            "source": self.source,
            "available": self.available,
            "reason": self.reason,
            "env_var": self.env_var,
        }


@dataclass(frozen=True)
class SourceShellCheck:
    """Result of the offline LCEDA plugin source-shell self-check."""

    ok: bool
    plugin_dir: Path
    missing: Tuple[str, ...]
    entry: Optional[str]
    reason: str

    def as_dict(self) -> Dict[str, Any]:
        """JSON-friendly view for evidence logs."""
        return {
            "ok": self.ok,
            "plugin_dir": str(self.plugin_dir),
            "missing": list(self.missing),
            "entry": self.entry,
            "reason": self.reason,
        }


def _env(env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    """Return an injectable env mapping (tests pass a dict)."""
    if env is not None:
        return env
    import os

    return os.environ


def _repo(repo_root: Optional[Path]) -> Path:
    """Return an injectable repository root (tests pass a tmp dir)."""
    return Path(repo_root) if repo_root is not None else REPO_ROOT


def resolve_eext_path(
    *,
    env: Optional[Mapping[str, str]] = None,
    repo_root: Optional[Path] = None,
) -> PathResolution:
    """Resolve the packaged ``.eext`` path: env -> repo default -> unavailable."""
    env_map = _env(env)
    root = _repo(repo_root)
    default = root / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext"
    raw = (env_map.get(ENV_EEXT) or "").strip()
    if raw:
        path = Path(raw).expanduser()
        if path.is_file():
            return PathResolution(
                path, SOURCE_ENV, True,
                f"using {ENV_EEXT}={path}", ENV_EEXT)
        return PathResolution(
            path, SOURCE_ENV, False,
            f"{ENV_EEXT}={path} is set but no such file exists; unset it to "
            f"use the repository default ({default}) or point it at a real "
            f".eext archive",
            ENV_EEXT)
    if default.is_file():
        return PathResolution(
            default, SOURCE_REPO, True,
            f"{ENV_EEXT} is not set; using repository default {default}",
            ENV_EEXT)
    return PathResolution(
        default, SOURCE_UNAVAILABLE, False,
        f"plugin .eext unavailable: {ENV_EEXT} is not set and repository "
        f"default {default} does not exist; build it with "
        f"`python extension/lceda-plugin/build.py --output <path>` on a "
        f"machine with the LCEDA toolchain, or set {ENV_EEXT} to an existing "
        f"archive",
        ENV_EEXT)


def writable_ancestor(path: Path) -> Tuple[Optional[Path], str]:
    """Return the nearest existing ancestor of ``path`` plus a verdict reason.

    Output paths do not have to exist yet, but the drive/root that will hold
    them must.  This walks up ``path.parent`` looking for something that
    exists and is writable, so a target on a non-existent drive (``Z:\\...``)
    or under a read-only directory is reported as unavailable *before* any
    ``mkdir`` is attempted.
    """
    import os

    candidate = Path(path).expanduser()
    if candidate.exists():
        # Existing file/dir: writability of itself (or its parent for a file).
        target = candidate if candidate.is_dir() else candidate.parent
        if os.access(str(target), os.W_OK):
            return target, f"{target} exists and is writable"
        return None, f"{target} exists but is not writable"
    for parent in candidate.parents:
        if parent.exists():
            if not parent.is_dir():
                return None, f"{parent} exists but is not a directory"
            if os.access(str(parent), os.W_OK):
                return parent, (f"nearest existing ancestor {parent} is "
                                f"writable; {candidate} will be created")
            return None, f"nearest existing ancestor {parent} is not writable"
    return None, (f"no existing ancestor of {candidate} could be found "
                  f"(missing or unmounted drive?)")


def resolve_e2e_log_path(
    *,
    env: Optional[Mapping[str, str]] = None,
    repo_root: Optional[Path] = None,
) -> PathResolution:
    """Resolve the S6 E2E evidence log: env -> repo default -> unavailable.

    The log is an *output*, so an explicit env target is considered usable
    when it does not exist yet -- provided its nearest existing ancestor is a
    writable directory.  A target on a non-existent drive is reported as
    unavailable with a reason instead of raising later during ``mkdir``.
    """
    env_map = _env(env)
    root = _repo(repo_root)
    default = root / "benchmarks" / "out" / "s6_e2e_log.json"
    raw = (env_map.get(ENV_E2E_LOG) or "").strip()
    if raw:
        path = Path(raw).expanduser()
        ancestor, why = writable_ancestor(path)
        if ancestor is None:
            return PathResolution(
                path, SOURCE_ENV, False,
                f"{ENV_E2E_LOG}={path} is not writable: {why}; point it at a "
                f"writable path or unset it to use the repository default "
                f"({default})",
                ENV_E2E_LOG)
        return PathResolution(
            path, SOURCE_ENV, True,
            f"using {ENV_E2E_LOG}={path}; {why}",
            ENV_E2E_LOG)
    ancestor, why = writable_ancestor(default)
    if default.parent.is_dir() and ancestor is not None:
        return PathResolution(
            default, SOURCE_REPO, True,
            f"{ENV_E2E_LOG} is not set; using repository default {default} "
            f"({why})",
            ENV_E2E_LOG)
    return PathResolution(
        default, SOURCE_UNAVAILABLE, False,
        f"S6 E2E log unavailable: {ENV_E2E_LOG} is not set and repository "
        f"default directory {default.parent} does not exist or is not "
        f"writable ({why}); create benchmarks/out or set {ENV_E2E_LOG} to a "
        f"writable file path",
        ENV_E2E_LOG)


def _mask_js_comments(source: str) -> Tuple[str, Tuple[Tuple[int, int], ...]]:
    """Blank out JS comments while recording string/regex literal spans.

    Comments become whitespace (newlines preserved so line anchors still
    work).  Strings and regex literals are kept verbatim -- bracket keys like
    ``exports['activate']`` are legitimate -- but their ``(start, end)`` spans
    are returned so a token that only appears *inside* a literal can be
    rejected.  This is a small lexer for the self-check only; it covers
    ``//``, ``/* */``, quoted strings, template literals and regex literals,
    which is everything the shipped CommonJS bundle uses.
    """
    out: list[str] = []
    literal_spans: list[Tuple[int, int]] = []
    i, n = 0, len(source)
    prev = ""  # last significant character emitted (drives regex detection)

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            j = source.find("\n", i)
            j = n if j < 0 else j
            out.append("".join("\n" if c == "\n" else " " for c in source[i:j]))
            i = j
            continue
        if ch == "/" and nxt == "*":
            j = source.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join("\n" if c == "\n" else " " for c in source[i:j]))
            i = j
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            j = i + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == quote:
                    j += 1
                    break
                j += 1
            out.append(source[i:j])
            literal_spans.append((i, j))
            prev = quote
            i = j
            continue
        if ch == "/" and (prev == "" or prev in _REGEX_PRECEDERS):
            j = i + 1
            in_class = False
            while j < n:
                c = source[j]
                if c == "\\":
                    j += 2
                    continue
                if c == "[":
                    in_class = True
                elif c == "]":
                    in_class = False
                elif c == "/" and not in_class:
                    j += 1
                    break
                elif c == "\n":
                    break
                j += 1
            out.append(source[i:j])
            literal_spans.append((i, j))
            prev = "/"
            i = j
            continue
        out.append(ch)
        if not ch.isspace():
            prev = ch
        i += 1
    return "".join(out), tuple(literal_spans)


def _inside_span(index: int, spans: Tuple[Tuple[int, int], ...]) -> bool:
    """True when ``index`` falls inside any of the recorded literal spans."""
    return any(start <= index < end for start, end in spans)


def _exported_names(source: str) -> Tuple[str, ...]:
    """Names really assigned to ``exports`` in comment/string-stripped source."""
    masked, literal_spans = _mask_js_comments(source)
    names: list[str] = []
    for match in _EXPORT_ASSIGN_RE.finditer(masked):
        if _inside_span(match.start(), literal_spans):
            continue
        name = match.group(1) or match.group(3)
        if name and name not in names:
            names.append(name)
    return tuple(names)


def check_plugin_source_shell(
    *, repo_root: Optional[Path] = None
) -> SourceShellCheck:
    """Offline self-check of the plugin source shell (no build, no EDA)."""
    root = _repo(repo_root)
    plugin_dir = root / "extension" / "lceda-plugin"
    missing = tuple(rel for rel in SOURCE_ENTRIES
                    if not (plugin_dir / rel).is_file())
    if missing:
        return SourceShellCheck(
            False, plugin_dir, missing, None,
            "plugin source shell incomplete: missing " + ", ".join(missing))
    manifest_path = plugin_dir / "extension.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return SourceShellCheck(
            False, plugin_dir, (), None,
            f"plugin source shell manifest is not valid JSON: {exc}")
    entry = manifest.get("entry") if isinstance(manifest, dict) else None
    if entry != "./dist/index":
        return SourceShellCheck(
            False, plugin_dir, (), entry,
            f"plugin source shell entry must be './dist/index', got {entry!r}")
    index_js = (plugin_dir / "dist" / "index.js").read_text(
        encoding="utf-8", errors="replace")
    exported = _exported_names(index_js)
    absent = [name for name in REQUIRED_EXPORT_NAMES if name not in exported]
    if absent:
        return SourceShellCheck(
            False, plugin_dir, (), entry,
            "plugin source shell dist/index.js is missing exports: "
            + ", ".join("exports." + name for name in absent)
            + " (comment-only mentions do not count)")
    return SourceShellCheck(
        True, plugin_dir, (), entry,
        f"plugin source shell complete: {', '.join(SOURCE_ENTRIES)} present "
        f"and entry={entry}")
