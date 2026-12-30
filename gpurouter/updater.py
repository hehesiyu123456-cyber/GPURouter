"""Privacy-safe GitHub Release updater and Star prompt persistence for GPURouter (MITNC-1.0).

* Pure Python standard library — zero third-party dependencies.
* Read-only GET requests to GitHub Releases API only (no PCB data, no telemetry).
* Graceful offline fallback: network errors never raise out of ``check_for_update``.
* SHA-256 verification against ``SHA256SUMS.txt`` aborts and deletes mismatched downloads.
* Preferences stored locally at ``%LOCALAPPDATA%\\GPURouter\\ui_prefs.json`` (overridable).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import __version__
from .feedback import DEFAULT_GITHUB_ISSUES_REPO

__all__ = [
    "GITHUB_REPO",
    "RELEASES_API_URL",
    "REPO_WEB_URL",
    "SNOOZE_SECONDS",
    "parse_version",
    "normalize_version_str",
    "is_newer_version",
    "is_allowed_github_url",
    "parse_sha256sums",
    "check_for_update",
    "download_and_verify_installer",
    "launch_installer_upgrade",
    "get_prefs_path",
    "load_ui_prefs",
    "save_ui_prefs",
    "record_route_success",
    "should_show_star_prompt",
    "apply_star_action",
    "dismiss_update_version",
]

GITHUB_REPO = (
    os.environ.get("GPUROUTER_GITHUB_REPO", DEFAULT_GITHUB_ISSUES_REPO).strip()
    or DEFAULT_GITHUB_ISSUES_REPO
).strip("/")
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases?per_page=10"
REPO_WEB_URL = f"https://github.com/{GITHUB_REPO}"
SNOOZE_SECONDS = 7 * 86400

_PRE_RANK = {
    "dev": 0,
    "alpha": 1,
    "a": 1,
    "beta": 2,
    "b": 2,
    "rc": 3,
    "pre": 3,
}
_VERSION_RE = re.compile(
    r"^[vV]?(?P<major>\d+)\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?"
    r"(?:[-._]?(?P<pre_tag>alpha|beta|rc|pre|dev|a|b)[-._]?(?P<pre_num>\d*))?",
    re.IGNORECASE,
)
_SHA256_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_EXACT_HOSTS = frozenset({"github.com", "api.github.com"})


def normalize_version_str(v: str) -> str:
    """Strip whitespace and leading ``v``/``V`` from a version string."""
    s = (v or "").strip()
    if s.startswith(("v", "V")) and len(s) > 1 and s[1].isdigit():
        s = s[1:]
    return s


def parse_version(v: str) -> Tuple[int, int, int, int, int, int]:
    """Parse a version tag into a comparable 6-tuple.

    Ordering guarantees:
    ``2.0.0-alpha.1 < 2.0.0-beta == 2.0.0b0 < 2.0.0-beta.1 < 2.0.0-rc.1 < 2.0.0 < 2.1.0-beta < 2.1.0 < 2.2.0-beta < 2.2.0``.
    """
    m = _VERSION_RE.match((v or "").strip())
    if not m:
        return (0, 0, 0, 0, 0, 0)
    major = int(m.group("major"))
    minor = int(m.group("minor"))
    patch = int(m.group("patch") or 0)
    pre_tag = (m.group("pre_tag") or "").lower()
    if not pre_tag:
        # Final release ranks strictly above every prerelease of the same X.Y.Z.
        return (major, minor, patch, 1, 99, 0)
    pre_rank = _PRE_RANK.get(pre_tag, 0)
    pre_num = int(m.group("pre_num") or 0)
    return (major, minor, patch, 0, pre_rank, pre_num)


def is_newer_version(latest: str, current: str) -> bool:
    """Return ``True`` when *latest* is strictly newer than *current*."""
    return parse_version(latest) > parse_version(current)


def is_allowed_github_url(url: str) -> bool:
    """Allow only HTTPS URLs pointing to GitHub / GitHub release asset hosts."""
    if not url or not isinstance(url, str):
        return False
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme.lower() != "https":
        return False
    host = (parsed.hostname or "").lower()
    if host in _ALLOWED_EXACT_HOSTS:
        return True
    return host.endswith(".githubusercontent.com")


def _sanitize_installer_name(name: str) -> str:
    base = (name or "").replace("\\", "/").split("/")[-1].strip()
    base = base.replace("..", "_")
    base = _SAFE_FILENAME_RE.sub("_", base).strip("._ ")
    if not base:
        raise ValueError("安装程序文件名非法")
    return base[:180]


def parse_sha256sums(text: str, filename: str) -> Optional[str]:
    """Extract the expected lowercase hex SHA-256 for *filename* from ``SHA256SUMS.txt``."""
    target = (filename or "").replace("\\", "/").split("/")[-1].strip().lower()
    if not target or not text:
        return None
    for line in text.splitlines():
        m = _SHA256_LINE_RE.match(line)
        if not m:
            continue
        digest, raw_name = m.group(1).lower(), m.group(2).strip()
        cand = raw_name.replace("\\", "/").split("/")[-1].strip().lower()
        if cand == target:
            return digest
    return None


def _select_release_assets(assets: List[Dict[str, Any]]) -> Tuple[str, str, int, Optional[str]]:
    """Pick the best Windows setup ``.exe`` asset and optional ``SHA256SUMS.txt`` URL."""
    setup_exe: Optional[Dict[str, Any]] = None
    any_exe: Optional[Dict[str, Any]] = None
    sha256_url: Optional[str] = None
    for asset in assets or []:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "").strip()
        url = str(asset.get("browser_download_url") or "").strip()
        low = name.lower()
        if not url:
            continue
        if low in ("sha256sums.txt", "sha256sums"):
            sha256_url = url
        elif low.endswith(".exe"):
            if "setup" in low and setup_exe is None:
                setup_exe = asset
            if any_exe is None:
                any_exe = asset
    chosen = setup_exe or any_exe
    if chosen is None:
        return "", "", 0, sha256_url
    return (
        str(chosen.get("name") or ""),
        str(chosen.get("browser_download_url") or ""),
        int(chosen.get("size") or 0),
        sha256_url,
    )


def _trim_release_notes(body: str, limit: int = 600) -> str:
    text = (body or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def check_for_update(
    current_version: Optional[str] = None,
    timeout_s: float = 5.0,
    include_prerelease: bool = True,
    api_url: Optional[str] = None,
    opener: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Read-only GET against GitHub Releases API. Never raises on network failure."""
    cur = str(current_version or __version__).strip()
    url = str(api_url or RELEASES_API_URL).strip()
    checked_at = time.time()
    base: Dict[str, Any] = {
        "update_available": False,
        "current_version": cur,
        "latest_version": cur,
        "release_url": REPO_WEB_URL,
        "release_notes": "",
        "installer_name": "",
        "installer_url": "",
        "installer_size": 0,
        "sha256_url": None,
        "checked_at": checked_at,
        "error": None,
    }
    try:
        req = urllib.request.Request(
            url,
            method="GET",
            headers={
                "User-Agent": f"GPURouter-Updater/{cur}",
                "Accept": "application/vnd.github+json",
            },
        )
        open_fn = opener or urllib.request.urlopen
        with open_fn(req, timeout=max(1.0, float(timeout_s))) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        releases: List[Dict[str, Any]]
        if isinstance(data, list):
            releases = [r for r in data if isinstance(r, dict)]
        elif isinstance(data, dict):
            releases = [data]
        else:
            base["error"] = "invalid_releases_payload"
            return base

        candidates: List[Tuple[Tuple[int, int, int, int, int, int], Dict[str, Any]]] = []
        for rel in releases:
            if rel.get("draft"):
                continue
            if rel.get("prerelease") and not include_prerelease:
                continue
            tag = str(rel.get("tag_name") or "").strip()
            if not tag:
                continue
            candidates.append((parse_version(tag), rel))

        if not candidates:
            return base

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        best = candidates[0][1]
        latest_tag = str(best.get("tag_name") or cur).strip()
        inst_name, inst_url, inst_size, sha_url = _select_release_assets(best.get("assets") or [])
        base.update(
            {
                "update_available": is_newer_version(latest_tag, cur),
                "latest_version": latest_tag,
                "release_url": str(best.get("html_url") or REPO_WEB_URL),
                "release_notes": _trim_release_notes(str(best.get("body") or "")),
                "installer_name": inst_name,
                "installer_url": inst_url,
                "installer_size": inst_size,
                "sha256_url": sha_url,
            }
        )
        return base
    except Exception as exc:  # noqa: BLE001 - graceful offline fallback
        base["error"] = str(exc)[:300]
        return base


def download_and_verify_installer(
    installer_url: str,
    installer_name: str,
    sha256_url: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
    dest_dir: Optional[str | Path] = None,
    timeout_s: float = 120.0,
    opener: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Stream-download an installer from GitHub and verify SHA-256 if provided.

    Raises:
        ValueError: When a URL is disallowed or SHA-256 verification fails
            (the downloaded file is deleted before raising).
    """
    if not is_allowed_github_url(installer_url):
        raise ValueError(f"拒绝下载非 GitHub HTTPS 地址：{installer_url}")
    if sha256_url and not is_allowed_github_url(sha256_url):
        raise ValueError(f"拒绝读取非 GitHub HTTPS 校验地址：{sha256_url}")

    safe_name = _sanitize_installer_name(installer_name)
    out_dir = Path(dest_dir) if dest_dir else Path(tempfile.gettempdir()) / "GPURouter-Update"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest_path = out_dir / safe_name

    open_fn = opener or urllib.request.urlopen
    headers = {"User-Agent": f"GPURouter-Updater/{__version__}"}
    hasher = hashlib.sha256()
    downloaded = 0
    total = 0

    try:
        req = urllib.request.Request(installer_url, method="GET", headers=headers)
        with open_fn(req, timeout=max(5.0, float(timeout_s))) as resp:
            try:
                raw_len = resp.headers.get("Content-Length") if resp.headers else None
                total = int(raw_len) if raw_len else 0
            except (TypeError, ValueError):
                total = 0
            with dest_path.open("wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        pct = (downloaded / total * 100.0) if total > 0 else 0.0
                        progress_cb(downloaded, total, round(min(100.0, pct), 1))

        actual_sha = hasher.hexdigest().lower()
        verified = False
        if sha256_url:
            sha_req = urllib.request.Request(sha256_url, method="GET", headers=headers)
            with open_fn(sha_req, timeout=max(5.0, float(timeout_s))) as resp:
                sums_text = resp.read().decode("utf-8", errors="replace")
            expected = parse_sha256sums(sums_text, safe_name)
            if not expected:
                raise ValueError(f"SHA256SUMS.txt 中未找到 {safe_name} 的校验值")
            if actual_sha != expected:
                raise ValueError(
                    f"SHA-256 校验失败：期望 {expected[:12]}...，实际 {actual_sha[:12]}..."
                )
            verified = True

        return {
            "ok": True,
            "path": str(dest_path),
            "sha256": actual_sha,
            "verified": verified,
            "bytes": downloaded,
        }
    except Exception:
        try:
            if dest_path.exists():
                dest_path.unlink()
        except OSError:
            pass
        raise


def launch_installer_upgrade(installer_path: str | Path, dry_run: bool = False) -> Dict[str, Any]:
    """Launch the Inno Setup installer detached for in-place silent upgrade."""
    path_str = str(installer_path)
    cmd = [path_str, "/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"]
    if dry_run:
        return {"ok": True, "dry_run": True, "cmd": cmd, "path": path_str}
    if not Path(path_str).is_file():
        raise FileNotFoundError(f"安装程序不存在：{path_str}")
    kwargs: Dict[str, Any] = {"close_fds": True}
    if sys.platform == "win32":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
        )
        kwargs["creationflags"] = flags
    proc = subprocess.Popen(cmd, **kwargs)
    return {"ok": True, "dry_run": False, "pid": proc.pid, "cmd": cmd, "path": path_str}


# ---------------------------------------------------------------------------
# UI preference persistence (Star prompt + dismissed update version)
# ---------------------------------------------------------------------------


def _default_ui_prefs() -> Dict[str, Any]:
    return {
        "successful_routes_count": 0,
        "star_clicked": False,
        "star_dismissed": False,
        "star_snooze_until": 0.0,
        "dismissed_update_version": "",
    }


def get_prefs_path(prefs_path: Optional[str | Path] = None) -> Path:
    """Resolve ``ui_prefs.json`` location (arg > env > ``%LOCALAPPDATA%``)."""
    if prefs_path:
        return Path(prefs_path).expanduser()
    env_p = os.environ.get("GPUROUTER_UI_PREFS_PATH", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    base = os.environ.get("LOCALAPPDATA", "").strip()
    if base:
        return Path(base) / "GPURouter" / "ui_prefs.json"
    return Path.home() / ".local" / "share" / "GPURouter" / "ui_prefs.json"


def load_ui_prefs(prefs_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load persisted UI preferences, falling back to clean defaults."""
    prefs = _default_ui_prefs()
    path = get_prefs_path(prefs_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return prefs
    if not isinstance(raw, dict):
        return prefs
    try:
        prefs["successful_routes_count"] = max(0, int(raw.get("successful_routes_count", 0) or 0))
    except (TypeError, ValueError):
        prefs["successful_routes_count"] = 0
    prefs["star_clicked"] = bool(raw.get("star_clicked", False))
    prefs["star_dismissed"] = bool(raw.get("star_dismissed", False))
    try:
        prefs["star_snooze_until"] = float(raw.get("star_snooze_until", 0.0) or 0.0)
    except (TypeError, ValueError):
        prefs["star_snooze_until"] = 0.0
    prefs["dismissed_update_version"] = str(raw.get("dismissed_update_version") or "").strip()
    return prefs


def save_ui_prefs(prefs: Dict[str, Any], prefs_path: Optional[str | Path] = None) -> Path:
    """Atomically persist UI preferences JSON."""
    path = get_prefs_path(prefs_path)
    merged = _default_ui_prefs()
    merged.update(prefs or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def record_route_success(prefs_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Increment ``successful_routes_count`` after a verified ``ExactDRC 0/0/0`` run."""
    prefs = load_ui_prefs(prefs_path)
    prefs["successful_routes_count"] = int(prefs.get("successful_routes_count", 0)) + 1
    save_ui_prefs(prefs, prefs_path)
    return prefs


def should_show_star_prompt(
    prefs: Optional[Dict[str, Any]] = None,
    now: Optional[float] = None,
    prefs_path: Optional[str | Path] = None,
) -> bool:
    """Return ``True`` only after >= 1 successful route and not clicked/dismissed/snoozed."""
    p = prefs if prefs is not None else load_ui_prefs(prefs_path)
    ts = float(time.time() if now is None else now)
    return (
        int(p.get("successful_routes_count", 0) or 0) >= 1
        and not bool(p.get("star_clicked", False))
        and not bool(p.get("star_dismissed", False))
        and ts >= float(p.get("star_snooze_until", 0.0) or 0.0)
    )


def apply_star_action(
    action: str,
    prefs_path: Optional[str | Path] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Apply a user action on the Star card (``open``, ``later``, ``dismiss``)."""
    act = (action or "").strip().lower()
    prefs = load_ui_prefs(prefs_path)
    ts = float(time.time() if now is None else now)
    if act == "open":
        prefs["star_clicked"] = True
    elif act == "later":
        prefs["star_snooze_until"] = ts + SNOOZE_SECONDS
    elif act == "dismiss":
        prefs["star_dismissed"] = True
    else:
        raise ValueError(f"不支持的操作：{action!r}（仅支持 open / later / dismiss）")
    save_ui_prefs(prefs, prefs_path)
    return prefs


def dismiss_update_version(version: str, prefs_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Persist the version tag whose update card the user dismissed."""
    prefs = load_ui_prefs(prefs_path)
    prefs["dismissed_update_version"] = str(version or "").strip()
    save_ui_prefs(prefs, prefs_path)
    return prefs
