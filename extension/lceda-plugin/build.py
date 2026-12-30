"""Package the GPURouter LCEDA bridge into an installable ``.eext`` archive.

The shipped extension is plain JavaScript (``dist/index.js``), so no npm
install / TypeScript compile step is required on the build machine. This
script only validates the manifest and zips the nine entries: the six
runtime entries plus ``README.md`` / ``CHANGELOG.md`` (extension-store
requirements) and the source-root ``LICENSE`` (MITNC-1.0 full text).

The panel page has one source, ``gpurouter/web/panel.html``. It is packaged
byte for byte at ``iframe/panel.html`` (the path the extension opens with
``eda.sys_IFrame.openIFrame``) and at two mirror locations in the package,
which the extension only tries when the first path cannot be loaded. Nothing
is injected into the page: inside the EDA dialog it runs as an ordinary
document with the browser's own ``fetch`` (verified on client 4.1.126).

Usage::

    python build.py [--output PATH] [--source DIR]

SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Sequence

DEFAULT_SOURCE = Path(__file__).resolve().parent
# Output is configurable: ``GPUROUTER_EEXT_PATH`` wins, otherwise the archive
# lands next to the source in ``dist/``.  There is deliberately no hard-coded
# absolute path, so the build works on any checkout.
DEFAULT_OUTPUT = Path(
    os.environ.get("GPUROUTER_EEXT_PATH", "").strip()
    or (DEFAULT_SOURCE / "dist" / "gpurouter-lceda-plugin.eext")
).expanduser()
ENTRIES: Sequence[str] = (
    "extension.json",
    "dist/index.js",
    "images/logo.png",
    "iframe/panel.html",
    "panel.html",
    "dist/panel.html",
    "README.md",
    "CHANGELOG.md",
    "LICENSE",
)
# ``LICENSE`` lives at the source root, not next to this script; it is read
# from there and packaged under its plain name.  The archive layout (nine
# entries) is pinned by the package tests.
ROOT_ENTRIES: Sequence[str] = ("LICENSE",)
REPO_ROOT = DEFAULT_SOURCE.parents[1]
# ``iframe/panel.html`` is the path the extension opens. The two mirrors are
# copies of the same bytes; the archive layout (nine entries) is pinned by the
# package tests, and the extension falls through to them only if the first
# path is missing from the installed extension.
PANEL_ENTRY = "iframe/panel.html"
PANEL_MIRRORS: Sequence[str] = ("panel.html", "dist/panel.html")
PANEL_SOURCE = REPO_ROOT / "gpurouter" / "web" / "panel.html"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{4,29}$")
UUID_RE = re.compile(r"^[a-f0-9]{32}$")


def validate_manifest(source: Path) -> dict:
    """Load and validate the extension manifest against the official limits."""
    manifest_path = source / "extension.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = str(data.get("name", ""))
    uuid = str(data.get("uuid", ""))
    if not NAME_RE.match(name):
        raise ValueError(f"name must be 5-30 lowercase chars: {name!r}")
    if not UUID_RE.match(uuid):
        raise ValueError(f"uuid must be 32 lowercase hex chars: {uuid!r}")
    if str(data.get("entry", "")) != "./dist/index":
        raise ValueError("entry must be './dist/index'")
    if data.get("activationEvents", {}).get("onStartupFinished") is not True:
        raise ValueError("activationEvents.onStartupFinished must be true")
    if not str(data.get("displayName", "")).strip():
        raise ValueError("displayName is required")
    if not str(data.get("description", "")).strip():
        raise ValueError("description is required")
    return data


def build_panel_page() -> bytes:
    """The bytes of the one true panel page, ``gpurouter/web/panel.html``.

    The EDA loads it into an ordinary dialog document, where the browser's
    ``fetch`` reaches the loopback service directly, so the page ships as is.
    """
    if not PANEL_SOURCE.is_file():
        raise FileNotFoundError(f"missing panel source: {PANEL_SOURCE}")
    return PANEL_SOURCE.read_bytes()


def build(source: Path, output: Path) -> Path:
    """Create ``output`` and verify the archive can be read back cleanly."""
    validate_manifest(source)
    generated = (PANEL_ENTRY,) + PANEL_MIRRORS
    missing: List[str] = [rel for rel in ENTRIES if rel not in generated
                          and rel not in ROOT_ENTRIES
                          and not (source / rel).is_file()]
    missing += [rel for rel in ROOT_ENTRIES if not (REPO_ROOT / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"missing packaged entries: {', '.join(missing)}")
    panel_page = build_panel_page()

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for rel in ENTRIES:
            if rel in generated:
                archive.writestr(rel, panel_page)
            elif rel in ROOT_ENTRIES:
                archive.write(REPO_ROOT / rel, arcname=rel)
            else:
                archive.write(source / rel, arcname=rel)

    with zipfile.ZipFile(output, "r") as archive:
        bad = archive.testzip()
        if bad is not None:
            raise OSError(f"corrupt entry in {output}: {bad}")
        names = archive.namelist()
        if names != list(ENTRIES):
            raise OSError(f"unexpected archive layout: {names}")

    print(f"[build] {output} ({output.stat().st_size} bytes)")
    return output


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(prog="gpurouter eext builder")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="extension source directory")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="output .eext path")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        build(Path(args.source).expanduser(), Path(args.output).expanduser())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[build] FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
