# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Machine-readable JSON Schema contracts for the AI-algorithm SDK.

Deliverable 1 (part 2): the four public JSON Schema documents that describe
every payload an external algorithm or AI client exchanges with the open
framework:

- ``board_snapshot.schema.json``   — ``BoardSnapshot.to_dict()`` output
- ``drc_report.schema.json``       — ``exact_drc_report()`` output
- ``scorecard.schema.json``        — ``arena bench --json`` output
- ``algorithm_contract.schema.json`` — algorithm descriptor (plugin contract)

The schema files live in the repository-level ``schemas/`` directory and are
plain JSON (Draft 2020-12).  Loading them needs the standard library only;
validating an instance against them is the caller's choice (any JSON Schema
validator works).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

SCHEMA_DIR_NAME = "schemas"

BOARD_SNAPSHOT_SCHEMA_FILE = "board_snapshot.schema.json"
DRC_REPORT_SCHEMA_FILE = "drc_report.schema.json"
SCORECARD_SCHEMA_FILE = "scorecard.schema.json"
ALGORITHM_CONTRACT_SCHEMA_FILE = "algorithm_contract.schema.json"

SCHEMA_FILES = (
    BOARD_SNAPSHOT_SCHEMA_FILE,
    DRC_REPORT_SCHEMA_FILE,
    SCORECARD_SCHEMA_FILE,
    ALGORITHM_CONTRACT_SCHEMA_FILE,
)

ALGORITHM_CONTRACT_SCHEMA = "gpurouter.arena_sdk.algorithm_contract/1"

#: RouteResult fields an algorithm returns (public core.ir contract).
ROUTE_RESULT_FIELDS = ("tracks", "vias", "unrouted_pairs", "telemetry")


def schema_dir() -> Path:
    """Repository-level ``schemas/`` directory next to the ``gpurouter`` package."""
    return Path(__file__).resolve().parents[2] / SCHEMA_DIR_NAME


def schema_path(name: str) -> Path:
    """Absolute path of one schema document (``name`` is the file name)."""
    if name not in SCHEMA_FILES:
        raise ValueError(
            "unknown schema %r (expected one of: %s)" % (name, ", ".join(SCHEMA_FILES))
        )
    return schema_dir() / name


def load_schema(name: str) -> Dict[str, Any]:
    """Parse one schema document from disk."""
    path = schema_path(name)
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_schemas() -> Dict[str, Dict[str, Any]]:
    """Every schema document keyed by file name."""
    return {name: load_schema(name) for name in SCHEMA_FILES}


def algorithm_descriptor(plugin: Any, entry_file: str = "engine.py") -> Dict[str, Any]:
    """Build the algorithm-contract descriptor for one plugin object.

    Accepts any object satisfying the ``RoutingEnginePlugin`` attribute
    contract (or a mapping with the same keys).  Raises ``ValueError`` when a
    required attribute is missing or ``is_closed_binary`` is not ``False``.
    """
    def _get(key: str, default: Any = None) -> Any:
        if isinstance(plugin, Mapping):
            return plugin.get(key, default)
        return getattr(plugin, key, default)

    required = ("engine_id", "display_name", "author", "version",
                "requires_gpu", "is_closed_binary")
    missing = [key for key in required if _get(key) is None]
    if missing:
        raise ValueError("plugin is missing required attribute(s): %s" % (", ".join(missing),))
    if _get("is_closed_binary") is not False:
        raise ValueError("algorithm contract requires is_closed_binary=False (open algorithms only)")
    if not callable(_get("route")):
        raise ValueError("plugin is missing callable route(board, constraints, config, bus)")
    engine_id = str(_get("engine_id"))
    if not engine_id:
        raise ValueError("plugin engine_id must be a non-empty string")
    return {
        "schema": ALGORITHM_CONTRACT_SCHEMA,
        "engine_id": engine_id,
        "display_name": str(_get("display_name")),
        "author": str(_get("author")),
        "version": str(_get("version")),
        "requires_gpu": bool(_get("requires_gpu")),
        "is_closed_binary": False,
        "license": str(_get("license") or "MITNC-1.0"),
        "entry_file": str(entry_file),
        "export": "PLUGIN",
        "route_signature": "route(board, constraints, config, bus)",
        "inputs": ["BoardSnapshot", "BoardOracle"],
        "output_fields": list(ROUTE_RESULT_FIELDS),
        "offline": True,
    }


def validate_schema_documents(paths: Optional[Iterable[Path]] = None) -> Dict[str, Any]:
    """Light structural self-check: every schema parses and declares ``$schema``.

    Returns ``{"ok": bool, "checked": [...], "errors": [...]}``; never raises.
    """
    errors = []
    checked = []
    for name in SCHEMA_FILES:
        try:
            doc = load_schema(name)
        except (OSError, ValueError) as exc:
            errors.append("%s: %s" % (name, exc))
            continue
        checked.append(name)
        if not isinstance(doc, dict):
            errors.append("%s: top-level must be an object" % (name,))
        elif "$schema" not in doc:
            errors.append("%s: missing $schema" % (name,))
        elif doc.get("type") != "object" and "oneOf" not in doc:
            errors.append("%s: expected object schema" % (name,))
    return {"ok": not errors, "checked": checked, "errors": errors}


__all__ = [
    "ALGORITHM_CONTRACT_SCHEMA",
    "ALGORITHM_CONTRACT_SCHEMA_FILE",
    "BOARD_SNAPSHOT_SCHEMA_FILE",
    "DRC_REPORT_SCHEMA_FILE",
    "ROUTE_RESULT_FIELDS",
    "SCHEMA_DIR_NAME",
    "SCHEMA_FILES",
    "SCORECARD_SCHEMA_FILE",
    "algorithm_descriptor",
    "load_all_schemas",
    "load_schema",
    "schema_dir",
    "schema_path",
    "validate_schema_documents",
]
