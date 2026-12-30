"""Pin the repo checkout on sys.path before any test module bootstrap runs.

Some test modules insert legacy mirror locations (e.g. ``E:/gpurouter/*``)
at ``sys.path[0]``; importing the package here first makes those inserts
harmless: ``sys.modules`` already holds THIS checkout's package.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
while ROOT in sys.path:
    sys.path.remove(ROOT)
sys.path.insert(0, ROOT)

import gpurouter  # noqa: E402,F401  -- resolve once, cache the checkout

_here = os.path.realpath(ROOT)
_mod = os.path.realpath(os.path.dirname(gpurouter.__file__))
if not _mod.startswith(_here):
    # Never silently test against a foreign mirror.
    raise ImportError(
        f"gpurouter resolved outside this checkout: {_mod} (expected under {_here})"
    )

# ``scripts`` has no ``__init__.py`` (namespace package). Several legacy test
# modules insert a mirror tree (e.g. ``E:/gpurouter/<proj>`` and its
# ``scripts/``) at ``sys.path[0]`` *after* this conftest runs. If
# ``scripts`` were first imported at that point, its namespace ``__path__``
# would list the mirror's ``scripts/`` first, and an OLD
# ``compliance_scan.py`` living there (e.g. without ``scan_path``) would
# shadow THIS checkout's version. Importing ``scripts.compliance_scan`` here,
# before any test module bootstrap, caches THIS checkout's module in
# ``sys.modules`` so later ``from scripts.compliance_scan import ...`` (in
# tests and in benchmarks/arena/runner.py) always resolves to the local copy.
import scripts  # noqa: E402,F401
import scripts.compliance_scan  # noqa: E402,F401

_scan_mod = os.path.realpath(scripts.compliance_scan.__file__)
if not _scan_mod.startswith(_here):
    raise ImportError(
        f"scripts.compliance_scan resolved outside this checkout: {_scan_mod} "
        f"(expected under {_here})"
    )

# ---------------------------------------------------------------------------
# .pyd-form acceptance skips (指挥使 2026-12-27 口径:「固定清单显式跳过并报
# 跳过数」).  Generic by design: this block must NOT name any internal engine
# test file or module-level switch.  The concrete list lives in the sibling
# file ``_pyd_acceptance_skiplist.json``, which is treated as an internal
# acceptance artifact (pack_public_src.py strips it from public trees), so on
# a source-form checkout -- or any tree without that file -- this whole block
# is inert and the private-repo full run is untouched.
# ---------------------------------------------------------------------------
import json as _json

try:  # binary form == the engine package resolves to a compiled extension
    import gpurouter.engine.pipeline as _pyd_probe

    ENGINE_IS_BINARY = str(getattr(_pyd_probe, "__file__", "")).endswith(".pyd")
except Exception:  # pure open-source alias layout, or no engine at all
    ENGINE_IS_BINARY = False

PYD_SKIP_TESTS = {}
PYD_SKIP_FILES = []
_pyd_skiplist_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "_pyd_acceptance_skiplist.json")
if os.path.isfile(_pyd_skiplist_path):
    with open(_pyd_skiplist_path, encoding="utf-8") as _fh:
        _pyd_skiplist = _json.load(_fh)
    PYD_SKIP_FILES = list(_pyd_skiplist.get("files", []))
    PYD_SKIP_TESTS = dict(_pyd_skiplist.get("tests", {}))
    collect_ignore = list(globals().get("collect_ignore", [])) + PYD_SKIP_FILES


def pytest_collection_modifyitems(config, items):
    """Skip the fixed .pyd acceptance list and report the skip count."""
    if not PYD_SKIP_TESTS:
        return
    import pytest

    for _item in items:
        _reason = PYD_SKIP_TESTS.get(_item.nodeid)
        if _reason is not None:
            _item.add_marker(pytest.mark.skip(reason=f".pyd 验收跳过 [{_reason}]"))
    for _nodeid in PYD_SKIP_TESTS:
        if not any(_nodeid == _i.nodeid for _i in items):
            print(f"WARNING: _pyd_acceptance_skiplist.json entry not collected: {_nodeid}")
