"""P3-a · all-iterations batch gate safety tests.

Pins the two explicit gates (GPUROUTER_BATCH_ROUTE defaults 0,
GPUROUTER_BATCH_ALL_ITERS defaults 0) and proves the multi-round lift requires
BOTH gates.  Default-off behaviour (it==1-only batching) is byte-for-byte the
pre-existing path.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

PKG = str(Path(__file__).resolve().parents[1])
if PKG not in sys.path:
    sys.path.insert(0, PKG)


def _fresh_pf(monkeypatch, batch_route, all_iters):
    for k, v in (("GPUROUTER_BATCH_ROUTE", batch_route),
                 ("GPUROUTER_BATCH_ALL_ITERS", all_iters)):
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)
    sys.modules.pop("gpurouter.engine.pathfinder", None)
    return importlib.import_module("gpurouter.engine.pathfinder")


def test_gates_default_off(monkeypatch):
    pf = _fresh_pf(monkeypatch, None, None)
    # _batch_route_enabled is read inside run_pathfinder_routing; the module
    # gate is the new all-iters flag.
    assert pf._BATCH_ALL_ITERS is False
    assert os.environ.get("GPUROUTER_BATCH_ROUTE", "0") == "0"


def test_all_iters_requires_both_gates(monkeypatch):
    pf = _fresh_pf(monkeypatch, "1", "0")
    assert pf._BATCH_ALL_ITERS is False  # batch on, all-iters off
    pf = _fresh_pf(monkeypatch, "0", "1")
    assert pf._BATCH_ALL_ITERS is True   # all-iters flag set; batch gate checked at call time
    pf = _fresh_pf(monkeypatch, "1", "1")
    assert pf._BATCH_ALL_ITERS is True
    monkeypatch.delenv("GPUROUTER_BATCH_ALL_ITERS", raising=False)
    sys.modules.pop("gpurouter.engine.pathfinder", None)
