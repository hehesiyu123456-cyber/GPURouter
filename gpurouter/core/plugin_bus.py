"""Microkernel Plugin Bus (`PluginBus`).

Decouples the core GPU routing engine from all peripheral capabilities:
- P1: EasyEDA live incremental canvas sync / preview / stop hook
- P2: ComfyUI node-graph progress & GPU telemetry stream
- P3: SPICE parasitic extraction & constraint feedback optimizer
- P4: Commercial server license & telemetry adapter
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol

from .constraints import ConstraintsSet
from .ir import BoardIR, RouteResult


class ProgressListener(Protocol):
    """Receives periodic snapshots during routing (for EDA live preview & ComfyUI)."""

    def on_stage_start(self, stage: str, meta: dict) -> None: ...
    def on_iteration(self, iteration: int, partial: RouteResult, metrics: dict) -> bool:
        """Return False to request immediate graceful stop while keeping routed nets."""
        ...
    def on_complete(self, result: RouteResult) -> None: ...


class ConstraintOptimizerPlugin(Protocol):
    """Post-routing analyzer (e.g. ngspice/LTspice IR-drop & crosstalk loop)."""

    name: str

    def evaluate_and_refine(
        self,
        board: BoardIR,
        constraints: ConstraintsSet,
        result: RouteResult,
    ) -> TupleResult: ...


@dataclass
class TupleResult:
    converged: bool
    updated_constraints: ConstraintsSet
    dirty_nets: List[str] = field(default_factory=list)
    report: Dict[str, object] = field(default_factory=dict)


class PluginBus:
    """Central registry for loaders, exporters, progress hooks, and post-route optimizers."""

    def __init__(self) -> None:
        self._loaders: Dict[str, Callable[[str], BoardIR]] = {}
        self._exporters: Dict[str, Callable[[str, BoardIR, RouteResult], dict]] = {}
        self._listeners: List[ProgressListener] = []
        self._optimizers: Dict[str, ConstraintOptimizerPlugin] = {}

    def register_loader(self, fmt: str, fn: Callable[[str], BoardIR]) -> None:
        self._loaders[fmt] = fn

    def register_exporter(self, fmt: str, fn: Callable[[str, BoardIR, RouteResult], dict]) -> None:
        self._exporters[fmt] = fn

    def add_listener(self, listener: ProgressListener) -> None:
        self._listeners.append(listener)

    def register_optimizer(self, plugin: ConstraintOptimizerPlugin) -> None:
        self._optimizers[plugin.name] = plugin

    def load_board(self, path: str, fmt: Optional[str] = None) -> BoardIR:
        if fmt is None:
            low = path.lower()
            if low.endswith(".dsn"):
                fmt = "dsn"
            elif low.endswith(".json"):
                fmt = "easyeda_json"
            else:
                raise ValueError(f"Cannot infer board format from path '{path}'")
        if fmt not in self._loaders:
            raise KeyError(f"No loader registered for format '{fmt}'")
        return self._loaders[fmt](path)

    def export_result(self, path: str, board: BoardIR, result: RouteResult, fmt: str = "ses") -> dict:
        if fmt not in self._exporters:
            raise KeyError(f"No exporter registered for format '{fmt}'")
        return self._exporters[fmt](path, board, result)

    def emit_stage(self, stage: str, meta: dict) -> None:
        for ls in self._listeners:
            ls.on_stage_start(stage, meta)

    def emit_iteration(self, iteration: int, partial: RouteResult, metrics: dict) -> bool:
        keep_going = True
        for ls in self._listeners:
            if ls.on_iteration(iteration, partial, metrics) is False:
                keep_going = False
        return keep_going

    def emit_complete(self, result: RouteResult) -> None:
        for ls in self._listeners:
            ls.on_complete(result)
