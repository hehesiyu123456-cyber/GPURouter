"""Microkernel Plugin Bus (`PluginBus`).

Decouples the core GPU routing engine from all peripheral capabilities:
- P1: EasyEDA live incremental canvas sync / preview / stop hook
- P2: ComfyUI node-graph progress & GPU telemetry stream
- P3: SPICE parasitic extraction & constraint feedback optimizer
- P4: Commercial server license & telemetry adapter

v2.2+ Plan A (open framework / closed default binary engine): this module also
hosts the `RoutingEnginePlugin` contract, the three-channel `EngineRegistry`
(builtin default / local drop-in `.py` plugins / `gpurouter.engines` entry
points) and the `DefaultGPURouterEngine` adapter.  Everything in this module
stays 100% open source (MITNC-1.0); the default engine's algorithm ships only
as a compiled `.pyd` binary (see the v22 cleanroom framework spec).
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol

from .constraints import ConstraintsSet
from .ir import BoardIR, RouteResult
from ..telemetry import get_progress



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


# ---------------------------------------------------------------------------
# v2.2+ Plan A: routing engine plugin layer (open framework / closed default)
# ---------------------------------------------------------------------------

#: Canonical engine id of the built-in closed-source default engine.
DEFAULT_ENGINE_ID = "gpurouter-default"

#: Environment variable that overrides the local drop-in plugin directory
#: (defaults to ``%LOCALAPPDATA%\\GPURouter\\engines`` on Windows).
LOCAL_ENGINES_DIR_ENV = "GPURouter_ENGINES_DIR"

#: Environment variable that names the packaged closed `.pyd` module holding
#: the default engine (used by the official installer; dev checkouts fall back
#: to the in-tree build of the *same* declared algorithm with a diagnostic).
DEFAULT_ENGINE_BINARY_ENV = "GPURouter_DEFAULT_ENGINE_BINARY"
DEFAULT_ENGINE_BINARY_MODULE = "gpurouter_default_engine"

#: Entry-point group scanned for third-party packaged engines.
ENTRY_POINT_GROUP = "gpurouter.engines"


class RoutingEnginePlugin(Protocol):
    """Contract every routing engine (open or closed) must satisfy.

    A `RoutingEnginePlugin` is a drop-in algorithm module: the framework hands
    it the standard `BoardIR` / `ConstraintsSet` / `EngineConfig` contracts and
    a live `PluginBus`, and receives a standard `RouteResult` back.  Engines
    must stay fully offline (zero external network requests) and report
    progress / respond to stop requests through ``bus.emit_iteration(...)``.
    """

    engine_id: str          # e.g. "gpurouter-default" / "community-fast-astar"
    display_name: str       # sidebar dropdown display name
    author: str             # author attribution (GitHub ID)
    version: str
    requires_gpu: bool
    is_closed_binary: bool

    def route(
        self,
        board: BoardIR,
        constraints: ConstraintsSet,
        config: Any,        # `engine.pipeline.EngineConfig`; kept Any so this
                            # open framework module never imports closed code
        bus: PluginBus,     # report progress via bus.emit_iteration(...) and
                            # honour the graceful-stop signal it returns
    ) -> RouteResult: ...


def validate_engine_plugin(candidate: Any) -> Optional[str]:
    """Return ``None`` when `candidate` satisfies `RoutingEnginePlugin`, else a
    short human-readable reason it does not."""
    if candidate is None:
        return "no engine object found"
    if not isinstance(getattr(candidate, "engine_id", None), str) or not getattr(candidate, "engine_id"):
        return "missing or empty string attribute 'engine_id'"
    if not isinstance(getattr(candidate, "display_name", None), str) or not getattr(candidate, "display_name"):
        return "missing or empty string attribute 'display_name'"
    if not isinstance(getattr(candidate, "author", None), str):
        return "missing string attribute 'author'"
    if not isinstance(getattr(candidate, "version", None), str):
        return "missing string attribute 'version'"
    if not isinstance(getattr(candidate, "requires_gpu", None), bool):
        return "missing bool attribute 'requires_gpu'"
    if not isinstance(getattr(candidate, "is_closed_binary", None), bool):
        return "missing bool attribute 'is_closed_binary'"
    if not callable(getattr(candidate, "route", None)):
        return "missing callable method 'route(board, constraints, config, bus)'"
    return None


@dataclass
class EngineRecord:
    """One discovered engine plus where it came from."""

    engine: RoutingEnginePlugin
    #: 'builtin' | 'local' | 'entry_point'
    source: str
    #: SPDX-ish license label shown in the sidebar / /api/engines.
    license: str
    #: File system path (local plugins) or distribution name (entry points).
    origin: str = ""
    diagnostics: List[str] = field(default_factory=list)

    def describe(self) -> Dict[str, Any]:
        eng = self.engine
        diags = list(self.diagnostics)
        extra = getattr(self.engine, "diagnostics", None)
        if isinstance(extra, list) and extra:
            diags.extend(str(d) for d in extra)
        return {
            "engine_id": eng.engine_id,
            "display_name": eng.display_name,
            "author": eng.author,
            "version": eng.version,
            "requires_gpu": bool(eng.requires_gpu),
            "is_closed_binary": bool(eng.is_closed_binary),
            "license": self.license,
            "source": self.source,
            "origin": self.origin,
            "diagnostics": diags,
        }


class DefaultGPURouterEngine:
    """Open-source adapter wrapping the closed default engine binary.

    v2 loading contract (company-side review): the primary path imports the
    default engine **in place** — ``importlib.import_module("gpurouter.engine.pipeline")``
    and takes its ``RoutingEngine`` — exactly the same import path as the
    source build, so the compiled distribution (where that module resolves to
    ``pipeline.cp312-win_amd64.pyd``) needs no special casing.
    ``loaded_from_binary`` is derived from the loaded module's ``__file__``
    ending in ``.pyd``.  Import failures raise a clear ``ImportError`` — there
    is no "same algorithm from elsewhere" fallback: the in-place import itself
    already covers the source-checkout scenario.

    Optional escape hatch (never the sole entry): ``GPURouter_DEFAULT_ENGINE_BINARY``
    names a single packaged module (e.g. ``gpurouter_default_engine``) that is
    imported instead when set.
    """

    engine_id: str = DEFAULT_ENGINE_ID
    display_name: str = "GPURouter 默认引擎（官方）"
    author: str = "GPURouter Official"
    version: str = "2.2.0"
    requires_gpu: bool = True
    is_closed_binary: bool = True
    license: str = "Proprietary (closed binary distribution)"

    #: Module imported by the primary in-place path (fixed; import path is
    #: byte-identical to the source build's own default-engine import).
    IN_PLACE_MODULE = "gpurouter.engine.pipeline"

    def __init__(
        self,
        license_policy: Any = None,
        license_policy_factory: Any = None,
        progress: Any = None,
    ) -> None:
        self.diagnostics: List[str] = []
        self._loaded_from_binary: Optional[bool] = None
        self._engine_cls: Any = None
        self._source_module: str = ""
        #: v3: the production license policy (same construction as the
        #: /api/route default path) MUST be bound before route(); a silent
        #: DevUnrestrictedPolicy fallback is forbidden.
        self._license_policy: Any = license_policy
        self._license_policy_factory: Any = license_policy_factory
        self._progress: Any = progress
        #: Pure open-source install fallback (engines/reference_stub plugin).
        self._fallback_plugin: Any = None

    def bind_runtime(
        self,
        license_policy: Any = None,
        license_policy_factory: Any = None,
        progress: Any = None,
    ) -> None:
        """Bind the production license policy and progress callback.

        `license_policy` is the *same object* the /api/route default path uses
        (ui_server `make_license_policy(beta_code)` product).  Passing nothing
        later makes `route()` raise instead of silently downgrading to
        `DevUnrestrictedPolicy`.
        """
        if license_policy is not None:
            self._license_policy = license_policy
        if license_policy_factory is not None:
            self._license_policy_factory = license_policy_factory
        if progress is not None:
            self._progress = progress

    # -- discovery ---------------------------------------------------------

    def _resolve_engine_class(self) -> Any:
        if self._fallback_plugin is not None:
            return None  # pure open-source install: the stub serves directly
        if self._engine_cls is None:
            override = os.environ.get(DEFAULT_ENGINE_BINARY_ENV, "").strip()
            if override:
                try:
                    module = importlib.import_module(override)
                    cls: Any = getattr(module, "RoutingEngine", None) or getattr(module, "DefaultEngine", None)
                    if cls is None:
                        raise ImportError(f"module '{override}' exposes no RoutingEngine/DefaultEngine")
                except Exception as exc:  # noqa: BLE001 - re-raised with a clear message
                    raise ImportError(
                        f"[gpurouter-default] 可选二进制模块装载失败："
                        f"GPURouter_DEFAULT_ENGINE_BINARY={override!r} -> {type(exc).__name__}: {exc}"
                    ) from exc
                source = str(getattr(module, "__file__", "") or "")
                self._engine_cls = cls
                self._loaded_from_binary = source.endswith(".pyd")
                self._source_module = module.__name__
                if not self._loaded_from_binary:
                    self.diagnostics.append(
                        f"optional binary module '{override}' resolved to a non-.pyd file "
                        f"({source or '<in-memory>'}); loaded_from_binary=False"
                    )
                return self._engine_cls
            # Primary path: import the default engine exactly where the source
            # build imports it from.  The compiled distribution resolves this
            # same module name to the packaged `.pyd`.
            try:
                module = importlib.import_module(self.IN_PLACE_MODULE)
                cls = module.RoutingEngine
            except Exception as exc:  # noqa: BLE001 - graceful pure-OS fallback
                stub = _load_reference_stub_engine()
                if stub is None:
                    raise ImportError(
                        f"[gpurouter-default] 默认引擎原位装载失败：无法 import "
                        f"'{self.IN_PLACE_MODULE}'（{type(exc).__name__}: {exc}）。"
                        f"纯开源安装形态下也未找到 engines/reference_stub 回退引擎。"
                        f"完整默认引擎请安装 GPURouter-v*.Setup.exe，或下载独立 "
                        f"Release 附件 gpurouter-default-engine-cp312-win_amd64.zip "
                        f"并解压到 gpurouter/ 目录。"
                    ) from exc
                self.diagnostics.append(
                    f"'{self.IN_PLACE_MODULE}' unavailable (pure open-source install); "
                    "fell back to engines/reference_stub (engine_id=reference-stub). "
                    "开箱即用 reference_stub；完整默认引擎请安装 Setup.exe 或放入独立 "
                    "Release 附件 gpurouter-default-engine-cp312-win_amd64.zip"
                )
                self._fallback_plugin = stub
                self._loaded_from_binary = False
                self._source_module = ""
                return None
            source = str(getattr(module, "__file__", "") or "")
            self._engine_cls = cls
            self._loaded_from_binary = source.endswith(".pyd")
            self._source_module = module.__name__
            if not self._loaded_from_binary:
                self.diagnostics.append(
                    f"imported '{self.IN_PLACE_MODULE}' from plaintext source "
                    f"({source or '<in-memory>'}); source checkout / dev build, "
                    "loaded_from_binary=False"
                )
            if getattr(module, "__gpurouter_open_alias__", False):
                self.diagnostics.append(
                    f"'{self.IN_PLACE_MODULE}' resolved to the pure open-source "
                    "alias (gpurouter.core.plugin_bus -> engines/reference_stub); "
                    "closed default engine absent from this checkout"
                )
        return self._engine_cls

    @property
    def loaded_from_binary(self) -> Optional[bool]:
        """True/False once resolved; None before the first `route()` call."""
        return self._loaded_from_binary

    # -- contract ----------------------------------------------------------

    def route(
        self,
        board: BoardIR,
        constraints: ConstraintsSet,
        config: Any,
        bus: PluginBus,
    ) -> RouteResult:
        # Pure open-source install: serve through the reference stub engine.
        if self._fallback_plugin is not None:
            return self._fallback_plugin.route(board, constraints, config, bus)
        engine_cls = self._resolve_engine_class()
        policy = self._license_policy
        if policy is None and self._license_policy_factory is not None:
            policy = self._license_policy_factory()
        if policy is None:
            raise ValueError(
                "[gpurouter-default] 未绑定生产 license_policy，拒绝静默回退 "
                "DevUnrestrictedPolicy；请先 bind_runtime(license_policy=..., "
                "progress=...)（ui_server 生产路径传入 make_license_policy 的产物）"
            )
        progress = self._progress if self._progress is not None else get_progress()
        if self._progress is None:
            self.diagnostics.append("progress callback not bound; using telemetry.get_progress()")
        engine = engine_cls(config=config, plugin_bus=bus, license_policy=policy,
                            progress=progress)
        return engine.route_board(board, constraints)


class EngineRegistry:
    """Dynamic discovery of routing engines (spec three channels + repo assets).

    Discovery order (first registration of an `engine_id` wins):
      1. builtin closed default engine (`gpurouter-default`, `.pyd` binary);
      2. user drop-in directory ``%LOCALAPPDATA%\\GPURouter\\engines\\*.py``
         (override with ``GPURouter_ENGINES_DIR``);
      3. installed distributions exposing ``entry_points(group="gpurouter.engines")``;
      4. repo-bundled open engines (``engines/reference_stub/`` and
         ``engines/community/*/``) when running from a source checkout -
         this channel is what lets ``gpurouter arena run --engine reference-stub``
         work without copying files, and simply vanishes in installed packages.
    """

    def __init__(self, local_dir: Optional[Path] = None, discover: bool = True) -> None:
        self._records: Dict[str, EngineRecord] = {}
        self._order: List[str] = []
        self.diagnostics: List[str] = []
        self.local_dir: Optional[Path] = local_dir if local_dir is not None else default_local_engines_dir()
        if discover:
            self.discover()

    # -- discovery ---------------------------------------------------------

    def discover(self) -> None:
        """Re-run all three discovery channels in the documented order."""
        self._records.clear()
        self._order.clear()
        self.diagnostics.clear()
        self._discover_builtin()
        self._discover_local_plugins()
        self._discover_entry_points()
        self._discover_repo_engines()

    def _register(self, engine: Any, source: str, license_label: str, origin: str = "",
                  diagnostics: Optional[Iterable[str]] = None) -> Optional[str]:
        reason = validate_engine_plugin(engine)
        if reason is not None:
            self.diagnostics.append(f"[{source}] {origin or '<unknown>'}: rejected - {reason}")
            return None
        record = EngineRecord(
            engine=engine,
            source=source,
            license=license_label,
            origin=origin,
            diagnostics=list(diagnostics or ()),
        )
        if engine.engine_id in self._records:
            self.diagnostics.append(
                f"[{source}] {origin or engine.engine_id}: engine_id already registered, skipped"
            )
            return None
        self._records[engine.engine_id] = record
        self._order.append(engine.engine_id)
        return engine.engine_id

    def _discover_builtin(self) -> None:
        engine = DefaultGPURouterEngine()
        self._register(
            engine,
            source="builtin",
            license_label=engine.license,
            origin="builtin",
            diagnostics=engine.diagnostics,
        )

    def _local_engines_dir(self) -> Optional[Path]:
        override = os.environ.get(LOCAL_ENGINES_DIR_ENV)
        if override:
            return Path(override)
        return self.local_dir

    def _discover_local_plugins(self) -> None:
        directory = self._local_engines_dir()
        if directory is None or not directory.is_dir():
            return
        for path in sorted(directory.glob("*.py")):
            engine = _load_plugin_from_py(path)
            if isinstance(engine, str):
                self.diagnostics.append(f"[local] {path.name}: {engine}")
                continue
            license_label = str(getattr(engine, "license", "") or "MITNC-1.0")
            self._register(engine, source="local", license_label=license_label, origin=str(path))

    def _discover_repo_engines(self) -> None:
        """Channel 4: repo-bundled open engines (source checkout only).

        Scans ``engines/reference_stub/*.py`` and ``engines/community/*/*.py``
        next to the repo root so `gpurouter arena run` and tests can address
        the shipped open engines by id without any file copying.  Silent no-op
        when the directory does not exist (installed wheel / `.pyd` package).
        """
        repo_engines = Path(__file__).resolve().parents[2] / "engines"
        if not repo_engines.is_dir():
            return
        candidates: List[Path] = sorted((repo_engines / "reference_stub").glob("*.py")) if (
            repo_engines / "reference_stub").is_dir() else []
        community = repo_engines / "community"
        if community.is_dir():
            for sub in sorted(p for p in community.iterdir() if p.is_dir()):
                candidates.extend(sorted(sub.glob("*.py")))
        for path in candidates:
            if path.name.startswith("_"):
                continue
            engine = _load_plugin_from_py(path)
            if isinstance(engine, str):
                self.diagnostics.append(f"[arena_repo] {path.name}: {engine}")
                continue
            license_label = str(getattr(engine, "license", "") or "MITNC-1.0")
            self._register(engine, source="arena_repo", license_label=license_label, origin=str(path))

    def _discover_entry_points(self) -> None:
        try:
            eps = importlib.metadata.entry_points()
            if hasattr(eps, "select"):
                selected = eps.select(group=ENTRY_POINT_GROUP)
            else:  # pragma: no cover - legacy Python API
                selected = eps.get(ENTRY_POINT_GROUP, ())  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001 - metadata scanning must never raise
            self.diagnostics.append(f"[entry_point] scan failed: {type(exc).__name__}: {exc}")
            return
        for ep in selected:
            try:
                engine = ep.load()
                if isinstance(engine, type):
                    engine = engine()
                license_label = str(getattr(engine, "license", "") or "MITNC-1.0")
                self._register(engine, source="entry_point", license_label=license_label, origin=ep.value)
            except Exception as exc:  # noqa: BLE001 - one bad distribution must not kill the rest
                self.diagnostics.append(f"[entry_point] {ep.value}: {type(exc).__name__}: {exc}")

    # -- queries -----------------------------------------------------------

    def engines(self) -> List[EngineRecord]:
        """All discovered engine records in discovery order."""
        return [self._records[eid] for eid in self._order]

    def get(self, engine_id: str) -> Optional[RoutingEnginePlugin]:
        record = self._records.get(engine_id)
        return record.engine if record is not None else None

    def record(self, engine_id: str) -> Optional[EngineRecord]:
        return self._records.get(engine_id)

    def describe(self) -> List[Dict[str, Any]]:
        """JSON-ready engine descriptions for `GET /api/engines`."""
        return [rec.describe() for rec in self.engines()]


def default_local_engines_dir() -> Optional[Path]:
    """`%LOCALAPPDATA%\\GPURouter\\engines` (Windows) or ``~/.gpurouter/engines``."""
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "GPURouter" / "engines"
    return Path.home() / ".gpurouter" / "engines"


def _load_plugin_from_py(path: Path) -> Any:
    """Load one drop-in `.py` plugin file and return its engine object.

    Accepted exports (first match wins): a module-level instance named
    ``PLUGIN`` / ``plugin`` / ``ENGINE`` / ``engine``; a zero-argument factory
    ``get_engine`` / ``create_engine`` / ``build_engine``; or a class named
    ``Engine`` / ``Plugin`` instantiated without arguments.  Returns a string
    with the failure reason when nothing usable is found.
    """
    module_name = f"gpurouter_user_engine_{path.stem}"
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            return "cannot build an import spec"
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - a broken plugin must not kill discovery
        return f"import failed: {type(exc).__name__}: {exc}"
    for attr in ("PLUGIN", "plugin", "ENGINE", "engine"):
        obj = getattr(module, attr, None)
        if obj is not None and not isinstance(obj, type) and validate_engine_plugin(obj) is None:
            return obj
    for factory in ("get_engine", "create_engine", "build_engine"):
        fn = getattr(module, factory, None)
        if callable(fn):
            try:
                obj = fn()
            except Exception as exc:  # noqa: BLE001
                return f"{factory}() raised {type(exc).__name__}: {exc}"
            if validate_engine_plugin(obj) is None:
                return obj
    for cls_name in ("Engine", "Plugin"):
        cls = getattr(module, cls_name, None)
        if isinstance(cls, type):
            try:
                obj = cls()
            except Exception as exc:  # noqa: BLE001
                return f"{cls_name}() raised {type(exc).__name__}: {exc}"
            if validate_engine_plugin(obj) is None:
                return obj
    return "no usable engine export (PLUGIN instance, get_engine()/create_engine()/Engine class)"


def _load_reference_stub_engine() -> Any:
    """Load the bundled open reference-stub engine (pure open-source fallback).

    Looks next to the repo root (``engines/reference_stub/engine.py``), which
    is exactly where the public framework ships it.  Returns the plugin object
    or None when the file is absent (installed-wheel form without the repo
    assets).
    """
    stub = Path(__file__).resolve().parents[2] / "engines" / "reference_stub" / "engine.py"
    if not stub.is_file():
        return None
    engine = _load_plugin_from_py(stub)
    if isinstance(engine, str):
        return None
    return engine


#: Guidance shown when a pure open-source checkout has no usable engine at
#: all (no closed module AND no bundled reference_stub asset).
_OPEN_ENGINE_GUIDANCE = (
    "纯开源检出缺少 gpurouter/engine，且未找到 engines/reference_stub 回退引擎。"
    "完整默认引擎请安装 GPURouter-v*.Setup.exe，或下载 GitHub Release 附件 "
    "gpurouter-default-engine-cp312-win_amd64.zip 并解压到 gpurouter/ 目录；"
    "或使用 engines/reference_stub 开源示例引擎。"
)

_OPEN_STUB_PLUGIN_CACHE: "Dict[str, Any]" = {}


def _open_stub_plugin() -> Any:
    """Cached bundled reference-stub plugin (routing backend of the trio)."""
    plugin = _OPEN_STUB_PLUGIN_CACHE.get("plugin")
    if plugin is None:
        plugin = _load_reference_stub_engine()
        if plugin is not None:
            _OPEN_STUB_PLUGIN_CACHE["plugin"] = plugin
    return plugin


@dataclass
class OpenEngineConfig:
    """Open-source stand-in for the closed `engine.pipeline.EngineConfig`.

    Field names and defaults mirror the closed dataclass so the framework,
    the arena and the CLI construct identical configs in a pure open-source
    checkout.  Only ever served when the closed module fails to import.
    """

    pitch_mil: float = 2.0
    via_cost: float = 38.0
    max_iters: int = 12
    roi_margin_mil: float = 400.0
    prefer_gpu: bool = True
    run_exact_drc: bool = True
    max_nets_limit: Optional[int] = None
    strict_legalize: bool = True
    post_smooth: bool = False
    smooth_config: Optional[Any] = None    # closed SmoothConfig; unused here
    final_legalize: bool = True
    fpc_mode: bool = False
    rule_overrides: Optional[dict] = None
    corner_style: str = "45"
    dfm_safe: bool = True
    speed_mode: str = "quality"
    keep_manual_routes: bool = True
    adaptive_width: bool = False
    copper_oz: float = 1.0
    temp_rise_c: float = 10.0
    per_net_widths_mil: Optional[Dict[str, float]] = None
    diff_length_match: Optional[bool] = None
    via_cost_scale: float = 1.0
    auto_widen_power: Optional[bool] = None
    auto_widen_signal: Optional[bool] = None
    ignore_pour_connectivity: bool = False


class OpenRoutingEngine:
    """Open-source stand-in for the closed `engine.pipeline.RoutingEngine`.

    Mirrors the constructor / attribute surface (``config / license / bus /
    progress`` + ``route_board``) so framework callers keep working; routing
    dispatches to the bundled `engines/reference_stub` plugin.  Quality is
    deliberately minimal — the closed PathFinder algorithm stays closed; this
    class exists so `import gpurouter` and every public call site keep
    working out of the box without the closed engine.
    """

    def __init__(self, config: Any = None, license_policy: Any = None,
                 plugin_bus: Optional["PluginBus"] = None, progress: Any = None) -> None:
        self.config = config if config is not None else OpenEngineConfig()
        self.license = license_policy
        self.bus = plugin_bus if plugin_bus is not None else create_default_bus()
        self.progress = progress

    def route_board(self, board: BoardIR, constraints: ConstraintsSet) -> RouteResult:
        plugin = _open_stub_plugin()
        if plugin is None:
            raise ImportError(_OPEN_ENGINE_GUIDANCE)
        return plugin.route(board, constraints, self.config, self.bus)


class ExactDRCRefereeOptimizer:
    """Bus optimizer wiring the open ExactDRC referee (read-only report).

    Registered by the open `create_default_bus` so the public DRC contract
    (`gpurouter.drc.exact_drc`) travels with the bus exactly like the closed
    build's referee wiring; it never mutates the result or constraints.
    """

    name = "exact-drc-referee"

    def evaluate_and_refine(self, board: BoardIR, constraints: ConstraintsSet,
                            result: RouteResult) -> TupleResult:
        from ..drc.exact_drc import check_board_drc

        report = check_board_drc(board, result, include_fixed=False)
        counts = dict(report.summary_dict().get("counts", {}))
        return TupleResult(
            converged=True,
            updated_constraints=constraints,
            report={"exact_drc": {"passed": bool(report.passed), "counts": counts}},
        )


def create_default_bus() -> PluginBus:
    """Open-source `create_default_bus` (pure open-source checkouts only).

    Same IO registration as the closed `engine.pipeline.create_default_bus`,
    plus: the open ExactDRC referee registered as the bus optimizer and a
    fresh `EngineRegistry` (all discovery channels, reference_stub included)
    attached for `PluginBus.dispatch_route`.
    """
    from ..io import export_ses, load_dsn, load_easyeda_json

    bus = PluginBus()
    bus.register_loader("easyeda_json", load_easyeda_json)
    bus.register_loader("dsn", load_dsn)
    bus.register_exporter("ses", export_ses)
    bus.register_optimizer(ExactDRCRefereeOptimizer())
    bus.attach_registry(get_engine_registry())
    return bus


def load_open_engine_contracts() -> "Optional[tuple[Any, Any, Any]]":
    """Engine-contract fallback trio for pure open-source checkouts.

    Returns ``(EngineConfig, RoutingEngine, create_default_bus)`` — the
    same-named public contracts the framework normally imports from the
    closed ``gpurouter.engine`` module, served from THIS module (open source,
    routing backed by the bundled reference_stub).  Only ever consulted when
    the closed module fails to import, so an official-engine install never
    sees these.
    """
    return (OpenEngineConfig, OpenRoutingEngine, create_default_bus)


def install_open_engine_import_alias() -> None:
    """Register `gpurouter.engine` / `gpurouter.engine.pipeline` aliases.

    Keeps the historical public import path
    ``from gpurouter.engine.pipeline import EngineConfig, RoutingEngine,
    create_default_bus`` working (tests, arena runner, CLI, ui_server) in a
    pure open-source checkout.  Never called when the real closed package
    imports fine; alias modules are marked ``__gpurouter_open_alias__`` so
    diagnostics can tell them apart from the real engine.
    """
    existing = sys.modules.get("gpurouter.engine.pipeline")
    if existing is not None and not getattr(existing, "__gpurouter_open_alias__", False):
        return  # the real closed module (or a foreign one) is already loaded
    engine_cfg, routing_engine, create_bus = load_open_engine_contracts()
    pipeline_alias = types.ModuleType("gpurouter.engine.pipeline")
    pipeline_alias.EngineConfig = engine_cfg
    pipeline_alias.RoutingEngine = routing_engine
    pipeline_alias.create_default_bus = create_bus
    pipeline_alias.__gpurouter_open_alias__ = True
    pipeline_alias.__file__ = str(Path(__file__).resolve())
    pipeline_alias.__doc__ = (
        "Open-source alias for the closed engine pipeline module (pure "
        "open-source checkout); routing dispatches to engines/reference_stub."
    )
    package_alias = types.ModuleType("gpurouter.engine")
    package_alias.EngineConfig = engine_cfg
    package_alias.RoutingEngine = routing_engine
    package_alias.create_default_bus = create_bus
    package_alias.pipeline = pipeline_alias
    package_alias.__path__ = []  # pure alias: no filesystem package search
    package_alias.__gpurouter_open_alias__ = True
    package_alias.__file__ = str(Path(__file__).resolve())
    sys.modules.setdefault("gpurouter.engine", package_alias)
    sys.modules.setdefault("gpurouter.engine.pipeline", pipeline_alias)
    pkg = sys.modules.get("gpurouter")
    if pkg is not None and not hasattr(pkg, "engine"):
        pkg.engine = package_alias


def license_preflight(license_policy: Any, board: BoardIR) -> None:
    """Framework-level license_guard preflight before ANY engine is invoked.

    Runs the public `license_guard` contract (authorize_board + the
    heartbeat-or-abort liveness check) against the board for both the default
    engine and every community plugin.  This module only *calls* the guard —
    `gpurouter/core/license_guard.py` itself stays byte-for-byte unchanged.
    Raises `license_guard.LicenseError` (or ValueError when no policy is
    supplied at all) BEFORE any engine code runs.
    """
    if license_policy is None:
        raise ValueError(
            "license preflight：未提供 LicensePolicy —— 框架级 license_guard 预检"
            "禁止静默跳过（默认引擎与社区插件同等对待）"
        )
    authorize = getattr(license_policy, "authorize_board", None)
    if not callable(authorize):
        raise ValueError("license preflight：传入对象不满足 LicensePolicy 契约（缺少 authorize_board）")
    authorize(board)
    heartbeat = getattr(license_policy, "heartbeat_or_abort", None)
    if callable(heartbeat):
        heartbeat()


def get_engine_registry(local_dir: Optional[Path] = None) -> EngineRegistry:
    """Fresh `EngineRegistry` with all three channels re-discovered.

    Re-discovering per call keeps drop-in plugins usable without restarting
    the sidebar service, and discovery cost is a single small directory scan.
    """
    return EngineRegistry(local_dir=local_dir, discover=True)


# Extend `PluginBus` with engine dispatch (defined after the class above so
# the historical loader/exporter API stays untouched).  v3: every dispatch
# runs the framework-level license_guard preflight BEFORE the engine runs -
# default engine and community plugins alike.
def _plugin_bus_route_with_engine(
    self: "PluginBus",
    engine_id: str,
    board: BoardIR,
    constraints: ConstraintsSet,
    config: Any,
    license_policy: Any = None,
    progress: Any = None,
) -> RouteResult:
    """Resolve `engine_id` through a fresh `EngineRegistry` and route via this bus.

    Raises `KeyError` with a clear message for an unknown engine id - callers
    (ui_server) translate that into HTTP 400.  Raises ValueError/LicenseError
    from the license preflight when no policy is supplied or the board is not
    authorized.
    """
    registry = EngineRegistry(discover=True)
    engine = registry.get(engine_id)
    if engine is None:
        known = ", ".join(rec.engine.engine_id for rec in registry.engines())
        raise KeyError(f"未知布线引擎：{engine_id}（可用：{known}）")
    license_preflight(license_policy, board)
    if progress is not None and hasattr(engine, "bind_runtime"):
        engine.bind_runtime(progress=progress)
    self.emit_stage("engine_start", {"engine_id": engine.engine_id})
    result = engine.route(board, constraints, config, self)
    self.emit_complete(result)
    return result


def _plugin_bus_attach_registry(self: "PluginBus", registry: "EngineRegistry") -> None:
    """Pin a registry for `dispatch_route` (optional; default re-discovers)."""
    self._engine_registry = registry  # type: ignore[attr-defined]


def _plugin_bus_dispatch_route(
    self: "PluginBus",
    engine_id: str,
    board: BoardIR,
    constraints: ConstraintsSet,
    config: Any,
    license_policy: Any = None,
    progress: Any = None,
) -> RouteResult:
    """End-to-end engine dispatch through this bus (spec gate 5.3).

    The framework-level license_guard preflight runs before any engine code.
    """
    registry = getattr(self, "_engine_registry", None)
    if registry is None:
        return _plugin_bus_route_with_engine(self, engine_id, board, constraints,
                                             config, license_policy, progress)
    engine = registry.get(engine_id)
    if engine is None:
        known = ", ".join(rec.engine.engine_id for rec in registry.engines())
        raise KeyError(f"未知布线引擎：{engine_id}（可用：{known}）")
    license_preflight(license_policy, board)
    if progress is not None and hasattr(engine, "bind_runtime"):
        engine.bind_runtime(progress=progress)
    self.emit_stage("engine_start", {"engine_id": engine.engine_id})
    result = engine.route(board, constraints, config, self)
    self.emit_complete(result)
    return result


PluginBus.route_with_engine = _plugin_bus_route_with_engine  # type: ignore[attr-defined]
PluginBus.attach_registry = _plugin_bus_attach_registry  # type: ignore[attr-defined]
PluginBus.dispatch_route = _plugin_bus_dispatch_route  # type: ignore[attr-defined]
