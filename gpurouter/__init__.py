"""gpurouter — GPU-Accelerated Multi-Width PCB Autorouter Microkernel."""
__version__ = "2.4.0"

from .core import BoardIR, ConstraintsSet, DevUnrestrictedPolicy, PluginBus, RouteResult
from .drc import check_board_drc

# v2.2 Plan A / r3 "open-box" runtime: the closed default engine
# (`gpurouter.engine`) and the closed CUDA kernels (`gpurouter.gpu.kernels`)
# are OPTIONAL attachments.  In a pure open-source checkout `import gpurouter`
# must succeed: HAS_PROPRIETARY_ENGINE / HAS_GPU_KERNELS report which closed
# pieces are present; the three engine contract names fall back to the open
# equivalents served by `gpurouter.core.plugin_bus` (routing dispatches to the
# bundled `engines/reference_stub` example engine — the same mechanism the
# `DefaultGPURouterEngine` adapter uses), and an import alias keeps the
# historical `from gpurouter.engine.pipeline import ...` call sites working.
# With the closed engine installed every import below is unchanged and both
# flags are True.

try:
    from .engine import EngineConfig, RoutingEngine, create_default_bus
    HAS_PROPRIETARY_ENGINE = True
except ImportError:  # pure open-source checkout: no gpurouter/engine
    HAS_PROPRIETARY_ENGINE = False
    from .core.plugin_bus import (
        install_open_engine_import_alias as _install_open_engine_import_alias,
        load_open_engine_contracts as _load_open_engine_contracts,
    )

    EngineConfig, RoutingEngine, create_default_bus = _load_open_engine_contracts()
    _install_open_engine_import_alias()

# `gpurouter/gpu/kernels.py` (closed CUDA kernel source) is likewise excluded
# from the public checkout; `ComputeContext` / `GridField` and their CPU paths
# stay fully available without it.  `INF_COST` keeps a legal sentinel value
# for pure-CPU fallbacks and `FusedWavefrontSolver` degrades to `None`.
try:
    from .gpu import ComputeContext, FusedWavefrontSolver, GridField
    from .gpu import HAS_GPU_KERNELS, INF_COST
except ImportError:  # kernels.py absent (pure open-source checkout)
    HAS_GPU_KERNELS = False
    INF_COST = 1e30
    FusedWavefrontSolver = None

from .io import export_ses, load_dsn, load_easyeda_json, load_ses

__all__ = [
    "__version__",
    "HAS_PROPRIETARY_ENGINE",
    "HAS_GPU_KERNELS",
    "BoardIR",
    "ConstraintsSet",
    "DevUnrestrictedPolicy",
    "PluginBus",
    "RouteResult",
    "check_board_drc",
    "EngineConfig",
    "RoutingEngine",
    "create_default_bus",
    "ComputeContext",
    "GridField",
    "FusedWavefrontSolver",
    "load_easyeda_json",
    "load_dsn",
    "export_ses",
    "load_ses",
]
