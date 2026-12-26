"""gpurouter — GPU-Accelerated Multi-Width PCB Autorouter Microkernel."""
__version__ = "2.1.0-beta"

from .core import BoardIR, ConstraintsSet, DevUnrestrictedPolicy, PluginBus, RouteResult
from .drc import check_board_drc
from .engine import EngineConfig, RoutingEngine, create_default_bus
from .gpu import ComputeContext, FusedWavefrontSolver, GridField
from .io import export_ses, load_dsn, load_easyeda_json, load_ses

__all__ = [
    "__version__",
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
