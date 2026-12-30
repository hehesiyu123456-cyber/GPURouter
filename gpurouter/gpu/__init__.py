from .context import HAS_CUPY, ComputeContext, HardwareSnapshot
from .grid_field import GridField

# `gpurouter/gpu/kernels.py` (closed CUDA kernel source) is an optional
# attachment excluded from the public checkout.  When it is absent the CPU
# paths of ComputeContext / GridField keep working: HAS_GPU_KERNELS reports
# the availability, INF_COST keeps a legal sentinel value for pure-CPU
# fallbacks and FusedWavefrontSolver degrades to None.  With the official
# distribution installed the import below is unchanged and the flag is True.
try:
    from .kernels import INF_COST, FusedWavefrontSolver
    HAS_GPU_KERNELS = True
except ImportError:  # pure open-source checkout: no gpurouter/gpu/kernels.py
    HAS_GPU_KERNELS = False
    INF_COST = 1e30
    FusedWavefrontSolver = None

__all__ = [
    "HAS_CUPY",
    "HAS_GPU_KERNELS",
    "ComputeContext",
    "HardwareSnapshot",
    "GridField",
    "FusedWavefrontSolver",
    "INF_COST",
]
