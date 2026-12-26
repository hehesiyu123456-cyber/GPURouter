"""Electrical & IPC-2152 rule helpers for GPURouter."""
from .ipc_width import (
    CLASS_PRIORITY,
    IMPEDANCE_TABLE,
    classify_net_role,
    compute_electrical_rules,
    ipc2152_width_mil,
    recommended_impedance_rules,
)

__all__ = [
    "CLASS_PRIORITY",
    "IMPEDANCE_TABLE",
    "classify_net_role",
    "compute_electrical_rules",
    "ipc2152_width_mil",
    "recommended_impedance_rules",
]
