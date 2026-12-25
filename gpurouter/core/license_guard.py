"""Commercial License Guard Hook (`LicenseGuard`).

In internal / R&D mode (`DevUnrestrictedPolicy`), zero network calls are made
and all 32 layers, arbitrary pad counts, multi-width, and differential routing
features are unlocked offline.

For commercial distribution (`P4` plugin), a remote-verified policy implementing
`LicensePolicy` can be injected into the microkernel without touching any core
routing code, enforcing tier limits and heartbeat-on-route ("断线即停") while
strictly transmitting ONLY auth tokens (never board geometry).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .ir import BoardIR


class LicenseError(RuntimeError):
    """Raised when a board exceeds license tier or remote heartbeat fails."""


@dataclass(frozen=True)
class TierCapabilities:
    tier_name: str = "dev-unrestricted"
    max_layers: int = 32
    max_nets: int = 1_000_000
    max_pads: int = 1_000_000
    max_board_mm: float = 10_000.0
    allow_multi_width: bool = True
    allow_diff_pair: bool = True
    allow_spice_loop: bool = True


class LicensePolicy(Protocol):
    def capabilities(self) -> TierCapabilities: ...
    def authorize_board(self, board: BoardIR) -> None: ...
    def heartbeat_or_abort(self) -> None: ...


class DevUnrestrictedPolicy:
    """Default local development & self-owned mode (offline, 100% unlocked)."""

    def __init__(self) -> None:
        self._caps = TierCapabilities()

    def capabilities(self) -> TierCapabilities:
        return self._caps

    def authorize_board(self, board: BoardIR) -> None:
        if board.num_layers > self._caps.max_layers:
            raise LicenseError(f"Board has {board.num_layers} layers (max supported: {self._caps.max_layers})")

    def heartbeat_or_abort(self) -> None:
        return None


class TieredCommercialStubPolicy:
    """Reference commercial tier enforcement (Free 4-layer vs Pro 32-layer) for P4 plugin."""

    def __init__(self, tier: str = "free", session_valid: bool = True) -> None:
        self._session_valid = session_valid
        if tier == "pro":
            self._caps = TierCapabilities(tier_name="pro", max_layers=32, max_nets=100_000, max_pads=200_000)
        else:
            self._caps = TierCapabilities(
                tier_name="free",
                max_layers=4,
                max_nets=100,
                max_pads=600,
                max_board_mm=100.0,
                allow_diff_pair=False,
                allow_spice_loop=False,
            )

    def capabilities(self) -> TierCapabilities:
        return self._caps

    def authorize_board(self, board: BoardIR) -> None:
        self.heartbeat_or_abort()
        c = self._caps
        w_mm = board.width_mil * 0.0254
        h_mm = board.height_mil * 0.0254
        if board.num_layers > c.max_layers:
            raise LicenseError(f"[{c.tier_name}] Layer count {board.num_layers} exceeds limit {c.max_layers}")
        if len(board.routable_nets()) > c.max_nets:
            raise LicenseError(f"[{c.tier_name}] Net count exceeds limit {c.max_nets}")
        if len(board.pads) > c.max_pads:
            raise LicenseError(f"[{c.tier_name}] Pad count {len(board.pads)} exceeds limit {c.max_pads}")
        if max(w_mm, h_mm) > c.max_board_mm + 0.5:
            raise LicenseError(f"[{c.tier_name}] Board size {w_mm:.1f}x{h_mm:.1f}mm exceeds {c.max_board_mm}mm")

    def heartbeat_or_abort(self) -> None:
        if not self._session_valid:
            raise LicenseError("License session disconnected or invalid; routing aborted immediately.")
