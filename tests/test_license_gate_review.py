"""Review-pack evidence: independent license-gate verification.

Synthetic BoardIR only -- no private boards, no real beta codes, no locked-file
edits.  Reuses ``hash_beta_code`` and the public ``hash_db_path`` injection so
the same offline SHA-256 gate used in production is exercised end to end.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from shapely.geometry import box

from gpurouter.core.beta_code_verifier import (
    BetaCodeLicensePolicy,
    DEFAULT_SALT,
    hash_beta_code,
)
from gpurouter.core.license_guard import (
    DevUnrestrictedPolicy,
    LicenseError,
    TieredCommercialStubPolicy,
)
from gpurouter.core.ir import BoardIR, LayerSpec, build_standard_stackup


def _board(layers: int = 2) -> BoardIR:
    # build_standard_stackup itself caps at 32; for the 33-layer dev-cap probe
    # construct a synthetic layer table directly (still no real board data).
    if layers <= 32:
        stack = build_standard_stackup(layers)
    else:
        stack = [LayerSpec(i, f"Inner{i}", 14 + i) for i in range(layers)]
    return BoardIR(
        name=f"synthetic_{layers}L",
        layers=stack,
        outline=box(0.0, 0.0, 1000.0, 1000.0),
    )


def _write_db(tmp_path: Path, *, expired: bool = False) -> Path:
    code = "GPUR-TEST-TEST-TEST"  # synthetic, never a real invite code
    data = {
        "salt": DEFAULT_SALT,
        "tier": "beta_pro",
        "max_layers": 16,
        "expires_utc": (
            (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if expired else ""
        ),
        "sha256_hashes": [hash_beta_code(code, salt=DEFAULT_SALT)],
    }
    db = tmp_path / "beta_hashes.json"
    db.write_text(json.dumps(data), encoding="utf-8")
    return db


def test_beta_policy_16_layers_passes_and_17_raises(tmp_path: Path) -> None:
    policy = BetaCodeLicensePolicy(
        beta_code="GPUR-TEST-TEST-TEST", hash_db_path=_write_db(tmp_path))
    policy.authorize_board(_board(16))          # boundary: allowed
    with pytest.raises(LicenseError):
        policy.authorize_board(_board(17))      # one over the tier -> hard stop


def test_beta_policy_expired_hash_db_raises(tmp_path: Path) -> None:
    policy = BetaCodeLicensePolicy(
        beta_code="GPUR-TEST-TEST-TEST", hash_db_path=_write_db(tmp_path, expired=True))
    with pytest.raises(LicenseError):
        policy.authorize_board(_board(2))


def test_dev_policy_32_passes_33_raises() -> None:
    policy = DevUnrestrictedPolicy()
    policy.authorize_board(_board(32))
    with pytest.raises(LicenseError):
        policy.authorize_board(_board(33))


def test_tiered_commercial_free_tier_rejects_five_layers() -> None:
    policy = TieredCommercialStubPolicy(tier="free")
    policy.authorize_board(_board(4))           # free tier boundary
    with pytest.raises(LicenseError):
        policy.authorize_board(_board(5))
