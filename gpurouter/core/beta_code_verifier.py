"""
Beta Invite Code Cryptographic Verifier for GitHub Public Beta Distribution.

Security Design:
- Plaintext invite codes (`GPUR-XXXX-XXXX-XXXX`, 60-bit entropy) NEVER ship in public code or GitHub Releases.
- Only salted SHA-256 digests (`beta_hashes.json`) ship with the client.
- Implements `LicensePolicy` from `gpurouter.core.license_guard` so CLI, GUI, and plugins share one gate.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Tuple

from .ir import BoardIR
from .license_guard import LicenseError, LicensePolicy, TierCapabilities

DEFAULT_SALT = "gpurouter-beta-v1-2026"
DEFAULT_HASH_FILE = Path(__file__).with_name("beta_hashes.json")
USER_KEY_FILE = Path.home() / ".gpurouter" / "beta_license.key"


def normalize_beta_code(raw: str) -> str:
    """Strip spaces/dashes and uppercase; e.g. 'gpur-7k4m-9p2x-w8qn' -> 'GPUR7K4M9P2XW8QN'."""
    cleaned = "".join(ch for ch in (raw or "").strip().upper() if ch.isalnum())
    return cleaned


def hash_beta_code(raw_code: str, salt: str = DEFAULT_SALT) -> str:
    norm = normalize_beta_code(raw_code)
    payload = f"{salt}:{norm}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_beta_code(
    raw_code: str,
    hash_db_path: Optional[Path] = None,
) -> Tuple[bool, str, dict]:
    """
    Verify a beta invite code offline against `beta_hashes.json`.
    Returns `(ok, message, metadata)`.
    """
    db_path = Path(hash_db_path) if hash_db_path else DEFAULT_HASH_FILE
    if not db_path.exists():
        return False, f"未找到内测校验库文件: {db_path}", {}

    data = json.loads(db_path.read_text(encoding="utf-8"))
    salt = data.get("salt", DEFAULT_SALT)
    expires_utc = data.get("expires_utc", "")
    if expires_utc:
        exp_dt = dt.datetime.fromisoformat(expires_utc.replace("Z", "+00:00"))
        now_dt = dt.datetime.now(dt.timezone.utc)
        if now_dt > exp_dt:
            return False, f"该批次内测码已于 {expires_utc} 到期，请联系作者获取新版。", data

    norm = normalize_beta_code(raw_code)
    if len(norm) != 16 or not norm.startswith("GPUR"):
        return False, "内测码格式无效（标准格式：GPUR-XXXX-XXXX-XXXX）。", {}

    digest = hash_beta_code(norm, salt=salt)
    valid_set = set(data.get("sha256_hashes", []))
    if digest not in valid_set:
        return False, "内测码无效或未授权，请核对输入是否有误。", {}

    meta = {
        "tier": data.get("tier", "beta_pro"),
        "max_layers": int(data.get("max_layers", 16)),
        "expires_utc": expires_utc,
        "hash_prefix": digest[:8],
    }
    return True, f"内测码验证通过！当前权限：{meta['tier']}（最高支持 {meta['max_layers']} 层板）", meta


def save_activated_code(raw_code: str, key_file: Optional[Path] = None) -> Path:
    target = Path(key_file) if key_file else USER_KEY_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(raw_code.strip().upper() + "\n", encoding="utf-8")
    return target


def load_saved_code(key_file: Optional[Path] = None) -> str:
    env_code = os.environ.get("GPUROUTER_BETA_CODE", "").strip()
    if env_code:
        return env_code
    target = Path(key_file) if key_file else USER_KEY_FILE
    if target.exists():
        return target.read_text(encoding="utf-8").strip()
    return ""


class BetaCodeLicensePolicy:
    """Enforces valid GitHub Beta Invite Code (`LicensePolicy` protocol) before GPU routing."""

    def __init__(
        self,
        beta_code: Optional[str] = None,
        hash_db_path: Optional[Path] = None,
    ) -> None:
        self._raw_code = beta_code if beta_code is not None else load_saved_code()
        self._hash_db_path = hash_db_path
        self._caps = TierCapabilities(
            tier_name="beta-pro",
            max_layers=16,
            max_nets=100_000,
            max_pads=200_000,
            max_board_mm=1000.0,
            allow_multi_width=True,
            allow_diff_pair=True,
            allow_spice_loop=True,
        )

    def capabilities(self) -> TierCapabilities:
        return self._caps

    def authorize_board(self, board: BoardIR) -> None:
        ok, msg, meta = verify_beta_code(self._raw_code, self._hash_db_path)
        if not ok:
            raise LicenseError(f"[GitHub Beta 授权拦截] {msg}")
        max_layers = meta.get("max_layers", self._caps.max_layers)
        if board.num_layers > max_layers:
            raise LicenseError(
                f"[GitHub Beta] 当前内测档位最多支持 {max_layers} 层板，当前板为 {board.num_layers} 层。"
            )

    def heartbeat_or_abort(self) -> None:
        ok, msg, _ = verify_beta_code(self._raw_code, self._hash_db_path)
        if not ok:
            raise LicenseError(f"[GitHub Beta 会话中断] {msg}")
