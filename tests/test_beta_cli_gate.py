"""CLI beta gate tests (no plaintext code committed).

Since 2026-12-18 the CLI gate follows the local service: OFF by default,
enabled only by ``--require-beta-code`` or ``GPUROUTER_REQUIRE_BETA_CODE=1``.
``--dev-mode`` remains an unconditional no-gate escape hatch.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import gpurouter.cli as cli  # noqa: E402
from gpurouter.cli import build_parser, main  # noqa: E402
from gpurouter.core.beta_code_verifier import (  # noqa: E402
    BetaCodeLicensePolicy, hash_beta_code, normalize_beta_code, verify_beta_code,
)
from gpurouter.core.license_guard import DevUnrestrictedPolicy, LicenseError  # noqa: E402

SECRET_LEDGER = Path(
    r"D:/AI/GPU启发式布线/05-内测码与商业授权_保密勿传GitHub/内测码发放台账_首批100枚_保密.csv"
)
FAKE = "GPUR-0000-0000-0000"


def _captured_policy(argv, env=None):
    """Run `cmd_route` with the engine stubbed and return its license policy.

    No board file is loaded and no routing / GPU work happens: the fake engine
    only needs to accept a `license_policy` kwarg and expose `bus.load_board` so
    `cmd_route` can reach the policy-construction point, then we short-circuit.
    """
    old = {}
    env = env or {}
    for key, value in env.items():
        old[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    captured = {}

    class _StopBeforeRouting(Exception):
        pass

    class _FakeBus:
        def load_board(self, _path):
            raise _StopBeforeRouting

    bus = _FakeBus()

    def _fake_engine(**kwargs):
        captured["policy"] = kwargs.get("license_policy")
        return mock.Mock(bus=bus)

    try:
        with mock.patch.object(cli, "RoutingEngine", side_effect=_fake_engine), \
             mock.patch.object(cli, "create_default_bus", return_value=bus), \
             mock.patch.object(cli, "reset_progress", return_value=mock.Mock()):
            args = build_parser().parse_args(argv)
            with pytest.raises(_StopBeforeRouting):
                cli.cmd_route(args)
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return captured["policy"]


def test_fake_code_is_rejected_by_cli(capsys) -> None:
    args = build_parser().parse_args(["activate", FAKE])
    assert args.code == FAKE
    assert main(["activate", FAKE]) == 2
    assert "无效" in capsys.readouterr().out


def test_route_default_is_not_gated() -> None:
    """Default (no switches, no saved code): DevUnrestrictedPolicy, no gate."""
    policy = _captured_policy(
        ["--beta-code", FAKE, "route", "-i", "does-not-exist.json", "-o", "out.ses"],
        env={"GPUROUTER_REQUIRE_BETA_CODE": None, "GPUROUTER_BETA_CODE": None},
    )
    assert isinstance(policy, DevUnrestrictedPolicy), (
        f"默认必须不受限，实际 {type(policy).__name__}"
    )


def test_route_gate_on_via_flag_blocks_before_gpu() -> None:
    """--require-beta-code: gate on -> BetaCodeLicensePolicy even with --dev-mode off."""
    policy = _captured_policy(
        ["--require-beta-code", "--beta-code", FAKE, "route",
         "-i", "does-not-exist.json", "-o", "out.ses"],
        env={"GPUROUTER_REQUIRE_BETA_CODE": None, "GPUROUTER_BETA_CODE": None},
    )
    assert isinstance(policy, BetaCodeLicensePolicy), (
        f"门禁打开时必须是 BetaCodeLicensePolicy，实际 {type(policy).__name__}"
    )


def test_route_gate_on_via_env_blocks_before_gpu() -> None:
    """GPUROUTER_REQUIRE_BETA_CODE=1: equivalent explicit gate-on switch."""
    policy = _captured_policy(
        ["--beta-code", FAKE, "route", "-i", "does-not-exist.json", "-o", "out.ses"],
        env={"GPUROUTER_REQUIRE_BETA_CODE": "1", "GPUROUTER_BETA_CODE": None},
    )
    assert isinstance(policy, BetaCodeLicensePolicy), (
        f"环境变量开闸时必须是 BetaCodeLicensePolicy，实际 {type(policy).__name__}"
    )


def test_route_dev_mode_stays_unrestricted() -> None:
    """--dev-mode keeps its original behaviour: unconditional no gate."""
    policy = _captured_policy(
        ["--dev-mode", "--require-beta-code", "--beta-code", FAKE, "route",
         "-i", "does-not-exist.json", "-o", "out.ses"],
        env={"GPUROUTER_REQUIRE_BETA_CODE": None, "GPUROUTER_BETA_CODE": None},
    )
    assert isinstance(policy, DevUnrestrictedPolicy)


def test_route_without_license_is_blocked_before_gpu() -> None:
    """Gate ON + fake code -> LicenseError before any .ses is written."""
    board = r"D:\功放\.tmp\B7r.json"
    if not os.path.exists(board):
        pytest.skip("B7r board snapshot not available")
    out = Path(os.environ.get("TEMP", "/tmp")) / "gpurouter-gated-out.ses"
    out.unlink(missing_ok=True)
    with pytest.raises(LicenseError):
        main(["--require-beta-code", "--beta-code", FAKE, "route", "-i", board, "-o", str(out)])
    assert not out.exists(), "unlicensed route must never emit a .ses"


def test_real_code_verifies_against_shipped_hashes() -> None:
    if not SECRET_LEDGER.exists():
        pytest.skip("confidential ledger is not available in this environment")
    with SECRET_LEDGER.open(encoding="utf-8-sig") as fh:
        row = next(csv.DictReader(fh))
    code = row["内测码"]  # never written to a test fixture or release artefact
    ok, msg, meta = verify_beta_code(code)
    assert ok, msg
    assert meta["hash_prefix"] == hash_beta_code(code)[:8]
    assert len(normalize_beta_code(code)) == 16
    policy = BetaCodeLicensePolicy(beta_code=code)
    policy.heartbeat_or_abort()
