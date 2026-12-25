"""离线前置自检单测（mock 文件系统/命令输出，绝不触发真实外部命令）。

Run (ASCII junction + env from gpu_env.bat)::
    cd /e/gpurouter
    export TEMP='E:\\gpurouter\\.tmp' TMP='E:\\gpurouter\\.tmp' \\
        CUPY_CACHE_DIR='E:\\gpurouter\\.cupy-cache'
    .venv/Scripts/python.exe -m pytest 01-*/tests/test_env_preflight.py -q

覆盖：
* “全部存在”输入 → 所有可离线判定的项返回 OK；
* “全缺失”输入 → 所有对应项返回 MISSING（且建议动作非空）；
* 自检过程不设置环境变量、不联网、不提权、不写文件；
* runbook 声称的 0/1/2 退出码语义。
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

# --- ASCII-junction bootstrap（与 tests/test_native_drc_refresh.py 一致）------
_PKG = None
_candidates = glob.glob("E:/gpurouter/*/gpurouter/__init__.py")
if _candidates:
    _PKG = os.path.dirname(os.path.dirname(_candidates[0]))
if not _PKG:
    _PKG = str(Path(__file__).resolve().parents[1])
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

_SCRIPTS = str(Path(_PKG) / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

spec = importlib.util.spec_from_file_location(
    "env_preflight", os.path.join(_SCRIPTS, "env_preflight.py"))
env_preflight = importlib.util.module_from_spec(spec)
# dataclasses resolve annotations through sys.modules during class creation.
sys.modules["env_preflight"] = env_preflight
assert spec.loader is not None
spec.loader.exec_module(env_preflight)

OK = env_preflight.OK
MISSING = env_preflight.MISSING
UNKNOWN = env_preflight.UNKNOWN


class FakeProbe:
    """在内存中模拟文件系统、命令输出、平台信息与环境变量。

    任何未被 fake 覆盖的外部调用都会直接 ``AssertionError``，从而保证测试
    不会意外触达真实命令 / 真实磁盘。
    """

    def __init__(self, *, all_present: bool) -> None:
        self.all_present = all_present
        self.executed: List[List[str]] = []
        self.fake_platform = {
            "system": "Windows", "machine": "AMD64", "python": "3.12.10",
            "cpu_logical": 16, "ram_gb": 64.0,
            "disk": {"total_gb": 1000.0, "free_gb": 500.0 if all_present else 1.0},
        }
        self.fake_gpus = ([{"index": "0", "name": "RTX 4080",
                            "memory_total_mib": "16376", "memory_free_mib": "16000",
                            "driver": "560.94"}] if all_present else None)

    # ---- filesystem -------------------------------------------------------
    def exists(self, path: str) -> bool:
        if path == "D:\\":
            return self.all_present
        return self.all_present

    def is_file(self, path: str) -> bool:
        return self.all_present

    def is_dir(self, path: str) -> bool:
        return self.all_present

    def read_json(self, path: str) -> Any:
        if not self.all_present:
            raise FileNotFoundError(path)
        if "hs_huangshan" in path:
            return {
                "copper": {"lines": [1, 2], "vias": [1]},
                "pour_nets": ["GND"], "manual_via": 3,
            }
        if "mb1_6L" in path:
            return {"name": "mb1", "nets": [1, 2]}
        raise AssertionError("unexpected json path: %s" % path)

    def read_text(self, path: str) -> str:
        raise AssertionError("env_preflight must not read arbitrary text: %s" % path)

    # ---- commands ---------------------------------------------------------
    def which(self, name: str) -> Optional[str]:
        if not self.all_present:
            return None
        return "C:\\fake\\%s.exe" % name

    def run(self, argv: List[str], timeout: float) -> Tuple[int, str, str]:
        self.executed.append(list(argv))
        if not self.all_present:
            return 1, "", "not found"
        if argv[:2] == ["easyeda", "health"]:
            return 0, '{"status":"found","windows":[]}', ""
        if "--version" in argv:
            return 0, "PCB Auto Router v1.4807", ""
        raise AssertionError("unexpected command: %r" % argv)

    # ---- environment / platform ------------------------------------------
    def env(self) -> Dict[str, str]:
        if not self.all_present:
            return {}
        # 假码仅占位；自检脚本从不读取/打印明文，只记录来源。
        return {"GPUROUTER_BATCH_ROUTE": "0",
                "GPUROUTER_BETA_CODE": "GPUR-FAKE-FAKE-FAKE"}

    def platform(self) -> Dict[str, Any]:
        return dict(self.fake_platform)

    def cuda_devices(self) -> Optional[List[Dict[str, Any]]]:
        return self.fake_gpus


# ---------------------------------------------------------------------------
# 1. all present -> OK
# ---------------------------------------------------------------------------
def test_all_present_returns_ok_for_offline_verdicts() -> None:
    checks = env_preflight.run_checks(FakeProbe(all_present=True))
    by_item = {c.item: c for c in checks}
    assert by_item["D: 盘与真机路径"].status == OK
    assert by_item["插件 .eext 路径"].status == OK
    assert by_item["hs board.json 含 copper 段"].status == OK
    assert by_item["mb1 board.json 落盘"].status == OK
    assert by_item["easyeda health"].status == OK
    assert by_item["pcb_autorouter.exe 路径与版本"].status == OK
    assert by_item["beta 激活码状态"].status == OK
    assert by_item["GPU/CPU/磁盘"].status == OK
    assert by_item["环境相关 pytest fixture（4 既有失败 + .eext skip）"].status == OK
    assert by_item["三道锁/默认 0/新 env 默认 OFF（只读快照）"].status == OK
    assert all(c.action for c in checks), "every check must carry a suggested action"


def test_all_present_detects_version_and_does_not_include_code_secret() -> None:
    probe = FakeProbe(all_present=True)
    checks = env_preflight.run_checks(probe)
    competitor = next(c for c in checks if "pcb_autorouter" in c.item)
    assert competitor.evidence["version"] == "v1.4807"
    assert probe.executed == [["easyeda", "health"],
                              [env_preflight.COMPETITOR_EXE, "--version"]]
    beta = next(c for c in checks if "beta" in c.item)
    # 只记录来源名，绝不把明文码写入 evidence / detail / action。
    assert "GPUR-FAKE-FAKE-FAKE" not in json.dumps(beta.as_dict())
    assert beta.evidence["source"] == "GPUROUTER_BETA_CODE"


# ---------------------------------------------------------------------------
# 2. all missing -> MISSING
# ---------------------------------------------------------------------------
def test_all_missing_returns_missing_with_actions() -> None:
    checks = env_preflight.run_checks(FakeProbe(all_present=False))
    by_item = {c.item: c for c in checks}
    assert by_item["D: 盘与真机路径"].status == MISSING
    assert by_item["插件 .eext 路径"].status == MISSING
    assert by_item["hs board.json 含 copper 段"].status == MISSING
    assert by_item["mb1 board.json 落盘"].status == MISSING
    assert by_item["easyeda health"].status == MISSING
    assert by_item["pcb_autorouter.exe 路径与版本"].status == MISSING
    assert by_item["beta 激活码状态"].status == MISSING
    assert by_item["GPU/CPU/磁盘"].status == MISSING  # free_gb=1.0 < 5GB
    assert by_item["环境相关 pytest fixture（4 既有失败 + .eext skip）"].status == MISSING
    assert by_item["三道锁/默认 0/新 env 默认 OFF（只读快照）"].status == OK
    assert all(c.action for c in checks)


def test_all_missing_hs_reports_missing_json_path() -> None:
    checks = env_preflight.run_checks(FakeProbe(all_present=False))
    hs = next(c for c in checks if "hs board" in c.item)
    assert hs.status == MISSING
    assert "--include-copper" in hs.action
    assert hs.evidence["found"] is False


class SelectiveProbe(FakeProbe):
    """If the D: drive is absent but the repo-relative eext exists.

    Mirrors the real host: no ``D:\\`` at all, while the repository copy of
    the plugin archive (or its dist default) is present.
    """

    def __init__(self, *, d_drive: bool, eext_file: str) -> None:
        super().__init__(all_present=True)
        self.d_drive = d_drive
        self.eext_file = eext_file

    def exists(self, path: str) -> bool:
        if path == "D:\\":
            return self.d_drive
        return False

    def is_file(self, path: str) -> bool:
        if path == self.eext_file:
            return True
        return False

    def is_dir(self, path: str) -> bool:
        return False


def test_eext_check_is_independent_of_d_drive(monkeypatch: pytest.MonkeyPatch) -> None:
    """A repo-relative eext must be OK even when D: is MISSING."""
    eext = r"E:\gpurouter\01-核心引擎源码_gpurouter\extension\lceda-plugin\dist\x.eext"
    monkeypatch.setattr(env_preflight, "D_EEXT", eext)
    probe = SelectiveProbe(d_drive=False, eext_file=eext)
    checks = env_preflight.run_checks(probe)
    by_item = {c.item: c for c in checks}

    assert by_item["插件 .eext 路径"].status == OK
    assert by_item["插件 .eext 路径"].evidence["present"] is True
    # D: is still MISSING for its own (real-machine) reasons...
    assert by_item["D: 盘与真机路径"].status == MISSING
    # ...but the eext is no longer counted inside the D: check.
    assert "eext" not in by_item["D: 盘与真机路径"].evidence["paths"]
    assert by_item["D: 盘与真机路径"].evidence["root"] is False


def test_eext_check_reports_missing_archive_without_d_drive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing repo-relative eext is MISSING on its own, not because of D:."""
    eext = r"E:\gpurouter\01-核心引擎源码_gpurouter\extension\lceda-plugin\dist\gone.eext"
    monkeypatch.setattr(env_preflight, "D_EEXT", eext)
    probe = SelectiveProbe(d_drive=False, eext_file=r"Z:\never")
    checks = env_preflight.run_checks(probe)
    item = next(c for c in checks if c.item == "插件 .eext 路径")
    assert item.status == MISSING
    assert item.evidence["present"] is False
    assert item.evidence["path"] == eext
    assert "GPUROUTER_EEXT_PATH" in item.action


def test_eext_check_honours_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPUROUTER_EEXT_PATH is reported as the env source."""
    custom = r"E:\scratch\custom.eext"
    probe = SelectiveProbe(d_drive=False, eext_file=custom)
    probe.env = lambda: {"GPUROUTER_EEXT_PATH": custom}  # type: ignore[method-assign]
    item = env_preflight.check_eext_artifact(probe)
    assert item.status == OK
    assert item.evidence["source"] == "GPUROUTER_EEXT_PATH"
    assert item.evidence["path"] == custom


def test_hs_present_but_missing_copper_is_missing() -> None:
    """A copper-less dump is the known bad hs snapshot: must be MISSING."""
    probe = FakeProbe(all_present=True)
    original = probe.read_json

    def copperless(path: str) -> Any:
        if "hs_huangshan" in path:
            return {"pour_nets": [], "manual_via": 0}
        return original(path)

    probe.read_json = copperless  # type: ignore[method-assign]
    hs = env_preflight.check_hs_copper(probe)
    assert hs.status == MISSING
    assert hs.evidence["copper_section"] is False


def test_easyeda_health_not_found_is_missing() -> None:
    probe = FakeProbe(all_present=True)

    def not_found(argv: List[str], timeout: float) -> Tuple[int, str, str]:
        probe.executed.append(list(argv))
        return 1, "", "status=not_found"

    probe.run = not_found  # type: ignore[method-assign]
    health = env_preflight.check_easyeda_health(probe)
    assert health.status == MISSING
    assert health.evidence["returncode"] == 1
    assert "easyeda health" in health.action


# ---------------------------------------------------------------------------
# 3. main() --json uses the injected checks and exit-code semantics
# ---------------------------------------------------------------------------
def test_main_json_shape_and_exit_codes(monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    """Patch run_checks so main never constructs a RealProbe (no real commands)."""
    def fake_checks(pr: Any = None) -> List[env_preflight.Check]:
        return [
            env_preflight.Check("a", OK, "ok", "keep"),
            env_preflight.Check("b", MISSING, "gone", "install"),
        ]

    monkeypatch.setattr(env_preflight, "run_checks", fake_checks)
    rc = env_preflight.main(["--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"] == {"OK": 1, "MISSING": 1, "UNKNOWN": 0}
    assert payload["checks"][1]["action"] == "install"


def test_main_text_renders_status_and_action(monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(
        env_preflight, "run_checks",
        lambda pr=None: [env_preflight.Check("x", UNKNOWN, "?", "ask operator")])
    assert env_preflight.main([]) == 2
    out = capsys.readouterr().out
    assert "[UNKNOWN]" in out and "ask operator" in out and "SUMMARY" in out
