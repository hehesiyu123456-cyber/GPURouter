"""B 阶段离线前置包 · 环境自检（只读，不修复/不联网/不提权）。

逐项检查 B1–B6 真机前置：D: 路径、插件 .eext 路径、hs/mb1 board.json、
easyeda health、pcb_autorouter.exe 路径与版本、beta 激活码、GPU/CPU/磁盘、
环境相关 pytest fixture。每项输出 ``OK`` / ``MISSING`` / ``UNKNOWN`` 与建议动作。

设计约束：

* **只读**：只做 stat / 读 JSON / 调用 ``easyeda health`` 与竞品 ``--version``
  这两个公开只读命令；不写任何文件、不创建目录、不改环境变量、不联网、不提权。
  校验“当前进程 env”只是读取快照（报告会标注），不会设置 GPUROUTER_* 变量。
* **可注入**：所有命令 / 文件系统 / 平台探测都经 :class:`Probe` 接口；真实运行
  用 :class:`RealProbe`，单测传 fake probe，**不触发任何真实外部命令**。
* **无第三方依赖**：仅标准库；可在 ASCII junction + gpu_env.bat 的 venv 下运行。

用法（Windows，ASCII junction + gpu_env.bat）：:

    cd /e/gpurouter
    export TEMP='E:\\gpurouter\\.tmp' TMP='E:\\gpurouter\\.tmp' \\
        CUPY_CACHE_DIR='E:\\gpurouter\\.cupy-cache'
    .venv/Scripts/python.exe 01-*/scripts/env_preflight.py --json
    .venv/Scripts/python.exe 01-*/scripts/env_preflight.py   # 人类可读表格

退出码：0 = 全部 OK；1 = 至少一项 MISSING；2 = 至少一项 UNKNOWN 且无 MISSING。
退出码只是概览，**真正的判据是每一项的 status / action**（见 runbook）。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

OK = "OK"
MISSING = "MISSING"
UNKNOWN = "UNKNOWN"

# --- 真机前置常量（与 manifest / tests / prep 文档保持一致）-----------------
D_HS_DUMP = r"D:\功放\.tmp\hs-pcb-dump.json"
D_MB1_BOARD = r"D:\功放\eda-work\SAC1-v9\router\board.json"
D_B7R_BOARD = r"D:\功放\.tmp\B7r.json"
# 插件 .eext 可配置：GPUROUTER_EEXT_PATH 优先，否则仓库内 dist/ 默认；
# 不再写死 D:（缺失只报告，不回退到任何绝对盘符路径）。
_EEXT_ENV = os.environ.get("GPUROUTER_EEXT_PATH", "").strip()
D_EEXT = _EEXT_ENV or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "extension", "lceda-plugin", "dist", "gpurouter-lceda-plugin.eext")
D_SECRET_LEDGER = (
    r"D:\AI\GPU启发式布线\05-内测码与商业授权_保密勿传GitHub"
    r"\内测码发放台账_首批100枚_保密.csv"
)
COMPETITOR_EXE = r"C:\Program Files\PCBAutoRouter\pcb_autorouter.exe"

# 环境相关 pytest node id 清单（用于“夹具是否就位”的语义）。
# 当前实测：其中 4 个为既有失败（B7r/beta 真机夹具缺失），`.eext` 用例在无
# 归档时带因 skip（不再是 fail）。均非 S5 回归。
FIXTURE_TESTS = (
    "tests/test_s6_sidebar_plugin.py::test_eext_archive_is_valid_and_has_required_entries",
    "tests/test_desktop_app.py::CanvasApiTests::test_06_preload_missing_board_is_rejected",
    "tests/test_ui_server.py::TestBetaGateAndWorkbench::test_02_activate_persists_key_and_route_is_accepted",
    "tests/test_ui_server.py::TestBetaGateAndWorkbench::test_03_status_done_and_ses_download_is_zero_drc",
    "tests/test_ui_server.py::TestBetaGateAndWorkbench::test_04_end_to_end_uses_the_real_36_pad_board",
)

# 本包**不设置**这些变量；只报告当前 env 快照，提醒默认值不得改动。
GUARD_ENV_KEYS = (
    "GPUROUTER_BATCH_ROUTE",
    "GPUROUTER_BACKEND",
    "GPUROUTER_CONVERGENCE_SHADOW",
    "GPUROUTER_DRC_LOCAL_SHADOW",
    "GPUROUTER_DRC_LOCAL_CLR",
    "GPUROUTER_DRC_LOCAL_CONN",
    "GPUROUTER_DRC_LOCAL_ROI",
    "GPUROUTER_DRC_LOCAL_NEVER",
    "GPUROUTER_ROI_MIN_SIDE_FACTOR",
    "GPUROUTER_ROI_MIN_OBSTACLE_COVERAGE",
    "GPUROUTER_BETA_CODE",
    "GPUROUTER_HUMAN_WIDTH",
    "GPUROUTER_HUMAN_CLEAN",
    "GPUROUTER_HUMAN_DIFF",
    "GPUROUTER_TRUE_WIDTH",
    "GPUROUTER_AUTHOR_RULES",
    "GPUROUTER_HR_ORDER",
    "GPUROUTER_HR_DIFF",
    "GPUROUTER_HR_BUNDLE",
    "GPUROUTER_V2_CORRIDOR",
    "GPUROUTER_V2_BUS_IRON",
    "GPUROUTER_V2_BGA_MICROVIA",
    "GPUROUTER_FIX_TIER_PENALTY_RESTORE",
    "GPUROUTER_RETRY_RIPPED",
    "GPUROUTER_SES_EXACT_VIA",
    "GPUROUTER_NECK_BASE_6MIL",
    "GPUROUTER_HR_TIME_BUDGET_SEC",
    # v2.2 clean-room Wave 1A / 2A / 1B (all default "0", literal "1" only)
    "GPUROUTER_V22_OCTILINEAR_SMOOTH",
    "GPUROUTER_V22_FAST_LAYER_PEN",
    "GPUROUTER_V22_LAYER_ASSIGN",
    "GPUROUTER_V22_SPAN_VIA_COST",
    "GPUROUTER_V22_PWR_VIA_DISCIPLINE",
    "GPUROUTER_V22_VIA_COLLAPSE",
    # v2.2 clean-room Wave 2 (all default "0", literal "1" only)
    "GPUROUTER_V22_FAST_POSTROUTE",
    "GPUROUTER_V22_ADAPTIVE_ROI",
    "GPUROUTER_V22_FAST_BATCH",
    # v2.2 clean-room Wave 1C (all default "0", literal "1" only)
    "GPUROUTER_V22_DIR_WAVEFRONT",
    "GPUROUTER_V22_MULTISOURCE_NET",
    # v2.2 clean-room Wave 3 (all default "0", literal "1" only)
    "GPUROUTER_V22_PRESTAGE_DEADLINE",
    # v2.2 speed (all default "0", literal "1" only)
    "GPUROUTER_V22_SPAN_ROI",
    "GPUROUTER_V22_HALO_CACHE",
)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Check:
    """One preflight verdict."""

    item: str
    status: str
    detail: str
    action: str
    evidence: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "item": self.item,
            "status": self.status,
            "detail": self.detail,
            "action": self.action,
            "evidence": self.evidence,
        }


def _verdict(item: str, ok: bool, detail: str, action: str,
             evidence: Optional[Dict[str, Any]] = None,
             unknown: bool = False) -> Check:
    return Check(item, UNKNOWN if unknown else (OK if ok else MISSING),
                 detail, action, evidence or {})


class Probe:
    """Injectable boundary for filesystem / command / platform reads.

    A test supplies a fake with the same methods; no real command is ever run.
    """

    def exists(self, path: str) -> bool:
        return os.path.exists(path)

    def is_file(self, path: str) -> bool:
        return os.path.isfile(path)

    def is_dir(self, path: str) -> bool:
        return os.path.isdir(path)

    def read_json(self, path: str) -> Any:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return json.load(fh)

    def read_text(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()

    def which(self, name: str) -> Optional[str]:
        return shutil.which(name)

    def run(self, argv: List[str], timeout: float) -> Tuple[int, str, str]:
        """Run a read-only command; return (returncode, stdout, stderr)."""
        proc = subprocess.run(argv, capture_output=True, text=True,
                              timeout=timeout, check=False)
        return proc.returncode, proc.stdout, proc.stderr

    def env(self) -> Dict[str, str]:
        return dict(os.environ)

    def platform(self) -> Dict[str, Any]:
        try:
            import shutil as _shutil
            usage = _shutil.disk_usage(os.path.abspath(os.sep))
            disk = {"total_gb": round(usage.total / (1024 ** 3), 1),
                    "free_gb": round(usage.free / (1024 ** 3), 1)}
        except Exception as exc:  # pragma: no cover - host-specific
            disk = {"error": str(exc)[:120]}
        try:
            import psutil  # type: ignore
            cpu_count: Optional[int] = psutil.cpu_count(logical=True)
            ram_gb: Optional[float] = round(psutil.virtual_memory().total / (1024 ** 3), 1)
        except Exception:
            cpu_count, ram_gb = os.cpu_count(), None
        return {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "cpu_logical": cpu_count,
            "ram_gb": ram_gb,
            "disk": disk,
        }

    def cuda_devices(self) -> Optional[List[Dict[str, Any]]]:
        """Query NVIDIA GPU via ``nvidia-smi`` when available; never installs it."""
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        try:
            rc, out, err = self.run(
                [exe, "--query-gpu=index,name,memory.total,memory.free,driver_version",
                 "--format=csv,noheader,nounits"], timeout=15.0)
        except Exception:
            return None
        if rc != 0:
            return None
        gpus: List[Dict[str, Any]] = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append({"index": parts[0], "name": parts[1],
                             "memory_total_mib": parts[2],
                             "memory_free_mib": parts[3],
                             "driver": parts[4]})
        return gpus


# ---------------------------------------------------------------------------
# individual checks (pure; operate only through Probe)
# ---------------------------------------------------------------------------
def check_d_drive(pr: Probe) -> Check:
    """D:-drive real-machine fixtures only.

    The ``.eext`` plugin archive is **not** a D: fixture any more: it resolves
    from ``GPUROUTER_EEXT_PATH`` or the in-repo ``dist/`` default, so it is
    reported by :func:`check_eext_artifact` and never drags this check down.
    """
    root_exists = pr.exists("D:\\")
    paths = {name: pr.exists(path) for name, path in (
        ("hs_dump", D_HS_DUMP), ("mb1_board", D_MB1_BOARD),
        ("b7r_board", D_B7R_BOARD),
        ("secret_ledger", D_SECRET_LEDGER))}
    detail = "D: root %s; real-machine fixture paths: %s" % (
        "present" if root_exists else "absent",
        ", ".join("%s=%s" % (k, "present" if v else "absent")
                  for k, v in paths.items()))
    return _verdict(
        "D: 盘与真机路径", root_exists, detail,
        "在公司/家里电脑上挂好 D:，确认功放/eda-work/内测码台账路径；"
        "本机缺失属已知 blocker，非代码回归。插件 .eext 路径见"
        "“插件 .eext 路径”项，不受 D: 盘影响。",
        {"root": root_exists, "paths": paths})


def check_eext_artifact(pr: Probe) -> Check:
    """Report the resolved plugin ``.eext`` path, independent of ``D:\\``.

    A repo-relative path (env override or ``dist/`` default) is usable even
    when ``D:\\`` is absent, so a missing D: never makes this MISSING for the
    wrong reason.
    """
    eext_path, eext_source = _resolve_eext(pr)
    present = pr.is_file(eext_path)
    return _verdict(
        "插件 .eext 路径", present,
        ".eext %s（来源=%s）：%s" % (
            "present" if present else "absent", eext_source, eext_path),
        "在带 LCEDA 工具链的机器上用 python extension/lceda-plugin/build.py "
        "生成 .eext，或设 GPUROUTER_EEXT_PATH 指向已存在的归档；"
        "默认落仓库 extension/lceda-plugin/dist，不回退 D:。",
        {"path": eext_path, "source": eext_source, "present": present})


def check_hs_copper(pr: Probe, repo_root: Optional[str] = None) -> Check:
    root = repo_root or _REPO_ROOT
    path = os.path.join(root, "benchmarks", "data", "hs_huangshan_4L_board.json")
    if not pr.is_file(path):
        return _verdict(
            "hs board.json 含 copper 段", False,
            "benchmarks/data/hs_huangshan_4L_board.json 不存在（manifest=unavailable）",
            "在真机 EDA 上运行 easyeda pcb dump --include-copper "
            "--out benchmarks/data/hs_huangshan_4L_board.json --project <黄山派工作副本>，"
            "再校验 copper.lines/copper.vias/pour_nets/manual_via。",
            {"path": path, "found": False})
    try:
        doc = pr.read_json(path)
    except Exception as exc:
        return _verdict("hs board.json 含 copper 段", False,
                        "JSON 读取失败: %s" % str(exc)[:120],
                        "重新执行 --include-copper 采集，确保输出是合法 JSON。",
                        {"path": path, "error": str(exc)[:120]}, unknown=True)
    copper = doc.get("copper") if isinstance(doc, dict) else None
    lines_ok = isinstance(copper, dict) and bool(copper.get("lines"))
    vias_ok = isinstance(copper, dict) and bool(copper.get("vias"))
    pour_ok = bool(doc.get("pour_nets")) if isinstance(doc, dict) else False
    manual_via = doc.get("manual_via", 0) if isinstance(doc, dict) else 0
    detail_bits = {
        "copper_section": isinstance(copper, dict),
        "copper_lines_nonempty": bool(lines_ok),
        "copper_vias_nonempty": bool(vias_ok),
        "pour_nets_nonempty": bool(pour_ok),
        "manual_via": manual_via,
    }
    ok = all((isinstance(copper, dict), lines_ok, vias_ok, pour_ok)) and bool(manual_via)
    return _verdict(
        "hs board.json 含 copper 段", ok,
        "; ".join("%s=%s" % (k, v) for k, v in detail_bits.items()),
        "重采核对四项：copper 对象 + lines/vias 非空 + pour_nets 非空 + manual_via>0；"
        "旧 D: dump 无 copper 段，禁止参与对外报告。",
        {"path": path, **detail_bits})


def check_mb1_board(pr: Probe, repo_root: Optional[str] = None) -> Check:
    root = repo_root or _REPO_ROOT
    path = os.path.join(root, "benchmarks", "data", "mb1_6L_board.json")
    if not pr.is_file(path):
        return _verdict(
            "mb1 board.json 落盘", False,
            "benchmarks/data/mb1_6L_board.json 不存在；源 D:\\功放\\eda-work\\SAC1-v9\\router\\board.json %s"
            % ("存在" if pr.is_file(D_MB1_BOARD) else "不存在"),
            "从 D: 复制 board.json 到 benchmarks/data/mb1_6L_board.json，"
            "登记 sha256/mtime/来源并把 manifest 状态改为 available。",
            {"path": path, "source": D_MB1_BOARD, "found": False})
    try:
        doc = pr.read_json(path)
        valid = isinstance(doc, dict) and bool(doc)
    except Exception as exc:
        valid = False
        return _verdict("mb1 board.json 落盘", False,
                        "JSON 读取失败: %s" % str(exc)[:120],
                        "重新落盘并校验 JSON 合法、登记哈希。",
                        {"path": path, "error": str(exc)[:120]}, unknown=True)
    return _verdict(
        "mb1 board.json 落盘", valid,
        "仓库内 board.json 存在且 JSON %s" % ("合法" if valid else "非法"),
        "登记 sha256/mtime/来源，更新 input_manifest.json 状态为 available。",
        {"path": path, "valid_json": valid})


def check_easyeda_health(pr: Probe) -> Check:
    exe = pr.which("easyeda")
    if not exe:
        return _verdict(
            "easyeda health", False, "PATH 上未找到 easyeda CLI",
            "安装 easyeda-agent 并确保 easyeda 在 PATH；启动嘉立创 EDA Pro + connector daemon。",
            {"cli": None})
    try:
        rc, out, err = pr.run(["easyeda", "health"], timeout=25.0)
    except Exception as exc:
        return _verdict("easyeda health", False,
                        "命令执行失败: %s" % str(exc)[:120],
                        "检查 EDA daemon 是否启动；超时不要在后台循环重试，切前台后只重试一次。",
                        {"cli": exe, "error": str(exc)[:120]}, unknown=True)
    text = (out or "") + "\n" + (err or "")
    low = text.lower()
    if rc != 0 or "not_found" in low or "daemon_not_found" in low:
        return _verdict(
            "easyeda health", False,
            "status=not_found 或 rc=%d（EDA daemon 未就绪）" % rc,
            "启动嘉立创 EDA Pro + connector（60832–60841 端口）、打开工作副本 PCB 并置前台；"
            "确认 easyeda health 返回 status=found 后再做 B1 采集/DRC。",
            {"cli": exe, "returncode": rc, "stdout_tail": out[-400:], "stderr_tail": err[-400:]})
    status = "found" if "found" in low else "unknown"
    return _verdict(
        "easyeda health", status == "found",
        "status=%s（rc=%d）；前台 PCB 文档需人工确认" % (status, rc),
        "核对 windows 中存在前台 PCB 文档且 --project 可解析；DRC 前不要有其他窗口抢占前台。",
        {"cli": exe, "returncode": rc, "status": status,
         "stdout_tail": out[-400:]},
        unknown=(status == "unknown"))


def check_competitor(pr: Probe) -> Check:
    exe = COMPETITOR_EXE
    if not pr.is_file(exe):
        found = pr.which("pcb_autorouter.exe")
        return _verdict(
            "pcb_autorouter.exe 路径与版本", False,
            "历史路径 %s 不存在；PATH %s" % (exe, found or "未找到"),
            "安装正版 PCB Auto Router；仅从公开 CLI --help/--version 读版本与参数，"
            "历史 v1.4807 只作线索、不可写入正式报告。",
            {"path": exe, "path_exists": False, "path_lookup": found})
    try:
        rc, out, err = pr.run([exe, "--version"], timeout=20.0)
    except Exception as exc:
        return _verdict("pcb_autorouter.exe 路径与版本", False,
                        "--version 执行失败: %s" % str(exc)[:120],
                        "用 --help 公开参数表记录版本；若都不支持写“未取到”，不得臆造。",
                        {"path": exe, "error": str(exc)[:120]}, unknown=True)
    combined = (out or "") + "\n" + (err or "")
    match = re.search(r"v?\d+\.\d+(?:\.\d+)?", combined)
    version = match.group(0) if match else None
    return _verdict(
        "pcb_autorouter.exe 路径与版本", version is not None,
        "exe 存在；--version 输出 %s" % (combined.strip()[:120] or "<empty>"),
        "记录版本字符串与公开参数表；M3/M4/主板1 需 Pro 授权，免费档额度不够。",
        {"path": exe, "path_exists": True, "version": version, "returncode": rc},
        unknown=(version is None))


def check_beta_activation(pr: Probe) -> Check:
    env = pr.env()
    env_code = (env.get("GPUROUTER_BETA_CODE") or "").strip()
    key_file = os.path.join(os.path.expanduser("~"), ".gpurouter", "beta_license.key")
    has_key = pr.is_file(key_file)
    active = bool(env_code) or has_key
    # 不读明文码内容、不打印码；只报告“是否存在/来源”。
    source = "GPUROUTER_BETA_CODE" if env_code else ("saved key file" if has_key else None)
    return _verdict(
        "beta 激活码状态", active,
        "active=%s；来源=%s；key_file=%s（仅检查存在性，不读取/泄露明文码）"
        % (active, source or "none", "present" if has_key else "absent"),
        "用 python -m gpurouter.cli activate <正式码> 保存到 ~/.gpurouter/beta_license.key；"
        "A/B 不用 --dev-mode；正式码有效性以 verify_beta_code 为准（本脚本不校验码本身）。",
        {"env_var_set": bool(env_code), "key_file_exists": has_key, "source": source})


def check_resources(pr: Probe) -> Check:
    info = pr.platform()
    gpus = pr.cuda_devices()
    disk = info.get("disk") or {}
    free_gb = disk.get("free_gb") if isinstance(disk, dict) else None
    disk_ok = not isinstance(free_gb, (int, float)) or free_gb >= 5.0
    gpu_ok = bool(gpus)
    detail = "CPU=%s logical; RAM=%s GB; GPU=%s; disk_free=%s GB" % (
        info.get("cpu_logical"), info.get("ram_gb"),
        [g.get("name") for g in gpus] if gpus is not None else "nvidia-smi 不可用(CPU-only?)",
        free_gb)
    # GPU 在 CPU-only 机器上属于“环境事实”，不误报为 MISSING：标记 UNKNOWN 让 runbook 决定。
    status = OK if (gpu_ok and disk_ok) else (MISSING if not disk_ok else UNKNOWN)
    action = ("磁盘空间 <5GB，清理后再跑长评测。" if not disk_ok else
              "GPU 未检出：B2 全板回归需真机 GPU 预算窗口；CPU-only 仅适合离线单测。")
    return Check("GPU/CPU/磁盘", status, detail, action,
                 {"platform": info, "gpus": gpus})


def _resolve_eext(pr: Probe) -> Tuple[str, str]:
    """Resolve the .eext fixture path (env first, else repo default)."""
    env_path = (pr.env().get("GPUROUTER_EEXT_PATH") or "").strip()
    if env_path:
        return env_path, "GPUROUTER_EEXT_PATH"
    return D_EEXT, "repo default extension/lceda-plugin/dist"


def check_fixtures(pr: Probe) -> Check:
    """Check the environment-dependent pytest fixtures (no test execution)."""
    board = pr.is_file(D_B7R_BOARD)
    eext_path, eext_source = _resolve_eext(pr)
    eext = pr.is_file(eext_path)
    ledger = pr.is_file(D_SECRET_LEDGER)
    detail_bits = {
        "B7r.json": board,
        "plugin.eext": eext,
        "secret_ledger": ledger,
    }
    ok = board and eext
    return _verdict(
        "环境相关 pytest fixture（4 既有失败 + .eext skip）", ok,
        "; ".join("%s=%s" % (k, "present" if v else "absent")
                  for k, v in detail_bits.items()),
        "补齐 D:\\临时\\.tmp\\B7r.json、.eext 归档；保密台账仅用于测试内测码校验，"
        "缺失时相关测试 skip（非 S5 回归）；恢复后复跑全量 pytest。"
        "插件 .eext 路径可用 GPUROUTER_EEXT_PATH 覆盖，默认取仓库 "
        "extension/lceda-plugin/dist（不存在时明确 MISSING，不回退 D:）。",
        {"paths": {k: v for k, v in detail_bits.items()},
         "eext_path": eext_path, "eext_source": eext_source,
         "tests": list(FIXTURE_TESTS),
         "note": "只检查夹具路径，不执行 pytest；test_02/03/04 依赖 B7r 与激活码。"})


def check_guard_defaults(pr: Probe) -> Check:
    """Report-only snapshot of gates this package must never change."""
    env = pr.env()
    snapshot = {k: env.get(k) for k in GUARD_ENV_KEYS}
    batch = snapshot.get("GPUROUTER_BATCH_ROUTE")
    new_env_keys = [k for k in GUARD_ENV_KEYS
                    if k.startswith("GPUROUTER_DRC_LOCAL") or k == "GPUROUTER_CONVERGENCE_SHADOW"]
    any_new_on = any((snapshot.get(k) or "").strip() == "1" for k in new_env_keys)
    ok = (batch in (None, "0")) and not any_new_on
    return _verdict(
        "三道锁/默认 0/新 env 默认 OFF（只读快照）", ok,
        "GPUROUTER_BATCH_ROUTE=%s；新 env 有置 1: %s" % (batch or "<unset>", any_new_on),
        "本包不设置任何 GPUROUTER_* 变量；源码默认 batch=0、各新 env=OFF 不变；"
        "如现场为 1 请先确认是否有授权的临时实验，不要因本 runbook 改动默认值。",
        {"env_snapshot": snapshot})


class RealProbe(Probe):
    """Production probe: real filesystem / commands (still read-only)."""

    def __init__(self, repo_root: Optional[str] = None) -> None:
        self.repo_root = repo_root or _REPO_ROOT


def run_checks(pr: Optional[Probe] = None) -> List[Check]:
    """Run all preflight checks through ``pr`` (default :class:`RealProbe`).

    A test passes a fake probe; ``--repo-root`` is carried on the probe so
    checks can resolve paths without reaching for globals.
    """
    probe = pr or RealProbe()
    root = getattr(probe, "repo_root", None)
    return [
        check_d_drive(probe),
        check_eext_artifact(probe),
        check_hs_copper(probe, root),
        check_mb1_board(probe, root),
        check_easyeda_health(probe),
        check_competitor(probe),
        check_beta_activation(probe),
        check_resources(probe),
        check_fixtures(probe),
        check_guard_defaults(probe),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="B 阶段真机前置环境自检（只读）")
    parser.add_argument("--json", action="store_true", help="输出 JSON 而非表格")
    parser.add_argument("--repo-root", default=None,
                        help="仓库根（默认自动定位）；单测可传临时目录")
    args = parser.parse_args(argv)

    # 无显式 probe 时构造 RealProbe；单测可 monkeypatch run_checks 以完全避开真实命令。
    checks = run_checks(RealProbe(args.repo_root))
    payload = {
        "title": "B 阶段离线前置自检（只读；不修复/不联网/不提权）",
        "checks": [c.as_dict() for c in checks],
        "summary": {s: sum(1 for c in checks if c.status == s)
                    for s in (OK, MISSING, UNKNOWN)},
    }
    if args.json:
        # Windows 控制台默认 GBK；重定向到文件时强制 UTF-8，保证 --json 可直接解析。
        try:
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(payload["title"])
        for c in checks:
            print("[%-7s] %s\n         detail: %s\n         action: %s"
                  % (c.status, c.item, c.detail, c.action))
        s = payload["summary"]
        print("SUMMARY: OK=%d MISSING=%d UNKNOWN=%d"
              % (s[OK], s[MISSING], s[UNKNOWN]))
    if payload["summary"][MISSING]:
        return 1
    if payload["summary"][UNKNOWN]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
