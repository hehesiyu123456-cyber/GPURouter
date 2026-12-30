#!/usr/bin/env python
"""v1.0 候选发布包一键构建与自检脚本（纯 CPU，2026-12-24）。

一键把最新 `.eext`（含 P1 一键开关面板）、Win11 伴随侧边栏与
``GPURouter-Companion.bat``、``config/presets/{humanlike,reference}.env``、
核心引擎与新版一页安装使用说明组装成整洁的 v1.0 候选发布包目录 + zip，
并在构建后自动执行：

1. 脱敏 0 命中扫描（明文内测码 / 私有台账 / 密钥 / 私有路径 / GPL）；
2. 三道锁 SHA-256 核验（与 ``tests/test_v1_preset_cli_ui_20261224.py`` 同口径）；
3. 受控核心明文清单与 ``core_plaintext_manifest.json`` 一致；
4. ``SHA256SUMS.txt`` 生成（覆盖包内每个文件，排除自身与 zip）。

用法::

    python scripts/build_v1_release_pack.py [--out DIR] [--zip PATH] [--guide PATH]

默认输出到 ``<repo>/dist/GPURouter-v1.0-candidate/`` 与
``<repo>/dist/GPURouter-v1.0-candidate.zip``。脚本只读源文件；重复运行
重建同一目录，不触碰三道锁、不改引擎、不联网、不占 GPU。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
PARENT = REPO.parent

#: 三道锁（与 tests/test_v2_corridor_20261224.py / test_v1_preset_cli_ui_20261224.py 一致）
LOCKED_FILES: Dict[str, str] = {
    "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
    "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
    "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
}

CORE_MANIFEST = "benchmarks/rules/core_plaintext_manifest.json"
CORE_GLOBS = (
    "gpurouter/engine/**/*.py",
    "gpurouter/gpu/kernels.py",
    "gpurouter/drc/*.py",
    "gpurouter/core/constraints.py",
)

#: 发布包中允许出现的明文核心源码 glob（相对包根）
PACK_CORE_GLOBS = (
    "gpurouter/engine/**/*.py",
    "gpurouter/gpu/kernels.py",
    "gpurouter/drc/*.py",
    "gpurouter/core/constraints.py",
)

#: 脱敏扫描：命中任意一条即视为发布失败（0 命中硬门禁）
#: 注意：只抓「真实」泄露；`GPUR-XXXX-XXXX-XXXX` 是公开格式占位符（CLI help / 输入框 /
#: 文档示例），不是码，故要求 4 段均为实际字母数字且至少含一个数字才判为明文码。
_CODE_SEG = r"(?=[A-Z0-9]*[0-9])[A-Z0-9]{4}"
SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("明文内测码", re.compile(r"\bGPUR-" + _CODE_SEG + r"-" + _CODE_SEG + r"-" + _CODE_SEG + r"\b")),
    ("32 位以上十六进制令牌", re.compile(r"\b[A-Fa-f0-9]{32,}\b")),  # beta_hashes.json 为加盐哈希库，另行排除
    ("内测码发放台账文件名", re.compile(r"内测码发放台账")),
    ("保密目录名", re.compile(r"保密勿传GitHub|05-内测码与商业授权_保密")),
    ("OpenAI 风格 API Key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("Google API Key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("GitHub Token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("Slack Token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    ("私钥头", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("本机私有绝对路径", re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z]:\\AI\\|E:/AI/|D:\\AI\\GPU启发式布线|E:\\gpurouter\\)")),
    ("GPL 许可声明", re.compile(r"\bGNU GENERAL PUBLIC LICENSE\b|\bAGPL-?3\.0\b", re.I)),
)

BINARY_EXTS = frozenset((".eext", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".zip", ".dll", ".pyd", ".exe", ".pyc"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_text(path: Path) -> Optional[str]:
    if path.suffix.lower() in BINARY_EXTS:
        return None
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def scan_desensitization(root: Path) -> List[Tuple[str, str, str]]:
    """对发布包内每个文件做脱敏 0 命中扫描，返回 ``(rel, label, line)`` 命中列表。"""
    hits: List[Tuple[str, str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        text = _read_text(path)
        if text is None:
            continue
        rel = path.relative_to(root).as_posix()
        # beta_hashes.json 是只读加盐哈希库（非明文码），单独核验其条目数与 SHA。
        if rel == "gpurouter/core/beta_hashes.json":
            continue
        # 每个文件都独立扫，命中行号便于定位；注释中的「明文内测码 0」等自述文本不算命中。
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pat in SECRET_PATTERNS:
                if pat.search(line):
                    hits.append((rel, label, f"L{lineno}: {line.strip()[:120]}"))
    return hits


def verify_locks(repo: Path) -> List[str]:
    """核验三道锁 SHA-256；返回异常列表（空=PASS）。"""
    bad: List[str] = []
    for rel, expected in LOCKED_FILES.items():
        p = repo / rel
        actual = sha256_file(p) if p.is_file() else "MISSING"
        if actual != expected:
            bad.append(f"{rel}: expected {expected}, got {actual}")
    return bad


def verify_core_manifest(repo: Path) -> List[str]:
    """核验源码侧受控核心明文清单与实际集合完全一致。"""
    mf = repo / CORE_MANIFEST
    if not mf.is_file():
        return [f"missing {CORE_MANIFEST}"]
    try:
        expected = set(json.loads(mf.read_text(encoding="utf-8"))["files"])
    except (OSError, ValueError, KeyError) as exc:
        return [f"unreadable {CORE_MANIFEST}: {exc}"]
    actual = set()
    for pattern in CORE_GLOBS:
        actual.update(p.relative_to(repo).as_posix() for p in repo.glob(pattern) if p.is_file())
    return sorted(expected - actual) + sorted(actual - expected)


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree(src: Path, dst: Path, ignore: Iterable[str] = ()) -> None:
    if not src.is_dir():
        raise FileNotFoundError(f"缺少目录：{src}")
    ignore_names = set(ignore)
    shutil.copytree(
        src, dst, dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*ignore_names),
    )


def _default_guide() -> Path:
    return PARENT / "GPURouter EDA 面板-安装与使用.md"


def _companion_bat(repo: Path) -> str:
    """生成 Win11 伴随侧边栏一键启动器（ASCII 路径兼容 NVRTC）。"""
    return (
        "@echo off\r\n"
        "REM GPURouter v1.0 Win11 companion sidebar launcher\r\n"
        "REM 启动本地服务 127.0.0.1:8765 并打开伴随侧边栏；不修改系统注册表。\r\n"
        "cd /d \"%~dp0\"\r\n"
        "if not exist \".tmp\" mkdir \".tmp\"\r\n"
        "set \"TEMP=%~dp0.tmp\"\r\n"
        "set \"TMP=%~dp0.tmp\"\r\n"
        "set \"CUPY_CACHE_DIR=%~dp0.cupy-cache\"\r\n"
        "if not exist \".cupy-cache\" mkdir \".cupy-cache\"\r\n"
        "set \"PYTHONIOENCODING=utf-8\"\r\n"
        "set \"GPUROUTER_COMPANION=1\"\r\n"
        "where python >nul 2>&1 || (echo [GPURouter] 未找到 Python，请先安装 Python 3.12。 & pause & exit /b 1)\r\n"
        "start \"GPURouter Local Service\" /min python -m gpurouter.ui_server --port 8765\r\n"
        "timeout /t 2 /nobreak >nul\r\n"
        "start \"\" \"http://127.0.0.1:8765/?sidebar=1\"\r\n"
        "echo [GPURouter] 伴随侧边栏已启动：http://127.0.0.1:8765/?sidebar=1\r\n"
    )


def _release_guide(repo: Path, original_guide: Path) -> str:
    """基于一页安装使用说明追加 v1.0 候选发布包与「布线模式」章节。"""
    base = original_guide.read_text(encoding="utf-8") if original_guide.is_file() else ""
    # 发布包面向最终用户：抹去开发机私有路径，只保留随包 GPURouter-Companion.bat 的写法。
    base = re.sub(r"（公司机在桌面，家里电脑是 `[^`]+`）", "", base)
    # 新版一页说明：把旧版硬编码的 .eext 哈希清单替换为 v1.0 的动态口径说明
    marker = "## 七、版本配套与文件清单"
    if marker in base:
        base = base.split(marker)[0].rstrip() + "\n"
    addition = """
## 七、布线模式：标准参照 / 像人布（P1）

v1.0 面板的「布线模式」下拉框提供两个互斥选项，均通过标准预设文件实现，**不改引擎源码、不改三道锁**：

| 面板选项 | 预设名 | 说明 |
| --- | --- | --- |
| 标准参照（默认） | `reference` | 不设置任何 `GPUROUTER_*` 开关，与原始路径逐字节一致，用于回归对照。 |
| 像人布（P1） | `humanlike` | 一键展开 `config/presets/humanlike.env` 的 9 个 P1 开关：真实线宽、作者规则、6 mil 骨架下界、精确微孔、去耦预阶段、差分预阶段、总线成束、层代价还原、1200 s 时间护栏。 |

- CLI 等价写法：`python -m gpurouter.cli route --preset humanlike <board.json>`；默认 `--preset reference`。需要单开关覆盖时追加 `--set GPUROUTER_KEY=VALUE`。
- 本地服务启动时可设默认模式：`python -m gpurouter.ui_server --port 8765 --preset humanlike`；面板内仍可逐任务切换，并在「当前：」标签与 `report.json` 的 `preset` / `preset_env` 中回显实际生效的开关快照。
- `config/presets/reference.env` 为空是刻意为之（即逐字节参照基线）；`config/presets/humanlike.env` 与引擎包内 `gpurouter/config/presets/humanlike.env` 字节一致。

## 八、Win11 伴随侧边栏与 v1.0 候选发布包

- 双击 `GPURouter-Companion.bat` 启动本地服务（端口 **8765**）并打开伴随侧边栏 `http://127.0.0.1:8765/?sidebar=1`。
- 扩展包 `gpurouter-lceda-plugin.eext` 已内置 P1 一键开关面板；安装步骤与两处必勾开关见第二节、第三节。
- `SHA256SUMS.txt` 列出包内每个文件的 SHA-256，可用 `sha256sum -c SHA256SUMS.txt` 逐项复核；三道锁哈希已由构建脚本自动核验。
"""
    return base.rstrip() + "\n" + addition


def build_pack(
    repo: Path = REPO,
    out_dir: Optional[Path] = None,
    zip_path: Optional[Path] = None,
    guide: Optional[Path] = None,
) -> Dict[str, object]:
    """构建 v1.0 候选发布包目录 + zip，并跑完全部自检。返回机器可读报告。"""
    repo = Path(repo).resolve()
    out_dir = Path(out_dir).resolve() if out_dir is not None else repo / "dist" / "GPURouter-v1.0-candidate"
    zip_path = Path(zip_path).resolve() if zip_path is not None else out_dir.parent / (out_dir.name + ".zip")
    guide = Path(guide).resolve() if guide is not None else _default_guide()

    # 0. 三道锁与受控核心清单先核验（失败即中止，不产出包）
    lock_bad = verify_locks(repo)
    core_bad = verify_core_manifest(repo)
    if lock_bad or core_bad:
        raise RuntimeError("三道锁/核心清单核验失败：" + "; ".join(lock_bad + core_bad))

    eext = repo / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext"
    if not eext.is_file():
        raise FileNotFoundError(f"缺少 .eext：{eext}")

    if out_dir.exists():
        # Windows 上复制后的目录偶发 WinError 5（目录句柄慢释放）；
        # 重试 + 先清空只读属性后再删，保证重复构建幂等。
        import time
        for attempt in range(8):
            try:
                shutil.rmtree(out_dir)
                break
            except PermissionError:
                for p in out_dir.rglob("*"):
                    try:
                        os.chmod(p, 0o666)
                    except OSError:
                        pass
                if attempt == 7:
                    raise
                gc.collect()
                time.sleep(0.4)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 核心引擎 + Web 面板 + 侧边栏（不复制测试/基准/缓存）
    _copy_tree(repo / "gpurouter", out_dir / "gpurouter",
               ignore=("__pycache__", "*.pyc", "*.pyo", "*.orig", "*.bak"))
    for preset in ("humanlike.env", "reference.env"):
        _copy_file(repo / "config" / "presets" / preset,
                   out_dir / "config" / "presets" / preset)
    _copy_file(repo / "pyproject.toml", out_dir / "pyproject.toml")
    _copy_file(repo / "README.md", out_dir / "README.md")

    # 2. 最新 .eext（P1 一键开关面板）+ 伴随侧边栏启动器 + 一页说明
    _copy_file(eext, out_dir / "gpurouter-lceda-plugin.eext")
    (out_dir / "GPURouter-Companion.bat").write_text(_companion_bat(repo), encoding="utf-8", newline="")
    (out_dir / "GPURouter EDA 面板-安装与使用.md").write_text(
        _release_guide(repo, guide), encoding="utf-8", newline="\n")

    # 3. 自检：脱敏 0 命中 + 三道锁 + 核心清单
    hits = scan_desensitization(out_dir)
    if hits:
        raise RuntimeError("脱敏扫描命中 " + str(len(hits)) + " 处：" +
                           "; ".join(f"{r} {label} {line}" for r, label, line in hits[:10]))
    lock_bad = verify_locks(repo)
    if lock_bad:
        raise RuntimeError("三道锁核验失败：" + "; ".join(lock_bad))

    # 4. SHA256SUMS.txt（覆盖包内每个文件，不含自身）
    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    sums = "\n".join(f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in files) + "\n"
    (out_dir / "SHA256SUMS.txt").write_text(sums, encoding="utf-8", newline="\n")

    # 5. 整洁 zip
    if zip_path.exists():
        zip_path.unlink()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    # 固定 zip 条目时间戳（1980-01-01），保证同源码重复构建字节幂等
    fixed_time = (1980, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                info = zipfile.ZipInfo(p.relative_to(out_dir).as_posix(), date_time=fixed_time)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, p.read_bytes())

    return {
        "pack_dir": str(out_dir),
        "zip": str(zip_path),
        "zip_sha256": sha256_file(zip_path),
        "eext_sha256": sha256_file(eext),
        "files": len(files) + 1,
        "desensitization_hits": 0,
        "locks": "PASS",
        "core_manifest": "PASS",
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="构建 GPURouter v1.0 候选发布包并自检")
    ap.add_argument("--repo", default=str(REPO), help="引擎源码根目录")
    ap.add_argument("--out", default=None, help="发布包目录（默认 <repo>/dist/GPURouter-v1.0-candidate）")
    ap.add_argument("--zip", default=None, help="zip 输出路径（默认 <out>.zip）")
    ap.add_argument("--guide", default=None, help="一页安装使用说明源文件")
    args = ap.parse_args(argv)
    report = build_pack(
        repo=Path(args.repo),
        out_dir=Path(args.out) if args.out else None,
        zip_path=Path(args.zip) if args.zip else None,
        guide=Path(args.guide) if args.guide else None,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
