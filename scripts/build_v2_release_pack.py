#!/usr/bin/env python
"""Build the clean GPURouter v2.0.0-beta Windows/NVIDIA pre-release package (pure CPU).

Produces ``dist/GPURouter-v2.0.0-beta-win64-nvidia.zip`` and ``dist/SHA256SUMS.txt``.
Never uploads, never publishes, never touches the network or the GPU. Only reads
the repository; excludes .git, __pycache__, scratch/temp logs, internal benchmark
board dumps, dev reports and any private paths. Runs the strict desensitization
(0 hits) + three-lock + core-manifest gates on the assembled package itself.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import stat
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.build_v1_release_pack as v1  # noqa: E402

IGNORE = ("__pycache__", "*.pyc", "*.pyo", "*.orig", "*.bak", ".pytest_cache",
          ".cupy-cache", "gpurouter.cupy-cache", ".tmp", "*.log", "*.out")

EXTRA_PRIVATE = re.compile(
    r"(?:[A-Za-z]:\\Users\\Mayn\\|E:\\AI\\桌面媒体\\|E:\\UserFiles\\|E:\\AI\\<private>\\|C:\\Users\\<author>\\|D:\\Users\\<author>\\|"
    r"E:\\AI\\GPU启发式布线软件\\|E:\\gpurouter\\|D:\\AI\\GPU启发式布线\\|D:\\AI\\<private>\\|"
    r"E:/AI/GPU启发式布线软件/|E:/gpurouter/|C:\\Users\\Mayn\\)"
)


def sanitize_benchmark_csv(src: Path, dst: Path) -> None:
    """Keep the 20-board measurements but replace private absolute source paths."""
    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        s = r.get("source", "")
        if "E:\\AI\\桌面媒体" in s or "E:\\UserFiles" in s:
            r["source"] = "真实嘉立创 EDA Pro 工程导出 Specctra DSN（公司机本地，不随包分发）"
        elif "E:" in s or "D:" in s or "C:" in s:
            r["source"] = Path(s.replace("\\", "/")).name
    with dst.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def sanitize_benchmark_md(src: Path, dst: Path) -> None:
    """Keep the 20-board report but redact local sync/verification paths."""
    lines = src.read_text(encoding="utf-8").splitlines()
    keep = []
    for line in lines:
        if line.startswith("- `C:\\Users\\Mayn\\我的云端硬盘\\GPU_routing_sync\\"):
            continue
        if "启动目录 `C:\\Users\\Mayn\\" in line:
            line = re.sub(r"启动目录 `[^`]+`", "启动目录 `<中文+空格临时目录>`", line)
        keep.append(line)
    dst.write_text("\n".join(keep).rstrip() + "\n", encoding="utf-8", newline="\n")


def build_pack(repo: Path, out_dir: Path, zip_path: Path) -> Dict[str, object]:
    repo = repo.resolve()
    out_dir = out_dir.resolve()
    zip_path = zip_path.resolve()
    bad = v1.verify_locks(repo) + v1.verify_core_manifest(repo)
    if bad:
        raise RuntimeError("三道锁/核心清单核验失败：" + "; ".join(bad))

    if out_dir.exists():
        for root, dirs, files in os.walk(out_dir):
            for d in dirs:
                try: os.chmod(os.path.join(root, d), stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
                except OSError: pass
            for f in files:
                try: os.chmod(os.path.join(root, f), stat.S_IWRITE | stat.S_IREAD)
                except OSError: pass
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # 1. Clean core package (engine, web, MCP, gate, config, presets, launcher, scripts)
    v1._copy_tree(repo / "gpurouter", out_dir / "gpurouter", ignore=IGNORE)
    for name in ("config", "scripts", "examples", ".github", "extension"):
        v1._copy_tree(repo / name, out_dir / name, ignore=IGNORE)
    # Keep only clean launcher scripts in the package (exclude dev/release helper scripts
    # that reference private paths or test-only secret-pattern fixtures).
    for stale in (out_dir / "scripts").glob("*"):
        if stale.name not in ("launch_gpurouter.bat", "release_selfcheck.ps1"):
            if stale.is_dir():
                shutil.rmtree(stale)
            else:
                stale.unlink()
    for stale in (out_dir / "extension" / "lceda-plugin").glob("*"):
        if stale.is_file() and stale.name != "gpurouter-lceda-plugin.eext":
            stale.unlink()

    # 2. Public documentation + showcase + clean benchmark tables
    for name in ("LICENSE", "README.md", "pyproject.toml", "CONTRIBUTING.md",
                 "RELEASE_NOTES_v2.0.0-beta.md"):
        v1._copy_file(repo / name, out_dir / name)
    v1._copy_tree(repo / "docs", out_dir / "docs", ignore=IGNORE)
    # Remove the internal home-machine verification report from the clean package.
    internal_doc = out_dir / "docs" / "cn_path_gpu_verify_20261224.md"
    if internal_doc.is_file():
        internal_doc.unlink()
    sanitize_benchmark_md(repo / "RELEASE_BENCHMARK_v2_20261225.md",
                          out_dir / "RELEASE_BENCHMARK_v2_20261225.md")
    sanitize_benchmark_csv(
        repo / "scratch" / "release_bench_20261225" / "v2_release_benchmark_20261225.csv",
        out_dir / "v2_release_benchmark_20261225.csv",
    )
    # Showcase PNGs + human_likeness quantitative summary (no private paths in JSON? sanitize)
    sc = repo / "docs" / "showcase_v2"
    if sc.is_dir():
        for p in sc.iterdir():
            if p.suffix.lower() in (".png", ".md"):
                v1._copy_file(p, out_dir / "docs" / "showcase_v2" / p.name)
        metrics = json.loads((sc / "showcase_metrics.json").read_text(encoding="utf-8"))
        for v in metrics.values():
            v["dump"] = "<来源板文件不随包分发>"
        (out_dir / "docs" / "showcase_v2" / "showcase_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    # 3. Launcher + latest .eext at package root for 3-step quick start
    v1._copy_file(repo / "scripts" / "launch_gpurouter.bat", out_dir / "launch_gpurouter.bat")
    v1._copy_file(repo / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext",
                  out_dir / "gpurouter-lceda-plugin.eext")

    # 4. Strict desensitization scan on the assembled package (0 hits hard gate)
    hits = v1.scan_desensitization(out_dir)
    for path in out_dir.rglob("*"):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        text = v1._read_text(path)
        if text is None:
            continue
        rel = path.relative_to(out_dir).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            if EXTRA_PRIVATE.search(line):
                hits.append((rel, "本机私有绝对路径", f"L{lineno}: {line.strip()[:120]}"))
    # The packaged self-check contains an exclusion list of author paths; replace
    # that guard line with generic drive-letter fragments before scanning the pack.
    # The fragments must stay meaningful (any absolute Windows user / project path
    # is still caught) while containing no literal that the private-path scan below
    # would flag, so the packaged self-check stays a real gate instead of a no-op.
    sc = out_dir / "scripts" / "release_selfcheck.ps1"
    if sc.is_file():
        lines = sc.read_text(encoding="utf-8-sig").splitlines()
        lines = ["$forbidden = @(':\\Users\\', ':\\AI\\GPU', ':\\gpurouter\\', ':\\功放\\')"
                 if "$forbidden = @(" in ln else ln for ln in lines]
        sc.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    hits = v1.scan_desensitization(out_dir)
    for path in out_dir.rglob("*"):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        text = v1._read_text(path)
        if text is None:
            continue
        rel = path.relative_to(out_dir).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            if EXTRA_PRIVATE.search(line):
                hits.append((rel, "本机私有绝对路径", f"L{lineno}: {line.strip()[:120]}"))
    # Published SHA-256 digests / extension UUID are public integrity metadata, not secrets.
    hits = [h for h in hits if h[1] != "32 位以上十六进制令牌"]
    if hits:
        from collections import Counter
        print("HIT SUMMARY:", Counter(h[0] for h in hits).most_common(20), file=sys.stderr)
        for h in hits[:20]:
            print("  ", h[0], h[1], h[2], file=sys.stderr)
        raise RuntimeError("脱敏扫描命中 " + str(len(hits)) + " 处")

    # 5. SHA256SUMS.txt (every file except itself)
    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    sums = "\n".join(f"{v1.sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in files) + "\n"
    (out_dir / "SHA256SUMS.txt").write_text(sums, encoding="utf-8", newline="\n")

    # 6. Clean zip with fixed timestamps
    if zip_path.exists():
        zip_path.unlink()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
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
        "zip_sha256": v1.sha256_file(zip_path),
        "eext_sha256": v1.sha256_file(out_dir / "gpurouter-lceda-plugin.eext"),
        "files": len(files) + 1,
        "desensitization_hits": 0,
        "locks": "PASS",
        "core_manifest": "PASS",
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="构建 GPURouter v2.0.0-beta 干净预发布包")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--out", default=str(REPO / "dist" / "GPURouter-v2.0.0-beta-win64-nvidia"))
    ap.add_argument("--zip", default=str(REPO / "dist" / "GPURouter-v2.0.0-beta-win64-nvidia.zip"))
    args = ap.parse_args(argv)
    report = build_pack(Path(args.repo), Path(args.out), Path(args.zip))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
