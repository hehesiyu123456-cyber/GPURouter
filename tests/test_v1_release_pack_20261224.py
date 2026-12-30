"""v1.0 候选发布包一键构建与自检纯 CPU 单测（2026-12-24）。

覆盖：
- 目录 + zip 组装完整（.eext / 伴随侧边栏 / GPURouter-Companion.bat /
  config/presets/{humanlike,reference}.env / 核心引擎 / 更新版一页说明）；
- 说明包含「布线模式：标准参照 / 像人布（P1）」；
- 脱敏 0 命中扫描（含真实明文码命中时硬失败）；
- 三道锁 SHA-256 核验与 SHA256SUMS.txt 逐文件一致；
- 受控核心明文清单一致、默认构建幂等、三道锁零改动。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))
import build_v1_release_pack as pack  # noqa: E402

LOCKED_FILES = pack.LOCKED_FILES


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_three_locks_and_core_manifest_pass():
    assert pack.verify_locks(ROOT) == []
    assert pack.verify_core_manifest(ROOT) == []
    for rel, expected in LOCKED_FILES.items():
        assert _sha(ROOT / rel) == expected


def test_desensitization_scan_catches_real_secret_and_allows_placeholder(tmp_path):
    ok = tmp_path / "clean.txt"
    ok.write_text("示例格式：GPUR-XXXX-XXXX-XXXX；内测码 0 命中。", encoding="utf-8")
    assert pack.scan_desensitization(tmp_path) == []

    bad = tmp_path / "leak.txt"
    bad.write_text("invite: GPUR-A1B2-C3D4-E5F6\n", encoding="utf-8")
    hits = pack.scan_desensitization(tmp_path)
    assert len(hits) == 1 and hits[0][0] == "leak.txt" and "明文内测码" in hits[0][1]

    bad.unlink()
    (tmp_path / "key.txt").write_text("sk-" + "A" * 32, encoding="utf-8")
    assert any("API Key" in h[1] for h in pack.scan_desensitization(tmp_path))


def test_build_pack_contents_guide_sums_and_zip(tmp_path):
    out_dir = tmp_path / "GPURouter-v1.0-candidate"
    zip_path = tmp_path / "GPURouter-v1.0-candidate.zip"
    report = pack.build_pack(ROOT, out_dir=out_dir, zip_path=zip_path)
    assert report["desensitization_hits"] == 0
    assert report["locks"] == "PASS" and report["core_manifest"] == "PASS"
    assert report["zip_sha256"] == _sha(zip_path)
    assert report["eext_sha256"] == _sha(ROOT / "extension/lceda-plugin/dist/gpurouter-lceda-plugin.eext")

    required = [
        "gpurouter-lceda-plugin.eext",
        "GPURouter-Companion.bat",
        "GPURouter EDA 面板-安装与使用.md",
        "config/presets/humanlike.env",
        "config/presets/reference.env",
        "gpurouter/cli.py",
        "gpurouter/ui_server.py",
        "gpurouter/config/presets/humanlike.env",
        "gpurouter/web/panel.html",
        "gpurouter/web/sidebar.html",
        "gpurouter/core/beta_hashes.json",
        "gpurouter/engine/pathfinder.py",
        "SHA256SUMS.txt",
    ]
    for rel in required:
        assert (out_dir / rel).is_file(), rel

    # .eext 与引擎包内预设须与源码逐字节一致
    assert (out_dir / "gpurouter-lceda-plugin.eext").read_bytes() == \
        (ROOT / "extension/lceda-plugin/dist/gpurouter-lceda-plugin.eext").read_bytes()
    assert (out_dir / "config/presets/humanlike.env").read_bytes() == \
        (ROOT / "config/presets/humanlike.env").read_bytes()
    assert (out_dir / "gpurouter/config/presets/humanlike.env").read_bytes() == \
        (ROOT / "config/presets/humanlike.env").read_bytes()

    # 伴随侧边栏启动器
    bat = (out_dir / "GPURouter-Companion.bat").read_text(encoding="utf-8")
    assert "gpurouter.ui_server" in bat and "--port 8765" in bat and "sidebar=1" in bat

    # 更新版一页说明含「布线模式：标准参照 / 像人布（P1）」
    guide = (out_dir / "GPURouter EDA 面板-安装与使用.md").read_text(encoding="utf-8")
    assert "布线模式：标准参照 / 像人布（P1）" in guide
    assert "config/presets/humanlike.env" in guide
    assert "GPURouter-Companion.bat" in guide
    assert "D:\\AI\\GPU启发式布线" not in guide

    # SHA256SUMS.txt 逐文件一致
    lines = [ln for ln in (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == sum(1 for p in out_dir.rglob("*") if p.is_file()) - 1
    for ln in lines:
        digest, rel = ln.split("  ", 1)
        assert digest == _sha(out_dir / rel), rel

    # zip 内容与目录完全一致
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(zf.namelist())
        expect = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())
        assert names == expect
        assert zf.read("SHA256SUMS.txt") == (out_dir / "SHA256SUMS.txt").read_bytes()

    # 三道锁在包构建后零改动
    assert pack.verify_locks(ROOT) == []


def test_build_pack_idempotent_and_rejects_injected_secret(tmp_path, monkeypatch):
    out_dir = tmp_path / "pack"
    zip_path = tmp_path / "pack.zip"
    r1 = pack.build_pack(ROOT, out_dir=out_dir, zip_path=zip_path)
    r2 = pack.build_pack(ROOT, out_dir=out_dir, zip_path=zip_path)
    assert r1["zip_sha256"] == r2["zip_sha256"]

    # 在包目录里注入一条真实明文码，扫描必须检出
    (out_dir / "README.md").write_text(
        (out_dir / "README.md").read_text(encoding="utf-8") + "\nGPUR-A1B2-C3D4-E5F6\n",
        encoding="utf-8",
    )
    assert any("明文内测码" in h[1] for h in pack.scan_desensitization(out_dir))
    # 通过 build_pack 的正式路径同样必须拒绝（在打完包前抛错）
    orig = pack.scan_desensitization
    monkeypatch.setattr(pack, "scan_desensitization", lambda root: [("README.md", "明文内测码", "L1")] if root == out_dir else orig(root))
    with pytest.raises(RuntimeError, match="脱敏扫描命中"):
        pack.build_pack(ROOT, out_dir=out_dir, zip_path=zip_path)
