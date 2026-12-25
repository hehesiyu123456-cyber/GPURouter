"""Privacy-safe user feedback channel for GPURouter v2.0 (MITNC-1.0).

* ``GITHUB_ISSUES_REPO`` is a **configItem** (default placeholder), overridable
  via ``GPUROUTER_GITHUB_REPO``; no public repo is created or assumed.
* ``build_feedback_bundle()`` exports a redacted JSON diagnostic bundle —
  version, GPU/driver, board-scale statistics and recent log lines only.
  Never includes board source files, personal paths, keys or GUI screenshots.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from . import __version__
from .gpu_gate import check_nvidia_gate, redact_diagnostics

__all__ = ["GITHUB_ISSUES_REPO", "build_feedback_bundle", "build_issue_url"]

#: Configurable repository slug — override with GPUROUTER_GITHUB_REPO if needed.
DEFAULT_GITHUB_ISSUES_REPO = "hehesiyu123456-cyber/GPURouter"
GITHUB_ISSUES_REPO = os.environ.get("GPUROUTER_GITHUB_REPO", DEFAULT_GITHUB_ISSUES_REPO).strip()

ISSUE_TEMPLATES = ("bug-routing-failed", "bug-install", "feature-request")


def build_issue_url(template: str = "bug-routing-failed", repo: Optional[str] = None) -> str:
    """Return the GitHub new-issue URL for *template*."""
    name = (repo or os.environ.get("GPUROUTER_GITHUB_REPO", "").strip() or GITHUB_ISSUES_REPO).strip().strip("/")
    if template not in ISSUE_TEMPLATES:
        template = ISSUE_TEMPLATES[0]
    return "https://github.com/%s/issues/new?template=%s.yml" % (name, template)


def build_feedback_bundle(
    *,
    board_stats: Optional[Dict[str, Any]] = None,
    recent_logs: Optional[List[str]] = None,
    gpu_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the one-click copyable diagnostic text and structured bundle."""
    gpu = gpu_info or check_nvidia_gate()
    bundle = redact_diagnostics(
        version=__version__,
        gpu_info=gpu,
        board_stats=board_stats,
        recent_logs=recent_logs,
    )
    bundle["issue_url"] = build_issue_url()
    bundle["issue_templates"] = {t: build_issue_url(t) for t in ISSUE_TEMPLATES}
    bundle["copy_text"] = (
        "# GPURouter 反馈诊断（已脱敏）\n"
        "版本：%s | 许可：LicenseRef-MITNC-1.0\n"
        "GPU：%s | 驱动：%s | 检测：%s\n"
        "板子规模：层数=%s / 网络=%s / 焊盘=%s / 连接=%s\n"
        "最近日志：\n%s\n"
        "提交 Issue：%s"
        % (
            bundle["version"],
            bundle["gpu"]["name"],
            bundle["gpu"]["driver_version"],
            bundle["gpu"]["reason"],
            bundle["board_stats"]["layers"],
            bundle["board_stats"]["nets"],
            bundle["board_stats"]["pads_total"],
            bundle["board_stats"]["connections"],
            "\n".join(bundle["recent_logs"]) or "(无)",
            bundle["issue_url"],
        )
    )
    return bundle


def main() -> int:
    print(json.dumps(build_feedback_bundle(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
