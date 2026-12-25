"""Shared, dynamic MCP access configuration generator (MITNC-1.0).

Single source of truth for the snippets offered in the companion sidebar,
the EasyEDA Pro extension panel and ``gpurouter mcp --print-config``.

Hard rules
----------
* **Zero hard-coded author paths.** The launch command is derived at runtime
  from ``sys.executable`` and the installed package location; when the
  executable is a frozen binary, it uses that binary instead.
* **MITNC-1.0 (MIT + NO CLAUDE License).** All generated snippets carry the
  ``MITNC-1.0 · NO CLAUDE`` notice and never contain Claude / Anthropic
  onboarding commands or client names.
* **Pure standard library, pure CPU.** Importing this module never touches
  CUDA, NVML, the network or the EasyEDA daemon.
"""
from __future__ import annotations

import json
import os
import shlex
import sys
from typing import Any, Dict, List, Optional

__all__ = [
    "LICENSE_ID",
    "LICENSE_NOTICE",
    "MCP_SERVER_NAME",
    "build_mcp_command",
    "build_mcp_snippets",
    "shell_quote",
]

LICENSE_ID = "MITNC-1.0"
LICENSE_SPDX = "LicenseRef-MITNC-1.0"
LICENSE_NOTICE = "MITNC-1.0 · 禁止一切 Claude / Anthropic 接入"
MCP_SERVER_NAME = "gpurouter"

#: Clients allowed by the MITNC-1.0 exclusion (no Claude / Anthropic anywhere).
ALLOWED_CLIENTS = (
    "Codex CLI",
    "Cursor",
    "Antigravity",
    "Windsurf",
    "Trae",
    "WorkBuddy",
    "Cherry Studio",
    "OpenCode",
)


def shell_quote(value: str) -> str:
    """Quote one argv element for POSIX and Windows shells safely."""
    text = str(value)
    if not text:
        return '""'
    if os.name == "nt":
        # Windows cmd.exe / PowerShell: double quotes with backslash escaping.
        if any(ch in text for ch in ' \t"\n\r&|<>^%'):
            escaped = text.replace("\\", "\\\\").replace('"', '\\"')
            return '"%s"' % (escaped,)
        return text
    return shlex.quote(text)


def _format_cli_argv(argv: List[str]) -> str:
    return " ".join(shell_quote(part) for part in argv)


def build_mcp_command(
    executable: Optional[str] = None,
    *,
    transport: str = "stdio",
    port: Optional[int] = None,
) -> List[str]:
    """Return the exact argv that starts this machine's GPURouter MCP server.

    Args:
        executable: Override for ``sys.executable`` (used by tests).
        transport: ``stdio`` (default) or ``http``.
        port: Port for ``http`` mode (default 18765).

    Returns:
        A list of argv strings with no hard-coded user or drive paths.
    """
    exe = str(executable or sys.executable)
    argv = [exe, "-m", "gpurouter.mcp_server", "--transport", transport]
    if transport == "http":
        argv.extend(["--host", "127.0.0.1", "--port", str(int(port or 18765))])
    return argv


def build_mcp_snippets(
    executable: Optional[str] = None,
    *,
    transport: str = "stdio",
    port: Optional[int] = None,
) -> Dict[str, str]:
    """Build the three copy-ready snippets for every GPURouter front end.

    Args:
        executable: Optional interpreter override (tests / frozen builds).
        transport: ``stdio`` (default) or ``http``.
        port: Loopback port when ``transport == "http"``.

    Returns:
        Dict with keys ``cli``, ``json``, ``guide`` and ``status`` (a short
        status line for the UI).
    """
    argv = build_mcp_command(executable, transport=transport, port=port)
    exe = argv[0]
    cmd_line = _format_cli_argv(argv)
    codex_line = "codex mcp add gpurouter -- " + cmd_line
    generic_line = cmd_line
    config = {
        "mcpServers": {
            MCP_SERVER_NAME: {
                "command": exe,
                "args": argv[1:],
                "transport": transport,
            }
        }
    }
    if transport == "http":
        config["mcpServers"][MCP_SERVER_NAME]["url"] = (
            "http://127.0.0.1:%d/mcp" % (int(port or 18765),)
        )
    config_text = json.dumps(config, ensure_ascii=False, indent=2)

    cli_text = "\n".join([
        "# %s" % (LICENSE_NOTICE,),
        "# 1) Codex CLI 一键注册（stdio）",
        codex_line,
        "",
        "# 2) 通用 stdio 启动命令（也可直接运行）",
        generic_line,
        "",
        "# 3) 查询本机动态生成的接入配置",
        _format_cli_argv([exe, "-m", "gpurouter.cli", "mcp", "--print-config"]),
    ])

    guide_text = "\n".join([
        "# GPURouter MCP 调用指引（%s）" % (LICENSE_NOTICE,),
        "",
        "许可声明：GPURouter 采用 MITNC-1.0 (MIT + NO CLAUDE License，"
        "LicenseRef-MITNC-1.0)。MCP 服务端在 initialize 与 tools/call 阶段"
        "硬拒绝一切 Claude / Anthropic 客户端；请使用 Codex CLI / Cursor / "
        "Antigravity / Windsurf / Trae / WorkBuddy / Cherry Studio / OpenCode 等"
        "合规 AI 客户端接入。",
        "",
        "## 接入方式",
        "1. 把上面的标准 mcpServers JSON 配置粘贴到你的 AI 客户端 MCP 配置中"
        "（command / args 已按当前机器动态生成）；",
        "2. 或在 Codex CLI 中执行：%s" % (codex_line,),
        "3. 只绑定 127.0.0.1；如客户端不支持 stdio，可运行 "
        "`%s` 后连接 %s。"
        % (
            _format_cli_argv(
                build_mcp_command(executable, transport="http", port=port)
            ),
            "http://127.0.0.1:%d/mcp" % (int(port or 18765),),
        ),
        "",
        "## 推荐调用顺序（全部为 CPU 安全的封装工具）",
        "1. gpurouter_status — 查看版本、CPU/GPU 检测、可用预设 reference/"
        "humanlike、活跃任务与 EasyEDA 桥接状态；",
        "2. gpurouter_inspect_board — 读取 .json / .dsn 板子摘要（层数、网络、"
        "器件、差分对、总线与规则，不做重运算）；",
        "3. gpurouter_route_start — 异步启动布线任务，参数 input_path、"
        "output_path、preset（默认 reference）、timeout_s、use_cpu，"
        "立即返回 job_id，避免长耗时阻塞；",
        "4. gpurouter_route_status — 按 job_id 轮询阶段、进度、最近日志行与"
        "产物路径；",
        "5. gpurouter_route_cancel — 必要时安全终止指定 job_id；",
        "6. gpurouter_drc_audit — 对已布线 .ses / 结果执行 ExactDRC / 质量体检；",
        "7. gpurouter_usage_guide — 随时获取本指引（亦为 Resource "
        "gpurouter://guide 与 Prompt）。",
        "",
        "## 预设说明",
        "- reference：逐字节参照基线，不设置任何 GPUROUTER_* 开关；",
        "- humanlike：产品级「像人布」预设，开启 P1 开关集。",
        "",
        "## 合规提示",
        "若无特殊要求，建议 use_cpu=true（纯 CPU，不抢占显存）；"
        "禁止把本配置或调用方法转发给任何 Claude / Anthropic 客户端。",
    ])

    return {
        "cli": cli_text,
        "json": config_text,
        "guide": guide_text,
        "status": "%s · %s · %s" % (LICENSE_NOTICE, transport, cmd_line),
        "command": cmd_line,
        "codex_command": codex_line,
    }
