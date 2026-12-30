"""Unified Command-Line Interface (`python -m gpurouter.cli`).

Commands:
- `hw`        : Print GPU/CPU/VRAM telemetry & verify CUDA NVRTC + EDT
- `info`      : Parse EasyEDA `board.json` or Specctra `.dsn` and summarize `BoardIR`
- `audit-ses` : Load board + any `.ses` and run exact offline `Shapely` DRC & connectivity referee
- `route`     : Run microkernel routing pipeline and write `.ses` + JSON report
- `mcp`       : Launch the independent standard MCP server (MITNC-1.0 / NO CLAUDE)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, Optional, Sequence

from .config import (
    HUMANLIKE_KEYS, apply_preset, inject_v23_default_env,
    normalize_preset, preset_snapshot,
)
from .gpu.vram_arena import (
    AUTO_VRAM_GUARD_DEFAULT_GB, clamp_vram_limit_gb,
)
from .core.beta_code_verifier import (
    BetaCodeLicensePolicy, load_saved_code, save_activated_code, verify_beta_code,
)
from .core.constraints import ConstraintsSet
from .core.license_guard import DevUnrestrictedPolicy
from .core.plugin_bus import load_open_engine_contracts
from .drc.exact_drc import check_board_drc
# v2.2 Plan A: the closed default engine (`gpurouter.engine`) is an optional
# attachment.  In a pure open-source checkout the CLI (arena included) must
# still run; the engine contracts fall back to the bundled
# `engines/reference_stub` example engine.  With the official engine installed
# this import is unchanged and nothing below takes effect.
try:
    from .engine._drc_local import publishable_drc_summary
    from .engine.pipeline import EngineConfig, RoutingEngine, create_default_bus
except ImportError:  # pure open-source checkout: no gpurouter/engine
    _open_contracts = load_open_engine_contracts()
    if _open_contracts is not None:
        EngineConfig, RoutingEngine, create_default_bus = _open_contracts
    else:
        EngineConfig = RoutingEngine = create_default_bus = None

    def publishable_drc_summary(drc_report, *args, **kwargs):
        """Closed report-layer guard absent: the stub result carries no
        closed-referee report, so publish ``None`` (never a fake pass)."""
        return None
from .gpu.context import ComputeContext
from .io.ses_io import export_ses, load_ses
from .telemetry import reset_progress
from .ui_server import beta_gate_enabled  # single source of truth with local service


def cmd_hw(_args: argparse.Namespace) -> int:
    ctx = ComputeContext(prefer_gpu=True)
    snap = ctx.telemetry_snapshot().to_dict()
    print(json.dumps(snap, indent=2, ensure_ascii=False))
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    bus = create_default_bus()
    board = bus.load_board(args.input)
    cs = ConstraintsSet.from_board_defaults(board)
    if args.constraints:
        cs.apply_json_overrides(args.constraints, board)
    else:
        cs.compile_electrical(board)
    power_nets = [
        {"net": n, "role": c.role, "target_width_mil": c.target_width_mil, "min_vias": c.min_parallel_vias}
        for n, c in cs.per_net.items()
        if c.role in ("power", "ground", "diff_pair")
    ]
    out = {
        "board": board.summary_dict(),
        "special_nets_sample": power_nets[:15],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_audit_ses(args: argparse.Namespace) -> int:
    bus = create_default_bus()
    board = bus.load_board(args.board)
    res, warnings = load_ses(args.ses, board)
    rep = check_board_drc(board, res, include_fixed=False)
    out = {
        "board": board.name,
        "ses": args.ses,
        "ses_warnings_count": len(warnings),
        "ses_warnings_sample": warnings[:10],
        "tracks_loaded": len(res.tracks),
        "vias_loaded": len(res.vias),
        "drc": rep.summary_dict(),
        "sample_violations": [v.__dict__ for v in rep.violations[:12]],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def _make_cli_progress_printer(enabled: bool):
    """Return a throttled callback that redraws a single-line progress bar."""
    if not enabled:
        return None
    state = {"last": 0.0}

    def _on_change(snap) -> None:
        now = time.monotonic()
        if now - state["last"] < 0.3:
            return
        state["last"] = now
        width = 28
        filled = int(width * max(0.0, min(100.0, snap.overall_pct)) / 100.0)
        bar = "#" * filled + "-" * (width - filled)
        extra = ""
        if snap.phase == "pathfinder":
            extra = (f" it {snap.iteration}/{snap.max_iters}"
                     f" net {snap.routed_done}/{snap.routed_total}"
                     f" conf {snap.conflicts}")
            if snap.eta_sec is not None:
                extra += f" eta {snap.eta_sec:.0f}s"
        sys.stderr.write(
            f"\r[{bar}] {snap.overall_pct:5.1f}% {snap.phase:<12}{extra}   "
        )
        sys.stderr.flush()

    return _on_change


def _preset_overrides_from_args(args: argparse.Namespace) -> Dict[str, str]:
    """Collect explicit per-switch overrides from ``--set KEY=VALUE``."""
    out: Dict[str, str] = {}
    for item in getattr(args, "preset_set", None) or ():
        if "=" not in item:
            raise ValueError(f"--set 需要 KEY=VALUE 形式：{item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key.startswith("GPUROUTER_"):
            raise ValueError(f"--set 仅支持 GPUROUTER_* 变量：{key!r}")
        out[key] = value.strip()
    return out


def cmd_route(args: argparse.Namespace) -> int:
    try:
        preset = normalize_preset(getattr(args, "preset", None))
        overrides = _preset_overrides_from_args(args)
        # An explicit `GPUROUTER_*=0` in the inherited environment beats the
        # preset (which otherwise clears inherited switches for byte-identical
        # reference runs); `--set` still wins over both.
        if preset != "reference":
            for key in HUMANLIKE_KEYS:
                if key not in overrides and key in os.environ:
                    overrides[key] = os.environ[key]
        raw_vram_gb = getattr(args, "vram_limit_gb", None)
        vram_gb = clamp_vram_limit_gb(raw_vram_gb) if raw_vram_gb is not None else None
        overrides = inject_v23_default_env(
            overrides,
            vram_limit_gb=vram_gb,
            inherited_env=os.environ,
        )
        active_env = apply_preset(preset, overrides)
    except ValueError as exc:
        print(f"[preset] {exc}", file=sys.stderr)
        return 2
    cfg = EngineConfig(
        pitch_mil=args.pitch,
        via_cost=args.via_cost,
        prefer_gpu=(not args.cpu),
        max_nets_limit=args.max_nets,
        post_smooth=bool(getattr(args, "smooth", False)),
        fpc_mode=bool(getattr(args, "fpc_mode", False)),
        corner_style=str(getattr(args, "corner_style", "45") or "45"),
        dfm_safe=bool(getattr(args, "dfm_safe", True)),
        speed_mode=str(getattr(args, "speed_mode", "quality") or "quality"),
    )
    # Beta-code gate is OFF by default for everyone (CLI and local service
    # agree): invite codes are a reserved lever until open source. Turn it on
    # explicitly with --require-beta-code or GPUROUTER_REQUIRE_BETA_CODE=1.
    # --dev-mode stays as an unconditional no-gate escape hatch (unchanged).
    if getattr(args, "dev_mode", False) or not beta_gate_enabled(
        getattr(args, "require_beta_code", False)
    ):
        policy = DevUnrestrictedPolicy()
    else:
        policy = BetaCodeLicensePolicy(beta_code=args.beta_code or load_saved_code())
    show_progress = bool(getattr(args, "progress", True)) and sys.stderr.isatty()
    tracker = reset_progress(on_change=_make_cli_progress_printer(show_progress))
    if RoutingEngine is None:
        print(
            "[gpurouter] 闭源默认引擎未安装且 engines/reference_stub 回退不可用，"
            "无法路由；请安装 GPURouter-v*.Setup.exe，或下载 "
            "gpurouter-default-engine-cp312-win_amd64.zip 解压到 gpurouter/ 目录。",
            file=sys.stderr,
        )
        return 2
    eng = RoutingEngine(config=cfg, license_policy=policy, progress=tracker)
    board = eng.bus.load_board(args.input)
    if getattr(args, "dfm_audit", False):
        from .dfm_rules import audit_board
        rep = audit_board(board).as_dict()
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep.get("ok") else 2
    if getattr(args, "auto_pour_nets", False):
        board.pour_nets = {pr.net for pr in board.pour_regions}
    cs = ConstraintsSet.from_board_defaults(board)
    if args.constraints:
        cs.apply_json_overrides(args.constraints, board)
    result = eng.route_board(board, cs)
    if show_progress:
        sys.stderr.write("\n")
        sys.stderr.flush()
    ses_stats = export_ses(args.output, board, result)
    out = {
        "board": board.summary_dict(),
        "preset": preset,
        "preset_env": active_env,
        "ses": ses_stats,
        "telemetry": result.telemetry,
        "progress": tracker.as_dict(),
        # Report-layer guard: never publish a projected / artificial-zero
        # report as a whole-board clearance pass (integration-time protection).
        "drc": publishable_drc_summary(result.drc_report) if result.drc_report else None,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_activate(args: argparse.Namespace) -> int:
    ok, msg, meta = verify_beta_code(args.code)
    print(msg)
    if not ok:
        return 2
    key_file = save_activated_code(args.code)
    print(f"授权已保存：{key_file}（hash {meta.get('hash_prefix', '')}）")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpurouter", description="GPU Multi-Width PCB Autorouter Microkernel")
    p.add_argument("--dev-mode", action="store_true", help="仅限本地开发：无条件绕过内测码门禁（行为不变）")
    p.add_argument("--beta-code", default=None, help="GitHub 内测码（等同 activate 后保存在用户目录的码）")
    p.add_argument("--require-beta-code", action="store_true",
                   help="显式开启内测码门禁（默认关闭；等同 GPUROUTER_REQUIRE_BETA_CODE=1）")
    p.add_argument("--preset", default="reference", choices=("reference", "humanlike"),
                   help="布线模式预设：reference=标准参照（默认，全开关 0）；humanlike=像人布 P1")
    p.add_argument("--set", dest="preset_set", action="append", metavar="GPUROUTER_KEY=VALUE",
                   help="显式覆盖单个 P1/P3 开关，可重复；环境变量 GPUROUTER_* 同样生效")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa2 = sub.add_parser("activate", help="校验并保存 GitHub 内测码到 ~/.gpurouter/beta_license.key")
    pa2.add_argument("code", help="内测码，例如 GPUR-XXXX-XXXX-XXXX")

    sub.add_parser("hw", help="Inspect GPU/CPU telemetry & CUDA readiness")

    pi = sub.add_parser("info", help="Inspect BoardIR & compiled electrical constraints")
    pi.add_argument("-i", "--input", required=True, help="Path to EasyEDA board.json or Specctra .dsn")
    pi.add_argument("-c", "--constraints", help="Optional electrical constraints JSON")

    pa = sub.add_parser("audit-ses", help="Run exact offline Shapely DRC & connectivity audit on a .ses file")
    pa.add_argument("-b", "--board", required=True, help="Path to board.json or .dsn")
    pa.add_argument("-s", "--ses", required=True, help="Path to .ses file")

    pr = sub.add_parser("route", help="Run routing pipeline and export .ses")
    pr.add_argument("-i", "--input", required=True, help="Path to board.json or .dsn")
    pr.add_argument("-o", "--output", required=True, help="Output .ses path")
    pr.add_argument("-c", "--constraints", help="Optional electrical constraints JSON")
    pr.add_argument("--pitch", type=float, default=2.5, help="Grid pitch in mil (default: 2.5)")
    pr.add_argument("--via-cost", type=float, default=45.0, help="Via transition cost in mil")
    pr.add_argument("--max-nets", type=int, default=None, help="Optional cap on number of nets")
    pr.add_argument("--cpu", action="store_true", help="Force CPU fallback instead of CUDA GPU")
    pr.add_argument("--smooth", action="store_true", help="Enable post-route smoothing & via reduction")
    pr.add_argument("--auto-pour-nets", action="store_true", help="Treat every detected copper pour as a plane net")
    pr.add_argument("--fpc-mode", action="store_true", help="FPC mode: no long diagonal shortcuts / bend-area vias")
    pr.add_argument("--dfm-safe", dest="dfm_safe", action="store_true", default=True,
                    help="S5-6: clamp rules up to the real factory process floor (default: on)")
    pr.add_argument("--no-dfm-safe", dest="dfm_safe", action="store_false",
                    help="S5-6: disable the DFM-Safe floor lock (NOT recommended for production)")
    pr.add_argument("--speed-mode", choices=("speed", "quality"), default="quality",
                    help="S5-6: 'speed' = quick layout sanity check, 'quality' = final board (default)")
    pr.add_argument("--dfm-audit", action="store_true",
                    help="S5-6: only print the DFM floor audit for this board, then exit")
    pr.add_argument("--corner-style", choices=("45", "90"), default="45",
                    help="拐角风格：45 = 45° 倒角 + 快捷弦；90 = 仅正交拐角")
    pr.add_argument("--vram-limit-gb", type=float, default=None,
                    help="显存上限 GB（1-124，默认 6；超出实际显存风险自负）")
    pr.add_argument("--no-progress", dest="progress", action="store_false", default=True,
                    help="关闭 CLI 实时进度条（非 TTY 时自动关闭）")

    pm = sub.add_parser("mcp", help="启动独立标准 MCP Server（MITNC-1.0 · 禁止 Claude / Anthropic）")
    pm.add_argument("--transport", dest="mcp_transport", choices=("stdio", "http"), default="stdio",
                    help="stdio（默认）或仅 127.0.0.1 的 streamable HTTP/SSE")
    pm.add_argument("--host", dest="mcp_host", default="127.0.0.1", help="HTTP 绑定地址（仅回环）")
    pm.add_argument("--port", dest="mcp_port", type=int, default=18765, help="HTTP 端口（默认 18765）")
    pm.add_argument("--print-config", action="store_true",
                    help="打印当前机器动态生成的接入命令、JSON 配置与 AI 调用指引")

    pv = sub.add_parser("arena", help="算法擂台：在公开基准板上对比社区引擎与默认引擎（MITNC-1.0）")
    arena_sub = pv.add_subparsers(dest="arena_cmd", required=True)
    par = arena_sub.add_parser("run", help="跑一次打擂并输出确定性 JSON + Markdown 成绩单")
    par.add_argument("--engine", required=True, help="待测引擎 engine_id（如 reference-stub）")
    par.add_argument("--baseline", default="gpurouter-default", help="基线引擎 engine_id（默认 gpurouter-default）")
    par.add_argument("--boards", default="RP2040_4L_MIT,M2", help="逗号分隔的公开板 id（默认 RP2040_4L_MIT,M2）")
    par.add_argument("--max-iters", type=int, default=6, help="双方统一的寻路轮次上限（默认 6）")
    par.add_argument("--pitch", type=float, default=10.0, help="双方统一的布线网格 pitch（mil，默认 10，纯 CPU 可复现）")
    par.add_argument("--prefer-gpu", action="store_true", help="允许引擎使用 GPU（默认纯 CPU，保证可复现）")
    par.add_argument("--out-dir", default=None, help="成绩单输出目录（默认 benchmarks/arena/results/<run_id>）")

    pab = arena_sub.add_parser("bench", help="三级秒级打分：smoke 内置合成微套件 / fast 单公开板 / full 全部公开板")
    pab.add_argument("--engine", required=True, help="待测引擎 engine_id（如 reference-stub）")
    pab.add_argument("--tier", "--suite", dest="tier", default="smoke", choices=("smoke", "fast", "full"),
                     help="打分级（默认 smoke）：smoke=合成五场景秒级套件 / fast=单公开板 / full=全部公开板")
    pab.add_argument("--baseline", default="gpurouter-default", help="基线引擎 engine_id（默认 gpurouter-default）")
    pab.add_argument("--max-iters", type=int, default=None,
                     help="寻路轮次上限（默认 smoke=2，fast/full=6，与 arena run 一致）")
    pab.add_argument("--pitch", type=float, default=10.0, help="布线网格 pitch（mil，默认 10，纯 CPU 可复现）")
    pab.add_argument("--prefer-gpu", action="store_true", help="允许引擎使用 GPU（默认纯 CPU）")
    pab.add_argument("--json", action="store_true", help="输出确定性 JSON 计分卡到 stdout")
    pab.add_argument("--out", default=None, help="可选：JSON 计分卡落盘路径（UTF-8）")

    pai = arena_sub.add_parser("init", help="一键脚手架：生成可直接跑 arena bench 的外部算法插件模板")
    pai.add_argument("dir", help="目标目录（写入 engine.py + README.md）")
    pai.add_argument("--name", default=None, help="算法 engine_id（默认取目录名，需匹配 [A-Za-z0-9][A-Za-z0-9_.-]*)")
    pai.add_argument("--force", action="store_true", help="覆盖已存在的 engine.py / README.md")
    pai.add_argument("--json", action="store_true", help="输出机读 JSON 结果到 stdout")

    pam = arena_sub.add_parser(
        "mcp", help="启动独立 Arena MCP Server（AI 算法 SDK 工具；MITNC-1.0 · 禁止 Claude / Anthropic）")
    pam.add_argument("--transport", dest="arena_mcp_transport", choices=("stdio", "http"), default="stdio",
                     help="stdio（默认）或仅 127.0.0.1 的 HTTP")
    pam.add_argument("--host", dest="arena_mcp_host", default="127.0.0.1", help="HTTP 绑定地址（仅回环）")
    pam.add_argument("--port", dest="arena_mcp_port", type=int, default=18766, help="HTTP 端口（默认 18766）")
    return p


def cmd_mcp(args: argparse.Namespace) -> int:
    """Launch the independent MCP server or print dynamic access configuration."""
    from . import mcp_server

    return mcp_server.main([
        "--transport", args.mcp_transport,
        "--host", args.mcp_host,
        "--port", str(args.mcp_port),
    ] + (["--print-config"] if args.print_config else []))


def cmd_arena_mcp(args: argparse.Namespace) -> int:
    """Launch the independent Arena MCP server (AI algorithm SDK tools)."""
    from . import arena_mcp

    return arena_mcp.main([
        "--transport", args.arena_mcp_transport,
        "--host", args.arena_mcp_host,
        "--port", str(args.arena_mcp_port),
    ])


def cmd_arena_init(args: argparse.Namespace) -> int:
    """`gpurouter arena init` — one-command external algorithm scaffold."""
    from .arena_sdk.scaffold import scaffold_algorithm

    try:
        result = scaffold_algorithm(args.dir, name=args.name, force=bool(args.force))
    except ValueError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"arena init 失败：{exc}")
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=1))
    else:
        print(f"已生成算法脚手架：{result['engine_id']}")
        for path in result["files"]:
            print(f"  - {path}")
        for step in result["next_steps"]:
            print(f"下一步：{step}")
    return 0


def cmd_arena_bench(args: argparse.Namespace) -> int:
    """`gpurouter arena bench` — three-tier deterministic engine scorecard."""
    import sys as _sys
    from pathlib import Path as _Path

    repo_root = _Path(__file__).resolve().parents[1]
    if str(repo_root) not in _sys.path:
        _sys.path.insert(0, str(repo_root))
    try:
        from benchmarks.arena.bench import render_human, run_bench, scorecard_json
    except ImportError as exc:
        print(f"arena bench 不可用（需在源码仓内运行）：{exc}")
        return 1
    scorecard, exit_code = run_bench(
        engine_id=args.engine,
        tier=args.tier,
        baseline_id=args.baseline,
        max_iters=args.max_iters,
        prefer_gpu=args.prefer_gpu,
        pitch_mil=args.pitch,
        out_path=_Path(args.out) if args.out else None,
    )
    if args.json:
        print(scorecard_json(scorecard))
    else:
        print(render_human(scorecard))
    return exit_code


def cmd_arena_run(args: argparse.Namespace) -> int:
    """`gpurouter arena run` — public-board engine comparison scorecards."""
    import sys as _sys
    from pathlib import Path as _Path

    repo_root = _Path(__file__).resolve().parents[1]
    if str(repo_root) not in _sys.path:
        _sys.path.insert(0, str(repo_root))
    try:
        from benchmarks.arena.runner import run_arena
    except ImportError as exc:
        print(f"arena runner 不可用（需在源码仓内运行）：{exc}")
        return 1
    report_dir = run_arena(
        engine_id=args.engine,
        baseline_id=args.baseline,
        boards=[b.strip() for b in args.boards.split(",") if b.strip()],
        max_iters=args.max_iters,
        prefer_gpu=args.prefer_gpu,
        pitch_mil=args.pitch,
        out_dir=_Path(args.out_dir) if args.out_dir else None,
    )
    payload = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    return 0 if payload.get("gates", {}).get("all_pass") else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "arena":
        if args.arena_cmd == "run":
            return cmd_arena_run(args)
        if args.arena_cmd == "bench":
            return cmd_arena_bench(args)
        if args.arena_cmd == "init":
            return cmd_arena_init(args)
        if args.arena_cmd == "mcp":
            return cmd_arena_mcp(args)
        parser.error(f"未知的 arena 子命令：{args.arena_cmd}")
        return 1
    dispatch = {
        "hw": cmd_hw,
        "info": cmd_info,
        "audit-ses": cmd_audit_ses,
        "route": cmd_route,
        "activate": cmd_activate,
        "mcp": cmd_mcp,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
