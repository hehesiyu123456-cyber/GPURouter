"""cProfile harness for the mature-board routing engine.

Wraps ``benchmarks.run_mature_vs_manual.run_one`` with cProfile, stores raw
profiles under ``benchmarks/out/`` and writes a merged pstats report.

Usage:
    python benchmarks/profile_engine.py --only M2
    python benchmarks/profile_engine.py --only M3 --only M4
"""
from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from benchmarks.run_mature_vs_manual import BOARDS, run_one  # noqa: E402

OUT = os.path.join(ROOT, "benchmarks", "out")
REPORT = os.path.join(OUT, "cprofile_report.md")


def profile_board(tag: str, max_iters_override: int | None = None,
                  max_nets_limit: int | None = None) -> tuple[str, str]:
    """Profile a single board and return (profile path, pstats top-30 text)."""
    cfg = next((b for b in BOARDS if b["tag"].lower() == tag.lower()), None)
    if cfg is None:
        raise ValueError("unknown board tag: " + tag)
    os.makedirs(OUT, exist_ok=True)
    prof_path = os.path.join(OUT, f"cprofile_{tag}.prof")
    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    try:
        row = run_one(
            cfg, 2.0,
            int(max_iters_override if max_iters_override is not None else cfg.get("max_iters", 6)),
            strict_legalize=True,
            fpc_mode=bool(cfg.get("fpc", False)),
            max_nets_limit=max_nets_limit,
        )
    finally:
        profiler.disable()
    wall = time.perf_counter() - t0
    profiler.dump_stats(prof_path)
    buf = io.StringIO()
    stats = pstats.Stats(profiler, stream=buf)
    stats.strip_dirs().sort_stats("cumulative").print_stats(30)
    text = buf.getvalue()
    header = (
        f"## {tag} · cProfile 累计耗时 Top 30\n\n"
        f"- 墙钟时间: {wall:.2f}s (含 cProfile 开销)\n"
        f"- 原始 profile: `benchmarks/out/cprofile_{tag}.prof`\n"
        f"- 运行状态: {row.get('status')} / 布通率 {row.get('gpu', {}).get('completion_pct')}%\n\n"
        "```text\n" + text + "```\n"
    )
    return header, prof_path


def append_report(headers: list[str]) -> None:
    """Append board profiles to the shared markdown report."""
    os.makedirs(OUT, exist_ok=True)
    title = "# S6-2 引擎 cProfile 热点剖析\n\n"
    body = title + "\n".join(headers)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", required=True, help="Board tag, repeatable")
    ap.add_argument("--max-iters", type=int, default=None, help="Override iteration budget")
    ap.add_argument("--max-nets", type=int, default=None,
                    help="Cap nets routed (for fast hotspot profiling; results are NOT a full-board benchmark)")
    args = ap.parse_args()
    headers: list[str] = []
    for tag in args.only:
        print(f"[cProfile] {tag} ...", flush=True)
        header, path = profile_board(tag, args.max_iters, args.max_nets)
        headers.append(header)
        print(f"[cProfile] {tag} -> {path}", flush=True)
        append_report(headers)


if __name__ == "__main__":
    main()
