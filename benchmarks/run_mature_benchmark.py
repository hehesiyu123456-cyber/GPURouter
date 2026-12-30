"""S2-3 · 成熟板「剥线重布」离线评测（第一批磁盘快照）。

对已剥除全部走线/过孔的成熟板快照执行 GPU 从零重布，输出 SES 与离线 ExactDRC，
汇总到 benchmarks/out/mature_benchmark_summary.{md,json}。

用法：
    python benchmarks/run_mature_benchmark.py                # 全部第一批板
    python benchmarks/run_mature_benchmark.py --only hs      # 单板
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core import ConstraintsSet
from gpurouter.drc import check_board_drc
try:
    from gpurouter.engine import EngineConfig, RoutingEngine
    from gpurouter.engine._drc_local import assert_publishable_drc, publishable_drc_summary
except ImportError:  # pure open-source checkout: no closed default engine
    EngineConfig = RoutingEngine = None
    assert_publishable_drc = publishable_drc_summary = None
from gpurouter.io import export_ses, load_ses
from benchmarks import input_manifest  # noqa: E402

DATA = os.path.join(ROOT, "benchmarks", "data")
OUT = os.path.join(ROOT, "benchmarks", "out")
SUMMARY_JSON = os.path.join(OUT, "mature_benchmark_summary.json")
SUMMARY_MD = os.path.join(OUT, "mature_benchmark_summary.md")

# S5 任务 B: the two six-board inputs now resolve from benchmarks/data.  The
# legacy B1..B7 boards remain external D: fixtures (out of scope for this
# task) and are reported unavailable when their paths do not exist.
BOARDS = [
    ("hs_huangshan_4L", "hs_huangshan_4L_board.json", "立创·黄山派 SF32LB52 开发板"),
    ("mb1_6L", "mb1_6L_board.json", "SAC1-v9 主板1 (QFN-60 0.4mm)"),
    ("B1r_2L", r"D:\功放\.tmp\B1r.json", "桌面音频中心 B1"),
    ("B3r_4L", r"D:\功放\.tmp\B3r.json", "桌面音频中心 B3"),
    ("B4r_4L", r"D:\功放\.tmp\B4r.json", "桌面音频中心 B4"),
    ("B5r_2L", r"D:\功放\.tmp\B5r.json", "桌面音频中心 B5"),
    ("B7r_2L", r"D:\功放\.tmp\B7r.json", "桌面音频中心 B7"),
    ("b2_4L", r"D:\功放\.tmp\b2-board.json", "桌面音频中心 b2"),
]


def run_one(eng: RoutingEngine, tag: str, path: str, title: str, pitch: float, max_iters: int) -> dict:
    row = {"board": tag, "title": title, "source": path, "status": "running"}
    t0 = time.perf_counter()
    try:
        b = eng.bus.load_board(path)
        cs = ConstraintsSet.from_board_defaults(b)
        cs.compile_electrical(b)
        res = eng.route_board(b, cs)

        os.makedirs(OUT, exist_ok=True)
        ses = os.path.join(OUT, f"{tag}.ses")
        export_ses(ses, b, res)
        rt_res, warn = load_ses(ses, b)
        drc = check_board_drc(b, rt_res, include_fixed=False)
        # Report-layer guard: refuse to compute red-line numbers from a
        # projected / artificial-zero DRC report.
        assert_publishable_drc(drc)
        rt = res.telemetry["routing"]
        sub = drc.sub_counts
        row.update({
            "status": "done",
            "layers": b.num_layers,
            "pads": len(b.pads),
            "nets": len(b.routable_nets()),
            "routable_pads": sum(len(v) for v in b.routable_nets().values()),
            "pre_existing_tracks": len(b.fixed_tracks),
            "pre_existing_vias": len(b.fixed_vias),
            "pitch_mil": pitch,
            "max_iters": max_iters,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "completion_pct": rt["completion_pct"],
            "routed_tasks": rt["routed_tasks"],
            "total_tasks": rt["total_tasks"],
            "unrouted_pairs": len(res.unrouted_pairs),
            "fanout": rt["fanout"],
            "c3": rt["c3_multi_width"],
            "ses_tracks": len(rt_res.tracks),
            "ses_vias": len(rt_res.vias),
            "ses_warnings": len(warn),
            # Report-layer guard: never publish a projected DRC as a red-line pass.
            "drc": publishable_drc_summary(drc),
            # 任务书红线三项
            "clearance_error": sub.get("Clearance Error", 0) + drc.counts.get("Clearance Error", 0),
            "dangling_copper": sub.get("Dangling Copper", 0),
            "ses_warnings_ok": len(warn) == 0,
        })
        row["redline_pass"] = (
            row["clearance_error"] == 0 and row["dangling_copper"] == 0 and row["ses_warnings_ok"]
        )
    except Exception as e:
        row.update({"status": "error", "error": str(e), "trace": traceback.format_exc()[-800:]})
    return row


def write_summary(rows: list) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    lines = [
        "# 成熟板剥线重布评测汇总（离线 ExactDRC）",
        "",
        "> 全部板卡 `pre_existing_tracks == 0`（已剥线），由 GPU 引擎从零重布。",
        "> 红线：`Clearance Error == 0` 且 `Dangling Copper == 0` 且 `ses_warnings == 0`。",
        "",
        "| 板卡 | 层 | 焊盘 | 网 | 连接 | 耗时(s) | 布通率 | SES线/孔 | Clearance | Dangling | 警告 | 红线 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.get("status") == "unavailable":
            lines.append(
                f"| {r['board']} | - | - | - | - | - | unavailable | - | - | - | - | "
                f"⏸ {r.get('reason', '输入缺失')[:60]} |"
            )
            continue
        if r.get("status") != "done":
            lines.append(f"| {r['board']} | - | - | - | - | - | ERROR | - | - | - | - | ❌ {r.get('error','')[:40]} |")
            continue
        lines.append(
            f"| {r['board']} | {r['layers']} | {r['pads']} | {r['nets']} | {r['total_tasks']} | "
            f"{r['elapsed_sec']} | {r['completion_pct']}% ({r['routed_tasks']}/{r['total_tasks']}) | "
            f"{r['ses_tracks']}/{r['ses_vias']} | {r['clearance_error']} | {r['dangling_copper']} | "
            f"{r['ses_warnings']} | {'✅' if r['redline_pass'] else '❌'} |"
        )
    lines.append("")
    lines.append("## 加宽与扇出统计")
    lines.append("")
    lines.append("| 板卡 | via-in-pad | 逃逸桩 | 加宽段 | 加宽回退 | 并联孔 |")
    lines.append("|---|---|---|---|---|---|")
    for r in rows:
        if r.get("status") != "done":
            continue
        fo, c3 = r["fanout"], r["c3"]
        lines.append(
            f"| {r['board']} | {fo.get('via_in_pad',0)} | {fo.get('escape_stubs_placed',0)} | "
            f"{c3.get('segments_widened',0)} | {c3.get('widening_reverted_by_exact_drc',0)} | "
            f"{c3.get('parallel_vias_added',0)} |"
        )
    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    if RoutingEngine is None:
        print(
            "[gpurouter] 闭源默认引擎未安装（gpurouter/engine 不在本检出中）："
            "mature benchmark 需要真实引擎，无法运行。请安装 GPURouter-v*.Setup.exe "
            "或下载 gpurouter-default-engine-cp312-win_amd64.zip 解压到 gpurouter/。",
            file=sys.stderr,
        )
        raise SystemExit(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只跑板卡 tag 的子串，如 hs / mb1 / B5r")
    ap.add_argument("--pitch", type=float, default=2.0)
    ap.add_argument("--max-iters", type=int, default=8)
    args = ap.parse_args()

    boards = [x for x in BOARDS if not args.only or args.only.lower() in x[0].lower()]
    if not boards:
        print(f"no board matched --only={args.only}", flush=True)
        return

    eng = RoutingEngine(EngineConfig(pitch_mil=args.pitch, max_iters=args.max_iters,
                                     prefer_gpu=True, run_exact_drc=False, strict_legalize=True))
    rows = []
    for tag, path, title in boards:
        # S5 任务 B: hs/mb1 resolve via benchmarks/data and the shared manifest;
        # never silently use the old out-of-repo D: dump.
        check = input_manifest.check_input(tag)
        if tag in ("hs_huangshan_4L", "mb1_6L"):
            if check["availability"] != "available":
                row = {
                    "board": tag, "title": title, "status": "unavailable",
                    "source": check.get("path"), "input": check,
                    "reason": check["reason"],
                    "recapture_command": check.get("recapture_command"),
                    "legacy_path": check.get("legacy_path"),
                }
                rows.append(row)
                write_summary(rows)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                continue
            path = check["path"]
        if not os.path.exists(path):
            rows.append({"board": tag, "title": title, "status": "error", "error": f"missing: {path}"})
            write_summary(rows)
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
            continue
        row = run_one(eng, tag, path, title, args.pitch, args.max_iters)
        rows.append(row)
        write_summary(rows)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print("ALL DONE ->", SUMMARY_MD, flush=True)


if __name__ == "__main__":
    main()
