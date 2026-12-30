"""S5-2 · 6-board quality收口 A/B (via count, differential skew, zero DRC).

Run with the Python 3.12 interpreter that has CuPy/Shapely:
    C:\\Users\\1\\AppData\\Local\\Programs\\Python\\Python312\\python.exe benchmarks/run_s5_quality_ab.py

GPU rule: one routing process at a time. Output goes to
``benchmarks/out/s5_quality_ab.{json,md}``.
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

from gpurouter.core import ConstraintsSet  # noqa: E402
from gpurouter.drc import check_board_drc  # noqa: E402
try:
    from gpurouter.engine import EngineConfig, RoutingEngine  # noqa: E402
    from gpurouter.engine.si_audit import audit_si  # noqa: E402
except ImportError:  # pure open-source checkout: no closed default engine
    EngineConfig = RoutingEngine = None
    audit_si = None
from gpurouter.io import export_ses, load_ses  # noqa: E402
from benchmarks import input_manifest  # noqa: E402

OUT = os.path.join(ROOT, "benchmarks", "out")
JSON_PATH = os.path.join(OUT, "s5_quality_ab.json")
MD_PATH = os.path.join(OUT, "s5_quality_ab.md")
DATA = os.path.join(ROOT, "benchmarks", "data")

# Baseline via counts from the 2026-12-06 evaluation (hand-routed in parens).
# S5 任务 B: paths resolved from benchmarks/data via the shared manifest; no
# out-of-repo D: path is used as an input.  hs/mb1 are intentionally absent
# until re-captured with `easyeda pcb dump --include-copper`.
BOARDS = [
    # Faster boards first: the report is flushed after every board so an
    # over-time board (M1) does not discard all completed measurements.
    ("hs_huangshan_4L", "hs_huangshan_4L_board.json", 460, 0, 0.0),
    ("mb1_6L", "mb1_6L_board.json", 428, 199, 0.0),
    ("M2", "m2_cyberduck_board.json", 67, 197, 100.0),
    ("M3", "m3_rk3566_nas_board.json", 1028, 0, 87.0),
    ("M4", "m4_taishan_rk3566_board.json", 2065, 0, 91.0),
    ("M1", "m1_taishan_palm_board.json", 243, 154, 97.0),
]


def run_one(tag: str, dump_name: str, via_base: int, via_manual: int, completion_base: float) -> dict:
    check = input_manifest.check_input(tag)
    path = check.get("path") or os.path.join(DATA, dump_name)
    print(f"[START {tag}] {path}", flush=True)
    row = {
        "board": tag, "source": path, "status": "running",
        "input": check,
        "baseline_vias": via_base, "manual_vias": via_manual,
        "baseline_completion_pct": completion_base,
    }
    if check["availability"] != "available":
        row.update({
            "status": "unavailable",
            "reason": check["reason"],
            "recapture_command": check.get("recapture_command"),
            "legacy_path": check.get("legacy_path"),
        })
        return row
    t0 = time.perf_counter()
    try:
        eng = RoutingEngine(EngineConfig(
            pitch_mil=2.0, max_iters=8, prefer_gpu=True,
            run_exact_drc=False, strict_legalize=True, post_smooth=True,
        ))
        b = eng.bus.load_board(path)
        cs = ConstraintsSet.from_board_defaults(b)
        cs.compile_electrical(b)
        res = eng.route_board(b, cs)

        os.makedirs(OUT, exist_ok=True)
        ses = os.path.join(OUT, f"s5_{tag}.ses")
        export_ses(ses, b, res)
        rt_res, warn = load_ses(ses, b)
        drc = check_board_drc(b, rt_res, include_fixed=False)
        sub = drc.sub_counts
        si = audit_si(b, cs, rt_res)
        rt = res.telemetry["routing"]
        sm = res.telemetry.get("post_smooth", {})

        row.update({
            "status": "done",
            "layers": b.num_layers,
            "pads": len(b.pads),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "routing_elapsed_sec": rt.get("elapsed_sec"),
            "completion_pct": rt["completion_pct"],
            "routed_tasks": rt["routed_tasks"],
            "total_tasks": rt["total_tasks"],
            "vias_before": sm.get("vias_before", len(res.vias)),
            "vias_after": len(rt_res.vias),
            "vias_removed": sm.get("vias_removed", 0),
            "length_before_mm": sm.get("length_before_mm", 0.0),
            "length_after_mm": sm.get("length_after_mm", 0.0),
            "length_reduction_pct": sm.get("length_reduction_pct", 0.0),
            "ses_warnings": len(warn),
            "clearance_error": sub.get("Clearance Error", 0) + drc.counts.get("Clearance Error", 0),
            "dangling_copper": sub.get("Dangling Copper", 0),
            "unconnected_pin": sub.get("Unconnected Pin", 0),
            "diff_pairs_total": si.get("diff_pairs_total", 0),
            "diff_pairs_ok": si.get("diff_pairs_within_5mil", 0),
            # si_audit returns None when there are no differential pairs; keep
            # the None rather than defaulting to 0.0, which would invent data.
            "diff_skew_pass_rate_pct": si.get("diff_skew_pass_rate_pct"),
            "diff_skew_samples_mil": si.get("diff_skew_samples_mil", {}),
            "trombones": sm.get("diff_skew", {}).get("trombones", 0),
            "redline_pass": (
                sub.get("Clearance Error", 0) + drc.counts.get("Clearance Error", 0) == 0
                and sub.get("Dangling Copper", 0) == 0
                and len(warn) == 0
            ),
        })
    except Exception as exc:  # keep the report complete even if one board fails
        row.update({"status": "error", "error": str(exc), "trace": traceback.format_exc()[-700:]})
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def _diff_skew_text(row: dict) -> str:
    """Render diff-skew rate: None / no pairs -> 无差分对 (never 100% or 0%)."""
    rate = row.get("diff_skew_pass_rate_pct")
    pairs = row.get("diff_pairs_total")
    if rate is None or not pairs:
        return "无差分对"
    return f"{rate:.1f}%"


def _merge_with_existing(rows: list) -> list:
    """Keep earlier board results when the script is re-run with ``--only``."""
    if not os.path.exists(JSON_PATH):
        return rows
    try:
        old = json.load(open(JSON_PATH, encoding="utf-8")).get("boards", [])
    except Exception:
        return rows
    by_tag = {r.get("board"): r for r in old if r.get("board")}
    for r in rows:
        by_tag[r.get("board")] = r
    order = [b[0] for b in BOARDS]
    return sorted(by_tag.values(), key=lambda r: order.index(r["board"]) if r["board"] in order else 99)


def write_report(rows: list) -> None:
    os.makedirs(OUT, exist_ok=True)
    rows = _merge_with_existing(rows)
    with open(JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump({"title": "S5-2 via reduction + diff skew", "boards": rows}, fh, ensure_ascii=False, indent=2)
    lines = [
        "# S5-2 过孔压降 / 差分等长 A/B",
        "",
        "| 板卡 | 布通率 | 过孔(基线→本轮/手工) | 线长 mm | 耗时 s | Clearance | Dangling | warn | 差分对 | Skew达标 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r.get("status") == "unavailable":
            lines.append(
                f"| {r['board']} | unavailable（{r.get('reason', '输入缺失')}） | - | - | - | - | - | - | - | - |"
            )
            continue
        if r.get("status") != "done":
            lines.append(f"| {r['board']} | ERROR | - | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {r['board']} | {r['completion_pct']:.2f}% "
            f"({r['routed_tasks']}/{r['total_tasks']}) "
            f"| {r['baseline_vias']} → {r['vias_after']} (手工 {r['manual_vias']}) "
            f"| {r['length_after_mm']:.1f} | {r['elapsed_sec']:.1f} "
            f"| {r['clearance_error']} | {r['dangling_copper']} | {r['ses_warnings']} "
            f"| {r['diff_pairs_total']} | {_diff_skew_text(r)} |"
        )
    lines.append("")
    with open(MD_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    if RoutingEngine is None:
        print(
            "[gpurouter] 闭源默认引擎未安装（gpurouter/engine 不在本检出中）："
            "S5 quality A/B 需要真实引擎，无法运行。请安装 GPURouter-v*.Setup.exe "
            "或下载 gpurouter-default-engine-cp312-win_amd64.zip 解压到 gpurouter/。",
            file=sys.stderr,
        )
        raise SystemExit(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma separated board tags, e.g. M1,M2,M3,M4")
    args = ap.parse_args()
    wanted = {t.strip() for t in args.only.split(",") if t.strip()}
    boards = [b for b in BOARDS if not wanted or b[0] in wanted]
    rows: list = []
    for tag, dump_name, vb, vm, cb in boards:
        rows.append(run_one(tag, dump_name, vb, vm, cb))
        write_report(rows)  # incremental: keep completed rows even on abort
    print(f"REPORT {MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
