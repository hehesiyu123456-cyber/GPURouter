#!/usr/bin/env python3
"""
GPURouter Contest Benchmark One-Click Reproducer (Item 31)
SPDX-License-Identifier: LicenseRef-MITNC-1.0

Usage:
  python scripts/reproduce_contest_benchmark.py --help
  python scripts/reproduce_contest_benchmark.py --board benchmarks/public_4l_qfn/rp2040_4l_mit.dsn --skip-competitors
  python scripts/reproduce_contest_benchmark.py --board benchmarks/public_4l_qfn/rp2040_4l_mit.dsn --out-dir ./repro_out

What this script does (100% honest, deterministic, read-only on locked files):
  1. Verifies locked files SHA-256 integrity (exact_drc.py / test_framework_c0.py / license_guard.py)
  2. Verifies target DSN SHA-256 and logs board geometry metadata
  3. Runs GPURouter (RTX/CUDA GPU) on the board and exports routed .ses
  4. Reloads the exported .ses cleanly and audits it via LOCKED exact_drc.check_board_drc()
  5. Optionally runs FreeRouting CLI v2.6.0 and/or PCB AutoRouter v1.4807 (unless --skip-competitors)
  6. Outputs a unified 6-dimension JSON + Markdown comparison report.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

EXPECTED_LOCKS = {
    "gpurouter/drc/exact_drc.py": "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16",
    "tests/test_framework_c0.py": "6a82e7d06e63e931e16efc674d40b5045dde97bfc1b98005f0c0c31d1a8c4d75",
    "gpurouter/core/license_guard.py": "c87ea9317fd0af1489d5156f76096ce5d46502fe2492a33e4454fb2745290e16",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_locks(repo_root: Path) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    all_ok = True
    for rel, exp in EXPECTED_LOCKS.items():
        p = repo_root / rel
        if not p.exists():
            results[rel] = {"ok": False, "sha256": None, "reason": "missing"}
            all_ok = False
        else:
            actual = sha256_file(p)
            ok = actual == exp
            results[rel] = {"ok": ok, "sha256": actual, "expected": exp}
            if not ok:
                all_ok = False
    return {"all_ok": all_ok, "files": results}


def compute_geom(tracks: List[Any], vias: List[Any]) -> Dict[str, Any]:
    total_len_mil = 0.0
    bends = 0
    total_segs = 0
    ok_45_90 = 0
    widths: List[float] = []
    for t in tracks:
        pts = list(t.pts)
        widths.append(round(float(t.width), 2))
        for k in range(len(pts) - 1):
            dx = float(pts[k + 1][0]) - float(pts[k][0])
            dy = float(pts[k + 1][1]) - float(pts[k][1])
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-4:
                continue
            total_len_mil += seg_len
            total_segs += 1
            ang = math.degrees(math.atan2(abs(dy), abs(dx))) % 180.0
            dev = min(abs(ang), abs(ang - 45.0), abs(ang - 90.0), abs(ang - 135.0), abs(ang - 180.0))
            if dev <= 5.0:
                ok_45_90 += 1
        for k in range(1, len(pts) - 1):
            dx1 = float(pts[k][0]) - float(pts[k - 1][0])
            dy1 = float(pts[k][1]) - float(pts[k - 1][1])
            dx2 = float(pts[k + 1][0]) - float(pts[k][0])
            dy2 = float(pts[k + 1][1]) - float(pts[k][1])
            l1, l2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
            if l1 > 1e-3 and l2 > 1e-3:
                cos_a = max(-1.0, min(1.0, (dx1 * dx2 + dy1 * dy2) / (l1 * l2)))
                if math.degrees(math.acos(cos_a)) > 20.0:
                    bends += 1
    uw = sorted(set(widths))
    return {
        "wirelength_mm": round(total_len_mil * 0.0254, 3),
        "bends_count": bends,
        "angle_45_90_pct": round((100.0 * ok_45_90 / total_segs) if total_segs else 100.0, 2),
        "track_count": len(tracks),
        "via_count": len(vias),
        "distinct_width_count": len(uw),
        "unique_widths_mil": uw[:16],
    }


def extract_drc(report: Any, warnings: int = 0) -> Dict[str, Any]:
    s = report.summary_dict()
    counts = s.get("counts") or {}
    sub = s.get("sub_counts") or {}
    cl = int(counts.get("Clearance Error", 0) or 0)
    dg = int(sub.get("Dangling Copper", 0) or 0)
    uc = int(sub.get("Unconnected Pin", 0) or 0)
    return {
        "clearance": cl,
        "dangling": dg,
        "unconnected_pins": uc,
        "warnings": int(warnings),
        "exact_drc_label": f"{cl} / {dg} / {int(warnings)}",
        "pass_000": (cl == 0 and dg == 0 and int(warnings) == 0),
    }


def check_layers(board: Any, tracks: List[Any], vias: List[Any]) -> Dict[str, Any]:
    n = len(board.layers)
    bad_t = sum(1 for t in tracks if not (0 <= int(t.layer) < n))
    bad_v = sum(1 for v in vias if not (0 <= int(v.start_layer) <= int(v.end_layer) < n))
    return {"declared_layers": n, "invalid_tracks": bad_t, "invalid_vias": bad_v, "valid": (bad_t == 0 and bad_v == 0)}


def run_competitor_freerouting(
    exe: Path, dsn_path: Path, out_ses: Path, bus: Any, check_board_drc: Any, load_ses: Any, timeout_sec: int
) -> Dict[str, Any]:
    if not exe.exists():
        return {"status": "NOT_INSTALLED", "exe": str(exe)}
    # Copy to ASCII temp dir to avoid Java non-ASCII Windows path exceptions
    with tempfile.TemporaryDirectory(prefix="gpur_fr_") as td:
        tmp_dsn = Path(td) / "board.dsn"
        tmp_ses = Path(td) / "routed.ses"
        shutil.copyfile(dsn_path, tmp_dsn)
        t0 = time.perf_counter()
        timed_out = False
        try:
            proc = subprocess.run(
                [str(exe), "-de", str(tmp_dsn), "-do", str(tmp_ses), "-mp", "20"],
                capture_output=True, text=True, timeout=timeout_sec, encoding="utf-8", errors="replace",
            )
            rc, out_txt, err_txt = proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired:
            timed_out, rc, out_txt, err_txt = True, -9, "", "timeout"
        wall = round(time.perf_counter() - t0, 3)
        if tmp_ses.exists() and tmp_ses.stat().st_size > 100:
            shutil.copyfile(tmp_ses, out_ses)
            b_re = bus.load_board(str(dsn_path))
            ses_res, ses_w = load_ses(str(out_ses), b_re)
            drc = extract_drc(check_board_drc(b_re, ses_res, include_fixed=False), warnings=len(ses_w))
            return {
                "status": "PASS_100" if (drc["pass_000"] and drc["unconnected_pins"] == 0) else "DRC_FAIL",
                "wall_sec": wall, "returncode": rc, "timed_out": timed_out,
                "ses_sha256": sha256_file(out_ses),
                "exact_drc": drc,
                "layer_validity": check_layers(b_re, ses_res.tracks, ses_res.vias),
                "geometry": compute_geom(ses_res.tracks, ses_res.vias),
            }
        return {"status": "TIMEOUT" if timed_out else "ERROR", "wall_sec": wall, "returncode": rc, "detail": (err_txt or out_txt)[-400:]}


def run_competitor_par(
    exe: Path, dsn_path: Path, out_ses: Path, bus: Any, check_board_drc: Any, load_ses: Any, timeout_sec: int
) -> Dict[str, Any]:
    if not exe.exists():
        return {"status": "NOT_INSTALLED", "exe": str(exe)}
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(exe), "-i", str(dsn_path), "-a", "-o", str(out_ses)],
            capture_output=True, text=True, timeout=timeout_sec, encoding="utf-8", errors="replace",
        )
        rc, comb = proc.returncode, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        timed_out = False
    except subprocess.TimeoutExpired:
        rc, comb, timed_out = -9, "timeout", True
    wall = round(time.perf_counter() - t0, 3)
    if out_ses.exists() and out_ses.stat().st_size > 100:
        b_re = bus.load_board(str(dsn_path))
        ses_res, ses_w = load_ses(str(out_ses), b_re)
        drc = extract_drc(check_board_drc(b_re, ses_res, include_fixed=False), warnings=len(ses_w))
        return {
            "status": "PASS_100" if (drc["pass_000"] and drc["unconnected_pins"] == 0) else "DRC_FAIL",
            "wall_sec": wall, "returncode": rc, "timed_out": timed_out,
            "ses_sha256": sha256_file(out_ses),
            "exact_drc": drc,
            "layer_validity": check_layers(b_re, ses_res.tracks, ses_res.vias),
            "geometry": compute_geom(ses_res.tracks, ses_res.vias),
        }
    is_paywall = any(k in comb.lower() for k in ("limit", "upgrade", "pro", "license"))
    return {"status": "PAYWALL_LOCKED" if is_paywall else ("TIMEOUT" if timed_out else "ERROR"), "wall_sec": wall, "returncode": rc, "verbatim_output": comb[:600]}


def write_markdown_report(path: Path, report: Dict[str, Any]) -> None:
    b = report["board"]
    lines = [
        f"# GPURouter 评审复跑六维报告 — `{b['name']}`",
        "",
        f"- **生成时间 (UTC)**: `{report['generated_at_utc']}`",
        f"- **DSN 文件**: `{b['dsn_path']}` (`SHA-256: {b['dsn_sha256']}`)",
        f"- **规模**: {b['layers']} 层 / {b['routable_nets']} 可布线网 / {b['pads']} 焊盘 / {b['mst_connections']} MST 连接",
        f"- **三道锁校验**: `{'PASS' if report['locks']['all_ok'] else 'FAIL'}`",
        "",
        "| 引擎 | ① 布通率 | ② 未连引脚 | ③ 跨层合法 | ④ ExactDRC (Clear/Dang/Warn) | ⑤ 线宽种数 | ⑥ 耗时 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, arm in report["arms"].items():
        if "exact_drc" in arm:
            d = arm["exact_drc"]
            lv = "PASS" if arm["layer_validity"]["valid"] else "FAIL"
            g = arm["geometry"]
            comp = arm.get("task_completion_pct")
            comp_str = f"{comp:.2f}%" if isinstance(comp, (int, float)) else f"{max(0, b['pads']-d['unconnected_pins'])}/{b['pads']} 脚"
            lines.append(
                f"| {label} | {comp_str} | {d['unconnected_pins']} | {lv} | `{d['exact_drc_label']}` | {g['distinct_width_count']} 种 | {arm['wall_sec']:.2f} s |"
            )
        else:
            lines.append(f"| {label} | {arm.get('status')} | — | — | — | — | {arm.get('wall_sec', '—')} s |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="GPURouter contest benchmark one-click reproducer (MITNC-1.0)")
    parser.add_argument("--board", required=True, help="Path to input .dsn board file")
    parser.add_argument("--repo-root", default="", help="Path to GPURouter source repo (defaults to parent of scripts/ or env GPUROUTER_REPO)")
    parser.add_argument("--out-dir", default="./repro_out", help="Output directory for SES and reports")
    parser.add_argument("--pitch", type=float, default=2.0, help="Grid pitch in mil (default: 2.0)")
    parser.add_argument("--max-iters", type=int, default=16, help="Max Pathfinder iterations (default: 16)")
    parser.add_argument("--adaptive-width", action="store_true", help="Enable IPC-2152 adaptive width")
    parser.add_argument("--skip-competitors", action="store_true", help="Skip FreeRouting and PCB AutoRouter runs")
    parser.add_argument("--freerouting-exe", default=r"C:\Temp\gpur_tools\freerouting\bin\freerouting-cli.exe")
    parser.add_argument("--par-exe", default=r"C:\Program Files\PCBAutoRouter\pcb_autorouter.exe")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout per competitor run in seconds")
    args = parser.parse_args()

    dsn_path = Path(args.board).resolve()
    if not dsn_path.exists():
        print(f"ERROR: board not found: {dsn_path}", file=sys.stderr)
        return 2

    repo_root = Path(args.repo_root or os.environ.get("GPUROUTER_REPO") or Path(__file__).resolve().parent.parent).resolve()
    if not (repo_root / "gpurouter").exists():
        print(f"ERROR: gpurouter package not found under --repo-root={repo_root}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    locks = verify_locks(repo_root)
    if not locks["all_ok"]:
        print(f"ERROR: LOCK VERIFICATION FAILED: {locks}", file=sys.stderr)
        return 3

    sys.path.insert(0, str(repo_root))
    from gpurouter.gpu_gate import apply_jit_environment
    apply_jit_environment()

    import cupy as cp
    from gpurouter.config import apply_preset
    from gpurouter.core.constraints import ConstraintsSet
    from gpurouter.core.license_guard import DevUnrestrictedPolicy
    from gpurouter.drc.exact_drc import check_board_drc
    from gpurouter.engine.pipeline import EngineConfig, RoutingEngine, create_default_bus
    from gpurouter.io.ses_io import export_ses, load_ses

    apply_preset("humanlike", {}, clear_baseline=True)
    bus = create_default_bus()
    board = bus.load_board(str(dsn_path))
    cs = ConstraintsSet.from_board_defaults(board)
    cfg = EngineConfig(
        pitch_mil=args.pitch,
        max_iters=args.max_iters,
        prefer_gpu=True,
        run_exact_drc=True,
        strict_legalize=True,
        post_smooth=True,
        final_legalize=True,
        dfm_safe=False,
        speed_mode="quality",
        keep_manual_routes=False,
        adaptive_width=bool(args.adaptive_width),
        diff_length_match=True,
    )
    eng = RoutingEngine(config=cfg, license_policy=DevUnrestrictedPolicy())
    t0 = time.perf_counter()
    res = eng.route_board(board, cs)
    wall = round(time.perf_counter() - t0, 3)

    gpu_ses = out_dir / f"{dsn_path.stem}_gpurouter.ses"
    export_ses(str(gpu_ses), board, res)

    board_re = bus.load_board(str(dsn_path))
    ses_res, ses_w = load_ses(str(gpu_ses), board_re)
    drc_gpu = extract_drc(check_board_drc(board_re, ses_res, include_fixed=False), warnings=len(ses_w))
    pf = dict(res.telemetry.get("routing") or {})
    gc.collect()
    try:
        cp.get_default_memory_pool().free_all_blocks()
        cp.cuda.Device().synchronize()
    except Exception:
        pass

    arms: Dict[str, Any] = {
        "GPURouter v2.1 (GPU)": {
            "status": "PASS_100" if (pf.get("completion_pct", 0) >= 99.99 and drc_gpu["pass_000"] and drc_gpu["unconnected_pins"] == 0) else ("DRC_PASS_PARTIAL" if drc_gpu["pass_000"] else "DRC_FAIL"),
            "wall_sec": wall,
            "ses_path": str(gpu_ses),
            "ses_sha256": sha256_file(gpu_ses),
            "routed_tasks": int(pf.get("routed_tasks", 0) or 0),
            "total_tasks": int(pf.get("total_tasks", 0) or 0),
            "task_completion_pct": round(float(pf.get("completion_pct", 0.0) or 0.0), 2),
            "exact_drc": drc_gpu,
            "layer_validity": check_layers(board_re, ses_res.tracks, ses_res.vias),
            "geometry": compute_geom(ses_res.tracks, ses_res.vias),
        }
    }

    if not args.skip_competitors:
        arms["FreeRouting CLI v2.6.0 (CPU)"] = run_competitor_freerouting(
            Path(args.freerouting_exe), dsn_path, out_dir / f"{dsn_path.stem}_freerouting.ses", bus, check_board_drc, load_ses, args.timeout
        )
        arms["PCB AutoRouter v1.4807 (CPU)"] = run_competitor_par(
            Path(args.par_exe), dsn_path, out_dir / f"{dsn_path.stem}_par.ses", bus, check_board_drc, load_ses, args.timeout
        )

    report = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "locks": locks,
        "board": {
            "name": board.name,
            "dsn_path": str(dsn_path),
            "dsn_sha256": sha256_file(dsn_path),
            "layers": len(board.layers),
            "routable_nets": len(board.routable_nets()),
            "pads": len(board.pads),
            "mst_connections": sum(max(0, len(ps) - 1) for ps in board.routable_nets().values()),
        },
        "arms": arms,
    }
    json_path = out_dir / "reproduce_report.json"
    md_path = out_dir / "reproduce_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(md_path, report)
    print(f"DONE: {json_path} | {md_path} | locks_ok={locks['all_ok']} | gpu_drc={drc_gpu['exact_drc_label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
