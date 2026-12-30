"""S3-1/D2 · GPU re-route vs. author's manual routing on mature open boards.

All inputs are the *work-copy* dumps produced via `easyeda pcb dump` — original
`.eprj2` files under `C:\\Users\\1\\Documents\\LCEDA-Pro\\projects\\` are never
opened or modified by this script.

Outputs:
  benchmarks/out/mature_vs_manual_report.json
  benchmarks/out/mature_vs_manual_report.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from benchmarks import input_manifest  # noqa: E402
from benchmarks.board_metrics import compute as manual_metrics  # noqa: E402
from gpurouter.core import ConstraintsSet  # noqa: E402
from gpurouter.drc import audit_connectivity, check_board_drc  # noqa: E402
try:
    from gpurouter.engine import EngineConfig, RoutingEngine  # noqa: E402
    from gpurouter.engine._drc_local import (  # noqa: E402
        assert_publishable_drc, reset_wiring_stats, wiring_stats,
    )
except ImportError:  # pure open-source checkout: no closed default engine
    EngineConfig = RoutingEngine = None
    assert_publishable_drc = reset_wiring_stats = wiring_stats = None
from gpurouter.io import export_ses, load_easyeda_json, load_ses  # noqa: E402

DATA = os.path.join(ROOT, "benchmarks", "data")
OUT = os.path.join(ROOT, "benchmarks", "out")
REPORT_JSON = os.path.join(OUT, "mature_vs_manual_report.json")
REPORT_MD = os.path.join(OUT, "mature_vs_manual_report.md")
MM_PER_MIL = 0.0254

BOARDS = [
    dict(tag="M1", title="泰山派6寸掌上运维终端", dump="m1_taishan_palm_board.json",
         orig_drc="m1_orig_drc_after_pour.json", max_iters=12, fpc=True),
    dict(tag="M2", title="CyberDuck 多模态开发平台", dump="m2_cyberduck_board.json",
         orig_drc="m2_orig_drc.json", max_iters=12),
    dict(tag="M3", title="RK3566 飞牛 NAS+软路由", dump="m3_rk3566_nas_board.json",
         orig_drc="m3_orig_drc.json", max_iters=8),
    dict(tag="M4", title="立创·泰山派 RK3566 开发板", dump="m4_taishan_rk3566_board.json",
         orig_drc=None, max_iters=8),
    dict(tag="hs_huangshan_4L", title="立创·黄山派 SF32LB52",
         dump="hs_huangshan_4L_board.json", orig_drc=None,
         recapture_required=True),
    dict(tag="mb1_6L", title="SAC1-v9 主板1",
         dump="mb1_6L_board.json", orig_drc=None,
         recapture_required=True),
]

# S5 任务 B · every board now resolves through benchmarks/data with the same
# relative-path convention.  The old out-of-repo D: paths are documentation
# only (see benchmarks/data/input_manifest.json); they are NEVER used as an
# input source.  hs/mb1 files are absent in this repo and must be re-captured
# on the EDA host before they may appear in an external report.
LEGACY_PATHS = {b["tag"]: p for b in BOARDS for p in [b.get("legacy")] if p}



def _native_drc(path: str | None) -> dict:
    """Read a canonical ``<tag>_native_drc.json`` (new format) or legacy DRC.

    S5-2: a native DRC is only *available* when it is fresh (``drc_mtime >=
    ses_mtime``) and not explicitly unavailable.  A stale / truncated / missing
    report yields ``available=False`` with a concrete ``reason``; it is NEVER
    reported as 0.  The new metadata (ses_sha256/ses_mtime/drc_mtime/reason) is
    surfaced so the Markdown report can display DRC mtime.
    """
    unavailable = {
        "available": False, "total": None, "counts": {}, "drc_mtime": None,
        "ses_mtime": None, "ses_sha256": None, "reason": None,
        "violations_available": False, "drc_mode": None,
    }
    if not path or not os.path.exists(path):
        return dict(unavailable, reason="file_not_found" if path else "no_drc_configured")
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        out = dict(unavailable)
        out.update({
            "total": int(d.get("total", 0)) if isinstance(d.get("total"), int) else None,
            "counts": dict(d.get("counts", {})),
            "drc_mtime": d.get("drc_mtime"),
            "ses_mtime": d.get("ses_mtime"),
            "ses_sha256": d.get("ses_sha256"),
            "drc_mode": d.get("drc_mode"),
            "violations_available": bool(d.get("violations_available", False)),
            "freshness": d.get("freshness"),
        })
        # Explicit unavailability from the producer (truncation, no EDA, ...)
        # only counts when the key is actually present.  Legacy DRC files have
        # no ``available`` key and are handled by the metadata check below.
        if "available" in d and not d.get("available"):
            out["reason"] = d.get("reason") or "producer_reported_unavailable"
            out["total"] = None
            out["counts"] = {}
            return out
        fres = d.get("freshness") or {}
        if fres.get("stale") or fres.get("drc_after_ses") is False:
            out["reason"] = ("stale_drc_mtime_before_ses_mtime: %s"
                             % (fres.get("reason") or "timestamp check failed"))
            out["available"] = False
            out["total"] = None
            out["counts"] = {}
            return out
        # Legacy DRC JSON has no metadata: it cannot prove freshness.
        if not d.get("ses_mtime") or not d.get("drc_mtime"):
            out["reason"] = "legacy_drc_no_freshness_metadata"
            out["available"] = False
            out["total"] = None
            out["counts"] = {}
            return out
        out["available"] = True
        out["reason"] = None
        return out
    except Exception as exc:
        return dict(unavailable, reason="invalid_json: %s" % str(exc)[:120])


def _pct(before: float | None, after: float | None) -> float | None:
    if not before or before <= 0 or after is None:
        return None
    return round(100.0 * (before - after) / before, 2)


# ---------------------------------------------------------------------------
# S5-1 three-number connectivity reporting helpers.
#
# A missing metric is rendered "unavailable (reason)" in Markdown and kept as
# JSON null.  It is NEVER rendered as 0: 0% would assert "nothing connected",
# which is a different claim from "we could not measure it".
# ---------------------------------------------------------------------------

def _pct_text(value: Optional[float], reason: str = "数据缺失") -> str:
    if value is None:
        return f"unavailable（{reason}）"
    return f"{value}%"


def _diff_skew_text(si: dict) -> str:
    """Render differential skew; no pairs -> 无差分对, never 100%."""
    pairs = si.get("diff_pairs_total")
    rate = si.get("diff_skew_pass_rate_pct")
    if not pairs or rate is None:
        return "无差分对"
    return f"{rate}%（{si.get('diff_pairs_within_5mil', '-')}/{pairs}）"


def _connectivity_fields(conn) -> dict:
    """Extract the three numbers (+ supporting fields) from a ConnectivityReport."""
    s = conn.summary_dict() if hasattr(conn, "summary_dict") else dict(conn)
    return {
        "task_completion_pct": s.get("task_completion_pct"),
        "task_completion_source": s.get("task_completion_source"),
        "signal_pin_connectivity_pct": s.get("signal_pin_connectivity_pct"),
        "signal_pin_source": s.get("signal_pin_source"),
        "plane_pin_pending_count": s.get("plane_pin_pending_count"),
        "plane_pin_verified_count": s.get("plane_pin_verified_count"),
        "plane_pin_failed_count": s.get("plane_pin_failed_count"),
        "completion_pct_new": s.get("completion_pct_new"),
        "completion_pct_new_reason": s.get("completion_pct_new_reason"),
        "signal_pins_total": s.get("signal_pins_total"),
        "signal_pins_connected": s.get("signal_pins_connected"),
        "plane_pins_total": s.get("plane_pins_total"),
        "pours_present": s.get("pours_present"),
        "geometry_degraded": s.get("geometry_degraded"),
        "unconnected_signal_count": s.get("unconnected_signal_count",
                                          (s.get("notes") or {}).get("unconnected_signal_count")),
    }


def input_gate_row(cfg: dict, check: dict) -> dict:
    """Build a non-routing report row for an unavailable input.

    ``status="unavailable"`` is deliberately distinct from ``"error"``: the
    board was never attempted, so no metric may be inferred from it.  The
    re-capture command and the legacy path (documentation only) are attached
    so the report and CLI are self-explanatory.
    """
    return {
        "board": cfg["tag"],
        "title": cfg["title"],
        "dump": check.get("path") or os.path.join(DATA, cfg.get("dump") or ""),
        "status": "unavailable",
        "input": check,
        "legacy_path": check.get("legacy_path"),
        "recapture_command": check.get("recapture_command"),
        "reason": check.get("reason"),
        "native_drc_author": {"available": False, "reason": "input_unavailable"},
    }


def run_one(cfg: dict, pitch: float, max_iters: int, strict_legalize: bool = True,
            fpc_mode: bool = False, max_nets_limit: Optional[int] = None) -> dict:
    tag = cfg["tag"]
    # S5 任务 B: resolve every input through the manifest gate.  A missing /
    # copper-less dump yields a specific "unavailable" row; it never falls
    # back to a legacy D: path and never reaches the engine or the reports as
    # a fabricated measurement.
    check = input_manifest.check_input(tag)
    if check["availability"] != "available":
        return input_gate_row(cfg, check)
    dump_path = os.path.join(DATA, cfg["dump"])
    out = {
        "board": tag, "title": cfg["title"], "dump": dump_path,
        "input": check,
        "native_drc_author": _native_drc(
            os.path.join(DATA, cfg["orig_drc"]) if cfg.get("orig_drc") else None
        ),
        "status": "running",
    }
    t0 = time.perf_counter()
    # DRC-local A/B telemetry: collect wiring decisions for this board only.
    reset_wiring_stats()
    try:
        manual = manual_metrics(dump_path)
        out["manual"] = {
            "track_length_mm": manual["total_length_mm"],
            "via_count": manual["via_count"],
            "track_primitives": manual["track_primitives"],
            "arc_primitives": manual["arc_primitives"],
            "routed_nets": manual["routed_nets"],
            "layers": manual["copper_layers"],
        }

        board = load_easyeda_json(dump_path)
        out["board_summary"] = board.summary_dict()
        kept_names = None
        if isinstance(max_nets_limit, int) and max_nets_limit > 0:
            kept_names = list(board.nets)[:max_nets_limit]
            kept_pad_ids = {pid for name in kept_names for pid in board.nets[name]}
            kept_pads = [p for p in board.pads if p.pad_id in kept_pad_ids]
            id_map = {p.pad_id: idx for idx, p in enumerate(kept_pads)}
            for idx, p in enumerate(kept_pads):
                p.pad_id = idx
            board.pads = kept_pads
            board.nets = {
                name: [id_map[pid] for pid in board.nets[name] if pid in id_map]
                for name in kept_names
            }
            out["max_nets_limit"] = max_nets_limit
            out["nets_profiled"] = len(board.nets)
        eng = RoutingEngine(EngineConfig(
            pitch_mil=pitch, max_iters=max_iters, prefer_gpu=True,
            run_exact_drc=False, strict_legalize=strict_legalize,
            post_smooth=True,
            fpc_mode=fpc_mode,
        ))
        cs = ConstraintsSet.from_board_defaults(board)
        if kept_names is not None:
            kept_set = set(kept_names)
            cs.per_net = {name: nc for name, nc in cs.per_net.items() if name in kept_set}
        cs.compile_electrical(board)
        result = eng.route_board(board, cs)

        ses_path = os.path.join(OUT, f"{tag}_smoothed.ses")
        ses_stats = export_ses(ses_path, board, result)
        loaded, warns = load_ses(ses_path, board)
        drc = check_board_drc(board, loaded, include_fixed=False)

        gpu_len_mm = round(sum(s.length_mil for s in loaded.tracks) * MM_PER_MIL, 3)
        rt = result.telemetry["routing"]
        smooth = result.telemetry.get("post_smooth", {})
        # Report-layer guard: refuse to publish red-line numbers derived from
        # a projected / artificial-zero DRC report.
        assert_publishable_drc(drc)
        # S5-1: classify the locked ExactDRC output into the three numbers.
        # The drc_report we already computed above is reused read-only; the
        # loaded SES (not the in-memory route) is the audited design.
        conn = audit_connectivity(
            board, drc,
            legacy_completion_pct=rt.get("task_completion_pct", rt.get("completion_pct")),
        )
        gpu_drc_path = os.path.join(OUT, f"{tag}_native_drc.json")
        gpu_drc = _native_drc(gpu_drc_path if os.path.exists(gpu_drc_path) else None)
        # S5-2: completion_pct_new depends on L3 native DRC confirmation.  When
        # the GPU native DRC is stale/unavailable it MUST stay null (JSON null /
        # "unavailable"), never 0.  This guard also protects future L3 wiring
        # from filling the number from an unconfirmed or expired report.
        if not gpu_drc.get("available"):
            why = gpu_drc.get("reason") or "native DRC unavailable"
            if conn.completion_pct_new is not None:
                conn.completion_pct_new = None
            conn.completion_pct_new_reason = "L3 native DRC unavailable: %s" % why
        out.update({
            "native_drc_gpu": gpu_drc,
            "status": "done",
            # S5-1 three-number connectivity block (top-level for easy parsing).
            "connectivity": _connectivity_fields(conn),
            "gpu": {
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "completion_pct": rt["completion_pct"],
                "task_completion_pct": rt.get("task_completion_pct", rt["completion_pct"]),
                "routed_tasks": rt["routed_tasks"],
                "total_tasks": rt["total_tasks"],
                "track_length_mm": gpu_len_mm,
                "via_count": len(loaded.vias),
                "ses_wires": ses_stats.get("wires", len(loaded.tracks)),
                "ses_warnings": len(warns),
                "clearance_error": drc.counts.get("Clearance Error", 0)
                    + drc.counts.get("Clearance Error in the same footprint", 0),
                "dangling_copper": drc.sub_counts.get("Dangling Copper", 0),
                "unconnected_pin": drc.sub_counts.get("Unconnected Pin", 0),
                "exact_drc_total": drc.total,
                # DRC-local explicit-opt-in telemetry (OFF arm: 0 calls to any
                # projection).  ROI hit/fallback come from the wiring recorder.
                "drc_local": wiring_stats(),
                # S5-1: pin-level and new-rate figures mirror the connectivity block.
                "signal_pin_connectivity_pct": conn.signal_pin_connectivity_pct,
                "plane_pin_pending_count": conn.plane_pin_pending_count,
                "completion_pct_new": conn.completion_pct_new,
                "post_smooth": smooth,
                "si_audit": result.telemetry.get("si_audit", {}),
                "plane_access": result.telemetry.get("plane_access", {}),
            },
            "parameters": {
                "pitch_mil": pitch, "max_iters": max_iters,
                "post_smooth": True, "strict_legalize": strict_legalize,
                "fpc_mode": fpc_mode,
            },
        })
        out["comparison"] = {
            "length_reduction_pct": _pct(manual["total_length_mm"], gpu_len_mm),
            "via_reduction_pct": _pct(manual["via_count"], len(loaded.vias)),
            "redline_pass": (
                out["gpu"]["clearance_error"] == 0
                and out["gpu"]["dangling_copper"] == 0
                and len(warns) == 0
            ),
        }
    except Exception as exc:
        out.update({"status": "error", "error": str(exc), "trace": traceback.format_exc()[-1200:]})
    return out


def write_reports(rows: list) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as fh:
        json.dump({
            "title": "GPU 自动布线 vs 原作者手工布线多维对比报告",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "redline": "Clearance Error == 0 && Dangling Copper == 0 && ses_warnings == 0",
            "connectivity_definitions": {
                "task_completion_pct": (
                    "legacy 任务级布通率：已布飞线任务+平面已连焊盘 / 全部飞线任务+平面焊盘；"
                    "沿用 pathfinder 历史口径，不是引脚级连通率。"
                ),
                "signal_pin_connectivity_pct": (
                    "非铺铜网引脚连通率：已连通的非铺铜网引脚 / 全部非铺铜网引脚；"
                    "当前为 L1 锁定 ExactDRC 的 provisional 估计（离线裁判不建模铺铜）。"
                ),
                "plane_pin_pending_count": (
                    "铺铜网引脚待验证数：落在铺铜网、离线无法确权的引脚数；"
                    "pours 为空的板该值为 0（确定值，不是 unavailable）。"
                ),
                "completion_pct_new": (
                    "新口径总布通率：(非铺铜已连 + 铺铜已确权) / (非铺铜总数 + 铺铜总数)；"
                    "L3 原生 DRC 未到位时必须为 null（报告显示未取到），严禁用 0 冒充。"
                ),
                "relation_to_native_drc": (
                    "原生 DRC（嘉立创 pcb drc）本身铺铜感知，是铺铜网引脚连通性的确权来源 L3；"
                    "离线 ExactDRC（L1）不建模铺铜，因此其 Unconnected Pin 对铺铜网只能给出上界估计，"
                    "二者数字不同属正常；L3 未到位时 completion_pct_new=null。"
                ),
                "missing_data_policy": (
                    "任何无法测得的指标在 JSON 中为 null、在 MD 中写 unavailable（附原因），"
                    "不允许填 0 冒充。"
                ),
            },
            "boards": rows,
        }, fh, ensure_ascii=False, indent=2)

    lines = [
        "# GPU 自动布线 vs 原作者手工布线多维对比报告",
        "",
        "> 数据来源：嘉立创专业版 `easyeda pcb dump --include-copper` 导出的**工作副本**快照；",
        "> 原始 `.eprj2` 工程（作者目录）全程未被打开或修改。",
        "> GPU 结果经 `post_smooth` 顺滑精简，并以锁定的 `ExactDRC` 独立裁判。",
        "> 红线：`Clearance Error == 0` / `Dangling Copper == 0` / `ses_warnings == 0`。",
        "> **三数字口径（S5-1）**：`task_completion_pct`=legacy 任务级布通率（飞线任务+平面焊盘）；",
        "> `signal_pin_connectivity_pct`=非铺铜网引脚连通率（L1 锁定 ExactDRC provisional）；",
        "> `plane_pin_pending_count`=铺铜网待原生 DRC 确权的引脚数（pours 为空时为 0）。",
        "> 缺数据一律写 `unavailable（原因）`，绝不填 0 冒充。",
        "",
        "| 板卡 | 手工线长(mm) | GPU线长(mm) | 线长缩短 | 手工过孔 | GPU过孔 | 过孔减少 | 布通率(legacy) | 信号引脚连通率 | 铺铜网待验证 | 新口径总布通率 | 耗时(s) | 离线ExactDRC | 原生DRC(作者) | 原生DRC(GPU) | 高速跨分割 | 高速T-Stub | 差分Skew达标 | 平面直连孔 | 红线 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        if r["status"] == "unavailable":
            reason = r.get("reason") or "输入缺失"
            lines.append(
                f"| {r['board']} | - | - | - | - | - | - | unavailable（输入不可用） | "
                f"unavailable（输入不可用） | unavailable（输入不可用） | unavailable（输入不可用） | "
                f"- | ⏸ | - | - | - | - | - | - | ⏸ {reason[:60]} |"
            )
            continue
        if r["status"] != "done":
            lines.append(
                f"| {r['board']} | - | - | - | - | - | - | unavailable（评测未完成） | "
                f"unavailable（评测未完成） | unavailable（评测未完成） | unavailable（评测未完成） | "
                f"- | ERROR | - | - | - | - | - | - | - | ❌ {r.get('error','')[:40]} |"
            )
            continue
        m, g, cmp_ = r["manual"], r["gpu"], r["comparison"]
        si = g.get("si_audit", {})
        conn = r.get("connectivity") or {}
        def _native_text(key: str) -> str:
            nd = r.get(key) or {}
            if nd.get("available"):
                mtime = nd.get("drc_mtime") or "无mtime"
                return f"{nd['total']}（{mtime}）"
            reason = nd.get("reason") or "未取到"
            return f"unavailable（{reason}）"
        lines.append(
            f"| {r['board']} | {m['track_length_mm']} | {g['track_length_mm']} | "
            f"{cmp_['length_reduction_pct'] if cmp_['length_reduction_pct'] is not None else 'N/A'}% | "
            f"{m['via_count']} | {g['via_count']} | "
            f"{cmp_['via_reduction_pct'] if cmp_['via_reduction_pct'] is not None else 'N/A'}% | "
            f"{g['completion_pct']}% ({g['routed_tasks']}/{g['total_tasks']}) | "
            f"{_pct_text(conn.get('signal_pin_connectivity_pct', g.get('signal_pin_connectivity_pct')), '旧报告无 connectivity 字段')} | "
            f"{conn.get('plane_pin_pending_count', g.get('plane_pin_pending_count', 'unavailable（旧报告缺 connectivity 字段）'))} | "
            f"{_pct_text(conn.get('completion_pct_new', g.get('completion_pct_new')), conn.get('completion_pct_new_reason') or 'L3 原生 DRC 未到位')} | "
            f"{g['elapsed_sec']} | "
            f"Clr{g['clearance_error']}/Dang{g['dangling_copper']}/Warn{g['ses_warnings']} | "
            f"{_native_text('native_drc_author')} | {_native_text('native_drc_gpu')} | "
            f"{si.get('high_speed_split_crossings', '-')} | {si.get('high_speed_t_stub_count', '-')} | "
            f"{_diff_skew_text(si)} | {si.get('plane_direct_vias', '-')} | "
            f"{'✅' if cmp_['redline_pass'] else '❌'} |"
        )
    lines += [
        "",
        "## 顺滑精简明细",
        "",
        "| 板卡 | 合并前线段 | 合并后线段 | 快捷弦 | 45°倒角 | 删孔 | 顺滑后线长缩短 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["status"] != "done":
            continue
        ps = r["gpu"].get("post_smooth", {})
        lines.append(
            f"| {r['board']} | {ps.get('tracks_before', '-')} | {ps.get('tracks_after', '-')} | "
            f"{ps.get('shortcuts', '-')} | {ps.get('miters', '-')} | {ps.get('vias_removed', '-')} | "
            f"{ps.get('length_reduction_pct', '-')}% |"
        )
    lines += [
        "",
        "## 口径说明（三数字布通率 · S5-1）",
        "",
        "### 三数字定义",
        "",
        "1. **`task_completion_pct`（legacy 任务级布通率）**：已布飞线任务 + 平面已连焊盘 / 全部飞线任务 + 平面焊盘。沿用 `pathfinder.py` 历史口径，等同于旧的 `completion_pct`，保留用于跨版本对比；它**不是**引脚级连通率。",
        "2. **`signal_pin_connectivity_pct`（非铺铜网引脚连通率）**：已连通的非铺铜网引脚 / 全部非铺铜网引脚。当前为 L1 锁定 `ExactDRC` 的 `Unconnected Pin` 按 net 是否属于 `pour_nets` 过滤后的 provisional 结果（离线裁判不建模铺铜，非铺铜网不受影响）。",
        "3. **`plane_pin_pending_count`（铺铜网待验证数）**：落在铺铜网、离线无法确权的引脚数。pours 为空的板该值为 **0**（确定值，不是 unavailable）。",
        "4. `completion_pct_new`（新口径总布通率）：(非铺铜已连 + 铺铜已确权) / (非铺铜总数 + 铺铜总数)。L3 原生 DRC 未到位时为 `null`，MD 显示「未取到（L3 原生 DRC 未到位）」，**严禁用 0 冒充**。",
        "",
        "### 与原生 DRC 的关系",
        "",
        "- 原生 DRC（嘉立创 `pcb drc --json`）本身**铺铜感知**，是铺铜网引脚连通性的确权来源（L3）；离线 `ExactDRC`（L1）不建模铺铜，其 `Unconnected Pin` 对铺铜网只给出上界估计。",
        "- 因此同一块板的 legacy 任务级布通率、信号引脚连通率与原生 DRC 的 `Connection Error` 数量不同属正常，不能相互替代。",
        "- 原生 DRC 未取到（含 M4 响应 >32MB 被截断、时间戳早于 SES 等）时，相关列明确写「不可用/未取到」；不按 0 推断。",
        "",
        "### 缺数据处理规则",
        "",
        "- 任何无法测得的指标：JSON 中为 `null`，MD 中写 `unavailable（原因）`；**不允许填 0 冒充**。",
        "- 差分 Skew：无差分对时写「无差分对」而非 100%（`diff_pairs_total=0` 时 `diff_skew_pass_rate_pct=null`）。",
        "",
        "### 其他",
        "",
        "- 作者手工线长按走线与圆弧原生的真实几何长度求和；GPU 线长按 SES 回读的多段线求和。",
        "- `Unconnected Pin` 属于物理通道不足的诚实挂账，绝不通过塞回冲突走线伪造布通率。",
    ]
    with open(REPORT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    if RoutingEngine is None:
        print(
            "[gpurouter] 闭源默认引擎未安装（gpurouter/engine 不在本检出中）："
            "mature_vs_manual 对比需要真实引擎，无法运行。请安装 GPURouter-v*.Setup.exe "
            "或下载 gpurouter-default-engine-cp312-win_amd64.zip 解压到 gpurouter/。",
            file=sys.stderr,
        )
        raise SystemExit(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只跑 tag 子串，例如 M1 / M4 / hs")
    ap.add_argument("--pitch", type=float, default=2.0)
    ap.add_argument("--max-iters", type=int, default=6)
    ap.add_argument("--no-strict-legalize", action="store_true",
                    help="Skip the expensive in-engine reroute legalization; the monotone final DRC guard still applies")
    ap.add_argument("--check-inputs", action="store_true",
                    help="Offline: verify board inputs from benchmarks/data; no routing, no EDA. Prints availability and re-capture commands.")
    args = ap.parse_args()

    if args.check_inputs:
        summary = input_manifest.check_all()
        for tag, row in summary["boards"].items():
            print("%-18s %-11s %s" % (tag, row["availability"], row["reason"] or ""))
            if row["availability"] != "available" and row.get("recapture_command"):
                print("    re-capture: %s" % row["recapture_command"])
                if row.get("legacy_path"):
                    print("    legacy (do not use): %s" % row["legacy_path"])
        print("READY %d/%d" % (summary["ready_count"], summary["total"]))
        return

    selected = [b for b in BOARDS if not args.only or args.only.lower() in b["tag"].lower()]
    if not selected:
        print("no board matched", args.only)
        return
    rows: list = []
    if os.path.exists(REPORT_JSON):
        try:
            old = json.load(open(REPORT_JSON, encoding="utf-8")).get("boards", [])
            rows = [r for r in old if r["board"] not in {b["tag"] for b in selected}]
        except Exception:
            rows = []
    for cfg in selected:
        print(f"[mature vs manual] {cfg['tag']} ...", flush=True)
        row = run_one(
            cfg, args.pitch, int(cfg.get("max_iters", args.max_iters)),
            strict_legalize=not args.no_strict_legalize,
            fpc_mode=bool(cfg.get("fpc", False)),
        )
        rows = [r for r in rows if r["board"] != cfg["tag"]] + [row]
        rows.sort(key=lambda r: [b["tag"] for b in BOARDS].index(r["board"]))
        write_reports(rows)
        print(json.dumps({k: row.get(k) for k in ("board", "status", "error")}, ensure_ascii=False), flush=True)
    print("REPORT ->", REPORT_MD, flush=True)


if __name__ == "__main__":
    main()
