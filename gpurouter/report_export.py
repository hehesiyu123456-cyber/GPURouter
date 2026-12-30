"""One-click self-check / DRC delivery report exporter (pure CPU, zero CDN).

Emits a single-file dark-themed HTML report plus a paired Markdown summary
under the active output directory or ``%LOCALAPPDATA%\\GPURouter\\reports\\``.

Branding rule: official 7x7 dot-matrix Halberd SVG LOGO + ``GPURouter v2.4.0``
+ ``MITNC-1.0`` badge only. Zero external network calls and zero disallowed
third-party client references.
"""
from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9\u4e00-\u9fff._-]+")

# Exact 7x7 dot-matrix Halberd LOGO inside viewBox="0 0 9 9" (matches UI).
DOT_MATRIX_HALBERD_SVG = (
    '<svg class="brand-logo" width="28" height="28" viewBox="0 0 9 9" role="img" aria-label="Brand Logo">'
    '<g fill="#555555">'
    '<circle cx="1.5" cy="1.5" r="0.25"/><circle cx="2.5" cy="1.5" r="0.25"/>'
    '<circle cx="3.5" cy="1.5" r="0.25"/><circle cx="4.5" cy="1.5" r="0.25"/>'
    '<circle cx="6.5" cy="1.5" r="0.25"/><circle cx="7.5" cy="1.5" r="0.25"/>'
    '<circle cx="1.5" cy="2.5" r="0.25"/><circle cx="2.5" cy="2.5" r="0.25"/>'
    '<circle cx="3.5" cy="2.5" r="0.25"/><circle cx="4.5" cy="2.5" r="0.25"/>'
    '<circle cx="6.5" cy="2.5" r="0.25"/><circle cx="7.5" cy="2.5" r="0.25"/>'
    '<circle cx="1.5" cy="3.5" r="0.25"/><circle cx="2.5" cy="3.5" r="0.25"/>'
    '<circle cx="3.5" cy="3.5" r="0.25"/><circle cx="4.5" cy="3.5" r="0.25"/>'
    '<circle cx="6.5" cy="3.5" r="0.25"/><circle cx="7.5" cy="3.5" r="0.25"/>'
    '<circle cx="1.5" cy="5.5" r="0.25"/><circle cx="2.5" cy="5.5" r="0.25"/>'
    '<circle cx="3.5" cy="5.5" r="0.25"/><circle cx="6.5" cy="5.5" r="0.25"/>'
    '<circle cx="7.5" cy="5.5" r="0.25"/><circle cx="1.5" cy="6.5" r="0.25"/>'
    '<circle cx="2.5" cy="6.5" r="0.25"/><circle cx="3.5" cy="6.5" r="0.25"/>'
    '<circle cx="6.5" cy="6.5" r="0.25"/><circle cx="7.5" cy="6.5" r="0.25"/>'
    '<circle cx="1.5" cy="7.5" r="0.25"/><circle cx="2.5" cy="7.5" r="0.25"/>'
    '<circle cx="3.5" cy="7.5" r="0.25"/><circle cx="4.5" cy="7.5" r="0.25"/>'
    '<circle cx="6.5" cy="7.5" r="0.25"/><circle cx="7.5" cy="7.5" r="0.25"/>'
    '</g>'
    '<g fill="#F2F2F2">'
    '<circle cx="5.5" cy="1.5" r="0.39"/><circle cx="5.5" cy="2.5" r="0.39"/>'
    '<circle cx="5.5" cy="3.5" r="0.39"/><circle cx="1.5" cy="4.5" r="0.39"/>'
    '<circle cx="2.5" cy="4.5" r="0.39"/><circle cx="3.5" cy="4.5" r="0.39"/>'
    '<circle cx="4.5" cy="4.5" r="0.39"/><circle cx="5.5" cy="4.5" r="0.39"/>'
    '<circle cx="6.5" cy="4.5" r="0.39"/><circle cx="7.5" cy="4.5" r="0.39"/>'
    '<circle cx="4.5" cy="5.5" r="0.39"/><circle cx="5.5" cy="5.5" r="0.39"/>'
    '<circle cx="4.5" cy="6.5" r="0.39"/><circle cx="5.5" cy="6.5" r="0.39"/>'
    '<circle cx="5.5" cy="7.5" r="0.39"/>'
    '</g>'
    '</svg>'
)


def default_reports_dir() -> Path:
    env_dir = (os.environ.get("GPUROUTER_REPORTS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
    if local_app:
        return Path(local_app) / "GPURouter" / "reports"
    return Path.home() / ".local" / "share" / "GPURouter" / "reports"


def _esc(val: Any) -> str:
    return html.escape(str("" if val is None else val), quote=True)


def _safe_stem(board_name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(board_name or "").strip()).strip("_.")
    return cleaned[:48] or "pcb"


def _num(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
        return x if x == x else default
    except (TypeError, ValueError):
        return default


def _extract_metrics(job_report: Optional[Dict[str, Any]], board_name: str) -> Dict[str, Any]:
    rep = job_report if isinstance(job_report, dict) else {}
    tel = rep.get("telemetry") if isinstance(rep.get("telemetry"), dict) else {}
    routing = tel.get("routing") if isinstance(tel.get("routing"), dict) else {}
    ses_audit = rep.get("ses_audit") if isinstance(rep.get("ses_audit"), dict) else {}
    drc = (ses_audit.get("drc") if isinstance(ses_audit.get("drc"), dict) else None) or (
        rep.get("drc") if isinstance(rep.get("drc"), dict) else {}
    )
    board_meta = rep.get("board") if isinstance(rep.get("board"), dict) else {}
    res_stats = rep.get("result") if isinstance(rep.get("result"), dict) else {}

    elapsed_sec = rep.get("elapsed_sec")
    if elapsed_sec is None:
        elapsed_sec = tel.get("elapsed_sec", routing.get("elapsed_sec", 0.0))

    comp_pct = rep.get("completion_pct")
    if comp_pct is None:
        comp_pct = routing.get("completion_pct")
    routed_tasks = rep.get("routed_tasks") or res_stats.get("routed_tasks") or routing.get("routed_tasks") or 0
    total_tasks = rep.get("total_tasks") or res_stats.get("total_tasks") or routing.get("total_tasks") or 0

    post_smooth = rep.get("post_smooth") if isinstance(rep.get("post_smooth"), dict) else (
        tel.get("post_smooth") if isinstance(tel.get("post_smooth"), dict) else {}
    )
    wire_len = (
        rep.get("total_wire_length_mil")
        or tel.get("total_wire_length_mil")
        or post_smooth.get("total_length_mil")
        or post_smooth.get("length_after_mil")
    )
    bends = (
        rep.get("bend_count")
        or tel.get("bend_count")
        or post_smooth.get("bends_after")
        or post_smooth.get("corners_after")
    )
    vias = (
        res_stats.get("vias")
        if res_stats.get("vias") is not None
        else (ses_audit.get("vias_loaded") if ses_audit.get("vias_loaded") is not None else tel.get("routed_vias", 0))
    )
    tracks = (
        res_stats.get("tracks")
        if res_stats.get("tracks") is not None
        else (ses_audit.get("tracks_loaded") if ses_audit.get("tracks_loaded") is not None else tel.get("routed_tracks", 0))
    )

    counts = drc.get("counts") if isinstance(drc.get("counts"), dict) else {}
    sub_counts = drc.get("sub_counts") if isinstance(drc.get("sub_counts"), dict) else {}
    ce = int(drc.get("clearance_error", counts.get("Clearance Error", 0)) or 0)
    dc = int(drc.get("dangling_copper", sub_counts.get("Dangling Copper", 0)) or 0)
    warn = int(drc.get("warnings", ses_audit.get("warnings", 0)) or 0)
    drc_ok = (ce == 0 and dc == 0 and warn == 0 and drc.get("available") is not False)

    adaptive = rep.get("adaptive_width_stats")
    if not isinstance(adaptive, dict):
        adaptive = tel.get("adaptive_width") if isinstance(tel.get("adaptive_width"), dict) else None
    diff = rep.get("diff_length_match_stats")
    if not isinstance(diff, dict):
        diff = tel.get("diff_length_match") if isinstance(tel.get("diff_length_match"), dict) else None

    b_name = str(board_name or board_meta.get("name") or rep.get("board_name") or "未命名工程")
    # BoardIR.summary_dict()["layers"] is a list of layer names, while older /
    # custom payloads may carry an integer scalar.  Accept both without TypeError,
    # and prefer an explicit ``num_layers`` scalar when both keys are present.
    raw_layers = board_meta.get("num_layers")
    if isinstance(raw_layers, bool) or raw_layers is None:
        raw_layers = board_meta.get("layers")
    if isinstance(raw_layers, (list, tuple, set, dict)):
        layer_count = len(raw_layers)
    else:
        try:
            layer_count = max(0, int(float(raw_layers))) if raw_layers not in (None, "") else 0
        except (TypeError, ValueError, OverflowError):
            layer_count = 0
    return {
        "board_name": b_name,
        "job_id": str(rep.get("job_id") or ""),
        "preset": str(rep.get("preset") or ""),
        "layer_count": layer_count,
        "elapsed_sec": _num(elapsed_sec),
        "completion_pct": _num(comp_pct) if comp_pct is not None else None,
        "routed_tasks": int(routed_tasks or 0),
        "total_tasks": int(total_tasks or 0),
        "wire_len_mil": _num(wire_len) if wire_len is not None else None,
        "bends": int(bends) if bends is not None else None,
        "tracks": int(tracks or 0),
        "vias": int(vias or 0),
        "drc_ce": ce,
        "drc_dc": dc,
        "drc_warn": warn,
        "drc_ok": drc_ok,
        "drc_available": drc.get("available") is not False,
        "adaptive": adaptive,
        "diff": diff,
        "manual_locked_tracks": int(rep.get("manual_locked_tracks", tel.get("manual_locked_tracks", 0)) or 0),
        "manual_locked_vias": int(rep.get("manual_locked_vias", tel.get("manual_locked_vias", 0)) or 0),
        "manual_preserved": rep.get("manual_preserved"),
        "manual_lock_warning": str(rep.get("manual_lock_warning") or ""),
    }


def build_delivery_report_contents(
    job_report: Optional[Dict[str, Any]] = None,
    probe_report: Optional[Dict[str, Any]] = None,
    board_name: str = "",
) -> Dict[str, str]:
    """Render both single-file dark HTML and Markdown report strings."""
    m = _extract_metrics(job_report, board_name)
    probe = probe_report if isinstance(probe_report, dict) else None
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    ver_label = f"GPURouter v{__version__}"

    comp_str = f"{m['completion_pct']:.1f}%" if m["completion_pct"] is not None else "--"
    tasks_str = f"{m['routed_tasks']} / {m['total_tasks']}" if m["total_tasks"] > 0 else "--"
    wire_str = (
        f"{m['wire_len_mil']:.1f} mil" + (f" · 拐点 {m['bends']}" if m["bends"] is not None else "")
        if m["wire_len_mil"] is not None
        else f"走线 {m['tracks']} 段" + (f" · 拐点 {m['bends']}" if m["bends"] is not None else "")
    )
    drc_str = f"{m['drc_ce']} / {m['drc_dc']} / {m['drc_warn']}" if m["drc_available"] else "不可用"
    drc_badge = "PASS · 0/0/0" if m["drc_ok"] else (f"需复核 · {drc_str}" if m["drc_available"] else "不可用")

    # -- Section 2: IPC-2152 adaptive width table --
    aw = m["adaptive"]
    aw_html_rows = ""
    aw_md_lines: List[str] = []
    if aw and aw.get("enabled"):
        t_counts = aw.get("tier_counts") or {}
        t_widths = aw.get("tier_widths_mil") or {}
        label_map = {"power": "电源/地", "diff_pair": "差分对", "clock": "时钟", "signal": "普通信号"}
        for key in ("power", "diff_pair", "clock", "signal"):
            cnt = int(t_counts.get(key, 0) or 0)
            wid = t_widths.get(key, "-")
            aw_html_rows += f"<tr><td>{_esc(label_map[key])}</td><td>{cnt}</td><td>{_esc(wid)} mil</td></tr>"
            aw_md_lines.append(f"| {label_map[key]} | {cnt} | {wid} mil |")
        sample_html = ""
        samples = aw.get("widened_nets_sample") or []
        if samples:
            chips = []
            for item in samples[:8]:
                if isinstance(item, dict):
                    chips.append(
                        f"<span class='chip'>{_esc(item.get('net'))} · {_esc(item.get('width_mil'))} mil</span>"
                    )
            if chips:
                sample_html = "<div class='chips'><b>加宽样例（前 8 条）：</b>" + "".join(chips) + "</div>"
            aw_md_lines.append(
                "- 加宽样例：" + ", ".join(
                    f"{s.get('net')} ({s.get('width_mil')} mil)"
                    for s in samples[:8] if isinstance(s, dict)
                )
            )
        neck_cnt = int(aw.get("neckdown_count", 0) or 0)
        neck_seg = int(aw.get("neckdown_segments", 0) or 0)
        aw_html = (
            f"<p class='meta'>参数：{_esc(aw.get('copper_oz', 1))}oz / ΔT={_esc(aw.get('temp_rise_c', 10))}°C · "
            f"更新 {int(aw.get('nets_updated', 0) or 0)}/{int(aw.get('nets_total', 0) or 0)} 网 · "
            f"BGA/密集区实际收窄任务 <b>{neck_cnt}</b> 个（{neck_seg} 段）</p>"
            f"<table><thead><tr><th>网络等级</th><th>网络数</th><th>目标线宽</th></tr></thead>"
            f"<tbody>{aw_html_rows}</tbody></table>{sample_html}"
        )
        aw_md_head = (
            f"参数：{aw.get('copper_oz', 1)}oz / ΔT={aw.get('temp_rise_c', 10)}°C · "
            f"更新 {int(aw.get('nets_updated', 0) or 0)}/{int(aw.get('nets_total', 0) or 0)} 网 · "
            f"BGA/密集区实际收窄 {neck_cnt} 个任务（{neck_seg} 段）"
        )
    else:
        aw_html = "<p class='muted'>本次运行未启用 IPC-2152 自适应线宽分级。</p>"
        aw_md_head = "未启用 IPC-2152 自适应线宽分级。"

    # -- Section 3: Diff-pair skew tuning table --
    dm = m["diff"]
    dm_md_lines: List[str] = []
    if dm and (dm.get("enabled") or dm.get("diff_pairs_detected")):
        pairs = dm.get("pairs_detail") or []
        p_rows = ""
        for p in pairs[:10]:
            if not isinstance(p, dict):
                continue
            pname = str(p.get("pair") or "-")
            b_val = _num(p.get("before_mil"))
            a_val = _num(p.get("after_mil"))
            st = str(p.get("status") or "-")
            p_rows += f"<tr><td>{_esc(pname)}</td><td>{b_val:.2f} mil</td><td>{a_val:.2f} mil</td><td>{_esc(st)}</td></tr>"
            dm_md_lines.append(f"| {pname} | {b_val:.2f} mil | {a_val:.2f} mil | {st} |")
        dm_meta = (
            f"来源：{_esc(dm.get('source') or 'engine')} · "
            f"检出 {int(dm.get('diff_pairs_detected', 0) or 0)} 对 · "
            f"调谐 {int(dm.get('diff_pairs_tuned', 0) or 0)} 对 · "
            f"最大偏斜 {_num(dm.get('max_skew_before_mil')):.2f} → {_num(dm.get('max_skew_after_mil')):.2f} mil"
        )
        if p_rows:
            dm_html = (
                f"<p class='meta'>{dm_meta}</p>"
                f"<table><thead><tr><th>差分对</th><th>调谐前偏斜</th><th>调谐后偏斜</th><th>状态</th></tr></thead>"
                f"<tbody>{p_rows}</tbody></table>"
            )
        else:
            dm_html = f"<p class='meta'>{dm_meta}</p><p class='muted'>当前板卡未检出可配对差分对明细。</p>"
        dm_md_head = (
            f"检出 {int(dm.get('diff_pairs_detected', 0) or 0)} 对 · "
            f"调谐 {int(dm.get('diff_pairs_tuned', 0) or 0)} 对 · "
            f"最大偏斜 {_num(dm.get('max_skew_before_mil')):.2f} → {_num(dm.get('max_skew_after_mil')):.2f} mil"
        )
    else:
        dm_html = "<p class='muted'>本次运行未触发差分对等长调谐。</p>"
        dm_md_head = "未触发差分对等长调谐。"

    # -- Section 4: Manual-lock preservation check --
    mp = m["manual_preserved"]
    lt, lv = m["manual_locked_tracks"], m["manual_locked_vias"]
    if mp is True:
        lock_status_html = "<span class='badge ok'>已通过校验</span>"
        lock_desc = f"锁定走线 {lt} 条 · 锁定过孔 {lv} 个全部完整保留。"
    elif mp is False:
        lock_status_html = "<span class='badge bad'>校验拦截</span>"
        lock_desc = m["manual_lock_warning"] or f"检测到人工走线/过孔未完整保留（锁定走线 {lt} 条 · 过孔 {lv} 个）。"
    elif lt or lv:
        lock_status_html = "<span class='badge warn'>已锁定</span>"
        lock_desc = f"识别到人工走线 {lt} 条 · 过孔 {lv} 个（等待回读终审）。"
    else:
        lock_status_html = "<span class='badge neutral'>无预置锁线</span>"
        lock_desc = "当前工程不含预置人工锁定走线或过孔。"

    # -- Section 5: 10s fast probe bottlenecks --
    probe_md_lines: List[str] = []
    if probe:
        bns = probe.get("bottlenecks") or []
        bn_rows = ""
        for idx, b in enumerate(bns[:8], start=1):
            if not isinstance(b, dict):
                continue
            coord = (
                f"({round(_num(b.get('x0_mil')))}, {round(_num(b.get('y0_mil')))})–"
                f"({round(_num(b.get('x1_mil')))}, {round(_num(b.get('y1_mil')))}) mil"
            )
            comps = " / ".join(str(c) for c in (b.get("nearby_components") or [])[:5]) or "-"
            ov = int(b.get("overflow_count", 0) or 0)
            adv = str(b.get("advice_zh") or "")
            bn_rows += f"<tr><td class='nowrap'>#{idx}</td><td class='nowrap'>{_esc(coord)}</td><td class='nowrap'>{ov}</td><td>{_esc(comps)}</td><td>{_esc(adv)}</td></tr>"
            probe_md_lines.append(f"| #{idx} | {coord} | {ov} | {comps} | {adv} |")
        p_sum = str(probe.get("summary_zh") or f"快探布通率 {_num(probe.get('completion_pct')):.1f}%")
        if bn_rows:
            probe_html = (
                f"<p class='meta'>{_esc(p_sum)}</p>"
                f"<table><thead><tr><th>编号</th><th>堵点坐标</th><th>溢出</th><th>周边器件</th><th>改布局建议</th></tr></thead>"
                f"<tbody>{bn_rows}</tbody></table>"
            )
        else:
            probe_html = f"<p class='meta'>{_esc(p_sum)}</p><p class='muted'>未检测到显著通道拥堵堵点。</p>"
    else:
        probe_html = "<p class='muted'>尚未附带 10 秒快探数据。</p>"

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(ver_label)} 工程自检交付报告 · {_esc(m['board_name'])}</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #14161a; --card: #1c1f26; --line: #2d333d;
    --text: #eef1f5; --muted: #9aa3b2; --accent: #4cc2ff;
    --ok: #6ccb6c; --warn: #e8b64c; --bad: #ff7266;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 20px 44px; background: var(--bg); color: var(--text);
    font: 13px/1.6 "Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", system-ui, sans-serif;
  }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  header {{
    display: flex; align-items: center; gap: 14px; padding: 18px 20px;
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
  }}
  header .title {{ flex: 1; min-width: 0; }}
  header h1 {{ margin: 0; font-size: 18px; font-weight: 600; letter-spacing: .2px; }}
  header .sub {{ color: var(--muted); font-size: 12px; margin-top: 2px; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 11px; font-weight: 600; border: 1px solid var(--line);
  }}
  .badge.ok {{ color: var(--ok); border-color: rgba(108,203,108,.45); background: rgba(108,203,108,.1); }}
  .badge.bad {{ color: var(--bad); border-color: rgba(255,114,102,.45); background: rgba(255,114,102,.1); }}
  .badge.warn {{ color: var(--warn); border-color: rgba(232,182,76,.45); background: rgba(232,182,76,.1); }}
  .badge.neutral {{ color: var(--muted); background: rgba(255,255,255,.04); }}
  section {{
    margin-top: 14px; padding: 16px 18px; background: var(--card);
    border: 1px solid var(--line); border-radius: 10px;
  }}
  h2 {{ margin: 0 0 10px; font-size: 14px; font-weight: 600; color: var(--accent); }}
  .scorecard {{ display: grid; grid-template-columns: 140px 1fr; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }}
  .scorecard div {{ padding: 8px 12px; border-bottom: 1px solid var(--line); }}
  .scorecard div:nth-last-child(-n+2) {{ border-bottom: 0; }}
  .scorecard .k {{ background: rgba(255,255,255,.03); color: var(--muted); font-weight: 600; }}
  .scorecard .v {{ font-variant-numeric: tabular-nums; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; background: rgba(255,255,255,.025); white-space: nowrap; }}
  td.nowrap {{ white-space: nowrap; font-variant-numeric: tabular-nums; }}
  tr:last-child td {{ border-bottom: 0; }}
  .meta {{ margin: 0 0 6px; color: var(--muted); font-size: 12px; }}
  .muted {{ margin: 0; color: var(--muted); }}
  .chips {{ margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 12px; }}
  .chip {{
    padding: 2px 8px; border-radius: 4px; background: rgba(76,194,255,.1);
    border: 1px solid rgba(76,194,255,.3); color: var(--text); font-variant-numeric: tabular-nums;
  }}
  footer {{ margin-top: 18px; color: var(--muted); font-size: 11.5px; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    {DOT_MATRIX_HALBERD_SVG}
    <div class="title">
      <h1>{_esc(ver_label)} · 工程自检交付报告</h1>
      <div class="sub">工程：{_esc(m['board_name'])}{(' · ' + str(m['layer_count']) + ' 层') if m['layer_count'] else ''} · 生成时间：{_esc(ts)}</div>
    </div>
    <span class="badge {'ok' if m['drc_ok'] else ('bad' if m['drc_available'] else 'neutral')}">{_esc(drc_badge)}</span>
  </header>

  <section>
    <h2>1. 标准 5 行成绩单</h2>
    <div class="scorecard">
      <div class="k">耗时</div><div class="v">{m['elapsed_sec']:.2f} s</div>
      <div class="k">布通率</div><div class="v">{_esc(comp_str)}（{_esc(tasks_str)}）</div>
      <div class="k">线长与拐点</div><div class="v">{_esc(wire_str)}</div>
      <div class="k">过孔数</div><div class="v">{m['vias']}</div>
      <div class="k">ExactDRC 终审</div><div class="v">{_esc(drc_str)}（Clearance / Dangling / SES 警告）</div>
    </div>
  </section>

  <section>
    <h2>2. IPC-2152 自适应逐网线宽分级与 BGA 收窄明细</h2>
    {aw_html}
  </section>

  <section>
    <h2>3. 差分对等长调谐前后偏斜表</h2>
    {dm_html}
  </section>

  <section>
    <h2>4. 人工锁线保留校验（verify_manual_preserved）</h2>
    <p>{lock_status_html} &nbsp; {_esc(lock_desc)}</p>
  </section>

  <section>
    <h2>5. 10 秒快探堵点坐标与改布局建议</h2>
    {probe_html}
  </section>

  <footer>
    {_esc(ver_label)} · MITNC-1.0（本地离线生成，零网络上传）
  </footer>
</div>
</body>
</html>
"""

    md_lines: List[str] = [
        f"# {ver_label} 工程自检交付报告",
        "",
        f"- 工程：`{m['board_name']}`" + (f"（{m['layer_count']} 层）" if m["layer_count"] else ""),
        f"- 生成时间：{ts}",
        "- 许可协议：`MITNC-1.0`",
        "",
        "## 1. 标准 5 行成绩单",
        "",
        "| 指标 | 结果 |",
        "| --- | --- |",
        f"| 耗时 | {m['elapsed_sec']:.2f} s |",
        f"| 布通率 | {comp_str}（{tasks_str}） |",
        f"| 线长与拐点 | {wire_str} |",
        f"| 过孔数 | {m['vias']} |",
        f"| ExactDRC 终审 | {drc_str}（Clearance / Dangling / SES 警告） |",
        "",
        "## 2. IPC-2152 自适应逐网线宽分级与 BGA 收窄明细",
        "",
        aw_md_head,
    ]
    if aw_md_lines:
        md_lines.extend([
            "",
            "| 网络等级 | 网络数 | 目标线宽 |",
            "| --- | --- | --- |",
            *aw_md_lines,
        ])
    md_lines.extend([
        "",
        "## 3. 差分对等长调谐前后偏斜表",
        "",
        dm_md_head,
    ])
    if dm_md_lines:
        md_lines.extend([
            "",
            "| 差分对 | 调谐前偏斜 | 调谐后偏斜 | 状态 |",
            "| --- | --- | --- | --- |",
            *dm_md_lines,
        ])
    md_lines.extend([
        "",
        "## 4. 人工锁线保留校验（verify_manual_preserved）",
        "",
        f"- {lock_desc}",
        "",
        "## 5. 10 秒快探堵点坐标与改布局建议",
        "",
    ])
    if probe_md_lines:
        md_lines.extend([
            str((probe or {}).get("summary_zh") or ""),
            "",
            "| 编号 | 堵点坐标 | 溢出 | 周边器件 | 改布局建议 |",
            "| --- | --- | --- | --- | --- |",
            *probe_md_lines,
        ])
    else:
        md_lines.append("尚未附带 10 秒快探数据。")
    md_lines.append("")

    return {"html": html_doc, "markdown": "\n".join(md_lines), "board_name": m["board_name"]}


def _open_folder(folder: Path) -> bool:
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", str(folder)])
            return True
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
            return True
        subprocess.Popen(["xdg-open", str(folder)])
        return True
    except OSError:
        return False


def export_delivery_report(
    job_report: Optional[Dict[str, Any]] = None,
    probe_report: Optional[Dict[str, Any]] = None,
    *,
    output_dir: Optional[str | Path] = None,
    board_name: str = "",
    open_folder: bool = False,
) -> Dict[str, Any]:
    """Write HTML + Markdown self-check delivery report locally."""
    target_dir = Path(output_dir).expanduser() if output_dir else default_reports_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    rendered = build_delivery_report_contents(
        job_report=job_report,
        probe_report=probe_report,
        board_name=board_name,
    )
    stem = _safe_stem(rendered["board_name"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    base = f"gpurouter_report_{stem}_{stamp}_{uid}"
    html_path = target_dir / f"{base}.html"
    md_path = target_dir / f"{base}.md"
    html_path.write_text(rendered["html"], encoding="utf-8")
    md_path.write_text(rendered["markdown"], encoding="utf-8")

    opened = _open_folder(target_dir) if open_folder else False
    return {
        "ok": True,
        "version": __version__,
        "board_name": rendered["board_name"],
        "output_dir": str(target_dir),
        "html_path": str(html_path),
        "md_path": str(md_path),
        "filename_html": html_path.name,
        "filename_md": md_path.name,
        "opened_folder": opened,
    }


__all__ = [
    "DOT_MATRIX_HALBERD_SVG",
    "build_delivery_report_contents",
    "default_reports_dir",
    "export_delivery_report",
]
