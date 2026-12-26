"""Microkernel Routing Pipeline Orchestrator (`RoutingEngine`).

Coordinates:
- `LicensePolicy` authorization & heartbeat check
- `ConstraintsSet` electrical compilation (`IPC-2221`, DC IR-drop, microstrip Z0)
- Stage 1 (`C1`): `plan_board_fanout` (Via-in-Pad for enclosed pads + fine-pitch QFN/LQFP escape stubs)
- Stage 2 (`C2`): `run_pathfinder_routing` (GPU Fused Wavefront + PathFinder Negotiated Congestion)
- Stage 3 (`C3`): Multi-width open-corridor widening, pad neck-down, and parallel via arrays
- Stage 4 (`C0`): `check_board_drc` (`Shapely` + `STRtree` exact connectivity & clearance referee)
"""
from __future__ import annotations

import copy
import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Dict, Optional

from ..core.constraints import ConstraintsSet
from ..core.ir import BoardIR, RouteResult
from ..core.license_guard import DevUnrestrictedPolicy, LicensePolicy
from ..core.plugin_bus import PluginBus
from ..drc.exact_drc import check_board_drc
from ..dfm_rules import apply_dfm_safe, audit_board
from ._drc_reuse import mark_reusable
from ..gpu.context import ComputeContext
from ..io.dsn_io import load_dsn
from ..io.easyeda_io import load_easyeda_json
from ..io.ses_io import export_ses
from .connect_fix import stitch_isolated_terminals
from .fanout import plan_board_fanout
from .pathfinder import run_pathfinder_routing
from .plane_aware import plan_plane_access
from .post_smooth import SmoothConfig, enforce_zero_clearance, smooth_route
# Stage B (explicit opt-in, default 0).  Width/geometry human-likeness passes
# are inert unless their env flags are set to 1; the three locked files and
# every production default remain byte-for-byte unchanged.
from .human_width import HUMAN_WIDTH_ENABLED, apply_human_width
from .human_clean import HUMAN_CLEAN_ENABLED, apply_human_clean
from .human_diff import apply_human_diff, is_human_diff_enabled, summarize_diff_telemetry
from .human_bus_iron import enabled as bus_iron_enabled, apply_human_bus_iron
from . import ipc_adaptive as _ipc_adaptive
from .si_audit import audit_si
from ..telemetry import ProgressTracker, get_progress


def _dfm_audit_or_none(board: BoardIR) -> Optional[Dict]:
    """Best-effort DFM audit for telemetry / UI; never raises."""
    try:
        return audit_board(board).as_dict()
    except Exception:  # noqa: BLE001 - telemetry must never break routing
        return None


@dataclass
class EngineConfig:
    pitch_mil: float = 2.0
    via_cost: float = 38.0
    max_iters: int = 12
    roi_margin_mil: float = 400.0
    prefer_gpu: bool = True
    run_exact_drc: bool = True
    max_nets_limit: Optional[int] = None
    strict_legalize: bool = True
    post_smooth: bool = False
    smooth_config: Optional[SmoothConfig] = None
    final_legalize: bool = True     # monotone removal guard before export
    fpc_mode: bool = False
    #: S4-0 front-end panel: independent width / clearance / corner overrides.
    rule_overrides: Optional[dict] = None
    corner_style: str = "45"        # '45' (miter + shortcut) | '90' (orthogonal only)
    #: S5-6 DFM-Safe: clamp rules up to the real factory process floor before
    #: routing.  Never lowers a rule, so it can only make the board more
    #: manufacturable — a board that violates the floor cannot be built at all.
    dfm_safe: bool = True
    #: S5-6 dual-speed mode: 'quality' (default, full negotiation + smoothing)
    #: or 'speed' (quick layout sanity check: fewer iterations, no expensive
    #: in-engine legalisation, no smoothing).  'speed' is for validating a
    #: placement early, never for a final board.
    speed_mode: str = "quality"
    #: v2.1 P0-3 Keep-Manual-Routes: treat pre-routed/locked tracks & vias as
    #: hard clearance obstacles, skip already-connected pairs, and preserve
    #: them intact on export.
    keep_manual_routes: bool = True
    #: v2.1 Adaptive per-net trace widths (IPC-2152).  Default OFF so
    #: ``--preset reference`` and all-OFF tests remain byte-identical.
    adaptive_width: bool = False
    copper_oz: float = 1.0
    temp_rise_c: float = 10.0
    per_net_widths_mil: Optional[Dict[str, float]] = None
    #: v2.1 Diff-pair length matching override (``None`` follows runtime env
    #: ``GPUROUTER_HUMAN_DIFF=1`` / ``GPUROUTER_HR_DIFF=1``, default OFF).
    diff_length_match: Optional[bool] = None


def create_default_bus() -> PluginBus:
    bus = PluginBus()
    bus.register_loader("easyeda_json", load_easyeda_json)
    bus.register_loader("dsn", load_dsn)
    bus.register_exporter("ses", export_ses)
    return bus


class RoutingEngine:
    """Core microkernel orchestrator."""

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        license_policy: Optional[LicensePolicy] = None,
        plugin_bus: Optional[PluginBus] = None,
        progress: Optional[ProgressTracker] = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.license = license_policy or DevUnrestrictedPolicy()
        self.bus = plugin_bus or create_default_bus()
        self.ctx = ComputeContext(prefer_gpu=self.config.prefer_gpu)
        self.progress = progress or get_progress()

    def _apply_rule_overrides(self, board: BoardIR) -> Dict[str, float]:
        """Apply the S4-0 front-end width / clearance panel onto the board rules.

        Only numeric fields that already exist on ``GlobalDesignRules`` are
        accepted, so an unknown or malformed key can never corrupt the rules.
        """
        applied: Dict[str, float] = {}
        overrides = self.config.rule_overrides or {}
        rules = board.rules
        for key, raw in overrides.items():
            if not isinstance(key, str) or not hasattr(rules, key):
                continue
            if raw is None or isinstance(raw, bool):
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if val <= 0.0:
                continue
            setattr(rules, key, val)
            applied[key] = val
        if applied:
            # Keep the derived cross-rules consistent with the edited values.
            rules.clearance_via_track = max(rules.clearance_pad_track, rules.clearance_track_track)
            rules.clearance_via_via = rules.clearance_via_track
            rules.clearance_hole_track = max(rules.clearance_pad_track, rules.clearance_hole_track)
            rules.clearance_hole_hole = max(rules.clearance_hole_hole, rules.clearance_pad_track)
            rules.clearance_keepout = max(rules.clearance_keepout, rules.clearance_pad_track)
            rules.track_width_min = min(rules.track_width_min, rules.track_width_default)
        return applied

    def route_board(
        self,
        board: BoardIR,
        constraints: Optional[ConstraintsSet] = None,
    ) -> RouteResult:
        t_start = time.perf_counter()
        self.license.authorize_board(board)
        prog = self.progress
        applied_overrides = self._apply_rule_overrides(board)

        # S5-6 dual-speed mode.  'speed' is a quick placement sanity check only:
        # cap the negotiation rounds, skip the expensive in-engine legalisation
        # and skip smoothing.  It must never be used for a final board.
        speed_mode = str(self.config.speed_mode or "quality").strip().lower()
        if speed_mode not in ("speed", "quality"):
            speed_mode = "quality"
        eff_max_iters = self.config.max_iters
        eff_strict_legalize = self.config.strict_legalize
        eff_post_smooth = self.config.post_smooth
        if speed_mode == "speed":
            eff_max_iters = min(eff_max_iters, 4)
            eff_strict_legalize = False
            eff_post_smooth = False

        # S5-6 DFM-Safe: clamp the *rules* up to the real factory floor BEFORE
        # constraints are compiled (ConstraintsSet reads board.rules).  Per-net
        # widths are clamped again after compilation, once NetConstraints exist.
        dfm_report: Optional[dict] = None
        if self.config.dfm_safe:
            dfm_report = apply_dfm_safe(board)
            dfm_report["audit_before"] = audit_before = _dfm_audit_or_none(board)
            if audit_before is not None:
                dfm_report["violations_before"] = audit_before.get("violations", [])

        prog.start_stage("constraints", "compiling electrical constraints")
        cs = constraints or ConstraintsSet.from_board_defaults(board)
        cs.compile_electrical(board)
        adaptive_report: Optional[dict] = None
        if self.config.adaptive_width or self.config.per_net_widths_mil:
            adaptive_report = cs.apply_ipc_widths(
                board,
                copper_oz=self.config.copper_oz,
                temp_rise_c=self.config.temp_rise_c,
                per_net_widths_mil=self.config.per_net_widths_mil,
            )
        if self.config.dfm_safe:
            net_part = apply_dfm_safe(board, cs)
            dfm_report["nets_adjusted"] = net_part.get("nets_adjusted", [])
            dfm_report["audit_after"] = net_part.get("audit_after", {})
            self.bus.emit_stage("dfm_safe", dfm_report)
        prog.set_stage_pct(100.0, "constraints ready")

        x0, y0, _, _ = board.bounds
        ox, oy = math.floor(x0), math.floor(y0)

        prog.start_stage("fanout", "fanout + plane access")
        self.bus.emit_stage("fanout", {"pitch_mil": self.config.pitch_mil})
        fanout = plan_board_fanout(board, cs, ox, oy, self.config.pitch_mil)
        prog.set_stage_pct(60.0, "plane access")

        plane_report = plan_plane_access(board, cs, fanout)
        self.bus.emit_stage("plane_access", plane_report.as_dict())
        prog.set_stage_pct(100.0, "fanout done")

        prog.start_stage("pathfinder", "negotiated congestion routing")
        self.bus.emit_stage("pathfinder", {"max_iters": self.config.max_iters})
        pf_kwargs = dict(
            board=board,
            constraints=cs,
            fanout=fanout,
            ctx=self.ctx,
            license_policy=self.license,
            bus=self.bus,
            pitch_mil=self.config.pitch_mil,
            via_cost=self.config.via_cost,
            max_iters=eff_max_iters,
            roi_margin_mil=self.config.roi_margin_mil,
            max_nets_limit=self.config.max_nets_limit,
            strict_legalize=eff_strict_legalize,
            plane_pad_ids=plane_report.plane_pad_ids,
            progress=prog,
            keep_manual_routes=bool(self.config.keep_manual_routes),
        )
        tracks, vias, unrouted, pf_stats = run_pathfinder_routing(**pf_kwargs)
        adaptive_relax_report: Optional[dict] = None
        # Wave 6 opt-in: general IPC-2152 adaptive per-net width relaxation.
        # Default OFF: no extra solve, no telemetry, byte-identical default path.
        if _ipc_adaptive.adaptive_relax_enabled() and (
            adaptive_report is not None or bool(getattr(cs, "net_width_mil", None))
        ):
            _t_relax = time.perf_counter()
            widened = _ipc_adaptive.widened_nets(board, cs, adaptive_report)
            relax: Dict[str, float] = {}
            best_unrouted = len(unrouted)
            triggered = False
            for _round in range(_ipc_adaptive.max_rounds()):
                if best_unrouted <= 0:
                    break
                # Unrouted nets whose routing-time true width came from
                # IPC widening get a direct step-back toward nominal.  This is
                # the general replacement for the Wave 5 board-name whitelist.
                direct_blocked = {
                    pair[0] for pair in unrouted
                    if isinstance(pair, (tuple, list)) and pair
                    and isinstance(pair[0], str)
                    and pair[0] in (getattr(cs, "net_width_mil", None) or {})
                }
                indirect_blocked = _ipc_adaptive.blocked_nets_from_unrouted(
                    unrouted, widened, board=board, constraints=cs)
                candidate = _ipc_adaptive.next_width_relaxation(
                    widened, direct_blocked | indirect_blocked, board, relax,
                    constraints=cs)
                active_widths = getattr(cs, "net_width_mil", None) or {}
                signal_nominal = max(float(board.rules.track_width_min),
                                     float(board.rules.track_width_default))
                for net in direct_blocked:
                    if net not in active_widths:
                        continue
                    current = float(active_widths[net])
                    floor = max(float(board.rules.track_width_min),
                                float(cs.per_net[net].min_width_mil or 0.0)) if net in cs.per_net else signal_nominal
                    if current > floor + 0.01:
                        # Step one notch toward the nominal width, never below
                        # the customer / board manufacturing floor.
                        stepped = max(floor, round(current - (current - floor) * 0.7, 2))
                        candidate[net] = stepped
                changed = {k: v for k, v in candidate.items()
                           if k not in relax or abs(v - relax[k]) >= 0.01}
                if not changed:
                    break
                relax = candidate
                triggered = True
                # Clone the active constraints (preserving caller-supplied
                # electrical fields) and narrow only the blocked nets' routing
                # widths; uncongested nets keep their IPC widening untouched.
                cs_relaxed = copy.deepcopy(cs)
                _ipc_adaptive.apply_relax_to_constraints(cs_relaxed, relax)
                _pf_kwargs = dict(pf_kwargs)
                _pf_kwargs["constraints"] = cs_relaxed
                _tracks, _vias, _unrouted, _pf_stats = run_pathfinder_routing(**_pf_kwargs)
                if len(_unrouted) < best_unrouted:
                    best_unrouted = len(_unrouted)
                    cs, tracks, vias, unrouted, pf_stats = (
                        cs_relaxed, _tracks, _vias, _unrouted, _pf_stats
                    )
                    if best_unrouted == 0:
                        break
                else:
                    # No improvement: stop relaxing further nets, keep best result.
                    break
            adaptive_relax_report = _ipc_adaptive.relaxation_report(
                rounds=(0 if not triggered else _round + 1),
                relax=relax, best_unrouted=best_unrouted,
                elapsed_sec=time.perf_counter() - _t_relax, triggered=triggered,
            )
        prog.set_stage_pct(100.0, "routing done")

        result = RouteResult(
            board_name=board.name,
            tracks=tracks,
            vias=vias,
            unrouted_pairs=unrouted,
        )

        # Exact-DRC-driven terminal stitching: reconnect sub-mil endpoint gaps
        # left by C3 multi-width splitting, using the referee's own geometry.
        stitched = stitch_isolated_terminals(board, result)

        scfg: Optional[SmoothConfig] = None
        if eff_post_smooth:
            scfg = self.config.smooth_config or SmoothConfig(enabled=True)
            if str(self.config.corner_style or "45").lower() == "90":
                scfg = dataclasses.replace(scfg, miter_corners=False, rubber_band=False)

        # S6-2: ExactDRC judges the whole board exactly once, here.  Smoothing
        # takes this report as its baseline and the final legaliser as its
        # first-pass report, so neither re-runs the referee on the same copper.
        # ``drc_current`` says the attached report still describes ``result``;
        # the board is re-judged at the end only once that stops holding.
        # Without ``verify_exact_drc`` smoothing leaves the report unverified,
        # so that mode is left exactly as it was.
        drc_current = self.config.run_exact_drc and (
            scfg is None or bool(scfg.verify_exact_drc)
        )
        if drc_current:
            result.drc_report = check_board_drc(board, result)
            # F1: mark the report as judged with the exact default referee
            # basis so smooth_route may safely reuse it as ``drc_before``.
            # S5-C: bind that basis to a strong-equality key covering the
            # board/rules, this round's routed geometry and the referee
            # parameters, so a stale report can never be reused.
            mark_reusable(result.drc_report, board, result)

        if eff_post_smooth:
            prog.start_stage("smooth", "tiered smoothing + skew tuning")
            self.bus.emit_stage("post_smooth", {"enabled": True})
            # F1: hand the freshly computed S6-2 baseline to smooth_route so
            # drc_before and drc_after use the same referee basis. The function
            # validates the basis and re-judges itself if it is not identical.
            result, smooth_report = smooth_route(
                board, result, scfg,
                constraints=cs, fpc_mode=self.config.fpc_mode,
                baseline_drc=result.drc_report if drc_current else None,
                enable_diff_skew=(self.config.diff_length_match is not False),
            )
            result.telemetry["post_smooth"] = smooth_report.as_dict()
            prog.set_stage_pct(70.0, "final legalization")

        # Stage B human-likeness passes — opt-in only (default 0).  They run
        # after smoothing and before the final legaliser, each guarded by the
        # locked ExactDRC and per-net rollback; no-op when the flag is unset.
        if HUMAN_WIDTH_ENABLED:
            result, hw_report = apply_human_width(board, result, enabled=True)
            result.telemetry["human_width"] = hw_report
        if HUMAN_CLEAN_ENABLED:
            result, hc_report = apply_human_clean(board, result, enabled=True)
            result.telemetry["human_clean"] = hc_report
        hd_report: Optional[dict] = None
        if is_human_diff_enabled(self.config.diff_length_match):
            result, hd_report = apply_human_diff(
                board, result, enabled=True, constraints=cs)
            result.telemetry["human_diff"] = hd_report
        smooth_diff_skew = (result.telemetry.get("post_smooth") or {}).get("diff_skew")
        smooth_diff_active = isinstance(smooth_diff_skew, dict) and (
            int(smooth_diff_skew.get("pairs", 0) or 0) > 0
            or int(smooth_diff_skew.get("trombones", 0) or 0) > 0
            or bool(smooth_diff_skew.get("reverted", False))
        )
        if hd_report is not None or smooth_diff_active:
            result.telemetry["diff_length_match"] = summarize_diff_telemetry(
                hd_report,
                smooth_diff_skew if isinstance(smooth_diff_skew, dict) else None,
            )
        if bus_iron_enabled():
            result, hbi_report = apply_human_bus_iron(board, result, enabled_flag=True)
            result.telemetry["human_bus_iron"] = hbi_report
            if hbi_report["applied"]:
                drc_current = False

        if self.config.final_legalize:
            judged = result.drc_report
            result, legalization = enforce_zero_clearance(board, result)
            result.telemetry["final_legalize"] = legalization
            # The legaliser hands back no report: re-attach the judged one
            # when it dropped no copper, otherwise the board needs re-judging.
            if drc_current and legalization["rounds"] == 0:
                result.drc_report = judged
            else:
                drc_current = False
        if eff_post_smooth:
            prog.set_stage_pct(100.0, "smoothing done")

        prog.start_stage("drc", "SI audit + exact DRC")
        result.telemetry["si_audit"] = audit_si(
            board, cs, result, fanout=fanout, plane_pad_ids=plane_report.plane_pad_ids
        )
        prog.set_stage_pct(50.0, "exact DRC")

        if self.config.run_exact_drc:
            self.bus.emit_stage("exact_drc", {})
            if not drc_current:
                result.drc_report = check_board_drc(board, result)
        prog.set_stage_pct(100.0, "drc done")

        result.telemetry.update({
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
            "hardware": self.ctx.telemetry_snapshot().to_dict(),
            "routing": pf_stats,
            "routed_tracks": len(result.tracks),
            "routed_vias": len(result.vias),
            "stitched_terminals": stitched,
            "plane_access": plane_report.as_dict(),
            "rule_overrides": applied_overrides,
            "corner_style": self.config.corner_style,
            "speed_mode": speed_mode,
            "dfm_safe": bool(self.config.dfm_safe),
            "keep_manual_routes": bool(self.config.keep_manual_routes),
            "manual_locked_tracks": len(board.fixed_tracks) if self.config.keep_manual_routes else 0,
            "manual_locked_vias": len(board.fixed_vias) if self.config.keep_manual_routes else 0,
            "dfm": dfm_report,
        })
        if adaptive_relax_report is not None:
            result.telemetry["ipc_adaptive_relax"] = adaptive_relax_report
        if adaptive_report is not None:
            hr_info = (pf_stats or {}).get("human_route") if isinstance(pf_stats, dict) else None
            hr_tiers = (hr_info or {}).get("tiers") if isinstance(hr_info, dict) else None
            if isinstance(hr_tiers, dict):
                adaptive_report["neckdown_count"] = int(hr_tiers.get("neckdown_tasks", 0) or 0)
                adaptive_report["neckdown_segments"] = int(hr_tiers.get("neckdown_segments", 0) or 0)
                adaptive_report["bga_fields_count"] = len((hr_info or {}).get("bga_fields") or [])
            result.telemetry["adaptive_width"] = adaptive_report
        self.bus.emit_complete(result)
        prog.finish("routing complete")
        return result
