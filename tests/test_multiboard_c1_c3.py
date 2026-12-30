"""Multi-Board Full Autorouting Benchmark & ExactDRC Verification (`C1` + `C2` + `C3`).

Runs full-board GPU fanout + PathFinder negotiated congestion + multi-width widening
across 4 real boards:
- `b1-board.json` (2 layers, 26 nets, 283 pads)
- `b2-board.json` (4 layers, 36 nets, 282 pads)
- `b4-board.json` (4 layers, 36 nets, 229 pads)
- `SAC1-v9/router/board.json` (`主板1`, 6 layers, 77 nets, 467 pads, 0.4mm QFN-60)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpurouter.core import ConstraintsSet
from gpurouter.drc import check_board_drc
from gpurouter.engine import EngineConfig, RoutingEngine
from gpurouter.io import export_ses, load_ses


def main() -> None:
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
    os.makedirs(out_dir, exist_ok=True)

    eng = RoutingEngine(EngineConfig(pitch_mil=2.0, max_iters=8, prefer_gpu=True))
    boards = [
        ("mb1_6L", r"D:\功放\eda-work\SAC1-v9\router\board.json"),
        ("b1_2L", r"D:\功放\.tmp\b1-board.json"),
        ("b2_4L", r"D:\功放\.tmp\b2-board.json"),
        ("b4_4L", r"D:\功放\.tmp\b4-board.json"),
    ]

    for tag, path in boards:
        b = eng.bus.load_board(path)
        cs = ConstraintsSet.from_board_defaults(b)
        # Exercise C3 current-driven parallel vias & heavy trace width on a power rail
        for pnet in ("0V9_D", "5V_D", "+5V", "VCC"):
            if pnet in cs.per_net:
                cs.per_net[pnet].current_rms_a = 2.2
                cs.per_net[pnet].max_temp_rise_c = 10.0
                break
        cs.compile_electrical(b)

        res = eng.route_board(b, cs)
        ses_path = os.path.join(out_dir, f"{tag}.ses")
        ses_info = export_ses(ses_path, b, res)
        rt_res, ses_warn = load_ses(ses_path, b)
        rt_drc = check_board_drc(b, rt_res, include_fixed=False)

        rt = res.telemetry["routing"]
        print(f"\n==================== {tag} ({b.num_layers} Layers, {len(b.pads)} Pads, {len(b.routable_nets())} Nets) ====================")
        print(f"  Elapsed        : {res.telemetry['elapsed_sec']} s")
        print(f"  Completion     : {rt['completion_pct']}% ({rt['routed_tasks']}/{rt['total_tasks']} connections)")
        print(f"  Stage1 Fanout  : {rt['fanout']}")
        print(f"  Stage2 Iters   : {rt['pathfinder_iters']}")
        print(f"  Stage3 Widths  : {rt['c3_multi_width']}")
        print(f"  SES Output     : wires={ses_info['wires']}, vias={ses_info['vias']}, warnings={len(ses_warn)} -> {ses_path}")
        print(f"  SES Round-Trip ExactDRC : {rt_drc.summary_dict()}")
        if rt_drc.violations:
            for v in rt_drc.violations[:6]:
                print(f"    sample violation: {v}")


if __name__ == "__main__":
    main()
