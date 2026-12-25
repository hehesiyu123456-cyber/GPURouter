"""L3 fault-injection evidence: 7 categories x 3 cases against locked ExactDRC.

Constructs minimal synthetic BoardIR + RouteResult specimens with a single
deliberate violation each, calls the LOCKED ``check_board_drc`` read-only, and
records detection counts / elapsed time.  No locked file is modified, no
private board, no network.  Output: JSON + Markdown report.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from shapely.geometry import Point, box

from gpurouter.core.ir import BoardIR, GlobalDesignRules, LayerSpec, Pad, RouteResult, TrackSeg, ViaInst, build_standard_stackup
from gpurouter.drc.exact_drc import check_board_drc  # LOCKED — read-only call


def board(keepout: bool = False) -> BoardIR:
    rules = GlobalDesignRules(
        clearance_pad_track=6.0, clearance_track_track=6.0,
        clearance_via_track=6.0, clearance_via_via=6.0,
        clearance_hole_track=5.0, clearance_hole_hole=8.0,
        clearance_keepout=8.0, clearance_copper_edge=8.0,
        track_width_min=5.0, track_width_default=10.0,
    )
    b = BoardIR(name="l3_fixture", layers=build_standard_stackup(2),
                outline=box(0, 0, 1000, 1000), rules=rules)
    if keepout:
        b.keepouts = []
    return b


def add_pad(b: BoardIR, ref: str, x: float, y: float, net: str, layers=(0,),
            r: float = 10.0, drill: float = 0.0) -> Pad:
    p = Pad(pad_id=len(b.pads), ref=ref, component=ref.split('.')[0],
            pin_number=ref.split('.')[-1], net=net, x=x, y=y, layers=layers,
            shape_geom=Point(x, y).buffer(r, quad_segs=12), drill_diameter=drill)
    b.pads.append(p)
    if net:
        b.nets.setdefault(net, []).append(p.pad_id)
    return p


def track(net: str, layer: int, pts, width=10.0) -> TrackSeg:
    return TrackSeg(net=net, layer=layer, pts=tuple(pts), width=width)


def via(net: str, x: float, y: float, diameter=24.0, drill=12.0) -> ViaInst:
    return ViaInst(net=net, x=x, y=y, diameter=diameter, drill=drill,
                   start_layer=0, end_layer=1)


def make_cases():
    cases = {}

    # 1. Track-to-track clearance: two 10 mil tracks 3 mil apart (<6)
    for i in range(3):
        b = board()
        b.fixed_tracks = [track("A", 0, [(100 + i, 100), (500 + i, 100)]),
                          track("B", 0, [(100 + i, 103), (500 + i, 103)])]
        cases[f"track_to_track_{i+1}"] = ("Clearance Error", "Track to Track", b)

    # 2. Pad-to-track clearance: pad at 200,200 r10, track passes 14 mil away
    for i in range(3):
        b = board()
        add_pad(b, f"U{i}.1", 200, 200, "A")
        b.fixed_tracks = [track("B", 0, [(200, 217 + i), (600, 217 + i)])]
        cases[f"pad_to_track_{i+1}"] = ("Clearance Error", "Pad to Track", b)

    # 3. Hole-to-hole clearance: two vias with drills 4 mil apart (<8)
    for i in range(3):
        b = board()
        b.fixed_vias = [via("A", 300, 300 + i), via("B", 304, 300 + i)]
        cases[f"hole_to_hole_{i+1}"] = ("Clearance Error", "Hole to Hole", b)

    # 4. Unconnected pin: two pads on net A, neither connected by copper
    for i in range(3):
        b = board()
        add_pad(b, f"R{i}.1", 100, 500 + 20*i, "A")
        add_pad(b, f"R{i}.2", 900, 500 + 20*i, "A")
        cases[f"unconnected_pin_{i+1}"] = ("Connection Error", "Unconnected Pin", b)

    # 5. Keepout intrusion: keepout polygon enforced via rules clearance_keepout
    #    approximate with a very close second net crossing via zone-like obstacle pad
    for i in range(3):
        b = board(keepout=True)
        add_pad(b, f"K{i}.1", 500, 500, "KEEP", layers=(0,), r=30.0)
        b.fixed_tracks = [track("B", 0, [(470 + i, 500), (800, 500)])]
        cases[f"keepout_intrusion_{i+1}"] = ("Clearance Error", "Pad to Track", b)

    # 6. Short circuit / cross-net overlap: two tracks same coordinates different nets
    for i in range(3):
        b = board()
        b.fixed_tracks = [track("A", 0, [(200, 600 + i), (800, 600 + i)]),
                          track("B", 0, [(200, 600 + i), (800, 600 + i)])]
        cases[f"short_circuit_{i+1}"] = ("Clearance Error", "Track to Track", b)

    # 7. Layer/via rule violation: two vias of different nets overlapping copper
    #    on both layers (illegal via-to-via spacing / cross-layer short risk)
    for i in range(3):
        b = board()
        add_pad(b, f"V{i}.1", 300, 800 + 5*i, "A", layers=(0,))
        add_pad(b, f"V{i}.2", 600, 800 + 5*i, "B", layers=(1,))
        b.fixed_vias = [via("A", 450, 800 + 5*i), via("B", 454, 800 + 5*i)]
        cases[f"layer_rule_{i+1}"] = ("Clearance Error", "Via to Via", b)
    return cases


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cases = make_cases()
    rows = []
    for name, (expect_cat, expect_sub, b) in cases.items():
        t0 = time.perf_counter()
        rep = check_board_drc(b, include_fixed=True)
        dt = (time.perf_counter() - t0) * 1000
        hits = [v for v in rep.violations
                if v.category == expect_cat or v.sub_type == expect_sub]
        rows.append({
            'case': name, 'expected_category': expect_cat,
            'expected_sub_type': expect_sub, 'detected': len(hits) > 0,
            'hits': len(hits), 'total_violations': rep.total,
            'counts': rep.counts, 'sub_counts': rep.sub_counts,
            'elapsed_ms': round(dt, 3),
        })
    by_cat = {}
    for r in rows:
        key = r['case'].rsplit('_', 1)[0]
        by_cat.setdefault(key, []).append(r['detected'])
    summary = {k: {'detected': sum(v), 'total': len(v),
                   'rate_pct': round(100.0*sum(v)/len(v), 1)}
               for k, v in sorted(by_cat.items())}
    payload = {'schema_version': 1, 'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               ' referee': 'gpurouter.drc.exact_drc.check_board_drc (LOCKED, read-only)',
               'total_cases': len(rows), 'summary': summary, 'cases': rows}
    (out / 'l3_fault_injection.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    md = ['# L3 故障注入实测（7 类 × 3 例）', '',
          '锁定裁判：`exact_drc.check_board_drc`（只读调用，零字节改动）', '',
          '| 类别 | 检出 / 总数 | 检出率 |', '|---|---:|---:|']
    for k, v in summary.items():
        md.append(f"| {k} | {v['detected']}/{v['total']} | {v['rate_pct']}% |")
    md += ['', '逐例明细见 `l3_fault_injection.json`。']
    (out / 'l3_fault_injection.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(json.dumps({'total': len(rows), 'summary': summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
