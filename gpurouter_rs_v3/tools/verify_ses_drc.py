# -*- coding: utf-8 -*-
"""Independent read-only ExactDRC referee runner using unmodified Python exact_drc.py."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

EXPECTED_EXACT_DRC_SHA256 = "133444e8671a29042b25fdc1ff77921ba4398685b0502b28d00d80157bd33d16"
V24_ROOT = Path(r"PUBLIC_FIXTURE_PATH")
EXACT_DRC_PY = V24_ROOT / "gpurouter" / "drc" / "exact_drc.py"


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: verify_ses_drc.py <board.dsn> <routed.ses> [json_out]", file=sys.stderr)
        return 2

    dsn_path = Path(sys.argv[1])
    ses_path = Path(sys.argv[2])
    json_out = Path(sys.argv[3]) if len(sys.argv) >= 4 else None

    actual_sha = hashlib.sha256(EXACT_DRC_PY.read_bytes()).hexdigest()
    if actual_sha != EXPECTED_EXACT_DRC_SHA256:
        raise RuntimeError(
            f"exact_drc.py SHA-256 mismatch: expected {EXPECTED_EXACT_DRC_SHA256}, got {actual_sha}"
        )

    sys.path.insert(0, str(V24_ROOT))
    from gpurouter.io.dsn_io import load_dsn
    from gpurouter.io.ses_io import load_ses
    from gpurouter.core.ir import RouteResult
    from gpurouter.drc.exact_drc import check_board_drc

    board = load_dsn(str(dsn_path))
    loaded = load_ses(str(ses_path), board)
    if isinstance(loaded, tuple):
        if isinstance(loaded[0], RouteResult):
            result = loaded[0]
        else:
            tracks, vias = loaded
            result = RouteResult(board_name=board.name, tracks=tracks, vias=vias)
    else:
        result = loaded
    rep = check_board_drc(board, result, include_fixed=True)

    counts = {
        "clearance": 0,
        "edge": 0,
        "dangling": 0,
        "unconnected": 0,
        "other": 0,
    }
    samples = []
    for v in rep.violations:
        cat = str(getattr(v, "category", "") or "")
        sub = str(getattr(v, "sub_type", "") or "")
        low = (cat + " " + sub).lower()
        if "clearance" in low:
            counts["clearance"] += 1
        elif "edge" in low:
            counts["edge"] += 1
        elif "dangling" in low or "antenna" in low:
            counts["dangling"] += 1
        elif "unconnected" in low or "missing" in low or "connection" in low:
            counts["unconnected"] += 1
        else:
            counts["other"] += 1
        if len(samples) < 12:
            samples.append({
                "category": cat,
                "sub_type": sub,
                "net_a": str(getattr(v, "net_a", "")),
                "net_b": str(getattr(v, "net_b", "")),
                "layer": str(getattr(v, "layer", "")),
                "detail": str(getattr(v, "detail", "")),
            })

    summary = {
        "dsn": str(dsn_path),
        "ses": str(ses_path),
        "exact_drc_sha256": actual_sha,
        "tracks": len(result.tracks),
        "vias": len(result.vias),
        "total_violations": len(rep.violations),
        "counts": counts,
        "is_clean": len(rep.violations) == 0,
        "samples": samples,
    }
    out_text = json.dumps(summary, indent=2, ensure_ascii=False)
    if json_out:
        json_out.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
