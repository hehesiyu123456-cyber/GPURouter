"""Zero-network self-attestation for a full small-board route.

Installs an audit hook that records every ``socket.connect`` /
``socket.getaddrinfo`` / ``socket.gethostbyname`` event, runs one complete
``--cpu`` route in this process, then fails if any network event occurred or
if the optional LLM copilot plugin got imported.

Usage (from the repo root)::

    python scripts/verify_no_network.py --input examples/example_2layer_4pad.dsn \
        --output /tmp/no_network.ses

No source / lock / network configuration is modified.  The hook is observe-only
(it never blocks calls) so the route behaves exactly as in production.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

EVENTS: list[dict] = []


def _audit(event: str, args: tuple) -> None:
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname"):
        try:
            target = repr(args[1] if event == "socket.connect" else args[0])[:200]
        except Exception:  # noqa: BLE001 - evidence must never crash the hook
            target = "<unavailable>"
        EVENTS.append({"event": event, "target": target})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="examples/example_2layer_4pad.dsn")
    ap.add_argument("--output", default="benchmarks/out/no_network_smoke.ses")
    args = ap.parse_args()

    sys.addaudithook(_audit)

    from gpurouter.core.license_guard import DevUnrestrictedPolicy
    from gpurouter.engine.pipeline import EngineConfig, RoutingEngine, create_default_bus
    from gpurouter.io.dsn_io import load_dsn
    from gpurouter.io.ses_io import export_ses
    from gpurouter.core.constraints import ConstraintsSet

    board = load_dsn(args.input)
    engine = RoutingEngine(
        config=EngineConfig(prefer_gpu=False, max_iters=4, post_smooth=False,
                            speed_mode="quality"),
        license_policy=DevUnrestrictedPolicy(),
        plugin_bus=create_default_bus(),
    )
    result = engine.route_board(board, ConstraintsSet.from_board_defaults(board))
    stats = export_ses(args.output, board, result)

    payload = {
        "network_events": EVENTS,
        "network_event_count": len(EVENTS),
        "llm_copilot_loaded": "gpurouter.plugins.llm_copilot" in sys.modules,
        "ses": stats,
        "drc": result.drc_report.counts if result.drc_report else None,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    ok = not EVENTS and not payload["llm_copilot_loaded"]
    print("VERDICT: " + ("PASS — zero network events, LLM copilot not imported"
                        if ok else "FAIL — network or copilot activity detected"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
