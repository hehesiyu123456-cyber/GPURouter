"""v2.3 Wave 3 switch: GPUROUTER_V23_FAST_CPU3 (default OFF).

Contract pinned here:

* OFF: the switch is not read; the literal historical O(n^2) chain-joining
  loop inside ``human_bus_iron._acute_count`` runs and the bus-iron verdict
  is unchanged.
* ON: the spatial-hash joiner reproduces the historical greedy chain sequence
  (same chains, same order) and the same acute-corner count, bit for bit.
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import TrackSeg  # noqa: E402
from gpurouter.engine import human_bus_iron as HBI  # noqa: E402


def _seg(net, layer, pts, width=6.0):
    return TrackSeg(net=net, layer=layer, width=width, pts=tuple(pts))


def test_fast_cpu3_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(HBI.ENV_FLAG_V23_FAST_CPU3, raising=False)
    assert HBI._v23_fast_cpu3_enabled() is False
    monkeypatch.setenv(HBI.ENV_FLAG_V23_FAST_CPU3, "0")
    assert HBI._v23_fast_cpu3_enabled() is False
    monkeypatch.setenv(HBI.ENV_FLAG_V23_FAST_CPU3, "1")
    assert HBI._v23_fast_cpu3_enabled() is True


def test_fast_join_matches_original_greedy_order() -> None:
    """The hash joiner must pick the SAME lowest-index candidate as the scan."""
    segs = [
        (0.0, 0.0, 10.0, 0.0),
        (10.0, 0.0, 10.0, 10.0),
        (10.0, 10.0, 0.0, 10.0),
        (50.0, 50.0, 60.0, 50.0),
        (60.0, 50.0, 60.0, 60.0),
        (0.0, 0.0, -5.0, 0.0),
    ]
    tol = HBI.JOIN_TOL_MIL
    # Historical loop, verbatim copy of the pre-Wave-3 body.
    remaining = list(range(len(segs)))
    tol2 = tol * tol
    chains = []
    while remaining:
        start = remaining.pop(0)
        x0, y0, x1, y1 = segs[start]
        chain = [(x0, y0), (x1, y1)]
        progressed = True
        while progressed and remaining:
            progressed = False
            ex, ey = chain[-1]
            for j in list(remaining):
                ax, ay, bx, by = segs[j]
                if (ax - ex) ** 2 + (ay - ey) ** 2 <= tol2:
                    chain.append((bx, by))
                elif (bx - ex) ** 2 + (by - ey) ** 2 <= tol2:
                    chain.append((ax, ay))
                else:
                    continue
                remaining.remove(j)
                progressed = True
                break
        if len(chain) >= 3:
            chains.append(tuple(chain))
    assert HBI._acute_join_fast(segs, tol) == chains


def test_acute_count_off_equals_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """ON and OFF produce the identical acute-corner count on a real polyline set."""
    tracks = [
        _seg("N1", 0, [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]),
        _seg("N1", 0, [(10.0, 10.0), (20.0, 10.0), (20.0, 0.0)]),
        _seg("N1", 0, [(20.0, 0.0), (30.0, 0.0)]),
        _seg("N2", 1, [(0.0, 20.0), (5.0, 20.0), (5.0, 25.0), (0.0, 25.0)]),
        _seg("N2", 1, [(0.0, 25.0), (-5.0, 25.0), (-5.0, 20.0)]),
    ]
    monkeypatch.delenv(HBI.ENV_FLAG_V23_FAST_CPU3, raising=False)
    off = HBI._acute_count(tracks)
    off_q = HBI._acute_count_quantized(tracks)
    monkeypatch.setenv(HBI.ENV_FLAG_V23_FAST_CPU3, "1")
    on = HBI._acute_count(tracks)
    on_q = HBI._acute_count_quantized(tracks)
    assert off == on
    assert off_q == on_q


def test_acute_count_off_equals_on_random_tracks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Randomised equivalence on chains with shared endpoints."""
    rng = __import__("random").Random(20261229)
    tracks = []
    for k in range(40):
        x, y = rng.randint(0, 200), rng.randint(0, 200)
        pts = [(float(x), float(y))]
        for _ in range(rng.randint(2, 6)):
            x += rng.choice([-12, -6, 0, 6, 12])
            y += rng.choice([-12, -6, 0, 6, 12])
            pts.append((float(x), float(y)))
        tracks.append(_seg(f"N{k % 5}", k % 3, pts))
    monkeypatch.delenv(HBI.ENV_FLAG_V23_FAST_CPU3, raising=False)
    off = HBI._acute_count(tracks)
    monkeypatch.setenv(HBI.ENV_FLAG_V23_FAST_CPU3, "1")
    on = HBI._acute_count(tracks)
    assert off == on
