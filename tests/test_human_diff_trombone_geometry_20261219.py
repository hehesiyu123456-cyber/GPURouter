"""``human_diff._trombone`` must emit what its docstring promises (2026-12-19).

Before the fix every internal point sat on the same lateral offset, so the
"n teeth" collapsed into one shoulder: the polyline gained ``2s(sqrt(2)-1)``
for the whole span while the caller credited ``n * 2s(sqrt(2)-1)``.  These
tests pin the real geometry: per-tooth gain, 45-degree legs, bounded swing.
"""
import math

import pytest

from gpurouter.engine import human_diff


def _length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _legs(pts):
    return [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]


def _offsets(pts, a, b):
    (x0, y0), (x1, y1) = a, b
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    return [-(x - x0) * uy + (y - y0) * ux for x, y in pts]


def _per_tooth_gain(s):
    return 2.0 * s * (math.sqrt(2.0) - 1.0)


@pytest.mark.parametrize("span,target", [(200.0, 42.0), (200.0, 6.0), (600.0, 120.0), (95.0, 30.0)])
def test_polyline_gain_matches_the_credited_gain(span, target):
    a, b = (0.0, 0.0), (span, 0.0)
    pts = human_diff._trombone(a, b, human_diff.MAX_SWING_MIL, target)
    assert pts is not None and pts[0] == a and pts[-1] == b
    gain = _length(pts) - span
    # The gain is at most the target (+0.5 slack the search allows) and, for
    # these targets, the search must actually find a useful trombone.
    assert gain <= target + 0.5
    assert gain > 0.5 * min(target, span * 0.2)
    # Every leg is either a plateau / baseline run or an exact 45-degree leg.
    top = max(abs(o) for o in _offsets(pts, a, b))
    assert top <= human_diff.MAX_SWING_MIL + 1e-6
    for (p, q), off_p, off_q in zip(zip(pts, pts[1:]), _offsets(pts, a, b), _offsets(pts, a, b)[1:]):
        dx, dy = abs(q[0] - p[0]), abs(q[1] - p[1])
        if abs(off_p - off_q) < 1e-9:
            assert min(dx, dy) < 1e-9  # straight along the baseline / plateau
        else:
            assert abs(dx - dy) < 1e-9  # 45-degree up / down leg


def test_many_teeth_gain_scales_with_tooth_count():
    """The regression itself: with the old shoulder bug n=7 and n=1 gave the same gain."""
    a, b = (0.0, 0.0), (200.0, 0.0)
    one = human_diff._trombone(a, b, human_diff.MAX_SWING_MIL, 6.0)
    seven = human_diff._trombone(a, b, human_diff.MAX_SWING_MIL, 42.0)
    gain_one = _length(one) - 200.0
    gain_seven = _length(seven) - 200.0
    assert gain_one <= 6.5
    assert gain_seven > 5.0 * gain_one  # seven teeth, not one shoulder
    # Swing never exceeds the cap, so more gain can only come from more teeth.
    assert max(abs(o) for o in _offsets(seven, a, b)) <= human_diff.MAX_SWING_MIL + 1e-6


def test_teeth_return_to_the_baseline_between_doglegs():
    a, b = (10.0, 20.0), (410.0, 20.0)
    pts = human_diff._trombone(a, b, human_diff.MAX_SWING_MIL, 120.0)
    offs = _offsets(pts, a, b)
    baseline = [i for i, o in enumerate(offs) if abs(o) < 1e-9]
    # start, end, and at least two baseline vertices per tooth (down-leg land + run end)
    assert len(baseline) >= 4
    legs = _legs(pts)
    assert min(legs) > human_diff.JOIN_TOL_MIL
    # End margins are respected: first and last leg are at least SEG_MARGIN long.
    assert legs[0] >= human_diff.SEG_MARGIN_MIL - 1e-9
    assert legs[-1] >= human_diff.SEG_MARGIN_MIL - 1e-9


def test_short_span_still_declines():
    assert human_diff._trombone((0.0, 0.0), (4.0, 0.0), human_diff.MAX_SWING_MIL, 40.0) is None
