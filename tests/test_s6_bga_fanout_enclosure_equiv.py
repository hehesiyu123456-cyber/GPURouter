"""A4 · equivalence gates for batched sibling-enclosure detection.

Four gates, all offline / CPU / Shapely-only:
  G1  vectorized array buffer == per-pad .buffer(3.0), bit-for-bit
      (``equals_exact(tol=0)`` and ``wkb``).
  G2  batched STRtree.query(rays) candidate sets == brute-force enumeration
      over the (self-excluded) buffered siblings.
  G3  4-ray ``hits == 4`` semantics == the pristine per-call reference,
      including the 3/4 -> False lock and self-exclusion.
  G4  randomized fixtures (boundary / tangent / overlap / duplicate pad_id)
      produce per-pad output identical to the reference, and full
      ``plan_board_fanout`` output identical to the pristine baseline module.

The reference implementation is kept in this test file only; production code
never imports it.  Any regression here is a hard blocker for the optimization.
"""
from __future__ import annotations

import importlib.util
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.affinity import rotate as _rotate, translate as _translate
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import (  # noqa: E402
    BoardIR, GlobalDesignRules, Pad, build_standard_stackup,
)
from gpurouter.engine import fanout as prod  # noqa: E402

_BASELINE = Path(__file__).resolve().parents[2] / "scratch" / "task_a4_fanout_batch_20261212" / "fanout_baseline.py"
if not _BASELINE.is_file():
    _BASELINE = Path(__file__).resolve().parents[1] / "fanout_baseline.py"
# Load with a synthetic package name inside gpurouter.engine so the pristine
# module's relative imports (``from ..core.constraints import ...``) resolve.
import gpurouter.engine  # noqa: E402

_spec = importlib.util.spec_from_file_location("gpurouter.engine._fanout_pristine_baseline",
                                               str(_BASELINE))
assert _spec is not None and _spec.loader is not None
ref_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ref_mod
_spec.loader.exec_module(ref_mod)

# Reference implementation: verbatim from the pristine 627-line fanout.py:89.
def _is_enclosed_by_siblings_ref(pad: Pad, siblings: list[Pad]) -> bool:
    if len(siblings) < 5:
        return False
    px, py = pad.x, pad.y
    dirs = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
    shapes = [sib.shape_geom.buffer(3.0) for sib in siblings if sib.pad_id != pad.pad_id]
    if not shapes:
        return False
    tree = STRtree(shapes)
    hits = 0
    for dx, dy in dirs:
        ray = LineString([(px + dx * 2.0, py + dy * 2.0), (px + dx * 180.0, py + dy * 180.0)])
        for idx in tree.query(ray):
            if ray.intersects(shapes[int(idx)]):
                hits += 1
                break
    return hits == 4


def _pad(pid: int, x: float, y: float, geom=None, net: str = "N", comp: str = "U1") -> Pad:
    return Pad(
        pad_id=pid, ref=f"{comp}.{pid}", component=comp, pin_number=str(pid),
        net=net, x=x, y=y, layers=(0,),
        shape_geom=geom if geom is not None else Point(x, y).buffer(6.0, quad_segs=12),
    )


def _rays(pad: Pad) -> list[LineString]:
    px, py = pad.x, pad.y
    dirs = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))
    return [LineString([(px + dx * 2.0, py + dy * 2.0),
                        (px + dx * 180.0, py + dy * 180.0)]) for dx, dy in dirs]


# ---------------------------------------------------------------------------
# G1 · array buffer vs per-pad buffer, bit-for-bit
# ---------------------------------------------------------------------------
def test_g1_array_buffer_bitwise_equal_to_per_pad() -> None:
    geoms = [
        Point(0.0, 0.0).buffer(6.0, quad_segs=12),
        Point(30.0, 5.0).buffer(6.0, quad_segs=16),
        Polygon([(70, -3), (82, -3), (82, 3), (70, 3)]),
        _rotate(Polygon([(110, -1), (190, -1), (190, 1), (110, 1)]), 17.0),
        Point(220.0, 9.0).buffer(4.0, quad_segs=24),
        Point(250.0, -7.0).buffer(8.0, quad_segs=8),
        Point(280.0, 2.0).buffer(0.0),  # empty-ish degenerate fixture
    ]
    # Use the production helper so this gate pins the exact quad_segs setting:
    # shapely.buffer(array, 3.0) defaults to quad_segs=8 while geometry.buffer()
    # defaults to 16; forgetting the explicit 16 silently changes geometry.
    pads = [_pad(i, 0.0, 0.0, geom=g) for i, g in enumerate(geoms)]
    buffered, _, _ = prod._build_sibling_index(pads)
    assert len(buffered) == len(geoms)
    for i, g in enumerate(geoms):
        one = g.buffer(3.0)
        assert buffered[i].equals_exact(one, 0.0), f"array buffer mismatch at {i}"
        assert buffered[i].wkb == one.wkb, f"wkb mismatch at {i}"


# ---------------------------------------------------------------------------
# G2 · batched STRtree query == brute-force candidate enumeration
# ---------------------------------------------------------------------------
def test_g2_batched_tree_query_matches_brute_force() -> None:
    rng = random.Random(20261212)
    for _ in range(40):
        pads = [_pad(i, rng.uniform(-200, 200), rng.uniform(-200, 200),
                     geom=Point(rng.uniform(-200, 200), rng.uniform(-200, 200))
                     .buffer(rng.uniform(2, 10), quad_segs=rng.choice((8, 12, 16))))
                for i in range(rng.randint(5, 25))]
        buffered, ids, tree = prod._build_sibling_index(pads)
        center = _pad(9999, rng.uniform(-200, 200), rng.uniform(-200, 200))
        rays = _rays(center)
        # Batched query returns (2, n_pairs): row 0 = ray index, row 1 = tree
        # geometry index.  Compare its exact-intersects result set with the
        # brute-force enumeration for each ray.
        got = tree.query(np.asarray(rays, dtype=object))
        assert got.ndim == 2 and got.shape[0] == 2
        per_ray = {k: set() for k in range(4)}
        if got.size:
            for k, i in zip(got[0], got[1]):
                per_ray[int(k)].add(int(i))
        for k, ray in enumerate(rays):
            brute = {i for i in range(len(pads))
                     if ids[i] != center.pad_id and ray.intersects(buffered[i])}
            fast = {i for i in per_ray[k]
                    if ids[i] != center.pad_id and ray.intersects(buffered[i])}
            assert fast == brute


# ---------------------------------------------------------------------------
# G3 · four-ray hits==4 semantics, negative locks
# ---------------------------------------------------------------------------
def _surrounded_board() -> list[Pad]:
    # Center pad with four siblings close enough to be hit by all four rays.
    center = _pad(100, 500.0, 500.0)
    return [center,
            _pad(101, 540.0, 500.0), _pad(102, 460.0, 500.0),
            _pad(103, 500.0, 540.0), _pad(104, 500.0, 460.0)]


def test_g3_four_hits_true_and_three_hits_false() -> None:
    pads = _surrounded_board()
    center = pads[0]
    idx = prod._build_sibling_index(pads)
    assert _is_enclosed_by_siblings_ref(center, pads) is True
    assert prod._is_enclosed_by_siblings(center, pads, idx) is True
    # Remove east sibling -> only three of four rays can hit; must stay False.
    three = [p for p in pads if p.pad_id != 101]
    idx3 = prod._build_sibling_index(three)
    assert _is_enclosed_by_siblings_ref(center, three) is False
    assert prod._is_enclosed_by_siblings(center, three, idx3) is False


def test_g3_two_argument_form_and_short_circuit() -> None:
    pads = _surrounded_board()
    center = pads[0]
    # Public two-argument form remains supported with identical semantics.
    assert prod._is_enclosed_by_siblings(center, pads) == _is_enclosed_by_siblings_ref(center, pads)
    assert prod._is_enclosed_by_siblings(center, pads[:4]) is False
    assert prod._is_enclosed_by_siblings(center, []) is False
    # Duplicate pad_id 101: it is a *different* pad from the center (100), so
    # both copies remain eligible and the four directions still all hit.
    dup = pads + [_pad(101, 540.0, 500.0)]
    assert prod._is_enclosed_by_siblings(center, dup, prod._build_sibling_index(dup)) is True
    assert _is_enclosed_by_siblings_ref(center, dup) is True
    # Duplicate of the center's own id: both copies are excluded; with the
    # east sibling also removed only three directions remain -> False.
    self_dup = [p for p in pads if p.pad_id != 101] + [_pad(100, 500.0, 500.0)]
    assert prod._is_enclosed_by_siblings(center, self_dup,
                                         prod._build_sibling_index(self_dup)) is False
    assert _is_enclosed_by_siblings_ref(center, self_dup) is False


# ---------------------------------------------------------------------------
# G4 · randomized fixtures: per-pad and full-plan before/after equality
# ---------------------------------------------------------------------------
def _random_component(rng: random.Random, cid: int) -> list[Pad]:
    cx, cy = rng.uniform(-500, 500), rng.uniform(-500, 500)
    pads = []
    for i in range(rng.randint(5, 22)):
        angle = rng.uniform(0, 2 * math.pi)
        radius = rng.choice((0.0, 25.0, 40.0, 55.0, 80.0, 120.0))
        x, y = cx + math.cos(angle) * radius, cy + math.sin(angle) * radius
        kind = rng.randint(0, 5)
        if kind == 0:
            geom = Point(x, y).buffer(rng.uniform(3, 9), quad_segs=rng.choice((8, 12, 16)))
        elif kind == 1:
            w, h = rng.uniform(8, 30), rng.uniform(4, 14)
            geom = _rotate(Polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2),
                                           (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)]),
                                  rng.uniform(0, 90), origin=(x, y))
        elif kind == 2:
            geom = _rotate(Point(x, y).buffer(rng.uniform(6, 12), quad_segs=4),
                                  rng.uniform(0, 45), origin=(x, y))
        elif kind == 3:
            geom = LineString([(x - 20, y), (x + 20, y)]).buffer(2.0, cap_style="flat")
        elif kind == 4:
            # Exact tangent / near-miss at the 180 mil ray limit.
            geom = Point(x + rng.choice((178.0, 180.0, 182.0)), y).buffer(2.0, quad_segs=12)
        else:
            geom = Point(x, y).buffer(rng.uniform(4, 8), quad_segs=12)
        pads.append(_pad(cid * 1000 + i, x, y, geom=geom, comp=f"C{cid}"))
    return pads


def test_g4_random_per_pad_output_matches_reference() -> None:
    rng = random.Random(424242)
    checked = 0
    for cid in range(120):
        pads = _random_component(rng, cid)
        idx = prod._build_sibling_index(pads)
        for p in pads:
            new = prod._is_enclosed_by_siblings(p, pads, idx)
            old = _is_enclosed_by_siblings_ref(p, pads)
            assert new == old, f"component {cid} pad {p.pad_id}: {new} != {old}"
            checked += 1
    assert checked > 600


def _board_from_components(components: list[list[Pad]]) -> BoardIR:
    board = BoardIR(
        name="a4_equiv_random",
        outline=Polygon([(-2000, -2000), (2000, -2000), (2000, 2000), (-2000, 2000)]),
        layers=build_standard_stackup(4), rules=GlobalDesignRules(),
    )
    board.pads = [p for comp in components for p in comp]
    board.nets = {p.net: [q.pad_id for q in board.pads if q.net == p.net] for p in board.pads}
    return board


def _plan_snapshot(plan) -> dict:
    return {
        "anchors": {pid: (a.x, a.y, a.layers, a.escaped) for pid, a in plan.anchors.items()},
        "tracks": [(t.net, t.layer, t.pts, t.width, t.locked, t.source_tag) for t in plan.tracks],
        "vias": [(v.net, v.x, v.y, v.diameter, v.drill, v.start_layer,
                  v.end_layer, v.padstack, v.locked, v.source_tag) for v in plan.vias],
        "stats": dict(plan.stats),
    }


def test_g4_random_full_plan_output_matches_pristine_baseline() -> None:
    rng = random.Random(99001)
    # Boundary/tangent/overlap-heavy fixtures with wide pad shapes; keep them
    # inside a synthetic board so plan_board_fanout exercises the whole path.
    comps = []
    for cid in range(8):
        comp = _random_component(rng, cid)
        for p in comp:
            p.x = max(-800.0, min(800.0, p.x))
            p.y = max(-800.0, min(800.0, p.y))
            p.shape_geom = _translate(
                p.shape_geom,
                xoff=p.x - p.shape_geom.centroid.x,
                yoff=p.y - p.shape_geom.centroid.y,
            )
        comps.append(comp)
    board = _board_from_components(comps)
    cs = ConstraintsSet.from_board_defaults(board)
    before = _plan_snapshot(ref_mod.plan_board_fanout(board, cs, 0.0, 0.0, 2.0))
    after = _plan_snapshot(prod.plan_board_fanout(board, cs, 0.0, 0.0, 2.0))
    assert before == after
