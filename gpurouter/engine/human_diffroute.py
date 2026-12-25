"""human_diffroute — routing-time differential-pair length equalisation prototype.

Package B step 4 (phase-A prototype, pure CPU, no GPU, no env read at import).

The problem it addresses (scratch/pkgB_20261218/b3_rootcause_probe.json): on the
M4 benchmark the v2 ruler's 13 differential pairs have their copper mostly from
the fanout planner's pad-escape stubs; the pairs that do have a main line are
either already coupled (8 pairs, mean 0.9049) or have a main-line skew that the
post-route ``human_diff`` trombone cannot fix because the short branch has no
straight long enough for a legal meander.

This module supplies the two routing-time primitives the wiring step can call
without touching the wavefront kernel:

  * :func:`pair_length_gap` — main-line lengths of P and N (the v2 ruler's
    ``branch_net_length``, pad-escape stubs left out), the skew and which side
    is short, i.e. *what* to equalise.
  * :func:`brake_field` — a transient cost field (the same dictionary shape
    ``human_overlay.CostOverlay.solve_history`` already takes) whose ring is a
    strip laid *across* the short branch's longest main-line straight.  While
    the short branch is routed under this field the straight costs
    ``mult_ring`` times its history cost, so the wavefront detours around the
    strip and the routed branch comes out longer.  ``mult_ring`` > 1 is a
    penalty: ``CostOverlay.effective`` only requires the multiplier to be > 0.
  * :func:`equalize_plan` — the whole per-pair decision: given the two routed
    branches and the pair tolerance, the extra length the short branch needs,
    the strip width that should add roughly that much, and the field to hand to
    the next serial solve of the short branch (``None`` when nothing is to be
    done).  ``within-tolerance``, ``no-straight``, ``hopeless`` (the gap is
    larger than the pair cap), ``no-band-cells`` and ``ok`` are the reasons.

The geometry mirrors :mod:`human_diffpair` (grid convention ``gx = round((x -
ox) / pitch)``, cell centre ``ox + gx * pitch``; ``origin`` = ``(sfield.ox,
sfield.oy)``, ``bounds`` = ``(sfield.nx, sfield.ny)``) so the fields can be
merged with the shadow field via ``human_overlay.merge_rings`` when both are
active.

Nothing here is wired into ``pathfinder.py`` yet: the wiring (a re-route of the
short branch under the brake field when the pair comes out of tolerance) is a
separate, switch-guarded step.  Everything is deterministic and unit-tested on
NumPy in ``tests/test_human_diffroute_20261222.py``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "BRAKE_MULT",
    "BRAKE_MAX_WIDTH_MIL",
    "pair_length_gap",
    "brake_field",
    "equalize_plan",
    "DEFAULT_TOLERANCE_MIL",
]

#: Cost multiplier of the brake strip (a penalty: > 1).
BRAKE_MULT = 3.0

#: The strip never gets wider than this (a detour around it adds ~2 x width).
BRAKE_MAX_WIDTH_MIL = 42.0

#: Fallback pair tolerance (mil); the caller passes the per-net one when known.
DEFAULT_TOLERANCE_MIL = 5.0


def _pad_centres(pads: Any) -> Optional[Dict[str, List[Tuple[float, float]]]]:
    """``net -> [(x, y), ...]`` from a board, pads or ``(net, x, y)`` tuples."""
    if pads is None:
        return None
    if isinstance(pads, dict):
        return pads
    if hasattr(pads, "pads") and not hasattr(pads, "x"):
        pads = pads.pads
    if hasattr(pads, "x"):
        pads = (pads,)
    out: Dict[str, List[Tuple[float, float]]] = {}
    for pd in pads:
        if isinstance(pd, dict):
            net, x, y = pd.get("net", ""), pd["x"], pd["y"]
        elif hasattr(pd, "x"):
            net, x, y = getattr(pd, "net", ""), pd.x, pd.y
        else:
            net, x, y = pd[0], pd[1], pd[2]
        if net:
            out.setdefault(str(net), []).append((float(x), float(y)))
    return out


def _branch_main_length(task: Any, centres: Optional[Dict[str, List[Tuple[float, float]]]],
                        stub_max_mil: float = 30.0, touch_tol_mil: float = 2.0) -> float:
    """Main-line length of a branch: every track minus the pad-escape stubs.

    A stub is a track at most ``stub_max_mil`` long with one end within
    ``touch_tol_mil`` of a pad of the same net (the v2 ruler's rule, mirrored
    from ``benchmarks/human_likeness_eval._is_fanout_stub``).
    """
    net = str(getattr(task, "net", "") or "")
    pts_list = _pad_centres_for_net(centres, net)
    total = 0.0
    for seg in getattr(task, "tracks", ()) or ():
        pts = list(getattr(seg, "pts", ()) or ())
        if len(pts) < 2:
            continue
        L = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
        if L <= 0.0:
            continue
        if pts_list is not None and L <= float(stub_max_mil):
            ends = (pts[0], pts[-1])
            if any(math.hypot(e[0] - c[0], e[1] - c[1]) <= touch_tol_mil
                   for e in ends for c in pts_list):
                continue
        total += L
    return total


def _pad_centres_for_net(centres: Optional[Dict[str, List[Tuple[float, float]]]], net: str):
    if centres is None:
        return None
    return centres.get(net, [])


def pair_length_gap(p_task: Any, n_task: Any, tolerance_mil: Optional[float] = None,
                    pads: Any = None) -> Dict[str, Any]:
    """Main-line lengths of P and N, their skew, and the extra length needed.

    ``pads`` (a board, its pads, or ``(net, x, y)`` tuples) makes pad-escape
    stubs count as 0, exactly like the v2 ruler; without it every track counts.
    ``tolerance_mil`` is floored at 1 mil (``human_diff``'s rule).

    Returns ``{'p_len_mil', 'n_len_mil', 'skew_mil', 'tolerance_mil',
    'short', 'need_add_mil'}``.  ``short`` is ``'P'``, ``'N'`` or ``None``;
    ``need_add_mil`` is what the short branch has to gain to be within
    tolerance (0 when it already is, or when a branch has no main line).
    """
    centres = _pad_centres(pads)
    lp = _branch_main_length(p_task, centres)
    ln = _branch_main_length(n_task, centres)
    tol = max(1.0, float(DEFAULT_TOLERANCE_MIL if tolerance_mil is None else tolerance_mil))
    if lp <= 0.0 and ln <= 0.0:
        return {"p_len_mil": lp, "n_len_mil": ln, "skew_mil": 0.0,
                "tolerance_mil": tol, "short": None, "need_add_mil": 0.0}
    skew = abs(lp - ln)
    need = max(0.0, skew - tol)
    short = None
    if need > 0.0:
        short = "P" if lp < ln else "N"
    return {"p_len_mil": round(lp, 4), "n_len_mil": round(ln, 4),
            "skew_mil": round(skew, 4), "tolerance_mil": tol,
            "short": short, "need_add_mil": round(need, 4)}


def _longest_straight(task: Any) -> Optional[Dict[str, Any]]:
    """The longest sub-segment between stored vertices of ``task.tracks``.

    Returns ``{'layer', 'a', 'b', 'span', 'width', 'ux', 'uy'}`` or ``None``.
    Collinear vertices are not merged (the same straight definition as
    ``human_diffpair.branch_straights``): the brake strip is laid across one
    stored straight.
    """
    best = None
    for seg in getattr(task, "tracks", ()) or ():
        pts = list(getattr(seg, "pts", ()) or ())
        if len(pts) < 2:
            continue
        w = float(getattr(seg, "width", 0.0) or 0.0)
        li = int(getattr(seg, "layer", 0))
        for a, b in zip(pts[:-1], pts[1:]):
            span = math.hypot(b[0] - a[0], b[1] - a[1])
            if span <= 1e-9:
                continue
            if best is None or span > best["span"] + 1e-9:
                best = {"layer": li, "a": (float(a[0]), float(a[1])),
                        "b": (float(b[0]), float(b[1])), "span": span,
                        "width": w,
                        "ux": (b[0] - a[0]) / span, "uy": (b[1] - a[1]) / span}
    return best


def brake_field(short_task: Any, need_add_mil: float, pitch: float, *,
                mult: float = BRAKE_MULT,
                max_width_mil: float = BRAKE_MAX_WIDTH_MIL,
                origin: Tuple[float, float] = (0.0, 0.0),
                bounds: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """A cost field whose ring is a strip across the short branch's longest straight.

    The strip is centred on the midpoint of the straight, perpendicular to it,
    ``width = min(max_width_mil, need_add_mil / 2)`` mil wide either side of the
    centreline (a detour around a strip of half-width ``w`` adds about ``2w``
    mil of length) and one cell thick along the straight.  Cells are the grid
    cells whose centre lies inside the strip: ``|t| <= 0.5 * pitch`` along the
    straight and ``|o| <= half`` across it, where ``t`` / ``o`` are the along /
    across coordinates from the straight's midpoint.

    Returns ``{'ring': {layer: (ys, xs)}, 'mult_ring': mult, 'mult_other': 1.0,
    'layer', 'centre', 'half_width_mil', 'straight_span_mil', 'pitch'}``.
    ``ring`` is empty when the task has no track or the strip has no cells.
    """
    pitch = float(pitch)
    if not pitch > 0.0:
        raise ValueError("pitch must be > 0")
    out: Dict[str, Any] = {"ring": {}, "mult_ring": float(mult), "mult_other": 1.0,
                           "layer": None, "centre": None, "half_width_mil": 0.0,
                           "straight_span_mil": 0.0, "pitch": pitch}
    st = _longest_straight(short_task)
    if st is None or need_add_mil <= 0.0:
        return out
    half = min(float(max_width_mil), float(need_add_mil) / 2.0)
    if half <= 0.0:
        return out
    li = int(st["layer"])
    ax, ay = st["a"]
    bx, by = st["b"]
    cx, cy = 0.5 * (ax + bx), 0.5 * (ay + by)
    ux, uy = st["ux"], st["uy"]
    nx, ny = -uy, ux
    ox, oy = float(origin[0]), float(origin[1])
    out["layer"] = li
    out["centre"] = (cx, cy)
    out["half_width_mil"] = round(half, 4)
    out["straight_span_mil"] = round(st["span"], 4)
    # cells within the strip: |t| <= 0.5 pitch (one cell thick along), |o| <= half
    r = half + pitch
    gx0 = int(math.floor((cx - r - ox) / pitch))
    gx1 = int(math.ceil((cx + r - ox) / pitch))
    gy0 = int(math.floor((cy - r - oy) / pitch))
    gy1 = int(math.ceil((cy + r - oy) / pitch))
    if bounds is not None:
        nx_b, ny_b = int(bounds[0]), int(bounds[1])
        gx0, gx1 = max(0, gx0), min(nx_b - 1, gx1)
        gy0, gy1 = max(0, gy0), min(ny_b - 1, gy1)
    if gx1 < gx0 or gy1 < gy0:
        return out
    xs = ox + np.arange(gx0, gx1 + 1, dtype=np.float64) * pitch
    ys = oy + np.arange(gy0, gy1 + 1, dtype=np.float64) * pitch
    px = xs[None, :] - cx
    py = ys[:, None] - cy
    t = px * ux + py * uy
    o = px * nx + py * ny
    mask = (np.abs(t) <= 0.5 * pitch + 1e-9) & (np.abs(o) <= half + 1e-9)
    my, mx = np.nonzero(mask)
    if my.size:
        out["ring"] = {li: ((my + gy0).astype(np.int32), (mx + gx0).astype(np.int32))}
    return out


def equalize_plan(p_task: Any, n_task: Any, pitch: float, *,
                  tolerance_mil: Optional[float] = None,
                  pads: Any = None,
                  max_add_mil: float = 278.0,
                  origin: Tuple[float, float] = (0.0, 0.0),
                  bounds: Optional[Tuple[int, int]] = None,
                  mult: float = BRAKE_MULT) -> Dict[str, Any]:
    """What the routing step should do about one routed pair's skew.

    Returns ``{'gap': pair_length_gap(...), 'field': field or None, 'reason':
    'within-tolerance' | 'no-main-line' | 'hopeless' | 'no-band-cells' | 'ok',
    'short_task': 'P' | 'N' | None, 'need_add_mil'}``.

    ``hopeless``: the needed gain is larger than ``max_add_mil`` (the pair cap
    of a trombone is ~278 mil, so a single brake strip cannot close it).
    """
    gap = pair_length_gap(p_task, n_task, tolerance_mil=tolerance_mil, pads=pads)
    out: Dict[str, Any] = {"gap": gap, "field": None, "reason": "", "short_task": None,
                           "need_add_mil": 0.0}
    short = gap["short"]
    if short is None:
        out["reason"] = ("within-tolerance"
                         if (gap["p_len_mil"] > 0.0 or gap["n_len_mil"] > 0.0)
                         else "no-main-line")
        return out
    need = float(gap["need_add_mil"])
    out["short_task"] = short
    out["need_add_mil"] = need
    if need > float(max_add_mil):
        out["reason"] = "hopeless"
        return out
    short_obj = p_task if short == "P" else n_task
    field = brake_field(short_obj, need, pitch, mult=mult, origin=origin, bounds=bounds)
    if not field["ring"]:
        out["reason"] = "no-band-cells"
        return out
    out["field"] = field
    out["reason"] = "ok"
    return out
