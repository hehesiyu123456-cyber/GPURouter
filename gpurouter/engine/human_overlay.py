"""human_overlay — package B's one task-level cost overlay mechanism (wiring step 1).

Three overlays (integration_design_B.md, section 2) all land on one "effective history
grid" that every wavefront solve reads in place of ``history_dev``::

    effective[cell] = history[cell] * other * band (3 or 1) * ring (0.6 / 0.7)

  * reserve band    placed per differential pair, paid by every task but that pair:
                    a cell under it costs 3 times its history cost;
  * shadow field    while N is routed: 0.6 on the ring beside P, 1.3 on the rest of the ROI;
  * attraction ring while a bus member is routed: 0.7 beside the members already routed.

How it keeps its promises:

  * **Nothing overlaid -> the caller's own grid.** :meth:`CostOverlay.effective` returns the
    very ``history`` object it was given, so with the switches off the solver receives the
    same pointer as before package B (the "byte-for-byte" gate).
  * **``history`` is never written.** The effective grid lives in one float32 scratch grid of
    the same shape, allocated the first time something really is overlaid.
  * **Per task, undone per task.** A transient field exists for one call only.  A band is a
    count: placing it adds 1 to its cells, releasing it subtracts 1, in any order.
  * **Overlapping bands are not stacked.** A cell pays 3 when its count is positive, whether
    one band or several cover it; nothing is ever divided back, so no floating-point drift.
  * **Serial writes the ROI block only.** The wavefront kernel reads no cell outside the ROI
    it is given, so the serial path fills just that block and leaves the rest as it was.  A
    batch launch must share one ``history_dev`` object between all its specs, so the batch
    path computes the full board once per call (:meth:`CostOverlay.batch_history`).

The module holds no field of its own and reads no switch: the pathfinder hands over what the
three package-B modules measured.  It is array-agnostic (NumPy or CuPy through ``xp``) so the
whole mechanism unit-tests on NumPy.  Cell bookkeeping (deduplication, clipping to the ROI,
the excluded pair) runs on the host, where the modules produce their index arrays; only the
grid arithmetic runs on ``xp``.  ``cupy.unique`` is deliberately not used: it does not compile
in this project's environment.
"""
from __future__ import annotations

from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = ["BAND_MULT", "CostOverlay", "clamp_roi", "merge_rings", "rings_of"]

#: A cell under a reserve band costs this many times its history cost.
BAND_MULT = 3.0

#: One layer's cells: (layer, ys, xs, keys).  Host arrays, unique, ascending by key
#: (``key = y * nx + x``, i.e. row by row).
Part = Tuple[int, "np.ndarray", "np.ndarray", "np.ndarray"]


def clamp_roi(roi: Sequence[int], nx: int, ny: int) -> Tuple[int, int, int, int]:
    """``(rx0, ry0, rx1, ry1)`` clipped to the grid the way ``route_resident_gpu`` clips it.

    A negative bound is clipped, never passed on: in a slice it would count from the end.
    """
    rx0, ry0, rx1, ry1 = (int(v) for v in roi)
    return max(0, rx0), max(0, ry0), min(nx - 1, rx1), min(ny - 1, ry1)


# ---------------------------------------------------------------------------
# host-side cell helpers
# ---------------------------------------------------------------------------
def _host(arr: Any) -> np.ndarray:
    """An index array as a flat int64 NumPy array (a device array is fetched)."""
    get = getattr(arr, "get", None)
    if callable(get):
        arr = get()
    return np.asarray(arr, dtype=np.int64).reshape(-1)


def _in_roi(ys: np.ndarray, xs: np.ndarray, rx0: int, ry0: int, rx1: int, ry1: int
            ) -> Tuple[np.ndarray, np.ndarray]:
    """The cells that fall inside the clipped ROI."""
    keep = (ys >= ry0) & (ys <= ry1) & (xs >= rx0) & (xs <= rx1)
    return ys[keep], xs[keep]


def _union(parts: Iterable[Part], nx: int) -> Tuple[Part, ...]:
    """Per layer, the union of the given cells: unique, ascending."""
    by_layer: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for li, ys, xs, _keys in parts:
        if ys.size:
            by_layer.setdefault(li, []).append((ys, xs))
    out: List[Part] = []
    for li in sorted(by_layer):
        keys = np.unique(np.concatenate([ys * nx + xs for ys, xs in by_layer[li]]))
        out.append((li, keys // nx, keys % nx, keys))
    return tuple(out)


def _member(parts: Sequence[Part], li: int, keys: np.ndarray) -> np.ndarray:
    """Which of ``keys`` (all on layer ``li``) are cells of ``parts``."""
    for pli, _ys, _xs, pkeys in parts:
        if pli == li:
            if keys.size == 0:
                return np.zeros(0, dtype=bool)
            pos = np.searchsorted(pkeys, keys)
            np.minimum(pos, pkeys.size - 1, out=pos)
            return pkeys[pos] == keys
    return np.zeros(keys.shape, dtype=bool)


def _cell_items(cells: Any) -> Iterable[Tuple[int, Any, Any]]:
    """``cells`` as ``(layer, ys, xs)`` items.

    Accepted: an iterable of such triples (what :meth:`CostOverlay.push_band` documents), a
    ``{layer: (ys, xs)}`` mapping, or a module dictionary whose ``band`` / ``ring`` is that
    mapping (the result of ``human_diffpair.reserve_band``).
    """
    if isinstance(cells, Mapping):
        if "band" in cells or "ring" in cells:
            cells = cells["band"] if "band" in cells else cells["ring"]
        for li, yx in cells.items():
            yield int(li), yx[0], yx[1]
    else:
        for li, ys, xs in cells:
            yield int(li), ys, xs


def _norm_parts(cells: Any, shape: Tuple[int, int, int]) -> Tuple[Part, ...]:
    """``cells`` normalised: per layer, int64, unique, ascending, inside the grid."""
    nl, ny, nx = shape
    per: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for li, ys, xs in _cell_items(cells):
        if not 0 <= li < nl:
            raise ValueError("layer %r is outside 0..%d" % (li, nl - 1))
        ys, xs = _host(ys), _host(xs)
        if ys.shape != xs.shape:
            raise ValueError("ys and xs do not have the same length")
        if ys.size and (ys.min() < 0 or ys.max() >= ny or xs.min() < 0 or xs.max() >= nx):
            raise ValueError("a cell lies outside the %dx%d grid" % (nx, ny))
        if ys.size:
            per.setdefault(li, []).append((ys, xs))
    return _union([(li, ys, xs, None) for li, parts in per.items() for ys, xs in parts], nx)


def rings_of(field: Mapping[str, Any]) -> Tuple[Tuple[int, np.ndarray, np.ndarray, float], ...]:
    """A module field as :meth:`CostOverlay.effective` takes its ``rings``.

    A field dictionary is what the three package-B modules return: ``ring`` =
    ``{layer: (ys, xs)}``, one multiplier ``mult_ring`` for the whole ring.
    """
    mult = float((field or {}).get("mult_ring", 1.0))
    if not mult > 0.0:
        raise ValueError("mult_ring must be > 0")
    ring = (field or {}).get("ring") or {}
    out = []
    for li in sorted(ring):
        ys, xs = ring[li]
        out.append((int(li), _host(ys), _host(xs), mult))
    return tuple(out)


def merge_rings(fields: Iterable[Optional[Mapping[str, Any]]]) -> Dict[str, Any]:
    """The union of several field dictionaries: per layer, deduplicated, ascending cells.

    A cell under several rings is discounted once, by the smallest ``mult_ring`` among them (a
    ring never stacks with itself).  Fields that disagree on ``mult_other`` cannot be merged
    (``ValueError``): that multiplier belongs to the whole ROI, not to a ring.  ``None``
    entries are ignored; the other keys of the first field are kept.
    """
    given = [f for f in fields if f]
    if not given:
        return {"ring": {}, "mult_ring": 1.0, "mult_other": 1.0}
    other = float(given[0].get("mult_other", 1.0))
    for f in given[1:]:
        if abs(float(f.get("mult_other", 1.0)) - other) > 1e-9:
            raise ValueError("fields with different mult_other cannot be merged")
    by_layer: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for f in given:
        for li, (ys, xs) in (f.get("ring") or {}).items():
            by_layer.setdefault(int(li), []).append((_host(ys), _host(xs)))
    ring: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for li in sorted(by_layer):
        pairs = np.unique(np.stack([np.concatenate([ys for ys, _xs in by_layer[li]]),
                                    np.concatenate([xs for _ys, xs in by_layer[li]])], axis=1), axis=0)
        ring[li] = (pairs[:, 0].astype(np.int32), pairs[:, 1].astype(np.int32))
    out = dict(given[0])
    out["ring"] = ring
    out["mult_ring"] = min(float(f.get("mult_ring", 1.0)) for f in given)
    out["mult_other"] = other
    return out


def _nbytes(arr: Any) -> int:
    return 0 if arr is None else int(arr.nbytes)


class CostOverlay:
    """The task-level cost overlay of one routing run.

    ``__init__`` allocates nothing.  The float32 scratch grid (the shape of ``history``) is
    allocated by the first :meth:`effective` that really overlays something; the int16 band
    count grid by the first :meth:`push_band` that covers a cell.

    ``shape`` is ``(nl, ny, nx)``; ``roi`` is ``(rx0, ry0, rx1, ry1)`` in inclusive cell
    bounds, ``ys`` / ``xs`` are row / column indices, exactly as the solver uses them.
    """

    def __init__(self, xp: Any, shape: Sequence[int]) -> None:
        self.xp = xp
        self.shape: Tuple[int, int, int] = (int(shape[0]), int(shape[1]), int(shape[2]))
        self._scratch: Any = None
        self._count: Any = None
        self._bands: Dict[Any, Tuple[Part, ...]] = {}
        self._bdev: Dict[Any, Tuple[Tuple[int, Any, Any], ...]] = {}
        self._union: Dict[Any, Tuple[Part, ...]] = {}

    # -- what a solve reads -----------------------------------------------------
    def effective(self, history: Any, roi: Sequence[int], *, rings: Sequence = (),
                  other: float = 1.0, band_mult: float = BAND_MULT,
                  exclude_pair: Any = None) -> Any:
        """The grid one solve reads instead of ``history``; ``history`` itself if nothing is overlaid.

        ``rings``: ``((li, ys, xs, mult), ...)`` cells that get their own multiplier (a cell
        under several rings takes the smallest multiplier, never their product).
        ``other``: the multiplier of every other cell of the ROI.
        ``exclude_pair``: a placed band key whose cells this task does not pay for; a cell of
        that band which another band covers as well is still paid.
        Band cells cost ``history * band_mult * other``; ring cells ``history * mult * other``
        times ``band_mult`` where a band covers them too.  Only the ROI block is written; the
        caller must not read outside it (the wavefront kernel never does).
        """
        if not other > 0.0 or not band_mult > 0.0:
            raise ValueError("the multipliers must be > 0")
        nl, ny, nx = self.shape
        o, band = float(other), float(band_mult)
        given = []
        for li, ys, xs, mult in rings:
            li = int(li)
            if not 0 <= li < nl:
                raise ValueError("layer %r is outside 0..%d" % (li, nl - 1))
            if not mult > 0.0:
                raise ValueError("the ring multiplier must be > 0")
            ys, xs = _host(ys), _host(xs)
            if ys.shape != xs.shape:
                raise ValueError("ys and xs do not have the same length")
            given.append((li, ys, xs, float(mult)))
        if exclude_pair is not None and exclude_pair not in self._bands:
            raise KeyError("exclude_pair %r: no such band is placed" % (exclude_pair,))
        given = [ring for ring in given if ring[1].size]
        bands = self.band_cells(exclude_pair)
        if not given and o == 1.0 and not bands:
            return history

        rx0, ry0, rx1, ry1 = clamp_roi(roi, nx, ny)
        if rx0 > rx1 or ry0 > ry1:                      # an empty ROI: overlay the whole grid
            rx0, ry0, rx1, ry1 = 0, 0, nx - 1, ny - 1
        sl = (slice(ry0, ry1 + 1), slice(rx0, rx1 + 1))
        xp = self.xp
        scratch = self._scratch
        if scratch is None:
            scratch = self._scratch = xp.empty(self.shape, dtype=history.dtype)
        blk, base = scratch[(slice(None),) + sl], history[(slice(None),) + sl]
        blk[...] = base
        if o != 1.0:
            blk *= xp.float32(o)
        if bands:
            count = self._count[(slice(None),) + sl]
            if exclude_pair is None:
                pay = count > 0
            else:
                # the pair's own band is not paid; a cell that another band covers as well is:
                # that is "its count minus one is still positive"
                count = count.copy()
                for li, ys, xs, _keys in self._bands[exclude_pair]:
                    ys, xs = _in_roi(ys, xs, rx0, ry0, rx1, ry1)
                    if ys.size:
                        count[li, xp.asarray(ys - ry0), xp.asarray(xs - rx0)] -= xp.int16(1)
                pay = count > 0
            costly = base * xp.float32(band)
            if o != 1.0:
                costly = costly * xp.float32(o)
            blk[...] = xp.where(pay, costly, blk)
        # weakest ring first, so where two rings share a cell the stronger multiplier wins
        for li, ys, xs, mult in sorted(given, key=lambda r: -r[3]):
            ys, xs = _in_roi(ys, xs, rx0, ry0, rx1, ry1)
            if ys.size == 0:
                continue
            yd, xd = xp.asarray(ys), xp.asarray(xs)
            vals = history[li, yd, xd] * xp.float32(mult)
            if o != 1.0:
                vals = vals * xp.float32(o)
            if bands:
                under = _member(bands, li, ys * nx + xs)
                if under.any():
                    vals = vals * xp.asarray(np.where(under, band, 1.0).astype(np.float32))
            blk[li, yd - ry0, xd - rx0] = vals
        return scratch

    def solve_history(self, history: Any, roi: Sequence[int], field: Optional[Mapping[str, Any]] = None) -> Any:
        """The grid one serial solve reads for a task routed under ``field``.

        ``field`` is the call's transient field: a module field dictionary (``ring``,
        ``mult_ring``, ``mult_other``) or the rings themselves (``((li, ys, xs, mult), ...)``,
        ``other`` 1).  A dictionary may carry an ``exclude_pair`` entry for a task that belongs
        to a pair holding a band.  ``None`` means: bands only.  No band and nothing in the
        field gives ``history`` itself.
        """
        if field is None:
            return self.effective(history, roi)
        if not isinstance(field, Mapping):
            return self.effective(history, roi, rings=tuple(field))
        return self.effective(history, roi, rings=rings_of(field),
                              other=float(field.get("mult_other", 1.0)),
                              exclude_pair=field.get("exclude_pair"))

    def batch_history(self, history: Any) -> Any:
        """The one grid every spec of a batch launch reads: ``history`` itself without a band."""
        if not self.has_bands():
            return history
        return self.effective(history, (0, 0, self.shape[2] - 1, self.shape[1] - 1))

    # -- reserve bands ----------------------------------------------------------
    def push_band(self, key: Hashable, cells: Any) -> int:
        """Place the reserve band ``key``; returns how many distinct cells it covers.

        ``cells``: ``((li, ys, xs), ...)``, a ``{li: (ys, xs)}`` mapping or a module band
        dictionary.  A cell listed twice, or lying under another band, is counted, not stacked.
        """
        if key in self._bands:
            raise ValueError("band %r is already placed" % (key,))
        parts = _norm_parts(cells, self.shape)
        if parts and self._count is None:
            self._count = self.xp.zeros(self.shape, dtype=self.xp.int16)
        dev = []
        for li, ys, xs, _keys in parts:
            yd, xd = self.xp.asarray(ys), self.xp.asarray(xs)
            self._count[li, yd, xd] += self.xp.int16(1)
            dev.append((li, yd, xd))
        self._bands[key] = parts
        self._bdev[key] = tuple(dev)
        self._union.clear()
        return sum(ys.size for _li, ys, _xs, _keys in parts)

    def release_band(self, key: Hashable) -> None:
        """Remove the band ``key`` (``KeyError`` when it is not placed)."""
        self._bands.pop(key)
        for li, yd, xd in self._bdev.pop(key):
            self._count[li, yd, xd] -= self.xp.int16(1)
        self._union.clear()

    def release_all(self) -> int:
        """Remove every band; returns how many were placed."""
        placed = len(self._bands)
        for key in list(self._bands):
            self.release_band(key)
        return placed

    def has_band(self, key: Hashable) -> bool:
        return key in self._bands

    def has_bands(self, exclude: Any = None) -> bool:
        """True while at least one cell is under a band (any band but ``exclude``)."""
        return bool(self.band_cells(exclude))

    def band_cells(self, exclude: Any = None) -> Tuple[Part, ...]:
        """The cells under a placed band: ``((li, ys, xs, keys), ...)``, host arrays, ascending.

        With ``exclude`` (a placed band key) the cells of that band are left out unless
        another band covers them.  Cached until a band is placed or removed.
        """
        cached = self._union.get(exclude)
        if cached is None:
            cached = self._union[exclude] = _union(
                [part for k, parts in self._bands.items() if k != exclude for part in parts],
                self.shape[2])
        return cached

    # -- size, for the run's statistics -------------------------------------------
    def stats(self) -> Dict[str, Any]:
        return {
            "scratch_bytes": _nbytes(self._scratch),
            "count_bytes": _nbytes(self._count),
            "bands": len(self._bands),
            "band_cells": sum(ys.size for _li, ys, _xs, _keys in self.band_cells()),
        }
