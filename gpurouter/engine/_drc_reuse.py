"""S5 Task C — conservative, whitelist-based ExactDRC result reuse guard.

This module does **not** change the locked referee (``gpurouter/drc/exact_drc.py``)
or any judge decision. It only attaches a strong-equality cache key to a report
that was produced with the *default* ``check_board_drc`` parameters, so that a
later intermediate call on byte-for-byte identical geometry can reuse it
instead of re-running the ~3 s whole-board referee.

The key covers every input the referee reads:

1. board geometry / rules fingerprint — full layer specs (order, names, ids,
   kind, copper/dielectric/er), all numeric design rules, outline, pads, the
   net table (``board.nets``), keepouts and fixed copper;
2. routed-geometry fingerprint — tracks (net/layer/pts/width/locked/source),
   vias (net/x/y/diameter/drill/layers/padstack/locked) and ``unrouted_pairs``;
3. referee parameters — ``include_fixed``, ``include_same_footprint``,
   ``touch_tol_mil``, ``clearance_eps_mil``.

Any mismatch, missing marker, unknown report source or hashing exception forces
a fresh adjudication. Reuse is a whitelist, never a blacklist. Warning / other
categories are irrelevant here: the report is reused in full, so the three
judge counters (Clearance / Dangling / Unconnected) stay exactly identical.
"""
from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, Optional

from ..core.ir import BoardIR, DRCReport, RouteResult


#: Exact defaults of ``check_board_drc``. Only reports judged with these exact
#: parameters may carry a reuse key — CLI / SES-audit uses ``include_fixed=False``
#: and must never be treated as a reusable basis.
DEFAULT_JUDGE_PARAMS: Dict[str, Any] = {
    "include_fixed": True,
    "include_same_footprint": False,
    "touch_tol_mil": 0.05,
    "clearance_eps_mil": 0.08,
}

#: Attribute name for the basis marker already used by F1 in ``post_smooth``.
_BASIS_ATTR = "_smooth_judge_basis"
#: Attribute name for the strong-equality cache key attached by this module.
_KEY_ATTR = "_drc_reuse_key"

_log = logging.getLogger(__name__)


def _feed(h: Any, value: Any) -> None:
    """Feed an exact, type-tagged representation of ``value`` into a hash."""
    h.update(type(value).__name__.encode())
    h.update(repr(value).encode())


def _wkb(geom: Any) -> bytes:
    """Exact binary geometry, never a lossy approximation."""
    try:
        return geom.wkb
    except Exception:  # noqa: BLE001 - degenerate geometry: fall back to repr
        return repr(geom).encode()


def board_fingerprint(board: BoardIR) -> str:
    """Hash every board-side input ``check_board_drc`` reads.

    The board is immutable during the routing pipeline (rule overrides and DFM
    clamps are applied before the first DRC call), so this is computed once per
    cached report and again at reuse time for comparison.
    """
    h = hashlib.sha256()
    # v2: include the full layer specs and the net table. v1 omitted them;
    # changing board.nets could change Unconnected Pin without invalidating the
    # key, and future referees may read layer thickness / dielectric fields.
    h.update(b"board-v2")
    _feed(h, board.name)
    _feed(h, board.num_layers)
    for layer in board.layers:
        # LayerSpec is a frozen dataclass: vars() is unavailable, so use its
        # field order explicitly (index/name/easyeda_id/kind/copper_oz/
        # dielectric_mil/er). Order and count are covered by the loop itself.
        for field in ("index", "name", "easyeda_id", "kind",
                      "copper_oz", "dielectric_mil", "er"):
            _feed(h, field)
            _feed(h, getattr(layer, field, None))
    rules = board.rules
    for field in sorted(vars(rules)):
        _feed(h, field)
        _feed(h, getattr(rules, field))
    h.update(_wkb(board.outline))
    # The net table drives routable_nets()/Unconnected Pin; its absence from v1
    # was a real key-coverage gap. Sort by name so the digest is deterministic.
    _feed(h, [(name, list(pad_ids)) for name, pad_ids in sorted(board.nets.items())])
    for pad in board.pads:
        _feed(h, pad.pad_id)
        _feed(h, pad.net)
        _feed(h, pad.x)
        _feed(h, pad.y)
        _feed(h, pad.layers)
        _feed(h, pad.drill_diameter)
        _feed(h, pad.component)
        h.update(_wkb(pad.shape_geom))
    for seg in board.fixed_tracks:
        _feed(h, (seg.net, seg.layer, tuple(seg.pts), seg.width, seg.locked))
    for via in board.fixed_vias:
        _feed(h, (via.net, via.x, via.y, via.diameter, via.drill,
                  via.start_layer, via.end_layer, via.padstack, via.locked))
    for ko in board.keepouts:
        _feed(h, ko.layers)
        _feed(h, ko.net)
        _feed(h, ko.kind)
        _feed(h, ko.clearance_override)
        h.update(_wkb(ko.geom))
    _feed(h, sorted(board.pour_nets))
    return h.hexdigest()


def geometry_fingerprint(result: RouteResult) -> str:
    """Hash the routed copper a report describes (the 'net change' geometry).

    Strong equality is required: primitive counts alone are unsafe. Every
    field that can change clearance / dangling / unconnected is included.
    """
    h = hashlib.sha256()
    h.update(b"geometry-v1")
    _feed(h, len(result.tracks))
    for seg in result.tracks:
        _feed(h, (seg.net, seg.layer, tuple(seg.pts), seg.width,
                  seg.locked, seg.source_tag))
    _feed(h, len(result.vias))
    for via in result.vias:
        _feed(h, (via.net, via.x, via.y, via.diameter, via.drill,
                  via.start_layer, via.end_layer, via.padstack, via.locked,
                  via.source_tag))
    for pair in result.unrouted_pairs:
        _feed(h, tuple(pair))
    return h.hexdigest()


def params_fingerprint(params: Optional[Dict[str, Any]] = None) -> str:
    """Hash the referee parameters so a non-default judgement can never match."""
    p = dict(DEFAULT_JUDGE_PARAMS if params is None else params)
    h = hashlib.sha256()
    h.update(b"params-v1")
    for key in sorted(p):
        _feed(h, key)
        _feed(h, p[key])
    return h.hexdigest()


def compute_reuse_key(board: BoardIR, result: RouteResult,
                      params: Optional[Dict[str, Any]] = None) -> str:
    """Full cache key: board+rules | routed geometry+net changes | judge params."""
    h = hashlib.sha256()
    h.update(b"s5-drc-reuse-v1")
    h.update(board_fingerprint(board).encode())
    h.update(geometry_fingerprint(result).encode())
    h.update(params_fingerprint(params).encode())
    return h.hexdigest()


def mark_reusable(report: Optional[DRCReport], board: BoardIR,
                  result: RouteResult,
                  params: Optional[Dict[str, Any]] = None) -> Optional[DRCReport]:
    """Tag a freshly judged report as a valid default-basis reuse candidate.

    The report is otherwise untouched: no new fields are written to the locked
    referee module and no existing counter is modified.
    """
    if report is None:
        return None
    try:
        key = compute_reuse_key(board, result, params)
        setattr(report, _BASIS_ATTR, "default")
        setattr(report, _KEY_ATTR, key)
    except Exception as exc:  # noqa: BLE001 - un-markable report: fall back to fresh adjudication
        # Explicit fallback with a recorded reason. The report is returned
        # untouched as a judgement, but it carries no valid reuse marker, so
        # ``reusable_report`` will reject it and the caller re-judges instead
        # of silently reusing a possibly stale result.
        _log.warning("DRC reuse marking failed; falling back to fresh adjudication: %s", exc)
    return report


def reusable_report(board: BoardIR, result: RouteResult,
                    report: Optional[DRCReport],
                    params: Optional[Dict[str, Any]] = None) -> Optional[DRCReport]:
    """Return ``report`` only when it provably describes ``result`` exactly.

    Returns ``None`` for every uncertain case (missing marker, unknown source,
    stale geometry, changed rules, changed parameters, hashing failure), which
    makes the caller fall back to a fresh ``check_board_drc`` call.
    """
    if report is None:
        return None
    if getattr(report, _BASIS_ATTR, "") != "default":
        return None
    key = getattr(report, _KEY_ATTR, None)
    if not isinstance(key, str) or not key:
        return None
    try:
        current = compute_reuse_key(board, result, params)
    except Exception as exc:  # noqa: BLE001 - never reuse on fingerprint failure
        # Explicit fallback: log why, then force fresh adjudication. Never
        # swallow the error and hand back a possibly stale cached result.
        _log.warning("DRC reuse key computation failed; falling back to fresh adjudication: %s", exc)
        return None
    return report if key == current else None


__all__ = [
    "DEFAULT_JUDGE_PARAMS",
    "board_fingerprint",
    "geometry_fingerprint",
    "params_fingerprint",
    "compute_reuse_key",
    "mark_reusable",
    "reusable_report",
]
