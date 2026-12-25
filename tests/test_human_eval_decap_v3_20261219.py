"""decap_direct_v3 tests (智囊 2026-12-19 02:05 B2 重判), hand-built tiny data.

No real board / no GPU / no routing.  Covers:
  * plane-net decoupling caps are excluded from the population;
  * unconnected caps count in the denominator and are unqualified;
  * via/pour-terminated caps are unqualified;
  * path <= L qualifies, path > L does not;
  * author and ours use the identical classification rules.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import human_likeness_eval as hle  # noqa: E402
from benchmarks.human_likeness_eval import (  # noqa: E402
    DECAP_DIRECT_L_MM, LayoutModel, PadLite, Trace, Via,
    decap_direct_v3, decap_plane_or_direct_share, build_copper_graph,
)


def _model_with(caps, chips, tracks, vias=(), label="m"):
    pads = []
    for ref, net, x, y in caps:
        pads.append(PadLite(ref + ".2", ref, net, x, y))
        pads.append(PadLite(ref + ".1", ref, "GND", x, y - 5))
    for ref, net, x, y in chips:
        pads.append(PadLite(ref + ".1", ref, net, x, y))
    return LayoutModel(label=label, source_path="tiny", pads=pads,
                       tracks=list(tracks), vias=list(vias), available=True)


def _plane_track_only(net, x0, x1, y=0.0):
    return Trace(net, 0, ((x0, y), (x1, y)), 10.0) if x1 > x0 else None


def test_population_excludes_plane_nets_and_ground():
    # C1 is a normal signal-net cap; C2's non-ground net is a pour plane.
    m = _model_with([("C1", "VCC_CORE", 0, 0), ("C2", "VCC_PLANE", 100, 0)],
                    [("U1", "VCC_CORE", 50, 0)], [])
    d = decap_direct_v3(m, plane_nets={"VCC_PLANE"}, known_nets=[p.net for p in m.pads])
    assert d["population"] == 1
    assert all(x["component"] != "C2" for x in d["details"])
    # L is the frozen constant from author M4.
    assert d["threshold_l_mm"] == DECAP_DIRECT_L_MM


def test_unconnected_counts_in_denominator_and_unqualified():
    m = _model_with([("C1", "NET_A", 0, 0)], [("U1", "NET_A", 50, 0)], [])
    d = decap_direct_v3(m, plane_nets=set(), known_nets=[p.net for p in m.pads])
    assert d["population"] == 1
    assert d["qualified"] == 0
    assert d["share"] == 0.0
    assert d["details"][0]["status"] == "unconnected"
    assert d["details"][0]["path_length_mm"] is None


def test_via_path_unqualified():
    # Cap and chip pin connected only via a via at x=50 on the same net.
    m = _model_with([("C1", "NET_A", 0, 0)], [("U1", "NET_A", 100, 0)],
                    [Trace("NET_A", 0, ((0, 0), (50, 0)), 10.0),
                     Trace("NET_A", 1, ((50, 0), (100, 0)), 10.0)],
                    [Via("NET_A", 50, 0, 24.0, 0, 1)])
    d = decap_direct_v3(m, plane_nets=set(), known_nets=[p.net for p in m.pads])
    # 50 mil + 50 mil = 100 mil = 2.54 mm <= L, but requires a via -> reject.
    assert d["qualified"] == 0
    assert d["details"][0]["status"] == "via"


def test_threshold_boundary_and_too_long():
    # L mm -> L/0.0254 mil.  Build a straight track exactly at L and one well over.
    # Snap to the 0.5mil copper lattice (_pt_key rounds to 0.5mil) and stay
    # just under L so the boundary comparison is unambiguous.
    l_mil = round((DECAP_DIRECT_L_MM - 0.01) / hle.MIL_TO_MM * 2) / 2
    m_ok = _model_with([("C1", "NET_A", 0, 0)], [("U1", "NET_A", l_mil, 0)],
                       [Trace("NET_A", 0, ((0, 0), (l_mil, 0)), 10.0)])
    d_ok = decap_direct_v3(m_ok, plane_nets=set(), known_nets=[p.net for p in m_ok.pads])
    assert d_ok["qualified"] == 1
    assert d_ok["details"][0]["status"] == "qualified"
    assert abs(d_ok["details"][0]["path_length_mm"] - DECAP_DIRECT_L_MM) < 0.01

    m_long = _model_with([("C1", "NET_A", 0, 0)],
                         [("U1", "NET_A", 2 * l_mil, 0)],
                         [Trace("NET_A", 0, ((0, 0), (2 * l_mil, 0)), 10.0)])
    d_long = decap_direct_v3(m_long, plane_nets=set(), known_nets=[p.net for p in m_long.pads])
    assert d_long["qualified"] == 0
    assert d_long["details"][0]["status"] == "too_long"


def test_author_and_ours_classification_identical():
    # Same pads/nets/tracks under two labels must produce identical v3 fields.
    caps = [("C1", "NET_A", 0, 0), ("C2", "VCC_PLANE", 100, 0)]
    chips = [("U1", "NET_A", 50, 0)]
    tracks = [Trace("NET_A", 0, ((0, 0), (50, 0)), 10.0)]
    a = _model_with(caps, chips, tracks, label="author_manual")
    b = _model_with(caps, chips, tracks, label="ours_ses")
    kwargs = dict(plane_nets={"VCC_PLANE"})
    da = decap_direct_v3(a, known_nets=[p.net for p in a.pads], **kwargs)
    db = decap_direct_v3(b, known_nets=[p.net for p in b.pads], **kwargs)
    assert da == db
    sa = decap_plane_or_direct_share(a, known_nets=[p.net for p in a.pads], **kwargs)
    sb = decap_plane_or_direct_share(b, known_nets=[p.net for p in b.pads], **kwargs)
    assert sa == sb
    assert sa["denominator"] == 2  # both caps, including the plane-net one
