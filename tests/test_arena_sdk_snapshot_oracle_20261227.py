"""arena_sdk deliverables 2 & 3: BoardSnapshot IR + BoardOracle contract tests.

Pure CPU, fully offline.  Covers:
1. snapshot field groups (board outline, layer stack, via default rules, exact
   pads, fixed copper, keepouts, pours, ratsnest, diff pairs, per-net rule
   table) on a synthetic board and on repo public boards;
2. immutability (frozen dataclasses, tuple payloads, mapping proxies);
3. deterministic JSON round trip (to_dict / to_json / from_dict);
4. oracle fixed contract: get_net_rules / query_obstacles /
   check_segment_clearance / check_via_clearance (ok cases, hit cases,
   exclude_net, keepouts, hole rules, required-from-rule-table);
5. JSON serializability of every oracle return.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest
from shapely.geometry import Polygon, box

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpurouter.arena_sdk import (
    BoardOracle,
    BoardSnapshot,
    SNAPSHOT_SCHEMA,
    UNITS,
)
from gpurouter.core.ir import (
    BoardIR,
    GlobalDesignRules,
    Keepout,
    Pad,
    PourRegion,
    TrackSeg,
    ViaInst,
    build_standard_stackup,
)
from gpurouter.io import load_easyeda_json

REPO = Path(__file__).resolve().parents[1]
BOARD_M2 = REPO / "benchmarks" / "data" / "m2_cyberduck_board.json"
BOARD_RP2040 = REPO / "benchmarks" / "arena" / "boards" / "RP2040_4L_MIT.board.json"


# --------------------------------------------------------------------------- #
# synthetic board (4 layers, diff pairs, fixed copper, keepout, pours, TH pads)
# --------------------------------------------------------------------------- #

def _pad(pid, ref, comp, pin, net, x, y, layers, w=24.0, h=24.0, drill=0.0):
    geom = box(x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0)
    return Pad(
        pad_id=pid, ref=ref, component=comp, pin_number=pin, net=net,
        x=x, y=y, layers=tuple(layers), shape_geom=geom,
        drill_diameter=drill, rotation_deg=0.0, padstack_name="pad0",
    )


@pytest.fixture(scope="module")
def synthetic_board() -> BoardIR:
    b = BoardIR(name="sdk-synthetic-4l", source_format="easyeda_json")
    b.outline = Polygon([(0, 0), (1000, 0), (1000, 800), (0, 800)])
    b.layers = build_standard_stackup(4)
    b.rules = GlobalDesignRules()
    b.pads = [
        _pad(0, "U1.P1", "U1", "1", "USB_DP", 100.0, 700.0, (0,)),
        _pad(1, "U2.P1", "U2", "1", "USB_DP", 400.0, 700.0, (0,)),
        _pad(2, "U1.M1", "U1", "2", "USB_DM", 100.0, 640.0, (0,)),
        _pad(3, "U2.M1", "U2", "2", "USB_DM", 400.0, 640.0, (0,)),
        _pad(4, "J1.G1", "J1", "G1", "GND", 100.0, 100.0, (0, 1, 2, 3), drill=30.0),
        _pad(5, "J1.G2", "J1", "G2", "GND", 900.0, 100.0, (0, 1, 2, 3), drill=30.0),
        _pad(6, "C1.1", "C1", "1", "+3V3", 100.0, 400.0, (0,)),
        _pad(7, "C2.1", "C2", "1", "+3V3", 900.0, 400.0, (0,)),
        _pad(8, "R1.1", "R1", "1", "N01", 400.0, 100.0, (0,)),
        _pad(9, "R2.1", "R2", "1", "N01", 600.0, 100.0, (0,)),
        _pad(10, "TP1.1", "TP1", "1", "", 850.0, 750.0, (0,)),
    ]
    b.nets = {
        "USB_DP": [0, 1], "USB_DM": [2, 3], "GND": [4, 5],
        "+3V3": [6, 7], "N01": [8, 9], "": [10],
    }
    b.fixed_tracks = [
        TrackSeg(net="N01", layer=0, pts=((400.0, 100.0), (600.0, 100.0)),
                 width=10.0, locked=True, source_tag="fixed"),
        TrackSeg(net="GND", layer=1, pts=((100.0, 300.0), (900.0, 300.0)),
                 width=20.0, locked=True, source_tag="fixed"),
    ]
    b.fixed_vias = [
        ViaInst(net="GND", x=500.0, y=100.0, diameter=24.0, drill=12.0,
                start_layer=0, end_layer=-1, padstack="via0", locked=True,
                source_tag="fixed"),
        ViaInst(net="N01", x=700.0, y=200.0, diameter=24.0, drill=12.0,
                start_layer=0, end_layer=1, padstack="via0", locked=True,
                source_tag="fixed"),
    ]
    b.keepouts = [
        Keepout(layers=(0, 1), geom=box(700.0, 600.0, 900.0, 700.0),
                net="", kind="all", clearance_override=None),
        Keepout(layers=(0,), geom=box(450.0, 300.0, 490.0, 500.0),
                net="USB_DP", kind="wire", clearance_override=15.0),
    ]
    b.pour_regions = [
        PourRegion(net="GND", layer=1, geom=box(0.0, 0.0, 200.0, 200.0),
                   area_mil2=40000.0, coverage_ratio=0.05),
        PourRegion(net="+3V3", layer=2, geom=box(800.0, 0.0, 1000.0, 200.0),
                   area_mil2=40000.0, coverage_ratio=0.05),
    ]
    b.pour_nets = {"GND", "+3V3"}
    return b


@pytest.fixture(scope="module")
def synthetic_snapshot(synthetic_board) -> BoardSnapshot:
    return BoardSnapshot.from_board(synthetic_board)


@pytest.fixture(scope="module")
def m2_snapshot() -> BoardSnapshot:
    return BoardSnapshot.from_board_file(str(BOARD_M2))


# --------------------------------------------------------------------------- #
# 1. snapshot field groups
# --------------------------------------------------------------------------- #

def test_snapshot_header_and_outline(synthetic_snapshot) -> None:
    snap = synthetic_snapshot
    assert snap.schema == SNAPSHOT_SCHEMA
    assert snap.units == "mil" == UNITS
    assert snap.name == "sdk-synthetic-4l"
    assert snap.num_layers == 4
    assert snap.bbox == (0.0, 0.0, 1000.0, 800.0)
    assert snap.width_mil == 1000.0 and snap.height_mil == 800.0
    assert len(snap.outline_rings) == 1
    ring = snap.outline_rings[0][0]
    assert (0.0, 0.0) in ring and (1000.0, 800.0) in ring


def test_snapshot_layer_stack(synthetic_snapshot) -> None:
    layers = synthetic_snapshot.layers
    assert [li.name for li in layers] == ["TopLayer", "Inner1", "Inner2", "BottomLayer"]
    assert [li.index for li in layers] == [0, 1, 2, 3]
    assert layers[0].easyeda_id == 1 and layers[3].easyeda_id == 2
    assert all(li.kind == "signal" for li in layers)
    assert layers[0].thickness_mil == round(1.0 * 1.378, 3)
    # 4-layer board gets alternating direction prefs from the open constraint table
    assert [li.direction for li in layers] == ["H", "V", "H", "V"]


def test_snapshot_via_default_rules(synthetic_snapshot) -> None:
    rules = synthetic_snapshot.rules
    assert rules.via_diameter_default == 24.02
    assert rules.via_drill_default == 12.01
    assert rules.via_padstack_default == "via0"
    assert rules.clearance_track_track == 6.05
    assert rules.clearance_hole_hole == 12.0
    assert rules.clearance_keepout == 12.0
    assert rules.clearance_copper_edge == 10.2
    assert rules.track_width_default == 10.0 and rules.power_width_default == 20.0


def test_snapshot_pads_exact_fields(synthetic_snapshot) -> None:
    snap = synthetic_snapshot
    assert len(snap.pads) == 11
    pad = snap.pad_by_id(4)  # through-hole GND pad
    assert pad is not None
    assert pad.net == "GND" and pad.component == "J1" and pad.pin_number == "G1"
    assert pad.x == 100.0 and pad.y == 100.0
    assert pad.layers == (0, 1, 2, 3)
    assert pad.drill_diameter == 30.0
    assert pad.is_through_hole is True and pad.is_smd is False
    assert pad.width_mil == 24.0 and pad.height_mil == 24.0
    assert pad.bbox == (88.0, 88.0, 112.0, 112.0)
    # exact ring carries the same rectangle
    assert ((88.0, 88.0) in pad.shape_rings[0][0])
    smd = snap.pad_by_id(0)
    assert smd.is_smd is True and smd.is_through_hole is False
    unconnected = snap.pad_by_id(10)
    assert unconnected.net == ""


def test_snapshot_fixed_copper(synthetic_snapshot) -> None:
    snap = synthetic_snapshot
    assert len(snap.tracks) == 2 and len(snap.vias) == 2
    track = snap.tracks[0]
    assert track.net == "N01" and track.layer == 0 and track.width_mil == 10.0
    assert track.pts == ((400.0, 100.0), (600.0, 100.0))
    assert track.source_tag == "fixed" and track.locked is True
    assert track.length_mil == 200.0
    via = snap.vias[0]
    assert via.net == "GND" and via.diameter_mil == 24.0 and via.drill_mil == 12.0
    assert via.end_layer == -1  # sentinel preserved
    assert via.x == 500.0 and via.y == 100.0


def test_snapshot_keepouts_and_pours(synthetic_snapshot) -> None:
    snap = synthetic_snapshot
    assert len(snap.keepouts) == 2
    ko = snap.keepouts[0]
    assert ko.kind == "all" and ko.layers == (0, 1) and ko.net == ""
    assert ko.bbox == (700.0, 600.0, 900.0, 700.0)
    assert ko.clearance_override is None
    assert snap.keepouts[1].kind == "wire"
    assert snap.keepouts[1].clearance_override == 15.0
    assert len(snap.pours) == 2
    pour = snap.pours[0]
    assert pour.net == "GND" and pour.layer == 1
    assert pour.coverage_ratio == 0.05 and pour.area_mil2 == 40000.0
    assert pour.bbox == (0.0, 0.0, 200.0, 200.0)


def test_snapshot_nets_rule_table_and_diff_pairs(synthetic_snapshot) -> None:
    snap = synthetic_snapshot
    assert snap.nets["GND"] == (4, 5)
    assert "" not in snap.nets or snap.nets.get("") == (10,)
    gnd = snap.rule_for("GND")
    assert gnd is not None
    assert gnd.role == "ground" and gnd.target_width_mil == 20.0
    assert gnd.effective_clearance_mil == 6.05
    pwr = snap.rule_for("+3V3")
    assert pwr is not None and pwr.role == "power" and pwr.target_width_mil == 20.0
    sig = snap.rule_for("N01")
    assert sig is not None and sig.role == "signal" and sig.target_width_mil == 10.0
    # USB_DP/USB_DM form a differential pair (sorted pair orientation)
    assert ("USB_DM", "USB_DP") in snap.diff_pairs
    assert len(snap.diff_pairs) == 1
    assert len(snap.net_rules) == 5  # only named nets get constraint rows


def test_snapshot_ratsnest(synthetic_snapshot) -> None:
    snap = synthetic_snapshot
    # 5 routable nets with exactly 2 pads each -> 5 flight lines
    assert snap.summary["flight_lines"] == 5
    assert len(snap.ratsnest) == 5
    nets_seen = {f.net for f in snap.ratsnest}
    assert nets_seen == {"USB_DP", "USB_DM", "GND", "+3V3", "N01"}
    for f in snap.ratsnest:
        pa = snap.pad_by_id(f.pad_a)
        pb = snap.pad_by_id(f.pad_b)
        assert pa is not None and pb is not None
        assert f.ref_a == pa.ref and f.ref_b == pb.ref
        assert f.x0 == pa.x and f.y0 == pa.y and f.x1 == pb.x and f.y1 == pb.y
        assert f.length_mil == round(math.hypot(pa.x - pb.x, pa.y - pb.y), 3)
    assert snap.summary["flight_length_mil"] == round(
        sum(f.length_mil for f in snap.ratsnest), 3)


def test_snapshot_public_board_m2(m2_snapshot) -> None:
    snap = m2_snapshot
    assert snap.name == "m2_cyberduck_board"
    assert snap.num_layers == 2
    assert snap.summary["pads_total"] == 141
    assert snap.summary["keepouts"] == 6
    assert snap.summary["pours"] == 2
    assert snap.summary["nets_routable"] > 0
    assert snap.units == "mil"
    assert snap.outline_rings  # exact outline carried
    assert snap.source_path.endswith("m2_cyberduck_board.json")
    # keepouts on the real board survive the freeze (all full-block kind)
    assert all(k.kind == "all" for k in snap.keepouts)
    assert snap.rules.clearance_keepout > 0.0
    # a real GND pour exists
    assert any(p.net == "GND" for p in snap.pours)


def test_snapshot_public_board_rp2040() -> None:
    board = load_easyeda_json(str(BOARD_RP2040))
    snap = BoardSnapshot.from_board(board)
    assert snap.num_layers == 4 and snap.summary["pads_total"] == 44
    assert snap.summary["nets_routable"] == 12
    assert snap.summary["tracks_fixed"] == 0 and snap.summary["keepouts"] == 0
    assert snap.width_mil == 1800.0 and snap.height_mil == 1400.0


# --------------------------------------------------------------------------- #
# 2. immutability
# --------------------------------------------------------------------------- #

def test_snapshot_is_immutable(synthetic_snapshot) -> None:
    snap = synthetic_snapshot
    import dataclasses
    # scalar tamper
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.width_mil = 5.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.name = "x"  # type: ignore[misc]
    # nested object tamper
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.pads[0].x = 999.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.rules.via_drill_default = 1.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.rule_for("GND").target_width_mil = 5.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.ratsnest[0].length_mil = 0.0  # type: ignore[misc]
    # container tamper
    with pytest.raises(AttributeError):
        snap.pads.append(snap.pads[0])  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        snap.nets["GND"] = (1,)  # type: ignore[index]
    with pytest.raises(TypeError):
        snap.summary["pads_total"] = 0  # type: ignore[index]
    with pytest.raises(TypeError):
        snap.net_rule_map["NEW"] = snap.rule_for("GND")  # type: ignore[index]
    with pytest.raises(TypeError):
        snap.pad_map[99] = snap.pads[0]  # type: ignore[index]


def test_snapshot_json_round_trip(synthetic_snapshot, m2_snapshot) -> None:
    for snap in (synthetic_snapshot, m2_snapshot):
        d1 = snap.to_dict()
        text1 = snap.to_json()
        text2 = snap.to_json()
        assert text1 == text2  # deterministic dump
        rebuilt = BoardSnapshot.from_dict(json.loads(text1))
        assert rebuilt.to_dict() == d1
        # sorted keys in the JSON text
        keys = [t.split('"')[1] for t in text1.split(",\n")[0:1]]
        # round-tripped snapshot answers the same rule lookups
        assert rebuilt.rule_for("GND") is not None
        assert dict(rebuilt.nets) == dict(snap.nets)
        assert rebuilt.summary == snap.summary
        assert rebuilt.pad_by_id(synthetic_snapshot.pads[0].pad_id) is not None
    # the dump itself is plain JSON (all keys sorted, no objects)
    obj = json.loads(m2_snapshot.to_json())
    assert obj["units"] == "mil"
    assert list(obj["nets"]) == sorted(obj["nets"])


def test_snapshot_rebuild_is_fresh_and_frozen(m2_snapshot) -> None:
    rebuilt = BoardSnapshot.from_dict(json.loads(m2_snapshot.to_json()))
    assert rebuilt.pad_map is not None
    with pytest.raises(Exception):
        rebuilt.num_layers = 9  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# 3. oracle contract
# --------------------------------------------------------------------------- #

def test_get_net_rules_per_net_rows(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    gnd = orc.get_net_rules("GND")
    assert gnd["net"] == "GND" and gnd["role"] == "ground"
    assert gnd["target_width_mil"] == 20.0
    assert gnd["effective_clearance_mil"] == 6.05
    assert gnd["source"] == "per_net" and gnd["units"] == "mil"
    sig = orc.get_net_rules("N01")
    assert sig["target_width_mil"] == 10.0 and sig["min_width_mil"] == 5.0
    assert sig["neck_width_mil"] == 8.0


def test_get_net_rules_unknown_net_falls_back_to_defaults(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    row = orc.get_net_rules("NO_SUCH_NET")
    assert row["source"] == "board_defaults"
    assert row["role"] == "signal"
    assert row["target_width_mil"] == synthetic_snapshot.rules.track_width_default
    assert row["effective_clearance_mil"] == synthetic_snapshot.rules.clearance_track_track
    assert row["units"] == "mil"


def test_get_net_rules_json_serializable(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    text = json.dumps(orc.get_net_rules("USB_DP"), sort_keys=True)
    assert json.loads(text)["diff_partner"] == "USB_DM"


def test_query_obstacles_finds_pads(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    hits = orc.query_obstacles([80.0, 380.0, 120.0, 420.0], 0)
    kinds = {h["type"] for h in hits}
    assert "pad" in kinds
    pad_hits = [h for h in hits if h["type"] == "pad"]
    assert any(h["ref"] == "C1.1" and h["net"] == "+3V3" for h in pad_hits)
    for h in hits:
        assert h["units"] == "mil"
        assert h["layer"] == 0
        assert len(h["bbox"]) == 4
    # SMD pad lives only on layer 0; nothing else occupies this box on layer 3
    assert orc.query_obstacles([80.0, 380.0, 120.0, 420.0], 3) == []


def test_query_obstacles_includes_fixed_copper_keepout_pour(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    hits0 = orc.query_obstacles([450.0, 80.0, 550.0, 120.0], 0)
    types0 = {h["type"] for h in hits0}
    assert "track" in types0 and "via" in types0
    hits1 = orc.query_obstacles([450.0, 80.0, 550.0, 120.0], 1)
    assert "via" in {h["type"] for h in hits1}
    hits_track1 = orc.query_obstacles([450.0, 280.0, 550.0, 320.0], 1)
    assert "track" in {h["type"] for h in hits_track1}
    hits_pour = orc.query_obstacles([50.0, 50.0, 150.0, 150.0], 1)
    assert "pour" in {h["type"] for h in hits_pour}
    hits_ko = orc.query_obstacles([750.0, 620.0, 850.0, 680.0], 0)
    ko = [h for h in hits_ko if h["type"] == "keepout"]
    assert ko and ko[0]["kind"] == "all"


def test_query_obstacles_exclude_net(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    around_own = [380.0, 80.0, 420.0, 120.0]  # R1.1 pad of N01
    with_self = orc.query_obstacles(around_own, 0)
    assert any(h["type"] == "pad" and h["net"] == "N01" for h in with_self)
    without_self = orc.query_obstacles(around_own, 0, exclude_net="N01")
    assert not any(h["type"] == "pad" and h["net"] == "N01" for h in without_self)
    assert any(h["type"] == "track" and h["net"] == "N01" for h in with_self)
    assert not any(h["net"] == "N01" for h in without_self)


def test_query_obstacles_deterministic_order(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    box = [60.0, 60.0, 940.0, 740.0]
    a = orc.query_obstacles(box, 0)
    b = orc.query_obstacles(box, 0)
    assert a == b
    keys = [(h["type"], h["net"], tuple(h["bbox"])) for h in a]
    assert keys == sorted(keys)


def test_check_segment_clearance_ok_margin_positive(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    # free corridor on layer 0, far from copper, keepouts and edges
    res = orc.check_segment_clearance("N01", 0, (150.0, 550.0), (350.0, 550.0), 10.0)
    assert res["ok"] is True
    assert res["margin_mil"] > 0.0
    assert res["min_clearance_mil"] > res["required_mil"] - 1e-9
    assert set(res) == {"ok", "min_clearance_mil", "required_mil", "margin_mil",
                        "blocker_type", "blocker_net", "blocker_pos", "units"}
    assert res["units"] == "mil"
    assert res["blocker_pos"] and len(res["blocker_pos"]) == 2


def test_check_segment_clearance_hit_foreign_pad(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    # straight through the +3V3 pad C1.1 at (100, 400)
    res = orc.check_segment_clearance("N01", 0, (60.0, 400.0), (200.0, 400.0), 10.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "pad"
    assert res["blocker_net"] == "+3V3"
    assert res["min_clearance_mil"] == 0.0
    assert res["margin_mil"] < 0.0
    x, y = res["blocker_pos"]
    assert 88.0 - 1e-6 <= x <= 112.0 + 1e-6
    assert abs(y - 400.0) <= 12.1


def test_check_segment_clearance_near_miss_below_required(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    # round cap bulges 5 mil past the endpoint; the segment sits left of the
    # C1.1 pad (x 88..112) with its copper edge 5 mil away: inside 6.05 required
    res = orc.check_segment_clearance("N01", 0, (40.0, 400.0), (78.0, 400.0), 10.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "pad"
    assert res["min_clearance_mil"] == 5.0
    assert res["required_mil"] == 6.05
    assert res["margin_mil"] == round(5.0 - 6.05, 3)
    # same corridor with an 11 mil gap clears the pad
    ok_res = orc.check_segment_clearance("N01", 0, (40.0, 400.0), (72.0, 400.0), 10.0)
    assert ok_res["min_clearance_mil"] == 11.0
    assert ok_res["blocker_type"] == "pad"
    assert ok_res["ok"] is True
    assert ok_res["margin_mil"] > 0.0


def test_check_segment_clearance_same_net_excluded(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    # own N01 track + pads at y=100, x 400..600 are not obstacles for N01;
    # the segment stops 8 mil short of the foreign GND via ring edge
    res = orc.check_segment_clearance("N01", 0, (400.0, 100.0), (475.0, 100.0), 10.0)
    assert res["ok"] is True
    assert res["margin_mil"] > 0.0
    assert res["blocker_type"] == "via" and res["blocker_net"] == "GND"
    # ...but the foreign GND via at (500,100) blocks any other net there
    other = orc.check_segment_clearance("+3V3", 0, (400.0, 100.0), (600.0, 100.0), 10.0)
    assert other["ok"] is False
    assert other["blocker_net"] == "GND"


def test_check_segment_clearance_required_from_rule_table(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    res = orc.check_segment_clearance("+3V3", 0, (150.0, 550.0), (350.0, 550.0), 10.0)
    assert res["ok"] is True
    # binding copper obstacle uses the per-net rule table value
    assert res["required_mil"] == orc.get_net_rules("+3V3")["effective_clearance_mil"]


def test_check_segment_clearance_keepout_wire_kind(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    # 'wire' keepout with 15 mil override at x 450..490, y 300..500
    res = orc.check_segment_clearance("N01", 0, (400.0, 400.0), (540.0, 400.0), 10.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "keepout"
    assert res["required_mil"] == 15.0
    # the same spot as a VIA is not blocked by a 'wire' keepout
    via_res = orc.check_via_clearance("N01", 470.0, 400.0, 12.0, 24.0)
    assert via_res["blocker_type"] != "keepout"


def test_check_segment_clearance_board_edge(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    # segment hugging the left board edge (x=0) with 10 mil trace
    res = orc.check_segment_clearance("N01", 0, (8.0, 200.0), (8.0, 300.0), 10.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "board_edge"
    assert res["blocker_net"] is None
    assert res["required_mil"] == synthetic_snapshot.rules.clearance_copper_edge
    assert res["min_clearance_mil"] == 3.0  # 8 - 5 (half width)


def test_check_via_clearance_ok(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    res = orc.check_via_clearance("N01", 250.0, 500.0, 12.0, 24.0)
    assert res["ok"] is True
    assert res["margin_mil"] > 0.0
    assert set(res) == {"ok", "min_clearance_mil", "required_mil", "margin_mil",
                        "blocker_type", "blocker_net", "blocker_pos", "units"}


def test_check_via_clearance_hit_pad(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    res = orc.check_via_clearance("N01", 100.0, 400.0, 12.0, 24.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "pad"
    assert res["blocker_net"] == "+3V3"
    assert res["min_clearance_mil"] == 0.0
    # with the drill barrel inside the pad copper, the stricter hole-to-copper
    # rule is the binding constraint (margin -7.0 beats the ring's -6.05)
    assert res["required_mil"] == synthetic_snapshot.rules.clearance_hole_track


def test_check_via_clearance_hit_track(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    # on the N01 fixed track (layer 0, y=100) -> copper ring overlaps it
    res = orc.check_via_clearance("+3V3", 450.0, 100.0, 12.0, 24.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "track"
    assert res["blocker_net"] == "N01"
    assert res["required_mil"] == synthetic_snapshot.rules.clearance_hole_track


def test_check_via_clearance_hole_hole_rule(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    # same spot as the fixed N01 via -> barrel overlaps barrel (hole-hole rule)
    res = orc.check_via_clearance("+3V3", 700.0, 200.0, 12.0, 24.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "via"
    assert res["blocker_net"] == "N01"
    assert res["required_mil"] == synthetic_snapshot.rules.clearance_hole_hole
    assert res["min_clearance_mil"] == 0.0
    # same-net via at the same spot is NOT an obstacle
    own = orc.check_via_clearance("N01", 700.0, 200.0, 12.0, 24.0)
    assert own["ok"] is True


def test_check_via_clearance_hit_keepout(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    res = orc.check_via_clearance("N01", 800.0, 650.0, 12.0, 24.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "keepout"
    assert res["min_clearance_mil"] == 0.0
    assert res["required_mil"] == synthetic_snapshot.rules.clearance_keepout


def test_check_via_clearance_through_hole_pad_drill(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    # via centered on the GND through-hole pad drill at (900,100)
    res = orc.check_via_clearance("+3V3", 900.0, 100.0, 12.0, 24.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "pad"
    assert res["blocker_net"] == "GND"
    # barrel-vs-drill distance is 0 with the 12 mil hole-hole rule binding
    assert res["required_mil"] == synthetic_snapshot.rules.clearance_hole_hole


def test_oracle_results_json_serializable(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    payloads = [
        orc.query_obstacles([0.0, 0.0, 1000.0, 800.0], 0),
        orc.check_segment_clearance("N01", 0, (150.0, 550.0), (350.0, 550.0), 10.0),
        orc.check_via_clearance("N01", 250.0, 300.0, 12.0, 24.0),
        orc.get_net_rules("GND"),
    ]
    for payload in payloads:
        text = json.dumps(payload, sort_keys=True)
        assert json.loads(text) is not None


def test_oracle_invalid_arguments_raise_value_error(synthetic_snapshot) -> None:
    orc = BoardOracle(synthetic_snapshot)
    with pytest.raises(ValueError):
        orc.query_obstacles([0, 0, 100, 100], 9)  # layer out of range
    with pytest.raises(ValueError):
        orc.query_obstacles([0, 0], 0)  # malformed bbox
    with pytest.raises(ValueError):
        orc.query_obstacles([100, 100, 0, 0], 0)  # reversed bbox
    with pytest.raises(ValueError):
        orc.check_segment_clearance("N01", 0, (0, 0), (1,), 10.0)  # bad point
    with pytest.raises(ValueError):
        orc.check_segment_clearance("N01", 0, (0, 0), (10, 0), -1.0)  # bad width
    with pytest.raises(ValueError):
        orc.check_via_clearance("N01", 10, 10, 12.0, 0.0)  # pad must be > 0
    with pytest.raises(ValueError):
        orc.check_via_clearance("N01", 10, 10, -1.0, 24.0)  # drill must be >= 0


def test_oracle_never_mutates_snapshot(synthetic_snapshot) -> None:
    before = synthetic_snapshot.to_json()
    orc = BoardOracle(synthetic_snapshot)
    orc.query_obstacles([0, 0, 1000, 800], 0)
    orc.check_segment_clearance("N01", 0, (150, 550), (350, 550), 10.0)
    orc.check_via_clearance("+3V3", 100.0, 400.0, 12.0, 24.0)
    orc.get_net_rules("GND")
    assert synthetic_snapshot.to_json() == before


# --------------------------------------------------------------------------- #
# 4. oracle on the public m2 board (real-geometry end to end)
# --------------------------------------------------------------------------- #

def test_public_board_oracle_end_to_end(m2_snapshot) -> None:
    board = load_easyeda_json(str(BOARD_M2))
    pad0 = board.pads[0]
    orc = BoardOracle(m2_snapshot)
    layer = pad0.layers[0]

    # query box around the first pad sees it (same net) and the GND pour
    hits = orc.query_obstacles(
        [pad0.bbox[0] - 30, pad0.bbox[1] - 30, pad0.bbox[2] + 30, pad0.bbox[3] + 30],
        layer, exclude_net=pad0.net)
    assert any(h["type"] == "pour" and h["net"] == "GND" for h in hits)

    # straight through the pad with a foreign net -> pad violation
    res = orc.check_segment_clearance(
        "GND", layer,
        (pad0.bbox[0] - 20, pad0.y), (pad0.bbox[2] + 20, pad0.y), 10.0)
    assert res["ok"] is False
    assert res["blocker_type"] == "pad" and res["blocker_net"] == pad0.net

    # required matches the per-net rule table on the real board
    ok_res = orc.check_segment_clearance(
        pad0.net, layer,
        (pad0.bbox[0] - 20, pad0.y - 60.0), (pad0.bbox[2] + 20, pad0.y - 60.0), 10.0)
    assert ok_res["units"] == "mil"
    assert ok_res["required_mil"] == orc.get_net_rules(pad0.net)["effective_clearance_mil"]

    # via inside a real keepout is blocked with the keepout rule
    ko = board.keepouts[0]
    kx0, ky0, kx1, ky1 = ko.geom.bounds
    via_res = orc.check_via_clearance("GND", (kx0 + kx1) / 2.0, (ky0 + ky1) / 2.0,
                                      12.0, 24.0)
    assert via_res["ok"] is False
    assert via_res["blocker_type"] == "keepout"
