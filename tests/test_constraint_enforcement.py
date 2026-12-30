"""D3 engine-side enforcement of customer constraint fields (pure CPU).

Verifies that fields compiled from `customer_constraints_template.csv` are
actually consumed by the router: switch_node forbids layer changes and
analog_sensitive keeps away from switch_node copper.
"""
from __future__ import annotations

import os
import sys
import unittest

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, build_standard_stackup  # noqa: E402
from gpurouter.engine.pipeline import EngineConfig, RoutingEngine  # noqa: E402
from gpurouter.io.constraint_loader import load_customer_constraints  # noqa: E402

TEMPLATE_CSV = r"D:\AI\GPU启发式布线\02-前端工作台与插件_frontend\templates\customer_constraints_template.csv"


def _pad(pid: int, x: float, y: float, layer: int, net: str) -> Pad:
    return Pad(
        pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid), net=net,
        x=x, y=y, layers=(layer,),
        shape_geom=Point(x, y).buffer(20.0, quad_segs=12),
    )


def _board(pads, nets) -> BoardIR:
    return BoardIR(
        name="constraint_enforcement_test",
        outline=Polygon([(0, 0), (1400, 0), (1400, 1000), (0, 1000)]),
        layers=build_standard_stackup(2),
        rules=GlobalDesignRules(),
        pads=pads,
        nets=nets,
    )


class TestConstraintEnforcement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RoutingEngine(EngineConfig(
            pitch_mil=5.0, max_iters=3, prefer_gpu=True,
            run_exact_drc=False, strict_legalize=True,
        ))

    def test_01_switch_node_forbids_via_layer_change(self):
        pads = [
            _pad(0, 200, 500, 0, "SW_A"), _pad(1, 1000, 500, 1, "SW_A"),
            _pad(2, 200, 800, 0, "SW_B"), _pad(3, 1000, 800, 1, "SW_B"),
        ]
        board = _board(pads, {"SW_A": [0, 1], "SW_B": [2, 3]})
        cs = ConstraintsSet.from_board_defaults(board)
        cs.per_net["SW_A"].forbid_via_layer_change = True
        cs.per_net["SW_B"].forbid_via_layer_change = False
        res = self.engine.route_board(board, cs)

        via_a = [v for v in res.vias if v.net == "SW_A"]
        via_b = [v for v in res.vias if v.net == "SW_B"]
        self.assertEqual(via_a, [], "switch_node must not create any via")
        self.assertGreaterEqual(len(via_b), 1, "control net should need a layer change")

    def test_02_customer_csv_repel_keeps_sensitive_trace_away_from_switch_node(self):
        if not os.path.exists(TEMPLATE_CSV):
            self.skipTest("customer template not present")
        # FB_A / SW_A are the exact wildcards in the shipped CSV template.
        pads = [
            _pad(0, 100, 200, 0, "FB_A"), _pad(1, 1300, 200, 0, "FB_A"),
            _pad(2, 500, 700, 0, "SW_A"), _pad(3, 900, 700, 0, "SW_A"),
        ]
        board = _board(pads, {"FB_A": [0, 1], "SW_A": [2, 3]})
        cs = load_customer_constraints(TEMPLATE_CSV, board)
        self.assertTrue(cs.per_net["SW_A"].forbid_via_layer_change)
        self.assertIn("switch_node", cs.per_net["FB_A"].repel_from_roles)
        self.assertGreaterEqual(cs.per_net["FB_A"].repel_distance_mil, 30.0)

        res = self.engine.route_board(board, cs)
        fb_tracks = [t for t in res.tracks if t.net == "FB_A"]
        sw_geoms = [p.shape_geom for p in board.pads if p.net == "SW_A"]
        sw_geoms += [t.to_geom() for t in res.tracks if t.net == "SW_A"]
        self.assertTrue(fb_tracks and sw_geoms)
        min_gap = min(t.to_geom().distance(g) for t in fb_tracks for g in sw_geoms)
        self.assertGreaterEqual(
            min_gap, 30.0 - 1.0,
            f"sensitive trace came within {min_gap:.2f} mil of switch_node copper",
        )

    def test_03_explicit_extra_clearance_is_enforced(self):
        pads = [
            _pad(0, 100, 150, 0, "SIG_A"), _pad(1, 1300, 150, 0, "SIG_A"),
            _pad(2, 500, 650, 0, "NOISE"), _pad(3, 900, 650, 0, "NOISE"),
        ]
        board = _board(pads, {"SIG_A": [0, 1], "NOISE": [2, 3]})
        cs = ConstraintsSet.from_board_defaults(board)
        cs.per_net["SIG_A"].extra_clearance_mil = 40.0
        cs.compile_electrical(board)
        res = self.engine.route_board(board, cs)

        sig_tracks = [t for t in res.tracks if t.net == "SIG_A"]
        noise_geoms = [p.shape_geom for p in board.pads if p.net == "NOISE"]
        noise_geoms += [t.to_geom() for t in res.tracks if t.net == "NOISE"]
        self.assertTrue(sig_tracks and noise_geoms)
        min_gap = min(t.to_geom().distance(g) for t in sig_tracks for g in noise_geoms)
        self.assertGreaterEqual(min_gap, 39.0, f"only {min_gap:.2f} mil separation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
