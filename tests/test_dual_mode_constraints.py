"""S3-2 dual-mode constraint tests (offline CSV/JSON import + BYOK LLM co-pilot).

Pure CPU / synthetic board.  Never touches the GPU, never runs the router.

Coverage:
1. Real customer CSV template -> power width + parallel vias, switch-node via ban,
   analog repulsion, 90-ohm diff pair, ground plane via.
2. Real customer JSON template -> equivalent compiled result (same target widths).
3. Offline guarantee: the whole CSV/JSON import path makes **zero** network calls.
4. LLM path: mocked ``urllib.request.urlopen`` -> generated file is re-loadable.
5. LLM failure path: ``URLError`` -> ``LLMCopilotError`` and the call budget holds.
6. Malformed inputs never raise uncaught errors (warning or explicit exception).
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shapely.geometry import Point, Polygon

from gpurouter.core import BoardIR, ConstraintsSet, GlobalDesignRules, LayerSpec, Pad
from gpurouter.io.constraint_loader import (
    ConstraintLoaderError,
    export_constraints_json,
    load_customer_constraints,
)
from gpurouter.plugins.llm_copilot import LLMCopilot, LLMCopilotError, offline_fallback

TEMPLATE_DIR = os.environ.get(
    "GPUR_ROUTER_CONSTRAINT_TEMPLATES",
    r"D:\AI\GPU启发式布线\02-前端工作台与插件_frontend\templates",
)
CSV_TEMPLATE = os.path.join(TEMPLATE_DIR, "customer_constraints_template.csv")
JSON_TEMPLATE = os.path.join(TEMPLATE_DIR, "customer_constraints_template.json")

BOARD_NETS = ("VIN_12V", "0V9_D", "SW_A", "FB_A", "USB_DP", "USB_DM", "GND", "SIG_1")


def _make_board() -> BoardIR:
    """Build a small 4-layer synthetic board with the nets the templates target."""
    layers = [
        LayerSpec(0, "TopLayer", 1, kind="signal", copper_oz=1.0, dielectric_mil=4.5, er=4.4),
        LayerSpec(1, "Inner1", 15, kind="plane", copper_oz=0.5, dielectric_mil=4.5, er=4.4),
        LayerSpec(2, "Inner2", 16, kind="plane", copper_oz=0.5, dielectric_mil=4.5, er=4.4),
        LayerSpec(3, "BottomLayer", 2, kind="signal", copper_oz=1.0, dielectric_mil=4.5, er=4.4),
    ]
    outline = Polygon([(0.0, 0.0), (1200.0, 0.0), (1200.0, 900.0), (0.0, 900.0)])
    pads = []
    nets = {}
    pid = 0
    for net in BOARD_NETS:
        ids = []
        for k in range(3):
            x = 100.0 + 120.0 * BOARD_NETS.index(net)
            y = 100.0 + 90.0 * k
            pads.append(
                Pad(
                    pad_id=pid,
                    ref=f"U1.{pid}",
                    component="U1",
                    pin_number=str(pid),
                    net=net,
                    x=x,
                    y=y,
                    layers=(0,),
                    shape_geom=Point(x, y).buffer(12.0, quad_segs=8),
                )
            )
            ids.append(pid)
            pid += 1
        nets[net] = ids
    return BoardIR(
        name="dual_mode_synthetic",
        source_format="synthetic",
        outline=outline,
        layers=layers,
        rules=GlobalDesignRules(),
        pads=pads,
        nets=nets,
    )


class _FakeHTTPResponse(io.BytesIO):
    """Minimal stand-in for the object returned by ``urllib.request.urlopen``."""

    def __init__(self, payload: dict, status: int = 200) -> None:
        super().__init__(json.dumps(payload).encode("utf-8"))
        self.status = status

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def getcode(self) -> int:
        return self.status


def _openai_reply(constraint_doc: dict) -> dict:
    """Wrap a constraint document into an OpenAI-compatible chat completion reply."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "```json\n" + json.dumps(constraint_doc, ensure_ascii=False) + "\n```",
                },
                "finish_reason": "stop",
            }
        ],
    }


def _llm_constraint_doc() -> dict:
    """A valid LLM answer (same shape as the JSON template) for the synthetic board."""
    return {
        "schema": "gpurouter.customer_constraints.v1",
        "mode": "llm_copilot_byok",
        "description": "unit-test fixture",
        "board_defaults": {
            "copper_oz_outer": 1.0,
            "copper_oz_inner": 0.5,
            "ambient_temp_rise_c": 10.0,
            "default_signal_width_mil": 6.0,
            "default_clearance_mil": 6.0,
        },
        "net_rules": [
            {
                "net_pattern": "VIN_12V",
                "role": "power",
                "max_current_a": 4.0,
                "max_ir_drop_mv": 40.0,
                "use_plane_via": False,
                "note": "主输入电源",
            },
            {
                "net_pattern": "SW_*",
                "role": "switch_node",
                "max_current_a": 3.0,
                "forbid_via_layer_change": True,
                "extra_clearance_mil": 15.0,
                "note": "斩波节点",
            },
            {
                "net_pattern": "FB_*",
                "role": "analog_sensitive",
                "repel_from_roles": ["switch_node"],
                "repel_distance_mil": 30.0,
                "note": "反馈高阻点",
            },
            {
                "net_pattern": "USB*_DP",
                "role": "diff_pair",
                "diff_partner": "USB*_DM",
                "target_z0_ohm": 90.0,
                "max_skew_mil": 5.0,
                "note": "USB 差分",
            },
            {
                "net_pattern": "GND",
                "role": "ground",
                "use_plane_via": True,
                "note": "整层地",
            },
        ],
    }


class TestOfflineCustomerConstraints(unittest.TestCase):
    """方案 A: offline CSV / JSON import (never any network call)."""

    def setUp(self) -> None:
        self.board = _make_board()

    def _require(self, path: str) -> None:
        if not os.path.isfile(path):
            self.skipTest(f"missing customer template: {path}")

    # ------------------------------------------------------------------ #
    def test_01_csv_template_applies_all_rule_kinds(self) -> None:
        self._require(CSV_TEMPLATE)
        cs = load_customer_constraints(CSV_TEMPLATE, self.board)
        self.assertEqual(cs.source, "customer:customer_constraints_template.csv")

        vin = cs.per_net["VIN_12V"]
        signal_default = self.board.rules.track_width_default
        self.assertGreater(vin.target_width_mil, signal_default * 4.0)
        self.assertGreaterEqual(vin.min_parallel_vias, 2)
        self.assertEqual(vin.role, "power")
        self.assertAlmostEqual(vin.max_voltage_drop_v, 0.040, places=6)

        sw = cs.per_net["SW_A"]
        self.assertIs(sw.forbid_via_layer_change, True)
        self.assertEqual(sw.role, "switch_node")
        self.assertGreaterEqual(sw.min_parallel_vias, 2)

        fb = cs.per_net["FB_A"]
        self.assertIn("switch_node", fb.repel_from_roles)
        self.assertEqual(fb.repel_distance_mil, 30.0)
        self.assertEqual(fb.role, "analog_sensitive")

        dp = cs.per_net["USB_DP"]
        self.assertEqual(dp.target_z0_ohm, 90.0)
        self.assertEqual(dp.diff_partner, "USB_DM")
        self.assertEqual(dp.role, "diff_pair")

        gnd = cs.per_net["GND"]
        self.assertIs(gnd.use_plane_via, True)

        # Untouched nets keep board defaults.
        self.assertEqual(cs.per_net["SIG_1"].role, "signal")

    def test_02_json_template_equivalent_to_csv(self) -> None:
        self._require(CSV_TEMPLATE)
        self._require(JSON_TEMPLATE)
        cs_csv = load_customer_constraints(CSV_TEMPLATE, self.board)
        cs_json = load_customer_constraints(JSON_TEMPLATE, self.board)
        self.assertEqual(cs_json.source, "customer:customer_constraints_template.json")
        self.assertEqual(sorted(cs_csv.per_net), sorted(cs_json.per_net))
        for net in BOARD_NETS:
            self.assertAlmostEqual(
                cs_csv.per_net[net].target_width_mil,
                cs_json.per_net[net].target_width_mil,
                places=2,
                msg=f"target_width_mil mismatch on {net}",
            )
        self.assertEqual(cs_csv.per_net["USB_DP"].diff_partner, cs_json.per_net["USB_DP"].diff_partner)
        self.assertEqual(cs_csv.per_net["VIN_12V"].min_parallel_vias, cs_json.per_net["VIN_12V"].min_parallel_vias)
        self.assertEqual(cs_csv.per_net["SW_A"].forbid_via_layer_change, cs_json.per_net["SW_A"].forbid_via_layer_change)
        self.assertEqual(cs_csv.per_net["FB_A"].repel_distance_mil, cs_json.per_net["FB_A"].repel_distance_mil)
        self.assertEqual(cs_csv.per_net["GND"].use_plane_via, cs_json.per_net["GND"].use_plane_via)

    def test_03_offline_import_makes_zero_network_calls(self) -> None:
        self._require(CSV_TEMPLATE)
        self._require(JSON_TEMPLATE)
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("禁止联网: offline constraint import must not touch the network"),
        ):
            offline_fallback()
            cs_csv = load_customer_constraints(CSV_TEMPLATE, self.board)
            cs_json = load_customer_constraints(JSON_TEMPLATE, self.board)
            with tempfile.TemporaryDirectory() as tmpd:
                audit = export_constraints_json(cs_csv, os.path.join(tmpd, "audit.json"))
                self.assertTrue(os.path.isfile(audit))
                reloaded = load_customer_constraints(audit, self.board)
        self.assertEqual(cs_csv.per_net["VIN_12V"].target_width_mil, reloaded.per_net["VIN_12V"].target_width_mil)
        self.assertEqual(cs_json.per_net["SW_A"].forbid_via_layer_change, True)

    def test_04_export_round_trip(self) -> None:
        self._require(JSON_TEMPLATE)
        cs = load_customer_constraints(JSON_TEMPLATE, self.board)
        with tempfile.TemporaryDirectory() as tmpd:
            out = export_constraints_json(cs, os.path.join(tmpd, "sub", "compiled.json"))
            with open(out, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            self.assertEqual(doc["schema"], "gpurouter.compiled_constraints.v1")
            self.assertTrue(any(r["net_pattern"] == "SW_A" for r in doc["net_rules"]))
            back = load_customer_constraints(out, self.board)
        self.assertEqual(back.per_net["USB_DP"].diff_partner, "USB_DM")
        self.assertEqual(back.per_net["FB_A"].repel_distance_mil, 30.0)

    def test_05_repel_pairs_expansion(self) -> None:
        self._require(JSON_TEMPLATE)
        cs = load_customer_constraints(JSON_TEMPLATE, self.board)
        pairs = cs.repel_pairs()
        self.assertIn(("FB_A", "SW_A", 30.0), pairs)

    def test_06_multi_pair_wildcard_stem_matching(self) -> None:
        """`USB*_DP` on a board with two USB ports must pair USB2_DP with USB2_DM."""
        self._require(JSON_TEMPLATE)
        board = _make_board()
        pid = len(board.pads)
        for net in ("USB2_DP", "USB2_DM"):
            ids = []
            for k in range(2):
                x, y = 900.0 + 40.0 * k, 600.0
                board.pads.append(
                    Pad(
                        pad_id=pid,
                        ref=f"U2.{pid}",
                        component="U2",
                        pin_number=str(pid),
                        net=net,
                        x=x,
                        y=y,
                        layers=(0,),
                        shape_geom=Point(x, y).buffer(12.0, quad_segs=8),
                    )
                )
                ids.append(pid)
                pid += 1
            board.nets[net] = ids
        cs = load_customer_constraints(JSON_TEMPLATE, board)
        self.assertEqual(cs.per_net["USB_DP"].diff_partner, "USB_DM")
        self.assertEqual(cs.per_net["USB2_DP"].diff_partner, "USB2_DM")
        self.assertEqual(cs.per_net["USB2_DP"].target_z0_ohm, 90.0)


class TestLLMCopilotPath(unittest.TestCase):
    """方案 B: BYOK LLM co-pilot (network fully mocked)."""

    def setUp(self) -> None:
        self.board = _make_board()
        self.base_cs = ConstraintsSet.from_board_defaults(self.board)

    def test_01_generate_and_reload(self) -> None:
        copilot = LLMCopilot(
            base_url="https://api.example.invalid/v1",
            model="deepseek-chat",
            api_key="sk-test-secret-do-not-leak",
            provider="openai_compatible",
            timeout_sec=5.0,
            max_calls_per_board=3,
        )
        digest = copilot.build_netlist_digest(self.board, self.base_cs)
        self.assertIn("VIN_12V", digest)
        self.assertLessEqual(len(digest), 6000)

        reply = _openai_reply(_llm_constraint_doc())
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(reply)) as m_open:
            with tempfile.TemporaryDirectory() as tmpd:
                out_path = copilot.generate_constraints_file(
                    self.board, self.base_cs, os.path.join(tmpd, "llm_constraints.json")
                )
                self.assertTrue(os.path.isfile(out_path))
                self.assertEqual(m_open.call_count, 1)
                cs = load_customer_constraints(out_path, self.board)

        self.assertEqual(copilot.calls_used, 1)
        self.assertEqual(cs.source, "customer:llm_constraints.json")
        self.assertIs(cs.per_net["SW_A"].forbid_via_layer_change, True)
        self.assertEqual(cs.per_net["USB_DP"].target_z0_ohm, 90.0)
        self.assertEqual(cs.per_net["USB_DP"].diff_partner, "USB_DM")
        self.assertIn("switch_node", cs.per_net["FB_A"].repel_from_roles)
        self.assertEqual(cs.per_net["FB_A"].repel_distance_mil, 30.0)
        self.assertIs(cs.per_net["GND"].use_plane_via, True)
        self.assertGreater(cs.per_net["VIN_12V"].target_width_mil, self.board.rules.track_width_default * 4.0)
        self.assertGreaterEqual(cs.per_net["VIN_12V"].min_parallel_vias, 2)

    def test_02_network_error_raises_and_budget_holds(self) -> None:
        copilot = LLMCopilot(
            base_url="https://api.example.invalid/v1",
            model="deepseek-chat",
            api_key="sk-test-secret-do-not-leak",
            max_calls_per_board=2,
        )
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("simulated offline"),
        ):
            with tempfile.TemporaryDirectory() as tmpd:
                target = os.path.join(tmpd, "never_written.json")
                for _ in range(2):
                    with self.assertRaises(LLMCopilotError):
                        copilot.generate_constraints_file(self.board, self.base_cs, target)
                self.assertFalse(os.path.exists(target))
                with self.assertRaises(LLMCopilotError):
                    copilot.generate_constraints_file(self.board, self.base_cs, target)
        self.assertLessEqual(copilot.calls_used, copilot.max_calls_per_board)
        self.assertEqual(copilot.calls_used, 2)

    def test_03_api_key_never_leaks(self) -> None:
        secret = "sk-super-secret-value"
        copilot = LLMCopilot("https://api.example.invalid/v1", "m", secret, max_calls_per_board=1)
        self.assertNotIn(secret, repr(copilot))
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("boom")):
            with self.assertRaises(LLMCopilotError) as ctx:
                copilot.request_constraints("digest")
        self.assertNotIn(secret, str(ctx.exception))

    def test_04_from_config_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            cfg_path = os.path.join(tmpd, "llm.json")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "base_url": "https://api.example.invalid/v1",
                        "model": "deepseek-chat",
                        "api_key": "sk-cfg",
                        "provider": "openai_compatible",
                        "timeout_sec": 12.0,
                        "max_calls_per_board": 5,
                    },
                    fh,
                )
            copilot = LLMCopilot.from_config(cfg_path)
            self.assertEqual(copilot.max_calls_per_board, 5)
            self.assertEqual(copilot.calls_used, 0)
            self.assertEqual(copilot.provider, "openai_compatible")

        with self.assertRaises(LLMCopilotError):
            LLMCopilot("", "m", "k")
        with self.assertRaises(LLMCopilotError):
            LLMCopilot("https://x", "m", "")
        with self.assertRaises(LLMCopilotError):
            LLMCopilot("https://x", "m", "k", provider="anthropic")
        with self.assertRaises(LLMCopilotError):
            LLMCopilot.from_config(os.path.join(tempfile.gettempdir(), "definitely_missing_llm_cfg.json"))

    def test_05_schema_violation_raises(self) -> None:
        copilot = LLMCopilot("https://api.example.invalid/v1", "m", "k", max_calls_per_board=1)
        bad = _openai_reply({"schema": "gpurouter.customer_constraints.v1", "net_rules": "not-a-list"})
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(bad)):
            with self.assertRaises(LLMCopilotError):
                copilot.request_constraints("digest")
        self.assertEqual(copilot.calls_used, 1)


class TestMalformedInputs(unittest.TestCase):
    """Illegal inputs must not produce uncaught errors."""

    def setUp(self) -> None:
        self.board = _make_board()

    def _write(self, tmpd: str, name: str, content: str) -> str:
        path = os.path.join(tmpd, name)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
        return path

    def test_01_empty_csv_only_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            path = self._write(tmpd, "empty.csv", "")
            cs = load_customer_constraints(path, self.board)
        self.assertTrue(cs.warnings)
        self.assertEqual(cs.source, "customer:empty.csv")
        self.assertEqual(sorted(cs.per_net), sorted(BOARD_NETS))

    def test_02_missing_net_column_raises_explicit_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            path = self._write(tmpd, "nonet.csv", "角色(Role),最大电流_A\npower,4.0\n")
            with self.assertRaises(ConstraintLoaderError):
                load_customer_constraints(path, self.board)

    def test_03_unknown_columns_and_unmatched_rules_warn(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            path = self._write(
                tmpd,
                "mixed.csv",
                "网络名(Net),角色(Role),最大电流_A,神秘列,备注\n"
                "NO_SUCH_NET,power,4.0,xxx,找不到\n"
                "VIN_12V , power , 4.0 , yyy , 主输入 \n",
            )
            cs = load_customer_constraints(path, self.board)
        joined = "\n".join(cs.warnings)
        self.assertIn("未知列", joined)
        self.assertIn("NO_SUCH_NET", joined)
        self.assertEqual(cs.per_net["VIN_12V"].role, "power")
        self.assertAlmostEqual(cs.per_net["VIN_12V"].current_rms_a, 4.0)

    def test_04_bad_json_raises_explicit_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            path = self._write(tmpd, "broken.json", '{"schema": "gpurouter.customer_constraints.v1", ')
            with self.assertRaises(ConstraintLoaderError):
                load_customer_constraints(path, self.board)
            path2 = self._write(tmpd, "norules.json", '{"schema": "gpurouter.customer_constraints.v1"}')
            with self.assertRaises(ConstraintLoaderError):
                load_customer_constraints(path2, self.board)

    def test_05_missing_file_raises_filenotfound(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_customer_constraints(os.path.join(tempfile.gettempdir(), "no_such_constraints.csv"), self.board)

    def test_06_unresolved_partner_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            path = self._write(
                tmpd,
                "partner.json",
                json.dumps(
                    {
                        "schema": "gpurouter.customer_constraints.v1",
                        "net_rules": [
                            {"net_pattern": "USB*_DP", "role": "diff_pair", "diff_partner": "NOPE*_DM"}
                        ],
                    }
                ),
            )
            cs = load_customer_constraints(path, self.board)
        self.assertEqual(cs.per_net["USB_DP"].diff_partner, "")
        self.assertTrue(any("NOPE*_DM" in w for w in cs.warnings))


if __name__ == "__main__":
    unittest.main(verbosity=2)
