"""Unit tests for v2.1 P0-1 IPC-2152 auto trace-width & electrical rule engine
plus DSN HDI rule preservation polish.

CPU-only, zero GPU imports.
"""
from __future__ import annotations

import os
import sys
import tempfile

from shapely.geometry import Point, Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, build_standard_stackup  # noqa: E402
from gpurouter.io.dsn_io import load_dsn  # noqa: E402
from gpurouter.rules.ipc_width import (  # noqa: E402
    classify_net_role,
    compute_electrical_rules,
    ipc2152_width_mil,
    recommended_impedance_rules,
)


def _mock_board(num_layers: int = 4, net_names=()) -> BoardIR:
    b = BoardIR(
        name="ipc_test",
        outline=Polygon([(0, 0), (2000, 0), (2000, 1500), (0, 1500)]),
        layers=build_standard_stackup(num_layers),
        rules=GlobalDesignRules(),
    )
    pid = 0
    for n in net_names:
        b.pads.append(
            Pad(pid, f"U1.{pid}", "U1", str(pid), n, 100.0 + pid * 40.0, 200.0, (0,), Point(100.0 + pid * 40.0, 200.0).buffer(8.0))
        )
        b.nets.setdefault(n, []).append(pid)
        pid += 1
    return b


def test_semantic_net_classifier_all_categories() -> None:
    peers = [
        "VCC", "VDD_3V3", "5V", "12V", "24V", "VBAT", "VBUS", "GND", "AGND", "DGND", "PGND",
        "USB_D+", "USB_D-", "HDMI_TX0P", "MIPI_CSI_DP0", "ETH_RX_P", "ETH_RX_N",
        "LVDS_CLK_P", "CANH", "CANL", "SPI_SCLK", "I2S_MCLK", "XTAL_IN", "OSC_OUT",
        "UART_TX", "GPIO_12",
    ]
    for pwr in ("VCC", "VDD_3V3", "5V", "12V", "24V", "VBAT", "VBUS", "GND", "AGND", "DGND", "PGND"):
        role, reason = classify_net_role(pwr, peer_nets=peers)
        assert role == "power", f"{pwr} expected power, got {role}"
        assert reason

    for df in ("USB_D+", "USB_D-", "HDMI_TX0P", "MIPI_CSI_DP0", "ETH_RX_P", "ETH_RX_N", "CANH", "CANL"):
        role, reason = classify_net_role(df, peer_nets=peers)
        assert role == "diff_pair", f"{df} expected diff_pair, got {role}"
        assert reason

    for clk in ("SPI_SCLK", "I2S_MCLK", "XTAL_IN", "OSC_OUT"):
        role, reason = classify_net_role(clk, peer_nets=peers)
        assert role == "clock", f"{clk} expected clock, got {role}"
        assert reason

    for sig in ("UART_TX", "GPIO_12"):
        role, reason = classify_net_role(sig, peer_nets=peers)
        assert role == "signal", f"{sig} expected signal, got {role}"
        assert reason


def test_ipc2152_monotonicity_copper_temp_and_layer() -> None:
    # Higher current -> wider trace
    w_05 = ipc2152_width_mil(0.5, copper_oz=1.0, temp_rise_c=10.0, is_internal=False)
    w_10 = ipc2152_width_mil(1.0, copper_oz=1.0, temp_rise_c=10.0, is_internal=False)
    w_30 = ipc2152_width_mil(3.0, copper_oz=1.0, temp_rise_c=10.0, is_internal=False)
    assert 0.0 < w_05 < w_10 < w_30

    # 2oz narrower than 1oz
    w_2oz = ipc2152_width_mil(2.0, copper_oz=2.0, temp_rise_c=10.0, is_internal=False)
    w_1oz = ipc2152_width_mil(2.0, copper_oz=1.0, temp_rise_c=10.0, is_internal=False)
    assert w_2oz < w_1oz

    # dT=20C narrower than dT=10C
    w_dt20 = ipc2152_width_mil(2.0, copper_oz=1.0, temp_rise_c=20.0, is_internal=False)
    assert w_dt20 < w_1oz

    # Internal wider than external
    w_int = ipc2152_width_mil(2.0, copper_oz=1.0, temp_rise_c=10.0, is_internal=True)
    assert w_int > w_1oz


def test_impedance_recommendations_all_layer_counts() -> None:
    for nl in (2, 4, 6, 8):
        rec = recommended_impedance_rules(nl, copper_oz=1.0)
        assert rec["stackup_class"] == f"{nl}L"
        for k in ("single_50_ohm", "usb_90_ohm", "diff_100_ohm"):
            assert rec[k]["width_mil"] > 0
            assert rec[k]["spacing_mil"] > 0
        assert rec["stackup_note_zh"]


def test_compute_electrical_rules_output_contract_and_overrides() -> None:
    b = _mock_board(4, ["3V3", "5V", "GND", "USB_D+", "USB_D-", "SPI_SCLK", "GPIO_1"])
    rep = compute_electrical_rules(
        b, copper_oz=1.0, temp_rise_c=10.0, current_overrides={"5V": 3.0}
    )
    assert rep["ok"] is True
    assert rep["layer_count"] == 4
    assert rep["copper_oz"] == 1.0
    assert rep["temp_rise_c"] == 10.0
    assert rep["tiers"]["power"]["count"] == 3
    assert rep["tiers"]["diff_pair"]["count"] == 2
    assert rep["tiers"]["clock"]["count"] == 1
    assert rep["tiers"]["signal"]["count"] == 1
    assert rep["net_rules"]["5V"]["width_mil"] > rep["net_rules"]["3V3"]["width_mil"]
    assert "IPC-2152" in rep["net_rules"]["5V"]["reason_zh"]
    assert "90Ω USB" in rep["net_rules"]["USB_D+"]["reason_zh"]
    assert rep["rule_overrides"]["track_width_min"] >= 3.5


def test_dsn_io_preserves_sub_3_5_mil_hdi_rules() -> None:
    dsn_text = """(pcb hdi_test
      (resolution mil 1000)
      (structure
        (layer TopLayer (type signal))
        (layer Inner1 (type signal))
        (layer Inner2 (type signal))
        (layer BottomLayer (type signal))
        (boundary (path pcb 0 0 0 1000000 0 1000000 1000000 0 1000000 0 0))
        (rule
          (width 2.0)
          (clear 1.8)
        )
      )
      (placement)
      (library)
      (network)
      (wiring)
    )
    """
    with tempfile.NamedTemporaryFile("w", suffix=".dsn", delete=False, encoding="utf-8") as tf:
        tf.write(dsn_text)
        p = tf.name
    try:
        board = load_dsn(p)
        assert abs(board.rules.clearance_pad_track - 1.8) < 1e-6
        assert abs(board.rules.clearance_hole_track - 1.8) < 1e-6, "hole_track must preserve HDI < 3.5 mil rule"
        assert abs(board.rules.track_width_default - 2.0) < 1e-6
        assert abs(board.rules.track_width_min - 2.0) < 1e-6, "track_width_min must preserve HDI < 3.5 mil rule"
    finally:
        os.unlink(p)


def test_dsn_io_keeps_defaults_on_standard_board() -> None:
    dsn_text = """(pcb std_test
      (resolution mil 1000)
      (structure
        (layer TopLayer (type signal))
        (layer BottomLayer (type signal))
        (boundary (path pcb 0 0 0 1000000 0 1000000 1000000 0 1000000 0 0))
        (rule
          (width 10.0)
          (clear 6.0)
        )
      )
      (placement)
      (library)
      (network)
      (wiring)
    )
    """
    with tempfile.NamedTemporaryFile("w", suffix=".dsn", delete=False, encoding="utf-8") as tf:
        tf.write(dsn_text)
        p = tf.name
    try:
        board = load_dsn(p)
        assert abs(board.rules.clearance_hole_track - 7.0) < 1e-6
        assert abs(board.rules.track_width_min - 5.0) < 1e-6
    finally:
        os.unlink(p)
