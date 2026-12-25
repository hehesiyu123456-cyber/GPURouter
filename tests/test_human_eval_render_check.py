"""Render-check tests for human_likeness_eval v2 (hand-built tiny data).

No real board/SES, no GPU, no routing.  Verifies:
  1. drawn stroke width is the real copper width in data (mil) units;
  2. per-layer panel filenames + number of layer panels match present layers;
  3. the per-layer colour table is a fixed palette (same layer -> same colour).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import human_likeness_eval as hle  # noqa: E402
from benchmarks.human_likeness_eval import (  # noqa: E402
    LAYER_COLOR_PALETTE, _CAT_COLOR, LayoutModel, Region, Trace, Via,
    layer_color, layer_name, layer_panel_filename,
    render_screenshots_layer_panels, track_pixel_width, track_linewidth_pt,
)


def _tiny_model(label="author_manual"):
    """Two tracks: 4 mil signal on inner layer 1, 20 mil trunk on layer 3."""
    return LayoutModel(
        label=label, source_path="tiny",
        tracks=[
            Trace("SIG", 1, ((100.0, 100.0), (200.0, 100.0)), 4.0),
            Trace("VCC", 3, ((100.0, 160.0), (200.0, 160.0)), 20.0),
        ],
        vias=[Via("VCC", 150.0, 130.0, 24.0, 1, 3)],
        available=True,
    )


def test_real_linewidth_uses_data_units():
    region = Region(0.0, 0.0, 320.0, 320.0, "user")
    thin = Trace("SIG", 0, ((0, 0), (1, 0)), 4.0)
    thick = Trace("VCC", 0, ((0, 0), (1, 0)), 20.0)
    # Pillow path: 1 mil copper == px_per_mil pixels on a 700px panel.
    px_per_mil = (700 - 40) / 320.0
    w_thin = track_pixel_width(_tiny_model(), thin, region, 700)
    w_thick = track_pixel_width(_tiny_model(), thick, region, 700)
    assert w_thin == max(1, int(round(4.0 * px_per_mil)))
    assert w_thick == max(1, int(round(20.0 * px_per_mil)))
    # ~5x ratio (small widths have larger relative pixel-rounding error):
    # real widths, not a fixed 0.7pt/1px stroke.
    assert w_thick > 4 * w_thin and abs(w_thick / w_thin - 5.0) < 0.2
    # matplotlib path (if present): pt width is proportional to true mil width.
    assert track_linewidth_pt(_tiny_model(), thick, region) == pytest.approx(
        5.0 * track_linewidth_pt(_tiny_model(), thin, region))
    # Legacy fixed width is deliberately independent of copper width.
    assert hle.LEGACY_LINEWIDTH_PT == 0.7


def test_layer_panels_filenames_and_count(tmp_path):
    region = Region(0.0, 0.0, 320.0, 320.0, "user")
    written = render_screenshots_layer_panels(
        [_tiny_model()], [region], str(tmp_path), ["SIG", "VCC"], num_layers=8)
    names = [os.path.basename(p) for p in written]
    # Only layers 1 and 3 carry copper in the tiny model -> exactly two panels.
    assert names == [
        "local_1_user_layer_Inner1.png",
        "local_1_user_layer_Inner3.png",
    ]
    for name in names:
        assert (tmp_path / name).exists()
        assert layer_name(1, 8) in name or layer_name(3, 8) in name
    # A second call must not overwrite the existing panels.
    with pytest.raises(FileExistsError):
        render_screenshots_layer_panels(
            [_tiny_model()], [region], str(tmp_path), ["SIG", "VCC"], num_layers=8)
    # Helper alone is deterministic.
    assert layer_panel_filename(0, "power", 0, 8) == "local_1_power_layer_TopLayer.png"
    assert layer_panel_filename(2, "bus", 7, 8) == "local_3_bus_layer_BottomLayer.png"


def test_tracks_do_not_bleed_into_next_column(tmp_path):
    """A track that extends past the region must be clipped to its own column."""
    from PIL import Image
    from benchmarks.human_likeness_eval import (
        PANEL_W, PANEL_GAP, render_screenshots, layer_color, layer_name,
    )
    region = Region(100.0, 100.0, 420.0, 420.0, "user")
    # Left model has a long red trunk drawn from inside the region far past
    # x=420 (would land in column 2 with the old un-clipped code).
    left = LayoutModel(
        label="author_manual", source_path="left", available=True,
        tracks=[Trace("VCC", 3, ((150.0, 260.0), (900.0, 260.0)), 20.0)],
        vias=[],
    )
    # Right model is an empty real panel; a third is unavailable.
    right = LayoutModel(label="ours_ses", source_path="right", available=True,
                        tracks=[], vias=[])
    missing = LayoutModel(label="competitor_ses", source_path="", available=False)
    catalog = {"VCC": "power"}
    composite = render_screenshots([left, right, missing], [region], str(tmp_path),
                                   catalog)
    layer_file = render_screenshots_layer_panels(
        [left, right, missing], [region], str(tmp_path), ["VCC"], num_layers=8)[0]

    def check(path, forbidden_colors):
        im = Image.open(path).convert("RGB")
        assert im.width == PANEL_W * 3 + PANEL_GAP * 2
        # Check the copper drawing area only (above the bottom caption band,
        # below the label band): columns 2 and 3 must contain none of the
        # forbidden copper colours that belong to column 1.
        for col in (1, 2):
            x0 = col * (PANEL_W + PANEL_GAP)
            box = im.crop((x0, 46, x0 + PANEL_W, im.height - 52))
            assert not any(px in forbidden_colors for px in box.getdata()), (
                f"copper colour leaked into column {col}")

    power_rgb = tuple(int(_CAT_COLOR["power"][i:i + 2], 16) for i in (1, 3, 5))
    layer_rgb = tuple(int(layer_color(3)[i:i + 2], 16) for i in (1, 3, 5))
    check(composite[0], {power_rgb})
    check(layer_file, {layer_rgb})
    # Sanity: the left column DOES contain the drawn trunk colour.
    im = Image.open(composite[0]).convert("RGB")
    red = tuple(int(_CAT_COLOR["power"][i:i + 2], 16) for i in (1, 3, 5))
    assert any(px == red for px in im.crop((0, 0, PANEL_W, im.height)).getdata())


def test_layer_color_table_is_fixed():
    assert len(LAYER_COLOR_PALETTE) >= 8
    # Same layer index always maps to the same colour, regardless of net/board.
    for layer in range(8):
        assert layer_color(layer) == LAYER_COLOR_PALETTE[layer]
        assert layer_color(layer) == layer_color(layer)
    # Distinct layers in the first eight get distinct colours.
    assert len({layer_color(i) for i in range(8)}) == 8
    # Names follow the standard stackup and appear on each panel via legend text.
    assert layer_name(0, 8) == "TopLayer"
    assert layer_name(1, 8) == "Inner1"
    assert layer_name(7, 8) == "BottomLayer"
