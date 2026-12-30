"""v2.2 Wave 1C pure-CPU unit tests (clean-room, default OFF)."""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gpurouter.engine import v22_dir_wavefront as dw  # noqa: E402
from gpurouter.engine import v22_multisource_net as ms  # noqa: E402


def _env_preflight():
    path = os.path.join(ROOT, "scripts", "env_preflight.py")
    spec = importlib.util.spec_from_file_location("_v22_wave1c_env_preflight", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_wave1c_switches_registered_in_env_preflight():
    mod = _env_preflight()
    assert dw.ENV_FLAG_V22_DIR_WAVEFRONT in mod.GUARD_ENV_KEYS
    assert ms.ENV_FLAG_V22_MULTISOURCE_NET in mod.GUARD_ENV_KEYS


def test_switch_parsing_literal_one(monkeypatch):
    for key, fn in ((dw.ENV_FLAG_V22_DIR_WAVEFRONT, dw._v22_dir_wavefront_enabled),
                    (ms.ENV_FLAG_V22_MULTISOURCE_NET, ms._v22_multisource_net_enabled)):
        monkeypatch.delenv(key, raising=False)
        assert fn() is False
        for val in ("0", "", "true", "yes", "2"):
            monkeypatch.setenv(key, val)
            assert fn() is False
        monkeypatch.setenv(key, "1")
        assert fn() is True


def test_dir_turn_cost_table():
    assert dw.dir_turn_cost(8, 0) == 0.0
    assert dw.dir_turn_cost(0, 0) == 0.0
    assert dw.dir_turn_cost(0, 1) == dw.K45 == 0.25
    assert dw.dir_turn_cost(0, 2) == dw.K90 == 1.60
    assert dw.dir_turn_cost(0, 3) == dw.K135 == 6.00
    assert np.isinf(dw.dir_turn_cost(0, 4))
    tbl = dw._turn_multipliers()
    assert tbl.shape == (9, 8)
    assert tbl[0, 4] >= 1.0e6
    assert tbl[0, 1] == 0.25


def test_multisource_extra_cells_bounded_and_roi_confined():
    class _SField:
        nl = 2

        @staticmethod
        def xy_to_grid(x, y):
            return int(round(x / 10)), int(round(y / 10))

    class _Seg:
        def __init__(self, layer, pts):
            self.layer = layer
            self.pts = pts

    class _Via:
        def __init__(self, x, y, start_layer, end_layer):
            self.x, self.y, self.start_layer, self.end_layer = x, y, start_layer, end_layer

    class _Task:
        def __init__(self, tracks, vias):
            self.tracks, self.vias = tracks, vias

    tasks = [
        _Task([_Seg(0, ((100, 100), (150, 100)))], [_Via(150, 100, 0, 1)]),
        _Task([_Seg(1, ((200, 200), (300, 200)))], []),
    ]
    roi = (0, 0, 16, 16)
    cells = ms.multisource_extra_cells(_SField(), "N1", tasks, {"N1": [0, 1]}, 1, roi)
    assert cells == [(0, 10, 10), (0, 15, 10), (1, 15, 10)]
    capped = ms.multisource_extra_cells(_SField(), "N1", tasks, {"N1": [0, 1]}, 1, roi, max_cells=2)
    assert len(capped) == 2
    assert ms.multisource_extra_cells(_SField(), "N1", tasks, {"N1": [0, 1]}, 1, (0, 0, 9, 9)) == []
