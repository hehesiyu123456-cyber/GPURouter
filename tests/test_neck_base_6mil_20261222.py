"""段五 · GPUROUTER_NECK_BASE_6MIL (2026-12-22).

骨架线宽下界默认 5.8 mil；开关打开时抬到 6.0 mil，让电源/地引出段落入
量尺 6 mil 档下界。开关关时源码保留原式，输出逐字节不变（OFF 门禁已复核）。
"""
from __future__ import annotations

import inspect

from gpurouter.engine import pathfinder as pf


def test_neck_base_switch_is_default_off_and_gated():
    src = inspect.getsource(pf.run_pathfinder_routing) if hasattr(pf, "_run_pathfinder_routing_impl") is False \
        else inspect.getsource(pf._run_pathfinder_routing_impl)
    # 开关名存在、只认字面 1、缺省 0；OFF 分支仍是 5.8。
    assert "GPUROUTER_NECK_BASE_6MIL" in src
    assert 'os.environ.get("GPUROUTER_NECK_BASE_6MIL", "0") == "1"' in src
    assert "else 5.8" in src


def test_off_expression_preserved():
    # 关着时 max(track_width_min+0.8, 5.8) 与改动前逐字相同。
    src = inspect.getsource(pf._run_pathfinder_routing_impl) if hasattr(pf, "_run_pathfinder_routing_impl") \
        else inspect.getsource(pf.run_pathfinder_routing)
    assert "max(r.track_width_min + 0.8," in src
