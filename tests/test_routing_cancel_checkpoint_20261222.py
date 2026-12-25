"""Panel /api/stop cooperative cancel checkpoint (2026-12-22).

The engine checks ``progress.should_stop()`` only at round boundaries and only
when the caller provides such a callback. Offline arms pass no such callback:
their output is byte-for-byte unchanged. A stop request raises RoutingCancelled
before the next round starts, so no half-written SES is emitted by the engine.
"""
from __future__ import annotations

import pytest

from gpurouter.engine.pathfinder import RoutingCancelled
from gpurouter.telemetry import ProgressTracker


def test_progress_tracker_should_stop_defaults_false():
    p = ProgressTracker()
    assert p.should_stop() is False


def test_progress_tracker_should_stop_uses_callback():
    state = {"stop": False}
    p = ProgressTracker(should_stop=lambda: state["stop"])
    assert p.should_stop() is False
    state["stop"] = True
    assert p.should_stop() is True


def test_routing_cancelled_is_an_exception():
    assert issubclass(RoutingCancelled, Exception)


def test_pathfinder_checks_should_stop_at_round_boundary():
    """The round loop must consult progress.should_stop() before each round."""
    import inspect
    from gpurouter.engine import pathfinder as pf
    src = inspect.getsource(pf._run_pathfinder_routing_impl)
    assert "getattr(progress, \"should_stop\", None)" in src
    assert "raise RoutingCancelled" in src
    # The check is at the loop boundary, before license heartbeat / progress.start_round
    pos_check = src.index("getattr(progress, \"should_stop\", None)")
    pos_round = src.index("progress.start_round")
    assert pos_check < pos_round


def test_stop_handler_message_mentions_round_boundary():
    """The `/api/stop` response must describe the new safe-stop semantics."""
    import inspect
    from gpurouter import ui_server
    src = inspect.getsource(ui_server.WorkbenchRequestHandler._handle_stop)
    assert "下一轮开始前停下" in src
    assert "stop_requested_jobs" in src


def test_worker_catches_routing_cancelled_before_generic_exception():
    """RoutingCancelled must be caught separately so the job isn't marked error."""
    import inspect
    from gpurouter import ui_server
    src = inspect.getsource(ui_server._run_routing_job)
    cancel = src.index("except RoutingCancelled")
    generic = src.index("except Exception as exc")
    assert cancel < generic
    assert 'job.state = "cancelled"' in src


def test_panel_distinguishes_cancelled_from_error():
    """The panel must show a cancelled job distinctly, not as an error or idle."""
    from pathlib import Path
    import gpurouter
    page = (Path(gpurouter.__file__).parent / "web" / "panel.html").read_text(encoding="utf-8")
    assert 's.state === "cancelled"' in page
    assert '"cancelled"' in page and "已安全停止" in page
