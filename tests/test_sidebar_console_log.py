"""Console log stream tests for the S6 sidebar backend additions.

Covers the pieces of `gpurouter.ui_server` that turn raw engine output and
progress snapshots into the numbered, timestamped log events the sidebar
console consumes:

* `classify_engine_line` - pure line classifier,
* `_JobLogSink._emit` - ordered events plus the old scrape / tail / file
  side effects,
* `_ThreadScopedStderrTee` - worker-thread-only mirroring,
* `narrator_lines` - pure progress-to-lines narration,
* `/api/status?log_after=` - incremental delivery, `result` statistics and
  the `/api/stop` console line.

All offline and fast: the HTTP tests run a real loopback server on port 0
with a manually registered `JobState`, exactly like
``test_s6_sidebar_plugin.test_new_sidebar_endpoints_are_registered``.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]

#: Private alias under which THIS repository's package is imported.
_ALIAS = "gpurouter_console_log_pkg"


def _load_ui_server():
    """Import this repo's `gpurouter.ui_server` under a private package alias.

    ``tests/test_s6_sidebar_plugin.py`` prepends an external checkout to
    ``sys.path`` (its E:-junction bootstrap), so a plain ``import gpurouter``
    can resolve to another copy of the package. Loading the repository's own
    package under an alias keeps these tests on the sources being edited
    without mutating the shared ``gpurouter`` entry in ``sys.modules``.
    """
    pkg_dir = REPO / "gpurouter"
    spec = importlib.util.spec_from_file_location(
        _ALIAS, pkg_dir / "__init__.py",
        submodule_search_locations=[str(pkg_dir)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_ALIAS] = module
    spec.loader.exec_module(module)
    return importlib.import_module(_ALIAS + ".ui_server")


ui_server = _load_ui_server()
JobState = ui_server.JobState
WorkbenchRequestHandler = ui_server.WorkbenchRequestHandler
WorkbenchServer = ui_server.WorkbenchServer
append_log_event = ui_server.append_log_event
classify_engine_line = ui_server.classify_engine_line
narrator_lines = ui_server.narrator_lines
ProgressSnapshot = importlib.import_module(_ALIAS + ".telemetry").ProgressSnapshot


def _iter_line(board: str = "demo", it: int = 2, rerouted: int = 3,
               conflicts: int = 1, unrouted: int = 36) -> str:
    """A per-round diagnostic in pathfinder.py's exact `_format_iter_line` shape."""
    return (
        f"  [{board} iter {it:02d}] rerouted={rerouted:3d} -> "
        f"conflicts={conflicts:3d}, unrouted={unrouted:3d} (0.12s)"
    )


def _make_job(job_dir: Path, job_id: str = "a" * 32) -> JobState:
    """A minimal `JobState` for the sink / tee / narrator unit tests."""
    return JobState(
        job_id=job_id,
        job_dir=job_dir,
        board_path=str(job_dir / "board.json"),
        constraints_path=None,
        pitch_mil=2.0,
        via_cost=38.0,
        max_iters=12,
        prefer_gpu=False,
        beta_code="",
        progress=ui_server.ProgressTracker(),
        console_log=True,   # the tests below exercise the switch-on behaviour
    )


class ClassifyEngineLineTests(unittest.TestCase):
    """`classify_engine_line` must label every shape the engine emits."""

    def test_round_line_in_the_exact_engine_format(self) -> None:
        line = _iter_line()
        level, text, raw = classify_engine_line(line)
        self.assertEqual(level, "round")
        self.assertEqual(raw, line.strip())
        self.assertIn("第 2 轮结束", text)
        self.assertIn("重布 3 条", text)
        self.assertIn("冲突 1", text)
        self.assertIn("未布通 36", text)

    def test_error_and_license_error_prefixes(self) -> None:
        for line in ("[error] ValueError: boom", "[license-error] 激活码无效"):
            level, text, raw = classify_engine_line(line)
            self.assertEqual(level, "err", line)
            self.assertEqual(text, line.strip())
            self.assertIsNone(raw)

    def test_traceback_shapes_are_errors(self) -> None:
        for line in ("Traceback (most recent call last):",
                     '  File "C:\\x\\y.py", line 10, in route',
                     "ValueError: bad pitch"):
            level, _text, raw = classify_engine_line(line)
            self.assertEqual(level, "err", line)
            self.assertIsNone(raw)

    def test_warning_words(self) -> None:
        for line in ("GPU fallback engaged", "minor exception ignored",
                     "WARNING: stale net"):
            level, text, raw = classify_engine_line(line)
            self.assertEqual(level, "warn", line)
            self.assertEqual(text, line.strip())
            self.assertIsNone(raw)

    def test_plain_engine_line(self) -> None:
        level, text, raw = classify_engine_line("  fanout finished  ")
        self.assertEqual(level, "engine")
        self.assertEqual(text, "fanout finished")
        self.assertIsNone(raw)


class JobLogSinkTests(unittest.TestCase):
    """`_JobLogSink._emit` keeps its old duties and adds ordered events."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)
        self.job = _make_job(self.tmp_path / "job")

    def test_ordered_events_and_old_side_effects(self) -> None:
        sink = ui_server._JobLogSink(self.job)
        sink.open()  # header line -> first event, route.log created
        try:
            sink.feed(_iter_line() + "\n")
            sink.feed("[error] ValueError: boom\n")
        finally:
            sink.close()

        events = self.job.log_events
        self.assertEqual([ev["seq"] for ev in events],
                         list(range(1, len(events) + 1)))
        self.assertTrue(all(isinstance(ev["t"], float) for ev in events))
        self.assertEqual(events[0]["level"], "engine")  # the `# job ...` header
        self.assertEqual(events[-2]["level"], "round")
        self.assertEqual(events[-1]["level"], "err")
        self.assertEqual(self.job.log_seq, len(events))
        # The pre-existing behaviour is untouched: scrape + tail + route.log.
        self.assertEqual(self.job.iteration, 2)
        self.assertEqual(self.job.conflicts, 1)
        self.assertEqual(self.job.rerouted, 3)
        self.assertEqual(self.job.unrouted_tasks, 36)
        self.assertIn(_iter_line(), self.job.log_lines)
        log_text = (self.tmp_path / "job" / "route.log").read_text(encoding="utf-8")
        self.assertIn(_iter_line(), log_text)
        self.assertIn("[error] ValueError: boom", log_text)


class StderrTeeTests(unittest.TestCase):
    """`_ThreadScopedStderrTee` mirrors only the worker thread, passes all."""

    def test_mirrors_only_the_worker_thread_and_passes_everything_through(
            self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        job = _make_job(Path(tmp.name) / "job")
        sink = ui_server._JobLogSink(job)
        sink.open()
        through: List[str] = []

        class _FakeStderr:
            """Stand-in for the real stderr that records what it receives."""

            def write(self, data: str) -> int:
                through.append(data)
                return len(data)

            def flush(self) -> None:
                pass

            def isatty(self) -> bool:
                return False

        holder: Dict[str, Any] = {}

        def _worker() -> None:
            # The tee is bound to the identity of this very thread.
            holder["tee"] = ui_server._ThreadScopedStderrTee(
                _FakeStderr(), sink, threading.get_ident())
            holder["tee"].write(_iter_line() + "\n")

        worker = threading.Thread(target=_worker)
        worker.start()
        worker.join()
        try:
            holder["tee"].write("from another thread\n")
        finally:
            sink.close()

        # Everything reached the original stderr unchanged...
        self.assertEqual("".join(through),
                         _iter_line() + "\n" + "from another thread\n")
        # ...but only the worker thread's line was mirrored into the job.
        texts = [ev["text"] for ev in job.log_events]
        self.assertNotIn("from another thread", texts)
        self.assertTrue(any(ev["level"] == "round" for ev in job.log_events))


class NarratorLineTests(unittest.TestCase):
    """`narrator_lines` is a pure function; test it, not the thread."""

    @staticmethod
    def _snap(**overrides: Any) -> ProgressSnapshot:
        fields: Dict[str, Any] = dict(
            phase="load", iteration=0, max_iters=0, current_net="",
            routed_done=0, routed_total=0, conflicts=0,
            throughput_per_sec=0.0, message="",
        )
        fields.update(overrides)
        return ProgressSnapshot(**fields)

    def test_stage_change(self) -> None:
        lines, state = narrator_lines({}, self._snap(phase="load"), now=10.0)
        self.assertEqual(lines, [("stage", "开始：读取板图")])
        self.assertEqual(state["phase"], "load")

    def test_tracker_markers_are_not_announced_as_stages(self) -> None:
        # `idle` / `done` are tracker states, not engine stages: the job's own
        # lifecycle lines cover them, and "开始：idle" would be pure noise.
        lines, state = narrator_lines({}, self._snap(phase="idle"), now=10.0)
        self.assertEqual(lines, [])
        self.assertEqual(state["phase"], "")  # kept, so the real stage is detected
        lines, _ = narrator_lines(state, self._snap(phase="load"), now=10.05)
        self.assertEqual(lines, [("stage", "开始：读取板图")])

    def test_round_start_announces_gpu_pathfinding(self) -> None:
        prev = {"phase": "fanout", "iteration": 0, "routed_done": 0,
                "message": "", "last_tick_at": 9.0}
        lines, state = narrator_lines(
            prev, self._snap(phase="pathfinder", iteration=1, max_iters=12,
                             routed_total=36), now=10.0)
        self.assertEqual(lines, [("stage", "开始：GPU 寻路 · 第 1/12 轮 · 36 条飞线")])
        self.assertEqual(state["phase"], "pathfinder")

    def test_pathfinder_start_waits_for_round_data(self) -> None:
        lines, state = narrator_lines({}, self._snap(phase="pathfinder"), now=10.0)
        self.assertEqual(lines, [])
        lines, _ = narrator_lines(
            state, self._snap(phase="pathfinder", iteration=1, max_iters=12,
                              routed_total=36), now=10.05)
        self.assertEqual(lines, [("stage", "开始：GPU 寻路 · 第 1/12 轮 · 36 条飞线")])

    def test_later_round(self) -> None:
        prev = {"phase": "pathfinder", "iteration": 1, "routed_done": 5,
                "message": "", "last_tick_at": 0.0}
        lines, state = narrator_lines(
            prev, self._snap(phase="pathfinder", iteration=2, max_iters=12,
                             routed_total=36), now=10.0)
        self.assertEqual(lines, [("stage", "第 2/12 轮 · 36 条飞线")])
        self.assertEqual(state["iteration"], 2)

    def test_tick_is_throttled_then_fires(self) -> None:
        prev = {"phase": "pathfinder", "iteration": 2, "routed_done": 5,
                "message": "", "last_tick_at": 10.0}
        snap = self._snap(phase="pathfinder", iteration=2, max_iters=12,
                          routed_done=8, routed_total=36, conflicts=1,
                          current_net="VCC", throughput_per_sec=4.2)
        lines, state = narrator_lines(prev, snap, now=10.3)  # inside the window
        self.assertEqual(lines, [])
        lines, _ = narrator_lines(state, snap, now=10.7)     # window passed
        self.assertEqual(lines, [("tick", "正在布 VCC · 8/36 · 4 条/秒")])

    def test_non_pathfinder_message_tick(self) -> None:
        prev = {"phase": "smooth", "iteration": 12, "routed_done": 36,
                "message": "", "last_tick_at": 9.0}
        lines, state = narrator_lines(
            prev, self._snap(phase="smooth", message="smoothing done"), now=10.0)
        self.assertEqual(lines, [("tick", "顺滑完成")])
        lines, _ = narrator_lines(
            state, self._snap(phase="smooth", message="custom note"), now=10.7)
        self.assertEqual(lines, [("tick", "custom note")])

    def test_engine_messages_are_translated_whatever_their_case(self) -> None:
        prev = {"phase": "drc", "iteration": 3, "routed_done": 160, "message": "", "last_tick_at": 1.0}
        lines, state = narrator_lines(prev, self._snap(phase="drc", message="exact DRC"), 10.0)
        self.assertEqual(lines, [("tick", "精确 DRC")])
        lines, _ = narrator_lines(state, self._snap(phase="drc", message="SI audit + exact DRC"), 12.0)
        self.assertEqual(lines, [("tick", "SI 审查与精确 DRC")])

    def test_thousands_separators_and_no_empty_lines(self) -> None:
        prev = {"phase": "pathfinder", "iteration": 1, "routed_done": 0,
                "message": "", "last_tick_at": 0.0}
        lines, _ = narrator_lines(
            prev, self._snap(phase="pathfinder", iteration=1, max_iters=12,
                             routed_done=1234, routed_total=2345,
                             current_net="GND", throughput_per_sec=12.5), now=5.0)
        self.assertEqual(lines, [("tick", "正在布 GND · 1,234/2,345 · 12 条/秒")])


    def test_no_tick_once_the_round_end_line_is_out(self) -> None:
        prev = {"phase": "pathfinder", "iteration": 5, "routed_done": 1,
                "message": "", "last_tick_at": 1.0}
        snap = self._snap(phase="pathfinder", iteration=5, max_iters=6,
                          routed_done=2, routed_total=2, current_net="LED",
                          throughput_per_sec=43.0)
        lines, _ = narrator_lines(prev, snap, 10.0, finished_round=5)  # round 5 is over
        self.assertEqual(lines, [])
        lines, _ = narrator_lines(prev, snap, 10.0)                    # unknown: as before
        self.assertEqual(lines, [("tick", "正在布 LED · 2/2 · 43 条/秒")])
        lines, _ = narrator_lines(prev, snap, 10.0, finished_round=4)  # only round 4 is over
        self.assertEqual(lines, [("tick", "正在布 LED · 2/2 · 43 条/秒")])

    def test_stage_tap_records_each_stage_change_once(self) -> None:
        tap = ui_server._ProgressStageTap()
        for phase in ("idle", "constraints", "constraints", "fanout",
                      "pathfinder", "pathfinder", "done"):
            tap(self._snap(phase=phase))
        self.assertEqual(tap.drain(), ["idle", "constraints", "fanout", "pathfinder", "done"])
        self.assertEqual(tap.drain(), [])

    def test_narrator_announces_tapped_stages_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job = _make_job(Path(tmp))
            tap = ui_server._ProgressStageTap()
            job.stage_tap = tap
            tracker = ui_server.ProgressTracker(on_change=tap)
            job.progress = tracker
            # every stage starts and path-finding enters round 1 before the narrator looks
            tracker.start_stage("constraints", "compiling electrical constraints")
            tracker.start_stage("fanout", "fanout + plane access")
            tracker.start_stage("pathfinder", "negotiated congestion routing")
            tracker.start_round(1, 6, 56)
            ui_server._JobNarrator(job)._tick()
        self.assertEqual([e["text"] for e in job.log_events], [
            "开始：生成约束", "开始：高密扇出", "开始：GPU 寻路 · 第 1/6 轮 · 56 条飞线"])


class ConsoleSwitchTests(unittest.TestCase):
    """`GPUROUTER_CONSOLE_LOG` is off by default; nothing changes until it is on."""

    def test_switch_reads_the_environment(self) -> None:
        import os
        saved = os.environ.pop("GPUROUTER_CONSOLE_LOG", None)
        try:
            self.assertFalse(ui_server._console_log_enabled())
            os.environ["GPUROUTER_CONSOLE_LOG"] = "0"
            self.assertFalse(ui_server._console_log_enabled())
            os.environ["GPUROUTER_CONSOLE_LOG"] = "1"
            self.assertTrue(ui_server._console_log_enabled())
        finally:
            os.environ.pop("GPUROUTER_CONSOLE_LOG", None)
            if saved is not None:
                os.environ["GPUROUTER_CONSOLE_LOG"] = saved

    def test_off_by_default_nothing_is_recorded_or_served(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job = _make_job(Path(tmp))
            job.console_log = False
            sink = ui_server._JobLogSink(job)
            sink.open()
            sink.feed(_iter_line(it=1, rerouted=5, conflicts=2, unrouted=0) + "\n")
            sink.close()
            ui_server._JobNarrator(job)._tick()
        self.assertEqual(job.log_events, [])
        self.assertEqual(job.log_seq, 0)
        self.assertIsNone(append_log_event(job, "info", "ignored"))
        self.assertEqual(job.iteration, 1)  # the pre-existing scrape is untouched
        # the plain-text tail still works: the "# job ... started" header + the round line
        self.assertEqual(len(job.log_lines), 2)


class StatusEndpointTests(unittest.TestCase):
    """`/api/status?log_after=` incremental delivery + `result` + stop line."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        jobs_dir = Path(tmp.name) / "jobs"
        self.server = WorkbenchServer(
            ("127.0.0.1", 0),
            WorkbenchRequestHandler,
            hash_db=REPO / "gpurouter" / "core" / "beta_hashes.json",
            jobs_dir=jobs_dir,
            key_file=jobs_dir / "test.key",
        )
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()

        def _teardown() -> None:
            self.server.shutdown()
            self.server.server_close()
            thread.join(timeout=5)

        self.addCleanup(_teardown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.job = _make_job(jobs_dir / "job")
        self.server.register_job(self.job)

    def _get_json(self, path: str) -> Tuple[int, Dict[str, Any]]:
        try:
            with urllib.request.urlopen(self.base + path, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # 4xx bodies are JSON verdicts
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_log_after_returns_only_newer_events_plus_last_seq(self) -> None:
        for level, text in (("sys", "one"), ("info", "two"), ("warn", "three")):
            append_log_event(self.job, level, text)

        status, payload = self._get_json(f"/api/status?job_id={'a' * 32}")
        self.assertEqual(status, 200)
        self.assertEqual(payload["log_last_seq"], 3)
        self.assertEqual([ev["text"] for ev in payload["log_events"]],
                         ["one", "two", "three"])
        first = payload["log_events"][0]
        for key in ("seq", "t", "level", "text", "raw"):
            self.assertIn(key, first)
        self.assertIsInstance(first["t"], float)
        self.assertIn("log_tail", payload)

        status, payload = self._get_json(
            f"/api/status?job_id={'a' * 32}&log_after=2")
        self.assertEqual(status, 200)
        self.assertEqual(payload["log_last_seq"], 3)
        self.assertEqual([ev["seq"] for ev in payload["log_events"]], [3])
        self.assertEqual(payload["log_events"][0]["text"], "three")

    def test_invalid_log_after_is_rejected_like_a_bad_job_id(self) -> None:
        for bad in ("abc", "1.5", "-2"):
            status, payload = self._get_json(
                f"/api/status?job_id={'a' * 32}&log_after={bad}")
            self.assertEqual(status, 400, bad)
            self.assertFalse(payload["ok"])

    def test_result_stats_are_served_as_result(self) -> None:
        stats = {"vias": 4, "tracks": 120, "routed_tasks": 36, "total_tasks": 36}
        with self.job.lock:
            self.job.result_stats = dict(stats)
        status, payload = self._get_json(f"/api/status?job_id={'a' * 32}")
        self.assertEqual(status, 200)
        self.assertEqual(payload["result"], stats)

    def test_stop_request_adds_a_console_line_to_the_named_job(self) -> None:
        status, _ = self._get_json(f"/api/status?job_id={'a' * 32}&log_after=0")
        self.assertEqual(status, 200)
        stop_status, stop_payload = self._post_json(
            "/api/stop", {"job_id": "a" * 32})
        self.assertEqual(stop_status, 200)
        self.assertTrue(stop_payload["stop_requested"])
        _, payload = self._get_json(f"/api/status?job_id={'a' * 32}&log_after=0")
        self.assertTrue(any(ev["level"] == "warn" and "收到停止请求" in ev["text"]
                            for ev in payload["log_events"]))


if __name__ == "__main__":
    unittest.main()
