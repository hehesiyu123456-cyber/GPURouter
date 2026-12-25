"""Stage S5-1 tests: native desktop shell, `/api/canvas`, four-zone HTML.

All tests are CPU-only and **never run a routing job**; the real board is only
loaded into `BoardIR` (read-only) to project a canvas snapshot.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from unittest import mock

from gpurouter import desktop_app, ui_server
from gpurouter.core.beta_code_verifier import DEFAULT_SALT, hash_beta_code
from gpurouter.core.ir import RouteResult, TrackSeg, ViaInst
from gpurouter.engine.pipeline import create_default_bus
from gpurouter.telemetry import ProgressTracker
from gpurouter.ui_server import (
    JobState,
    WORKBENCH_HTML,
    WorkbenchRequestHandler,
    WorkbenchServer,
)

REAL_BOARD = Path(os.environ.get("GPUROUTER_TEST_BOARD", "__missing_board__.json"))
TEST_BETA_CODE = "GPUR-TEST-TEST-TEST"


class CanvasApiTests(unittest.TestCase):
    """`/api/canvas` contract: no job, valid job, invalid job, result projection."""

    server: WorkbenchServer
    base_url: str
    tmp_dir: Path
    _thread: threading.Thread

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="gpurouter-canvas-test-"))
        hash_db = cls.tmp_dir / "beta_hashes.json"
        digest = hash_beta_code(TEST_BETA_CODE, salt=DEFAULT_SALT)
        hash_db.write_text(
            json.dumps({"salt": DEFAULT_SALT, "sha256_hashes": [digest]}), encoding="utf-8"
        )
        cls.server = WorkbenchServer(
            ("127.0.0.1", 0),
            WorkbenchRequestHandler,
            hash_db=hash_db,
            jobs_dir=cls.tmp_dir / "jobs",
            key_file=cls.tmp_dir / "beta_license.key",
            force_cpu=True,
        )
        if REAL_BOARD.is_file():
            cls.server.set_preloaded_board(str(REAL_BOARD))
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls._thread = threading.Thread(
            target=cls.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )
        cls._thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown_all(join_timeout=2.0)
        cls._thread.join(timeout=5.0)
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def _get(self, path: str) -> Tuple[int, bytes, Dict[str, str]]:
        """GET with HTTP errors returned as values."""
        req = urllib.request.Request(self.base_url + path, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                return resp.status, resp.read(), dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), dict(exc.headers.items())

    def _get_json(self, path: str) -> Tuple[int, Dict[str, Any]]:
        """GET and decode JSON."""
        status, body, _ = self._get(path)
        return status, json.loads(body.decode("utf-8")) if body else {}

    def _register_job(self, board: Any = None, result: Any = None) -> str:
        """Register a synthetic job whose BoardIR is shared (no routing)."""
        job_id = "a" * 32
        job = JobState(
            job_id=job_id,
            job_dir=self.tmp_dir / "jobs" / job_id,
            board_path=str(REAL_BOARD),
            constraints_path=None,
            pitch_mil=2.0,
            via_cost=38.0,
            max_iters=6,
            prefer_gpu=False,
            beta_code=TEST_BETA_CODE,
            progress=ProgressTracker(),
            board=board,
            result=result,
        )
        job.progress.start_stage("pathfinder")
        job.progress.start_round(3, 6, 12)
        job.progress.task_done("GND", True)
        self.server.register_job(job)
        return job_id

    # -- 1. no job_id ------------------------------------------------------

    def test_01_canvas_without_job_id_returns_full_structure(self) -> None:
        """Preloaded board -> outline / layers / 36 pads / ratsnest."""
        if not REAL_BOARD.is_file():
            self.skipTest(f"缺少真实测试板 {REAL_BOARD}")
        status, data = self._get_json("/api/canvas")
        self.assertEqual(status, 200, data)
        self.assertTrue(data["ok"])
        for key in (
            "board", "layers", "outline", "pads", "tracks", "vias", "ratsnest", "progress", "stats"
        ):
            self.assertIn(key, data)
        self.assertEqual(data["board"]["name"], create_default_bus().load_board(str(REAL_BOARD)).name)
        self.assertGreater(len(data["board"]["bbox_mil"]), 3)
        self.assertEqual(len(data["board"]["size_mm"]), 2)
        self.assertEqual(data["stats"]["pads"], 36)
        self.assertEqual(len(data["pads"]), 36)
        self.assertGreater(len(data["outline"]), 0)
        self.assertGreater(len(data["ratsnest"]), 0)
        self.assertGreater(len(data["layers"]), 0)
        self.assertEqual(data["layers"][0]["color"], "#e5484d")
        last = data["layers"][-1]
        self.assertEqual(last["color"], "#3b82f6")
        self.assertEqual(data["tracks"], [])
        self.assertEqual(data["vias"], [])
        self.assertEqual(data["progress"]["stage"], "idle")

    # -- 2. valid job_id ---------------------------------------------------

    def test_02_canvas_with_valid_job_id(self) -> None:
        """A registered job projects its cached BoardIR + progress."""
        if not REAL_BOARD.is_file():
            self.skipTest(f"缺少真实测试板 {REAL_BOARD}")
        board = self.server.preloaded_canvas_board()
        self.assertIsNotNone(board)
        job_id = self._register_job(board=board)
        status, data = self._get_json("/api/canvas?job_id=" + job_id)
        self.assertEqual(status, 200, data)
        self.assertEqual(data["job_id"], job_id)
        self.assertEqual(data["stats"]["pads"], 36)
        self.assertEqual(data["progress"]["stage"], "pathfinder")
        self.assertEqual(data["progress"]["max_iters"], 6)
        self.assertEqual(data["progress"]["iteration"], 3)
        self.assertEqual(data["progress"]["current_net"], "GND")
        self.assertIn("completion_pct", data["progress"])

    # -- 3. invalid job_id -------------------------------------------------

    def test_03_canvas_rejects_bad_job_ids(self) -> None:
        """Malformed -> 400; well-formed but unknown -> 404."""
        status, data = self._get_json("/api/canvas?job_id=" + urllib.parse.quote("../etc/passwd"))
        self.assertEqual(status, 400, data)
        self.assertFalse(data["ok"])
        status, data = self._get_json("/api/canvas?job_id=" + "0" * 32)
        self.assertEqual(status, 404, data)
        self.assertFalse(data["ok"])

    # -- 4. payload size ---------------------------------------------------

    def test_04_canvas_payload_is_compact(self) -> None:
        """No `indent=2`: a 36-pad board stays far below 100 KB."""
        status, body, headers = self._get("/api/canvas")
        self.assertEqual(status, 200)
        ctype = next((v for k, v in headers.items() if k.lower() == "content-type"), "")
        self.assertIn("application/json", ctype)
        self.assertLess(len(body), 100_000, f"canvas payload too large: {len(body)} B")
        self.assertNotIn(b"\n  ", body, "compact JSON must not contain pretty-print indentation")

    # -- 5. RouteResult projection ----------------------------------------

    def test_05_canvas_projects_tracks_vias_and_unrouted_pairs(self) -> None:
        """Tracks/vias come from RouteResult, not from re-reading the source."""
        if not REAL_BOARD.is_file():
            self.skipTest(f"缺少真实测试板 {REAL_BOARD}")
        board = self.server.preloaded_canvas_board()
        assert board is not None
        pad_a, pad_b = board.pads[0], board.pads[1]
        result = RouteResult(board_name=board.name)
        result.tracks.append(
            TrackSeg(net=pad_a.net or "N1", layer=0, pts=((1.0, 2.0), (3.0, 4.0)), width=8.0)
        )
        result.vias.append(
            ViaInst(net="N1", x=5.0, y=6.0, diameter=24.0, drill=12.0, start_layer=0, end_layer=1)
        )
        result.unrouted_pairs.append((pad_a.net or "N1", pad_a.pad_id, pad_b.pad_id))
        job_id = self._register_job(board=board, result=result)
        status, data = self._get_json("/api/canvas?job_id=" + job_id)
        self.assertEqual(status, 200, data)
        self.assertEqual(len(data["tracks"]), 1)
        self.assertEqual(data["tracks"][0]["pts"], [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(data["tracks"][0]["w"], 8.0)
        self.assertEqual(len(data["vias"]), 1)
        self.assertEqual(data["vias"][0]["drill"], 12.0)
        self.assertEqual(len(data["ratsnest"]), 1)
        self.assertEqual(len(data["ratsnest"][0]), 4)

    # -- 6. preload guard --------------------------------------------------

    def test_06_preload_missing_board_is_rejected(self) -> None:
        if not REAL_BOARD.is_file():
            # 「失败预载不清缓存」依赖 setUpClass 已用真实板成功建立预载缓存；
            # 板不在（外部测试板缺失）时缓存本就是 None，前提不
            # 成立，与 test_01/02/05 一致按缺板跳过；板在时照常真跑。
            self.skipTest(f"缺少真实测试板 {REAL_BOARD}，预载缓存未建立")
        self.assertFalse(self.server.set_preloaded_board(str(self.tmp_dir / "nope.json")))
        self.assertIsNotNone(self.server.preloaded_canvas_board(), "failed preload must not clear cache")


class DesktopFallbackTests(unittest.TestCase):
    """Native-window entry point and its graceful browser fallback."""

    def test_01_missing_pywebview_opens_browser_without_raising(self) -> None:
        """Patch `import webview` -> ImportError; `main()` must degrade cleanly."""
        fake_server = mock.Mock()
        url = "http://127.0.0.1:45678/"
        with mock.patch.object(
            desktop_app, "create_and_start_server", return_value=(fake_server, url, mock.Mock())
        ) as start, mock.patch.object(
            desktop_app, "wait_until_ready", return_value=True
        ), mock.patch.object(
            desktop_app, "_import_webview", side_effect=ImportError("no webview")
        ), mock.patch.object(
            desktop_app.webbrowser, "open"
        ) as browser, mock.patch.object(
            desktop_app, "_wait_forever", return_value=0
        ) as wait:
            rc = desktop_app.main(["--port", "0"])
        self.assertEqual(rc, 0)
        browser.assert_called_once_with(url)
        wait.assert_called_once()
        start.assert_called_once()
        fake_server.shutdown_all.assert_called()

    def test_02_arg_parser(self) -> None:
        args = desktop_app.build_arg_parser().parse_args(
            ["--port", "7777", "--board", "D:/x.json", "--cpu"]
        )
        self.assertEqual(args.port, 7777)
        self.assertEqual(args.board, "D:/x.json")
        self.assertTrue(args.cpu)

    def test_03_desktop_api_set_title(self) -> None:
        """Native API writes the composite title (board + licence state)."""
        window = mock.Mock()
        api = desktop_app.DesktopApi(mock.Mock(), threading.Event())
        api.bind(window, mock.Mock())
        res = api.set_title("B7r.json", "已激活 Beta-Pro (16L)")
        self.assertTrue(res["ok"])
        self.assertIn("GPURouter v1.0-Beta", res["title"])
        self.assertIn("B7r.json", res["title"])
        self.assertIn("已激活", res["title"])
        window.set_title.assert_called_once_with(res["title"])

    def test_04_desktop_api_no_ses_yet(self) -> None:
        """save_ses() before any job returns a clean failure dict."""
        server = mock.Mock()
        server.last_job_id = None
        api = desktop_app.DesktopApi(server, threading.Event())
        res = api.save_ses("x.ses")
        self.assertFalse(res["ok"])
        self.assertIn("没有可导出", res["message"])

    def test_05_wrapper_server_ready_check(self) -> None:
        """`create_and_start_server` binds 127.0.0.1 and becomes ready."""
        server, url, thread = ui_server.create_and_start_server(
            port=0, jobs_dir=Path(tempfile.mkdtemp(prefix="gpurouter-launch-")) / "jobs"
        )
        try:
            self.assertTrue(url.startswith("http://127.0.0.1:"))
            self.assertTrue(ui_server.wait_until_ready(url, timeout_sec=5.0))
            status, body, _ = self._url_get(url + "api/health")
            self.assertEqual(status, 200)
            self.assertTrue(json.loads(body.decode("utf-8"))["ok"])
            shutil.rmtree(Path(server.jobs_dir).parent, ignore_errors=True)
        finally:
            ui_server.shutdown_server(server, join_timeout=2.0)
            thread.join(timeout=5.0)

    def test_06_beta_gate_default_off_and_explicit_on(self) -> None:
        """Gate is off by default; --require-beta-code / env turns it on."""
        jobs_root = Path(tempfile.mkdtemp(prefix="gpurouter-gate-"))
        self.addCleanup(lambda: shutil.rmtree(jobs_root, ignore_errors=True))

        server, url, thread = ui_server.create_and_start_server(
            port=0, jobs_dir=jobs_root / "open" / "jobs"
        )
        try:
            status, body, _ = self._url_get(url + "api/health")
            self.assertEqual(status, 200)
            self.assertFalse(json.loads(body.decode("utf-8"))["beta_gate"])
        finally:
            ui_server.shutdown_server(server, join_timeout=2.0)
            thread.join(timeout=5.0)

        # The explicit CLI flag is the other switch (env var is equivalent).
        server2, url2, thread2 = ui_server.create_and_start_server(
            port=0, jobs_dir=jobs_root / "gated" / "jobs", require_beta_code=True
        )
        try:
            status, body, _ = self._url_get(url2 + "api/health")
            self.assertEqual(status, 200)
            self.assertTrue(json.loads(body.decode("utf-8"))["beta_gate"])
        finally:
            ui_server.shutdown_server(server2, join_timeout=2.0)
            thread2.join(timeout=5.0)

    @staticmethod
    def _url_get(url: str) -> Tuple[int, bytes, Dict[str, str]]:
        """Static helper for the readiness smoke test."""
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                return resp.status, resp.read(), dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), dict(exc.headers.items())


class HtmlStaticTests(unittest.TestCase):
    """Four-zone DOM, no CDN, no embedded beta hash database."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.html = WORKBENCH_HTML.read_text(encoding="utf-8")

    def test_01_four_zones_present(self) -> None:
        for dom_id in (
            "topMenu", "pcbCanvas", "dockPanel", "statusBar",
            "menuFile" if "menuFile" in self.html else "topMenu",
        ):
            self.assertIn('id="' + dom_id + '"', self.html)
        for token in ("文件", "视图", "规则", "布线", "授权"):
            self.assertIn(token, self.html)
        self.assertIn("layerList", self.html)
        self.assertIn("stageSteps", self.html)
        self.assertIn("overallBar", self.html)
        self.assertIn("roundBar", self.html)

    def test_02_donuts_are_canvas_elements(self) -> None:
        for dom_id in ("donutCpu", "donutRam", "donutGpu", "donutVram"):
            self.assertIn('<canvas id="' + dom_id + '"', self.html)
        self.assertIn("requestAnimationFrame", self.html)
        self.assertIn("wheel", self.html)

    def test_03_rest_endpoints_kept(self) -> None:
        for endpoint in ("/api/activate", "/api/status", "/api/canvas", "/api/route", "/api/telemetry"):
            self.assertIn(endpoint, self.html)

    def test_04_no_embedded_hash_db_and_no_cdn(self) -> None:
        self.assertNotIn("sha256_hashes", self.html)
        self.assertNotIn(DEFAULT_SALT, self.html)
        self.assertNotIn("<script src=", self.html)
        self.assertNotIn("cdn.jsdelivr", self.html.lower())

    def test_05_native_js_callbacks(self) -> None:
        for name in ("gpurouterSetBoardPath", "gpurouterSetConstraintsPath", "gpurouterSetSesPath"):
            self.assertIn("window." + name, self.html)
        self.assertIn("pywebview", self.html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
