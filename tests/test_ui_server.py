"""End-to-end tests for `gpurouter.ui_server` (stage S3-3).

The suite spins up the real stdlib HTTP server on an ephemeral loopback port and
drives it with `urllib.request`, exactly like the browser workbench does.

Security notes
--------------
* The invite code used here (`GPUR-TEST-TEST-TEST`) is a **test-only** string.
  Its salted SHA-256 digest is generated at runtime with
  `hash_beta_code()` and written into a temporary `beta_hashes.json`.
* No real beta invite code is used, hard-coded, or written anywhere.
* Every routing run is forced onto the CPU backend so the suite never
  contends with another process that owns the GPU.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from unittest import mock

import gpurouter.ui_server as ui_server_mod
from gpurouter.core.beta_code_verifier import DEFAULT_SALT, hash_beta_code
from gpurouter.drc.exact_drc import check_board_drc
from gpurouter.engine.pipeline import create_default_bus
from gpurouter.io.ses_io import load_ses
from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

#: Test-only invite code. **Never** a real one.
TEST_BETA_CODE = "GPUR-TEST-TEST-TEST"
#: A syntactically valid but unauthorised code (not in the temp hash DB).
FAKE_BETA_CODE = "GPUR-FAKE-FAKE-FAKE"
#: Real small board used for the end-to-end run (36 pads).
REAL_BOARD = Path(os.environ.get("GPUROUTER_TEST_BOARD", "__missing_board__.json"))
#: CPU routing of the small board should finish well inside this budget.
ROUTE_TIMEOUT_SEC = 600.0
#: Payload size used for the 413 test (65 MiB > 64 MiB limit).
OVERSIZE_BYTES = 65 * 1024 * 1024

_MULTIPART_BOUNDARY = "----gpurouter-test-boundary"


def _multipart(field: str, filename: str, payload: bytes) -> Tuple[bytes, str]:
    """Build a minimal `multipart/form-data` body with a single file part."""
    b = _MULTIPART_BOUNDARY.encode("ascii")
    body = b"".join(
        [
            b"--" + b + b"\r\n",
            b'Content-Disposition: form-data; name="' + field.encode("utf-8") + b'"; filename="'
            + filename.encode("utf-8") + b'"\r\n',
            b"Content-Type: application/octet-stream\r\n\r\n",
            payload,
            b"\r\n--" + b + b"--\r\n",
        ]
    )
    return body, f"multipart/form-data; boundary={_MULTIPART_BOUNDARY}"


class UiServerTestBase(unittest.TestCase):
    """Shared fixture: one real `WorkbenchServer` on an ephemeral loopback port."""

    server: WorkbenchServer
    base_url: str
    tmp_dir: Path
    hash_db: Path
    jobs_dir: Path
    key_file: Path
    _thread: threading.Thread
    _saved_env: Dict[str, Optional[str]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="gpurouter-ui-test-"))
        cls.jobs_dir = cls.tmp_dir / "jobs"
        cls.key_file = cls.tmp_dir / "beta_license.key"
        cls.hash_db = cls.tmp_dir / "beta_hashes.json"

        digest = hash_beta_code(TEST_BETA_CODE, salt=DEFAULT_SALT)
        cls.hash_db.write_text(
            json.dumps(
                {
                    "schema": "gpurouter.beta_hashes.v1",
                    "salt": DEFAULT_SALT,
                    "tier": "beta_pro",
                    "max_layers": 16,
                    "expires_utc": "2099-12-31T23:59:59Z",
                    "count": 1,
                    "sha256_hashes": [digest],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        cls._saved_env = {
            "GPUROUTER_BETA_CODE": os.environ.pop("GPUROUTER_BETA_CODE", None),
            "GPUROUTER_REQUIRE_BETA_CODE": os.environ.pop("GPUROUTER_REQUIRE_BETA_CODE", None),
            "GPUROUTER_BACKEND": os.environ.get("GPUROUTER_BACKEND"),
        }
        os.environ["GPUROUTER_BACKEND"] = "cpu"
        # Ensure the gate is OFF by default for this fixture regardless of any
        # leftover environment from the developer's shell.
        os.environ.pop("GPUROUTER_REQUIRE_BETA_CODE", None)

        cls.server = WorkbenchServer(
            ("127.0.0.1", 0),
            WorkbenchRequestHandler,
            hash_db=cls.hash_db,
            jobs_dir=cls.jobs_dir,
            key_file=cls.key_file,
            force_cpu=True,
        )
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls._thread = threading.Thread(target=cls.server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        cls._thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls._thread.join(timeout=10.0)
        for key, value in cls._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    # -- HTTP helpers ------------------------------------------------------

    def _request(
        self,
        path: str,
        data: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        method: Optional[str] = None,
        timeout: float = 120.0,
    ) -> Tuple[int, bytes, Dict[str, str]]:
        """Issue one HTTP request; HTTP error statuses are returned, not raised."""
        url = path if path.startswith("http") else f"{self.base_url}{path}"
        req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read(), dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), dict(exc.headers.items())

    def _get_json(self, path: str) -> Tuple[int, Dict[str, Any]]:
        """GET a JSON endpoint."""
        status, body, _ = self._request(path, method="GET")
        return status, json.loads(body.decode("utf-8")) if body else {}

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        """POST a JSON endpoint."""
        raw = json.dumps(payload).encode("utf-8")
        status, body, _ = self._request(
            path,
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return status, json.loads(body.decode("utf-8")) if body else {}

    def _poll_until_terminal(self, job_id: str, timeout_sec: float = ROUTE_TIMEOUT_SEC) -> Dict[str, Any]:
        """Poll `/api/status` at 1 Hz until the job reaches `done` or `error`."""
        deadline = time.time() + timeout_sec
        last: Dict[str, Any] = {}
        while time.time() < deadline:
            status, data = self._get_json(f"/api/status?job_id={job_id}")
            self.assertEqual(status, 200, f"status polling failed: {data}")
            last = data
            if data.get("state") in ("done", "error"):
                return data
            time.sleep(1.0)
        self.fail(f"job {job_id} did not finish within {timeout_sec}s; last status: {json.dumps(last, ensure_ascii=False)}")
        return last  # pragma: no cover - unreachable


class TestBetaGateAndWorkbench(UiServerTestBase):
    """Gate, activation, end-to-end routing, download hardening and upload limits."""

    job_id: str = ""

    # -- 1. gate -----------------------------------------------------------

    @staticmethod
    def _fake_board() -> Path:
        """A minimal in-tree dummy board file (never a real D-drive board)."""
        board = Path(tempfile.mkdtemp(prefix="gpurouter-gate-board-")) / "dummy.dsn"
        board.write_text("(pcb (net 0 N) )\n", encoding="utf-8")
        return board

    def _start_aux_server(self, subdir: str, **kwargs: Any) -> Tuple[WorkbenchServer, str]:
        """Start an auxiliary server on its own loopback port; auto-teardown."""
        server = WorkbenchServer(
            ("127.0.0.1", 0),
            WorkbenchRequestHandler,
            hash_db=self.hash_db,
            jobs_dir=self.tmp_dir / subdir,
            key_file=self.tmp_dir / f"{subdir}-license.key",
            force_cpu=True,
            **kwargs,
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), thread.join(timeout=5.0)))
        return server, f"http://127.0.0.1:{server.server_address[1]}"

    @staticmethod
    def _aux_post(base: str, path: str, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        req = urllib.request.Request(
            base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    @staticmethod
    def _aux_get_json(base: str, path: str) -> Dict[str, Any]:
        req = urllib.request.Request(base + path, method="GET")
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_01_gate_off_by_default_route_without_code_is_accepted(self) -> None:
        """Default (gate off): no code -> `/api/route` is accepted (not 403)."""
        self.assertFalse(self.key_file.exists(), "key file must not exist before activation")

        _, health = self._get_json("/api/health")
        self.assertFalse(health["beta_gate"], "默认 /api/health.beta_gate 必须为 false")

        board = self._fake_board()
        self.addCleanup(lambda: shutil.rmtree(board.parent, ignore_errors=True))
        server, base = self._start_aux_server("open-jobs")
        self.assertFalse(self._aux_get_json(base, "/api/health")["beta_gate"])

        # Nothing should actually route: stub the worker while checking the
        # HTTP-layer gate verdict (no GPU work, no D-drive board required).
        with mock.patch.object(ui_server_mod, "_run_routing_job", return_value=None):
            for label, payload in (
                ("未带内测码", {"board_path": str(board), "pitch_mil": 2.0, "max_iters": 2}),
                (
                    "带假内测码",
                    {"board_path": str(board), "beta_code": FAKE_BETA_CODE, "pitch_mil": 2.0, "max_iters": 2},
                ),
            ):
                status, data = self._aux_post(base, "/api/route", payload)
                self.assertEqual(status, 200, f"{label} 门禁关闭时必须被受理，实际 {status}: {data}")
                self.assertTrue(data.get("ok"), f"{label} 响应 ok 必须为 true")
                self.assertNotIn("内测码门禁拦截", data.get("message", ""))
                server.release_route_slot(data["job_id"])

    def test_01b_gate_on_via_env_blocks_route_without_code(self) -> None:
        """With GPUROUTER_REQUIRE_BETA_CODE=1: no code -> HTTP 403."""
        board = self._fake_board()
        self.addCleanup(lambda: shutil.rmtree(board.parent, ignore_errors=True))
        # Exercise the environment-variable switch: no CLI flag is passed.
        os.environ["GPUROUTER_REQUIRE_BETA_CODE"] = "1"
        self.addCleanup(lambda: os.environ.pop("GPUROUTER_REQUIRE_BETA_CODE", None))
        gated, base = self._start_aux_server("gated-jobs")

        self.assertTrue(self._aux_get_json(base, "/api/health")["beta_gate"],
                        "门禁打开时 /api/health.beta_gate 必须为 true")

        for label, payload in (
            ("未带内测码", {"board_path": str(board), "pitch_mil": 2.0, "max_iters": 2}),
            ("带假内测码", {"board_path": str(board), "beta_code": FAKE_BETA_CODE,
                       "pitch_mil": 2.0, "max_iters": 2}),
        ):
            status, data = self._aux_post(base, "/api/route", payload)
            self.assertEqual(status, 403, f"{label} 门禁打开时必须被拦截，实际 {status}: {data}")
            self.assertFalse(data.get("ok"))
            self.assertIn("内测码", data.get("message", ""))

        self.assertEqual(gated.jobs_started, 0, "被拦截的请求不得启动任何布线线程")
        self.assertIsNone(gated._active_job_id, "被拦截的请求不得占用布线槽位")

        # The CLI flag is the other explicit switch (equivalent to the env var).
        args = ui_server_mod.build_arg_parser().parse_args(["--require-beta-code"])
        self.assertTrue(args.require_beta_code)
        self.assertTrue(ui_server_mod.beta_gate_enabled(args.require_beta_code))

    # -- 2. activation + accepted route ------------------------------------

    def test_02_activate_persists_key_and_route_is_accepted(self) -> None:
        """Correct test code -> 200, key written, `/api/route` accepted."""
        # Activation stays available when the gate is off (default).
        _, health = self._get_json("/api/health")
        self.assertFalse(health["beta_gate"])
        status, data = self._post_json("/api/activate", {"code": TEST_BETA_CODE})
        self.assertEqual(status, 200, f"真码激活必须成功：{data}")
        self.assertTrue(data.get("ok"))
        self.assertEqual(data.get("tier"), "beta_pro")
        self.assertEqual(data.get("max_layers"), 16)
        self.assertTrue(data.get("hash_prefix"), "响应必须带 hash_prefix")
        self.assertTrue(self.key_file.is_file(), "激活后必须落盘授权 key 文件")
        self.assertIn(TEST_BETA_CODE.upper(), self.key_file.read_text(encoding="utf-8").upper())

        _, lic = self._get_json("/api/license")
        self.assertTrue(lic["activated"], "激活后 /api/license 必须为 activated=true")
        self.assertEqual(lic["max_layers"], 16)

        if not REAL_BOARD.is_file():
            # 激活与授权断言已全部通过；真实板端到端受理需要本机存在的测试板
REAL_BOARD = Path(os.environ.get("GPUROUTER_TEST_BOARD", "__missing_board__.json"))
            # GPUROUTER_TEST_BOARD 指定替代板）。缺板时在此跳过，不连锁失败。
            self.skipTest(f"缺少真实测试板 {REAL_BOARD}，无法受理真实板端到端任务")
        status, data = self._post_json(
            "/api/route",
            {"board_path": str(REAL_BOARD), "pitch_mil": 2.0, "max_iters": 6, "prefer_gpu": False},
        )
        self.assertEqual(status, 200, f"激活后布线必须被受理：{data}")
        self.assertTrue(data.get("ok"))
        self.assertRegex(data["job_id"], r"^[0-9a-f]{32}$")
        self.assertFalse(data["prefer_gpu"], "测试必须走 CPU 回退")
        TestBetaGateAndWorkbench.job_id = data["job_id"]

        _, health = self._get_json("/api/health")
        self.assertEqual(health["jobs_started"], 1, "受理后应恰好启动 1 个布线任务")

    # -- 3. status + download + 0-DRC --------------------------------------

    def test_03_status_done_and_ses_download_is_zero_drc(self) -> None:
        """Poll to `done`, download `.ses`, re-audit it with the exact referee."""
        job_id = TestBetaGateAndWorkbench.job_id
        if not job_id:
            # 依赖 test_02 受理的 job_id；只有当真实测试板确实不存在（test_02
            # 因此跳过、未跑端到端）时才连锁跳过，板在时 test_02 的失败保持失败。
            if not REAL_BOARD.is_file():
                self.skipTest(f"缺少真实测试板 {REAL_BOARD}，test_02 未受理任务，本用例依赖其 job_id")
            self.fail("test_02 未成功受理任务")

        final = self._poll_until_terminal(job_id)
        self.assertEqual(final["state"], "done", f"布线必须成功结束：{final.get('error')}")
        self.assertTrue(final["ses_url"], "done 状态必须给出 ses_url")
        self.assertTrue(final["report_url"], "done 状态必须给出 report_url")
        self.assertIsNotNone(final["drc"], "done 状态必须带 DRC 结果")
        self.assertEqual(final["drc"]["clearance_error"], 0, "Clearance Error 必须为 0")
        self.assertEqual(final["drc"]["dangling_copper"], 0, "Dangling Copper 必须为 0")
        self.assertEqual(final["drc"]["warnings"], 0, "SES 导入警告必须为 0")
        self.assertEqual(final["gpu"]["name"] != "", True, "必须返回 GPU/后端名称")

        # Download the .ses through the REST endpoint.
        status, body, headers = self._request(final["ses_url"], method="GET")
        self.assertEqual(status, 200)
        self.assertIn("attachment", headers.get("Content-Disposition", ""))
        self.assertGreater(len(body), 100, ".ses 内容为空")

        ses_file = self.tmp_dir / "downloaded.ses"
        ses_file.write_bytes(body)

        # Independent audit with the authoritative referee.
        board = create_default_bus().load_board(str(REAL_BOARD))
        result, warnings = load_ses(str(ses_file), board)
        report = check_board_drc(board, result, include_fixed=False)
        self.assertEqual(len(warnings), 0, f"ses_warnings 必须为 0，实际 {warnings[:5]}")
        self.assertEqual(report.counts.get("Clearance Error", 0), 0, f"Clearance Error != 0: {report.summary_dict()}")
        self.assertEqual(
            report.sub_counts.get("Dangling Copper", 0), 0, f"Dangling Copper != 0: {report.summary_dict()}"
        )

        # report.json must exist on disk next to the .ses.
        report_path = self.jobs_dir / job_id / "report.json"
        self.assertTrue(report_path.is_file(), "任务目录必须落 report.json")
        report_json = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn("drc", report_json)
        self.assertIn("telemetry", report_json)
        self.assertIn("post_smooth", report_json)
        self.assertTrue((self.jobs_dir / job_id / "route.log").is_file(), "任务目录必须落 route.log")

    # -- 4. real board -----------------------------------------------------

    def test_04_end_to_end_uses_the_real_36_pad_board(self) -> None:
        """The routed board must be the real `B7r.json` with 36 pads."""
        job_id = TestBetaGateAndWorkbench.job_id
        if not job_id:
            # 依赖 test_02 受理的 job_id；只有当真实测试板确实不存在（test_02
            # 因此跳过、未跑端到端）时才连锁跳过，板在时 test_02 的失败保持失败。
            if not REAL_BOARD.is_file():
                self.skipTest(f"缺少真实测试板 {REAL_BOARD}，test_02 未受理任务，本用例依赖其 job_id")
            self.fail("test_02 未成功受理任务")
        report_json = json.loads((self.jobs_dir / job_id / "report.json").read_text(encoding="utf-8"))
        board_summary = report_json["board"]
        self.assertEqual(board_summary.get("pads_total"), 36, f"测试板应为 36 焊盘：{board_summary}")
        self.assertGreater(report_json["ses"]["wires"], 0, "导出的 .ses 必须含走线")
        self.assertGreater(report_json["telemetry"]["routing"]["total_tasks"], 0)

    # -- 5. path traversal -------------------------------------------------

    def test_05_download_path_traversal_is_rejected(self) -> None:
        """Directory traversal attempts must be 400/404, never a file."""
        attacks = [
            "/api/download/..%2F..%2Fetc%2Fpasswd",
            "/api/download/..%2F..%2F..%2FWindows%2Fwin.ini",
            "/api/download/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
            "/api/download/../../etc/passwd",
            "/api/download/" + "0" * 32 + ".ses",
            "/api/download/not-a-job-id.ses",
            "/api/download/" + "a" * 31 + "..ses",
        ]
        for attack in attacks:
            status, _, _ = self._request(attack, method="GET")
            self.assertIn(status, (400, 404), f"目录穿越必须被拒（400/404），实际 {status}：{attack}")

    # -- 6. oversize upload ------------------------------------------------

    def test_06_oversized_upload_returns_413(self) -> None:
        """A 65 MiB upload must be refused with HTTP 413."""
        payload = b"\0" * OVERSIZE_BYTES
        body, content_type = _multipart("file", "huge.json", payload)
        status, raw, _ = self._request(
            "/api/upload",
            data=body,
            headers={"Content-Type": content_type},
            method="POST",
            timeout=300.0,
        )
        self.assertEqual(status, 413, f"超大文件必须返回 413，实际 {status}: {raw[:200]!r}")
        del body, payload

    # -- extra hardening ---------------------------------------------------

    def test_07_workbench_page_has_no_embedded_hash_database(self) -> None:
        """The HTML must ship no hash DB / salt and must talk to the REST API."""
        status, body, _ = self._request("/", method="GET")
        self.assertEqual(status, 200)
        html = body.decode("utf-8")
        self.assertIn("/api/activate", html)
        self.assertIn("/api/route", html)
        self.assertIn("/api/status", html)
        self.assertNotIn("sha256_hashes", html, "前端不得内嵌哈希库")
        self.assertNotIn(DEFAULT_SALT, html, "前端不得内嵌 salt")

    def test_08_small_upload_round_trip(self) -> None:
        """A legal upload is stored and its id is accepted by `/api/route`."""
        body, content_type = _multipart("file", "..\\..\\evil name.json", b'{"hello": 1}')
        status, raw, _ = self._request(
            "/api/upload", data=body, headers={"Content-Type": content_type}, method="POST"
        )
        self.assertEqual(status, 200, raw[:200])
        data = json.loads(raw.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertNotIn("..", data["filename"])
        self.assertNotIn("\\", data["filename"])
        self.assertNotIn("/", data["filename"])
        stored = Path(data["path"])
        self.assertTrue(stored.is_file())
        self.assertEqual(stored.read_bytes(), b'{"hello": 1}')

    def test_09_unknown_paths_and_bad_job_ids(self) -> None:
        """Unknown routes / malformed job ids must not leak a 500."""
        status, _, _ = self._request("/api/nope", method="GET")
        self.assertEqual(status, 404)
        status, _, _ = self._request("/api/status?job_id=zzz", method="GET")
        self.assertEqual(status, 400)
        status, _, _ = self._request("/api/status?job_id=" + "0" * 32, method="GET")
        self.assertEqual(status, 404)


class TestDrcPayloadGuard(unittest.TestCase):
    """Pure unit tests of `_drc_payload` (no server / real board needed)."""

    def _report(self, **fields):
        from gpurouter.core.ir import DRCReport
        base = dict(passed=True, total=0, counts={}, sub_counts={})
        base.update(fields)
        return DRCReport(**base)

    def test_projected_report_is_unavailable(self) -> None:
        from gpurouter.engine._drc_local import PROJECTED_MARKER, UNAVAILABLE_MARKER
        from gpurouter.ui_server import _drc_payload

        report = self._report()
        setattr(report, PROJECTED_MARKER, {"mode": "clearance_only"})
        payload = _drc_payload(report)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["status"], UNAVAILABLE_MARKER)
        self.assertFalse(payload["available"])
        self.assertNotIn("clearance_error", payload)

    def test_unmarked_artificial_zero_telemetry_is_unavailable(self) -> None:
        """No marker but `drc_local_mode` telemetry => never a fake red line."""
        from gpurouter.engine._drc_local import TELEMETRY_KEY, UNAVAILABLE_MARKER
        from gpurouter.ui_server import _drc_payload

        for mode in ("clearance_only", "connectivity_only", "roi_clearance_only"):
            report = self._report()
            report.telemetry = {TELEMETRY_KEY: mode}
            payload = _drc_payload(report)
            self.assertIsNotNone(payload)
            self.assertEqual(payload["status"], UNAVAILABLE_MARKER, mode)
            self.assertFalse(payload["available"], mode)
            self.assertIn(mode, payload["reason"])
            self.assertNotIn("clearance_error", payload)
            self.assertEqual(payload["counts"], {})
            self.assertEqual(payload["sub_counts"], {})

    def test_unmarked_non_projection_telemetry_stays_publishable(self) -> None:
        """Real-board telemetry keys must not be mistaken for projection traces."""
        from gpurouter.engine._drc_local import UNAVAILABLE_MARKER
        from gpurouter.ui_server import _drc_payload

        report = self._report(counts={"Clearance Error": 0})
        report.telemetry = {"drc_local_mode": "whole_board", "routing": {"total_tasks": 1}}
        payload = _drc_payload(report)
        self.assertIsNotNone(payload)
        self.assertNotIn("status", payload)
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["clearance_error"], 0)

    def test_none_report_returns_none(self) -> None:
        from gpurouter.ui_server import _drc_payload
        self.assertIsNone(_drc_payload(None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
