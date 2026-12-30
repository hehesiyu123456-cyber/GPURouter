"""v2.2 Wave 3 routing controls: via-cost dial, power/signal auto-widen split,
pkgB prestage time budget, ignore-pour-connectivity.

Pure CPU, seconds: the engine-level tests stub the pathfinder call (capturing
the kwargs the pipeline hands over), the width tests drive ``apply_ipc_widths``
directly on a synthetic board, the prestage-deadline test rides the NumPy CPU
twin (same pattern as ``tests/test_pkgB_wiring_fields_20261222.py``), and the
HTTP tests use the real stdlib server on a loopback port with the routing
worker stubbed out (no board is ever routed).
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple
from unittest import mock

import pytest
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gpurouter.ui_server as ui_server_mod  # noqa: E402
from gpurouter.core.constraints import ConstraintsSet  # noqa: E402
from gpurouter.core.ir import BoardIR, GlobalDesignRules, Pad, build_standard_stackup  # noqa: E402
from gpurouter.core.license_guard import DevUnrestrictedPolicy  # noqa: E402
from gpurouter.core.plugin_bus import PluginBus  # noqa: E402
from gpurouter.engine import pathfinder as pf  # noqa: E402
from gpurouter.engine import pipeline as pipeline_mod  # noqa: E402
from gpurouter.engine.fanout import plan_board_fanout  # noqa: E402
from gpurouter.engine.plane_aware import PlaneAccessReport, plan_plane_access  # noqa: E402
from gpurouter.engine.pipeline import EngineConfig, RoutingEngine  # noqa: E402
from gpurouter.gpu.context import ComputeContext  # noqa: E402
from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer  # noqa: E402

ENV_PRESTAGE_DL = "GPUROUTER_V22_PRESTAGE_DEADLINE"
ENV_TIME_BUDGET = "GPUROUTER_HR_TIME_BUDGET_SEC"
PKG_B_SWITCHES = ("GPUROUTER_HR_ORDER", "GPUROUTER_HR_DIFF", "GPUROUTER_HR_BUNDLE")


# ---------------------------------------------------------------------------
# Synthetic boards
# ---------------------------------------------------------------------------

def _rules() -> GlobalDesignRules:
    return GlobalDesignRules(
        clearance_pad_track=4.0, clearance_track_track=4.0, clearance_via_track=4.0,
        clearance_via_via=4.0, clearance_hole_track=7.0, clearance_hole_hole=12.0,
        clearance_keepout=8.0, clearance_copper_edge=10.0, track_width_default=10.0,
        track_width_min=5.0, power_width_default=20.0, via_diameter_default=12.0,
        via_drill_default=6.0,
    )


def _width_board() -> BoardIR:
    """VCC_5V / GND (power-like) + SIG_A / SIG_B (signal), two pads each."""
    b = BoardIR(name="v22_wave3_widths", outline=box(0.0, 0.0, 300.0, 200.0),
                layers=build_standard_stackup(4), rules=_rules())
    pads = (
        ("VCC_5V", 20.0, 20.0), ("VCC_5V", 280.0, 20.0),
        ("GND", 20.0, 60.0), ("GND", 280.0, 60.0),
        ("SIG_A", 20.0, 100.0), ("SIG_A", 280.0, 100.0),
        ("SIG_B", 20.0, 140.0), ("SIG_B", 280.0, 140.0),
    )
    for pid, (net, x, y) in enumerate(pads):
        geom = box(x - 9.0, y - 9.0, x + 9.0, y + 9.0)
        b.pads.append(Pad(pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid),
                          net=net, x=x, y=y, layers=(0,), shape_geom=geom))
        b.nets.setdefault(net, []).append(pid)
    return b


def _route_board() -> BoardIR:
    """A diff pair (DP/DN, so the pkgB prestage has work) + one plain net."""
    b = BoardIR(name="v22_wave3_route", outline=box(0.0, 0.0, 300.0, 160.0),
                layers=build_standard_stackup(4), rules=_rules())
    pads = (("DP", 60.0, 40.0), ("DP", 240.0, 40.0),
            ("DN", 60.0, 60.0), ("DN", 240.0, 60.0),
            ("SIG_A", 60.0, 120.0), ("SIG_A", 240.0, 120.0))
    for pid, (net, x, y) in enumerate(pads):
        geom = box(x - 9.0, y - 9.0, x + 9.0, y + 9.0)
        b.pads.append(Pad(pad_id=pid, ref=f"U1.{pid}", component="U1", pin_number=str(pid),
                          net=net, x=x, y=y, layers=(0,), shape_geom=geom))
        b.nets.setdefault(net, []).append(pid)
    return b


def _route_with_captured_pf(config: EngineConfig) -> Dict[str, Any]:
    """Run route_board with the pathfinder stubbed; return its captured kwargs."""
    board = _route_board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    engine = RoutingEngine(config=config, license_policy=DevUnrestrictedPolicy(),
                           plugin_bus=PluginBus())
    captured: Dict[str, Any] = {}

    def fake_pf(**kwargs):
        captured.update(kwargs)
        return [], [], [], {}

    with mock.patch.object(pipeline_mod, "run_pathfinder_routing", side_effect=fake_pf), \
            mock.patch.object(pipeline_mod, "check_board_drc", return_value={"ok": True}), \
            mock.patch.object(pipeline_mod, "audit_si", return_value={}):
        engine.route_board(board, cs)
    return captured


# ---------------------------------------------------------------------------
# 1. via_cost_scale
# ---------------------------------------------------------------------------

def test_engine_config_defaults_equal_v21() -> None:
    cfg = EngineConfig()
    assert cfg.via_cost_scale == 1.0
    assert cfg.auto_widen_power is None
    assert cfg.auto_widen_signal is None
    assert cfg.ignore_pour_connectivity is False


def test_default_via_cost_reaches_pathfinder_bit_identical() -> None:
    kwargs = _route_with_captured_pf(EngineConfig(via_cost=38.0, prefer_gpu=False))
    assert isinstance(kwargs["via_cost"], float)
    assert math.isfinite(kwargs["via_cost"])
    assert kwargs["via_cost"] == 38.0  # 38.0 * 1.0, bit-identical


@pytest.mark.parametrize("scale", [0.6, 2.2, 1.37, 5.0])
def test_via_cost_scale_values_reach_pathfinder(scale: float) -> None:
    kwargs = _route_with_captured_pf(
        EngineConfig(via_cost=38.0, via_cost_scale=scale, prefer_gpu=False))
    assert kwargs["via_cost"] == pytest.approx(38.0 * scale, rel=1e-12)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_via_cost_scale_must_be_positive(bad: float) -> None:
    with pytest.raises(ValueError):
        _route_with_captured_pf(EngineConfig(via_cost_scale=bad, prefer_gpu=False))


# ---------------------------------------------------------------------------
# 2. power / signal auto-widen split
# ---------------------------------------------------------------------------

def _widened(cs: ConstraintsSet, board: BoardIR, **kw) -> Tuple[ConstraintsSet, Dict[str, object]]:
    work = copy.deepcopy(cs)
    report = work.apply_ipc_widths(board, **kw)
    return work, report


def _base_width_state() -> Tuple[BoardIR, ConstraintsSet]:
    board = _width_board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    return board, cs


def test_width_split_both_none_matches_no_kwargs() -> None:
    board, cs = _base_width_state()
    legacy, legacy_rep = _widened(cs, board)
    split, split_rep = _widened(cs, board, auto_widen_power=None, auto_widen_signal=None)
    assert legacy.net_width_mil == split.net_width_mil
    assert legacy_rep == split_rep
    for name, nc in legacy.per_net.items():
        assert nc.target_width_mil == split.per_net[name].target_width_mil


def _role_map(cs: ConstraintsSet) -> Dict[str, str]:
    return {n: ncs.role for n, ncs in cs.per_net.items()}


def test_width_split_off_power_keeps_signals() -> None:
    board, cs = _base_width_state()
    assert cs.per_net["VCC_5V"].role == "power"
    assert cs.per_net["GND"].role == "ground"
    work, rep = _widened(cs, board, auto_widen_power=False, auto_widen_signal=True)
    assert rep["auto_widen_power"] is False and rep["auto_widen_signal"] is True
    assert rep["role_skipped_nets"] >= 2
    assert "VCC_5V" not in work.net_width_mil
    assert "GND" not in work.net_width_mil
    assert work.per_net["VCC_5V"].target_width_mil == cs.per_net["VCC_5V"].target_width_mil
    assert "SIG_A" in work.net_width_mil and "SIG_B" in work.net_width_mil


def test_width_split_off_signal_keeps_power() -> None:
    board, cs = _base_width_state()
    work, rep = _widened(cs, board, auto_widen_power=True, auto_widen_signal=False)
    assert "VCC_5V" in work.net_width_mil and "GND" in work.net_width_mil
    assert "SIG_A" not in work.net_width_mil and "SIG_B" not in work.net_width_mil
    assert work.per_net["SIG_A"].target_width_mil == cs.per_net["SIG_A"].target_width_mil


def test_width_split_both_off_widens_nothing_by_rule() -> None:
    board, cs = _base_width_state()
    work, rep = _widened(cs, board, auto_widen_power=False, auto_widen_signal=False)
    assert work.net_width_mil == {}
    assert "SIG_A" not in work.net_width_mil and "VCC_5V" not in work.net_width_mil


def test_width_split_never_filters_explicit_per_net_widths() -> None:
    board, cs = _base_width_state()
    work, _rep = _widened(cs, board, auto_widen_power=False, auto_widen_signal=False,
                          per_net_widths_mil={"VCC_5V": 25.0, "SIG_A": 12.0})
    # explicit customer instructions are not "auto widening"
    assert work.net_width_mil.get("VCC_5V") == 25.0
    assert work.net_width_mil.get("SIG_A") == 12.0


# ---------------------------------------------------------------------------
# 3. prestage time budget (GPUROUTER_V22_PRESTAGE_DEADLINE)
# ---------------------------------------------------------------------------

def test_prestage_deadline_helper_off_is_none(monkeypatch) -> None:
    monkeypatch.delenv(ENV_PRESTAGE_DL, raising=False)
    monkeypatch.delenv(ENV_TIME_BUDGET, raising=False)
    assert pf._v22_prestage_deadline_enabled() is False
    assert pf._v22_prestage_deadline(100.0) is None


def test_prestage_deadline_helper_budget_terms(monkeypatch) -> None:
    monkeypatch.setenv(ENV_PRESTAGE_DL, "1")
    monkeypatch.setenv(ENV_TIME_BUDGET, "10")
    assert pf._v22_prestage_deadline(100.0) == 110.0
    monkeypatch.setenv(ENV_TIME_BUDGET, "bogus")
    assert pf._v22_prestage_deadline(100.0) == 100.0 + 1200.0
    monkeypatch.setenv(ENV_TIME_BUDGET, "0")
    assert pf._v22_prestage_deadline(100.0) is None
    monkeypatch.setenv(ENV_PRESTAGE_DL, "on")
    monkeypatch.setenv(ENV_TIME_BUDGET, "10")
    assert pf._v22_prestage_deadline(100.0) is None      # only literal "1"


# CPU twin routing helpers (NumPy backend, no GPU) --------------------------

def _cpu_route(env: Dict[str, str]) -> Tuple[list, list, list, dict]:
    board = _route_board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    ctx = ComputeContext(prefer_gpu=False)
    x0, y0, _x1, _y1 = board.bounds
    fan = plan_board_fanout(board, cs, math.floor(x0), math.floor(y0), 2.0)
    rep = plan_plane_access(board, cs, fan)
    mp = pytest.MonkeyPatch()
    try:
        for key, value in env.items():
            mp.setenv(key, value)
        result = pf.run_pathfinder_routing(
            board=board, constraints=cs, fanout=fan, ctx=ctx,
            license_policy=DevUnrestrictedPolicy(), bus=PluginBus(),
            pitch_mil=2.0, via_cost=38.0, max_iters=1, strict_legalize=True,
            plane_pad_ids=rep.plane_pad_ids,
        )
    finally:
        mp.undo()
    return result


@pytest.fixture(autouse=True)
def _unset_pkgb(monkeypatch):
    for name in (ENV_PRESTAGE_DL, ENV_TIME_BUDGET) + PKG_B_SWITCHES:
        monkeypatch.delenv(name, raising=False)


def test_prestage_without_deadline_switch_is_untimed(monkeypatch) -> None:
    res = _cpu_route({"GPUROUTER_HR_DIFF": "1"})
    hr = res[3]["hr_route"]
    assert hr["prestage"]["order"] >= 1
    assert hr["prestage"]["routed"] >= 1
    assert "deadline_skipped" not in hr["prestage"]
    assert "deadline_hit" not in hr["prestage"]


def test_prestage_deadline_skips_new_tasks_after_budget(monkeypatch) -> None:
    res = _cpu_route({"GPUROUTER_HR_DIFF": "1", ENV_PRESTAGE_DL: "1",
                      ENV_TIME_BUDGET: "0.000001"})
    pre = res[3]["hr_route"]["prestage"]
    assert pre["order"] >= 1
    assert pre["routed"] == 0
    assert pre["deadline_skipped"] == pre["order"]
    assert pre["deadline_hit"] is True


# ---------------------------------------------------------------------------
# 4. ignore_pour_connectivity
# ---------------------------------------------------------------------------

def _route_with_fake_plane(ignore_pour: bool) -> Dict[str, Any]:
    board = _route_board()
    cs = ConstraintsSet.from_board_defaults(board)
    cs.compile_electrical(board)
    engine = RoutingEngine(
        config=EngineConfig(prefer_gpu=False, ignore_pour_connectivity=ignore_pour),
        license_policy=DevUnrestrictedPolicy(), plugin_bus=PluginBus())
    captured: Dict[str, Any] = {}

    def fake_pf(**kwargs):
        captured["pf"] = dict(kwargs)
        return [], [], [], {}

    def fake_si(*args, **kwargs):
        captured["si_plane"] = kwargs.get("plane_pad_ids")
        return {}

    fake_report = PlaneAccessReport(plane_nets=["GND"], plane_pad_ids={1, 2})
    with mock.patch.object(pipeline_mod, "plan_plane_access", return_value=fake_report), \
            mock.patch.object(pipeline_mod, "run_pathfinder_routing", side_effect=fake_pf), \
            mock.patch.object(pipeline_mod, "check_board_drc", return_value={"ok": True}), \
            mock.patch.object(pipeline_mod, "audit_si", side_effect=fake_si):
        engine.route_board(board, cs)
    return captured


def test_default_keeps_plane_pad_ids_object() -> None:
    captured = _route_with_fake_plane(ignore_pour=False)
    assert captured["pf"]["plane_pad_ids"] == {1, 2}
    assert captured["si_plane"] == {1, 2}


def test_ignore_pour_connectivity_drops_the_exemption() -> None:
    captured = _route_with_fake_plane(ignore_pour=True)
    assert captured["pf"]["plane_pad_ids"] == set()
    assert captured["si_plane"] == set()


# ---------------------------------------------------------------------------
# HTTP API + sidebar
# ---------------------------------------------------------------------------

class _ApiFixture:
    """One real WorkbenchServer on an ephemeral loopback port, worker stubbed."""

    def __init__(self) -> None:
        import shutil
        import tempfile
        import urllib.request
        self._tmp = Path(tempfile.mkdtemp(prefix="gpurouter-wave3-test-"))
        from gpurouter.core.beta_code_verifier import DEFAULT_SALT, hash_beta_code
        (self._tmp / "beta_hashes.json").write_text(json.dumps({
            "schema": "gpurouter.beta_hashes.v1", "salt": DEFAULT_SALT, "tier": "beta_pro",
            "max_layers": 16, "expires_utc": "2099-12-31T23:59:59Z", "count": 1,
            "sha256_hashes": [hash_beta_code("GPUR-TEST-TEST-TEST", salt=DEFAULT_SALT)],
        }), encoding="utf-8")
        self.jobs_dir = self._tmp / "jobs"
        self.server = WorkbenchServer(
            ("127.0.0.1", 0), WorkbenchRequestHandler,
            hash_db=self._tmp / "beta_hashes.json", jobs_dir=self.jobs_dir,
            key_file=self._tmp / "beta_license.key", force_cpu=True)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever,
                                        kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()
        self.board_file = self._tmp / "dummy.dsn"
        self.board_file.write_text("(pcb (net 0 N) )\n", encoding="utf-8")
        self._saved = {k: os.environ.pop(k, None)
                       for k in ("GPUROUTER_BETA_CODE", "GPUROUTER_REQUIRE_BETA_CODE",
                                 "GPUROUTER_BACKEND")}
        os.environ["GPUROUTER_BACKEND"] = "cpu"
        os.environ.pop("GPUROUTER_REQUIRE_BETA_CODE", None)
        self._job_lock = threading.Lock()
        self._job_event = threading.Event()
        self._jobs: list = []
        self._orig_worker = ui_server_mod._run_routing_job
        ui_server_mod._run_routing_job = self._fake_worker  # type: ignore[assignment]

    def _fake_worker(self, server, job) -> None:  # noqa: ANN001
        with self._job_lock:
            self._jobs.append(job)
        self._job_event.set()
        # mimic the real worker's tail so the single route slot is freed and
        # the next POST /api/route in the same test is not rejected with 409
        try:
            with job.lock:
                job.state = "done"
        except Exception:  # noqa: BLE001 - test stub only
            pass
        server.release_route_slot(job.job_id)

    def pop_job(self, timeout: float = 10.0):
        assert self._job_event.wait(timeout), "routing worker was never invoked"
        with self._job_lock:
            return self._jobs.pop(0)

    def post(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        import urllib.error
        import urllib.request
        req = urllib.request.Request(
            f"{self.base}/api/route", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def get(self, path: str) -> Tuple[int, Dict[str, Any]]:
        import urllib.request
        with urllib.request.urlopen(self.base + path, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def close(self) -> None:
        ui_server_mod._run_routing_job = self._orig_worker  # type: ignore[assignment]
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=10.0)
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)


_API: Optional[_ApiFixture] = None


@pytest.fixture()
def api():
    global _API
    if _API is None:
        _API = _ApiFixture()
    yield _API


def _payload(**extra: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {"board_path": str(_API.board_file)}
    base.update(extra)
    return base


def test_health_reports_wave3_capabilities(api) -> None:
    status, body = api.get("/api/health")
    assert status == 200
    caps = body["capabilities"]
    assert caps["via_presets"] is True
    assert caps["auto_widen_split"] is True
    assert caps["ignore_pour_connectivity"] is True


@pytest.mark.parametrize("preset,scale", [("low", 0.6), ("balanced", 1.0), ("minimal", 2.2)])
def test_api_via_presets_map_to_scales(api, preset: str, scale: float) -> None:
    status, body = api.post(_payload(via_preset=preset))
    assert status == 200, body
    job = api.pop_job()
    assert job.via_cost_scale == scale


def test_api_custom_via_cost_scale_passthrough(api) -> None:
    status, _body = api.post(_payload(via_cost_scale=1.37))
    assert status == 200
    assert api.pop_job().via_cost_scale == pytest.approx(1.37)


def test_api_numeric_scale_overrides_preset(api) -> None:
    status, _body = api.post(_payload(via_preset="low", via_cost_scale=2.5))
    assert status == 200
    assert api.pop_job().via_cost_scale == pytest.approx(2.5)


@pytest.mark.parametrize("bad", [{"via_preset": "turbo"}, {"via_cost_scale": 0.1},
                                 {"via_cost_scale": 6.0}, {"via_cost_scale": "abc"},
                                 {"auto_widen_power": "yes"}, {"ignore_pour_connectivity": 1}])
def test_api_invalid_wave3_fields_return_400(api, bad: Dict[str, Any]) -> None:
    status, body = api.post(_payload(**bad))
    assert status == 400, (bad, status, body)
    assert body.get("ok") is False


def test_api_wave3_fields_passthrough(api) -> None:
    status, _body = api.post(_payload(auto_widen_power=False, auto_widen_signal=True,
                                      ignore_pour_connectivity=True))
    assert status == 200
    job = api.pop_job()
    assert job.auto_widen_power is False
    assert job.auto_widen_signal is True
    assert job.ignore_pour_connectivity is True


def test_api_absent_wave3_fields_use_defaults(api) -> None:
    status, _body = api.post(_payload())
    assert status == 200
    job = api.pop_job()
    assert job.via_cost_scale == 1.0
    assert job.auto_widen_power is None
    assert job.auto_widen_signal is None
    assert job.ignore_pour_connectivity is False


def _input_tag(html: str, cid: str) -> str:
    """The <input ...> tag that carries ``id=cid``."""
    end = html.index('>', html.index(f'id="{cid}"')) + 1
    start = html.rindex('<input', 0, html.index(f'id="{cid}"'))
    return html[start:end]


def test_sidebar_has_wave3_controls() -> None:
    html = (ROOT / "gpurouter" / "web" / "sidebar.html").read_text(encoding="utf-8")
    # via-cost preset dropdown with the three named options, balanced default
    assert 'id="viaPresetSel"' in html
    assert '<option value="low">低代价</option>' in html
    assert '<option value="balanced" selected>均衡</option>' in html
    assert '<option value="minimal">最少过孔</option>' in html
    # ignore-pour checkbox, unchecked by default
    assert 'id="ignorePourChk"' in html
    assert "checked" not in _input_tag(html, "ignorePourChk")
    # auto-widen sub switches: both default-checked, not pre-disabled,
    # and positioned after the main adaptive-width switch
    main_pos = html.index('id="adaptiveWidthChk"')
    for cid in ("autoWidenPowerChk", "autoWidenSignalChk"):
        assert html.index(f'id="{cid}"') > main_pos
        assert "checked" in _input_tag(html, cid)
        assert "disabled" not in _input_tag(html, cid)
    # grey-out wiring + request wiring
    assert "updateAutoWidenSubs" in html
    assert "body.via_preset" in html
    assert "body.ignore_pour_connectivity" in html
    assert "body.auto_widen_power" in html
    assert "body.auto_widen_signal" in html
    # sub switches are only sent when the main switch is on
    assert "if (adaptiveWidth) {" in html
