"""Unit tests for v2.1 EasyEDA Pro `.eext` canvas bottleneck-locator bridge."""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO) != sys.path[0]:
    sys.path.insert(0, str(REPO))


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_probe_locate_offline_and_online_roundtrip(tmp_path: Path) -> None:
    from gpurouter.ui_server import WorkbenchRequestHandler, WorkbenchServer

    server = WorkbenchServer(
        ("127.0.0.1", 0),
        WorkbenchRequestHandler,
        hash_db=REPO / "gpurouter" / "core" / "beta_hashes.json",
        jobs_dir=tmp_path / "jobs",
        key_file=tmp_path / "test.key",
    )
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    sample_payload = {
        "x0_mil": 500.0,
        "y0_mil": 700.0,
        "x1_mil": 740.0,
        "y1_mil": 940.0,
        "label": "U20 与 C79 之间通道拥堵",
        "components": ["U20", "C79"],
    }

    try:
        # 1. Offline: returns HTTP 200 with graceful fallback & formatted coord text.
        offline = _http_json(base + "/api/probe/locate", sample_payload)
        assert offline["ok"] is True
        assert offline["connected"] is False
        assert offline["dispatched"] is False
        assert "U20 / C79" in offline["coord_text"]
        assert "(620, 820) mil" in offline["coord_text"]
        assert "未连接嘉立创" in offline["message"]

        # Offline clear also stays graceful HTTP 200.
        clr_off = _http_json(base + "/api/probe/clear", {})
        assert clr_off["ok"] is True
        assert clr_off["connected"] is False
        assert clr_off["dispatched"] is False

        # 2. Connected plugin bridge: heartbeat marks extension live.
        hb = _http_json(base + "/api/plugin/heartbeat", {
            "project": "demo_v21",
            "project_uuid": "uuid-v21",
            "document_type": "pcb",
            "version": "2.1.0-beta",
        })
        assert hb["ok"] is True

        # Dispatch locate_bottleneck via HTTP and simulate plugin polling + reply.
        box: Dict[str, Any] = {}

        def _do_locate() -> None:
            box.update(_http_json(base + "/api/probe/locate", sample_payload))

        t_loc = threading.Thread(target=_do_locate, daemon=True)
        t_loc.start()

        cmds = []
        for _ in range(40):
            poll = _http_json(base + "/api/plugin/heartbeat", {
                "project": "demo_v21",
                "project_uuid": "uuid-v21",
                "document_type": "pcb",
                "version": "2.1.0-beta",
            })
            if poll.get("commands"):
                cmds = poll["commands"]
                break
            threading.Event().wait(0.05)

        assert len(cmds) == 1
        cmd = cmds[0]
        assert cmd["cmd"] == "locate_bottleneck"
        assert cmd["params"]["components"] == ["U20", "C79"]
        assert cmd["params"]["center_mil"] == [620.0, 820.0]

        rep = _http_json(base + "/api/plugin/reply", {
            "req_id": cmd["req_id"],
            "ok": True,
            "located": True,
            "zoomed": True,
            "selected_count": 2,
            "selected_components": ["U20", "C79"],
            "message": "GPURouter 堵点定位: U20 / C79 (620, 820) mil",
        })
        assert rep["ok"] is True and rep["matched"] is True
        t_loc.join(timeout=8)

        assert box["ok"] is True
        assert box["connected"] is True
        assert box["dispatched"] is True
        assert "已发送至嘉立创画布定位" in box["message"]
        assert box["bridge"]["selected_count"] == 2

        # 3. Clear bottlenecks roundtrip.
        clr_box: Dict[str, Any] = {}

        def _do_clear() -> None:
            clr_box.update(_http_json(base + "/api/probe/clear", {}))

        t_clr = threading.Thread(target=_do_clear, daemon=True)
        t_clr.start()

        cmds2 = []
        for _ in range(40):
            poll = _http_json(base + "/api/plugin/heartbeat", {
                "project": "demo_v21",
                "project_uuid": "uuid-v21",
                "document_type": "pcb",
                "version": "2.1.0-beta",
            })
            if poll.get("commands"):
                cmds2 = poll["commands"]
                break
            threading.Event().wait(0.05)

        assert len(cmds2) == 1 and cmds2[0]["cmd"] == "clear_bottlenecks"
        _http_json(base + "/api/plugin/reply", {
            "req_id": cmds2[0]["req_id"],
            "ok": True,
            "cleared": True,
        })
        t_clr.join(timeout=8)
        assert clr_box["ok"] is True and clr_box["dispatched"] is True
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_eext_and_sidebar_wire_locate_bottleneck() -> None:
    sidebar_bytes = (REPO / "gpurouter" / "web" / "sidebar.html").read_bytes()
    assert b"\r\n" not in sidebar_bytes, "sidebar.html must remain LF-only"
    sidebar = sidebar_bytes.decode("utf-8")
    assert "画布定位" in sidebar
    assert "/api/probe/locate" in sidebar
    assert "已发送至嘉立创画布定位" in sidebar
    assert "未连接嘉立创，已复制坐标" in sidebar

    eext = REPO / "extension" / "lceda-plugin" / "dist" / "gpurouter-lceda-plugin.eext"
    with zipfile.ZipFile(eext) as zf:
        assert zf.testzip() is None
        manifest = json.loads(zf.read("extension.json").decode("utf-8"))
        assert manifest["version"] == "2.1.0-beta"
        assert manifest["repository"]["url"] == "https://github.com/hehesiyu123456-cyber/GPURouter"
        js = zf.read("dist/index.js").decode("utf-8")
        assert 'locate_bottleneck' in js
        assert 'clear_bottlenecks' in js
        assert 'zoomToRegion' in js
        assert 'doSelectPrimitives' in js
        assert 'GPURouter 堵点定位:' in js
        assert '127.0.0.1:8765' in js
        for forbidden in ("\u7130\u5149\u621f", "Flame" + " " + "Halberd", "flame" + "halberd"):
            assert forbidden.lower() not in js.lower()
            assert forbidden.lower() not in json.dumps(manifest, ensure_ascii=False).lower()
