"""Native Windows desktop shell for the GPURouter workbench (stage S5-1).

``pywebview`` is BSD-3-Clause licensed and uses the Edge WebView2 runtime that
ships with Windows 10/11, so the published ``.exe`` starts a real application
window (no address bar, no browser tabs). The HTTP surface is the exact same
loopback ``WorkbenchServer`` used by ``python -m gpurouter.ui_server``; there is
no second implementation of the beta gate.

If ``pywebview`` (or WebView2) is unavailable, the app degrades gracefully to
the system browser without losing any workbench functionality.

Usage::

    python -m gpurouter.desktop_app [--port 8765] [--board path/to/board.json]
"""
from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .core.beta_code_verifier import DEFAULT_HASH_FILE
from .ui_server import (
    HOST,
    WorkbenchServer,
    create_and_start_server,
    shutdown_server,
    wait_until_ready,
)

APP_TITLE = "GPURouter v1.0-Beta"
_STOP_EVENT = threading.Event()
_WINDOW: Optional[Any] = None


def _brand_icon_path() -> Optional[Path]:
    """Resolve the official multi-res brand .ico (source tree or installed app)."""
    candidates = [
        Path(__file__).resolve().parents[1] / "assets" / "brand" / "gpurouter.ico",
        Path(sys.executable).resolve().parent / "assets" / "brand" / "gpurouter.ico",
        Path(sys.executable).resolve().parent.parent / "assets" / "brand" / "gpurouter.ico",
    ]
    return next((p for p in candidates if p.is_file()), None)


def _set_app_user_model_id(app_id: str) -> None:
    """Give the process its own taskbar group so it does not inherit pythonw's icon."""
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - non-Windows / old shell32
        pass


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the ``python -m gpurouter.desktop_app`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="gpurouter.desktop_app",
        description="GPURouter v1.0-Beta 原生桌面工作台（仅监听 127.0.0.1）",
    )
    parser.add_argument("--port", type=int, default=8765, help="HTTP 端口；0 表示自动分配（默认 8765）")
    parser.add_argument("--board", default=None, help="启动时预载的板卡文件（.json / .dsn）")
    parser.add_argument("--hash-db", default=str(DEFAULT_HASH_FILE), help="内测码哈希库路径")
    parser.add_argument("--jobs-dir", default=None, help="任务输出目录")
    parser.add_argument("--key-file", default=None, help="激活码保存路径")
    parser.add_argument("--cpu", action="store_true", help="强制 CPU 回退")
    return parser


def _import_webview() -> Any:
    """Import pywebview lazily so tests can patch this seam."""
    return importlib.import_module("webview")


def _dialog_type(webview_mod: Any, save: bool) -> int:
    """Resolve a dialog constant across pywebview 4.x/6.x."""
    file_dialog = getattr(webview_mod, "FileDialog", None)
    if file_dialog is not None:
        return int(getattr(file_dialog, "SAVE" if save else "OPEN"))
    return int(webview_mod.SAVE_DIALOG if save else webview_mod.OPEN_DIALOG)


def _first_path(value: Any) -> str:
    """Normalise pywebview's dialog result (sequence or string) to one path."""
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else ""
    return str(value or "")


class DesktopApi:
    """JS-facing API exposed as ``window.pywebview.api`` inside the window."""

    def __init__(self, server: WorkbenchServer, stop_event: threading.Event) -> None:
        self._server = server
        self._stop = stop_event
        self._window: Optional[Any] = None
        self._webview: Optional[Any] = None

    def bind(self, window: Any, webview_mod: Any) -> None:
        """Attach the live window + webview module after window creation."""
        self._window = window
        self._webview = webview_mod

    def _call_js(self, expression: str) -> None:
        """Evaluate a small JS callback in the page, ignoring teardown races."""
        if self._window is None:
            return
        try:
            self._window.evaluate_js(expression)
        except Exception:
            pass

    def _open_dialog(self, save: bool, **kwargs: Any) -> str:
        """Show a native Windows file dialog; returns '' when cancelled."""
        if self._window is None or self._webview is None:
            return ""
        try:
            result = self._window.create_file_dialog(
                _dialog_type(self._webview, save), **kwargs
            )
        except Exception:
            return ""
        return _first_path(result)

    def open_board(self) -> Dict[str, Any]:
        """Native 'open board' dialog; writes the path into the page."""
        path = self._open_dialog(
            False,
            allow_multiple=False,
            file_types=("PCB 板卡 (*.json;*.dsn)", "JSON (*.json)", "DSN (*.dsn)", "所有文件 (*.*)"),
        )
        if not path:
            return {"ok": False, "message": "已取消选择板卡文件"}
        loaded = self._server.set_preloaded_board(path)
        self._call_js(f"window.gpurouterSetBoardPath({json.dumps(path)});")
        return {
            "ok": True,
            "path": path,
            "preloaded": bool(loaded),
            "message": "" if loaded else "文件已选择，但解析失败（请检查格式）",
        }

    def open_constraints(self) -> Dict[str, Any]:
        """Native 'open constraints' dialog; writes the path into the page."""
        path = self._open_dialog(
            False,
            allow_multiple=False,
            file_types=("约束表 (*.csv;*.json)", "CSV (*.csv)", "JSON (*.json)", "所有文件 (*.*)"),
        )
        if not path:
            return {"ok": False, "message": "已取消选择约束文件"}
        self._call_js(f"window.gpurouterSetConstraintsPath({json.dumps(path)});")
        return {"ok": True, "path": path}

    def save_ses(self, default_name: str = "routed.ses") -> Dict[str, Any]:
        """Native 'save .ses' dialog; copies the newest job's SES to the path."""
        job_id = self._server.last_job_id
        job = self._server.get_job(job_id) if job_id else None
        source: Optional[Path] = job.ses_path if job is not None else None
        if source is None or not source.is_file():
            return {"ok": False, "message": "当前没有可导出的 .ses，请先完成一次布线"}
        path = self._open_dialog(
            True,
            save_filename=str(default_name or "routed.ses"),
            file_types=("Specctra SES (*.ses)", "所有文件 (*.*)"),
        )
        if not path:
            return {"ok": False, "message": "已取消导出"}
        try:
            target = Path(path).expanduser()
            if target.suffix.lower() != ".ses":
                target = target.with_suffix(".ses")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(source), str(target))
        except OSError as exc:
            return {"ok": False, "message": f"导出失败：{exc}"}
        self._call_js(f"window.gpurouterSetSesPath({json.dumps(str(target))});")
        return {"ok": True, "path": str(target), "bytes": int(target.stat().st_size)}

    def set_title(self, board_name: str = "", license_text: str = "") -> Dict[str, Any]:
        """Update the native title bar from the page's status/licence state."""
        title = f"{APP_TITLE} — {board_name or '未加载板卡'} — {license_text or '未激活'}"
        if self._window is not None:
            try:
                self._window.set_title(title)
            except Exception:
                pass
        return {"ok": True, "title": title}

    def quit(self) -> Dict[str, Any]:
        """Request a graceful window close (stops HTTP + worker threads)."""
        self._stop.set()
        if self._window is not None:
            try:
                self._window.destroy()
            except Exception:
                pass
        return {"ok": True}


def _wait_forever(stop_event: threading.Event) -> int:
    """Block until interrupted or the stop event is set (browser fallback)."""
    try:
        while not stop_event.is_set():
            stop_event.wait(0.5)
    except KeyboardInterrupt:
        stop_event.set()
    return 0


def _run_native(webview_mod: Any, server: WorkbenchServer, url: str, args: argparse.Namespace) -> int:
    """Create the native WebView2 window and block in pywebview's event loop."""
    api = DesktopApi(server, _STOP_EVENT)
    try:
        window = webview_mod.create_window(
            f"{APP_TITLE} — 未加载板卡 — 未激活",
            url,
            js_api=api,
            width=1500,
            height=920,
            min_size=(1180, 720),
            resizable=True,
            confirm_close=False,
            background_color="#0b1020",
            text_select=True,
        )
    except Exception as exc:  # noqa: BLE001 - WebView2 missing etc.
        print(f"[desktop_app] 原生窗口创建失败（{exc}），降级为系统浏览器：{url}", flush=True)
        webbrowser.open(url)
        return _wait_forever(_STOP_EVENT)

    if window is None:
        print(f"[desktop_app] 原生窗口不可用，降级为系统浏览器：{url}", flush=True)
        webbrowser.open(url)
        return _wait_forever(_STOP_EVENT)

    global _WINDOW
    _WINDOW = window
    api.bind(window, webview_mod)

    def _on_closing() -> None:
        _STOP_EVENT.set()
        shutdown_server(server, join_timeout=3.0)

    try:
        window.events.closing += _on_closing
    except Exception:
        pass

    try:
        # pywebview takes the window icon at start(); without it Windows shows
        # the generic pythonw icon in the taskbar.
        _icon = _brand_icon_path()
        try:
            webview_mod.start(debug=False, http_server=False,
                              icon=str(_icon) if _icon else None)
        except TypeError:  # older pywebview without the `icon` keyword
            webview_mod.start(debug=False, http_server=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[desktop_app] WebView2 启动失败（{exc}），降级为系统浏览器：{url}", flush=True)
        webbrowser.open(url)
        return _wait_forever(_STOP_EVENT)
    finally:
        _STOP_EVENT.set()
        shutdown_server(server, join_timeout=3.0)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Start the loopback server, then open the native window (or browser)."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    _STOP_EVENT.clear()
    _set_app_user_model_id("GPURouter.Desktop")
    from .gpu_gate import apply_jit_environment

    apply_jit_environment()

    jobs_dir = Path(args.jobs_dir).expanduser() if args.jobs_dir else None
    server, url, _thread = create_and_start_server(
        port=int(args.port),
        hash_db=Path(args.hash_db).expanduser(),
        jobs_dir=jobs_dir,
        key_file=Path(args.key_file).expanduser() if args.key_file else None,
        force_cpu=bool(args.cpu),
        board=args.board,
    )
    print(f"[desktop_app] 本地服务已就绪：{url}", flush=True)

    try:
        if not wait_until_ready(url, timeout_sec=10.0):
            print("[desktop_app] 本地服务启动超时，已退出。", flush=True)
            return 1

        try:
            webview_mod = _import_webview()
        except Exception as exc:  # noqa: BLE001 - ImportError / broken install
            print(
                f"[desktop_app] pywebview 不可用（{type(exc).__name__}: {exc}），"
                f"已降级为系统浏览器：{url}",
                flush=True,
            )
            webbrowser.open(url)
            return _wait_forever(_STOP_EVENT)

        return _run_native(webview_mod, server, url, args)
    finally:
        _STOP_EVENT.set()
        shutdown_server(server, join_timeout=3.0)


if __name__ == "__main__":
    sys.exit(main())
