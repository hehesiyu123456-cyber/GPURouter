"""Right-edge docked 340 px sidebar for the GPURouter workbench (S6-1).

This is a *thin* pywebview shell around ``gpurouter/web/sidebar.html``. All
routing / telemetry / LCEDA logic stays in the loopback ``WorkbenchServer`` --
this module only owns window geometry, the collapse/expand tab and the topmost
toggle. If pywebview or WebView2 is unavailable it degrades to the system
browser without losing any workbench functionality.

Usage::

    python -m gpurouter.sidebar_app [--port 8766] [--smoke-seconds 8]

SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from .io.lceda_bridge import quiet_windows_error_mode
from .ui_server import (
    WorkbenchServer,
    create_and_start_server,
    shutdown_server,
    wait_until_ready,
)

APP_TITLE = "GPURouter 布线栏"
SIDEBAR_WIDTH = 340
TAB_WIDTH = 28
TAB_HEIGHT = 120
#: Neutral page background per Windows app theme (matches `sidebar.html`).
LIGHT_BACKGROUND_COLOR = "#F3F3F3"
DARK_BACKGROUND_COLOR = "#202020"
#: Registry value that tells us which theme WinUI apps currently use.
_THEME_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"


def _windows_app_background_color() -> str:
    """Return the neutral page background for the current Windows app theme.

    Read-only lookup of ``AppsUseLightTheme`` under ``HKCU\\...\\Personalize``;
    anything failing (non-Windows, missing key, access policy) degrades to the
    light colour, which is also the page's own default.
    """
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _THEME_REG_PATH) as key:
            value, _kind = winreg.QueryValueEx(key, "AppsUseLightTheme")
            if int(value) == 0:
                return DARK_BACKGROUND_COLOR
    except Exception:  # noqa: BLE001 - non-Windows / registry unavailable
        pass
    return LIGHT_BACKGROUND_COLOR


#: Window background actually used at start-up (read once, read-only).
BACKGROUND_COLOR = _windows_app_background_color()
# Evidence log is configurable (``GPUROUTER_SIDEBAR_LAYOUT_LOG`` wins, else the
# repo-relative ``benchmarks/out`` default).  There is no hard-coded absolute
# path; the write stays best-effort so a missing directory never breaks the
# sidebar shell.
LAYOUT_LOG = Path(
    os.environ.get("GPUROUTER_SIDEBAR_LAYOUT_LOG", "").strip()
    or str(Path(__file__).resolve().parents[1] / "benchmarks" / "out"
           / "s6_sidebar_layout.json")
).expanduser()
_STOP_EVENT = threading.Event()
_SPI_GETWORKAREA = 0x0030
_MONITOR_DEFAULTTONEAREST = 0x00000002
_MONITOR_DEFAULTTOPRIMARY = 0x00000001


def _enable_per_monitor_dpi_awareness() -> None:
    """Declare per-monitor DPI awareness so rcWork coordinates are physical px.

    Windows 11 Task Manager / Settings use this mode; without it the process is
    bitmap-scaled and a 340 px window lands 40-80 px past the work area at
    125% / 150%.  Best-effort: older systems keep the legacy SystemParametersInfo
    fallback in ``_work_area``.
    """
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE
    except Exception:  # noqa: BLE001 - Win7 / no shcore
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass


_enable_per_monitor_dpi_awareness()

TAB_HTML = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<style>
 html,body{margin:0;padding:0;width:28px;height:120px;overflow:hidden;
   background:#F3F3F3;color:#1B1B1B;font-family:'Microsoft YaHei',sans-serif;
   --fg:#111111;--dim:#C8C8C8}
 body{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;
   cursor:pointer;border:1px solid #D1D1D1;border-right:0;border-radius:4px 0 0 4px;box-sizing:border-box}
 body:hover{background:#E9E9E9;border-color:#0067C0}
 span{writing-mode:vertical-rl;font-size:11px;letter-spacing:2px;color:#5E5E5E}
 @media (prefers-color-scheme:dark){
   html,body{background:#202020;color:#F2F2F2;--fg:#F2F2F2;--dim:#555555}
   body{border-color:#4A4A4A}
   body:hover{background:#2D2D2D;border-color:#4CC2FF}
   span{color:#B4B4B4}
 }
</style></head><body title="点击展开 GPURouter 侧边栏">
<svg width="18" height="18" viewBox="0 0 9 9" aria-hidden="true"><g fill="var(--dim)"><circle cx="1.5" cy="1.5" r="0.25"/><circle cx="2.5" cy="1.5" r="0.25"/><circle cx="3.5" cy="1.5" r="0.25"/><circle cx="4.5" cy="1.5" r="0.25"/><circle cx="6.5" cy="1.5" r="0.25"/><circle cx="7.5" cy="1.5" r="0.25"/><circle cx="1.5" cy="2.5" r="0.25"/><circle cx="2.5" cy="2.5" r="0.25"/><circle cx="3.5" cy="2.5" r="0.25"/><circle cx="4.5" cy="2.5" r="0.25"/><circle cx="6.5" cy="2.5" r="0.25"/><circle cx="7.5" cy="2.5" r="0.25"/><circle cx="1.5" cy="3.5" r="0.25"/><circle cx="2.5" cy="3.5" r="0.25"/><circle cx="3.5" cy="3.5" r="0.25"/><circle cx="4.5" cy="3.5" r="0.25"/><circle cx="6.5" cy="3.5" r="0.25"/><circle cx="7.5" cy="3.5" r="0.25"/><circle cx="1.5" cy="5.5" r="0.25"/><circle cx="2.5" cy="5.5" r="0.25"/><circle cx="3.5" cy="5.5" r="0.25"/><circle cx="6.5" cy="5.5" r="0.25"/><circle cx="7.5" cy="5.5" r="0.25"/><circle cx="1.5" cy="6.5" r="0.25"/><circle cx="2.5" cy="6.5" r="0.25"/><circle cx="3.5" cy="6.5" r="0.25"/><circle cx="6.5" cy="6.5" r="0.25"/><circle cx="7.5" cy="6.5" r="0.25"/><circle cx="1.5" cy="7.5" r="0.25"/><circle cx="2.5" cy="7.5" r="0.25"/><circle cx="3.5" cy="7.5" r="0.25"/><circle cx="4.5" cy="7.5" r="0.25"/><circle cx="6.5" cy="7.5" r="0.25"/><circle cx="7.5" cy="7.5" r="0.25"/></g><g fill="var(--fg)"><circle cx="5.5" cy="1.5" r="0.39"/><circle cx="5.5" cy="2.5" r="0.39"/><circle cx="5.5" cy="3.5" r="0.39"/><circle cx="1.5" cy="4.5" r="0.39"/><circle cx="2.5" cy="4.5" r="0.39"/><circle cx="3.5" cy="4.5" r="0.39"/><circle cx="4.5" cy="4.5" r="0.39"/><circle cx="5.5" cy="4.5" r="0.39"/><circle cx="6.5" cy="4.5" r="0.39"/><circle cx="7.5" cy="4.5" r="0.39"/><circle cx="4.5" cy="5.5" r="0.39"/><circle cx="5.5" cy="5.5" r="0.39"/><circle cx="4.5" cy="6.5" r="0.39"/><circle cx="5.5" cy="6.5" r="0.39"/><circle cx="5.5" cy="7.5" r="0.39"/></g></svg>
<span>« 展开</span>
<script>
 document.body.addEventListener('click',function(){
   if(window.pywebview&&window.pywebview.api&&window.pywebview.api.expand){
     window.pywebview.api.expand();
   }
 });
</script></body></html>"""


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the ``python -m gpurouter.sidebar_app`` parser."""
    parser = argparse.ArgumentParser(
        prog="gpurouter.sidebar_app",
        description="GPURouter 右侧贴边细条侧边栏（仅监听 127.0.0.1）",
    )
    parser.add_argument("--port", type=int, default=8765,
                        help="HTTP 端口（默认 8765，与嘉立创 EDA 扩展统一）")
    parser.add_argument("--hash-db", default=None, help="内测码哈希库路径")
    parser.add_argument("--jobs-dir", default=None, help="任务输出目录")
    parser.add_argument("--key-file", default=None, help="激活码保存路径")
    parser.add_argument("--cpu", action="store_true", help="保留参数兼容；v2.0 仅支持 NVIDIA GPU，无 CPU 回退")
    parser.add_argument(
        "--require-beta-code", action="store_true",
        help="显式开启内测码门禁（默认关闭；也可用 GPUROUTER_REQUIRE_BETA_CODE=1 开启）",
    )
    parser.add_argument("--smoke-seconds", type=float, default=0.0,
                        help=">0 时自动收起/展开并退出（用于无头自验）")
    return parser


def _work_area() -> Tuple[int, int, int, int]:
    """Return ``(left, top, right, bottom)`` of the target monitor's work area.

    Uses ``MonitorFromWindow`` + ``GetMonitorInfoW(rcWork)`` (excludes the taskbar)
    so the sidebar docks exactly to the physical right edge of the display that
    hosts EasyEDA.  Falls back to ``SPI_GETWORKAREA`` on non-Windows / old hosts.
    """
    class Rect(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    class MonitorInfo(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("rcMonitor", Rect),
                    ("rcWork", Rect), ("dwFlags", ctypes.c_uint)]

    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = _eda_window_handle()
        monitor = user32.MonitorFromWindow(
            ctypes.c_void_p(hwnd) if hwnd else None,
            _MONITOR_DEFAULTTONEAREST if hwnd else _MONITOR_DEFAULTTOPRIMARY,
        )
        if monitor:
            info = MonitorInfo()
            info.cbSize = ctypes.sizeof(MonitorInfo)
            if user32.GetMonitorInfoW(ctypes.c_void_p(monitor), ctypes.byref(info)):
                r = info.rcWork
                return int(r.left), int(r.top), int(r.right), int(r.bottom)
    except (AttributeError, OSError, ValueError):
        pass
    # Legacy fallback: primary work area (no taskbar exclusion on multi-monitor)
    try:
        rect = Rect()
        if ctypes.windll.user32.SystemParametersInfoW(
                _SPI_GETWORKAREA, 0, ctypes.byref(rect), 0):
            return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
    except (AttributeError, OSError, ValueError):
        pass
    return 0, 0, 1920, 1040


def _eda_window_handle() -> int:
    """Find the EasyEDA Pro top-level window handle, or 0 when not running."""
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        found = [0]

        def _cb(hwnd, _lparam):
            n = user32.GetWindowTextLengthW(ctypes.c_void_p(hwnd))
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(ctypes.c_void_p(hwnd), buf, n + 1)
            title = buf.value
            if "EDA" in title and ("嘉立创" in title or "JLCEDA" in title or "专业版" in title):
                found[0] = int(hwnd)
                return False  # stop
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
        return found[0]
    except Exception:  # noqa: BLE001
        return 0


def _dock_geometry() -> Dict[str, int]:
    """Compute the main + collapsed tab rectangles snapped to the right edge."""
    left, top, right, bottom = _work_area()
    work_h = max(TAB_HEIGHT + 40, bottom - top)
    return {
        "screen_left": left,
        "screen_top": top,
        "screen_right": right,
        "main_x": right - SIDEBAR_WIDTH,
        "main_y": top,
        "main_w": SIDEBAR_WIDTH,
        "main_h": work_h,
        "tab_x": right - TAB_WIDTH,
        "tab_y": top + max(0, (work_h - TAB_HEIGHT) // 2),
        "tab_w": TAB_WIDTH,
        "tab_h": TAB_HEIGHT,
    }


def _log_layout(payload: Dict[str, Any]) -> None:
    """Persist the real collapse/expand path for the S6-1 evidence log."""
    try:
        LAYOUT_LOG.parent.mkdir(parents=True, exist_ok=True)
        LAYOUT_LOG.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass


class SidebarApi:
    """JS-facing API exposed as ``window.pywebview.api`` in both windows."""

    def __init__(self, stop_event: threading.Event, port: int) -> None:
        self._stop = stop_event
        self._port = int(port)
        self._main: Optional[Any] = None
        self._tab: Optional[Any] = None
        self._webview: Optional[Any] = None
        self._topmost = True
        self._collapsed = False
        self._collapse_path = "none"

    def bind(self, main: Optional[Any], tab: Optional[Any], webview_mod: Any) -> None:
        """Attach live windows after creation."""
        self._main = main
        self._tab = tab
        self._webview = webview_mod

    # -- helpers ----------------------------------------------------------
    def _safe(self, window: Any, method: str, *args: Any) -> bool:
        """Call a pywebview window method, returning False on any failure."""
        if window is None:
            return False
        func = getattr(window, method, None)
        if not callable(func):
            return False
        try:
            func(*args)
            return True
        except Exception:  # noqa: BLE001 - window teardown races
            return False

    def _set_topmost(self, enabled: bool) -> bool:
        """Toggle topmost via pywebview, with a Win32 SetWindowPos fallback."""
        window = self._main if not self._collapsed else self._tab
        try:
            if window is not None:
                window.on_top = bool(enabled)
                self._topmost = bool(enabled)
                return True
        except Exception:  # noqa: BLE001
            pass
        try:
            handle = int(window.native.Handle.ToInt32())  # type: ignore[union-attr]
            hwnd_topmost = -1 if enabled else -2  # HWND_TOPMOST / HWND_NOTOPMOST
            flags = 0x0001 | 0x0002  # SWP_NOSIZE | SWP_NOMOVE
            ctypes.windll.user32.SetWindowPos(  # type: ignore[attr-defined]
                handle, hwnd_topmost, 0, 0, 0, 0, flags
            )
            self._topmost = bool(enabled)
            return True
        except Exception:  # noqa: BLE001
            return False

    # -- JS API -----------------------------------------------------------
    def collapse(self) -> Dict[str, Any]:
        """Hide the 340 px panel and reveal a 28x120 tab at the right edge."""
        geo = _dock_geometry()
        path = "second_window"
        if self._tab is not None and self._safe(self._tab, "show"):
            if self._main is not None:
                self._safe(self._main, "hide")
        else:
            # Degraded path: shrink the main window and let HTML show the tab.
            path = "resized_main_window"
            if self._main is not None:
                self._safe(self._main, "resize", geo["tab_w"], geo["tab_h"])
                self._safe(self._main, "move", geo["tab_x"], geo["tab_y"])
                self._safe(self._main, "evaluate_js", "window.gpurouterSetCollapsed(true);")
        self._collapsed = True
        self._collapse_path = path
        payload = {"action": "collapse", "path": path, "geometry": geo,
                   "topmost": self._topmost}
        _log_layout(payload)
        return {"ok": True, "path": path, "collapsed": True, "topmost": self._topmost,
                "message": f"已收起至右侧（{path}）"}

    def expand(self) -> Dict[str, Any]:
        """Restore the full 340 px panel docked to the right edge."""
        geo = _dock_geometry()
        path = self._collapse_path
        if self._collapse_path == "second_window" and self._tab is not None:
            self._safe(self._tab, "hide")
            if self._main is not None:
                self._safe(self._main, "show")
        elif self._main is not None:
            self._safe(self._main, "resize", geo["main_w"], geo["main_h"])
            self._safe(self._main, "move", geo["main_x"], geo["main_y"])
            self._safe(self._main, "evaluate_js", "window.gpurouterSetCollapsed(false);")
        self._collapsed = False
        payload = {"action": "expand", "path": path, "geometry": geo,
                   "topmost": self._topmost}
        _log_layout(payload)
        return {"ok": True, "path": path, "collapsed": False, "topmost": self._topmost,
                "message": "已展开侧边栏"}

    def toggle_topmost(self) -> Dict[str, Any]:
        """Flip the always-on-top flag of the active window."""
        applied = self._set_topmost(not self._topmost)
        _log_layout({"action": "toggle_topmost", "topmost": self._topmost,
                     "applied": applied, "path": self._collapse_path})
        return {"ok": applied, "topmost": self._topmost,
                "message": "已置顶" if self._topmost else "已取消置顶"}

    def toggleTopmost(self) -> Dict[str, Any]:  # noqa: N802 - JS camelCase alias
        """CamelCase alias matching ``sidebar.html`` click handler."""
        return self.toggle_topmost()

    def toggle_collapse(self) -> Dict[str, Any]:
        """Flip between expanded sidebar and right-edge collapsed tab."""
        return self.expand() if self._collapsed else self.collapse()

    def layout(self) -> Dict[str, Any]:
        """Report geometry + the collapse path actually used (for HTML state)."""
        return {
            "ok": True,
            "geometry": _dock_geometry(),
            "collapse_path": self._collapse_path,
            "collapsedBy": self._collapse_path,
            "collapsed": self._collapsed,
            "topmost": self._topmost,
            "port": self._port,
        }

    def open_browser(self) -> Dict[str, Any]:
        """Open the same sidebar in the system browser (diagnostic fallback)."""
        url = f"http://127.0.0.1:{self._port}/sidebar"
        webbrowser.open(url)
        return {"ok": True, "url": url}

    def quit(self) -> Dict[str, Any]:
        """Stop the loopback server and close the shell."""
        self._stop.set()
        for window in (self._tab, self._main):
            self._safe(window, "destroy")
        return {"ok": True}


def _apply_brand_icon(hwnd: int) -> None:
    """Apply the official multi-res .ico to the Win32 window (taskbar/Alt-Tab)."""
    try:
        candidates = [
            Path(__file__).resolve().parents[1] / "assets" / "brand" / "gpurouter.ico",
            Path(sys.executable).resolve().parent / "assets" / "brand" / "gpurouter.ico",
            Path(sys.executable).resolve().parent.parent / "assets" / "brand" / "gpurouter.ico",
        ]
        ico = next((p for p in candidates if p.is_file()), None)
        if ico is None:
            return
        u = ctypes.windll.user32  # type: ignore[attr-defined]
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        hsmall = u.LoadImageW(None, str(ico), IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        hbig = u.LoadImageW(None, str(ico), IMAGE_ICON, 32, 32, LR_LOADFROMFILE)
        if hsmall:
            u.SendMessageW(ctypes.c_void_p(hwnd), WM_SETICON, 0, hsmall)
        if hbig:
            u.SendMessageW(ctypes.c_void_p(hwnd), WM_SETICON, 1, hbig)
    except Exception:  # noqa: BLE001 - best-effort Windows icon
        pass


def _square_corners(hwnd: int) -> None:
    """Ask Windows not to round the window corners.

    The sidebar is a panel flush with the screen edge; a rounded outer corner
    (the Windows 11 default for windows) leaves two small gaps there. Best-effort.
    """
    try:
        value = ctypes.c_int(1)  # DWMWCP_DONOTROUND
        ctypes.windll.dwmapi.DwmSetWindowAttribute(  # type: ignore[attr-defined]
            ctypes.c_void_p(hwnd), 33, ctypes.byref(value), ctypes.sizeof(value))
    except Exception:  # noqa: BLE001 - older Windows / non-Windows
        pass

def _window_hwnd(window: Any) -> int:
    """Resolve a pywebview window's native HWND, or 0 when not available yet.

    ``native_id`` is not stable across pywebview versions and backends, so the
    HWND is resolved by an exact-title ``EnumWindows`` match first and
    ``window.native`` attribute names are only a guarded fallback. The real
    window only exists once ``webview.start()`` entered its event loop, so 0
    is a normal answer while the shell is still starting up.
    """
    try:
        u = ctypes.windll.user32  # type: ignore[attr-defined]
        title = getattr(window, "title", APP_TITLE)
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        hwnd_box = [0]

        def _find(h, _lp):
            n = u.GetWindowTextLengthW(ctypes.c_void_p(h))
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(ctypes.c_void_p(h), buf, n + 1)
            if buf.value == title:
                hwnd_box[0] = int(h)
                return False
            return True

        u.EnumWindows(WNDENUMPROC(_find), 0)
        if hwnd_box[0]:
            return hwnd_box[0]
        native = getattr(window, "native", None)
        return int(getattr(native, "handle", 0) or getattr(native, "hwnd", 0) or 0)
    except Exception:  # noqa: BLE001 - headless / non-Windows
        return 0


def _window_rect_offdock(window: Any) -> bool:
    """True when the window's real rect is not flush with the work area.

    "Flush" means the outer rect's top edge sits on ``rcWork.top`` and its
    right edge on ``rcWork.right`` (1 px slack for rounding). Anything that
    cannot be verified counts as off-dock so the caller still attempts one
    corrective snap.
    """
    try:
        u = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = _window_hwnd(window)
        if not hwnd:
            return True

        class Rect(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        rect = Rect()
        if not u.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
            return True
        _left, top, right, _bottom = _work_area()
        return abs(int(rect.top) - top) > 1 or abs(int(rect.right) - right) > 1
    except Exception:  # noqa: BLE001 - headless / non-Windows
        return True


def _show_window(window: Any) -> None:
    """Best-effort ``window.show()`` for a pywebview window (never raises)."""
    if window is None:
        return
    try:
        func = getattr(window, "show", None)
        if callable(func):
            func()
    except Exception:  # noqa: BLE001 - window teardown races
        pass


def _wait_until_dockable(window: Any, timeout_sec: float = 3.0) -> Dict[str, float]:
    """Block until the native handle exists (and the page loaded, if knowable).

    ``create_window(hidden=True)`` only queues the window: the real HWND and
    the page appear inside ``webview.start()``'s event loop, so the geometry
    cannot be corrected before then without a visible jump. Poll every 0.05 s
    at most ``timeout_sec`` in total. When ``window.events.loaded`` exists,
    wait for the page as well; otherwise the handle alone is the criterion.
    Returns anyway on timeout — the caller falls back to show-and-snap.

    Returns:
        Seconds since the call until the handle existed (``"hwnd"``), until the
        page load event fired (``"loaded"``, ``-1.0`` when it never did), and
        how long was waited in total (``"waited"``). Printed once at start-up,
        so the real start-up behaviour can be read off a smoke run.
    """
    t0 = time.monotonic()
    marks: Dict[str, float] = {"hwnd": -1.0, "loaded": -1.0, "waited": 0.0}
    loaded = None
    try:
        loaded = getattr(getattr(window, "events", None), "loaded", None)
    except Exception:  # noqa: BLE001 - older pywebview
        loaded = None
    if loaded is not None:
        try:
            loaded += lambda: marks.__setitem__("loaded", time.monotonic() - t0)
        except Exception:  # noqa: BLE001 - subscription unsupported
            loaded = None
    deadline = t0 + max(0.0, float(timeout_sec))
    while True:
        now = time.monotonic()
        if marks["hwnd"] < 0 and _window_hwnd(window):
            marks["hwnd"] = now - t0
        if (marks["hwnd"] >= 0 and (loaded is None or marks["loaded"] >= 0)) or now >= deadline:
            break
        time.sleep(0.05)
    marks["waited"] = time.monotonic() - t0
    return marks


def _snap_to_work_area_right(window: Any, width: int) -> None:
    """Snap a created window so its real Win32 rect ends at rcWork.right.

    pywebview applies a 16 px chrome/border delta between the requested and
    actual rect, so computing ``x = right - width`` alone leaves a gap.  Read
    the real HWND rect, then MoveWindow with the corrected x/width.  Best-effort
    (non-Windows / headless just keeps the pywebview geometry).
    """
    if window is None:
        return
    try:
        u = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = _window_hwnd(window)
        if not hwnd:
            return
        left, top, right, bottom = _work_area()

        class Rect(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        rect = Rect()
        if not u.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
            return
        h = int(rect.bottom - rect.top)
        # Desired outer width = requested client width + real chrome delta
        actual_w = int(rect.right - rect.left)
        outer_w = width + max(0, actual_w - width)
        target_x = right - outer_w
        u.MoveWindow(ctypes.c_void_p(hwnd), int(target_x), top,
                     int(outer_w), max(TAB_HEIGHT + 40, bottom - top), True)
        _square_corners(hwnd)
        _apply_brand_icon(hwnd)
    except Exception:  # noqa: BLE001 - headless / non-Windows
        pass


def _snap_tab_to_edge(window: Any) -> None:
    """Place the collapsed tab exactly on its own 28x120 rectangle at the right edge.

    pywebview creates the tab 120 px wide whatever is asked for (a floor of
    its own), so the width is forced here rather than "corrected": the tab is
    a small handle, not a full-height panel, and must not go through
    `_snap_to_work_area_right`. Afterwards the real rectangle is measured once
    more and any remaining offset from `rcWork.right` is removed. Best-effort.
    """
    if window is None:
        return
    try:
        u = ctypes.windll.user32  # type: ignore[attr-defined]
        hwnd = _window_hwnd(window)
        if not hwnd:
            return

        class Rect(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        geo = _dock_geometry()
        x = int(geo["screen_right"]) - int(geo["tab_w"])
        y, w, h = int(geo["tab_y"]), int(geo["tab_w"]), int(geo["tab_h"])
        u.MoveWindow(ctypes.c_void_p(hwnd), x, y, w, h, True)
        rect = Rect()
        if u.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
            offset = int(geo["screen_right"]) - int(rect.right)
            if offset:
                u.MoveWindow(ctypes.c_void_p(hwnd), x + offset, y, w, h, True)
        _square_corners(hwnd)
    except Exception:  # noqa: BLE001 - headless / non-Windows
        pass

def _run_native(webview_mod: Any, server: WorkbenchServer, url: str,
                args: argparse.Namespace) -> int:
    """Create the docked windows and enter pywebview's event loop."""
    api = SidebarApi(_STOP_EVENT, int(args.port))
    geo = _dock_geometry()
    # Owner-defined product shape: the companion is ONLY the lightweight
    # monitoring sidebar (CPU/RAM/GPU/progress/log).  The full PCB workbench
    # lives in EDA's main canvas via the .eext extension -- never open the
    # redundant big board window here.
    from urllib.parse import urlsplit, urlunsplit
    _parts = urlsplit(url)
    companion_url = urlunsplit((_parts.scheme, _parts.netloc, "/sidebar", "", ""))
    try:
        main = webview_mod.create_window(
            APP_TITLE,
            companion_url,
            js_api=api,
            width=geo["main_w"],
            height=geo["main_h"],
            x=geo["main_x"],
            y=geo["main_y"],
            frameless=True,
            easy_drag=False,
            resizable=False,
            on_top=True,
            hidden=True,
            confirm_close=False,
            background_color=BACKGROUND_COLOR,
            text_select=True,
        )
    except Exception as exc:  # noqa: BLE001 - WebView2 missing etc.
        print(f"[sidebar_app] 原生窗口创建失败（{exc}），降级为浏览器：{url}", flush=True)
        webbrowser.open(url)
        _log_layout({"action": "startup", "path": "browser_fallback",
                     "error": str(exc), "url": url})
        return _wait_forever()

    if main is None:
        print(f"[sidebar_app] 原生窗口不可用，降级为浏览器：{url}", flush=True)
        webbrowser.open(url)
        _log_layout({"action": "startup", "path": "browser_fallback", "url": url})
        return _wait_forever()

    tab: Optional[Any] = None
    try:
        tab = webview_mod.create_window(
            "GPURouter ◀ GPU",
            html=TAB_HTML,
            js_api=api,
            width=geo["tab_w"],
            height=geo["tab_h"],
            # pywebview refuses windows narrower than its default minimum (200 px): without
            # this the "28 px" tab is really a 200 px wide strip with the label in a corner.
            min_size=(TAB_WIDTH, TAB_HEIGHT),
            x=geo["tab_x"],
            y=geo["tab_y"],
            frameless=True,
            easy_drag=False,
            resizable=False,
            on_top=True,
            hidden=True,
            confirm_close=False,
            background_color=BACKGROUND_COLOR,
        )
    except Exception as exc:  # noqa: BLE001 - degraded to resized main window
        print(f"[sidebar_app] 独立贴边标签不可用（{exc}），退化为收窄主窗。", flush=True)
        tab = None
    api.bind(main, tab, webview_mod)
    try:
        server.window_controller = api
    except Exception:  # noqa: BLE001
        pass

    # Snap every created window to the real work area (pywebview's own
    # geometry ignores the 16 px chrome delta and leaves a right-edge gap).
    def _deferred_snap() -> None:
        if tab is not None:
            _snap_tab_to_edge(tab)
        _snap_to_work_area_right(main, geo["main_w"])

    def _show_main_without_jump() -> None:
        """Reveal the main window only after its real rect has been snapped.

        Previously the window was created visible at an approximate position
        and corrected by a 1.5 s timer, so a strip leaked at the screen edge
        for the whole correction delay. Now it stays hidden until the native
        handle exists (and the page has loaded, when observable), is snapped
        while still invisible, and only then is shown — one immediate re-check
        catches any late geometry change. On any failure or timeout the old
        show-and-snap behaviour is the fallback, so the window always appears.
        """
        t0 = time.monotonic()
        try:
            marks = _wait_until_dockable(main)
            if tab is not None:
                _snap_tab_to_edge(tab)
            _snap_to_work_area_right(main, geo["main_w"])
            _show_window(main)
            time.sleep(0.15)  # show() is marshalled to the GUI thread; let it land
            offdock = _window_rect_offdock(main)
            if offdock:
                _snap_to_work_area_right(main, geo["main_w"])
            print("[sidebar_app] startup: hwnd=+%.2fs loaded=%s shown=+%.2fs corrected_after_show=%s"
                  % (marks["hwnd"], ("+%.2fs" % marks["loaded"]) if marks["loaded"] >= 0 else "not seen",
                     time.monotonic() - t0, offdock), flush=True)
        except Exception:  # noqa: BLE001 - never lose the window
            try:
                _deferred_snap()
                _show_window(main)
            except Exception:  # noqa: BLE001
                pass

    try:
        threading.Thread(target=_show_main_without_jump,
                         name="sidebar-show", daemon=True).start()
    except Exception:  # noqa: BLE001 - extreme fallback: show right away
        _deferred_snap()
        _show_window(main)

    _log_layout({"action": "startup", "path": "second_window" if tab else "resized_main_window",
                 "geometry": geo, "url": url, "both_windows_created": tab is not None})

    def _on_closing() -> None:
        _STOP_EVENT.set()
        shutdown_server(server, join_timeout=3.0)

    for window in (main, tab):
        if window is None:
            continue
        try:
            window.events.closing += _on_closing
        except Exception:  # noqa: BLE001
            pass

    if args.smoke_seconds > 0:
        def _smoke() -> None:
            seconds = float(args.smoke_seconds)
            _STOP_EVENT.wait(max(0.2, seconds / 3.0))
            api.collapse()
            _STOP_EVENT.wait(max(0.2, seconds / 3.0))
            api.expand()
            _STOP_EVENT.wait(max(0.2, seconds / 3.0))
            api.quit()
        threading.Thread(target=_smoke, name="sidebar-smoke", daemon=True).start()

    try:
        webview_mod.start(debug=False, http_server=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[sidebar_app] WebView2 启动失败（{exc}），降级为浏览器：{url}", flush=True)
        webbrowser.open(url)
        _log_layout({"action": "startup", "path": "browser_fallback", "error": str(exc)})
        return _wait_forever()
    finally:
        _STOP_EVENT.set()
        shutdown_server(server, join_timeout=3.0)
    return 0


def _wait_forever() -> int:
    """Block until interrupted in the browser fallback path."""
    try:
        while not _STOP_EVENT.is_set():
            _STOP_EVENT.wait(0.5)
    except KeyboardInterrupt:
        _STOP_EVENT.set()
    return 0


def _import_webview() -> Any:
    """Import pywebview, looking in the project's own ``.venv-sidebar`` second.

    The production environment is shared with the benchmarks and must not gain
    pywebview's dependencies, so the window-shell library lives in a separate venv
    next to the source tree. With this fallback a plain shortcut can start the
    sidebar with the production interpreter and no PYTHONPATH set up.
    """
    try:
        return importlib.import_module("webview")
    except ImportError:
        extra = Path(__file__).resolve().parents[2] / ".venv-sidebar" / "Lib" / "site-packages"
        if not extra.is_dir():
            raise
        if str(extra) not in sys.path:
            sys.path.append(str(extra))
        return importlib.import_module("webview")

def _default_hash_db() -> Path:
    """Resolve the beta hash database shipped with the source tree."""
    return Path(__file__).resolve().parent / "core" / "beta_hashes.json"


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Start the loopback server, then open the docked native sidebar."""
    quiet_windows_error_mode()  # noqa: BLE001 - best-effort, before any child starts
    from .gpu_gate import apply_jit_environment, check_nvidia_gate

    apply_jit_environment()
    gate = check_nvidia_gate()
    if gate.get("blocked"):
        print("[sidebar_app] " + gate["message"], file=sys.stderr, flush=True)
        return 2
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    # Single-instance friendly: if another GPURouter sidebar is already live on
    # this port, ask it to expand to the right edge and exit cleanly.
    if args.smoke_seconds <= 0:
        try:
            import urllib.request

            with urllib.request.urlopen(f"http://127.0.0.1:{int(args.port)}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{int(args.port)}/api/window/expand",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    try:
                        urllib.request.urlopen(req, timeout=1.5).read()
                    except Exception:
                        pass
                    print(f"[sidebar_app] 已检测到运行中的 GPURouter（端口 {args.port}），已唤醒侧边栏。", flush=True)
                    return 0
        except Exception:
            pass
    _STOP_EVENT.clear()
    # The console is this companion's reason to exist: turn the job log stream
    # on for this server process (it is off by default for every other entry
    # point, like all switches in this project).
    os.environ.setdefault("GPUROUTER_CONSOLE_LOG", "1")
    hash_db = Path(args.hash_db).expanduser() if args.hash_db else _default_hash_db()
    server, url, _thread = create_and_start_server(
        port=int(args.port),
        hash_db=hash_db,
        jobs_dir=Path(args.jobs_dir).expanduser() if args.jobs_dir else None,
        key_file=Path(args.key_file).expanduser() if args.key_file else None,
        force_cpu=False,
        require_beta_code=bool(args.require_beta_code),
        default_preset="humanlike",
    )
    print(f"[sidebar_app] 本地服务已就绪：{url}", flush=True)
    print(f"[sidebar_app] 内测码门禁：{'开启' if server.beta_gate else '关闭（默认）'}", flush=True)
    try:
        if not wait_until_ready(url, timeout_sec=10.0):
            print("[sidebar_app] 本地服务启动超时，已退出。", flush=True)
            return 1
        try:
            webview_mod = _import_webview()
        except Exception as exc:  # noqa: BLE001
            print(f"[sidebar_app] pywebview 不可用（{type(exc).__name__}: {exc}），降级：{url}",
                  flush=True)
            webbrowser.open(url)
            _log_layout({"action": "startup", "path": "browser_fallback", "error": str(exc)})
            return _wait_forever()
        return _run_native(webview_mod, server, url, args)
    finally:
        _STOP_EVENT.set()
        shutdown_server(server, join_timeout=3.0)


if __name__ == "__main__":
    sys.exit(main())
