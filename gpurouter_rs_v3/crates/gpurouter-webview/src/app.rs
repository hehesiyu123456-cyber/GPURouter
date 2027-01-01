//! Win32 borderless edge-docked sidebar host window, message loop, and self-test harness.

use crate::layout::{
    compute_dock_geometry, geometry_to_json, is_right_edge_flush, rect_for_state, DockGeometry,
    DockState,
};
use crate::webview2::{
    format_webview2_fallback_message, parse_bridge_message, probe_runtime,
    resolve_user_data_folder, self_test_com_handler_refcount, BridgeCommand, WebView2Host,
    DEFAULT_TARGET_URL, SLIM_HANDLE_HTML,
};
use crate::win32_ffi::{
    apply_window_icon_from_file, copy_text_to_clipboard, enable_per_monitor_dpi_awareness,
    find_easyeda_hwnd, is_windows_dark_mode, open_folder, query_window_dpi,
    query_work_area_for_window, resolve_brand_icon_path, rgb, set_app_user_model_id,
    show_message_box, square_window_corners, to_wide_null, CoInitGuard, SingleInstanceMutex, BOOL,
    CREATESTRUCTW, CS_HREDRAW, CS_VREDRAW, DT_CENTER, DT_SINGLELINE, DT_VCENTER, GWLP_USERDATA,
    HWND, HWND_NOTOPMOST, HWND_TOPMOST, IDC_ARROW, LPARAM, LRESULT, MB_ICONWARNING, MB_OK,
    MB_TOPMOST, MSG, PAINTSTRUCT, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER,
    SWP_SHOWWINDOW, SW_MINIMIZE, SW_SHOW, UINT, WM_APP, WM_CLOSE, WM_DESTROY, WM_DPICHANGED,
    WM_ERASEBKGND, WM_LBUTTONUP, WM_MOVE, WM_NCCREATE, WM_PAINT, WM_SIZE, WNDCLASSEXW, WPARAM,
    WS_CLIPCHILDREN, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const APP_TITLE: &str = "GPURouter";
pub const APP_AUMID: &str = "GPURouter.Sidebar";
pub const WINDOW_CLASS_NAME: &str = "GPURouter.Sidebar.Host";
pub const SINGLE_INSTANCE_MUTEX_NAME: &str = "Local\\GPURouter.Sidebar.Singleton.v3";

const WM_APP_CREATE_CONTROLLER: UINT = WM_APP + 1;
const WM_APP_WEBVIEW_MESSAGE: UINT = WM_APP + 2;
const WM_APP_WINDOW_CMD: UINT = WM_APP + 3;

static HOST_HWND: AtomicUsize = AtomicUsize::new(0);

/// Post a thread-safe window control command (`expand` | `collapse` | `toggle`)
/// to the live GUI sidebar host window. Returns `false` when no GUI window is active.
pub fn post_host_window_command(action: &str) -> bool {
    let raw = HOST_HWND.load(Ordering::Acquire);
    if raw == 0 {
        return false;
    }
    let hwnd = raw as HWND;
    let alive = unsafe { crate::win32_ffi::IsWindow(hwnd) } != 0;
    if !alive {
        return false;
    }
    let code: WPARAM = match action.trim().to_ascii_lowercase().as_str() {
        "expand" => 1,
        "collapse" => 2,
        "toggle" => 3,
        _ => return false,
    };
    unsafe { crate::win32_ffi::PostMessageW(hwnd, WM_APP_WINDOW_CMD, code, 0) != 0 }
}

#[derive(Clone, Debug)]
pub struct HostConfig {
    pub url: String,
    pub user_data_dir: Option<PathBuf>,
    pub initial_topmost: bool,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            url: DEFAULT_TARGET_URL.to_string(),
            user_data_dir: None,
            initial_topmost: true,
        }
    }
}

struct AppState {
    hwnd: HWND,
    config: HostConfig,
    dock_state: DockState,
    topmost: bool,
    geometry: DockGeometry,
    dark_mode: bool,
    webview: Option<WebView2Host>,
    pending_env: *mut std::ffi::c_void,
    pending_lib: Option<crate::win32_ffi::DynamicLibrary>,
    pending_info: Option<crate::webview2::WebView2RuntimeInfo>,
    last_error: Option<String>,
    alerted_webview_fallback: bool,
}

impl AppState {
    fn new(config: HostConfig) -> Self {
        let eda = find_easyeda_hwnd();
        let wa = query_work_area_for_window(eda);
        let dpi = query_window_dpi(eda);
        let geometry = compute_dock_geometry(wa, dpi);
        let topmost = config.initial_topmost;
        Self {
            hwnd: ptr::null_mut(),
            config,
            dock_state: DockState::Expanded,
            topmost,
            geometry,
            dark_mode: is_windows_dark_mode(),
            webview: None,
            pending_env: ptr::null_mut(),
            pending_lib: None,
            pending_info: None,
            last_error: None,
            alerted_webview_fallback: false,
        }
    }

    fn notify_webview2_fallback_once(&mut self, detail: &str) {
        self.last_error = Some(detail.to_owned());
        if self.alerted_webview_fallback {
            return;
        }
        self.alerted_webview_fallback = true;
        let msg = format_webview2_fallback_message(detail, &self.config.url);
        eprintln!("[gpurouter-webview] {msg}");
        let _ = show_message_box(
            self.hwnd,
            "GPURouter — WebView2 运行时提示",
            &msg,
            MB_OK | MB_ICONWARNING | MB_TOPMOST,
        );
    }

    fn apply_dock_state(&mut self, new_state: DockState) {
        self.dock_state = new_state;
        let eda = if !self.hwnd.is_null() {
            self.hwnd
        } else {
            find_easyeda_hwnd()
        };
        let wa = query_work_area_for_window(eda);
        let dpi = query_window_dpi(eda);
        self.geometry = compute_dock_geometry(wa, dpi);
        let target = rect_for_state(&self.geometry, self.dock_state);

        if !self.hwnd.is_null() {
            let z = if self.topmost {
                HWND_TOPMOST
            } else {
                HWND_NOTOPMOST
            };
            unsafe {
                crate::win32_ffi::SetWindowPos(
                    self.hwnd,
                    z,
                    target.x,
                    target.y,
                    target.width,
                    target.height,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
                crate::win32_ffi::InvalidateRect(self.hwnd, ptr::null(), 1);
            }
            if let Some(ref wv) = self.webview {
                match self.dock_state {
                    DockState::Expanded => {
                        wv.navigate(&self.config.url);
                        wv.execute_script(
                            "if(window.gpurouterSetCollapsed)window.gpurouterSetCollapsed(false);",
                        );
                    }
                    DockState::Collapsed => {
                        wv.navigate_to_string(SLIM_HANDLE_HTML);
                    }
                }
                wv.set_bounds(client_rect_of(self.hwnd));
                wv.notify_parent_position_changed();
            }
        }
    }

    fn toggle_topmost(&mut self) {
        self.topmost = !self.topmost;
        if !self.hwnd.is_null() {
            let z = if self.topmost {
                HWND_TOPMOST
            } else {
                HWND_NOTOPMOST
            };
            unsafe {
                crate::win32_ffi::SetWindowPos(
                    self.hwnd,
                    z,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                );
            }
        }
        let payload = geometry_to_json(&self.geometry, self.dock_state, self.topmost);
        if let Some(ref wv) = self.webview {
            wv.post_web_message_json(&payload);
        }
    }

    fn handle_bridge_message(&mut self, raw: &str) {
        match parse_bridge_message(raw) {
            Ok(BridgeCommand::Collapse) => self.apply_dock_state(DockState::Collapsed),
            Ok(BridgeCommand::Expand) => self.apply_dock_state(DockState::Expanded),
            Ok(BridgeCommand::ToggleCollapse) => {
                let next = match self.dock_state {
                    DockState::Expanded => DockState::Collapsed,
                    DockState::Collapsed => DockState::Expanded,
                };
                self.apply_dock_state(next);
            }
            Ok(BridgeCommand::ToggleTopmost) => self.toggle_topmost(),
            Ok(BridgeCommand::Focus) => {
                if self.dock_state == DockState::Collapsed {
                    self.apply_dock_state(DockState::Expanded);
                }
                if !self.hwnd.is_null() {
                    unsafe {
                        crate::win32_ffi::ShowWindow(self.hwnd, SW_SHOW);
                        crate::win32_ffi::SetForegroundWindow(self.hwnd);
                    }
                }
            }
            Ok(BridgeCommand::Layout) => {
                let payload = geometry_to_json(&self.geometry, self.dock_state, self.topmost);
                if let Some(ref wv) = self.webview {
                    wv.post_web_message_json(&payload);
                }
            }
            Ok(BridgeCommand::OpenFolder { path }) => {
                if let Err(e) = open_folder(&path) {
                    self.last_error = Some(e);
                }
            }
            Ok(BridgeCommand::CopyPath { path }) => {
                if let Err(e) = copy_text_to_clipboard(self.hwnd, &path) {
                    self.last_error = Some(e);
                }
            }
            Ok(BridgeCommand::Minimize) => {
                if !self.hwnd.is_null() {
                    unsafe {
                        crate::win32_ffi::ShowWindow(self.hwnd, SW_MINIMIZE);
                    }
                }
            }
            Ok(BridgeCommand::Close) => {
                if !self.hwnd.is_null() {
                    unsafe {
                        crate::win32_ffi::PostMessageW(self.hwnd, WM_CLOSE, 0, 0);
                    }
                }
            }
            Err(e) => {
                self.last_error = Some(e);
            }
        }
    }

    fn paint_fallback(&self, hwnd: HWND) {
        unsafe {
            let mut ps = std::mem::zeroed::<PAINTSTRUCT>();
            let hdc = crate::win32_ffi::BeginPaint(hwnd, &mut ps);
            if hdc.is_null() {
                return;
            }
            let rc = client_rect_of(hwnd);
            let (bg, border, fg) = if self.dark_mode {
                (rgb(32, 32, 32), rgb(74, 74, 74), rgb(229, 229, 229))
            } else {
                (rgb(243, 243, 243), rgb(209, 209, 209), rgb(38, 38, 38))
            };
            let bg_brush = crate::win32_ffi::CreateSolidBrush(bg);
            crate::win32_ffi::FillRect(hdc, &rc, bg_brush);
            crate::win32_ffi::DeleteObject(bg_brush as *mut std::ffi::c_void);

            let pen = crate::win32_ffi::CreatePen(crate::win32_ffi::PS_SOLID, 1, border);
            let old_pen = crate::win32_ffi::SelectObject(hdc, pen as *mut std::ffi::c_void);
            crate::win32_ffi::MoveToEx(hdc, rc.left, rc.top, ptr::null_mut());
            crate::win32_ffi::LineTo(hdc, rc.left, rc.bottom);
            crate::win32_ffi::SelectObject(hdc, old_pen);
            crate::win32_ffi::DeleteObject(pen as *mut std::ffi::c_void);

            // Minimal geometric LOGO cross-dot mark (zero company text).
            let cx = (rc.left + rc.right) / 2;
            let cy = (rc.top + rc.bottom) / 2;
            let dot_brush = crate::win32_ffi::CreateSolidBrush(fg);
            let old_brush = crate::win32_ffi::SelectObject(hdc, dot_brush as *mut std::ffi::c_void);
            let r = 3;
            crate::win32_ffi::Ellipse(hdc, cx - r, cy - 18 - r, cx + r, cy - 18 + r);
            crate::win32_ffi::Ellipse(hdc, cx - r, cy - r, cx + r, cy + r);
            crate::win32_ffi::Ellipse(hdc, cx - r, cy + 18 - r, cx + r, cy + 18 + r);
            crate::win32_ffi::SelectObject(hdc, old_brush);
            crate::win32_ffi::DeleteObject(dot_brush as *mut std::ffi::c_void);

            if self.dock_state == DockState::Expanded {
                crate::win32_ffi::SetBkMode(hdc, crate::win32_ffi::TRANSPARENT_BK);
                crate::win32_ffi::SetTextColor(hdc, fg);
                let mut text_rc = rc;
                text_rc.top = cy + 32;
                let msg = to_wide_null("GPURouter");
                crate::win32_ffi::DrawTextW(
                    hdc,
                    msg.as_ptr(),
                    -1,
                    &mut text_rc,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                );
            }
            crate::win32_ffi::EndPaint(hwnd, &ps);
        }
    }
}

fn client_rect_of(hwnd: HWND) -> crate::win32_ffi::RECT {
    let mut rc = crate::win32_ffi::RECT::default();
    if !hwnd.is_null() {
        unsafe {
            crate::win32_ffi::GetClientRect(hwnd, &mut rc);
        }
    }
    rc
}

fn register_host_class() -> Result<Vec<u16>, String> {
    let class_w = to_wide_null(WINDOW_CLASS_NAME);
    let hinst = unsafe { crate::win32_ffi::GetModuleHandleW(ptr::null()) };
    let cursor = unsafe { crate::win32_ffi::LoadCursorW(ptr::null_mut(), IDC_ARROW as *const u16) };
    let wc = WNDCLASSEXW {
        cbSize: std::mem::size_of::<WNDCLASSEXW>() as UINT,
        style: CS_HREDRAW | CS_VREDRAW,
        lpfnWndProc: Some(host_wndproc),
        cbClsExtra: 0,
        cbWndExtra: 0,
        hInstance: hinst,
        hIcon: ptr::null_mut(),
        hCursor: cursor,
        hbrBackground: ptr::null_mut(),
        lpszMenuName: ptr::null(),
        lpszClassName: class_w.as_ptr(),
        hIconSm: ptr::null_mut(),
    };
    let atom = unsafe { crate::win32_ffi::RegisterClassExW(&wc) };
    if atom == 0 {
        let err = unsafe { crate::win32_ffi::GetLastError() };
        // ERROR_CLASS_ALREADY_EXISTS (1410) is benign across repeated tests in the same process.
        if err != 1410 {
            return Err(format!("RegisterClassExW failed: win32={err}"));
        }
    }
    Ok(class_w)
}

unsafe extern "system" fn host_wndproc(
    hwnd: HWND,
    msg: UINT,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_NCCREATE {
        let cs = &*(lparam as *const CREATESTRUCTW);
        crate::win32_ffi::SetWindowLongPtrW(hwnd, GWLP_USERDATA, cs.lpCreateParams as isize);
        return crate::win32_ffi::DefWindowProcW(hwnd, msg, wparam, lparam);
    }

    let state_ptr = crate::win32_ffi::GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut AppState;
    if state_ptr.is_null() {
        return crate::win32_ffi::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    let state = &mut *state_ptr;

    match msg {
        WM_ERASEBKGND => 1,
        WM_PAINT => {
            state.paint_fallback(hwnd);
            0
        }
        WM_SIZE => {
            if let Some(ref wv) = state.webview {
                wv.set_bounds(client_rect_of(hwnd));
            }
            0
        }
        WM_MOVE => {
            if let Some(ref wv) = state.webview {
                wv.notify_parent_position_changed();
            }
            0
        }
        WM_DPICHANGED => {
            let new_dpi = (wparam & 0xFFFF) as u32;
            let wa = query_work_area_for_window(hwnd);
            state.geometry = compute_dock_geometry(wa, new_dpi);
            let target = rect_for_state(&state.geometry, state.dock_state);
            crate::win32_ffi::SetWindowPos(
                hwnd,
                ptr::null_mut(),
                target.x,
                target.y,
                target.width,
                target.height,
                SWP_NOZORDER | SWP_NOACTIVATE,
            );
            0
        }
        WM_LBUTTONUP => {
            if state.dock_state == DockState::Collapsed {
                state.apply_dock_state(DockState::Expanded);
            }
            0
        }
        WM_APP_CREATE_CONTROLLER => {
            let env = state.pending_env;
            state.pending_env = ptr::null_mut();
            if !env.is_null() {
                if let (Some(lib), Some(info)) = (state.pending_lib.take(), state.pending_info.take())
                {
                    let host = WebView2Host::from_env(lib, info, env);
                    crate::webview2::com_release(env);
                    let _ = host.create_controller_async(hwnd, state_ptr as *mut std::ffi::c_void, on_ctrl_created);
                    state.webview = Some(host);
                } else {
                    crate::webview2::com_release(env);
                }
            }
            0
        }
        WM_APP_WEBVIEW_MESSAGE => {
            let boxed = Box::from_raw(lparam as *mut String);
            state.handle_bridge_message(&boxed);
            0
        }
        WM_APP_WINDOW_CMD => {
            match wparam {
                1 => {
                    state.apply_dock_state(DockState::Expanded);
                    crate::win32_ffi::ShowWindow(hwnd, SW_SHOW);
                    crate::win32_ffi::SetForegroundWindow(hwnd);
                }
                2 => state.apply_dock_state(DockState::Collapsed),
                3 => {
                    let next = match state.dock_state {
                        DockState::Expanded => DockState::Collapsed,
                        DockState::Collapsed => DockState::Expanded,
                    };
                    state.apply_dock_state(next);
                }
                _ => {}
            }
            0
        }
        WM_CLOSE => {
            HOST_HWND.store(0, Ordering::Release);
            state.webview = None;
            crate::win32_ffi::DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            HOST_HWND.store(0, Ordering::Release);
            state.webview = None;
            crate::win32_ffi::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            crate::win32_ffi::PostQuitMessage(0);
            0
        }
        _ => crate::win32_ffi::DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

fn on_env_created(ctx: *mut std::ffi::c_void, hr: i32, env: *mut std::ffi::c_void) {
    if ctx.is_null() {
        return;
    }
    unsafe {
        let state = &mut *(ctx as *mut AppState);
        if hr < 0 || env.is_null() {
            state.notify_webview2_fallback_once(&format!(
                "WebView2 环境创建失败 (COM HRESULT=0x{hr:08X})"
            ));
            return;
        }
        let obj = env as *mut crate::webview2::ComObject;
        ((*(*obj).vtbl).add_ref)(env);
        state.pending_env = env;
        crate::win32_ffi::PostMessageW(state.hwnd, WM_APP_CREATE_CONTROLLER, 0, 0);
    }
}

fn on_ctrl_created(ctx: *mut std::ffi::c_void, hr: i32, ctrl: *mut std::ffi::c_void) {
    if ctx.is_null() {
        return;
    }
    unsafe {
        let state = &mut *(ctx as *mut AppState);
        if hr < 0 || ctrl.is_null() {
            state.notify_webview2_fallback_once(&format!(
                "WebView2 控制器初始化失败 (COM HRESULT=0x{hr:08X})"
            ));
            return;
        }
        let bounds = client_rect_of(state.hwnd);
        let url = state.config.url.clone();
        let attach_err = if let Some(ref mut wv) = state.webview {
            wv.attach_controller(ctrl, bounds, &url, ctx, on_webview_message).err()
        } else {
            None
        };
        if let Some(e) = attach_err {
            state.notify_webview2_fallback_once(&e);
        }
    }
}

fn on_webview_message(ctx: *mut std::ffi::c_void, msg: String) {
    if ctx.is_null() {
        return;
    }
    unsafe {
        let state = &*(ctx as *const AppState);
        let boxed = Box::into_raw(Box::new(msg));
        if crate::win32_ffi::PostMessageW(
            state.hwnd,
            WM_APP_WEBVIEW_MESSAGE,
            0,
            boxed as LPARAM,
        ) == 0
        {
            drop(Box::from_raw(boxed));
        }
    }
}

/// Run the live interactive Win32 + WebView2 sidebar host.
pub fn run_gui(config: HostConfig) -> Result<i32, String> {
    let _ = enable_per_monitor_dpi_awareness();
    let _ = set_app_user_model_id(APP_AUMID);
    let _com = CoInitGuard::init_sta();

    let mutex = SingleInstanceMutex::acquire(SINGLE_INSTANCE_MUTEX_NAME)?;
    if mutex.already_exists() {
        let class_w = to_wide_null(WINDOW_CLASS_NAME);
        let existing = unsafe { crate::win32_ffi::FindWindowW(class_w.as_ptr(), ptr::null()) };
        if !existing.is_null() {
            unsafe {
                crate::win32_ffi::ShowWindow(existing, SW_SHOW);
                crate::win32_ffi::SetForegroundWindow(existing);
            }
        }
        return Ok(0);
    }

    let class_w = register_host_class()?;
    let title_w = to_wide_null(APP_TITLE);
    let hinst = unsafe { crate::win32_ffi::GetModuleHandleW(ptr::null()) };

    let mut state = Box::new(AppState::new(config.clone()));
    let target = rect_for_state(&state.geometry, state.dock_state);
    let ex_style = WS_EX_TOOLWINDOW | if state.topmost { WS_EX_TOPMOST } else { 0 };

    let hwnd = unsafe {
        crate::win32_ffi::CreateWindowExW(
            ex_style,
            class_w.as_ptr(),
            title_w.as_ptr(),
            WS_POPUP | WS_CLIPCHILDREN,
            target.x,
            target.y,
            target.width,
            target.height,
            ptr::null_mut(),
            ptr::null_mut(),
            hinst,
            (&mut *state as *mut AppState) as *mut std::ffi::c_void,
        )
    };
    if hwnd.is_null() {
        let err = unsafe { crate::win32_ffi::GetLastError() };
        return Err(format!("CreateWindowExW failed: win32={err}"));
    }
    state.hwnd = hwnd;
    HOST_HWND.store(hwnd as usize, Ordering::Release);

    let _ = square_window_corners(hwnd);
    if let Some(ico) = resolve_brand_icon_path() {
        let _ = apply_window_icon_from_file(hwnd, &ico);
    }

    let udf = resolve_user_data_folder(config.user_data_dir.as_deref());
    match unsafe {
        WebView2Host::create_environment_async(
            &udf,
            (&mut *state as *mut AppState) as *mut std::ffi::c_void,
            on_env_created,
        )
    } {
        Ok((lib, info)) => {
            state.pending_lib = Some(lib);
            state.pending_info = Some(info);
        }
        Err(e) => {
            state.notify_webview2_fallback_once(&e);
        }
    }

    unsafe {
        crate::win32_ffi::ShowWindow(hwnd, SW_SHOW);
        crate::win32_ffi::UpdateWindow(hwnd);
    }

    let mut msg = unsafe { std::mem::zeroed::<MSG>() };
    loop {
        let ret = unsafe { crate::win32_ffi::GetMessageW(&mut msg, ptr::null_mut(), 0, 0) };
        if ret <= 0 {
            break;
        }
        unsafe {
            crate::win32_ffi::TranslateMessage(&msg);
            crate::win32_ffi::DispatchMessageW(&msg);
        }
    }

    // Drop state before unregistering class and releasing mutex.
    HOST_HWND.store(0, Ordering::Release);
    drop(state);
    unsafe {
        crate::win32_ffi::UnregisterClassW(class_w.as_ptr(), hinst);
    }
    Ok(0)
}

#[derive(Clone, Debug)]
pub struct SelfTestResult {
    pub passed: usize,
    pub failed: usize,
    pub lines: Vec<String>,
}

impl SelfTestResult {
    pub fn ok(&self) -> bool {
        self.failed == 0
    }
}

/// Comprehensive non-blocking headless self-test leaving zero residual windows or processes.
pub fn run_headless_self_test(user_data_override: Option<&Path>) -> SelfTestResult {
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut lines = Vec::new();
    let mut record = |name: &str, ok: bool, detail: String| {
        if ok {
            passed += 1;
            lines.push(format!("[PASS] {name}: {detail}"));
        } else {
            failed += 1;
            lines.push(format!("[FAIL] {name}: {detail}"));
        }
    };

    // 1. DPI awareness API resolution
    let dpi = enable_per_monitor_dpi_awareness();
    record(
        "dpi_awareness",
        dpi.system_dpi >= 72 && dpi.system_dpi <= 480,
        format!("method={} enabled={} system_dpi={}", dpi.method, dpi.enabled, dpi.system_dpi),
    );

    // 2. WebView2 runtime & symbol resolution
    match probe_runtime() {
        Ok(info) => {
            record(
                "webview2_runtime",
                info.has_create_env,
                format!(
                    "mode={} version={} dll={} loader_dll_found={}",
                    info.mode.as_str(),
                    info.version,
                    info.dll_path.display(),
                    info.loader_dll_found
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "none".to_string())
                ),
            );
        }
        Err(e) => {
            record("webview2_runtime", false, e);
        }
    }

    // 3. Single-instance mutex acquire / conflict / release
    let test_mutex_name = format!(
        "Local\\GPURouter.Sidebar.SelfTest.{}",
        std::process::id()
    );
    let mutex_ok = match SingleInstanceMutex::acquire(&test_mutex_name) {
        Ok(m1) => {
            let first_fresh = !m1.already_exists();
            let second_conflict = SingleInstanceMutex::acquire(&test_mutex_name)
                .map(|m2| m2.already_exists())
                .unwrap_or(false);
            drop(m1);
            let reacquired_fresh = SingleInstanceMutex::acquire(&test_mutex_name)
                .map(|m3| !m3.already_exists())
                .unwrap_or(false);
            first_fresh && second_conflict && reacquired_fresh
        }
        Err(_) => false,
    };
    record(
        "single_instance_mutex",
        mutex_ok,
        format!("name={test_mutex_name} acquire+conflict+release"),
    );

    // 4. Expanded <-> Collapsed docking geometry across 100/125/150/200% DPI
    let wa = query_work_area_for_window(ptr::null_mut());
    let mut geo_ok = true;
    let mut geo_summary = Vec::new();
    for dpi_val in [96u32, 120, 144, 192] {
        let g = compute_dock_geometry(wa, dpi_val);
        let flush_exp = is_right_edge_flush(g.expanded, wa, 0);
        let flush_col = is_right_edge_flush(g.collapsed, wa, 0);
        let fits = g.expanded.x >= wa.left
            && g.expanded.y >= wa.top
            && g.expanded.bottom() <= wa.bottom
            && g.collapsed.x >= wa.left
            && g.collapsed.y >= wa.top
            && g.collapsed.bottom() <= wa.bottom;
        if !(flush_exp && flush_col && fits) {
            geo_ok = false;
        }
        geo_summary.push(format!(
            "{}dpi:exp={}x{}@{},{}|col={}x{}@{},{}",
            dpi_val,
            g.expanded.width,
            g.expanded.height,
            g.expanded.x,
            g.expanded.y,
            g.collapsed.width,
            g.collapsed.height,
            g.collapsed.x,
            g.collapsed.y
        ));
    }
    record("dock_geometry_multi_dpi", geo_ok, geo_summary.join("; "));

    // 5. Chinese UserDataFolder UTF-16 encoding
    let chinese_udf = user_data_override
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Users\中文测试用户\AppData\Local\GPURouter\WebView2"));
    let utf16 = crate::webview2::encode_user_data_folder_utf16(&chinese_udf);
    let rt = String::from_utf16_lossy(&utf16[..utf16.len().saturating_sub(1)]);
    let utf16_ok = utf16.last() == Some(&0) && rt == chinese_udf.to_string_lossy();
    record(
        "utf16_chinese_user_data_dir",
        utf16_ok,
        format!("len_u16={} path={}", utf16.len(), chinese_udf.display()),
    );

    // 6. JS bridge command parsing (all 7+ actions)
    let bridge_cases = [
        ("collapse", BridgeCommand::Collapse),
        (r#"{"cmd":"expand"}"#, BridgeCommand::Expand),
        (r#"{"cmd":"toggle_topmost"}"#, BridgeCommand::ToggleTopmost),
        (
            r#"{"cmd":"open_folder","path":"D:\\AI\\中文目录"}"#,
            BridgeCommand::OpenFolder {
                path: r"PUBLIC_FIXTURE_PATH".to_string(),
            },
        ),
        (
            r#"{"cmd":"copy_path","path":"D:\\AI\\测试.eext"}"#,
            BridgeCommand::CopyPath {
                path: r"PUBLIC_FIXTURE_PATH".to_string(),
            },
        ),
        ("minimize", BridgeCommand::Minimize),
        ("close", BridgeCommand::Close),
    ];
    let bridge_ok = bridge_cases
        .iter()
        .all(|(input, expected)| parse_bridge_message(input).as_ref() == Ok(expected));
    record(
        "js_bridge_commands",
        bridge_ok,
        format!("cases={}", bridge_cases.len()),
    );

    // 7. COM handler AddRef/Release/QueryInterface contract
    record(
        "com_handler_refcount",
        self_test_com_handler_refcount(),
        "AddRef/Release/QI verified".to_string(),
    );

    // 8. Window class registration + hidden create/destroy + 0 residual windows
    let hidden_ok = match register_host_class() {
        Ok(class_w) => {
            let hinst = unsafe { crate::win32_ffi::GetModuleHandleW(ptr::null()) };
            let title_w = to_wide_null("GPURouter-SelfTest-Hidden");
            let mut state = Box::new(AppState::new(HostConfig::default()));
            let geo = compute_dock_geometry(wa, dpi.system_dpi);
            let hwnd = unsafe {
                crate::win32_ffi::CreateWindowExW(
                    WS_EX_TOOLWINDOW,
                    class_w.as_ptr(),
                    title_w.as_ptr(),
                    WS_POPUP | WS_CLIPCHILDREN,
                    geo.expanded.x,
                    geo.expanded.y,
                    geo.expanded.width,
                    geo.expanded.height,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    hinst,
                    (&mut *state as *mut AppState) as *mut std::ffi::c_void,
                )
            };
            let created = !hwnd.is_null();
            let mut corners_ok = false;
            let mut icon_found = false;
            if created {
                state.hwnd = hwnd;
    HOST_HWND.store(hwnd as usize, Ordering::Release);
                corners_ok = square_window_corners(hwnd);
                if let Some(ico) = resolve_brand_icon_path() {
                    icon_found = apply_window_icon_from_file(hwnd, &ico);
                }
                unsafe {
                    crate::win32_ffi::DestroyWindow(hwnd);
                    // Drain WM_DESTROY / WM_QUIT without blocking.
                    let mut msg = std::mem::zeroed::<MSG>();
                    while crate::win32_ffi::PeekMessageW(
                        &mut msg,
                        ptr::null_mut(),
                        0,
                        0,
                        crate::win32_ffi::PM_REMOVE,
                    ) != 0
                    {}
                }
            }
            let alive_after: BOOL = if created {
                unsafe { crate::win32_ffi::IsWindow(hwnd) }
            } else {
                1
            };
            let residual = unsafe { crate::win32_ffi::FindWindowW(class_w.as_ptr(), title_w.as_ptr()) };
            drop(state);
            let unregistered = unsafe { crate::win32_ffi::UnregisterClassW(class_w.as_ptr(), hinst) };
            record(
                "window_class_hidden_lifecycle",
                created && alive_after == 0 && residual.is_null(),
                format!(
                    "created={created} destroyed={} residual_null={} dwm_square={corners_ok} icon_applied={icon_found} unregistered={}",
                    alive_after == 0,
                    residual.is_null(),
                    unregistered != 0
                ),
            );
            true
        }
        Err(e) => {
            record("window_class_hidden_lifecycle", false, e);
            false
        }
    };
    let _ = hidden_ok;

    // 9. AUMID helper + LOGO asset check
    let aumid_ok = set_app_user_model_id(APP_AUMID);
    let ico_path = resolve_brand_icon_path();
    record(
        "aumid_and_logo_asset",
        aumid_ok,
        format!(
            "aumid={APP_AUMID} ok={aumid_ok} ico={}",
            ico_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "none".to_string())
        ),
    );

    SelfTestResult {
        passed,
        failed,
        lines,
    }
}
