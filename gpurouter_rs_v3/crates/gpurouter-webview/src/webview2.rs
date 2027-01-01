//! Dynamic Edge WebView2 loader, minimal COM vtable bindings, and JS<->Native bridge.
//!
//! Strictly zero external dependencies. Supports two runtime loading paths:
//! 1. `WebView2Loader.dll` (`CreateCoreWebView2EnvironmentWithOptions` /
//!    `GetAvailableCoreWebView2BrowserVersionString`) when placed beside the exe,
//!    specified via `GPUROUTER_WEBVIEW2_LOADER`, or present on `PATH`.
//! 2. Direct `EmbeddedBrowserWebView.dll` discovery via the official Edge WebView2
//!    Client GUID `{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}` in the Windows registry
//!    (`CreateWebViewEnvironmentWithOptionsInternal`) — requires zero bundled DLLs.
//!
//! COM IIDs and vtable indices match Microsoft's official `Microsoft.Web.WebView2.Core.dll`.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use crate::win32_ffi::{
    current_exe_dir, from_wide_ptr, path_to_wide_null, reg_query_sz, to_wide_null, CoTaskMemFree,
    DynamicLibrary, BOOL, GUID, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, HRESULT, HWND, IID_IUNKNOWN,
    LPCWSTR, LPWSTR, RECT, E_NOINTERFACE, E_POINTER, S_OK,
};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

pub const DEFAULT_TARGET_URL: &str = "http://127.0.0.1:8765/";

/// Official Evergreen Edge WebView2 Runtime client GUID.
pub const WEBVIEW2_CLIENT_GUID: &str = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}";
/// Official Microsoft Edge WebView2 Evergreen Runtime download page.
pub const WEBVIEW2_DOWNLOAD_URL: &str =
    "https://developer.microsoft.com/zh-cn/microsoft-edge/webview2/#download-section";

/// Format a clear Chinese fallback dialog message when WebView2 Runtime is missing
/// or fails COM initialization, directing the user to both the official Evergreen
/// installer and the local browser Web UI URL.
pub fn format_webview2_fallback_message(detail: &str, server_url: &str) -> String {
    let clean_url = if server_url.trim().is_empty() {
        DEFAULT_TARGET_URL
    } else {
        server_url.trim()
    };
    let clean_detail = if detail.trim().is_empty() {
        "未检测到 Microsoft Edge WebView2 Runtime 或 COM 初始化失败"
    } else {
        detail.trim()
    };
    format!(
        "无法初始化内嵌侧边栏（Microsoft Edge WebView2 Runtime 缺失或初始化失败）。\n\n\
         解决方案 1（推荐）：安装微软官方 WebView2 Evergreen 运行时：\n\
         {WEBVIEW2_DOWNLOAD_URL}\n\n\
         解决方案 2（立即可用）：本地服务仍在后台运行，请直接在任意浏览器中打开以下地址使用完整 Web 界面：\n\
         {clean_url}\n\n\
         技术详情：{clean_detail}"
    )
}

// Exact COM IIDs verified against Microsoft.Web.WebView2.Core.dll metadata.
pub const IID_CORE_WEBVIEW2_ENVIRONMENT: GUID =
    GUID::new(0xb96d_755e, 0x0319, 0x4e92, [0xa2, 0x96, 0x23, 0x43, 0x6f, 0x46, 0xa1, 0xfc]);
pub const IID_CORE_WEBVIEW2_CONTROLLER: GUID =
    GUID::new(0x4d00_c0d1, 0x9434, 0x4eb6, [0x80, 0x78, 0x86, 0x97, 0xa5, 0x60, 0x33, 0x4f]);
pub const IID_CORE_WEBVIEW2: GUID =
    GUID::new(0x76ec_eacb, 0x0462, 0x4d94, [0xac, 0x83, 0x42, 0x3a, 0x67, 0x93, 0x77, 0x5e]);
pub const IID_ENV_COMPLETED_HANDLER: GUID =
    GUID::new(0x4e8a_3389, 0xc9d8, 0x4bd2, [0xb6, 0xb5, 0x12, 0x4f, 0xee, 0x6c, 0xc1, 0x4d]);
pub const IID_CTRL_COMPLETED_HANDLER: GUID =
    GUID::new(0x6c48_19f3, 0xc9b7, 0x4260, [0x81, 0x27, 0xc9, 0xf5, 0xbd, 0xe7, 0xf6, 0x8c]);
pub const IID_WEB_MSG_RECEIVED_HANDLER: GUID =
    GUID::new(0x5721_3f19, 0x00e6, 0x49fa, [0x8e, 0x07, 0x89, 0x8e, 0xa0, 0x1e, 0xcb, 0xd2]);

/// JavaScript compatibility bridge injected into every created document so
/// `sidebar.html` (which calls `window.pywebview.api.*`) works unmodified
/// over `window.chrome.webview.postMessage(...)`.
pub const COMPAT_BRIDGE_JS: &str = r#"(function(){
  if (window.__gpurouterNativeBridgeInstalled) return;
  window.__gpurouterNativeBridgeInstalled = true;
  function post(cmd, extra) {
    try {
      if (window.chrome && window.chrome.webview && window.chrome.webview.postMessage) {
        var msg = Object.assign({ cmd: cmd }, extra || {});
        window.chrome.webview.postMessage(msg);
      }
    } catch (_) {}
  }
  window.gpurouterNativeBridge = { post: post };
  if (!window.pywebview) {
    window.pywebview = {
      api: {
        collapse: function(){ post("collapse"); return Promise.resolve({ ok: true, path: "native_resize" }); },
        expand: function(){ post("expand"); return Promise.resolve({ ok: true, path: "native_resize" }); },
        toggleCollapse: function(){ post("toggle_collapse"); return Promise.resolve({ ok: true }); },
        toggle_collapse: function(){ post("toggle_collapse"); return Promise.resolve({ ok: true }); },
        toggleTopmost: function(){ post("toggle_topmost"); return Promise.resolve({ ok: true }); },
        toggle_topmost: function(){ post("toggle_topmost"); return Promise.resolve({ ok: true }); },
        focus: function(){ post("focus"); return Promise.resolve({ ok: true }); },
        layout: function(){ post("layout"); return Promise.resolve({ ok: true, desktop_sidebar: true, topmost: true }); },
        openFolder: function(p){ post("open_folder", { path: String(p || "") }); return Promise.resolve({ ok: true }); },
        open_folder: function(p){ post("open_folder", { path: String(p || "") }); return Promise.resolve({ ok: true }); },
        copyPath: function(p){ post("copy_path", { path: String(p || "") }); return Promise.resolve({ ok: true }); },
        copy_path: function(p){ post("copy_path", { path: String(p || "") }); return Promise.resolve({ ok: true }); },
        minimize: function(){ post("minimize"); return Promise.resolve({ ok: true }); },
        close: function(){ post("close"); return Promise.resolve({ ok: true }); },
        quit: function(){ post("close"); return Promise.resolve({ ok: true }); }
      }
    };
  }
  window.dispatchEvent(new Event("pywebviewready"));
})();"#;

/// Compact HTML for the collapsed slim LOGO handle bar (LOGO-only, zero company text).
pub const SLIM_HANDLE_HTML: &str = r##"<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<style>
  html,body{margin:0;padding:0;width:100%;height:100%;overflow:hidden;
    background:#F3F3F3;color:#262626;font-family:'Microsoft YaHei',sans-serif;user-select:none}
  body{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;
    cursor:pointer;border:1px solid #D1D1D1;box-sizing:border-box}
  body:hover{background:#E8EEF8;border-color:#2563EB}
  svg{width:18px;height:18px;display:block}
  span{writing-mode:vertical-rl;font-size:11px;letter-spacing:2px}
  @media (prefers-color-scheme:dark){
    html,body{background:#202020;color:#E5E5E5}
    body{border-color:#4A4A4A}
    body:hover{background:#2C3548;border-color:#60A5FA}
  }
</style></head>
<body title="展开 GPURouter" onclick="try{window.chrome.webview.postMessage({cmd:'expand'})}catch(e){}">
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9" aria-label="GPURouter">
    <g fill="#c8c8c8">
      <circle cx="1.5" cy="1.5" r="0.25"/><circle cx="2.5" cy="1.5" r="0.25"/><circle cx="3.5" cy="1.5" r="0.25"/><circle cx="4.5" cy="1.5" r="0.25"/><circle cx="6.5" cy="1.5" r="0.25"/><circle cx="7.5" cy="1.5" r="0.25"/>
      <circle cx="1.5" cy="2.5" r="0.25"/><circle cx="2.5" cy="2.5" r="0.25"/><circle cx="3.5" cy="2.5" r="0.25"/><circle cx="4.5" cy="2.5" r="0.25"/><circle cx="6.5" cy="2.5" r="0.25"/><circle cx="7.5" cy="2.5" r="0.25"/>
      <circle cx="1.5" cy="3.5" r="0.25"/><circle cx="2.5" cy="3.5" r="0.25"/><circle cx="3.5" cy="3.5" r="0.25"/><circle cx="4.5" cy="3.5" r="0.25"/><circle cx="6.5" cy="3.5" r="0.25"/><circle cx="7.5" cy="3.5" r="0.25"/>
      <circle cx="1.5" cy="5.5" r="0.25"/><circle cx="2.5" cy="5.5" r="0.25"/><circle cx="3.5" cy="5.5" r="0.25"/><circle cx="6.5" cy="5.5" r="0.25"/><circle cx="7.5" cy="5.5" r="0.25"/>
      <circle cx="1.5" cy="6.5" r="0.25"/><circle cx="2.5" cy="6.5" r="0.25"/><circle cx="3.5" cy="6.5" r="0.25"/><circle cx="6.5" cy="6.5" r="0.25"/><circle cx="7.5" cy="6.5" r="0.25"/>
      <circle cx="1.5" cy="7.5" r="0.25"/><circle cx="2.5" cy="7.5" r="0.25"/><circle cx="3.5" cy="7.5" r="0.25"/><circle cx="4.5" cy="7.5" r="0.25"/><circle cx="6.5" cy="7.5" r="0.25"/><circle cx="7.5" cy="7.5" r="0.25"/>
    </g>
    <g fill="currentColor">
      <circle cx="5.5" cy="1.5" r="0.39"/><circle cx="5.5" cy="2.5" r="0.39"/><circle cx="5.5" cy="3.5" r="0.39"/>
      <circle cx="1.5" cy="4.5" r="0.39"/><circle cx="2.5" cy="4.5" r="0.39"/><circle cx="3.5" cy="4.5" r="0.39"/>
      <circle cx="4.5" cy="4.5" r="0.39"/><circle cx="5.5" cy="4.5" r="0.39"/><circle cx="6.5" cy="4.5" r="0.39"/><circle cx="7.5" cy="4.5" r="0.39"/>
      <circle cx="4.5" cy="5.5" r="0.39"/><circle cx="5.5" cy="5.5" r="0.39"/><circle cx="4.5" cy="6.5" r="0.39"/><circle cx="5.5" cy="6.5" r="0.39"/><circle cx="5.5" cy="7.5" r="0.39"/>
    </g>
  </svg>
  <span>« 展开</span>
</body></html>"##;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoaderMode {
    WebView2Loader,
    EmbeddedBrowserDirect,
}

impl LoaderMode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            LoaderMode::WebView2Loader => "WebView2Loader.dll",
            LoaderMode::EmbeddedBrowserDirect => "EmbeddedBrowserWebView.dll (direct)",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WebView2RuntimeInfo {
    pub mode: LoaderMode,
    pub version: String,
    pub dll_path: PathBuf,
    pub has_create_env: bool,
    pub has_get_version: bool,
    pub loader_dll_found: Option<PathBuf>,
}

/// Resolve the UTF-16 safe `UserDataFolder` (supports Chinese usernames and spaces).
pub fn resolve_user_data_folder(override_path: Option<&Path>) -> PathBuf {
    if let Some(p) = override_path {
        return p.to_path_buf();
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local_app_data)
            .join("GPURouter")
            .join("WebView2");
    }
    if let Some(tmp) = std::env::var_os("TEMP") {
        return PathBuf::from(tmp).join("GPURouter").join("WebView2");
    }
    PathBuf::from("GPURouter_WebView2")
}

/// Encode `UserDataFolder` into NUL-terminated UTF-16 (`PCWSTR`).
pub fn encode_user_data_folder_utf16(path: &Path) -> Vec<u16> {
    path_to_wide_null(path)
}

/// Query installed Edge WebView2 Runtime version & directory via official registry keys.
pub fn discover_edge_webview2_runtime() -> Option<(String, PathBuf)> {
    let subkeys = [
        format!(r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_CLIENT_GUID}"),
        format!(r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_CLIENT_GUID}"),
    ];
    for (root, subkey) in [
        (HKEY_LOCAL_MACHINE, &subkeys[0]),
        (HKEY_CURRENT_USER, &subkeys[1]),
        (HKEY_LOCAL_MACHINE, &subkeys[1]),
    ] {
        if let (Some(pv), Some(loc)) = (
            reg_query_sz(root, subkey, "pv"),
            reg_query_sz(root, subkey, "location"),
        ) {
            if pv.is_empty() || pv == "0.0.0.0" {
                continue;
            }
            let dll = PathBuf::from(&loc)
                .join(&pv)
                .join("EBWebView")
                .join("x64")
                .join("EmbeddedBrowserWebView.dll");
            if dll.is_file() {
                return Some((pv, dll));
            }
        }
    }
    None
}

/// Locate an optional `WebView2Loader.dll` without downloading or hardcoding Python paths.
pub fn discover_webview2_loader_dll() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(custom) = std::env::var("GPUROUTER_WEBVIEW2_LOADER") {
        if !custom.trim().is_empty() {
            candidates.push(PathBuf::from(custom.trim()));
        }
    }
    if let Some(dir) = current_exe_dir() {
        candidates.push(dir.join("WebView2Loader.dll"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("WebView2Loader.dll"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Probe WebView2 runtime availability and verify entry-point symbol resolution.
pub fn probe_runtime() -> Result<WebView2RuntimeInfo, String> {
    let loader_candidate = discover_webview2_loader_dll();

    // Path 1: explicit WebView2Loader.dll if present next to exe / env var.
    if let Some(ref loader_path) = loader_candidate {
        if let Ok(lib) = DynamicLibrary::load_path(loader_path) {
            let has_create = lib
                .get_proc(b"CreateCoreWebView2EnvironmentWithOptions\0")
                .is_some();
            let has_get_ver = lib
                .get_proc(b"GetAvailableCoreWebView2BrowserVersionString\0")
                .is_some();
            if has_create {
                let mut version = String::from("unknown");
                if let Some(proc_ptr) = lib.get_proc(b"GetAvailableCoreWebView2BrowserVersionString\0") {
                    type FnGetVer = unsafe extern "system" fn(LPCWSTR, *mut LPWSTR) -> HRESULT;
                    let func: FnGetVer = unsafe { std::mem::transmute(proc_ptr) };
                    let mut ver_ptr: LPWSTR = ptr::null_mut();
                    let hr = unsafe { func(ptr::null(), &mut ver_ptr) };
                    if hr == S_OK && !ver_ptr.is_null() {
                        version = unsafe { from_wide_ptr(ver_ptr) };
                        unsafe { CoTaskMemFree(ver_ptr as *mut c_void) };
                    }
                }
                return Ok(WebView2RuntimeInfo {
                    mode: LoaderMode::WebView2Loader,
                    version,
                    dll_path: loader_path.clone(),
                    has_create_env: true,
                    has_get_version: has_get_ver,
                    loader_dll_found: loader_candidate,
                });
            }
        }
    }

    // Path 2: direct EmbeddedBrowserWebView.dll via registry (zero external DLL required).
    if let Some((version, dll_path)) = discover_edge_webview2_runtime() {
        let lib = DynamicLibrary::load_path(&dll_path)?;
        let has_create = lib
            .get_proc(b"CreateWebViewEnvironmentWithOptionsInternal\0")
            .is_some();
        if !has_create {
            return Err(format!(
                "EmbeddedBrowserWebView.dll missing CreateWebViewEnvironmentWithOptionsInternal: {}",
                dll_path.display()
            ));
        }
        return Ok(WebView2RuntimeInfo {
            mode: LoaderMode::EmbeddedBrowserDirect,
            version,
            dll_path,
            has_create_env: true,
            has_get_version: true,
            loader_dll_found: loader_candidate,
        });
    }

    Err("No Edge WebView2 runtime or WebView2Loader.dll found on this machine".to_string())
}

// ---------------------------------------------------------------------------
// Minimal COM VTable Definitions (IUnknown + WebView2 Core interfaces)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct IUnknownVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
pub struct ComObject {
    pub vtbl: *const IUnknownVtbl,
}

/// Release a COM interface pointer safely (no-op if null).
pub unsafe fn com_release(ptr: *mut c_void) {
    if !ptr.is_null() {
        let obj = ptr as *mut ComObject;
        ((*(*obj).vtbl).release)(ptr);
    }
}

#[repr(C)]
pub struct ICoreWebView2EnvironmentVtbl {
    pub base: IUnknownVtbl,
    pub create_controller: unsafe extern "system" fn(*mut c_void, HWND, *mut c_void) -> HRESULT,
    pub create_web_resource_response:
        unsafe extern "system" fn(*mut c_void, *mut c_void, i32, LPCWSTR, LPCWSTR, *mut *mut c_void) -> HRESULT,
    pub get_browser_version_string: unsafe extern "system" fn(*mut c_void, *mut LPWSTR) -> HRESULT,
    pub add_new_browser_version_available:
        unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    pub remove_new_browser_version_available:
        unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
}

#[repr(C)]
pub struct ICoreWebView2ControllerVtbl {
    pub base: IUnknownVtbl,
    pub get_is_visible: unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_is_visible: unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
    pub get_bounds: unsafe extern "system" fn(*mut c_void, *mut RECT) -> HRESULT,
    pub put_bounds: unsafe extern "system" fn(*mut c_void, RECT) -> HRESULT,
    pub get_zoom_factor: unsafe extern "system" fn(*mut c_void, *mut f64) -> HRESULT,
    pub put_zoom_factor: unsafe extern "system" fn(*mut c_void, f64) -> HRESULT,
    pub add_zoom_factor_changed:
        unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    pub remove_zoom_factor_changed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    pub set_bounds_and_zoom_factor: unsafe extern "system" fn(*mut c_void, RECT, f64) -> HRESULT,
    pub move_focus: unsafe extern "system" fn(*mut c_void, i32) -> HRESULT,
    pub add_move_focus_requested:
        unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    pub remove_move_focus_requested: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    pub add_got_focus: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    pub remove_got_focus: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    pub add_lost_focus: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    pub remove_lost_focus: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    pub add_accelerator_key_pressed:
        unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    pub remove_accelerator_key_pressed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    pub get_parent_window: unsafe extern "system" fn(*mut c_void, *mut HWND) -> HRESULT,
    pub put_parent_window: unsafe extern "system" fn(*mut c_void, HWND) -> HRESULT,
    pub notify_parent_window_position_changed: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    pub close: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    pub get_core_webview2: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
pub struct ICoreWebView2SettingsVtbl {
    pub base: IUnknownVtbl,
    pub get_is_script_enabled: unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_is_script_enabled: unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
    pub get_is_web_message_enabled: unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_is_web_message_enabled: unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
    pub get_are_default_script_dialogs_enabled:
        unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_are_default_script_dialogs_enabled:
        unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
    pub get_is_status_bar_enabled: unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_is_status_bar_enabled: unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
    pub get_are_dev_tools_enabled: unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_are_dev_tools_enabled: unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
    pub get_are_default_context_menus_enabled:
        unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_are_default_context_menus_enabled:
        unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
    pub get_are_host_objects_allowed:
        unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_are_host_objects_allowed: unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
    pub get_is_zoom_control_enabled:
        unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_is_zoom_control_enabled: unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
    pub get_is_built_in_error_page_enabled:
        unsafe extern "system" fn(*mut c_void, *mut BOOL) -> HRESULT,
    pub put_is_built_in_error_page_enabled:
        unsafe extern "system" fn(*mut c_void, BOOL) -> HRESULT,
}

#[repr(C)]
pub struct ICoreWebView2WebMessageReceivedEventArgsVtbl {
    pub base: IUnknownVtbl,
    pub get_source: unsafe extern "system" fn(*mut c_void, *mut LPWSTR) -> HRESULT,
    pub get_web_message_as_json: unsafe extern "system" fn(*mut c_void, *mut LPWSTR) -> HRESULT,
    pub try_get_web_message_as_string:
        unsafe extern "system" fn(*mut c_void, *mut LPWSTR) -> HRESULT,
}

/// Prefix of `ICoreWebView2Vtbl` up through slot 35 (`remove_WebMessageReceived`).
#[repr(C)]
pub struct ICoreWebView2Vtbl {
    pub base: IUnknownVtbl,
    pub get_settings: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT, // [3]
    pub get_source: unsafe extern "system" fn(*mut c_void, *mut LPWSTR) -> HRESULT,         // [4]
    pub navigate: unsafe extern "system" fn(*mut c_void, LPCWSTR) -> HRESULT,               // [5]
    pub navigate_to_string: unsafe extern "system" fn(*mut c_void, LPCWSTR) -> HRESULT,     // [6]
    pub _reserved_7_to_26: [*const c_void; 20],
    pub add_script_to_execute_on_document_created:
        unsafe extern "system" fn(*mut c_void, LPCWSTR, *mut c_void) -> HRESULT,            // [27]
    pub remove_script_to_execute_on_document_created:
        unsafe extern "system" fn(*mut c_void, LPCWSTR) -> HRESULT,                         // [28]
    pub execute_script:
        unsafe extern "system" fn(*mut c_void, LPCWSTR, *mut c_void) -> HRESULT,            // [29]
    pub capture_preview:
        unsafe extern "system" fn(*mut c_void, i32, *mut c_void, *mut c_void) -> HRESULT,   // [30]
    pub reload: unsafe extern "system" fn(*mut c_void) -> HRESULT,                          // [31]
    pub post_web_message_as_json:
        unsafe extern "system" fn(*mut c_void, LPCWSTR) -> HRESULT,                         // [32]
    pub post_web_message_as_string:
        unsafe extern "system" fn(*mut c_void, LPCWSTR) -> HRESULT,                         // [33]
    pub add_web_message_received:
        unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,           // [34]
    pub remove_web_message_received:
        unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,                             // [35]
}

// ---------------------------------------------------------------------------
// Generic Ref-Counted COM Event/Completion Handlers
// ---------------------------------------------------------------------------

#[repr(C)]
struct HandlerVtbl {
    base: IUnknownVtbl,
    invoke: unsafe extern "system" fn(*mut c_void, isize, *mut c_void) -> HRESULT,
}

#[repr(C)]
struct ComCallbackHandler {
    vtbl: *const HandlerVtbl,
    ref_count: AtomicU32,
    iid: GUID,
    ctx: *mut c_void,
    cb: fn(*mut c_void, isize, *mut c_void),
    drop_ctx: Option<fn(*mut c_void)>,
}

unsafe extern "system" fn handler_qi(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    *ppv = ptr::null_mut();
    if riid.is_null() {
        return E_NOINTERFACE;
    }
    let me = &*(this as *const ComCallbackHandler);
    let wanted = *riid;
    if wanted == IID_IUNKNOWN || wanted == me.iid {
        *ppv = this;
        handler_add_ref(this);
        return S_OK;
    }
    E_NOINTERFACE
}

unsafe extern "system" fn handler_add_ref(this: *mut c_void) -> u32 {
    let me = &*(this as *const ComCallbackHandler);
    me.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn handler_release(this: *mut c_void) -> u32 {
    let me = &*(this as *const ComCallbackHandler);
    let prev = me.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let boxed = Box::from_raw(this as *mut ComCallbackHandler);
        if let Some(dtor) = boxed.drop_ctx {
            dtor(boxed.ctx);
        }
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn handler_invoke(
    this: *mut c_void,
    arg1: isize,
    arg2: *mut c_void,
) -> HRESULT {
    let me = &*(this as *const ComCallbackHandler);
    (me.cb)(me.ctx, arg1, arg2);
    S_OK
}

static HANDLER_VTBL: HandlerVtbl = HandlerVtbl {
    base: IUnknownVtbl {
        query_interface: handler_qi,
        add_ref: handler_add_ref,
        release: handler_release,
    },
    invoke: handler_invoke,
};

fn new_com_handler(
    iid: GUID,
    ctx: *mut c_void,
    cb: fn(*mut c_void, isize, *mut c_void),
    drop_ctx: Option<fn(*mut c_void)>,
) -> *mut c_void {
    let boxed = Box::new(ComCallbackHandler {
        vtbl: &HANDLER_VTBL,
        ref_count: AtomicU32::new(1),
        iid,
        ctx,
        cb,
        drop_ctx,
    });
    Box::into_raw(boxed) as *mut c_void
}

/// Live WebView2 host holding runtime DLL, environment, controller, and core interface.
pub struct WebView2Host {
    runtime_lib: DynamicLibrary,
    pub info: WebView2RuntimeInfo,
    environment: *mut c_void,
    controller: *mut c_void,
    webview: *mut c_void,
    msg_token: i64,
}

impl WebView2Host {
    /// Start asynchronous WebView2 environment creation; `on_env` fires on the UI thread.
    ///
    /// # Safety
    /// `callback_ctx` must remain valid until `on_env` finishes executing.
    pub unsafe fn create_environment_async(
        user_data_folder: &Path,
        callback_ctx: *mut c_void,
        on_env: fn(*mut c_void, HRESULT, *mut c_void),
    ) -> Result<(DynamicLibrary, WebView2RuntimeInfo), String> {
        let info = probe_runtime()?;
        let lib = DynamicLibrary::load_path(&info.dll_path)?;
        let udf_w = encode_user_data_folder_utf16(user_data_folder);
        let _ = std::fs::create_dir_all(user_data_folder);

        // Adapt typed callback into the generic handler thunk.
        struct EnvThunk {
            ctx: *mut c_void,
            on_env: fn(*mut c_void, HRESULT, *mut c_void),
        }
        let thunk = Box::into_raw(Box::new(EnvThunk {
            ctx: callback_ctx,
            on_env,
        }));
        fn trampoline(raw_thunk: *mut c_void, hr: isize, env_ptr: *mut c_void) {
            unsafe {
                let t = Box::from_raw(raw_thunk as *mut EnvThunk);
                (t.on_env)(t.ctx, hr as HRESULT, env_ptr);
            }
        }
        let handler = new_com_handler(
            IID_ENV_COMPLETED_HANDLER,
            thunk as *mut c_void,
            trampoline,
            None,
        );

        let hr = match info.mode {
            LoaderMode::WebView2Loader => {
                type FnCreate = unsafe extern "system" fn(
                    LPCWSTR,
                    LPCWSTR,
                    *mut c_void,
                    *mut c_void,
                ) -> HRESULT;
                let proc_ptr = lib
                    .get_proc(b"CreateCoreWebView2EnvironmentWithOptions\0")
                    .ok_or_else(|| "missing CreateCoreWebView2EnvironmentWithOptions".to_string())?;
                let func: FnCreate = std::mem::transmute(proc_ptr);
                func(ptr::null(), udf_w.as_ptr(), ptr::null_mut(), handler)
            }
            LoaderMode::EmbeddedBrowserDirect => {
                type FnCreateInternal = unsafe extern "system" fn(
                    BOOL,
                    i32,
                    LPCWSTR,
                    *mut c_void,
                    *mut c_void,
                ) -> HRESULT;
                let proc_ptr = lib
                    .get_proc(b"CreateWebViewEnvironmentWithOptionsInternal\0")
                    .ok_or_else(|| {
                        "missing CreateWebViewEnvironmentWithOptionsInternal".to_string()
                    })?;
                let func: FnCreateInternal = std::mem::transmute(proc_ptr);
                func(1, 0, udf_w.as_ptr(), ptr::null_mut(), handler)
            }
        };

        // Release caller's initial ref; WebView2 holds its own ref until completion.
        com_release(handler);

        if hr < 0 {
            return Err(format!("WebView2 environment creation failed: hr=0x{hr:08X}"));
        }
        Ok((lib, info))
    }

    /// Construct a host shell from an already loaded runtime DLL & info (used once env completes).
    pub fn from_env(runtime_lib: DynamicLibrary, info: WebView2RuntimeInfo, env: *mut c_void) -> Self {
        if !env.is_null() {
            unsafe {
                let obj = env as *mut ComObject;
                ((*(*obj).vtbl).add_ref)(env);
            }
        }
        Self {
            runtime_lib,
            info,
            environment: env,
            controller: ptr::null_mut(),
            webview: ptr::null_mut(),
            msg_token: 0,
        }
    }

    /// Request asynchronous controller creation on `parent_hwnd`.
    ///
    /// # Safety
    /// `callback_ctx` must remain valid until `on_ctrl` executes on the UI thread.
    pub unsafe fn create_controller_async(
        &self,
        parent_hwnd: HWND,
        callback_ctx: *mut c_void,
        on_ctrl: fn(*mut c_void, HRESULT, *mut c_void),
    ) -> Result<(), String> {
        if self.environment.is_null() {
            return Err("environment is null".to_string());
        }
        struct CtrlThunk {
            ctx: *mut c_void,
            on_ctrl: fn(*mut c_void, HRESULT, *mut c_void),
        }
        let thunk = Box::into_raw(Box::new(CtrlThunk {
            ctx: callback_ctx,
            on_ctrl,
        }));
        fn trampoline(raw_thunk: *mut c_void, hr: isize, ctrl_ptr: *mut c_void) {
            unsafe {
                let t = Box::from_raw(raw_thunk as *mut CtrlThunk);
                (t.on_ctrl)(t.ctx, hr as HRESULT, ctrl_ptr);
            }
        }
        let handler = new_com_handler(
            IID_CTRL_COMPLETED_HANDLER,
            thunk as *mut c_void,
            trampoline,
            None,
        );
        let vtbl = *(self.environment as *const *const ICoreWebView2EnvironmentVtbl);
        let hr = ((*vtbl).create_controller)(self.environment, parent_hwnd, handler);
        com_release(handler);
        if hr < 0 {
            return Err(format!("CreateCoreWebView2Controller failed: hr=0x{hr:08X}"));
        }
        Ok(())
    }

    /// Attach a created `ICoreWebView2Controller`, configure settings, inject JS bridge,
    /// register `WebMessageReceived`, and navigate to `url`.
    ///
    /// # Safety
    /// `msg_ctx` must outlive the `WebView2Host` (or until `Drop` unregisters the handler).
    pub unsafe fn attach_controller(
        &mut self,
        controller: *mut c_void,
        bounds: RECT,
        url: &str,
        msg_ctx: *mut c_void,
        on_msg: fn(*mut c_void, String),
    ) -> Result<(), String> {
        if controller.is_null() {
            return Err("controller is null".to_string());
        }
        let obj = controller as *mut ComObject;
        ((*(*obj).vtbl).add_ref)(controller);
        self.controller = controller;

        let ctrl_vtbl = *(controller as *const *const ICoreWebView2ControllerVtbl);
        let mut wv: *mut c_void = ptr::null_mut();
        let hr = ((*ctrl_vtbl).get_core_webview2)(controller, &mut wv);
        if hr < 0 || wv.is_null() {
            return Err(format!("get_CoreWebView2 failed: hr=0x{hr:08X}"));
        }
        self.webview = wv;

        // Configure safe defaults for a companion sidebar.
        let wv_vtbl = *(wv as *const *const ICoreWebView2Vtbl);
        let mut settings: *mut c_void = ptr::null_mut();
        if ((*wv_vtbl).get_settings)(wv, &mut settings) == S_OK && !settings.is_null() {
            let s_vtbl = *(settings as *const *const ICoreWebView2SettingsVtbl);
            let _ = ((*s_vtbl).put_is_script_enabled)(settings, 1);
            let _ = ((*s_vtbl).put_is_web_message_enabled)(settings, 1);
            let _ = ((*s_vtbl).put_is_status_bar_enabled)(settings, 0);
            let _ = ((*s_vtbl).put_are_host_objects_allowed)(settings, 0);
            let _ = ((*s_vtbl).put_is_zoom_control_enabled)(settings, 0);
            com_release(settings);
        }

        // Inject pywebview->chrome.webview compatibility bridge.
        let bridge_w = to_wide_null(COMPAT_BRIDGE_JS);
        let _ = ((*wv_vtbl).add_script_to_execute_on_document_created)(
            wv,
            bridge_w.as_ptr(),
            ptr::null_mut(),
        );

        // Wire WebMessageReceived callback.
        struct MsgThunk {
            ctx: *mut c_void,
            on_msg: fn(*mut c_void, String),
        }
        let thunk = Box::new(MsgThunk {
            ctx: msg_ctx,
            on_msg,
        });
        let thunk_ptr = Box::into_raw(thunk);
        fn msg_trampoline(raw_thunk: *mut c_void, _sender: isize, args: *mut c_void) {
            unsafe {
                if args.is_null() {
                    return;
                }
                let t = &*(raw_thunk as *const MsgThunk);
                let args_vtbl = *(args as *const *const ICoreWebView2WebMessageReceivedEventArgsVtbl);
                let mut msg_ptr: LPWSTR = ptr::null_mut();
                let hr_str = ((*args_vtbl).try_get_web_message_as_string)(args, &mut msg_ptr);
                let payload = if hr_str == S_OK && !msg_ptr.is_null() {
                    let s = from_wide_ptr(msg_ptr);
                    CoTaskMemFree(msg_ptr as *mut c_void);
                    s
                } else {
                    let mut json_ptr: LPWSTR = ptr::null_mut();
                    let hr_json = ((*args_vtbl).get_web_message_as_json)(args, &mut json_ptr);
                    if hr_json == S_OK && !json_ptr.is_null() {
                        let s = from_wide_ptr(json_ptr);
                        CoTaskMemFree(json_ptr as *mut c_void);
                        s
                    } else {
                        String::new()
                    }
                };
                if !payload.is_empty() {
                    (t.on_msg)(t.ctx, payload);
                }
            }
        }
        fn drop_msg_thunk(raw_thunk: *mut c_void) {
            if !raw_thunk.is_null() {
                unsafe {
                    drop(Box::from_raw(raw_thunk as *mut MsgThunk));
                }
            }
        }
        let handler = new_com_handler(
            IID_WEB_MSG_RECEIVED_HANDLER,
            thunk_ptr as *mut c_void,
            msg_trampoline,
            Some(drop_msg_thunk),
        );
        let mut token: i64 = 0;
        let _ = ((*wv_vtbl).add_web_message_received)(wv, handler, &mut token);
        self.msg_token = token;
        com_release(handler);

        self.set_bounds(bounds);
        self.set_visible(true);
        self.navigate(url);
        Ok(())
    }

    pub fn set_bounds(&self, bounds: RECT) {
        if self.controller.is_null() {
            return;
        }
        unsafe {
            let ctrl_vtbl = *(self.controller as *const *const ICoreWebView2ControllerVtbl);
            let _ = ((*ctrl_vtbl).put_bounds)(self.controller, bounds);
        }
    }

    pub fn set_visible(&self, visible: bool) {
        if self.controller.is_null() {
            return;
        }
        unsafe {
            let ctrl_vtbl = *(self.controller as *const *const ICoreWebView2ControllerVtbl);
            let _ = ((*ctrl_vtbl).put_is_visible)(self.controller, if visible { 1 } else { 0 });
        }
    }

    pub fn notify_parent_position_changed(&self) {
        if self.controller.is_null() {
            return;
        }
        unsafe {
            let ctrl_vtbl = *(self.controller as *const *const ICoreWebView2ControllerVtbl);
            let _ = ((*ctrl_vtbl).notify_parent_window_position_changed)(self.controller);
        }
    }

    pub fn navigate(&self, url: &str) {
        if self.webview.is_null() {
            return;
        }
        let wide = to_wide_null(url);
        unsafe {
            let wv_vtbl = *(self.webview as *const *const ICoreWebView2Vtbl);
            let _ = ((*wv_vtbl).navigate)(self.webview, wide.as_ptr());
        }
    }

    pub fn navigate_to_string(&self, html: &str) {
        if self.webview.is_null() {
            return;
        }
        let wide = to_wide_null(html);
        unsafe {
            let wv_vtbl = *(self.webview as *const *const ICoreWebView2Vtbl);
            let _ = ((*wv_vtbl).navigate_to_string)(self.webview, wide.as_ptr());
        }
    }

    pub fn execute_script(&self, js: &str) {
        if self.webview.is_null() {
            return;
        }
        let wide = to_wide_null(js);
        unsafe {
            let wv_vtbl = *(self.webview as *const *const ICoreWebView2Vtbl);
            let _ = ((*wv_vtbl).execute_script)(self.webview, wide.as_ptr(), ptr::null_mut());
        }
    }

    pub fn post_web_message_json(&self, json: &str) {
        if self.webview.is_null() {
            return;
        }
        let wide = to_wide_null(json);
        unsafe {
            let wv_vtbl = *(self.webview as *const *const ICoreWebView2Vtbl);
            let _ = ((*wv_vtbl).post_web_message_as_json)(self.webview, wide.as_ptr());
        }
    }

    pub fn runtime_lib(&self) -> &DynamicLibrary {
        &self.runtime_lib
    }
}

impl Drop for WebView2Host {
    fn drop(&mut self) {
        unsafe {
            if !self.webview.is_null() && self.msg_token != 0 {
                let wv_vtbl = *(self.webview as *const *const ICoreWebView2Vtbl);
                let _ = ((*wv_vtbl).remove_web_message_received)(self.webview, self.msg_token);
                self.msg_token = 0;
            }
            if !self.controller.is_null() {
                let ctrl_vtbl = *(self.controller as *const *const ICoreWebView2ControllerVtbl);
                let _ = ((*ctrl_vtbl).close)(self.controller);
                com_release(self.controller);
                self.controller = ptr::null_mut();
            }
            if !self.webview.is_null() {
                com_release(self.webview);
                self.webview = ptr::null_mut();
            }
            if !self.environment.is_null() {
                com_release(self.environment);
                self.environment = ptr::null_mut();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Dependency JS <-> Native Bridge Command Parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BridgeCommand {
    Collapse,
    Expand,
    ToggleCollapse,
    ToggleTopmost,
    Focus,
    Layout,
    OpenFolder { path: String },
    CopyPath { path: String },
    Minimize,
    Close,
}

/// Minimal JSON string value extractor (zero external crates).
/// Supports standard JSON escapes (`\"`, `\\`, `\/`, `\n`, `\r`, `\t`, `\uXXXX`).
fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&needle) {
        let after_key = search_from + rel + needle.len();
        let rest = json[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            if let Some(quoted) = val.strip_prefix('"') {
                return parse_json_string_literal(quoted);
            }
            return None;
        }
        search_from = after_key;
    }
    None
}

fn parse_json_string_literal(input: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = input.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\x08'),
                'f' => out.push('\x0C'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    let code = u16::from_str_radix(&hex, 16).ok()?;
                    if (0xD800..=0xDBFF).contains(&code) {
                        // Surrogate pair
                        if chars.next() == Some('\\') && chars.next() == Some('u') {
                            let mut low_hex = String::with_capacity(4);
                            for _ in 0..4 {
                                low_hex.push(chars.next()?);
                            }
                            let low = u16::from_str_radix(&low_hex, 16).ok()?;
                            let scalar = 0x10000
                                + (((code - 0xD800) as u32) << 10)
                                + ((low - 0xDC00) as u32);
                            if let Some(c) = char::from_u32(scalar) {
                                out.push(c);
                            }
                        }
                    } else if let Some(c) = char::from_u32(code as u32) {
                        out.push(c);
                    }
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

/// Parse a `window.chrome.webview.postMessage` payload (plain command string or JSON object).
pub fn parse_bridge_message(raw: &str) -> Result<BridgeCommand, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty bridge message".to_string());
    }

    let (cmd, path_arg) = if trimmed.starts_with('{') {
        let cmd_str = extract_json_string_field(trimmed, "cmd")
            .or_else(|| extract_json_string_field(trimmed, "action"))
            .or_else(|| extract_json_string_field(trimmed, "type"))
            .ok_or_else(|| format!("missing cmd/action/type field in: {trimmed}"))?;
        let path = extract_json_string_field(trimmed, "path")
            .or_else(|| extract_json_string_field(trimmed, "text"))
            .or_else(|| extract_json_string_field(trimmed, "url"))
            .unwrap_or_default();
        (cmd_str, path)
    } else if let Some(stripped) = trimmed.strip_prefix('"').and_then(parse_json_string_literal) {
        (stripped, String::new())
    } else if let Some((k, v)) = trimmed.split_once(':') {
        (k.trim().to_string(), v.trim().to_string())
    } else {
        (trimmed.to_string(), String::new())
    };

    match cmd.trim() {
        "collapse" => Ok(BridgeCommand::Collapse),
        "expand" => Ok(BridgeCommand::Expand),
        "toggle_collapse" | "toggleCollapse" => Ok(BridgeCommand::ToggleCollapse),
        "toggle_topmost" | "toggleTopmost" => Ok(BridgeCommand::ToggleTopmost),
        "focus" => Ok(BridgeCommand::Focus),
        "layout" => Ok(BridgeCommand::Layout),
        "open_folder" | "openFolder" => {
            if path_arg.is_empty() {
                Err("open_folder requires non-empty path".to_string())
            } else {
                Ok(BridgeCommand::OpenFolder { path: path_arg })
            }
        }
        "copy_path" | "copyPath" => {
            if path_arg.is_empty() {
                Err("copy_path requires non-empty path".to_string())
            } else {
                Ok(BridgeCommand::CopyPath { path: path_arg })
            }
        }
        "minimize" => Ok(BridgeCommand::Minimize),
        "close" | "quit" => Ok(BridgeCommand::Close),
        other => Err(format!("unknown bridge command: {other}")),
    }
}

/// Construct a test COM handler and verify refcounting (`AddRef`/`Release`/`QueryInterface`).
pub fn self_test_com_handler_refcount() -> bool {
    fn noop(_ctx: *mut c_void, _hr: isize, _obj: *mut c_void) {}
    let ptr = new_com_handler(IID_ENV_COMPLETED_HANDLER, ptr::null_mut(), noop, None);
    unsafe {
        let obj = ptr as *mut ComObject;
        let r2 = ((*(*obj).vtbl).add_ref)(ptr);
        let mut qi_out: *mut c_void = ptr::null_mut();
        let hr_ok = ((*(*obj).vtbl).query_interface)(ptr, &IID_ENV_COMPLETED_HANDLER, &mut qi_out);
        let qi_matched = hr_ok == S_OK && qi_out == ptr;
        if qi_matched {
            ((*(*obj).vtbl).release)(qi_out);
        }
        let mut qi_bad: *mut c_void = ptr;
        let hr_bad = ((*(*obj).vtbl).query_interface)(ptr, &IID_CORE_WEBVIEW2, &mut qi_bad);
        let qi_rejected = hr_bad == E_NOINTERFACE && qi_bad.is_null();
        let r1 = ((*(*obj).vtbl).release)(ptr);
        let r0 = ((*(*obj).vtbl).release)(ptr);
        r2 == 2 && qi_matched && qi_rejected && r1 == 1 && r0 == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_all_bridge_commands() {
        assert_eq!(parse_bridge_message("collapse").unwrap(), BridgeCommand::Collapse);
        assert_eq!(parse_bridge_message(r#"{"cmd":"expand"}"#).unwrap(), BridgeCommand::Expand);
        assert_eq!(
            parse_bridge_message(r#"{"action":"toggleTopmost"}"#).unwrap(),
            BridgeCommand::ToggleTopmost
        );
        assert_eq!(
            parse_bridge_message(r#"{"type":"toggle_collapse"}"#).unwrap(),
            BridgeCommand::ToggleCollapse
        );
        assert_eq!(
            parse_bridge_message(r#"{"cmd":"open_folder","path":"D:\\AI\\中文路径\\插件"}"#).unwrap(),
            BridgeCommand::OpenFolder {
                path: r"PUBLIC_FIXTURE_PATH".to_string()
            }
        );
        assert_eq!(
            parse_bridge_message(r#"{"cmd":"copy_path","path":"C:\\Users\\测试\\gpurouter.eext"}"#).unwrap(),
            BridgeCommand::CopyPath {
                path: r"C:\Users\测试\gpurouter.eext".to_string()
            }
        );
        assert_eq!(parse_bridge_message("minimize").unwrap(), BridgeCommand::Minimize);
        assert_eq!(parse_bridge_message("close").unwrap(), BridgeCommand::Close);
        assert_eq!(parse_bridge_message("quit").unwrap(), BridgeCommand::Close);
        assert_eq!(parse_bridge_message("focus").unwrap(), BridgeCommand::Focus);
        assert_eq!(parse_bridge_message("layout").unwrap(), BridgeCommand::Layout);
        assert!(parse_bridge_message(r#"{"cmd":"open_folder"}"#).is_err());
        assert!(parse_bridge_message(r#"{"cmd":"bogus"}"#).is_err());
    }

    #[test]
    fn unicode_escape_in_json_path() {
        let msg = r#"{"cmd":"copy_path","path":"C:\\Users\\\u6d4b\u8bd5\\ext.eext"}"#;
        assert_eq!(
            parse_bridge_message(msg).unwrap(),
            BridgeCommand::CopyPath {
                path: r"C:\Users\测试\ext.eext".to_string()
            }
        );
    }

    #[test]
    fn chinese_user_data_folder_utf16_roundtrip() {
        let p = Path::new(r"C:\Users\测试用户\AppData\Local\GPURouter\WebView2");
        let w = encode_user_data_folder_utf16(p);
        assert_eq!(w.last(), Some(&0));
        let roundtrip = String::from_utf16_lossy(&w[..w.len() - 1]);
        assert_eq!(roundtrip, r"C:\Users\测试用户\AppData\Local\GPURouter\WebView2");
    }

    #[test]
    fn com_handler_refcount_and_qi() {
        assert!(self_test_com_handler_refcount());
    }

    #[test]
    fn com_handler_drop_ctx_runs_on_zero_ref() {
        use std::sync::atomic::AtomicBool;
        fn noop(_ctx: *mut c_void, _hr: isize, _obj: *mut c_void) {}
        fn mark_dropped(ctx: *mut c_void) {
            unsafe {
                let flag = &*(ctx as *const AtomicBool);
                flag.store(true, Ordering::SeqCst);
            }
        }
        let dropped = AtomicBool::new(false);
        let ptr = new_com_handler(
            IID_WEB_MSG_RECEIVED_HANDLER,
            (&dropped as *const AtomicBool) as *mut c_void,
            noop,
            Some(mark_dropped),
        );
        unsafe {
            let obj = ptr as *mut ComObject;
            assert_eq!(((*(*obj).vtbl).add_ref)(ptr), 2);
            assert_eq!(((*(*obj).vtbl).release)(ptr), 1);
            assert!(!dropped.load(Ordering::SeqCst));
            assert_eq!(((*(*obj).vtbl).release)(ptr), 0);
            assert!(dropped.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn webview2_fallback_message_contains_chinese_guidance_and_browser_url() {
        let msg = format_webview2_fallback_message(
            "WebView2 runtime not found in registry",
            "http://127.0.0.1:8765/",
        );
        assert!(msg.contains("WebView2"));
        assert!(msg.contains("Evergreen"));
        assert!(msg.contains(WEBVIEW2_DOWNLOAD_URL));
        assert!(msg.contains("http://127.0.0.1:8765/"));
        assert!(msg.contains("浏览器"));
        assert!(msg.contains("WebView2 runtime not found in registry"));
    }
}
