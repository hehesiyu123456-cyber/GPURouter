//! Pure-Rust Win32 FFI bindings and safe RAII helpers (zero external crates).
//!
//! Libraries linked via standard Windows import libs:
//! `kernel32`, `user32`, `gdi32`, `shell32`, `ole32`, `dwmapi`, `advapi32`.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr;

pub type BOOL = i32;
pub type DWORD = u32;
pub type UINT = u32;
pub type WORD = u16;
pub type LONG = i32;
pub type ULONG = u32;
pub type LRESULT = isize;
pub type WPARAM = usize;
pub type LPARAM = isize;
pub type HRESULT = i32;
pub type ATOM = u16;
pub type COLORREF = u32;
pub type HWND = *mut c_void;
pub type HINSTANCE = *mut c_void;
pub type HMODULE = *mut c_void;
pub type HICON = *mut c_void;
pub type HCURSOR = *mut c_void;
pub type HBRUSH = *mut c_void;
pub type HMENU = *mut c_void;
pub type HDC = *mut c_void;
pub type HMONITOR = *mut c_void;
pub type HANDLE = *mut c_void;
pub type HGLOBAL = *mut c_void;
pub type HKEY = *mut c_void;
pub type HFONT = *mut c_void;
pub type HPEN = *mut c_void;
pub type LPCWSTR = *const u16;
pub type LPWSTR = *mut u16;
pub type LPCSTR = *const u8;
pub type FARPROC = Option<unsafe extern "system" fn() -> isize>;

pub const FALSE: BOOL = 0;
pub const TRUE: BOOL = 1;
pub const S_OK: HRESULT = 0;
pub const S_FALSE: HRESULT = 1;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

pub const ERROR_ALREADY_EXISTS: DWORD = 183;
pub const ERROR_SUCCESS: LONG = 0;

pub const CS_VREDRAW: UINT = 0x0001;
pub const CS_HREDRAW: UINT = 0x0002;

pub const WS_POPUP: DWORD = 0x8000_0000;
pub const WS_CLIPCHILDREN: DWORD = 0x0200_0000;
pub const WS_CLIPSIBLINGS: DWORD = 0x0400_0000;
pub const WS_VISIBLE: DWORD = 0x1000_0000;

pub const WS_EX_TOPMOST: DWORD = 0x0000_0008;
pub const WS_EX_TOOLWINDOW: DWORD = 0x0000_0080;

pub const SW_HIDE: i32 = 0;
pub const SW_SHOWNORMAL: i32 = 1;
pub const SW_SHOW: i32 = 5;
pub const SW_MINIMIZE: i32 = 6;
pub const SW_RESTORE: i32 = 9;

pub const HWND_TOPMOST: HWND = (-1isize) as HWND;
pub const HWND_NOTOPMOST: HWND = (-2isize) as HWND;

pub const SWP_NOSIZE: UINT = 0x0001;
pub const SWP_NOMOVE: UINT = 0x0002;
pub const SWP_NOZORDER: UINT = 0x0004;
pub const SWP_NOACTIVATE: UINT = 0x0010;
pub const SWP_SHOWWINDOW: UINT = 0x0040;
pub const SWP_HIDEWINDOW: UINT = 0x0080;

pub const WM_DESTROY: UINT = 0x0002;
pub const WM_MOVE: UINT = 0x0003;
pub const WM_SIZE: UINT = 0x0005;
pub const WM_SETFOCUS: UINT = 0x0007;
pub const WM_PAINT: UINT = 0x000F;
pub const WM_CLOSE: UINT = 0x0010;
pub const WM_QUIT: UINT = 0x0012;
pub const WM_ERASEBKGND: UINT = 0x0014;
pub const WM_SETICON: UINT = 0x0080;
pub const WM_NCCREATE: UINT = 0x0081;
pub const WM_LBUTTONUP: UINT = 0x0202;
pub const WM_DPICHANGED: UINT = 0x02E0;
pub const WM_APP: UINT = 0x8000;

pub const ICON_SMALL: WPARAM = 0;
pub const ICON_BIG: WPARAM = 1;
pub const IMAGE_ICON: UINT = 1;
pub const LR_LOADFROMFILE: UINT = 0x0010;
pub const IDC_ARROW: usize = 32512;
pub const IDC_HAND: usize = 32649;

pub const GWLP_USERDATA: i32 = -21;

pub const SPI_GETWORKAREA: UINT = 0x0030;
pub const MONITOR_DEFAULTTOPRIMARY: DWORD = 0x0000_0001;
pub const MONITOR_DEFAULTTONEAREST: DWORD = 0x0000_0002;

pub const DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: isize = -4;

pub const DWMWA_WINDOW_CORNER_PREFERENCE: DWORD = 33;
pub const DWMWCP_DONOTROUND: DWORD = 1;

pub const COINIT_APARTMENTTHREADED: DWORD = 0x2;

pub const GMEM_MOVEABLE: UINT = 0x0002;
pub const CF_UNICODETEXT: UINT = 13;

pub const TRANSPARENT_BK: i32 = 1;
pub const DT_CENTER: UINT = 0x0000_0001;
pub const DT_VCENTER: UINT = 0x0000_0004;
pub const DT_SINGLELINE: UINT = 0x0000_0020;

pub const HKEY_CURRENT_USER: HKEY = 0x8000_0001_usize as HKEY;
pub const HKEY_LOCAL_MACHINE: HKEY = 0x8000_0002_usize as HKEY;
pub const KEY_READ: DWORD = 0x20019;
pub const REG_SZ: DWORD = 1;
pub const REG_EXPAND_SZ: DWORD = 2;

pub const ATTACH_PARENT_PROCESS: DWORD = 0xFFFF_FFFF;
pub const STD_OUTPUT_HANDLE: DWORD = (-11i32) as DWORD;

pub const PM_REMOVE: UINT = 0x0001;

pub const PS_SOLID: i32 = 0;

pub const MB_OK: UINT = 0x0000_0000;
pub const MB_ICONERROR: UINT = 0x0000_0010;
pub const MB_ICONWARNING: UINT = 0x0000_0030;
pub const MB_TOPMOST: UINT = 0x0004_0000;

pub const FW_SEMIBOLD: i32 = 600;
pub const DEFAULT_CHARSET: DWORD = 1;
pub const CLEARTYPE_QUALITY: DWORD = 5;

pub type WNDPROC =
    Option<unsafe extern "system" fn(HWND, UINT, WPARAM, LPARAM) -> LRESULT>;
pub type WNDENUMPROC = Option<unsafe extern "system" fn(HWND, LPARAM) -> BOOL>;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RECT {
    pub left: LONG,
    pub top: LONG,
    pub right: LONG,
    pub bottom: LONG,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct POINT {
    pub x: LONG,
    pub y: LONG,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MSG {
    pub hwnd: HWND,
    pub message: UINT,
    pub wParam: WPARAM,
    pub lParam: LPARAM,
    pub time: DWORD,
    pub pt: POINT,
}

#[repr(C)]
pub struct WNDCLASSEXW {
    pub cbSize: UINT,
    pub style: UINT,
    pub lpfnWndProc: WNDPROC,
    pub cbClsExtra: i32,
    pub cbWndExtra: i32,
    pub hInstance: HINSTANCE,
    pub hIcon: HICON,
    pub hCursor: HCURSOR,
    pub hbrBackground: HBRUSH,
    pub lpszMenuName: LPCWSTR,
    pub lpszClassName: LPCWSTR,
    pub hIconSm: HICON,
}

#[repr(C)]
pub struct CREATESTRUCTW {
    pub lpCreateParams: *mut c_void,
    pub hInstance: HINSTANCE,
    pub hMenu: HMENU,
    pub hwndParent: HWND,
    pub cy: i32,
    pub cx: i32,
    pub y: i32,
    pub x: i32,
    pub style: LONG,
    pub lpszName: LPCWSTR,
    pub lpszClass: LPCWSTR,
    pub dwExStyle: DWORD,
}

#[repr(C)]
pub struct MONITORINFO {
    pub cbSize: DWORD,
    pub rcMonitor: RECT,
    pub rcWork: RECT,
    pub dwFlags: DWORD,
}

#[repr(C)]
pub struct PAINTSTRUCT {
    pub hdc: HDC,
    pub fErase: BOOL,
    pub rcPaint: RECT,
    pub fRestore: BOOL,
    pub fIncUpdate: BOOL,
    pub rgbReserved: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl GUID {
    pub const fn new(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
        Self {
            data1,
            data2,
            data3,
            data4,
        }
    }
}

pub const IID_IUNKNOWN: GUID =
    GUID::new(0x0000_0000, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);

#[link(name = "kernel32")]
extern "system" {
    pub fn GetModuleHandleW(lpModuleName: LPCWSTR) -> HMODULE;
    pub fn GetModuleFileNameW(hModule: HMODULE, lpFilename: LPWSTR, nSize: DWORD) -> DWORD;
    pub fn LoadLibraryW(lpLibFileName: LPCWSTR) -> HMODULE;
    pub fn FreeLibrary(hLibModule: HMODULE) -> BOOL;
    pub fn GetProcAddress(hModule: HMODULE, lpProcName: LPCSTR) -> FARPROC;
    pub fn GetLastError() -> DWORD;
    pub fn CreateMutexW(
        lpMutexAttributes: *mut c_void,
        bInitialOwner: BOOL,
        lpName: LPCWSTR,
    ) -> HANDLE;
    pub fn CloseHandle(hObject: HANDLE) -> BOOL;
    pub fn GlobalAlloc(uFlags: UINT, dwBytes: usize) -> HGLOBAL;
    pub fn GlobalLock(hMem: HGLOBAL) -> *mut c_void;
    pub fn GlobalUnlock(hMem: HGLOBAL) -> BOOL;
    pub fn GlobalFree(hMem: HGLOBAL) -> HGLOBAL;
    pub fn AttachConsole(dwProcessId: DWORD) -> BOOL;
    pub fn GetStdHandle(nStdHandle: DWORD) -> HANDLE;
    pub fn WriteFile(
        hFile: HANDLE,
        lpBuffer: *const c_void,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: *mut DWORD,
        lpOverlapped: *mut c_void,
    ) -> BOOL;
}

#[link(name = "user32")]
extern "system" {
    pub fn RegisterClassExW(lpwcx: *const WNDCLASSEXW) -> ATOM;
    pub fn UnregisterClassW(lpClassName: LPCWSTR, hInstance: HINSTANCE) -> BOOL;
    pub fn CreateWindowExW(
        dwExStyle: DWORD,
        lpClassName: LPCWSTR,
        lpWindowName: LPCWSTR,
        dwStyle: DWORD,
        X: i32,
        Y: i32,
        nWidth: i32,
        nHeight: i32,
        hWndParent: HWND,
        hMenu: HMENU,
        hInstance: HINSTANCE,
        lpParam: *mut c_void,
    ) -> HWND;
    pub fn DestroyWindow(hWnd: HWND) -> BOOL;
    pub fn IsWindow(hWnd: HWND) -> BOOL;
    pub fn DefWindowProcW(hWnd: HWND, Msg: UINT, wParam: WPARAM, lParam: LPARAM) -> LRESULT;
    pub fn PostQuitMessage(nExitCode: i32);
    pub fn PostMessageW(hWnd: HWND, Msg: UINT, wParam: WPARAM, lParam: LPARAM) -> BOOL;
    pub fn SendMessageW(hWnd: HWND, Msg: UINT, wParam: WPARAM, lParam: LPARAM) -> LRESULT;
    pub fn GetMessageW(
        lpMsg: *mut MSG,
        hWnd: HWND,
        wMsgFilterMin: UINT,
        wMsgFilterMax: UINT,
    ) -> BOOL;
    pub fn PeekMessageW(
        lpMsg: *mut MSG,
        hWnd: HWND,
        wMsgFilterMin: UINT,
        wMsgFilterMax: UINT,
        wRemoveMsg: UINT,
    ) -> BOOL;
    pub fn TranslateMessage(lpMsg: *const MSG) -> BOOL;
    pub fn DispatchMessageW(lpMsg: *const MSG) -> LRESULT;
    pub fn ShowWindow(hWnd: HWND, nCmdShow: i32) -> BOOL;
    pub fn UpdateWindow(hWnd: HWND) -> BOOL;
    pub fn SetWindowPos(
        hWnd: HWND,
        hWndInsertAfter: HWND,
        X: i32,
        Y: i32,
        cx: i32,
        cy: i32,
        uFlags: UINT,
    ) -> BOOL;
    pub fn SetForegroundWindow(hWnd: HWND) -> BOOL;
    pub fn GetClientRect(hWnd: HWND, lpRect: *mut RECT) -> BOOL;
    pub fn GetWindowRect(hWnd: HWND, lpRect: *mut RECT) -> BOOL;
    pub fn SetWindowLongPtrW(hWnd: HWND, nIndex: i32, dwNewLong: isize) -> isize;
    pub fn GetWindowLongPtrW(hWnd: HWND, nIndex: i32) -> isize;
    pub fn InvalidateRect(hWnd: HWND, lpRect: *const RECT, bErase: BOOL) -> BOOL;
    pub fn BeginPaint(hWnd: HWND, lpPaint: *mut PAINTSTRUCT) -> HDC;
    pub fn EndPaint(hWnd: HWND, lpPaint: *const PAINTSTRUCT) -> BOOL;
    pub fn LoadCursorW(hInstance: HINSTANCE, lpCursorName: LPCWSTR) -> HCURSOR;
    pub fn LoadImageW(
        hInst: HINSTANCE,
        name: LPCWSTR,
        type_: UINT,
        cx: i32,
        cy: i32,
        fuLoad: UINT,
    ) -> HANDLE;
    pub fn DestroyIcon(hIcon: HICON) -> BOOL;
    pub fn MonitorFromPoint(pt: POINT, dwFlags: DWORD) -> HMONITOR;
    pub fn MonitorFromWindow(hwnd: HWND, dwFlags: DWORD) -> HMONITOR;
    pub fn GetMonitorInfoW(hMonitor: HMONITOR, lpmi: *mut MONITORINFO) -> BOOL;
    pub fn SystemParametersInfoW(
        uiAction: UINT,
        uiParam: UINT,
        pvParam: *mut c_void,
        fWinIni: UINT,
    ) -> BOOL;
    pub fn SetProcessDPIAware() -> BOOL;
    pub fn EnumWindows(lpEnumFunc: WNDENUMPROC, lParam: LPARAM) -> BOOL;
    pub fn GetWindowTextLengthW(hWnd: HWND) -> i32;
    pub fn GetWindowTextW(hWnd: HWND, lpString: LPWSTR, nMaxCount: i32) -> i32;
    pub fn FindWindowW(lpClassName: LPCWSTR, lpWindowName: LPCWSTR) -> HWND;
    pub fn OpenClipboard(hWndNewOwner: HWND) -> BOOL;
    pub fn CloseClipboard() -> BOOL;
    pub fn EmptyClipboard() -> BOOL;
    pub fn SetClipboardData(uFormat: UINT, hMem: HANDLE) -> HANDLE;
    pub fn DrawTextW(
        hdc: HDC,
        lpchText: LPCWSTR,
        cchText: i32,
        lprc: *mut RECT,
        format: UINT,
    ) -> i32;
    pub fn FillRect(hDC: HDC, lprc: *const RECT, hbr: HBRUSH) -> i32;
    pub fn MessageBoxW(
        hWnd: HWND,
        lpText: LPCWSTR,
        lpCaption: LPCWSTR,
        uType: UINT,
    ) -> i32;
}

#[link(name = "gdi32")]
extern "system" {
    pub fn CreateSolidBrush(color: COLORREF) -> HBRUSH;
    pub fn CreatePen(iStyle: i32, cWidth: i32, color: COLORREF) -> HPEN;
    pub fn CreateFontW(
        cHeight: i32,
        cWidth: i32,
        cEscapement: i32,
        cOrientation: i32,
        cWeight: i32,
        bItalic: DWORD,
        bUnderline: DWORD,
        bStrikeOut: DWORD,
        iCharSet: DWORD,
        iOutPrecision: DWORD,
        iClipPrecision: DWORD,
        iQuality: DWORD,
        iPitchAndFamily: DWORD,
        pszFaceName: LPCWSTR,
    ) -> HFONT;
    pub fn SelectObject(hdc: HDC, h: *mut c_void) -> *mut c_void;
    pub fn DeleteObject(ho: *mut c_void) -> BOOL;
    pub fn SetBkMode(hdc: HDC, mode: i32) -> i32;
    pub fn SetTextColor(hdc: HDC, color: COLORREF) -> COLORREF;
    pub fn Ellipse(hdc: HDC, left: i32, top: i32, right: i32, bottom: i32) -> BOOL;
    pub fn MoveToEx(hdc: HDC, x: i32, y: i32, lppt: *mut POINT) -> BOOL;
    pub fn LineTo(hdc: HDC, x: i32, y: i32) -> BOOL;
}

#[link(name = "shell32")]
extern "system" {
    pub fn ShellExecuteW(
        hwnd: HWND,
        lpOperation: LPCWSTR,
        lpFile: LPCWSTR,
        lpParameters: LPCWSTR,
        lpDirectory: LPCWSTR,
        nShowCmd: i32,
    ) -> HINSTANCE;
    pub fn SetCurrentProcessExplicitAppUserModelID(AppID: LPCWSTR) -> HRESULT;
}

#[link(name = "ole32")]
extern "system" {
    pub fn CoInitializeEx(pvReserved: *mut c_void, dwCoInit: DWORD) -> HRESULT;
    pub fn CoUninitialize();
    pub fn CoTaskMemFree(pv: *mut c_void);
}

#[link(name = "dwmapi")]
extern "system" {
    pub fn DwmSetWindowAttribute(
        hwnd: HWND,
        dwAttribute: DWORD,
        pvAttribute: *const c_void,
        cbAttribute: DWORD,
    ) -> HRESULT;
}

#[link(name = "advapi32")]
extern "system" {
    pub fn RegOpenKeyExW(
        hKey: HKEY,
        lpSubKey: LPCWSTR,
        ulOptions: DWORD,
        samDesired: DWORD,
        phkResult: *mut HKEY,
    ) -> LONG;
    pub fn RegQueryValueExW(
        hKey: HKEY,
        lpValueName: LPCWSTR,
        lpReserved: *mut DWORD,
        lpType: *mut DWORD,
        lpData: *mut u8,
        lpcbData: *mut DWORD,
    ) -> LONG;
    pub fn RegCloseKey(hKey: HKEY) -> LONG;
}

pub const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
}

/// Encode a Rust `&str` into a NUL-terminated UTF-16 `Vec<u16>`.
/// Safe for Chinese characters, spaces, and extended Unicode code points.
pub fn to_wide_null(s: &str) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_utf16().collect();
    v.push(0);
    v
}

/// Encode a `Path` into a NUL-terminated UTF-16 `Vec<u16>`.
pub fn path_to_wide_null(p: &Path) -> Vec<u16> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let mut v: Vec<u16> = p.as_os_str().encode_wide().collect();
        v.push(0);
        v
    }
    #[cfg(not(windows))]
    {
        to_wide_null(&p.to_string_lossy())
    }
}

/// Decode a NUL-terminated UTF-16 slice into a `String`.
pub fn from_wide_null(buf: &[u16]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len])
}

/// Decode a NUL-terminated UTF-16 pointer into a `String`.
///
/// # Safety
/// `p` must be either null or point to a valid NUL-terminated UTF-16 string.
pub unsafe fn from_wide_ptr(p: LPCWSTR) -> String {
    if p.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    while *p.add(len) != 0 {
        len += 1;
        if len > 1_048_576 {
            break;
        }
    }
    let slice = std::slice::from_raw_parts(p, len);
    String::from_utf16_lossy(slice)
}

/// Dynamic DLL loader with RAII `FreeLibrary`.
pub struct DynamicLibrary {
    handle: HMODULE,
    path: String,
}

impl DynamicLibrary {
    pub fn load_by_name(name: &str) -> Result<Self, String> {
        let wide = to_wide_null(name);
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            let err = unsafe { GetLastError() };
            return Err(format!("LoadLibraryW({name}) failed: win32={err}"));
        }
        Ok(Self {
            handle,
            path: name.to_string(),
        })
    }

    pub fn load_path(path: &Path) -> Result<Self, String> {
        let wide = path_to_wide_null(path);
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            let err = unsafe { GetLastError() };
            return Err(format!(
                "LoadLibraryW({}) failed: win32={err}",
                path.display()
            ));
        }
        Ok(Self {
            handle,
            path: path.display().to_string(),
        })
    }

    pub fn get_proc(&self, symbol_ascii_nul: &[u8]) -> Option<unsafe extern "system" fn() -> isize> {
        if !symbol_ascii_nul.ends_with(&[0]) {
            return None;
        }
        unsafe { GetProcAddress(self.handle, symbol_ascii_nul.as_ptr()) }
    }

    pub fn path(&self) -> &str {
        &self.path
    }
}

impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                FreeLibrary(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// RAII wrapper for a Win32 single-instance named mutex.
pub struct SingleInstanceMutex {
    handle: HANDLE,
    already_exists: bool,
    name: String,
}

impl SingleInstanceMutex {
    pub fn acquire(name: &str) -> Result<Self, String> {
        let wide = to_wide_null(name);
        let handle = unsafe { CreateMutexW(ptr::null_mut(), FALSE, wide.as_ptr()) };
        if handle.is_null() {
            let err = unsafe { GetLastError() };
            return Err(format!("CreateMutexW({name}) failed: win32={err}"));
        }
        let last_err = unsafe { GetLastError() };
        Ok(Self {
            handle,
            already_exists: last_err == ERROR_ALREADY_EXISTS,
            name: name.to_string(),
        })
    }

    pub fn already_exists(&self) -> bool {
        self.already_exists
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

impl Drop for SingleInstanceMutex {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                CloseHandle(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// RAII STA COM initializer.
pub struct CoInitGuard {
    should_uninit: bool,
}

impl CoInitGuard {
    pub fn init_sta() -> Self {
        let hr = unsafe { CoInitializeEx(ptr::null_mut(), COINIT_APARTMENTTHREADED) };
        Self {
            should_uninit: hr == S_OK || hr == S_FALSE,
        }
    }
}

impl Drop for CoInitGuard {
    fn drop(&mut self) {
        if self.should_uninit {
            unsafe {
                CoUninitialize();
            }
            self.should_uninit = false;
        }
    }
}

/// Result of attempting to enable per-monitor DPI awareness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DpiApiStatus {
    pub method: String,
    pub enabled: bool,
    pub system_dpi: u32,
}

/// Enable Per-Monitor-V2 DPI awareness dynamically (falls back to legacy API).
pub fn enable_per_monitor_dpi_awareness() -> DpiApiStatus {
    let mut method = "fallback_none".to_string();
    let mut enabled = false;

    if let Ok(user32) = DynamicLibrary::load_by_name("user32.dll") {
        if let Some(proc_ptr) = user32.get_proc(b"SetProcessDpiAwarenessContext\0") {
            type FnSetCtx = unsafe extern "system" fn(isize) -> BOOL;
            let func: FnSetCtx = unsafe { std::mem::transmute(proc_ptr) };
            let ok = unsafe { func(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
            method = "SetProcessDpiAwarenessContext(PER_MONITOR_AWARE_V2)".to_string();
            // Returns FALSE with ERROR_ACCESS_DENIED when already set by manifest/earlier call.
            enabled = ok != 0 || unsafe { GetLastError() } == 5;
        }
    }

    if !enabled {
        let ok = unsafe { SetProcessDPIAware() };
        if ok != 0 {
            method = "SetProcessDPIAware".to_string();
            enabled = true;
        }
    }

    let system_dpi = query_system_dpi();
    DpiApiStatus {
        method,
        enabled,
        system_dpi,
    }
}

/// Query system DPI using `GetDpiForSystem` when available (default 96).
pub fn query_system_dpi() -> u32 {
    if let Ok(user32) = DynamicLibrary::load_by_name("user32.dll") {
        if let Some(proc_ptr) = user32.get_proc(b"GetDpiForSystem\0") {
            type FnGetDpi = unsafe extern "system" fn() -> UINT;
            let func: FnGetDpi = unsafe { std::mem::transmute(proc_ptr) };
            let dpi = unsafe { func() };
            if dpi >= 72 && dpi <= 480 {
                return dpi;
            }
        }
    }
    96
}

/// Query per-window DPI using `GetDpiForWindow` when available (fallback system DPI).
pub fn query_window_dpi(hwnd: HWND) -> u32 {
    if !hwnd.is_null() {
        if let Ok(user32) = DynamicLibrary::load_by_name("user32.dll") {
            if let Some(proc_ptr) = user32.get_proc(b"GetDpiForWindow\0") {
                type FnGetDpiWnd = unsafe extern "system" fn(HWND) -> UINT;
                let func: FnGetDpiWnd = unsafe { std::mem::transmute(proc_ptr) };
                let dpi = unsafe { func(hwnd) };
                if dpi >= 72 && dpi <= 480 {
                    return dpi;
                }
            }
        }
    }
    query_system_dpi()
}

/// Set explicit AppUserModelID for independent taskbar grouping & icon.
pub fn set_app_user_model_id(app_id: &str) -> bool {
    let wide = to_wide_null(app_id);
    unsafe { SetCurrentProcessExplicitAppUserModelID(wide.as_ptr()) == S_OK }
}

/// Disable Windows 11 rounded corners so the docked sidebar sits flush against the edge.
pub fn square_window_corners(hwnd: HWND) -> bool {
    if hwnd.is_null() {
        return false;
    }
    let val: DWORD = DWMWCP_DONOTROUND;
    let hr = unsafe {
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&val as *const DWORD) as *const c_void,
            std::mem::size_of::<DWORD>() as DWORD,
        )
    };
    hr == S_OK
}

/// Load a multi-res `.ico` from disk and assign small (16x16) and big (32x32) window icons.
pub fn apply_window_icon_from_file(hwnd: HWND, ico_path: &Path) -> bool {
    if hwnd.is_null() || !ico_path.is_file() {
        return false;
    }
    let wide = path_to_wide_null(ico_path);
    let mut applied = false;
    unsafe {
        let h_small = LoadImageW(ptr::null_mut(), wide.as_ptr(), IMAGE_ICON, 16, 16, LR_LOADFROMFILE);
        if !h_small.is_null() {
            SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_small as LPARAM);
            applied = true;
        }
        let h_big = LoadImageW(ptr::null_mut(), wide.as_ptr(), IMAGE_ICON, 32, 32, LR_LOADFROMFILE);
        if !h_big.is_null() {
            SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_big as LPARAM);
            applied = true;
        }
    }
    applied
}

/// Embedded official multi-resolution brand ICO so standalone single-file exe always has its icon.
pub const EMBEDDED_BRAND_ICO: &[u8] = include_bytes!("../assets/gpurouter.ico");

/// Resolve the brand icon path next to the executable or crate assets directory.
pub fn resolve_brand_icon_path() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("assets").join("gpurouter.ico"));
            candidates.push(dir.join("gpurouter.ico"));
            if let Some(p1) = dir.parent() {
                candidates.push(p1.join("assets").join("gpurouter.ico"));
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.join("assets").join("gpurouter.ico"));
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("assets").join("gpurouter.ico"));
    }
    if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
        return Some(found);
    }
    // Materialize embedded icon into %TEMP%\gpurouter_brand.ico once when running standalone.
    let tmp = std::env::temp_dir().join("gpurouter_brand.ico");
    if !tmp.is_file() {
        let _ = std::fs::write(&tmp, EMBEDDED_BRAND_ICO);
    }
    if tmp.is_file() {
        Some(tmp)
    } else {
        None
    }
}

/// Query work area of the monitor hosting `hwnd`, or the primary monitor if `hwnd` is null.
pub fn query_work_area_for_window(hwnd: HWND) -> RECT {
    let monitor = unsafe {
        if !hwnd.is_null() {
            MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)
        } else {
            MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY)
        }
    };
    if !monitor.is_null() {
        let mut info = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as DWORD,
            rcMonitor: RECT::default(),
            rcWork: RECT::default(),
            dwFlags: 0,
        };
        let ok = unsafe { GetMonitorInfoW(monitor, &mut info) };
        if ok != 0 && info.rcWork.right > info.rcWork.left && info.rcWork.bottom > info.rcWork.top {
            return info.rcWork;
        }
    }
    let mut rect = RECT::default();
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETWORKAREA,
            0,
            (&mut rect as *mut RECT) as *mut c_void,
            0,
        )
    };
    if ok != 0 && rect.right > rect.left && rect.bottom > rect.top {
        return rect;
    }
    RECT {
        left: 0,
        top: 0,
        right: 1920,
        bottom: 1040,
    }
}

/// Locate the EasyEDA Pro top-level window handle so the sidebar docks to the same monitor.
pub fn find_easyeda_hwnd() -> HWND {
    struct SearchCtx {
        found: HWND,
    }
    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = &mut *(lparam as *mut SearchCtx);
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 || len > 512 {
            return TRUE;
        }
        let mut buf = vec![0u16; (len as usize) + 1];
        let copied = GetWindowTextW(hwnd, buf.as_mut_ptr(), len + 1);
        if copied <= 0 {
            return TRUE;
        }
        let title = from_wide_null(&buf[..copied as usize]);
        if title.contains("EDA") && (title.contains("嘉立创") || title.contains("JLCEDA") || title.contains("专业版")) {
            ctx.found = hwnd;
            return FALSE;
        }
        TRUE
    }
    let mut ctx = SearchCtx {
        found: ptr::null_mut(),
    };
    unsafe {
        EnumWindows(
            Some(enum_cb),
            (&mut ctx as *mut SearchCtx) as LPARAM,
        );
    }
    ctx.found
}

/// Open a folder or file in Windows Explorer via `ShellExecuteW`.
pub fn open_folder(path: &str) -> Result<(), String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("empty path".to_string());
    }
    let op = to_wide_null("open");
    let target = to_wide_null(trimmed);
    let ret = unsafe {
        ShellExecuteW(
            ptr::null_mut(),
            op.as_ptr(),
            target.as_ptr(),
            ptr::null(),
            ptr::null(),
            SW_SHOWNORMAL,
        )
    } as isize;
    if ret <= 32 {
        return Err(format!("ShellExecuteW failed with code {ret}"));
    }
    Ok(())
}

/// Copy UTF-8 text to the Windows clipboard as `CF_UNICODETEXT`.
pub fn copy_text_to_clipboard(owner: HWND, text: &str) -> Result<(), String> {
    let wide = to_wide_null(text);
    let byte_len = wide.len() * std::mem::size_of::<u16>();
    unsafe {
        if OpenClipboard(owner) == 0 {
            return Err(format!("OpenClipboard failed: {}", GetLastError()));
        }
        let res = (|| {
            if EmptyClipboard() == 0 {
                return Err(format!("EmptyClipboard failed: {}", GetLastError()));
            }
            let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
            if hmem.is_null() {
                return Err("GlobalAlloc failed".to_string());
            }
            let ptr_mem = GlobalLock(hmem) as *mut u16;
            if ptr_mem.is_null() {
                GlobalFree(hmem);
                return Err("GlobalLock failed".to_string());
            }
            ptr::copy_nonoverlapping(wide.as_ptr(), ptr_mem, wide.len());
            GlobalUnlock(hmem);
            if SetClipboardData(CF_UNICODETEXT, hmem).is_null() {
                GlobalFree(hmem);
                return Err(format!("SetClipboardData failed: {}", GetLastError()));
            }
            // Ownership transferred to the clipboard on success.
            Ok(())
        })();
        CloseClipboard();
        res
    }
}

/// Read a string value (`REG_SZ` / `REG_EXPAND_SZ`) from the Windows registry.
pub fn reg_query_sz(root: HKEY, subkey: &str, value_name: &str) -> Option<String> {
    let subkey_w = to_wide_null(subkey);
    let val_w = to_wide_null(value_name);
    let mut hkey: HKEY = ptr::null_mut();
    let status = unsafe { RegOpenKeyExW(root, subkey_w.as_ptr(), 0, KEY_READ, &mut hkey) };
    if status != ERROR_SUCCESS || hkey.is_null() {
        return None;
    }
    let mut reg_type: DWORD = 0;
    let mut byte_len: DWORD = 0;
    let q1 = unsafe {
        RegQueryValueExW(
            hkey,
            val_w.as_ptr(),
            ptr::null_mut(),
            &mut reg_type,
            ptr::null_mut(),
            &mut byte_len,
        )
    };
    if q1 != ERROR_SUCCESS || (reg_type != REG_SZ && reg_type != REG_EXPAND_SZ) || byte_len < 2 {
        unsafe { RegCloseKey(hkey) };
        return None;
    }
    let u16_len = (byte_len as usize).div_ceil(2) + 1;
    let mut buf = vec![0u16; u16_len];
    let mut actual_bytes = (buf.len() * 2) as DWORD;
    let q2 = unsafe {
        RegQueryValueExW(
            hkey,
            val_w.as_ptr(),
            ptr::null_mut(),
            &mut reg_type,
            buf.as_mut_ptr() as *mut u8,
            &mut actual_bytes,
        )
    };
    unsafe { RegCloseKey(hkey) };
    if q2 != ERROR_SUCCESS {
        return None;
    }
    Some(from_wide_null(&buf))
}

/// Detect Windows dark app theme (matches `sidebar_app.py`).
pub fn is_windows_dark_mode() -> bool {
    let subkey = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize";
    let subkey_w = to_wide_null(subkey);
    let val_w = to_wide_null("AppsUseLightTheme");
    let mut hkey: HKEY = ptr::null_mut();
    if unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, subkey_w.as_ptr(), 0, KEY_READ, &mut hkey) }
        != ERROR_SUCCESS
        || hkey.is_null()
    {
        return false;
    }
    let mut reg_type: DWORD = 0;
    let mut data: DWORD = 1;
    let mut size: DWORD = std::mem::size_of::<DWORD>() as DWORD;
    let status = unsafe {
        RegQueryValueExW(
            hkey,
            val_w.as_ptr(),
            ptr::null_mut(),
            &mut reg_type,
            (&mut data as *mut DWORD) as *mut u8,
            &mut size,
        )
    };
    unsafe { RegCloseKey(hkey) };
    status == ERROR_SUCCESS && data == 0
}

/// Get the current executable's directory path.
pub fn current_exe_dir() -> Option<PathBuf> {
    let mut buf = vec![0u16; 1024];
    let len = unsafe { GetModuleFileNameW(ptr::null_mut(), buf.as_mut_ptr(), buf.len() as DWORD) };
    if len == 0 {
        return None;
    }
    let path_str = from_wide_null(&buf[..len as usize]);
    PathBuf::from(path_str).parent().map(|p| p.to_path_buf())
}

/// Write UTF-8 text to stdout handle directly (works even under `windows_subsystem = "windows"`
/// when stdout is redirected/piped or after attaching to a parent console).
pub fn cli_write_stdout(text: &str) {
    let bytes = text.as_bytes();
    unsafe {
        let mut handle = GetStdHandle(STD_OUTPUT_HANDLE);
        if handle.is_null() || handle == (-1isize) as HANDLE {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
            handle = GetStdHandle(STD_OUTPUT_HANDLE);
        }
        if !handle.is_null() && handle != (-1isize) as HANDLE {
            let mut written: DWORD = 0;
            WriteFile(
                handle,
                bytes.as_ptr() as *const c_void,
                bytes.len() as DWORD,
                &mut written,
                ptr::null_mut(),
            );
        }
    }
}

/// Show a native Win32 UTF-16 `MessageBoxW` dialog (for interactive GUI mode ONLY).
pub fn show_message_box(hwnd: HWND, title: &str, body: &str, flags: UINT) -> i32 {
    let title_w = to_wide_null(title);
    let body_w = to_wide_null(body);
    unsafe { MessageBoxW(hwnd, body_w.as_ptr(), title_w.as_ptr(), flags) }
}
