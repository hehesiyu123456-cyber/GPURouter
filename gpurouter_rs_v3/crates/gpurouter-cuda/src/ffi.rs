// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Minimal zero-dependency Win32 dynamic library loader (UTF-16 / Chinese-path safe).

use std::ffi::{c_char, c_void, CString};
use std::ptr;

use crate::CudaError;

pub type HModule = *mut c_void;
pub type FarProc = *mut c_void;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> HModule;
    fn GetProcAddress(h_module: HModule, lp_proc_name: *const c_char) -> FarProc;
    fn FreeLibrary(h_lib_module: HModule) -> i32;
    fn GetModuleHandleW(lp_module_name: *const u16) -> HModule;
    fn GetLastError() -> u32;
    fn GetCurrentProcess() -> *mut c_void;
    fn K32EnumProcessModules(
        h_process: *mut c_void,
        lph_module: *mut HModule,
        cb: u32,
        lpcb_needed: *mut u32,
    ) -> i32;
    fn K32GetModuleBaseNameW(
        h_process: *mut c_void,
        h_module: HModule,
        lp_base_name: *mut u16,
        n_size: u32,
    ) -> u32;
}

/// Encode a UTF-8 string into a null-terminated UTF-16LE buffer for Win32 `*W` APIs.
pub fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Return the Win32 `GetLastError()` code.
pub fn last_os_error() -> u32 {
    unsafe { GetLastError() }
}

/// RAII wrapper around a dynamically loaded Windows DLL (`HMODULE`).
pub struct DynamicLibrary {
    handle: HModule,
    name: String,
}

// `HMODULE` handles are process-global immutable descriptors safe to share across threads.
unsafe impl Send for DynamicLibrary {}
unsafe impl Sync for DynamicLibrary {}

impl DynamicLibrary {
    /// Load a DLL by absolute path or system search name using `LoadLibraryW`.
    pub fn open(path: &str) -> Result<Self, CudaError> {
        let wide = to_wide_null(path);
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            let code = last_os_error();
            return Err(CudaError::LibraryLoad {
                library: path.to_owned(),
                os_error: code,
            });
        }
        Ok(Self {
            handle,
            name: path.to_owned(),
        })
    }

    /// Resolve a raw exported symbol pointer by ASCII name.
    pub fn raw_symbol(&self, symbol: &str) -> Result<FarProc, CudaError> {
        let c_name = CString::new(symbol).map_err(|_| CudaError::SymbolNotFound {
            library: self.name.clone(),
            symbol: symbol.to_owned(),
        })?;
        let ptr = unsafe { GetProcAddress(self.handle, c_name.as_ptr()) };
        if ptr.is_null() {
            return Err(CudaError::SymbolNotFound {
                library: self.name.clone(),
                symbol: symbol.to_owned(),
            });
        }
        Ok(ptr)
    }

    /// Resolve an exported symbol and transmute it to a typed function pointer `T`.
    ///
    /// # Safety
    /// Caller must ensure `T` exactly matches the DLL export ABI and signature.
    pub unsafe fn get_symbol<T: Copy>(&self, symbol: &str) -> Result<T, CudaError> {
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<FarProc>());
        let raw = self.raw_symbol(symbol)?;
        Ok(std::mem::transmute_copy::<FarProc, T>(&raw))
    }

    /// Returns the path or name used to load this library.
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = FreeLibrary(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Check whether a module (by base name, case-insensitive) is currently mapped in this process.
pub fn is_module_loaded(name: &str) -> bool {
    let wide = to_wide_null(name);
    unsafe { !GetModuleHandleW(wide.as_ptr()).is_null() }
}

/// Enumerate base names of all modules currently mapped into the current process.
pub fn loaded_module_names() -> Vec<String> {
    let proc_handle = unsafe { GetCurrentProcess() };
    let mut modules = vec![ptr::null_mut(); 1024];
    let mut needed: u32 = 0;

    let ok = unsafe {
        K32EnumProcessModules(
            proc_handle,
            modules.as_mut_ptr(),
            (modules.len() * std::mem::size_of::<HModule>()) as u32,
            &mut needed,
        )
    };
    if ok == 0 {
        return Vec::new();
    }

    let count = (needed as usize) / std::mem::size_of::<HModule>();
    if count > modules.len() {
        modules.resize(count, ptr::null_mut());
        let ok2 = unsafe {
            K32EnumProcessModules(
                proc_handle,
                modules.as_mut_ptr(),
                (modules.len() * std::mem::size_of::<HModule>()) as u32,
                &mut needed,
            )
        };
        if ok2 == 0 {
            return Vec::new();
        }
    }

    let final_count = (needed as usize) / std::mem::size_of::<HModule>();
    let mut names = Vec::with_capacity(final_count);
    let mut buf = [0u16; 260];
    for &hmod in modules.iter().take(final_count) {
        if hmod.is_null() {
            continue;
        }
        let len = unsafe { K32GetModuleBaseNameW(proc_handle, hmod, buf.as_mut_ptr(), buf.len() as u32) };
        if len > 0 {
            names.push(String::from_utf16_lossy(&buf[..len as usize]));
        }
    }
    names
}
