// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Zero-dependency dynamic loader for NVIDIA Management Library (`nvml.dll`).

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

use crate::ffi::DynamicLibrary;
use crate::CudaError;

pub const NVML_DLL_PATH: &str = r"C:\Windows\System32\nvml.dll";
pub const NVML_SUCCESS: i32 = 0;
pub const NVML_TEMPERATURE_GPU: u32 = 0;

pub type NvmlReturn = i32;
pub type NvmlDevice = *mut c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvmlMemory {
    pub total: u64,
    pub free: u64,
    pub used: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvmlUtilization {
    pub gpu: u32,
    pub memory: u32,
}

#[derive(Debug, Clone)]
pub struct GpuTelemetry {
    pub device_index: u32,
    pub name: String,
    pub temperature_c: u32,
    pub gpu_util_pct: u32,
    pub mem_util_pct: u32,
    pub mem_used_bytes: u64,
    pub mem_free_bytes: u64,
    pub mem_total_bytes: u64,
}

impl GpuTelemetry {
    pub fn mem_used_mib(&self) -> f64 {
        self.mem_used_bytes as f64 / (1024.0 * 1024.0)
    }
    pub fn mem_free_mib(&self) -> f64 {
        self.mem_free_bytes as f64 / (1024.0 * 1024.0)
    }
    pub fn mem_total_mib(&self) -> f64 {
        self.mem_total_bytes as f64 / (1024.0 * 1024.0)
    }
}

type FnNvmlInitV2 = unsafe extern "C" fn() -> NvmlReturn;
type FnNvmlShutdown = unsafe extern "C" fn() -> NvmlReturn;
type FnNvmlSystemGetDriverVersion = unsafe extern "C" fn(*mut c_char, u32) -> NvmlReturn;
type FnNvmlDeviceGetCountV2 = unsafe extern "C" fn(*mut u32) -> NvmlReturn;
type FnNvmlDeviceGetHandleByIndexV2 = unsafe extern "C" fn(u32, *mut NvmlDevice) -> NvmlReturn;
type FnNvmlDeviceGetName = unsafe extern "C" fn(NvmlDevice, *mut c_char, u32) -> NvmlReturn;
type FnNvmlDeviceGetMemoryInfo = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn;
type FnNvmlDeviceGetUtilizationRates =
    unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;
type FnNvmlDeviceGetTemperature =
    unsafe extern "C" fn(NvmlDevice, u32, *mut u32) -> NvmlReturn;

/// RAII handle to an initialized NVML session.
pub struct Nvml {
    _lib: DynamicLibrary,
    initialized: bool,
    fn_shutdown: FnNvmlShutdown,
    fn_get_driver_version: Option<FnNvmlSystemGetDriverVersion>,
    fn_get_count: FnNvmlDeviceGetCountV2,
    fn_get_handle: FnNvmlDeviceGetHandleByIndexV2,
    fn_get_name: FnNvmlDeviceGetName,
    fn_get_memory: FnNvmlDeviceGetMemoryInfo,
    fn_get_util: FnNvmlDeviceGetUtilizationRates,
    fn_get_temp: FnNvmlDeviceGetTemperature,
}

unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

impl Nvml {
    /// Load `C:\Windows\System32\nvml.dll` and initialize NVML.
    ///
    /// Fails strictly with `CudaError::NotNvidiaDevice` if `nvml.dll` cannot be
    /// loaded or no NVIDIA GPU is detected.
    pub fn open() -> Result<Self, CudaError> {
        let lib = DynamicLibrary::open(NVML_DLL_PATH).map_err(|err| {
            CudaError::NotNvidiaDevice(format!(
                "NVIDIA NVML unavailable at {NVML_DLL_PATH}: {err}"
            ))
        })?;

        let fn_init: FnNvmlInitV2 = unsafe { lib.get_symbol("nvmlInit_v2")? };
        let fn_shutdown: FnNvmlShutdown = unsafe { lib.get_symbol("nvmlShutdown")? };
        let fn_get_driver_version: Option<FnNvmlSystemGetDriverVersion> =
            unsafe { lib.get_symbol("nvmlSystemGetDriverVersion").ok() };
        let fn_get_count: FnNvmlDeviceGetCountV2 =
            unsafe { lib.get_symbol("nvmlDeviceGetCount_v2")? };
        let fn_get_handle: FnNvmlDeviceGetHandleByIndexV2 =
            unsafe { lib.get_symbol("nvmlDeviceGetHandleByIndex_v2")? };
        let fn_get_name: FnNvmlDeviceGetName = unsafe { lib.get_symbol("nvmlDeviceGetName")? };
        let fn_get_memory: FnNvmlDeviceGetMemoryInfo =
            unsafe { lib.get_symbol("nvmlDeviceGetMemoryInfo")? };
        let fn_get_util: FnNvmlDeviceGetUtilizationRates =
            unsafe { lib.get_symbol("nvmlDeviceGetUtilizationRates")? };
        let fn_get_temp: FnNvmlDeviceGetTemperature =
            unsafe { lib.get_symbol("nvmlDeviceGetTemperature")? };

        let rc = unsafe { fn_init() };
        if rc != NVML_SUCCESS {
            return Err(CudaError::NotNvidiaDevice(format!(
                "nvmlInit_v2 returned error {rc}; NVIDIA driver or GPU required"
            )));
        }

        let mut count: u32 = 0;
        let rc_cnt = unsafe { fn_get_count(&mut count) };
        if rc_cnt != NVML_SUCCESS || count == 0 {
            unsafe {
                let _ = fn_shutdown();
            }
            return Err(CudaError::NotNvidiaDevice(format!(
                "No NVIDIA GPU detected (nvmlDeviceGetCount_v2 rc={rc_cnt}, count={count})"
            )));
        }

        Ok(Self {
            _lib: lib,
            initialized: true,
            fn_shutdown,
            fn_get_driver_version,
            fn_get_count,
            fn_get_handle,
            fn_get_name,
            fn_get_memory,
            fn_get_util,
            fn_get_temp,
        })
    }

    /// Query installed NVIDIA display driver version string (e.g. `"576.02"`, `"610.88"`).
    pub fn system_driver_version(&self) -> Option<String> {
        let f = self.fn_get_driver_version?;
        let mut buf = [0u8; 80];
        let rc = unsafe { f(buf.as_mut_ptr() as *mut c_char, buf.len() as u32) };
        if rc == NVML_SUCCESS {
            let s = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .trim()
                .to_owned();
            if !s.is_empty() {
                return Some(s);
            }
        }
        None
    }

    /// Best-effort standalone query of installed NVIDIA driver version via NVML.
    pub fn query_installed_driver_version() -> Option<String> {
        let nvml = Self::open().ok()?;
        nvml.system_driver_version()
    }

    pub fn device_count(&self) -> Result<u32, CudaError> {
        let mut count: u32 = 0;
        let rc = unsafe { (self.fn_get_count)(&mut count) };
        if rc != NVML_SUCCESS {
            return Err(CudaError::NvmlApi {
                call: "nvmlDeviceGetCount_v2",
                code: rc,
            });
        }
        Ok(count)
    }

    pub fn snapshot(&self, device_index: u32) -> Result<GpuTelemetry, CudaError> {
        let mut dev: NvmlDevice = ptr::null_mut();
        let rc = unsafe { (self.fn_get_handle)(device_index, &mut dev) };
        if rc != NVML_SUCCESS {
            return Err(CudaError::NvmlApi {
                call: "nvmlDeviceGetHandleByIndex_v2",
                code: rc,
            });
        }

        let mut name_buf = [0u8; 96];
        let rc = unsafe {
            (self.fn_get_name)(
                dev,
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len() as u32,
            )
        };
        if rc != NVML_SUCCESS {
            return Err(CudaError::NvmlApi {
                call: "nvmlDeviceGetName",
                code: rc,
            });
        }
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned();

        let mut mem = NvmlMemory::default();
        let rc = unsafe { (self.fn_get_memory)(dev, &mut mem) };
        if rc != NVML_SUCCESS {
            return Err(CudaError::NvmlApi {
                call: "nvmlDeviceGetMemoryInfo",
                code: rc,
            });
        }

        let mut util = NvmlUtilization::default();
        let rc = unsafe { (self.fn_get_util)(dev, &mut util) };
        if rc != NVML_SUCCESS {
            return Err(CudaError::NvmlApi {
                call: "nvmlDeviceGetUtilizationRates",
                code: rc,
            });
        }

        let mut temp: u32 = 0;
        let rc = unsafe { (self.fn_get_temp)(dev, NVML_TEMPERATURE_GPU, &mut temp) };
        if rc != NVML_SUCCESS {
            return Err(CudaError::NvmlApi {
                call: "nvmlDeviceGetTemperature",
                code: rc,
            });
        }

        Ok(GpuTelemetry {
            device_index,
            name,
            temperature_c: temp,
            gpu_util_pct: util.gpu,
            mem_util_pct: util.memory,
            mem_used_bytes: mem.used,
            mem_free_bytes: mem.free,
            mem_total_bytes: mem.total,
        })
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        if self.initialized {
            unsafe {
                let _ = (self.fn_shutdown)();
            }
            self.initialized = false;
        }
    }
}
