// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Zero-dependency dynamic loader & RAII wrappers for CUDA Driver API (`nvcuda.dll`).

use std::ffi::{c_char, c_void, CStr, CString};
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;

use crate::ffi::DynamicLibrary;
use crate::CudaError;

pub const NVCUDA_DLL_PATH: &str = r"C:\Windows\System32\nvcuda.dll";
pub const CUDA_SUCCESS: i32 = 0;

pub type CuResult = i32;
pub type CuDevice = i32;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuDevicePtr = u64;

type FnCuInit = unsafe extern "system" fn(u32) -> CuResult;
type FnCuDriverGetVersion = unsafe extern "system" fn(*mut i32) -> CuResult;
type FnCuDeviceGet = unsafe extern "system" fn(*mut CuDevice, i32) -> CuResult;
type FnCuDeviceGetName = unsafe extern "system" fn(*mut c_char, i32, CuDevice) -> CuResult;
type FnCuCtxCreateV2 = unsafe extern "system" fn(*mut CuContext, u32, CuDevice) -> CuResult;
type FnCuCtxDestroyV2 = unsafe extern "system" fn(CuContext) -> CuResult;
type FnCuModuleLoadDataEx = unsafe extern "system" fn(
    *mut CuModule,
    *const c_void,
    u32,
    *mut u32,
    *mut *mut c_void,
) -> CuResult;
type FnCuModuleUnload = unsafe extern "system" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuMemAllocV2 = unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFreeV2 = unsafe extern "system" fn(CuDevicePtr) -> CuResult;
type FnCuMemcpyHtoDV2 =
    unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoHV2 =
    unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type FnCuMemsetD8V2 = unsafe extern "system" fn(CuDevicePtr, u8, usize) -> CuResult;
type FnCuLaunchKernel = unsafe extern "system" fn(
    CuFunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "system" fn() -> CuResult;
type FnCuMemGetInfoV2 = unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult;

struct DriverApi {
    _lib: DynamicLibrary,
    cu_init: FnCuInit,
    cu_driver_get_version: Option<FnCuDriverGetVersion>,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_ctx_create_v2: FnCuCtxCreateV2,
    cu_ctx_destroy_v2: FnCuCtxDestroyV2,
    cu_module_load_data_ex: FnCuModuleLoadDataEx,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_mem_alloc_v2: FnCuMemAllocV2,
    cu_mem_free_v2: FnCuMemFreeV2,
    cu_memcpy_htod_v2: FnCuMemcpyHtoDV2,
    cu_memcpy_dtoh_v2: FnCuMemcpyDtoHV2,
    cu_memset_d8_v2: FnCuMemsetD8V2,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    cu_mem_get_info_v2: FnCuMemGetInfoV2,
}

unsafe impl Send for DriverApi {}
unsafe impl Sync for DriverApi {}

fn check_cu(call: &'static str, code: CuResult) -> Result<(), CudaError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::DriverApi { call, code })
    }
}

/// Handle to dynamically loaded `C:\Windows\System32\nvcuda.dll`.
#[derive(Clone)]
pub struct CudaDriver {
    api: Arc<DriverApi>,
}

impl CudaDriver {
    /// Load `nvcuda.dll` and invoke `cuInit(0)`.
    ///
    /// Rejects non-NVIDIA / driverless hosts with `CudaError::NotNvidiaDevice`.
    pub fn open() -> Result<Self, CudaError> {
        let lib = DynamicLibrary::open(NVCUDA_DLL_PATH).map_err(|err| {
            CudaError::NotNvidiaDevice(format!(
                "NVIDIA CUDA driver unavailable at {NVCUDA_DLL_PATH}: {err}"
            ))
        })?;

        let api = DriverApi {
            cu_init: unsafe { lib.get_symbol("cuInit")? },
            cu_driver_get_version: unsafe { lib.get_symbol("cuDriverGetVersion").ok() },
            cu_device_get: unsafe { lib.get_symbol("cuDeviceGet")? },
            cu_device_get_name: unsafe { lib.get_symbol("cuDeviceGetName")? },
            cu_ctx_create_v2: unsafe { lib.get_symbol("cuCtxCreate_v2")? },
            cu_ctx_destroy_v2: unsafe { lib.get_symbol("cuCtxDestroy_v2")? },
            cu_module_load_data_ex: unsafe { lib.get_symbol("cuModuleLoadDataEx")? },
            cu_module_unload: unsafe { lib.get_symbol("cuModuleUnload")? },
            cu_module_get_function: unsafe { lib.get_symbol("cuModuleGetFunction")? },
            cu_mem_alloc_v2: unsafe { lib.get_symbol("cuMemAlloc_v2")? },
            cu_mem_free_v2: unsafe { lib.get_symbol("cuMemFree_v2")? },
            cu_memcpy_htod_v2: unsafe { lib.get_symbol("cuMemcpyHtoD_v2")? },
            cu_memcpy_dtoh_v2: unsafe { lib.get_symbol("cuMemcpyDtoH_v2")? },
            cu_memset_d8_v2: unsafe { lib.get_symbol("cuMemsetD8_v2")? },
            cu_launch_kernel: unsafe { lib.get_symbol("cuLaunchKernel")? },
            cu_stream_synchronize: unsafe { lib.get_symbol("cuStreamSynchronize")? },
            cu_ctx_synchronize: unsafe { lib.get_symbol("cuCtxSynchronize")? },
            cu_mem_get_info_v2: unsafe { lib.get_symbol("cuMemGetInfo_v2")? },
            _lib: lib,
        };

        let rc = unsafe { (api.cu_init)(0) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::NotNvidiaDevice(format!(
                "cuInit(0) failed with code {rc}; NVIDIA GPU and driver required"
            )));
        }

        Ok(Self { api: Arc::new(api) })
    }

    /// Query CUDA driver version integer (e.g., `12090` -> CUDA `12.9`, `13030` -> CUDA `13.3`).
    pub fn cuda_driver_version(&self) -> Option<i32> {
        let f = self.api.cu_driver_get_version?;
        let mut ver: i32 = 0;
        if unsafe { f(&mut ver) } == CUDA_SUCCESS && ver > 0 {
            Some(ver)
        } else {
            None
        }
    }

    /// Format CUDA driver version integer (`12090` -> `"12.9"`).
    pub fn format_cuda_version(ver: i32) -> String {
        format!("{}.{}", ver / 1000, (ver % 1000) / 10)
    }

    pub fn device_handle(&self, ordinal: i32) -> Result<CuDevice, CudaError> {
        let mut dev: CuDevice = 0;
        check_cu("cuDeviceGet", unsafe { (self.api.cu_device_get)(&mut dev, ordinal) })?;
        Ok(dev)
    }

    pub fn device_name(&self, dev: CuDevice) -> Result<String, CudaError> {
        let mut buf = [0u8; 128];
        check_cu("cuDeviceGetName", unsafe {
            (self.api.cu_device_get_name)(buf.as_mut_ptr() as *mut c_char, buf.len() as i32, dev)
        })?;
        Ok(unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .into_owned())
    }
}

struct ContextInner {
    driver: Arc<DriverApi>,
    ctx: CuContext,
    device: CuDevice,
    name: String,
}

unsafe impl Send for ContextInner {}
unsafe impl Sync for ContextInner {}

impl Drop for ContextInner {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                let _ = (self.driver.cu_ctx_synchronize)();
                let _ = (self.driver.cu_ctx_destroy_v2)(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

/// RAII CUDA primary context bound to a single NVIDIA device.
///
/// Modules and device buffers retain an `Arc` to the inner context, so they are
/// guaranteed to unload/free before `cuCtxDestroy_v2` executes.
#[derive(Clone)]
pub struct CudaContext {
    inner: Arc<ContextInner>,
}

impl CudaContext {
    pub fn new(driver: &CudaDriver, ordinal: i32) -> Result<Self, CudaError> {
        let dev = driver.device_handle(ordinal)?;
        let name = driver.device_name(dev)?;
        let mut ctx: CuContext = ptr::null_mut();
        check_cu("cuCtxCreate_v2", unsafe {
            (driver.api.cu_ctx_create_v2)(&mut ctx, 0, dev)
        })?;
        Ok(Self {
            inner: Arc::new(ContextInner {
                driver: Arc::clone(&driver.api),
                ctx,
                device: dev,
                name,
            }),
        })
    }

    pub fn device(&self) -> CuDevice {
        self.inner.device
    }

    pub fn device_name(&self) -> &str {
        &self.inner.name
    }

    /// Query `(free_bytes, total_bytes)` on the active CUDA context via `cuMemGetInfo_v2`.
    pub fn mem_info(&self) -> Result<(usize, usize), CudaError> {
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        check_cu("cuMemGetInfo_v2", unsafe {
            (self.inner.driver.cu_mem_get_info_v2)(&mut free_bytes, &mut total_bytes)
        })?;
        Ok((free_bytes, total_bytes))
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        check_cu("cuCtxSynchronize", unsafe {
            (self.inner.driver.cu_ctx_synchronize)()
        })
    }

    pub fn stream_synchronize(&self, stream: CuStream) -> Result<(), CudaError> {
        check_cu("cuStreamSynchronize", unsafe {
            (self.inner.driver.cu_stream_synchronize)(stream)
        })
    }

    /// JIT-load a null-terminated PTX source string via `cuModuleLoadDataEx`.
    pub fn load_ptx(&self, ptx_source: &str) -> Result<CudaModule, CudaError> {
        let c_ptx = CString::new(ptx_source).map_err(|_| CudaError::InvalidInput("PTX contains NUL byte"))?;
        let mut module: CuModule = ptr::null_mut();
        check_cu("cuModuleLoadDataEx", unsafe {
            (self.inner.driver.cu_module_load_data_ex)(
                &mut module,
                c_ptx.as_ptr() as *const c_void,
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        })?;
        Ok(CudaModule {
            ctx: Arc::clone(&self.inner),
            module,
        })
    }

    /// Allocate `len` uninitialized elements of `T` on device memory.
    pub fn alloc<T: Copy>(&self, len: usize) -> Result<DeviceBuffer<T>, CudaError> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or(CudaError::InvalidInput("allocation byte size overflow"))?;
        if bytes == 0 {
            return Ok(DeviceBuffer {
                ctx: Arc::clone(&self.inner),
                ptr: 0,
                len: 0,
                _marker: PhantomData,
            });
        }
        let mut ptr: CuDevicePtr = 0;
        check_cu("cuMemAlloc_v2", unsafe {
            (self.inner.driver.cu_mem_alloc_v2)(&mut ptr, bytes)
        })?;
        Ok(DeviceBuffer {
            ctx: Arc::clone(&self.inner),
            ptr,
            len,
            _marker: PhantomData,
        })
    }

    /// Allocate `len` zero-initialized elements of `T` on device memory.
    pub fn alloc_zeroed<T: Copy>(&self, len: usize) -> Result<DeviceBuffer<T>, CudaError> {
        let mut buf = self.alloc::<T>(len)?;
        buf.memset_zero()?;
        Ok(buf)
    }

    /// Allocate and upload a host slice via `cuMemcpyHtoD_v2`.
    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<DeviceBuffer<T>, CudaError> {
        let mut buf = self.alloc::<T>(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }
}

/// RAII CUDA module loaded from embedded PTX text.
pub struct CudaModule {
    ctx: Arc<ContextInner>,
    module: CuModule,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn get_function(&self, name: &str) -> Result<CudaFunction, CudaError> {
        let c_name = CString::new(name).map_err(|_| CudaError::InvalidInput("kernel name contains NUL"))?;
        let mut func: CuFunction = ptr::null_mut();
        check_cu("cuModuleGetFunction", unsafe {
            (self.ctx.driver.cu_module_get_function)(&mut func, self.module, c_name.as_ptr())
        })?;
        Ok(CudaFunction {
            ctx: Arc::clone(&self.ctx),
            func,
            name: name.to_owned(),
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = (self.ctx.driver.cu_module_unload)(self.module);
            }
            self.module = ptr::null_mut();
        }
    }
}

/// Handle to a resolved CUDA kernel entry point.
#[derive(Clone)]
pub struct CudaFunction {
    ctx: Arc<ContextInner>,
    func: CuFunction,
    name: String,
}

unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Launch kernel on the default stream (`NULL`).
    ///
    /// # Safety
    /// `params` pointers must match the PTX kernel's exact argument types, order,
    /// and lifetime through kernel synchronization.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        self.launch_on_stream(grid, block, shared_mem_bytes, ptr::null_mut(), params)
    }

    /// Launch kernel on an explicit CUDA stream handle.
    ///
    /// # Safety
    /// Same requirements as `launch`.
    pub unsafe fn launch_on_stream(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        check_cu("cuLaunchKernel", {
            (self.ctx.driver.cu_launch_kernel)(
                self.func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }
}

/// RAII device memory buffer allocated with `cuMemAlloc_v2`.
pub struct DeviceBuffer<T: Copy> {
    ctx: Arc<ContextInner>,
    ptr: CuDevicePtr,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for DeviceBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for DeviceBuffer<T> {}

impl<T: Copy> DeviceBuffer<T> {
    pub fn as_device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    pub fn ptr_ref(&self) -> &CuDevicePtr {
        &self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn memset_zero(&mut self) -> Result<(), CudaError> {
        if self.len == 0 {
            return Ok(());
        }
        check_cu("cuMemsetD8_v2", unsafe {
            (self.ctx.driver.cu_memset_d8_v2)(self.ptr, 0, self.byte_len())
        })
    }

    pub fn copy_from_host(&mut self, src: &[T]) -> Result<(), CudaError> {
        if src.len() != self.len {
            return Err(CudaError::InvalidInput("host/device length mismatch on HtoD copy"));
        }
        if self.len == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyHtoD_v2", unsafe {
            (self.ctx.driver.cu_memcpy_htod_v2)(
                self.ptr,
                src.as_ptr() as *const c_void,
                self.byte_len(),
            )
        })
    }

    /// Copy `src` into the leading `src.len()` elements of this device buffer (zero allocation).
    pub fn copy_from_host_prefix(&mut self, src: &[T]) -> Result<(), CudaError> {
        if src.len() > self.len {
            return Err(CudaError::InvalidInput("host slice exceeds device buffer capacity"));
        }
        if src.is_empty() {
            return Ok(());
        }
        check_cu("cuMemcpyHtoD_v2", unsafe {
            (self.ctx.driver.cu_memcpy_htod_v2)(
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len() * size_of::<T>(),
            )
        })
    }

    /// Write a single element at `index` via `cuMemcpyHtoD_v2` (avoids full-buffer upload).
    pub fn write_at(&mut self, index: usize, value: T) -> Result<(), CudaError> {
        if index >= self.len {
            return Err(CudaError::InvalidInput("device buffer index out of bounds"));
        }
        let byte_off = (index as u64) * (size_of::<T>() as u64);
        check_cu("cuMemcpyHtoD_v2", unsafe {
            (self.ctx.driver.cu_memcpy_htod_v2)(
                self.ptr + byte_off,
                (&value as *const T) as *const c_void,
                size_of::<T>(),
            )
        })
    }

    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<(), CudaError> {
        if dst.len() != self.len {
            return Err(CudaError::InvalidInput("host/device length mismatch on DtoH copy"));
        }
        if self.len == 0 {
            return Ok(());
        }
        check_cu("cuMemcpyDtoH_v2", unsafe {
            (self.ctx.driver.cu_memcpy_dtoh_v2)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                self.byte_len(),
            )
        })
    }

    pub fn to_vec(&self) -> Result<Vec<T>, CudaError> {
        if self.len == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::<T>::with_capacity(self.len);
        let bytes = self.byte_len();
        check_cu("cuMemcpyDtoH_v2", unsafe {
            (self.ctx.driver.cu_memcpy_dtoh_v2)(out.as_mut_ptr() as *mut c_void, self.ptr, bytes)
        })?;
        unsafe {
            out.set_len(self.len);
        }
        Ok(out)
    }
}

impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.ctx.driver.cu_mem_free_v2)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}
