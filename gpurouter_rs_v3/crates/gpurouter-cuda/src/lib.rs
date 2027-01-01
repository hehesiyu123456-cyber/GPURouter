// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Zero-dependency pure-Rust CUDA Driver / NVML layer with embedded PTX kernels.

pub mod driver;
pub mod ffi;
pub mod kernels;
pub mod nvml;
pub mod vram_arena;

use std::fmt;

pub use driver::{CudaContext, CudaDriver, CudaFunction, CudaModule, DeviceBuffer};
pub use kernels::{
    KernelLibrary, CORE_KERNEL_NAMES, DIR_V22_KERNEL_NAMES, DIR_V24_KERNEL_NAMES,
    PTX_WAVEFRONT_CORE, PTX_WAVEFRONT_DIR_V22, PTX_WAVEFRONT_DIR_V24,
};
pub use nvml::{GpuTelemetry, Nvml};
pub use vram_arena::{
    clamp_vram_limit_gb, estimate_dilation_peak_bytes, resolve_vram_cap_mb, AutoGuardDecision,
    VramArenaGuard, AUTO_VRAM_GUARD_DEFAULT_GB, AUTO_VRAM_GUARD_MAX_GB, AUTO_VRAM_GUARD_MIN_GB,
};

#[derive(Debug, Clone)]
pub enum CudaError {
    NotNvidiaDevice(String),
    LibraryLoad { library: String, os_error: u32 },
    SymbolNotFound { library: String, symbol: String },
    DriverApi { call: &'static str, code: i32 },
    NvmlApi { call: &'static str, code: i32 },
    InvalidInput(&'static str),
    VramCapExceeded {
        requested_bytes: u64,
        tracked_bytes: u64,
        cap_bytes: u64,
        free_bytes: u64,
    },
    VramInsufficientFree {
        requested_bytes: u64,
        free_bytes: u64,
        cap_bytes: u64,
    },
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotNvidiaDevice(msg) => write!(f, "non-NVIDIA device rejected: {msg}"),
            Self::LibraryLoad { library, os_error } => {
                write!(f, "failed to load library '{library}' (Win32 error {os_error})")
            }
            Self::SymbolNotFound { library, symbol } => {
                write!(f, "missing symbol '{symbol}' in '{library}'")
            }
            Self::DriverApi { call, code } => {
                write!(f, "CUDA driver call '{call}' failed with CUresult {code}")
            }
            Self::NvmlApi { call, code } => {
                write!(f, "NVML call '{call}' failed with nvmlReturn_t {code}")
            }
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::VramCapExceeded {
                requested_bytes,
                tracked_bytes,
                cap_bytes,
                free_bytes,
            } => write!(
                f,
                "VRAM cap exceeded: requested={requested_bytes} B, tracked={tracked_bytes} B, cap={cap_bytes} B, free={free_bytes} B"
            ),
            Self::VramInsufficientFree {
                requested_bytes,
                free_bytes,
                cap_bytes,
            } => write!(
                f,
                "insufficient free VRAM: requested={requested_bytes} B, free={free_bytes} B, cap={cap_bytes} B"
            ),
        }
    }
}

impl std::error::Error for CudaError {}

pub const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;
pub const CUDA_ERROR_NO_DEVICE: i32 = 100;
pub const CUDA_ERROR_INVALID_DEVICE: i32 = 101;
pub const CUDA_ERROR_NO_BINARY_FOR_GPU: i32 = 209;
pub const CUDA_ERROR_UNSUPPORTED_PTX_VERSION: i32 = 222;

pub const MIN_REQUIRED_PTX_ISA: &str = "8.8";
pub const MIN_REQUIRED_GPU_ARCH: &str = "sm_61 (GTX 10 / Pascal 及以上 NVIDIA 显卡)";
pub const MIN_REQUIRED_NVIDIA_DRIVER: &str = "575.00 (R575+)";
pub const NVIDIA_DRIVER_DOWNLOAD_URL: &str = "https://www.nvidia.cn/drivers/";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaDiagKind {
    MissingNvidiaDriver,
    UnsupportedPtxOrOldDriver,
    VramInsufficientOrCapExceeded,
    OtherDriverError,
}

impl CudaDiagKind {
    /// Distinct CLI exit code for automation / diagnostics.
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::MissingNvidiaDriver => 10,
            Self::UnsupportedPtxOrOldDriver => 11,
            Self::VramInsufficientOrCapExceeded => 12,
            Self::OtherDriverError => 1,
        }
    }

    pub const fn code_label(self) -> &'static str {
        match self {
            Self::MissingNvidiaDriver => "MISSING_NVIDIA_DRIVER",
            Self::UnsupportedPtxOrOldDriver => "UNSUPPORTED_PTX_OR_OLD_DRIVER",
            Self::VramInsufficientOrCapExceeded => "VRAM_GUARD_OR_OOM",
            Self::OtherDriverError => "CUDA_DRIVER_ERROR",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CudaDiagnostic {
    pub kind: CudaDiagKind,
    pub cu_error_code: Option<i32>,
    pub installed_driver: Option<String>,
    pub title_zh: String,
    pub message_zh: String,
    pub raw_error: String,
}

/// Classify a `CudaError` into an actionable Chinese user diagnostic with driver version,
/// PTX ISA / minimum driver requirements, and official NVIDIA driver download URL.
pub fn classify_cuda_error(err: &CudaError, installed_driver: Option<&str>) -> CudaDiagnostic {
    let raw_error = err.to_string();
    let driver_str = installed_driver
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let driver_display = driver_str.as_deref().unwrap_or("未检测到").to_owned();

    match err {
        CudaError::NotNvidiaDevice(_)
        | CudaError::LibraryLoad { .. }
        | CudaError::DriverApi {
            code: CUDA_ERROR_NO_DEVICE | CUDA_ERROR_INVALID_DEVICE,
            ..
        } => CudaDiagnostic {
            kind: CudaDiagKind::MissingNvidiaDriver,
            cu_error_code: match err {
                CudaError::DriverApi { code, .. } => Some(*code),
                _ => None,
            },
            installed_driver: driver_str,
            title_zh: "GPURouter — 未检测到可用的 NVIDIA GPU 或驱动".to_owned(),
            message_zh: format!(
                "未检测到可用的 NVIDIA 显卡或 CUDA 驱动（nvcuda.dll / nvml.dll 缺失或初始化失败）。\n\
                 当前驱动版本：{driver_display}\n\
                 硬件与驱动要求：{MIN_REQUIRED_GPU_ARCH}，驱动版本 >= {MIN_REQUIRED_NVIDIA_DRIVER}\n\
                 官方驱动下载：{NVIDIA_DRIVER_DOWNLOAD_URL}\n\n\
                 技术详情：{raw_error}"
            ),
            raw_error,
        },
        CudaError::DriverApi {
            code: code @ (CUDA_ERROR_UNSUPPORTED_PTX_VERSION | CUDA_ERROR_NO_BINARY_FOR_GPU),
            ..
        } => {
            let reason = if *code == CUDA_ERROR_UNSUPPORTED_PTX_VERSION {
                format!(
                    "当前 NVIDIA 驱动版本过旧，不支持内嵌 PTX ISA {MIN_REQUIRED_PTX_ISA}（CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222）。"
                )
            } else {
                format!(
                    "当前显卡架构或驱动版本不支持内嵌 PTX 内核（CUDA_ERROR_NO_BINARY_FOR_GPU = 209，需 {MIN_REQUIRED_GPU_ARCH}）。"
                )
            };
            CudaDiagnostic {
                kind: CudaDiagKind::UnsupportedPtxOrOldDriver,
                cu_error_code: Some(*code),
                installed_driver: driver_str,
                title_zh: "GPURouter — NVIDIA 驱动版本过旧或不兼容".to_owned(),
                message_zh: format!(
                    "{reason}\n\
                     当前已安装驱动版本：{driver_display}\n\
                     所需最低驱动版本：{MIN_REQUIRED_NVIDIA_DRIVER}（PTX ISA {MIN_REQUIRED_PTX_ISA} / {MIN_REQUIRED_GPU_ARCH}）\n\
                     请前往 NVIDIA 官网更新显卡驱动：{NVIDIA_DRIVER_DOWNLOAD_URL}\n\n\
                     技术详情：{raw_error}"
                ),
                raw_error,
            }
        }
        CudaError::VramCapExceeded {
            requested_bytes,
            tracked_bytes,
            cap_bytes,
            free_bytes,
        } => {
            let mib = |b: u64| (b as f64) / (1024.0 * 1024.0);
            CudaDiagnostic {
                kind: CudaDiagKind::VramInsufficientOrCapExceeded,
                cu_error_code: None,
                installed_driver: driver_str,
                title_zh: "GPURouter — 显存守卫触发（超出上限）".to_owned(),
                message_zh: format!(
                    "本次布线申请显存超出显存守卫上限（支持范围 {AUTO_VRAM_GUARD_MIN_GB}–{AUTO_VRAM_GUARD_MAX_GB} GB）。\n\
                     申请：{:.1} MiB | 已追踪：{:.1} MiB | 上限：{:.1} MiB | 当前空闲：{:.1} MiB\n\
                     建议：在设置或命令行中适当调大 --vram-limit-gb（1–124 GB），或增大网格间距 --pitch，或关闭其他占用显存的程序。\n\n\
                     技术详情：{raw_error}",
                    mib(*requested_bytes),
                    mib(*tracked_bytes),
                    mib(*cap_bytes),
                    mib(*free_bytes)
                ),
                raw_error,
            }
        }
        CudaError::VramInsufficientFree {
            requested_bytes,
            free_bytes,
            cap_bytes,
        } => {
            let mib = |b: u64| (b as f64) / (1024.0 * 1024.0);
            CudaDiagnostic {
                kind: CudaDiagKind::VramInsufficientOrCapExceeded,
                cu_error_code: None,
                installed_driver: driver_str,
                title_zh: "GPURouter — 可用显存不足".to_owned(),
                message_zh: format!(
                    "GPU 当前空闲显存不足以完成本次分配。\n\
                     申请：{:.1} MiB | 当前空闲：{:.1} MiB | 守卫上限：{:.1} MiB\n\
                     建议：关闭其他高显存应用、调低 --vram-limit-gb 或增大 --pitch 后重试。\n\n\
                     技术详情：{raw_error}",
                    mib(*requested_bytes),
                    mib(*free_bytes),
                    mib(*cap_bytes)
                ),
                raw_error,
            }
        }
        CudaError::DriverApi {
            code: CUDA_ERROR_OUT_OF_MEMORY,
            ..
        } => CudaDiagnostic {
            kind: CudaDiagKind::VramInsufficientOrCapExceeded,
            cu_error_code: Some(CUDA_ERROR_OUT_OF_MEMORY),
            installed_driver: driver_str,
            title_zh: "GPURouter — GPU 显存不足 (OOM)".to_owned(),
            message_zh: format!(
                "CUDA 驱动报告显存不足（CUDA_ERROR_OUT_OF_MEMORY = 2）。\n\
                 当前驱动版本：{driver_display}\n\
                 建议：关闭其他占用显存的程序、调低 --vram-limit-gb（1–124 GB）或增大 --pitch 后重试。\n\n\
                 技术详情：{raw_error}"
            ),
            raw_error,
        },
        _ => CudaDiagnostic {
            kind: CudaDiagKind::OtherDriverError,
            cu_error_code: match err {
                CudaError::DriverApi { code, .. } => Some(*code),
                CudaError::NvmlApi { code, .. } => Some(*code),
                _ => None,
            },
            installed_driver: driver_str,
            title_zh: "GPURouter — CUDA 运行环境异常".to_owned(),
            message_zh: format!(
                "CUDA 运行环境初始化或执行失败。\n\
                 当前驱动版本：{driver_display}\n\
                 官方驱动下载：{NVIDIA_DRIVER_DOWNLOAD_URL}\n\n\
                 技术详情：{raw_error}"
            ),
            raw_error,
        },
    }
}

/// Summary returned when CUDA driver, GPU context, and embedded PTX kernels all pass preflight.
#[derive(Debug, Clone)]
pub struct CudaEnvPreflight {
    pub device_name: String,
    pub driver_version: Option<String>,
    pub cuda_driver_version: Option<String>,
    pub vram_free_bytes: usize,
    pub vram_total_bytes: usize,
    pub kernel_count: usize,
}

/// Probe NVIDIA driver, GPU context, and PTX JIT module loading, then release VRAM cleanly.
pub fn preflight_cuda_environment() -> Result<CudaEnvPreflight, CudaDiagnostic> {
    let installed_driver = Nvml::query_installed_driver_version();
    let driver = CudaDriver::open()
        .map_err(|e| classify_cuda_error(&e, installed_driver.as_deref()))?;
    let cuda_driver_version = driver
        .cuda_driver_version()
        .map(CudaDriver::format_cuda_version);
    let effective_driver = installed_driver.clone().or_else(|| {
        cuda_driver_version
            .as_ref()
            .map(|c| format!("CUDA UMD {c}"))
    });
    let ctx = CudaContext::new(&driver, 0)
        .map_err(|e| classify_cuda_error(&e, effective_driver.as_deref()))?;
    let device_name = ctx.device_name().to_owned();
    let (vram_free_bytes, vram_total_bytes) = ctx
        .mem_info()
        .map_err(|e| classify_cuda_error(&e, effective_driver.as_deref()))?;
    let kernels = KernelLibrary::load(&ctx)
        .map_err(|e| classify_cuda_error(&e, effective_driver.as_deref()))?;
    let kernel_count = kernels.kernel_count();
    drop(kernels);
    drop(ctx);
    Ok(CudaEnvPreflight {
        device_name,
        driver_version: installed_driver,
        cuda_driver_version,
        vram_free_bytes,
        vram_total_bytes,
        kernel_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_missing_nvcuda_driver() {
        let err = CudaError::NotNvidiaDevice(
            r"NVIDIA CUDA driver unavailable at C:\Windows\System32\nvcuda.dll".to_owned(),
        );
        let d = classify_cuda_error(&err, None);
        assert_eq!(d.kind, CudaDiagKind::MissingNvidiaDriver);
        assert_eq!(d.kind.exit_code(), 10);
        assert!(d.message_zh.contains("nvcuda.dll"));
        assert!(d.message_zh.contains(NVIDIA_DRIVER_DOWNLOAD_URL));
        assert!(d.message_zh.contains("575.00"));
    }

    #[test]
    fn classify_unsupported_ptx_version_222_and_no_binary_209() {
        let err222 = CudaError::DriverApi {
            call: "cuModuleLoadDataEx",
            code: CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
        };
        let d222 = classify_cuda_error(&err222, Some("551.86"));
        assert_eq!(d222.kind, CudaDiagKind::UnsupportedPtxOrOldDriver);
        assert_eq!(d222.kind.exit_code(), 11);
        assert_eq!(d222.cu_error_code, Some(222));
        assert!(d222.message_zh.contains("551.86"));
        assert!(d222.message_zh.contains("575.00"));
        assert!(d222.message_zh.contains("222"));
        assert!(d222.message_zh.contains(NVIDIA_DRIVER_DOWNLOAD_URL));

        let err209 = CudaError::DriverApi {
            call: "cuModuleLoadDataEx",
            code: CUDA_ERROR_NO_BINARY_FOR_GPU,
        };
        let d209 = classify_cuda_error(&err209, Some("566.14"));
        assert_eq!(d209.kind, CudaDiagKind::UnsupportedPtxOrOldDriver);
        assert_eq!(d209.cu_error_code, Some(209));
        assert!(d209.message_zh.contains("209"));
        assert!(d209.message_zh.contains("566.14"));
        assert!(d209.message_zh.contains("sm_61"));
    }

    #[test]
    fn classify_vram_guard_and_oom_errors() {
        let cap_err = CudaError::VramCapExceeded {
            requested_bytes: 512 * 1024 * 1024,
            tracked_bytes: 5800 * 1024 * 1024,
            cap_bytes: 6144 * 1024 * 1024,
            free_bytes: 4096 * 1024 * 1024,
        };
        let dc = classify_cuda_error(&cap_err, Some("610.88"));
        assert_eq!(dc.kind, CudaDiagKind::VramInsufficientOrCapExceeded);
        assert_eq!(dc.kind.exit_code(), 12);
        assert!(dc.message_zh.contains("1–124 GB"));

        let free_err = CudaError::VramInsufficientFree {
            requested_bytes: 2048 * 1024 * 1024,
            free_bytes: 512 * 1024 * 1024,
            cap_bytes: 6144 * 1024 * 1024,
        };
        let df = classify_cuda_error(&free_err, Some("610.88"));
        assert_eq!(df.kind, CudaDiagKind::VramInsufficientOrCapExceeded);
        assert!(df.message_zh.contains("空闲显存不足"));

        let oom_err = CudaError::DriverApi {
            call: "cuMemAlloc_v2",
            code: CUDA_ERROR_OUT_OF_MEMORY,
        };
        let do_ = classify_cuda_error(&oom_err, Some("610.88"));
        assert_eq!(do_.kind, CudaDiagKind::VramInsufficientOrCapExceeded);
        assert_eq!(do_.cu_error_code, Some(2));
    }
}
