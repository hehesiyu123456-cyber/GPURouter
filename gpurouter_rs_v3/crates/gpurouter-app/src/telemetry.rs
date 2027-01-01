// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Live hardware telemetry with zero mocks:
//! - GPU/VRAM via `gpurouter-cuda::Nvml` (dynamic `nvml.dll`, never allocates CUDA context).
//! - CPU via Win32 `GetSystemTimes` (kernel32.dll delta sampling).
//! - RAM via Win32 `GlobalMemoryStatusEx` (kernel32.dll).

use std::sync::{Arc, Mutex};

use gpurouter_cuda::Nvml;

use crate::json::JsonValue;
use crate::sse::unix_ts_secs;

#[cfg(windows)]
mod win_sys {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct FileTime {
        pub low: u32,
        pub high: u32,
    }

    impl FileTime {
        pub fn as_u64(self) -> u64 {
            ((self.high as u64) << 32) | (self.low as u64)
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct MemoryStatusEx {
        pub dw_length: u32,
        pub dw_memory_load: u32,
        pub ull_total_phys: u64,
        pub ull_avail_phys: u64,
        pub ull_total_page_file: u64,
        pub ull_avail_page_file: u64,
        pub ull_total_virtual: u64,
        pub ull_avail_virtual: u64,
        pub ull_avail_extended_virtual: u64,
    }

    impl Default for MemoryStatusEx {
        fn default() -> Self {
            Self {
                dw_length: std::mem::size_of::<Self>() as u32,
                dw_memory_load: 0,
                ull_total_phys: 0,
                ull_avail_phys: 0,
                ull_total_page_file: 0,
                ull_avail_page_file: 0,
                ull_total_virtual: 0,
                ull_avail_virtual: 0,
                ull_avail_extended_virtual: 0,
            }
        }
    }

    extern "system" {
        pub fn GetSystemTimes(
            lp_idle_time: *mut FileTime,
            lp_kernel_time: *mut FileTime,
            lp_user_time: *mut FileTime,
        ) -> i32;
        pub fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    pub fn read_system_times() -> Option<(u64, u64, u64)> {
        let mut idle = FileTime::default();
        let mut kernel = FileTime::default();
        let mut user = FileTime::default();
        let ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
        if ok != 0 {
            Some((idle.as_u64(), kernel.as_u64(), user.as_u64()))
        } else {
            None
        }
    }

    pub fn read_memory_status() -> Option<(u64, u64, u32)> {
        let mut ms = MemoryStatusEx::default();
        let ok = unsafe { GlobalMemoryStatusEx(&mut ms) };
        if ok != 0 {
            Some((ms.ull_total_phys, ms.ull_avail_phys, ms.dw_memory_load))
        } else {
            None
        }
    }
}

/// Snapshot of live GPU telemetry returned by NVML.
#[derive(Clone, Debug)]
pub struct LiveGpuSnapshot {
    pub available: bool,
    pub device_name: String,
    pub temp_c: u32,
    pub gpu_util_pct: u32,
    pub mem_util_pct: u32,
    pub mem_used_bytes: u64,
    pub mem_free_bytes: u64,
    pub mem_total_bytes: u64,
    pub error: Option<String>,
}

struct TelemetryInner {
    nvml: Option<Nvml>,
    prev_cpu: Option<(u64, u64, u64)>,
    last_cpu_pct: f64,
}

/// Thread-safe live system + NVML telemetry collector.
#[derive(Clone)]
pub struct TelemetryService {
    inner: Arc<Mutex<TelemetryInner>>,
}

impl Default for TelemetryService {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryService {
    pub fn new() -> Self {
        let nvml = Nvml::open().ok();
        #[cfg(windows)]
        let prev_cpu = win_sys::read_system_times();
        #[cfg(not(windows))]
        let prev_cpu = None;
        Self {
            inner: Arc::new(Mutex::new(TelemetryInner {
                nvml,
                prev_cpu,
                last_cpu_pct: 0.0,
            })),
        }
    }

    /// Collect live GPU snapshot via NVML without allocating any CUDA VRAM.
    pub fn gpu_snapshot(&self) -> LiveGpuSnapshot {
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if g.nvml.is_none() {
            g.nvml = Nvml::open().ok();
        }
        match g.nvml.as_ref() {
            Some(nvml) => match nvml.snapshot(0) {
                Ok(t) => LiveGpuSnapshot {
                    available: true,
                    device_name: t.name,
                    temp_c: t.temperature_c,
                    gpu_util_pct: t.gpu_util_pct,
                    mem_util_pct: t.mem_util_pct,
                    mem_used_bytes: t.mem_used_bytes,
                    mem_free_bytes: t.mem_free_bytes,
                    mem_total_bytes: t.mem_total_bytes,
                    error: None,
                },
                Err(e) => LiveGpuSnapshot {
                    available: false,
                    device_name: "unavailable".to_string(),
                    temp_c: 0,
                    gpu_util_pct: 0,
                    mem_util_pct: 0,
                    mem_used_bytes: 0,
                    mem_free_bytes: 0,
                    mem_total_bytes: 0,
                    error: Some(e.to_string()),
                },
            },
            None => LiveGpuSnapshot {
                available: false,
                device_name: "unavailable".to_string(),
                temp_c: 0,
                gpu_util_pct: 0,
                mem_util_pct: 0,
                mem_used_bytes: 0,
                mem_free_bytes: 0,
                mem_total_bytes: 0,
                error: Some("NVML unavailable".to_string()),
            },
        }
    }

    /// Sample real CPU + RAM + GPU + VRAM telemetry as JSON for `/api/telemetry`.
    pub fn sample_json(&self, vram_limit_gb: u32) -> JsonValue {
        let cpu_pct = self.sample_cpu_pct();
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        #[cfg(windows)]
        let (ram_total_mb, ram_free_mb, ram_used_pct) = match win_sys::read_memory_status() {
            Some((total, avail, load)) => (
                total as f64 / (1024.0 * 1024.0),
                avail as f64 / (1024.0 * 1024.0),
                load as f64,
            ),
            None => (0.0, 0.0, 0.0),
        };
        #[cfg(not(windows))]
        let (ram_total_mb, ram_free_mb, ram_used_pct) = (0.0, 0.0, 0.0);
        let ram_used_mb = (ram_total_mb - ram_free_mb).max(0.0);

        let gpu = self.gpu_snapshot();
        let mib = 1024.0 * 1024.0;
        let vram_used_mb = gpu.mem_used_bytes as f64 / mib;
        let vram_free_mb = gpu.mem_free_bytes as f64 / mib;
        let vram_total_mb = gpu.mem_total_bytes as f64 / mib;
        let vram_used_pct = if vram_total_mb > 0.0 {
            (100.0 * vram_used_mb / vram_total_mb).clamp(0.0, 100.0)
        } else {
            0.0
        };

        let mut gpu_obj = vec![
            ("available", JsonValue::Bool(gpu.available)),
            ("device_name", JsonValue::str(&gpu.device_name)),
            ("util_pct", JsonValue::uint(gpu.gpu_util_pct as u64)),
            ("mem_util_pct", JsonValue::uint(gpu.mem_util_pct as u64)),
            (
                "idle_pct",
                JsonValue::uint(100u64.saturating_sub(gpu.gpu_util_pct as u64)),
            ),
            ("temp_c", JsonValue::uint(gpu.temp_c as u64)),
        ];
        if let Some(err) = &gpu.error {
            gpu_obj.push(("error", JsonValue::str(err)));
        }

        JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("ts", JsonValue::uint(unix_ts_secs())),
            (
                "telemetry",
                JsonValue::from_pairs([
                    ("ts", JsonValue::uint(unix_ts_secs())),
                    (
                        "cpu",
                        JsonValue::from_pairs([
                            ("total_pct", JsonValue::Number(round2(cpu_pct))),
                            ("idle_pct", JsonValue::Number(round2((100.0 - cpu_pct).max(0.0)))),
                            ("cores", JsonValue::uint(cores as u64)),
                        ]),
                    ),
                    (
                        "ram",
                        JsonValue::from_pairs([
                            ("used_mb", JsonValue::Number(round1(ram_used_mb))),
                            ("free_mb", JsonValue::Number(round1(ram_free_mb))),
                            ("total_mb", JsonValue::Number(round1(ram_total_mb))),
                            ("used_pct", JsonValue::Number(round2(ram_used_pct))),
                        ]),
                    ),
                    ("gpu", JsonValue::from_pairs(gpu_obj)),
                    (
                        "vram",
                        JsonValue::from_pairs([
                            ("used_mb", JsonValue::Number(round1(vram_used_mb))),
                            ("free_mb", JsonValue::Number(round1(vram_free_mb))),
                            ("total_mb", JsonValue::Number(round1(vram_total_mb))),
                            ("used_bytes", JsonValue::uint(gpu.mem_used_bytes)),
                            ("free_bytes", JsonValue::uint(gpu.mem_free_bytes)),
                            ("total_bytes", JsonValue::uint(gpu.mem_total_bytes)),
                            ("used_pct", JsonValue::Number(round2(vram_used_pct))),
                            ("limit_gb", JsonValue::uint(vram_limit_gb as u64)),
                        ]),
                    ),
                ]),
            ),
        ])
    }

    fn sample_cpu_pct(&self) -> f64 {
        #[cfg(windows)]
        {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(cur) = win_sys::read_system_times() {
                if let Some(prev) = g.prev_cpu {
                    let idle = cur.0.saturating_sub(prev.0);
                    let kernel = cur.1.saturating_sub(prev.1);
                    let user = cur.2.saturating_sub(prev.2);
                    let total = kernel.saturating_add(user);
                    if total > 0 {
                        let busy = total.saturating_sub(idle);
                        g.last_cpu_pct = (100.0 * busy as f64 / total as f64).clamp(0.0, 100.0);
                        g.prev_cpu = Some(cur);
                    }
                } else {
                    g.prev_cpu = Some(cur);
                }
            }
            g.last_cpu_pct
        }
        #[cfg(not(windows))]
        {
            0.0
        }
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
