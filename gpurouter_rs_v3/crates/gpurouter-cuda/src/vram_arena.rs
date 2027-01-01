// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! User-controllable `1..=124` GB VRAM protection cap and arena guard.
//!
//! Mirrors the v2.4.0 `vram_arena.py` semantics:
//! - Default cap: `6` GB (`6144` MiB).
//! - Valid user range: `1..=124` GB (`1024..=126976` MiB).
//! - When unset (default), auto-guard uses `min(6144 MiB, free_bytes * 0.35)`
//!   for streaming-lever triggering, while hard allocation checks enforce both
//!   the configured cap and live `cuMemGetInfo_v2` free VRAM.

use std::mem::size_of;

use crate::driver::{CudaContext, DeviceBuffer};
use crate::CudaError;

pub const AUTO_VRAM_GUARD_DEFAULT_GB: u32 = 6;
pub const AUTO_VRAM_GUARD_MIN_GB: u32 = 1;
pub const AUTO_VRAM_GUARD_MAX_GB: u32 = 124;
pub const AUTO_VRAM_GUARD_MIN_CAP_MB: u64 = (AUTO_VRAM_GUARD_MIN_GB as u64) * 1024;
pub const AUTO_VRAM_GUARD_MAX_CAP_MB: u64 = (AUTO_VRAM_GUARD_MAX_GB as u64) * 1024;
pub const AUTO_VRAM_GUARD_DEFAULT_CAP_MB: u64 = (AUTO_VRAM_GUARD_DEFAULT_GB as u64) * 1024;
pub const AUTO_VRAM_GUARD_FRACTION: f64 = 0.35;

const DILATION_SPARSE_FRACTION: f64 = 1.5;
const DILATION_INDEX_BYTES_PER_CELL: f64 = 10.0;
const DILATION_BASE_BYTES_PER_CELL: f64 = 34.0;
const MIB: u64 = 1024 * 1024;

/// Clamp a user-supplied VRAM limit (GB) into `[1, 124]`.
pub fn clamp_vram_limit_gb(value: Option<f64>, default_gb: u32) -> u32 {
    let Some(num) = value else {
        return default_gb.clamp(AUTO_VRAM_GUARD_MIN_GB, AUTO_VRAM_GUARD_MAX_GB);
    };
    if num.is_nan() || !num.is_finite() {
        return default_gb.clamp(AUTO_VRAM_GUARD_MIN_GB, AUTO_VRAM_GUARD_MAX_GB);
    }
    let rounded = num.round();
    if rounded <= AUTO_VRAM_GUARD_MIN_GB as f64 {
        AUTO_VRAM_GUARD_MIN_GB
    } else if rounded >= AUTO_VRAM_GUARD_MAX_GB as f64 {
        AUTO_VRAM_GUARD_MAX_GB
    } else {
        rounded as u32
    }
}

/// Resolve `(cap_mb, user_override)` from optional MB/GB env strings.
pub fn resolve_vram_cap_mb(cap_mb_env: Option<&str>, cap_gb_env: Option<&str>) -> (u64, bool) {
    if let Some(raw) = cap_mb_env.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(mb_f) = raw.parse::<f64>() {
            if mb_f.is_finite() {
                let mb = mb_f.round().max(0.0) as u64;
                return (
                    mb.clamp(AUTO_VRAM_GUARD_MIN_CAP_MB, AUTO_VRAM_GUARD_MAX_CAP_MB),
                    true,
                );
            }
        }
    }
    if let Some(raw) = cap_gb_env.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(gb) = raw.parse::<f64>() {
            if gb.is_finite() {
                let mb = (gb * 1024.0).round().max(0.0) as u64;
                return (
                    mb.clamp(AUTO_VRAM_GUARD_MIN_CAP_MB, AUTO_VRAM_GUARD_MAX_CAP_MB),
                    true,
                );
            }
        }
    }
    (AUTO_VRAM_GUARD_DEFAULT_CAP_MB, false)
}

/// Pure-CPU peak VRAM estimator for bit-sliced dilation (parity with v2.4.0).
pub fn estimate_dilation_peak_bytes(nl: usize, ny: usize, nx: usize, k: usize) -> u64 {
    let cells = nl.saturating_mul(ny).saturating_mul(nx) as f64;
    if cells <= 0.0 {
        return 0;
    }
    let k_eff = k.min(2) as f64;
    let sparse_cells = cells * DILATION_SPARSE_FRACTION * (1.0 + k_eff * 0.35);
    (cells * DILATION_BASE_BYTES_PER_CELL
        + sparse_cells * DILATION_INDEX_BYTES_PER_CELL
        + 2.0 * cells * 8.0) as u64
}

#[derive(Debug, Clone)]
pub struct AutoGuardDecision {
    pub triggered: bool,
    pub reason: &'static str,
    pub estimated_peak_bytes: u64,
    pub free_bytes: u64,
    pub cap_mb: u64,
    pub pool_cap_mb: u64,
    pub user_override: bool,
}

/// Enforces user-configured `1..=124` GB VRAM cap against real `cuMemGetInfo_v2` free VRAM.
#[derive(Debug, Clone)]
pub struct VramArenaGuard {
    cap_mb: u64,
    user_override: bool,
    safety_fraction: f64,
    tracked_bytes: u64,
    peak_tracked_bytes: u64,
}

impl Default for VramArenaGuard {
    fn default() -> Self {
        Self::with_default_cap()
    }
}

impl VramArenaGuard {
    pub fn with_default_cap() -> Self {
        Self {
            cap_mb: AUTO_VRAM_GUARD_DEFAULT_CAP_MB,
            user_override: false,
            safety_fraction: AUTO_VRAM_GUARD_FRACTION,
            tracked_bytes: 0,
            peak_tracked_bytes: 0,
        }
    }

    pub fn from_gb(limit_gb: u32, user_override: bool) -> Self {
        let clamped_gb = limit_gb.clamp(AUTO_VRAM_GUARD_MIN_GB, AUTO_VRAM_GUARD_MAX_GB);
        Self {
            cap_mb: (clamped_gb as u64) * 1024,
            user_override,
            safety_fraction: AUTO_VRAM_GUARD_FRACTION,
            tracked_bytes: 0,
            peak_tracked_bytes: 0,
        }
    }

    pub fn from_mb(limit_mb: u64, user_override: bool) -> Self {
        Self {
            cap_mb: limit_mb.clamp(AUTO_VRAM_GUARD_MIN_CAP_MB, AUTO_VRAM_GUARD_MAX_CAP_MB),
            user_override,
            safety_fraction: AUTO_VRAM_GUARD_FRACTION,
            tracked_bytes: 0,
            peak_tracked_bytes: 0,
        }
    }

    pub fn from_env() -> Self {
        let cap_mb_env = std::env::var("GPUROUTER_AUTO_VRAM_GUARD_CAP_MB").ok();
        let cap_gb_env = std::env::var("GPUROUTER_AUTO_VRAM_GUARD_CAP_GB").ok();
        let (cap_mb, user_override) =
            resolve_vram_cap_mb(cap_mb_env.as_deref(), cap_gb_env.as_deref());
        let fraction = std::env::var("GPUROUTER_AUTO_VRAM_GUARD_FRACTION")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|f| f.is_finite())
            .map(|f| f.clamp(0.05, 0.95))
            .unwrap_or(AUTO_VRAM_GUARD_FRACTION);
        Self {
            cap_mb,
            user_override,
            safety_fraction: fraction,
            tracked_bytes: 0,
            peak_tracked_bytes: 0,
        }
    }

    pub fn cap_mb(&self) -> u64 {
        self.cap_mb
    }

    pub fn cap_bytes(&self) -> u64 {
        self.cap_mb * MIB
    }

    pub fn user_override(&self) -> bool {
        self.user_override
    }

    pub fn tracked_bytes(&self) -> u64 {
        self.tracked_bytes
    }

    pub fn peak_tracked_bytes(&self) -> u64 {
        self.peak_tracked_bytes
    }

    /// Evaluate whether the low-VRAM streaming levers should trigger for `(nl, ny, nx)`.
    pub fn evaluate_auto_guard(
        &self,
        nl: usize,
        ny: usize,
        nx: usize,
        k: usize,
        free_bytes: u64,
    ) -> AutoGuardDecision {
        let estimate = estimate_dilation_peak_bytes(nl, ny, nx, k);
        let (threshold, pool_cap_mb) = if self.user_override {
            (self.cap_bytes(), self.cap_mb)
        } else {
            let frac_bytes = (free_bytes as f64 * self.safety_fraction) as u64;
            let mut pool_cap = self.cap_mb.min(AUTO_VRAM_GUARD_DEFAULT_CAP_MB);
            if free_bytes > 0 {
                pool_cap = pool_cap.min(frac_bytes / MIB);
            }
            (frac_bytes, pool_cap.max(256))
        };

        let (triggered, reason) = if self.user_override && estimate > threshold {
            (true, "estimated_peak_above_user_cap")
        } else if !self.user_override && free_bytes > 0 && estimate > threshold {
            (true, "estimated_peak_above_free_fraction")
        } else if self.user_override {
            (false, "within_user_cap")
        } else if free_bytes > 0 {
            (false, "within_free_budget")
        } else {
            (false, "device_query_unavailable")
        };

        AutoGuardDecision {
            triggered,
            reason,
            estimated_peak_bytes: estimate,
            free_bytes,
            cap_mb: self.cap_mb,
            pool_cap_mb,
            user_override: self.user_override,
        }
    }

    /// Check whether `request_bytes` can be allocated within BOTH the configured cap
    /// and the real free VRAM returned by `cuMemGetInfo_v2`.
    pub fn check_allocation(&self, request_bytes: u64, free_bytes: u64) -> Result<(), CudaError> {
        let projected = self.tracked_bytes.saturating_add(request_bytes);
        let cap_bytes = self.cap_bytes();
        if projected > cap_bytes {
            return Err(CudaError::VramCapExceeded {
                requested_bytes: request_bytes,
                tracked_bytes: self.tracked_bytes,
                cap_bytes,
                free_bytes,
            });
        }
        if request_bytes > free_bytes {
            return Err(CudaError::VramInsufficientFree {
                requested_bytes: request_bytes,
                free_bytes,
                cap_bytes,
            });
        }
        Ok(())
    }

    /// Record a freed allocation size (saturating at zero).
    pub fn record_free(&mut self, bytes: u64) {
        self.tracked_bytes = self.tracked_bytes.saturating_sub(bytes);
    }

    /// Validate against both the cap and real `cuMemGetInfo_v2` free VRAM, then allocate.
    pub fn alloc_guarded<T: Copy>(
        &mut self,
        ctx: &CudaContext,
        len: usize,
    ) -> Result<DeviceBuffer<T>, CudaError> {
        let req = (len as u64)
            .checked_mul(size_of::<T>() as u64)
            .ok_or(CudaError::InvalidInput("guarded allocation byte overflow"))?;
        let (free_bytes, _total_bytes) = ctx.mem_info()?;
        self.check_allocation(req, free_bytes as u64)?;
        let buf = ctx.alloc::<T>(len)?;
        self.tracked_bytes = self.tracked_bytes.saturating_add(req);
        if self.tracked_bytes > self.peak_tracked_bytes {
            self.peak_tracked_bytes = self.tracked_bytes;
        }
        Ok(buf)
    }
}
