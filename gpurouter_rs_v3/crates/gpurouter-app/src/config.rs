// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Runtime configuration and Chinese-path-safe JSON persistence.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::json::JsonValue;

/// Default loopback port compatible with `gpurouter-lceda-plugin-v2.4.0.eext`.
pub const DEFAULT_PORT: u16 = 8765;
/// Loopback-only bind host.
pub const LOOPBACK_HOST: &str = "127.0.0.1";
/// Minimum allowed user-selectable VRAM limit in GiB.
pub const VRAM_LIMIT_MIN_GB: u32 = gpurouter_cuda::AUTO_VRAM_GUARD_MIN_GB;
/// Maximum allowed user-selectable VRAM limit in GiB.
pub const VRAM_LIMIT_MAX_GB: u32 = gpurouter_cuda::AUTO_VRAM_GUARD_MAX_GB;
/// Default user-selectable VRAM limit in GiB.
pub const VRAM_LIMIT_DEFAULT_GB: u32 = gpurouter_cuda::AUTO_VRAM_GUARD_DEFAULT_GB;
/// Public unified version string.
pub const APP_VERSION: &str = "2.4.2";

/// Validated runtime settings persisted to disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Loopback TCP port (`0` selects an ephemeral port for tests).
    pub port: u16,
    /// User-selectable VRAM guard limit in GiB (`1..=124`, default `6`).
    pub vram_limit_gb: u32,
    /// Optional path to persist settings JSON (supports Unicode/Chinese paths).
    pub config_path: Option<PathBuf>,
    /// Optional directory overriding embedded static assets.
    pub static_dir: Option<PathBuf>,
    /// SSE heartbeat interval in milliseconds.
    pub sse_heartbeat_ms: u64,
    /// Maximum HTTP request JSON body size in bytes.
    pub max_json_bytes: usize,
    /// Maximum DSN/upload body size in bytes.
    pub max_upload_bytes: usize,
    /// Active default routing preset (`reference` or `humanlike`).
    pub default_preset: String,
    /// Whether the desktop companion sidebar shell is attached.
    pub desktop_sidebar: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            port: DEFAULT_PORT,
            vram_limit_gb: VRAM_LIMIT_DEFAULT_GB,
            config_path: None,
            static_dir: None,
            sse_heartbeat_ms: 15_000,
            max_json_bytes: 1024 * 1024,
            max_upload_bytes: 64 * 1024 * 1024,
            default_preset: "humanlike".to_string(),
            desktop_sidebar: false,
        }
    }
}

/// Resolve default settings JSON path under `%LOCALAPPDATA%\GPURouter\settings.json`.
pub fn default_config_path() -> PathBuf {
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("GPURouter").join("settings.json");
        }
    }
    std::env::temp_dir().join("GPURouter").join("settings.json")
}

/// Clamp any integer VRAM limit into `1..=124`.
pub fn clamp_vram_limit_gb(value: i64) -> u32 {
    gpurouter_cuda::clamp_vram_limit_gb(Some(value as f64), VRAM_LIMIT_DEFAULT_GB)
}

/// Strictly validate a JSON value as an integer `vram_limit_gb` in `1..=124`.
pub fn parse_vram_limit_gb(value: &JsonValue) -> Result<u32, String> {
    let raw = value
        .as_i64_exact()
        .ok_or_else(|| "vram_limit_gb must be an integer between 1 and 124".to_string())?;
    if raw < VRAM_LIMIT_MIN_GB as i64 || raw > VRAM_LIMIT_MAX_GB as i64 {
        return Err(format!(
            "vram_limit_gb must be between {} and {} (got {})",
            VRAM_LIMIT_MIN_GB, VRAM_LIMIT_MAX_GB, raw
        ));
    }
    Ok(raw as u32)
}

impl RuntimeConfig {
    /// Load persisted settings from `path` if it exists; falls back to defaults.
    pub fn load_from(path: &Path) -> io::Result<Self> {
        let mut cfg = Self::default();
        cfg.config_path = Some(path.to_path_buf());
        if !path.is_file() {
            return Ok(cfg);
        }
        let text = fs::read_to_string(path)?;
        let value = JsonValue::parse(&text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        if let Some(v) = value.get("vram_limit_gb") {
            if let Some(n) = v.as_i64_exact() {
                cfg.vram_limit_gb = clamp_vram_limit_gb(n);
            }
        }
        if let Some(p) = value.get("default_preset").and_then(|v| v.as_str()) {
            if matches!(p, "reference" | "humanlike") {
                cfg.default_preset = p.to_string();
            }
        }
        Ok(cfg)
    }

    /// Atomically persist settings JSON to `self.config_path` (if configured).
    pub fn save(&self) -> io::Result<()> {
        let Some(path) = self.config_path.as_deref() else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_name = format!(
            ".{}.tmp.{}",
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("settings.json"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        let payload = self.to_settings_json().to_json_pretty();
        fs::write(&tmp_path, payload.as_bytes())?;
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp_path, path)
    }

    /// Serialize the public settings representation for `/api/settings`.
    pub fn to_settings_json(&self) -> JsonValue {
        JsonValue::from_pairs([
            ("vram_limit_gb", JsonValue::uint(self.vram_limit_gb as u64)),
            ("vram_limit_min_gb", JsonValue::uint(VRAM_LIMIT_MIN_GB as u64)),
            ("vram_limit_max_gb", JsonValue::uint(VRAM_LIMIT_MAX_GB as u64)),
            (
                "vram_limit_default_gb",
                JsonValue::uint(VRAM_LIMIT_DEFAULT_GB as u64),
            ),
            ("default_preset", JsonValue::str(&self.default_preset)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_bounds_and_chinese_path() {
        assert_eq!(clamp_vram_limit_gb(0), 1);
        assert_eq!(clamp_vram_limit_gb(256), 124);
        assert!(parse_vram_limit_gb(&JsonValue::uint(0)).is_err());
        assert!(parse_vram_limit_gb(&JsonValue::uint(125)).is_err());
        assert_eq!(parse_vram_limit_gb(&JsonValue::uint(6)), Ok(6));

        let dir = std::env::temp_dir().join(format!("gpurouter_v3_配置_{}", std::process::id()));
        let file = dir.join("设置.json");
        let cfg = RuntimeConfig {
            vram_limit_gb: 10,
            config_path: Some(file.clone()),
            ..RuntimeConfig::default()
        };
        cfg.save().unwrap();
        assert_eq!(RuntimeConfig::load_from(&file).unwrap().vram_limit_gb, 10);
        let _ = fs::remove_dir_all(&dir);
    }
}
