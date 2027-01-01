// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Pure-local board snapshot store (keep-latest-5 pruning, Unicode-path safe).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::json::JsonValue;
use crate::sse::unix_ts_secs;

pub const DEFAULT_KEEP_LATEST: usize = 5;
static SNAP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Default snapshot storage under `%LOCALAPPDATA%\GPURouter\snapshots`.
pub fn default_snapshots_dir() -> PathBuf {
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let t = local_app.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join("GPURouter").join("snapshots");
        }
    }
    std::env::temp_dir().join("GPURouter").join("snapshots")
}

fn safe_id(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len() <= 80
        && !raw.contains("..")
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn sanitize_board(name: &str) -> String {
    let s: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    if s.trim_matches(['_', '.']).is_empty() {
        "board".to_string()
    } else {
        s
    }
}

/// Persist one snapshot record and prune oldest entries past `keep_latest`.
pub fn save_snapshot(
    base_dir: &Path,
    board_name: &str,
    reason: &str,
    dsn_text: &str,
    ses_text: &str,
    track_count: u64,
    via_count: u64,
    keep_latest: usize,
) -> Result<JsonValue, String> {
    fs::create_dir_all(base_dir).map_err(|e| format!("create snapshots dir: {e}"))?;
    let ts = unix_ts_secs();
    let seq = SNAP_SEQ.fetch_add(1, Ordering::Relaxed);
    let snap_id = format!("snap_{}_{:06}", ts, seq);
    let has_ses = !ses_text.trim().is_empty();
    let has_dsn = !dsn_text.trim().is_empty();
    let format = if has_ses {
        "ses"
    } else if has_dsn {
        "dsn"
    } else {
        "empty"
    };

    let ses_path = base_dir.join(format!("{snap_id}.ses"));
    let dsn_path = base_dir.join(format!("{snap_id}.dsn"));
    let json_path = base_dir.join(format!("{snap_id}.json"));

    if has_ses {
        fs::write(&ses_path, ses_text.as_bytes()).map_err(|e| format!("write ses: {e}"))?;
    }
    if has_dsn {
        fs::write(&dsn_path, dsn_text.as_bytes()).map_err(|e| format!("write dsn: {e}"))?;
    }

    let import_path = if has_ses {
        ses_path.display().to_string()
    } else if has_dsn {
        dsn_path.display().to_string()
    } else {
        json_path.display().to_string()
    };

    let mut rec = vec![
        ("id", JsonValue::str(&snap_id)),
        ("ts", JsonValue::uint(ts)),
        ("seq", JsonValue::uint(seq)),
        ("board_name", JsonValue::str(if board_name.trim().is_empty() { "board" } else { board_name.trim() })),
        ("safe_board", JsonValue::str(sanitize_board(board_name))),
        ("reason", JsonValue::str(if reason.trim().is_empty() { "manual" } else { reason.trim() })),
        ("track_count", JsonValue::uint(track_count)),
        ("via_count", JsonValue::uint(via_count)),
        ("has_ses", JsonValue::Bool(has_ses)),
        ("has_dsn", JsonValue::Bool(has_dsn)),
        ("format", JsonValue::str(format)),
        ("import_path", JsonValue::str(&import_path)),
    ];
    let summary = JsonValue::from_pairs(rec.clone());
    if has_ses {
        rec.push(("ses_text", JsonValue::str(ses_text)));
    }
    if has_dsn {
        rec.push(("dsn_text", JsonValue::str(dsn_text)));
    }
    fs::write(&json_path, JsonValue::from_pairs(rec).to_json_pretty().as_bytes())
        .map_err(|e| format!("write snapshot json: {e}"))?;

    prune_snapshots(base_dir, keep_latest.max(1));
    Ok(summary)
}

fn prune_snapshots(base_dir: &Path, keep: usize) {
    let Ok(rd) = fs::read_dir(base_dir) else {
        return;
    };
    let mut entries: Vec<(u64, u64, String, PathBuf)> = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if !safe_id(&stem) {
            continue;
        }
        let (ts, seq) = fs::read_to_string(&path)
            .ok()
            .and_then(|t| JsonValue::parse(&t).ok())
            .map(|v| {
                (
                    v.get("ts").and_then(|x| x.as_i64_exact()).unwrap_or(0) as u64,
                    v.get("seq").and_then(|x| x.as_i64_exact()).unwrap_or(0) as u64,
                )
            })
            .unwrap_or((0, 0));
        entries.push((ts, seq, stem, path));
    }
    entries.sort_by(|a, b| (b.0, b.1, &b.2).cmp(&(a.0, a.1, &a.2)));
    for (_, _, stem, _) in entries.into_iter().skip(keep) {
        for ext in ["json", "ses", "dsn"] {
            let _ = fs::remove_file(base_dir.join(format!("{stem}.{ext}")));
        }
    }
}

/// List newest-first snapshot metadata summaries.
pub fn list_snapshots(base_dir: &Path) -> Vec<JsonValue> {
    let Ok(rd) = fs::read_dir(base_dir) else {
        return Vec::new();
    };
    let mut rows: Vec<(u64, u64, String, JsonValue)> = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(v) = JsonValue::parse(&text) else {
            continue;
        };
        let id = v.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let ts = v.get("ts").and_then(|x| x.as_i64_exact()).unwrap_or(0) as u64;
        let seq = v.get("seq").and_then(|x| x.as_i64_exact()).unwrap_or(0) as u64;
        let summary = JsonValue::from_pairs([
            ("id", JsonValue::str(&id)),
            ("ts", JsonValue::uint(ts)),
            ("board_name", v.get("board_name").cloned().unwrap_or_else(|| JsonValue::str("board"))),
            ("reason", v.get("reason").cloned().unwrap_or_else(|| JsonValue::str("manual"))),
            ("track_count", v.get("track_count").cloned().unwrap_or_else(|| JsonValue::uint(0))),
            ("via_count", v.get("via_count").cloned().unwrap_or_else(|| JsonValue::uint(0))),
            ("format", v.get("format").cloned().unwrap_or_else(|| JsonValue::str("empty"))),
            ("import_path", v.get("import_path").cloned().unwrap_or_else(|| JsonValue::str(""))),
        ]);
        rows.push((ts, seq, id, summary));
    }
    rows.sort_by(|a, b| (b.0, b.1, &b.2).cmp(&(a.0, a.1, &a.2)));
    rows.into_iter().map(|r| r.3).collect()
}

/// Load a full snapshot record by ID or newest available when `snapshot_id` is `None`.
pub fn load_snapshot(base_dir: &Path, snapshot_id: Option<&str>) -> Result<Option<JsonValue>, String> {
    if !base_dir.is_dir() {
        return Ok(None);
    }
    let id = match snapshot_id.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(s) => {
            if !safe_id(s) {
                return Err(format!("invalid snapshot id: {s}"));
            }
            s.to_string()
        }
        None => {
            let list = list_snapshots(base_dir);
            let Some(first) = list.first() else {
                return Ok(None);
            };
            first.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string()
        }
    };
    let path = base_dir.join(format!("{id}.json"));
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path).map_err(|e| format!("read snapshot: {e}"))?;
    let val = JsonValue::parse(&text).map_err(|e| format!("parse snapshot: {e}"))?;
    Ok(Some(val))
}
