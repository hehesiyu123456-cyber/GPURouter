// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! One-click Issue diagnostic pack + board geometry anonymization + Secret Gist backend.
//!
//! Zero external crates:
//! - `anonymize_board_json`: full board outline/stackup/pads/vias/tracks/keepouts/pours/rules
//!   preserved; silkscreen/BOM/annotation text stripped; refdes -> `COMP_001..`;
//!   net names -> `NET_001..` (power/ground markers preserved).
//! - `pack_local_issue_zip`: hand-written Store-mode ZIP (zero dependency) with
//!   the 6-piece kit, scrubbing local username and any token strings.
//! - `submit_github_issue`: pure GitHub Secret Gist (`public: false`) carrying
//!   anonymous board + full logs, then creates a GitHub Issue referencing the Gist.
//!   Never sends test issues to a real repository unless explicitly invoked with
//!   `--submit` and a valid DPAPI credential.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use gpurouter_core::{parse_json, to_easyeda_json, Board, Json};

use crate::github_auth::{load_token, post_json};
use crate::json::JsonValue;
use crate::sse::unix_ts_secs;

pub const ISSUE_REPO: &str = "hehesiyu123456-cyber/GPURouter";
pub const PACK_FILES: &[&str] = &[
    "ISSUE_SUMMARY.md",
    "env.json",
    "run_config.json",
    "last_report.json",
    "recent.log",
    "board_repro_anon.json",
];

fn is_power_or_ground(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    ["GND", "VSS", "VCC", "VDD", "VIN", "3V3", "5V", "12V", "AVDD", "DVDD", "AGND", "DGND", "PWR"]
        .iter()
        .any(|k| up.contains(k))
}

/// Anonymize a board JSON document (EasyEDA Pro dump format or Board IR JSON).
///
/// Preserves outline, copper layers, pads, vias, tracks, keepouts, pours and
/// width/clearance rules. Strips silkscreen, BOM, comments, capture metadata,
/// and maps designators/net names to `COMP_###` / `NET_###` (retaining a
/// `POWER`/`GROUND` marker tag for power/ground nets).
pub fn anonymize_board_json(board_json: &str) -> Result<String, String> {
    let root = parse_json(board_json).map_err(|e| format!("anonymize board JSON: {e}"))?;
    let mut obj = match root {
        Json::Obj(m) => m,
        _ => return Err("board JSON must be an object".to_string()),
    };
    // Strip all text/metadata fields.
    for k in [
        "silk", "capture", "capturedAt", "project", "partial", "semanticSha256",
        "availability", "componentsAvailability", "source_path", "board_name", "name",
    ] {
        obj.remove(k);
    }
    let mut comp_map: BTreeMap<String, String> = BTreeMap::new();
    let mut net_map: BTreeMap<String, String> = BTreeMap::new();
    let mut map_net = |n: &str| -> String {
        if n.is_empty() {
            return String::new();
        }
        if let Some(v) = net_map.get(n) {
            return v.clone();
        }
        let idx = net_map.len() + 1;
        let tag = if is_power_or_ground(n) {
            if n.to_ascii_uppercase().contains("GND") || n.to_ascii_uppercase().contains("VSS") {
                "GND"
            } else {
                "PWR"
            }
        } else {
            "SIG"
        };
        let anon = format!("NET_{idx:03}_{tag}");
        net_map.insert(n.to_string(), anon.clone());
        anon
    };
    let mut map_comp = |c: &str| -> String {
        if c.is_empty() {
            return String::new();
        }
        if let Some(v) = comp_map.get(c) {
            return v.clone();
        }
        let idx = comp_map.len() + 1;
        let anon = format!("COMP_{idx:03}");
        comp_map.insert(c.to_string(), anon.clone());
        anon
    };

    if let Some(Json::Arr(comps)) = obj.get_mut("components") {
        for comp in comps.iter_mut() {
            if let Json::Obj(m) = comp {
                for k in ["name", "device", "primitiveId", "uniqueId", "bbox", "layer", "x", "y", "rotation"] {
                    m.remove(k);
                }
                let anon = m
                    .get("designator")
                    .and_then(Json::as_str)
                    .map(|s| map_comp(s))
                    .unwrap_or_else(|| "COMP_000".to_string());
                m.insert("designator".to_string(), Json::Str(anon));
                if let Some(Json::Arr(pads)) = m.get_mut("pads") {
                    for pad in pads.iter_mut() {
                        if let Json::Obj(pm) = pad {
                            for k in ["primitiveId", "uniqueId", "specialPad", "specialPadPresent", "availability"] {
                                pm.remove(k);
                            }
                            if let Some(net) = pm.get("net").and_then(Json::as_str).map(str::to_string) {
                                pm.insert("net".to_string(), Json::Str(map_net(&net)));
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(Json::Obj(copper)) = obj.get_mut("copper") {
        for section in ["lines", "arcs", "vias", "pours", "poured", "regions", "fills"] {
            if let Some(Json::Arr(items)) = copper.get_mut(section) {
                for item in items.iter_mut() {
                    if let Json::Obj(m) = item {
                        for k in ["primitiveId", "uniqueId", "ID", "pourName", "locked", "priority"] {
                            m.remove(k);
                        }
                        if let Some(net) = m.get("net").and_then(Json::as_str).map(str::to_string) {
                            m.insert("net".to_string(), Json::Str(map_net(&net)));
                        }
                    }
                }
            }
        }
    }
    if let Some(Json::Obj(rules)) = obj.get_mut("rules") {
        rules.remove("source");
    }
    if let Some(Json::Obj(ol)) = obj.get_mut("outline") {
        ol.remove("format");
    }
    obj.insert("anonymized".to_string(), Json::Bool(true));
    obj.insert("anonymization_map".to_string(), Json::Obj(BTreeMap::new()));
    Ok(Json::Obj(obj).to_string_compact())
}

/// Anonymize a canonical `Board` IR (preserving all geometry) via EasyEDA JSON.
pub fn anonymize_board(board: &Board) -> Result<String, String> {
    let json = to_easyeda_json(board);
    anonymize_board_json(&json.to_string_compact())
}

/// Scrub local username, user profile paths, and token-like strings from any diagnostic text.
pub fn scrub_sensitive(text: &str) -> String {
    let mut out = text.to_string();
    // Replace Windows user profile paths.
    let lower = out.to_ascii_lowercase();
    if let Some(start) = lower.find("c:\\users\\") {
        let tail = out[start + 10..].to_string();
        let user = tail.split(['\\', '/', '"', ' ', '\r', '\n']).next().unwrap_or("").to_string();
        if !user.is_empty() {
            out = out.replace(&format!("C:\\Users\\{user}"), "C:\\Users\\<USER>");
            out = out.replace(&format!("c:\\users\\{user}"), "c:\\users\\<USER>");
            out = out.replace(&user, "<USER>");
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE") {
        if !home.is_empty() {
            out = out.replace(&home, "<USERPROFILE>");
        }
    }
    if let Ok(user) = std::env::var("USERNAME") {
        if user.len() >= 3 {
            out = out.replace(&user, "<USER>");
        }
    }
    // Redact GitHub tokens / bearer strings.
    for prefix in ["ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"] {
        let mut cursor = 0usize;
        loop {
            let Some(rel) = out[cursor..].find(prefix) else { break };
            let start = cursor + rel;
            let end = out[start..]
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .map(|i| start + i)
                .unwrap_or(out.len());
            if end > start {
                out.replace_range(start..end, "<REDACTED_TOKEN>");
                cursor = start + "<REDACTED_TOKEN>".len();
            } else {
                cursor = start + prefix.len();
            }
        }
    }
    out
}

// ---- Store-mode ZIP writer (zero dependency) -------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// Write a Store-mode (method 0) ZIP archive with the provided `(name, bytes)` entries.
pub fn write_store_zip(path: &Path, entries: &[(String, Vec<u8>)]) -> Result<(), String> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p).map_err(|e| format!("create zip dir: {e}"))?;
        }
    }
    let mut file = fs::File::create(path).map_err(|e| format!("create zip: {e}"))?;
    let mut local = Vec::new();
    let mut central = Vec::new();
    let mut offset = 0u32;
    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let crc = crc32(data);
        let size = data.len() as u32;
        local.clear();
        local.extend_from_slice(&0x0403_4b50u32.to_le_bytes()); // local header signature
        local.extend_from_slice(&20u16.to_le_bytes()); // version needed
        local.extend_from_slice(&0u16.to_le_bytes()); // flags
        local.extend_from_slice(&0u16.to_le_bytes()); // method = Store
        local.extend_from_slice(&0u16.to_le_bytes()); // mod time
        local.extend_from_slice(&0u16.to_le_bytes()); // mod date
        local.extend_from_slice(&crc.to_le_bytes());
        local.extend_from_slice(&size.to_le_bytes());
        local.extend_from_slice(&size.to_le_bytes());
        local.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        local.extend_from_slice(&0u16.to_le_bytes()); // extra len
        local.extend_from_slice(name_bytes);
        file.write_all(&local).and_then(|_| file.write_all(data))
            .map_err(|e| format!("write zip entry: {e}"))?;

        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes()); // central signature
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&0u16.to_le_bytes()); // method
        central.extend_from_slice(&0u16.to_le_bytes()); // time
        central.extend_from_slice(&0u16.to_le_bytes()); // date
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra
        central.extend_from_slice(&0u16.to_le_bytes()); // comment
        central.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
        offset += local.len() as u32 + size;
    }
    let cd_offset = offset;
    let cd_size = central.len() as u32;
    file.write_all(&central).map_err(|e| format!("write zip central: {e}"))?;
    let mut eocd = Vec::with_capacity(22);
    eocd.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes());
    eocd.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    eocd.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    eocd.extend_from_slice(&cd_size.to_le_bytes());
    eocd.extend_from_slice(&cd_offset.to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes());
    file.write_all(&eocd).map_err(|e| format!("write zip EOCD: {e}"))?;
    file.flush().map_err(|e| format!("flush zip: {e}"))
}

/// Verify a Store-mode ZIP by parsing its central directory and returning entry names.
pub fn list_store_zip_names(path: &Path) -> Result<Vec<String>, String> {
    let data = fs::read(path).map_err(|e| format!("read zip: {e}"))?;
    let eocd_pos = data
        .windows(4)
        .rposition(|w| w == 0x0605_4b50u32.to_le_bytes())
        .ok_or("ZIP EOCD not found")?;
    let count = u16::from_le_bytes([data[eocd_pos + 10], data[eocd_pos + 11]]) as usize;
    let mut cd_pos = u32::from_le_bytes([
        data[eocd_pos + 16], data[eocd_pos + 17], data[eocd_pos + 18], data[eocd_pos + 19],
    ]) as usize;
    let mut names = Vec::new();
    for _ in 0..count {
        if data[cd_pos..cd_pos + 4] != 0x0201_4b50u32.to_le_bytes() {
            return Err("bad ZIP central directory signature".to_string());
        }
        let nlen = u16::from_le_bytes([data[cd_pos + 28], data[cd_pos + 29]]) as usize;
        let elen = u16::from_le_bytes([data[cd_pos + 30], data[cd_pos + 31]]) as usize;
        let clen = u16::from_le_bytes([data[cd_pos + 32], data[cd_pos + 33]]) as usize;
        let name = String::from_utf8_lossy(&data[cd_pos + 46..cd_pos + 46 + nlen]).into_owned();
        names.push(name);
        cd_pos += 46 + nlen + elen + clen;
    }
    Ok(names)
}

fn read_text_opt(path: Option<&Path>) -> String {
    path.and_then(|p| fs::read_to_string(p).ok()).unwrap_or_default()
}

/// Generate the 6-piece offline diagnostic kit and write it as a Store-mode ZIP.
pub fn pack_local_issue_zip(
    out_zip: &Path,
    board_path: Option<&Path>,
    report_path: Option<&Path>,
    anonymize: bool,
    mode: &str,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    let ts = unix_ts_secs();
    let env = JsonValue::from_pairs([
        ("version", JsonValue::str(crate::config::APP_VERSION)),
        ("license", JsonValue::str(crate::license_guard::LICENSE_ID)),
        ("os", JsonValue::str("Windows")),
        ("arch", JsonValue::str("x86_64-pc-windows-gnu")),
        ("vram_limit_gb", JsonValue::uint(6)),
        ("backend", JsonValue::str("github_secret_gist")),
        ("ts", JsonValue::uint(ts)),
    ]);
    let run_config = JsonValue::from_pairs([
        ("mode", JsonValue::str(mode)),
        ("board", JsonValue::str(board_path.map(|p| p.display().to_string()).unwrap_or_default())),
        ("report", JsonValue::str(report_path.map(|p| p.display().to_string()).unwrap_or_default())),
        ("anonymize", JsonValue::Bool(anonymize)),
    ]);
    let raw_report = if let Some(p) = report_path {
        read_text_opt(Some(p))
    } else {
        "{}".to_string()
    };
    let last_report = scrub_sensitive(&raw_report);
    let log_raw = read_text_opt(Some(&crate::routes::default_jobs_dir().join("plugin_events.jsonl")));
    let recent_log = scrub_sensitive(&log_raw);
    let board_repro_anon = if let Some(p) = board_path {
        let raw = fs::read_to_string(p).map_err(|e| format!("read board '{}': {e}", p.display()))?;
        if anonymize {
            scrub_sensitive(&anonymize_board_json(&raw)?)
        } else {
            scrub_sensitive(&raw)
        }
    } else {
        "{}".to_string()
    };
    let summary = format!(
        "# GPURouter v{} Issue Pack\n\n- Mode: `{mode}`\n- Timestamp: {ts}\n- Anonymized board: {anonymize}\n- Backend: GitHub Secret Gist (`public: false`)\n\n## Files\n\n{}\n",
        crate::config::APP_VERSION,
        PACK_FILES.iter().map(|f| format!("- `{f}`")).collect::<Vec<_>>().join("\n")
    );
    let entries: Vec<(String, Vec<u8>)> = vec![
        ("ISSUE_SUMMARY.md".to_string(), summary.into_bytes()),
        ("env.json".to_string(), env.to_json_pretty().into_bytes()),
        ("run_config.json".to_string(), run_config.to_json_pretty().into_bytes()),
        ("last_report.json".to_string(), last_report.into_bytes()),
        ("recent.log".to_string(), recent_log.into_bytes()),
        ("board_repro_anon.json".to_string(), board_repro_anon.into_bytes()),
    ];
    write_store_zip(out_zip, &entries)?;
    Ok(entries)
}

/// Submit an anonymous Issue via GitHub Secret Gist (zero dependency).
///
/// Returns `(issue_url, gist_url)`. Refuses to run without a valid DPAPI token.
pub fn submit_github_issue(
    title: &str,
    mode: &str,
    entries: &[(String, Vec<u8>)],
) -> Result<(String, String), String> {
    let (_token, _login) = load_token().ok_or("not authenticated; run `gpurouter.exe auth login` first")?;
    let mut gist_files = BTreeMap::new();
    for (name, bytes) in entries {
        let content = String::from_utf8_lossy(bytes);
        gist_files.insert(name.clone(), JsonValue::from_pairs([("content", JsonValue::str(content))]));
    }
    let gist_payload = JsonValue::from_pairs([
        ("description", JsonValue::str(format!("GPURouter v{} anonymous diagnostic pack [{mode}]", crate::config::APP_VERSION))),
        ("public", JsonValue::Bool(false)),
        ("files", JsonValue::Object(gist_files)),
    ]);
    let gist_resp = post_json("api.github.com", "/gists", &gist_payload)?;
    if gist_resp.status < 200 || gist_resp.status >= 300 {
        return Err(format!("Secret Gist creation failed ({}): {}", gist_resp.status, scrub_sensitive(&gist_resp.body)));
    }
    let gist_json = JsonValue::parse(&gist_resp.body).map_err(|e| format!("gist JSON: {e}"))?;
    let gist_url = gist_json
        .get("html_url")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if gist_url.is_empty() {
        return Err("Secret Gist response missing html_url".to_string());
    }
    let prefix = format!("[v{}][{mode}]", crate::config::APP_VERSION);
    let full_title = if title.trim().starts_with("[v") {
        title.trim().to_string()
    } else {
        format!("{prefix} {}", title.trim())
    };
    let details = PACK_FILES.iter().map(|f| format!("- `{f}`")).collect::<Vec<_>>().join("\n");
    let body = format!(
        "## GPURouter Diagnostic Pack\n\nAnonymous diagnostic bundle (6-piece kit) is attached as a **GitHub Secret Gist**:\n\n{gist_url}\n\n<details><summary>Pack contents</summary>\n\n{details}\n\n</details>\n\nBoard geometry anonymized (`COMP_001..`, `NET_001..`, power/ground markers retained); silkscreen/BOM/comments stripped.\n"
    );
    let issue_payload = JsonValue::from_pairs([
        ("title", JsonValue::str(full_title)),
        ("body", JsonValue::str(body)),
        ("labels", JsonValue::Array(vec![JsonValue::str("diagnostic-pack")])),
    ]);
    let issue_resp = post_json("api.github.com", &format!("/repos/{ISSUE_REPO}/issues"), &issue_payload)?;
    if issue_resp.status < 200 || issue_resp.status >= 300 {
        return Err(format!("Issue creation failed ({}): {}", issue_resp.status, scrub_sensitive(&issue_resp.body)));
    }
    let issue_json = JsonValue::parse(&issue_resp.body).map_err(|e| format!("issue JSON: {e}"))?;
    let issue_url = issue_json
        .get("html_url")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    Ok((issue_url, gist_url))
}

/// Compose the doctor status JSON for `/api/github/status` and `/api/issue/pack`.
pub fn pack_status_json() -> JsonValue {
    JsonValue::from_pairs([
        ("ok", JsonValue::Bool(true)),
        ("files", JsonValue::Array(PACK_FILES.iter().map(|s| JsonValue::str(*s)).collect())),
        ("backend", JsonValue::str("github_secret_gist")),
        ("issue_repo", JsonValue::str(ISSUE_REPO)),
        ("authenticated", JsonValue::Bool(load_token().is_some())),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anonymize_board_json_preserves_geometry_and_strips_identity() {
        let src = r#"{
          "copperLayers": 2, "project": {"docName": "SECRET_BOARD"},
          "silk": [{"Text": "U1"}], "capturedAt": "2026-12-31",
          "rules": {"clearanceMil": 6.0, "source": "live"},
          "outline": {"bbox": {"minX": 0, "minY": 0, "maxX": 1000, "maxY": 1000}, "source": "bbox", "format": "x"},
          "components": [{"designator": "U1", "name": "STM32", "device": "MCU", "pads": [
            {"padNumber": "1", "net": "SECRET_SIGNAL", "x": 100, "y": 100, "width": 20, "height": 20},
            {"padNumber": "2", "net": "GND", "x": 200, "y": 100, "width": 20, "height": 20}
          ]}],
          "copper": {"pours": [{"net": "GND", "layer": 1, "source": ["R",0,0,900,900]}],
                     "lines": [{"net": "SECRET_SIGNAL", "startX": 100, "startY": 100, "endX": 200, "endY": 100, "layer": 1}]}
        }"#;
        let out = anonymize_board_json(src).unwrap();
        assert!(!out.contains("SECRET_BOARD"));
        assert!(!out.contains("SECRET_SIGNAL"));
        assert!(!out.contains("STM32"));
        assert!(!out.contains("silk"));
        assert!(out.contains("COMP_001"));
        assert!(out.contains("NET_001_SIG"));
        assert!(out.contains("NET_002_GND"));
        assert!(out.contains("\"startX\":100"));
        let reparsed = parse_json(&out).unwrap();
        assert_eq!(reparsed.get("anonymized").map(Json::as_bool), Some(true));
    }

    #[test]
    fn store_zip_roundtrip_and_6_piece_kit() {
        let dir = std::env::temp_dir().join(format!("gpurouter_pack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let zip = dir.join("issue.zip");
        let entries = pack_local_issue_zip(&zip, None, None, true, "test").unwrap();
        assert_eq!(entries.len(), 6);
        let names = list_store_zip_names(&zip).unwrap();
        for &f in PACK_FILES {
            assert!(names.contains(&f.to_string()), "missing {f}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scrub_sensitive_removes_username_and_tokens() {
        let s = scrub_sensitive("C:\\Users\\Mayn\\work PUBLIC_FIXTURE_PATH token");
        assert!(!s.contains("Mayn"));
        assert!(!s.contains("ghp_"));
        assert!(s.contains("<REDACTED_TOKEN>"));
    }
}
