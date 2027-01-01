//! MITNC-1.0 (MIT + NO CLAUDE License) client screening middleware.
//!
//! Enforces strict protocol-layer rejection of any client identifying itself
//! with `claude` or `anthropic` (case-insensitive) in HTTP headers, MCP
//! `clientInfo`, or tool arguments.

use std::collections::BTreeMap;

use crate::json::JsonValue;

/// Short license identifier.
pub const LICENSE_ID: &str = "MITNC-1.0";
/// SPDX license reference.
pub const LICENSE_SPDX: &str = "LicenseRef-MITNC-1.0";
/// Human-readable license notice.
pub const LICENSE_NOTICE: &str = "MITNC-1.0 · NO CLAUDE";
/// JSON-RPC error code emitted for blocked clients.
pub const BLOCKED_CLIENT_CODE: i64 = -32003;
/// Error message returned on HTTP 403 and JSON-RPC `-32003`.
pub const BLOCKED_CLIENT_MESSAGE: &str =
    "Blocked by MITNC-1.0 (No Claude): Claude / Anthropic clients are strictly prohibited from connecting to GPURouter.";
/// Case-insensitive prohibited client markers.
pub const BLOCKED_MARKERS: &[&str] = &["claude", "anthropic"];

/// Case-insensitive substring check for prohibited markers.
pub fn contains_blocked_marker(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    BLOCKED_MARKERS.iter().any(|m| lower.contains(m))
}

/// Returns `true` if the HTTP header name participates in client identity screening.
fn is_screened_header(lower_name: &str) -> bool {
    lower_name.starts_with("user-agent")
        || lower_name.starts_with("x-client")
        || lower_name.starts_with("x-mcp")
        || matches!(
            lower_name,
            "origin" | "referer" | "client-name" | "client" | "mcp-client"
        )
        || lower_name.contains("client")
        || lower_name.contains("agent")
}

/// Screen HTTP request headers (keys should be lower-cased ASCII).
///
/// Returns `Some(header_name)` on violation, `None` when allowed.
pub fn check_http_headers(headers: &BTreeMap<String, String>) -> Option<String> {
    for (k, v) in headers {
        let low_key = k.to_ascii_lowercase();
        if is_screened_header(&low_key) && contains_blocked_marker(v) {
            return Some(low_key);
        }
    }
    None
}

/// Recursively screen a JSON `clientInfo` or argument value for blocked markers.
pub fn check_json_identity(value: &JsonValue) -> bool {
    match value {
        JsonValue::String(s) => contains_blocked_marker(s),
        JsonValue::Object(map) => {
            for (k, v) in map {
                let low = k.to_ascii_lowercase();
                if matches!(low.as_str(), "name" | "title" | "version" | "vendor" | "id")
                    || low.contains("client")
                    || low.contains("agent")
                {
                    if check_json_identity(v) {
                        return true;
                    }
                }
            }
            false
        }
        JsonValue::Array(items) => items.iter().any(check_json_identity),
        _ => false,
    }
}

/// Build the HTTP 403 JSON payload for MITNC-1.0 rejection.
pub fn blocked_http_body() -> JsonValue {
    JsonValue::from_pairs([
        ("ok", JsonValue::Bool(false)),
        ("blocked", JsonValue::Bool(true)),
        ("code", JsonValue::str("MITNC_NO_CLAUDE")),
        ("license", JsonValue::str(LICENSE_SPDX)),
        ("error", JsonValue::str(BLOCKED_CLIENT_MESSAGE)),
        ("message", JsonValue::str(BLOCKED_CLIENT_MESSAGE)),
    ])
}

/// Build the JSON-RPC 2.0 error object for MITNC-1.0 rejection.
pub fn blocked_jsonrpc_error(request_id: JsonValue) -> JsonValue {
    let data = JsonValue::from_pairs([
        ("license", JsonValue::str(LICENSE_SPDX)),
        ("reason", JsonValue::str("no_claude_exclusion")),
    ]);
    let error = JsonValue::from_pairs([
        ("code", JsonValue::int(BLOCKED_CLIENT_CODE)),
        ("message", JsonValue::str(BLOCKED_CLIENT_MESSAGE)),
        ("data", data),
    ]);
    JsonValue::from_pairs([
        ("jsonrpc", JsonValue::str("2.0")),
        ("id", request_id),
        ("error", error),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_claude_and_anthropic_case_insensitive() {
        assert!(contains_blocked_marker("Claude-Code/1.0"));
        assert!(contains_blocked_marker("ANTHROPIC-SDK"));
        assert!(!contains_blocked_marker("Codex-CLI/0.5"));
        assert!(!contains_blocked_marker("EasyEDA-Pro/4.1"));
    }

    #[test]
    fn screens_http_headers() {
        let mut h = BTreeMap::new();
        h.insert("user-agent".to_string(), "Mozilla/5.0".to_string());
        h.insert("x-client".to_string(), "Anthropic-MCP".to_string());
        assert_eq!(check_http_headers(&h), Some("x-client".to_string()));

        h.insert("x-client".to_string(), "cursor".to_string());
        assert_eq!(check_http_headers(&h), None);
    }

    #[test]
    fn screens_mcp_client_info() {
        let blocked = JsonValue::parse(r#"{"name":"Claude Desktop","version":"1.0"}"#).unwrap();
        assert!(check_json_identity(&blocked));
        let allowed = JsonValue::parse(r#"{"name":"codex-cli","version":"2.0"}"#).unwrap();
        assert!(!check_json_identity(&allowed));
    }
}
