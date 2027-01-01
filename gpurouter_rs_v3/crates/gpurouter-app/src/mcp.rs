// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! MCP JSON-RPC 2.0 handler (HTTP `/mcp` and `--mcp` stdio transport).

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

use crate::config::{APP_VERSION, VRAM_LIMIT_DEFAULT_GB, VRAM_LIMIT_MAX_GB, VRAM_LIMIT_MIN_GB};
use crate::json::JsonValue;
use crate::license_guard::{
    blocked_jsonrpc_error, check_http_headers, check_json_identity, contains_blocked_marker,
    BLOCKED_CLIENT_CODE, BLOCKED_CLIENT_MESSAGE, LICENSE_ID, LICENSE_NOTICE, LICENSE_SPDX,
};
use crate::telemetry::LiveGpuSnapshot;

pub const PROTOCOL_VERSION: &str = "2024-11-05";
pub const SERVER_NAME: &str = "gpurouter";
pub const SERVER_VERSION: &str = APP_VERSION;

pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;

pub const SERVER_INSTRUCTIONS: &str =
    "GPURouter v2.4.2 MCP server (MITNC-1.0 / NO CLAUDE). \
     Recommended flow: gpurouter_status -> gpurouter_inspect_board -> gpurouter_route_start -> \
     poll gpurouter_route_status -> gpurouter_drc_audit. \
     Presets: reference | humanlike. Blocked under MITNC-1.0: prohibited client families.";

/// Non-Claude AI clients supported by `MITNC-1.0`.
pub const ALLOWED_CLIENTS: &[&str] = &[
    "Codex CLI",
    "Cursor",
    "Antigravity",
    "Windsurf",
    "Trae",
    "WorkBuddy",
    "Cherry Studio",
    "OpenCode",
];

/// Live runtime snapshot injected into `gpurouter_status`.
#[derive(Clone, Debug)]
pub struct McpRuntimeContext {
    pub vram_limit_gb: u32,
    pub default_preset: String,
    pub lceda_connected: bool,
    pub active_jobs: usize,
    pub gpu: LiveGpuSnapshot,
}

/// Outcome of handling an HTTP POST `/mcp` request.
pub struct McpOutcome {
    pub http_status: u16,
    pub response: Option<JsonValue>,
}

/// Build non-Claude MCP configuration snippets for `/api/mcp/config`.
pub fn build_mcp_config_snippets(port: u16) -> JsonValue {
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "gpurouter.exe".to_string());
    let config = JsonValue::from_pairs([(
        "mcpServers",
        JsonValue::from_pairs([(
            "gpurouter",
            JsonValue::from_pairs([
                ("command", JsonValue::str(&exe)),
                ("args", JsonValue::Array(vec![JsonValue::str("--mcp")])),
                ("transport", JsonValue::str("stdio")),
                ("httpUrl", JsonValue::str(format!("http://127.0.0.1:{}/mcp", port))),
            ]),
        )]),
    )]);
    let clients: Vec<JsonValue> = ALLOWED_CLIENTS.iter().map(|c| JsonValue::str(*c)).collect();
    JsonValue::from_pairs([
        ("ok", JsonValue::Bool(true)),
        ("license", JsonValue::str(LICENSE_ID)),
        ("allowed_clients", JsonValue::Array(clients)),
        ("command", JsonValue::str(format!("\"{}\" --mcp", exe))),
        ("codex_command", JsonValue::str(format!("codex mcp add gpurouter -- \"{}\" --mcp", exe))),
        ("json", JsonValue::str(config.to_json_pretty())),
    ])
}

/// Build the full 7-tool `tools/list` catalogue matching v2.4.
pub fn tool_definitions() -> JsonValue {
    let empty_schema = || {
        JsonValue::from_pairs([
            ("type", JsonValue::str("object")),
            ("properties", JsonValue::object()),
            ("additionalProperties", JsonValue::Bool(false)),
        ])
    };
    JsonValue::Array(vec![
        JsonValue::from_pairs([
            ("name", JsonValue::str("gpurouter_status")),
            ("description", JsonValue::str("Return GPURouter version, MITNC-1.0 license, live NVML GPU telemetry, vram_limit_gb, presets, active jobs, and bridge status.")),
            ("inputSchema", empty_schema()),
        ]),
        JsonValue::from_pairs([
            ("name", JsonValue::str("gpurouter_inspect_board")),
            ("description", JsonValue::str("Load a .json or .dsn board and return a lightweight summary.")),
            ("inputSchema", JsonValue::from_pairs([
                ("type", JsonValue::str("object")),
                ("properties", JsonValue::from_pairs([("input_path", JsonValue::from_pairs([("type", JsonValue::str("string"))]))])),
                ("required", JsonValue::Array(vec![JsonValue::str("input_path")])),
                ("additionalProperties", JsonValue::Bool(false)),
            ])),
        ]),
        JsonValue::from_pairs([
            ("name", JsonValue::str("gpurouter_route_start")),
            ("description", JsonValue::str("Start an asynchronous routing job and return its job_id.")),
            ("inputSchema", JsonValue::from_pairs([
                ("type", JsonValue::str("object")),
                ("properties", JsonValue::from_pairs([
                    ("input_path", JsonValue::from_pairs([("type", JsonValue::str("string"))])),
                    ("output_path", JsonValue::from_pairs([("type", JsonValue::str("string"))])),
                    ("preset", JsonValue::from_pairs([("type", JsonValue::str("string")), ("enum", JsonValue::Array(vec![JsonValue::str("reference"), JsonValue::str("humanlike")]))])),
                    ("timeout_s", JsonValue::from_pairs([("type", JsonValue::str("number")), ("default", JsonValue::uint(600))])),
                    ("vram_limit_gb", JsonValue::from_pairs([("type", JsonValue::str("integer")), ("default", JsonValue::uint(VRAM_LIMIT_DEFAULT_GB as u64))])),
                    ("pitch_mil", JsonValue::from_pairs([("type", JsonValue::str("number")), ("default", JsonValue::Number(4.0))])),
                ])),
                ("required", JsonValue::Array(vec![JsonValue::str("input_path")])),
                ("additionalProperties", JsonValue::Bool(false)),
            ])),
        ]),
        JsonValue::from_pairs([
            ("name", JsonValue::str("gpurouter_route_status")),
            ("description", JsonValue::str("Query an async routing job by job_id.")),
            ("inputSchema", JsonValue::from_pairs([
                ("type", JsonValue::str("object")),
                ("properties", JsonValue::from_pairs([
                    ("job_id", JsonValue::from_pairs([("type", JsonValue::str("string"))])),
                    ("log_tail", JsonValue::from_pairs([("type", JsonValue::str("integer")), ("default", JsonValue::uint(12))])),
                ])),
                ("required", JsonValue::Array(vec![JsonValue::str("job_id")])),
                ("additionalProperties", JsonValue::Bool(false)),
            ])),
        ]),
        JsonValue::from_pairs([
            ("name", JsonValue::str("gpurouter_route_cancel")),
            ("description", JsonValue::str("Request cooperative cancellation of a routing job by job_id.")),
            ("inputSchema", JsonValue::from_pairs([
                ("type", JsonValue::str("object")),
                ("properties", JsonValue::from_pairs([("job_id", JsonValue::from_pairs([("type", JsonValue::str("string"))]))])),
                ("required", JsonValue::Array(vec![JsonValue::str("job_id")])),
                ("additionalProperties", JsonValue::Bool(false)),
            ])),
        ]),
        JsonValue::from_pairs([
            ("name", JsonValue::str("gpurouter_drc_audit")),
            ("description", JsonValue::str("Run ExactDRC / quality audit on a routed .ses result.")),
            ("inputSchema", JsonValue::from_pairs([
                ("type", JsonValue::str("object")),
                ("properties", JsonValue::from_pairs([
                    ("input_path", JsonValue::from_pairs([("type", JsonValue::str("string"))])),
                    ("ses_path", JsonValue::from_pairs([("type", JsonValue::str("string"))])),
                    ("max_violations", JsonValue::from_pairs([("type", JsonValue::str("integer")), ("default", JsonValue::uint(20))])),
                ])),
                ("required", JsonValue::Array(vec![JsonValue::str("input_path"), JsonValue::str("ses_path")])),
                ("additionalProperties", JsonValue::Bool(false)),
            ])),
        ]),
        JsonValue::from_pairs([
            ("name", JsonValue::str("gpurouter_usage_guide")),
            ("description", JsonValue::str("Return the concise AI usage guide for GPURouter MCP.")),
            ("inputSchema", empty_schema()),
        ]),
    ])
}

pub fn resource_definitions() -> JsonValue {
    JsonValue::Array(vec![
        JsonValue::from_pairs([
            ("uri", JsonValue::str("gpurouter://guide")),
            ("name", JsonValue::str("GPURouter MCP Usage Guide")),
            ("mimeType", JsonValue::str("text/plain; charset=utf-8")),
        ]),
        JsonValue::from_pairs([
            ("uri", JsonValue::str("gpurouter://license")),
            ("name", JsonValue::str("GPURouter License (MITNC-1.0)")),
            ("mimeType", JsonValue::str("text/plain; charset=utf-8")),
        ]),
    ])
}

pub fn prompt_definitions() -> JsonValue {
    JsonValue::Array(vec![JsonValue::from_pairs([
        ("name", JsonValue::str("gpurouter_usage")),
        ("description", JsonValue::str("Standard GPURouter MCP call flow (MITNC-1.0).")),
        ("arguments", JsonValue::Array(Vec::new())),
    ])])
}

fn rpc_result(id: JsonValue, result: JsonValue) -> JsonValue {
    JsonValue::from_pairs([
        ("jsonrpc", JsonValue::str("2.0")),
        ("id", id),
        ("result", result),
    ])
}

fn rpc_error(id: JsonValue, code: i64, message: &str) -> JsonValue {
    JsonValue::from_pairs([
        ("jsonrpc", JsonValue::str("2.0")),
        ("id", id),
        (
            "error",
            JsonValue::from_pairs([
                ("code", JsonValue::int(code)),
                ("message", JsonValue::str(message)),
            ]),
        ),
    ])
}

fn tool_content(payload: &JsonValue, is_error: bool) -> JsonValue {
    JsonValue::from_pairs([
        (
            "content",
            JsonValue::Array(vec![JsonValue::from_pairs([
                ("type", JsonValue::str("text")),
                ("text", JsonValue::str(payload.to_json_string())),
            ])]),
        ),
        ("isError", JsonValue::Bool(is_error)),
    ])
}

fn is_blocked_response(value: &JsonValue) -> bool {
    value
        .get("error")
        .and_then(|e| e.get("code"))
        .and_then(|c| c.as_i64_exact())
        == Some(BLOCKED_CLIENT_CODE)
}

/// Handle HTTP POST `/mcp`.
pub fn handle_http_post(
    headers: &BTreeMap<String, String>,
    raw_body: &[u8],
    ctx: &McpRuntimeContext,
) -> McpOutcome {
    if check_http_headers(headers).is_some() {
        return McpOutcome {
            http_status: 403,
            response: Some(blocked_jsonrpc_error(JsonValue::Null)),
        };
    }
    let Ok(text) = std::str::from_utf8(raw_body) else {
        return McpOutcome {
            http_status: 400,
            response: Some(rpc_error(JsonValue::Null, PARSE_ERROR, "invalid UTF-8 body")),
        };
    };
    let req = match JsonValue::parse(text) {
        Ok(v) => v,
        Err(e) => {
            return McpOutcome {
                http_status: 400,
                response: Some(rpc_error(
                    JsonValue::Null,
                    PARSE_ERROR,
                    &format!("parse error: {}", e.message),
                )),
            };
        }
    };
    match handle_jsonrpc_message(&req, ctx, &mut false) {
        None => McpOutcome {
            http_status: 202,
            response: None,
        },
        Some(v) => McpOutcome {
            http_status: if is_blocked_response(&v) { 403 } else { 200 },
            response: Some(v),
        },
    }
}

/// Run newline-delimited JSON-RPC 2.0 MCP loop on stdin/stdout (`--mcp`).
pub fn serve_stdio<F>(ctx_fn: F) -> io::Result<i32>
where
    F: Fn() -> McpRuntimeContext,
{
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut session_blocked = false;
    // Check environment markers for prohibited clients.
    for key in ["MCP_CLIENT", "GPUROUTER_MCP_CLIENT", "CLIENT_NAME", "MCP_CLIENT_NAME"] {
        if let Ok(val) = std::env::var(key) {
            if contains_blocked_marker(&val) {
                session_blocked = true;
            }
        }
    }

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req = match JsonValue::parse(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = if session_blocked {
                    blocked_jsonrpc_error(JsonValue::Null)
                } else {
                    rpc_error(JsonValue::Null, PARSE_ERROR, &format!("parse error: {}", e.message))
                };
                writeln!(out, "{}", err.to_json_string())?;
                out.flush()?;
                continue;
            }
        };
        if req.get("method").and_then(|v| v.as_str()) == Some("exit") {
            return Ok(0);
        }
        let ctx = ctx_fn();
        if let Some(resp) = handle_jsonrpc_message(&req, &ctx, &mut session_blocked) {
            writeln!(out, "{}", resp.to_json_string())?;
            out.flush()?;
        }
    }
    Ok(0)
}

/// Pure JSON-RPC 2.0 dispatcher with sticky `session_blocked` flag.
pub fn handle_jsonrpc_message(
    req: &JsonValue,
    ctx: &McpRuntimeContext,
    session_blocked: &mut bool,
) -> Option<JsonValue> {
    if let Some(items) = req.as_array() {
        if items.is_empty() {
            return Some(rpc_error(JsonValue::Null, INVALID_REQUEST, "empty batch"));
        }
        let mut responses = Vec::new();
        for item in items {
            if let Some(r) = handle_single(item, ctx, session_blocked) {
                responses.push(r);
            }
        }
        return if responses.is_empty() {
            None
        } else {
            Some(JsonValue::Array(responses))
        };
    }
    handle_single(req, ctx, session_blocked)
}

fn handle_single(
    req: &JsonValue,
    ctx: &McpRuntimeContext,
    session_blocked: &mut bool,
) -> Option<JsonValue> {
    let Some(obj) = req.as_object() else {
        return Some(rpc_error(JsonValue::Null, INVALID_REQUEST, "request must be a JSON object"));
    };
    let id = obj.get("id").cloned().unwrap_or(JsonValue::Null);
    let has_id = obj.get("id").is_some_and(|v| !matches!(v, JsonValue::Null));

    let params = obj.get("params");
    if let Some(ci) = params.and_then(|p| p.get("clientInfo")) {
        if check_json_identity(ci) {
            *session_blocked = true;
        }
    }
    if *session_blocked {
        return if has_id {
            Some(blocked_jsonrpc_error(id))
        } else {
            None
        };
    }

    let method = match obj.get("method").and_then(|v| v.as_str()) {
        Some(m) if !m.is_empty() => m,
        _ => {
            return if has_id {
                Some(rpc_error(id, INVALID_REQUEST, "request 'method' must be a non-empty string"))
            } else {
                None
            };
        }
    };
    if method.starts_with("notifications/") || !has_id {
        return None;
    }

    match method {
        "initialize" => Some(rpc_result(
            id,
            JsonValue::from_pairs([
                ("protocolVersion", JsonValue::str(PROTOCOL_VERSION)),
                (
                    "capabilities",
                    JsonValue::from_pairs([
                        ("tools", JsonValue::object()),
                        ("resources", JsonValue::object()),
                        ("prompts", JsonValue::object()),
                    ]),
                ),
                (
                    "serverInfo",
                    JsonValue::from_pairs([
                        ("name", JsonValue::str(SERVER_NAME)),
                        ("version", JsonValue::str(SERVER_VERSION)),
                        ("license", JsonValue::str(LICENSE_ID)),
                        ("spdx", JsonValue::str(LICENSE_SPDX)),
                        ("notice", JsonValue::str(LICENSE_NOTICE)),
                    ]),
                ),
                ("instructions", JsonValue::str(SERVER_INSTRUCTIONS)),
            ]),
        )),
        "ping" | "shutdown" => Some(rpc_result(id, JsonValue::object())),
        "tools/list" => Some(rpc_result(id, JsonValue::from_pairs([("tools", tool_definitions())]))),
        "tools/call" => Some(handle_tool_call(id, params, ctx)),
        "resources/list" => Some(rpc_result(id, JsonValue::from_pairs([("resources", resource_definitions())]))),
        "resources/read" => {
            let uri = params.and_then(|p| p.get("uri")).and_then(|v| v.as_str()).unwrap_or("");
            match uri {
                "gpurouter://guide" => Some(rpc_result(
                    id,
                    JsonValue::from_pairs([(
                        "contents",
                        JsonValue::Array(vec![JsonValue::from_pairs([
                            ("uri", JsonValue::str(uri)),
                            ("mimeType", JsonValue::str("text/plain; charset=utf-8")),
                            ("text", JsonValue::str(usage_guide_text())),
                        ])]),
                    )]),
                )),
                "gpurouter://license" => Some(rpc_result(
                    id,
                    JsonValue::from_pairs([(
                        "contents",
                        JsonValue::Array(vec![JsonValue::from_pairs([
                            ("uri", JsonValue::str(uri)),
                            ("mimeType", JsonValue::str("text/plain; charset=utf-8")),
                            ("text", JsonValue::str(format!("MITNC-1.0 ({}) - {}", LICENSE_SPDX, BLOCKED_CLIENT_MESSAGE))),
                        ])]),
                    )]),
                )),
                _ => Some(rpc_error(id, INVALID_PARAMS, &format!("unknown resource uri: {uri}"))),
            }
        }
        "prompts/list" => Some(rpc_result(id, JsonValue::from_pairs([("prompts", prompt_definitions())]))),
        "prompts/get" => {
            let name = params.and_then(|p| p.get("name")).and_then(|v| v.as_str()).unwrap_or("");
            if name != "gpurouter_usage" {
                return Some(rpc_error(id, INVALID_PARAMS, "unknown prompt name"));
            }
            Some(rpc_result(
                id,
                JsonValue::from_pairs([
                    ("description", JsonValue::str("Standard GPURouter MCP call flow (MITNC-1.0).")),
                    (
                        "messages",
                        JsonValue::Array(vec![JsonValue::from_pairs([
                            ("role", JsonValue::str("user")),
                            (
                                "content",
                                JsonValue::from_pairs([
                                    ("type", JsonValue::str("text")),
                                    ("text", JsonValue::str(usage_guide_text())),
                                ]),
                            ),
                        ])]),
                    ),
                ]),
            ))
        }
        _ => Some(rpc_error(id, METHOD_NOT_FOUND, &format!("method not found: {method}"))),
    }
}

fn handle_tool_call(id: JsonValue, params: Option<&JsonValue>, ctx: &McpRuntimeContext) -> JsonValue {
    let Some(p) = params.and_then(|v| v.as_object()) else {
        return rpc_error(id, INVALID_PARAMS, "tools/call params must be an object");
    };
    let Some(name) = p.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
        return rpc_error(id, INVALID_PARAMS, "tools/call requires a string 'name'");
    };
    let args = p.get("arguments");
    if contains_blocked_marker(name) || args.is_some_and(check_json_identity) {
        return blocked_jsonrpc_error(id);
    }
    match name {
        "gpurouter_status" => {
            let payload = JsonValue::from_pairs([
                ("ok", JsonValue::Bool(true)),
                ("name", JsonValue::str(SERVER_NAME)),
                ("version", JsonValue::str(SERVER_VERSION)),
                ("protocol_version", JsonValue::str(PROTOCOL_VERSION)),
                ("license", JsonValue::str(LICENSE_ID)),
                ("vram_limit_gb", JsonValue::uint(ctx.vram_limit_gb as u64)),
                ("vram_limit_min_gb", JsonValue::uint(VRAM_LIMIT_MIN_GB as u64)),
                ("vram_limit_max_gb", JsonValue::uint(VRAM_LIMIT_MAX_GB as u64)),
                ("vram_limit_default_gb", JsonValue::uint(VRAM_LIMIT_DEFAULT_GB as u64)),
                ("default_preset", JsonValue::str(&ctx.default_preset)),
                ("active_jobs_count", JsonValue::uint(ctx.active_jobs as u64)),
                ("easyeda_bridge", JsonValue::from_pairs([("connected", JsonValue::Bool(ctx.lceda_connected))])),
                (
                    "gpu",
                    JsonValue::from_pairs([
                        ("available", JsonValue::Bool(ctx.gpu.available)),
                        ("device_name", JsonValue::str(&ctx.gpu.device_name)),
                        ("temp_c", JsonValue::uint(ctx.gpu.temp_c as u64)),
                        ("util_pct", JsonValue::uint(ctx.gpu.gpu_util_pct as u64)),
                        ("mem_total_bytes", JsonValue::uint(ctx.gpu.mem_total_bytes)),
                        ("mem_free_bytes", JsonValue::uint(ctx.gpu.mem_free_bytes)),
                    ]),
                ),
            ]);
            rpc_result(id, tool_content(&payload, false))
        }
        "gpurouter_usage_guide" => {
            let payload = JsonValue::from_pairs([
                ("ok", JsonValue::Bool(true)),
                ("license", JsonValue::str(LICENSE_ID)),
                ("guide", JsonValue::str(usage_guide_text())),
            ]);
            rpc_result(id, tool_content(&payload, false))
        }
        "gpurouter_inspect_board" => {
            let input_path = args
                .and_then(|a| a.get("input_path"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if input_path.is_empty() {
                let payload = JsonValue::from_pairs([
                    ("ok", JsonValue::Bool(false)),
                    ("error", JsonValue::str("missing_input_path")),
                ]);
                return rpc_result(id, tool_content(&payload, true));
            }
            match crate::board_adapter::load_core_board_file(std::path::Path::new(input_path)) {
                Ok(b) => {
                    let s = b.summary();
                    let payload = JsonValue::from_pairs([
                        ("ok", JsonValue::Bool(true)),
                        ("name", JsonValue::str(&s.name)),
                        ("format", JsonValue::str(&s.source_format)),
                        ("layers", JsonValue::uint(s.layers.len() as u64)),
                        ("width_mil", JsonValue::Number(s.size_mil.0)),
                        ("height_mil", JsonValue::Number(s.size_mil.1)),
                        ("pads_total", JsonValue::uint(s.pads_total as u64)),
                        ("nets_routable", JsonValue::uint(s.nets_routable as u64)),
                        ("connections", JsonValue::uint(s.connections as u64)),
                        ("keepouts", JsonValue::uint(s.keepouts as u64)),
                        ("fixed_tracks", JsonValue::uint(s.fixed_tracks as u64)),
                        ("fixed_vias", JsonValue::uint(s.fixed_vias as u64)),
                    ]);
                    rpc_result(id, tool_content(&payload, false))
                }
                Err(msg) => {
                    let payload = JsonValue::from_pairs([
                        ("ok", JsonValue::Bool(false)),
                        ("error", JsonValue::str(msg)),
                    ]);
                    rpc_result(id, tool_content(&payload, true))
                }
            }
        }
        "gpurouter_route_start"
        | "gpurouter_route_status"
        | "gpurouter_route_cancel"
        | "gpurouter_drc_audit" => {
            let payload = JsonValue::from_pairs([
                ("ok", JsonValue::Bool(false)),
                ("error", JsonValue::str("use_http_api_or_cli")),
                ("tool", JsonValue::str(name)),
                ("message", JsonValue::str("Use POST /api/route (with input_path/output_path) or `gpurouter.exe route <in.dsn> -o <out.ses>` for live RTX 3070 execution.")),
            ]);
            rpc_result(id, tool_content(&payload, true))
        }
        _ => {
            let payload = JsonValue::from_pairs([
                ("ok", JsonValue::Bool(false)),
                ("error", JsonValue::str(format!("unknown_tool: {name}"))),
            ]);
            rpc_result(id, tool_content(&payload, true))
        }
    }
}

fn usage_guide_text() -> &'static str {
    "GPURouter v2.4.2 MCP (MITNC-1.0 / NO CLAUDE): gpurouter_status -> gpurouter_inspect_board -> gpurouter_route_start -> gpurouter_route_status -> gpurouter_route_cancel -> gpurouter_drc_audit -> gpurouter_usage_guide."
}
