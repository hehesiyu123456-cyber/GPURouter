// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Central HTTP route dispatcher wiring MITNC-1.0 enforcement, embedded sidebar
//! UI + official LOGO, live RTX 3070 NVML/Win32 telemetry, real `gpurouter-engine`
//! routing jobs with SSE `RouteObserver` updates, full `.eext` v2.4.0 parity, and MCP.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use gpurouter_core::{match_guided_nets, GuideDocument, GuideNetRef};
use gpurouter_engine::{run_pipeline, GuideBridgeConfig, PipelineConfig, PipelineMode};
use crate::github_auth;
use crate::issue_pack;

use crate::board_adapter::{load_core_board_file, write_routed_ses, BoardSource, BuiltinBoardSource};
use crate::config::{
    parse_vram_limit_gb, RuntimeConfig, APP_VERSION, VRAM_LIMIT_DEFAULT_GB, VRAM_LIMIT_MAX_GB,
    VRAM_LIMIT_MIN_GB,
};
use crate::dfm::audit_board_json;
use crate::http::{HttpRequest, HttpResponse};
use crate::json::JsonValue;
use crate::license_guard::{
    blocked_http_body, blocked_jsonrpc_error, check_http_headers, LICENSE_ID, LICENSE_NOTICE,
    LICENSE_SPDX,
};
use crate::mcp::{build_mcp_config_snippets, handle_http_post, McpRuntimeContext};
use crate::snapshots::{default_snapshots_dir, list_snapshots, load_snapshot, save_snapshot};
use crate::sse::{unix_ts_secs, EventBus, SseEvent, SseRouteObserver, PIPELINE_STAGES};
use crate::telemetry::TelemetryService;

/// Embedded official sidebar HTML (zero company names, zero Claude options).
pub const EMBEDDED_SIDEBAR_HTML: &[u8] = include_bytes!("../assets/sidebar.html");
/// Embedded official 7x7 dot-halberd LOGO SVG.
pub const EMBEDDED_LOGO_SVG: &[u8] = include_bytes!("../assets/logo-mark.svg");
/// Embedded official multi-res brand ICO.
pub const EMBEDDED_ICON_ICO: &[u8] = include_bytes!("../assets/gpurouter.ico");

/// Single source of truth for v2.2 core switch keys.
pub const V22_CORE_KEYS: &[&str] = &[
    "GPUROUTER_V22_OCTILINEAR_SMOOTH",
    "GPUROUTER_V22_FAST_LAYER_PEN",
    "GPUROUTER_V22_LAYER_ASSIGN",
    "GPUROUTER_V22_SPAN_VIA_COST",
    "GPUROUTER_V22_PWR_VIA_DISCIPLINE",
    "GPUROUTER_V22_VIA_COLLAPSE",
    "GPUROUTER_V22_FAST_POSTROUTE",
    "GPUROUTER_V22_ADAPTIVE_ROI",
];

pub const V22_MSN_KEYS: &[&str] = &["GPUROUTER_V22_MULTISOURCE_NET"];

const PLUGIN_TTL: Duration = Duration::from_secs(10);
static JOB_COUNTER: AtomicU64 = AtomicU64::new(1);
static BRIDGE_SEQ: AtomicU64 = AtomicU64::new(1);

type WindowHandlerFn = Arc<dyn Fn(&str) -> bool + Send + Sync>;

struct BridgeInner {
    last_seen: Option<Instant>,
    project: String,
    project_uuid: String,
    document_type: String,
    version: String,
    queue: Vec<JsonValue>,
    pending: BTreeMap<String, mpsc::SyncSender<JsonValue>>,
}

/// Thread-safe EasyEDA Pro `.eext` heartbeat/command bridge with blocking dispatch.
#[derive(Clone)]
pub struct PluginBridge {
    inner: Arc<Mutex<BridgeInner>>,
}

impl Default for PluginBridge {
    fn default() -> Self {
        Self {
            inner: Arc::new(Mutex::new(BridgeInner {
                last_seen: None,
                project: String::new(),
                project_uuid: String::new(),
                document_type: "pcb".to_string(),
                version: String::new(),
                queue: Vec::new(),
                pending: BTreeMap::new(),
            })),
        }
    }
}

impl PluginBridge {
    /// Record an `.eext` heartbeat and drain any queued commands.
    pub fn heartbeat(&self, payload: &JsonValue) -> Vec<JsonValue> {
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        g.last_seen = Some(Instant::now());
        if let Some(p) = payload.get("project").and_then(|v| v.as_str()) {
            g.project = p.trim().to_string();
        }
        if let Some(u) = payload.get("project_uuid").and_then(|v| v.as_str()) {
            g.project_uuid = u.trim().to_string();
        }
        if let Some(d) = payload.get("document_type").and_then(|v| v.as_str()) {
            g.document_type = d.trim().to_string();
        }
        if let Some(v) = payload.get("version").and_then(|v| v.as_str()) {
            g.version = v.trim().to_string();
        }
        std::mem::take(&mut g.queue)
    }

    pub fn is_connected(&self) -> bool {
        let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        g.last_seen.map(|t| t.elapsed() <= PLUGIN_TTL).unwrap_or(false)
    }

    /// Enqueue a command for the next `.eext` heartbeat and wait for `/api/plugin/reply`.
    pub fn dispatch(&self, cmd: &str, params: JsonValue, timeout_sec: u64) -> JsonValue {
        let (tx, rx) = mpsc::sync_channel(1);
        let req_id = format!("{:012x}{:04x}", unix_ts_secs(), BRIDGE_SEQ.fetch_add(1, Ordering::Relaxed));
        {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let connected = g.last_seen.map(|t| t.elapsed() <= PLUGIN_TTL).unwrap_or(false);
            if !connected {
                return JsonValue::from_pairs([
                    ("ok", JsonValue::Bool(false)),
                    ("error", JsonValue::str("plugin_not_connected")),
                    ("message", JsonValue::str("EasyEDA Pro extension not connected")),
                ]);
            }
            let entry = JsonValue::from_pairs([
                ("req_id", JsonValue::str(&req_id)),
                ("cmd", JsonValue::str(cmd)),
                ("params", params),
            ]);
            g.pending.insert(req_id.clone(), tx);
            g.queue.push(entry);
        }

        match rx.recv_timeout(Duration::from_secs(timeout_sec.max(1))) {
            Ok(reply) => reply,
            Err(_) => {
                let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                g.pending.remove(&req_id);
                JsonValue::from_pairs([
                    ("ok", JsonValue::Bool(false)),
                    ("error", JsonValue::str("plugin_timeout")),
                    ("message", JsonValue::str(format!("timed out waiting for extension reply ({cmd})"))),
                ])
            }
        }
    }

    /// Complete a pending bridge command using `/api/plugin/reply`.
    pub fn complete(&self, req_id: &str, reply: JsonValue) -> bool {
        let sender = {
            let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            g.pending.remove(req_id)
        };
        match sender {
            Some(tx) => tx.send(reply).is_ok(),
            None => false,
        }
    }

    /// Enqueue a command without blocking (used by internal tests/diagnostics).
    pub fn enqueue_with_waiter(&self, cmd: &str, params: JsonValue) -> (String, mpsc::Receiver<JsonValue>) {
        let (tx, rx) = mpsc::sync_channel(1);
        let req_id = format!("{:012x}{:04x}", unix_ts_secs(), BRIDGE_SEQ.fetch_add(1, Ordering::Relaxed));
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let entry = JsonValue::from_pairs([
            ("req_id", JsonValue::str(&req_id)),
            ("cmd", JsonValue::str(cmd)),
            ("params", params),
        ]);
        g.pending.insert(req_id.clone(), tx);
        g.queue.push(entry);
        (req_id, rx)
    }

    pub fn status_snapshot(&self) -> JsonValue {
        let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let connected = g.last_seen.map(|t| t.elapsed() <= PLUGIN_TTL).unwrap_or(false);
        if !connected {
            return JsonValue::from_pairs([
                ("ok", JsonValue::Bool(false)),
                ("connected", JsonValue::Bool(false)),
                ("mode", JsonValue::str("plugin_bridge")),
                ("error", JsonValue::str("daemon_not_found")),
                ("boards", JsonValue::Array(Vec::new())),
                ("meta", JsonValue::object()),
            ]);
        }
        let mut boards = Vec::new();
        if !g.project.is_empty() {
            boards.push(JsonValue::from_pairs([
                ("projectName", JsonValue::str(&g.project)),
                ("projectUuid", JsonValue::str(&g.project_uuid)),
                ("documentType", JsonValue::str(&g.document_type)),
                ("pageVisibility", JsonValue::str("visible")),
            ]));
        }
        JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("connected", JsonValue::Bool(true)),
            ("mode", JsonValue::str("plugin_bridge")),
            ("boards", JsonValue::Array(boards)),
            (
                "meta",
                JsonValue::from_pairs([
                    ("project", JsonValue::str(&g.project)),
                    ("project_uuid", JsonValue::str(&g.project_uuid)),
                    ("document_type", JsonValue::str(&g.document_type)),
                    ("version", JsonValue::str(&g.version)),
                ]),
            ),
        ])
    }
}

pub fn default_jobs_dir() -> PathBuf {
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let t = local_app.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join("GPURouter").join("jobs");
        }
    }
    std::env::temp_dir().join("GPURouter").join("jobs")
}

/// Shared application state accessed by every HTTP worker thread.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Mutex<RuntimeConfig>>,
    pub bus: EventBus,
    pub bridge: PluginBridge,
    pub telemetry: TelemetryService,
    pub board_source: Arc<dyn BoardSource>,
    pub jobs_dir: PathBuf,
    pub snapshots_dir: PathBuf,
    pub jobs: Arc<Mutex<BTreeMap<String, JsonValue>>>,
    pub job_artefacts: Arc<Mutex<BTreeMap<String, (Option<PathBuf>, Option<PathBuf>)>>>,
    pub stop_flags: Arc<Mutex<BTreeMap<String, Arc<AtomicBool>>>>,
    pub active_job_id: Arc<Mutex<Option<String>>>,
    pub last_job_id: Arc<Mutex<Option<String>>>,
    pub last_probe: Arc<Mutex<Option<JsonValue>>>,
    window_handler: Arc<Mutex<Option<WindowHandlerFn>>>,
}

impl AppState {
    pub fn new(config: RuntimeConfig) -> Self {
        let (jobs_dir, snapshots_dir) = if let Some(ref cfg_path) = config.config_path {
            if let Some(parent) = cfg_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                (parent.join("jobs"), parent.join("snapshots"))
            } else {
                (default_jobs_dir(), default_snapshots_dir())
            }
        } else {
            (default_jobs_dir(), default_snapshots_dir())
        };
        Self {
            config: Arc::new(Mutex::new(config)),
            bus: EventBus::new(128),
            bridge: PluginBridge::default(),
            telemetry: TelemetryService::new(),
            board_source: Arc::new(BuiltinBoardSource),
            jobs_dir,
            snapshots_dir,
            jobs: Arc::new(Mutex::new(BTreeMap::new())),
            job_artefacts: Arc::new(Mutex::new(BTreeMap::new())),
            stop_flags: Arc::new(Mutex::new(BTreeMap::new())),
            active_job_id: Arc::new(Mutex::new(None)),
            last_job_id: Arc::new(Mutex::new(None)),
            last_probe: Arc::new(Mutex::new(None)),
            window_handler: Arc::new(Mutex::new(None)),
        }
    }

    pub fn set_window_handler(&self, handler: WindowHandlerFn) {
        *self.window_handler.lock().unwrap_or_else(|p| p.into_inner()) = Some(handler);
    }

    pub fn mcp_context(&self) -> McpRuntimeContext {
        let cfg = self.config.lock().unwrap_or_else(|p| p.into_inner());
        let active_jobs = usize::from(
            self.active_job_id
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_some(),
        );
        McpRuntimeContext {
            vram_limit_gb: cfg.vram_limit_gb,
            default_preset: cfg.default_preset.clone(),
            lceda_connected: self.bridge.is_connected(),
            active_jobs,
            gpu: self.telemetry.gpu_snapshot(),
        }
    }
}

/// Central HTTP request dispatcher.
pub fn dispatch(state: &AppState, req: &HttpRequest) -> HttpResponse {
    // MITNC-1.0 hard gate before every route, including OPTIONS, SSE, and /mcp.
    if check_http_headers(&req.headers).is_some() {
        let body = if req.path == "/mcp" && req.method == "POST" {
            blocked_jsonrpc_error(JsonValue::Null)
        } else {
            blocked_http_body()
        };
        return HttpResponse::json_with_headers(
            403,
            &body,
            vec![(
                "WWW-Authenticate".to_string(),
                format!("Bearer license=\"{}\"", LICENSE_SPDX),
            )],
        );
    }

    if req.method == "OPTIONS" {
        return HttpResponse::empty(204);
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET" | "HEAD", "/api/health") => handle_health(state),
        ("GET" | "HEAD", "/api/gpu/gate") => handle_gpu_gate(state),
        ("GET" | "HEAD", "/api/feedback/bundle") => handle_feedback_bundle(state),
        ("GET" | "HEAD", "/api/star/status") => handle_star_status(),
        ("POST", "/api/star/action") => handle_star_action(req),
        ("GET" | "HEAD", "/api/update/check") => handle_update_check(),
        ("GET" | "HEAD", "/api/status") => handle_status(state, req),
        ("GET" | "HEAD", "/api/settings") => handle_settings_get(state),
        ("POST", "/api/settings") => handle_settings_post(state, req),
        ("POST", "/api/route") => handle_route_post(state, req),
        ("POST", "/api/guide/preview") => handle_guide_preview(req),
        ("GET" | "HEAD", "/api/github/status") => HttpResponse::json(200, &github_auth::status_json()),
        ("POST", "/api/github/device-start") => handle_github_device_start(state, req),
        ("POST", "/api/github/device-poll") => handle_github_device_poll(state, req),
        ("POST", "/api/github/logout") => handle_github_logout(),
        ("POST", "/api/issue/pack") => handle_issue_pack(state, req),
        ("POST", "/api/issue/submit") => handle_issue_submit(state, req),
        ("GET" | "HEAD", "/api/dfm") => handle_dfm(req),
        ("POST", "/api/lceda/upload-dsn") => handle_lceda_upload_dsn(state, req),
        ("POST", "/api/lceda/pull") => handle_lceda_pull(state, req),
        ("POST", "/api/lceda/push-last") => handle_lceda_push_last(state, req),
        ("POST", "/api/snapshot/save") => handle_snapshot_save(state, req),
        ("GET" | "HEAD", "/api/snapshot/list") => handle_snapshot_list(state),
        ("POST", "/api/snapshot/restore") => handle_snapshot_restore(state, req),
        ("POST", "/api/probe") => handle_probe(state, req),
        ("POST", "/api/probe/locate") => handle_probe_locate(state, req),
        ("POST", "/api/probe/clear") => handle_probe_clear(state),
        ("POST", "/api/report/export") => handle_report_export(state, req),
        ("GET", "/api/events") => handle_events(state, req),
        ("GET" | "HEAD", "/api/telemetry") => {
            let vram = state.config.lock().unwrap_or_else(|p| p.into_inner()).vram_limit_gb;
            HttpResponse::json(200, &state.telemetry.sample_json(vram))
        }
        ("GET" | "HEAD", "/api/mcp/config") => {
            let port = state.config.lock().unwrap_or_else(|p| p.into_inner()).port;
            HttpResponse::json(200, &build_mcp_config_snippets(port))
        }
        ("GET" | "HEAD", "/api/lceda/status") => {
            HttpResponse::json(200, &state.bridge.status_snapshot())
        }
        ("GET" | "HEAD", "/api/plugin/eext-info") => handle_eext_info(),
        ("POST", "/api/plugin/heartbeat") => handle_plugin_heartbeat(state, req),
        ("POST", "/api/plugin/reply") => handle_plugin_reply(state, req),
        ("POST", "/api/plugin/log") => handle_plugin_log(state, req),
        ("POST", "/api/window/expand") => handle_window_action(state, "expand"),
        ("POST", "/api/window/collapse") => handle_window_action(state, "collapse"),
        ("POST", "/api/window/toggle") => handle_window_action(state, "toggle"),
        ("POST", "/api/stop") => handle_stop(state, req),
        ("GET", "/mcp") => handle_mcp_sse(state),
        ("POST", "/mcp") => {
            let outcome = handle_http_post(&req.headers, &req.body, &state.mcp_context());
            match outcome.response {
                Some(v) => {
                    let extra = if outcome.http_status == 403 {
                        vec![(
                            "WWW-Authenticate".to_string(),
                            format!("Bearer license=\"{}\"", LICENSE_SPDX),
                        )]
                    } else {
                        Vec::new()
                    };
                    HttpResponse::json_with_headers(outcome.http_status, &v, extra)
                }
                None => HttpResponse::empty(outcome.http_status),
            }
        }
        ("GET" | "HEAD", path) if path.starts_with("/api/download/") => {
            handle_download(state, &path["/api/download/".len()..])
        }
        ("GET" | "HEAD", "/assets/logo-mark.svg") => {
            HttpResponse::bytes(200, "image/svg+xml", EMBEDDED_LOGO_SVG.to_vec())
        }
        ("GET" | "HEAD", "/favicon.ico" | "/assets/gpurouter.ico") => {
            HttpResponse::bytes(200, "image/x-icon", EMBEDDED_ICON_ICO.to_vec())
        }
        ("GET" | "HEAD", path) => handle_static_or_embedded(state, path),
        _ => HttpResponse::json(
            404,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(false)),
                ("message", JsonValue::str(format!("unknown route: {}", req.path))),
            ]),
        ),
    }
}

fn gpu_gate_json(state: &AppState) -> JsonValue {
    let gpu = state.telemetry.gpu_snapshot();
    let vram_total_mb = (gpu.mem_total_bytes as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0;
    JsonValue::from_pairs([
        ("blocked", JsonValue::Bool(!gpu.available)),
        ("available", JsonValue::Bool(gpu.available)),
        ("gpu_name", JsonValue::str(&gpu.device_name)),
        ("vram_total_mb", JsonValue::Number(vram_total_mb)),
        (
            "message",
            JsonValue::str(if gpu.available {
                "NVIDIA GPU ready"
            } else {
                "NVIDIA GPU required"
            }),
        ),
    ])
}

fn handle_gpu_gate(state: &AppState) -> HttpResponse {
    let mut obj = match gpu_gate_json(state) {
        JsonValue::Object(m) => m,
        _ => BTreeMap::new(),
    };
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    HttpResponse::json(200, &JsonValue::Object(obj))
}

fn handle_feedback_bundle(state: &AppState) -> HttpResponse {
    let cfg = state.config.lock().unwrap_or_else(|p| p.into_inner());
    let gpu = state.telemetry.gpu_snapshot();
    let payload = JsonValue::from_pairs([
        ("ok", JsonValue::Bool(true)),
        ("version", JsonValue::str(APP_VERSION)),
        ("license", JsonValue::str(LICENSE_ID)),
        ("vram_limit_gb", JsonValue::uint(cfg.vram_limit_gb as u64)),
        ("default_preset", JsonValue::str(&cfg.default_preset)),
        ("gpu_name", JsonValue::str(&gpu.device_name)),
        ("gpu_available", JsonValue::Bool(gpu.available)),
        ("lceda_connected", JsonValue::Bool(state.bridge.is_connected())),
        ("ts", JsonValue::uint(unix_ts_secs())),
    ]);
    HttpResponse::json(200, &payload)
}

fn handle_star_status() -> HttpResponse {
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("show_prompt", JsonValue::Bool(false)),
            ("repo_url", JsonValue::str("https://github.com/hehesiyu123456-cyber/GPURouter")),
        ]),
    )
}

fn handle_star_action(req: &HttpRequest) -> HttpResponse {
    let action = parse_json_body(&req.body)
        .ok()
        .and_then(|v| v.get("action").and_then(|a| a.as_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| "dismiss".to_string());
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("action", JsonValue::str(action)),
            ("show_prompt", JsonValue::Bool(false)),
        ]),
    )
}

fn handle_update_check() -> HttpResponse {
    // Offline-safe: zero background network requests.
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("cached", JsonValue::Bool(true)),
            ("dismissed", JsonValue::Bool(false)),
            ("has_update", JsonValue::Bool(false)),
            ("current_version", JsonValue::str(APP_VERSION)),
            ("latest_version", JsonValue::str(APP_VERSION)),
        ]),
    )
}

fn handle_health(state: &AppState) -> HttpResponse {
    let cfg = state.config.lock().unwrap_or_else(|p| p.into_inner());
    let gpu = state.telemetry.gpu_snapshot();
    let active_id = state.active_job_id.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let v22_core: Vec<JsonValue> = V22_CORE_KEYS.iter().map(|s| JsonValue::str(*s)).collect();
    let v22_msn: Vec<JsonValue> = V22_MSN_KEYS.iter().map(|s| JsonValue::str(*s)).collect();
    let gate = gpu_gate_json(state);
    let payload = JsonValue::from_pairs([
        ("ok", JsonValue::Bool(true)),
        ("version", JsonValue::str(APP_VERSION)),
        ("license", JsonValue::str(LICENSE_ID)),
        ("spdx", JsonValue::str(LICENSE_SPDX)),
        ("license_notice", JsonValue::str(LICENSE_NOTICE)),
        ("vram_limit_gb", JsonValue::uint(cfg.vram_limit_gb as u64)),
        ("vram_limit_min_gb", JsonValue::uint(VRAM_LIMIT_MIN_GB as u64)),
        ("vram_limit_max_gb", JsonValue::uint(VRAM_LIMIT_MAX_GB as u64)),
        ("vram_limit_default_gb", JsonValue::uint(VRAM_LIMIT_DEFAULT_GB as u64)),
        ("gpu_available", JsonValue::Bool(gpu.available)),
        ("gpu_name", JsonValue::str(&gpu.device_name)),
        ("gpu_gate", gate),
        ("default_preset", JsonValue::str(&cfg.default_preset)),
        ("lceda_connected", JsonValue::Bool(state.bridge.is_connected())),
        ("desktop_sidebar", JsonValue::Bool(cfg.desktop_sidebar)),
        ("active_job_id", active_id.map(JsonValue::str).unwrap_or(JsonValue::Null)),
        ("sse_subscribers", JsonValue::uint(state.bus.subscriber_count() as u64)),
        (
            "capabilities",
            JsonValue::from_pairs([
                ("via_presets", JsonValue::Bool(true)),
                ("auto_widen_split", JsonValue::Bool(true)),
                ("ignore_pour_connectivity", JsonValue::Bool(true)),
                ("sse_events", JsonValue::Bool(true)),
                ("v22_core", JsonValue::Bool(true)),
                ("v22_core_keys", JsonValue::Array(v22_core)),
                ("v22_msn", JsonValue::Bool(true)),
                ("v22_msn_keys", JsonValue::Array(v22_msn)),
            ]),
        ),
        ("ts", JsonValue::uint(unix_ts_secs())),
    ]);
    HttpResponse::json(200, &payload)
}

fn handle_status(state: &AppState, req: &HttpRequest) -> HttpResponse {
    if let Some(job_id) = req.query_param("job_id") {
        let jobs = state.jobs.lock().unwrap_or_else(|p| p.into_inner());
        return match jobs.get(&job_id) {
            Some(job) => HttpResponse::json(200, job),
            None => HttpResponse::json(
                404,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::Bool(false)),
                    ("message", JsonValue::str(format!("job not found: {job_id}"))),
                ]),
            ),
        };
    }

    let cfg = state.config.lock().unwrap_or_else(|p| p.into_inner());
    let active_id = state.active_job_id.lock().unwrap_or_else(|p| p.into_inner()).clone();
    if let Some(id) = active_id {
        if let Some(job) = state.jobs.lock().unwrap_or_else(|p| p.into_inner()).get(&id) {
            return HttpResponse::json(200, job);
        }
    }
    let stages: Vec<JsonValue> = PIPELINE_STAGES.iter().map(|(n, _)| JsonValue::str(*n)).collect();
    let payload = JsonValue::from_pairs([
        ("ok", JsonValue::Bool(true)),
        ("state", JsonValue::str("idle")),
        ("stage", JsonValue::str("idle")),
        ("phase", JsonValue::str("idle")),
        ("stages", JsonValue::Array(stages)),
        ("overall_pct", JsonValue::Number(0.0)),
        ("completion_pct", JsonValue::Number(0.0)),
        ("manual_lock_warning", JsonValue::str("")),
        ("vram_limit_gb", JsonValue::uint(cfg.vram_limit_gb as u64)),
        ("lceda_connected", JsonValue::Bool(state.bridge.is_connected())),
        ("license", JsonValue::str(LICENSE_ID)),
        ("ts", JsonValue::uint(unix_ts_secs())),
    ]);
    HttpResponse::json(200, &payload)
}

fn parse_json_body(body: &[u8]) -> Result<JsonValue, String> {
    let text = std::str::from_utf8(body).map_err(|_| "request body must be valid UTF-8".to_string())?;
    if text.trim().is_empty() {
        return Ok(JsonValue::object());
    }
    let val = JsonValue::parse(text).map_err(|e| format!("invalid JSON: {e}"))?;
    if val.as_object().is_none() {
        return Err("request body must be a JSON object".to_string());
    }
    Ok(val)
}

fn sanitize_project_name(raw: &str) -> String {
    let s: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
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

fn handle_settings_get(state: &AppState) -> HttpResponse {
    let cfg = state.config.lock().unwrap_or_else(|p| p.into_inner());
    let mut obj = match cfg.to_settings_json() {
        JsonValue::Object(m) => m,
        _ => BTreeMap::new(),
    };
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    HttpResponse::json(200, &JsonValue::Object(obj))
}

fn handle_settings_post(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = match parse_json_body(&req.body) {
        Ok(v) => v,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    let mut new_vram = None;
    if let Some(v) = parsed.get("vram_limit_gb") {
        match parse_vram_limit_gb(v) {
            Ok(n) => new_vram = Some(n),
            Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
        }
    }
    let mut new_preset = None;
    if let Some(v) = parsed.get("default_preset") {
        match v.as_str() {
            Some("reference" | "humanlike") => new_preset = Some(v.as_str().unwrap().to_string()),
            _ => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("default_preset must be 'reference' or 'humanlike'"))])),
        }
    }
    let mut cfg = state.config.lock().unwrap_or_else(|p| p.into_inner());
    let prev = cfg.clone();
    if let Some(n) = new_vram {
        cfg.vram_limit_gb = n;
    }
    if let Some(p) = new_preset {
        cfg.default_preset = p;
    }
    if let Err(e) = cfg.save() {
        *cfg = prev;
        return HttpResponse::json(500, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(format!("failed to persist settings: {e}")))]));
    }
    let mut obj = match cfg.to_settings_json() {
        JsonValue::Object(m) => m,
        _ => BTreeMap::new(),
    };
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    let response_json = JsonValue::Object(obj);
    drop(cfg);
    state.bus.publish("settings", response_json.clone());
    HttpResponse::json(200, &response_json)
}

fn handle_dfm(req: &HttpRequest) -> HttpResponse {
    let raw = req.query_param("board_path").unwrap_or_default();
    if raw.trim().is_empty() {
        return HttpResponse::json(
            400,
            &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("missing board_path"))]),
        );
    }
    let path = Path::new(raw.trim());
    if !path.is_file() {
        return HttpResponse::json(
            404,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(false)),
                ("message", JsonValue::str(format!("board file not found: {}", path.display()))),
            ]),
        );
    }
    let copper_oz = req.query_param("copper_oz").and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0);
    let temp_rise_c = req.query_param("temp_rise_c").and_then(|s| s.parse::<f64>().ok()).unwrap_or(10.0);
    let board = match load_core_board_file(path) {
        Ok(b) => b,
        Err(e) => {
            return HttpResponse::json(
                500,
                &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))]),
            );
        }
    };
    let (dfm, ipc_rules) = audit_board_json(&board, copper_oz, temp_rise_c);
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("board_path", JsonValue::str(path.display().to_string())),
            ("dfm", dfm),
            ("ipc_rules", ipc_rules),
        ]),
    )
}

fn save_uploaded_dsn(state: &AppState, project: &str, dsn_text: &str) -> Result<(PathBuf, usize), String> {
    let uploads = state.jobs_dir.join("uploads");
    fs::create_dir_all(&uploads).map_err(|e| format!("create uploads dir: {e}"))?;
    let safe = sanitize_project_name(project);
    let out = uploads.join(format!("live_{safe}.dsn"));
    let raw = dsn_text.as_bytes();
    fs::write(&out, raw).map_err(|e| format!("write uploaded dsn: {e}"))?;
    Ok((out, raw.len()))
}

fn handle_lceda_upload_dsn(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = match parse_json_body(&req.body) {
        Ok(v) => v,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    let dsn_text = parsed.get("dsn_text").and_then(|v| v.as_str()).unwrap_or("");
    let project = parsed.get("project").and_then(|v| v.as_str()).unwrap_or("board").trim();
    let proj_out = if project.is_empty() { "board" } else { project };
    if dsn_text.trim().is_empty() {
        return HttpResponse::json(
            400,
            &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("missing dsn_text"))]),
        );
    }
    match save_uploaded_dsn(state, proj_out, dsn_text) {
        Ok((path, bytes)) => HttpResponse::json(
            200,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(true)),
                ("board_path", JsonValue::str(path.display().to_string())),
                ("bytes", JsonValue::uint(bytes as u64)),
                ("project", JsonValue::str(proj_out)),
            ]),
        ),
        Err(e) => HttpResponse::json(
            500,
            &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))]),
        ),
    }
}

fn handle_lceda_pull(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = match parse_json_body(&req.body) {
        Ok(v) => v,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    let project = parsed.get("project").and_then(|v| v.as_str()).unwrap_or("").trim();
    if project.is_empty() {
        return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("missing project"))]));
    }
    let reply = state.bridge.dispatch("pull_dsn", JsonValue::from_pairs([("project", JsonValue::str(project))]), 20);
    let ok = reply.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    let dsn = reply.get("dsn_text").and_then(|v| v.as_str()).unwrap_or("");
    if !ok || dsn.is_empty() {
        return HttpResponse::json(503, &reply);
    }
    match save_uploaded_dsn(state, project, dsn) {
        Ok((path, bytes)) => HttpResponse::json(
            200,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(true)),
                ("mode", JsonValue::str("plugin_bridge")),
                ("board_path", JsonValue::str(path.display().to_string())),
                ("bytes", JsonValue::uint(bytes as u64)),
                ("project", JsonValue::str(project)),
            ]),
        ),
        Err(e) => HttpResponse::json(500, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
    }
}

fn handle_lceda_push_last(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = parse_json_body(&req.body).unwrap_or_else(|_| JsonValue::object());
    let project = parsed.get("project").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    let job_id = parsed
        .get("job_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| state.last_job_id.lock().unwrap_or_else(|p| p.into_inner()).clone())
        .unwrap_or_default();
    if project.is_empty() || job_id.is_empty() {
        return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("missing project or finished job"))]));
    }
    let ses_path = state
        .job_artefacts
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&job_id)
        .and_then(|pair| pair.0.clone());
    let Some(ses_file) = ses_path.filter(|p| p.is_file()) else {
        return HttpResponse::json(404, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("no routed .ses available for job"))]));
    };
    let ses_text = match fs::read_to_string(&ses_file) {
        Ok(t) => t,
        Err(e) => return HttpResponse::json(500, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e.to_string()))])),
    };
    let reply = state.bridge.dispatch(
        "push_ses",
        JsonValue::from_pairs([
            ("project", JsonValue::str(&project)),
            ("ses_text", JsonValue::str(ses_text)),
            ("keep_manual_routes", JsonValue::Bool(true)),
            ("expected_manual_copper", JsonValue::Bool(true)),
            ("dsn_text", JsonValue::str("")),
        ]),
        30,
    );
    let ok = reply.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    HttpResponse::json(if ok { 200 } else { 503 }, &reply)
}

fn handle_snapshot_save(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = match parse_json_body(&req.body) {
        Ok(v) => v,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    let board_name = parsed.get("board_name").or_else(|| parsed.get("project")).and_then(|v| v.as_str()).unwrap_or("board");
    let reason = parsed.get("reason").and_then(|v| v.as_str()).unwrap_or("before_route");
    let dsn_text = parsed.get("dsn_text").and_then(|v| v.as_str()).unwrap_or("");
    let ses_text = parsed.get("ses_text").and_then(|v| v.as_str()).unwrap_or("");
    let track_count = parsed.get("track_count").and_then(|v| v.as_i64_exact()).unwrap_or(0).max(0) as u64;
    let via_count = parsed.get("via_count").and_then(|v| v.as_i64_exact()).unwrap_or(0).max(0) as u64;
    match save_snapshot(&state.snapshots_dir, board_name, reason, dsn_text, ses_text, track_count, via_count, 5) {
        Ok(snap) => HttpResponse::json(200, &JsonValue::from_pairs([("ok", JsonValue::Bool(true)), ("snapshot", snap)])),
        Err(e) => HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
    }
}

fn handle_snapshot_list(state: &AppState) -> HttpResponse {
    let items = list_snapshots(&state.snapshots_dir);
    let count = items.len();
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("snapshots", JsonValue::Array(items)),
            ("count", JsonValue::uint(count as u64)),
        ]),
    )
}

fn handle_snapshot_restore(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = parse_json_body(&req.body).unwrap_or_else(|_| JsonValue::object());
    let snap_id = parsed.get("snapshot_id").or_else(|| parsed.get("id")).and_then(|v| v.as_str());
    let snap = match load_snapshot(&state.snapshots_dir, snap_id) {
        Ok(Some(s)) => s,
        Ok(None) => return HttpResponse::json(404, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("no local snapshot available"))])),
        Err(e) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
    };
    let import_path = snap.get("import_path").and_then(|v| v.as_str()).unwrap_or("").to_string();
    if !state.bridge.is_connected() {
        return HttpResponse::json(
            200,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(true)),
                ("connected", JsonValue::Bool(false)),
                ("dispatched", JsonValue::Bool(false)),
                ("import_path", JsonValue::str(import_path)),
                ("snapshot", snap),
                ("message", JsonValue::str("EasyEDA Pro disconnected; import snapshot path manually")),
            ]),
        );
    }
    let reply = state.bridge.dispatch("restore_snapshot", snap.clone(), 20);
    let ok = reply.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(ok)),
            ("connected", JsonValue::Bool(true)),
            ("dispatched", JsonValue::Bool(ok)),
            ("import_path", JsonValue::str(import_path)),
            ("bridge", reply),
        ]),
    )
}

fn handle_probe(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = parse_json_body(&req.body).unwrap_or_else(|_| JsonValue::object());
    let board_ref = parsed
        .get("board_path")
        .or_else(|| parsed.get("board_id"))
        .and_then(|v| v.as_str())
        .unwrap_or("selftest_demo");
    let vram_limit_gb = state.config.lock().unwrap_or_else(|p| p.into_inner()).vram_limit_gb;
    let loaded = match state.board_source.load_full(board_ref, vram_limit_gb, PipelineMode::QuickProbe, None) {
        Ok(b) => b,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    let mut pcfg = PipelineConfig::for_mode(PipelineMode::QuickProbe);
    pcfg.route_cfg.pitch_mil = loaded.pitch_mil;
    pcfg.route_cfg.vram_limit_gb = vram_limit_gb;
    let mut obs = SseRouteObserver::new("probe", state.bus.clone());
    match run_pipeline(&loaded.engine, &pcfg, &mut obs) {
        Ok(res) => {
            let probe = JsonValue::from_pairs([
                ("completed_nets", JsonValue::uint(res.route.completed_nets as u64)),
                ("total_nets", JsonValue::uint(res.route.total_nets as u64)),
                ("elapsed_ms", JsonValue::Number(res.route.elapsed_ms)),
                ("drc_passed", JsonValue::Bool(res.drc.is_clean())),
                ("clearance_violations", JsonValue::uint(res.drc.clearance_violations as u64)),
                ("unconnected_count", JsonValue::uint(res.drc.unconnected_count as u64)),
            ]);
            *state.last_probe.lock().unwrap_or_else(|p| p.into_inner()) = Some(probe.clone());
            HttpResponse::json(200, &JsonValue::from_pairs([("ok", JsonValue::Bool(true)), ("probe", probe)]))
        }
        Err(e) => HttpResponse::json(500, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e.to_string()))])),
    }
}

fn handle_probe_locate(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = parse_json_body(&req.body).unwrap_or_else(|_| JsonValue::object());
    if !state.bridge.is_connected() {
        return HttpResponse::json(
            200,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(true)),
                ("connected", JsonValue::Bool(false)),
                ("dispatched", JsonValue::Bool(false)),
                ("message", JsonValue::str("EasyEDA Pro disconnected")),
            ]),
        );
    }
    let reply = state.bridge.dispatch("locate_bottleneck", parsed, 5);
    let ok = reply.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("connected", JsonValue::Bool(true)),
            ("dispatched", JsonValue::Bool(ok)),
            ("bridge", reply),
        ]),
    )
}

fn handle_probe_clear(state: &AppState) -> HttpResponse {
    if !state.bridge.is_connected() {
        return HttpResponse::json(
            200,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(true)),
                ("connected", JsonValue::Bool(false)),
                ("dispatched", JsonValue::Bool(false)),
            ]),
        );
    }
    let reply = state.bridge.dispatch("clear_bottlenecks", JsonValue::object(), 5);
    let ok = reply.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("connected", JsonValue::Bool(true)),
            ("dispatched", JsonValue::Bool(ok)),
            ("bridge", reply),
        ]),
    )
}

fn handle_report_export(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = parse_json_body(&req.body).unwrap_or_else(|_| JsonValue::object());
    let job_id = parsed
        .get("job_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .or_else(|| state.last_job_id.lock().unwrap_or_else(|p| p.into_inner()).clone())
        .unwrap_or_else(|| "summary".to_string());
    let report_dir = state.jobs_dir.join("reports");
    if let Err(e) = fs::create_dir_all(&report_dir) {
        return HttpResponse::json(500, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e.to_string()))]));
    }
    let job_json = state
        .jobs
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&job_id)
        .cloned()
        .unwrap_or_else(JsonValue::object);
    let md_path = report_dir.join(format!("gpurouter_{}.md", sanitize_project_name(&job_id)));
    let html_path = report_dir.join(format!("gpurouter_{}.html", sanitize_project_name(&job_id)));
    let md = format!("# GPURouter v{APP_VERSION} Report\n\nJob: `{job_id}`\n\n```json\n{}\n```\n", job_json.to_json_pretty());
    let html = format!("<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>GPURouter Report</title></head><body><h1>GPURouter v{APP_VERSION} Report</h1><pre>{}</pre></body></html>", job_json.to_json_pretty());
    let _ = fs::write(&md_path, md.as_bytes());
    let _ = fs::write(&html_path, html.as_bytes());
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("job_id", JsonValue::str(job_id)),
            ("md_path", JsonValue::str(md_path.display().to_string())),
            ("html_path", JsonValue::str(html_path.display().to_string())),
        ]),
    )
}

fn handle_download(state: &AppState, raw_name: &str) -> HttpResponse {
    if raw_name.contains('/') || raw_name.contains('\\') || raw_name.contains("..") {
        return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("invalid download path"))]));
    }
    let (job_id, is_ses) = if let Some(id) = raw_name.strip_suffix(".ses") {
        (id, true)
    } else if let Some(id) = raw_name.strip_suffix(".report.json") {
        (id, false)
    } else {
        return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("only .ses and .report.json downloads supported"))]));
    };
    let target = state
        .job_artefacts
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(job_id)
        .and_then(|pair| if is_ses { pair.0.clone() } else { pair.1.clone() });
    let Some(path) = target.filter(|p| p.is_file()) else {
        return HttpResponse::json(404, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("artefact not found"))]));
    };
    match fs::read(&path) {
        Ok(bytes) => HttpResponse::bytes(
            200,
            if is_ses { "text/plain; charset=utf-8" } else { "application/json; charset=utf-8" },
            bytes,
        ),
        Err(e) => HttpResponse::json(500, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e.to_string()))])),
    }
}

fn parse_pipeline_mode(raw: &str) -> Option<(PipelineMode, &'static str)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "quickprobe" | "quick_probe" | "probe" => Some((PipelineMode::QuickProbe, "QuickProbe")),
        "fullhumanlike" | "full_humanlike" | "humanlike" | "" => {
            Some((PipelineMode::FullHumanlike, "FullHumanlike"))
        }
        "localfilllocked" | "local_fill_locked" | "local_fill" => {
            Some((PipelineMode::LocalFillLocked, "LocalFillLocked"))
        }
        "fastdraft" | "fast_draft" | "draft" | "reference" => {
            Some((PipelineMode::FastDraft, "FastDraft"))
        }
        _ => None,
    }
}

fn handle_route_post(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = match parse_json_body(&req.body) {
        Ok(v) => v,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };

    let mode_raw = parsed
        .get("mode")
        .or_else(|| parsed.get("preset"))
        .and_then(|v| v.as_str())
        .unwrap_or("FullHumanlike");
    let keep_manual_routes = parsed
        .get("keep_manual_routes")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let explicit_full = mode_raw.trim().eq_ignore_ascii_case("full")
        || mode_raw.trim().eq_ignore_ascii_case("fullhumanlike")
        || mode_raw.trim().eq_ignore_ascii_case("full_humanlike");
    let (mode, mode_label) = if keep_manual_routes && !explicit_full {
        (PipelineMode::LocalFillLocked, "LocalFillLocked")
    } else {
        match parse_pipeline_mode(mode_raw) {
            Some(v) => v,
            None => {
                return HttpResponse::json(
                    400,
                    &JsonValue::from_pairs([
                        ("ok", JsonValue::Bool(false)),
                        ("message", JsonValue::str("mode must be QuickProbe | FullHumanlike | LocalFillLocked | FastDraft")),
                    ]),
                );
            }
        }
    };

    let vram_limit_gb = if let Some(v) = parsed.get("vram_limit_gb") {
        match parse_vram_limit_gb(v) {
            Ok(n) => n,
            Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
        }
    } else {
        state.config.lock().unwrap_or_else(|p| p.into_inner()).vram_limit_gb
    };

    let board_ref = parsed
        .get("board_id")
        .or_else(|| parsed.get("board_path"))
        .or_else(|| parsed.get("input_path"))
        .and_then(|v| v.as_str())
        .unwrap_or("selftest_demo");
    let explicit_pitch = parsed
        .get("pitch_mil")
        .and_then(|v| v.as_f64())
        .filter(|&p| p >= 1.0 && p.is_finite());
    let output_path = parsed
        .get("output_path")
        .and_then(|v| v.as_str())
        .map(PathBuf::from);
    let max_iters_override = parsed
        .get("max_iters")
        .and_then(|v| v.as_i64_exact())
        .filter(|&n| (1..=60).contains(&n))
        .map(|n| n as usize);
    let force_plane_access = parsed.get("force_plane_access").and_then(|v| v.as_bool()).unwrap_or(false);
    let directional_v24 = parsed.get("directional_v24").and_then(|v| v.as_bool()).unwrap_or(false);
    let guide_scope_raw = parsed
        .get("guide_scope")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let guides_json = parsed.get("guides");
    let selected_nets: Vec<String> = parsed
        .get("selected_nets")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str()).map(|s| s.to_string()).collect())
        .unwrap_or_default();

    let mut loaded = match state
        .board_source
        .load_full(board_ref, vram_limit_gb, mode, explicit_pitch)
    {
        Ok(b) => b,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    // Merge request-level pour_regions / pour_nets / selected_nets into the loaded board.
    if let Some(v) = parsed.get("pour_nets").and_then(|x| x.as_array()) {
        let nets: Vec<String> = v.iter().filter_map(|x| x.as_str()).map(|s| s.to_string()).collect();
        for n in &nets {
            if !loaded.engine.pour_nets.contains(n) {
                loaded.engine.pour_nets.push(n.clone());
            }
            if !loaded.core.pour_nets.contains(n) {
                loaded.core.pour_nets.push(n.clone());
            }
        }
    }
    if let Some(v) = parsed.get("pour_regions").and_then(|x| x.as_array()) {
        for pr in v {
            let Some(net) = pr.get("net").and_then(|x| x.as_str()) else { continue };
            let layer = pr.get("layer").and_then(|x| x.as_i64_exact()).unwrap_or(0).max(0) as usize;
            let pts: Vec<[f64; 2]> = pr
                .get("polygon")
                .or_else(|| pr.get("points"))
                .and_then(|x| x.as_array())
                .map(|a| a.iter().filter_map(|p| {
                    let arr = p.as_array()?;
                    Some([arr.first()?.as_f64()?, arr.get(1)?.as_f64()?])
                }).collect())
                .unwrap_or_default();
            if pts.len() < 3 || layer >= loaded.engine.num_layers() {
                continue;
            }
            let area = shapely_poly_area(&pts);
            loaded.engine.pour_regions.push(gpurouter_engine::EnginePourRegion {
                net: net.to_string(),
                layer,
                polygon: pts.clone(),
                area_mil2: area,
                coverage_ratio: (area / (loaded.engine.bounds()[2] - loaded.engine.bounds()[0])
                    .max(1.0) * (loaded.engine.bounds()[3] - loaded.engine.bounds()[1]).max(1.0)).min(1.0),
            });
            loaded.core.pour_regions.push(gpurouter_core::PourRegion {
                net: net.to_string(),
                layer,
                shape: gpurouter_core::Shape::Polygon { pts: pts.into_iter().map(|p| (p[0], p[1])).collect() },
                area_mil2: area,
                coverage_ratio: 0.5,
            });
            if !loaded.engine.pour_nets.contains(&net.to_string()) {
                loaded.engine.pour_nets.push(net.to_string());
            }
        }
    }
    let board = loaded.engine;
    let core_board = loaded.core;
    let selected_pitch = loaded.pitch_mil;

    let ignore_pour_connectivity = parsed
        .get("ignore_pour_connectivity")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let explicit_pour_payload = parsed.get("pour_regions").is_some()
        || parsed.get("pour_nets").is_some();
    let effective_force_plane_access = force_plane_access
        || (!ignore_pour_connectivity
            && (explicit_pour_payload
                || (mode == PipelineMode::LocalFillLocked
                    && !board.pour_regions.is_empty()
                    && !board.pour_nets.is_empty())));

    // Build optional guide bridge (zero guide => None => byte-identical v2.4.1 path).
    let mut guide_bridge: Option<GuideBridgeConfig> = None;
    if let Some(gv) = guides_json {
        let text = match gv {
            JsonValue::String(s) => std::fs::read_to_string(s).map_err(|e| format!("read guides: {e}")),
            _ => Ok(gv.to_json_string()),
        };
        match text {
            Ok(text) => match GuideDocument::parse_str(&text) {
                Ok(mut doc) => {
                    if !guide_scope_raw.is_empty() {
                        if let Some(sc) = gpurouter_core::GuideScope::parse(guide_scope_raw) {
                            doc.scope = sc;
                        }
                    }
                    if !selected_nets.is_empty() && doc.selected_nets.is_empty() {
                        doc.selected_nets = selected_nets.clone();
                    }
                    let net_refs: Vec<GuideNetRef> = board.nets.iter().map(|n| GuideNetRef {
                        name: n.name.clone(),
                        pads: n.pad_ids.iter().filter_map(|pid| {
                            let p = board.pads.iter().find(|x| x.id == *pid)?;
                            Some((p.x, p.y, format!("COMP_{}", p.component_id)))
                        }).collect(),
                    }).collect();
                    let matches = match_guided_nets(&doc, &net_refs);
                    guide_bridge = Some(GuideBridgeConfig {
                        document: doc,
                        corridors: doc_corridors(&text),
                        matches,
                        nets: net_refs,
                    });
                }
                Err(e) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
            },
            Err(e) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
        }
    } else if !selected_nets.is_empty() || !guide_scope_raw.is_empty() {
        let mut doc = GuideDocument::default();
        doc.selected_nets = selected_nets.clone();
        if !guide_scope_raw.is_empty() {
            if let Some(sc) = gpurouter_core::GuideScope::parse(guide_scope_raw) {
                doc.scope = sc;
            }
        }
        guide_bridge = Some(GuideBridgeConfig {
            document: doc,
            corridors: Vec::new(),
            matches: Vec::new(),
            nets: Vec::new(),
        });
    }

    {
        let mut active = state.active_job_id.lock().unwrap_or_else(|p| p.into_inner());
        if active.is_some() {
            return HttpResponse::json(
                409,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::Bool(false)),
                    ("message", JsonValue::str("another routing job is already running")),
                ]),
            );
        }
        let seq = JOB_COUNTER.fetch_add(1, Ordering::Relaxed);
        let job_id = format!("{:016x}{:016x}", unix_ts_secs(), seq);
        *active = Some(job_id.clone());

        let stop_flag = Arc::new(AtomicBool::new(false));
        state
            .stop_flags
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(job_id.clone(), stop_flag);

        let initial_job = JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("job_id", JsonValue::str(&job_id)),
            ("state", JsonValue::str("queued")),
            ("stage", JsonValue::str("queued")),
            ("phase", JsonValue::str("queued")),
            ("mode", JsonValue::str(mode_label)),
            ("vram_limit_gb", JsonValue::uint(vram_limit_gb as u64)),
            ("overall_pct", JsonValue::Number(0.0)),
            ("completion_pct", JsonValue::Number(0.0)),
            ("manual_lock_warning", JsonValue::str("")),
            ("status_url", JsonValue::str(format!("/api/status?job_id={job_id}"))),
        ]);
        state
            .jobs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(job_id.clone(), initial_job.clone());
        drop(active);

        let bg_state = state.clone();
        let bg_job_id = job_id.clone();
        let bg_mode_label = mode_label.to_string();
        let bg_guide = guide_bridge;
        let _ = thread::Builder::new()
            .name(format!("gpurouter-job-{}", &bg_job_id[..8]))
            .spawn(move || {
                let mut pcfg = PipelineConfig::for_mode(mode);
                pcfg.route_cfg.pitch_mil = selected_pitch;
                pcfg.route_cfg.vram_limit_gb = vram_limit_gb;
                if let Some(mi) = max_iters_override {
                    pcfg.route_cfg.max_pf_iters = mi;
                }

                let mut obs = SseRouteObserver::new(&bg_job_id, bg_state.bus.clone());
                let state_for_cb = bg_state.clone();
                let jid_for_cb = bg_job_id.clone();
                let mode_for_cb = bg_mode_label.clone();
                obs.on_stage = Some(Box::new(move |evt| {
                    let snap = JsonValue::from_pairs([
                        ("ok", JsonValue::Bool(true)),
                        ("job_id", JsonValue::str(&jid_for_cb)),
                        ("state", JsonValue::str("running")),
                        ("stage", JsonValue::str(&evt.stage)),
                        ("phase", JsonValue::str(&evt.stage)),
                        ("mode", JsonValue::str(&mode_for_cb)),
                        ("iteration", JsonValue::uint(evt.iteration as u64)),
                        ("max_iters", JsonValue::uint(evt.max_iterations as u64)),
                        ("conflicts", JsonValue::uint(evt.conflicts as u64)),
                        ("overall_pct", JsonValue::Number(evt.completion_pct as f64)),
                        ("completion_pct", JsonValue::Number(evt.completion_pct as f64)),
                        ("manual_lock_warning", JsonValue::str("")),
                        ("elapsed_ms", JsonValue::Number(evt.elapsed_ms)),
                        ("vram_limit_gb", JsonValue::uint(vram_limit_gb as u64)),
                    ]);
                    state_for_cb
                        .jobs
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert(jid_for_cb.clone(), snap);
                }));

                pcfg.guide_bridge = bg_guide;
                pcfg.route_cfg.force_plane_access = effective_force_plane_access;
                if directional_v24 {
                    pcfg.route_cfg.kernel_mode = gpurouter_engine::WavefrontKernelMode::DirectionalV24;
                }
                let result = run_pipeline(&board, &pcfg, &mut obs);
                let job_dir = bg_state.jobs_dir.join(&bg_job_id);
                let final_json = match result {
                    Ok(res) => {
                        let _ = fs::create_dir_all(&job_dir);
                        let ses_path = output_path.unwrap_or_else(|| job_dir.join("routed.ses"));
                        let report_path = job_dir.join("report.json");
                        let ses_ok = write_routed_ses(&ses_path, &core_board, &res.route, true).is_ok();
                        let drc = &res.drc;
                        let comp_pct = if res.route.total_nets > 0 {
                            (1000.0 * res.route.completed_nets as f64 / res.route.total_nets as f64).round() / 10.0
                        } else {
                            100.0
                        };
                        let manual_warn = if res.manual_preserved {
                            ""
                        } else {
                            "manual copper preservation check failed"
                        };
                        let final_obj = JsonValue::from_pairs([
                            ("ok", JsonValue::Bool(true)),
                            ("job_id", JsonValue::str(&bg_job_id)),
                            ("state", JsonValue::str("done")),
                            ("stage", JsonValue::str("done")),
                            ("phase", JsonValue::str("done")),
                            ("mode", JsonValue::str(&bg_mode_label)),
                            ("overall_pct", JsonValue::Number(100.0)),
                            ("completion_pct", JsonValue::Number(comp_pct)),
                            ("completed_nets", JsonValue::uint(res.route.completed_nets as u64)),
                            ("total_nets", JsonValue::uint(res.route.total_nets as u64)),
                            ("tracks", JsonValue::uint(res.route.tracks.len() as u64)),
                            ("vias", JsonValue::uint(res.route.vias.len() as u64)),
                            ("manual_preserved", JsonValue::Bool(res.manual_preserved)),
                            ("manual_lock_warning", JsonValue::str(manual_warn)),
                            ("gpu_device_name", JsonValue::str(&res.route.gpu_device_name)),
                            ("vram_limit_gb", JsonValue::uint(vram_limit_gb as u64)),
                            ("vram_cap_mb", JsonValue::uint(res.route.vram_cap_mb)),
                            ("vram_free_before_bytes", JsonValue::uint(res.route.vram_free_before_bytes)),
                            ("vram_free_after_bytes", JsonValue::uint(res.route.vram_free_after_bytes)),
                            ("elapsed_ms", JsonValue::Number(res.route.elapsed_ms)),
                            ("deterministic_sha256", JsonValue::str(&res.route.deterministic_sha256)),
                            ("events_emitted", JsonValue::uint(obs.events_emitted as u64)),
                            (
                                "ses_url",
                                if ses_ok {
                                    JsonValue::str(format!("/api/download/{bg_job_id}.ses"))
                                } else {
                                    JsonValue::Null
                                },
                            ),
                            (
                                "report_url",
                                JsonValue::str(format!("/api/download/{bg_job_id}.report.json")),
                            ),
                            (
                                "drc",
                                JsonValue::from_pairs([
                                    ("passed", JsonValue::Bool(drc.is_clean())),
                                    ("clearance", JsonValue::uint(drc.clearance_violations as u64)),
                                    ("edge", JsonValue::uint(drc.edge_violations as u64)),
                                    ("dangling", JsonValue::uint(drc.dangling_count as u64)),
                                    ("unconnected", JsonValue::uint(drc.unconnected_count as u64)),
                                    ("elapsed_ms", JsonValue::Number(drc.total_drc_ms)),
                                ]),
                            ),
                        ]);
                        let _ = fs::write(&report_path, final_obj.to_json_pretty().as_bytes());
                        bg_state
                            .job_artefacts
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .insert(
                                bg_job_id.clone(),
                                (if ses_ok { Some(ses_path) } else { None }, Some(report_path)),
                            );
                        *bg_state.last_job_id.lock().unwrap_or_else(|p| p.into_inner()) =
                            Some(bg_job_id.clone());
                        final_obj
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        bg_state.bus.publish(
                            "stage",
                            JsonValue::from_pairs([
                                ("job_id", JsonValue::str(&bg_job_id)),
                                ("stage", JsonValue::str("error")),
                                ("phase", JsonValue::str("error")),
                                ("overall_pct", JsonValue::Number(0.0)),
                                ("message", JsonValue::str(&msg)),
                                ("ts", JsonValue::uint(unix_ts_secs())),
                            ]),
                        );
                        JsonValue::from_pairs([
                            ("ok", JsonValue::Bool(false)),
                            ("job_id", JsonValue::str(&bg_job_id)),
                            ("state", JsonValue::str("error")),
                            ("stage", JsonValue::str("error")),
                            ("phase", JsonValue::str("error")),
                            ("mode", JsonValue::str(&bg_mode_label)),
                            ("error", JsonValue::str(msg)),
                        ])
                    }
                };

                bg_state
                    .jobs
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .insert(bg_job_id.clone(), final_json);
                bg_state
                    .stop_flags
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(&bg_job_id);
                *bg_state.active_job_id.lock().unwrap_or_else(|p| p.into_inner()) = None;
            });

        HttpResponse::json(200, &initial_job)
    }
}

fn handle_events(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let heartbeat_ms = state.config.lock().unwrap_or_else(|p| p.into_inner()).sse_heartbeat_ms;
    let max_events = req
        .query_param("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0);
    let last_event_id = req
        .header("last-event-id")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let mut initial = vec![SseEvent {
        id: 0,
        event: "connected".to_string(),
        data: JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("version", JsonValue::str(APP_VERSION)),
            ("license", JsonValue::str(LICENSE_ID)),
            ("ts", JsonValue::uint(unix_ts_secs())),
        ]),
    }];
    if last_event_id > 0 {
        initial.extend(state.bus.replay_since(last_event_id));
    }
    HttpResponse::Sse {
        initial_events: initial,
        static_frame: None,
        bus: state.bus.clone(),
        heartbeat_ms,
        max_events,
    }
}

fn handle_mcp_sse(state: &AppState) -> HttpResponse {
    let heartbeat_ms = state.config.lock().unwrap_or_else(|p| p.into_inner()).sse_heartbeat_ms;
    HttpResponse::Sse {
        initial_events: Vec::new(),
        static_frame: Some("event: endpoint\ndata: /mcp\n\n".to_string()),
        bus: state.bus.clone(),
        heartbeat_ms,
        max_events: None,
    }
}

fn handle_eext_info() -> HttpResponse {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("plugin").join("gpurouter-lceda-plugin.eext"));
            candidates.push(dir.join("plugin").join("gpurouter-lceda-plugin-v2.4.1.eext"));
            candidates.push(dir.join("gpurouter-lceda-plugin.eext"));
        }
    }
    let found = candidates.into_iter().find(|p| p.is_file());
    match found {
        Some(p) => {
            let dir = p.parent().map(|d| d.display().to_string()).unwrap_or_default();
            let filename = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("gpurouter-lceda-plugin.eext")
                .to_string();
            HttpResponse::json(
                200,
                &JsonValue::from_pairs([
                    ("ok", JsonValue::Bool(true)),
                    ("exists", JsonValue::Bool(true)),
                    ("path", JsonValue::str(p.display().to_string())),
                    ("dir", JsonValue::str(dir)),
                    ("filename", JsonValue::str(filename)),
                ]),
            )
        }
        None => HttpResponse::json(
            200,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(false)),
                ("exists", JsonValue::Bool(false)),
                ("filename", JsonValue::str("gpurouter-lceda-plugin.eext")),
            ]),
        ),
    }
}

fn handle_plugin_heartbeat(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = std::str::from_utf8(&req.body)
        .ok()
        .and_then(|s| JsonValue::parse(s).ok())
        .unwrap_or_else(JsonValue::object);
    let cmds = state.bridge.heartbeat(&parsed);
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("commands", JsonValue::Array(cmds)),
        ]),
    )
}

fn handle_plugin_reply(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = std::str::from_utf8(&req.body)
        .ok()
        .and_then(|s| JsonValue::parse(s).ok())
        .unwrap_or_else(JsonValue::object);
    let req_id = parsed
        .get("req_id")
        .and_then(|r| r.as_str())
        .unwrap_or("")
        .to_string();
    if req_id.is_empty() {
        return HttpResponse::json(
            400,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(false)),
                ("message", JsonValue::str("missing req_id")),
            ]),
        );
    }
    let matched = state.bridge.complete(&req_id, parsed);
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("matched", JsonValue::Bool(matched)),
        ]),
    )
}

fn handle_plugin_log(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let _ = fs::create_dir_all(&state.jobs_dir);
    let log_file = state.jobs_dir.join("plugin_events.jsonl");
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_file) {
        if let Ok(text) = std::str::from_utf8(&req.body) {
            let line = text.trim();
            if !line.is_empty() {
                let _ = writeln!(f, "{line}");
            }
        }
    }
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([("ok", JsonValue::Bool(true)), ("written", JsonValue::Bool(true))]),
    )
}

fn handle_window_action(state: &AppState, action: &str) -> HttpResponse {
    let handler = state
        .window_handler
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    let Some(func) = handler else {
        return HttpResponse::json(
            503,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(false)),
                ("desktop_sidebar", JsonValue::Bool(false)),
                ("action", JsonValue::str(action)),
                ("message", JsonValue::str("desktop sidebar shell not running")),
            ]),
        );
    };
    let dispatched = func(action);
    HttpResponse::json(
        if dispatched { 200 } else { 503 },
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(dispatched)),
            ("desktop_sidebar", JsonValue::Bool(true)),
            ("action", JsonValue::str(action)),
        ]),
    )
}

fn handle_stop(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let job_id = std::str::from_utf8(&req.body)
        .ok()
        .and_then(|s| JsonValue::parse(s).ok())
        .and_then(|v| v.get("job_id").and_then(|r| r.as_str()).map(|s| s.to_string()))
        .or_else(|| state.active_job_id.lock().unwrap_or_else(|p| p.into_inner()).clone())
        .unwrap_or_default();
    if let Some(flag) = state
        .stop_flags
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&job_id)
    {
        flag.store(true, Ordering::Release);
    }
    state.bus.publish(
        "log",
        JsonValue::from_pairs([
            ("level", JsonValue::str("warn")),
            ("job_id", JsonValue::str(&job_id)),
            ("text", JsonValue::str("stop requested")),
            ("ts", JsonValue::uint(unix_ts_secs())),
        ]),
    );
    HttpResponse::json(
        200,
        &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("stop_requested", JsonValue::Bool(true)),
            ("job_id", JsonValue::str(job_id)),
        ]),
    )
}

fn handle_static_or_embedded(state: &AppState, path: &str) -> HttpResponse {
    let static_dir = state.config.lock().unwrap_or_else(|p| p.into_inner()).static_dir.clone();
    if let Some(root) = static_dir {
        let rel = match path {
            "/" | "/index.html" => "index.html",
            "/sidebar" => "sidebar.html",
            "/panel" => "panel.html",
            p => p.trim_start_matches('/'),
        };
        if let Some(safe) = resolve_safe_child(&root, rel) {
            if let Ok(bytes) = fs::read(&safe) {
                return HttpResponse::bytes(200, mime_for_path(&safe), bytes);
            }
        }
    }
    match path {
        "/" | "/index.html" | "/sidebar" | "/panel" => {
            HttpResponse::bytes(200, "text/html; charset=utf-8", EMBEDDED_SIDEBAR_HTML.to_vec())
        }
        _ => HttpResponse::json(
            404,
            &JsonValue::from_pairs([
                ("ok", JsonValue::Bool(false)),
                ("message", JsonValue::str(format!("unknown route: {path}"))),
            ]),
        ),
    }
}

fn resolve_safe_child(root: &Path, rel: &str) -> Option<PathBuf> {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return None;
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            _ => return None,
        }
    }
    let root_canon = fs::canonicalize(root).ok()?;
    let target_canon = fs::canonicalize(root.join(rel_path)).ok()?;
    if target_canon.starts_with(&root_canon) && target_canon.is_file() {
        Some(target_canon)
    } else {
        None
    }
}

fn mime_for_path(path: &Path) -> &'static str {
    match path.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn shapely_poly_area(pts: &[[f64; 2]]) -> f64 {
    let mut s = 0.0f64;
    for w in pts.windows(2) {
        s += w[0][0] * w[1][1] - w[1][0] * w[0][1];
    }
    if pts.len() >= 3 {
        let last = *pts.last().unwrap();
        s += last[0] * pts[0][1] - pts[0][0] * last[1];
    }
    (s * 0.5).abs()
}

fn doc_corridors(text: &str) -> Vec<gpurouter_core::GuideCorridor> {
    match gpurouter_core::parse_json(text) {
        Ok(gpurouter_core::Json::Obj(m)) => match m.get("corridors").and_then(gpurouter_core::Json::as_arr) {
            Some(arr) => arr.iter().map(gpurouter_core::GuideCorridor::from_json).collect(),
            None => Vec::new(),
        },
        _ => Vec::new(),
    }
}

fn handle_github_device_start(_state: &AppState, _req: &HttpRequest) -> HttpResponse {
    match github_auth::device_start() {
        Ok(dc) => HttpResponse::json(200, &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("device_code", JsonValue::str(dc.device_code)),
            ("user_code", JsonValue::str(dc.user_code)),
            ("verification_uri", JsonValue::str(dc.verification_uri)),
            ("expires_in", JsonValue::uint(dc.expires_in)),
            ("interval", JsonValue::uint(dc.interval)),
        ])),
        Err(e) => HttpResponse::json(502, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
    }
}

fn handle_github_device_poll(_state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = parse_json_body(&req.body).unwrap_or_else(|_| JsonValue::object());
    let Some(code) = parsed.get("device_code").and_then(|v| v.as_str()) else {
        return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("missing device_code"))]));
    };
    match github_auth::device_poll(code) {
        Ok(github_auth::DevicePollOutcome::Pending) => HttpResponse::json(200, &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)), ("state", JsonValue::str("pending")),
        ])),
        Ok(github_auth::DevicePollOutcome::Authorized { login, .. }) => HttpResponse::json(200, &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)), ("state", JsonValue::str("authorized")), ("login", JsonValue::str(login)),
        ])),
        Ok(github_auth::DevicePollOutcome::Error(e)) => HttpResponse::json(200, &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(false)), ("state", JsonValue::str("error")), ("message", JsonValue::str(e)),
        ])),
        Err(e) => HttpResponse::json(502, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
    }
}

fn handle_github_logout() -> HttpResponse {
    match github_auth::logout() {
        Ok(()) => HttpResponse::json(200, &JsonValue::from_pairs([("ok", JsonValue::Bool(true)), ("authenticated", JsonValue::Bool(false))])),
        Err(e) => HttpResponse::json(500, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
    }
}

fn handle_issue_pack(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = match parse_json_body(&req.body) {
        Ok(v) => v,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    let board_path = parsed.get("board").or_else(|| parsed.get("board_path")).and_then(|v| v.as_str()).map(PathBuf::from);
    let report_path = parsed.get("report").or_else(|| parsed.get("report_path")).and_then(|v| v.as_str()).map(PathBuf::from);
    let anonymize = parsed.get("anonymize").and_then(|v| v.as_bool()).unwrap_or(true);
    let out = parsed.get("output").or_else(|| parsed.get("out")).and_then(|v| v.as_str())
        .map(PathBuf::from)
        .unwrap_or_else(|| state.jobs_dir.join(format!("issue_pack_{}.zip", unix_ts_secs())));
    let mode = parsed.get("mode").and_then(|v| v.as_str()).unwrap_or("FullHumanlike");
    match issue_pack::pack_local_issue_zip(&out, board_path.as_deref(), report_path.as_deref(), anonymize, mode) {
        Ok(entries) => HttpResponse::json(200, &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("zip_path", JsonValue::str(out.display().to_string())),
            ("files", JsonValue::Array(entries.iter().map(|(n, _)| JsonValue::str(n)).collect())),
            ("authenticated", JsonValue::Bool(github_auth::load_token().is_some())),
        ])),
        Err(e) => HttpResponse::json(500, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
    }
}

fn handle_issue_submit(state: &AppState, req: &HttpRequest) -> HttpResponse {
    let parsed = match parse_json_body(&req.body) {
        Ok(v) => v,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    let board_path = parsed.get("board").or_else(|| parsed.get("board_path")).and_then(|v| v.as_str()).map(PathBuf::from);
    let report_path = parsed.get("report").or_else(|| parsed.get("report_path")).and_then(|v| v.as_str()).map(PathBuf::from);
    let title = parsed.get("title").and_then(|v| v.as_str()).unwrap_or("GPURouter diagnostic report");
    let mode = parsed.get("mode").and_then(|v| v.as_str()).unwrap_or("FullHumanlike");
    let tmp = state.jobs_dir.join(format!("issue_submit_{}.zip", unix_ts_secs()));
    let entries = match issue_pack::pack_local_issue_zip(&tmp, board_path.as_deref(), report_path.as_deref(), true, mode) {
        Ok(e) => e,
        Err(msg) => return HttpResponse::json(500, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    match issue_pack::submit_github_issue(title, mode, &entries) {
        Ok((issue_url, gist_url)) => HttpResponse::json(200, &JsonValue::from_pairs([
            ("ok", JsonValue::Bool(true)),
            ("issue_url", JsonValue::str(issue_url)),
            ("gist_url", JsonValue::str(gist_url)),
        ])),
        Err(msg) => HttpResponse::json(502, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    }
}

/// Decide whether HTTP `/api/route` should auto-enable 2L single-pour plane access.
pub fn should_auto_force_plane_access(
    explicit_flag: bool,
    ignore_pour_connectivity: bool,
    explicit_pour_payload: bool,
    mode: PipelineMode,
    has_board_pours: bool,
) -> bool {
    explicit_flag
        || (!ignore_pour_connectivity
            && (explicit_pour_payload
                || (mode == PipelineMode::LocalFillLocked && has_board_pours)))
}

fn handle_guide_preview(req: &HttpRequest) -> HttpResponse {
    let parsed = match parse_json_body(&req.body) {
        Ok(v) => v,
        Err(msg) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(msg))])),
    };
    let gv = match parsed.get("guides") {
        Some(v) => v,
        None => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str("missing guides"))])),
    };
    let text = match gv {
        JsonValue::String(s) => match std::fs::read_to_string(s) {
            Ok(t) => t,
            Err(e) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e.to_string()))])),
        },
        _ => gv.to_json_string(),
    };
    let mut doc = match GuideDocument::parse_str(&text) {
        Ok(d) => d,
        Err(e) => return HttpResponse::json(400, &JsonValue::from_pairs([("ok", JsonValue::Bool(false)), ("message", JsonValue::str(e))])),
    };
    if let Some(s) = parsed.get("guide_scope").and_then(|v| v.as_str()) {
        if let Some(sc) = gpurouter_core::GuideScope::parse(s) { doc.scope = sc; }
    }
    // Board-agnostic preview: return parsed corridors with strength/strength metadata,
    // and if the caller supplies `nets`, perform real `match_guided_nets`.
    let net_refs: Vec<GuideNetRef> = parsed.get("nets").and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| {
            let name = x.get("name")?.as_str()?.to_string();
            let pads = x.get("pads")?.as_array()?.iter().filter_map(|p| {
                let arr = p.as_array()?;
                Some((arr.first()?.as_f64()?, arr.get(1)?.as_f64()?, arr.get(2).and_then(|v| v.as_str()).unwrap_or("").to_string()))
            }).collect();
            Some(GuideNetRef { name, pads })
        }).collect()).unwrap_or_default();
    let matches = if net_refs.is_empty() { Vec::new() } else { match_guided_nets(&doc, &net_refs) };
    let corridors: Vec<JsonValue> = doc.corridors.iter().enumerate().map(|(i, c)| {
        let hits: Vec<JsonValue> = matches.iter().filter(|m| m.corridor_idx == i)
            .map(|m| JsonValue::from_pairs([
                ("net", JsonValue::str(&m.net)),
                ("score", JsonValue::Number(m.score)),
                ("lane_offset_mil", JsonValue::Number(m.lane_offset_mil)),
            ])).collect();
        JsonValue::from_pairs([
            ("id", JsonValue::str(&c.id)),
            ("source_refdes", JsonValue::str(&c.source_refdes)),
            ("net_filter", JsonValue::str(&c.net_filter)),
            ("strength", JsonValue::Number(c.strength)),
            ("release_radius_mm", JsonValue::Number(c.release_radius_mm)),
            ("matched_nets", JsonValue::Array(hits)),
        ])
    }).collect();
    HttpResponse::json(200, &JsonValue::from_pairs([
        ("ok", JsonValue::Bool(true)),
        ("version", JsonValue::str(&doc.version)),
        ("scope", JsonValue::str(doc.scope.as_str())),
        ("corridors", JsonValue::Array(corridors)),
        ("matched_net_count", JsonValue::uint(matches.len() as u64)),
    ]))
}
