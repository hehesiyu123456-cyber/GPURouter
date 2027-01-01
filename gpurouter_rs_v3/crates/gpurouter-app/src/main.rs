// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Unified single-binary entrypoint for `gpurouter.exe`.
//!
//! Uses the console subsystem deliberately so `--version`, `--self-test`,
//! `--server-only`, and `--mcp` stdio JSON-RPC pipes work reliably in any
//! terminal or AI client without detached-handle issues.

use std::env;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use gpurouter_app::board_adapter::{load_board_from_path, write_routed_ses};
use gpurouter_app::json::JsonValue;
use gpurouter_app::license_guard::LICENSE_NOTICE;
use gpurouter_app::github_auth;
use gpurouter_app::issue_pack;
use gpurouter_app::mcp::serve_stdio;
use gpurouter_core::{match_guided_nets, preview_json, GuideDocument, GuideNetRef};
use gpurouter_engine::GuideBridgeConfig;
use gpurouter_app::{default_config_path, AppServer, AppState, RuntimeConfig, APP_VERSION, DEFAULT_PORT};
use gpurouter_cuda::{classify_cuda_error, preflight_cuda_environment, Nvml};
use gpurouter_engine::{run_pipeline, EngineError, PipelineConfig, PipelineMode, VecObserver};
use gpurouter_webview::app::{post_host_window_command, run_gui, run_headless_self_test, HostConfig};
use gpurouter_webview::win32_ffi::{show_message_box, MB_ICONWARNING, MB_OK, MB_TOPMOST};

struct RouteCliArgs {
    input: PathBuf,
    output: PathBuf,
    mode: PipelineMode,
    mode_label: &'static str,
    vram_limit_gb: u32,
    pitch_mil: Option<f64>,
    json_report: Option<PathBuf>,
    guides: Option<PathBuf>,
    guide_scope: Option<String>,
    selected_nets: Vec<String>,
    guide_preview: bool,
    force_plane_access: bool,
    directional_v24: bool,
}

enum RunMode {
    Doctor(DoctorArgs),
    Auth(AuthArgs),
    Gui,
    ServerOnly,
    McpStdio,
    Version,
    Help,
    SelfTest,
    Route(RouteCliArgs),
}

struct DoctorArgs {
    pack_issue: bool,
    board: Option<PathBuf>,
    report: Option<PathBuf>,
    anonymize: bool,
    output: Option<PathBuf>,
    submit: bool,
    title: String,
}

struct AuthArgs {
    action: String,
}

fn parse_cli_mode(raw: &str) -> Option<(PipelineMode, &'static str)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "humanlike" | "fullhumanlike" | "full_humanlike" => {
            Some((PipelineMode::FullHumanlike, "FullHumanlike"))
        }
        "quick" | "quickprobe" | "quick_probe" | "probe" => {
            Some((PipelineMode::QuickProbe, "QuickProbe"))
        }
        "draft" | "fastdraft" | "fast_draft" | "reference" => {
            Some((PipelineMode::FastDraft, "FastDraft"))
        }
        "local_fill" | "localfilllocked" | "local_fill_locked" => {
            Some((PipelineMode::LocalFillLocked, "LocalFillLocked"))
        }
        _ => None,
    }
}

fn main() -> ExitCode {
    let mut mode = RunMode::Gui;
    let mut port: u16 = DEFAULT_PORT;
    let mut config_path: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "route" => {
                let Some(input_str) = args.next() else {
                    eprintln!("error: route requires <input.dsn|input.json>");
                    return ExitCode::from(2);
                };
                let mut output: Option<PathBuf> = None;
                let mut pmode = PipelineMode::FullHumanlike;
                let mut pmode_label: &'static str = "FullHumanlike";
                let mut vram_limit_gb: u32 = 6;
                let mut pitch_mil: Option<f64> = None;
                let mut json_report: Option<PathBuf> = None;
                let mut guides: Option<PathBuf> = None;
                let mut guide_scope: Option<String> = None;
                let mut selected_nets: Vec<String> = Vec::new();
                let mut guide_preview = false;
                let mut force_plane_access = false;
                let mut directional_v24 = false;

                while let Some(flag) = args.next() {
                    match flag.as_str() {
                        "-o" | "--output" => {
                            let Some(v) = args.next() else {
                                eprintln!("error: {flag} requires a path");
                                return ExitCode::from(2);
                            };
                            output = Some(PathBuf::from(v));
                        }
                        "--mode" | "--preset" => {
                            let Some(v) = args.next() else {
                                eprintln!("error: {flag} requires a value");
                                return ExitCode::from(2);
                            };
                            match parse_cli_mode(&v) {
                                Some((m, l)) => {
                                    pmode = m;
                                    pmode_label = l;
                                }
                                None => {
                                    eprintln!("error: unknown --mode '{v}' (expected humanlike|quick|draft|local_fill)");
                                    return ExitCode::from(2);
                                }
                            }
                        }
                        "--vram-limit-gb" => {
                            let Some(v) = args.next() else {
                                eprintln!("error: --vram-limit-gb requires an integer 1..=124");
                                return ExitCode::from(2);
                            };
                            match v.parse::<u32>() {
                                Ok(n) => vram_limit_gb = n.clamp(1, 124),
                                Err(_) => {
                                    eprintln!("error: invalid --vram-limit-gb '{v}'");
                                    return ExitCode::from(2);
                                }
                            }
                        }
                        "--pitch" => {
                            let Some(v) = args.next() else {
                                eprintln!("error: --pitch requires a positive float (mil)");
                                return ExitCode::from(2);
                            };
                            match v.parse::<f64>() {
                                Ok(n) if n >= 1.0 && n.is_finite() => pitch_mil = Some(n),
                                _ => {
                                    eprintln!("error: invalid --pitch '{v}'");
                                    return ExitCode::from(2);
                                }
                            }
                        }
                        "--json-report" => {
                            let Some(v) = args.next() else {
                                eprintln!("error: --json-report requires a path");
                                return ExitCode::from(2);
                            };
                            json_report = Some(PathBuf::from(v));
                        }
                        "--guides" => {
                            let Some(v) = args.next() else {
                                eprintln!("error: --guides requires a path");
                                return ExitCode::from(2);
                            };
                            guides = Some(PathBuf::from(v));
                        }
                        "--guide-scope" => {
                            let Some(v) = args.next() else {
                                eprintln!("error: --guide-scope requires all|guided_only");
                                return ExitCode::from(2);
                            };
                            if gpurouter_core::GuideScope::parse(&v).is_none() {
                                eprintln!("error: invalid --guide-scope '{v}' (expected all|guided_only)");
                                return ExitCode::from(2);
                            }
                            guide_scope = Some(v);
                        }
                        "--selected-nets" => {
                            let Some(v) = args.next() else {
                                eprintln!("error: --selected-nets requires comma-separated net names");
                                return ExitCode::from(2);
                            };
                            selected_nets = v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                        }
                        "--guide-preview" => guide_preview = true,
                        "--force-plane-access" => force_plane_access = true,
                        "--directional-v24" => directional_v24 = true,
                        other => {
                            eprintln!("error: unknown route option '{other}'");
                            return ExitCode::from(2);
                        }
                    }
                }
                let Some(out_path) = output else {
                    eprintln!("error: route requires -o <output.ses>");
                    return ExitCode::from(2);
                };
                mode = RunMode::Route(RouteCliArgs {
                    input: PathBuf::from(input_str),
                    output: out_path,
                    mode: pmode,
                    mode_label: pmode_label,
                    vram_limit_gb,
                    pitch_mil,
                    json_report,
                    guides,
                    guide_scope,
                    selected_nets,
                    guide_preview,
                    force_plane_access,
                    directional_v24,
                });
                break;
            }
            "doctor" => {
                let mut d = DoctorArgs {
                    pack_issue: false, board: None, report: None, anonymize: true,
                    output: None, submit: false, title: "GPURouter diagnostic report".to_string(),
                };
                while let Some(flag) = args.next() {
                    match flag.as_str() {
                        "--pack-issue" => d.pack_issue = true,
                        "--board" => d.board = args.next().map(PathBuf::from),
                        "--report" => d.report = args.next().map(PathBuf::from),
                        "--anonymize" => d.anonymize = true,
                        "--no-anonymize" => d.anonymize = false,
                        "-o" | "--output" => d.output = args.next().map(PathBuf::from),
                        "--submit" => d.submit = true,
                        "--title" => d.title = args.next().unwrap_or_default(),
                        other => { eprintln!("error: unknown doctor option '{other}'"); return ExitCode::from(2); }
                    }
                }
                if !d.pack_issue {
                    eprintln!("error: doctor requires --pack-issue");
                    return ExitCode::from(2);
                }
                mode = RunMode::Doctor(d);
                break;
            }
            "auth" => {
                let action = args.next().unwrap_or_else(|| "status".to_string());
                mode = RunMode::Auth(AuthArgs { action });
                break;
            }
            "--server-only" => mode = RunMode::ServerOnly,
            "--mcp" => mode = RunMode::McpStdio,
            "--version" | "-V" => mode = RunMode::Version,
            "--help" | "-h" => mode = RunMode::Help,
            "--self-test" => mode = RunMode::SelfTest,
            "--port" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --port requires a value");
                    return ExitCode::from(2);
                };
                match val.parse::<u16>() {
                    Ok(p) => port = p,
                    Err(_) => {
                        eprintln!("error: invalid --port '{val}'");
                        return ExitCode::from(2);
                    }
                }
            }
            "--config" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --config requires a value");
                    return ExitCode::from(2);
                };
                config_path = Some(PathBuf::from(val));
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                return ExitCode::from(2);
            }
        }
    }

    match mode {
        RunMode::Version => {
            println!("GPURouter v{APP_VERSION}");
            ExitCode::SUCCESS
        }
        RunMode::Help => {
            println!(
                "GPURouter v{APP_VERSION} ({LICENSE_NOTICE})\n\
                 Usage:\n\
                   gpurouter.exe                        Start 127.0.0.1:{DEFAULT_PORT} server + WebView2 sidebar\n\
                   gpurouter.exe route <in.dsn|in.json> -o <out.ses> [--mode humanlike|quick|draft|local_fill] [--vram-limit-gb 6] [--pitch MIL] [--json-report FILE] [--guides FILE] [--guide-scope all|guided_only] [--selected-nets a,b] [--guide-preview]\n\
                   gpurouter.exe doctor --pack-issue [--board PATH] [--report PATH] [--anonymize] [-o ZIP] [--submit]\n\
                   gpurouter.exe auth status|login|logout\n\
                   gpurouter.exe --server-only [--port P] [--config FILE]\n\
                   gpurouter.exe --mcp                  Stdio JSON-RPC 2.0 MCP server\n\
                   gpurouter.exe --self-test            Full-stack headless self-test\n\
                   gpurouter.exe --version              Print version"
            );
            ExitCode::SUCCESS
        }
        RunMode::Route(rargs) => run_cli_route(rargs),
        RunMode::Doctor(dargs) => run_cli_doctor(dargs),
        RunMode::Auth(aargs) => run_cli_auth(aargs),
        RunMode::McpStdio => {
            let cfg_file = config_path.unwrap_or_else(default_config_path);
            let cfg = RuntimeConfig::load_from(&cfg_file).unwrap_or_default();
            let state = AppState::new(cfg);
            match serve_stdio(|| state.mcp_context()) {
                Ok(code) => ExitCode::from(code as u8),
                Err(e) => {
                    eprintln!("mcp stdio error: {e}");
                    ExitCode::from(1)
                }
            }
        }
        RunMode::ServerOnly => {
            let cfg_file = config_path.unwrap_or_else(default_config_path);
            let mut cfg = RuntimeConfig::load_from(&cfg_file).unwrap_or_default();
            cfg.port = port;
            cfg.config_path = Some(cfg_file);
            cfg.desktop_sidebar = false;
            let server = match AppServer::start(cfg) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("failed to start server: {e}");
                    return ExitCode::from(1);
                }
            };
            println!(
                "GPURouter v{APP_VERSION} listening on {} ({LICENSE_NOTICE})",
                server.url()
            );
            let _ = std::io::stdout().flush();
            loop {
                thread::sleep(Duration::from_secs(3600));
            }
        }
        RunMode::SelfTest => {
            let ok = run_full_self_test();
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        RunMode::Gui => {
            if let Err(diag) = preflight_cuda_environment() {
                eprintln!("[CUDA-PREFLIGHT:{}] {}", diag.kind.code_label(), diag.message_zh);
                let _ = show_message_box(
                    std::ptr::null_mut(),
                    &diag.title_zh,
                    &diag.message_zh,
                    MB_OK | MB_ICONWARNING | MB_TOPMOST,
                );
            }
            let cfg_file = config_path.unwrap_or_else(default_config_path);
            let mut cfg = RuntimeConfig::load_from(&cfg_file).unwrap_or_default();
            cfg.port = port;
            cfg.config_path = Some(cfg_file);
            cfg.desktop_sidebar = true;
            let mut server = match AppServer::start(cfg) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("failed to start loopback server: {e}");
                    return ExitCode::from(1);
                }
            };
            server.state().set_window_handler(std::sync::Arc::new(post_host_window_command));
            let host_cfg = HostConfig {
                url: format!("{}/", server.url()),
                user_data_dir: None,
                initial_topmost: true,
            };
            let gui_res = run_gui(host_cfg);
            server.stop();
            match gui_res {
                Ok(code) => ExitCode::from(code as u8),
                Err(e) => {
                    eprintln!("gui error: {e}");
                    ExitCode::from(1)
                }
            }
        }
    }
}

fn raw_http(addr: std::net::SocketAddr, req: &str) -> Result<(u16, String), String> {
    let mut s = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    s.set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| e.to_string())?;
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    s.flush().map_err(|e| e.to_string())?;
    let mut raw = String::new();
    s.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let status = head
        .lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((status, body.to_string()))
}

fn run_full_self_test() -> bool {
    // 1. WebView2 + Win32 sidebar host headless checks.
    let wv = run_headless_self_test(None);
    for line in &wv.lines {
        println!("{line}");
    }
    let mut failed = wv.failed;
    let mut check = |name: &str, ok: bool, detail: String| {
        if ok {
            println!("[PASS] {name}: {detail}");
        } else {
            failed += 1;
            println!("[FAIL] {name}: {detail}");
        }
    };

    // 2. Ephemeral HTTP+SSE+MCP+RTX3070 end-to-end checks.
    let dir = env::temp_dir().join(format!("gpurouter_v3_selftest_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = RuntimeConfig {
        port: 0,
        vram_limit_gb: 6,
        config_path: Some(dir.join("配置.json")),
        sse_heartbeat_ms: 500,
        ..RuntimeConfig::default()
    };
    let mut server = match AppServer::start(cfg) {
        Ok(s) => s,
        Err(e) => {
            check("app_server_start", false, e.to_string());
            return false;
        }
    };
    let addr = server.addr();

    // Embedded UI + LOGO
    let ui_ok = raw_http(
        addr,
        &format!("GET / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n", addr.port()),
    )
    .map(|(st, b)| st == 200 && b.contains("FullHumanlike") && b.contains("logo-mark.svg"))
    .unwrap_or(false);
    check("embedded_sidebar_ui", ui_ok, "GET / serves sidebar HTML + LOGO".to_string());

    // Live NVML + Win32 telemetry
    let (tel_ok, tel_detail) = raw_http(
        addr,
        &format!("GET /api/telemetry HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n", addr.port()),
    )
    .ok()
    .and_then(|(st, b)| {
        let j = JsonValue::parse(&b).ok()?;
        let t = j.get("telemetry")?;
        let gpu = t.get("gpu")?;
        let avail = gpu.get("available")?.as_bool()?;
        let name = gpu.get("device_name")?.as_str()?.to_string();
        let total = t.get("vram")?.get("total_mb")?.as_f64()?;
        Some((st == 200 && avail && total > 0.0, format!("gpu={name} vram_total_mb={total:.1}")))
    })
    .unwrap_or((false, "telemetry request failed".to_string()));
    check("live_nvml_telemetry", tel_ok, tel_detail);

    // MITNC-1.0 403 / -32003 block
    let blocked_http = raw_http(
        addr,
        &format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUser-Agent: Claude-Code/1.0\r\nConnection: close\r\n\r\n", addr.port()),
    )
    .map(|(st, _)| st == 403)
    .unwrap_or(false);
    let init_claude = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"Claude Desktop","version":"1.0"}}}"#;
    let blocked_mcp = raw_http(
        addr,
        &format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            addr.port(),
            init_claude.len(),
            init_claude
        ),
    )
    .map(|(st, b)| st == 403 && b.contains("-32003"))
    .unwrap_or(false);
    check("mitnc_hard_block", blocked_http && blocked_mcp, format!("http403={blocked_http} mcp_403_32003={blocked_mcp}"));

    // Real RTX 3070 FullHumanlike routing job via POST /api/route
    let route_body = r#"{"mode":"FullHumanlike","board_id":"selftest_demo","vram_limit_gb":6}"#;
    let job_id = raw_http(
        addr,
        &format!(
            "POST /api/route HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            addr.port(),
            route_body.len(),
            route_body
        ),
    )
    .ok()
    .and_then(|(st, b)| {
        if st != 200 {
            return None;
        }
        JsonValue::parse(&b)
            .ok()?
            .get("job_id")?
            .as_str()
            .map(|s| s.to_string())
    });

    let (route_ok, route_detail) = match job_id {
        Some(jid) => {
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut out = (false, "timeout".to_string());
            while Instant::now() < deadline {
                if let Ok((200, b)) = raw_http(
                    addr,
                    &format!("GET /api/status?job_id={jid} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n", addr.port()),
                ) {
                    if let Ok(j) = JsonValue::parse(&b) {
                        let st = j.get("state").and_then(|v| v.as_str()).unwrap_or("");
                        if st == "done" {
                            let passed = j.get("drc").and_then(|d| d.get("passed")).and_then(|v| v.as_bool()).unwrap_or(false);
                            let nets = j.get("completed_nets").and_then(|v| v.as_i64_exact()).unwrap_or(0);
                            let total = j.get("total_nets").and_then(|v| v.as_i64_exact()).unwrap_or(0);
                            let before = j.get("vram_free_before_bytes").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            let after = j.get("vram_free_after_bytes").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            let delta_mib = (before - after) / (1024.0 * 1024.0);
                            out = (
                                passed && nets == total,
                                format!("nets={nets}/{total} drc_clean={passed} vram_delta_mib={delta_mib:.2}"),
                            );
                            break;
                        } else if st == "error" {
                            out = (false, format!("error={}", j.get("error").and_then(|v| v.as_str()).unwrap_or("unknown")));
                            break;
                        }
                    }
                }
                thread::sleep(Duration::from_millis(50));
            }
            out
        }
        None => (false, "POST /api/route failed".to_string()),
    };
    check("rtx3070_full_humanlike_route", route_ok, route_detail);

    server.stop();
    let _ = std::fs::remove_dir_all(&dir);
    println!("SELF_TEST_SUMMARY: failed={failed}");
    failed == 0
}

fn run_cli_route(args: RouteCliArgs) -> ExitCode {
    let loaded = match load_board_from_path(&args.input, args.vram_limit_gb, args.mode, args.pitch_mil) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error loading board '{}': {e}", args.input.display());
            return ExitCode::from(1);
        }
    };

    // Optional guide document / selected nets / guide preview.
    let mut guide_bridge: Option<GuideBridgeConfig> = None;
    if args.guides.is_some() || !args.selected_nets.is_empty() || args.guide_scope.is_some() {
        let mut doc = if let Some(ref path) = args.guides {
            match GuideDocument::load_file(path) {
                Ok(d) => d,
                Err(e) => { eprintln!("error loading guides: {e}"); return ExitCode::from(1); }
            }
        } else {
            GuideDocument::default()
        };
        if let Some(ref scope) = args.guide_scope {
            if let Some(sc) = gpurouter_core::GuideScope::parse(scope) {
                doc.scope = sc;
            }
        }
        if !args.selected_nets.is_empty() {
            doc.selected_nets = args.selected_nets.clone();
        }
        // Use board pad refdes as source_refdes for guide matching.
        let net_refs_with_refdes: Vec<GuideNetRef> = loaded.engine.nets.iter().map(|n| {
            let pads = n.pad_ids.iter().filter_map(|pid| {
                let p = loaded.engine.pads.iter().find(|x| x.id == *pid)?;
                let comp_idx = p.component_id;
                let refdes = loaded.core.pads.iter().find(|cp| format!("P{}", cp.pad_id) == *pid)
                    .map(|cp| cp.component.clone())
                    .unwrap_or_else(|| format!("COMP_{comp_idx:03}"));
                Some((p.x, p.y, refdes))
            }).collect();
            GuideNetRef { name: n.name.clone(), pads }
        }).collect();
        let matches = match_guided_nets(&doc, &net_refs_with_refdes);
        if args.guide_preview {
            print!("{}", preview_json(&doc, &matches));
            if args.guides.is_none() && args.selected_nets.is_empty() {
                return ExitCode::SUCCESS;
            }
        }
        let corridors = doc.corridors.clone();
        guide_bridge = Some(GuideBridgeConfig {
            document: doc,
            corridors,
            matches,
            nets: net_refs_with_refdes,
        });
    }

    let mut pcfg = PipelineConfig::for_mode(args.mode);
    pcfg.route_cfg.pitch_mil = loaded.pitch_mil;
    pcfg.route_cfg.vram_limit_gb = args.vram_limit_gb;
    pcfg.guide_bridge = guide_bridge;
    pcfg.route_cfg.force_plane_access = args.force_plane_access;
    if args.directional_v24 {
        pcfg.route_cfg.kernel_mode = gpurouter_engine::WavefrontKernelMode::DirectionalV24;
    }

    let mut obs = VecObserver::default();
    let res = match run_pipeline(&loaded.engine, &pcfg, &mut obs) {
        Ok(r) => r,
        Err(EngineError::Cuda(ce)) => {
            let drv = Nvml::query_installed_driver_version();
            let diag = classify_cuda_error(&ce, drv.as_deref());
            eprintln!("[CUDA-ERROR:{}] {}", diag.kind.code_label(), diag.message_zh);
            return ExitCode::from(diag.kind.exit_code());
        }
        Err(e) => {
            eprintln!("routing error: {e}");
            return ExitCode::from(1);
        }
    };

    let ses_stats = match write_routed_ses(&args.output, &loaded.core, &res.route, true) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error writing SES '{}': {e}", args.output.display());
            return ExitCode::from(1);
        }
    };

    let completion_pct = if res.route.total_nets == 0 {
        100.0
    } else {
        100.0 * (res.route.completed_nets as f64) / (res.route.total_nets as f64)
    };
    let vram_delta_mib =
        (res.route.vram_free_before_bytes as f64 - res.route.vram_free_after_bytes as f64)
            / (1024.0 * 1024.0);

    let guide_metrics = res.guide_fitness.as_ref().map(|gf| JsonValue::from_pairs([
        ("matched_nets", JsonValue::uint(gf.matched_nets as u64)),
        ("guided_nets", JsonValue::Array(gf.guided_nets.iter().map(|n| JsonValue::str(n)).collect())),
        ("corridor_ratio_pct", JsonValue::Number(gf.corridor_ratio)),
        ("auto_forked_nets", JsonValue::uint(gf.auto_forked_nets as u64)),
    ])).unwrap_or(JsonValue::Null);
    let report = JsonValue::from_pairs([
        ("ok", JsonValue::Bool(true)),
        ("guide", guide_metrics),
        ("input", JsonValue::str(args.input.display().to_string())),
        ("output", JsonValue::str(args.output.display().to_string())),
        ("board_name", JsonValue::str(&loaded.core.name)),
        ("mode", JsonValue::str(args.mode_label)),
        ("layers", JsonValue::uint(loaded.core.num_layers() as u64)),
        ("pitch_mil", JsonValue::Number(loaded.pitch_mil)),
        ("pads", JsonValue::uint(loaded.core.pads.len() as u64)),
        ("keepouts", JsonValue::uint(loaded.core.keepouts.len() as u64)),
        ("completed_nets", JsonValue::uint(res.route.completed_nets as u64)),
        ("total_nets", JsonValue::uint(res.route.total_nets as u64)),
        ("completion_pct", JsonValue::Number(completion_pct)),
        ("conflicts_remaining", JsonValue::uint(res.route.conflicts_remaining as u64)),
        ("pf_iters", JsonValue::uint(res.route.pf_iters_run as u64)),
        ("tracks", JsonValue::uint(res.route.tracks.len() as u64)),
        ("vias", JsonValue::uint(res.route.vias.len() as u64)),
        ("ses_wires", JsonValue::uint(ses_stats.wires as u64)),
        ("ses_vias", JsonValue::uint(ses_stats.vias as u64)),
        ("ses_bytes", JsonValue::uint(ses_stats.bytes as u64)),
        ("gpu_device_name", JsonValue::str(&res.route.gpu_device_name)),
        ("wf_launches", JsonValue::uint(res.route.gpu_wavefront_launches)),
        ("fd_launches", JsonValue::uint(res.route.gpu_demand_kernel_launches)),
        ("vram_limit_gb", JsonValue::uint(args.vram_limit_gb as u64)),
        ("vram_peak_tracked_bytes", JsonValue::uint(res.route.vram_peak_tracked_bytes)),
        ("vram_free_before_bytes", JsonValue::uint(res.route.vram_free_before_bytes)),
        ("vram_free_after_bytes", JsonValue::uint(res.route.vram_free_after_bytes)),
        ("vram_delta_mib", JsonValue::Number(vram_delta_mib)),
        ("elapsed_ms", JsonValue::Number(res.route.elapsed_ms)),
        ("deterministic_sha256", JsonValue::str(&res.route.deterministic_sha256)),
        (
            "plane_access",
            JsonValue::from_pairs([
                ("active", JsonValue::Bool(res.route.plane_access.active)),
                ("plane_nets_count", JsonValue::uint(res.route.plane_access.plane_nets.len() as u64)),
                ("pads_already_on_plane", JsonValue::uint(res.route.plane_access.pads_already_on_plane as u64)),
                ("plane_vias_added", JsonValue::uint(res.route.plane_access.plane_vias_added as u64)),
                ("plane_via_dedup", JsonValue::uint(res.route.plane_access.plane_via_dedup as u64)),
                ("fanout_stubs_added", JsonValue::uint(res.route.plane_access.fanout_stubs_added as u64)),
                ("pads_on_pour_surface", JsonValue::uint(res.route.plane_access.pads_on_pour_surface as u64)),
                ("pads_without_plane_access", JsonValue::uint(res.route.plane_access.pads_without_plane_access as u64)),
                ("plane_connected_pads", JsonValue::uint(res.route.plane_access.plane_connected_pads as u64)),
            ]),
        ),
        (
            "connectivity",
            JsonValue::from_pairs([
                ("total_tasks", JsonValue::uint(res.route.connectivity.total_tasks as u64)),
                ("routed_tasks", JsonValue::uint(res.route.connectivity.routed_tasks as u64)),
                ("plane_exempt_tasks", JsonValue::uint(res.route.connectivity.plane_exempt_tasks as u64)),
                ("task_completion_pct", JsonValue::Number(res.route.connectivity.task_completion_pct)),
                ("signal_pins_total", JsonValue::uint(res.route.connectivity.signal_pins_total as u64)),
                ("signal_pins_connected", JsonValue::uint(res.route.connectivity.signal_pins_connected as u64)),
                ("signal_pin_connectivity_pct", JsonValue::Number(res.route.connectivity.signal_pin_connectivity_pct)),
                ("plane_pins_total", JsonValue::uint(res.route.connectivity.plane_pins_total as u64)),
                ("plane_pin_pending_count", JsonValue::uint(res.route.connectivity.plane_pin_pending_count as u64)),
            ]),
        ),
        (
            "drc",
            JsonValue::from_pairs([
                ("passed", JsonValue::Bool(res.drc.is_clean())),
                ("clearance", JsonValue::uint(res.drc.clearance_violations as u64)),
                ("edge", JsonValue::uint(res.drc.edge_violations as u64)),
                ("dangling", JsonValue::uint(res.drc.dangling_count as u64)),
                ("unconnected", JsonValue::uint(res.drc.unconnected_count as u64)),
                ("elapsed_ms", JsonValue::Number(res.drc.total_drc_ms)),
            ]),
        ),
    ]);

    if let Some(jpath) = &args.json_report {
        if let Some(parent) = jpath.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        if let Err(e) = std::fs::write(jpath, report.to_json_pretty() + "\n") {
            eprintln!("error writing JSON report '{}': {e}", jpath.display());
            return ExitCode::from(1);
        }
    }

    println!(
        "[ROUTE] board={} mode={} L={} pitch={:.1}mil nets={}/{} ({:.1}%) task={:.2}% sig_pin={:.2}% plane_pend={} tracks={} vias={} ses_bytes={} rust_drc={}/{}/{}/{} elapsed_ms={:.1} vram_peak={:.2}MiB vram_delta={:.2}MiB sha256={}",
        loaded.core.name,
        args.mode_label,
        loaded.core.num_layers(),
        loaded.pitch_mil,
        res.route.completed_nets,
        res.route.total_nets,
        completion_pct,
        res.route.connectivity.task_completion_pct,
        res.route.connectivity.signal_pin_connectivity_pct,
        res.route.connectivity.plane_pin_pending_count,
        res.route.tracks.len(),
        res.route.vias.len(),
        ses_stats.bytes,
        res.drc.clearance_violations,
        res.drc.edge_violations,
        res.drc.dangling_count,
        res.drc.unconnected_count,
        res.route.elapsed_ms,
        res.route.vram_peak_tracked_bytes as f64 / (1024.0 * 1024.0),
        vram_delta_mib,
        &res.route.deterministic_sha256[..16],
    );
    ExitCode::SUCCESS
}

fn run_cli_doctor(args: DoctorArgs) -> ExitCode {
    let out = args.output.unwrap_or_else(|| {
        gpurouter_app::routes::default_jobs_dir().join(format!("issue_pack_{}.zip", std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)))
    });
    let entries = match issue_pack::pack_local_issue_zip(
        &out, args.board.as_deref(), args.report.as_deref(), args.anonymize, "doctor",
    ) {
        Ok(e) => e,
        Err(e) => { eprintln!("doctor pack error: {e}"); return ExitCode::from(1); }
    };
    println!("[DOCTOR] pack={} files={}", out.display(), entries.len());
    for (name, data) in &entries {
        println!("  - {name} ({} bytes)", data.len());
    }
    if args.submit {
        match issue_pack::submit_github_issue(&args.title, "doctor", &entries) {
            Ok((issue_url, gist_url)) => {
                println!("[DOCTOR] issue_url={issue_url} gist_url={gist_url}");
                ExitCode::SUCCESS
            }
            Err(e) => { eprintln!("doctor submit error: {e}"); ExitCode::from(1) }
        }
    } else {
        ExitCode::SUCCESS
    }
}

fn run_cli_auth(args: AuthArgs) -> ExitCode {
    match args.action.to_ascii_lowercase().as_str() {
        "status" => {
            let j = github_auth::status_json();
            println!("{}", j.to_json_pretty());
            ExitCode::SUCCESS
        }
        "login" => match github_auth::device_start() {
            Ok(dc) => {
                println!("[AUTH] open {} and enter code {}", dc.verification_uri, dc.user_code);
                println!("[AUTH] device_code={} interval={}s expires_in={}s", dc.device_code, dc.interval, dc.expires_in);
                let interval = dc.interval.max(3);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(dc.expires_in);
                while std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_secs(interval));
                    match github_auth::device_poll(&dc.device_code) {
                        Ok(github_auth::DevicePollOutcome::Pending) => println!("[AUTH] pending..."),
                        Ok(github_auth::DevicePollOutcome::Authorized { login, .. }) => {
                            println!("[AUTH] authorized login={login}");
                            return ExitCode::SUCCESS;
                        }
                        Ok(github_auth::DevicePollOutcome::Error(e)) => {
                            eprintln!("[AUTH] error: {e}");
                            return ExitCode::from(1);
                        }
                        Err(e) => { eprintln!("[AUTH] error: {e}"); return ExitCode::from(1); }
                    }
                }
                eprintln!("[AUTH] timed out");
                ExitCode::from(1)
            }
            Err(e) => { eprintln!("[AUTH] device flow start failed: {e}"); ExitCode::from(1) }
        },
        "logout" => match github_auth::logout() {
            Ok(()) => { println!("[AUTH] logged out"); ExitCode::SUCCESS }
            Err(e) => { eprintln!("[AUTH] logout failed: {e}"); ExitCode::from(1) }
        },
        other => { eprintln!("error: unknown auth action '{other}' (expected status|login|logout)"); ExitCode::from(2) }
    }
}
