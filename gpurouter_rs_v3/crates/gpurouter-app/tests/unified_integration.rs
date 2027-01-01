// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Full-stack loopback integration tests for unified `gpurouter-app` (RTX 3070).

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::thread;
use std::time::{Duration, Instant};

use gpurouter_app::json::JsonValue;
use gpurouter_app::{AppServer, RuntimeConfig};

fn send_raw(addr: std::net::SocketAddr, req: &str) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").expect("HTTP head/body");
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .unwrap();
    (status, head.to_string(), body.to_string())
}

fn http_get(addr: std::net::SocketAddr, path: &str, extra: &str) -> (u16, String, String) {
    send_raw(
        addr,
        &format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{extra}Connection: close\r\n\r\n",
            addr.port()
        ),
    )
}

fn http_post(
    addr: std::net::SocketAddr,
    path: &str,
    body: &str,
    extra: &str,
) -> (u16, String, String) {
    send_raw(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n{body}",
            addr.port(),
            body.len()
        ),
    )
}

#[test]
fn unified_server_end_to_end_rtx3070_sse_mcp_settings() {
    let dir = std::env::temp_dir().join(format!("gpurouter_v3_int_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let cfg_path = dir.join("配置.json");
    let mut server = AppServer::start(RuntimeConfig {
        port: 0,
        vram_limit_gb: 6,
        config_path: Some(cfg_path.clone()),
        sse_heartbeat_ms: 500,
        ..RuntimeConfig::default()
    })
    .expect("start AppServer");
    let addr = server.addr();

    // 1. Embedded sidebar HTML + official LOGO SVG.
    let (st_ui, _, body_ui) = http_get(addr, "/", "");
    assert_eq!(st_ui, 200);
    assert!(body_ui.contains("FullHumanlike"));
    assert!(body_ui.contains("QuickProbe"));
    assert!(body_ui.contains("LocalFillLocked"));
    assert!(body_ui.contains("FastDraft"));
    assert!(body_ui.contains("logo-mark.svg"));

    let (st_svg, h_svg, body_svg) = http_get(addr, "/assets/logo-mark.svg", "");
    assert_eq!(st_svg, 200);
    assert!(h_svg.to_ascii_lowercase().contains("image/svg+xml"));
    assert!(body_svg.contains("<svg"));

    // 2. Real NVML + Win32 telemetry.
    let (st_tel, _, body_tel) = http_get(addr, "/api/telemetry", "");
    assert_eq!(st_tel, 200);
    let j_tel = JsonValue::parse(&body_tel).unwrap();
    let gpu = j_tel.get("telemetry").unwrap().get("gpu").unwrap();
    assert_eq!(gpu.get("available").and_then(|v| v.as_bool()), Some(true));
    assert!(
        j_tel
            .get("telemetry")
            .unwrap()
            .get("vram")
            .unwrap()
            .get("total_mb")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            > 0.0
    );

    // 3. Settings 1..=124 bounds + Chinese-path persistence.
    let (st_ok, _, _) = http_post(addr, "/api/settings", r#"{"vram_limit_gb":12}"#, "");
    assert_eq!(st_ok, 200);
    assert_eq!(RuntimeConfig::load_from(&cfg_path).unwrap().vram_limit_gb, 12);
    for bad in [
        r#"{"vram_limit_gb":0}"#,
        r#"{"vram_limit_gb":125}"#,
        r#"{"vram_limit_gb":true}"#,
    ] {
        let (st_bad, _, _) = http_post(addr, "/api/settings", bad, "");
        assert_eq!(st_bad, 400);
    }

    // 4. MITNC-1.0 blocks HTTP + MCP.
    let (st_b1, _, _) = http_get(addr, "/api/health", "User-Agent: Claude-Code/1.0\r\n");
    assert_eq!(st_b1, 403);
    let claude_init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"Anthropic Client","version":"1.0"}}}"#;
    let (st_b2, _, b_b2) = http_post(addr, "/mcp", claude_init, "");
    assert_eq!(st_b2, 403);
    assert!(b_b2.contains("-32003"));

    // 5. MCP tools/list returns 7 tools.
    let (st_m, _, b_m) = http_post(
        addr,
        "/mcp",
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        "",
    );
    assert_eq!(st_m, 200);
    let j_m = JsonValue::parse(&b_m).unwrap();
    assert_eq!(
        j_m.get("result")
            .and_then(|r| r.get("tools"))
            .and_then(|a| a.as_array())
            .map(|a| a.len()),
        Some(7)
    );

    // 6. Live RTX 3070 route + SSE stage stream capture.
    let sse_handle = thread::spawn(move || http_get(addr, "/api/events?limit=4", ""));
    let bus = server.state().bus.clone();
    for _ in 0..50 {
        if bus.subscriber_count() > 0 {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }

    let (st_r, _, b_r) = http_post(
        addr,
        "/api/route",
        r#"{"mode":"FullHumanlike","board_id":"selftest_demo","vram_limit_gb":6}"#,
        "",
    );
    assert_eq!(st_r, 200);
    let job_id = JsonValue::parse(&b_r)
        .unwrap()
        .get("job_id")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();

    let (st_sse, _, b_sse) = sse_handle.join().unwrap();
    assert_eq!(st_sse, 200);
    assert!(b_sse.contains("event: connected\n"));
    assert!(b_sse.contains("event: stage\n"));

    let deadline = Instant::now() + Duration::from_secs(30);
    let mut done_json = None;
    while Instant::now() < deadline {
        let (st_s, _, b_s) = http_get(addr, &format!("/api/status?job_id={job_id}"), "");
        if st_s == 200 {
            let j = JsonValue::parse(&b_s).unwrap();
            if j.get("state").and_then(|v| v.as_str()) == Some("done") {
                done_json = Some(j);
                break;
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
    let done = done_json.expect("route job did not finish");
    assert_eq!(
        done.get("drc")
            .and_then(|d| d.get("passed"))
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        done.get("completed_nets").and_then(|v| v.as_i64_exact()),
        done.get("total_nets").and_then(|v| v.as_i64_exact())
    );

    server.stop();
    let _ = fs::remove_dir_all(&dir);
}
