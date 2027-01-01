// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Wave 5 `.eext` parity tests: PluginBridge dispatch/reply, upload-dsn, dfm,
//! snapshot save/prune-5/list/restore, download .ses/.report.json, panel routes.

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

fn http_get(addr: std::net::SocketAddr, path: &str) -> (u16, String) {
    let (st, _, body) = send_raw(
        addr,
        &format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            addr.port()
        ),
    );
    (st, body)
}

fn http_post(addr: std::net::SocketAddr, path: &str, body: &str) -> (u16, String) {
    let (st, _, resp) = send_raw(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            addr.port(),
            body.len()
        ),
    );
    (st, resp)
}

#[test]
fn eext_bridge_dispatch_and_reply_roundtrip() {
    let dir = std::env::temp_dir().join(format!("gpurouter_w5_bridge_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut server = AppServer::start(RuntimeConfig {
        port: 0,
        config_path: Some(dir.join("cfg.json")),
        ..RuntimeConfig::default()
    })
    .unwrap();
    let addr = server.addr();

    // Heartbeat marks connected.
    let (st_hb, _) = http_post(addr, "/api/plugin/heartbeat", r#"{"project":"DEMO","version":"2.4.1"}"#);
    assert_eq!(st_hb, 200);

    // Enqueue command via waiter and verify heartbeat delivers it + reply returns matched=true.
    let (req_id, rx) = server.state().bridge.enqueue_with_waiter(
        "locate_bottleneck",
        JsonValue::from_pairs([("label", JsonValue::str("U1"))]),
    );
    let (st_hb2, b_hb2) = http_post(addr, "/api/plugin/heartbeat", r#"{"project":"DEMO"}"#);
    assert_eq!(st_hb2, 200);
    let j_hb2 = JsonValue::parse(&b_hb2).unwrap();
    let cmds = j_hb2.get("commands").and_then(|v| v.as_array()).unwrap();
    assert_eq!(cmds.len(), 1);
    assert_eq!(cmds[0].get("req_id").and_then(|v| v.as_str()), Some(req_id.as_str()));

    let reply_body = format!(r#"{{"req_id":"{req_id}","ok":true,"located":true}}"#);
    let (st_rep, b_rep) = http_post(addr, "/api/plugin/reply", &reply_body);
    assert_eq!(st_rep, 200);
    assert_eq!(
        JsonValue::parse(&b_rep).unwrap().get("matched").and_then(|v| v.as_bool()),
        Some(true)
    );
    let received = rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(received.get("located").and_then(|v| v.as_bool()), Some(true));

    server.stop();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn eext_snapshot_prune_and_panel_routes() {
    let dir = std::env::temp_dir().join(format!("gpurouter_w5_panel_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut server = AppServer::start(RuntimeConfig {
        port: 0,
        config_path: Some(dir.join("cfg.json")),
        ..RuntimeConfig::default()
    })
    .unwrap();
    let addr = server.addr();

    // Save 7 snapshots; newest 5 retained.
    for i in 1..=7 {
        let payload = format!(r#"{{"board_name":"B{i}","reason":"before_route","track_count":{i},"via_count":1,"dsn_text":"(pcb B{i})"}}"#);
        let (st, _) = http_post(addr, "/api/snapshot/save", &payload);
        assert_eq!(st, 200);
    }
    let (st_list, b_list) = http_get(addr, "/api/snapshot/list");
    assert_eq!(st_list, 200);
    assert_eq!(
        JsonValue::parse(&b_list).unwrap().get("count").and_then(|v| v.as_i64_exact()),
        Some(5)
    );

    // Offline snapshot restore returns import_path hint cleanly.
    let (st_rest, b_rest) = http_post(addr, "/api/snapshot/restore", r#"{}"#);
    assert_eq!(st_rest, 200);
    assert_eq!(
        JsonValue::parse(&b_rest).unwrap().get("ok").and_then(|v| v.as_bool()),
        Some(true)
    );

    // Panel utility endpoints.
    for path in ["/api/gpu/gate", "/api/feedback/bundle", "/api/star/status", "/api/update/check"] {
        let (st, _) = http_get(addr, path);
        assert_eq!(st, 200, "GET {path} failed");
    }
    for (path, body) in [
        ("/api/star/action", r#"{"action":"later"}"#),
        ("/api/probe/locate", r#"{"label":"U1"}"#),
        ("/api/probe/clear", r#"{}"#),
        ("/api/report/export", r#"{}"#),
    ] {
        let (st, _) = http_post(addr, path, body);
        assert_eq!(st, 200, "POST {path} failed");
    }

    // Route smoke job produces downloadable .ses and .report.json.
    let (st_r, b_r) = http_post(addr, "/api/route", r#"{"mode":"QuickProbe","board_id":"selftest_demo"}"#);
    assert_eq!(st_r, 200);
    let jr = JsonValue::parse(&b_r).unwrap();
    let jid = jr.get("job_id").unwrap().as_str().unwrap().to_string();
    assert!(jr.get("status_url").and_then(|v| v.as_str()).is_some());

    let deadline = Instant::now() + Duration::from_secs(20);
    let mut done = false;
    while Instant::now() < deadline {
        let (st_s, b_s) = http_get(addr, &format!("/api/status?job_id={jid}"));
        if st_s == 200 {
            let js = JsonValue::parse(&b_s).unwrap();
            if js.get("state").and_then(|v| v.as_str()) == Some("done") {
                assert_eq!(js.get("completion_pct").and_then(|v| v.as_f64()), Some(100.0));
                assert_eq!(js.get("manual_lock_warning").and_then(|v| v.as_str()), Some(""));
                done = true;
                break;
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert!(done);

    let (st_ses, b_ses) = http_get(addr, &format!("/api/download/{jid}.ses"));
    assert_eq!(st_ses, 200);
    assert!(b_ses.contains("(session"));
    let (st_rep, b_rep) = http_get(addr, &format!("/api/download/{jid}.report.json"));
    assert_eq!(st_rep, 200);
    assert!(b_rep.contains(&jid));

    server.stop();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v242_github_issue_http_endpoints_offline() {
    let dir = std::env::temp_dir().join(format!("gpurouter_v242_issue_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut server = AppServer::start(RuntimeConfig {
        port: 0,
        config_path: Some(dir.join("cfg.json")),
        ..RuntimeConfig::default()
    }).unwrap();
    let addr = server.addr();
    let (st, body) = http_get(addr, "/api/github/status");
    assert_eq!(st, 200);
    let j = JsonValue::parse(&body).unwrap();
    assert_eq!(j.get("backend").and_then(|v| v.as_str()), Some("github_secret_gist"));
    assert_eq!(j.get("authenticated").and_then(|v| v.as_bool()), Some(false));

    let zip_path = dir.join("issue.zip");
    let pack = format!(r#"{{"anonymize":true,"output":"{}","mode":"all"}}"#, zip_path.display().to_string().replace('\\', "\\\\"));
    let (st_p, b_p) = http_post(addr, "/api/issue/pack", &pack);
    assert_eq!(st_p, 200);
    let jp = JsonValue::parse(&b_p).unwrap();
    assert_eq!(jp.get("files").and_then(|v| v.as_array()).map(|a| a.len()), Some(6));
    assert!(zip_path.is_file());

    let (st_s, b_s) = http_post(addr, "/api/issue/submit", r#"{"title":"offline test"}"#);
    assert_eq!(st_s, 502);
    assert!(b_s.contains("not authenticated"));

    let (st_g, b_g) = http_post(addr, "/api/guide/preview", r#"{"guides":{"corridors":[{"id":"G1","polyline_mm":[[1,1],[2,2]]}]}}"#);
    assert_eq!(st_g, 200);
    assert!(b_g.contains("G1"));
    server.stop();
    let _ = fs::remove_dir_all(&dir);
}
