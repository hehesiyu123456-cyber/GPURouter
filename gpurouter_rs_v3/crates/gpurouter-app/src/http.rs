//! Lightweight multi-threaded `std::net::TcpListener` HTTP/1.1 server.
//!
//! Features:
//! - Loopback-only binding (`127.0.0.1:<port>`, or `0` for ephemeral test ports).
//! - HTTP/1.1 Keep-Alive with `Content-Length` and `Transfer-Encoding: chunked`.
//! - Exact loopback CORS origin reflection (`http://127.0.0.1:<port>`).
//! - Streaming Server-Sent Events (SSE) with immediate flush and clean shutdown.
//! - Zero external crates and zero `unsafe`.

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::json::JsonValue;
use crate::sse::{heartbeat_frame, EventBus, SseEvent};

/// Default read timeout for keep-alive idle connections.
const READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Default poll interval for accept loop shutdown checks.
const ACCEPT_POLL_MS: u64 = 10;
/// Maximum HTTP header block size (64 KiB).
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// Maximum header count per request.
const MAX_HEADERS: usize = 128;

/// Parsed HTTP/1.1 request.
#[derive(Clone, Debug)]
pub struct HttpRequest {
    pub method: String,
    pub target: String,
    pub path: String,
    pub query: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
    pub keep_alive: bool,
}

impl HttpRequest {
    /// Look up a header value case-insensitively.
    pub fn header(&self, name: &str) -> Option<&str> {
        let low = name.to_ascii_lowercase();
        self.headers.get(&low).map(|s| s.as_str())
    }

    /// Parse query parameter by exact key (minimal percent-decoding).
    pub fn query_param(&self, key: &str) -> Option<String> {
        for pair in self.query.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (k, v) = match pair.split_once('=') {
                Some((k, v)) => (k, v),
                None => (pair, ""),
            };
            if k == key {
                return Some(percent_decode(v));
            }
        }
        None
    }
}

/// Complete buffered response or streaming SSE response.
pub enum HttpResponse {
    Fixed {
        status: u16,
        reason: &'static str,
        content_type: String,
        body: Vec<u8>,
        extra_headers: Vec<(String, String)>,
    },
    Sse {
        initial_events: Vec<SseEvent>,
        static_frame: Option<String>,
        bus: EventBus,
        heartbeat_ms: u64,
        max_events: Option<usize>,
    },
}

impl HttpResponse {
    /// Build a JSON response.
    pub fn json(status: u16, value: &JsonValue) -> Self {
        Self::Fixed {
            status,
            reason: status_reason(status),
            content_type: "application/json; charset=utf-8".to_string(),
            body: value.to_json_bytes(),
            extra_headers: Vec::new(),
        }
    }

    /// Build a JSON response with extra HTTP headers.
    pub fn json_with_headers(
        status: u16,
        value: &JsonValue,
        extra_headers: Vec<(String, String)>,
    ) -> Self {
        Self::Fixed {
            status,
            reason: status_reason(status),
            content_type: "application/json; charset=utf-8".to_string(),
            body: value.to_json_bytes(),
            extra_headers,
        }
    }

    /// Build a plain/binary response.
    pub fn bytes(status: u16, content_type: impl Into<String>, body: Vec<u8>) -> Self {
        Self::Fixed {
            status,
            reason: status_reason(status),
            content_type: content_type.into(),
            body,
            extra_headers: Vec::new(),
        }
    }

    /// Build an empty response (e.g. `204 No Content` or `202 Accepted`).
    pub fn empty(status: u16) -> Self {
        Self::Fixed {
            status,
            reason: status_reason(status),
            content_type: "application/octet-stream".to_string(),
            body: Vec::new(),
            extra_headers: Vec::new(),
        }
    }
}

/// Reason phrase for common HTTP status codes.
pub fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

/// Match exact loopback origin `http://127.0.0.1:<port>` (never wildcard).
pub fn loopback_cors_origin(req: &HttpRequest) -> Option<&str> {
    let origin = req.header("origin")?.trim();
    let port_str = origin.strip_prefix("http://127.0.0.1:")?;
    if !port_str.is_empty() && port_str.bytes().all(|b| b.is_ascii_digit()) {
        Some(origin)
    } else {
        None
    }
}

/// Running multi-threaded loopback HTTP server handle.
pub struct HttpServer {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl HttpServer {
    /// Bind `127.0.0.1:<port>` and start the accept loop thread.
    pub fn start<F>(port: u16, max_body_bytes: usize, handler: F) -> io::Result<Self>
    where
        F: Fn(&HttpRequest) -> HttpResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let handler = Arc::new(handler);

        let accept_thread = thread::Builder::new()
            .name(format!("gpurouter-http-{}", addr.port()))
            .spawn(move || {
                while !shutdown_bg.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let h = Arc::clone(&handler);
                            let stop = Arc::clone(&shutdown_bg);
                            let _ = thread::Builder::new()
                                .name("gpurouter-http-conn".to_string())
                                .spawn(move || {
                                    serve_connection(stream, max_body_bytes, h, stop);
                                });
                        }
                        Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(ACCEPT_POLL_MS));
                        }
                        Err(_) => {
                            if shutdown_bg.load(Ordering::Acquire) {
                                break;
                            }
                            thread::sleep(Duration::from_millis(ACCEPT_POLL_MS));
                        }
                    }
                }
            })?;

        Ok(Self {
            addr,
            shutdown,
            accept_thread: Some(accept_thread),
        })
    }

    /// Return the bound loopback socket address.
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Signal the server to stop and join the accept loop thread.
    pub fn stop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }

    /// Returns `true` if shutdown has been requested.
    pub fn is_stopping(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }
}

impl Drop for HttpServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn serve_connection<F>(
    stream: TcpStream,
    max_body_bytes: usize,
    handler: Arc<F>,
    shutdown: Arc<AtomicBool>,
) where
    F: Fn(&HttpRequest) -> HttpResponse + Send + Sync + 'static,
{
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_nodelay(true);

    let mut writer = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let req = match read_request(&mut reader, max_body_bytes) {
            Ok(Some(r)) => r,
            Ok(None) => break,
            Err(ReadReqError::PayloadTooLarge) => {
                let body = JsonValue::from_pairs([
                    ("ok", JsonValue::Bool(false)),
                    ("message", JsonValue::str("request body too large")),
                ]);
                let _ = write_fixed_response(
                    &mut writer,
                    None,
                    false,
                    413,
                    "Payload Too Large",
                    "application/json; charset=utf-8",
                    &body.to_json_bytes(),
                    &[],
                    false,
                );
                break;
            }
            Err(_) => break,
        };

        let cors_origin = loopback_cors_origin(&req).map(|s| s.to_string());
        let is_head = req.method == "HEAD";
        let resp = handler(&req);

        match resp {
            HttpResponse::Fixed {
                status,
                reason,
                content_type,
                body,
                extra_headers,
            } => {
                if write_fixed_response(
                    &mut writer,
                    cors_origin.as_deref(),
                    req.keep_alive,
                    status,
                    reason,
                    &content_type,
                    &body,
                    &extra_headers,
                    is_head,
                )
                .is_err()
                {
                    break;
                }
                if !req.keep_alive {
                    break;
                }
            }
            HttpResponse::Sse {
                initial_events,
                static_frame,
                bus,
                heartbeat_ms,
                max_events,
            } => {
                let _ = write_sse_stream(
                    &mut writer,
                    cors_origin.as_deref(),
                    initial_events,
                    static_frame,
                    bus,
                    heartbeat_ms,
                    max_events,
                    &shutdown,
                );
                break;
            }
        }
    }
}

enum ReadReqError {
    Io,
    BadRequest,
    PayloadTooLarge,
}

fn read_request<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> Result<Option<HttpRequest>, ReadReqError> {
    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|_| ReadReqError::Io)?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return Ok(None);
    }
    let mut parts = trimmed.split_whitespace();
    let method = parts.next().ok_or(ReadReqError::BadRequest)?.to_ascii_uppercase();
    let target = parts.next().ok_or(ReadReqError::BadRequest)?.to_string();
    let version = parts.next().unwrap_or("HTTP/1.1");

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.clone(), String::new()),
    };

    let mut headers = BTreeMap::new();
    let mut header_bytes = request_line.len();
    for _ in 0..MAX_HEADERS {
        let mut line = String::new();
        let read = reader.read_line(&mut line).map_err(|_| ReadReqError::Io)?;
        if read == 0 {
            return Err(ReadReqError::BadRequest);
        }
        header_bytes += read;
        if header_bytes > MAX_HEADER_BYTES {
            return Err(ReadReqError::BadRequest);
        }
        let hline = line.trim_end_matches(['\r', '\n']);
        if hline.is_empty() {
            break;
        }
        let (k, v) = hline.split_once(':').ok_or(ReadReqError::BadRequest)?;
        headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let body = if is_chunked {
        read_chunked_body(reader, max_body_bytes)?
    } else if let Some(cl) = headers.get("content-length") {
        let len = cl
            .trim()
            .parse::<usize>()
            .map_err(|_| ReadReqError::BadRequest)?;
        if len > max_body_bytes {
            return Err(ReadReqError::PayloadTooLarge);
        }
        let mut buf = vec![0u8; len];
        if len > 0 {
            reader.read_exact(&mut buf).map_err(|_| ReadReqError::Io)?;
        }
        buf
    } else {
        Vec::new()
    };

    let conn_hdr = headers
        .get("connection")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let keep_alive = if version == "HTTP/1.0" {
        conn_hdr.contains("keep-alive")
    } else {
        !conn_hdr.contains("close")
    };

    Ok(Some(HttpRequest {
        method,
        target,
        path,
        query,
        headers,
        body,
        keep_alive,
    }))
}

fn read_chunked_body<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> Result<Vec<u8>, ReadReqError> {
    let mut out = Vec::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|_| ReadReqError::Io)?;
        if n == 0 {
            return Err(ReadReqError::BadRequest);
        }
        let size_token = line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_token, 16).map_err(|_| ReadReqError::BadRequest)?;
        if size == 0 {
            // Drain optional trailer headers until blank line.
            loop {
                let mut trailer = String::new();
                let tn = reader
                    .read_line(&mut trailer)
                    .map_err(|_| ReadReqError::Io)?;
                if tn == 0 || trailer.trim_end_matches(['\r', '\n']).is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(size) > max_body_bytes {
            return Err(ReadReqError::PayloadTooLarge);
        }
        let start = out.len();
        out.resize(start + size, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|_| ReadReqError::Io)?;
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn write_fixed_response(
    writer: &mut TcpStream,
    cors_origin: Option<&str>,
    keep_alive: bool,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    extra_headers: &[(String, String)],
    is_head: bool,
) -> io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: {}\r\n",
        status,
        reason,
        content_type,
        body.len(),
        if keep_alive { "keep-alive" } else { "close" },
    );
    if let Some(origin) = cors_origin {
        head.push_str(&format!(
            "Access-Control-Allow-Origin: {}\r\nAccess-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Accept, X-Client, X-Client-Name, X-MCP-Client, Last-Event-ID\r\nVary: Origin\r\n",
            origin
        ));
    }
    for (k, v) in extra_headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    writer.write_all(head.as_bytes())?;
    if !is_head && !body.is_empty() {
        writer.write_all(body)?;
    }
    writer.flush()
}

#[allow(clippy::too_many_arguments)]
fn write_sse_stream(
    writer: &mut TcpStream,
    cors_origin: Option<&str>,
    initial_events: Vec<SseEvent>,
    static_frame: Option<String>,
    bus: EventBus,
    heartbeat_ms: u64,
    max_events: Option<usize>,
    shutdown: &AtomicBool,
) -> io::Result<()> {
    let rx = bus.subscribe();
    let mut head = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nX-Accel-Buffering: no\r\nX-Content-Type-Options: nosniff\r\n",
    );
    if let Some(origin) = cors_origin {
        head.push_str(&format!(
            "Access-Control-Allow-Origin: {}\r\nAccess-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Accept, Last-Event-ID\r\nVary: Origin\r\n",
            origin
        ));
    }
    head.push_str("\r\n");
    writer.write_all(head.as_bytes())?;
    writer.flush()?;

    let mut sent = 0usize;
    if let Some(frame) = static_frame {
        writer.write_all(frame.as_bytes())?;
        writer.flush()?;
        return Ok(());
    }

    for evt in initial_events {
        writer.write_all(evt.format_frame().as_bytes())?;
        writer.flush()?;
        sent += 1;
        if let Some(limit) = max_events {
            if sent >= limit {
                return Ok(());
            }
        }
    }

    let hb_interval = Duration::from_millis(heartbeat_ms.max(200));
    let mut last_hb = Instant::now();
    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        match rx.recv_timeout(Duration::from_millis(150)) {
            Ok(evt) => {
                writer.write_all(evt.format_frame().as_bytes())?;
                writer.flush()?;
                last_hb = Instant::now();
                sent += 1;
                if let Some(limit) = max_events {
                    if sent >= limit {
                        break;
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if last_hb.elapsed() >= hb_interval {
                    writer.write_all(heartbeat_frame().as_bytes())?;
                    writer.flush()?;
                    last_hb = Instant::now();
                }
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    Ok(())
}

/// Minimal URL percent-decoding (`+` -> space, `%XX` -> byte).
pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
