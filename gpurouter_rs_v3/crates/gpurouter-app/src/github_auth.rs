// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Pure-Rust GitHub OAuth Device Flow + DPAPI token vault (`github_auth.rs`).
//!
//! Zero external crates:
//! - `winhttp.dll` HTTPS client (`WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY`, system proxy)
//! - `crypt32.dll` DPAPI (`CryptProtectData` / `CryptUnprotectData`) stored at
//!   `%LOCALAPPDATA%\GPURouter\gh_auth.bin`
//! - OAuth Device Flow (`scope=public_repo gist`, zero `client_secret`); public
//!   `client_id` overridable via `GPUROUTER_GITHUB_CLIENT_ID`.

use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::ptr;

use crate::json::JsonValue;

/// Public OAuth App client ID (override with `GPUROUTER_GITHUB_CLIENT_ID`).
pub const DEFAULT_GITHUB_CLIENT_ID: &str = "Ov23lihL4dUxN8vyvncu";
const SCOPE: &str = "public_repo gist";
const ACCEPT_JSON: &str = "Accept: application/vnd.github+json\r\nUser-Agent: GPURouter-v2.4.2\r\n";

// ---- WinHTTP FFI -----------------------------------------------------------

type HINTERNET = *mut c_void;
const WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY: u32 = 4;
const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;
const WINHTTP_METHOD_GET: &str = "GET";
const WINHTTP_METHOD_POST: &str = "POST";
const ERROR_SUCCESS: u32 = 0;
const ERROR_MORE_DATA: u32 = 234;
const ERROR_WINHTTP_TIMEOUT: u32 = 12002;

#[repr(C)]
struct DataBlob {
    cb_data: u32,
    pb_data: *mut u8,
}

#[link(name = "winhttp")]
extern "system" {
    fn WinHttpOpen(
        user_agent: *const u16,
        access_type: u32,
        proxy_name: *const u16,
        proxy_bypass: *const u16,
        flags: u32,
    ) -> HINTERNET;
    fn WinHttpConnect(
        session: HINTERNET,
        server_name: *const u16,
        server_port: u16,
        reserved: u32,
    ) -> HINTERNET;
    fn WinHttpOpenRequest(
        connect: HINTERNET,
        verb: *const u16,
        object_name: *const u16,
        version: *const u16,
        referrer: *const u16,
        accept_types: *const u16,
        flags: u32,
    ) -> HINTERNET;
    fn WinHttpSendRequest(
        request: HINTERNET,
        headers: *const u16,
        headers_len: u32,
        optional: *mut c_void,
        optional_len: u32,
        total_len: u32,
        context: usize,
    ) -> i32;
    fn WinHttpReceiveResponse(request: HINTERNET, reserved: *mut c_void) -> i32;
    fn WinHttpQueryHeaders(
        request: HINTERNET,
        info_level: u32,
        name: *const u16,
        buffer: *mut c_void,
        buffer_len: *mut u32,
        index: *mut u32,
    ) -> i32;
    fn WinHttpQueryDataAvailable(request: HINTERNET, num_bytes: *mut u32) -> i32;
    fn WinHttpReadData(request: HINTERNET, buffer: *mut c_void, num_bytes: u32, read: *mut u32) -> i32;
    fn WinHttpCloseHandle(handle: HINTERNET) -> i32;
}

#[link(name = "crypt32")]
extern "system" {
    fn CryptProtectData(
        data_in: *const DataBlob,
        description: *const u16,
        optional_entropy: *const DataBlob,
        reserved: *mut c_void,
        prompt_struct: *mut c_void,
        flags: u32,
        data_out: *mut DataBlob,
    ) -> i32;
    fn CryptUnprotectData(
        data_in: *const DataBlob,
        description: *mut *mut u16,
        optional_entropy: *const DataBlob,
        reserved: *mut c_void,
        prompt_struct: *mut c_void,
        flags: u32,
        data_out: *mut DataBlob,
    ) -> i32;
    fn LocalFree(ptr: *mut c_void) -> *mut c_void;
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Minimal HTTPS response from the WinHTTP client.
#[derive(Debug, Clone)]
pub struct HttpsResponse {
    pub status: u16,
    pub body: String,
}

pub(crate) fn winhttp_https(host: &str, path: &str, method: &str, headers: &str, body: Option<&str>) -> Result<HttpsResponse, String> {
    unsafe {
        let session = WinHttpOpen(
            to_wide("GPURouter-v2.4.2").as_ptr(),
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            ptr::null(),
            ptr::null(),
            0,
        );
        if session.is_null() {
            return Err("WinHttpOpen failed".to_string());
        }
        let connect = WinHttpConnect(session, to_wide(host).as_ptr(), 443, 0);
        if connect.is_null() {
            WinHttpCloseHandle(session);
            return Err("WinHttpConnect failed".to_string());
        }
        let req = WinHttpOpenRequest(
            connect,
            to_wide(method).as_ptr(),
            to_wide(path).as_ptr(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            WINHTTP_FLAG_SECURE,
        );
        if req.is_null() {
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            return Err("WinHttpOpenRequest failed".to_string());
        }
        let body_bytes = body.unwrap_or("").as_bytes().to_vec();
        let hdr_wide = to_wide(headers);
        let sent = WinHttpSendRequest(
            req,
            hdr_wide.as_ptr(),
            (hdr_wide.len().saturating_sub(1)) as u32,
            if body.is_some() {
                body_bytes.as_ptr() as *mut c_void
            } else {
                ptr::null_mut()
            },
            body_bytes.len() as u32,
            body_bytes.len() as u32,
            0,
        );
        if sent == 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            WinHttpCloseHandle(req);
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            return Err(format!("WinHttpSendRequest failed (os_err={err})"));
        }
        if WinHttpReceiveResponse(req, ptr::null_mut()) == 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            WinHttpCloseHandle(req);
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            return Err(format!("WinHttpReceiveResponse failed (os_err={err})"));
        }
        // WINHTTP_QUERY_STATUS_CODE (19) | WINHTTP_QUERY_FLAG_NUMBER (0x20000000)
        let mut status: u32 = 0;
        let mut status_len = std::mem::size_of::<u32>() as u32;
        let q_ok = WinHttpQueryHeaders(
            req,
            19 | 0x2000_0000,
            ptr::null(),
            &mut status as *mut u32 as *mut c_void,
            &mut status_len,
            ptr::null_mut(),
        );
        if q_ok == 0 {
            WinHttpCloseHandle(req);
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            return Err("WinHttpQueryHeaders status failed".to_string());
        }
        let mut raw = Vec::new();
        loop {
            let mut avail = 0u32;
            if WinHttpQueryDataAvailable(req, &mut avail) == 0 {
                break;
            }
            if avail == 0 {
                break;
            }
            let old = raw.len();
            raw.resize(old + avail as usize, 0);
            let mut read = 0u32;
            if WinHttpReadData(req, raw.as_mut_ptr().add(old) as *mut c_void, avail, &mut read) == 0 {
                break;
            }
            raw.truncate(old + read as usize);
            if read == 0 {
                break;
            }
        }
        WinHttpCloseHandle(req);
        WinHttpCloseHandle(connect);
        WinHttpCloseHandle(session);
        let body = String::from_utf8_lossy(&raw).into_owned();
        Ok(HttpsResponse {
            status: status as u16,
            body,
        })
    }
}

pub(crate) fn post_json(host: &str, path: &str, payload: &JsonValue) -> Result<HttpsResponse, String> {
    let mut hdr = String::from("Content-Type: application/json\r\n");
    hdr.push_str(ACCEPT_JSON);
    hdr.push_str(&format!("Content-Length: {}\r\n", payload.to_json_string().len()));
    winhttp_https(host, path, WINHTTP_METHOD_POST, &hdr, Some(&payload.to_json_string()))
}

pub(crate) fn get_json(host: &str, path: &str, token: Option<&str>) -> Result<HttpsResponse, String> {
    let mut hdr = String::from(ACCEPT_JSON);
    if let Some(t) = token {
        hdr.push_str(&format!("Authorization: Bearer {t}\r\n"));
    }
    winhttp_https(host, path, WINHTTP_METHOD_GET, &hdr, None)
}

#[allow(dead_code)]
fn is_retryable_os_error(err: &str) -> bool {
    err.contains(&format!("os_err={ERROR_MORE_DATA}"))
        || err.contains(&format!("os_err={ERROR_WINHTTP_TIMEOUT}"))
        || err.contains(&format!("os_err={ERROR_SUCCESS}"))
}

// ---- DPAPI vault -----------------------------------------------------------

pub fn auth_file_path() -> PathBuf {
    let base = std::env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    base.join("GPURouter").join("gh_auth.bin")
}

fn dpapi_protect(plain: &[u8]) -> Result<Vec<u8>, String> {
    unsafe {
        let mut in_blob = DataBlob {
            cb_data: plain.len() as u32,
            pb_data: plain.as_ptr() as *mut u8,
        };
        let mut out_blob = DataBlob {
            cb_data: 0,
            pb_data: ptr::null_mut(),
        };
        let ok = CryptProtectData(
            &mut in_blob,
            ptr::null(),
            ptr::null(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut out_blob,
        );
        if ok == 0 {
            return Err("CryptProtectData failed".to_string());
        }
        let out = std::slice::from_raw_parts(out_blob.pb_data, out_blob.cb_data as usize).to_vec();
        LocalFree(out_blob.pb_data as *mut c_void);
        Ok(out)
    }
}

fn dpapi_unprotect(cipher: &[u8]) -> Result<Vec<u8>, String> {
    unsafe {
        let mut in_blob = DataBlob {
            cb_data: cipher.len() as u32,
            pb_data: cipher.as_ptr() as *mut u8,
        };
        let mut out_blob = DataBlob {
            cb_data: 0,
            pb_data: ptr::null_mut(),
        };
        let ok = CryptUnprotectData(
            &mut in_blob,
            ptr::null_mut(),
            ptr::null(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            &mut out_blob,
        );
        if ok == 0 {
            return Err("CryptUnprotectData failed".to_string());
        }
        let out = std::slice::from_raw_parts(out_blob.pb_data, out_blob.cb_data as usize).to_vec();
        LocalFree(out_blob.pb_data as *mut c_void);
        Ok(out)
    }
}

/// Persist an OAuth access token encrypted by the current Windows user's DPAPI.
pub fn save_token(token: &str, login: &str) -> Result<(), String> {
    let payload = JsonValue::from_pairs([
        ("token", JsonValue::str(token)),
        ("login", JsonValue::str(login)),
        ("scope", JsonValue::str(SCOPE)),
        ("saved_utc", JsonValue::uint(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        )),
    ]);
    let cipher = dpapi_protect(payload.to_json_bytes().as_slice())?;
    let path = auth_file_path();
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("create auth dir: {e}"))?;
    }
    fs::write(&path, &cipher).map_err(|e| format!("write auth vault: {e}"))
}

/// Load the decrypted token, if present and decryptable by this user.
pub fn load_token() -> Option<(String, String)> {
    let raw = fs::read(auth_file_path()).ok()?;
    let plain = dpapi_unprotect(&raw).ok()?;
    let text = String::from_utf8(plain).ok()?;
    let v = JsonValue::parse(&text).ok()?;
    let token = v.get("token")?.as_str()?.to_string();
    let login = v.get("login").and_then(|s| s.as_str()).unwrap_or("").to_string();
    if token.is_empty() {
        None
    } else {
        Some((token, login))
    }
}

/// Delete the DPAPI credential file.
pub fn logout() -> Result<(), String> {
    let path = auth_file_path();
    if path.exists() {
        fs::remove_file(&path).map_err(|e| format!("remove auth vault: {e}"))?;
    }
    Ok(())
}

pub fn client_id() -> String {
    std::env::var("GPUROUTER_GITHUB_CLIENT_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_GITHUB_CLIENT_ID.to_string())
}

#[derive(Debug, Clone)]
pub struct DeviceCode {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    pub expires_in: u64,
    pub interval: u64,
}

/// Kick off GitHub OAuth Device Flow (`POST https://github.com/login/device/code`).
pub fn device_start() -> Result<DeviceCode, String> {
    let payload = JsonValue::from_pairs([
        ("client_id", JsonValue::str(client_id())),
        ("scope", JsonValue::str(SCOPE)),
    ]);
    let resp = post_json("github.com", "/login/device/code", &payload)?;
    let v = JsonValue::parse(&resp.body).map_err(|e| format!("device code JSON: {e}"))?;
    if resp.status >= 400 {
        return Err(format!(
            "GitHub device code request failed ({}): {}",
            resp.status,
            v.get("error_description").and_then(|x| x.as_str()).unwrap_or(&resp.body)
        ));
    }
    Ok(DeviceCode {
        device_code: v.get("device_code").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        user_code: v.get("user_code").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        verification_uri: v
            .get("verification_uri")
            .and_then(|x| x.as_str())
            .unwrap_or("https://github.com/login/device")
            .to_string(),
        expires_in: v.get("expires_in").and_then(|x| x.as_f64()).unwrap_or(900.0) as u64,
        interval: v.get("interval").and_then(|x| x.as_f64()).unwrap_or(5.0) as u64,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub enum DevicePollOutcome {
    Pending,
    Authorized { login: String, token: String },
    Error(String),
}

/// Poll `POST https://github.com/login/oauth/access_token` once.
pub fn device_poll(device_code: &str) -> Result<DevicePollOutcome, String> {
    let payload = JsonValue::from_pairs([
        ("client_id", JsonValue::str(client_id())),
        ("device_code", JsonValue::str(device_code)),
        ("grant_type", JsonValue::str("urn:ietf:params:oauth:grant-type:device_code")),
    ]);
    let resp = post_json("github.com", "/login/oauth/access_token", &payload)?;
    let v = JsonValue::parse(&resp.body).map_err(|e| format!("token JSON: {e}"))?;
    if let Some(access) = v.get("access_token").and_then(|x| x.as_str()) {
        let token = access.to_string();
        let user = get_json("api.github.com", "/user", Some(&token))?;
        let uv = JsonValue::parse(&user.body).ok();
        let login = uv
            .as_ref()
            .and_then(|x| x.get("login"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        save_token(&token, &login)?;
        return Ok(DevicePollOutcome::Authorized { login, token });
    }
    match v.get("error").and_then(|x| x.as_str()).unwrap_or("") {
        "authorization_pending" | "slow_down" => Ok(DevicePollOutcome::Pending),
        "expired_token" => Ok(DevicePollOutcome::Error("device code expired".to_string())),
        "access_denied" => Ok(DevicePollOutcome::Error("authorization denied".to_string())),
        other => Ok(DevicePollOutcome::Error(if other.is_empty() {
            format!("GitHub token error ({})", resp.status)
        } else {
            other.to_string()
        })),
    }
}

/// Status snapshot for `/api/github/status` and `auth status`.
pub fn status_json() -> JsonValue {
    let creds = load_token();
    JsonValue::from_pairs([
        ("ok", JsonValue::Bool(true)),
        ("authenticated", JsonValue::Bool(creds.is_some())),
        ("login", JsonValue::str(creds.as_ref().map(|(_, l)| l.as_str()).unwrap_or(""))),
        ("scope", JsonValue::str(SCOPE)),
        ("client_id", JsonValue::str(client_id())),
        ("vault", JsonValue::str(auth_file_path().display().to_string())),
        ("backend", JsonValue::str("github_secret_gist")),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_poll_pending_payload_parses() {
        let v = JsonValue::parse(r#"{"error":"authorization_pending","error_description":"..."}"#).unwrap();
        assert_eq!(v.get("error").and_then(|x| x.as_str()), Some("authorization_pending"));
    }

    #[test]
    fn status_json_reports_secret_gist_backend() {
        let j = status_json();
        assert_eq!(j.get("backend").and_then(|x| x.as_str()), Some("github_secret_gist"));
    }
}
