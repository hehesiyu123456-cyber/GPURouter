// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Unified GPURouter v3.0 application library combining:
//! - Loopback HTTP/1.1 + SSE + MCP JSON-RPC 2.0 server (`MITNC-1.0`)
//! - Live RTX 3070 NVML + Win32 CPU/RAM telemetry
//! - Direct `gpurouter-engine` pipeline execution & `RouteObserver` SSE bridge
//! - Native Win32 WebView2 right-edge sidebar host

pub mod board_adapter;
pub mod config;
pub mod dfm;
pub mod github_auth;
pub mod issue_pack;
pub mod http;
pub mod json;
pub mod license_guard;
pub mod mcp;
pub mod routes;

#[cfg(test)]
mod routes_tests {
    use crate::routes::should_auto_force_plane_access;
    use gpurouter_engine::PipelineMode;

    #[test]
    fn http_route_auto_activates_2l_single_pour_without_cli_flag() {
        assert!(should_auto_force_plane_access(false, false, true, PipelineMode::FullHumanlike, false));
        assert!(should_auto_force_plane_access(false, false, false, PipelineMode::LocalFillLocked, true));
        assert!(!should_auto_force_plane_access(false, true, true, PipelineMode::LocalFillLocked, true));
        assert!(!should_auto_force_plane_access(false, false, false, PipelineMode::FullHumanlike, false));
        assert!(!should_auto_force_plane_access(false, false, false, PipelineMode::LocalFillLocked, false));
        assert!(should_auto_force_plane_access(true, true, false, PipelineMode::FullHumanlike, false));
    }
}

pub mod snapshots;
pub mod sse;
pub mod telemetry;

use std::io;
use std::net::SocketAddr;

pub use config::{default_config_path, RuntimeConfig, APP_VERSION, DEFAULT_PORT, LOOPBACK_HOST};
pub use http::HttpServer;
pub use routes::AppState;

/// Running unified loopback server handle.
pub struct AppServer {
    state: AppState,
    http: HttpServer,
}

impl AppServer {
    pub fn start(config: RuntimeConfig) -> io::Result<Self> {
        let max_body = config.max_upload_bytes.max(config.max_json_bytes);
        let port = config.port;
        let state = AppState::new(config);
        let actual_state = state.clone();
        let http = HttpServer::start(port, max_body, move |req| {
            routes::dispatch(&actual_state, req)
        })?;
        // Store actual bound ephemeral port so `/api/mcp/config` reflects it.
        state
            .config
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .port = http.local_addr().port();
        Ok(Self { state, http })
    }

    pub fn addr(&self) -> SocketAddr {
        self.http.local_addr()
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.http.local_addr())
    }

    pub fn state(&self) -> &AppState {
        &self.state
    }

    pub fn stop(&mut self) {
        self.http.stop();
    }
}

#[cfg(test)]
mod v242_ui_tests {
    use crate::routes::EMBEDDED_SIDEBAR_HTML;

    #[test]
    fn sidebar_is_offline_and_has_v242_guide_and_issue_controls() {
        let html = String::from_utf8_lossy(EMBEDDED_SIDEBAR_HTML);
        assert!(html.contains("v2.4.2"));
        for marker in [
            "btnDrawGuide", "btnClearGuides", "scopeGuidedOnly", "scopeAll",
            "guideStrength", "guideCanvas", "btnGuidePreview", "btnRunGuides",
            "btnIssueTop", "btnIssueMain", "btnIssueLocal", "btnGhLogin",
            "btnGhLogout", "chkAnonBoard", "/api/issue/pack", "/api/issue/submit",
            "/api/github/device-start", "/api/github/device-poll", "/api/guide/preview",
            "https://github.com/login/device",
        ] {
            assert!(html.contains(marker), "missing UI marker: {marker}");
        }
        // Zero external CDN / font references.
        assert!(!html.contains("https://cdn."));
        assert!(!html.contains("fonts.googleapis.com"));
        assert!(!html.contains("unpkg.com"));
        assert!(!html.contains("jsdelivr.net"));
    }
}
