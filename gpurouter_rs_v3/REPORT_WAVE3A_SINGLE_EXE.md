# Wave 3A Report — Unified Single-Binary `gpurouter.exe`

- **Workspace**: `PUBLIC_FIXTURE_PATH\`
- **Unified Binary**: `target\release\gpurouter.exe` (**`1,854,976` bytes / `1,811.50 KiB` / `1.769 MiB`**)
- **Version**: `GPURouter v3.0.0-rust` (`edition = "2021"`, `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`)
- **External Crates**: **ZERO** (workspace `[dependencies]` contain only local path crates)
- **Compiler Warnings**: **0**
- **License**: `MITNC-1.0` (`LicenseRef-MITNC-1.0`)

---

## 1. Workspace Members Integrated

| Member | Role | Dependencies |
| --- | --- | --- |
| `crates/gpurouter-drc` | In-process 32L ExactDRC geometry/BVH referee | none |
| `crates/gpurouter-cuda` | Dynamic `nvcuda.dll` + `nvml.dll` loader, embedded PTX kernels, `1..=124 GB` VRAM arena guard | none |
| `crates/gpurouter-engine` | Full GPU PathFinder + fanout + IPC-2152 width + adaptive relax + post-smooth + micro-stair + bus iron (default ON) + diff-pair tuning + manual lock preservation + `RouteObserver` | `gpurouter-cuda`, `gpurouter-drc` |
| `crates/gpurouter-webview` | Native Win32 borderless edge-docked WebView2 sidebar host (direct Evergreen `EmbeddedBrowserWebView.dll`, multi-DPI docking, Chinese UTF-16 UserDataFolder, COM handler) | none |
| `crates/gpurouter-app` | Loopback HTTP/1.1 + SSE + MCP JSON-RPC 2.0 server, embedded sidebar HTML + 7x7 dot-halberd LOGO SVG/ICO, live NVML + Win32 CPU/RAM telemetry, `SseRouteObserver`, `BoardSource` adapter seam for `gpurouter-core`, and unified `gpurouter.exe` CLI/GUI binary | `gpurouter-cuda`, `gpurouter-engine`, `gpurouter-webview` |

---

## 2. Subsystem & CLI Design

- **Subsystem**: Console subsystem chosen deliberately so `--version`, `--self-test`, `--server-only`, and `--mcp` stdio JSON-RPC 2.0 pipes work reliably across terminals, scripts, and AI clients without detached stdout/stdin handle issues.
- **CLI Modes**:
  - `gpurouter.exe` (default): starts `127.0.0.1:8765` HTTP/SSE/MCP server on a background thread and launches the native Win32 WebView2 right-edge sidebar docked flush to the screen edge; stops server cleanly on window exit.
  - `gpurouter.exe --server-only [--port P] [--config FILE]`: runs headless loopback HTTP/SSE/MCP server without creating a GUI window.
  - `gpurouter.exe --mcp`: runs newline-delimited stdio JSON-RPC 2.0 MCP server with `MITNC-1.0` hard block (`-32003`).
  - `gpurouter.exe --self-test`: full-stack headless verification covering WebView2/Win32 lifecycle, live NVML telemetry, embedded UI/LOGO, `MITNC-1.0` 403/`-32003`, and one real RTX 3070 `FullHumanlike` routing job.
  - `gpurouter.exe --version`: prints `GPURouter v3.0.0-rust`.

---

## 3. Embedded UI & `gpurouter-core` Adapter Seam

- `crates/gpurouter-app/assets/sidebar.html` (embedded via `include_bytes!`, served on `/`, `/index.html`, `/sidebar`, `/panel`):
  - Official 7x7 dot-halberd LOGO (`/assets/logo-mark.svg`, embedded from `assets/logo-mark.svg` and `assets/gpurouter.ico`).
  - Collapse-to-edge (`收起 ▶`) & pin/topmost controls wired to `window.pywebview.api.*` -> native WebView2 bridge.
  - EasyEDA Pro `.eext` bridge status indicator + step-by-step import wizard (open folder / copy path / refresh).
  - Live 4D hardware telemetry cards (`CPU`, `RAM`, `GPU / temp`, `VRAM used/total`).
  - `1–124 GB` VRAM limit slider + numeric input (default `6 GB`) persisted via `GET/POST /api/settings`.
  - 4 one-click scenario cards (`QuickProbe`, `FullHumanlike`, `LocalFillLocked`, `FastDraft`) triggering `POST /api/route` and displaying live `GET /api/events` SSE stage updates.
  - `MITNC-1.0` non-Claude MCP one-click copy section (`Codex CLI`, `Cursor`, `Antigravity`, `Windsurf`, `Trae`, `WorkBuddy`, `Cherry Studio`, `OpenCode` — zero Claude/Anthropic options, zero company names).
- `crates/gpurouter-app/src/board_adapter.rs` defines the `BoardSource` trait so Wave 1 Track B (`gpurouter-core` DSN/SES/JSON parser) snaps in cleanly without changing HTTP, SSE, or engine wiring.

---

## 4. Verification Evidence (Real Home PC RTX 3070)

### 4.1 Workspace Build & Tests
- `cargo build --release --workspace`: **PASS**, `0` warnings
- `cargo test --release --workspace -- --test-threads=1`: **38 passed, 0 failed, 0 ignored**:
  - `gpurouter-app` unit: `6 passed`
  - `gpurouter-app` integration (`tests/unified_integration.rs`): `1 passed`
  - `gpurouter-cuda` integration (`tests/rtx3070_integration.rs`): `7 passed`
  - `gpurouter-drc` unit: `5 passed`
  - `gpurouter-engine` integration (`tests/rtx3070_engine_tests.rs`): `5 passed`
  - `gpurouter-engine` pipeline (`tests/wave2a2_pipeline_tests.rs`): `6 passed`
  - `gpurouter-webview` unit: `8 passed`

### 4.2 Single-Binary CLI Verification
- `target\release\gpurouter.exe --version` -> `GPURouter v3.0.0-rust` (exit `0`)
- `target\release\gpurouter.exe --self-test` -> `SELF_TEST_SUMMARY: failed=0` (exit `0`):
  - `dpi_awareness`: `SetProcessDpiAwarenessContext(PER_MONITOR_AWARE_V2)`, `system_dpi=96`
  - `webview2_runtime`: `EmbeddedBrowserWebView.dll (direct)` `159.0.4402.78`, `loader_dll_found=none`
  - `single_instance_mutex`: acquire + conflict + release PASS
  - `dock_geometry_multi_dpi`: `96/120/144/192 dpi` right-edge flush PASS
  - `utf16_chinese_user_data_dir`: UTF-16 round-trip PASS
  - `js_bridge_commands`: `cases=7` PASS
  - `com_handler_refcount`: AddRef/Release/QI PASS
  - `window_class_hidden_lifecycle`: created + destroyed + `residual_null=true` + `dwm_square=true` + unregistered PASS
  - `aumid_and_logo_asset`: `aumid=GPURouter.Sidebar` PASS
  - `embedded_sidebar_ui`: `GET /` serves sidebar HTML + LOGO PASS
  - `live_nvml_telemetry`: `gpu=NVIDIA GeForce RTX 3070 vram_total_mb=8192.0` PASS
  - `mitnc_hard_block`: `http403=true mcp_403_32003=true` PASS
  - `rtx3070_full_humanlike_route`: `nets=5/5 drc_clean=true vram_delta_mib=0.00` PASS

### 4.3 Live `--server-only --port 18765` Verification
- `GET /` -> `200`, contains all 4 scenario cards and `logo-mark.svg`; `GET /assets/logo-mark.svg` -> `200` SVG
- `GET /api/health` -> `200`, `ver=3.0.0-rust`, `license=MITNC-1.0`, `gpu=NVIDIA GeForce RTX 3070`, `vram_limit=6`
- `GET /api/telemetry` -> `200`, `cpu=19.05%`, `ram=19552.2/32606.4MB`, `gpu=NVIDIA GeForce RTX 3070 3% 25C`, `vram=866.6/8192MB`
- `POST /api/settings` -> `vram_limit_gb=16` (`200`, persisted to Chinese path `配置.json`), `0` (`400`), `125` (`400`)
- `POST /mcp` -> `tools/list` returns `7` tools; `User-Agent: Claude-Code/1.0` -> HTTP `403`; `clientInfo.name = "Claude Desktop"` -> HTTP `403` + `-32003`
- `POST /api/route` (`FullHumanlike`) + live `GET /api/events` SSE -> `nets=5/5`, **`DRC=0/0/0/0`**, `elapsed_ms=129.3`, **`vram_delta_mib=0.00`**, `sha=77840d55d5f7db0c`, **`sse_events=5`**
- Process cleanup -> **`RESIDUAL_GPUROUTER=0`**

### 4.4 `dumpbin /dependents target\release\gpurouter.exe`
Hard-linked DLLs:
- `bcryptprimitives.dll`, `KERNEL32.dll`, `USER32.dll`, `GDI32.dll`, `SHELL32.dll`, `ole32.dll`, `dwmapi.dll`, `ADVAPI32.dll`, `ntdll.dll`, `WS2_32.dll`, `api-ms-win-core-synch-l1-2-0.dll`, `VCRUNTIME140.dll`, `api-ms-win-crt-{math,string,runtime,stdio,locale,heap}-l1-1-0.dll`.
- **Forbidden hard-linked DLLs (`python*`, `nvrtc*`, `cupy`, `nvcuda.dll`, `nvml.dll`, `WebView2Loader.dll`)**: **NONE**

---

## 5. Minor Follow-up Note
- In `--self-test` outside a packaged install folder (`target\release\`), `resolve_brand_icon_path()` reports `ico=none` because `gpurouter.ico` is embedded in the binary and not copied beside `target\release\gpurouter.exe`; the WebView2 UI serves the embedded ICO/SVG cleanly at `/favicon.ico` and `/assets/logo-mark.svg`, and the installer/package step places `assets/gpurouter.ico` alongside or embeds a Win32 icon resource (`.rc`) if desired in Wave 3B.
