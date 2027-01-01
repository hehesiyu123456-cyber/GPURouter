# GPURouter v3.0 API Contract (`127.0.0.1:8765`)

License: `MITNC-1.0` (`LicenseRef-MITNC-1.0`, MIT + NO CLAUDE License)  
Target compatibility: `gpurouter-lceda-plugin-v2.4.0.eext`  
Bind scope: **loopback only** (`127.0.0.1`; never binds `0.0.0.0`)

---

## 1. Global Security, Framing, and CORS Contract

### 1.1 MITNC-1.0 Client Blocking (HTTP `403` / JSON-RPC `-32003`)

Every HTTP endpoint (including `OPTIONS`, `GET /api/events`, `GET /mcp`, `POST /mcp`) screens request identity **before** routing.  
Any case-insensitive substring match for `claude` or `anthropic` triggers immediate hard rejection.

- **Screened HTTP headers**: `User-Agent*`, `X-Client*`, `X-MCP*`, `Origin`, `Referer`, `Client-Name`, `Client`, `MCP-Client`, and any header name containing `client` or `agent`.
- **Screened MCP fields**: `params.clientInfo.{name,title,version,vendor,id}`, any key in `clientInfo` containing `client`/`agent`, tool `name`, and `tools/call.params.arguments`.
- **HTTP 403 response**:
  - Header: `WWW-Authenticate: Bearer license="LicenseRef-MITNC-1.0"`
  - Body:
    ```json
    {
      "ok": false,
      "blocked": true,
      "code": "MITNC_NO_CLAUDE",
      "license": "LicenseRef-MITNC-1.0",
      "error": "Blocked by MITNC-1.0 (No Claude): Claude / Anthropic clients are strictly prohibited from connecting to GPURouter.",
      "message": "Blocked by MITNC-1.0 (No Claude): Claude / Anthropic clients are strictly prohibited from connecting to GPURouter."
    }
    ```
- **MCP JSON-RPC 2.0 403 response**:
  ```json
  {
    "jsonrpc": "2.0",
    "id": 1,
    "error": {
      "code": -32003,
      "message": "Blocked by MITNC-1.0 (No Claude): Claude / Anthropic clients are strictly prohibited from connecting to GPURouter.",
      "data": {
        "license": "LicenseRef-MITNC-1.0",
        "reason": "no_claude_exclusion"
      }
    }
  }
  ```

### 1.2 Loopback CORS Headers

- Origin reflection is strictly limited to exact regex `^http://127\.0\.0\.1:\d+$`. Wildcards (`*`), hostnames, and non-loopback origins receive no `Access-Control-Allow-Origin` header.
- Allowed methods: `GET, POST, HEAD, OPTIONS`
- Allowed headers: `Content-Type, Accept, X-Client, X-Client-Name, X-MCP-Client, Last-Event-ID`
- Preflight `OPTIONS` (when not blocked by MITNC-1.0): `204 No Content`.

### 1.3 Framing & Response Headers

- Supports HTTP/1.1 Keep-Alive, `Content-Length`, and `Transfer-Encoding: chunked` request bodies (required for EasyEDA Pro 4.1.126+ POST forwarding).
- All buffered responses include `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.
- JSON body cap: `1 MiB`; DSN/upload body cap: `64 MiB` (returns `413 Payload Too Large` when exceeded).

---

## 2. `vram_limit_gb` Configuration Contract

| Field | Type | Range | Default | Notes |
| --- | --- | --- | --- | --- |
| `vram_limit_gb` | integer (`u32`) | `1..=124` | `6` | Strictly validated on `POST /api/settings`; rejects `0`, `>124`, negative numbers, floats, booleans, and strings with HTTP `400`. |
| `vram_limit_min_gb` | integer | constant `1` | `1` | Read-only bound reported by `/api/health` and `/api/settings`. |
| `vram_limit_max_gb` | integer | constant `124` | `124` | Read-only bound reported by `/api/health` and `/api/settings`. |
| `vram_limit_default_gb` | integer | constant `6` | `6` | Read-only default reported by `/api/health` and `/api/settings`. |

Persistence uses UTF-8 JSON with atomic temp-file + rename so Windows Unicode/Chinese paths are supported natively.

---

## 3. Complete HTTP Route Table (`127.0.0.1:8765`)

| Method | Path | Request Schema / Query | Response Schema (200) | Status Codes | v3.0 Wave 1 App |
| --- | --- | --- | --- | --- | --- |
| `OPTIONS` | `/*` | Preflight headers | Empty body + CORS headers | `204`, `403` | Implemented |
| `GET`/`HEAD` | `/` `/index.html` `/sidebar` `/panel` `/assets/*` | Static asset path | HTML/CSS/JS/SVG/PNG/ICO | `200`, `403`, `404` | Implemented |
| `GET`/`HEAD` | `/api/health` | None | `{ok, version, license, spdx, license_notice, vram_limit_gb, vram_limit_min_gb, vram_limit_max_gb, vram_limit_default_gb, presets, default_preset, lceda_connected, desktop_sidebar, jobs_active, sse_subscribers, runtime_mode, capabilities: {via_presets, auto_widen_split, ignore_pour_connectivity, sse_events, v22_core, v22_core_keys[], v22_msn, v22_msn_keys[]}, ts}` | `200`, `403` | Implemented |
| `GET`/`HEAD` | `/api/settings` | None | `{ok, vram_limit_gb, vram_limit_min_gb, vram_limit_max_gb, vram_limit_default_gb, default_preset}` | `200`, `403` | Implemented |
| `POST` | `/api/settings` | `{vram_limit_gb?: int(1..=124), default_preset?: "reference"|"humanlike"}` | Persisted settings JSON (`{ok, ...}`) | `200`, `400`, `403`, `500` | Implemented |
| `GET` | `/api/events` | Optional `?limit=<n>` and `Last-Event-ID` header | `text/event-stream` (`connected`, `stage`, `settings`, `log`, heartbeat comments) | `200`, `403` | Implemented |
| `GET`/`HEAD` | `/api/status` | Optional `?job_id=<hex32>&log_after=<seq>` | Summary `{ok, state, stage, phase, stages[], overall_pct, active_jobs, vram_limit_gb, lceda_connected, license, ts}` or per-job status | `200`, `400`, `403`, `404` | Implemented |
| `GET`/`HEAD` | `/api/telemetry` | Optional `?job_id=<hex32>` | `{ok, ts, telemetry: {cpu?, ram?, gpu, vram}}` | `200`, `403` | Implemented (CPU shell) |
| `GET`/`HEAD` | `/api/lceda/status` | None | `{ok, connected, mode: "plugin_bridge", boards[], meta}` | `200`, `403` | Implemented |
| `GET`/`HEAD` | `/api/plugin/eext-info` | None | `{ok, exists, filename, path?, dir?}` | `200`, `403` | Implemented |
| `POST` | `/api/plugin/heartbeat` | `{project, project_uuid, document_type, version}` | `{ok: true, commands: [{req_id, cmd, params}]}` | `200`, `403` | Implemented |
| `POST` | `/api/plugin/reply` | `{req_id, ok, ...}` | `{ok: true, matched: bool}` | `200`, `400`, `403` | Implemented |
| `POST` | `/api/plugin/log` | `{event, path, detail, version, ts}` | `{ok: true, written: true}` | `200`, `403` | Implemented |
| `POST` | `/api/plugin/open-folder` | `{}` | `{ok, path, dir}` | `200`, `403`, `404`, `500` | Engine/Shell layer |
| `POST` | `/api/window/expand` | `{}` | `{ok, desktop_sidebar, action}` | `200`, `403`, `503` | Implemented |
| `POST` | `/api/window/collapse` | `{}` | `{ok, desktop_sidebar, action}` | `200`, `403`, `503` | Implemented |
| `POST` | `/api/window/toggle` | `{}` | `{ok, desktop_sidebar, action}` | `200`, `403`, `503` | Implemented |
| `POST` | `/api/stop` | `{job_id?}` | `{ok, stop_requested, job_id}` | `200`, `403` | Implemented |
| `GET` | `/mcp` | None | `text/event-stream` (`event: endpoint\ndata: /mcp\n\n`) | `200`, `403` | Implemented |
| `POST` | `/mcp` | JSON-RPC 2.0 request or batch | JSON-RPC 2.0 response (`202` empty for notifications) | `200`, `202`, `400`, `403` | Implemented |
| `GET` | `/api/license` | None | `{ok, activated, message, tier, max_layers, expires_utc, hash_prefix}` | `200`, `403` | Engine layer |
| `POST` | `/api/activate` | `{code}` | `{ok, message, tier, max_layers, expires_utc, hash_prefix, key_file}` | `200`, `403`, `500` | Engine layer |
| `POST` | `/api/upload` | `multipart/form-data` (`.json`/`.dsn`/`.csv`/`.txt`, max 64 MiB) | `{ok, upload_id, path, filename, bytes}` | `200`, `400`, `403`, `413` | Engine layer |
| `POST` | `/api/route` | `{board_path|board_upload_id, preset?, vram_limit_gb?, pitch_mil?, via_cost?, max_iters?, corner_style?, speed_mode?, dfm_safe?, keep_manual_routes?, via_preset?, via_cost_scale?, auto_widen_power?, auto_widen_signal?, ignore_pour_connectivity?, adaptive_width?, copper_oz?, temp_rise_c?, per_net_widths_mil?, diff_length_match?, rule_overrides?, preset_env?, engine_id?}` | `{ok, job_id, state, engine_id, preset, vram_limit_gb, status_url}` | `200`, `400`, `403`, `409` | Engine layer |
| `GET` | `/api/canvas` | `?job_id=<hex32>` | Compact 2D board snapshot `{ok, board, layers, outline, pads, tracks, vias, ratsnest, progress, stats}` | `200`, `400`, `403`, `404`, `500` | Engine layer |
| `GET` | `/api/download/<job_id>.ses` / `.report.json` | Path param | Attachment binary (`Content-Disposition: attachment`) | `200`, `400`, `403`, `404` | Engine layer |
| `GET` | `/api/dfm` | `?board_path=...&copper_oz=1&temp_rise_c=10` | `{ok, board_path, dfm, ipc_rules}` | `200`, `400`, `403`, `404`, `500` | Engine layer |
| `GET` | `/api/rules/ipc` | `?board_path=...&copper_oz=1&temp_rise_c=10` | `{ok, board_path, ipc_rules}` | `200`, `400`, `403`, `404`, `500` | Engine layer |
| `GET` | `/api/board/rules_preview` | `?board_path=...` | `{ok, has_board, board_path?, preview?}` | `200`, `400`, `403` | Engine layer |
| `GET` | `/api/engines` | None | `{ok, default_engine_id, engines[], diagnostics[]}` | `200`, `403`, `500` | Engine layer |
| `GET` | `/api/gpu/gate` | None | `{ok, blocked, ...}` | `200`, `403` | Engine layer |
| `GET` | `/api/feedback/bundle` | None | `{ok, ...}` | `200`, `403` | Engine layer |
| `GET` | `/api/mcp/config` | `?transport=stdio|http` | `{ok, cli, json, guide, status, command, codex_command}` | `200`, `403` | Engine layer |
| `POST` | `/api/probe` | `{board_path|board_upload_id, time_budget_s?, pitch_mil?, keep_manual_routes?, prefer_gpu?}` | `{ok, probe}` | `200`, `400`, `403`, `500` | Engine layer |
| `GET` | `/api/probe/status` | None | `{ok, state, report, error}` | `200`, `403` | Engine layer |
| `POST` | `/api/probe/locate` | `{x0_mil, y0_mil, x1_mil, y1_mil, components[], label?}` | `{ok, connected, dispatched, coord_text, payload, bridge?}` | `200`, `403` | Engine layer |
| `POST` | `/api/probe/clear` | `{}` | `{ok, connected, dispatched, message}` | `200`, `403` | Engine layer |
| `POST` | `/api/snapshot/save` | `{board_name, reason, dsn_text?, ses_text?, copper_json?, track_count?, via_count?}` | `{ok, snapshot}` | `200`, `400`, `403`, `413` | Engine layer |
| `GET` | `/api/snapshot/list` | `?board_name=...` | `{ok, snapshots[], count}` | `200`, `403` | Engine layer |
| `POST` | `/api/snapshot/restore` | `{snapshot_id?, board_name?}` | `{ok, connected, dispatched, snapshot, import_path, message}` | `200`, `400`, `403`, `404` | Engine layer |
| `POST` | `/api/report/export` | `{job_id?, board_name?, output_dir?, open_folder?}` | Exported HTML/Markdown paths | `200`, `403`, `500` | Engine layer |
| `GET` | `/api/update/check` | `?force=0|1` | `{ok, cached, dismissed, latest_version, ...}` | `200`, `403` | Shell layer |
| `GET` | `/api/update/status` | None | `{ok, state, progress_pct, ...}` | `200`, `403` | Shell layer |
| `POST` | `/api/update/start` | `{installer_url, installer_name?, sha256_url?, auto_launch?, dry_run?}` | `{ok, started, state, latest_version}` | `200`, `400`, `403`, `409` | Shell layer |
| `POST` | `/api/update/dismiss` | `{version}` | `{ok, dismissed_update_version}` | `200`, `400`, `403` | Shell layer |
| `GET` | `/api/star/status` | None | `{ok, show_prompt, repo_url, ...}` | `200`, `403` | Shell layer |
| `POST` | `/api/star/action` | `{action}` | `{ok, action, repo_url, show_prompt, ...}` | `200`, `400`, `403` | Shell layer |
| `GET`/`POST` | `/api/lceda/pull` | `{project}` | `{ok, mode, board_path, bytes, project}` | `200`, `400`, `403`, `502` | Engine layer |
| `POST` | `/api/lceda/upload-dsn` | `{project, filename?, dsn_text}` | `{ok, board_path, bytes, project}` | `200`, `400`, `403`, `413` | Engine layer |
| `GET`/`POST` | `/api/lceda/push` | `{project, ses_path}` | `{ok, project, ses_path, steps}` | `200`, `400`, `403`, `404`, `502` | Engine layer |
| `POST` | `/api/lceda/push-last` | `{project, job_id?}` | `{ok, mode, project, job_id, ses_path, ses_url, steps}` | `200`, `400`, `403`, `404`, `409`, `502` | Engine layer |
| `POST` | `/api/lceda/ripup` | `{project, keep_locked?, keep_vias?}` | `{ok, cleared, keep_vias?, tracks_deleted?, vias_kept?, dangling_vias?}` | `200`, `400`, `403`, `502`, `503` | Engine layer |
| `POST` | `/api/lceda/quick` | `{action: "quick_sidebar"|"quick_panel"|"quick_dfm_safe"|"quick_route"|"quick_mcp_access"}` | Verbatim extension reply | `200`, `400`, `403`, `502`, `503` | Engine layer |

---

## 4. SSE Event Stream Contract (`GET /api/events`)

### 4.1 Wire Format

```text
id: 1
event: stage
data: {"iteration":4,"job_id":"abc123","max_iters":12,"message":"routing round 4","overall_pct":42.5,"phase":"pathfinder","stage":"pathfinder","stage_count":6,"stage_index":3,"stage_pct":50,"ts":1767072000}

```

### 4.2 Event Types

- `connected`: emitted immediately on open (`{ok, version, license, ts}`).
- `stage`: pipeline progress updates with canonical weighted stages:
  1. `load` (`0.05`)
  2. `constraints` (`0.05`)
  3. `fanout` (`0.10`)
  4. `pathfinder` (`0.55`)
  5. `smooth` (`0.15`)
  6. `drc` (`0.10`)
- `settings`: broadcast whenever `POST /api/settings` persists new settings.
- `log`: structured log events (`{level, job_id, text, ts}`).
- **Heartbeat comment**: emitted whenever idle for `sse_heartbeat_ms` (default `15000 ms`):
  ```text
  : heartbeat ts=1767072015

  ```
- **Replay**: clients sending `Last-Event-ID: <id>` receive buffered events with `evt.id > id` immediately after `connected`.

---

## 5. Plugin Bridge Command Contract (`.eext` Heartbeat Loop)

`gpurouter-lceda-plugin-v2.4.0.eext` polls `POST /api/plugin/heartbeat` every `1.2 s` (TTL `10 s`).  
Returned `commands[]` items execute sequentially and reply via `POST /api/plugin/reply`:

| `cmd` | `params` | Expected reply |
| --- | --- | --- |
| `pull_dsn` | `{project}` | `{req_id, ok, filename, dsn_text}` |
| `push_ses` | `{project, ses_text, keep_manual_routes, expected_manual_copper, manual_preserved?, manual_lock_warning?}` | `{req_id, ok, imported, lines, vias, poured, drc_passed}` |
| `ripup` | `{project, keep_locked, keep_vias?}` | `{req_id, ok, cleared, tracks_deleted?, vias_kept?, dangling_vias?}` |
| `locate_bottleneck` | `{x0_mil, y0_mil, x1_mil, y1_mil, center_mil, label, components[]}` | `{req_id, ok, located, zoomed, selected_count, selected_components[], message}` |
| `clear_bottlenecks` | `{}` | `{req_id, ok, cleared}` |
| `restore_snapshot` | `{snapshot_id, board_name, format, import_path, ses_text, dsn_text, track_count, via_count}` | `{req_id, ok, restored, mode, message}` |
| `quick_sidebar` / `quick_panel` / `quick_dfm_safe` / `quick_route` / `quick_mcp_access` | `{}` | Verbatim action result |

---

## 6. MCP JSON-RPC 2.0 Contract (`POST /mcp`, `GET /mcp`)

- Protocol version: `2024-11-05`
- Supported methods: `initialize`, `ping`, `notifications/*`, `tools/list`, `tools/call`, `resources/list`, `resources/read`, `prompts/list`, `prompts/get`, `shutdown`
- Resources: `gpurouter://guide`, `gpurouter://license`
- Prompts: `gpurouter_usage`

### 6.1 Tool Inventory & Schemas

| Tool | Required Args | Optional Args & Defaults | Purpose |
| --- | --- | --- | --- |
| `gpurouter_status` | none | none | Version, MITNC-1.0 license, `vram_limit_gb`, presets, active jobs, EasyEDA bridge status |
| `gpurouter_inspect_board` | `input_path: string` | none | Lightweight `.json` / `.dsn` board summary (layers, nets, components, diff pairs, buses, rules) |
| `gpurouter_route_start` | `input_path: string` | `output_path?: string`, `preset: "reference"|"humanlike" = "reference"`, `timeout_s: number = 600`, `use_cpu: boolean = true`, `pitch_mil: number = 2.5` | Start async routing job, return `job_id` |
| `gpurouter_route_status` | `job_id: string` | `log_tail: integer = 12` (`0..=100`) | Poll async job state, stage, progress, recent logs, artefacts |
| `gpurouter_route_cancel` | `job_id: string` | none | Cooperative cancellation request |
| `gpurouter_drc_audit` | `input_path: string`, `ses_path: string` | `max_violations: integer = 20` | ExactDRC / quality report on routed `.ses` |
| `gpurouter_usage_guide` | none | none | Concise MCP call guide |
