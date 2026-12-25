/**
 * GPURouter LCEDA native bridge extension (source).
 *
 * Uses official EasyEDA Pro 4.x `eda.*` APIs natively (zero external CLI):
 *   - Export board: `eda.pcb_ManufactureData.getDsnFile('board')`
 *   - Write back:   `eda.pcb_Document.clearRouting('all')`
 *                   + `eda.pcb_Document.importAutoRouteSesFile(file)`
 *                   + `eda.pcb_PrimitivePour.rebuildAllCopperRegions()`
 *                   + `eda.pcb_Drc.check(true, false, false)`
 *   - Live bridge:  background heartbeat & command poll to `127.0.0.1:8765`
 *                   so the right-edge desktop sidebar works with one click.
 *
 * SPDX-License-Identifier: LicenseRef-MITNC-1.0
 */

interface EdaHost {
  sys_Message?: { showToastMessage(message: string, kind?: string, duration?: number): void };
  sys_Dialog?: { showInformationMessage(message: string, title?: string): void };
  sys_ClientUrl?: {
    request(
      url: string,
      method?: string,
      data?: string | Blob | FormData | URLSearchParams,
      options?: { headers?: Record<string, string>; integrity?: string },
      succeedCallFn?: (response: unknown) => void,
    ): Promise<ClientUrlReply>;
  };
  sys_IFrame?: {
    openIFrame(
      htmlFileName: string,
      width?: number,
      height?: number,
      id?: string,
      props?: {
        title?: string;
        maximizeButton?: boolean;
        minimizeButton?: boolean;
        grayscaleMask?: boolean;
      },
    ): Promise<boolean>;
  };
  sys_Window?: { getViewportSize(): { width: number; height: number } | null };
  dmt_Project?: { getCurrentProjectInfo(): Promise<ProjectInfo | null> };
  dmt_SelectControl?: { getCurrentDocumentInfo(): Promise<DocumentInfo | null> };
  pcb_ManufactureData?: { getDsnFile(fileName?: string): Promise<File | null> };
  pcb_Document?: {
    clearRouting(scope?: string): Promise<unknown>;
    importAutoRouteSesFile(file: File): Promise<unknown>;
  };
  pcb_PrimitiveLine?: { getAll(): Promise<unknown[]> };
  pcb_PrimitiveVia?: { getAll(): Promise<unknown[]> };
  pcb_PrimitivePour?: { rebuildAllCopperRegions(): Promise<unknown[]> };
  pcb_Drc?: { check(show?: boolean, strict?: boolean, verbose?: boolean): Promise<unknown> };
}

type ClientUrlReply =
  | { status?: number; text(): Promise<string> }
  | { status?: number; responseText?: string; body?: string; data?: unknown }
  | string;

interface ProjectInfo {
  uuid?: string;
  name?: string;
  friendlyName?: string;
}

interface DocumentInfo {
  uuid?: string;
  projectUuid?: string;
  documentType?: string;
  tabId?: string;
}

interface ProjectRef {
  name: string;
  uuid: string;
  documentType: string;
  source: string;
}

interface HttpResponse {
  ok: boolean;
  status: number;
  data: Record<string, unknown>;
  rawText?: string;
}

type Json = Record<string, any>;

declare const eda: EdaHost | undefined;

const VERSION = "2.0.0-beta";
const BASE_DEFAULT = "http://127.0.0.1:8765";
const PANEL_IFRAME = "/iframe/panel.html";
const PANEL_IFRAME_ID = "gpurouter-panel";
const PANEL_TITLE = "GPURouter 布线面板";
const PANEL_WIDTH = 640;
const PANEL_HEIGHT = 820;
const PANEL_VIEW_MARGIN = 120;
const POLL_MS = 1500;
const MAX_POLLS = 1200;
const HEARTBEAT_MS = 1200;

let bridgeTimer: ReturnType<typeof setInterval> | null = null;
let bridgeBusy = false;

function baseUrl(): string {
  return BASE_DEFAULT;
}

function host(): EdaHost | null {
  return typeof eda !== "undefined" && eda ? eda : null;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function describeError(error: unknown): string {
  const raw = messageOf(error);
  if (/外部交互权限/.test(raw)) {
    return "扩展的「允许外部交互」没有打开。\n"
      + "请到 扩展管理器 → 已安装 → 选中「GPURouter 布线桥接」→ 配置，勾选「允许外部交互」后再试。";
  }
  if (/无法被正确处理|Failed to fetch|ECONNREFUSED/i.test(raw)) {
    return `连不上本地服务（端口 8765）。请先双击桌面「GPURouter」启动桌面侧边栏，再重新操作。\n${raw}`;
  }
  return raw;
}

function toast(message: string, kind = "info"): void {
  const api = host();
  try {
    if (api?.sys_Message) {
      api.sys_Message.showToastMessage(String(message), kind, 5);
      return;
    }
  } catch {
    /* ignore */
  }
  console.log(`[GPURouter] ${message}`);
}

function dialog(message: string, title = "GPURouter"): void {
  const api = host();
  try {
    if (api?.sys_Dialog) {
      api.sys_Dialog.showInformationMessage(String(message), title);
      return;
    }
  } catch {
    /* ignore */
  }
  toast(message);
}

function logEvent(event: string, path: string, detail: string): void {
  const payload: Json = { event, path, detail, version: VERSION, ts: Date.now() };
  console.log(`[GPURouter][eext-log] ${JSON.stringify(payload)}`);
  try {
    httpRequest("POST", `${baseUrl()}/api/plugin/log`, payload, 3000).catch(() => {});
  } catch {
    /* ignore */
  }
}

function httpRequest(
  method: string,
  url: string,
  body: Json | null,
  _timeoutMs: number,
): Promise<HttpResponse> {
  const verb = String(method || "GET").toUpperCase();
  const hasBody = body !== null && body !== undefined;
  const payload = hasBody ? JSON.stringify(body) : undefined;
  const client = host()?.sys_ClientUrl;
  if (!client || typeof client.request !== "function") {
    return Promise.reject(new Error("EDA 沙箱没有 eda.sys_ClientUrl.request"));
  }
  const options = hasBody ? { headers: { "Content-Type": "application/json" } } : undefined;
  let call: Promise<ClientUrlReply>;
  try {
    call = client.request(url, verb, payload, options);
  } catch (error) {
    return Promise.reject(error);
  }
  return Promise.resolve(call).then(
    (reply: ClientUrlReply): HttpResponse | Promise<HttpResponse> => parseReply(reply),
    (error: unknown) => Promise.reject(error),
  );
}

function parseReply(reply: ClientUrlReply): HttpResponse | Promise<HttpResponse> {
  let status = 200;
  let text = "";
  if (typeof reply === "string") {
    text = reply;
  } else if (reply && typeof reply.text === "function") {
    status = Number(reply.status) || 200;
    return (reply as { text(): Promise<string> }).text().then((body) => parseResponse(status, body));
  } else if (reply && typeof reply === "object") {
    const obj = reply as Record<string, unknown>;
    status = Number(obj.status) || 200;
    if (typeof obj.responseText === "string") text = obj.responseText;
    else if (typeof obj.body === "string") text = obj.body;
    else if (typeof obj.data === "string") text = obj.data;
    else if (obj.data !== undefined && obj.data !== null) text = JSON.stringify(obj.data);
    else text = JSON.stringify(obj);
  }
  return parseResponse(status, text);
}

function parseResponse(status: number, text: string): HttpResponse {
  let data: Json;
  try {
    data = JSON.parse(text);
  } catch {
    data = { raw: String(text || "").slice(0, 2000) };
  }
  return { ok: status >= 200 && status < 300, status, data, rawText: text };
}

function apiGet(path: string): Promise<Json> {
  return httpRequest("GET", `${baseUrl()}${path}`, null, 30000).then((r) => r.data);
}

function apiGetText(path: string): Promise<string> {
  return httpRequest("GET", `${baseUrl()}${path}`, null, 30000).then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return String(r.rawText || "");
  });
}

function apiPost(path: string, body: Json): Promise<Json> {
  return httpRequest("POST", `${baseUrl()}${path}`, body, 60000).then((r) => r.data);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function resolveProject(): Promise<ProjectRef> {
  const found: ProjectRef = { name: "", uuid: "", documentType: "pcb", source: "" };
  const api = host();
  try {
    const project = await api?.dmt_Project?.getCurrentProjectInfo();
    if (project) {
      found.name = String(project.friendlyName || project.name || "");
      found.uuid = String(project.uuid || "");
      found.source = "eda.dmt_Project";
    }
  } catch {
    /* ignore */
  }
  try {
    const doc = await api?.dmt_SelectControl?.getCurrentDocumentInfo();
    if (doc) {
      if (!found.uuid) found.uuid = String(doc.projectUuid || "");
      if (doc.documentType) found.documentType = String(doc.documentType);
    }
  } catch {
    /* ignore */
  }
  return found;
}

function requireProject(project: ProjectRef): string {
  if (!project.name) {
    throw new Error("未找到已打开的嘉立创 PCB 工程。请先在嘉立创 EDA 专业版打开 PCB 文档。");
  }
  return project.name;
}

async function exportDsnNative(): Promise<{ name: string; dsnText: string }> {
  const api = host();
  const fn = api?.pcb_ManufactureData?.getDsnFile;
  if (typeof fn !== "function") {
    throw new Error("当前嘉立创 EDA 版本不支持 pcb_ManufactureData.getDsnFile");
  }
  const file = await fn.call(api?.pcb_ManufactureData, "board");
  if (!file) {
    throw new Error("导出 DSN 失败：请确认当前处于 PCB 编辑视图。");
  }
  const text = await file.text();
  if (!text || text.trim().length < 20) {
    throw new Error("导出的 DSN 为空，请确认当前 PCB 含有元件和网络。");
  }
  return { name: String(file.name || "board.dsn"), dsnText: text };
}

async function applySesNative(sesText: string): Promise<Json> {
  const api = host();
  if (!api?.pcb_Document?.importAutoRouteSesFile) {
    throw new Error("当前嘉立创 EDA 版本不支持 pcb_Document.importAutoRouteSesFile");
  }
  if (api.pcb_Document.clearRouting) {
    await api.pcb_Document.clearRouting("all");
  }
  const file = new File([sesText], "gpurouter.ses", { type: "text/plain" });
  const imported = await api.pcb_Document.importAutoRouteSesFile(file);
  let lines = 0;
  let vias = 0;
  let poured = 0;
  let drcPassed: unknown = null;
  try { lines = (await api.pcb_PrimitiveLine?.getAll())?.length || 0; } catch { /* ignore */ }
  try { vias = (await api.pcb_PrimitiveVia?.getAll())?.length || 0; } catch { /* ignore */ }
  try { poured = (await api.pcb_PrimitivePour?.rebuildAllCopperRegions())?.length || 0; } catch { /* ignore */ }
  try { drcPassed = await api.pcb_Drc?.check(true, false, false); } catch { /* ignore */ }
  return { ok: true, imported: !!imported, lines, vias, poured, drc_passed: drcPassed };
}

async function ripupNative(): Promise<Json> {
  const api = host();
  if (!api?.pcb_Document?.clearRouting) {
    throw new Error("当前嘉立创 EDA 版本不支持 pcb_Document.clearRouting");
  }
  await api.pcb_Document.clearRouting("all");
  return { ok: true, cleared: true };
}

async function executeBridgeCommand(cmd: Json): Promise<void> {
  const reqId = String(cmd.req_id || "");
  const name = String(cmd.cmd || "");
  const params: Json = (cmd.params as Json) || {};
  if (!reqId) return;
  try {
    if (name === "pull_dsn") {
      const exp = await exportDsnNative();
      await apiPost("/api/plugin/reply", {
        req_id: reqId, ok: true, filename: exp.name, dsn_text: exp.dsnText,
      });
      return;
    }
    if (name === "push_ses") {
      const res = await applySesNative(String(params.ses_text || ""));
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    if (name === "ripup") {
      const res = await ripupNative();
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    await apiPost("/api/plugin/reply", {
      req_id: reqId, ok: false, error: "unknown_command", message: `未知命令：${name}`,
    });
  } catch (error) {
    try {
      await apiPost("/api/plugin/reply", {
        req_id: reqId, ok: false, error: "command_failed", message: messageOf(error),
      });
    } catch {
      /* ignore */
    }
  }
}

async function heartbeatTick(): Promise<void> {
  if (bridgeBusy) return;
  bridgeBusy = true;
  try {
    const proj = await resolveProject();
    const res = await apiPost("/api/plugin/heartbeat", {
      project: proj.name,
      project_uuid: proj.uuid,
      document_type: proj.documentType || "pcb",
      version: VERSION,
    });
    const cmds = Array.isArray(res?.commands) ? (res.commands as Json[]) : [];
    for (const cmd of cmds) {
      await executeBridgeCommand(cmd);
    }
  } catch {
    /* desktop engine offline; silent retry on next tick */
  } finally {
    bridgeBusy = false;
  }
}

function startBridgeLoop(): void {
  if (bridgeTimer !== null) return;
  try {
    heartbeatTick();
    bridgeTimer = setInterval(() => { heartbeatTick(); }, HEARTBEAT_MS);
  } catch {
    /* ignore */
  }
}

function stopBridgeLoop(): void {
  if (bridgeTimer !== null) {
    clearInterval(bridgeTimer);
    bridgeTimer = null;
  }
}

const PANEL_CANDIDATES: string[] = [
  "/iframe/panel.html", "iframe/panel.html", "./iframe/panel.html",
  "/dist/panel.html", "dist/panel.html",
  "/panel.html", "panel.html", "./panel.html",
];

async function openSidebar(): Promise<Json> {
  startBridgeLoop();
  try {
    const res = await apiPost("/api/window/expand", {});
    if (res && res.ok) {
      toast("已展开右侧 GPURouter 伴随侧边栏");
      return { ok: true, mode: "desktop_sidebar" };
    }
  } catch {
    /* desktop shell not running */
  }
  toast("未检测到桌面侧边栏，正在打开 EDA 内置面板（建议双击桌面 GPURouter 图标启动侧边栏）", "warn");
  return openPanel();
}

async function openPanel(): Promise<Json> {
  startBridgeLoop();
  const api = host();
  const attempts: string[] = [];
  let result = "unavailable";
  let detail = "";
  let width = PANEL_WIDTH;
  let height = PANEL_HEIGHT;
  try {
    const view = api?.sys_Window?.getViewportSize();
    if (view && view.width > 0 && view.height > 0) {
      width = Math.max(320, Math.min(PANEL_WIDTH, view.width - PANEL_VIEW_MARGIN));
      height = Math.max(240, Math.min(PANEL_HEIGHT, view.height - PANEL_VIEW_MARGIN));
    }
  } catch {
    /* ignore */
  }
  width = Math.floor(width);
  height = Math.floor(height);

  if (!api?.sys_IFrame || typeof api.sys_IFrame.openIFrame !== "function") {
    detail = "EDA 没有提供 sys_IFrame.openIFrame";
    attempts.push(`REJECT ${detail}`);
  } else {
    for (const candidate of PANEL_CANDIDATES) {
      try {
        const opened = await api.sys_IFrame.openIFrame(
          candidate, width, height, PANEL_IFRAME_ID,
          { title: PANEL_TITLE, maximizeButton: true, minimizeButton: true },
        );
        attempts.push(`${opened ? "OK" : "REJECT"} ${candidate}`);
        if (opened) {
          result = "sys_IFrame.openIFrame(package-html)";
          detail = `html=${candidate}; id=${PANEL_IFRAME_ID}; size=${width}x${height}`
            + `; attempts=${attempts.join(" | ")}`;
          break;
        }
      } catch (error) {
        attempts.push(`REJECT ${candidate}: ${messageOf(error)}`);
      }
    }
  }
  if (result === "unavailable") detail = attempts.join(" | ");

  logEvent("panel_open", result, detail);
  if (result === "unavailable") {
    dialog(
      "无法在 EDA 内打开布线面板。扩展包可能不完整，请重新安装 GPURouter 扩展。\n" + detail,
      "GPURouter",
    );
  }
  return { ok: result !== "unavailable", path: result, detail };
}

async function uploadCurrentBoard(project: string): Promise<Json> {
  const exp = await exportDsnNative();
  return apiPost("/api/lceda/upload-dsn", {
    project,
    filename: exp.name,
    dsn_text: exp.dsnText,
  });
}

export async function dfmSafe(): Promise<Json> {
  startBridgeLoop();
  try {
    const project = requireProject(await resolveProject());
    const pull = await uploadCurrentBoard(project);
    if (!pull.ok || !pull.board_path) {
      throw new Error(`拉取板卡快照失败：${pull.message || "unknown"}`);
    }
    const report = await apiGet(`/api/dfm?board_path=${encodeURIComponent(String(pull.board_path))}`);
    if (!report.ok) throw new Error(`DFM 体检失败：${report.message || "unknown"}`);
    const data: Json = (report.dfm as Json) || {};
    const lines = [
      `工程：${project}`,
      `工艺档位：${data.tier || "-"} / ${data.layer_count || 0} 层`,
      `规则体检：${data.ok ? "全部达标" : `发现 ${data.violation_count} 项低于工厂底线`}`,
    ];
    const recommendations: Json = (data.recommendations as Json) || {};
    for (const key of Object.keys(recommendations)) {
      lines.push(`  · ${key} → ${recommendations[key]}`);
    }
    lines.push("布线时将自动向上收敛这些规则（只抬升、不下调）。");
    dialog(lines.join("\n"), "DFM-Safe 体检结论");
    logEvent("dfm_safe", "ok", `project=${project}; violations=${data.violation_count || 0}`);
    return { ok: true, project, report: data };
  } catch (error) {
    const message = describeError(error);
    dialog(`DFM-Safe 体检失败：\n${message}`, "GPURouter");
    logEvent("dfm_safe", "error", messageOf(error));
    return { ok: false, error: message };
  }
}

export async function route(): Promise<Json> {
  startBridgeLoop();
  let project = "";
  let jobId = "";
  try {
    project = requireProject(await resolveProject());
    toast(`正在导出板图：${project}`);
    const pull = await uploadCurrentBoard(project);
    if (!pull.ok || !pull.board_path) {
      throw new Error(`导出失败：${pull.message || "unknown"}`);
    }

    let overrides: Json | null = null;
    try {
      const audit = await apiGet(`/api/dfm?board_path=${encodeURIComponent(String(pull.board_path))}`);
      if (audit.ok && audit.dfm) overrides = ((audit.dfm as Json).recommendations as Json) || null;
    } catch {
      /* engine applies its own DFM floor even if audit is absent */
    }

    const started = await apiPost("/api/route", {
      board_path: pull.board_path,
      project,
      preset: "humanlike",
      speed_mode: "quality",
      corner_style: "45",
      dfm_safe: true,
      max_iters: 12,
      rule_overrides: overrides,
    });
    if (!started.ok || !started.job_id) {
      throw new Error(`启动布线失败：${started.message || "unknown"}`);
    }
    jobId = String(started.job_id);
    logEvent("route_start", "ok", `job=${jobId}; project=${project}`);

    await openSidebar();

    let snapshot: Json | null = null;
    for (let index = 0; index < MAX_POLLS; index += 1) {
      await sleep(POLL_MS);
      const state = await apiGet(`/api/status?job_id=${encodeURIComponent(jobId)}`);
      if (!state.ok) continue;
      snapshot = state;
      if (state.state === "done" || state.state === "error") break;
    }
    if (!snapshot) throw new Error("状态轮询超时，未取得任务结果");
    if (snapshot.state !== "done") {
      throw new Error(`布线未成功：${snapshot.error || snapshot.state}`);
    }

    const sesText = await apiGetText(`/api/download/${encodeURIComponent(jobId)}.ses`);
    const pushed = await applySesNative(sesText);

    dialog([
      `布线完成：${jobId.slice(0, 8)}`,
      `布通率：${snapshot.completion_pct || 0}%`,
      `已回写画布（走线 ${pushed.lines || 0} 条 · 过孔 ${pushed.vias || 0} 个）并重建铺铜。`,
    ].join("\n"), "GPURouter 布线完成");
    logEvent("route_done", "ok", `job=${jobId}; completion=${snapshot.completion_pct || 0}`);
    return { ok: true, job_id: jobId, status: snapshot, push: pushed };
  } catch (error) {
    const message = describeError(error);
    dialog(`布线失败：\n${message}`, "GPURouter");
    logEvent("route", "error", `job=${jobId}; ${messageOf(error)}`);
    return { ok: false, error: message, job_id: jobId };
  }
}

export async function openMcpAccess(): Promise<Json> {
  const opened = await openPanel();
  if (opened.ok) {
    logEvent("mcp_access", "ok", "MITNC-1.0 AI/MCP drawer in panel");
  }
  return opened;
}

export function about(): Json {
  dialog(
    `GPURouter 布线桥接插件 v${VERSION}\n引擎：${BASE_DEFAULT}\n许可：MITNC-1.0 (MIT + NO CLAUDE License)，禁止一切 Claude / Anthropic 接入`,
    "About GPURouter",
  );
  return { ok: true, version: VERSION };
}

export function activate(_status?: unknown, _arg?: unknown): Json {
  startBridgeLoop();
  logEvent("activate", "ok", "extension loaded");
  return { ok: true, version: VERSION };
}

export function deactivate(): Json {
  stopBridgeLoop();
  logEvent("deactivate", "ok", "extension unloaded");
  return { ok: true };
}

export { dfmSafe, route, openSidebar, openPanel, openMcpAccess, about };
