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
  dmt_EditorControl?: {
    zoomToRegion?(left: number, right: number, top: number, bottom: number, tabId?: string): Promise<boolean> | boolean;
    zoomToSelectedPrimitives?(tabId?: string): Promise<boolean> | boolean;
  };
  pcb_SelectControl?: {
    clearSelected?(): Promise<unknown> | unknown;
    doSelectPrimitives?(primitiveIds: string | string[]): Promise<boolean> | boolean;
    getAllSelectedPrimitives_PrimitiveId?(): Promise<string[]> | string[];
  };
  pcb_PrimitiveComponent?: {
    getAll?(layer?: number, primitiveLock?: boolean): Promise<Array<Record<string, any>>>;
    getAllPrimitiveId?(): Promise<string[]>;
  };
  pcb_ManufactureData?: { getDsnFile(fileName?: string): Promise<File | null> };
  pcb_Document?: {
    clearRouting(scope?: string): Promise<unknown>;
    importAutoRouteSesFile(file: File): Promise<unknown>;
  };
  pcb_PrimitiveLine?: {
    getAll(): Promise<unknown[]>;
    delete?(targets: unknown): Promise<unknown>;
  };
  pcb_PrimitiveVia?: { getAll(): Promise<unknown[]> };
  pcb_PrimitivePad?: { getAll?(): Promise<unknown[]> };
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

const VERSION = "2.4.0";
const BASE_DEFAULT = "http://127.0.0.1:8765";
const PANEL_IFRAME = "/iframe/panel.html";
const PANEL_IFRAME_ID = "gpurouter-panel";
const PANEL_TITLE = "GPURouter 布线面板";
const PANEL_WIDTH = 640;
const PANEL_HEIGHT = 820;
const PANEL_VIEW_MARGIN = 120;
const POLL_MS = 1500;
//: No hard cap on the wait: a large board can legitimately run for hours
//: (the panel/sidebar polls without a limit too).  A real failure sets
//: `state === "error"`; while `state` is still `routing` the job is alive
//: and the old 1200 x 1.5 s = 30 min cap turned a running job into a fake
//: "布线未成功：routing" error.  `POLL_WARN_POLLS` only nudges the console.
const POLL_WARN_POLLS = 120;
const HEARTBEAT_MS = 1200;

let bridgeTimer: ReturnType<typeof setInterval> | null = null;
//: Two independent guards: `heartbeatBusy` only protects the heartbeat POST
//: itself (so it keeps firing while a long routing command runs), and
//: `commandBusy` serialises command execution.  Sharing one flag made the
//: heartbeat stop for the whole routing run and the sidebar fell back to
//: "waiting for EasyEDA".
let heartbeatBusy = false;
let commandBusy = false;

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
      // Some EDA builds only carry the board name on the document info.
      if (!found.name) {
        const docName = String((doc as Json).name || (doc as Json).title || (doc as Json).documentName || "");
        if (docName) {
          found.name = docName;
          found.source = found.source || "eda.dmt_SelectControl";
        }
      }
    }
  } catch {
    /* ignore */
  }
  // dmt_Project returns an empty project in the real EasyEDA Pro editor; the
  // DSN export is the path `route()` already proved returns the real board
  // name (e.g. "Teensy 4.1..." / "PCB1").  Use it as the verified fallback.
  if (!found.name && typeof api?.pcb_ManufactureData?.getDsnFile === "function") {
    try {
      const file = await api.pcb_ManufactureData.getDsnFile("board");
      const dsnName = String((file as Json | null)?.name || "");
      if (dsnName) {
        found.name = dsnName.replace(/\.dsn$/i, "") || dsnName;
        found.source = "eda.pcb_ManufactureData.getDsnFile";
      }
    } catch {
      /* not in PCB view or export failed: fall through to the stable label */
    }
  }
  // Never hand the sidebar an empty project: a live extension means the
  // sidebar must stay unlocked.  The fixed fallback label is intentionally
  // stable so the sidebar can recognise it (see `applyLceda`).
  if (!found.name) {
    found.name = "当前 PCB";
    found.source = "fallback";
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

interface SesApplyOptions {
  keepManualRoutes?: boolean;
  expectedManualCopper?: boolean;
  manualPreserved?: boolean;
  manualLockWarning?: string;
  dsnText?: string;
  skipAutoSnapshot?: boolean;
}

interface SesValidationResult {
  ok: boolean;
  reason: string;
  wires: number;
  vias: number;
  totalCopper: number;
  dsnManualCopper: number;
}

function countDsnManualCopper(dsnText: string): number {
  const src = String(dsnText || "");
  if (!src) return 0;
  const match = /\(\s*wiring\b/i.exec(src);
  if (!match) return 0;
  const tail = src.slice(match.index);
  const wires = (tail.match(/\(\s*wire\b/gi) || []).length;
  const vias = (tail.match(/\(\s*via\b/gi) || []).length;
  return wires + vias;
}

function countSesCopper(sesText: string): { wires: number; vias: number } {
  const src = String(sesText || "");
  if (!src) return { wires: 0, vias: 0 };
  const wires = (src.match(/\(\s*(?:wire|path)\b/gi) || []).length;
  const vias = (src.match(/\(\s*via\b/gi) || []).length;
  return { wires, vias };
}

function validateSesBeforeApply(sesText: string, opts?: SesApplyOptions): SesValidationResult {
  const src = String(sesText || "").trim();
  const options = opts || {};
  const keepManual = options.keepManualRoutes !== false;
  const dsnManual = countDsnManualCopper(options.dsnText || "");
  const emptyRes = (reason: string, wires = 0, vias = 0): SesValidationResult => ({
    ok: false, reason, wires, vias, totalCopper: wires + vias, dsnManualCopper: dsnManual,
  });

  if (!src || src.length < 20) {
    return emptyRes("SES 文件为空或过短，已阻止清空画布以保护现有走线。");
  }
  if (!/\(\s*routes\b/i.test(src) || !/\(\s*network_out\b/i.test(src)) {
    return emptyRes("SES 格式异常（缺少 routes 或 network_out 段），已阻止清空画布以保护现有走线。");
  }

  const copper = countSesCopper(src);
  const totalCopper = copper.wires + copper.vias;

  if (options.manualPreserved === false) {
    return emptyRes(
      options.manualLockWarning || "服务端检测到人工走线未完整保留，已阻止清空画布以保护现有铜皮。",
      copper.wires, copper.vias,
    );
  }
  if (keepManual && options.manualLockWarning && options.manualPreserved !== true) {
    return emptyRes(options.manualLockWarning, copper.wires, copper.vias);
  }

  const expectsManual = Boolean(options.expectedManualCopper) || dsnManual > 0;
  if (keepManual && expectsManual && totalCopper === 0) {
    return emptyRes(
      "检测到工程原有人工走线/过孔，但待回写 SES 不含任何走线或过孔记录，已阻止 clearRouting 以防止误删。",
      copper.wires, copper.vias,
    );
  }

  return {
    ok: true, reason: "", wires: copper.wires, vias: copper.vias,
    totalCopper, dsnManualCopper: dsnManual,
  };
}

async function captureAndSaveSnapshot(reason: string): Promise<boolean> {
  const api = host();
  try {
    const proj = await resolveProject();
    let trackCount = 0;
    let viaCount = 0;
    try { trackCount = (await api?.pcb_PrimitiveLine?.getAll())?.length || 0; } catch { /* ignore */ }
    try { viaCount = (await api?.pcb_PrimitiveVia?.getAll())?.length || 0; } catch { /* ignore */ }
    let dsnText = "";
    try {
      const exp = await exportDsnNative();
      dsnText = exp.dsnText || "";
    } catch {
      /* ignore DSN export failure; still save copper metadata */
    }
    const payload: Json = {
      board_name: proj.name || "board",
      reason,
      track_count: trackCount,
      via_count: viaCount,
    };
    if (dsnText) payload.dsn_text = dsnText;
    else payload.copper_json = { track_count: trackCount, via_count: viaCount };
    const res = await apiPost("/api/snapshot/save", payload);
    if (!res || !res.ok) {
      logEvent("snapshot_save_warn", reason, String((res && res.message) || "save returned non-ok"));
      return false;
    }
    return true;
  } catch (error) {
    logEvent("snapshot_save_warn", reason, messageOf(error));
    return false;
  }
}

async function applySesNative(sesText: string, opts?: SesApplyOptions): Promise<Json> {
  const api = host();
  if (!api?.pcb_Document?.importAutoRouteSesFile) {
    throw new Error("当前嘉立创 EDA 版本不支持 pcb_Document.importAutoRouteSesFile");
  }
  const check = validateSesBeforeApply(sesText, opts);
  if (!check.ok) {
    logEvent("push_ses_blocked", "safety_guard", check.reason);
    throw new Error(check.reason);
  }
  if (!opts?.skipAutoSnapshot && api.pcb_Document.clearRouting) {
    await captureAndSaveSnapshot("before_apply_ses");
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

/** Endpoints of a track record, tolerating the field-name variants seen in
 * EasyEDA primitive payloads.  Unparseable records simply yield no points. */
function lineEndpoints(rec: any): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  const push = (x: any, y: any) => {
    const nx = Number(x), ny = Number(y);
    if (Number.isFinite(nx) && Number.isFinite(ny)) pts.push([nx, ny]);
  };
  if (!rec || typeof rec !== "object") return pts;
  push(rec.startX ?? rec.sx ?? rec.x1, rec.startY ?? rec.sy ?? rec.y1);
  push(rec.endX ?? rec.ex ?? rec.x2, rec.endY ?? rec.ey ?? rec.y2);
  const s = rec.start ?? rec.p1;
  if (s && typeof s === "object") push(s.x, s.y);
  const e = rec.end ?? rec.p2;
  if (e && typeof e === "object") push(e.x, e.y);
  return pts;
}

/** First finite (x, y) of a primitive using the given candidate key names. */
function primPoint(rec: any, xKeys: string[], yKeys: string[]): [number, number] | null {
  if (!rec || typeof rec !== "object") return null;
  let x = NaN, y = NaN;
  for (const k of xKeys) { const n = Number(rec[k]); if (Number.isFinite(n)) { x = n; break; } }
  for (const k of yKeys) { const n = Number(rec[k]); if (Number.isFinite(n)) { y = n; break; } }
  return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
}

function samePoint(a: [number, number], b: [number, number]): boolean {
  return Math.abs(a[0] - b[0]) <= 1e-6 && Math.abs(a[1] - b[1]) <= 1e-6;
}

/**
 * Clear routed copper.
 *
 * - Default (`keep_vias` falsy): `pcb_Document.clearRouting('all')` — tracks
 *   and vias alike, exactly as before this feature existed.
 * - `keep_vias=true`: delete routed tracks only via
 *   `pcb_PrimitiveLine.delete(...)`; every via stays on the board.  Locked
 *   tracks are kept unless `keep_locked=false` (then a best-effort second
 *   delete pass runs; locked primitives may still refuse deletion, which is
 *   reported).  Lines without a recognizable id are skipped and counted, and
 *   when the payloads carry net info only net-bearing lines are deleted so
 *   silkscreen / board-outline lines survive.  The pre-clear snapshot is
 *   saved first, exactly like the default path.
 *   Returns per-object counts, including how many kept vias are now dangling
 *   (touching neither a remaining track endpoint nor a pad) so the user can
 *   decide whether to clean them up.  If the EDA build lacks the per-object
 *   delete API the command refuses to fall back to clearRouting (that would
 *   delete the vias it promised to keep) and reports `keep_vias_unsupported`.
 */
async function ripupNative(params?: Json): Promise<Json> {
  const api = host();
  const keepVias = !!params && params.keep_vias === true;
  if (!keepVias) {
    if (!api?.pcb_Document?.clearRouting) {
      throw new Error("当前嘉立创 EDA 版本不支持 pcb_Document.clearRouting");
    }
    await captureAndSaveSnapshot("before_ripup");
    await api.pcb_Document.clearRouting("all");
    return { ok: true, cleared: true };
  }
  const lineApi = api?.pcb_PrimitiveLine;
  if (!lineApi || typeof lineApi.getAll !== "function" || typeof lineApi.delete !== "function") {
    logEvent("ripup_keep_vias_warn", "api_missing", "pcb_PrimitiveLine.delete unavailable");
    return {
      ok: false,
      cleared: false,
      error: "keep_vias_unsupported",
      message: "当前嘉立创 EDA 版本不支持按对象删除走线（pcb_PrimitiveLine.delete），无法保留过孔；画布未改动。",
    };
  }
  await captureAndSaveSnapshot("before_ripup");
  const lines = (await lineApi.getAll()) || [];
  const keepLocked = !params || params.keep_locked !== false;
  const doomedIds: unknown[] = [];
  const lockedIds: unknown[] = [];
  let skippedNoId = 0;
  let skippedNoNet = 0;
  const isLocked = (rec: Record<string, any>) => rec && (rec.primitiveLock === true || rec.locked === true);
  const hasNet = (rec: Record<string, any>) => !!(rec && (rec.net || rec.netId || rec.netName));
  // pcb_PrimitiveLine also covers silkscreen / board-outline lines.  When the
  // payloads let us tell routed tracks apart (a net-ish field), delete only
  // those; if NO line carries such a field we cannot distinguish and fall
  // back to deleting every unlocked line (the blueprint's literal reading).
  const anyNet = lines.some((l) => hasNet(l as Record<string, any>));
  for (const line of lines) {
    const rec = line as Record<string, any>;
    const id = rec && (rec.primitiveId ?? rec.id);
    if (isLocked(rec)) {
      if (keepLocked) continue;  // locked copper is never touched (CLI guarantee)
      if (id === undefined || id === null) { skippedNoId++; continue; }
      lockedIds.push(id);
      continue;
    }
    if (anyNet && !hasNet(rec)) { skippedNoNet++; continue; }
    if (id === undefined || id === null) { skippedNoId++; continue; }
    doomedIds.push(id);
  }
  try {
    if (doomedIds.length > 0) {
      await lineApi.delete!(doomedIds);
    }
  } catch (error) {
    logEvent("ripup_keep_vias_warn", "delete_failed", messageOf(error));
    return {
      ok: false,
      cleared: false,
      error: "track_delete_failed",
      message: `删除走线失败（过孔未被触碰，画布可用快照里的 DSN 通过「导入」恢复）：${messageOf(error)}`,
      locked_kept: lockedIds.length,
      skipped_no_id: skippedNoId,
      skipped_no_net: skippedNoNet,
    };
  }
  // keep_locked=false: best-effort second pass for the locked tracks; the EDA
  // may still refuse to delete locked primitives, which is reported honestly.
  let lockedDeleteFailed = false;
  if (lockedIds.length > 0) {
    try {
      await lineApi.delete!(lockedIds);
    } catch (error) {
      lockedDeleteFailed = true;
      logEvent("ripup_keep_vias_warn", "locked_delete_failed", messageOf(error));
    }
  }
  // Read back what actually remains so the counts describe the real board.
  let remainingLines: unknown[];
  let readbackFailed = false;
  try {
    remainingLines = (await lineApi.getAll()) || [];
  } catch {
    readbackFailed = true;
    remainingLines = [];
  }
  const vias = ((api?.pcb_PrimitiveVia && await api.pcb_PrimitiveVia.getAll().catch(() => [])) || []);
  let danglingVias = 0;
  let unlocatedVias = 0;
  if (vias.length > 0 && !readbackFailed) {
    const endpoints: Array<[number, number]> = [];
    for (const line of remainingLines) endpoints.push(...lineEndpoints(line));
    const padApi = api?.pcb_PrimitivePad;
    const pads = (padApi && typeof padApi.getAll === "function")
      ? (await padApi.getAll!().catch(() => []))
      : [];
    const padPoints: Array<[number, number] | null> = pads.map(
      (p) => primPoint(p, ["x", "posX", "centerX"], ["y", "posY", "centerY"]));
    for (const via of vias) {
      const pt = primPoint(via, ["x", "posX", "centerX"], ["y", "posY", "centerY"]);
      if (!pt) { unlocatedVias++; continue; }
      const onTrack = endpoints.some((ep) => samePoint(pt, ep));
      const onPad = padPoints.some((pp) => !!pp && samePoint(pt, pp));
      if (!onTrack && !onPad) danglingVias++;
    }
  }
  // Locked tracks that survive stay in remainingLines too, so
  // deleted = before - after; unknown when the readback itself failed.
  const tracksDeleted = readbackFailed ? null : Math.max(0, lines.length - remainingLines.length);
  const lockedKept = keepLocked
    ? lines.filter((l) => isLocked(l as Record<string, any>)).length
    : (lockedDeleteFailed ? lockedIds.length : 0);
  return {
    ok: true,
    cleared: true,
    keep_vias: true,
    tracks_deleted: tracksDeleted,
    readback_failed: readbackFailed || undefined,
    vias_kept: vias.length,
    dangling_vias: danglingVias,
    unlocated_vias: unlocatedVias,
    locked_kept: lockedKept,
    skipped_no_id: skippedNoId,
    skipped_no_net: skippedNoNet,
    locked_delete_failed: lockedDeleteFailed || undefined,
  };
}

async function restoreSnapshotNative(params: Json): Promise<Json> {
  const sesText = String(params?.ses_text || "");
  const dsnText = String(params?.dsn_text || "");
  const importPath = String(params?.import_path || "");
  if (sesText.trim().length > 0) {
    const check = validateSesBeforeApply(sesText, {
      keepManualRoutes: false,
      manualPreserved: typeof params.manual_preserved === "boolean" ? params.manual_preserved : undefined,
      manualLockWarning: typeof params.manual_lock_warning === "string" ? params.manual_lock_warning : "",
    });
    if (!check.ok) {
      logEvent("restore_snapshot_blocked", "safety_guard", check.reason);
      return { ok: false, restored: false, message: check.reason };
    }
    const res = await applySesNative(sesText, { keepManualRoutes: false, skipAutoSnapshot: true });
    toast("已从快照恢复走线与过孔", "info");
    return { ...res, restored: true, mode: "ses", message: `已从快照恢复（走线 ${res.lines || 0} 条 · 过孔 ${res.vias || 0} 个）` };
  }
  if (dsnText.trim().length > 0 || importPath) {
    const msg = importPath
      ? `该快照为 DSN/铜皮备份，请通过「导入」打开：${importPath}`
      : "该快照仅含 DSN/铜皮备份，暂未直接覆写画布以免误清。";
    toast(msg, "warn");
    return { ok: true, restored: false, mode: "dsn_hint", import_path: importPath, message: msg };
  }
  return { ok: false, restored: false, message: "快照内容为空，无法恢复。" };
}

function readDesignator(comp: Record<string, any>): string {
  try {
    if (typeof comp?.getState_Designator === "function") return String(comp.getState_Designator() || "").trim();
  } catch { /* ignore */ }
  return String(comp?.designator || comp?.Designator || comp?.name || "").trim();
}

function readPrimitiveId(comp: Record<string, any>): string {
  try {
    if (typeof comp?.getState_PrimitiveId === "function") return String(comp.getState_PrimitiveId() || "").trim();
  } catch { /* ignore */ }
  return String(comp?.primitiveId || comp?.id || "").trim();
}

async function locateBottleneckNative(params: Json): Promise<Json> {
  const api = host();
  const x0 = Number(params.x0_mil);
  const y0 = Number(params.y0_mil);
  const x1 = Number(params.x1_mil);
  const y1 = Number(params.y1_mil);
  const hasBox = Number.isFinite(x0) && Number.isFinite(y0) && Number.isFinite(x1) && Number.isFinite(y1);
  const left = hasBox ? Math.min(x0, x1) : 0;
  const right = hasBox ? Math.max(x0, x1) : 0;
  const bottom = hasBox ? Math.min(y0, y1) : 0;
  const top = hasBox ? Math.max(y0, y1) : 0;
  const cx = hasBox ? 0.5 * (left + right) : 0;
  const cy = hasBox ? 0.5 * (bottom + top) : 0;
  const pad = 100;
  const rawComps = Array.isArray(params.components) ? params.components : [];
  const wanted = rawComps
    .map((c) => String(c || "").trim().toUpperCase())
    .filter((c) => c.length > 0);
  const wantedSet = new Set(wanted);
  const label = String(params.label || "").trim();

  let selectedCount = 0;
  const selectedComps: string[] = [];
  if (wantedSet.size > 0 && api?.pcb_PrimitiveComponent?.getAll && api?.pcb_SelectControl?.doSelectPrimitives) {
    try {
      const allComps = await api.pcb_PrimitiveComponent.getAll();
      const matchedIds: string[] = [];
      for (const comp of Array.isArray(allComps) ? allComps : []) {
        const des = readDesignator(comp);
        if (!des || !wantedSet.has(des.toUpperCase())) continue;
        const pid = readPrimitiveId(comp);
        if (pid) {
          matchedIds.push(pid);
          if (selectedComps.indexOf(des) < 0) selectedComps.push(des);
        }
      }
      if (matchedIds.length > 0) {
        try {
          if (typeof api.pcb_SelectControl.clearSelected === "function") {
            await api.pcb_SelectControl.clearSelected();
          }
        } catch { /* ignore */ }
        await api.pcb_SelectControl.doSelectPrimitives(matchedIds);
        selectedCount = matchedIds.length;
      }
    } catch { /* feature-detected fallback */ }
  }

  let zoomed = false;
  if (hasBox && typeof api?.dmt_EditorControl?.zoomToRegion === "function") {
    try {
      const ok = await api.dmt_EditorControl.zoomToRegion(left - pad, right + pad, top + pad, bottom - pad);
      zoomed = ok !== false;
    } catch { /* fallback below */ }
  }
  if (!zoomed && selectedCount > 0 && typeof api?.dmt_EditorControl?.zoomToSelectedPrimitives === "function") {
    try {
      const ok = await api.dmt_EditorControl.zoomToSelectedPrimitives();
      zoomed = ok !== false;
    } catch { /* ignore */ }
  }

  const compText = (selectedComps.length > 0 ? selectedComps : rawComps.map((c) => String(c || "").trim()).filter(Boolean)).join(" / ");
  const coordText = hasBox ? `(${Math.round(cx)}, ${Math.round(cy)}) mil` : "";
  const msgParts = ["GPURouter 堵点定位:"];
  if (compText) msgParts.push(compText);
  if (coordText) msgParts.push(coordText);
  if (!compText && !coordText && label) msgParts.push(label);
  const message = msgParts.join(" ");
  toast(message, "info");
  logEvent("locate_bottleneck", zoomed ? "zoomed" : "toast_only", `${message}; selected=${selectedCount}`);
  return {
    ok: true,
    located: true,
    zoomed,
    selected_count: selectedCount,
    selected_components: selectedComps,
    center_mil: hasBox ? [Math.round(cx * 10) / 10, Math.round(cy * 10) / 10] : null,
    message,
  };
}

async function clearBottlenecksNative(): Promise<Json> {
  const api = host();
  try {
    if (typeof api?.pcb_SelectControl?.clearSelected === "function") {
      await api.pcb_SelectControl.clearSelected();
    }
  } catch { /* ignore */ }
  toast("GPURouter 已清除堵点高亮", "info");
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
      const res = await applySesNative(String(params.ses_text || ""), {
        keepManualRoutes: params.keep_manual_routes !== false,
        expectedManualCopper: Boolean(params.expected_manual_copper),
        manualPreserved: typeof params.manual_preserved === "boolean" ? params.manual_preserved : undefined,
        manualLockWarning: typeof params.manual_lock_warning === "string" ? params.manual_lock_warning : "",
        dsnText: typeof params.dsn_text === "string" ? params.dsn_text : "",
      });
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    if (name === "ripup") {
      const res = await ripupNative(params);
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    if (name === "locate_bottleneck") {
      const res = await locateBottleneckNative(params);
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    if (name === "clear_bottlenecks") {
      const res = await clearBottlenecksNative();
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    if (name === "restore_snapshot") {
      const res = await restoreSnapshotNative(params);
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    // v2.2 sidebar quick actions: the desktop sidebar re-triggers the very same
    // functions the EDA header menu registers, so the menu behaviour is
    // untouched and every result / error flows back to the caller verbatim.
    if (name === "quick_sidebar") {
      const res = await openSidebar();
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    if (name === "quick_panel") {
      const res = await openPanel();
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    if (name === "quick_dfm_safe") {
      const res = await dfmSafe();
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    if (name === "quick_route") {
      const res = await route();
      await apiPost("/api/plugin/reply", { req_id: reqId, ...res });
      return;
    }
    if (name === "quick_mcp_access") {
      const res = await openMcpAccess();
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
  if (heartbeatBusy) return;
  heartbeatBusy = true;
  let cmds: Json[] = [];
  try {
    const proj = await resolveProject();
    const res = await apiPost("/api/plugin/heartbeat", {
      project: proj.name,
      project_uuid: proj.uuid,
      document_type: proj.documentType || "pcb",
      version: VERSION,
    });
    cmds = Array.isArray(res?.commands) ? (res.commands as Json[]) : [];
  } catch {
    /* desktop engine offline; silent retry on next tick */
  } finally {
    heartbeatBusy = false;
  }
  // Command execution runs outside the heartbeat guard: the next tick can
  // still report "connected" while a routing run is in progress.
  if (!cmds.length || commandBusy) return;
  commandBusy = true;
  try {
    for (const cmd of cmds) {
      await executeBridgeCommand(cmd);
    }
  } catch {
    /* command failure is reported by executeBridgeCommand itself */
  } finally {
    commandBusy = false;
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
  let serviceUp = false;
  let desktopSidebar = false;
  try {
    const res = await apiPost("/api/window/expand", {});
    if (res && res.ok) {
      desktopSidebar = true;
    } else if (res && typeof res === "object" && res.desktop_sidebar === true) {
      desktopSidebar = true;
    }
  } catch {
    /* desktop shell not running or service offline */
  }
  if (!desktopSidebar) {
    // The local service being reachable at all (a normal JSON answer from
    // /api/window/expand, or /api/health 200) means the desktop shell is up:
    // never open the in-EDA panel in that case, only when 8765 is really down.
    try {
      const health = await apiGet("/api/health");
      if (health && health.ok) {
        serviceUp = true;
        desktopSidebar = Boolean(health.desktop_sidebar) || desktopSidebar;
      }
    } catch {
      /* service really unreachable */
    }
  }
  if (desktopSidebar) {
    toast("已展开右侧 GPURouter 伴随侧边栏");
    return { ok: true, mode: "desktop_sidebar" };
  }
  if (serviceUp) {
    // Local service is alive but the desktop shell is not attached (e.g.
    // started headless): bring the existing companion window forward and
    // report it, instead of popping the redundant in-EDA panel.
    toast("桌面侧边栏未运行，已请求置顶现有侧边栏；如未显示请双击桌面 GPURouter 图标", "info");
    return { ok: true, mode: "desktop_sidebar_offline" };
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

    // v2.2 perf L1: carry the same "v2.2 布线改进（推荐）" switch set the
    // sidebar sends by default (capabilities.v22_core_keys from /api/health,
    // single source of truth).  Without it the EDA one-click path ran with the
    // plain humanlike preset only, unlike the sidebar.
    let presetEnv: Json = {};
    try {
      const health = await apiGet("/api/health");
      const caps = health && health.capabilities;
      if (caps && Array.isArray(caps.v22_core_keys) && caps.v22_core_keys.length) {
        for (const key of caps.v22_core_keys) presetEnv[String(key)] = "1";
      }
    } catch {
      /* engine keeps its defaults when capabilities are unavailable */
    }

    const started = await apiPost("/api/route", {
      board_path: pull.board_path,
      project,
      preset: "humanlike",
      speed_mode: "quality",
      corner_style: "45",
      dfm_safe: true,
      keep_manual_routes: true,
      max_iters: 12,
      preset_env: presetEnv,
      rule_overrides: overrides,
    });
    if (!started.ok || !started.job_id) {
      throw new Error(`启动布线失败：${started.message || "unknown"}`);
    }
    jobId = String(started.job_id);
    logEvent("route_start", "ok", `job=${jobId}; project=${project}`);

    await openSidebar();

    let snapshot: Json | null = null;
    // Keep polling while the job is alive.  `state` leaves queued/routing
    // only on done/error; a transient `!state.ok` (the sidebar restarting,
    // a slow status read) must not count as a terminal state.
    for (let index = 0; ; index += 1) {
      await sleep(POLL_MS);
      const state = await apiGet(`/api/status?job_id=${encodeURIComponent(jobId)}`);
      if (!state.ok) continue;
      snapshot = state;
      if (state.state === "done" || state.state === "error") break;
      if (index + 1 === POLL_WARN_POLLS) {
        toast("布线仍在进行（大板可跑很久），可打开侧边栏查看实时进度");
        logEvent("route_wait", "ok", `job=${jobId}; elapsed=${Math.round(((index + 1) * POLL_MS) / 1000)}s`);
      }
    }
    if (!snapshot) throw new Error("状态轮询失败，未取得任务结果");
    if (snapshot.state !== "done") {
      throw new Error(`布线未成功：${snapshot.error || snapshot.state}`);
    }

    const sesText = await apiGetText(`/api/download/${encodeURIComponent(jobId)}.ses`);
    const pushed = await applySesNative(sesText, {
      keepManualRoutes: true,
      manualPreserved: typeof snapshot.manual_preserved === "boolean" ? snapshot.manual_preserved : undefined,
      manualLockWarning: typeof snapshot.manual_lock_warning === "string" ? snapshot.manual_lock_warning : "",
    });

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

export { dfmSafe, route, openSidebar, openPanel, openMcpAccess, about, validateSesBeforeApply, restoreSnapshotNative, captureAndSaveSnapshot, ripupNative };
