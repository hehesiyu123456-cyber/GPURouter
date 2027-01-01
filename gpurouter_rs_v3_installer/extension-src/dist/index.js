/**
 * GPURouter LCEDA native bridge extension (compiled JS bundle).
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
"use strict";

if (typeof exports === "undefined") { var exports = {}; }
// EasyEDA Pro sandbox safety fallback: prevent ReferenceError when CommonJS `exports` is absent.
var exports = typeof exports !== "undefined" ? exports : {};

var VERSION = "2.4.0";
var BASE_DEFAULT = "http://127.0.0.1:8765";
var PANEL_IFRAME = "/iframe/panel.html";
var PANEL_IFRAME_ID = "gpurouter-panel";
var PANEL_TITLE = "GPURouter 布线面板";
var PANEL_WIDTH = 640;
var PANEL_HEIGHT = 820;
var PANEL_VIEW_MARGIN = 120;
var POLL_MS = 1500;
// No hard cap on the wait: a large board can legitimately run for hours
// (the panel/sidebar polls without a limit too).  A real failure sets
// state === "error"; while state is still "routing" the job is alive and the
// old 1200 x 1.5 s = 30 min cap turned a running job into a fake
// "布线未成功：routing" error.  POLL_WARN_POLLS only nudges the console.
var POLL_WARN_POLLS = 120;
var HEARTBEAT_MS = 1200;

var bridgeTimer = null;
// Two independent guards: heartbeatBusy only protects the heartbeat POST
// itself (so it keeps firing while a long routing command runs), and
// commandBusy serialises command execution.  Sharing one flag made the
// heartbeat stop for the whole routing run and the sidebar fell back to
// "waiting for EasyEDA".
var heartbeatBusy = false;
var commandBusy = false;

function baseUrl() {
  return BASE_DEFAULT;
}

function host() {
  return typeof eda !== "undefined" && eda ? eda : null;
}

function messageOf(error) {
  return error instanceof Error ? error.message : String(error);
}

function describeError(error) {
  var raw = messageOf(error);
  if (/外部交互权限/.test(raw)) {
    return "扩展的「允许外部交互」没有打开。\n"
      + "请到 扩展管理器 → 已安装 → 选中「GPURouter 布线桥接」→ 配置，勾选「允许外部交互」后再试。";
  }
  if (/无法被正确处理|Failed to fetch|ECONNREFUSED/i.test(raw)) {
    return "连不上本地服务（端口 8765）。请先双击桌面「GPURouter」启动桌面侧边栏，再重新操作。\n" + raw;
  }
  return raw;
}

function toast(message, kind) {
  var api = host();
  try {
    if (api && api.sys_Message) {
      api.sys_Message.showToastMessage(String(message), kind || "info", 5);
      return;
    }
  } catch (_e) {
    /* fall through */
  }
  console.log("[GPURouter] " + message);
}

function dialog(message, title) {
  var api = host();
  try {
    if (api && api.sys_Dialog) {
      api.sys_Dialog.showInformationMessage(String(message), title || "GPURouter");
      return;
    }
  } catch (_e) {
    /* fall through */
  }
  toast(message);
}

function logEvent(event, path, detail) {
  var payload = { event: event, path: path, detail: detail, version: VERSION, ts: Date.now() };
  console.log("[GPURouter][eext-log] " + JSON.stringify(payload));
  try {
    httpRequest("POST", baseUrl() + "/api/plugin/log", payload, 3000).catch(function () {});
  } catch (_e) {
    /* ignore */
  }
}

function httpRequest(method, url, body, _timeoutMs) {
  var verb = String(method || "GET").toUpperCase();
  var hasBody = body !== null && body !== undefined;
  var payload = hasBody ? JSON.stringify(body) : undefined;
  var api = host();
  var client = api && api.sys_ClientUrl;
  if (!client || typeof client.request !== "function") {
    return Promise.reject(new Error("EDA 沙箱没有 eda.sys_ClientUrl.request"));
  }
  var options = hasBody ? { headers: { "Content-Type": "application/json" } } : undefined;
  var call;
  try {
    call = client.request(url, verb, payload, options);
  } catch (err) {
    return Promise.reject(err);
  }
  return Promise.resolve(call).then(
    function (reply) { return parseReply(reply); },
    function (err) { return Promise.reject(err); }
  );
}

function parseReply(reply) {
  var status = 200;
  var text = "";
  if (typeof reply === "string") {
    text = reply;
  } else if (reply && typeof reply.text === "function") {
    status = Number(reply.status) || 200;
    return reply.text().then(function (body) { return parseResponse(status, body); });
  } else if (reply && typeof reply === "object") {
    status = Number(reply.status) || 200;
    if (typeof reply.responseText === "string") text = reply.responseText;
    else if (typeof reply.body === "string") text = reply.body;
    else if (typeof reply.data === "string") text = reply.data;
    else if (reply.data !== undefined && reply.data !== null) text = JSON.stringify(reply.data);
    else text = JSON.stringify(reply);
  }
  return parseResponse(status, text);
}

function parseResponse(status, text) {
  var data;
  try {
    data = JSON.parse(text);
  } catch (_e) {
    data = { raw: String(text || "").slice(0, 2000) };
  }
  return { ok: status >= 200 && status < 300, status: status, data: data, rawText: text };
}

function apiGet(path) {
  return httpRequest("GET", baseUrl() + path, null, 30000).then(function (r) { return r.data; });
}

function apiGetText(path) {
  return httpRequest("GET", baseUrl() + path, null, 30000).then(function (r) {
    if (!r.ok) throw new Error("HTTP " + r.status);
    return String(r.rawText || "");
  });
}

function apiPost(path, body) {
  return httpRequest("POST", baseUrl() + path, body, 60000).then(function (r) { return r.data; });
}

function sleep(ms) {
  return new Promise(function (resolve) { setTimeout(resolve, ms); });
}

async function resolveProject() {
  var found = { name: "", uuid: "", documentType: "pcb", source: "" };
  var api = host();
  try {
    if (api && api.dmt_Project && api.dmt_Project.getCurrentProjectInfo) {
      var project = await api.dmt_Project.getCurrentProjectInfo();
      if (project) {
        found.name = String(project.friendlyName || project.name || "");
        found.uuid = String(project.uuid || "");
        found.source = "eda.dmt_Project";
      }
    }
  } catch (_e) {
    /* ignore */
  }
  try {
    if (api && api.dmt_SelectControl && api.dmt_SelectControl.getCurrentDocumentInfo) {
      var doc = await api.dmt_SelectControl.getCurrentDocumentInfo();
      if (doc) {
        if (!found.uuid) found.uuid = String(doc.projectUuid || "");
        if (doc.documentType) found.documentType = String(doc.documentType);
        // Some EDA builds only carry the board name on the document info.
        if (!found.name) {
          var docName = String(doc.name || doc.title || doc.documentName || "");
          if (docName) {
            found.name = docName;
            found.source = found.source || "eda.dmt_SelectControl";
          }
        }
      }
    }
  } catch (_e) {
    /* ignore */
  }
  // dmt_Project returns an empty project in the real EasyEDA Pro editor; the
  // DSN export is the path route() already proved returns the real board name
  // (e.g. "Teensy 4.1..." / "PCB1").  Use it as the verified fallback.
  if (!found.name && api && api.pcb_ManufactureData && typeof api.pcb_ManufactureData.getDsnFile === "function") {
    try {
      var file = await api.pcb_ManufactureData.getDsnFile("board");
      var dsnName = String((file && file.name) || "");
      if (dsnName) {
        found.name = dsnName.replace(/\.dsn$/i, "") || dsnName;
        found.source = "eda.pcb_ManufactureData.getDsnFile";
      }
    } catch (_e2) {
      /* not in PCB view or export failed: fall through to the stable label */
    }
  }
  // Never hand the sidebar an empty project: a live extension means the
  // sidebar must stay unlocked.  The fixed fallback label is stable so the
  // sidebar can recognise it (see applyLceda).
  if (!found.name) {
    found.name = "当前 PCB";
    found.source = "fallback";
  }
  return found;
}

function requireProject(project) {
  if (!project.name) {
    throw new Error("未找到已打开的嘉立创 PCB 工程。请先在嘉立创 EDA 专业版打开 PCB 文档。");
  }
  return project.name;
}

async function exportDsnNative() {
  var api = host();
  var md = api && api.pcb_ManufactureData;
  if (!md || typeof md.getDsnFile !== "function") {
    throw new Error("当前嘉立创 EDA 版本不支持 pcb_ManufactureData.getDsnFile");
  }
  var file = await md.getDsnFile("board");
  if (!file) {
    throw new Error("导出 DSN 失败：请确认当前处于 PCB 编辑视图。");
  }
  var text = await file.text();
  if (!text || text.trim().length < 20) {
    throw new Error("导出的 DSN 为空，请确认当前 PCB 含有元件和网络。");
  }
  return { name: String(file.name || "board.dsn"), dsnText: text };
}

function countDsnManualCopper(dsnText) {
  var src = String(dsnText || "");
  if (!src) return 0;
  var match = /\(\s*wiring\b/i.exec(src);
  if (!match) return 0;
  var tail = src.slice(match.index);
  var wires = (tail.match(/\(\s*wire\b/gi) || []).length;
  var vias = (tail.match(/\(\s*via\b/gi) || []).length;
  return wires + vias;
}

function countSesCopper(sesText) {
  var src = String(sesText || "");
  if (!src) return { wires: 0, vias: 0 };
  var wires = (src.match(/\(\s*(?:wire|path)\b/gi) || []).length;
  var vias = (src.match(/\(\s*via\b/gi) || []).length;
  return { wires: wires, vias: vias };
}

function validateSesBeforeApply(sesText, opts) {
  var src = String(sesText || "").trim();
  var options = opts || {};
  var keepManual = options.keepManualRoutes !== false;
  var dsnManual = countDsnManualCopper(options.dsnText || "");
  function fail(reason, wires, vias) {
    var w = wires || 0;
    var v = vias || 0;
    return { ok: false, reason: reason, wires: w, vias: v, totalCopper: w + v, dsnManualCopper: dsnManual };
  }

  if (!src || src.length < 20) {
    return fail("SES 文件为空或过短，已阻止清空画布以保护现有走线。");
  }
  if (!/\(\s*routes\b/i.test(src) || !/\(\s*network_out\b/i.test(src)) {
    return fail("SES 格式异常（缺少 routes 或 network_out 段），已阻止清空画布以保护现有走线。");
  }

  var copper = countSesCopper(src);
  var totalCopper = copper.wires + copper.vias;

  if (options.manualPreserved === false) {
    return fail(
      options.manualLockWarning || "服务端检测到人工走线未完整保留，已阻止清空画布以保护现有铜皮。",
      copper.wires, copper.vias
    );
  }
  if (keepManual && options.manualLockWarning && options.manualPreserved !== true) {
    return fail(options.manualLockWarning, copper.wires, copper.vias);
  }

  var expectsManual = Boolean(options.expectedManualCopper) || dsnManual > 0;
  if (keepManual && expectsManual && totalCopper === 0) {
    return fail(
      "检测到工程原有人工走线/过孔，但待回写 SES 不含任何走线或过孔记录，已阻止 clearRouting 以防止误删。",
      copper.wires, copper.vias
    );
  }

  return {
    ok: true, reason: "", wires: copper.wires, vias: copper.vias,
    totalCopper: totalCopper, dsnManualCopper: dsnManual,
  };
}

async function captureAndSaveSnapshot(reason) {
  var api = host();
  try {
    var proj = await resolveProject();
    var trackCount = 0;
    var viaCount = 0;
    try { trackCount = (await api.pcb_PrimitiveLine.getAll()).length || 0; } catch (_e) {}
    try { viaCount = (await api.pcb_PrimitiveVia.getAll()).length || 0; } catch (_e) {}
    var dsnText = "";
    try {
      var exp = await exportDsnNative();
      dsnText = exp.dsnText || "";
    } catch (_e2) {
      /* ignore DSN export failure; still save copper metadata */
    }
    var payload = {
      board_name: proj.name || "board",
      reason: reason,
      track_count: trackCount,
      via_count: viaCount,
    };
    if (dsnText) payload.dsn_text = dsnText;
    else payload.copper_json = { track_count: trackCount, via_count: viaCount };
    var res = await apiPost("/api/snapshot/save", payload);
    if (!res || !res.ok) {
      logEvent("snapshot_save_warn", reason, String((res && res.message) || "save returned non-ok"));
      return false;
    }
    return true;
  } catch (err) {
    logEvent("snapshot_save_warn", reason, messageOf(err));
    return false;
  }
}

async function applySesNative(sesText, opts) {
  var api = host();
  var doc = api && api.pcb_Document;
  var options = opts || {};
  if (!doc || typeof doc.importAutoRouteSesFile !== "function") {
    throw new Error("当前嘉立创 EDA 版本不支持 pcb_Document.importAutoRouteSesFile");
  }
  var check = validateSesBeforeApply(sesText, options);
  if (!check.ok) {
    logEvent("push_ses_blocked", "safety_guard", check.reason);
    throw new Error(check.reason);
  }
  if (!options.skipAutoSnapshot && typeof doc.clearRouting === "function") {
    await captureAndSaveSnapshot("before_apply_ses");
  }
  if (typeof doc.clearRouting === "function") {
    await doc.clearRouting("all");
  }
  var file = new File([sesText], "gpurouter.ses", { type: "text/plain" });
  var imported = await doc.importAutoRouteSesFile(file);
  var lines = 0;
  var vias = 0;
  var poured = 0;
  var drcPassed = null;
  try { lines = (await api.pcb_PrimitiveLine.getAll()).length; } catch (_e) {}
  try { vias = (await api.pcb_PrimitiveVia.getAll()).length; } catch (_e) {}
  try { poured = (await api.pcb_PrimitivePour.rebuildAllCopperRegions()).length; } catch (_e) {}
  try { drcPassed = await api.pcb_Drc.check(true, false, false); } catch (_e) {}
  return { ok: true, imported: !!imported, lines: lines, vias: vias, poured: poured, drc_passed: drcPassed };
}

function lineEndpoints(rec) {
  var pts = [];
  var push = function (x, y) {
    var nx = Number(x), ny = Number(y);
    if (Number.isFinite(nx) && Number.isFinite(ny)) pts.push([nx, ny]);
  };
  if (!rec || typeof rec !== "object") return pts;
  push(rec.startX ?? rec.sx ?? rec.x1, rec.startY ?? rec.sy ?? rec.y1);
  push(rec.endX ?? rec.ex ?? rec.x2, rec.endY ?? rec.ey ?? rec.y2);
  var s = rec.start ?? rec.p1;
  if (s && typeof s === "object") push(s.x, s.y);
  var e = rec.end ?? rec.p2;
  if (e && typeof e === "object") push(e.x, e.y);
  return pts;
}

function primPoint(rec, xKeys, yKeys) {
  if (!rec || typeof rec !== "object") return null;
  var x = NaN, y = NaN;
  for (var i = 0; i < xKeys.length; i++) { var nx = Number(rec[xKeys[i]]); if (Number.isFinite(nx)) { x = nx; break; } }
  for (var j = 0; j < yKeys.length; j++) { var ny = Number(rec[yKeys[j]]); if (Number.isFinite(ny)) { y = ny; break; } }
  return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
}

function samePoint(a, b) {
  return Math.abs(a[0] - b[0]) <= 1e-6 && Math.abs(a[1] - b[1]) <= 1e-6;
}

async function ripupNative(params) {
  var api = host();
  var keepVias = !!params && params.keep_vias === true;
  if (!keepVias) {
    var doc = api && api.pcb_Document;
    if (!doc || typeof doc.clearRouting !== "function") {
      throw new Error("当前嘉立创 EDA 版本不支持 pcb_Document.clearRouting");
    }
    await captureAndSaveSnapshot("before_ripup");
    await doc.clearRouting("all");
    return { ok: true, cleared: true };
  }
  var lineApi = api && api.pcb_PrimitiveLine;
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
  var lines = (await lineApi.getAll()) || [];
  var keepLocked = !params || params.keep_locked !== false;
  var doomedIds = [];
  var lockedIds = [];
  var skippedNoId = 0;
  var skippedNoNet = 0;
  var isLocked = function (rec) { return rec && (rec.primitiveLock === true || rec.locked === true); };
  var hasNet = function (rec) { return !!(rec && (rec.net || rec.netId || rec.netName)); };
  var anyNet = lines.some(function (l) { return hasNet(l); });
  for (var li = 0; li < lines.length; li++) {
    var rec = lines[li];
    var id = rec ? (rec.primitiveId ?? rec.id) : undefined;
    if (isLocked(rec)) {
      if (keepLocked) continue;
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
      await lineApi.delete(doomedIds);
    }
  } catch (error) {
    logEvent("ripup_keep_vias_warn", "delete_failed", messageOf(error));
    return {
      ok: false,
      cleared: false,
      error: "track_delete_failed",
      message: "删除走线失败（过孔未被触碰，画布可用快照里的 DSN 通过「导入」恢复）：" + messageOf(error),
      locked_kept: lockedIds.length,
      skipped_no_id: skippedNoId,
      skipped_no_net: skippedNoNet,
    };
  }
  var lockedDeleteFailed = false;
  if (lockedIds.length > 0) {
    try {
      await lineApi.delete(lockedIds);
    } catch (error) {
      lockedDeleteFailed = true;
      logEvent("ripup_keep_vias_warn", "locked_delete_failed", messageOf(error));
    }
  }
  var remainingLines;
  var readbackFailed = false;
  try {
    remainingLines = (await lineApi.getAll()) || [];
  } catch (_e) {
    readbackFailed = true;
    remainingLines = [];
  }
  var vias = (api && api.pcb_PrimitiveVia)
    ? (await api.pcb_PrimitiveVia.getAll().catch(function () { return []; })) || []
    : [];
  var danglingVias = 0;
  var unlocatedVias = 0;
  if (vias.length > 0 && !readbackFailed) {
    var endpoints = [];
    for (var ri = 0; ri < remainingLines.length; ri++) {
      var eps = lineEndpoints(remainingLines[ri]);
      for (var ei = 0; ei < eps.length; ei++) endpoints.push(eps[ei]);
    }
    var padApi = api && api.pcb_PrimitivePad;
    var pads = (padApi && typeof padApi.getAll === "function")
      ? (await padApi.getAll().catch(function () { return []; })) || []
      : [];
    var padPoints = [];
    for (var pi = 0; pi < pads.length; pi++) {
      padPoints.push(primPoint(pads[pi], ["x", "posX", "centerX"], ["y", "posY", "centerY"]));
    }
    for (var vi = 0; vi < vias.length; vi++) {
      var pt = primPoint(vias[vi], ["x", "posX", "centerX"], ["y", "posY", "centerY"]);
      if (!pt) { unlocatedVias++; continue; }
      var onTrack = false;
      for (var ti = 0; ti < endpoints.length; ti++) { if (samePoint(pt, endpoints[ti])) { onTrack = true; break; } }
      var onPad = false;
      for (var ai = 0; ai < padPoints.length; ai++) { var pp = padPoints[ai]; if (pp && samePoint(pt, pp)) { onPad = true; break; } }
      if (!onTrack && !onPad) danglingVias++;
    }
  }
  var tracksDeleted = readbackFailed ? null : Math.max(0, lines.length - remainingLines.length);
  var lockedKept = keepLocked
    ? lines.filter(function (l) { return isLocked(l); }).length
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
    locked_delete_failed: lockedDeleteFailed || undefined
  };
}

async function restoreSnapshotNative(params) {
  params = params || {};
  var sesText = String(params.ses_text || "");
  var dsnText = String(params.dsn_text || "");
  var importPath = String(params.import_path || "");
  if (sesText.trim().length > 0) {
    var check = validateSesBeforeApply(sesText, {
      keepManualRoutes: false,
      manualPreserved: typeof params.manual_preserved === "boolean" ? params.manual_preserved : undefined,
      manualLockWarning: typeof params.manual_lock_warning === "string" ? params.manual_lock_warning : "",
    });
    if (!check.ok) {
      logEvent("restore_snapshot_blocked", "safety_guard", check.reason);
      return { ok: false, restored: false, message: check.reason };
    }
    var res = await applySesNative(sesText, { keepManualRoutes: false, skipAutoSnapshot: true });
    toast("已从快照恢复走线与过孔", "info");
    res.restored = true;
    res.mode = "ses";
    res.message = "已从快照恢复（走线 " + (res.lines || 0) + " 条 · 过孔 " + (res.vias || 0) + " 个）";
    return res;
  }
  if (dsnText.trim().length > 0 || importPath) {
    var msg = importPath
      ? ("该快照为 DSN/铜皮备份，请通过「导入」打开：" + importPath)
      : "该快照仅含 DSN/铜皮备份，暂未直接覆写画布以免误清。";
    toast(msg, "warn");
    return { ok: true, restored: false, mode: "dsn_hint", import_path: importPath, message: msg };
  }
  return { ok: false, restored: false, message: "快照内容为空，无法恢复。" };
}

function readDesignator(comp) {
  try {
    if (comp && typeof comp.getState_Designator === "function") {
      return String(comp.getState_Designator() || "").trim();
    }
  } catch (_e) {}
  return String((comp && (comp.designator || comp.Designator || comp.name)) || "").trim();
}

function readPrimitiveId(comp) {
  try {
    if (comp && typeof comp.getState_PrimitiveId === "function") {
      return String(comp.getState_PrimitiveId() || "").trim();
    }
  } catch (_e) {}
  return String((comp && (comp.primitiveId || comp.id)) || "").trim();
}

async function locateBottleneckNative(params) {
  var api = host();
  params = params || {};
  var x0 = Number(params.x0_mil);
  var y0 = Number(params.y0_mil);
  var x1 = Number(params.x1_mil);
  var y1 = Number(params.y1_mil);
  var hasBox = Number.isFinite(x0) && Number.isFinite(y0) && Number.isFinite(x1) && Number.isFinite(y1);
  var left = hasBox ? Math.min(x0, x1) : 0;
  var right = hasBox ? Math.max(x0, x1) : 0;
  var bottom = hasBox ? Math.min(y0, y1) : 0;
  var top = hasBox ? Math.max(y0, y1) : 0;
  var cx = hasBox ? 0.5 * (left + right) : 0;
  var cy = hasBox ? 0.5 * (bottom + top) : 0;
  var pad = 100;
  var rawComps = Array.isArray(params.components) ? params.components : [];
  var wantedSet = {};
  for (var wi = 0; wi < rawComps.length; wi += 1) {
    var wc = String(rawComps[wi] || "").trim().toUpperCase();
    if (wc) wantedSet[wc] = true;
  }
  var hasWanted = Object.keys(wantedSet).length > 0;
  var label = String(params.label || "").trim();

  var selectedCount = 0;
  var selectedComps = [];
  if (
    hasWanted
    && api
    && api.pcb_PrimitiveComponent
    && typeof api.pcb_PrimitiveComponent.getAll === "function"
    && api.pcb_SelectControl
    && typeof api.pcb_SelectControl.doSelectPrimitives === "function"
  ) {
    try {
      var allComps = await api.pcb_PrimitiveComponent.getAll();
      var matchedIds = [];
      var list = Array.isArray(allComps) ? allComps : [];
      for (var ci = 0; ci < list.length; ci += 1) {
        var comp = list[ci];
        var des = readDesignator(comp);
        if (!des || !wantedSet[des.toUpperCase()]) continue;
        var pid = readPrimitiveId(comp);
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
        } catch (_e) {}
        await api.pcb_SelectControl.doSelectPrimitives(matchedIds);
        selectedCount = matchedIds.length;
      }
    } catch (_e) {}
  }

  var zoomed = false;
  if (hasBox && api && api.dmt_EditorControl && typeof api.dmt_EditorControl.zoomToRegion === "function") {
    try {
      var ok = await api.dmt_EditorControl.zoomToRegion(left - pad, right + pad, top + pad, bottom - pad);
      zoomed = ok !== false;
    } catch (_e) {}
  }
  if (!zoomed && selectedCount > 0 && api && api.dmt_EditorControl && typeof api.dmt_EditorControl.zoomToSelectedPrimitives === "function") {
    try {
      var ok2 = await api.dmt_EditorControl.zoomToSelectedPrimitives();
      zoomed = ok2 !== false;
    } catch (_e) {}
  }

  var displayComps = selectedComps.length > 0
    ? selectedComps
    : rawComps.map(function (c) { return String(c || "").trim(); }).filter(Boolean);
  var compText = displayComps.join(" / ");
  var coordText = hasBox ? ("(" + Math.round(cx) + ", " + Math.round(cy) + ") mil") : "";
  var msgParts = ["GPURouter 堵点定位:"];
  if (compText) msgParts.push(compText);
  if (coordText) msgParts.push(coordText);
  if (!compText && !coordText && label) msgParts.push(label);
  var message = msgParts.join(" ");
  toast(message, "info");
  logEvent("locate_bottleneck", zoomed ? "zoomed" : "toast_only", message + "; selected=" + selectedCount);
  return {
    ok: true,
    located: true,
    zoomed: zoomed,
    selected_count: selectedCount,
    selected_components: selectedComps,
    center_mil: hasBox ? [Math.round(cx * 10) / 10, Math.round(cy * 10) / 10] : null,
    message: message,
  };
}

async function clearBottlenecksNative() {
  var api = host();
  try {
    if (api && api.pcb_SelectControl && typeof api.pcb_SelectControl.clearSelected === "function") {
      await api.pcb_SelectControl.clearSelected();
    }
  } catch (_e) {}
  toast("GPURouter 已清除堵点高亮", "info");
  return { ok: true, cleared: true };
}

async function executeBridgeCommand(cmd) {
  var reqId = String(cmd.req_id || "");
  var name = String(cmd.cmd || "");
  var params = cmd.params || {};
  if (!reqId) return;
  try {
    if (name === "pull_dsn") {
      var exp = await exportDsnNative();
      await apiPost("/api/plugin/reply", {
        req_id: reqId, ok: true, filename: exp.name, dsn_text: exp.dsnText,
      });
      return;
    }
    if (name === "push_ses") {
      var res = await applySesNative(String(params.ses_text || ""), {
        keepManualRoutes: params.keep_manual_routes !== false,
        expectedManualCopper: Boolean(params.expected_manual_copper),
        manualPreserved: typeof params.manual_preserved === "boolean" ? params.manual_preserved : undefined,
        manualLockWarning: typeof params.manual_lock_warning === "string" ? params.manual_lock_warning : "",
        dsnText: typeof params.dsn_text === "string" ? params.dsn_text : "",
      });
      res.req_id = reqId;
      await apiPost("/api/plugin/reply", res);
      return;
    }
    if (name === "issue_pack_v242") {
      var resIssue = await issuePackV242(params.local_only !== false);
      resIssue.req_id = reqId;
      await apiPost("/api/plugin/reply", resIssue);
      return;
    }
    if (name === "set_guide_scope_v242") {
      v242RouteState.guideScope = String(params.guide_scope || "all");
      v242RouteState.keepManualRoutes = params.keep_manual_routes !== false;
      v242RouteState.selectedNets = Array.isArray(params.selected_nets) ? params.selected_nets : [];
      await apiPost("/api/plugin/reply", { req_id: reqId, ok: true, state: v242RouteState });
      return;
    }
    if (name === "ripup") {
      var r2 = await ripupNative(params);
      r2.req_id = reqId;
      await apiPost("/api/plugin/reply", r2);
      return;
    }
    if (name === "locate_bottleneck") {
      var r3 = await locateBottleneckNative(params);
      r3.req_id = reqId;
      await apiPost("/api/plugin/reply", r3);
      return;
    }
    if (name === "clear_bottlenecks") {
      var r4 = await clearBottlenecksNative();
      r4.req_id = reqId;
      await apiPost("/api/plugin/reply", r4);
      return;
    }
    if (name === "restore_snapshot") {
      var r5 = await restoreSnapshotNative(params);
      r5.req_id = reqId;
      await apiPost("/api/plugin/reply", r5);
      return;
    }
    // v2.2 sidebar quick actions: the desktop sidebar re-triggers the very same
    // functions the EDA header menu registers, so the menu behaviour is
    // untouched and every result / error flows back to the caller verbatim.
    if (name === "quick_sidebar") {
      var r6 = await openSidebar();
      r6.req_id = reqId;
      await apiPost("/api/plugin/reply", r6);
      return;
    }
    if (name === "quick_panel") {
      var r7 = await openPanel();
      r7.req_id = reqId;
      await apiPost("/api/plugin/reply", r7);
      return;
    }
    if (name === "quick_dfm_safe") {
      var r8 = await dfmSafe();
      r8.req_id = reqId;
      await apiPost("/api/plugin/reply", r8);
      return;
    }
    if (name === "quick_route") {
      var r9 = await route();
      r9.req_id = reqId;
      await apiPost("/api/plugin/reply", r9);
      return;
    }
    if (name === "quick_mcp_access") {
      var r10 = await openMcpAccess();
      r10.req_id = reqId;
      await apiPost("/api/plugin/reply", r10);
      return;
    }
    await apiPost("/api/plugin/reply", {
      req_id: reqId, ok: false, error: "unknown_command", message: "未知命令：" + name,
    });
  } catch (err) {
    try {
      await apiPost("/api/plugin/reply", {
        req_id: reqId, ok: false, error: "command_failed", message: messageOf(err),
      });
    } catch (_e) {}
  }
}

async function heartbeatTick() {
  if (heartbeatBusy) return;
  heartbeatBusy = true;
  var cmds = [];
  try {
    var proj = await resolveProject();
    var res = await apiPost("/api/plugin/heartbeat", {
      project: proj.name,
      project_uuid: proj.uuid,
      document_type: proj.documentType || "pcb",
      version: VERSION,
    });
    cmds = res && Array.isArray(res.commands) ? res.commands : [];
  } catch (_e) {
    /* desktop engine offline; silent retry on next tick */
  } finally {
    heartbeatBusy = false;
  }
  // Command execution runs outside the heartbeat guard: the next tick can
  // still report "connected" while a routing run is in progress.
  if (!cmds.length || commandBusy) return;
  commandBusy = true;
  try {
    for (var i = 0; i < cmds.length; i += 1) {
      await executeBridgeCommand(cmds[i]);
    }
  } catch (_e2) {
    /* command failure is reported by executeBridgeCommand itself */
  } finally {
    commandBusy = false;
  }
}

function startBridgeLoop() {
  if (bridgeTimer !== null) return;
  try {
    heartbeatTick();
    bridgeTimer = setInterval(function () { heartbeatTick(); }, HEARTBEAT_MS);
  } catch (_e) {}
}

function stopBridgeLoop() {
  if (bridgeTimer !== null) {
    clearInterval(bridgeTimer);
    bridgeTimer = null;
  }
}

var PANEL_CANDIDATES = [
  "/iframe/panel.html", "iframe/panel.html", "./iframe/panel.html",
  "/dist/panel.html", "dist/panel.html",
  "/panel.html", "panel.html", "./panel.html",
];

async function openSidebar() {
  startBridgeLoop();
  var serviceUp = false;
  var desktopSidebar = false;
  try {
    var res = await apiPost("/api/window/expand", {});
    if (res && res.ok) {
      desktopSidebar = true;
    } else if (res && typeof res === "object" && res.desktop_sidebar === true) {
      desktopSidebar = true;
    }
  } catch (_e) {}
  if (!desktopSidebar) {
    // The local service being reachable at all (a normal JSON answer from
    // /api/window/expand, or /api/health 200) means the desktop shell is up:
    // never open the in-EDA panel in that case, only when 8765 is really down.
    try {
      var health = await apiGet("/api/health");
      if (health && health.ok) {
        serviceUp = true;
        desktopSidebar = Boolean(health.desktop_sidebar) || desktopSidebar;
      }
    } catch (_e2) {}
  }
  if (desktopSidebar) {
    toast("已展开右侧 GPURouter 伴随侧边栏");
    return { ok: true, mode: "desktop_sidebar" };
  }
  if (serviceUp) {
    // Local service is alive but the desktop shell is not attached (e.g.
    // started headless): report it instead of popping the redundant panel.
    toast("桌面侧边栏未运行，已请求置顶现有侧边栏；如未显示请双击桌面 GPURouter 图标", "info");
    return { ok: true, mode: "desktop_sidebar_offline" };
  }
  toast("未检测到桌面侧边栏，正在打开 EDA 内置面板（建议双击桌面 GPURouter 图标启动侧边栏）", "warn");
  return openPanel();
}

async function openPanel() {
  startBridgeLoop();
  var api = host();
  var attempts = [];
  var result = "unavailable";
  var detail = "";
  var width = PANEL_WIDTH;
  var height = PANEL_HEIGHT;
  try {
    var view = api && api.sys_Window && api.sys_Window.getViewportSize();
    if (view && view.width > 0 && view.height > 0) {
      width = Math.max(320, Math.min(PANEL_WIDTH, view.width - PANEL_VIEW_MARGIN));
      height = Math.max(240, Math.min(PANEL_HEIGHT, view.height - PANEL_VIEW_MARGIN));
    }
  } catch (_e) {}
  width = Math.floor(width);
  height = Math.floor(height);

  if (!api || !api.sys_IFrame || typeof api.sys_IFrame.openIFrame !== "function") {
    detail = "EDA 没有提供 sys_IFrame.openIFrame";
    attempts.push("REJECT " + detail);
  } else {
    for (var i = 0; i < PANEL_CANDIDATES.length; i += 1) {
      var candidate = PANEL_CANDIDATES[i];
      try {
        var opened = await api.sys_IFrame.openIFrame(
          candidate, width, height, PANEL_IFRAME_ID,
          { title: PANEL_TITLE, maximizeButton: true, minimizeButton: true }
        );
        attempts.push((opened ? "OK " : "REJECT ") + candidate);
        if (opened) {
          result = "sys_IFrame.openIFrame(package-html)";
          detail = "html=" + candidate + "; id=" + PANEL_IFRAME_ID + "; size=" + width + "x" + height
            + "; attempts=" + attempts.join(" | ");
          break;
        }
      } catch (err) {
        attempts.push("REJECT " + candidate + ": " + messageOf(err));
      }
    }
  }
  if (result === "unavailable") detail = attempts.join(" | ");

  logEvent("panel_open", result, detail);
  if (result === "unavailable") {
    dialog(
      "无法在 EDA 内打开布线面板。扩展包可能不完整，请重新安装 GPURouter 扩展。\n" + detail,
      "GPURouter"
    );
  }
  return { ok: result !== "unavailable", path: result, detail: detail };
}

async function uploadCurrentBoard(project) {
  var exp = await exportDsnNative();
  return apiPost("/api/lceda/upload-dsn", {
    project: project,
    filename: exp.name,
    dsn_text: exp.dsnText,
  });
}

async function dfmSafe() {
  startBridgeLoop();
  try {
    var project = requireProject(await resolveProject());
    var pull = await uploadCurrentBoard(project);
    if (!pull.ok || !pull.board_path) {
      throw new Error("拉取板卡快照失败：" + (pull.message || "unknown"));
    }
    var report = await apiGet("/api/dfm?board_path=" + encodeURIComponent(String(pull.board_path)));
    if (!report.ok) throw new Error("DFM 体检失败：" + (report.message || "unknown"));
    var data = report.dfm || {};
    var lines = [
      "工程：" + project,
      "工艺档位：" + (data.tier || "-") + " / " + (data.layer_count || 0) + " 层",
      "规则体检：" + (data.ok ? "全部达标" : ("发现 " + data.violation_count + " 项低于工厂底线")),
    ];
    var rec = data.recommendations || {};
    var keys = Object.keys(rec);
    for (var i = 0; i < keys.length; i += 1) {
      lines.push("  · " + keys[i] + " → " + rec[keys[i]]);
    }
    lines.push("布线时将自动向上收敛这些规则（只抬升、不下调）。");
    dialog(lines.join("\n"), "DFM-Safe 体检结论");
    logEvent("dfm_safe", "ok", "project=" + project + "; violations=" + (data.violation_count || 0));
    return { ok: true, project: project, report: data };
  } catch (err) {
    var message = describeError(err);
    dialog("DFM-Safe 体检失败：\n" + message, "GPURouter");
    logEvent("dfm_safe", "error", messageOf(err));
    return { ok: false, error: message };
  }
}


// ---- v2.4.2: direct pour extraction, read-only document-layer guides, dual-state issue ----
var v242RouteState = {
  guideScope: "all",
  keepManualRoutes: true,
  guides: null,
  selectedNets: [],
  pourRegions: [],
  pourNets: []
};

async function extractPoursV242() {
  var api = host();
  var pourRegions = [];
  var pourNets = [];
  if (!api || typeof api.pcb_PrimitivePour?.getAll !== "function") {
    return { pour_regions: pourRegions, pour_nets: pourNets };
  }
  try {
    var pours = await api.pcb_PrimitivePour.getAll();
    for (var i = 0; i < (pours || []).length; i += 1) {
      var p = pours[i] || {};
      var net = String(p.net || p.netName || "");
      if (!net) continue;
      var region = {
        net: net,
        layer: Number(p.layer || p.layerId || 1),
        polygon: p.polygon || p.points || p.source || []
      };
      if (Array.isArray(region.polygon) && region.polygon.length >= 3) {
        pourRegions.push(region);
      }
      if (pourNets.indexOf(net) < 0) pourNets.push(net);
    }
  } catch (_e) {}
  return { pour_regions: pourRegions, pour_nets: pourNets };
}

async function extractDocumentGuidesV242() {
  var api = host();
  var corridors = [];
  if (!api) return corridors;
  var layers = [];
  try {
    if (typeof api.pcb_Document?.getAllLayers === "function") layers = await api.pcb_Document.getAllLayers();
    else if (typeof api.pcb_Layer?.getAll === "function") layers = await api.pcb_Layer.getAll();
  } catch (_e) {}
  // Strictly read-only: never call delete/create/modify on document-layer primitives.
  try {
    var candidates = [];
    for (var li = 0; li < (layers || []).length; li += 1) {
      var lname = String((layers[li] || {}).name || "");
      if (/guide|引导/i.test(lname)) candidates.push(layers[li]);
    }
    if (typeof api.pcb_PrimitiveLine?.getAll === "function") {
      var lines = await api.pcb_PrimitiveLine.getAll();
      for (var k = 0; k < (lines || []).length; k += 1) {
        var ln = lines[k] || {};
        var lid = Number(ln.layer || ln.layerId || 0);
        if (candidates.some(function (c) { return Number(c.id || c.layerId) === lid; })) {
          var a = lineEndpoints(ln);
          if (a.length >= 2) {
            corridors.push({
              id: "DOC_G" + corridors.length,
              source_refdes: "",
              net_filter: "*",
              polyline_mm: a.map(function (pt) { return [Number((pt[0] / 39.37).toFixed(3)), Number((pt[1] / 39.37).toFixed(3))]; }),
              strength: Number(v242RouteState.guideStrength || 1.5),
              release_radius_mm: 2.0,
              lane_spacing_mul: 1.0,
              auto_match_max_angle_deg: 80,
              min_manhattan_mm: 2.0
            });
          }
        }
      }
    }
  } catch (_e) {}
  return corridors;
}

async function applySesIncrementalV242(sesText, opts) {
  var api = host();
  var options = opts || {};
  var incremental = Boolean(options.incremental);
  var doc = api && api.pcb_Document;
  if (!doc || typeof doc.importAutoRouteSesFile !== "function") {
    throw new Error("当前嘉立创 EDA 版本不支持 pcb_Document.importAutoRouteSesFile");
  }
  var check = validateSesBeforeApply(sesText, options);
  if (!check.ok) {
    logEvent("push_ses_blocked", "safety_guard", check.reason);
    throw new Error(check.reason);
  }
  if (!options.skipAutoSnapshot && typeof doc.clearRouting === "function") {
    await captureAndSaveSnapshot("before_apply_ses");
  }
  if (incremental) {
    // v2.4.2 partial update: only clear routing primitives of the target nets.
    var nets = options.targetNets || [];
    var cleared = 0;
    try {
      var lines = (await api.pcb_PrimitiveLine?.getAll()) || [];
      for (var i = 0; i < lines.length; i += 1) {
        if (nets.indexOf(String(lines[i].net || "")) >= 0 && !lines[i].locked) {
          if (typeof api.pcb_PrimitiveLine?.delete === "function") {
            await api.pcb_PrimitiveLine.delete(lines[i].primitiveId || lines[i].id);
            cleared += 1;
          }
        }
      }
      var vias = (await api.pcb_PrimitiveVia?.getAll()) || [];
      for (var j = 0; j < vias.length; j += 1) {
        if (nets.indexOf(String(vias[j].net || "")) >= 0 && !vias[j].locked) {
          if (typeof api.pcb_PrimitiveVia?.delete === "function") {
            await api.pcb_PrimitiveVia.delete(vias[j].primitiveId || vias[j].id);
            cleared += 1;
          }
        }
      }
    } catch (_e) {}
    logEvent("push_ses_incremental", "ok", "cleared=" + cleared + " nets=" + nets.join(","));
  } else if (typeof doc.clearRouting === "function") {
    await doc.clearRouting("all");
  }
  var file = new File([sesText], "gpurouter.ses", { type: "text/plain" });
  var imported = await doc.importAutoRouteSesFile(file);
  var lines2 = 0, vias2 = 0, poured = 0, drcPassed = null;
  try { lines2 = (await api.pcb_PrimitiveLine.getAll()).length; } catch (_e) {}
  try { vias2 = (await api.pcb_PrimitiveVia.getAll()).length; } catch (_e) {}
  try { poured = (await api.pcb_PrimitivePour.rebuildAllCopperRegions()).length; } catch (_e) {}
  try { drcPassed = await api.pcb_Drc.check(true, false, false); } catch (_e) {}
  return { ok: true, imported: !!imported, lines: lines2, vias: vias2, poured: poured, drc_passed: drcPassed };
}

async function issuePackV242(localOnly) {
  var r = await apiPost(localOnly ? "/api/issue/pack" : "/api/issue/submit", {
    anonymize: true,
    title: "GPURouter v2.4.2 plugin feedback",
    mode: v242RouteState.guideScope || "all"
  });
  if (r && r.ok) {
    var msg = localOnly ? ("本地反馈包: " + (r.zip_path || "")) : ("Issue: " + (r.issue_url || ""));
    toast(msg);
    logEvent("issue_v242", "ok", msg);
  } else {
    toast("反馈失败：" + ((r && r.message) || "unknown"));
  }
  return r;
}

async function route() {
  startBridgeLoop();
  var project = "";
  var jobId = "";
  try {
    project = requireProject(await resolveProject());
    toast("正在导出板图：" + project);
    var pull = await uploadCurrentBoard(project);
    if (!pull.ok || !pull.board_path) {
      throw new Error("导出失败：" + (pull.message || "unknown"));
    }

    var overrides = null;
    try {
      var audit = await apiGet("/api/dfm?board_path=" + encodeURIComponent(String(pull.board_path)));
      if (audit.ok && audit.dfm) overrides = audit.dfm.recommendations || null;
    } catch (_e) {}

    // v2.2 perf L1: carry the same "v2.2 布线改进（推荐）" switch set the
    // sidebar sends by default (capabilities.v22_core_keys from /api/health,
    // single source of truth).  Without it the EDA one-click path ran with
    // the plain humanlike preset only, unlike the sidebar.
    var presetEnv = {};
    try {
      var health = await apiGet("/api/health");
      var caps = health && health.capabilities;
      if (caps && Array.isArray(caps.v22_core_keys) && caps.v22_core_keys.length) {
        for (var keyIdx = 0; keyIdx < caps.v22_core_keys.length; keyIdx += 1) {
          presetEnv[String(caps.v22_core_keys[keyIdx])] = "1";
        }
      }
    } catch (_he) {}

    // v2.4.2: direct pour extraction + read-only document-layer guide polylines
    var pours = await extractPoursV242();
    var docCorridors = await extractDocumentGuidesV242();
    var guideDoc = docCorridors.length ? {
      version: "1.0",
      scope: v242RouteState.guideScope,
      overwrite_guided_nets: v242RouteState.guideScope === "guided_only",
      unguided_corridor_reserve: 0.35,
      selected_nets: v242RouteState.selectedNets || [],
      corridors: docCorridors
    } : null;
    var started = await apiPost("/api/route", {
      board_path: pull.board_path,
      project: project,
      preset: "humanlike",
      speed_mode: "quality",
      corner_style: "45",
      dfm_safe: true,
      keep_manual_routes: v242RouteState.keepManualRoutes !== false,
      max_iters: 12,
      preset_env: presetEnv,
      rule_overrides: overrides,
      pour_regions: pours.pour_regions,
      pour_nets: pours.pour_nets,
      guides: guideDoc,
      guide_scope: v242RouteState.guideScope,
      selected_nets: v242RouteState.selectedNets || []
    });
    if (!started.ok || !started.job_id) {
      throw new Error("启动布线失败：" + (started.message || "unknown"));
    }
    jobId = String(started.job_id);
    logEvent("route_start", "ok", "job=" + jobId + "; project=" + project);

    await openSidebar();

    var snapshot = null;
    // Keep polling while the job is alive.  state leaves queued/routing only
    // on done/error; a transient !state.ok (sidebar restarting, slow status
    // read) must not count as a terminal state.
    for (var index = 0; ; index += 1) {
      await sleep(POLL_MS);
      var state = await apiGet("/api/status?job_id=" + encodeURIComponent(jobId));
      if (!state.ok) continue;
      snapshot = state;
      if (state.state === "done" || state.state === "error") break;
      if (index + 1 === POLL_WARN_POLLS) {
        toast("布线仍在进行（大板可跑很久），可打开侧边栏查看实时进度");
        logEvent("route_wait", "ok", "job=" + jobId + "; elapsed=" + Math.round(((index + 1) * POLL_MS) / 1000) + "s");
      }
    }
    if (!snapshot) throw new Error("状态轮询失败，未取得任务结果");
    if (snapshot.state !== "done") {
      throw new Error("布线未成功：" + (snapshot.error || snapshot.state));
    }

    var sesText = await apiGetText("/api/download/" + encodeURIComponent(jobId) + ".ses");
    var partial = v242RouteState.guideScope === "guided_only" || (v242RouteState.selectedNets || []).length > 0;
    var pushed = await applySesIncrementalV242(sesText, {
      keepManualRoutes: true,
      expectedManualCopper: true,
      manualPreserved: typeof snapshot.manual_preserved === "boolean" ? snapshot.manual_preserved : undefined,
      manualLockWarning: typeof snapshot.manual_lock_warning === "string" ? snapshot.manual_lock_warning : "",
      incremental: partial,
      targetNets: v242RouteState.selectedNets || []
    });

    dialog([
      "布线完成：" + jobId.slice(0, 8),
      "布通率：" + (snapshot.completion_pct || 0) + "%",
      "已回写画布（走线 " + (pushed.lines || 0) + " 条 · 过孔 " + (pushed.vias || 0) + " 个）并重建铺铜。",
    ].join("\n"), "GPURouter 布线完成");
    logEvent("route_done", "ok", "job=" + jobId + "; completion=" + (snapshot.completion_pct || 0));
    return { ok: true, job_id: jobId, status: snapshot, push: pushed };
  } catch (err) {
    var message = describeError(err);
    dialog("布线失败：\n" + message, "GPURouter");
    logEvent("route", "error", "job=" + jobId + "; " + messageOf(err));
    return { ok: false, error: message, job_id: jobId };
  }
}

async function openMcpAccess() {
  var opened = await openPanel();
  if (opened.ok) {
    logEvent("mcp_access", "ok", "MITNC-1.0 AI/MCP drawer in panel");
  }
  return opened;
}

function about() {
  dialog("GPURouter 布线桥接插件 v" + VERSION + "\n"
    + "引擎：http://127.0.0.1:8765\n"
    + "用途：把当前嘉立创 PCB 推给本地 GPU 引擎，完成后写回画布并重铺铜。\n"
    + "许可：MITNC-1.0 (MIT + NO CLAUDE License)，禁止一切 Claude / Anthropic 接入", "About GPURouter");
  return { ok: true, version: VERSION };
}

function activate(_status, _arg) {
  startBridgeLoop();
  logEvent("activate", "ok", "extension loaded");
  return { ok: true, version: VERSION };
}

function deactivate() {
  stopBridgeLoop();
  logEvent("deactivate", "ok", "extension unloaded");
  return { ok: true };
}

exports.activate = activate;
exports.deactivate = deactivate;
exports.dfmSafe = dfmSafe;
exports.route = route;
exports.openSidebar = openSidebar;
exports.openPanel = openPanel;
exports.openMcpAccess = openMcpAccess;
exports.about = about;
exports.validateSesBeforeApply = validateSesBeforeApply;
exports.restoreSnapshotNative = restoreSnapshotNative;
exports.captureAndSaveSnapshot = captureAndSaveSnapshot;
exports.ripupNative = ripupNative;
exports.__esModule = true;
