// EEF plots share the existing RL-review video/URDF clock. No policy inference.
import { $, LIVE, apiGet } from "./core.js";

const COLORS = { measured: "#737373", base: "#2563eb", edited: "#15803d" };
const AXES = ["#dc2626", "#16a34a", "#7c3aed"];
let data = null, generation = 0, cursor = 0, lastTraceWindow = "";
let eefRequest = null;

function choices() {
  return {
    side: $("eef-arm").value, axis: Number($("eef-axis").value),
    span: Number($("eef-window").value),
    visible: Object.fromEntries(Object.keys(COLORS).map(k => [k, $("eef-" + k).checked])),
  };
}

function currentTime() {
  if (!data?.frame_time.length) return 0;
  const i = Math.max(0, Math.min(cursor, data.frame_time.length - 1));
  const lo = Math.floor(i), hi = Math.min(lo + 1, data.frame_time.length - 1);
  return data.frame_time[lo] + (data.frame_time[hi] - data.frame_time[lo]) * (i - lo);
}

function interval() {
  const last = data?.frame_time.at(-1) || 0;
  const span = choices().span, time = currentTime();
  return span ? [Math.max(0, time - span / 2), Math.min(last, time + span / 2)] : [0, last];
}

function nearest(layer, time) {
  if (!layer?.time.length) return -1;
  let lo = 0, hi = layer.time.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (layer.time[mid] <= time) lo = mid + 1; else hi = mid;
  }
  const i = lo - 1;
  if (i < 0 || time > (layer.end?.[i] ?? layer.time.at(-1))) return -1;
  return i;
}

function chart(canvas, curves, suffix, centerZero = false) {
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr); canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d"); ctx.scale(dpr, dpr);
  const w = rect.width, h = rect.height;
  const pad = { l: 57, r: 12, t: 16, b: 24 }, pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const [start, end] = interval();
  const values = curves.flatMap(c => c.time.flatMap((t, i) => t >= start && t <= end ? [c.value[i]] : []));
  ctx.clearRect(0, 0, w, h);
  if (!values.length) {
    ctx.fillStyle = "#737373"; ctx.font = "11px sans-serif";
    ctx.fillText("该时间段没有已确认动作", pad.l, h / 2); return;
  }
  let low = Infinity, high = -Infinity;
  for (const value of values) { low = Math.min(low, value); high = Math.max(high, value); }
  if (centerZero) { const limit = Math.max(Math.abs(low), Math.abs(high)); low = -limit; high = limit; }
  const margin = (high - low || (centerZero ? 0.01 : 0.001)) * 0.12;
  low -= margin; high += margin;
  const x = t => pad.l + (t - start) / (end - start || 1) * pw;
  const y = v => pad.t + (high - v) / (high - low) * ph;
  const digits = suffix === "mm" ? 3 : Math.min(6, Math.max(3, Math.ceil(-Math.log10((high - low) / 4)) + 1));
  ctx.font = "10px ui-monospace, monospace";
  for (let i = 0; i <= 4; i++) {
    const value = low + (high - low) * i / 4, yy = y(value);
    ctx.strokeStyle = "#ecebe8"; ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
    ctx.fillStyle = "#737373"; ctx.textAlign = "right";
    ctx.fillText(value.toFixed(digits), pad.l - 6, yy + 3);
    const t = start + (end - start) * i / 4;
    ctx.textAlign = "center"; ctx.fillText(t.toFixed(1) + "s", x(t), h - 5);
  }
  ctx.save(); ctx.beginPath(); ctx.rect(pad.l, pad.t, pw, ph); ctx.clip();
  for (const curve of curves) {
    ctx.strokeStyle = curve.color; ctx.lineWidth = curve.width || 1.6;
    ctx.beginPath(); let previous = -1;
    for (let i = 0; i < curve.time.length; i++) {
      if (curve.time[i] < start || curve.time[i] > end) { previous = -1; continue; }
      const xx = x(curve.time[i]), yy = y(curve.value[i]);
      if (previous < 0 || curve.segment[i] !== curve.segment[previous]) ctx.moveTo(xx, yy);
      else ctx.lineTo(xx, yy);
      previous = i;
    }
    ctx.stroke();
  }
  ctx.strokeStyle = "#e8590c"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(x(currentTime()), pad.t); ctx.lineTo(x(currentTime()), pad.t + ph); ctx.stroke();
  ctx.restore();
}

function draw() {
  if (!data || !LIVE.replayMode) return;
  $("replay-eef").dataset.frame = String(cursor);
  $("replay-eef").dataset.sourceTime = String(currentTime());
  const opt = choices(), curves = [];
  if (data.assistance && window.Scene3D?.setReplayAssistance) {
    const row = nearest(data.assistance, currentTime());
    window.Scene3D.setReplayAssistance(row < 0 ? null : data.assistance.rows[row]);
  }
  for (const [kind, layer] of Object.entries(data.layers)) {
    if (!opt.visible[kind]) continue;
    curves.push({ ...layer, value: layer.xyz[opt.side].map(v => v[opt.axis]), color: COLORS[kind],
                  width: kind === "base" ? 2.8 : 1.5 });
  }
  chart($("eef-position-cv"), curves, "m");
  const base = data.layers.base, edited = data.layers.edited;
  const delta = base && edited ? [0, 1, 2].map(axis => ({
    time: base.time, segment: base.segment, color: AXES[axis],
    value: base.xyz[opt.side].map((v, i) => (edited.xyz[opt.side][i][axis] - v[axis]) * 1000),
  })) : [];
  chart($("eef-delta-cv"), delta, "mm", true);
  const i = nearest(base, currentTime());
  $("eef-value").textContent = i >= 0
    ? "当前 ΔXYZ [" + base.xyz[opt.side][i].map((v, a) =>
      ((edited.xyz[opt.side][i][a] - v) * 1000).toFixed(3)).join(", ") + "] mm"
    : "当前帧无已确认的 EXPO 动作";
  if (window.Scene3D?.setReplayEef) {
    const [start, end] = interval();
    const key = JSON.stringify([start.toFixed(1), end.toFixed(1), opt.side, opt.visible]);
    if (key !== lastTraceWindow) {
      window.Scene3D.setReplayEef(data.layers, opt.side, opt.visible, start, end);
      lastTraceWindow = key;
    }
    window.Scene3D.setReplayEefCursor(currentTime());
  }
}

export function clearReplayEef() {
  generation++; data = null; lastTraceWindow = "";
  if (eefRequest) eefRequest.abort();
  eefRequest = null;
  delete $("replay-eef").dataset.frame;
  delete $("replay-eef").dataset.sourceTime;
  delete $("replay-eef").dataset.episode;
  $("replay-eef").hidden = true;
  for (const id of ["eef-position-cv", "eef-delta-cv"]) {
    const canvas = $(id); canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  }
  $("eef-value").textContent = "";
  window.Scene3D?.clearReplayEef?.();
  window.Scene3D?.clearReplayAssistance?.();
  requestAnimationFrame(() => window.Scene3D?.resize());
}

export async function loadReplayEef(datasetDir, episode) {
  clearReplayEef();
  const ticket = generation;
  const controller = new AbortController();
  eefRequest = controller;
  $("replay-eef").hidden = false;
  $("eef-source").textContent = "正在计算 FK 与读取已确认的 EXPO 动作…";
  $("eef-source").classList.remove("error");
  try {
    // Full-episode FK is a user-selected computation, not a five-second poll.
    // Its lifetime ends when the user switches/leaves this replay.
    const result = await apiGet("/api/replay_eef?" + new URLSearchParams({ dataset_dir: datasetDir, episode }),
      { timeoutMs: 0, signal: controller.signal });
    if (ticket !== generation) return false;
    if (!result.available) throw new Error(result.error || "EEF 数据不可用");
    data = result; cursor = LIVE.cursorFrac ?? LIVE.cursor;
    $("replay-eef").dataset.episode = String(result.episode_index);
    $("eef-source").textContent = result.reason +
      (result.comparison_available ? ` · ${result.decisions} 个决策 · ${result.versions.length} 个策略版本` : "");
    $("eef-source").classList.remove("error");
    for (const kind of ["base", "edited"]) $("eef-" + kind).disabled = !result.comparison_available;
    requestAnimationFrame(() => window.Scene3D?.resize());
    draw();
    return true;
  } catch (error) {
    if (ticket !== generation) return false;
    $("eef-source").textContent = "EEF 回放失败：" + error.message;
    $("eef-source").classList.add("error");
    console.error("EEF replay failed", error);
    return false;
  } finally {
    if (eefRequest === controller) eefRequest = null;
  }
}

export function setReplayEefCursor(frame) { cursor = Number(frame) || 0; draw(); }
for (const id of ["eef-arm", "eef-axis", "eef-window", "eef-measured", "eef-base", "eef-edited"]) {
  $(id).addEventListener("change", () => { lastTraceWindow = ""; draw(); });
}
$("eef-focus").addEventListener("click", () => window.Scene3D?.focusReplayEef?.());
window.addEventListener("resize", draw);
window.addEventListener("eva:scene-ready", draw);
