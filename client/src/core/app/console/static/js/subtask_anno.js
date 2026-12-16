// subtask_anno.js: subtask segment annotation panel under the scrub bar (review mode).
//
// Lifecycle: replay.js calls subtaskAnnoLoad() when a review episode mounts (owners
// rl/collect/rollout via loadReviewPlayback, replay via loadReplaySeries) and
// subtaskAnnoReset() on every teardown path (exitReplayMode + loader prologues +
// failure branches). This module only imports core.js — importing replay.js back
// would create a cycle.
//
// Interactions: pick a palette chip, drag on the track to create a segment, drag a
// segment's side handles to adjust its edges, click a segment to select, DELETE /
// Del removes it, SAVE persists the whole list (full-replace) to
// meta/episodes.jsonl via /api/subtask_annotate.

import { $, LIVE, S, apiPost, clientTrace } from "./core.js";

// Owners whose review shows the panel. "rollout" is the RL tab's rollout-save
// review (collect.js reviewRolloutEpisode → loadReviewPlayback(..., "rollout")).
const SUBTASK_ANNO_OWNERS = new Set(["rl", "collect", "replay", "rollout"]);

let annoSeq = 0; // rapid-switch guard, mirrors replay.js replayLoadSeq
let annoDir = ""; // dataset_dir of the loaded episode
let annoEpisode = -1;
let annoQc = ""; // qc_verdict of the loaded episode (collection quality)
let annoOutcome = ""; // task_outcome of the loaded episode: "success" | "failure" | ""
let segments = []; // [{ id:Number, subtask:String, start:Int, end:Int }]
let failures = []; // recovery lane: [{ id, subtask, start, end }] = 接管/失败瞬间 -> 子任务完成
let nextSegId = 1; // client-only identity for select/drag (shared across lanes)
let activeSubtaskId = ""; // palette selection (persists across episodes)
let selectedSegId = null; // selected subtask segment
let selectedFailId = null; // selected failure segment (selecting one lane clears the other)
let dirty = false;
let drag = null; // { segId, mode:"start"|"end", preState } while edge-dragging (subtask lane)
let dragGhost = null; // { subtask, start, end, _anchor } while creating (subtask lane)
let failDrag = null; // { failId, mode:"start"|"end"|"move", grabOffset, preState } (failure lane)
let failGhost = null; // { subtask, start, end, _anchor } while creating (failure lane)
let undoStack = []; // pre-mutation {segments, failures} snapshots (JSON strings), newest last
let booted = false;

function subtasksConfig() {
  return (S.CFG && S.CFG.subtasks) || [];
}

function subtaskById(id) {
  return subtasksConfig().find((entry) => entry.id === id) || null;
}

function panelEnabled() {
  return (
    LIVE.replayMode &&
    SUBTASK_ANNO_OWNERS.has(LIVE.replayOwner) &&
    subtasksConfig().length > 0 &&
    LIVE.n > 0
  );
}

function snapshotState() {
  return JSON.stringify({ segments, failures });
}

function syncPanel() {
  const panel = $("stage-subtask-anno");
  if (!panel) return;
  panel.classList.toggle("on", panelEnabled());
  if (panelEnabled()) {
    render();
    syncTrackAlignment();
  }
}

// Align the annotation track's horizontal extent with the scrub bar's range input
// (which does not span the full panel: play button + labels sit to its left).
// Deltas are accumulated in JS numbers so repeated calls stay idempotent.
let trackMarginLeft = 0;
let trackMarginRight = 0;

function syncTrackAlignment() {
  const range = $("scrub-range");
  const track = $("subtask-track");
  const failTrack = $("subtask-fail-track");
  if (!range || !track) return;
  const rr = range.getBoundingClientRect();
  const tr = track.getBoundingClientRect();
  if (rr.width <= 0 || tr.width <= 0) return; // panel hidden — skip
  trackMarginLeft += rr.left - tr.left;
  trackMarginRight += tr.right - rr.right;
  for (const t of [track, failTrack]) {
    if (!t) continue;
    t.style.marginLeft = `${Math.max(0, trackMarginLeft)}px`;
    t.style.marginRight = `${Math.max(0, trackMarginRight)}px`;
  }
}

// Playhead marker synced to the scrub cursor: reads #scrub-range's own value/max so
// it matches the scrub bar by construction (seeking and playback both update it).
function tickPlayhead() {
  const panel = $("stage-subtask-anno");
  const heads = [$("subtask-playhead"), $("subtask-fail-playhead")].filter(Boolean);
  if (!panel || !heads.length) return;
  const range = $("scrub-range");
  const max = Number(range && range.max) || 0;
  const visible = panel.classList.contains("on") && max > 0 && range && !range.disabled;
  const frac = visible ? Math.max(0, Math.min(1, Number(range.value) / max)) : 0;
  for (const ph of heads) {
    ph.style.display = visible ? "" : "none";
    if (visible) ph.style.left = frac * 100 + "%";
  }
}

function pushUndo(snapshot) {
  undoStack.push(snapshot != null ? snapshot : snapshotState());
  if (undoStack.length > 50) undoStack.shift();
  updateUndoButton();
}

function undoEdit() {
  if (!undoStack.length) return;
  const prev = JSON.parse(undoStack.pop());
  // snapshots from before the failure lane was added were bare segment arrays
  segments = (Array.isArray(prev) ? prev : prev.segments || []).map((s) => ({ ...s }));
  failures = (Array.isArray(prev) ? [] : prev.failures || []).map((s) => ({ ...s }));
  const maxId = [...segments, ...failures].reduce((m, s) => Math.max(m, s.id), 0);
  nextSegId = maxId + 1;
  selectedSegId = null;
  selectedFailId = null;
  markDirty();
  render();
  updateUndoButton();
}

function updateUndoButton() {
  const btn = $("subtask-undo");
  if (btn) btn.disabled = undoStack.length === 0;
}

function frameFromEvent(event, trackId) {
  const track = $(trackId || "subtask-track");
  const rect = track.getBoundingClientRect();
  if (rect.width <= 0 || LIVE.n < 2) return 0;
  const frac = (event.clientX - rect.left) / rect.width;
  const frame = Math.round(frac * (LIVE.n - 1));
  return Math.max(0, Math.min(LIVE.n - 1, frame));
}

// Snap radius in px, converted to frames at drag time so it feels consistent visually.
const SNAP_PX = 10;

function snapFrame(frame, excludeSegId) {
  // Snap to segment edges (BOTH lanes — failure spans usually pin to subtask
  // boundaries) and the scrub playhead, so segments butt together exactly and
  // edges can be pinned to reviewed moments.
  const track = $("subtask-track");
  const rect = track.getBoundingClientRect();
  const span = Math.max(1, LIVE.n - 1);
  const radius = rect.width > 0 ? Math.max(1, Math.round((SNAP_PX / rect.width) * span)) : 0;
  const range = $("scrub-range");
  const candidates = [];
  for (const seg of [...segments, ...failures]) {
    if (seg.id === excludeSegId) continue;
    candidates.push(seg.start, seg.end);
  }
  if (range && !range.disabled && Number(range.max) > 0) {
    candidates.push(Math.round((Number(range.value) / Number(range.max)) * span));
  }
  let best = frame;
  let bestDist = radius + 1;
  for (const c of candidates) {
    const d = Math.abs(c - frame);
    if (d <= radius && d < bestDist) {
      best = c;
      bestDist = d;
    }
  }
  return Math.max(0, Math.min(span, best));
}

function segLeftPct(seg) {
  return (seg.start / Math.max(1, LIVE.n - 1)) * 100 + "%";
}

function segWidthPct(seg) {
  return ((seg.end - seg.start) / Math.max(1, LIVE.n - 1)) * 100 + "%";
}

function segColor(subtask) {
  const entry = subtaskById(subtask);
  return entry ? entry.color : "#9AA0A6"; // unknown ids still render (neutral gray)
}

function segLabel(subtask) {
  const entry = subtaskById(subtask);
  return entry ? entry.name : subtask;
}

function renderPalette() {
  const holder = $("subtask-palette");
  if (!holder) return;
  holder.replaceChildren();
  for (const entry of subtasksConfig()) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "subtask-chip" + (entry.id === activeSubtaskId ? " active" : "");
    chip.dataset.subtaskId = entry.id;
    const swatch = document.createElement("i");
    swatch.style.background = entry.color;
    chip.appendChild(swatch);
    chip.appendChild(document.createTextNode(entry.name));
    holder.appendChild(chip);
  }
}

function makeSegNode(seg) {
  const node = document.createElement("div");
  node.className = "subtask-seg" + (seg.id === selectedSegId ? " selected" : "");
  node.style.left = segLeftPct(seg);
  node.style.width = segWidthPct(seg);
  node.style.background = segColor(seg.subtask);
  node.dataset.segId = String(seg.id);

  const label = document.createElement("span");
  label.className = "subtask-seg-label";
  label.textContent = segLabel(seg.subtask);
  node.appendChild(label);

  const left = document.createElement("div");
  left.className = "subtask-seg-handle left";
  left.dataset.segId = String(seg.id);
  left.dataset.edge = "start";
  node.appendChild(left);
  const right = document.createElement("div");
  right.className = "subtask-seg-handle right";
  right.dataset.segId = String(seg.id);
  right.dataset.edge = "end";
  node.appendChild(right);
  return node;
}

function renderTrack() {
  const track = $("subtask-track");
  if (!track) return;
  const empty = $("subtask-track-empty");
  const playhead = $("subtask-playhead");
  track.replaceChildren();
  const items = dragGhost ? [...segments, dragGhost] : segments;
  for (const seg of items) track.appendChild(makeSegNode(seg));
  if (empty) track.appendChild(empty);
  if (empty) empty.style.display = segments.length || dragGhost ? "none" : "";
  if (playhead) track.appendChild(playhead); // survives re-renders, stays on top
}

function makeFailNode(seg) {
  const node = document.createElement("div");
  node.className = "subtask-fail-seg" + (seg.id === selectedFailId ? " selected" : "");
  node.style.left = segLeftPct(seg);
  node.style.width = segWidthPct(seg);
  node.dataset.failId = String(seg.id);
  node.title = `${segLabel(seg.subtask)}失败恢复: start=${seg.start} (失败瞬间) -> end=${seg.end} (子任务完成) — drag to move, handles to resize`;

  const label = document.createElement("span");
  label.className = "subtask-seg-label";
  label.textContent = `${segLabel(seg.subtask)}恢复`;
  node.appendChild(label);

  for (const edge of ["start", "end"]) {
    const handle = document.createElement("div");
    handle.className = "subtask-seg-handle " + (edge === "start" ? "left" : "right");
    handle.dataset.failId = String(seg.id);
    handle.dataset.edge = edge;
    node.appendChild(handle);
  }
  return node;
}

function renderFailTrack() {
  const track = $("subtask-fail-track");
  if (!track) return;
  const empty = $("subtask-fail-track-empty");
  const playhead = $("subtask-fail-playhead");
  track.replaceChildren();
  const items = failGhost ? [...failures, failGhost] : failures;
  for (const seg of items) track.appendChild(makeFailNode(seg));
  if (empty) track.appendChild(empty);
  if (empty) empty.style.display = failures.length || failGhost ? "none" : "";
  if (playhead) track.appendChild(playhead);
}

function render() {
  renderPalette();
  renderTrack();
  renderFailTrack();
  const del = $("subtask-delete");
  if (del) del.disabled = selectedSegId == null && selectedFailId == null;
  const unsaved = $("subtask-unsaved");
  if (unsaved) unsaved.style.display = dirty ? "" : "none";
  const outcomeBtn = $("subtask-outcome");
  if (outcomeBtn) {
    // no pending state: anything not explicitly "failure" is success
    const isFail = annoOutcome === "failure";
    outcomeBtn.textContent = isFail ? "✗ 失败" : "✓ 成功";
    outcomeBtn.classList.toggle("fail", isFail);
    outcomeBtn.title = isFail
      ? "task_outcome=failure — click to mark success"
      : "task_outcome=success — click to mark failure";
  }
}

async function setTaskOutcome(outcome) {
  if (!annoDir || annoEpisode < 0) return;
  const seq = annoSeq;
  try {
    const r = await apiPost("/api/task_outcome",
      { dataset_dir: annoDir, episode: annoEpisode, outcome }, { timeoutMs: 0 });
    if (seq !== annoSeq) return;
    if (r && r.ok) {
      annoOutcome = outcome;
      render();
      clientTrace("subtask.outcome", { episode: annoEpisode, outcome });
    } else {
      setStatus(`✗ ${(r && r.error) || "outcome save failed"}`);
    }
  } catch (e) {
    setStatus("✗ outcome save failed");
  }
}

function setStatus(text) {
  const node = $("subtask-status");
  if (node) node.textContent = text;
}

function markDirty() {
  dirty = true;
  const unsaved = $("subtask-unsaved");
  if (unsaved) unsaved.style.display = "";
}

async function saveSegments() {
  if (!annoDir || annoEpisode < 0) {
    setStatus("✗ no episode loaded");
    return;
  }
  const seq = annoSeq;
  setStatus("saving…");
  const payload = {
    dataset_dir: annoDir,
    episode: annoEpisode,
    segments: segments.map(({ subtask, start, end }) => ({
      subtask,
      start_frame: start,
      end_frame: end,
    })),
    recoveries: failures.map(({ subtask, start, end }) => ({
      subtask,
      start_frame: start,
      end_frame: end,
    })),
  };
  const r = await apiPost("/api/subtask_annotate", payload, { timeoutMs: 0 });
  if (seq !== annoSeq) return; // episode switched mid-save
  if (r && r.ok) {
    dirty = false;
    $("subtask-unsaved").style.display = "none";
    setStatus(`saved ${segments.length} segment(s), ${failures.length} recovery span(s)`);
    clientTrace("subtask.save.end", { episode: annoEpisode, count: segments.length, recoveries: failures.length });
  } else {
    setStatus(`✗ ${(r && r.error) || "save failed"}`);
  }
}

function deleteSelected() {
  if (selectedSegId == null && selectedFailId == null) return;
  pushUndo();
  if (selectedSegId != null) {
    segments = segments.filter((seg) => seg.id !== selectedSegId);
    selectedSegId = null;
  }
  if (selectedFailId != null) {
    failures = failures.filter((seg) => seg.id !== selectedFailId);
    selectedFailId = null;
  }
  markDirty();
  render();
}

function onTrackPointerDown(event) {
  if (!panelEnabled()) return;
  // Only start a create-drag on bare track (or the empty hint), not on segments.
  if (event.target.closest(".subtask-seg")) return;
  if (!activeSubtaskId) {
    setStatus("select a subtask first");
    return;
  }
  event.preventDefault();
  const anchor = snapFrame(frameFromEvent(event), null);
  // the new segment lives in the free gap containing the anchor (no overlaps, ever)
  const others = [...segments].sort((a, b) => a.start - b.start);
  let gLo = 0;
  let gHi = LIVE.n - 1;
  for (const s of others) {
    if (s.end <= anchor) gLo = Math.max(gLo, s.end);
    else if (s.start >= anchor) gHi = Math.min(gHi, s.start);
  }
  if (gHi - gLo < 1) {
    setStatus("no free space here — delete or shrink a segment first");
    return;
  }
  dragGhost = { subtask: activeSubtaskId, start: anchor, end: anchor, _anchor: anchor, _lo: gLo, _hi: gHi };
  selectedSegId = null;
  selectedFailId = null;
  renderTrack();
}

function onSegmentPointerDown(event) {
  const segNode = event.target.closest(".subtask-seg");
  if (!segNode) return;
  event.preventDefault();
  selectedSegId = Number(segNode.dataset.segId);
  selectedFailId = null; // lanes select exclusively
  render();
}

// --- failure-recovery lane (failure_recoveries: 失败瞬间 -> 子任务完成 spans) ---

function onFailTrackPointerDown(event) {
  if (!panelEnabled()) return;
  if (event.target.closest(".subtask-fail-seg")) return;
  if (!activeSubtaskId) {
    setStatus("select a subtask first");
    return;
  }
  event.preventDefault();
  const anchor = snapFrame(frameFromEvent(event, "subtask-fail-track"), null);
  // failure spans live on their own lane: they MAY overlap subtask segments (a
  // failure happens during one) — only clamped to the episode extent.
  failGhost = { subtask: activeSubtaskId, start: anchor, end: anchor, _anchor: anchor };
  selectedSegId = null;
  selectedFailId = null;
  renderFailTrack();
}

function onFailSegPointerDown(event) {
  const segNode = event.target.closest(".subtask-fail-seg");
  if (!segNode) return;
  event.preventDefault();
  const failId = Number(segNode.dataset.failId);
  const seg = failures.find((s) => s.id === failId);
  if (!seg) return;
  selectedFailId = failId;
  selectedSegId = null;
  // body-drag = MOVE the whole span (grab offset keeps the cursor's relative position)
  const frame = frameFromEvent(event, "subtask-fail-track");
  failDrag = { failId, mode: "move", grabOffset: frame - seg.start, preState: snapshotState() };
  render();
}

function onFailHandlePointerDown(event) {
  const handle = event.target.closest(".subtask-seg-handle");
  if (!handle) return;
  event.preventDefault();
  event.stopPropagation();
  const failId = Number(handle.dataset.failId);
  const seg = failures.find((s) => s.id === failId);
  if (!seg) return;
  failDrag = { failId, mode: handle.dataset.edge === "start" ? "start" : "end", preState: snapshotState() };
  selectedFailId = failId;
  selectedSegId = null;
  render();
}

function onHandlePointerDown(event) {
  const handle = event.target.closest(".subtask-seg-handle");
  if (!handle) return;
  event.preventDefault();
  event.stopPropagation();
  const segId = Number(handle.dataset.segId);
  const seg = segments.find((s) => s.id === segId);
  if (!seg) return;
  drag = { segId, mode: handle.dataset.edge === "start" ? "start" : "end", preState: snapshotState() };
  selectedSegId = segId;
  selectedFailId = null;
  render();
}

function onPointerMove(event) {
  if (dragGhost) {
    const cur = snapFrame(frameFromEvent(event), null);
    const lo = Math.max(0, Math.min(dragGhost._lo, dragGhost._anchor));
    const hi = Math.min(LIVE.n - 1, Math.max(dragGhost._hi, dragGhost._anchor));
    const c = Math.max(lo, Math.min(hi, cur));
    dragGhost.start = Math.min(dragGhost._anchor, c);
    dragGhost.end = Math.max(dragGhost._anchor, c);
    renderTrack();
  } else if (failGhost) {
    const cur = snapFrame(frameFromEvent(event, "subtask-fail-track"), null);
    failGhost.start = Math.min(failGhost._anchor, cur);
    failGhost.end = Math.max(failGhost._anchor, cur);
    renderFailTrack();
  } else if (failDrag) {
    const seg = failures.find((s) => s.id === failDrag.failId);
    if (!seg) return;
    const cur = snapFrame(frameFromEvent(event, "subtask-fail-track"), failDrag.failId);
    const span = Math.max(1, LIVE.n - 1);
    if (failDrag.mode === "move") {
      const len = seg.end - seg.start;
      let start = cur - failDrag.grabOffset;
      start = Math.max(0, Math.min(span - len, start));
      seg.start = start;
      seg.end = start + len;
    } else if (failDrag.mode === "start") {
      seg.start = Math.max(0, Math.min(cur, seg.end - 1));
    } else {
      seg.end = Math.min(span, Math.max(cur, seg.start + 1));
    }
    renderFailTrack();
  } else if (drag) {
    const seg = segments.find((s) => s.id === drag.segId);
    if (!seg) return;
    const cur = snapFrame(frameFromEvent(event), drag.segId);
    const others = segments.filter((s) => s.id !== seg.id).sort((a, b) => a.start - b.start);
    if (drag.mode === "start") {
      seg.start = Math.min(cur, seg.end - 1);
      const prev = others.filter((s) => s.end <= seg.end).pop(); // nearest segment before us
      if (prev) seg.start = Math.max(seg.start, prev.end);       // no overlap: stop at neighbor's edge
    } else {
      seg.end = Math.max(cur, seg.start + 1);
      const next = others.find((s) => s.start >= seg.start);
      if (next) seg.end = Math.min(seg.end, next.start);
    }
    seg.start = Math.max(0, seg.start);
    seg.end = Math.min(LIVE.n - 1, seg.end);
    renderTrack();
  }
}

function onPointerUp() {
  if (dragGhost) {
    if (dragGhost.end > dragGhost.start) {
      pushUndo();
      const created = { id: nextSegId++, subtask: dragGhost.subtask, start: dragGhost.start, end: dragGhost.end };
      segments.push(created);
      selectedSegId = created.id;
      markDirty();
    }
    dragGhost = null;
    render();
  }
  if (failGhost) {
    if (failGhost.end > failGhost.start) {
      pushUndo();
      const created = { id: nextSegId++, subtask: failGhost.subtask, start: failGhost.start, end: failGhost.end };
      failures.push(created);
      selectedFailId = created.id;
      markDirty();
    }
    failGhost = null;
    render();
  }
  if (failDrag) {
    if (failDrag.preState !== snapshotState()) pushUndo(failDrag.preState);
    failDrag = null;
    markDirty();
    render();
  }
  if (drag) {
    if (drag.preState !== snapshotState()) pushUndo(drag.preState);
    drag = null;
    markDirty();
    render();
  }
}

function onKeyDown(event) {
  const panel = $("stage-subtask-anno");
  if (!panel || !panel.classList.contains("on")) return;
  const tag = event.target && event.target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if ((event.ctrlKey || event.metaKey) && (event.key === "z" || event.key === "Z")) {
    if (undoStack.length) {
      event.preventDefault();
      undoEdit();
    }
  } else if (event.key === "Delete" || event.key === "Backspace") {
    if (selectedSegId != null || selectedFailId != null) {
      event.preventDefault();
      deleteSelected();
    }
  } else if (event.key === "Escape") {
    if (selectedSegId != null || selectedFailId != null) {
      selectedSegId = null;
      selectedFailId = null;
      render();
    }
  }
}

export function initSubtaskAnno() {
  if (booted) return;
  booted = true;
  $("subtask-save").addEventListener("click", () => void saveSegments());
  $("subtask-delete").addEventListener("click", deleteSelected);
  $("subtask-undo").addEventListener("click", undoEdit);
  $("subtask-outcome").addEventListener("click", () => {
    void setTaskOutcome(annoOutcome === "failure" ? "success" : "failure");
  });
  window.addEventListener("resize", () => {
    syncTrackAlignment();
    tickPlayhead();
  });
  setInterval(tickPlayhead, 80); // playhead sync: matches the replay UI update cadence
  $("subtask-palette").addEventListener("click", (event) => {
    const chip = event.target.closest(".subtask-chip");
    if (!chip) return;
    activeSubtaskId = chip.dataset.subtaskId || "";
    renderPalette();
  });
  $("subtask-track").addEventListener("pointerdown", (event) => {
    if (event.target.closest(".subtask-seg-handle")) {
      onHandlePointerDown(event);
    } else if (event.target.closest(".subtask-seg")) {
      onSegmentPointerDown(event);
    } else {
      onTrackPointerDown(event);
    }
  });
  $("subtask-fail-track").addEventListener("pointerdown", (event) => {
    if (event.target.closest(".subtask-seg-handle")) {
      onFailHandlePointerDown(event);
    } else if (event.target.closest(".subtask-fail-seg")) {
      onFailSegPointerDown(event);
    } else {
      onFailTrackPointerDown(event);
    }
  });
  window.addEventListener("pointermove", onPointerMove);
  window.addEventListener("pointerup", onPointerUp);
  window.addEventListener("pointercancel", onPointerUp);
  window.addEventListener("keydown", onKeyDown);
}

export async function subtaskAnnoLoad(datasetDir, episodeId, owner) {
  annoSeq += 1;
  const seq = annoSeq;
  annoDir = String(datasetDir || "");
  annoEpisode = Number(episodeId) || 0;
  segments = [];
  failures = [];
  selectedSegId = null;
  selectedFailId = null;
  drag = null;
  dragGhost = null;
  failDrag = null;
  failGhost = null;
  dirty = false;
  undoStack = [];
  updateUndoButton();
  $("subtask-unsaved").style.display = "none";
  if (!subtasksConfig().length) {
    subtaskAnnoReset();
    return;
  }
  if (!activeSubtaskId) activeSubtaskId = subtasksConfig()[0].id;
  syncPanel();
  render();
  setStatus("loading labels…");
  clientTrace("subtask.load.begin", { episode: annoEpisode, dataset_dir: annoDir, owner });
  let r = null;
  try {
    r = await apiPost("/api/episode_subtasks", { dataset_dir: annoDir, episode: annoEpisode }, { timeoutMs: 0 });
  } catch (e) {
    // network/timeout: leave the panel up with empty state
  }
  if (seq !== annoSeq) return; // stale load dropped
  const toSeg = (s) => ({
    id: nextSegId++,
    subtask: String(s.subtask || ""),
    start: Math.max(0, Math.trunc(Number(s.start_frame) || 0)),
    end: Math.max(0, Math.trunc(Number(s.end_frame) || 0)),
  });
  segments = ((r && r.ok && r.segments) || []).map(toSeg).filter((s) => s.end > s.start);
  failures = ((r && r.ok && r.recoveries) || []).map(toSeg).filter((s) => s.end > s.start);
  annoQc = String((r && r.qc_verdict) || "");
  annoOutcome = String((r && r.task_outcome) || "");
  render();
  setStatus(
    segments.length || failures.length
      ? `loaded ${segments.length} segment(s), ${failures.length} recovery span(s)`
      : "no labels yet"
  );
  clientTrace("subtask.load.end", { episode: annoEpisode, count: segments.length, recoveries: failures.length });
}

export function subtaskAnnoReset() {
  annoSeq += 1; // drops any in-flight load/save callbacks
  annoDir = "";
  annoEpisode = -1;
  annoQc = "";
  annoOutcome = "";
  segments = [];
  failures = [];
  selectedSegId = null;
  selectedFailId = null;
  drag = null;
  dragGhost = null;
  failDrag = null;
  failGhost = null;
  dirty = false;
  undoStack = [];
  updateUndoButton();
  for (const trackId of ["subtask-track", "subtask-fail-track"]) {
    const track = $(trackId);
    if (track) {
      track.style.marginLeft = "";
      track.style.marginRight = "";
    }
  }
  trackMarginLeft = 0;
  trackMarginRight = 0;
  const panel = $("stage-subtask-anno");
  if (panel) panel.classList.remove("on");
  const unsaved = $("subtask-unsaved");
  if (unsaved) unsaved.style.display = "none";
}
