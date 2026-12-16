// rl.js: RL rollout/HIL controls, saved-episode replay, and Critic telemetry.
import { $, LIVE, S, apiGet, apiPost, clientTrace, setCommandMetadata } from "./core.js";
import { drawLiveCharts, updateScrub } from "./charts.js";
import { exitReplayMode, loadReviewPlayback } from "./replay.js";
import { renderRlGripper, updateGuide } from "./run.js";
import { renderLearnerConfig } from "./learner.js";

let selectedEpisode = null;
let seriesPolling = false;
let replayRequestId = 0;
let rlReplayRequestPending = false;
let rlSetupTimer = null;
let rlSetupRequestPending = false;
let rlSelectionChain = Promise.resolve();
let rlSelectionGeneration = 0;
let rlPendingTask = null;
let rlPendingPolicy = null;
let rlSavedRenderKey = "";
let rlSavedStatusKey = "";
let rlSaveSetupPending = false;

function queueRlSelection(path, body) {
  const generation = ++rlSelectionGeneration;
  rlSelectionChain = rlSelectionChain
    .catch(() => {})
    .then(() => apiPost(path, body))
    .then((response) => {
      if (!response || response.ok === false) {
        throw new Error((response && response.error) || `${path} failed`);
      }
    })
    .catch((error) => {
      if (generation !== rlSelectionGeneration) return;
      S.STATUS.last_error = String(error);
      renderRlStatus(S.STATUS);
    });
  return rlSelectionChain;
}

function requestRlSetup() {
  if (rlSetupRequestPending) return;
  rlSetupRequestPending = true;
  apiPost("/api/rl/setup").then(
    () => { rlSetupRequestPending = false; },
    () => { rlSetupRequestPending = false; },
  );
}

function scheduleRlSetup() {
  if (rlSetupTimer !== null) clearTimeout(rlSetupTimer);
  rlSetupTimer = setTimeout(() => {
    rlSetupTimer = null;
    const status = S.STATUS || {};
    if (!S.rlTask || S.rlPolicy === "" || status.is_setup_done || status.setup_stage || status.session_status === "running") return;
    if (status.last_error && !status.is_setup_done) return;
    requestRlSetup();
  }, 0);
}

function addPlaceholder(select, label) {
  const option = document.createElement("option");
  option.value = "";
  option.disabled = true;
  option.textContent = label;
  select.appendChild(option);
}

function fillSelect(select, items, placeholder, selected) {
  select.innerHTML = "";
  addPlaceholder(select, placeholder);
  items.forEach((item, index) => {
    const option = document.createElement("option");
    option.value = String(item.value != null ? item.value : (item.slot != null ? item.slot : index));
    option.textContent = `${String(index + 1).padStart(2, "0")} ${item.name || item}`;
    select.appendChild(option);
  });
  select.value = selected == null ? "" : String(selected);
  select.classList.toggle("has-value", !!select.value);
}

function updateLearnerBadge(metadata) {
  const strategy = $("rl-strategy");
  if (!strategy) return;
  const learner = metadata && metadata.learner ? String(metadata.learner) : "";
  const base = String(strategy.dataset.base || strategy.textContent).split(" · ")[0];
  if (!strategy.dataset.base) strategy.dataset.base = base;
  strategy.textContent = learner ? `${strategy.dataset.base} · ${learner}` : strategy.dataset.base;
  strategy.title = learner ? `learner policy server: ${learner}` : "";
}

function syncPolicySelects() {
  const vla = $("rl-vla-list");
  const rlSelect = $("rl-rl-list");
  const vlaLink = $("rl-vla-link");
  const rlLink = $("rl-rl-link");
  const status = S.STATUS || {};
  const rl = (status.rl) || {};
  const connected = !!status.policy_connected;
  const meta = rl.policy_metadata || {};
  const standbyMeta = rl.standby_metadata || {};
  if (vla) vla.classList.toggle("has-value", !!S.rlVla);
  if (rlSelect) rlSelect.classList.toggle("has-value", !!S.rlRl);
  // Highlight whichever picker is currently ACTING (driving the rollout).
  const vlaDriving = S.rlVla && rl.selected_policy_slot != null && String(rl.selected_policy_slot) === S.rlVla;
  const rlDriving = S.rlRl && rl.selected_policy_slot != null && String(rl.selected_policy_slot) === S.rlRl;
  if (vla) vla.classList.toggle("acting", vlaDriving);
  if (rlSelect) rlSelect.classList.toggle("acting", rlDriving);
  // Acting (VLA) and standby (RL) connections are independent: each link
  // reports its own server, so an offline standby never masks a healthy VLA.
  const vlaOnline = connected
    ? meta.learner
      ? `ONLINE · ${String(meta.learner).toUpperCase()}`
      : "ONLINE"
    : "OFFLINE";
  const rlOnline = !!rl.standby_connected
    ? standbyMeta.learner
      ? `ONLINE · ${String(standbyMeta.learner).toUpperCase()}`
      : "ONLINE"
    : "OFFLINE";
  if (vlaLink) {
    vlaLink.textContent = S.rlVla ? (vlaDriving ? "DRIVE · " : "") + vlaOnline : "REQUIRED";
    vlaLink.classList.toggle("ok", !!S.rlVla && connected);
  }
  if (rlLink) {
    rlLink.textContent = S.rlRl ? (rlDriving ? "DRIVE · " : "") + rlOnline : "OPTIONAL";
    rlLink.classList.toggle("ok", !!S.rlRl && (rlDriving ? connected : !!rl.standby_connected));
  }
  const switchBtn = $("rl-b-switch");
  if (switchBtn) {
    // Bidirectional hand-off: acting <-> standby. Enabled once an RL policy
    // is selected; while it drives, the same button returns control to the
    // (previous acting) standby policy — the server's built-in 4.1B reference
    // model when the VLA slot is the standby.
    switchBtn.disabled = !S.rlRl || !rl.active;
    switchBtn.textContent = rlDriving
      ? "⇄ SWITCH TO VLA REFERENCE"
      : "⇄ HAND CONTROL TO RL POLICY";
  }
}

function syncTaskChip(select) {
  const chip = $("rl-task-chip");
  const option = select.selectedOptions && select.selectedOptions[0];
  let value = chip.querySelector(".v");
  if (!value) {
    value = document.createElement("span");
    value.className = "v";
    chip.appendChild(value);
  }
  value.textContent = option && option.value ? option.textContent.replace(/^\d+\s+/, "") : "";
  chip.classList.toggle("set", !!select.value);
}

function syncModelLink(id, selected, connected, error, optional = false) {
  const link = $(id);
  if (!link) return;
  if (!selected) link.textContent = optional ? "OPTIONAL · NOT SELECTED" : "NOT SELECTED";
  else if (connected) link.textContent = "LINKED";
  else if (error) link.textContent = optional ? "OPTIONAL · ERROR" : "ERROR";
  else link.textContent = optional ? "OPTIONAL · NOT CONNECTED" : "SELECTED · NOT CONNECTED";
  link.classList.toggle("selected", !!selected);
  link.title = error || "";
}

function resolveRlInterventionSource(status) {
  const rolloutSource = status && status.rollout_intervention_source;
  if (rolloutSource) return String(rolloutSource);
  const rlSource = status && status.rl && status.rl.rollout_intervention_source;
  if (rlSource) return String(rlSource);
  const rlCfg = (S.CFG && S.CFG.rl && S.CFG.rl.intervention) || {};
  if (rlCfg.source) return String(rlCfg.source);
  const rolloutCfg = (S.CFG && S.CFG.rollout && S.CFG.rollout.intervention) || {};
  if (rolloutCfg.source) return String(rolloutCfg.source);
  return "transport";
}

function syncRlTeleopStatus(status) {
  const badge = $("rl-teleop-status");
  if (!badge) return { ready: true, state: "off" };
  const source = resolveRlInterventionSource(status);
  const teleop = status && status.teleop;
  const vrClient = source === "teleop_client";
  const fault = vrClient && !!(teleop && (teleop.last_fault || teleop.source_error));
  const linked = !!(teleop && teleop.connected && !fault);
  if (!vrClient) {
    const controls = (S.CFG && S.CFG.collection && S.CFG.collection.controls) || {};
    if (controls.mode === "leader") {
      const age = teleop && teleop.hil_input_age_s;
      const leaderLinked = typeof age === "number" && age <= 2.0;
      badge.dataset.state = leaderLinked ? "ok" : "warn";
      badge.textContent = leaderLinked ? "LEADER LINKED" : "LEADER DOWN";
      badge.title = "Leader-arm (GELLO) HIL input for rollout intervention";
      return { source, ready: leaderLinked, vrClient, fault: false };
    }
    badge.dataset.state = "off";
    badge.textContent = "VR N/A";
    badge.title = "Rollout HIL is using transport teleop";
    return { source, ready: true, vrClient, fault: false };
  }
  const state = fault ? "warn" : (linked ? "ok" : "warn");
  const text = fault ? "VR ERROR" : (linked ? "VR LINKED" : "VR DOWN");
  badge.dataset.state = state;
  badge.textContent = text;
  badge.title = fault
    ? (teleop.last_fault || teleop.source_error || "VR input error")
    : "VR controller connection for rollout HIL";
  return { source, ready: linked, vrClient, fault };
}

function syncRlStageCharts(status) {
  const stage = $("stage");
  if (!stage) return;
  const rl = (status && status.rl) || {};
  const replay = S.ACTIVE_TAB === "rl" && LIVE.replayMode && LIVE.replayOwner === "rl";
  stage.classList.toggle("rl-live", S.ACTIVE_TAB === "rl" && !replay);
  stage.classList.toggle("rl-replay", replay);
  stage.dataset.curveView = $("rl-curve-view").value;
  stage.classList.toggle("rl-critic-active", !!rl.active &&
    (replay || !!S.rlCritic || LIVE.criticValue.length > 0));
}

function renderRlConfig() {
  const cfg = (S.CFG && S.CFG.rl) || { enabled: false };
  if (!cfg.enabled) return;

  const task = $("rl-task-list");
  fillSelect(
    task,
    (cfg.tasks || []).map((name) => ({ name, value: name })),
    "SELECT TASK",
    S.rlTask,
  );
  setCommandMetadata(task, "web:rl_select_task:{task}", true);
  task.onchange = () => {
    S.rlTask = task.value;
    rlPendingTask = task.value;
    task.classList.toggle("has-value", !!task.value);
    syncTaskChip(task);
    S.STATUS.last_error = "";
    queueRlSelection("/api/rl/select_task", { task: task.value });
    updateGuide();
  };
  syncTaskChip(task);

  const byKind = (kind) => (cfg.policies || []).filter(
    (item) => String(item.kind || "") === kind,
  );
  const vla = $("rl-vla-list");
  const rlSelect = $("rl-rl-list");
  fillSelect(vla, byKind("vla"), "SELECT VLA POLICY", S.rlVla);
  fillSelect(rlSelect, byKind("rl"), "NONE", S.rlRl);
  setCommandMetadata(vla, "web:rl_select_policy:{slot}", true);
  setCommandMetadata(rlSelect, "web:rl_select_policy:{slot}", true);
  vla.onchange = () => {
    S.rlVla = vla.value;
    if (S.rlVla !== "" && rlSelect) {
      S.rlRl = "";
      rlSelect.value = "";
    }
    S.rlPolicy = S.rlVla;
    rlPendingPolicy = S.rlVla;
    S.STATUS.last_error = "";
    if (S.rlVla !== "") {
      queueRlSelection("/api/rl/select_policy", { slot: Number(S.rlVla) });
    }
    syncPolicySelects();
    updateGuide();
  };
  rlSelect.onchange = () => {
    S.rlRl = rlSelect.value;
    // The RL policy is an optional standby kept beside the acting VLA policy;
    // selecting or clearing it never disturbs the VLA slot. Slot -1 clears.
    S.STATUS.last_error = "";
    queueRlSelection("/api/rl/select_policy", {
      slot: S.rlRl === "" ? -1 : Number(S.rlRl),
    });
    syncPolicySelects();
    updateGuide();
  };
  const switchBtn = $("rl-b-switch");
  if (switchBtn) {
    // Per-action RLT: hand rollout control to the selected RL policy (its
    // actor + critic pair), or back to the VLA when it is already driving.
    switchBtn.onclick = () => {
      apiPost("/api/rl/switch_policy", {});
    };
  }
  const capturePose = $("rl-b-capture-pose");
  if (capturePose) {
    // Save the robot's current pose as the selected slot's reset pose
    // (calibration aid; takes effect at the next setup). Errors surface via
    // the shared last_error banner, so the flash only marks acceptance.
    setCommandMetadata(capturePose, "web:rl_capture_reset_pose", true);
    capturePose.onclick = async () => {
      try {
        await apiPost("/api/rl/capture_reset_pose", {});
        capturePose.textContent = "✓ SENT";
        setTimeout(() => { capturePose.textContent = "◎ SET POSE"; }, 1500);
      } catch { /* network failure: the console banner already shows it */ }
    };
  }
  syncPolicySelects();
  if (typeof renderLearnerConfig === "function") renderLearnerConfig();

  const critic = $("rl-critic-list");
  fillSelect(critic, cfg.critics || [], "SELECT CRITIC", S.rlCritic);
  setCommandMetadata(critic, "web:rl_select_critic:{slot}", true);
  critic.onchange = () => {
    if (!S.STATUS.is_setup_done) return;
    S.rlCritic = critic.value;
    critic.classList.toggle("has-value", !!critic.value);
    if (critic.value !== "") apiPost("/api/rl/select_critic", { slot: Number(critic.value) });
    updateGuide();
  };

  $("rl-mode").textContent = String(cfg.cli_mode || "—").toUpperCase();
  $("rl-strategy").textContent = String(cfg.inference_strategy || "—").toUpperCase();
  updateLearnerBadge((S.STATUS && S.STATUS.rl && S.STATUS.rl.policy_metadata) || {});
  $("rl-data-format").value = cfg.data && cfg.data.format === "lerobot" ? "lerobot" : "";
  $("rl-dataset-dir").textContent = (cfg.data && cfg.data.dataset_dir) || "—";
  $("rl-dataset-dir").title = (cfg.data && cfg.data.dataset_dir) || "";
  renderRlStatus(S.STATUS || {});
  scheduleRlSetup();
}

function episodeId(item) {
  if (!item || item.status !== "saved") return null;
  const value = Number(item.episode_index);
  return Number.isFinite(value) ? value : null;
}

function episodeTone(item) {
  // tile color = REVIEW state: qc pass (reviewed) green, qc fail (broken capture,
  // leave alone) red, everything else neutral (to review).
  if (item.status === "queued") return "cq-queued";
  if (item.status === "saving") return "cq-busy";
  if (item.status === "failed") return "cq-fail";
  if (item.qc_verdict === "fail" || item.quality === "red") return "cq-fail";
  if (item.qc_verdict === "pass") return "cq-ok";
  return "cq-queued";
}

function episodeIssue(item) {
  if (item.error) return item.error;
  if (item.qc_verdict) return `qc ${item.qc_verdict}`;
  const issues = item.quality_issues || [];
  return issues.length
    ? issues.map((issue) => `${issue.code || "issue"}${Number(issue.count || 1) > 1 ? ` ×${issue.count}` : ""}`).join(", ")
    : (item.status || "ok");
}

function learnerScore(item) {
  if (item.learner_score != null) return Number(item.learner_score);
  // review datasets carry task_outcome instead of a learner score: bucket by it
  if (item.task_outcome === "success") return 1;
  if (item.task_outcome === "failure") return 0;
  return null;
}

function renderSavedEpisodes(items) {
  const legacyHost = $("rl-save-tiles");
  const successHost = $("rl-save-tiles-success");
  const failHost = $("rl-save-tiles-fail");
  if (legacyHost) legacyHost.innerHTML = "";
  if (successHost) successHost.innerHTML = "";
  if (failHost) failHost.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("span");
    empty.className = "collect-empty";
    empty.textContent = "no saved episodes";
    if (successHost) successHost.appendChild(empty.cloneNode(true));
    if (failHost) failHost.appendChild(empty.cloneNode(true));
    if (legacyHost) legacyHost.appendChild(empty);
    return;
  }
  let successCount = 0;
  let failCount = 0;
  items.forEach((item) => {
    const tile = document.createElement("button");
    const id = episodeId(item);
    tile.type = "button";
    tile.className = `collect-tile ${episodeTone(item)}`;
    if (id != null) {
      tile.classList.add("replayable");
      tile.classList.toggle("selected", selectedEpisode === id);
      tile.title = `episode ${id} · ${item.length || 0} frames`;
      tile.onclick = () => {
        selectSavedEpisode(item, items);
      };
    } else {
      tile.disabled = true;
    }
    // Learner-scored episodes land in their outcome group; episodes without
    // a learner score (e.g. QC-only) stay in the hidden legacy host.
    const score = learnerScore(item);
    if (score === 1) {
      successCount += 1;
      if (successHost) successHost.appendChild(tile);
      else if (legacyHost) legacyHost.appendChild(tile);
    } else if (score === 0) {
      failCount += 1;
      if (failHost) failHost.appendChild(tile);
      else if (legacyHost) legacyHost.appendChild(tile);
    } else if (legacyHost) {
      legacyHost.appendChild(tile);
    }
  });
  const successCountEl = $("rl-save-success-count");
  const failCountEl = $("rl-save-fail-count");
  if (successCountEl) successCountEl.textContent = String(successCount);
  if (failCountEl) failCountEl.textContent = String(failCount);
}

function renderSavedEpisodeList(items) {
  const host = $("rl-save-list");
  host.style.display = S.rlSaveExpanded ? "block" : "none";
  $("rl-save-expand").textContent = S.rlSaveExpanded ? "COLLAPSE" : "EXPAND";
  host.innerHTML = "";
  if (!items.length) return;
  items.slice().reverse().forEach((item) => {
    const id = episodeId(item);
    const row = document.createElement("div");
    row.className = `collect-row ${id != null ? "replayable" : ""}${id === selectedEpisode ? " selected" : ""}`;
    const episode = document.createElement("span");
    const frames = document.createElement("span");
    const segs = document.createElement("span");
    const issue = document.createElement("span");
    episode.textContent = id == null ? "—" : `#${String(id).padStart(3, "0")}`;
    frames.textContent = `${item.length || 0}f`;
    const segCount = Number(item.subtask_segments || 0);
    const failCount = Number(item.failure_recoveries || 0);
    const outcome = String(item.task_outcome || "");
    segs.className = "seg-count" + (outcome === "success" ? " verified" : outcome === "failure" ? " failed" : "") + (segCount ? "" : " none");
    const mark = outcome === "success" ? "成" : outcome === "failure" ? "败" : "?";
    const failBit = failCount ? `·${failCount}恢` : "";
    segs.textContent = segCount ? `${mark}·${segCount}段${failBit}` : `无标注(${mark})${failBit}`;
    segs.title = (segCount
      ? `${segCount} subtask segments`
      : "no subtask segments")
      + ` · ${failCount} recovery spans · task_outcome=${outcome || "unset"} · qc=${item.qc_verdict || "unset"}`;
    issue.className = "issue";
    issue.textContent = episodeIssue(item);
    row.append(episode, frames, segs, issue);
    if (id != null) {
      row.onclick = () => {
        selectSavedEpisode(item, items);
      };
    }
    host.appendChild(row);
  });
}

function renderSavedData(items, force = false) {
  const key = JSON.stringify({
    selectedEpisode,
    expanded: S.rlSaveExpanded,
    items: items.map((item) => ({
      episode_index: item.episode_index,
      length: item.length,
      status: item.status,
      quality: item.quality,
      qc_verdict: item.qc_verdict,
      quality_issue_count: item.quality_issue_count,
      quality_issues: (item.quality_issues || []).map((issue) => ({
        code: issue.code,
        count: issue.count,
      })),
      error: item.error,
    })),
  });
  if (!force && key === rlSavedRenderKey) return;
  rlSavedRenderKey = key;
  renderSavedEpisodes(items);
  renderSavedEpisodeList(items);
}

function selectSavedEpisode(item, items) {
  const id = episodeId(item);
  if (id == null) return;
  if (rlReplayRequestPending && selectedEpisode === id) return;
  selectedEpisode = id;
  S.rlQcEpisode = id;
  renderSavedData(items, true);
  $("rl-b-replay").disabled = false;
  replaySelectedEpisode();
}

async function submitRlQc(verdict) {
  const episode = S.rlQcEpisode;
  const status = $("rl-qc-status");
  if (episode == null) {
    if (status) status.textContent = "✗ select an episode first";
    return;
  }
  const rollout = S.STATUS.rollout || {};
  const note = $("rl-qc-note").value || "";
  clientTrace("rl.qc.begin", { episode, verdict, dataset_dir: rollout.dataset_dir || "" });
  const response = await apiPost("/api/qc_mark", {
    dataset_dir: rollout.dataset_dir || "",
    episode: String(episode),
    verdict,
    note,
  });
  if (!response.ok) {
    if (status) status.textContent = `✗ ${response.error || "QC failed"}`;
    return;
  }
  if (status) {
    status.textContent = verdict
      ? `episode ${episode} marked ${verdict}`
      : `episode ${episode} note saved`;
  }
  if (S.episodeHistory && S.episodeHistory.rollout) {
    S.episodeHistory.rollout.lastAttemptAt = 0;
    // patch the cached row immediately so tiles/rows recolor without waiting for
    // the low-frequency history poller (render key includes qc_verdict)
    const cached = S.episodeHistory.rollout.episodes;
    if (Array.isArray(cached)) {
      const item = cached.find((e) => e && e.episode_index === episode);
      if (item) item.qc_verdict = verdict;
    }
  }
  S.STATUS = await apiGet("/api/status");
  renderRlStatus(S.STATUS);
}

// PIPELINE · V2 panel: ① VLA / ③ actor / ⑤ bus health. The panel renders
// from CFG.rl.services (endpoints) + STATUS.rl.services_health (state),
// following the critic-link badge conventions. On the v1 pipeline it shows
// the legacy single-serve state so the panel never lies.
function renderRlServices(rl) {
  const panel = $("rl-panel-services");
  if (!panel) return;
  const cfg = (S.CFG && S.CFG.rl && S.CFG.rl.services) || null;
  const health = (rl && rl.services_health) || null;
  const v2 = !!(cfg && cfg.v2);
  panel.style.display = v2 ? "" : "none";
  if (!v2) return;
  const vla = (health && health.vla) || {};
  const actor = (health && health.actor) || {};
  const bus = (health && health.bus) || {};
  syncModelLink("rl-svc-vla-link", true, !!vla.connected, "", true);
  syncModelLink("rl-svc-actor-link", true, !!actor.connected, actor.error || "", true);
  const link = $("rl-svc-actor-link");
  if (link && actor.connected) link.textContent = `LINKED${actor.slots ? ` · ${actor.slots} SLOTS` : ""}`;
  const vlaEp = $("rl-svc-vla-endpoint");
  const actorEp = $("rl-svc-actor-endpoint");
  const busEp = $("rl-svc-bus-endpoint");
  if (vlaEp) vlaEp.textContent = cfg.vla.port ? `${cfg.vla.host}:${cfg.vla.port}` : "—";
  if (actorEp) actorEp.textContent = cfg.actor.port ? `${cfg.actor.host}:${cfg.actor.port}` : "—";
  if (busEp) busEp.textContent = cfg.transition_bus || "—";
  const vlaMs = $("rl-svc-vla-ms");
  if (vlaMs) vlaMs.textContent = vla.last_infer_ms != null ? `${Number(vla.last_infer_ms).toFixed(0)} ms` : "—";
  const actorMs = $("rl-svc-actor-ms");
  if (actorMs) actorMs.textContent = actor.last_request_ms != null ? `${Number(actor.last_request_ms).toFixed(0)} ms` : "—";
  const epochEl = $("rl-svc-bus-epoch");
  if (epochEl) epochEl.textContent = `${bus.epoch || 0} · chunk ${bus.seq || 0}`;
  const sig = $("rl-svc-bus-sig");
  if (sig) {
    // Fresh publish within 5s = live stream; learner gate OFF = off.
    const fresh = bus.age_s != null && Number(bus.age_s) <= 5;
    const offline = rl && rl.selected_learner_slot == null;
    sig.dataset.state = offline ? "off" : (fresh ? "ok" : "warn");
    sig.textContent = offline ? "OFFLINE" : (fresh ? "LIVE" : (bus.age_s != null ? `IDLE ${Math.round(bus.age_s)}s` : "IDLE"));
  }
  // HIL keep-alive: counterfactual VLA reference stream during takeover.
  const hil = (health && health.hil) || {};
  const hilSig = $("rl-svc-hil-sig");
  if (hilSig) {
    const active = !!hil.active;
    const fresh = hil.ref_age_s != null && Number(hil.ref_age_s) <= 5;
    hilSig.dataset.state = active ? (fresh ? "ok" : "warn") : "off";
    hilSig.textContent = active
      ? (fresh ? "LIVE" : (hil.ref_age_s != null ? `STALE ${Math.round(hil.ref_age_s)}s` : "WAIT"))
      : "OFF";
  }
}

function renderRlSource(status) {  const readout = $("rl-control-source");
  const value = $("rl-control-source-value");
  if (!readout || !value) return;
  let source = "idle";
  if (LIVE.replayMode && LIVE.replayOwner === "rl" && LIVE.n) {
    const cursor = LIVE.cursorFrac != null ? LIVE.cursorFrac : LIVE.cursor;
    const index = Math.max(0, Math.min(Math.round(Number(cursor) || 0), LIVE.n - 1));
    source = LIVE.controlSource[index] === "intervention" ? "intervention" : "policy";
  } else if (status.rollout_intervention_active) {
    source = "intervention";
  } else if (status.session_status === "running" && status.dense_h8?.human_active) {
    source = "mixed";
  } else if (status.session_status === "running" && status.is_setup_done) {
    source = "policy";
  }
  readout.dataset.source = source === "mixed" ? "intervention" : source;
  value.textContent = source === "mixed" ? "POLICY + VR" : source === "intervention" ? "INTERVENTION" : source.toUpperCase();
}

function clearRlCriticSeries() {
  LIVE.criticTimestamp = [];
  LIVE.criticValue = [];
  LIVE.criticSegment = [];
  LIVE.criticFrameSegment = [];
  LIVE.criticDetails = [];
  LIVE.criticMissingReason = [];
  LIVE.criticSeriesId = "";
  LIVE.criticSource = [];
  LIVE.criticGeneration += 1;
  drawLiveCharts();
}

async function postRlReplay(path, body) {
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const payload = await response.json();
    return response.ok ? payload : { ok: false, error: payload.error || response.status };
  } catch (error) {
    return { ok: false, error: String(error) };
  }
}

async function replaySelectedEpisode() {
  if (selectedEpisode == null) return;
  const requestId = ++replayRequestId;
  rlReplayRequestPending = true;
  if (LIVE.replayMode && LIVE.replayOwner === "rl") exitReplayMode();
  clearRlCriticSeries();
  try {
    const rollout = (S.STATUS && S.STATUS.rollout) || {};
    const response = await postRlReplay("/api/rl/review_episode", {
      dataset_dir: rollout.dataset_dir || "",
      episode: selectedEpisode,
    });
    if (requestId !== replayRequestId || S.ACTIVE_TAB !== "rl") return;
    if (!response.ok) {
      $("rl-save-error").textContent = response.error || "replay load failed";
      return;
    }
    const started = await loadReviewPlayback(
      { ...response, dataset_dir: rollout.dataset_dir || "" },
      "rl",
    );
    if (requestId !== replayRequestId) return;
    if (!started) $("rl-save-error").textContent = LIVE.replayError || "replay failed";
  } finally {
    if (requestId === replayRequestId) rlReplayRequestPending = false;
  }
}

function renderRlStatus(status) {
  if (!S.CFG || !S.CFG.rl || !S.CFG.rl.enabled) return;
  const rl = status.rl || {};
  const cachedHistory = S.episodeHistory && S.episodeHistory.rollout;
  const rollout = status.rollout || {};
  // The heartbeat carries counters/progress; the potentially large saved-episode
  // rows arrive through collect.js' low-frequency history loader.
  const historyMatchesStatus = cachedHistory && cachedHistory.loaded &&
    (!rollout.dataset_dir || cachedHistory.datasetDir === rollout.dataset_dir);
  const historyEpisodes = historyMatchesStatus
    ? cachedHistory.episodes : (rollout.episodes || []);
  const historyQueue = Array.isArray(rollout.queue)
    ? rollout.queue : (historyMatchesStatus ? cachedHistory.queue : []);
  if (
    rlSaveSetupPending
    && status.is_setup_done
    && status.session_status === "ready"
    && Number(status.step_index || 0) === 0
    && !rollout.save_ready
  ) {
    rlSaveSetupPending = false;
  }
  if (rlSaveSetupPending && status.last_error) rlSaveSetupPending = false;
  if (status.setup_stage || status.is_setup_done || status.last_error) rlSetupRequestPending = false;
  if (status.selected_task && rl.active) {
    S.rlTask = status.selected_task;
    if (rlPendingTask === S.rlTask) rlPendingTask = null;
  }
  // Map BOTH slot echoes by kind: after a d-pad switch the RL policy can be
  // the acting one, so each picker shows its own slot regardless of role.
  const rlSlotKind = (slot) => {
    const info = (((S.CFG && S.CFG.rl && S.CFG.rl.policies) || [])).find(
      (item) => String(item.slot) === String(slot),
    );
    return String((info && info.kind) || "");
  };
  for (const echo of [rl.selected_policy_slot, rl.selected_standby_slot]) {
    if (echo == null) continue;
    const kind = rlSlotKind(echo);
    if (kind === "vla") S.rlVla = String(echo);
    else if (kind === "rl") S.rlRl = String(echo);
  }
  if (rl.selected_policy_slot != null) {
    S.rlPolicy = String(rl.selected_policy_slot);
    if (rlPendingPolicy === S.rlPolicy) rlPendingPolicy = null;
  } else if (rlPendingPolicy == null) {
    S.rlPolicy = "";
  }
  if (rl.selected_critic_slot != null) S.rlCritic = String(rl.selected_critic_slot);
  else S.rlCritic = "";

  const task = $("rl-task-list");
  const policy = $("rl-policy-list");
  const critic = $("rl-critic-list");
  if (task && S.rlTask && task.value !== S.rlTask) task.value = S.rlTask;
  const vlaSel = $("rl-vla-list");
  const rlSel = $("rl-rl-list");
  if (vlaSel && S.rlVla !== undefined && vlaSel.value !== S.rlVla) vlaSel.value = S.rlVla || "";
  if (rlSel && rlSel.value !== (S.rlRl || "")) rlSel.value = S.rlRl || "";
  if (policy && policy.style.display !== "none" && S.rlPolicy !== "" && policy.value !== S.rlPolicy) policy.value = S.rlPolicy;
  if (critic && critic.value !== S.rlCritic) critic.value = S.rlCritic;
  [task, policy, critic].forEach((select) => {
    if (select) select.classList.toggle("has-value", !!select.value);
  });
  if (task) syncTaskChip(task);
  updateLearnerBadge((rl && rl.policy_metadata) || {});
  syncPolicySelects();
  syncModelLink("rl-critic-link", !!S.rlCritic, !!rl.critic_connected, rl.critic_error, true);
  renderRlServices(rl);
  renderRlSource(status);

  const selected = !!S.rlTask && S.rlPolicy !== "";
  const selectionConfirmed = status.selected_task === S.rlTask
    && rl.selected_policy_slot != null
    && String(rl.selected_policy_slot) === S.rlPolicy;
  const setupError = status.last_error || status.policy_error;
  const setup = !!status.is_setup_done && !!status.policy_connected;
  const setupBusy = !!status.setup_stage;
  syncPolicySelects();
  syncRlStageCharts(status);
  updateScrub();
  const teleop = syncRlTeleopStatus(status);
  const retry = $("rl-b-setup");
  retry.disabled = !selected || setupBusy || status.session_status === "running";
  retry.style.display = setupError && !setup ? "" : "none";
  const setupMsg = $("rl-auto-setup-msg");
  if (rlSaveSetupPending && !status.setup_stage) setupMsg.textContent = "SAVE · QUEUING DATA…";
  else if (status.last_error && !setup) setupMsg.textContent = "SETUP FAILED";
  else if (status.policy_error && !setup) setupMsg.textContent = "POLICY OFFLINE · SETUP REQUIRED";
  else if (setup) setupMsg.textContent = "ROBOT READY";
  else if (setupBusy) setupMsg.textContent = `AUTO · ${String(status.setup_stage).toUpperCase()}`;
  else if (rlSetupRequestPending) setupMsg.textContent = "AUTO · PREPARING ROBOT…";
  else if (selected) setupMsg.textContent = "READY · SETUP REQUIRED";
  else setupMsg.textContent = "SELECT TASK + POLICY";
  $("rl-setup-state").textContent = setupError
    ? `ERROR · ${setupError}`
    : (setup
        ? (rl.critic_connected ? "ROBOT + POLICY + CRITIC READY" : "ROBOT + POLICY READY · CRITIC OPTIONAL")
        : (setupBusy ? String(status.setup_stage).toUpperCase() : "Ready to setup"));

  const running = status.session_status === "running";
  const intervention = !!status.rollout_intervention_active;
  const hilSupported = !!status.hil_supported;
  const hilEnabled = !!status.rollout_intervention_enabled;
  const dense = status.dense_h8;
  const denseInfo = $("rl-dense-h8-info");
  if (denseInfo) {
    denseInfo.hidden = !dense;
    $("rl-dense-h8-values").textContent = dense?.active
      ? `Suggested α ${dense.alpha.toFixed(3)} · EEF request ratio ${dense.alpha_required.toFixed(3)} · human gain ${dense.applied_gain.toFixed(3)}${dense.outside_reference_range ? " · above reference range" : ""}`
      : "Live VR · 8-step updates";
  }
  const teleopStatus = status.teleop || {};
  $("rl-hil-enable").checked = hilEnabled;
  $("rl-hil-enable").disabled = !setup || !hilSupported || intervention;
  $("rl-hil-label").textContent = hilSupported ? (hilEnabled ? "HIL ON" : "HIL OFF") : "HIL N/A";
  $("rl-hil-gate").classList.toggle("on", hilEnabled);
  $("rl-hil-gate").classList.toggle("disabled", $("rl-hil-enable").disabled);
  $("rl-b-run").disabled = !setup || running || intervention || rlSaveSetupPending;
  $("rl-b-reset").disabled = !setup || intervention || setupBusy;
  $("rl-run-label").textContent = status.step_index > 0 ? "CONTINUE ▶▶" : "RUN ▶";
  $("rl-b-run").classList.toggle("recording", running);
  $("rl-b-intervene").disabled = !running;
  $("rl-b-intervene").textContent = hilEnabled && !dense ? "INTERVENE ■" : "STOP ■";
  $("rl-b-accept").disabled = !intervention;
  $("rl-b-abandon").disabled = !intervention;
  // Scoring closes the loop (label + save + reset in one press): available on
  // an active episode — running, halted save-ready, or mid-HIL (the backend
  // stops the takeover, keeps the intervention segment, then saves+resets).
  const scorable = !!setup && (running || !!rollout.save_ready || intervention);
  $("rl-b-score-pass").disabled = !scorable;
  $("rl-b-score-fail").disabled = !scorable;
  $("rl-run-error").textContent = setupError || rl.critic_error || (teleop.fault ? (teleopStatus.last_fault || teleopStatus.source_error || "") : "");

  const progress = Math.max(0, Math.min(1, Number(rollout.progress || 0)));
  const totalItems = historyEpisodes.length + historyQueue.length;
  const hasSavedEpisode = historyEpisodes.length > 0 ||
    historyQueue.some((item) => episodeId(item) != null);
  $("rl-save-count").textContent = `${historyEpisodes.length}/${totalItems}`;
  $("rl-save-eta").textContent = rollout.eta_sec == null ? "—" : `${Number(rollout.eta_sec).toFixed(1)}s`;
  $("rl-save-hint").style.display = hasSavedEpisode ? "" : "none";
  $("rl-save-progress").style.width = `${progress * 100}%`;
  $("rl-save-pipeline").textContent = String(rollout.pipeline_state || "IDLE").toUpperCase();
  $("rl-save-pipeline").dataset.state = String(rollout.pipeline_state || "idle").toUpperCase();
  $("rl-b-save").disabled = !rollout.enabled || !rollout.save_ready || intervention || rlSaveSetupPending;
  $("rl-b-replay").disabled = selectedEpisode == null;
  const qcBox = $("rl-qc-box");
  const qcSelected = S.rlQcEpisode != null;
  if (qcBox) qcBox.style.display = qcSelected ? "" : "none";
  $("rl-b-qc-pass").disabled = !qcSelected;
  $("rl-b-qc-fail").disabled = !qcSelected;
  $("rl-b-qc-note-save").disabled = !qcSelected;
  $("rl-save-dir").textContent = rollout.dataset_dir ? `saved to ${rollout.dataset_dir}` : "";
  $("rl-save-error").textContent = rollout.save_blocked_by_intervention
    ? "accept or abandon the active intervention before saving"
    : "";
  const historySignature = historyMatchesStatus && cachedHistory.summary
    ? cachedHistory.summary.signature
    : JSON.stringify(historyEpisodes);
  const savedStatusKey = [
    historySignature,
    JSON.stringify(historyQueue),
    selectedEpisode == null ? "" : selectedEpisode,
    S.rlSaveExpanded ? "expanded" : "collapsed",
  ].join("\n");
  if (savedStatusKey !== rlSavedStatusKey) {
    renderSavedData(historyEpisodes.concat(historyQueue), true);
    rlSavedStatusKey = savedStatusKey;
  }
  renderRlGripper(setup);
  if (selectionConfirmed && !setup && !setupBusy && !setupError) scheduleRlSetup();
  updateGuide();
}

async function pollRlSeries() {
  if (S.ACTIVE_TAB !== "rl" || document.hidden || seriesPolling || rlReplayRequestPending || LIVE.replayMode) return;
  seriesPolling = true;
  try {
    const criticGeneration = LIVE.criticGeneration;
    const criticSince = LIVE.criticValue.length;
    const response = await apiGet(`/api/rl/series?samples=0&critic_since=${criticSince}`);
    if (criticGeneration !== LIVE.criticGeneration || LIVE.replayMode) return;
    const critic = response.critic || {};
    if ((critic.series_id && critic.series_id !== LIVE.criticSeriesId) ||
        Number(critic.n || 0) < LIVE.criticValue.length) {
      LIVE.criticTimestamp = [];
      LIVE.criticValue = [];
      LIVE.criticSource = [];
      if (criticSince > 0 && critic.series_id !== LIVE.criticSeriesId) {
        LIVE.criticSeriesId = critic.series_id || "";
        return;
      }
    }
    LIVE.criticSeriesId = critic.series_id || "";
    LIVE.criticTimestamp.push(...(critic.timestamp || []));
    LIVE.criticValue.push(...(critic.value || []));
    LIVE.criticSource.push(...(critic.source || []));
    updateScrub();
    syncRlStageCharts(S.STATUS);
    drawLiveCharts();
  } catch {
    // The shared scheduler starts the next tick only after this promise settles.
  } finally {
    seriesPolling = false;
  }
}

window.addEventListener("eva:replay-frame", (event) => {
  if (event.detail && event.detail.owner === "rl") syncRlStageCharts(S.STATUS);
});

$("rl-curve-view").addEventListener("change", () => {
  syncRlStageCharts(S.STATUS);
  requestAnimationFrame(() => {
    drawLiveCharts();
    window.dispatchEvent(new Event("resize"));
  });
});

$("rl-b-setup").onclick = () => {
  rlSetupRequestPending = false;
  requestRlSetup();
};
$("rl-b-run").onclick = () => {
  if (LIVE.replayOwner === "rl") exitReplayMode();
  return apiPost("/api/rl/run");
};
$("rl-b-reset").onclick = () => apiPost("/api/rl/reset");
$("rl-b-intervene").onclick = () => apiPost("/api/rl/intervene");
$("rl-b-accept").onclick = () => apiPost("/api/rl/accept");
$("rl-b-abandon").onclick = () => apiPost("/api/rl/abandon");
$("rl-b-score-pass").onclick = () => apiPost("/api/rl/score_save", { score: 1 });
$("rl-b-score-fail").onclick = () => apiPost("/api/rl/score_save", { score: 0 });
$("rl-b-save").onclick = () => {
  if (rlSaveSetupPending) return;
  rlSaveSetupPending = true;
  renderRlStatus(S.STATUS || {});
  return apiPost("/api/rl/save").then((response) => {
    if (S.episodeHistory && S.episodeHistory.rollout) {
      S.episodeHistory.rollout.lastAttemptAt = 0;
    }
    if (!response || response.ok === false) {
      rlSaveSetupPending = false;
      renderRlStatus(S.STATUS || {});
    }
    return response;
  });
};
$("rl-b-replay").onclick = replaySelectedEpisode;
$("rl-b-qc-pass").onclick = () => submitRlQc("pass");
$("rl-b-qc-fail").onclick = () => submitRlQc("fail");
$("rl-b-qc-note-save").onclick = () => submitRlQc("");
$("rl-save-expand").onclick = () => {
  S.rlSaveExpanded = !S.rlSaveExpanded;
  renderRlStatus(S.STATUS || {});
};
$("rl-hil-enable").onchange = () => apiPost("/api/rl/hil_enabled", {
  enabled: $("rl-hil-enable").checked,
});

export { pollRlSeries, renderRlConfig, renderRlStatus };
