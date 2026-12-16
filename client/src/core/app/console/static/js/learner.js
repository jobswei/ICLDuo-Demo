// learner.js: ONLINE LEARNER module — the session's training gate. Selecting
// a learner = online mode (rollout episodes publish rl_episode_saved events
// and 0-1 scores ride to the policy server); the placeholder = offline
// data-collection mode (episodes still save to their per-slot dataset dirs,
// but trainers ingest nothing live and scores stay in episodes.jsonl).
// The selection is backend state (echoed as STATUS.rl.selected_learner_slot);
// the status line cross-checks it against the server handshake's learner name.
import { $, S, apiPost } from "./core.js";

// Optimistic value until the status echo confirms the verb landed.
let pendingLearner = null;

function learnerSlots() {
  const cfg = S.CFG;
  return (cfg && cfg.rl && cfg.rl.learners) || [];
}

function isC8RecordedTraining() {
  const policy = (S.CFG && S.CFG.policy) || {};
  const meta = ((S.STATUS || {}).rl || {}).policy_metadata || {};
  return policy.type === "realtime_c8" || meta.protocol === "realtime_C8_recorded_task_v1";
}

function selectedLearnerSlot() {
  const rl = (S.STATUS && S.STATUS.rl) || {};
  if (pendingLearner != null) {
    if (String(rl.selected_learner_slot) === String(pendingLearner)) pendingLearner = null;
    else return pendingLearner === "" ? null : pendingLearner;
  }
  return rl.selected_learner_slot == null ? null : String(rl.selected_learner_slot);
}

export function renderLearnerConfig() {
  const select = $("learner-list");
  if (!select || !S.CFG) return;
  const slots = learnerSlots();
  select.innerHTML = "";
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = isC8RecordedTraining() ? "C8 · SAVED EPISODES" : (slots.length ? "OFF · DATA ONLY" : "NO LEARNERS CONFIGURED");
  select.disabled = isC8RecordedTraining();
  select.appendChild(placeholder);
  slots.forEach((item, index) => {
    const option = document.createElement("option");
    option.value = String(item.slot != null ? item.slot : index);
    option.textContent = `${String(index + 1).padStart(2, "0")} ${item.name}`;
    select.appendChild(option);
  });
  const selected = selectedLearnerSlot();
  select.value = selected == null ? "" : String(selected);
  select.classList.toggle("has-value", selected != null);
  S.learner = select.value;
  S.learnerInfo = slots.find((s) => String(s.slot) === select.value);
  renderLearnerStatus();
}

export function renderLearnerStatus() {
  const link = $("learner-link");
  const box = $("learner-status");
  if (!link || !box) return;
  const status = S.STATUS || {};
  const rl = status.rl || {};
  const meta = rl.policy_metadata || {};
  const selected = selectedLearnerSlot();
  box.style.whiteSpace = "pre-line";
  if (isC8RecordedTraining()) {
    link.textContent = "C8 · FILE INGEST";
    link.classList.remove("ok");
    box.textContent = "Saved episodes and outcomes feed the separate C8 trainer. This picker does not start or pause training; trainer health is monitored separately.";
    return;
  }
  if (selected == null) {
    // Offline gate: everything still saves, nothing feeds the trainers.
    link.textContent = "OFFLINE";
    link.classList.remove("ok");
    box.textContent =
      "data collection only · episodes save without rl_episode_saved events · scores stay local";
    return;
  }
  const info = learnerSlots().find((s) => String(s.slot) === String(selected)) || {};
  const name = String(info.name || "LEARNER").toUpperCase();
  // Sync the picker with the backend echo (e.g. the single-learner
  // auto-select) without fighting an in-progress user interaction.
  const select = $("learner-list");
  if (select && document.activeElement !== select && select.value !== String(selected)) {
    select.value = String(selected);
    select.classList.toggle("has-value", true);
    S.learner = select.value;
    S.learnerInfo = info;
  }
  const reported = meta.learner ? String(meta.learner) : "";
  const weights = info.weights_dir ? `\nweights: ${info.weights_dir}` : "";
  if (reported) {
    if (reported === String(info.kind || info.name || "")) {
      link.textContent = `ONLINE · ${name}`;
      link.classList.add("ok");
      box.textContent = `connected · learner=${reported}${
        meta.version != null ? ` · protocol v${meta.version}` : ""
      }${weights}`;
    } else {
      // Declared vs handshake mismatch: the server answered as a different
      // learner than the session selected — surface it instead of green.
      link.textContent = "MISMATCH";
      link.classList.remove("ok");
      box.textContent =
        `selected ${info.kind || info.name} but server reported learner=${reported}` +
        `${rl.policy_error ? ` · ${rl.policy_error}` : ""}${weights}`;
    }
    return;
  }
  link.textContent = name;
  link.classList.remove("ok");
  box.textContent = `learner selected · ${
    rl.policy_error ? `RL policy error: ${rl.policy_error}` : "RL policy not connected"
  }${weights}`;
}

export function bindLearnerModule() {
  const select = $("learner-list");
  if (!select || select.dataset.bound) return;
  select.dataset.bound = "1";
  // The gate is backend session state: picking one posts the verb, and the
  // status echo (selected_learner_slot) drives the render afterwards.
  select.addEventListener("change", () => {
    pendingLearner = select.value;
    apiPost("/api/rl/select_learner", {
      slot: select.value === "" ? -1 : Number(select.value),
    }).catch(() => {});
    renderLearnerConfig();
  });
  renderLearnerConfig();
}
