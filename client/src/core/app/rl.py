"""RL workspace activation, telemetry, and critic lifecycle."""

from __future__ import annotations

import copy
import json
import logging
import pathlib
import time
from collections import deque

import numpy as np

import critic_client  # noqa: F401
from core.app.state import RL_LIVE_SAMPLE_MAX, RuntimeState
from core.config import ConfigDict
from core.registry import CRITIC_REGISTRY, POLICY_REGISTRY
from critic_client.base import CriticBuildContext, CriticConnectionError
from critic_client.runner import CriticRunner
from policy_client.base import PolicyBuildContext, PolicyConnectionError

logger = logging.getLogger(__name__)


def build_rl_active_config(config: ConfigDict, policy_slot: int) -> ConfigDict:
    """Build the selected policy deployment with the fixed RL recording contract."""
    rl_cfg = config.rl
    if rl_cfg is None:
        raise ValueError("RL workspace is not configured")
    if policy_slot < 0 or policy_slot >= len(rl_cfg.policies):
        raise ValueError(f"RL policy slot is out of range: {policy_slot}")
    active = copy.deepcopy(rl_cfg.policies[policy_slot].config)
    active.rl = copy.deepcopy(rl_cfg)
    active.rl_cfg = active.rl
    active.eval = None
    active.eval_cfg = None
    active.console = copy.deepcopy(config.console)
    active.collection = copy.deepcopy(config.collection)
    active.rollout.storage = copy.deepcopy(rl_cfg.data.storage)
    active.rollout.storage.enabled = True
    # Per-action data split: an entry carrying ``log_dir`` sends its episodes
    # to its own dataset directory; the matching rlinf trainer reads that same
    # directory (``run.py online --hil-datasets``).
    per_slot_dir = rl_cfg.policies[policy_slot].get("log_dir")
    if per_slot_dir:
        active.rollout.storage.log_dir = per_slot_dir
        # RL-active storage resolution reads ``config.rl.data.storage`` (see
        # ``_rollout_storage``), not ``config.rollout.storage`` — patch both or
        # the per-slot dir is silently ignored and episodes keep landing in the
        # shared fallback dir.
        active.rl.data.storage.log_dir = per_slot_dir
    active.rollout.intervention = copy.deepcopy(rl_cfg.intervention)
    return active


def connect_rl_standby_policy(config: ConfigDict, runtime: RuntimeState) -> bool:
    """Best-effort connect of the optional standby RL policy slot.

    The acting (VLA) policy drives rollouts; the standby stays connected for
    runtime switching/comparison. A refused connection is recorded on
    ``rl_standby_error`` and reported as offline — it never blocks setup.
    """
    close_rl_standby_policy(runtime)
    rl_cfg = config.rl
    slot = runtime.rl_selected_standby_slot
    if rl_cfg is None or slot is None or slot < 0 or slot >= len(rl_cfg.policies):
        return False
    slot_config = rl_cfg.policies[slot].config
    policy_cfg = slot_config.policy
    try:
        client = POLICY_REGISTRY.build(
            str(policy_cfg.type),
            policy_cfg,
            PolicyBuildContext(retry_until_connected=False, max_retries=0),
        )
    except PolicyConnectionError as error:
        runtime.rl_standby_error = str(error.__cause__ or error)
        return False
    runtime.rl_standby_policy = client
    runtime.rl_standby_metadata = dict(getattr(client, "metadata", None) or {})
    runtime.rl_standby_error = ""
    return True


def close_rl_standby_policy(runtime: RuntimeState) -> None:
    """Close the standby RL policy client without touching the acting one."""
    policy = runtime.rl_standby_policy
    runtime.rl_standby_policy = None
    runtime.rl_standby_metadata = None
    runtime.rl_standby_error = ""
    if policy is not None and hasattr(policy, "close"):
        try:
            policy.close()
        except Exception:  # noqa: BLE001 - teardown must never raise into the loop
            pass


def connect_rl_critic(config: ConfigDict, runtime: RuntimeState, critic_slot: int) -> bool:
    """Connect the selected Critic and start its non-blocking request runner."""
    close_rl_critic(runtime)
    rl_cfg = config.rl
    if rl_cfg is None:
        runtime.rl_critic_error = "RL workspace is not configured"
        return False
    if critic_slot < 0 or critic_slot >= len(rl_cfg.critics):
        runtime.rl_critic_error = f"RL critic slot is out of range: {critic_slot}"
        return False
    critic_cfg = rl_cfg.critics[critic_slot]
    try:
        client = CRITIC_REGISTRY.build(
            str(critic_cfg.type),
            critic_cfg,
            CriticBuildContext(retry_until_connected=False, max_retries=0),
        )
    except CriticConnectionError as error:
        runtime.rl_critic_error = str(error.__cause__ or error)
        return False
    runtime.rl_critic_runner = CriticRunner(client)
    metadata = runtime.rl_critic_runner.status()["metadata"]
    runtime.rl_critic_action_horizon = (
        int(metadata["action_horizon"]) if "action_horizon" in metadata else None
    )
    runtime.rl_critic_error = ""
    if (
        runtime.rl_pending_critic_observation is not None
        and runtime.rl_pending_critic_action is not None
    ):
        runtime.rl_critic_runner.submit(
            runtime.rl_pending_critic_observation,
            _align_critic_actions(runtime, runtime.rl_pending_critic_action),
            runtime.rl_pending_critic_timestamp or time.time(),
            "policy",
        )
    return True


def close_rl_critic(runtime: RuntimeState) -> None:
    """Close the active Critic runner and clear its connection state."""
    runner = runtime.rl_critic_runner
    runtime.rl_critic_runner = None
    runtime.rl_critic_action_horizon = None
    if runner is not None:
        runner.close()


def close_rl_workspace(runtime: RuntimeState) -> None:
    """Release RL-only model and replay resources when leaving the workspace."""
    close_rl_critic(runtime)
    close_rl_standby_policy(runtime)
    close_v2_pipeline(runtime)
    runtime.rl_v2_pipeline = False
    logger_obj = runtime.rollout_episode_logger
    runtime.rollout_episode_logger = None
    if logger_obj is not None:
        if logger_obj.has_active_episode:
            logger_obj.cancel_episode("leaving RL workspace")
        logger_obj.finalize()
    with runtime.rl_replay_lock:
        runtime.rl_replay_generation += 1
        for source in runtime.rl_replay_sources:
            source.close()
        runtime.rl_replay_sources = []
        runtime.rl_replay_source = None
        runtime.rl_replay_dataset_dir = ""
        runtime.rl_replay_episode_id = None
        runtime.rl_replay_timestamps = []
    _reset_rl_live_samples(runtime)
    runtime.rl_pending_critic_observation = None
    runtime.rl_pending_critic_action = None
    runtime.rl_pending_critic_timestamp = None
    runtime.rl_active = False
    runtime.rl_selected_policy_slot = None
    runtime.rl_selected_standby_slot = None
    runtime.rl_selected_critic_slot = None
    runtime.rl_critic_error = ""


def apply_learner_gate(config: ConfigDict, runtime: RuntimeState) -> None:
    """Push the ONLINE LEARNER selection onto the connected clients/bus.

    The gate itself is ``runtime.rl_selected_learner`` (None = offline
    data-collection mode). This mirrors it onto every connected
    ``LearnerPolicyClient`` so score events stop riding inference/reset
    frames immediately, including after reconnects (rl_setup calls this
    right after ``connect_policy``). Episode-event publishing is gated
    separately at rollout-logger rebuild time (``maybe_build_rollout_
    episode_logger``), taking effect at the next rollout start. In the v2
    decoupled pipeline the same switch binds/unbinds the transition bus.
    """
    enabled = runtime.rl_selected_learner is not None
    for client in (runtime.policy, runtime.rl_standby_policy):
        if client is not None and hasattr(client, "learner_events_enabled"):
            client.learner_events_enabled = enabled
    if getattr(runtime, "rl_v2_pipeline", False):
        from core.recorder import transition_events

        if enabled and getattr(runtime, "rl_transition_endpoint", None):
            transition_events.configure(runtime.rl_transition_endpoint)
        else:
            transition_events.reset()


def _rl_policy_entries(config: ConfigDict) -> list:
    rl_cfg = getattr(config, "rl", None)
    return (rl_cfg.get("policies") or []) if rl_cfg is not None else []


def _resolve_server_slot(config: ConfigDict, slot: int | None) -> int:
    """Config slot index -> server-side policy id.

    The acting entry's ``backend_options.select_slot`` names the server-side
    slot (p0=VLA reference, p1..pN actors) — the same field
    ``_stamp_rl_slot_meta`` tags episodes with. Entries without one (generic
    mock/test configs) fall back to the index itself.
    """
    if slot is None:
        return 0
    entries = _rl_policy_entries(config)
    if 0 <= slot < len(entries):
        select = (entries[slot].get("backend_options") or {}).get("select_slot")
        if select is not None:
            return int(select)
    return int(slot)


def _resolve_entry_index(config: ConfigDict, server_slot: int) -> int | None:
    """Server-side slot id -> config entry index (select_slot match, index fallback)."""
    entries = _rl_policy_entries(config)
    for index, entry in enumerate(entries):
        select = (entry.get("backend_options") or {}).get("select_slot")
        if select is not None and int(select) == server_slot:
            return index
    return server_slot if 0 <= server_slot < len(entries) else None


def _swap_acting_slots(runtime: RuntimeState, target: int) -> None:
    previous = runtime.rl_selected_policy_slot
    runtime.rl_selected_policy_slot = target
    runtime.rl_selected_standby_slot = previous
    logger.info(
        "[RL_SWITCH_LIVE] acting slot %s -> %s (standby %s)",
        previous,
        target,
        previous,
    )


#: Operator events that hand control to an RL slot (``:<id>`` optional).
#: NOTE: deliberately excludes ``learner_switch_policy`` — the operator
#: command listener maps that exact spelling to ``web:rl_switch_policy``
#: (the same live swap this function performs), so interpreting it here too
#: would swap once in the command path and once at the chunk boundary,
#: flipping straight back. These spellings ride only the request path.
_SWITCH_TO_RL_EVENTS = ("rlinf_switch_rl", "learner_switch_rl")
#: Operator events that hand control back to the VLA reference policy.
_SWITCH_TO_VLA_EVENTS = ("rlinf_switch_vla", "learner_switch_vla")


def apply_live_switch_events(config: ConfigDict, runtime: RuntimeState, events) -> None:
    """v2: interpret chunk-granularity switch events as EVA-side live switches.

    The v2 actor request carries an explicit ``slot`` every time, which the
    service treats as authoritative — the server-side handling these events
    had in v1 is gone. EVA interprets them HERE, at the chunk boundary, and
    flips the acting/standby roles exactly like the browser switch button's
    live path (``switch_rl_policy_live``): the next chunk executes under the
    new policy, per-transition ``sticky_slot`` follows, no halt, no reset.
    """
    if not events:
        return
    entries = _rl_policy_entries(config)
    acting = runtime.rl_selected_policy_slot
    target: int | None = None
    for event in events:
        name, _, arg = str(event).partition(":")
        name = name.strip().lower()
        if name in _SWITCH_TO_RL_EVENTS:
            suffix = arg.strip()
            if suffix.isdigit():
                # ``:<id>`` names the SERVER-side slot (p_i); map to its entry.
                target = _resolve_entry_index(config, int(suffix))
            else:
                target = runtime.rl_selected_standby_slot  # bare: swap standby
        elif name in _SWITCH_TO_VLA_EVENTS:
            target = next(
                (
                    index
                    for index, entry in enumerate(entries)
                    if str(entry.get("kind", "")) == "vla"
                ),
                0,
            )
    if target is None or target == acting or not 0 <= target < len(entries):
        return
    _swap_acting_slots(runtime, target)


def _retarget_acting_select_slot(
    config: ConfigDict, runtime: RuntimeState, acting: int | None, standby: int
) -> str | None:
    """v1: point the acting client's per-request slot event at the standby slot.

    Live switching without a reconnect is only sound while both entries
    target the SAME server (the acting connection stays open and merely
    rides the standby's slot id). Different servers — or a client that
    cannot retarget — need the full stop-and-re-setup switch.
    """
    entries = _rl_policy_entries(config)
    if acting is None or not 0 <= acting < len(entries) or not 0 <= standby < len(entries):
        return "Acting or standby policy slot is invalid for a live switch"
    endpoints = []
    for index in (acting, standby):
        policy_cfg = entries[index].config.policy
        endpoints.append((str(policy_cfg.get("host", "")), int(policy_cfg.get("port", 0))))
    if endpoints[0] != endpoints[1]:
        return (
            "Live switch needs both policy entries on the same server; "
            "score or stop the rollout and switch normally"
        )
    select = (entries[standby].get("backend_options") or {}).get("select_slot")
    if select is None:
        return "Standby policy entry has no select_slot to ride; use a normal switch"
    policy = runtime.policy
    if policy is None or not hasattr(policy, "set_select_slot"):
        return "Active policy client cannot retarget its slot; use a normal switch"
    policy.set_select_slot(int(select))
    return None


def switch_rl_policy_live(config: ConfigDict, runtime: RuntimeState) -> str | None:
    """Mid-rollout acting<->standby swap: no halt, no reset, no reconnect.

    Seamless VLA/RL switching inside one episode (segment-boundary
    hand-offs on the composite task):

    * v2 — the chunk refiner reads the acting slot on EVERY chunk; flipping
      the two fields hands control over at the next chunk boundary. The
      actor request's explicit slot, the refiner gate, and the per-transition
      ``sticky_slot`` on the bus all follow automatically.
    * v1 — the acting client rides ``select_slot`` per request; retarget it
      to the standby entry's slot when both entries share one server.

    The episode keeps recording into the dataset/log_dir it started with
    (per-action attribution is the slot at episode START, matching the
    sticky-slot contract); bus transitions attribute per chunk. After the
    episode is scored/saved the normal re-setup runs under the swapped
    acting slot (its reset pose applies from the NEXT episode).
    """
    standby = runtime.rl_selected_standby_slot
    if standby is None:
        return "Select an RL policy before switching control to it"
    if not runtime.rl_v2_pipeline:
        error = _retarget_acting_select_slot(
            config, runtime, runtime.rl_selected_policy_slot, standby
        )
        if error is not None:
            return error
    _swap_acting_slots(runtime, standby)
    return None


def make_actor_refiner(config: ConfigDict, runtime: RuntimeState):
    """v2: build the strategy's chunk_refiner (actor service call).

    Attached once at setup; per call it checks whether an RL slot is
    actually acting and falls back to the (processed) VLA plan otherwise —
    VLA acting, actor service offline, or missing features all execute the
    plan, matching the legacy serve's fallback semantics. The ref handed
    to the actor is the deployment-rendered plan cropped to 20 steps HERE
    (the orchestrator crops, not the service).
    """
    import numpy as _np

    robot_cfg = config.robot

    def refiner(full_processed):
        runtime.rl_last_actor_chunk = False
        if not runtime.rl_active:
            return full_processed  # RL workspace off: the plan executes
        # Drain operator events BEFORE the acting-slot gate: switch events
        # are EVA-side live switches in v2 and must land even while the VLA
        # plan executes (03b ignores them for slot choice — the explicit
        # slot on the request is authoritative).
        policy = runtime.policy
        events = (
            policy.take_pending_events()
            if hasattr(policy, "take_pending_events")
            else None
        )
        apply_live_switch_events(config, runtime, events or [])
        if _resolve_server_slot(config, runtime.rl_selected_policy_slot) < 1:
            return full_processed  # VLA acting: the plan executes
        actor = runtime.rl_actor_client
        pending = getattr(runtime, "rl_pending_transition", None)
        if (
            actor is None
            or not actor.connected
            or pending is None
            or pending.get("z_rl") is None
        ):
            return full_processed  # actor offline / no features: plan fallback
        response = actor.infer(
            z_rl=pending["z_rl"],
            proprio=pending["state"],
            ref=_np.asarray(full_processed[:20], dtype=_np.float32),
            slot=_resolve_server_slot(config, runtime.rl_selected_policy_slot),
            operator_events=events,
        )
        if response is None or "actions" not in response:
            return full_processed
        chunk = _np.asarray(response["actions"], dtype=_np.float32).copy()
        runtime.robot.snap_grippers(
            chunk,
            robot_cfg.gripper_open_threshold,
            robot_cfg.gripper_open,
            robot_cfg.gripper_close,
        )
        runtime.rl_last_actor_chunk = True
        return chunk

    return refiner


def setup_v2_pipeline(config: ConfigDict, runtime: RuntimeState) -> None:
    """v2: connect the actor side-service, bind the bus, attach the refiner.

    Called from rl_setup once the (learner_v2) policy client and strategy
    exist. Every piece is best-effort: an offline actor service leaves the
    VLA plan executing (surfaced via status), the bus binds only when the
    ONLINE LEARNER gate is on.
    """
    from core.recorder import transition_events
    from policy_client.actor_service import ActorServiceClient

    options = config.policy.get("backend_options", {})
    runtime.rl_transition_endpoint = str(
        options.get("transition_endpoint") or transition_events.DEFAULT_ENDPOINT
    )
    if runtime.rl_selected_learner is not None:
        transition_events.configure(runtime.rl_transition_endpoint)
    host = str(options.get("actor_host") or config.policy.host)
    port = int(options.get("actor_port") or 9211)
    client = ActorServiceClient(host, port)
    if not client.connect():
        logger.warning(
            "RLT actor service unavailable (%s:%s): chunks fall back to the "
            "VLA plan until it connects",
            host,
            port,
        )
    runtime.rl_actor_client = client
    runtime.rl_actor_error = client.last_error
    if runtime.infer_strategy is not None:
        runtime.infer_strategy.chunk_refiner = make_actor_refiner(config, runtime)
    logger.info("[V2_PIPELINE] actor=%s:%s bus=%s", host, port, runtime.rl_transition_endpoint)


def close_v2_pipeline(runtime: RuntimeState) -> None:
    """v2 teardown: actor client, bus, refiner, pending transition."""
    from core.recorder import transition_events

    client = runtime.rl_actor_client
    runtime.rl_actor_client = None
    runtime.rl_actor_error = ""
    if client is not None:
        client.close()
    transition_events.reset()
    if runtime.infer_strategy is not None:
        runtime.infer_strategy.chunk_refiner = None
    runtime.rl_pending_transition = None
    runtime.rl_last_actor_chunk = False


def auto_select_learner(config: ConfigDict, runtime: RuntimeState) -> None:
    """Default the gate to the single configured learner, once.

    Keeps the pre-gate behavior (events and scores always flow) without
    forcing the operator to pick the only entry. An explicit choice —
    including OFF — sets ``rl_learner_gate_touched`` and is never overridden.
    """
    rl_cfg = getattr(config, "rl", None)
    if (
        not runtime.rl_learner_gate_touched
        and runtime.rl_selected_learner is None
        and rl_cfg is not None
        and len(rl_cfg.get("learners", [])) == 1
    ):
        runtime.rl_selected_learner = 0


def reset_rl_series(runtime: RuntimeState) -> None:
    """Clear rollout telemetry and begin a fresh Critic curve."""
    _reset_rl_live_samples(runtime)
    runtime.rl_pending_critic_observation = None
    runtime.rl_pending_critic_action = None
    runtime.rl_pending_critic_timestamp = None
    if runtime.rl_critic_runner is not None:
        runtime.rl_critic_runner.reset_series()


def record_rl_sample(
    runtime: RuntimeState,
    state: np.ndarray | None,
    action: np.ndarray | None,
    source: str,
    timestamp: float | None = None,
    segment_index: int = -1,
) -> None:
    """Append one executed rollout or intervention sample for live charts."""
    if not runtime.rl_active or state is None or action is None:
        return
    with runtime.rl_live_lock:
        runtime.rl_live_samples.append(
            (
                float(time.time() if timestamp is None else timestamp),
                np.asarray(state, dtype=np.float32).copy(),
                np.asarray(action, dtype=np.float32).copy(),
                str(source),
                int(segment_index),
            )
        )
        runtime.rl_live_sample_count += 1
        runtime.rl_live_sample_base = max(
            0, runtime.rl_live_sample_count - len(runtime.rl_live_samples)
        )


def _reset_rl_live_samples(runtime: RuntimeState) -> None:
    """Reset the bounded buffer and its absolute cursor atomically."""
    with runtime.rl_live_lock:
        runtime.rl_live_samples = deque(maxlen=RL_LIVE_SAMPLE_MAX)
        runtime.rl_live_sample_count = 0
        runtime.rl_live_sample_base = 0


def build_rl_critic_observation(runtime: RuntimeState, observation: dict) -> dict:
    """Flatten a policy observation into the LeRobot keys consumed by the Critic.

    Args:
        runtime: Active runtime carrying the robot camera schema.
        observation: Nested policy observation with ``state`` and ``images`` fields.

    Returns:
        Flat mapping containing ``observations.state.qpos`` and
        ``observation.images.<camera>`` entries for Critic preprocessing.
    """
    raw = dict(observation)
    if "state" in observation:
        raw["observations.state.qpos"] = observation["state"]
    images = observation.get("images")
    if isinstance(images, dict):
        for camera in runtime.robot.observation_schema.cameras:
            image = None
            if camera.observation_key in images:
                image = images[camera.observation_key]
            if image is not None:
                raw[f"observation.images.{camera.observation_key}"] = image
        for key, image in images.items():
            if key.startswith("observation.images."):
                raw[key] = image
    return raw


def submit_rl_critic(
    runtime: RuntimeState,
    observation: dict,
    actions: np.ndarray,
    source: str,
    timestamp: float | None = None,
) -> None:
    """Submit one ready observation/action pair without blocking its producer."""
    if not runtime.rl_active:
        return
    critic_observation = build_rl_critic_observation(runtime, observation)
    critic_action = np.asarray(actions, dtype=np.float32).copy()
    if runtime.rl_critic_runner is not None:
        critic_action = _align_critic_actions(runtime, critic_action)
    critic_timestamp = time.time() if timestamp is None else timestamp
    runtime.rl_pending_critic_observation = critic_observation
    runtime.rl_pending_critic_action = critic_action
    runtime.rl_pending_critic_timestamp = critic_timestamp
    if runtime.rl_critic_runner is None:
        return
    runtime.rl_critic_runner.submit(
        critic_observation,
        critic_action,
        critic_timestamp,
        source,
    )


def _align_critic_actions(runtime: RuntimeState, actions: np.ndarray) -> np.ndarray:
    """Align an action sequence with the Critic server's declared horizon."""
    horizon = runtime.rl_critic_action_horizon
    if horizon is None:
        return actions
    if actions.ndim != 2:
        raise ValueError(f"Critic actions must be 2D, got shape={actions.shape}")
    if horizon <= 0:
        raise ValueError(f"Critic action horizon must be positive, got {horizon}")
    if actions.shape[0] == horizon:
        return actions
    if actions.shape[0] == 0:
        raise ValueError("Critic actions cannot be empty")
    if actions.shape[0] > horizon:
        return actions[:horizon]
    padding = np.repeat(actions[-1:, :], horizon - actions.shape[0], axis=0)
    return np.concatenate((actions, padding), axis=0)


def rl_live_series(
    runtime: RuntimeState,
    since: int,
    critic_since: int,
    *,
    include_samples: bool = True,
) -> dict:
    """Serialize incremental live samples and Critic values."""
    with runtime.rl_live_lock:
        total = int(runtime.rl_live_sample_count)
        base = int(runtime.rl_live_sample_base)
        samples = list(runtime.rl_live_samples) if include_samples else []
    runner = runtime.rl_critic_runner
    policy_curve = getattr(runtime.policy, "critic_curve", None)
    critic = (
        policy_curve.series(critic_since)
        if policy_curve is not None
        else runner.series(max(0, int(critic_since)))
        if runner is not None
        else {
            "n": 0,
            "timestamp": [],
            "value": [],
            "source": [],
        }
    )
    result = {
        "active": runtime.rl_active,
        # n/base form an absolute cursor. Clients that missed a window can reset
        # locally to base and continue receiving at most RL_LIVE_SAMPLE_MAX rows.
        "n": total,
        "base": base,
        "critic": critic,
    }
    if not include_samples:
        return result
    offset = max(0, max(base, int(since)) - base)
    samples = samples[offset:]
    result.update(
        {
            "timestamp": [sample[0] for sample in samples],
            "state": [sample[1].tolist() for sample in samples],
            "action": [sample[2].tolist() for sample in samples],
            "control_source": [sample[3] for sample in samples],
            "intervention": [sample[3] == "intervention" for sample in samples],
            "intervention_segment_index": [sample[4] for sample in samples],
        }
    )
    return result


# ---- per-action reset pose capture (RL tab button) ------------------------


def reset_pose_overrides_path() -> pathlib.Path:
    """Sidecar file holding captured reset poses, keyed by policy name."""
    return pathlib.Path.home() / ".local" / "eva-client" / "rl_reset_poses.json"


def apply_reset_pose_overrides(config: ConfigDict) -> None:
    """Merge captured reset poses into ``rl_cfg`` at boot.

    The RL tab's capture button writes the robot's current qpos into the
    sidecar keyed by policy name; the python config keeps its original poses
    as documentation. Unknown names are ignored so the sidecar survives
    config reorganisations.
    """
    rl_cfg = getattr(config, "rl", None)
    if rl_cfg is None:
        return
    path = reset_pose_overrides_path()
    if not path.exists():
        return
    try:
        saved = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Ignoring unreadable reset pose overrides %s: %s", path, error)
        return
    for entry in rl_cfg.get("policies") or []:
        pose = saved.get(str(entry.get("name", "")))
        if pose and isinstance(pose, list):
            entry["reset_pose"] = [float(v) for v in pose]


def capture_reset_pose(
    config: ConfigDict,
    base_config: ConfigDict | None,
    runtime: RuntimeState,
) -> str | None:
    """Capture the robot's current qpos as the selected RL slot's reset pose.

    Updates the in-memory configs (applied by the next setup / episode reset)
    and persists to the sidecar so the pose survives restarts. ``config`` is
    the effective config the verb runs against; ``base_config`` (the pre-setup
    original) is updated too because ``active_config`` is dropped on tab
    switches/console resets and the next setup rebuilds from the base. Entries
    are matched by policy name across both. Returns an error message for the
    console banner, or None on success.
    """
    rl_cfg = getattr(config, "rl", None)
    slot = runtime.rl_selected_standby_slot
    policies = (rl_cfg.get("policies") or []) if rl_cfg is not None else []
    if (
        rl_cfg is None
        or slot is None
        or not 0 <= slot < len(policies)
        or str(policies[slot].get("kind", "")) != "rl"
    ):
        return "Select an RL policy slot before capturing its reset pose"
    transport = runtime.transport
    qpos = transport.get_latest_qpos() if transport is not None else None
    if qpos is None:
        return "No robot joint feedback yet; cannot capture the reset pose"
    pose = [round(float(v), 4) for v in np.asarray(qpos).ravel()]
    name = str(policies[slot].get("name", f"slot_{slot}"))
    for cfg in (config, base_config):
        if cfg is None or getattr(cfg, "rl", None) is None:
            continue
        for entry in cfg.rl.get("policies") or []:
            if str(entry.get("name", "")) == name:
                entry["reset_pose"] = list(pose)
    path = reset_pose_overrides_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        saved: dict = {}
        if path.exists():
            try:
                saved = json.loads(path.read_text())
            except json.JSONDecodeError:
                saved = {}
        saved[name] = pose
        path.write_text(json.dumps(saved, indent=2))
    except OSError as error:
        return f"Captured pose for {name} but failed to persist: {error}"
    logger.info(
        "[RL_RESET_POSE] captured %s <- current qpos (%d-D): %s",
        name,
        len(pose),
        pose,
    )
    return None


__all__ = [
    "apply_learner_gate",
    "apply_live_switch_events",
    "apply_reset_pose_overrides",
    "auto_select_learner",
    "build_rl_active_config",
    "close_v2_pipeline",
    "make_actor_refiner",
    "setup_v2_pipeline",
    "switch_rl_policy_live",
    "build_rl_critic_observation",
    "capture_reset_pose",
    "close_rl_critic",
    "close_rl_standby_policy",
    "close_rl_workspace",
    "connect_rl_critic",
    "connect_rl_standby_policy",
    "record_rl_sample",
    "reset_rl_series",
    "rl_live_series",
    "submit_rl_critic",
]
