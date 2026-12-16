"""Device-independent operator action routing shared by all producers."""

from __future__ import annotations

import logging
from collections.abc import Callable

from core.app.state import RuntimeState, SessionMode, SessionState, SessionStatus
from core.config import ConfigDict
from teleop_client.base import TeleopOperatorEvent

logger = logging.getLogger(__name__)


def _collection_recording(runtime: RuntimeState, session: SessionState) -> bool:
    logger_obj = runtime.episode_logger
    return (
        session.mode is SessionMode.COLLECT
        and session.status is SessionStatus.RUNNING
        and logger_obj is not None
        and logger_obj.has_active_episode
    )


def resolve_operator_action(
    runtime: RuntimeState,
    session: SessionState,
    action: str,
    *,
    source: str = "ui",
) -> str | None:
    """Resolve one device-independent operator action into an internal command.

    Args:
        runtime: Current runtime state.
        session: Current session state.
        action: Semantic operator action emitted by UI or a hardware adapter.
        source: Human-readable producer used only for logs.

    Returns:
        A concrete ``web:*`` command, or None when the action is invalid for the
        current state.
    """
    normalized = action.strip().lower()
    if normalized == "start_or_cancel":
        normalized = (
            "cancel"
            if _collection_recording(runtime, session) or runtime.rollout_intervention_active
            else "start"
        )

    command = {
        "gripper_left_open": "web:gripper:l:open:0",
        "gripper_left_close": "web:gripper:l:close:0",
        "gripper_right_open": "web:gripper:r:open:0",
        "gripper_right_close": "web:gripper:r:close:0",
        # Learner scoring (CAT d-pad / A button): label the active rollout
        # episode, save it, reset — the operator never leaves the controller.
        "learner_success": "web:rollout_score_save:1",
        "learner_fail": "web:rollout_score_save:0",
        # D-pad left/right: swap the acting and standby policy slots (the RL
        # policy takes over rollouts and data feeding; press again to go back).
        "learner_switch_policy": "web:rl_switch_policy",
    }.get(normalized)
    if command is not None:
        session.last_error = ""
        return command

    if normalized not in {
        "start",
        "accept",
        "cancel",
        "arm_toggle",
        "rollout_toggle",
        "rollout_start",
        "rollout_reset",
        "intervention_toggle",
        "intervention_accept",
    }:
        session.last_error = f"Unsupported operator action: {normalized!r}"
        return None

    if normalized == "rollout_toggle":
        if runtime.rollout_intervention_active:
            command = None
        elif (
            runtime.rollout_episode_logger is not None
            and runtime.rollout_episode_logger.has_active_episode
        ) or (
            session.status is SessionStatus.RUNNING
            and session.mode in (SessionMode.REAL, SessionMode.SIM)
        ):
            # Same save+reset flow as before, now labelled a success so the
            # recorded episode carries is_success without a post-hoc UI score.
            command = "web:rollout_score_save:1"
        elif (
            session.status is SessionStatus.READY
            and session.mode in (SessionMode.REAL, SessionMode.SIM)
            and session.is_setup_done
        ):
            command = "web:run"
        else:
            command = None
    elif normalized == "rollout_start":
        command = (
            "web:run" if session.mode in (SessionMode.REAL, SessionMode.SIM)
            and session.status is SessionStatus.READY and session.is_setup_done else None
        )
    elif normalized == "rollout_reset":
        command = (
            "web:console_reset" if session.mode in (SessionMode.REAL, SessionMode.SIM) else None
        )
    elif normalized == "intervention_toggle":
        if runtime.rollout_intervention_active:
            command = "web:rollout_intervention_abandon"
        elif session.status is SessionStatus.RUNNING and session.mode in (
            SessionMode.REAL,
            SessionMode.SIM,
        ):
            command = "web:halt"
        else:
            command = None
    elif normalized == "intervention_accept":
        command = "web:run" if runtime.rollout_intervention_active else None
    elif normalized == "start":
        if session.mode is SessionMode.COLLECT and session.status is not SessionStatus.RUNNING:
            command = "web:collect_start"
        elif session.status is SessionStatus.RUNNING and session.mode in (
            SessionMode.REAL,
            SessionMode.SIM,
        ):
            command = "web:halt"
        elif runtime.rollout_intervention_active:
            command = "web:run"
        else:
            command = None
    elif normalized == "accept":
        if _collection_recording(runtime, session):
            command = "web:collect_stop"
        elif runtime.rollout_intervention_active:
            command = "web:run"
        elif runtime.rollout_save_ready:
            command = "web:rollout_save"
        else:
            command = None
    elif normalized == "arm_toggle":
        command = "web:collect_arm:off" if runtime.collection_teleop_armed else "web:collect_arm:on"
    else:
        if _collection_recording(runtime, session):
            command = "web:collect_cancel"
        elif runtime.rollout_intervention_active:
            command = "web:rollout_intervention_abandon"
        else:
            command = None

    if command is None:
        session.last_error = (
            f"Operator action {normalized!r} is not valid in "
            f"mode={session.mode.value} status={session.status.value}"
        )
        logger.info(
            "[OPERATOR] source=%s action=%s ignored mode=%s status=%s",
            source,
            normalized,
            session.mode.value,
            session.status.value,
        )
        return None

    session.last_error = ""
    logger.info(
        "[OPERATOR] source=%s action=%s resolved=%s",
        source,
        normalized,
        command,
    )
    return command


def maybe_start_operator_action_listener(
    config: ConfigDict,
    runtime: RuntimeState,
) -> None:
    """Subscribe to semantic operator actions and enqueue internal web commands."""
    operator_cfg = config.get("operator_control") or {}
    if not operator_cfg.get("enabled", False):
        return
    if config.transport.type != "ros2":
        logger.warning("operator_control requires ros2 transport, got %s", config.transport.type)
        return
    if runtime.command_queue is None:
        raise RuntimeError("operator_control requires runtime.command_queue")
    command_queue = runtime.command_queue

    try:
        from std_msgs.msg import String

        from transport.ros2 import get_ros2_runtime
    except ImportError as error:
        # Mirrors the transport fallback: a config declared ros2 may still run
        # on the offline transport when ROS python packages are absent.
        logger.warning(
            "operator_control listener skipped, ROS python packages unavailable (%s)", error
        )
        return

    topic = str(operator_cfg.get("action_topic", "/eva/operator_action"))
    ros_runtime = get_ros2_runtime(config.transport.node_name)

    def on_action(msg: String) -> None:
        action = msg.data.strip().lower()
        if not action:
            logger.warning("[OPERATOR] ignored empty operator event")
            return
        logger.info("[OPERATOR_RX] action=%s topic=%s", action, topic)
        command_queue.put(f"web:operator_action:{action}:external")

    ros_runtime.node.create_subscription(String, topic, on_action, 10)
    logger.info("[OPERATOR] listening for semantic actions on %s", topic)


def _dispatch_teleop_command(
    command: str,
    config: ConfigDict,
    runtime: RuntimeState,
    session: SessionState,
    dispatch: Callable[[str, ConfigDict, RuntimeState, SessionState], None],
    *,
    error_log: str,
) -> str | None:
    session.last_error = ""
    try:
        dispatch(command, config, runtime, session)
    except Exception as error:
        logger.exception(error_log)
        return f"Operator dispatch failed: {error}"
    return None


def handle_teleop_operator_event(
    event: TeleopOperatorEvent,
    config: ConfigDict,
    runtime: RuntimeState,
    session: SessionState,
    *,
    dispatch: Callable[[str, ConfigDict, RuntimeState, SessionState], None],
) -> None:
    """Route validated VR intents through the same commands used by the Console."""
    from core.app.handlers.teleop import acknowledge_teleop_event

    client = getattr(runtime, "teleop_client", None)
    execution = getattr(runtime, "teleop_execution", None)
    accepted = False
    message = ""
    if client is None or execution is None:
        message = "Teleop client is unavailable"
    elif event.intent in {"rollout_start", "rollout_reset", "learner_fail", "learner_success"}:
        if not runtime.rl_active:
            message = "Open the RL workspace before using Online VR controls"
        elif event.intent == "rollout_start" and session.status is SessionStatus.RUNNING:
            accepted, message = True, "Rollout is already running"
        elif event.intent in {"learner_fail", "learner_success"} and (
            session.status is not SessionStatus.RUNNING
        ):
            message = "There is no running rollout to score"
        else:
            command = resolve_operator_action(
                runtime, session, event.intent, source="teleop_client"
            )
            if command is None:
                message = session.last_error
            else:
                error = _dispatch_teleop_command(
                    command, config, runtime, session, dispatch,
                    error_log="VR rollout command failed",
                )
                accepted = error is None and not bool(session.last_error)
                if event.intent == "rollout_start":
                    accepted = accepted and session.status is SessionStatus.RUNNING
                success_message = {
                    "rollout_start": "Rollout started",
                    "rollout_reset": "Rollout reset without saving",
                    "learner_success": "Rollout marked successful",
                    "learner_fail": "Rollout marked failed",
                }[event.intent]
                message = error or session.last_error or (
                    success_message if accepted else "Rollout command did not complete"
                )
    elif runtime.rl_active and event.intent in {
        "arm_toggle",
        "home",
        "record_toggle",
        "record_cancel",
    }:
        message = "Collection VR controls are unavailable in the RL workspace"
    elif event.intent == "arm_toggle":
        enabled = not bool(runtime.collection_teleop_armed)
        message = _dispatch_teleop_command(
            f"web:collect_arm:{'on' if enabled else 'off'}",
            config,
            runtime,
            session,
            dispatch,
            error_log="Teleop ARM dispatch failed",
        )
        if message is None:
            accepted = bool(runtime.collection_teleop_armed) is enabled
            message = (
                f"Collection ARM {'enabled' if enabled else 'disabled'}"
                if accepted
                else (session.last_error or "Collection ARM state did not change")
            )
    elif event.intent == "home":
        message = _dispatch_teleop_command(
            "web:collect_home",
            config,
            runtime,
            session,
            dispatch,
            error_log="Teleop HOME dispatch failed",
        )
        if message is None:
            accepted = (
                not bool(runtime.collection_teleop_armed)
                and not bool(runtime.collection_teleop_active)
                and not bool(getattr(execution, "active", False))
            )
            message = (
                "Collection HOME requested"
                if accepted
                else (session.last_error or "Collection HOME requires ARM OFF")
            )
    elif (
        event.intent == "intervention_toggle"
        and getattr(runtime.policy, "is_dense_h8_client", False) is True
    ):
        message = "Use the Online RL VR control profile: Y scores success, grips control assistance"
    elif event.intent == "intervention_toggle":
        intervention_active = bool(runtime.rollout_intervention_active)
        if not bool(runtime.rl_active):
            message = "VR intervention requires the active RL workspace"
        elif session.mode is not SessionMode.REAL:
            message = "VR intervention requires RL REAL mode"
        elif not session.is_setup_done:
            message = "Complete RL setup before using the VR intervention control"
        elif not intervention_active and not bool(runtime.rollout_intervention_enabled):
            message = "Enable RL HIL before using the VR intervention control"
        elif not intervention_active:
            from core.app.handlers.recording import rollout_hil_status

            hil_status = rollout_hil_status(config, runtime)
            if not hil_status.supported or hil_status.error:
                message = hil_status.error or "Transport does not support RL HIL"
            elif session.status is not SessionStatus.RUNNING:
                message = "VR intervention requires a running RL policy"
            else:
                message = ""
        else:
            message = ""
        if not message:
            command = resolve_operator_action(
                runtime,
                session,
                event.intent,
                source="teleop_client",
            )
            if command is None:
                message = session.last_error or "RL intervention is invalid in the current state"
            else:
                message = _dispatch_teleop_command(
                    command,
                    config,
                    runtime,
                    session,
                    dispatch,
                    error_log="Teleop RL intervention dispatch failed",
                )
                if message is None:
                    now_active = bool(runtime.rollout_intervention_active)
                    accepted = now_active is not intervention_active and not bool(
                        session.last_error
                    )
                    message = (
                        "RL intervention abandoned"
                        if intervention_active and accepted
                        else (
                            "RL intervention started"
                            if accepted
                            else (session.last_error or "RL intervention state did not change")
                        )
                    )
    elif (
        not execution.active
        or not runtime.collection_teleop_armed
        or not runtime.collection_teleop_active
        or session.mode is not SessionMode.COLLECT
    ):
        message = "Teleop command requires COLLECT with ARM ON"
    elif event.intent not in {"record_toggle", "record_cancel"}:
        message = f"Unsupported V1 teleop operator intent: {event.intent!r}"
    else:
        recording = _collection_recording(runtime, session)
        action = (
            "cancel" if event.intent == "record_cancel" else ("accept" if recording else "start")
        )
        command = resolve_operator_action(runtime, session, action, source="teleop_client")
        if command is None:
            message = session.last_error or "Operator intent is invalid in the current state"
        else:
            message = _dispatch_teleop_command(
                command,
                config,
                runtime,
                session,
                dispatch,
                error_log=f"Teleop operator dispatch failed for {event.intent}",
            )
            if message is None:
                now_recording = _collection_recording(runtime, session)
                expected_recording = action == "start"
                accepted = (now_recording == expected_recording) and not bool(session.last_error)
                if accepted:
                    message = {
                        "start": "Collection recording started",
                        "accept": "Collection episode saved",
                        "cancel": "Collection recording cancelled",
                    }[action]
                else:
                    message = session.last_error or "Collection recording state did not change"
    session.last_error = "" if accepted else message
    acknowledge_teleop_event(runtime, event, accepted=accepted, message=message)
