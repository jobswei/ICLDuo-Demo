"""Readiness checks for explicit device starts from the console."""

import logging
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import numpy as np

from core.app.handlers.control import _publish_manual_real_qpos, poll_motion_commands
from core.devices.camera import CameraSource
from core.devices.pico import connect_pico
from transport.ros2 import Ros2Transport

logger = logging.getLogger(__name__)
_CAMERA_STARTUP_FRAME_WINDOW_S = 2.0


def resolve_pose(config, robot, name):
    """Resolve configured initial or safe qpos and validate its shape."""
    robot_config = config.robot
    if name == "initial_qpos":
        values = robot_config.get("initial_qpos")
        target = np.asarray(robot.initial_qpos if values is None else values, dtype=np.float32)
    elif name == "safe_qpos":
        values = robot_config.get("safe_qpos")
        target = np.asarray(
            robot_config.get("initial_qpos") if values is None else values,
            dtype=np.float32,
        )
    else:
        raise ValueError(f"Unknown robot pose: {name}")
    if target.shape != robot.initial_qpos.shape or not np.isfinite(target).all():
        raise ValueError(f"robot.{name} must contain finite values for every joint")
    return target.copy()


def park_robot(config, runtime, session):
    """Normal shutdown: retain power unless fresh feedback confirms the safe pose."""
    target = resolve_pose(config, runtime.robot, "safe_qpos")

    def feedback():
        qpos = runtime.transport.get_latest_qpos()
        age = runtime.transport.seconds_since_last_recv()
        if qpos is None or age is None or age > 0.5:
            raise ValueError("Safe stop aborted: missing or stale feedback; power-off withheld")
        qpos = np.asarray(qpos, dtype=np.float32)
        if qpos.shape != target.shape or not np.isfinite(qpos).all():
            raise ValueError("Safe stop aborted: invalid feedback; power-off withheld")
        return qpos

    live = feedback()
    grippers = list(runtime.robot.gripper_indices)
    target[grippers] = live[grippers]
    session.manual_real_qpos = live.copy()
    session.manual_publish_active = True
    try:
        if not _publish_manual_real_qpos(config, runtime, session, target, feedback_guard=feedback):
            raise ValueError("Safe stop interrupted; power-off withheld")
        # Require multiple fresh observations, not a single cached target echo.
        previous_stamp = None
        previous_qpos = None
        stable = 0
        deadline = time.monotonic() + 3.0
        rate = runtime.transport.create_rate(config.inference_cfg.publish_rate)
        while time.monotonic() < deadline:
            if poll_motion_commands(config, runtime, session):
                raise ValueError("Safe stop interrupted; power-off withheld")
            actual = feedback()
            age = runtime.transport.seconds_since_last_recv()
            stamp = time.monotonic() - age
            if previous_stamp is None or stamp > previous_stamp + 0.0001:
                slow = (
                    previous_qpos is not None
                    and np.max(np.abs(actual - previous_qpos)) / max(stamp - previous_stamp, 0.0001)
                    < 0.05
                )
                stable = (
                    stable + 1 if slow and np.allclose(actual, target, atol=0.03, rtol=0) else 0
                )
                previous_stamp, previous_qpos = stamp, actual.copy()
                if stable >= 3:
                    session.manual_qpos = actual.copy()
                    return
            runtime.transport.publish_action(target, target="real")
            rate.sleep()
        raise ValueError("Robot did not settle at safe_qpos; power-off withheld")
    finally:
        session.manual_publish_active = False


def stop_devices(config, runtime, session, service, component):
    current = service.request("status")
    if component in {None, "robot"} and current["processes"].get("robot", -1) is None:
        session.interrupt_requested = False
        park_robot(config, runtime, session)
    return service.request("stop", {"component": component})


def _camera_startup_keys(config, values) -> set[str]:
    """Return camera keys this selected launcher is expected to publish."""
    schema_keys = set(config.collection.schema.cameras)
    settings = values.get("camera", {}).get("settings", {})
    configured_keys: set[str] = set()
    for field in ("camera", "orbbec_camera", "realsense_camera"):
        mappings = settings.get(field)
        if not mappings:
            continue
        configured_keys.update(
            str(mapping).split("=", 1)[0].strip() for mapping in mappings if "=" in str(mapping)
        )
    if configured_keys and configured_keys.issubset(schema_keys):
        return configured_keys
    return schema_keys


def _robot_is_at_startup_pose(config, runtime, qpos) -> bool:
    """Check whether fresh feedback already satisfies the startup pose."""
    robot = getattr(runtime, "robot", None)
    if robot is None:
        return False
    live = np.asarray(qpos, dtype=np.float32)
    if getattr(config, "robot", None) is None:
        target = np.asarray(robot.initial_qpos, dtype=np.float32).copy()
    else:
        target = resolve_pose(config, robot, "initial_qpos")
    if live.shape != target.shape or not np.isfinite(live).all():
        return False
    indices = np.asarray(robot.gripper_indices, dtype=int)
    if indices.size:
        mask = np.ones(target.shape, dtype=bool)
        mask[indices] = False
        return bool(np.allclose(live[mask], target[mask], atol=0.08, rtol=0))
    return bool(np.allclose(live, target, atol=0.08, rtol=0))


def prepare_device(config, runtime, session, service, component, pid, *, timeout=60):
    """Wait for live input; robot readiness also requires a verified move home."""
    workspace = runtime.console_ctx.device_settings.workspace
    selected = workspace.initial_selection(config)
    values = workspace.resolve(selected)
    component_settings = values.get(component, {}).get("settings") or {}
    configured_timeout = component_settings.get("startup_timeout_s")
    if isinstance(configured_timeout, (int, float)) and configured_timeout > 0:
        timeout = float(configured_timeout)
    deadline = time.monotonic() + timeout
    camera = None
    expected_camera_keys: set[str] = set()
    observed_camera_keys: set[str] = set()
    observed_camera_at: dict[str, float] = {}
    robot_mode = str(values["robot"].get("mode", "real")).lower()
    hardware = getattr(workspace, "hardware", None)
    teleop_spec = (
        hardware.options(selected["robot"])["teleop"].get(selected["teleop"], {})
        if hardware is not None
        else {}
    )
    leader_teleop = teleop_spec.get("operation") == "leader"
    camera_spec = (
        hardware.options(selected["robot"])["camera"].get(selected["camera"], {})
        if hardware is not None
        else {}
    )
    # Cameras that ride on the robot launcher are proven live by robot readiness,
    # which prepare_device completes before the camera component.
    camera_follows_robot = bool(camera_spec.get("follows_robot"))
    pending_action_topics = []
    http = build_opener(ProxyHandler({}))
    if component == "camera" and not camera_follows_robot:
        camera = CameraSource(values["robot"]["settings"]["camera_endpoint"])
        expected_camera_keys = _camera_startup_keys(config, values)
    try:
        while time.monotonic() < deadline:
            if poll_motion_commands(config, runtime, session):
                raise ValueError("Device startup interrupted")
            status = service.request("status", {"component": component})
            if (
                status["pids"].get(component) != pid
                or status["processes"].get(component, -1) is not None
            ):
                raise ValueError(status["error"] or "Device process exited during startup")
            if component == "robot":
                qpos = runtime.transport.get_latest_qpos()
                if qpos is not None:
                    # The fake node starts at its configured initial pose and does
                    # not need real-hardware homing or a freshness-gated command.
                    if robot_mode == "fake":
                        break
                    feedback_age = runtime.transport.seconds_since_last_recv()
                    if feedback_age is not None and feedback_age <= 0.5:
                        if isinstance(runtime.transport, Ros2Transport):
                            pending = runtime.transport.pending_action_topics()
                            if pending != pending_action_topics:
                                logger.info(
                                    "[DEVICE_STARTUP] waiting for command receivers: %s", pending
                                )
                            pending_action_topics = pending
                            if pending:
                                time.sleep(0.1)
                                continue
                        if _robot_is_at_startup_pose(config, runtime, qpos):
                            live = np.asarray(qpos, dtype=np.float32).copy()
                            session.manual_real_qpos = live
                            session.manual_qpos = live.copy()
                        else:
                            _home_robot(config, runtime, session, qpos, deadline=deadline)
                        break
            elif component == "camera" and camera_follows_robot:
                # Robot readiness (completed earlier in this device start) has
                # already proven the robot-streamed cameras live.
                break
            elif component == "camera":
                images = camera.snapshot()
                observed_at = time.monotonic()
                observed_camera_keys.update(images)
                observed_camera_at.update({key: observed_at for key in images})
                recent = all(
                    observed_at - observed_camera_at.get(key, 0.0) <= _CAMERA_STARTUP_FRAME_WINDOW_S
                    for key in expected_camera_keys
                )
                if expected_camera_keys.issubset(observed_camera_keys) and recent:
                    break
            elif component == "teleop" and leader_teleop:
                hil_age = getattr(runtime.transport, "seconds_since_last_hil_input", None)
                age = hil_age() if callable(hil_age) else None
                if age is not None and age <= 2.0:
                    break
            elif status.get("browser_url"):
                try:
                    with http.open(status["browser_url"], timeout=0.5) as response:
                        node_ready = response.status == 200
                except (URLError, TimeoutError, OSError):
                    node_ready = False
                if node_ready:
                    headset = values.get("teleop", {}).get("headset", {})
                    connect_pico(status["browser_url"], serial=headset.get("serial", ""))
                    break
            else:
                raise ValueError("No readiness check is available for this operation")
            time.sleep(0.1)
        else:
            if component == "camera":
                if camera is not None:
                    images = camera.snapshot()
                    observed_camera_keys.update(images)
                missing = sorted(expected_camera_keys - observed_camera_keys)
                detail = f"; missing camera keys: {', '.join(missing)}" if missing else ""
                raise ValueError(f"{component} startup timed out waiting for live feedback{detail}")
            if component == "teleop" and leader_teleop:
                raise ValueError(f"{component} startup timed out waiting for leader-arm HIL input")
            if pending_action_topics:
                raise ValueError(
                    "Robot startup timed out waiting for command receivers: "
                    + ", ".join(pending_action_topics)
                )
            raise ValueError(f"{component} startup timed out waiting for live feedback")
        service.request("ready", {"component": component, "pid": pid})
    finally:
        if camera is not None:
            camera.close()


def _home_robot(config, runtime, session, qpos, *, deadline):
    robot = runtime.robot
    live = np.asarray(qpos, dtype=np.float32)
    target = (
        resolve_pose(config, robot, "initial_qpos")
        if config is not None
        else np.asarray(robot.initial_qpos, dtype=np.float32).copy()
    )
    if live.shape != target.shape or not np.isfinite(live).all() or not np.isfinite(target).all():
        raise ValueError("Invalid joint or gripper feedback; robot startup cancelled")
    # Homing must not squeeze an object: inspect, then preserve live gripper positions.
    for index in robot.gripper_indices:
        target[index] = live[index]
    session.manual_real_qpos = live.copy()
    session.manual_publish_active = True
    try:

        def check_feedback():
            current = runtime.transport.get_latest_qpos()
            age = runtime.transport.seconds_since_last_recv()
            if current is None or age is None or age > 0.5:
                raise ValueError("Robot homing aborted: missing or stale joint feedback")
            current = np.asarray(current, dtype=np.float32)
            if current.shape != target.shape or not np.isfinite(current).all():
                raise ValueError("Robot homing aborted: invalid joint or gripper feedback")

        kwargs = {"feedback_guard": check_feedback} if config is not None else {}
        if not _publish_manual_real_qpos(config, runtime, session, target, **kwargs):
            raise ValueError("Robot homing interrupted")
        joint_mask = np.ones(target.shape, dtype=bool)
        joint_mask[np.asarray(robot.gripper_indices, dtype=int)] = False
        rate = None
        while True:
            feedback = runtime.transport.get_latest_qpos()
            if feedback is None:
                raise ValueError("Robot feedback lost during homing")
            feedback = np.asarray(feedback, dtype=np.float32)
            if feedback.shape != target.shape or not np.isfinite(feedback).all():
                raise ValueError("Invalid joint or gripper feedback after homing")
            if np.allclose(feedback[joint_mask], target[joint_mask], atol=0.08, rtol=0):
                session.manual_qpos = feedback.copy()
                break
            if time.monotonic() >= deadline:
                error = float(np.max(np.abs(feedback[joint_mask] - target[joint_mask])))
                raise ValueError(
                    f"Robot did not reach its initial position; joint error {error:.3f} rad"
                )
            check_feedback()
            if poll_motion_commands(config, runtime, session):
                raise ValueError("Robot homing interrupted")
            runtime.transport.publish_action(target, target="real")
            if rate is None:
                rate = runtime.transport.create_rate(config.inference_cfg.publish_rate)
            rate.sleep()
    finally:
        session.manual_publish_active = False
