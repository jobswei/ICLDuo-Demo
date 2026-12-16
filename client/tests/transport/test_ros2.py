"""Tests for ROS2 transport helpers.
ICLDuo integration: use the bundled deploy.py hardware/collection configuration."""

from __future__ import annotations

import io
import threading
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import robots  # noqa: F401  (registers robots)
import transport.ros2 as ros2
from core.app.handlers.io import _materialize_residual_observation
from core.app.handlers.recording import build_policy_observation
from core.config import load_config
from core.registry import ROBOT_REGISTRY

pytestmark = pytest.mark.unit

_CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
_R1LITE_COLLECTION = _CONFIGS_DIR / "deploy.py"


class _FakeNode:
    def __init__(self):
        self.subscriptions = []
        self.publishers = []
        self.publishers_by_topic = {}
        self.clock_stamp = types.SimpleNamespace(sec=0, nanosec=0)

    def get_clock(self):
        return types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(
                to_msg=lambda: types.SimpleNamespace(
                    sec=self.clock_stamp.sec,
                    nanosec=self.clock_stamp.nanosec,
                )
            )
        )

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subscriptions.append((msg_type, topic, callback, qos))

    def create_publisher(self, msg_type, topic, qos):
        publisher = _FakePublisher()
        self.publishers.append((msg_type, topic, qos))
        self.publishers_by_topic[topic] = publisher
        return publisher


class _FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)

    def destroy(self):
        pass


class _FakeJointState:
    def __init__(self):
        self.header = types.SimpleNamespace(stamp=None)
        self.name = []
        self.position = []


def test_command_readiness_excludes_local_recording_subscriptions():
    bridge = object.__new__(ros2.Ros2Transport)
    subscriptions = [
        types.SimpleNamespace(topic_name="/left"),
        types.SimpleNamespace(topic_name="/right"),
    ]
    bridge._node = types.SimpleNamespace(subscriptions=subscriptions)
    counts = {"left": 1, "right": 1}
    bridge._group_cmd_publishers = {
        side: types.SimpleNamespace(
            topic_name=f"/{side}", get_subscription_count=lambda s=side: counts[s],
        )
        for side in counts
    }
    assert bridge.pending_action_topics() == ["/left", "/right"]
    counts["left"] = 2
    assert bridge.pending_action_topics() == ["/right"]
    counts["right"] = 2
    assert bridge.pending_action_topics() == []


@pytest.mark.parametrize("workspace", ["collect", "collect_disarmed", "rl"])
@pytest.mark.parametrize("motion_enabled", [False, True])
def test_collection_gripper_button_does_not_publish_arm_or_other_gripper(
    monkeypatch, workspace, motion_enabled,
):
    from core.app.handlers.control import set_gripper_immediate
    from core.app.state import RuntimeState, SessionMode, SessionState

    node, config, robot, transport = _build_ros2_transport(
        monkeypatch, _R1LITE_COLLECTION, joint_state_type=_FakeJointState,
    )
    for group in robot.actuator_groups:
        transport._append_joint_feedback(group.name, _stamped_msg(10, [0.] * 6))
        transport._group_gripper_deques[group.name].append(_stamped_msg(10, [100.]))
    transport.set_hil_relay_enabled(motion_enabled)
    transport.start_collection()
    collection_mode = workspace != "rl"
    mode = {"collect": SessionMode.COLLECT, "collect_disarmed": SessionMode.SELECT,
            "rl": SessionMode.REAL}[workspace]
    state = SessionState(mode=mode)
    runtime = RuntimeState(robot=robot, transport=transport)
    runtime.console_ctx = types.SimpleNamespace(active_tab="collect" if collection_mode else "rl")
    assert set_gripper_immediate(
        config, runtime, state,
        open_gripper=False, side="l", lock=False,
    )
    for side in ("left", "right"):
        messages = node.publishers_by_topic[
            f"/motion_target/target_joint_state_arm_{side}"
        ].messages
        assert len(messages) == (0 if collection_mode else 1)
    left = node.publishers_by_topic["/motion_target/target_position_gripper_left"].messages
    right = node.publishers_by_topic["/motion_target/target_position_gripper_right"].messages
    assert len(left) == 1
    assert left[0].position == [0.]
    assert len(right) == (0 if collection_mode else 1)


def _stamped_msg(sec: int, position=None, nanosec: int = 0):
    stamp = types.SimpleNamespace(sec=sec, nanosec=nanosec)
    if position is None:
        position = [0.0]
    return types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp), position=position)


def _build_ros2_transport(
    monkeypatch,
    config_path: Path,
    *,
    joint_state_type=object,
    make_qos=None,
    joint_source_only=False,
):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        cv_bridge=object(),
        image_type=object,
        compressed_image_type=object,
        joint_state_type=joint_state_type,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(
        ros2,
        "_make_live_qos",
        make_qos or (lambda depth=10: object()),
    )
    config = load_config(config_path)
    if joint_source_only:
        config.collection.transport.ros2.joint_source_only = True
        config.collection.transport.ros2.record_actions_on_robot_clock = True
    robot = ROBOT_REGISTRY.build(config.robot.type)
    return node, config, robot, ros2.Ros2Transport(config, robot)


@pytest.mark.parametrize("compressed", [False, True])
def test_camera_preview_survives_inference_queue_consumption(monkeypatch, compressed):
    node, _, robot, transport = _build_ros2_transport(monkeypatch, _R1LITE_COLLECTION)
    from core.app.console.server import _camera_jpeg_payload, _live_camera_keys

    camera = robot.observation_schema.cameras[0]
    topic = transport._camera_topics[camera.name]
    callback = next(cb for _, subscribed, cb, _ in node.subscriptions if subscribed == topic)
    transport._camera_is_compressed[camera.name] = compressed
    pixels = np.full((12, 16, 3), 73, dtype=np.uint8)
    transport._bridge = types.SimpleNamespace(imgmsg_to_cv2=lambda msg, encoding: pixels)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG")
    message = _stamped_msg(10)
    message.data = buffer.getvalue()
    assert transport.get_camera_frame(camera.observation_key) is None
    callback(message)
    queue = transport._camera_deques[camera.name]
    assert transport._pop_synced_msg(queue, 10) is message
    assert not queue
    monkeypatch.setattr("core.app.console.server._camera_reader", lambda ctx: transport)
    monkeypatch.setattr("core.app.console.server._list_camera_keys",
                        lambda ctx: [camera.observation_key])
    for _ in range(3):
        np.testing.assert_array_equal(transport.get_camera_frame(camera.observation_key), pixels)
        assert _live_camera_keys(None) == [camera.observation_key]
        payload, _ = _camera_jpeg_payload(transport, camera.observation_key, True)
        assert payload.startswith(b"\xff\xd8")
        assert not queue  # Preview never changes inference/recording queues.
    if compressed:
        assert transport.get_camera_jpeg(camera.observation_key) == message.data
    else:
        assert transport.get_camera_jpeg(camera.observation_key) is None
    newer = _stamped_msg(11)
    newer.data = message.data
    callback(newer)
    assert transport._latest_camera_messages[camera.name] is newer
    assert list(queue) == [newer]


@pytest.mark.parametrize("joint_source_only", [False, True])
def test_collection_feedback_mirrors_survive_live_queue_reads(monkeypatch, joint_source_only):
    node, _, robot, transport = _build_ros2_transport(
        monkeypatch, _R1LITE_COLLECTION, joint_state_type=_FakeJointState,
        joint_source_only=joint_source_only,
    )

    def deliver(topic, message):
        for _, subscribed, callback, _ in node.subscriptions:
            if subscribed == topic:
                callback(message)

    expected_subscriptions = 1 if joint_source_only else 2
    for group in robot.actuator_groups:
        topics = transport._group_topics[group.name]
        for topic in (topics.state_topic, topics.gripper_state_topic):
            count = sum(subscribed == topic for _, subscribed, _, _ in node.subscriptions)
            assert count == expected_subscriptions
        deliver(topics.state_topic, _stamped_msg(10, [1.] * 6))
        deliver(topics.gripper_state_topic, _stamped_msg(10, [100.]))
    transport.clear_collection_backlog()
    for group in robot.actuator_groups:
        topics = transport._group_topics[group.name]
        deliver(topics.state_topic, _stamped_msg(11, [2.] * 6))
        deliver(topics.gripper_state_topic, _stamped_msg(11, [37.]))
        assert (transport._collection_qpos_deques[group.name]
                is not transport._group_state_deques[group.name])
        assert transport._pop_synced_msg(transport._group_state_deques[group.name], 11.) is not None
        gripper = transport._pop_synced_msg(transport._group_gripper_deques[group.name], 11.)
        assert gripper is not None
    batch = transport.acquire_collection_raw().decode_raw()
    for group in robot.actuator_groups:
        np.testing.assert_array_equal(batch.vectors[f'state_qpos:{group.name}'][0].value,
                                      [2.] * 6 + [37.])
    if joint_source_only:
        assert not transport._collection_eef_deques
        assert not transport._collection_action_eef_deques
        assert not any('eef' in key for key, _ in transport._collection_raw_context_streams())


def test_rollout_capture_pins_all_images_without_capturing_or_decoding_vectors(monkeypatch):
    _, _, robot, transport = _build_ros2_transport(monkeypatch, _R1LITE_COLLECTION)
    payload = io.BytesIO()
    Image.new('RGB', (16, 12), 'red').save(payload, format='JPEG')
    expected = {}
    for camera in robot.observation_schema.cameras:
        transport._camera_is_compressed[camera.name] = True
        frames = transport._collection_camera_deques[camera.name]
        for nanosec in (0, 20000000):
            message = _stamped_msg(10, nanosec=nanosec)
            message.data = payload.getvalue()
            frames.append(message)
        expected[camera.observation_key] = [10., 10.02]
    # These newer vector samples must not advance the image snapshot clock.
    for frames in transport._collection_qpos_deques.values():
        frames.append(_stamped_msg(20, [1.] * 6))
    def no_vectors(*args):
        raise AssertionError('rollout camera capture must not touch vector/context streams')
    monkeypatch.setattr(transport, '_collection_raw_context_streams', no_vectors)
    monkeypatch.setattr(transport, '_collection_raw_joint_value', no_vectors)
    monkeypatch.setattr(transport, '_collection_raw_eef_value', no_vectors)
    snapshot = transport.acquire_collection_raw(images_only=True)
    assert snapshot.timestamp == 10.02
    batch = snapshot.decode_raw()
    assert batch.vectors == {}
    assert {key: [sample.timestamp for sample in values]
            for key, values in batch.images.items()} == expected
    assert all(sample.value.encoded == payload.getvalue()
               for values in batch.images.values() for sample in values)
    assert all(len(frames) == 1 for frames in transport._collection_qpos_deques.values())


def test_resumed_rollout_reopens_camera_capture_before_human_reference(monkeypatch):
    import queue

    from core.app import collection_capture
    from core.app.handlers.imaging import prepare_reference_observation
    from core.app.handlers.recording import human_reference_observation_builder
    from core.types import Observation

    node, config, robot, transport = _build_ros2_transport(monkeypatch, _R1LITE_COLLECTION)
    runtime = types.SimpleNamespace(
        robot=robot, transport=transport, episode_logger=None,
        rollout_episode_logger=types.SimpleNamespace(has_active_episode=True),
        rollout_raw_snapshots=queue.Queue(), collection_capture_runner=None,
    )
    # Drive the real capture ticks deterministically, without a background thread.
    monkeypatch.setattr(collection_capture.CollectionCaptureRunner, 'start', lambda self: None)
    monkeypatch.setattr(collection_capture, '_suspend_cyclic_gc', lambda: None)
    monkeypatch.setattr(collection_capture, '_resume_cyclic_gc', lambda: None)
    pixels = np.full((12, 16, 3), 73, dtype=np.uint8)
    transport._bridge = types.SimpleNamespace(imgmsg_to_cv2=lambda msg, encoding: pixels)
    callbacks = {}
    for camera in robot.observation_schema.cameras:
        transport._camera_is_compressed[camera.name] = False
        topic = transport._camera_topics[camera.name]
        callbacks[camera.name] = next(
            cb for _, subscribed, cb, _ in node.subscriptions if subscribed == topic
        )

    # Match the initial episode path, then the alignment-stop/continue path.
    transport.start_policy_collection()
    for stamp in (10, 20):
        collection_capture.start_collection_capture(runtime, fps=15, max_raw_snapshots_per_tick=1)
        for callback in callbacks.values():
            callback(_stamped_msg(stamp))
        assert runtime.collection_capture_runner._capture_tick()
        assert runtime.rollout_raw_snapshots.qsize() == (1 if stamp == 10 else 2)
        collection_capture.stop_collection_capture(runtime)
        assert not transport._collection_capture_active

    # The resumed cameras remain causal and pinned after stop clears ROS queues.
    config.inference_cfg.obs_space = types.SimpleNamespace(is_eef=lambda: False)
    builder = human_reference_observation_builder(config, runtime, 'task').freeze()
    source = builder(Observation(
        images={}, state_qpos=np.zeros(robot.total_action_dim, np.float32), timestamp=20.01,
    ))
    expected_keys = {camera.observation_key for camera in robot.observation_schema.cameras}
    assert source['image_capture_times'] == dict.fromkeys(expected_keys, 20.)
    result = prepare_reference_observation(source)
    assert set(result['images']) == expected_keys
    for image in result['images'].values():
        assert np.all(image == 73)


def test_saved_eef_uses_pinned_feedback_without_accessing_live_control_queues(monkeypatch):
    _, _, robot, transport = _build_ros2_transport(monkeypatch, _R1LITE_COLLECTION)
    group = robot.actuator_groups[0]
    message = _stamped_msg(10)
    message.pose = types.SimpleNamespace(
        position=types.SimpleNamespace(x=1., y=2., z=3.),
        orientation=types.SimpleNamespace(w=1., x=0., y=0., z=0.),
    )
    old = _stamped_msg(9, [37.])
    new = _stamped_msg(11, [99.])
    transport._group_gripper_deques[group.name].extend([old, new])
    pinned = {f'gripper:state_eef:{group.name}': [old]}
    def reject_live_reads(*args):
        raise AssertionError('save worker accessed live execution feedback')
    monkeypatch.setattr(transport, '_gripper_value', reject_live_reads)
    actual = transport._collection_raw_eef_value('state_eef', group, message, 10., pinned)
    np.testing.assert_array_equal(actual, [1., 2., 3., 1., 0., 0., 0., 37.])
    assert list(transport._group_gripper_deques[group.name]) == [old, new]


def test_latest_qpos_survives_consumed_synchronization_queues(monkeypatch):
    node, _, robot, transport = _build_ros2_transport(monkeypatch, _R1LITE_COLLECTION)

    def deliver(topic, message):
        for _, subscribed, callback, _ in node.subscriptions:
            if subscribed == topic:
                callback(message)

    assert transport.get_latest_qpos() is None
    for group in robot.actuator_groups:
        topics = transport._group_topics[group.name]
        deliver(topics.state_topic, _stamped_msg(10, [0.1] * 6))
    # Real gripper feedback is required; absent values must not become zero.
    assert transport.get_latest_qpos() is None
    for group, grip in zip(robot.actuator_groups, (37.0, 63.0), strict=True):
        topics = transport._group_topics[group.name]
        deliver(topics.gripper_state_topic, _stamped_msg(10, [grip]))
        queue = transport._group_state_deques[group.name]
        assert transport._pop_synced_msg(queue, 10.0) is not None
        assert not queue
    expected = np.array([0.1] * 6 + [37.0] + [0.1] * 6 + [63.0], dtype=np.float32)
    measured = transport.get_latest_qpos()
    np.testing.assert_array_equal(measured, expected)
    measured[0] = 999.0
    np.testing.assert_array_equal(transport.get_latest_qpos(), expected)
    topics = transport._group_topics[robot.actuator_groups[0].name]
    deliver(topics.state_topic, _stamped_msg(11, [0.2] * 6))
    expected[:6] = 0.2
    np.testing.assert_array_equal(transport.get_latest_qpos(), expected)


def test_raw_eef_retains_causal_gripper_when_live_reader_advances(monkeypatch):
    node, _, robot, transport = _build_ros2_transport(
        monkeypatch, _R1LITE_COLLECTION, joint_state_type=_FakeJointState
    )
    group = robot.actuator_groups[0]
    topics = transport._group_topics[group.name]

    def deliver(topic, message):
        for _, subscribed, callback, _ in node.subscriptions:
            if subscribed == topic:
                callback(message)

    old = _stamped_msg(9, [37.])
    deliver(topics.state_topic, _stamped_msg(9, [0.] * 6))
    deliver(topics.gripper_state_topic, old)
    transport.clear_collection_backlog()
    pose = _stamped_msg(10)
    pose.pose = types.SimpleNamespace(
        position=types.SimpleNamespace(x=1., y=2., z=3.),
        orientation=types.SimpleNamespace(w=1., x=0., y=0., z=0.),
    )
    deliver(topics.eef_state_topic, pose)
    newer = _stamped_msg(11, [99.])
    deliver(topics.gripper_state_topic, newer)
    assert transport._gripper_value(group.name, 11.) == 99.
    assert list(transport._group_gripper_deques[group.name]) == [newer]

    snapshot = transport.acquire_collection_raw()
    transport.finish_collection_capture()
    batch = snapshot.decode_raw()
    for field in ('state_eef', 'action_eef'):
        np.testing.assert_array_equal(
            batch.vectors[f'{field}:{group.name}'][0].value,
            [1., 2., 3., 1., 0., 0., 0., 37.],
        )
    assert list(transport._group_gripper_deques[group.name]) == [newer]


@pytest.mark.parametrize("source", ["hil", "policy", "gripper"])
@pytest.mark.parametrize("record_on_robot_clock", [False, True])
def test_collection_clock_isolated_from_published_commands(
    monkeypatch, source, record_on_robot_clock
):
    node, config, robot, transport = _build_ros2_transport(
        monkeypatch, _R1LITE_COLLECTION, joint_state_type=_FakeJointState
    )
    config.collection.transport.ros2.record_actions_on_robot_clock = record_on_robot_clock
    node.clock_stamp.sec = 935
    for group in robot.actuator_groups:
        transport._append_joint_feedback(group.name, _stamped_msg(1000, [0.] * 6))
        transport._group_gripper_deques[group.name].append(_stamped_msg(1000, [100.]))
    transport.clear_collection_backlog()
    group = robot.actuator_groups[0]
    seeded = transport._collection_action_qpos_gripper_deques[group.name][-1]
    assert transport._stamp_to_sec(seeded) == (1000. if record_on_robot_clock else 935.)

    feedback = _stamped_msg(1001, [0.] * 6, nanosec=20_000_000)
    for candidate in robot.actuator_groups:
        transport._append_joint_feedback(candidate.name, feedback)
    if source == "hil":
        transport.set_hil_control_mode("absolute")
        transport.set_hil_relay_enabled(True)
        # CAT's unrelated clock must not become the recording clock either.
        transport._handle_hil_joint_msg(group, _stamped_msg(17, [.1] * 6))
        publisher = node.publishers_by_topic[transport._group_topics[group.name].command_topic]
        message = publisher.messages[-1]
        np.testing.assert_allclose(message.position, [.1] * 6)
    elif source == "policy":
        transport.publish_action(np.asarray([.1] * 6 + [100.] + [.2] * 6 + [100.]))
        publisher = node.publishers_by_topic[transport._group_topics[group.name].command_topic]
        message = publisher.messages[-1]
        np.testing.assert_allclose(message.position, [.1] * 6)
    else:
        transport.record_collection_gripper_action(group.name, 0.)
        message = transport._collection_action_qpos_gripper_deques[group.name][-1]
        assert message.position == [0.]
    if source != "gripper":
        assert transport._stamp_to_sec(message) == 935.
        topic = transport._config.collection.transport.ros2.groups[group.name].action_qpos_topic
        callback = next(cb for _, subscribed, cb, _ in reversed(node.subscriptions)
                        if subscribed == topic)
        callback(message)
        recorded = transport._collection_action_qpos_deques[group.name][-1]
        # The physical command object, including its header, remains unchanged.
        assert transport._stamp_to_sec(message) == 935.
        np.testing.assert_array_equal(recorded.position, message.position)
    else:
        recorded = message
    assert transport._stamp_to_sec(recorded) == pytest.approx(
        1001.02 if record_on_robot_clock else 935.
    )


def test_ros2_hil_reorders_named_full_group_and_publishes_split_gripper(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        cv_bridge=object(),
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_R1LITE_COLLECTION)
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    transport.set_hil_control_mode("absolute")
    transport.set_hil_relay_enabled(True)
    transport._append_joint_feedback("left_arm", _stamped_msg(1, [0, 0, 0, 0, 0, 0]))
    transport._group_gripper_deques["left_arm"].append(_stamped_msg(1, [100]))
    callback = next(
        callback
        for _, topic, callback, _ in node.subscriptions
        if topic == "/eva/hil/input_joint_state_arm_left"
    )
    message = _stamped_msg(2, [7, 6, 5, 4, 3, 2, 1])
    message.name = list(reversed(robot.actuator_groups[0].joint_names))

    callback(message)

    arm = node.publishers_by_topic["/motion_target/target_joint_state_arm_left"].messages
    gripper = node.publishers_by_topic["/motion_target/target_position_gripper_left"].messages
    np.testing.assert_allclose(arm[-1].position, [1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(gripper[-1].position, [7])


def test_ros2_hil_mode_switch_resets_relative_anchor(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        cv_bridge=object(),
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_R1LITE_COLLECTION)
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)
    group = robot.actuator_groups[0]
    transport.set_hil_control_mode("relative")
    transport._resolve_hil_joint_command(
        group,
        np.array([1, 2, 3, 4, 5, 6], dtype=np.float32),
        np.array([10, 20, 30, 40, 50, 60], dtype=np.float32),
    )

    transport.set_hil_control_mode("absolute")
    transport.set_hil_control_mode("relative")
    resolved = transport._resolve_hil_joint_command(
        group,
        np.array([9, 9, 9, 9, 9, 9], dtype=np.float32),
        np.array([100, 101, 102, 103, 104, 105], dtype=np.float32),
    )

    np.testing.assert_allclose(resolved, [100, 101, 102, 103, 104, 105])


@pytest.mark.parametrize("mode", ["absolute", "relative"])
def test_ros2_six_joint_gello_input_never_publishes_gripper(monkeypatch, mode):
    node, _config, robot, transport = _build_ros2_transport(
        monkeypatch, _R1LITE_COLLECTION, joint_state_type=_FakeJointState
    )
    transport.set_hil_control_mode(mode)
    transport.set_hil_relay_enabled(True)
    transport._append_joint_feedback("left_arm", _stamped_msg(1, [0] * 6))
    transport._group_gripper_deques["left_arm"].append(_stamped_msg(1, [100]))
    callback = next(
        callback
        for _, topic, callback, _ in node.subscriptions
        if topic == "/eva/hil/input_joint_state_arm_left"
    )
    group = robot.actuator_groups[0]
    for value in (0.0, 0.1, 0.2):
        message = _stamped_msg(2, [value] * 6)
        message.name = group.joint_names[:6]
        callback(message)
    assert len(node.publishers_by_topic["/motion_target/target_joint_state_arm_left"].messages) == 3
    assert node.publishers_by_topic["/motion_target/target_position_gripper_left"].messages == []


def test_ros2_collection_vector_subscription_is_episode_gated(monkeypatch):
    node, _config, _robot, transport = _build_ros2_transport(
        monkeypatch,
        _R1LITE_COLLECTION,
        joint_state_type=_FakeJointState,
    )
    topic = transport._config.collection.transport.ros2.groups.left_arm.qpos_topic
    callback = next(
        callback for _, sub_topic, callback, _ in reversed(node.subscriptions) if sub_topic == topic
    )
    target = transport._collection_qpos_deques["left_arm"]

    callback(_stamped_msg(1))
    assert not target

    transport.clear_collection_backlog()
    callback(_stamped_msg(2))
    assert len(target) == 1

    transport.finish_collection_capture()
    callback(_stamped_msg(3))
    assert not target


def test_ros2_collection_raw_requires_motion_target_action_after_clear(monkeypatch):
    node = _FakeNode()
    runtime = types.SimpleNamespace(
        node=node,
        cv_bridge=object(),
        image_type=object,
        compressed_image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros2, "get_ros2_runtime", lambda node_name: runtime)
    monkeypatch.setattr(ros2, "_make_live_qos", lambda depth=10: object())

    config = load_config(_R1LITE_COLLECTION)
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ros2.Ros2Transport(config, robot)

    transport.clear_collection_backlog()

    assert len(transport._collection_action_qpos_deques["left_arm"]) == 0
    assert len(transport._collection_action_qpos_deques["right_arm"]) == 0

    left = _stamped_msg(2, [0, 1, 2, 3, 4, 5])
    right = _stamped_msg(2, [10, 11, 12, 13, 14, 15])
    transport._collection_qpos_deques["left_arm"].append(left)
    transport._collection_qpos_deques["right_arm"].append(right)

    snapshot = transport.acquire_collection_raw()
    assert snapshot is not None
    batch = snapshot.decode_raw()

    assert "action_qpos:left_arm" not in batch.vectors
    assert "action_qpos:right_arm" not in batch.vectors


def test_raw_snapshot_selects_pinned_causal_images_without_vector_materialization(monkeypatch):
    _, _, _, transport = _build_ros2_transport(monkeypatch, _R1LITE_COLLECTION)
    transport.clear_collection_backlog()
    for name, frames in transport._collection_camera_deques.items():
        transport._camera_is_compressed[name] = True
        for ns in (0, 100_000_000, 200_000_000):
            message = _stamped_msg(10, nanosec=ns)
            message.data = f'{name}:{ns}'.encode()
            frames.append(message)
    for frames in transport._collection_qpos_deques.values():
        frames.append(_stamped_msg(10, [0] * 6))
    snapshot = transport.acquire_collection_raw()
    assert snapshot.start_time == 10.
    assert snapshot.timestamp == 10.2
    # New live data is unrelated to this snapshot's exact captured sources.
    for frames in transport._collection_camera_deques.values():
        message = _stamped_msg(11)
        message.data = b'future live image'
        frames.append(message)
    with monkeypatch.context() as context:
        context.setattr(transport, '_collection_raw_batch_from_msgs',
                        lambda *args: pytest.fail('select must not materialize raw vectors'))
        images = snapshot.select_images(10.15)
    assert len(images) == 3
    for sample in images.values():
        assert sample.timestamp == 10.1
        assert sample.value.encoded.endswith(b':100000000')
        assert sample.value._decoded is None
    # Save workers may materialize a snapshot before a later reference access.
    snapshot.decode_raw()
    again = snapshot.select_images(10.15)
    assert {key: row.timestamp for key, row in again.items()} == dict.fromkeys(images, 10.1)


def test_deferred_frame_pins_exact_pixels_clock_and_state_without_control_decode(monkeypatch):
    from core.app.handlers.space import JointState

    _, config, robot, transport = _build_ros2_transport(monkeypatch, _R1LITE_COLLECTION)
    config.inference_cfg.obs_space = JointState()
    runtime = types.SimpleNamespace(robot=robot)
    calls = []
    original_decode = ros2._decode_compressed_image

    def decode(payload):
        calls.append(threading.get_ident())
        return original_decode(payload)

    monkeypatch.setattr(ros2, '_decode_compressed_image', decode)
    from core.app.handlers import recording
    original_prepare = recording.prepare_compressed_image

    def prepare(*args, **kwargs):
        calls.append(threading.get_ident())
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(recording, 'prepare_compressed_image', prepare)
    image = np.random.default_rng(42).integers(0, 256, (12, 16, 3), np.uint8)
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format='JPEG')
    payload = stream.getvalue()

    def feed():
        messages = []
        for name, frames in transport._camera_deques.items():
            transport._camera_is_compressed[name] = True
            msg = _stamped_msg(10)
            msg.data = payload
            frames.append(msg)
            messages.append(msg)
        for frames in transport._group_state_deques.values():
            frames.append(_stamped_msg(10, list(range(6))))
        for frames in transport._group_gripper_deques.values():
            frames.append(_stamped_msg(10, [100]))
        return messages

    feed()
    eager = transport.get_frame()
    expected = build_policy_observation(eager, 'task', config, runtime)
    calls.clear()
    messages = feed()
    deferred = transport.get_deferred_frame()
    assert calls == []
    assert deferred.timestamp == eager.timestamp == 10.
    np.testing.assert_array_equal(deferred.state_qpos, eager.state_qpos)
    # New/live frames cannot replace the captured images during later materialization.
    for msg in messages:
        msg.data = b'not the captured JPEG'
    observation = dict(images=deferred.images, state=deferred.state_qpos, prompt='task',
                       frame_index=3, capture_time=10., _residual_deferred_images=True)
    result = []
    worker = threading.Thread(target=lambda: result.append(
        _materialize_residual_observation(config, runtime, observation)))
    worker.start()
    worker.join()
    assert len(calls) == 3 and all(tid != threading.get_ident() for tid in calls)
    assert result[0]['frame_index'] == 3 and result[0]['capture_time'] == 10.
    assert '_residual_deferred_images' not in result[0]
    for key, pixels in expected['images'].items():
        np.testing.assert_array_equal(result[0]['images'][key], pixels)
