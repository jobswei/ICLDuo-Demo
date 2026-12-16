"""ICLDuo OpenPI deployment with EVA's R1 Lite ROS2 hardware defaults."""

_base_ = ["defaults.py", "collection.py"]

robot = dict(type="r1_lite")
console = dict(initial_tab="manual")
work_dir = "../work_dirs/client"

policy = dict(
    type="openpi", host="127.0.0.1", port=9000, server="iclduo", backend_options={},
    ssh_forward=dict(target="a100-firefly", remote_port=8000),
)
policy_servers = dict(iclduo=dict(type="openpi", host="127.0.0.1", port=9000))

transport = dict(image_height=360, image_width=640, resize_pad=False, image_layout="hwc")
inference_cfg = dict(publish_rate=15, debug_tasks=["Sort the items."])
inference_strategies = dict(
    _delete_=True,
    sync=dict(type="BaseInferStrategy", args=dict(execute_horizon=36, sync_wait_until_reached=False)),
)

collection = dict(
    storage=dict(log_dir="../work_dirs/client/collection", fps=15),
    schema=dict(min_episode_frames=10),
)
rollout = dict(storage=dict(enabled=False, log_dir="../work_dirs/client/rollouts", fps=15))
operator_control = dict(enabled=True, action_topic="/eva/operator_action")
