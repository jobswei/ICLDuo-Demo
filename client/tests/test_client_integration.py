"""ICLDuo presets and native EVA wire compatibility, without ROS or robot motion."""

from __future__ import annotations

import importlib.util
import json
import multiprocessing
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import pytest

from policy_client.openpi import OpenPiPolicyClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
@pytest.mark.parametrize("task", ["sort", "cube", "draw"])
def test_task_dry_run_has_matching_server_contract(task, tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "start_client.py"), "--task", task,
         "--host", "192.0.2.10", "--port", "9100", "--device-config",
         str(tmp_path / "hardware.yaml"), "--dry-run"],
        capture_output=True, text=True, check=True, timeout=30,
    )
    config = json.loads(result.stdout)
    assert config["policy"] == "ws://192.0.2.10:9100"
    assert config["ssh_forward"] is None
    assert config["policy_type"] == "openpi"
    assert config["robot"] == "r1_lite"
    assert config["transport"] == "ros2"
    assert config["camera_keys"] == ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    assert config["publish_rate"] == 15
    assert config["execute_horizon"] == 36
    assert config["output_dir"] == str(ROOT.parent / "work_dirs/client/evaluation" / task)
    assert not (tmp_path / "hardware.yaml").exists()


class FakePolicy:
    """Validate the exact observations reaching ICLDuo's existing policy server."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def infer(self, observation):
        assert set(observation["images"]) == {"cam_high", "cam_left_wrist", "cam_right_wrist"}
        assert observation["images"]["cam_high"].shape == (8, 10, 3)
        assert observation["images"]["cam_high"].dtype == np.uint8
        assert observation["state"].shape == (14,)
        assert "prev_action" not in observation and "rtc_params" not in observation
        return {"actions": np.full((36, 14), self.resets, dtype=np.float32)}


def run_server(port):
    # The server's protocol layer has no model dependencies. Exercise it from
    # this checkout against EVA's separately pinned WebSocket/MessagePack stack.
    sys.path.insert(0, str(ROOT.parent))
    from iclduo.serving.websocket import WebsocketPolicyServer

    WebsocketPolicyServer(FakePolicy(), "127.0.0.1", port,
                          {"action_dim": 14, "chunk_size": 36,
                           "supports_rtc": False, "supports_reset": True}).serve_forever()


@pytest.mark.integration
def test_eva_client_infers_and_resets_against_iclduo_wire():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    process = multiprocessing.get_context("spawn").Process(target=run_server, args=(port,))
    process.start()
    client = None
    try:
        client = OpenPiPolicyClient("127.0.0.1", port, max_retries=20)
        assert client.metadata["chunk_size"] == 36
        observation = {
            "images": {key: np.zeros((8, 10, 3), dtype=np.uint8)
                       for key in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
            "state": np.arange(14, dtype=np.float32), "prompt": "Sort the items.",
        }
        first = client.infer(observation)["actions"]
        assert first.shape == (36, 14) and first.dtype == np.float32
        np.testing.assert_array_equal(first, np.zeros((36, 14)))
        client.reset()
        np.testing.assert_array_equal(client.infer(observation)["actions"], np.ones((36, 14)))
        client.close()
        client = None
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        with connect(f"ws://127.0.0.1:{port}", compression=None, max_size=None) as connection:
            connection.recv()
            connection.send(msgpack_numpy.Packer().pack({"kind": "shutdown"}))
            assert msgpack_numpy.unpackb(connection.recv())["status"] == "shutting_down"
        process.join(timeout=5)
        assert process.exitcode == 0
    finally:
        if client is not None:
            client.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


@pytest.mark.unit
def test_ros_bootstrap_loads_setup_before_restarting_same_environment(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("start_iclduo_client", ROOT / "start_client.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    setup = tmp_path / "setup.bash"
    setup.write_text("export ICLDUO_ROS_BOOTSTRAP_TEST=loaded\n")
    monkeypatch.delenv("ICLDUO_CLIENT_ROS_SETUP", raising=False)
    calls = []
    monkeypatch.setattr(launcher.os, "execve", lambda *args: calls.append(args))
    launcher.load_ros_environment(setup)
    executable, command, environment = calls[0]
    assert executable == sys.executable and command[0] == sys.executable
    assert environment["ICLDUO_ROS_BOOTSTRAP_TEST"] == "loaded"
    assert environment["ICLDUO_CLIENT_ROS_SETUP"] == str(setup)


@pytest.mark.unit
def test_normal_entry_propagates_endpoint_and_opens_manual_workspace(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("start_iclduo_client", ROOT / "start_client.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    from core.app import rl, run

    calls = []
    profile = tmp_path / "fastdds.xml"
    profile.touch()
    monkeypatch.chdir(ROOT.parent)
    monkeypatch.setattr(sys, "argv", ["start_client.py", "--host", "192.0.2.10", "--port",
                                      "9100", "--web-port", "18081", "--dds-profile", str(profile),
                                      "--device-config", str(tmp_path / "hardware.yaml")])
    monkeypatch.setattr(launcher, "load_ros_environment", lambda setup: None)
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)
    monkeypatch.setattr(rl, "apply_reset_pose_overrides", lambda config: None)
    monkeypatch.setattr(run, "run", lambda config, **kwargs: calls.append((config, kwargs)))
    assert launcher.main() == 0
    config, options = calls[0]
    assert config.console.initial_tab == "manual"
    assert config.policy.host == "192.0.2.10" and config.policy.port == 9100
    assert config.eval.checkpoints[0].config.policy.host == "192.0.2.10"
    assert config.eval.checkpoints[0].config.policy.port == 9100
    assert config.policy_servers.iclduo.port == 9100
    assert "ssh_forward" not in config.policy
    assert options["web_port"] == 18081


@pytest.mark.integration
def test_default_command_resolves_the_existing_iclduo_deployment():
    result = subprocess.run(
        [sys.executable, str(ROOT / "start_client.py"), "--dry-run"],
        capture_output=True, text=True, check=True, timeout=30,
    )
    config = json.loads(result.stdout)
    assert config["policy"] == "ws://127.0.0.1:9000"
    assert config["ssh_forward"] == {"target": "a100-firefly", "remote_port": 8000}


@pytest.mark.unit
def test_no_argument_launch_manages_the_configured_forward(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import policy_connection
    from core.app import rl, run

    spec = importlib.util.spec_from_file_location("start_iclduo_client", ROOT / "start_client.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    profile = tmp_path / "fastdds.xml"
    profile.touch()
    monkeypatch.chdir(ROOT.parent)
    monkeypatch.setenv("FASTRTPS_DEFAULT_PROFILES_FILE", str(profile))
    monkeypatch.setattr(sys, "argv", ["start_client.py"])
    monkeypatch.setattr(launcher, "load_ros_environment", lambda setup: None)
    monkeypatch.setattr(launcher.signal, "signal", lambda *args: None)
    monkeypatch.setattr(rl, "apply_reset_pose_overrides", lambda config: None)
    events = []

    @contextmanager
    def tunnel(**options):
        events.append(options)
        yield
        events.append("closed")

    monkeypatch.setattr(policy_connection, "policy_tunnel", tunnel)
    monkeypatch.setattr(run, "run", lambda config, **kwargs: events.append("console"))
    assert launcher.main() == 0
    assert events == [{"local_port": 9000, "target": "a100-firefly", "remote_port": 8000},
                      "console", "closed"]
