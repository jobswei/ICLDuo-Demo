"""Start the EVA R1 Lite console for ICLDuo; hardware motion uses the console controls."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import logging
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def load_ros_environment(setup: Path) -> None:
    """Load ROS's Python and native library paths before importing its extensions."""
    setup = setup.expanduser().resolve()
    if os.environ.get("ICLDUO_CLIENT_ROS_SETUP") == str(setup):
        return
    if not setup.is_file():
        raise FileNotFoundError(f"ROS2 setup script not found: {setup}")
    result = subprocess.run(
        ["bash", "-c", 'source "$1" >/dev/null && env -0', "iclduo-client", str(setup)],
        capture_output=True, check=True,
    )
    environment = dict(os.fsdecode(item).split("=", 1)
                       for item in result.stdout.split(b"\0") if item)
    environment["ICLDUO_CLIENT_ROS_SETUP"] = str(setup)
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
              environment)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("sort", "cube", "draw"), default="sort")
    parser.add_argument("--host", help="Override the configured endpoint with a direct policy connection")
    parser.add_argument("--port", type=int, help="Override the configured policy port")
    parser.add_argument("--web-port", type=int, default=8081)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device-config", type=Path,
                        default=ROOT.parent / "work_dirs/client/hardware_config.yaml")
    parser.add_argument("--ros-setup", type=Path, default=Path("/opt/ros/humble/setup.bash"))
    parser.add_argument("--dds-profile", type=Path,
                        help="FastDDS profile; defaults to the existing environment or ~/.ros/fastdds_r1lite_super_client.xml")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate configuration and print settings without connecting or starting devices")
    args = parser.parse_args()
    if not 1 <= args.web_port <= 65535 or (args.port is not None and not 1 <= args.port <= 65535):
        parser.error("Ports must be between 1 and 65535")

    environment = ROOT / ".venv"
    if Path(sys.prefix).resolve() != environment.resolve():
        python = environment / "bin/python"
        if not python.is_file():
            parser.error("Install the client environment first: uv sync --project client --python 3.10")
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    profile = (args.dds_profile.expanduser().resolve() if args.dds_profile else
               Path(os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE",
                                    str(Path.home() / ".ros/fastdds_r1lite_super_client.xml"))))
    os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(profile)
    os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    os.environ["ROS_LOCALHOST_ONLY"] = "0"
    os.environ["EVA_WORKSTATION_PATH"] = str(args.device_config.expanduser().resolve())
    if not args.dry_run:
        if not profile.is_file():
            parser.error(f"FastDDS profile not found: {profile}; use --dds-profile PATH")
        try:
            load_ros_environment(args.ros_setup)
        except (OSError, subprocess.CalledProcessError) as error:
            parser.error(f"Could not load ROS2: {error}")

    from core.config import load_config
    from core.devices import DeviceWorkspace
    from core.utils.paths import resolve_output_dir
    import robots  # noqa: F401

    config_path = (args.config or ROOT / f"configs/{args.task}.py").expanduser().resolve()
    config = load_config(config_path, workspace=DeviceWorkspace())
    host = args.host or config.policy.host
    port = args.port if args.port is not None else config.policy.port
    ssh_forward = config.policy.get("ssh_forward") if args.host is None else None
    configs = [config]
    if config.eval:
        for checkpoint in config.eval.checkpoints:
            checkpoint.host, checkpoint.port = host, port
            configs.append(checkpoint.config)
    for current in configs:
        current.policy.host, current.policy.port = host, port
        current.policy_servers["iclduo"].host = host
        current.policy_servers["iclduo"].port = port
        if ssh_forward is None:
            current.policy.pop("ssh_forward", None)

    if args.dry_run:
        print(json.dumps({
            "config": str(config_path), "python": sys.executable,
            "robot": config.robot.type, "transport": config.transport.type,
            "policy": f"ws://{host}:{port}", "policy_type": config.policy.type,
            "console": f"http://127.0.0.1:{args.web_port}",
            "ssh_forward": dict(ssh_forward) if ssh_forward else None,
            "camera_keys": list(config.collection.schema.cameras),
            "publish_rate": config.inference_cfg.publish_rate,
            "execute_horizon": config.inference_strategies.sync.args.execute_horizon,
            "output_dir": str(resolve_output_dir(config, str(config_path)).resolve()),
            "device_config": os.environ["EVA_WORKSTATION_PATH"],
            "dds_profile": str(profile), "dds_profile_exists": profile.is_file(),
        }, indent=2))
        return 0

    from core.app.rl import apply_reset_pose_overrides
    from core.app.run import run
    from policy_connection import policy_tunnel

    logging.addLevelName(logging.WARNING, "WARN")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s")
    apply_reset_pose_overrides(config)
    previous_interval = sys.getswitchinterval()
    interval = config.inference_cfg.get("thread_switch_interval_s")
    if interval is not None:
        interval = float(interval)
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("inference_cfg.thread_switch_interval_s must be finite and positive")
        sys.setswitchinterval(interval)
    os.chdir(ROOT)
    connection = (policy_tunnel(local_port=port, target=ssh_forward.target,
                                remote_port=ssh_forward.remote_port)
                  if ssh_forward else nullcontext())
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    try:
        with connection:
            restart = run(config, web_port=args.web_port, config_path=str(config_path),
                          headless=args.headless)
    finally:
        sys.setswitchinterval(previous_interval)
    if restart:
        os.execv(sys.executable, [sys.executable, *sys.argv])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
