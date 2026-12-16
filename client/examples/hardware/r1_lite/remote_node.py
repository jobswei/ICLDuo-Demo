#!/usr/bin/env python3
"""Run explicitly requested R1 Lite/CAT stacks through foreground SSH processes.

ICLDuo integration: expand the vendor YAML commands directly, preserving their
startup delays. No terminal multiplexer or detached remote session is created.
"""

from __future__ import annotations

import argparse
import signal
import shlex
import subprocess
import time

import yaml
from pathlib import Path

DISCOVERY_GUID_PREFIX = "44.53.00.5f.45.50.52.4f.53.49.4d.41"

SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]


def _ssh(host: str, command: str, *, check: bool = True, capture: bool = False) -> str:
    result = subprocess.run(
        ["ssh", *SSH_OPTIONS, host, command],
        capture_output=capture,
        text=True,
        check=False,
    )
    if check and result.returncode:
        raise RuntimeError(f"ssh {host} failed: {command}\n{result.stderr.strip()}")
    return result.stdout if capture else ""


def _scp(host: str, local_path: Path, remote_path: str) -> None:
    result = subprocess.run(
        ["scp", "-q", *SSH_OPTIONS, str(local_path), f"{host}:{remote_path}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"scp to {host} failed: {result.stderr.strip()}")


def _start_remote(host: str, command: str) -> subprocess.Popen:
    return subprocess.Popen(
        ["ssh", *SSH_OPTIONS, "-tt", host, "exec bash -lc " + shlex.quote(command)],
        start_new_session=True,
    )


def supervise_script(jobs: list[tuple[str, list[str]]], environment: dict[str, str]) -> str:
    """Keep parallel SDK commands attached to this script and stop its own groups."""
    lines = [
        "#!/usr/bin/env bash",
        "set -eo pipefail",
        "pids=()",
        r"""
cleanup() {
  trap - EXIT INT TERM HUP
  for pid in "${pids[@]}"; do
    kill -TERM -- "-${pid}" 2>/dev/null || true
  done
  wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
""",
    ]
    for key, value in environment.items():
        lines.append(f"export {key}={shlex.quote(value)}")
    for directory, commands in jobs:
        command = "set -e\n" + (f"cd -- {shlex.quote(directory)}\n" if directory else "")
        command += "\n".join(commands)
        lines += [f"setsid bash -lc {shlex.quote(command)} &", 'pids+=("$!")']
    lines.append(r"""
while (( ${#pids[@]} )); do
  active=()
  for pid in "${pids[@]}"; do
    if kill -0 -- "-${pid}" 2>/dev/null; then
      active+=("${pid}")
    elif wait "${pid}"; then
      :
    else
      exit "$?"
    fi
  done
  pids=("${active[@]}")
  if (( ${#pids[@]} )); then sleep 0.2; fi
done
""")
    return "\n".join(lines)


def _write_remote_script(host: str, remote_path: str, content: str, mode: str) -> None:
    result = subprocess.run(
        ["ssh", *SSH_OPTIONS, host, f"cat > '{remote_path}'"],
        input=content,
        text=True,
        check=False,
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f"could not write {remote_path} on {host}: {result.stderr.strip()}")
    _ssh(host, f"chmod {mode} '{remote_path}'")


def robot_bootstrap_script(sessions: list[dict]) -> str:
    start_dir = "/home/r1lite/galaxea/install/startup_config/share/startup_config/script/boot"
    jobs = []
    for session in sessions:
        for window in session["windows"]:
            directory = window.get("start_directory", session.get("start_directory", start_dir))
            for pane in window["panes"]:
                pane = {"shell_command": pane} if isinstance(pane, str) else pane
                pane_dir = pane.get("start_directory", directory)
                pane_dir = pane_dir.replace("${START_DIR}", start_dir).replace(
                    "$START_DIR", start_dir
                )
                commands = []
                for before in (session, window, pane):
                    value = before.get("shell_command_before", [])
                    commands.extend([value] if isinstance(value, str) else value)
                value = pane["shell_command"]
                commands.extend([value] if isinstance(value, str) else value)
                jobs.append((pane_dir, commands))
    return supervise_script(jobs, {"START_DIR": start_dir})


def cat_fastdds_profile(args: argparse.Namespace) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<dds>
  <profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
    <transport_descriptors>
      <transport_descriptor>
        <transport_id>udp_transport</transport_id>
        <type>UDPv4</type>
        <interfaceWhiteList>
          <address>{args.cat_ros2_local_ip}</address>
        </interfaceWhiteList>
      </transport_descriptor>
    </transport_descriptors>
    <participant profile_name="super_client_profile" is_default_profile="true">
      <rtps>
        <userTransports>
          <transport_id>udp_transport</transport_id>
        </userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>
        <builtin>
          <discovery_config>
            <discoveryProtocol>SUPER_CLIENT</discoveryProtocol>
            <discoveryServersList>
              <RemoteServer prefix="{DISCOVERY_GUID_PREFIX}">
                <metatrafficUnicastLocatorList>
                  <locator>
                    <udpv4>
                      <address>{args.r1lite_discovery_server_ip}</address>
                      <port>{args.r1lite_discovery_server_port}</port>
                    </udpv4>
                  </locator>
                </metatrafficUnicastLocatorList>
              </RemoteServer>
            </discoveryServersList>
          </discovery_config>
        </builtin>
      </rtps>
    </participant>
  </profiles>
</dds>
"""


def cat_teleop_script(args: argparse.Namespace) -> str:
    jobs = [
        ("", [args.cat_joycon_cmd]),
        (
            "",
            [
                args.cat_gello_cmd
                + " --ros-args -r /tabletop/hdas/feedback_arm_left:=/eva/hil/input_joint_state_arm_left -r /tabletop/hdas/feedback_arm_right:=/eva/hil/input_joint_state_arm_right"
            ],
        ),
    ]
    if args.cat_operator_button:
        jobs.append(
            (
                "",
                [
                    f"python3 {shlex.quote(args.cat_operator_button_remote)} --topic {shlex.quote(args.eva_operator_action_topic)} --hold-ms {args.hold_ms}"
                ],
            )
        )
    return supervise_script(jobs, {"FASTRTPS_DEFAULT_PROFILES_FILE": args.cat_fastrtps_profile})


def start_robot(args: argparse.Namespace) -> subprocess.Popen:
    sessions = [
        yaml.safe_load(
            _ssh(
                args.r1lite_host,
                "cat -- " + shlex.quote(str(Path(args.r1lite_body_session_source) / name)),
                capture=True,
            )
        )
        for name in (
            "hdas.yaml",
            "mobiman.yaml",
            "ros2_discovery.yaml",
            "system.yaml",
            "tools.yaml",
        )
    ]
    _write_remote_script(
        args.r1lite_host,
        args.r1lite_body_bootstrap_remote,
        robot_bootstrap_script(sessions),
        "755",
    )
    print(f"[r1lite-remote] starting robot stack on {args.r1lite_host}", flush=True)
    return _start_remote(args.r1lite_host, "exec " + shlex.quote(args.r1lite_body_bootstrap_remote))


def start_teleop(args: argparse.Namespace) -> subprocess.Popen:
    _scp(
        args.cat_host,
        Path(__file__).resolve().parent / "cat_operator_button.py",
        args.cat_operator_button_remote,
    )
    _ssh(args.cat_host, f"chmod 755 '{args.cat_operator_button_remote}'")
    _write_remote_script(args.cat_host, args.cat_fastrtps_profile, cat_fastdds_profile(args), "644")
    _write_remote_script(args.cat_host, args.cat_hil_teleop_remote, cat_teleop_script(args), "755")
    command = f"{args.cat_setup_cmd}; exec bash {shlex.quote(args.cat_hil_teleop_remote)}"
    print(f"[r1lite-remote] starting CAT teleop on {args.cat_host}", flush=True)
    return _start_remote(args.cat_host, command)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("robot", "teleop", "all"), required=True)
    parser.add_argument("--r1lite-host", default="r1lite@192.168.12.12")
    parser.add_argument("--cat-host", default="cat@192.168.12.13")
    parser.add_argument("--r1lite-kill-cmd", default="bash ~/workspace/robot/kill_robot.sh")
    parser.add_argument("--cat-kill-cmd", default="bash ~/kill_tele.sh")
    parser.add_argument(
        "--r1lite-body-bootstrap-remote", default="/tmp/eva_r1lite_body_no_teleop_bootstrap"
    )
    parser.add_argument(
        "--r1lite-body-session-source",
        default=(
            "/home/r1lite/galaxea/install/startup_config/share/startup_config/"
            "sessions.d/ATCStandard/R1LITEBody.d"
        ),
    )
    parser.add_argument(
        "--cat-setup-cmd",
        default="source /opt/ros/humble/setup.bash && source /home/cat/galaxea/install/setup.bash",
    )
    parser.add_argument(
        "--cat-gello-cmd",
        default="python3 /home/cat/galaxea/install/mobiman/lib/DynamixelTeleop/GelloTeleop/gello_teleop.py",
    )
    parser.add_argument(
        "--cat-joycon-cmd", default="ros2 launch joycon_evdev_publisher joy_evdev_launch.py"
    )
    parser.add_argument("--cat-fastrtps-profile", default="/tmp/eva_cat_fastdds_super_client.xml")
    parser.add_argument("--cat-hil-teleop-remote", default="/tmp/eva_cat_hil_teleop_bootstrap")
    parser.add_argument("--cat-ros2-local-ip", default="192.168.12.13")
    parser.add_argument("--r1lite-discovery-server-ip", default="192.168.12.12")
    parser.add_argument("--r1lite-discovery-server-port", default="11811")
    parser.add_argument("--cat-operator-button", action="store_true", default=True)
    parser.add_argument(
        "--no-cat-operator-button", dest="cat_operator_button", action="store_false"
    )
    parser.add_argument("--cat-operator-button-remote", default="/tmp/eva_cat_operator_button.py")
    parser.add_argument("--eva-operator-action-topic", default="/eva/operator_action")
    parser.add_argument("--hold-ms", type=int, default=600)
    parser.add_argument("--obs-endpoint", default="tcp://127.0.0.1:5555")
    parser.add_argument("--action-endpoint", default="tcp://127.0.0.1:5556")
    parser.add_argument("--startup-timeout-s", type=float, default=180.0)
    parser.add_argument("--poll-interval", type=float, default=10.0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    processes = []
    stopping = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try:
        if args.role in {"robot", "all"}:
            processes.append((start_robot(args), args.r1lite_host, args.r1lite_kill_cmd))
        if args.role in {"teleop", "all"}:
            processes.append((start_teleop(args), args.cat_host, args.cat_kill_cmd))
        while True:
            for process, host, _kill_cmd in processes:
                code = process.poll()
                if code is not None:
                    raise SystemExit(f"Remote foreground process on {host} exited with code {code}")
            time.sleep(max(0.1, args.poll_interval))
    except KeyboardInterrupt:
        print("[r1lite-remote] stopping owned remote processes", flush=True)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for process, host, kill_cmd in processes:
            if stopping:
                # Retain the vendor shutdown commands for explicit DEVICE Stop/Ctrl+C.
                _ssh(host, kill_cmd, check=False)
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
