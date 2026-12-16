#!/usr/bin/env python3
"""Start and supervise the remote R1 Lite / CAT stacks for the DEVICE tab.

The R1 Lite robot stack and the CAT GELLO teleop stack run on remote hosts,
not on the EVA workstation. This wrapper gives the local device service a
process it can start, monitor and stop: it launches the remote tmux sessions
(the same commands ``run_hardware.sh`` uses), then stays alive until the
session disappears. On SIGINT it asks the remote host to shut its stack down
and exits, so Stop keeps working through the normal device service flow.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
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


def _start_remote_tmux(host: str, session: str, command: str, *, restart: bool = False) -> None:
    quoted = command.replace("'", "'\"'\"'")
    prelude = ""
    if restart:
        # Stale sessions (dead gello, old operator script) must not be adopted;
        # the teleop stack is cheap to relaunch, so always rebuild it.
        prelude = f"\ntmux kill-session -t '{session}' 2>/dev/null || true"
    _ssh(
        host,
        "bash -s -- <<'EVA_REMOTE'"
        f"{prelude}"
        f"\nif tmux has-session -t '{session}' 2>/dev/null; then"
        "\n  echo '[r1lite-remote] session already running'"
        "\nelse"
        "\n  tmux new-session -d -s"
        f" '{session}' '{quoted}'"
        "\n  echo '[r1lite-remote] started session'"
        "\nfi\nEVA_REMOTE",
    )


def _session_alive(host: str, session: str) -> bool:
    return (
        subprocess.run(
            ["ssh", *SSH_OPTIONS, host, f"tmux has-session -t '{session}'"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def _fire_and_forget(host: str, command: str) -> None:
    """Ask the remote host to run the kill script; do not wait for it."""
    subprocess.Popen(
        ["ssh", *SSH_OPTIONS, host, command],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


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


def robot_bootstrap_script(args: argparse.Namespace) -> str:
    source = args.r1lite_body_session_source
    remote = args.r1lite_body_session_remote
    start_dir = "/home/r1lite/galaxea/install/startup_config/share/startup_config/script/boot"
    yamls = "hdas.yaml mobiman.yaml ros2_discovery.yaml system.yaml tools.yaml"
    return f"""#!/usr/bin/env bash
set -euo pipefail

R1LITE_BODY_SESSION_SOURCE="{source}"
R1LITE_BODY_SESSION_REMOTE="{remote}"
R1LITE_START_DIR="{start_dir}"

rm -rf "${{R1LITE_BODY_SESSION_REMOTE}}"
mkdir -p "${{R1LITE_BODY_SESSION_REMOTE}}"

for yaml in {yamls}; do
  cp "${{R1LITE_BODY_SESSION_SOURCE}}/${{yaml}}" "${{R1LITE_BODY_SESSION_REMOTE}}/${{yaml}}"
done

export START_DIR="${{R1LITE_START_DIR}}"

for yaml in {yamls}; do
  tmuxp load "${{R1LITE_BODY_SESSION_REMOTE}}/${{yaml}}" -d
done

printf '[r1lite-remote] started body sessions without vendor tabletop teleop\\n'
while true; do
  sleep 3600
done
"""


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
    operator_line = ""
    wait_pids = '"${gello_pid}"'
    if args.cat_operator_button:
        operator_line = (
            f'python3 "{args.cat_operator_button_remote}"'
            f' --topic "{args.eva_operator_action_topic}" --hold-ms {args.hold_ms} &\n'
            'button_pid="$!"\n'
        )
        wait_pids = '"${joycon_pid}" "${gello_pid}" "${button_pid}"'
    return f"""#!/usr/bin/env bash
set -euo pipefail

CAT_FASTRTPS_PROFILE="{args.cat_fastrtps_profile}"
CAT_GELLO_CMD="{args.cat_gello_cmd}"
CAT_JOYCON_CMD="{args.cat_joycon_cmd}"
CAT_OPERATOR_BUTTON_PATH="{args.cat_operator_button_remote}"

export FASTRTPS_DEFAULT_PROFILES_FILE="${{CAT_FASTRTPS_PROFILE}}"

bash -lc "${{CAT_JOYCON_CMD}}" &
joycon_pid="$!"

bash -lc "${{CAT_GELLO_CMD}} --ros-args -r /tabletop/hdas/feedback_arm_left:=/eva/hil/input_joint_state_arm_left -r /tabletop/hdas/feedback_arm_right:=/eva/hil/input_joint_state_arm_right" &
gello_pid="$!"

{operator_line}wait -n {wait_pids}
"""


def start_robot(args: argparse.Namespace) -> None:
    _write_remote_script(
        args.r1lite_host,
        args.r1lite_body_bootstrap_remote,
        robot_bootstrap_script(args),
        "755",
    )
    command = (
        f"R1LITE_BODY_SESSION_SOURCE='{args.r1lite_body_session_source}' "
        f"R1LITE_BODY_SESSION_REMOTE='{args.r1lite_body_session_remote}' "
        f"{args.r1lite_body_bootstrap_remote}"
    )
    _start_remote_tmux(args.r1lite_host, args.r1lite_session, command)
    print(
        f"[r1lite-remote] robot stack requested on {args.r1lite_host}:{args.r1lite_session}",
        flush=True,
    )


def start_teleop(args: argparse.Namespace) -> None:
    _scp(
        args.cat_host,
        Path(__file__).resolve().parent / "cat_operator_button.py",
        args.cat_operator_button_remote,
    )
    _ssh(args.cat_host, f"chmod 755 '{args.cat_operator_button_remote}'")
    _write_remote_script(args.cat_host, args.cat_fastrtps_profile, cat_fastdds_profile(args), "644")
    _write_remote_script(args.cat_host, args.cat_hil_teleop_remote, cat_teleop_script(args), "755")
    command = (
        f"{args.cat_setup_cmd}; CAT_FASTRTPS_PROFILE='{args.cat_fastrtps_profile}' "
        f"CAT_OPERATOR_BUTTON_PATH='{args.cat_operator_button_remote}' "
        f"EVA_OPERATOR_ACTION_TOPIC='{args.eva_operator_action_topic}' "
        f"CAT_GELLO_CMD='{args.cat_gello_cmd}' CAT_JOYCON_CMD='{args.cat_joycon_cmd}' "
        f"CAT_OPERATOR_BUTTON='{int(args.cat_operator_button)}' "
        f"'{args.cat_hil_teleop_remote}'"
    )
    _start_remote_tmux(args.cat_host, args.cat_session, command, restart=True)
    print(
        f"[r1lite-remote] CAT teleop requested on {args.cat_host}:{args.cat_session}",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("robot", "teleop"), required=True)
    parser.add_argument("--r1lite-host", default="r1lite@192.168.12.12")
    parser.add_argument("--cat-host", default="cat@192.168.12.13")
    parser.add_argument("--r1lite-session", default="eva_r1lite_robot")
    parser.add_argument("--cat-session", default="eva_r1lite_teleop")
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
    parser.add_argument("--r1lite-body-session-remote", default="/tmp/eva_r1lite_body_no_teleop.d")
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
    parser.add_argument("--ssh-failure-limit", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    host = args.r1lite_host if args.role == "robot" else args.cat_host
    session = args.r1lite_session if args.role == "robot" else args.cat_session
    kill_cmd = args.r1lite_kill_cmd if args.role == "robot" else args.cat_kill_cmd
    if args.role == "robot":
        start_robot(args)
    else:
        start_teleop(args)

    stopping = False

    def request_stop(signum: int, _frame: object) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        print(f"[r1lite-remote] stop requested (signal {signum}); killing remote stack", flush=True)
        _fire_and_forget(host, kill_cmd)
        raise SystemExit(0)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    failures = 0
    while True:
        time.sleep(max(1.0, args.poll_interval))
        if not _session_alive(host, session):
            failures += 1
            if failures >= max(1, args.ssh_failure_limit):
                print(
                    f"[r1lite-remote] remote session {session} on {host} is gone; exiting",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(1)
        else:
            failures = 0


if __name__ == "__main__":
    main()
