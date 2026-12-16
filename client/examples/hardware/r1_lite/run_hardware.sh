#!/usr/bin/env bash
# Run the requested R1 Lite/CAT helpers in this terminal; Ctrl+C stops this launch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"

role=all
if [[ "${START_R1LITE:-1}" == 0 ]]; then
  [[ "${START_CAT:-1}" == 0 ]] && exit 0
  role=teleop
elif [[ "${START_CAT:-1}" == 0 ]]; then
  role=robot
fi

exec "${R1_LITE_PYTHON_BIN:-$PWD/.venv/bin/python}" \
  -m examples.hardware.r1_lite.remote_node \
  --role "$role" \
  --r1lite-host "${R1LITE_HOST:-r1lite@192.168.12.12}" \
  --cat-host "${CAT_HOST:-cat@192.168.12.13}" \
  --cat-ros2-local-ip "${CAT_ROS2_LOCAL_IP:-192.168.12.13}" \
  --r1lite-discovery-server-ip "${R1LITE_DISCOVERY_SERVER_IP:-192.168.12.12}" \
  "$@"
