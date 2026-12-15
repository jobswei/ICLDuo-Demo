#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."
python_bin="${ICLDUO_PYTHON:-/home/firefly/miniconda3/envs/iclduo/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  python_bin=python3
fi
exec "$python_bin" -m iclduo.dashboard.server "$@"
