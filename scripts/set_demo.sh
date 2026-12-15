#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${ICLDUO_PYTHON:-/home/firefly/miniconda3/envs/iclduo/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  python_bin=python3
fi
exec "$python_bin" "$script_dir/set_demo.py" "$@"
