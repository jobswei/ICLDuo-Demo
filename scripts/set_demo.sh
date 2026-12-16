#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."
exec "${ICLDUO_PYTHON:-python}" -m iclduo.serving.demo "$@"
