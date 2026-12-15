#!/usr/bin/env python3
"""Switch the active local server's demonstration and persist its launch config."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iclduo.policy.demo import switch_demo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path, help='Server-side demonstration video')
    parser.add_argument('--state-file', type=Path,
                        default=ROOT / 'work_dirs/debug/iclduo_current_server.json')
    args = parser.parse_args()
    try:
        switch_demo(args.video, args.state_file)
    except Exception as error:
        print(f'切换失败：{error}', file=sys.stderr)
        return 1
    print(f'Demo 已切换：{args.video.expanduser().absolute()}\n启动配置已保存。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
