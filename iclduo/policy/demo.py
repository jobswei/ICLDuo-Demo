"""Switch demonstrations through the running policy and persist deployment state."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shlex
import tempfile

from websockets.sync.client import connect

from .msgpack_numpy import Packer, unpackb


def atomic_write(path: Path, text: str) -> None:
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(text)
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def switch_lock(state_file: Path):
    with (state_file.parent / '.demo_switch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def switch_demo(demo: Path, state_file: Path) -> dict:
    demo = demo.expanduser().absolute()
    if not demo.is_file():
        raise FileNotFoundError(f'视频不存在：{demo}')
    with switch_lock(state_file):
        state = json.loads(state_file.read_text())
        run_dir = Path(state['run_dir'])
        launch = Path(state['launch_script'])
        lines = launch.read_text().splitlines(keepends=True)
        matches = [i for i, line in enumerate(lines)
                   if line.strip().startswith('--human-demo ')]
        if len(matches) != 1:
            raise ValueError(f'启动配置中需要唯一的 --human-demo：{launch}')
        index = matches[0]
        line = lines[index]
        indent = line[:len(line) - len(line.lstrip())]
        continuation = ' ' + chr(92) if line.rstrip().endswith(chr(92)) else ''
        lines[index] = f'{indent}--human-demo {shlex.quote(str(demo))}{continuation}\n'
        readiness_path = run_dir / 'readiness.json'
        readiness = json.loads(readiness_path.read_text())
        port = int(state['listen'].rsplit(':', 1)[1])
        with connect(f'ws://127.0.0.1:{port}', compression=None, max_size=None,
                     open_timeout=10) as websocket:
            unpackb(websocket.recv(timeout=30))
            websocket.send(Packer().pack({
                'kind': 'set_human_demo', 'payload': {'human_demo': str(demo)},
            }))
            response = unpackb(websocket.recv(timeout=120))
        if response.get('status') != 'human_demo_updated':
            raise RuntimeError(response.get('error', str(response)))
        metadata = response['metadata']
        if not Path(metadata['human_demo']).samefile(demo):
            raise RuntimeError(f'服务返回了不同的 demo：{metadata["human_demo"]}')
        try:
            atomic_write(launch, ''.join(lines))
            atomic_write(run_dir / 'human_demo.json', json.dumps({
                'path': str(demo), 'response': response,
            }, indent=2) + '\n')
            for path, data in [(state_file, state), (readiness_path, readiness)]:
                data.update({'human_demo': str(demo), 'websocket_metadata': metadata,
                             'human_demo_configured': True})
                atomic_write(path, json.dumps(data, indent=2) + '\n')
        except OSError as error:
            raise RuntimeError(f'服务已切换，但启动配置保存失败：{error}') from error
    return metadata
