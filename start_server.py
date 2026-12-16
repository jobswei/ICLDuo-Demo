"""Start a policy and its dashboard in tmux, then wait for readiness."""
from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

import yaml
from websockets.sync.client import connect

from iclduo.serving.demo import atomic_write, switch_lock
from iclduo.serving.msgpack_numpy import unpackb

ROOT = Path(__file__).resolve().parent


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=1):
            return True
    except OSError:
        return False


def http_json(port: int, route: str) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f'http://127.0.0.1:{port}{route}', timeout=3) as response:
        return json.load(response)


def read_config(path: Path, stage: str) -> dict:
    config = yaml.safe_load(path.read_text())
    if config['model']['stage'] != stage:
        raise ValueError(f'Expected a {stage} configuration: {path}')
    model = config['model']
    for key in ('pretrained_state_dict', 'tokenizer_path', 'dino_checkpoint_path',
                'norm_stats_or_path', 'empty_prompt_embedding_path'):
        if model.get(key) is not None:
            model[key] = str(Path(model[key]).expanduser().resolve())
    model['pretrained_paths'] = [str(Path(p).expanduser().resolve())
                                 for p in model['pretrained_paths']]
    return config


def validate_assets(config: dict) -> None:
    model = config['model']
    for pattern in model['pretrained_paths']:
        if not glob.glob(pattern):
            raise FileNotFoundError(f'Missing model component: {pattern}')
    for key in ('pretrained_state_dict', 'tokenizer_path', 'dino_checkpoint_path',
                'norm_stats_or_path', 'empty_prompt_embedding_path'):
        if model.get(key) and not Path(model[key]).exists():
            raise FileNotFoundError(f'Missing {key}: {model[key]}')


def write_launch(path: Path, module: str, options: list[tuple[str, list[str]]],
                 log: Path, temporary_dir: Path) -> None:
    lines = ['#!/usr/bin/env bash', 'set -euo pipefail', f'cd -- {shlex.quote(str(ROOT))}']
    # tmux may have been started from a different shell or environment.
    for name in ('PATH', 'PYTHONPATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES',
                 'HF_HOME', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_ENDPOINT',
                 'TORCH_HOME', 'OMP_NUM_THREADS'):
        if name in os.environ:
            lines.append(f'export {name}={shlex.quote(os.environ[name])}')
    lines += ['export PYTHONUNBUFFERED=1', 'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"',
             f'export TMPDIR={shlex.quote(str(temporary_dir))}',
             f'printf \'%s\\n\' "$$" > {shlex.quote(str(path.with_suffix(".pid")))}',
             f'exec {shlex.quote(sys.executable)} -m {module} ' + chr(92)]
    for flag, values in options:
        lines.append('  ' + shlex.join([flag, *values]) + ' ' + chr(92))
    lines.append(f'  >> {shlex.quote(str(log))} 2>&1')
    atomic_write(path, '\n'.join(lines) + '\n')
    path.chmod(0o755)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('sort', 'cube', 'draw'), default='sort')
    parser.add_argument('--human-demo', type=Path, help='Optional initial demonstration; otherwise select one in the dashboard')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--brain-device', default='cuda:1')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--dashboard-port', type=int, default=8080)
    parser.add_argument('--camera-keys', nargs=3,
                        default=['cam_high', 'cam_left_wrist', 'cam_right_wrist'])
    parser.add_argument('--brain-config', type=Path)
    parser.add_argument('--act-config', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--media-root', type=Path, default=ROOT / 'work_dirs')
    parser.add_argument('--state-file', type=Path,
                        default=ROOT / 'work_dirs/debug/iclduo_current_server.json')
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--dry-run', action='store_true', help='Show settings without starting or changing services')
    args = parser.parse_args()
    os.chdir(ROOT)
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error('--seed must be between 0 and 4294967295')
    if not all(1 <= port <= 65535 for port in (args.port, args.dashboard_port)):
        parser.error('Ports must be between 1 and 65535')
    if args.port == args.dashboard_port or args.timeout <= 0:
        parser.error('Use two different ports and a positive timeout')
    if len(set(args.camera_keys)) != 3:
        parser.error('Camera names must be unique')
    demo = args.human_demo.expanduser().resolve() if args.human_demo is not None else None
    demo_path = str(demo) if demo is not None else None
    media_root = args.media_root.expanduser().resolve()
    output = (args.output_dir or ROOT / f'work_dirs/policy/iclduo_{args.task}').expanduser().resolve()
    state_file = args.state_file.expanduser().resolve()
    if demo is not None:
        if not demo.is_file():
            parser.error(f'Demonstration does not exist: {demo}')
        if demo.suffix.lower() not in {'.mp4', '.mov', '.webm', '.m4v'}:
            parser.error('Demo must be an MP4, MOV, WebM, or M4V video')
        if not demo.is_relative_to(media_root):
            parser.error('Demo must be inside --media-root')
    if not output.is_relative_to(media_root):
        parser.error('Output directory must be inside --media-root')
    configs = {stage: read_config(getattr(args, f'{stage}_config') or
                                 ROOT / f'configs/{args.task}/{stage}.yaml', stage)
               for stage in ('brain', 'act')}
    if args.dry_run:
        print(json.dumps({'task': args.task, 'human_demo': demo_path, 'policy_port': args.port,
                          'dashboard_port': args.dashboard_port, 'policy_seed': args.seed,
                          'brain_device': args.brain_device, 'device': args.device,
                          'state_file': str(state_file), 'output_dir': str(output),
                          'checkpoints': {k: v['model']['pretrained_state_dict'] for k, v in configs.items()}},
                         indent=2))
        return 0
    if shutil.which('tmux') is None:
        parser.error('tmux is required; install it before starting the services')
    try:
        for config in configs.values():
            validate_assets(config)
    except FileNotFoundError as error:
        parser.error(f'{error}. Run the download commands in README section 2 first.')
    if port_open(args.port):
        parser.error(f'Policy port {args.port} is already in use; stop that service or select --port')
    reuse_dashboard = False
    if port_open(args.dashboard_port):
        try:
            identity = http_json(args.dashboard_port, '/api/identity')
            reuse_dashboard = identity == {'service': 'iclduo-dashboard',
                                           'state_file': str(state_file), 'media_root': str(media_root)}
        except (OSError, ValueError):
            pass
        if not reuse_dashboard:
            parser.error(f'Dashboard port {args.dashboard_port} is in use by another or older service; '
                         'stop it or select --dashboard-port')
    state_file.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run = ROOT / f'work_dirs/debug/iclduo_{args.task}_{stamp}'
    temporary_dir = run / 'tmp'
    temporary_dir.mkdir(parents=True)
    sessions = {'policy': f'iclduo_policy_{args.task}_{stamp}',
                'dashboard': f'iclduo_dashboard_{stamp}'}
    policy_options = [('--brain-config', [str(run / 'brain.yaml')]),
                      ('--act-config', [str(run / 'act.yaml')]),
                      ('--device', [args.device]), ('--brain-device', [args.brain_device]),
                      ('--seed', [str(args.seed)]),
                      ('--output-dir', [str(output)]), ('--camera-keys', args.camera_keys),
                      ('--host', [args.host]), ('--port', [str(args.port)])]
    if demo is not None:
        policy_options.append(('--human-demo', [demo_path]))
    dashboard_options = [('--host', [args.host]), ('--port', [str(args.dashboard_port)]),
                         ('--state-file', [str(state_file)]), ('--media-root', [str(media_root)])]
    for stage, config in configs.items():
        atomic_write(run / f'{stage}.yaml', yaml.safe_dump(config, sort_keys=False))
    write_launch(run / 'launch.sh', 'iclduo.serving.server', policy_options,
                 run / 'server.log', temporary_dir)
    write_launch(run / 'dashboard.sh', 'iclduo.dashboard.server', dashboard_options,
                 run / 'dashboard.log', temporary_dir)
    state = {'status': 'starting', 'running': False, 'listen': f'{args.host}:{args.port}',
             'run_dir': str(run), 'launch_script': str(run / 'launch.sh'),
             'tmux_session': sessions['policy'], 'dashboard_port': args.dashboard_port,
             'brain_checkpoint': configs['brain']['model']['pretrained_state_dict'],
             'act_checkpoint': configs['act']['model']['pretrained_state_dict'],
             'human_demo': demo_path, 'human_demo_configured': demo is not None, 'policy_seed': args.seed,
             'websocket_metadata': {'human_demo': demo_path, 'output_dir': str(output),
                                    'policy_seed': args.seed}}

    def save_state():
        atomic_write(run / 'readiness.json', json.dumps(state, indent=2) + '\n')
        atomic_write(state_file, json.dumps(state, indent=2) + '\n')

    started = []
    try:
        with switch_lock(state_file):
            if state_file.exists():
                previous = json.loads(state_file.read_text())
                old_port = int(previous.get('listen', 'localhost:0').rsplit(':', 1)[1])
                if previous.get('running') and port_open(old_port):
                    raise RuntimeError('The state file already tracks a running policy; stop it first')
                shutil.copy2(state_file, run / 'previous_server_state.json')
            save_state()
            for name, script in [('policy', 'launch.sh'), ('dashboard', 'dashboard.sh')]:
                if name == 'dashboard' and reuse_dashboard:
                    continue
                subprocess.run(['tmux', 'new-session', '-d', '-s', sessions[name],
                                shlex.join(['bash', str(run / script)])], check=True)
                started.append(sessions[name])
        print(f'Loading {args.task} policy. Logs: {run / "server.log"}', flush=True)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            for session in started:
                if subprocess.run(['tmux', 'has-session', '-t', session],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
                    raise RuntimeError(f'{session} exited; inspect logs in {run}')
            try:
                with connect(f'ws://127.0.0.1:{args.port}', compression=None,
                             max_size=None, open_timeout=2) as websocket:
                    metadata = unpackb(websocket.recv(timeout=3))
                if (demo is not None and (not metadata.get('human_demo') or
                        not Path(metadata['human_demo']).samefile(demo))) or metadata['policy_seed'] != args.seed:
                    raise RuntimeError('The policy returned unexpected demo or seed metadata')
                status = http_json(args.dashboard_port, '/api/status')
                if status.get('online') and status.get('port') == args.port:
                    break
            except (OSError, TimeoutError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError(f'Model loading exceeded {args.timeout:g}s; inspect {run}')
        with switch_lock(state_file):
            # Preserve any demo/seed changes already made through the dashboard.
            state = json.loads(state_file.read_text())
            state.update(status='ready', running=True,
                         pid=int((run / 'launch.pid').read_text()))
            if state['human_demo'] == demo_path and state['policy_seed'] == args.seed:
                state['websocket_metadata'] = metadata
            save_state()
        print(f'Ready. Policy: ws://SERVER_IP:{args.port}\n'
              f'Dashboard: http://SERVER_IP:{args.dashboard_port}\n'
              f'tmux policy session: {sessions["policy"]}\nLogs: {run}', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        for session in reversed(started):
            subprocess.run(['tmux', 'kill-session', '-t', session],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with switch_lock(state_file):
            if state_file.exists() and json.loads(state_file.read_text()).get('run_dir') == str(run):
                state.update(status='failed', running=False, error=str(error))
                save_state()
        print(f'Start failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
