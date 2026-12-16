"""Run a policy and its dashboard in this terminal until interrupted."""
from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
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


def write_launch(path: Path, options: list[tuple[str, list[str]]]) -> None:
    lines = ['#!/usr/bin/env bash', 'set -euo pipefail', f'cd -- {shlex.quote(str(ROOT))}']
    # Preserve the interpreter and environment used for this launch.
    for name in ('PATH', 'PYTHONPATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES',
                 'HF_HOME', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_ENDPOINT',
                 'TORCH_HOME', 'OMP_NUM_THREADS'):
        if name in os.environ:
            lines.append(f'export {name}={shlex.quote(os.environ[name])}')
    lines.append(f'exec {shlex.quote(sys.executable)} {shlex.quote(str(ROOT / "start_server.py"))} ' + chr(92))
    for index, (flag, values) in enumerate(options):
        continuation = ' ' + chr(92) if index + 1 < len(options) else ''
        lines.append('  ' + shlex.join([flag, *values]) + continuation)
    atomic_write(path, '\n'.join(lines) + '\n')
    path.chmod(0o755)


def start_service(module: str, options: list[tuple[str, list[str]]], log: Path,
                  temporary_dir: Path) -> tuple[subprocess.Popen, threading.Thread]:
    command = [sys.executable, '-u', '-m', module]
    for flag, values in options:
        command.extend([flag, *values])
    env = dict(os.environ, PYTHONUNBUFFERED='1', TMPDIR=str(temporary_dir))
    env.setdefault('OMP_NUM_THREADS', '8')
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, bufsize=0)

    def tee_output():
        with process.stdout, log.open('ab') as stream:
            while chunk := process.stdout.read(65536):
                stream.write(chunk)
                stream.flush()
                try:
                    if hasattr(sys.stdout, 'buffer'):
                        sys.stdout.buffer.write(chunk)
                        sys.stdout.buffer.flush()
                    else:
                        sys.stdout.write(chunk.decode(errors='replace'))
                        sys.stdout.flush()
                except BrokenPipeError:
                    pass

    thread = threading.Thread(target=tee_output, daemon=True)
    thread.start()
    return process, thread


def stop_services(services: dict[str, tuple[subprocess.Popen, threading.Thread]]) -> None:
    for process, _thread in services.values():
        if process.poll() is None:
            process.terminate()
    for process, thread in services.values():
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        thread.join(timeout=2)


def interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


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
    launch_options = [('--task', [args.task]), *policy_options, ('--dashboard-port', [str(args.dashboard_port)]),
                      ('--media-root', [str(media_root)]), ('--state-file', [str(state_file)]),
                      ('--timeout', [str(args.timeout)])]
    write_launch(run / 'launch.sh', launch_options)
    state = {'status': 'starting', 'running': False, 'listen': f'{args.host}:{args.port}',
             'run_dir': str(run), 'launch_script': str(run / 'launch.sh'),
             'launcher_pid': os.getpid(), 'dashboard_port': args.dashboard_port,
             'brain_checkpoint': configs['brain']['model']['pretrained_state_dict'],
             'act_checkpoint': configs['act']['model']['pretrained_state_dict'],
             'human_demo': demo_path, 'human_demo_configured': demo is not None, 'policy_seed': args.seed,
             'websocket_metadata': {'human_demo': demo_path, 'output_dir': str(output),
                                    'policy_seed': args.seed}}

    def save_state():
        atomic_write(run / 'readiness.json', json.dumps(state, indent=2) + '\n')
        atomic_write(state_file, json.dumps(state, indent=2) + '\n')

    services = {}
    previous_sigterm = signal.signal(signal.SIGTERM, interrupt)
    interrupted = False
    exit_code = 1
    try:
        with switch_lock(state_file):
            if state_file.exists():
                previous = json.loads(state_file.read_text())
                old_port = int(previous.get('listen', 'localhost:0').rsplit(':', 1)[1])
                if previous.get('running') and port_open(old_port):
                    raise RuntimeError('The state file already tracks a running policy; stop it first')
                shutil.copy2(state_file, run / 'previous_server_state.json')
            save_state()
            for name, module, options in [('policy', 'iclduo.serving.server', policy_options),
                                           ('dashboard', 'iclduo.dashboard.server', dashboard_options)]:
                if name == 'dashboard' and reuse_dashboard:
                    continue
                services[name] = start_service(module, options, run / f'{"server" if name == "policy" else name}.log', temporary_dir)
            state['pid'] = services['policy'][0].pid
            save_state()
        print(f'Loading {args.task} policy. Logs: {run / "server.log"}', flush=True)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            for name, (process, _thread) in services.items():
                if process.poll() is not None:
                    raise RuntimeError(f'{name} exited with code {process.returncode}; inspect logs in {run}')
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
            state.update(status='ready', running=True)
            if state['human_demo'] == demo_path and state['policy_seed'] == args.seed:
                state['websocket_metadata'] = metadata
            save_state()
        address = '127.0.0.1' if args.host == '0.0.0.0' else args.host
        print(f'Ready. Policy: ws://{address}:{args.port}\n'
              f'Dashboard: http://{address}:{args.dashboard_port}\n'
              f'Logs: {run}\nPress Ctrl+C to stop.', flush=True)
        while True:
            for name, (process, _thread) in services.items():
                code = process.poll()
                if code is not None:
                    if name == 'policy' and code == 0:
                        exit_code = 0
                        return exit_code
                    raise RuntimeError(f'{name} exited with code {code}; inspect logs in {run}')
            time.sleep(0.2)
    except KeyboardInterrupt:
        interrupted = True
        exit_code = 0
        print('\nStopping policy and dashboard...', flush=True)
        return exit_code
    except Exception as error:
        state['error'] = str(error)
        print(f'Start failed: {error}', file=sys.stderr)
        return 1
    finally:
        # Ignore repeated interrupts while reaping only children owned by this launch.
        previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop_services(services)
        with switch_lock(state_file):
            if state_file.exists() and json.loads(state_file.read_text()).get('run_dir') == str(run):
                state = json.loads(state_file.read_text()) | ({'error': state['error']} if 'error' in state else {})
                state.update(status='stopped' if interrupted or exit_code == 0 else 'failed', running=False)
                save_state()
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == '__main__':
    raise SystemExit(main())
