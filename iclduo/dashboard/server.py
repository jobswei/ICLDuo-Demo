from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, urlencode, urlparse

import yaml
from websockets.sync.client import connect

from ..serving.demo import set_policy_seed, switch_demo
from ..serving.msgpack_numpy import unpackb

STATIC = Path(__file__).with_name('static')
ROOT = Path(__file__).resolve().parents[2]
VIDEO_SUFFIXES = {'.mp4', '.mov', '.webm', '.m4v'}


class Dashboard:
    def __init__(self, state_file: Path, media_root: Path):
        self.state_file = state_file
        self.media_root = media_root.resolve()
        self.cache = None
        self.cache_until = 0.0
        self.cache_lock = threading.Lock()

    def read_state(self):
        # Also tolerate a deployment manifest written by an older launcher.
        for attempt in range(3):
            try:
                return json.loads(self.state_file.read_text())
            except json.JSONDecodeError:
                if attempt == 2:
                    raise
                time.sleep(0.02)

    def allowed_path(self, value: str, video=False) -> Path:
        path = Path(value).expanduser().resolve()
        if not path.is_relative_to(self.media_root):
            raise PermissionError('请选择 work_dirs 下的文件或目录')
        if video and (path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file()):
            raise FileNotFoundError('视频不存在，或不是 MP4、MOV、WebM 文件')
        return path

    def video(self, path: Path) -> dict:
        path = self.allowed_path(str(path), video=True)
        stat = path.stat()
        return {'name': path.name, 'path': str(path), 'size': stat.st_size,
                'modified': stat.st_mtime,
                'url': '/api/media?' + urlencode({'path': str(path), 'v': stat.st_mtime_ns})}

    def demos(self, directory: str | None):
        state = self.read_state()
        if not directory:
            demo = state.get('human_demo')
            directory = str(Path(demo).parent if demo else self.media_root)
        path = self.allowed_path(directory)
        if not path.is_dir():
            raise FileNotFoundError('视频目录不存在')
        files = sorted((p for p in path.iterdir()
                        if p.suffix.lower() in VIDEO_SUFFIXES and p.is_file()),
                       key=lambda p: [int(v) if v.isdigit() else v.lower()
                                      for v in re.split(r'(\d+)', p.name)])
        videos = []
        for file in files[:1000]:
            try:
                videos.append(self.video(file))
            except (OSError, PermissionError):
                continue
        return {'directory': str(path), 'videos': videos, 'total': len(files)}

    def status(self):
        with self.cache_lock:
            if self.cache is not None and time.monotonic() < self.cache_until:
                return self.cache
            state = self.read_state()
            metadata = state.get('websocket_metadata', {})
            online = False
            error = None
            port = int(state['listen'].rsplit(':', 1)[1])
            try:
                with connect(f'ws://127.0.0.1:{port}', compression=None,
                             max_size=None, open_timeout=1) as websocket:
                    metadata = unpackb(websocket.recv(timeout=2))
                    online = True
            except (OSError, TimeoutError, ValueError) as exc:
                error = f'Policy 暂时不可连接：{type(exc).__name__}'
            except Exception as exc:
                error = f'Policy 连接失败：{type(exc).__name__}'
            demo_path = metadata.get('human_demo') or state.get('human_demo')
            demo = self.video(Path(demo_path)) if demo_path and Path(demo_path).is_file() else None
            output = metadata.get('output_dir') or state.get('websocket_metadata', {}).get('output_dir')
            videos = []
            if output:
                output_path = self.allowed_path(output)
                for file in output_path.glob('episode-*/robot_video.mp4'):
                    try:
                        video = self.video(file)
                        info_path = file.with_name('metadata.json')
                        info = json.loads(info_path.read_text()) if info_path.exists() else {}
                        video.update({'episode': file.parent.name,
                                      'human_demo': info.get('human_demo'),
                                      'frames': info.get('video_num_frames'),
                                      'fps': info.get('video_fps')})
                        videos.append(video)
                    except (OSError, ValueError):
                        continue
            videos.sort(key=lambda v: v['modified'], reverse=True)
            current_path = metadata.get('robot_video_path') if online else None
            current = next((v for v in videos if current_path and
                            Path(current_path).resolve() == Path(v['path'])), None)
            if current and current['human_demo'] and demo_path:
                if Path(current['human_demo']).resolve() != Path(demo_path).resolve():
                    current = None
            brain = yaml.safe_load((Path(state['run_dir']) / 'brain.yaml').read_text())
            act = yaml.safe_load((Path(state['run_dir']) / 'act.yaml').read_text())
            checkpoint = lambda cfg: Path(cfg['model']['pretrained_state_dict']).parent.name
            experiment = str(brain['model']['pretrained_state_dict']).lower()
            task = 'Cube' if 'cube' in experiment else 'Draw' if 'draw' in experiment else 'Sort'
            result = {'online': online, 'error': error, 'task': task, 'port': port,
                      'policy_seed': metadata.get('policy_seed'),
                      'supports_set_seed': bool(metadata.get('supports_set_seed')),
                      'brain_checkpoint': checkpoint(brain), 'act_checkpoint': checkpoint(act),
                      'brain_steps': brain['inference']['num_inference_steps'],
                      'act_steps': act['inference']['num_inference_steps'],
                      'current_demo': demo, 'current_video': current,
                      'videos': videos[:100], 'video_count': len(videos),
                      'output_dir': output, 'updated': time.time()}
            self.cache, self.cache_until = result, time.monotonic() + 1
            return result

    def select(self, value):
        path = self.allowed_path(value, video=True)
        switch_demo(path, self.state_file)
        with self.cache_lock:
            self.cache_until = 0
        return {'status': 'human_demo_updated', 'path': str(path)}

    def set_seed(self, seed: int) -> dict:
        metadata = set_policy_seed(seed, self.state_file)
        with self.cache_lock:
            self.cache_until = 0
        return {'status': 'policy_seed_updated', 'seed': metadata['policy_seed']}


class Handler(BaseHTTPRequestHandler):
    server_version = 'ICLDuoDashboard/1.0'

    @property
    def dashboard(self) -> Dashboard:
        return self.server.dashboard

    def json_response(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        route = urlparse(self.path)
        query = parse_qs(route.query)
        try:
            if route.path == '/api/identity':
                return self.json_response({'service': 'iclduo-dashboard',
                                           'state_file': str(self.dashboard.state_file.resolve()),
                                           'media_root': str(self.dashboard.media_root)})
            if route.path == '/api/status':
                return self.json_response(self.dashboard.status())
            if route.path == '/api/demos':
                return self.json_response(self.dashboard.demos(query.get('directory', [None])[0]))
            if route.path == '/api/video':
                return self.json_response(self.dashboard.video(Path(query.get('path', [''])[0])))
            if route.path == '/api/media':
                path = self.dashboard.allowed_path(query.get('path', [''])[0], video=True)
                return self.file_response(path, ranges=True)
            assets = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css'}
            if route.path in assets:
                return self.file_response(STATIC / assets[route.path])
            return self.json_response({'error': '页面不存在'}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except PermissionError as error:
            self.json_response({'error': str(error)}, 403)
        except FileNotFoundError as error:
            self.json_response({'error': str(error)}, 404)
        except (ValueError, KeyError) as error:
            self.json_response({'error': str(error)}, 400)
        except Exception as error:
            self.log_error('%s', error)
            self.json_response({'error': '读取服务状态失败，请稍后刷新'}, 503)

    def do_POST(self):
        route = urlparse(self.path).path
        if route not in {'/api/demo', '/api/seed'}:
            return self.json_response({'error': '接口不存在'}, 404)
        origin = self.headers.get('Origin')
        if origin and urlparse(origin).netloc != self.headers.get('Host'):
            return self.json_response({'error': '不允许跨站切换'}, 403)
        if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
            return self.json_response({'error': '请求必须为 JSON'}, 415)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 16384:
                raise ValueError('请求内容为空或过长')
            data = json.loads(self.rfile.read(length))
            if route == '/api/seed':
                if not isinstance(data, dict) or 'seed' not in data:
                    raise ValueError('Seed is required')
                return self.json_response(self.dashboard.set_seed(data['seed']))
            if not isinstance(data, dict) or not isinstance(data.get('path'), str) or not data['path'].strip():
                raise ValueError('请输入 demo 视频路径')
            self.json_response(self.dashboard.select(data['path'].strip()))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except PermissionError as error:
            self.json_response({'error': str(error)}, 403)
        except FileNotFoundError as error:
            self.json_response({'error': str(error)}, 404)
        except ValueError as error:
            self.json_response({'error': str(error)}, 400)
        except Exception as error:
            self.json_response({'error': str(error)}, 502)

    def file_response(self, path: Path, ranges=False):
        with path.open('rb') as stream:
            size = path.stat().st_size
            start, end = 0, size - 1
            partial = ranges and self.headers.get('Range') is not None
            if partial:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers['Range'])
                if not match or not any(match.groups()):
                    return self.range_error(size)
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), size - 1) if last else size - 1
                elif int(last) > 0:
                    start = max(0, size - int(last))
                else:
                    return self.range_error(size)
                if start > end or start >= size:
                    return self.range_error(size)
            self.send_response(206 if partial else 200)
            content_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            self.send_header('Content-Type', content_type + ('; charset=utf-8' if content_type.startswith('text/') else ''))
            self.send_header('Content-Length', str(max(0, end - start + 1)))
            self.send_header('Cache-Control', 'private, max-age=3600' if ranges else 'no-cache')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if ranges:
                self.send_header('Accept-Ranges', 'bytes')
            if partial:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            if self.command == 'HEAD':
                return
            stream.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = stream.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def range_error(self, size):
        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
        self.send_header('Content-Range', f'bytes */{size}')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def log_message(self, format, *args):
        if self.command == 'POST' or (len(args) > 1 and str(args[1]) not in {'200', '206'}):
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description='ICLDuo local demo control dashboard')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--state-file', type=Path,
                        default=ROOT / 'work_dirs/debug/iclduo_current_server.json')
    parser.add_argument('--media-root', type=Path, default=ROOT / 'work_dirs')
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), Handler) as httpd:
        httpd.daemon_threads = True
        httpd.dashboard = Dashboard(args.state_file, args.media_root)
        print(f'ICLDuo dashboard: http://{args.host}:{args.port}', flush=True)
        httpd.serve_forever()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
