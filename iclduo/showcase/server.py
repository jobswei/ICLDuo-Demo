from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
from urllib.parse import parse_qs, urlencode, urlparse

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).with_name('static')
STAGES = ('human', 'imagine', 'robot')
EXTENSIONS = {'.mp4', '.mov', '.m4v', '.webm'}
TASKS = {
    'sort': ('物品分拣', 'SORTING', '从人类示范中的操作意图，到机器人完成分拣。'),
    'cube': ('空间对齐', 'ALIGNMENT', '理解物体与空间的关系，将想象转化为精细操作。'),
    'draw': ('轨迹绘制', 'DRAWING', '从视觉轨迹到连续动作，呈现示范与执行之间的连接。'),
}


def natural_key(value: str):
    return [(0, int(part)) if part.isdigit() else (1, part.casefold())
            for part in re.split(r'(\d+)', value)]


def metadata(path: Path) -> dict:
    try:
        if path.stat().st_size > 32768:
            return {}
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def label(data: dict, key: str, default: str, limit=160) -> str:
    value = data.get(key)
    return value[:limit] if isinstance(value, str) and value.strip() else default


class Gallery:
    def __init__(self, root: Path, cache: Path):
        self.root = root.resolve()
        self.cache = cache.resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.poster_lock = threading.Lock()
        self.pending = set()
        self.workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix='showcase-posters')
        self.video_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix='showcase-video')
        self.video_lock = threading.Lock()
        self.formats = {}
        self.converting = set()
        self.failed = set()

    @staticmethod
    def ffmpeg() -> str:
        executable = shutil.which('ffmpeg')
        if not executable:
            import imageio_ffmpeg
            executable = imageio_ffmpeg.get_ffmpeg_exe()
        return executable

    def playback(self, video: Path) -> tuple[Path, bool]:
        stat = video.stat()
        key = hashlib.sha256(f'{video}:{stat.st_mtime_ns}:{stat.st_size}'.encode()).hexdigest()
        with self.video_lock:
            if key not in self.formats:
                try:
                    result = subprocess.run([self.ffmpeg(), '-hide_banner', '-i', str(video)],
                                            capture_output=True, text=True, timeout=8)
                    description = next((line for line in result.stderr.splitlines() if 'Video:' in line), '')
                    codec = re.search(r'Video:\s*(\w+)', description)
                    codec = codec.group(1) if codec else ''
                    self.formats[key] = ((codec == 'h264' and bool(re.search(r'\byuv420p\b', description)))
                                         or (video.suffix.lower() == '.webm' and codec in {'vp8', 'vp9', 'av1'}))
                except (OSError, subprocess.SubprocessError):
                    self.formats[key] = False
            if self.formats[key]:
                return video, False
            target = self.cache / f'{key}.browser.mp4'
            if target.is_file():
                return target, False
            if key not in self.converting and key not in self.failed:
                self.converting.add(key)
                self.video_workers.submit(self.make_video, key, video, target)
            return target, key in self.failed

    def make_video(self, key: str, video: Path, target: Path):
        temporary = target.with_suffix('.pending.mp4')
        try:
            subprocess.run([self.ffmpeg(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                            '-i', str(video), '-map', '0:v:0', '-map', '0:a?',
                            '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
                            '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
                            '-threads', '2', '-c:a', 'aac', '-b:a', '128k',
                            '-metadata:s:v:0', 'rotate=0', '-movflags', '+faststart', str(temporary)],
                           check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.replace(temporary, target)
        except (OSError, subprocess.SubprocessError):
            with self.video_lock:
                self.failed.add(key)
        finally:
            temporary.unlink(missing_ok=True)
            with self.video_lock:
                self.converting.discard(key)

    def path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise PermissionError('File is outside the demonstration directory')
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            raise FileNotFoundError('Video is unavailable')
        return path

    def video(self, path: Path) -> dict:
        path = self.path(str(path.relative_to(self.root)))
        stat = path.stat()
        query = urlencode({'file': str(path.relative_to(self.root)), 'v': stat.st_mtime_ns})
        playback, failed = self.playback(path)
        return {'url': '/media?' + query, 'poster': '/poster?' + query,
                'bytes': stat.st_size, 'revision': str(stat.st_mtime_ns),
                'preparing': not playback.is_file() and not failed, 'error': failed}

    def library(self) -> dict:
        tasks, cases = [], []
        if self.root.is_dir():
            directories = sorted((p for p in self.root.iterdir() if p.is_dir()
                                  and not p.name.startswith('.')), key=lambda p: natural_key(p.name))
            for directory in directories:
                if not directory.resolve().is_relative_to(self.root):
                    continue
                info = metadata(directory / 'meta.json')
                defaults = TASKS.get(directory.name, (directory.name, directory.name.upper(), '示范驱动的机器人操作。'))
                task = {'id': directory.name, 'title': label(info, 'title', defaults[0]),
                        'english': label(info, 'english', defaults[1]),
                        'description': label(info, 'description', defaults[2], 400), 'count': 0}
                groups = sorted((p for p in directory.iterdir() if p.is_dir()
                                 and not p.name.startswith('.')), key=lambda p: natural_key(p.name))
                for group in groups:
                    if not group.resolve().is_relative_to(self.root):
                        continue
                    clips = {}
                    for file in sorted(group.iterdir(), key=lambda p: (p.suffix.lower() != '.mp4', p.name)):
                        if file.stem.lower() not in STAGES or file.stem.lower() in clips:
                            continue
                        try:
                            clips[file.stem.lower()] = self.video(file)
                        except (OSError, ValueError):
                            continue
                    if not clips:
                        continue
                    case_info = metadata(group / 'meta.json')
                    task['count'] += 1
                    cases.append({'id': f'{directory.name}/{group.name}', 'task': directory.name,
                                  'title': label(case_info, 'title', f'{task["title"]} · 演示 {task["count"]:02d}'),
                                  'description': label(case_info, 'description', task['description'], 400),
                                  'tag': label(case_info, 'tag', '实录演示', 40),
                                  'clips': clips, 'complete': all(stage in clips for stage in STAGES)})
                if task['count']:
                    tasks.append(task)
        result = {'tasks': tasks, 'cases': cases, 'count': len(cases),
                  'complete_count': sum(case['complete'] for case in cases)}
        result['version'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:16]
        return result

    def poster(self, video: Path) -> Path:
        stat = video.stat()
        key = hashlib.sha256(f'{video}:{stat.st_mtime_ns}:{stat.st_size}'.encode()).hexdigest()
        target = self.cache / f'{key}.jpg'
        if target.is_file():
            return target
        with self.poster_lock:
            if key not in self.pending:
                self.pending.add(key)
                self.workers.submit(self.make_poster, key, video, target)
        return target

    def make_poster(self, key: str, video: Path, target: Path):
        temporary = target.with_suffix('.pending.jpg')
        try:
            subprocess.run([self.ffmpeg(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                            '-i', str(video), '-frames:v', '1', '-vf', 'scale=960:-2',
                            '-q:v', '3', '-threads', '1', str(temporary)],
                           check=True, timeout=25, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.replace(temporary, target)
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            temporary.unlink(missing_ok=True)
            with self.poster_lock:
                self.pending.discard(key)


class Handler(BaseHTTPRequestHandler):
    server_version = 'ICLDuoShowcase/1.0'

    def json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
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
            if route.path == '/api/library':
                return self.json(self.server.gallery.library())
            if route.path in {'/media', '/poster'}:
                path = self.server.gallery.path(query.get('file', [''])[0])
                if route.path == '/poster':
                    path = self.server.gallery.poster(path)
                    if not path.is_file():
                        self.send_response(202)
                        self.send_header('Retry-After', '1')
                        self.send_header('Content-Length', '0')
                        self.send_header('Cache-Control', 'no-store')
                        self.end_headers()
                        return
                else:
                    path, failed = self.server.gallery.playback(path)
                    if failed:
                        return self.json({'error': 'This video could not be prepared for playback'}, 422)
                    if not path.is_file():
                        self.send_response(202)
                        self.send_header('Retry-After', '1')
                        self.send_header('Content-Length', '0')
                        self.send_header('Cache-Control', 'no-store')
                        self.end_headers()
                        return
                return self.file(path, ranges=route.path == '/media', immutable='v' in query)
            assets = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css', '/method.png': 'method.png', '/data.png': 'data.png'}
            if route.path in assets:
                return self.file(STATIC / assets[route.path])
            self.json({'error': 'Not found'}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except PermissionError as error:
            self.json({'error': str(error)}, 403)
        except FileNotFoundError as error:
            self.json({'error': str(error)}, 404)
        except OSError:
            self.json({'error': 'The demonstration library is temporarily unavailable'}, 503)

    def do_POST(self):
        self.json({'error': 'This gallery is read only'}, 405)

    def file(self, path: Path, ranges=False, immutable=False):
        with path.open('rb') as source:
            size = os.fstat(source.fileno()).st_size
            start, end = 0, size - 1
            partial = ranges and 'Range' in self.headers
            if partial:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers['Range'])
                valid = bool(match and any(match.groups()))
                if valid:
                    left, right = match.groups()
                    if left:
                        start, end = int(left), min(int(right), end) if right else end
                    else:
                        start = max(0, size - int(right))
                        valid = int(right) > 0
                    valid = valid and 0 <= start <= end < size
                if not valid:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Cache-Control', 'public, max-age=31536000, immutable' if immutable else 'no-cache')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if ranges:
                self.send_header('Accept-Ranges', 'bytes')
            if partial:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            if self.command == 'HEAD':
                return
            source.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = source.read(min(262144, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, format, *args):
        if len(args) > 1 and str(args[1]) not in {'200', '202', '206'}:
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description='ICLDuo presentation gallery (no inference required)')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8090)
    parser.add_argument('--demo-root', type=Path, default=ROOT / 'work_dirs/demo')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'work_dirs/debug/showcase/posters')
    args = parser.parse_args()
    gallery = Gallery(args.demo_root, args.cache_dir)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.daemon_threads = True
        server.gallery = gallery
        display_host = '127.0.0.1' if args.host == '0.0.0.0' else args.host
        print(f'ICLDuo showcase: http://{display_host}:{args.port}', flush=True)
        print(f'Demonstrations: {gallery.root}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            gallery.workers.shutdown(wait=False, cancel_futures=True)
            gallery.video_workers.shutdown(wait=False, cancel_futures=True)


if __name__ == '__main__':
    main()
