"""Local desktop API, streaming media and static reference-style interface."""
from pathlib import Path
import argparse, hashlib, http.cookies, json, mimetypes, os, re, secrets, shutil, sys, threading, urllib.parse, uuid, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.cache import Library, digest
from app.worker import Worker
from app.validation import inspect_video
from app.capabilities import cached_capabilities

class Application:

    def __init__(self, data, token):
        self.library = Library(ROOT, data)
        self.library.seed()
        self.token = token
        self.port = 0
        self.worker = Worker(self.library, sys.executable)
        if self.worker is not None:
            self.worker.cuda_python = lambda: self.system.get('cuda_python')
        self.artifact_lock = threading.RLock()
        from run import preflight
        p = preflight(ROOT / 'assets/checkpoints', ROOT / 'assets/checkpoints/body_models', inference=True)
        missing = p['missing_python_modules'] + p['missing_executables'] + [k for k, v in p['assets'].items() if not v['present']]
        if not shutil.which('git'):
            missing.append('git')
        self.system = dict(ready=p['ready'] and not missing, device='Auto (GPU when available, else CPU)', cuda_available=False, cuda_checked=False, cuda_python=None, missing=missing, warnings=self.library.warnings)
        self.system['checking']=False
        self.capability_folder=Path(os.getenv('LOCALAPPDATA',str(data)))/'QuickMotionGVHMR'
        self.capability_lock=threading.Lock()
        self.check_system()

    def check_system(self,force=False):
        if not self.capability_lock.acquire(blocking=False):return
        self.system['checking']=True
        def check():
            try:self.system.update(cached_capabilities(self.capability_folder,force,root=ROOT))
            except Exception:self.system.update(checking=False,cuda_checked=False,hardware_checked=False)
            finally:self.capability_lock.release()
        threading.Thread(target=check,daemon=True).start()

    def artifact(self, job, kind):
        with self.artifact_lock:
            folder = self.library.data / 'previews' / job['id']
            folder.mkdir(parents=True, exist_ok=True)
            if kind in job['files'] and Path(job['files'][kind]).is_file():
                return Path(job['files'][kind])
            if kind == 'thumbnail':
                import av, cv2
                path = folder / 'thumbnail.jpg'
                if not path.exists():
                    with av.open(job['files']['playback']) as movie:
                        image = next(movie.decode(video=0)).to_ndarray(format='bgr24')
                    mask = image.max(axis=2) > 8
                    rows = mask.any(axis=1).nonzero()[0]
                    cols = mask.any(axis=0).nonzero()[0]
                    if len(rows) and len(cols):
                        image = image[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
                    h, w = image.shape[:2]
                    image = cv2.resize(image, (max(1, round(w * 400 / h)), 400))
                    cv2.imwrite(str(path), image)
                return path
            if kind == 'report':
                path = folder / 'capture.json'
                path.write_text(json.dumps(dict(self.library.public(job), conversion_only=True, visual_accuracy_accepted=False, fingers_estimated=False, source_pipeline='Pinned released GVHMR; written BVH readback preview'), indent=2) + '\n')
                return path
            if kind == 'bundle':
                path = folder / 'bvh_capture.zip'
                if not path.exists():
                    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
                        for name in ('bvh', 'video', 'report'):
                            try:
                                file = self.artifact(job, name)
                            except KeyError:
                                continue
                            z.write(file, name + file.suffix)
                return path
            raise KeyError('This asset has no ' + kind + ' output yet.')

    def points(self, job):
        with self.artifact_lock:
            return self._points(job)

    def _points(self, job):
        import numpy as np
        from adapters.written_preview import graph
        path = self.library.data / 'previews' / job['id'] / 'points.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        source = Path(job['files']['bvh'])
        sha = digest(source)
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if data.get('bvh_sha256') == sha:
                    return data
            except (ValueError, AttributeError):
                pass
        heads, names, parents, fps = graph(source)
        frames = heads @ np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]).T
        relative = frames - frames[:, 0, None]
        low = relative.min(axis=(0, 1))
        high = relative.max(axis=(0, 1))
        result = dict(frames=frames.tolist(), fps=fps, parents=parents, names=names, center=((low + high) / 2).tolist(), span=float(np.linalg.norm(high - low)), bvh_sha256=sha, source='Actual written BVH', units='metres', fingers_estimated=False)
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(result, separators=(',', ':')))
        os.replace(temp, path)
        return result

class Handler(BaseHTTPRequestHandler):

    def log_message(self, *args):
        pass

    @property
    def app(self):
        return self.server.application

    def send_json(self, value, status=200):
        content = json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        try:
            self.end_headers()
            self.wfile.write(content)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
            return

    def auth(self):
        cookie = http.cookies.SimpleCookie(self.headers.get('Cookie', ''))
        return cookie.get('qm_session') is not None and secrets.compare_digest(cookie['qm_session'].value, self.app.token)

    def allowed(self):
        host = f'127.0.0.1:{self.app.port}'
        if self.headers.get('Host') != host:
            return False
        origin = self.headers.get('Origin')
        return not origin or origin == 'http://' + host

    def file(self, path, download=False):
        path = Path(path)
        size = path.stat().st_size
        start = 0
        end = size - 1
        status = 200
        requested = self.headers.get('Range')
        if requested:
            match = re.fullmatch('bytes=(\\d*)-(\\d*)', requested)
            if not match:
                return self.send_json({'error': 'Invalid range'}, 416)
            a, b = match.groups()
            if not a:
                start = max(0, size - int(b))
                end = size - 1
            else:
                start = int(a)
                end = min(int(b), end) if b else end
            if start > end or start >= size:
                return self.send_json({'error': 'Range outside file'}, 416)
            status = 206
        content_type = {'.js': 'text/javascript', '.css': 'text/css', '.glb': 'model/gltf-binary'}.get(path.suffix.lower(), mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('X-Content-Type-Options', 'nosniff')
        if status == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        if download:
            self.send_header('Content-Disposition', 'attachment; filename="' + path.name.replace('"', '') + '"')
        self.end_headers()
        if self.command == 'HEAD':
            return
        with path.open('rb') as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining:
                block = stream.read(min(1024 * 1024, remaining))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.allowed():
            return self.send_json({'error': 'Local app access only'}, 403)
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        path = urllib.parse.unquote(parsed.path)
        if 'session' in query and secrets.compare_digest(query['session'][0], self.app.token):
            self.send_response(303)
            self.send_header('Location', '/')
            self.send_header('Set-Cookie', f'qm_session={self.app.token}; HttpOnly; SameSite=Strict; Path=/')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if not self.auth():
            return self.send_json({'error': 'Open this page through the desktop launcher.'}, 401)
        try:
            if path == '/api/jobs':
                return self.send_json({'jobs': self.app.library.list()})
            if path == '/api/system':
                return self.send_json({k: v for k, v in self.app.system.items() if k != 'cuda_python'})
            match = re.fullmatch('/api/jobs/([0-9a-f]{20})/(points|files/([a-z_]+))', path)
            if match:
                job = self.app.library.jobs[match[1]]
                if match[2] == 'points':
                    return self.send_json(self.app.points(job))
                kind = match[3]
                return self.file(self.app.artifact(job, kind), kind in ('bvh', 'fbx', 'bundle', 'report', 'blend'))
            if path.startswith('/api/'):
                return self.send_json({'error': 'Not found'}, 404)
            base = ROOT / 'app/ui'
            candidate = (base / path.lstrip('/')).resolve()
            if not candidate.is_relative_to(base.resolve()):
                return self.send_json({'error': 'Not found'}, 404)
            if not candidate.is_file():
                candidate = base / 'index.html'
            return self.file(candidate)
        except (KeyError, FileNotFoundError, ValueError) as error:
            return self.send_json({'error': str(error)}, 404)
        except (BrokenPipeError, ConnectionResetError,ConnectionAbortedError):
            return
        except Exception as error:
            return self.send_json({'error': str(error)}, 500)

    def do_POST(self):
        if not self.allowed() or not self.auth():
            return self.send_json({'error': 'Unauthorised local request'}, 403)
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path=='/api/system/recheck':
                self.app.check_system(force=True)
                return self.send_json({k: v for k, v in self.app.system.items() if k != 'cuda_python'},202)
            if parsed.path == '/api/jobs':
                size = int(self.headers.get('Content-Length', '0'))
                if size <= 0 or size > 2 * 1024 ** 3:
                    return self.send_json({'error': 'Choose a video smaller than 2 GB.'}, 400)
                camera = query.get('camera', ['saved'])[0]
                if camera not in ('saved', 'static', 'moving'):
                    return self.send_json({'error': 'Unknown camera mode'}, 400)
                device = query.get('device', ['cpu'])[0]
                if device not in ('auto', 'cpu', 'cuda'):
                    return self.send_json({'error': 'Unknown processing device'}, 400)
                filename = Path(urllib.parse.unquote(self.headers.get('X-Filename', 'video.mp4'))).name
                suffix = Path(filename).suffix.lower()
                if suffix not in ('.mp4', '.avi', '.mov'):
                    return self.send_json({'error': 'Choose MP4, AVI or MOV.'}, 400)
                if shutil.disk_usage(self.app.library.data).free < size + 512 * 1024 ** 2:
                    return self.send_json({'error': 'Not enough free storage for this video.'}, 400)
                folder = self.app.library.data / 'uploads'
                folder.mkdir(exist_ok=True)
                temp = folder / (uuid.uuid4().hex + suffix)
                sha = hashlib.sha256()
                remaining = size
                try:
                    with temp.open('wb') as stream:
                        while remaining:
                            block = self.rfile.read(min(1024 * 1024, remaining))
                            if not block:
                                raise ValueError('Upload interrupted')
                            stream.write(block)
                            sha.update(block)
                            remaining -= len(block)
                    cached = self.app.library.find(sha.hexdigest(), camera)
                    if not cached and not self.app.system['ready']:
                        temp.unlink(missing_ok=True)
                        return self.send_json({'error': 'New captures are unavailable because required runtime files or models are missing. Copy or extract the complete portable folder, restart, and check System status. Saved captures still work.'}, 503)
                    lock = getattr(self.app, 'capability_lock', None)
                    if not cached and device in ('auto', 'cuda') and self.app.system.get('checking') and lock is not None:
                        with lock:
                            pass
                    resolved_device = ('cuda' if self.app.system.get('cuda_available') else 'cpu') if device == 'auto' else device
                    if not cached and resolved_device == 'cuda' and not self.app.system.get('cuda_available'):
                        temp.unlink(missing_ok=True)
                        return self.send_json({'error': 'CUDA GPU processing is unavailable on this computer or runtime. Select CPU or install CUDA support.'}, 400)
                    info = None if cached else inspect_video(temp)
                    job, reused = self.app.library.add(sha.hexdigest(), filename[:180], temp, camera, device=resolved_device)
                    if info and not reused:self.app.library.update(job['id'],**info)
                    if reused:
                        temp.unlink()
                    else:
                        self.app.worker.submit(job['id'])
                    return self.send_json({'job': self.app.library.public(job), 'reused': reused}, 200 if reused else 202)
                except Exception:
                    temp.unlink(missing_ok=True)
                    raise
            match = re.fullmatch('/api/jobs/([0-9a-f]{20})/(retry|cancel)', parsed.path)
            if match:
                job = self.app.library.jobs[match[1]]
                if match[2] == 'cancel':
                    self.app.worker.cancel(job['id'])
                elif job['status'] in ('failed', 'interrupted'):
                    if self.app.worker.current == job['id']:
                        return self.send_json({'error': 'Cancellation is finishing. Try again in a moment.'}, 409)
                    self.app.library.update(job['id'], status='queued', stage='Queued', error='')
                    self.app.worker.submit(job['id'])
                return self.send_json({'job': self.app.library.public(job)})
            if parsed.path == '/api/shutdown':
                self.send_json({'closing': True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            return self.send_json({'error': 'Not found'}, 404)
        except (KeyError, ValueError) as error:
            return self.send_json({'error': str(error)}, 400)
        except OSError:
            return self.send_json({'error': 'The upload could not be saved. Check free storage and folder permissions, then try again.'}, 507)

    def do_DELETE(self):
        if not self.allowed() or not self.auth():
            return self.send_json({'error': 'Unauthorised local request'}, 403)
        match = re.fullmatch('/api/jobs/([0-9a-f]{20})', urllib.parse.urlparse(self.path).path)
        if not match or match[1] not in self.app.library.jobs:
            return self.send_json({'error': 'Not found'}, 404)
        self.app.library.update(match[1], hidden=True)
        return self.send_json({'removed': True})

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=0)
    p.add_argument('--data', type=Path, default=Path(os.getenv('QUICKMOTION_DATA', str(Path(os.getenv('LOCALAPPDATA', str(ROOT))) / 'QuickMotionGVHMR'))))
    a = p.parse_args()
    token = os.getenv('QUICKMOTION_SESSION') or secrets.token_hex(32)
    app = Application(a.data, token)
    server = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    server.application = app
    app.port = server.server_port
    print(json.dumps({'port': app.port}), flush=True)
    try:
        server.serve_forever()
    finally:
        app.worker.stop()
        server.server_close()
if __name__ == '__main__':
    main()
