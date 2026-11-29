"""Persistent content-hash capture library. Existing results stay read-only."""
from pathlib import Path
import hashlib, json, os, threading, time

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

class Library:

    def __init__(self, root, data):
        self.root = Path(root).resolve()
        self.data = Path(data).resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        self.path = self.data / 'library.json'
        self.lock = threading.RLock()
        self.warnings = []
        try:
            self.jobs = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {}
            required = {'id', 'status', 'files', 'created', 'video_sha256', 'signature', 'camera'}
            if not isinstance(self.jobs, dict) or any(not isinstance(job, dict) or not required <= job.keys() or not isinstance(job['files'], dict) for job in self.jobs.values()):
                raise ValueError('Invalid capture library structure')
        except (ValueError, UnicodeError):
            backup = self.path.with_name(f'library.corrupt_{time.time_ns()}.json')
            os.replace(self.path, backup)
            self.jobs = {}
            self.warnings.append(f'The saved library was unreadable. Its original records were preserved in {backup.name}; capture files were not deleted.')
        self.engine = hashlib.sha256((self.root / 'CHECKPOINT_SOURCE.json').read_bytes() + b'e3876097a9c4d9c1758d058d9e70c64f0cdba4c4:released:30fps:v1').hexdigest()
        for job in self.jobs.values():
            if job['status'] in ('queued', 'running'):
                job.update(status='interrupted', stage='Interrupted', error='The app closed before processing completed.')
        self.save()

    def save(self):
        with self.lock:
            temp = self.path.with_suffix('.tmp')
            temp.write_text(json.dumps(self.jobs, indent=2) + '\n', encoding='utf-8')
            # Windows readers can briefly deny replacement; retain the atomic write.
            for attempt in range(5):
                try:
                    os.replace(temp, self.path)
                    break
                except PermissionError as error:
                    if os.name != 'nt' or getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == 4:
                        raise
                    time.sleep(0.05)

    def list(self):
        with self.lock:
            return sorted([self.public(j) for j in self.jobs.values() if not j.get('hidden')], key=lambda j: j['created'], reverse=True)

    def public(self, job):
        result = {k: v for k, v in job.items() if k not in ('files', 'source', 'run', 'recovery_run', 'signature', 'bvh_sha256', 'logs')}
        result['outputs'] = [k for k in job['files'] if k not in ('blend','fbx','glb')]
        return result

    def find(self, sha, camera='saved', restore=True):
        with self.lock:
            candidates = [j for j in self.jobs.values() if j['video_sha256'] == sha and j['signature'] == self.engine and (camera == 'saved' or j['camera'] == camera) and (j['status'] in ('complete', 'queued', 'running'))]
            for job in sorted(candidates, key=lambda j: j['status'] != 'complete'):
                if job['status'] == 'complete':
                    bvh = Path(job['files'].get('bvh', ''))
                    if not bvh.is_file() or not Path(job['files'].get('playback', '')).is_file() or digest(bvh) != job.get('bvh_sha256'):
                        continue
                if restore:
                    job['hidden'] = False
                    self.save()
                return job

    def add(self, sha, name, source, camera='saved', device='cpu'):
        with self.lock:
            existing = self.find(sha, camera)
            if existing:
                return (existing, True)
            camera = 'static' if camera == 'saved' else camera
            device = 'cuda' if device == 'cuda' else 'cpu'
            identifier = hashlib.sha256((sha + self.engine + camera).encode()).hexdigest()[:20]
            job = dict(id=identifier, name=name, status='queued', stage='Queued', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), video_sha256=sha, signature=self.engine, camera=camera, device=device, source=str(source), run='', files={'video':str(source),'playback':str(source)}, logs=[], progress=0, model='GVHMR · single camera', fps=30, duration=0, width=0, height=0, demo=False, hidden=False)
            self.jobs[identifier] = job
            self.save()
            return (job, False)

    def update(self, identifier, **values):
        with self.lock:
            self.jobs[identifier].update(values)
            self.save()

    def log(self, identifier, text):
        with self.lock:
            job = self.jobs[identifier]
            job['logs'] = (job['logs'] + [text])[-120:]
            self.save()

    def seed(self):
        packaged = self.root / 'app/demo_library.json'
        if packaged.exists():
            try:
                items = json.loads(packaged.read_text(encoding='utf-8'))
                if not isinstance(items, list): raise ValueError('Invalid example list')
            except (OSError, ValueError):
                self.warnings.append('Packaged examples could not be read. Other captures and new processing remain available.')
                return
            for item in items:
                try:
                    files = {k: str((self.root / v).resolve()) for k, v in item['files'].items()}
                    if any(not Path(value).is_relative_to(self.root) for value in files.values()):
                        raise ValueError('Example paths must stay within the app folder')
                    if digest(files['video']) != item['video_sha256'] or digest(files['bvh']) != item['bvh_sha256'] or not Path(files['playback']).is_file():
                        raise ValueError('Packaged example differs from its manifest')
                    camera = item['camera']; name = item['name']
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    self.warnings.append('A packaged example was missing or damaged and was skipped. Other captures remain available.')
                    continue
                if self.find(item['video_sha256'], item['camera'], restore=False):
                    continue
                job, _ = self.add(item['video_sha256'], name, files['video'], camera)
                self.update(job['id'], **{k: v for k, v in item.items() if k not in ('files', 'id', 'signature', 'source', 'run', 'recovery_run')}, files=files, run=str(Path(files.get('motion',files['bvh'])).parent))
            return
