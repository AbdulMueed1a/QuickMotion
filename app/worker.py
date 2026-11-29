"""One background pipeline job at a time; never run inference for a cache hit."""
from pathlib import Path
import json, os, queue, re, subprocess, threading, time
from app.cache import digest
from app.validation import processing_error

class Worker:

    def __init__(self, library, python, cuda_python=None):
        self.library = library
        self.python = str(python)
        self.cuda_python = cuda_python
        self.queue = queue.Queue()
        self.process = None
        self.current = None
        self.cancelled = set()
        self.stopping = False
        self.process_lock = threading.RLock()
        threading.Thread(target=self.loop, daemon=True).start()

    def submit(self, identifier):
        with self.process_lock:
            if self.stopping:
                raise RuntimeError('The app is closing.')
            self.cancelled.discard(identifier)
            self.queue.put(identifier)

    def cancel(self, identifier):
        with self.process_lock:
            if self.library.jobs[identifier]['status'] in ('complete', 'failed'):
                return
            self.cancelled.add(identifier)
            if self.current == identifier and self.process and self.process.poll() is None:
                self.terminate()
            self.library.update(identifier, status='interrupted', stage='Cancelled', error='Capture cancelled.')

    def terminate(self):
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(self.process.pid), '/T', '/F'], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            self.process.terminate()

    def command(self, args, identifier, extra_env=None):
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        # Keep the desktop CPU policy even when the service was started from a shell.
        env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '4', 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8'}
        if extra_env:
            env.update(extra_env)
        with self.process_lock:
            if self.stopping or identifier in self.cancelled:
                raise RuntimeError('Capture cancelled.')
            self.process = subprocess.Popen(args, cwd=self.library.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', creationflags=flags, env=env)
        try:
            for line in self.process.stdout:
                clean = re.sub('\\x1b\\[[0-9;]*[A-Za-z]', '', line).strip()
                if clean:
                    self.library.log(identifier, clean[-1600:])
            code = self.process.wait()
        finally:
            with self.process_lock:
                if self.process.poll() is None:
                    self.terminate()
                    self.process.wait(timeout=5)
                self.process = None
        if identifier in self.cancelled:
            raise RuntimeError('Capture cancelled.')
        if code:
            raise RuntimeError(processing_error(self.library.jobs[identifier]['logs'],code))

    def loop(self):
        while not self.stopping:
            identifier = self.queue.get()
            with self.process_lock:
                if self.stopping or identifier in self.cancelled or self.library.jobs[identifier]['status'] != 'queued':
                    self.queue.task_done()
                    continue
                self.current = identifier
            try:
                self.run(identifier)
            except Exception as error:
                with self.process_lock:
                    if identifier not in self.cancelled:
                        self.library.update(identifier, status='failed', stage='Processing failed', error=str(error))
            finally:
                self.current = None
                self.queue.task_done()

    def run(self, identifier):
        job = self.library.jobs[identifier]
        root = self.library.root
        with self.process_lock:
            if identifier in self.cancelled:
                return
            self.library.update(identifier, status='running', stage='Recovering 3D motion', progress=0, error='')
        source = Path(job['source'])
        if digest(source) != job['video_sha256']:
            raise ValueError('The input file changed; upload it again.')
        device = job.get('device', 'cpu')
        if device not in ('cpu', 'cuda'):
            device = 'cpu'
        cuda_setting = getattr(self, 'cuda_python', None)
        gpu_python = cuda_setting() if callable(cuda_setting) else cuda_setting
        python = str(gpu_python) if device == 'cuda' and gpu_python else self.python
        extra_env = None
        if python != self.python:
            extra_env = {'PYTHONPATH': str(root / 'runtime/upstream') + os.pathsep + str(root)}
        attempt = self.library.data / 'captures' / identifier / str(time.time_ns())
        attempt.parent.mkdir(parents=True, exist_ok=True)
        recovery = job.get('recovery_run') or job.get('run')
        prior = Path(recovery) / 'raw_motion.npz' if recovery else None
        args = [python, str(root / 'run.py'), '--video', str(source), '--output', str(attempt), '--camera', job['camera'], '--device', device, '--standard-rig']
        if prior and prior.is_file():
            from run import load_motion
            manifest = json.loads((prior.parent / 'manifest.json').read_text())
            if manifest.get('source_video_sha256') != job['video_sha256'] or manifest.get('camera') != job['camera'] or manifest.get('raw_motion_sha256') != digest(prior):
                raise ValueError('Saved recovery provenance differs; upload again to start a new capture.')
            load_motion(prior)
            self.library.update(identifier, recovery_run=str(prior.parent))
            args += ['--motion', str(prior)]
            self.library.log(identifier, 'Reusing saved recovery; inference is skipped.')
        self.library.update(identifier, run=str(attempt))
        try:
            self.command(args, identifier, extra_env) if extra_env else self.command(args, identifier)
        finally:
            # Keep a finished recovery even when export or a later retry fails.
            raw = attempt / 'raw_motion.npz'
            manifest_path = attempt / 'manifest.json'
            if raw.is_file() and manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text())
                    if manifest.get('raw_motion_sha256') == digest(raw):
                        self.library.update(identifier, recovery_run=str(attempt))
                except (OSError, ValueError):
                    pass
        m = json.loads((attempt / 'manifest.json').read_text())
        bvh = attempt / 'world_retarget_m.bvh'
        fps = float(m['export']['world']['fps'])
        frames = int(m['export']['world']['frames'])
        self.library.update(identifier, files={'video': str(source), 'playback': str(attempt / 'source_30fps.mp4'), 'bvh': str(bvh), 'native_bvh': str(attempt / 'world_character_m.bvh'), 'motion': str(attempt / 'raw_motion.npz'), 'manifest': str(attempt / 'manifest.json')})
        with self.process_lock:
            if self.stopping or identifier in self.cancelled:
                raise RuntimeError('Capture cancelled.')
            self.library.update(identifier, status='complete', stage='Ready', progress=100, bvh_sha256=digest(bvh), fps=fps, frames=frames, duration=frames / fps, width=m.get('timing', {}).get('staged_size', [0, 0])[0], height=m.get('timing', {}).get('staged_size', [0, 0])[1])

    def stop(self):
        with self.process_lock:
            self.stopping = True
            if self.current:
                self.cancel(self.current)
