"""Report actual runtime CUDA availability; do not change processing devices."""
import importlib.metadata
import json
import os
import subprocess
import sys
import hashlib
import platform
import threading
from pathlib import Path
from datetime import datetime,timezone

_lock=threading.RLock()


def _probe_python_cuda(python_executable):
    code='import importlib.metadata,torch,json;available=torch.version.cuda is not None and torch.cuda.is_available();print(json.dumps(dict(cuda_available=available,cuda_checked=True,torch_version=importlib.metadata.version("torch"),device_name=torch.cuda.get_device_name(0) if available else None)))'
    try:
        result=subprocess.run([str(python_executable),'-c',code],capture_output=True,text=True,timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,check=True)
        return json.loads(result.stdout)
    except (OSError,subprocess.SubprocessError,ValueError):
        return dict(cuda_available=False,cuda_checked=False)


def find_cuda_python(root):
    if root is None:
        return []
    base=Path(root)
    candidates=(
        base/'runtime_gpu/python.exe',
        base/'runtime_gpu/Scripts/python.exe',
        base/'.venv_gpu/Scripts/python.exe',
        base.parent/'runtime_gpu/python.exe',
        base.parent/'runtime_gpu/Scripts/python.exe',
        base/'runtime_gpu/bin/python',
        base/'.venv_gpu/bin/python',
    )
    current=Path(sys.executable).resolve()
    found=[]
    for path in candidates:
        if path.is_file() and path.resolve()!=current:
            found.append(path)
    return found


def cuda_status():
    version=importlib.metadata.version('torch')
    if '+cpu' in version:
        return dict(cuda_available=False,cuda_checked=True,torch_version=version)
    status=_probe_python_cuda(sys.executable)
    if status.get('cuda_available'):
        status.setdefault('cuda_python',sys.executable)
    return status


def cached_capabilities(folder,force=False,root=None):
    """Cache per computer/runtime; hardware changes can be checked explicitly."""
    version=importlib.metadata.version('torch')
    gpu_candidates=find_cuda_python(root)
    gpu_tag='|'.join(str(path) for path in gpu_candidates)
    identity=hashlib.sha256((platform.node()+platform.machine()+version+gpu_tag).encode()).hexdigest()
    path=Path(folder)/'system_capabilities.json'
    with _lock:
        if not force and path.exists():
            try:
                saved=json.loads(path.read_text(encoding='utf-8'))
                if saved.get('identity')==identity:return saved['result']
            except (OSError,ValueError,KeyError):pass
        result=cuda_status()
        if result.get('cuda_available'):
            result.setdefault('cuda_python',sys.executable)
        else:
            result.setdefault('cuda_python',None)
            for candidate in gpu_candidates:
                probe=_probe_python_cuda(candidate)
                if probe.get('cuda_available'):
                    result.update(probe)
                    result['cuda_python']=str(candidate)
                    break
        result['nvidia_names']=[];result['hardware_checked']=os.name!='nt'
        if os.name=='nt':
            executable=Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/WindowsPowerShell/v1.0/powershell.exe'
            command="@(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -ExpandProperty Name) | ConvertTo-Json -Compress"
            try:
                probe=subprocess.run([str(executable),'-NoProfile','-NonInteractive','-Command',command],capture_output=True,text=True,timeout=15,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
                names=json.loads(probe.stdout) if probe.stdout.strip() else []
                result['nvidia_names']=[names] if isinstance(names,str) else names
                result['hardware_checked']=True
            except (OSError,subprocess.SubprocessError,ValueError):pass
        result.update(checked_at=datetime.now(timezone.utc).isoformat(),checking=False)
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_suffix(f'.{os.getpid()}.tmp')
        temp.write_text(json.dumps(dict(identity=identity,result=result),indent=2),encoding='utf-8');os.replace(temp,path)
        return result
