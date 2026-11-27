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


def cuda_status():
    version=importlib.metadata.version('torch')
    if '+cpu' in version:
        return dict(cuda_available=False,cuda_checked=True,torch_version=version)
    code='import torch,json;available=torch.version.cuda is not None and torch.cuda.is_available();print(json.dumps(dict(cuda_available=available,cuda_checked=True,device_name=torch.cuda.get_device_name(0) if available else None)))'
    try:
        result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,check=True)
        return json.loads(result.stdout)
    except (subprocess.SubprocessError,ValueError):
        return dict(cuda_available=False,cuda_checked=False)


def cached_capabilities(folder,force=False):
    """Cache per computer/runtime; hardware changes can be checked explicitly."""
    version=importlib.metadata.version('torch')
    identity=hashlib.sha256((platform.node()+platform.machine()+version).encode()).hexdigest()
    path=Path(folder)/'system_capabilities.json'
    with _lock:
        if not force and path.exists():
            try:
                saved=json.loads(path.read_text(encoding='utf-8'))
                if saved.get('identity')==identity:return saved['result']
            except (OSError,ValueError,KeyError):pass
        result=cuda_status()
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
