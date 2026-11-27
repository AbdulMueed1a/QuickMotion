"""Download the four pinned public checkpoints; registered body models stay separate."""
import argparse
import json
import os
from pathlib import Path
import shutil

from run import HERE, digest


def download(checkpoints, names=None):
    source=json.loads((HERE/'CHECKPOINT_SOURCE.json').read_text())
    assets=source['files']
    known={asset['rfilename'] for asset in assets}
    if names and not set(names)<=known:
        raise ValueError('Unknown checkpoint name')
    selected=[asset for asset in assets if not names or asset['rfilename'] in names]
    checkpoints=Path(checkpoints)
    checkpoints.mkdir(parents=True,exist_ok=True)
    missing=[]
    for asset in selected:
        path=checkpoints/asset['rfilename']
        if path.exists():
            if not path.is_file() or path.stat().st_size!=asset['size'] or digest(path)!=asset['lfs']['sha256']:
                raise ValueError(f'Existing checkpoint differs from pinned weights: {path}')
        else:
            missing.append(asset)
    if shutil.disk_usage(checkpoints).free<sum(asset['size'] for asset in missing):
        raise ValueError('Insufficient space for the missing public checkpoints')
    if missing:
        # HTTP resume avoids a second large Xet chunk cache on this small drive.
        os.environ['HF_HUB_DISABLE_XET']='1'
        os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','300')
        from huggingface_hub import hf_hub_download
        for asset in missing:
            path=Path(hf_hub_download(repo_id=source['repository'],filename=asset['rfilename'],
                revision=source['revision'],local_dir=str(checkpoints)))
            if path.stat().st_size!=asset['size'] or digest(path)!=asset['lfs']['sha256']:
                raise ValueError(f'Download does not match pinned weights: {path}')
            print(f"Verified {asset['rfilename']}",flush=True)
    return [str(checkpoints/asset['rfilename']) for asset in selected]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,default=HERE/'assets/checkpoints')
    parser.add_argument('--only',nargs='+',help='Checkpoint filenames to fetch when resuming part of setup')
    args=parser.parse_args()
    download(args.checkpoints,args.only)
