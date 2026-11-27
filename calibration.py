"""Resolve source calibration before staging discards metadata and source timing."""
from pathlib import Path
import json
import numpy as np


def validate_pinhole_K(value):
    K=np.asarray(value,dtype=float)
    if K.ndim!=3 or K.shape[1:]!=(3,3) or not len(K) or not np.isfinite(K).all():
        raise ValueError('Resolved camera calibration must be finite (frames,3,3)')
    if np.any(K[:,0,0]<=0) or np.any(K[:,1,1]<=0) or not np.allclose(K[:,2],(0,0,1),atol=1e-7,rtol=0):
        raise ValueError('Camera calibration needs positive focal lengths and pinhole last row (0,0,1)')
    return dict(maximum_fx_fy_difference_pixels=float(np.max(abs(K[:,0,0]-K[:,1,1]))),
                maximum_skew_pixels=float(np.max(abs(K[:,0,1]))))


def resolve_calibration(source,explicit,timing,output,focal_reader,moving=False):
    source=Path(source)
    sidecar=next((source.with_name(source.stem+f'.intrinsics.{extension}') for extension in ('json','npz')
        if source.with_name(source.stem+f'.intrinsics.{extension}').is_file()),None)
    if explicit:
        intrinsics=Path(explicit)
        record=dict(source='explicit upright/model30fps calibration',input_path=str(intrinsics.resolve()))
    elif sidecar:
        if timing['display_rotation_ccw_degrees']%360:
            raise ValueError('Source calibration has ambiguous rotated-image conventions; supply --intrinsics for the upright30fps grid')
        if sidecar.suffix=='.json': data=json.loads(sidecar.read_text(encoding='utf-8'))
        else:
            with np.load(sidecar,allow_pickle=False) as archive: data={key:archive[key].tolist() for key in archive}
        if not isinstance(data,dict): raise ValueError('Intrinsics sidecar must contain a calibration object')
        with np.load(Path(output)/'source_30fps.timing.npz',allow_pickle=False) as archive:
            indices=archive['source_frame_indices']
        count=timing['source_frames']
        def resample(value,name,matrix=False):
            array=np.asarray(value,dtype=float)
            if not np.isfinite(array).all(): raise ValueError(f'Calibration {name} contains nonfinite values')
            if matrix and array.shape==(3,3): return array.tolist()
            if not matrix and array.size==1: return float(array.reshape(-1)[0])
            if array.shape==((count,3,3) if matrix else (count,)): return array[indices].tolist()
            raise ValueError(f'Source calibration {name} must be constant or have one row per source frame; use --intrinsics for a model-grid sidecar')
        for key in ('fx','fy','cx','cy'):
            if data.get(key) is not None: data[key]=resample(data[key],key)
        if data.get('K') is not None: data['K']=resample(data['K'],'K',matrix=True)
        distortion=data.get('distortion')
        if isinstance(distortion,dict):
            data['distortion']={key:0. if value is None else resample(value,f'distortion.{key}') for key,value in distortion.items()}
        elif distortion is not None:
            array=np.asarray(distortion,dtype=float)
            if not np.isfinite(array).all(): raise ValueError('Distortion contains nonfinite values')
            if array.ndim==2:
                if len(array)!=count: raise ValueError('Distortion rows must match source frames')
                data['distortion']=array[indices].tolist()
        intrinsics=Path(output)/'source_intrinsics_30fps.json'
        if intrinsics.exists(): raise FileExistsError(intrinsics)
        intrinsics.write_text(json.dumps(data)+'\n',encoding='utf-8')
        record=dict(source='original source-grid sidecar, timestamps resampled',input_path=str(sidecar.resolve()),
            staged_path=str(intrinsics),source_per_frame_rows=count)
    else:
        intrinsics=None
        record=dict(source='original source focal metadata or explicit heuristic')
    if moving and intrinsics is not None:
        # shortcut: upstream SimpleVO ignores measured K; support it only after a verified VO calibration patch.
        raise ValueError('Moving-camera SimpleVO does not consume measured intrinsics; calibrated moving-camera runs are stopped to avoid inconsistent world recovery')
    focal=None if intrinsics is not None else focal_reader(source)
    if focal is not None and (not np.isfinite(focal) or focal<=0): raise ValueError('Source focal metadata is invalid')
    if moving and focal is None:
        # Same diagonal-FOV estimate in motion and VO, instead of VO's independent24mm default.
        focal=float(np.hypot(24,36))
        record['source']='Shared diagonal-FOV estimate for motion and VO; unmeasured'
    record.update(focal_mm=focal,measured=intrinsics is not None,metadata_reader=focal_reader.__name__)
    return intrinsics,focal,record
