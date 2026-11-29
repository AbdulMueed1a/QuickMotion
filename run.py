"""Recover native GVHMR motion or export a saved community motion NPZ."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time

PROCESS_ENTRY=time.perf_counter()
HERE=Path(__file__).resolve().parent
UPSTREAM_COMMIT='e3876097a9c4d9c1758d058d9e70c64f0cdba4c4'
WEIGHTS={'gvhmr/gvhmr_siga24_release.ckpt':163_508_011,
         'hmr2/epoch=10-step=25000.ckpt':2_709_494_041,
         'vitpose/vitpose-h-multi-coco.pth':2_549_075_546,
         'yolo/yolov8x.pt':136_867_539}


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def verify_upstream():
    checkout=HERE/'runtime/upstream'
    spec=importlib.util.find_spec('gvhmr')
    if spec is None or not spec.origin or Path(spec.origin).resolve()!=(checkout/'gvhmr/__init__.py').resolve():
        raise RuntimeError('Use this pipeline environment and its pinned GVHMR checkout')
    safe=['-c',f'safe.directory={checkout.resolve().as_posix()}']
    commit=subprocess.check_output(['git',*safe,'-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    changed=subprocess.check_output(['git',*safe,'-C',str(checkout),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if commit!=UPSTREAM_COMMIT or changed:
        raise RuntimeError('GVHMR source differs from the pinned clean release; preserve and inspect it')
    return dict(commit=commit,path=str(checkout.resolve()),tracked_changes=False)


def preflight(checkpoints,body_models,inference=True,video=False,moving_camera=False):
    if inference and not shutil.which('ffprobe'):
        native=HERE/'runtime/ffmpeg/bin'
        if (native/'ffprobe.exe').is_file():
            os.environ['PATH']=str(native)+os.pathsep+os.environ.get('PATH','')
    missing_executables=['ffprobe'] if inference and not shutil.which('ffprobe') else []
    required=['numpy','scipy','torch','smplx','gvhmr']
    if inference: required+=['av','cv2','ultralytics','yacs','lap']
    elif video: required+=['av','cv2']
    if inference and moving_camera: required+=['pycolmap']
    missing=[name for name in required if importlib.util.find_spec(name) is None]
    body=Path(body_models)/'smplx/SMPLX_NEUTRAL.npz'
    assets={'registered_smplx':dict(path=str(body),present=body.is_file())}
    if inference:
        assets.update({key:dict(path=str(Path(checkpoints)/key),expected_bytes=size,
            present=(Path(checkpoints)/key).is_file() and (Path(checkpoints)/key).stat().st_size==size)
            for key,size in WEIGHTS.items()})
    existing=Path(checkpoints)
    while not existing.exists():
        if existing.parent==existing: raise ValueError(f'Checkpoint storage is unavailable: {checkpoints}')
        existing=existing.parent
    free=shutil.disk_usage(existing).free
    needed=sum(value.get('expected_bytes',0) for value in assets.values() if not value['present'])
    return dict(ready=not missing and not missing_executables and all(value['present'] for value in assets.values()),
        missing_python_modules=missing,missing_executables=missing_executables,assets=assets,free_disk_bytes=free,
        missing_public_checkpoint_bytes=needed,enough_disk_for_missing_checkpoints=free>=needed,
        inference_tested=False,upstream_commit=UPSTREAM_COMMIT)


def load_motion(path):
    import numpy as np
    from adapters.native_body import parameters
    with np.load(path,allow_pickle=False) as archive:
        fps=float(archive['fps'])
        if not np.isfinite(fps) or fps<=0: raise ValueError('Motion FPS must be finite and positive')
        values={frame:parameters({key:archive[f'{frame}_{key}'] for key in
            ('body_pose','global_orient','transl','betas')}) for frame in ('camera','world')}
        extras={key:archive[key].copy() for key in ('intrinsics','kp2d','bbx_xys','betas_per_frame') if key in archive}
    if len(values['camera']['transl'])!=len(values['world']['transl']):
        raise ValueError('Camera/world motion frame counts differ')
    return values,fps,extras


def export_motion(motion_path,output,retarget=False,standard=False):
    import numpy as np
    import torch
    from gvhmr.utils.smplx_utils import make_smplx
    from adapters.native_body import PARENTS,NAMES,CAMERA_TO_Y_UP,export_bvh,read_written
    from adapters.character_rig import MODEL_IDS,model_geometry,export_character
    frames,fps,extras=load_motion(motion_path)
    body=make_smplx('supermotion').to('cpu').eval()
    np.testing.assert_array_equal(body.bm.parents[:22].cpu().numpy(),PARENTS)
    raw_joints={}
    geometry={}
    checks={}
    with torch.inference_mode():
        for frame,params in frames.items():
            rest=body.get_skeleton(torch.tensor(params['betas'][:1],dtype=torch.float32))[0].numpy()
            chunks=[]
            count=len(params['transl'])
            for start in range(0,count,16):
                batch={key:torch.tensor((np.broadcast_to(value,(count,10)) if key=='betas' else value)[start:start+16],dtype=torch.float32)
                       for key,value in params.items()}
                chunks.append(body(**batch).joints[:,:55].cpu().numpy().copy())
            full_raw=np.concatenate(chunks)
            raw=full_raw[:,:22]
            basis=CAMERA_TO_Y_UP if frame=='camera' else np.eye(3)
            check=export_bvh(params,rest,fps,output/f'{frame}.bvh',basis=basis)
            actual,_,_=read_written(output/f'{frame}.bvh')
            error=float(np.max(np.linalg.norm(actual-raw@basis.T,axis=-1)))
            if error>1e-4: raise RuntimeError(f'{frame}: native body/BVH discrepancy {error:g}m')
            check['maximum_smplx_written_difference_m']=error
            check['root_reanchored']=False
            check['pose_filtering_added']=False
            check['body_joints']=22
            character_path=output/('camera_character_diagnostic_m.bvh' if frame=='camera' else 'world_character_m.bvh')
            character_geometry=model_geometry(body,params['betas'][0])
            character,character_joints=export_character(params,character_geometry,fps,character_path,basis)
            character_error=float(np.max(np.linalg.norm(character_joints-full_raw[:,MODEL_IDS]@basis.T,axis=-1)))
            if character_error>1e-4: raise RuntimeError(f'{frame}: character/model discrepancy {character_error:g}m')
            character['maximum_smplx_written_difference_m']=character_error
            character['coordinate_frame']='camera origin; not world ground' if frame=='camera' else 'native GVHMR world'
            check['character_rig']=character
            checks[frame]=check
            raw_joints[frame]=raw
            geometry[f'{frame}_rest']=rest
            geometry[f'{frame}_betas']=params['betas'][0]
            geometry[f'{frame}_character_joints']=full_raw[:,MODEL_IDS]
            geometry['character_names']=np.array(character_geometry[0])
            if retarget or standard:
                from adapters.retarget_rig import export_retarget,export_reference
                target_path=output/('camera_retarget_diagnostic_m.bvh' if frame=='camera' else 'world_retarget_m.bvh')
                target,target_rig=export_retarget(params,character_geometry,fps,target_path,basis,standard=standard)
                if standard and frame=='world':target['reference_pose']=export_reference(target_rig,fps,output/'reference_tpose_m.bvh')
                checks[frame]['retarget_rig']=target
                geometry[f'{frame}_retarget_heads']=target_rig['heads']
                geometry[f'{frame}_retarget_tails']=target_rig['tails']
                geometry['retarget_names']=np.array(target_rig['names'])
    np.savez_compressed(output/'raw_body_joints.npz',**raw_joints,fps=fps,names=np.array(NAMES),**extras)
    np.savez_compressed(output/'body_geometry.npz',**geometry,parents=PARENTS,names=np.array(NAMES))
    (output/'character_rig.json').write_text(json.dumps({frame:value['character_rig'] for frame,value in checks.items()},indent=2)+'\n',encoding='utf-8')
    if retarget or standard:
        (output/'retarget_rig.json').write_text(json.dumps({frame:value['retarget_rig'] for frame,value in checks.items()},indent=2)+'\n',encoding='utf-8')
        import csv
        with (output/'retarget_bone_map.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream);writer.writerow(['source_bone','mixamo_target_example','notes'])
            for name in checks['world']['retarget_rig']['names']:
                writer.writerow([name,'' if name=='SpineBase' else 'mixamorig:'+name,
                    'IGNORE identity connection' if name=='SpineBase' else 'Check the actual target bone name/reference pose'])
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,help='Original source video; required for inference and comparisons')
    parser.add_argument('--motion',type=Path,help='Existing unmodified GVHMR MotionResult NPZ; skips inference')
    parser.add_argument('--output',type=Path,help='Fresh output directory; existing nonempty directory is rejected')
    parser.add_argument('--checkpoints',type=Path,default=Path(os.getenv('GVHMR_CHECKPOINTS',HERE/'assets/checkpoints')))
    parser.add_argument('--body-models',type=Path,default=Path(os.getenv('GVHMR_BODY_MODELS',HERE/'assets/checkpoints/body_models')))
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu',help='Preprocessing device; motion/body evaluation use CPU')
    parser.add_argument('--camera',choices=('static','moving'),default='static',help='Moving camera uses upstream SimpleVO')
    parser.add_argument('--intrinsics',type=Path,help='Measured intrinsics for the upright staged image grid')
    parser.add_argument('--preflight',action='store_true',help='Report dependencies/assets without downloading or loading models')
    rig_options=parser.add_mutually_exclusive_group()
    rig_options.add_argument('--retarget-rig',action='store_true',help='Also export the rigid-foot 51-joint candidate')
    rig_options.add_argument('--standard-rig',action='store_true',help='Also export 52-joint Mixamo-style rig with ToeBase and separate T-pose reference')
    args=parser.parse_args()
    os.environ['GVHMR_CHECKPOINTS']=str(args.checkpoints.resolve())
    os.environ['GVHMR_BODY_MODELS']=str(args.body_models.resolve())
    os.environ['GVHMR_DEVICE']=args.device
    os.environ['GVHMR_PREDICT_DEVICE']='cpu'
    os.environ['GVHMR_NO_MODEL_CACHE']='1'
    os.environ['GVHMR_DISABLE_TF32']='1'
    report=preflight(args.checkpoints,args.body_models,inference=args.motion is None,
        video=bool(args.video),moving_camera=args.camera=='moving')
    if args.preflight:
        print(json.dumps(report,indent=2))
        return 0 if report['ready'] else 2
    if not args.video and not args.motion: parser.error('Supply --video or --motion')
    if not args.output: parser.error('--output must name a fresh run directory')
    for path in (args.video,args.motion,args.intrinsics):
        if path and not path.is_file(): parser.error(f'File not found: {path}')
    if not report['ready']:
        print(json.dumps(report,indent=2)); return 2
    if args.output.exists() and any(args.output.iterdir()): parser.error('Output directory is not empty; preserve prior runs')
    import torch
    torch.set_num_threads(4)
    if not args.motion and args.device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable; no silent CPU fallback')
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    manifest=dict(started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        status='running',upstream_commit=UPSTREAM_COMMIT,body_model_sha256=digest(args.body_models/'smplx/SMPLX_NEUTRAL.npz'),
        input_motion_external=bool(args.motion),source_video=str(args.video.resolve()) if args.video else None,
        source_video_sha256=digest(args.video) if args.video else None,
        device=dict(preprocessing=args.device if not args.motion else 'not run',motion='cpu',body='cpu'),
        camera=args.camera,model_accuracy_accepted=False,added_pose_postprocessing=False)
    manifest['timings_seconds']={}
    manifest['package_versions']={item.metadata['Name']:item.version for item in importlib.metadata.distributions()}
    try:
        manifest['upstream_checkout']=verify_upstream()
        staged=None
        detector_video=None
        if args.video:
            from video_timing import stage_video
            staged=output/'source_30fps.mp4'
            stage_started=time.perf_counter()
            manifest['timing']=stage_video(args.video,staged)
            manifest['timings_seconds']['video_staging']=time.perf_counter()-stage_started
        if args.motion:
            motion_path=output/'raw_motion.npz'
            shutil.copyfile(args.motion,motion_path)
            manifest['external_motion_sha256']=digest(args.motion)
            manifest['source_motion_correspondence']='unverified external artifact'
        else:
            import gvhmr
            from calibration import resolve_calibration,validate_pinhole_K
            from gvhmr.cli.demo import focal_mm_from_metadata
            intrinsics,focal,manifest['calibration']=resolve_calibration(args.video,args.intrinsics,
                manifest['timing'],output,focal_mm_from_metadata,moving=args.camera=='moving')
            calibration_path=manifest['calibration'].get('input_path')
            manifest['calibration']['input_sha256']=digest(calibration_path) if calibration_path else None
            if intrinsics:
                from gvhmr.utils.intrinsics import load_intrinsics_file
                width,height=manifest['timing']['staged_size']
                K=load_intrinsics_file(intrinsics,length=manifest['timing']['model_frames'],width=width,height=height)
                manifest['calibration']['pinhole_validation']=validate_pinhole_K(K.numpy())
            weights=json.loads((HERE/'CHECKPOINT_SOURCE.json').read_text())
            manifest['checkpoint_sha256']={key:digest(args.checkpoints/key) for key in WEIGHTS}
            for asset in weights['files']:
                key=asset['rfilename']
                if manifest['checkpoint_sha256'][key]!=asset['lfs']['sha256']:
                    raise ValueError(f'Checkpoint differs from pinned released weights: {key}')
            stage_started=time.perf_counter()
            pipe=gvhmr.pipeline('human-motion-recovery',device=args.device,
                ckpt_path=args.checkpoints/'gvhmr/gvhmr_siga24_release.ckpt',
                detector='yolo',pose2d='vitpose',backbone='hmr2',camera='simplevo')
            manifest['timings_seconds']['pipeline_loading']=time.perf_counter()-stage_started
            stage_started=time.perf_counter()
            result=pipe(staged,static_camera=args.camera=='static',world_from_incam=False,
                render=False,output_dir=output/'model',intrinsics=intrinsics,f_mm=focal,
                set_overrides=['pose2d.batch_size=1','backbone.batch_size=1'])
            manifest['timings_seconds']['video_preprocessing_and_motion_recovery']=time.perf_counter()-stage_started
            motion_path=result.save_npz(output/'raw_motion.npz')
            result.save(output/'raw_model_result.pt')
            from omegaconf import OmegaConf
            (output/'resolved_model_config.yaml').write_text(OmegaConf.to_yaml(result._cfg,resolve=True),encoding='utf-8')
            detector_video=Path(result.video_path)
            manifest['detector_input_video']=str(detector_video.resolve())
            manifest['detector_input_sha256']=digest(detector_video)
            manifest['intrinsics_input_sha256']=digest(args.intrinsics) if args.intrinsics else None
            manifest['upstream_postprocessing']='Released static-joint and IK processing retained; no extra refinement'
            manifest['world_from_incam']=False
        manifest['raw_motion_sha256']=digest(motion_path)
        if staged:
            import numpy as np
            recovered,motion_fps,_=load_motion(motion_path)
            if not np.isclose(motion_fps,30) or len(recovered['camera']['transl'])!=manifest['timing']['model_frames']:
                raise RuntimeError('Motion and staged source must share the same 30fps frame grid')
        stage_started=time.perf_counter()
        manifest['export']=export_motion(motion_path,output,standard=True) if args.standard_rig else export_motion(motion_path,output,retarget=True) if args.retarget_rig else export_motion(motion_path,output)
        manifest['timings_seconds']['native_body_evaluation_and_bvh_export']=time.perf_counter()-stage_started
        if staged:
            count=next(iter(manifest['export'].values()))['frames']
            if count!=manifest['timing']['model_frames']: raise RuntimeError('Motion/staged source frame counts differ')
            if digest(args.video)!=manifest['source_video_sha256']: raise RuntimeError('Source changed during run')
        if digest(motion_path)!=manifest['raw_motion_sha256']: raise RuntimeError('Raw motion was modified')
        manifest['status']='export verified'
        print(json.dumps(manifest,indent=2))
        return 0
    except BaseException as error:
        manifest.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        manifest['timings_seconds']['total']=time.perf_counter()-started
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__': sys.exit(main())
