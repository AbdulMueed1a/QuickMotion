"""Conventional reference rig; fixed bind corrections, no pose estimation."""
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation
from .native_body import NAMES,parameters,continuous_euler,forward_kinematics
from .character_rig import read_character
from . import smpl2bvh_io

BODY_NAMES=['Hips','LeftUpLeg','RightUpLeg','Spine','LeftLeg','RightLeg',
    'Spine1','LeftFoot','RightFoot','Spine2','LeftToeBase','RightToeBase','Neck','LeftShoulder',
    'RightShoulder','Head','LeftArm','RightArm','LeftForeArm','RightForeArm','LeftHand','RightHand']


def bind_rotation(target,source):
    target=np.asarray(target,dtype=float);source=np.asarray(source,dtype=float)
    if target.shape!=(3,) or source.shape!=(3,) or not np.isfinite([target,source]).all() or min(np.linalg.norm(target),np.linalg.norm(source))<1e-8:
        raise ValueError('Bind vectors must be finite nonzero XYZ')
    return Rotation.align_vectors([source/np.linalg.norm(source)],[target/np.linalg.norm(target)])[0].as_matrix()


def build(params,geometry,basis=np.eye(3),standard=False):
    arrays=parameters(params)
    if np.shape(basis)!=(3,3) or not np.allclose(basis.T@basis,np.eye(3),atol=1e-8) or not np.isclose(np.linalg.det(basis),1):
        raise ValueError('Rig coordinate basis must be a proper rotation')
    source_names,parents,offsets,mean,rest_root,endpoints=geometry
    if tuple(source_names[:22])!=NAMES or len(set(source_names))!=len(source_names):
        raise ValueError('Expected unique native SMPL-X character names/order')
    parents=np.asarray(parents);offsets=np.asarray(offsets)
    if len(source_names)!=52 or parents.shape!=(52,) or offsets.shape!=(52,3) or np.shape(mean)!=(52,3,3) or np.shape(rest_root)!=(3,):
        raise ValueError('Expected registered52-joint native character geometry')
    if not np.isfinite(parents).all() or not np.equal(parents,np.floor(parents)).all():raise ValueError('Parents must be integers')
    parents=parents.astype(int)
    if parents[0]!=-1 or any(p<0 or p>=j for j,p in enumerate(parents[1:],1)) or not np.isfinite(offsets).all() or not np.isfinite(rest_root).all():
        raise ValueError('Invalid native character hierarchy')
    if not np.isfinite(mean).all() or not np.allclose(mean.transpose(0,2,1)@mean,np.eye(3),atol=1e-7) or not np.allclose(np.linalg.det(mean),1,atol=1e-7):
        raise ValueError('Mean rotations must be proper rotations')
    for offset in endpoints.values():
        if np.shape(offset)!=(3,) or not np.isfinite(offset).all() or np.linalg.norm(offset)<1e-6:
            raise ValueError('Endpoints must be finite nonzero XYZ')
    count=len(arrays['transl'])
    local=np.broadcast_to(mean,(count,52,3,3)).copy()
    pose=np.concatenate((arrays['global_orient'][:,None],arrays['body_pose'].reshape(-1,21,3)),axis=1)
    local[:,:22]=Rotation.from_rotvec(pose.reshape(-1,3)).as_matrix().reshape(count,22,3,3)
    local[:,0]=basis@local[:,0]
    source_world=local.copy()
    for j in range(1,52):source_world[:,j]=source_world[:,parents[j]]@local[:,j]
    keep=list(range(52)) if standard else [j for j in range(52) if j not in (10,11)]
    lookup={old:new for new,old in enumerate(keep)}
    names=BODY_NAMES.copy()
    for name in source_names[22:]:
        side,finger=name.split('_');digit=finger[-1];finger=finger[:-1]
        names.append(side.title()+'Hand'+finger.title()+digit)
    names=[names[j] for j in keep]
    target_offsets=offsets[keep].copy()
    target_parents=np.array([-1 if j==0 else lookup[int(parents[j])] for j in keep])
    # Reference spine is a line; animated trunk rotations are retained.
    for j in (3,6,9,12,15):target_offsets[lookup[j],[0,2]]=0
    neck_height=target_offsets[lookup[12],1]
    for collar,arm in ((13,16),(14,17)):
        target_offsets[lookup[collar]]=(0,neck_height,0)
        target_offsets[lookup[arm]]=offsets[collar]+offsets[arm]-target_offsets[lookup[collar]]
    bind=np.tile(np.eye(3),(len(keep),1,1))
    for joint,child,axis in ((1,4,(0,-1,0)),(2,5,(0,-1,0)),(4,7,(0,-1,0)),(5,8,(0,-1,0)),
            (16,18,(1,0,0)),(17,19,(-1,0,0)),(18,20,(1,0,0)),(19,21,(-1,0,0))):
        target_offsets[lookup[child]]=np.array(axis)*np.linalg.norm(offsets[child])
        bind[lookup[joint]]=bind_rotation(target_offsets[lookup[child]],offsets[child])
    target_tips={lookup[j]:np.asarray(value).copy() for j,value in endpoints.items() if j in lookup}
    for ankle,toe in ((7,10),(8,11)):
        if standard:
            # Anatomical rest geometry is not an observed toe rotation. Using a
            # lateral BigToe surface marker to rotate the joint twists retargets.
            target_offsets[toe]=offsets[toe]
            target_tips[toe]=np.asarray(endpoints[toe]).copy()
            continue
        source_tip=offsets[toe]+endpoints[toe]
        target_tip=np.array([0.,source_tip[1],np.hypot(source_tip[0],source_tip[2])])
        target_tips[lookup[ankle]]=target_tip
        bind[lookup[ankle]]=bind_rotation(target_tip,source_tip)
    world=source_world[:,keep]@bind
    matrices=world.copy()
    for j in range(1,len(keep)):matrices[:,j]=world[:,target_parents[j]].transpose(0,2,1)@world[:,j]
    root=(arrays['transl']+rest_root)@basis.T
    heads=forward_kinematics(matrices,root,target_offsets,target_parents)
    native_heads=forward_kinematics(local,root,offsets,parents)
    legs=[0,1,2,4,5,7,8]+([10,11] if standard else [])
    error=float(np.linalg.norm(heads[:,[lookup[j] for j in legs]]-native_heads[:,legs],axis=-1).max())
    if error>1e-7:raise RuntimeError('Bind conversion changed lower-body positions')
    tails=[]
    for j in range(len(keep)):
        children=np.flatnonzero(target_parents==j)
        tail=heads[:,children].mean(axis=1) if len(children) else heads[:,j]+np.einsum('fij,j->fi',world[:,j],target_tips[j])
        tails.append(tail)
    differences={names[j]:float(np.linalg.norm(heads[:,j]-native_heads[:,old],axis=-1).max()) for j,old in enumerate(keep)}
    foot_tip_differences={names[lookup[ankle]]:float(np.linalg.norm(tails[lookup[toe] if standard else lookup[ankle]]-
        (native_heads[:,toe]+np.einsum('fij,j->fi',source_world[:,toe],endpoints[toe])),axis=-1).max())
        for ankle,toe in ((7,10),(8,11))}
    source_labels=[source_names[j] for j in keep]
    if standard:
        return dict(names=names,parents=target_parents,offsets=target_offsets,matrices=matrices,root=root,
            heads=heads,tails=np.stack(tails,axis=1),endpoints=target_tips,
            native_joint_displacement_m=differences,maximum_lower_body_difference_m=error,
            source_names=source_labels,rigid_foot_tip_displacement_m=foot_tip_differences)
    # A zero-offset joint with a nonzero child draws the missing pelvis-to-spine segment.
    names.insert(1,'SpineBase');source_labels.insert(1,'identity_pelvis_spine_connection')
    new_parents=np.r_[-1,0,[1 if names[j+1]=='Spine' else p+(p>0) for j,p in enumerate(target_parents[1:],1)]]
    target_offsets=np.insert(target_offsets,1,[0.,0,0],axis=0)
    matrices=np.concatenate((matrices[:,:1],np.broadcast_to(np.eye(3),(count,1,3,3)),matrices[:,1:]),axis=1)
    world=np.concatenate((world[:,:1],world[:,:1],world[:,1:]),axis=1)
    heads=np.concatenate((heads[:,:1],heads[:,:1],heads[:,1:]),axis=1)
    target_parents=new_parents.astype(int)
    target_tips={j+(j>0):offset for j,offset in target_tips.items()}
    tails=[]
    for j in range(len(names)):
        children=np.flatnonzero(target_parents==j)
        tails.append(heads[:,children].mean(axis=1) if len(children) else heads[:,j]+np.einsum('fij,j->fi',world[:,j],target_tips[j]))
    return dict(names=names,parents=target_parents,offsets=target_offsets,matrices=matrices,root=root,
        heads=heads,tails=np.stack(tails,axis=1),endpoints=target_tips,
        native_joint_displacement_m=differences,maximum_lower_body_difference_m=error,
        source_names=source_labels,rigid_foot_tip_displacement_m=foot_tip_differences)


def _write_rig(rig,fps,path):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    if not np.isfinite(fps) or fps<=0:raise ValueError('FPS must be positive')
    path.parent.mkdir(parents=True,exist_ok=True)
    positions=np.broadcast_to(rig['offsets'],rig['root'].shape[:1]+rig['offsets'].shape).copy();positions[:,0]=rig['root']
    smpl2bvh_io.save(str(path),dict(names=rig['names'],parents=rig['parents'],offsets=rig['offsets'],
        rotations=continuous_euler(rig['matrices']),positions=positions,order='zxy',frametime=1/fps))
    text=path.read_text()
    for j,offset in rig['endpoints'].items():
        pattern=r'(JOINT '+re.escape(rig['names'][j])+r'\s*\{\s*OFFSET [^\n]+\s*CHANNELS [^\n]+\s*End Site\s*\{\s*OFFSET )[^\n]+'
        text,count=re.subn(pattern,lambda match:match.group(1)+' '.join(f'{v:.9f}' for v in offset),text)
        if count!=1:raise RuntimeError('Serializer terminal format differs')
    path.write_text('\n'.join(f'Frame Time: {1/fps:.12f}' if line.startswith('Frame Time:') else line for line in text.splitlines())+'\n')
    data,matrices,heads=read_character(path);indices=[data['names'].index(n) for n in rig['names']]
    error=float(np.linalg.norm(heads[:,indices]-rig['heads'],axis=-1).max())
    if error>1e-4 or not np.allclose(matrices[:,indices],rig['matrices'],atol=1e-7,rtol=0) or abs(1/data['frametime']-fps)>1e-7:
        raise RuntimeError('Retarget BVH failed written geometry/rotation/time gate')
    return error


def export_reference(rig,fps,path):
    reference=dict(rig)
    reference['root']=rig['root'][:1].copy()
    reference['matrices']=np.tile(np.eye(3),(1,len(rig['names']),1,1))
    reference['heads']=forward_kinematics(reference['matrices'],reference['root'],rig['offsets'],rig['parents'])
    error=_write_rig(reference,fps,path)
    return dict(frames=1,reference_only=True,animation_frame_inserted=False,maximum_written_difference_m=error)


def export_retarget(params,geometry,fps,path,basis=np.eye(3),standard=False):
    if Path(path).exists():raise FileExistsError(path)
    rig=build(params,geometry,basis,standard=standard)
    error=_write_rig(rig,fps,path)
    report=dict(frames=len(rig['heads']),fps=fps,units='metres',joints=len(rig['names']),names=rig['names'],source_names=rig['source_names'],
        maximum_written_difference_m=error,maximum_lower_body_difference_m=rig['maximum_lower_body_difference_m'],
        native_joint_displacement_m=rig['native_joint_displacement_m'],toe_articulation_exported=standard,
        rigid_foot_tip_displacement_m=rig['rigid_foot_tip_displacement_m'],
        finger_animation_estimated=False,reference_spine_straight=True,helpers_exported=not standard,
        source_accuracy_accepted=False,root_reanchored=False,pose_filtering_added=False)
    report['retarget_ignore_bones']=[] if standard else ['SpineBase']
    report['profile']='mixamo_style_52' if standard else 'conventional_rigid_foot_51'
    if standard:report['foot_reference']='native anatomical offsets; no endpoint-derived ankle/toe bind rotation'
    return report,rig
