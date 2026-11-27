"""Adapt native SMPL-X body parameters to the existing smpl2bvh serializer."""
from pathlib import Path
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from . import smpl2bvh_io

NAMES = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
         "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
         "neck", "left_collar", "right_collar", "head", "left_shoulder",
         "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
PARENTS = np.array([-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19])
CAMERA_TO_Y_UP = np.diag([1., -1., -1.])


def continuous_euler(matrices):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected")
        angles = Rotation.from_matrix(matrices.reshape(-1,3,3)).as_euler('ZXY', degrees=True).reshape(matrices.shape[:2]+(3,))
    for f in range(1, len(angles)):
        for j in range(angles.shape[1]):
            prev = angles[f-1,j]
            value = angles[f,j]
            if abs(abs(value[1])-90) < 1e-7:
                sign = np.sign(value[1])
                residual = (value[0]+sign*value[2]-prev[0]-sign*prev[2]+180)%360-180
                value = np.array([prev[0]+residual/2, value[1], prev[2]+sign*residual/2])
                angles[f,j] = prev+(value-prev+180)%360-180
            else:
                alternate = value+np.array([180, 0, 180])
                alternate[1] = 180-value[1] if value[1] >= 0 else -180-value[1]
                candidates = prev+(np.stack((value,alternate))-prev+180)%360-180
                angles[f,j] = candidates[np.argmin(np.sum((candidates-prev)**2, axis=-1))]
    return angles


def parameters(params):
    arrays = {key: np.asarray(params[key], dtype=np.float64) for key in ('body_pose','global_orient','transl','betas')}
    frames = len(arrays['transl'])
    if not frames or arrays['transl'].shape != (frames,3) or arrays['global_orient'].shape != (frames,3):
        raise ValueError('Translation/orientation must be nonempty (frames,3) arrays')
    if arrays['body_pose'].shape != (frames,63):
        raise ValueError('Expected SMPL-X 21-joint body_pose (frames,63)')
    if arrays['betas'].shape not in ((frames,10),(1,10)):
        raise ValueError('Expected constant recovered body shape with ten betas')
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('Motion parameters contain nonfinite values')
    if not np.allclose(arrays['betas'], arrays['betas'][0], atol=1e-6, rtol=0):
        raise ValueError('A fixed BVH skeleton cannot silently average frame-varying shape')
    return arrays


def native_matrices(params, rest, basis):
    arrays = parameters(params)
    rest = np.asarray(rest, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    if rest.shape != (22,3) or not np.isfinite(rest).all():
        raise ValueError('Native rest skeleton must be finite (22,3)')
    if basis.shape != (3,3) or not np.allclose(basis.T@basis,np.eye(3),atol=1e-8) or not np.isclose(np.linalg.det(basis),1):
        raise ValueError('Coordinate basis must be a proper rotation')
    pose = np.concatenate((arrays['global_orient'][:,None], arrays['body_pose'].reshape(-1,21,3)), axis=1)
    matrices = Rotation.from_rotvec(pose.reshape(-1,3)).as_matrix().reshape(-1,22,3,3)
    matrices[:,0] = basis @ matrices[:,0]
    root = (arrays['transl']+rest[0]) @ basis.T
    offsets = rest-rest[PARENTS]
    offsets[0] = 0
    if np.any(np.linalg.norm(offsets[1:],axis=-1) < 1e-10):
        raise ValueError('Native skeleton contains a zero-length body segment')
    return matrices, root, offsets


def forward_kinematics(matrices, root, offsets, parents=PARENTS):
    positions = np.empty(matrices.shape[:2]+(3,))
    world = np.empty_like(matrices)
    positions[:,0], world[:,0] = root, matrices[:,0]
    for j in range(1, len(parents)):
        parent = parents[j]
        world[:,j] = world[:,parent] @ matrices[:,j]
        positions[:,j] = positions[:,parent]+np.einsum('fij,j->fi',world[:,parent],offsets[j])
    return positions


def read_written(path):
    text = Path(path).read_text()
    expected = int(next(line.split(':',1)[1] for line in text.splitlines() if line.startswith('Frames:')))
    motion = text.split('Frame Time:',1)[1].split('\n',1)[1].strip().splitlines()
    if len(motion) != expected or expected < 1:
        raise ValueError('BVH frame header differs from actual rows')
    data = smpl2bvh_io.load(str(path))
    if not np.isfinite(data['rotations']).all() or not np.isfinite(data['positions']).all():
        raise ValueError('Written BVH has nonfinite channels')
    mats = Rotation.from_euler(data['order'].upper(),data['rotations'].reshape(-1,3),degrees=True).as_matrix().reshape(expected,22,3,3)
    positions = forward_kinematics(mats, (data['positions'][:,0]+data['offsets'][0])/100,
                                   data['offsets']/100, data['parents'])
    indices = [data['names'].index(name) for name in NAMES]
    return positions[:,indices], mats[:,indices], 1/data['frametime']


def export_bvh(params, rest, fps, path, basis=np.eye(3)):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FPS must be finite and positive')
    matrices, root, offsets = native_matrices(params,rest,basis)
    positions = np.broadcast_to(offsets*100, root.shape[:1]+offsets.shape).copy()
    positions[:,0] = root*100
    path.parent.mkdir(parents=True,exist_ok=True)
    smpl2bvh_io.save(str(path),dict(rotations=continuous_euler(matrices),positions=positions,
        offsets=offsets*100,parents=PARENTS,names=NAMES,order='zxy',frametime=1/fps))
    lines = path.read_text().splitlines()
    lines = [f'Frame Time: {1/fps:.12f}' if line.startswith('Frame Time:') else line for line in lines]
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    written, read_matrices, read_fps = read_written(path)
    intended = forward_kinematics(matrices,root,offsets)
    error = float(np.max(np.linalg.norm(written-intended,axis=-1)))
    if error > 1e-4 or not np.allclose(read_matrices,matrices,atol=1e-7,rtol=0) or not np.isclose(read_fps,fps,atol=1e-7,rtol=0):
        raise RuntimeError(f'Written BVH failed native geometry/time gate: {error:g}m')
    return dict(frames=len(root),fps=read_fps,maximum_written_fk_difference_m=error,
                maximum_local_matrix_difference=float(np.max(np.abs(read_matrices-matrices))),
                coordinate_basis=np.asarray(basis).tolist(),source_accuracy_claimed=False)
