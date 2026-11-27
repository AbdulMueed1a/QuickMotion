"""Connected display skeleton; native motion plus explicitly unestimated hands."""
from pathlib import Path
import re
import numpy as np
from scipy.spatial.transform import Rotation
from . import smpl2bvh_io
from .native_body import parameters, continuous_euler, forward_kinematics

MODEL_IDS = np.r_[0:22, 25:55]
DISPLAY_CONTROL_LENGTH_M = .002


def expand_rig(names, parents, offsets, matrices, endpoints):
    """Identity branch connectors preserve native joints and avoid zero-length bones."""
    parents = np.asarray(parents)
    if parents.shape != (len(names),) or not np.isfinite(parents).all() or not np.equal(parents, np.floor(parents)).all():
        raise ValueError('Parents must contain one integer for every native joint')
    parents = parents.astype(int)
    if parents[0] != -1 or any(p < 0 or p >= j for j, p in enumerate(parents[1:], 1)):
        raise ValueError('Rig needs one root and topologically ordered parents')
    if len(set(names)) != len(names) or any(name.startswith('__') for name in names):
        raise ValueError('Native joint names must be unique and reserve __ for display helpers')
    if matrices.shape[1:] != (len(names), 3, 3) or offsets.shape != (len(names), 3):
        raise ValueError('Rig geometry dimensions differ')
    if not np.isfinite(matrices).all() or not np.isfinite(offsets).all():
        raise ValueError('Rig geometry must be finite')
    children = [np.flatnonzero(parents == j).tolist() for j in range(len(names))]
    result = dict(names=[], parents=[], offsets=[], matrices=[], native_indices=np.empty(len(names), dtype=int),
                  segments=[], hidden_bones=[], control_bones=[])
    identity = np.broadcast_to(np.eye(3), (len(matrices), 3, 3))

    def add(label, parent, offset, rotation):
        index = len(result['names'])
        result['names'].append(label); result['parents'].append(parent)
        result['offsets'].append(offset); result['matrices'].append(rotation)
        return index

    def visit(j, parent, attachment_offset=None):
        index = add(names[j], parent, offsets[j] if attachment_offset is None else attachment_offset, matrices[:, j])
        result['native_indices'][j] = index
        branching = len(children[j]) > 1
        junction = np.zeros(3)
        if branching:
            direction = offsets[children[j]].sum(axis=0)
            if np.linalg.norm(direction) < 1e-8:
                direction = offsets[children[j][0]]
            if np.linalg.norm(direction) < 1e-8:
                raise ValueError('Branch needs a nonzero anatomical segment')
            junction = direction/np.linalg.norm(direction)*DISPLAY_CONTROL_LENGTH_M
            result['control_bones'].append(names[j])
        for child in children[j]:
            attachment = index
            bone = names[j]
            if branching:
                bone = f'__segment_{names[j]}_{names[child]}'
                attachment = add(bone, index, junction, identity)
                if child == children[j][0]:
                    result['segments'].append((names[j], names[j], bone))
            result['segments'].append((bone, bone if branching else names[j], names[child]))
            # R*c + R*(offset-c) leaves each recovered native head unchanged.
            visit(child, attachment, offsets[child]-junction)
        if not children[j]:
            if j not in endpoints:
                raise ValueError(f'Missing template endpoint for {names[j]}')
            offset = np.asarray(endpoints[j], dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) < 1e-6:
                raise ValueError('Template endpoint must have a finite nonzero offset')
            label = f'__tip_{names[j]}'
            add(label, index, offset, identity)
            result['hidden_bones'].append(label)
            result['control_bones'].append(label)
            result['segments'].append((names[j], names[j], label))

    visit(0, -1)
    if len(set(result['native_indices'])) != len(names):
        raise ValueError('Rig traversal did not visit every native joint')
    result['parents'] = np.array(result['parents'])
    result['offsets'] = np.array(result['offsets'])
    result['matrices'] = np.stack(result['matrices'], axis=1)
    return result


def model_geometry(body, betas):
    """Shape-only rest joints, mean hand rotations and model-derived leaf tips."""
    import torch
    from smplx.joint_names import JOINT_NAMES
    from smplx.vertex_ids import vertex_ids
    bm = body.bm
    with torch.inference_mode():
        beta = torch.tensor(np.asarray(betas).reshape(1, 10), dtype=torch.float32)
        vertices = bm.v_template + torch.einsum('d,vcd->vc', beta[0], bm.shapedirs[:, :, :10])
        rest = (bm.J_regressor @ vertices).cpu().numpy().astype(float)
        mean = bm.pose_mean.cpu().numpy().reshape(55, 3).astype(float)
        neutral = body(betas=beta)
        surface = neutral.vertices[0].cpu().numpy()
        joints = neutral.joints[0, :55].cpu().numpy()
    if not np.allclose(mean[:25], 0):
        raise ValueError('Unexpected non-hand model pose mean')
    full_parents = bm.parents.cpu().numpy()
    names = [JOINT_NAMES[j] for j in MODEL_IDS]
    lookup = {int(old): new for new, old in enumerate(MODEL_IDS)}
    parents = np.array([-1 if old == 0 else lookup[int(full_parents[old])] for old in MODEL_IDS])
    offsets = rest[MODEL_IDS] - rest[MODEL_IDS[np.maximum(parents, 0)]]
    offsets[0] = 0
    mean_matrices = Rotation.from_rotvec(mean[MODEL_IDS]).as_matrix()
    world = mean_matrices.copy()
    for j in range(1, len(parents)):
        world[j] = world[parents[j]] @ mean_matrices[j]
    tips = dict(left_foot='LBigToe', right_foot='RBigToe')
    for side, prefix in [('left', 'l'), ('right', 'r')]:
        tips.update({f'{side}_{finger}3': f'{prefix}{finger}'
                     for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')})
    # Head tip is geometry from the registered template, not an observed landmark.
    head_vertices = np.flatnonzero(bm.lbs_weights[:, 15].cpu().numpy() > .5)
    if not len(head_vertices):
        raise ValueError('Registered model has no head-weighted surface vertices')
    head_tip = head_vertices[np.argmax(surface[head_vertices, 1])]
    endpoints = {}
    for j, old in enumerate(MODEL_IDS):
        if j not in parents:
            vertex = head_tip if names[j] == 'head' else vertex_ids['smplx'][tips[names[j]]]
            endpoints[j] = world[j].T @ (surface[vertex] - joints[old])
    return names, parents, offsets, mean_matrices, rest[0], endpoints


def read_character(path):
    text = Path(path).read_text()
    frames = int(next(line.split(':')[1] for line in text.splitlines() if line.startswith('Frames:')))
    rows = text.split('Frame Time:', 1)[1].split('\n', 1)[1].strip().splitlines()
    if frames < 1 or len(rows) != frames:
        raise ValueError('BVH frame header differs from actual rows')
    data = smpl2bvh_io.load(str(path))
    matrices = Rotation.from_euler(data['order'].upper(), data['rotations'].reshape(-1, 3),
        degrees=True).as_matrix().reshape(frames, len(data['names']), 3, 3)
    root = data['positions'][:, 0] + data['offsets'][0]
    if not np.isfinite(root).all() or not np.isfinite(data['offsets']).all():
        raise ValueError('Written character has nonfinite geometry')
    return data, matrices, forward_kinematics(matrices, root, data['offsets'], data['parents'])


def export_character(params, geometry, fps, path, basis=np.eye(3)):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    arrays = parameters(params)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FPS must be finite and positive')
    if np.shape(basis) != (3, 3) or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(basis), 1):
        raise ValueError('Coordinate basis must be a proper rotation')
    names, parents, offsets, mean, rest_root, endpoints = geometry
    rest_root = np.asarray(rest_root)
    if rest_root.shape != (3,) or not np.isfinite(rest_root).all() or np.shape(mean) != (len(names), 3, 3):
        raise ValueError('Model root must be finite XYZ and mean pose must cover every joint')
    matrices = np.broadcast_to(mean, (len(arrays['transl']),) + mean.shape).copy()
    pose = np.concatenate((arrays['global_orient'][:, None], arrays['body_pose'].reshape(-1, 21, 3)), axis=1)
    matrices[:, :22] = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    matrices[:, 0] = basis @ matrices[:, 0]
    root = (arrays['transl'] + rest_root) @ basis.T
    rig = expand_rig(names, parents, offsets, matrices, endpoints)
    positions = np.broadcast_to(rig['offsets'], root.shape[:1] + rig['offsets'].shape).copy()
    positions[:, 0] = root
    path.parent.mkdir(parents=True, exist_ok=True)
    smpl2bvh_io.save(str(path), dict(rotations=continuous_euler(rig['matrices']), positions=positions,
        offsets=rig['offsets'], parents=rig['parents'], names=rig['names'], order='zxy', frametime=1/fps))
    # Standard End Sites prevent Blender's 10cm fallback on otherwise zero-length tips.
    text, count = re.subn(r'(End Site\s*\{\s*OFFSET )0\.000000 0\.000000 0\.000000',
        rf'\g<1>0.000000 {DISPLAY_CONTROL_LENGTH_M:.6f} 0.000000', path.read_text())
    if count != len(endpoints):
        raise RuntimeError('Premade serializer leaf format differs; inspect before exporting')
    lines = text.splitlines()
    path.write_text('\n'.join(f'Frame Time: {1/fps:.12f}' if line.startswith('Frame Time:') else line
        for line in lines) + '\n', encoding='utf-8')
    data, read_matrices, actual = read_character(path)
    indices = [data['names'].index(name) for name in rig['names']]
    intended = forward_kinematics(rig['matrices'], root, rig['offsets'], rig['parents'])
    error = float(np.max(np.linalg.norm(actual[:, indices] - intended, axis=-1)))
    if error > 1e-4 or not np.allclose(read_matrices[:, indices], rig['matrices'], atol=1e-7, rtol=0) or abs(1/data['frametime']-fps) > 1e-7:
        raise RuntimeError(f'Character BVH geometry/time discrepancy: {error:g}m')
    return dict(frames=len(root), fps=fps, units='metres', native_joints=len(names),
        maximum_written_fk_difference_m=error, finger_animation_estimated=False,
        hands='Registered SMPL-X fixed mean pose, following recovered wrists',
        endpoints='Registered neutral model surface markers; display geometry only',
        root_reanchored=False, pose_filtering_added=False, source_accuracy_claimed=False,
        segments=rig['segments'], hidden_bones=rig['hidden_bones'], control_bones=rig['control_bones'],
        display_control_length_m=DISPLAY_CONTROL_LENGTH_M), actual[:, [data['names'].index(n) for n in names]]
