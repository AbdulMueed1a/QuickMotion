"""Joint heads and leaf endpoints from the actual written BVH."""
from pathlib import Path
import re
import numpy as np
from .character_rig import read_character


def graph(path):
    data,local,heads=read_character(path)
    world=local.copy()
    for j,parent in enumerate(data['parents']):
        if parent>=0:world[:,j]=world[:,parent]@local[:,j]
    names=data['names'].copy();parents=data['parents'].tolist();tracks=[heads]
    pattern=r'JOINT (\w+)\s*\{\s*OFFSET [^\n]+\s*CHANNELS [^\n]+\s*End Site\s*\{\s*OFFSET ([^\n]+)'
    for name,coordinates in re.findall(pattern,Path(path).read_text()):
        j=names.index(name);offset=np.array([float(v) for v in coordinates.split()])
        if offset.shape!=(3,) or not np.isfinite(offset).all():raise ValueError('Invalid written endpoint')
        tracks.append((heads[:,j]+np.einsum('fij,j->fi',world[:,j],offset))[:,None])
        names.append(name+'End');parents.append(j)
    return np.concatenate(tracks,axis=1),names,parents,1/data['frametime']

