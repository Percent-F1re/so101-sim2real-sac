"""Explicit simulation-only HOME contract. Not a calibrated hardware mapping."""
import json
from pathlib import Path
import numpy as np

ARM_NAMES=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')
ORIGINAL_SCENE_SHA='71ca921809c0b6fba80999b9b1a13a0b8c67dbd225fa8df1ade2eb97fe1a04bd'
MODEL_SHA='ce2d5c2c54c5a4b78d32d62d59652063234edaed78566902710373039e8172a6'
ORIGINAL_HOME=np.array([-.0472,-1.3610,-1.4193,-1.5381,1.6392])
BASE_OLD='<body name="base" childclass="so101_new_calib" pos=".46 0 .10">'
BASE_NEW='<body name="base" childclass="so101_new_calib" pos=".46 0 .10" quat="0 0 0 1">'

def rotated_xml(text):
    if text.count(BASE_OLD)!=1:raise ValueError('Expected original base tag exactly once')
    return text.replace(BASE_OLD,BASE_NEW,1)

def check_scene_pair(original, rotated):
    from src.common import scene_digest
    original,rotated=Path(original),Path(rotated)
    if scene_digest(original)!=ORIGINAL_SCENE_SHA:raise ValueError('Historical source scene + assets mismatch')
    if original.resolve()==rotated.resolve() or original.parent.resolve()!=rotated.parent.resolve():raise ValueError('Use different XML filenames in the same mesh directory')
    if rotated.read_text(encoding='utf8')!=rotated_xml(original.read_text(encoding='utf8')):raise ValueError('Rotated XML must differ only by the base quaternion; see README')
    return scene_digest(rotated)

def home_config(a):
    p=getattr(a,'home_config',None)
    if p is None:return None
    from src.common import scene_digest
    if getattr(a,'protocol','custom')!='custom':raise ValueError('Use --protocol custom for aligned HOME')
    cfg=json.loads(Path(p).read_text(encoding='utf8'))
    if cfg.get('schema')!='so101_alignment_home_v1' or cfg.get('simulation_home_validated') is not True:raise ValueError('HOME solver validation missing or failed')
    if cfg.get('scene_sha256')!=scene_digest(a.scene):raise ValueError('HOME config / scene digest mismatch')
    if cfg.get('joint_names')!=list(ARM_NAMES):raise ValueError('HOME joint order mismatch')
    q=np.asarray(cfg['home_arm_rad'],dtype=float)
    if q.shape!=(5,) or not np.isfinite(q).all():raise ValueError('Invalid HOME')
    return q
