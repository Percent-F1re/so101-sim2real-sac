"""Opt-in, guarded source edits; run from project root. No hardware access."""
from pathlib import Path
import ast
import argparse
import shutil

ROOT = Path(__file__).resolve().parents[1]
EDITS = {
    'envs/soarm101_pickplace.py': [
        ('        evaluation_protocol: str = CUSTOM,', '        evaluation_protocol: str = CUSTOM,\n        home_arm: np.ndarray | None = None,'),
        ('        validate_environment_protocol(evaluation_protocol, locals())', '        validate_environment_protocol(evaluation_protocol, locals())\n        if home_arm is not None and evaluation_protocol != CUSTOM:\n            raise ValueError("custom HOME requires custom protocol")'),
        ('        self.qhi = self.model.jnt_range[self.arm_joint_ids, 1].copy()', '        self.qhi = self.model.jnt_range[self.arm_joint_ids, 1].copy()\n        self.home_arm = np.asarray(HOME_ARM if home_arm is None else home_arm, dtype=np.float64).copy()\n        if self.home_arm.shape != (5,) or not np.isfinite(self.home_arm).all() or np.any(self.home_arm < self.qlo) or np.any(self.home_arm > self.qhi):\n            raise ValueError("invalid HOME arm configuration")'),
        ('self.q_cmd = HOME_ARM.copy()', 'self.q_cmd = self.home_arm.copy()', 2),
        ('self.data.qpos[self.arm_qpos_ids] = HOME_ARM', 'self.data.qpos[self.arm_qpos_ids] = self.home_arm'),
    ],
    'src/common.py': [
        ("    p.add_argument('--scene',default=str(SCENE));", "    p.add_argument('--home-config',help='Verified simulation-only alignment HOME JSON')\n    p.add_argument('--scene',default=str(SCENE));"),
        ('    return SOArm101PickPlaceEnv(task=a.task,scene_path=a.scene,controller=controller or a.controller,', '    from src.real_alignment import home_config\n    return SOArm101PickPlaceEnv(task=a.task,scene_path=a.scene,controller=controller or a.controller,\n      home_arm=home_config(a),'),
        ("    return dict(schema=SCHEMA,robot='soarm101',scene_sha256=scene_digest(a.scene),task=a.task,", "    from src.real_alignment import home_config\n    home = home_config(a)\n    return dict(schema=SCHEMA,robot='soarm101',scene_sha256=scene_digest(a.scene),task=a.task,\n        **({'home_arm_rad': home.tolist()} if home is not None else {}),"),
        ("    c=meta['config'];expected=contract(a);skip={'max_steps','random_xy','target_direction','transfer_mm'}", "    c=meta['config'];expected=contract(a);skip={'max_steps','random_xy','target_direction','transfer_mm'}\n    if ('home_arm_rad' in c) != ('home_arm_rad' in expected):raise ValueError('checkpoint HOME contract mismatch; supply matching --home-config')"),
    ]
}

def transform(text, edits):
    for old,new,*count in edits:
        n = count[0] if count else 1
        if text.count(old) != n:
            raise ValueError(f'Unexpected source layout for {old!r}; expected {n} occurrences. No files changed.')
        text=text.replace(old,new,n)
    ast.parse(text)
    return text

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    changes={}
    for name,edits in EDITS.items():
        path=ROOT/name; old=path.read_text(encoding='utf8')
        if all(new in old for _,new,*_ in edits):
            print('Already installed:',name);continue
        changes[path]=(old,transform(old,edits))
    if a.check:
        print('Source layout check passed. No files changed.');return
    backup=ROOT/'alignment_r2_original_sources'
    for path,(old,new) in changes.items():
        dst=backup/path.relative_to(ROOT)
        if dst.exists() and dst.read_text(encoding='utf8')!=old:raise RuntimeError(f'Backup conflict: {dst}; no files changed')
    for path,(old,new) in changes.items():
        dst=backup/path.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copy2(path,dst)
    for path,(old,new) in changes.items():
        tmp=path.with_suffix('.r2.tmp');tmp.write_text(new,encoding='utf8');tmp.replace(path);print('Patched:',path.relative_to(ROOT))
    print('Original source backups:',backup)
if __name__=='__main__':main()
