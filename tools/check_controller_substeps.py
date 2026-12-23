"""Read-only 2 ms audit of the V1.2.3/V1.2.4 tracking experiment.

Delegates trajectory generation, completion, safety checks and controller
selection to tools.check_controller_tracking. No extra simulation steps.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

JOINTS = ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')


def install_audit(env, rows):
    original = env._apply_ik
    def audited():
        q = env.data.qpos[env.arm_qpos_ids].copy()
        v = env.data.qvel[env.arm_dof_ids].copy()
        before = env.q_cmd.copy()
        ref = env.hand_target.copy()
        hand, _ = env._pose()
        hand = hand.copy()
        t = float(env.data.time)
        original()
        after = env.q_cmd.copy()
        dq = (after-before)/env.dt
        row = dict(substep=len(rows), sim_time_s=t, dt_s=float(env.dt),
                   frame_skip=int(env.frame_skip), speed_limit_rad_s=float(env.joint_speed_rad_s),
                   tcp_error_mm=float(1000*np.linalg.norm(ref-hand)),
                   measured_outside_rad=float(np.max(np.maximum(np.maximum(env.qlo-q,q-env.qhi),0.))),
                   command_outside_rad=float(np.max(np.maximum(np.maximum(env.qlo-after,after-env.qhi),0.))))
        for i,name in enumerate(JOINTS):
            row.update({f'{name}_q_rad':float(q[i]), f'{name}_qvel_rad_s':float(v[i]),
                        f'{name}_cmd_before_rad':float(before[i]), f'{name}_cmd_after_rad':float(after[i]),
                        f'{name}_cmd_velocity_rad_s':float(dq[i])})
        rows.append(row)
    env._apply_ik = audited


def stats(rows):
    if not rows:
        return {'samples':0}
    cmd=np.array([[r[f'{j}_cmd_velocity_rad_s'] for j in JOINTS] for r in rows])
    vel=np.array([[r[f'{j}_qvel_rad_s'] for j in JOINTS] for r in rows])
    lim=np.array([r['speed_limit_rad_s'] for r in rows])
    near=np.abs(cmd)>=lim[:,None]-1e-5
    # Only adjacent original substeps within the same leg and phase.
    adjacent=np.array([b['substep']==a['substep']+1 and a['leg']==b['leg'] and a['phase']==b['phase']
                       for a,b in zip(rows,rows[1:])],dtype=bool)
    # Sign reversal with both command magnitudes >= half the configured limit.
    flip=(cmd[:-1]*cmd[1:]<0)&(np.abs(cmd[:-1])>=.5*lim[:-1,None])&(np.abs(cmd[1:])>=.5*lim[1:,None])
    flip &= adjacent[:,None]
    # Continuous metric detects smaller oscillations hidden by the 0.4 rad/s threshold.
    dv=np.diff(cmd,axis=0)[adjacent]
    return dict(samples=len(rows),near_bound_any_calls=int(near.any(axis=1).sum()),
                near_bound_any_fraction=float(near.any(axis=1).mean()),
                max_command_speed_rad_s=float(np.abs(cmd).max()),max_measured_speed_rad_s=float(np.abs(vel).max()),
                max_measured_outside_rad=max(r['measured_outside_rad'] for r in rows),
                max_command_outside_rad=max(r['command_outside_rad'] for r in rows),
                measured_speed_over_limit_samples=int((np.abs(vel)>lim[:,None]+1e-6).any(axis=1).sum()),
                adjacent_pairs=int(adjacent.sum()),
                joints={j:dict(near_bound_fraction=float(near[:,i].mean()),
                               command_rms_rad_s=float(np.sqrt(np.mean(cmd[:,i]**2))),
                               measured_rms_rad_s=float(np.sqrt(np.mean(vel[:,i]**2))),
                               high_amplitude_sign_reversals=int(flip[:,i].sum()),
                               reversal_fraction=float(flip[:,i].sum()/adjacent.sum()) if adjacent.any() else None,
                               adjacent_command_delta_speed_rms_rad_s=float(np.sqrt(np.mean(dv[:,i]**2))) if len(dv) else None,
                               adjacent_command_delta_speed_max_rad_s=float(np.max(np.abs(dv[:,i]))) if len(dv) else None)
                        for i,j in enumerate(JOINTS)})


def save_audit(out, name, rows):
    path=out/(name+'_tracking.csv')
    ticks=[]
    if path.exists():
        with path.open(newline='',encoding='utf8') as f:
            ticks=list(csv.DictReader(f))
    for r in rows:
        k=r['substep']//r['frame_skip']
        if k<len(ticks):
            tick=ticks[k]
            r.update(leg=int(tick['leg']),tick=int(tick['tick']),phase=tick['phase'])
        else:
            r.update(leg=-1,tick=-1,phase='unclassified')
    if rows:
        with (out/(name+'_substeps.csv')).open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    expected=len(ticks)*rows[0]['frame_skip'] if rows else 0
    result=dict(controller=name,completed_control_ticks=len(ticks),recorded_substeps=len(rows),
                expected_completed_substeps=expected,exact_count_match=len(rows)==expected,
                all=stats(rows),move=stats([r for r in rows if r['phase']=='move']),
                hold=stats([r for r in rows if r['phase']=='hold']),
                unclassified=stats([r for r in rows if r['phase']=='unclassified']))
    return result


def main():
    from tools import check_controller_tracking as tracking
    from src.lerobot_qp_bridge import QP_ADAPTER
    if QP_ADAPTER not in ('command_anchored_v123','command_anchored_v124'):
        raise RuntimeError('Unsupported QP adapter for substep audit')
    original=tracking.make_env
    captures={};out=None
    def make_env(a,**kwargs):
        nonlocal out
        env=original(a,**kwargs)
        out=Path(a.out)
        name=kwargs.get('controller') or a.controller
        if name in captures:
            env.close();raise RuntimeError('duplicate controller in audit')
        rows=[];captures[name]=rows
        install_audit(env,rows)
        return env
    tracking.make_env=make_env
    try:
        tracking.main()
    finally:
        tracking.make_env=original
        if out is not None:
            report={'diagnostic_only':True,'sample_timing':'pre-physics-step measured state; post-IK command',
                    'phase_definition':'same control-tick labels as original tracking CSV',
                    'sign_reversal_definition':'adjacent substeps, same leg and phase, both magnitudes >= half speed limit',
                    'results':[save_audit(out,name,rows) for name,rows in captures.items()]}
            (out/'substep_summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
            print('Substep audit saved:',out/'substep_summary.json')

if __name__=='__main__':main()
