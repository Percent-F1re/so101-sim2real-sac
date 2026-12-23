"""Offline replay of one failed QP input. Never creates a MuJoCo environment,
never writes an actuator command, never changes the production bridge.
"""
import argparse
import json
from pathlib import Path
import tempfile
from importlib.metadata import version
import numpy as np
from src.lerobot_qp_bridge import (ARM_NAMES, TCP_FRAME, LEROBOT_VERSION,
    PLACO_VERSION, QP_MAX_ITERS, increment_bounds, command_target, checked_command_seed, checked_velocity, add_increment_regularization)


def replay(record):
    from lerobot.model.kinematics import RobotKinematics
    if (version('lerobot'),version('placo'))!=(LEROBOT_VERSION,PLACO_VERSION):
        raise RuntimeError('Replay must use the same LeRobot/PlaCo versions')
    if record['stage']!='inverse_kinematics' or record['target_pose'] is None:
        raise ValueError('This replay requires a failure inside inverse_kinematics')
    if record['joint_names']!=list(ARM_NAMES):raise ValueError('Unexpected joints')
    measured=np.asarray(record['q_measured_rad'],float);q=np.asarray(record.get('qp_seed_rad') if record.get('qp_seed_rad') is not None else measured,float);lo=np.asarray(record['qlo_rad'],float);hi=np.asarray(record['qhi_rad'],float)
    dt=float(record['dt_s']);speed=float(record['speed_rad_s']);target=np.asarray(record['target_pose'],float)
    pw,ow=record['weights'];results=[]
    reg=float(record.get('settings',{}).get('qp_regularization_weight',0.))
    with tempfile.TemporaryDirectory(prefix='so101_qp_replay_') as tmp:
        path=Path(tmp)/'robot.urdf';path.write_text(record['urdf'],encoding='utf8')
        # Every probe uses a NEW solver. Relaxed limits are for diagnosis only.
        for label,joint,velocity,zero in [('both',True,True,False),('joint_only',True,False,False),('velocity_only',False,True,False),('neither',False,False,False),('both_zero_task',True,True,True)]:
            row=dict(probe=label,joint_limits=joint,velocity_limits=velocity)
            try:
                kin=RobotKinematics(str(path),target_frame_name=TCP_FRAME,joint_names=list(ARM_NAMES))
                kin.solver.dt=dt;kin.solver.enable_joint_limits(joint);kin.solver.enable_velocity_limits(velocity)
                add_increment_regularization(kin.solver,reg)
                T=np.asarray(kin.forward_kinematics(np.rad2deg(q)),float).copy()
                sol=np.deg2rad(np.asarray(kin.inverse_kinematics(np.rad2deg(q),T if zero else target,position_weight=pw,orientation_weight=ow,max_iters=QP_MAX_ITERS),float))
                if sol.shape!=(5,) or not np.isfinite(sol).all():raise RuntimeError('nonfinite or invalid shape')
                dq=(sol-q)/dt
                row.update(solved=True,solution_rad=sol.tolist(),dq_rad_s=dq.tolist(),max_speed_rad_s=float(np.max(np.abs(dq))),within_native_joint_limits=bool(np.all(sol>=lo-1e-6) and np.all(sol<=hi+1e-6)),within_native_speed=bool(np.max(np.abs(dq))<=speed+1e-5))
            except Exception as exc:row.update(solved=False,error=str(exc))
            results.append(row)
        # For V1.2.2 records, also replay the proposed V1.2.3 command-anchored
        # adapter with BOTH constraints enabled. No relaxed probe is reused.
        if record.get('q_cmd_rad') is not None:
            row=dict(probe='command_anchored_both',joint_limits=True,velocity_limits=True)
            try:
                seed=checked_command_seed(record['q_cmd_rad'],lo,hi)
                kin=RobotKinematics(str(path),target_frame_name=TCP_FRAME,joint_names=list(ARM_NAMES))
                kin.solver.dt=dt;kin.solver.enable_joint_limits(True);kin.solver.enable_velocity_limits(True)
                add_increment_regularization(kin.solver,reg)
                M=np.asarray(kin.forward_kinematics(np.rad2deg(measured)),float).copy()
                C=np.asarray(kin.forward_kinematics(np.rad2deg(seed)),float).copy()
                new_target=command_target(M,C,record['reference_xyz'],record['axis'],dt,*record['gains'])
                sol_deg=kin.inverse_kinematics(np.rad2deg(seed),new_target,position_weight=pw,orientation_weight=ow,max_iters=QP_MAX_ITERS)
                dq=checked_velocity(seed,sol_deg,dt,speed,lo,hi)
                cmd_next=np.clip(seed+dt*dq,lo,hi)
                row.update(solved=True,qp_seed_rad=seed.tolist(),target_pose=new_target.tolist(),solution_rad=np.deg2rad(sol_deg).tolist(),dq_rad_s=dq.tolist(),command_next_rad=cmd_next.tolist(),max_speed_rad_s=float(np.max(np.abs(dq))),within_native_joint_limits=bool(np.all(cmd_next>=lo) and np.all(cmd_next<=hi)),within_native_speed=bool(np.max(np.abs(cmd_next-seed))/dt<=speed+1e-5),bounds=increment_bounds(seed,dt,speed,lo,hi))
            except Exception as exc:row.update(solved=False,error=str(exc))
            results.append(row)
    return dict(offline_only=True,qp_regularization_weight=reg,original_error=record['error'],leg=record['leg'],tick=record['tick'],bounds=increment_bounds(q,dt,speed,lo,hi),measured_bounds=increment_bounds(measured,dt,speed,lo,hi),probes=results)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('failure_json');p.add_argument('--out',default=None,help='Optional report path; preserve original replay with a new filename');a=p.parse_args()
    path=Path(a.failure_json);report=replay(json.loads(path.read_text(encoding='utf8')))
    (Path(a.out) if a.out else path.parent/'qp_replay.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
