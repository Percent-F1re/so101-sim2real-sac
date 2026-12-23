"""Five-joint adapter to LeRobot v0.7.1 RobotKinematics (PlaCo QP).

Robot joint feedback supplies Cartesian error; the previous legal position
command supplies the QP linearization and constraint reference. The original
position servo integrates command velocities.
No replacement solver or automatic fallback is provided.
"""
from __future__ import annotations
import hashlib
import inspect
from importlib.metadata import version
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from src.soarm101_dls import yaw_error_rad

LEROBOT_VERSION = '0.7.1'
# One Newton/QP step per physical substep, not LeRobot's default eight.
QP_MAX_ITERS = 1
PLACO_VERSION = '0.9.15'
QP_ADAPTER = 'command_anchored_v124'
TCP_FRAME = 'so101_grasp_tcp'
ARM_NAMES = ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')


def validate_settings(position_weight=1., orientation_weight=.01, kp=5., kyaw=5., kr=3., regularization_weight=0.):
    v=np.asarray([position_weight,orientation_weight,kp,kyaw,kr],float)
    if not np.isfinite(v).all() or np.any(v<=0) or v[1]>v[0] or np.any(v[2:]>50):
        raise ValueError('QP weights must be positive, orientation <= position; gains in (0,50]')
    if not np.isfinite(regularization_weight) or regularization_weight < 0:
        raise ValueError('QP regularization weight must be finite and nonnegative')


def add_increment_regularization(solver, weight):
    """Opt-in native PlaCo L2 penalty on joint increments, not output filtering.
    Zero preserves the original task set (including PlaCo's internal default).
    Add exactly once per solver construction, not per solve or episode.
    """
    if not np.isfinite(weight) or weight < 0:
        raise ValueError('QP regularization weight must be finite and nonnegative')
    if weight == 0:
        return None
    add = getattr(solver, 'add_regularization_task', None)
    if not callable(add):
        raise RuntimeError('PlaCo add_regularization_task unavailable; no fallback')
    return add(float(weight))


def _vec(a):
    return ' '.join(format(float(v),'.17g') for v in a)


def _origin(node, pos, wxyz):
    q=np.asarray(wxyz,float)
    rpy=Rotation.from_quat(q[[1,2,3,0]]).as_euler('xyz')
    ET.SubElement(node,'origin',xyz=_vec(pos),rpy=_vec(rpy))


def kinematic_urdf(model, arm_joint_ids, tcp_site, speed):
    """Export the actual compiled fixed-base arm chain, not a generic SO101 URDF.

    Only geometry needed for FK/IK is included; all collisions/dynamics stay in
    the original MuJoCo scene. Reject nonzero joint anchors/reference offsets or
    a different topology rather than silently producing incorrect transforms.
    """
    ids=np.asarray(arm_joint_ids,int)
    if ids.shape!=(5,) or not np.isfinite(speed) or speed<=0:raise ValueError('invalid arm/speed')
    bodies=np.asarray(model.jnt_bodyid[ids],int)
    base=int(model.body_parentid[bodies[0]])
    if int(model.body_parentid[base])!=0 or int(model.body_jntnum[base])!=0:
        raise ValueError('expected fixed base directly in world')
    if not np.array_equal(model.body_parentid[bodies],np.r_[base,bodies[:-1]]) or int(model.site_bodyid[tcp_site])!=bodies[-1]:
        raise ValueError('unexpected arm/TCP topology')
    # MuJoCo hinge enum == 3. In this native scene there is one hinge per body.
    if not np.all(model.jnt_type[ids]==3) or not np.all(model.body_jntnum[bodies]==1) or not np.all(model.jnt_limited[ids]):
        raise ValueError('expected five limited revolute joints')
    if not np.allclose(model.jnt_pos[ids],0,atol=1e-10) or not np.allclose(model.qpos0[model.jnt_qposadr[ids]],0,atol=1e-10):
        raise ValueError('nonzero joint anchor/reference not supported')
    robot=ET.Element('robot',name='so101_native_kinematics')
    ET.SubElement(robot,'link',name='world_anchor');ET.SubElement(robot,'link',name='arm_base')
    fixed=ET.SubElement(robot,'joint',name='world_to_base',type='fixed')
    ET.SubElement(fixed,'parent',link='world_anchor');ET.SubElement(fixed,'child',link='arm_base')
    _origin(fixed,model.body_pos[base],model.body_quat[base]);parent='arm_base'
    for i,(jid,bid,name) in enumerate(zip(ids,bodies,ARM_NAMES)):
        child=f'arm_link_{i+1}';ET.SubElement(robot,'link',name=child)
        j=ET.SubElement(robot,'joint',name=name,type='revolute');ET.SubElement(j,'parent',link=parent);ET.SubElement(j,'child',link=child)
        _origin(j,model.body_pos[bid],model.body_quat[bid]);ET.SubElement(j,'axis',xyz=_vec(model.jnt_axis[jid]))
        lo,hi=model.jnt_range[jid]
        ET.SubElement(j,'limit',lower=str(float(lo)),upper=str(float(hi)),velocity=str(float(speed)),effort='3.35')
        parent=child
    ET.SubElement(robot,'link',name=TCP_FRAME)
    j=ET.SubElement(robot,'joint',name='tcp_fixed',type='fixed');ET.SubElement(j,'parent',link=parent);ET.SubElement(j,'child',link=TCP_FRAME)
    _origin(j,model.site_pos[tcp_site],model.site_quat[tcp_site]);ET.indent(robot)
    return ET.tostring(robot,encoding='utf-8',xml_declaration=True)


def differential_target(pose, reference, axis, dt, kp=5., kyaw=5., kr=3., *, target_yaw=np.pi/2):
    """One local soft SE(3) target, not an impossible hard six-axis goal.

    XYZ feedback uses the DLS position gain. Yaw and tool-axis feedback are
    combined as a small world-frame angular increment. This is an adapter
    design choice, not a claim of identical angular tasks to DLS.
    """
    T=np.asarray(pose,float);p=np.asarray(reference,float);z=np.asarray(axis,float)
    if T.shape!=(4,4) or p.shape!=(3,) or z.shape!=(3,) or not np.isfinite(np.r_[T.ravel(),p,z,dt]).all() or dt<=0:
        raise ValueError('invalid differential QP target')
    R=T[:3,:3];out=T.copy();out[:3,3]+=kp*dt*(p-T[:3,3])
    omega=kr*np.cross(R[:,2],z)+np.array([0.,0.,kyaw*yaw_error_rad(R,target_yaw)])
    out[:3,:3]=Rotation.from_rotvec(dt*omega).as_matrix()@R
    return out


def command_target(measured_pose, command_pose, reference, axis, dt, kp=5., kyaw=5., kr=3., *, target_yaw=np.pi/2):
    """Apply the measured Cartesian feedback increment at the command FK pose.

    Both translations and rotations are world-frame increments. The command
    pose is the QP linearization point, not a replacement for measured feedback.
    """
    measured=np.asarray(measured_pose,float);command=np.asarray(command_pose,float)
    if command.shape!=(4,4) or not np.isfinite(command).all():
        raise ValueError('invalid command FK pose')
    local=differential_target(measured,reference,axis,dt,kp,kyaw,kr,target_yaw=target_yaw)
    target=command.copy()
    target[:3,3]+=local[:3,3]-measured[:3,3]
    target[:3,:3]=local[:3,:3]@measured[:3,:3].T@command[:3,:3]
    return target


def checked_command_seed(q_cmd, lo, hi):
    q,lo,hi=(np.asarray(x,float) for x in (q_cmd,lo,hi))
    if any(x.shape!=(5,) for x in (q,lo,hi)) or not np.isfinite(np.r_[q,lo,hi]).all() or np.any(lo>hi) or np.any(q<lo) or np.any(q>hi):
        raise RuntimeError('previous position command is not within native joint limits')
    return q.copy()


def increment_bounds(q, dt, speed, lo, hi):
    """Intersection of the native joint and per-step speed bounds (radians)."""
    q,lo,hi=(np.asarray(x,float) for x in (q,lo,hi))
    lower=np.maximum(lo-q,-speed*dt);upper=np.minimum(hi-q,speed*dt)
    return dict(delta_lower_rad=lower.tolist(),delta_upper_rad=upper.tolist(),
                infeasible_joints=[name for name,l,u in zip(ARM_NAMES,lower,upper) if l>u+1e-12],
                measured_outside_rad=np.maximum(np.maximum(lo-q,q-hi),0.).tolist())


def checked_velocity(q, solution_deg, dt, speed, lo, hi):
    q=np.asarray(q,float);sol=np.deg2rad(np.asarray(solution_deg,float));lo=np.asarray(lo,float);hi=np.asarray(hi,float)
    if any(x.shape!=(5,) for x in (q,sol,lo,hi)) or not np.isfinite(np.r_[q,sol,lo,hi,dt,speed]).all() or min(dt,speed)<=0:
        raise RuntimeError('invalid PlaCo solution')
    dq=(sol-q)/dt
    if np.any(sol<lo-1e-6) or np.any(sol>hi+1e-6) or np.max(np.abs(dq))>speed+1e-5:
        raise RuntimeError(f'PlaCo returned a solution outside enabled limits: max_speed={np.max(np.abs(dq))}')
    return np.clip(dq,-speed,speed)


class LeRobotQPBridge:
    def __init__(self,env,*,position_weight=1.,orientation_weight=.01,kp=5.,kyaw=5.,kr=3.,regularization_weight=0.):
        validate_settings(position_weight,orientation_weight,kp,kyaw,kr,regularization_weight)
        self.env=env;self.weights=(float(position_weight),float(orientation_weight));self.gains=(float(kp),float(kyaw),float(kr))
        try:
            lv,pv=version('lerobot'),version('placo')
            if (lv,pv)!=(LEROBOT_VERSION,PLACO_VERSION):raise RuntimeError(f'Expected LeRobot {LEROBOT_VERSION} + PlaCo {PLACO_VERSION}; found {lv} + {pv}')
            from lerobot.model.kinematics import RobotKinematics
        except (ImportError,ModuleNotFoundError) as exc:
            raise RuntimeError('QP requires the compatible LeRobot/PlaCo environment in Linux/WSL2; see docs/LEROBOT_QP_CN.md; no fallback to DLS') from exc
        # Refuse an incompatible upstream interface before constructing the solver.
        try:
            inspect.signature(RobotKinematics.inverse_kinematics).bind(
                None, np.zeros(5), np.eye(4), position_weight=1.,
                orientation_weight=.01, max_iters=QP_MAX_ITERS)
        except (TypeError, ValueError) as exc:
            raise RuntimeError('LeRobot IK must support explicit max_iters=1') from exc
        self._tmp=tempfile.TemporaryDirectory(prefix='so101_qp_')
        try:
            xml=kinematic_urdf(env.model,env.arm_joint_ids,env.hand,env.joint_speed_rad_s)
            path=Path(self._tmp.name)/'robot.urdf';path.write_bytes(xml)
            self.kin=RobotKinematics(str(path),target_frame_name=TCP_FRAME,joint_names=list(ARM_NAMES))
            if set(self.kin.robot.joint_names())!=set(ARM_NAMES):raise RuntimeError('unexpected PlaCo joints')
            self.kin.solver.dt=env.dt
            self.kin.solver.enable_joint_limits(True);self.kin.solver.enable_velocity_limits(True)
            self.regularization_task=add_increment_regularization(self.kin.solver,regularization_weight)
            self.settings=dict(controller='qp',qp_backend='lerobot_placo',qp_adapter=QP_ADAPTER,qp_constraint_reference='previous_position_command',lerobot_version=lv,placo_version=pv,
                qp_class=RobotKinematics.__module__+'.'+RobotKinematics.__name__,qp_source_sha256=hashlib.sha256(Path(inspect.getfile(RobotKinematics)).read_bytes()).hexdigest(),
                urdf_sha256=hashlib.sha256(xml).hexdigest(),qp_position_weight=self.weights[0],qp_orientation_weight=self.weights[1],qp_kp=self.gains[0],qp_kyaw=self.gains[1],qp_kr=self.gains[2],qp_dt_s=env.dt,qp_max_iters=QP_MAX_ITERS,qp_regularization_weight=float(regularization_weight),qp_regularization='native_increment_l2' if regularization_weight>0 else 'no_added_task')
            self._verify_fk()
            self.reset()
        except Exception:
            self.close();raise

    def _verify_fk(self):
        """Compare independent FK at Home and deterministic perturbations.
        Scratch data only, no mutation of the actual simulation trajectory.
        """
        import mujoco
        e=self.env;d=mujoco.MjData(e.model);q=e.data.qpos[e.arm_qpos_ids].copy()
        offsets=[np.zeros(5),np.array([.15,.08,-.10,.07,-.12]),np.array([-.17,-.05,.09,-.08,.13]),(e.qlo+e.qhi)/2-q]
        errors=[];angles=[]
        for offset in offsets:
            x=np.clip(q+offset,e.qlo,e.qhi);d.qpos[e.arm_qpos_ids]=x;mujoco.mj_kinematics(e.model,d)
            T=np.asarray(self.kin.forward_kinematics(np.rad2deg(x)),float)
            if T.shape!=(4,4) or not np.isfinite(T).all():raise RuntimeError('nonfinite PlaCo FK')
            errors.append(np.linalg.norm(T[:3,3]-d.site_xpos[e.hand]));R=d.site_xmat[e.hand].reshape(3,3)
            angles.append(Rotation.from_matrix(T[:3,:3]@R.T).magnitude())
        self.settings.update(fk_max_error_mm=1000*float(max(errors)),fk_max_angle_deg=float(np.degrees(max(angles))))
        if max(errors)>1e-6 or max(angles)>1e-5:raise RuntimeError(f'PlaCo/MuJoCo FK mismatch: {self.settings}')

    def reset(self):
        self.calls=0;self.total_s=0.;self.max_s=0.;self.bound_calls=0;self.last={};self.failure=None
        self.max_measured_outside=0.;self.measured_outside_calls=0;self.max_command_gap=0.;self.max_command_speed=0.

    def velocity(self,reference,axis,*,target_yaw=np.pi/2):
        e=self.env;q=e.data.qpos[e.arm_qpos_ids].copy();start=time.perf_counter()
        T=C=target=sol=seed=None;stage="command_seed"
        try:
            seed=checked_command_seed(e.q_cmd,e.qlo,e.qhi)
            if q.shape!=(5,) or not np.isfinite(q).all():raise RuntimeError('invalid measured joint feedback')
            outside=float(np.max(np.maximum(np.maximum(e.qlo-q,q-e.qhi),0.)))
            self.max_measured_outside=max(self.max_measured_outside,outside)
            self.measured_outside_calls+=int(outside>1e-9)
            self.max_command_gap=max(self.max_command_gap,float(np.max(np.abs(seed-q))))
            stage="forward_kinematics"
            T=np.asarray(self.kin.forward_kinematics(np.rad2deg(q)),float).copy()
            C=np.asarray(self.kin.forward_kinematics(np.rad2deg(seed)),float).copy()
            stage="differential_target"
            target=command_target(T,C,reference,axis,e.dt,*self.gains,target_yaw=target_yaw)
            # Official LeRobot interface consumes and returns DEGREES. Its
            # underlying PlaCo solver performs one constrained QP per call
            # ONLY when max_iters=1 is explicitly supplied. The default 8
            # can accumulate eight per-step joint velocity increments.
            stage="inverse_kinematics"
            sol=self.kin.inverse_kinematics(np.rad2deg(seed),target,position_weight=self.weights[0],orientation_weight=self.weights[1],max_iters=QP_MAX_ITERS)
            stage="checked_velocity"
            dq=checked_velocity(seed,sol,e.dt,e.joint_speed_rad_s,e.qlo,e.qhi)
        except Exception as exc:
            # Record the exact failing input, never a solution used for control.
            # This does not modify the live solver or advance the simulator.
            self.failure=dict(stage=stage,error=str(exc),successful_calls=self.calls,
                settings=dict(self.settings),joint_names=list(ARM_NAMES),dt_s=float(e.dt),
                speed_rad_s=float(e.joint_speed_rad_s),q_measured_rad=q.tolist(),
                qlo_rad=e.qlo.tolist(),qhi_rad=e.qhi.tolist(),
                q_cmd_rad=np.asarray(e.q_cmd).tolist() if hasattr(e,'q_cmd') else None,
                qvel_rad_s=np.asarray(e.data.qvel[e.arm_dof_ids]).tolist() if hasattr(e,'arm_dof_ids') else None,
                sim_time_s=float(e.data.time) if hasattr(e.data,'time') else None,
                reference_xyz=np.asarray(reference).tolist(),axis=np.asarray(axis).tolist(),
                fk_pose=T.tolist() if T is not None else None,
                qp_seed_rad=seed.tolist() if seed is not None else None,
                command_fk_pose=C.tolist() if C is not None else None,
                target_pose=target.tolist() if target is not None else None,
                solution_deg=np.asarray(sol).tolist() if sol is not None else None,
                weights=list(self.weights),gains=list(self.gains),
                bounds=increment_bounds(seed,e.dt,e.joint_speed_rad_s,e.qlo,e.qhi) if seed is not None else None,
                measured_bounds=increment_bounds(q,e.dt,e.joint_speed_rad_s,e.qlo,e.qhi),
                urdf=(Path(self._tmp.name)/'robot.urdf').read_text(encoding='utf8') if getattr(self,'_tmp',None) else None)
            raise RuntimeError(f'QP solve failed; no fallback or extra simulation step: {exc}') from exc
        elapsed=time.perf_counter()-start;self.calls+=1;self.total_s+=elapsed;self.max_s=max(self.max_s,elapsed)
        self.bound_calls+=int(np.max(np.abs(dq))>=e.joint_speed_rad_s-1e-5)
        self.max_command_speed=max(self.max_command_speed,float(np.max(np.abs(dq))))
        self.last=dict(q_measured_rad=q.tolist(),qp_seed_rad=seed.tolist(),q_cmd_rad=seed.tolist(),measured_outside_rad=outside,q_solution_rad=np.deg2rad(sol).tolist(),dq_rad_s=dq.tolist(),target_xyz=target[:3,3].tolist(),tcp_error_mm=1000*float(np.linalg.norm(reference-T[:3,3])),yaw_error_deg=float(np.degrees(yaw_error_rad(T[:3,:3],target_yaw))),axis_error_deg=float(np.degrees(np.arccos(np.clip(T[:3,2]@axis,-1,1)))),solve_ms=1000*elapsed)
        return dq

    def diagnostics(self):
        return dict(**self.settings,qp_calls=self.calls,qp_total_ms=1000*self.total_s,qp_max_ms=1000*self.max_s,qp_speed_bound_calls=self.bound_calls,qp_measured_outside_calls=self.measured_outside_calls,qp_max_measured_outside_rad=self.max_measured_outside,qp_max_command_gap_rad=self.max_command_gap,qp_max_command_speed_rad_s=self.max_command_speed,**self.last)

    def close(self):
        if getattr(self,'_tmp',None) is not None:self._tmp.cleanup();self._tmp=None
