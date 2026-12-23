"""Native LeRobot boundary, independent of legacy commissioning/health modules.
All actual motor commands go through SO101Follower.send_action; no raw writes.
"""
from dataclasses import asdict
import math
import numpy as np
from scipy.spatial.transform import Rotation
from src.soarm101_dls import grasp_yaw, yaw_error_rad, dls_grasp_velocity

ARM=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')
JOINTS=(*ARM,'gripper')
LOW=np.array([.19,-.12,.18]); HIGH=np.array([.33,.12,.24])


def need(ok, msg):
    if not ok: raise RuntimeError(msg)


def feedback(robot):
    obs=robot.get_observation()
    q={n:float(obs[n+'.pos']) for n in JOINTS}
    need(all(math.isfinite(v) for v in q.values()),'nonfinite native position')
    return q


def calibration(robot, mapping):
    expected=mapping.cfg['calibration']
    need(set(robot.bus.motors)==set(JOINTS),'unexpected motor names')
    need({n:asdict(c) for n,c in robot.calibration.items()}==expected,'local calibration mismatch')
    need({n:asdict(c) for n,c in robot.bus.read_calibration().items()}==expected and robot.bus.is_calibrated,'motor calibration mismatch')
    for n,m in robot.bus.motors.items():
        need(m.id==expected[n]['id'] and m.model=='sts3215','motor identity mismatch: '+n)
        need(getattr(m.norm_mode,'value',m.norm_mode)==('range_0_100' if n=='gripper' else 'degrees'),'motor unit mismatch: '+n)


def raw(bus,reg,n):
    x=bus.read(reg,n,normalize=False,num_retry=2)
    need(math.isfinite(float(x)) and int(x)==x,'invalid '+reg+' '+n)
    return int(x)


def checkpoint(robot,mapping,bounds,temp_max,torque,log,aligned=False):
    """Finite native single reads at authorization boundaries, not a monitor thread.
    No ignored alarms, no auto clear or retry of a motor command.
    """
    rows={}
    for n in JOINTS:
        r={k:raw(robot.bus,k,n) for k in ('Status','Present_Voltage','Present_Temperature','Torque_Enable','Operating_Mode','Present_Position','Goal_Position')}
        rows[n]=r
        log({'event':'native_checkpoint','joint':n,'registers':r})
        need(r['Status']==0,'native servo status nonzero: '+n)
        need(bounds[0]<=r['Present_Voltage']<=bounds[1],'native voltage outside verified range: '+n)
        need(0<r['Present_Temperature']<=temp_max,'native temperature outside verified range: '+n)
        need(r['Torque_Enable']==torque and r['Operating_Mode']==0,'unexpected torque or operating mode: '+n)
        c=mapping.cfg['calibration'][n]
        need(c['range_min']+60<=r['Present_Position']<=c['range_max']-60,'raw position margin: '+n)
        if aligned:
            need(abs(r['Present_Position']-r['Goal_Position'])<=3,'stale goal; native connect could move arm: '+n)
    return rows


class Pose:
    def __init__(self,R):
        self.rotation=np.array(R,float,copy=True)
        need(self.rotation.shape==(3,3) and np.isfinite(self.rotation).all() and np.allclose(self.rotation.T@self.rotation,np.eye(3),atol=1e-6) and np.linalg.det(self.rotation)>0,'invalid initial rotation')
        self.axis=self.rotation[:,2].copy();self.yaw=grasp_yaw(self.rotation)
    def errors(self,R):
        return {'rotation_deg':float(np.degrees(Rotation.from_matrix(R@self.rotation.T).magnitude())), 'yaw_deg':float(np.degrees(abs(yaw_error_rad(R,self.yaw))))}
    def velocity(self,fk,target,qp):
        if qp is not None:return qp.velocity(target,self.axis,target_yaw=self.yaw)
        return dls_grasp_velocity(fk.jp,fk.jr,target-fk.position,fk.rotation,self.axis,fk.joint_speed_rad_s,target_yaw=self.yaw)


def envelope(mapping,fk,fb,anchor,origin,pose):
    mapping.check_pose(fb)
    q=np.asarray(mapping.model_rad(fb),float)
    fk.update(q)
    need(np.all(fk.position>=LOW) and np.all(fk.position<=HIGH),'TCP outside bounded approach workspace')
    need(np.linalg.norm(fk.position-origin)<=.002,'episode TCP envelope exceeded')
    need(pose.errors(fk.rotation)['rotation_deg']<=2,'episode orientation envelope exceeded')
    need(max(abs(fb[n]-anchor[n]) for n in ARM)<=1.0,'episode joint envelope exceeded')
    need(abs(fb['gripper']-anchor['gripper'])<=.35,'gripper changed')
    return q


def candidate(mapping,fk,fb,anchor,origin,pose,target,qp=None):
    q=envelope(mapping,fk,fb,anchor,origin,pose); before=fk.position.copy()
    target=np.asarray(target,float)
    need(target.shape==(3,) and np.isfinite(target).all() and np.linalg.norm(target-before)<=.00050001,'invalid local target')
    dq=np.asarray(pose.velocity(fk,target,qp),float)
    need(dq.shape==(5,) and np.isfinite(dq).all(),'invalid controller output')
    # 0.15 s local increment; scale vector rather than independently clip joints.
    dq*=min(1.,.02/max(np.max(np.abs(dq)),1e-12)); qnext=q+.15*dq
    out=mapping.feedback_deg(qnext);goal=dict(fb,**out)
    envelope(mapping,fk,goal,anchor,origin,pose)
    after=fk.position.copy();fk.update(q)
    need(np.linalg.norm(after-before)<=.00050001,'predicted TCP step exceeds .5 mm')
    need(np.linalg.norm(target-after)<np.linalg.norm(target-before)-.00001,'no meaningful predicted progress')
    return {n+'.pos':float(out[n]) for n in ARM}, qnext


def send_native(robot,action,fb,log):
    need(set(action)=={n+'.pos' for n in ARM},'only five arm targets allowed')
    need(all(math.isfinite(v) and abs(v-fb[n.removesuffix('.pos')])<=.18 for n,v in action.items()),'native relative target too large')
    log({'event':'native_write_intent','action':action})
    sent=robot.send_action(action)
    log({'event':'native_write_return','action':sent})
    need(set(sent)==set(action) and all(math.isfinite(float(sent[n])) and abs(float(sent[n])-v)<=1e-6 for n,v in action.items()),'native action clipped or invalid; last goal may be active')
    return sent
