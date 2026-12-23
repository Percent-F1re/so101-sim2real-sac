"""V3.0.11 static real RGB + FK observation bridge. No hardware writes."""
from pathlib import Path
import hashlib,json
import numpy as np
import cv2
from tools.solve_wrist_handeye_v3091 import validate,tf,digest
from src.soarm101_observation import robot_features
from src.rgbd_policy import rebuild
from src.soarm101_dls import dls_grasp_velocity, GRASP_YAW_RAD
from src.control import grip_angles,command_angle,bounded_reference,alignment_guard
from src.soarm101_native_geometry import NOMINAL_GRIPPER_RANGE, jaw_gap_m,TCP_LOCAL_M
from src.real_gripper_mapping_v302 import GripperMapping
from src.task import SCHEMA
from src.real_alignment import ORIGINAL_SCENE_SHA

JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
OFFSETS=np.array([0,0,0,0,-90.])
LOCAL_TCP=np.array([.00502556,.00871498,-.07255310])
LOCAL_SHIFT=np.array([-.00007631,-.00761387,-.01968784])
LOW=np.array([.19,-.12,.112]); HIGH=np.array([.33,.12,.24])


def need(ok,msg):
    if not ok: raise ValueError(msg)

def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def point(T,p): return (T@np.r_[p,1.])[:3]

def intrinsics(c):
    # The existing v309 intrinsics file uses OpenCV names; also accept K/D.
    K=np.asarray(c.get('camera_matrix',c.get('K')),float)
    D=np.asarray(c.get('distortion_coefficients',c.get('D')),float).reshape(-1)
    size=c.get('image_size_wh',c.get('image_size'))
    if size is not None: need(tuple(size)==(640,480),'intrinsics must be 640x480')
    need(K.shape==(3,3) and np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0 and np.allclose(K[2],[0,0,1]),'invalid intrinsics K')
    need(D.size in (4,5,8,12,14) and np.isfinite(D).all(),'invalid distortion D')
    return K,D

def blue_center(frame):
    need(frame is not None and frame.shape==(480,640,3) and frame.dtype==np.uint8,'invalid camera frame')
    b,g,r=cv2.split(frame.astype(np.int16))
    if np.mean((g>80)&(g>r+50)&(g>b+50))>.30: return None,'green_frame',None
    mask=cv2.inRange(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),np.array([95,95,35],np.uint8),np.array([135,255,255],np.uint8))
    kernel=np.ones((3,3),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel); mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    order=sorted(range(1,n),key=lambda i:stats[i,4],reverse=True)
    if not order or stats[order[0],4]<80: return None,'no_blue_blob',mask
    i=order[0];x,y,w,h,area=stats[i]
    if len(order)>1 and stats[order[1],4]>.55*area: return None,'ambiguous_blue_blob',mask
    if x<=1 or y<=1 or x+w>=639 or y+h>=479 or area>.25*640*480 or not .3<=w/h<=3.3 or area/(w*h)<.35:
        return None,'blob_geometry_rejected',mask
    return np.asarray(centers[i],float),'ok',mask

def ray(uv,K,D,T):
    v=cv2.undistortPoints(np.asarray(uv,float).reshape(1,1,2),K,D).ravel()
    d=T[:3,:3]@np.r_[v,1.];return T[:3,3].copy(),d/np.linalg.norm(d)

def stereo(r1,r2,low=LOW,high=HIGH):
    o1,d1=r1;o2,d2=r2
    angle=float(np.degrees(np.arccos(np.clip(abs(d1@d2),0,1))))
    info={'ray_angle_deg':angle}
    if angle<8: return None,dict(info,reason='small_ray_angle')
    t=np.linalg.lstsq(np.column_stack([d1,-d2]),o2-o1,rcond=None)[0]
    if np.any(t<=0): return None,dict(info,reason='behind_camera')
    a,b=o1+t[0]*d1,o2+t[1]*d2; p=(a+b)/2
    residual=float(np.linalg.norm(a-b));info['ray_residual_mm']=residual*1000
    if residual>.015: return None,dict(info,reason='ray_residual')
    if np.any(p<low) or np.any(p>high): return None,dict(info,reason='outside_shadow_workspace',candidate_xyz_m=p.tolist())
    return p,dict(info,reason='ok')

def static_median(points,max_spread_m=.005):
    p=np.asarray(points,float)
    need(p.ndim==2 and p.shape[1]==3 and len(p)>=3 and np.isfinite(p).all(),'need three fresh stereo measurements')
    med=np.median(p,axis=0);spread=float(np.max(np.linalg.norm(p-med,axis=1)))
    need(spread<=max_spread_m,'cube estimate not static / unstable stereo')
    return med,spread

class FK:
    """Scratch MuJoCo geometry in policy world; no env.step/mj_step."""
    def __init__(self,scene,alignment,local=False):
        import mujoco as mj
        self.mj=mj;need(digest(scene)==alignment['scene_digest'],'scene/assets hash mismatch')
        self.model=mj.MjModel.from_xml_path(str(scene));m=self.model
        self.data=mj.MjData(m)
        def ix(kind,name):
            i=mj.mj_name2id(m,kind,name);need(i>=0,'missing '+name);return i
        self.base=ix(mj.mjtObj.mjOBJ_BODY,'base');self.end=ix(mj.mjtObj.mjOBJ_BODY,'gripper');self.hand=ix(mj.mjtObj.mjOBJ_SITE,'so101_grasp_tcp')
        self.arm_joint_ids=np.array([ix(mj.mjtObj.mjOBJ_JOINT,n) for n in JOINTS[:5]])
        need(m.site_bodyid[self.hand]==self.end and np.allclose(m.site_pos[self.hand],TCP_LOCAL_M,atol=1e-9),'nominal TCP mismatch')
        need(np.all(m.jnt_limited[self.arm_joint_ids]) and np.all(m.jnt_type[self.arm_joint_ids]==mj.mjtJoint.mjJNT_HINGE),'expected limited hinges')
        self.arm_qpos_ids=m.jnt_qposadr[self.arm_joint_ids];self.arm_dof_ids=m.jnt_dofadr[self.arm_joint_ids]
        self.qlo,self.qhi=m.jnt_range[self.arm_joint_ids].T.copy();self.dt=float(m.opt.timestep);self.joint_speed_rad_s=.8
        self.q_cmd=np.zeros(5)
        # Match env's world translation, preserve validated real-alignment rotation.
        m.body_pos[self.base]=[.46,0,.10]
        if local:m.site_pos[self.hand]=LOCAL_TCP
        self.T_BP=validate(alignment['T_model_base_physical_base']).copy()
        if local:self.T_BP[:3,3]+=LOCAL_SHIFT
        self.T_EC=validate(alignment['T_end_camera'])
        self.local=local
    def update(self,q):
        q=np.asarray(q,float);need(q.shape==(5,) and np.isfinite(q).all() and np.all(q>=self.qlo) and np.all(q<=self.qhi),'joint outside model limit')
        self.mj.mj_resetData(self.model,self.data);self.data.qpos[self.arm_qpos_ids]=q;self.q_cmd=q.copy();self.mj.mj_forward(self.model,self.data)
        d=self.data;self.T_WB=tf(d.xmat[self.base],d.xpos[self.base]);self.T_WE=tf(d.xmat[self.end],d.xpos[self.end]);self.T_WP=self.T_WB@self.T_BP
        self.position=d.site_xpos[self.hand].copy();self.rotation=d.site_xmat[self.hand].reshape(3,3).copy()
        jp=np.zeros((3,self.model.nv));jr=jp.copy();self.mj.mj_jacSite(self.model,d,jp,jr,self.hand);self.jp=jp[:,self.arm_dof_ids];self.jr=jr[:,self.arm_dof_ids]
        return self.position,self.rotation
    def camera_transforms(self,fixed): return self.T_WP@validate(fixed['T_base_camera']),self.T_WE@self.T_EC


def observation(q,hand,p,target,gap,grip_fraction,table_z,side):
    """Static pre-grasp packet: no previous command or physical contact oracle."""
    q,hand,p,target=map(lambda v:np.asarray(v,float),(q,hand,p,target))
    need(q.shape==(5,) and hand.shape==p.shape==(3,) and target.shape==(2,) and np.isfinite(np.r_[q,hand,p,target,gap,grip_fraction,table_z,side]).all(),'bad observation input')
    need(0<=grip_fraction<=1 and 0<=gap<=.12 and .005<=side<=.1,'invalid gripper or cube geometry')
    r=robot_features(q,np.zeros(5),q,hand,np.zeros(3),hand,gap,grip_fraction,0.)
    # No claim of grasp/lift/transfer from a static snapshot. Table proxy only.
    c=np.array([abs(p[2]-table_z-side/2)<=.012,0,0],np.float32)
    return rebuild(r,p,np.zeros(3),c,np.zeros(2),target)


def load_actor(path,scene_hash):
    import zipfile
    from stable_baselines3 import SAC
    from gymnasium import spaces
    from src.sb3_checkpoint_compat import install_numpy_pickle_compatibility
    p=Path(path);meta=read(p.with_suffix('.zip.json'));c=meta['config']
    need(meta['sha256']==sha(p),'checkpoint hash mismatch')
    need(c.get('schema')==SCHEMA and c.get('robot')=='soarm101' and c.get('task')=='pickplace' and c.get('observation') in ('state','rgb') and c.get('controller')=='dls','expected frozen SO101 DLS pickplace checkpoint (state or RGB training)')
    need(c.get('scene_sha256') in (scene_hash,ORIGINAL_SCENE_SHA),'unexpected policy scene')
    need(c.get('action')=='world_xyz_delta_and_absolute_native_jaw; -1/0/1 nominal 36/38/max mm' and c.get('xyz_step_mm')==3 and c.get('joint_speed')==.8,'unexpected policy action contract')
    with zipfile.ZipFile(p) as z: data=json.loads(z.read('data'))
    for k,n,lo,hi in [('observation_space',46,-np.inf,np.inf),('action_space',4,-1.,1.)]:
        s=data[k];need(tuple(s['_shape'])==(n,) and np.dtype(s['dtype'])==np.float32,'checkpoint space mismatch')
        for field,value in [('low',lo),('high',hi)]:
            v=s[field];v=np.fromstring(v.strip('[]').replace(',',' '),sep=' ') if isinstance(v,str) else np.asarray(v)
            need(v.shape==(n,) and np.all(v==value),'checkpoint bounds mismatch')
    install_numpy_pickle_compatibility()
    actor=SAC.load(str(p),device='cpu',custom_objects={'observation_space':spaces.Box(-np.inf,np.inf,(46,),np.float32),'action_space':spaces.Box(-1.,1.,(4,),np.float32)})
    return actor,meta


def shadow(fk,actor,obs,qp=None,*,pose_reference=None):
    a=np.asarray(actor.predict(obs,deterministic=True)[0],float)
    need(a.shape==(4,) and np.isfinite(a).all() and np.max(np.abs(a))<=1.00001,'bad SAC action')
    hand=fk.position;R=fk.rotation
    angles=grip_angles(*NOMINAL_GRIPPER_RANGE);axis=np.array([0.,0.,-1.])
    from src.soarm101_dls import yaw_error_rad
    yaw=GRASP_YAW_RAD
    if pose_reference is not None: axis,yaw=pose_reference.axis,pose_reference.yaw
    # Same pre-lift guard, static measured opening used as command proxy.
    from src.soarm101_native_geometry import angle_for_gap_m
    try: previous=angle_for_gap_m(float(obs[38]))
    except ValueError: return {'action':a.tolist(),'controller_status':'gap_outside_nominal_range'}
    if np.any(hand<LOW) or np.any(hand>HIGH):return {'action':a.tolist(),'controller_status':'tcp_outside_shadow_workspace'}
    ref,jaw,flags=alignment_guard(a,hand,hand,obs[27:30],'camera',previous,angles,LOW,HIGH,.12,yaw_error_rad(R,yaw),.003)
    out={'action':a.tolist(),'reference_xyz_m':ref.tolist(),'guard_flags':flags,'nominal_jaw_request_rad':float(jaw),'nominal_jaw_request_gap_m':jaw_gap_m(jaw),'controller_status':'computed_shadow_only'}
    def check(dq):
        dq=np.asarray(dq,float);need(dq.shape==(5,) and np.isfinite(dq).all() and np.max(np.abs(dq))<=fk.joint_speed_rad_s+1e-5,'invalid IK velocity')
        qnext=fk.q_cmd+dq*fk.dt
        return {'dq_rad_s':dq.tolist(),'one_model_substep_q_rad':np.clip(qnext,fk.qlo,fk.qhi).tolist(),'would_clip_joint_limit':bool(np.any(qnext<fk.qlo) or np.any(qnext>fk.qhi))}
    try:out['dls']=check(dls_grasp_velocity(fk.jp,fk.jr,ref-hand,R,axis,fk.joint_speed_rad_s,target_yaw=yaw))
    except Exception as e:out['dls_error']=str(e)
    if qp is not None:
        try:out['qp']=check(qp.velocity(ref,axis) if pose_reference is None else qp.velocity(ref,axis,target_yaw=yaw))
        except Exception as e:out['qp_error']=str(e)
    return out
