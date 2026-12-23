"""Pure helpers for tabletop continuous read-only shadow. No hardware imports."""
from collections import deque
import numpy as np

JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')

class SafetyStop(RuntimeError): pass
class IsolatedAlarm(ValueError): pass


def check_snapshot(s, allow_gripper_diagnostic=False):
    """Check every register before classifying one isolated gripper status=1.
    Status=1 is NOT decoded as undervoltage. No inference from that sample.
    """
    for reg in ('Torque_Enable','Torque_Enable_end','Operating_Mode','Status','Present_Temperature','Present_Voltage','Moving','Present_Position','feedback'):
        if set(s[reg])!=set(JOINTS) or not np.isfinite(list(s[reg].values())).all():
            raise SafetyStop('invalid register '+reg)
    for n in JOINTS:
        if s['Torque_Enable'][n]!=0 or s['Torque_Enable_end'][n]!=0: raise SafetyStop('torque not off: '+n)
        if s['Operating_Mode'][n]!=0: raise SafetyStop('not position mode: '+n)
        if not 0<s['Present_Temperature'][n]<=45: raise SafetyStop('temperature guard: '+n)
        if s['Present_Voltage'][n]<=0: raise SafetyStop('invalid voltage: '+n)
        if not 0<=s['Present_Position'][n]<=4095: raise SafetyStop('raw position out of range: '+n)
    alarms={n:s['Status'][n] for n in JOINTS if s['Status'][n]!=0}
    if alarms:
        if allow_gripper_diagnostic and alarms=={'gripper':1}: raise IsolatedAlarm('isolated gripper Status=1; cause unverified')
        raise SafetyStop('servo alarm: '+str(alarms))
    if any(s['Moving'].values()): raise ValueError('moving flag; stationary supported arm required')


def interpolate(a,b,stamp,offsets,max_span=.25):
    """Interpolate measured feedback around host frame midpoint; no extrapolation."""
    t0,t1=a['feedback_stamp'],b['feedback_stamp']
    if not np.isfinite([t0,t1,stamp]).all() or not t0<=stamp<=t1 or not 0<t1-t0<=max_span:
        raise ValueError('feedback/frame timing mismatch')
    if any(abs(b['Present_Position'][n]-a['Present_Position'][n])>8 for n in JOINTS):
        raise ValueError('pose changed >8 ticks during image bracket')
    if abs(b['Present_Position']['gripper']-a['Present_Position']['gripper'])>2:
        raise ValueError('gripper changed >2 ticks during image bracket')
    w=(stamp-t0)/(t1-t0)
    x=np.array([a['feedback'][n] for n in JOINTS]); y=np.array([b['feedback'][n] for n in JOINTS]); v=x+(y-x)*w
    return np.deg2rad(v[:5]+offsets),float(v[5])


class History:
    """Three consecutive fresh, same-source positions; velocity from causal differences.
    No held positions, extrapolation, contact or lift claims. Reset on every reject.
    """
    def __init__(self,max_gap=.35,tau=.15):
        self.max_gap=max_gap;self.tau=tau;self.reset()
    def reset(self):
        self.samples=deque(maxlen=3);self.source=None;self.filtered=None
    def update(self,t,q,tcp,p,source):
        q,tcp,p=map(lambda x:np.asarray(x,float),(q,tcp,p))
        if q.shape!=(5,) or tcp.shape!=(3,) or p.shape!=(3,) or not np.isfinite(np.r_[t,q,tcp,p]).all() or source not in ('stereo','fixed_tabletop'):
            self.reset();raise ValueError('invalid history sample')
        x=np.r_[q,tcp,p]
        if self.samples:
            dt=t-self.samples[-1][0]
            if dt<=0:
                self.reset();raise ValueError('non-increasing frame time')
            if dt>self.max_gap or source!=self.source:self.reset()
        self.source=source
        if self.samples:
            dt=t-self.samples[-1][0];raw=(x-self.samples[-1][1])/dt
            if np.max(np.abs(raw[:5]))>2. or np.linalg.norm(raw[5:8])>.5 or np.linalg.norm(raw[8:])>.25:
                self.reset();raise ValueError('velocity spike; rejected, no clipping')
            alpha=1-np.exp(-dt/self.tau)
            self.filtered=raw if self.filtered is None else self.filtered+alpha*(raw-self.filtered)
        self.samples.append((t,x.copy()))
        if len(self.samples)<3:return None
        points=np.array([s[1][8:] for s in self.samples]);spread=float(np.max(np.linalg.norm(points-np.median(points,axis=0),axis=1)))
        if spread>.005:
            self.reset();raise ValueError('tabletop position unstable >5 mm')
        v=self.filtered.copy()
        return dict(dq=v[:5],tcp_velocity=v[5:8],cube_velocity=v[8:],spread_m=spread)


def dynamic_obs(q,tcp,p,target,gap,frac,table_z,side,vel):
    from src.soarm101_observation import robot_features
    from src.rgbd_policy import rebuild
    if not np.isfinite(np.r_[q,tcp,p,target,gap,frac,table_z,side]).all() or not 0<=frac<=1 or not 0<=gap<=.12 or not .005<=side<=.1:
        raise ValueError('invalid observation input')
    # Command/reference and progress are deliberately measured/zero proxies: no commands executed.
    r=robot_features(q,vel['dq'],q,tcp,vel['tcp_velocity'],tcp,gap,frac,0.)
    c=np.array([abs(p[2]-table_z-side/2)<=.012,0,0],np.float32)
    obs=rebuild(r,p,vel['cube_velocity'],c,np.zeros(2),target)
    if obs.shape!=(46,) or obs.dtype!=np.float32 or not np.isfinite(obs).all():raise ValueError('invalid 46D observation')
    return obs


def paired_ok(result):
    return result.get('controller_status')=='computed_shadow_only' and all(k in result and not result[k].get('would_clip_joint_limit',True) for k in ('dls','qp')) and not any(k in result for k in ('dls_error','qp_error'))
