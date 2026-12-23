"""Shared simulation/hardware estimator, no simulator dependency.
Reuses Panda VelocityKF and rebuild; contacts are explicitly geometric proxies.
"""
from collections import deque
import numpy as np
from src.rgbd_policy import VelocityKF, rebuild, KNOWN

from src.task import SCHEMA
from src.soarm101_fixed_cube import FIXED_SOURCE, FRESH_RELEASE_SOURCES

class VisionTracker:
    def __init__(self,dt=.04,table_z=.1,half_size=.02,max_missing=5,hold_steps=4,release_opening_m=.048,transfer_distance=.05,transfer_margin_m=0.,*,table_plane=None):
        self.table_plane=table_plane
        self.dt=dt;self.table_z=table_z;self.half=half_size;self.max_missing=max_missing;self.hold_steps=hold_steps
        self.release_opening_m=float(release_opening_m)
        self.transfer_distance=float(transfer_distance)
        self.transfer_margin_m=float(transfer_margin_m)
        if not np.isfinite(self.transfer_margin_m) or not 0<=self.transfer_margin_m<=.005:raise ValueError("invalid visual transfer margin")
        if not np.isfinite(self.release_opening_m) or self.release_opening_m<=0:raise ValueError("invalid release opening")
        self.reset()
    def reset(self):
        self.kf=VelocityKF(self.dt);self.p=None;self.start=None;self.anchor=None;self.missing=0
        self.lift=False;self.transfer=False;self.streak=0;self.last_stamp=None;self.source='lost'
        self.window=deque();self.place_streak=0;self.release_streak=0
    def update(self,measurement,r,R,grasp_local,target,stamp,*,measurement_source="camera"):
        if measurement_source not in FRESH_RELEASE_SOURCES:raise ValueError("invalid measurement source")
        # Monocular is allowed only after stereo established both milestones and jaw is open.
        r=np.asarray(r,np.float32); R=np.asarray(R,float); target=np.asarray(target,float)
        if r.shape!=(30,) or R.shape!=(3,3) or target.shape!=(2,) or not np.isfinite(np.r_[r,R.ravel(),target,stamp]).all():raise ValueError('invalid sensor packet')
        if measurement_source==FIXED_SOURCE and (not self.lift or not self.transfer or r[28]<.8 or r[27]<self.release_opening_m):measurement=None
        if self.last_stamp is not None and stamp<=self.last_stamp:raise ValueError('non-increasing sensor timestamp')
        dt=self.dt if self.last_stamp is None else stamp-self.last_stamp
        # A long frame gap must break any evidence streak or anchor. On hardware
        # the outer watchdog also latches a fault; do not infer continuous dwell.
        if dt>max(.15,3*self.dt):
            self.streak=0;self.window.clear();self.place_streak=0;self.release_streak=0;self.anchor=None
        self.last_stamp=stamp
        # Same equations/noise model as original VelocityKF; update F,Q for actual dt.
        self.kf.F[:3,3:]=np.eye(3)*dt; G=np.vstack([np.eye(3)*dt*dt/2,np.eye(3)*dt]);self.kf.Q=G@G.T*9
        hand=r[21:24].astype(float);grasp=hand+R@grasp_local
        opening=float(r[27]);command=float(r[28]);closing=command<=.35
        fresh=measurement is not None
        if fresh:
            p=np.asarray(measurement,float)
            if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('invalid camera measurement')
            self.p=p.copy();self.missing=0;self.source=measurement_source
            if self.start is None:self.start=p.copy()
        else:
            self.missing+=1;self.source='lost'
            if self.p is None or self.missing>self.max_missing:
                self.kf.step(None);self.streak=0;self.window.clear();self.place_streak=0;self.release_streak=0;return None
            if self.anchor is not None and closing and max(0.,2*self.half-.018)<=opening<=2*self.half+.012:
                self.p=hand+R@self.anchor;self.source='hand_tracking'
            else:self.source='last_position'
        v=self.kf.step(self.p if fresh else None)
        if self.source=='hand_tracking':v=r[24:27].astype(float)
        elif not fresh:v=np.zeros(3)
        p=self.p.copy()
        height=p[2]-self.table_z if self.table_plane is None else self.table_plane.height(p)
        table=abs(height-self.half)<=.012
        # Both fields share a proxy; NOT independent touch sensors. Gripper angle-to-gap needs calibration.
        held=bool(closing and max(0.,2*self.half-.018)<=opening<=2*self.half+.012 and np.linalg.norm(p-grasp)<=.035)
        if fresh and measurement_source=='camera':
            self.anchor=R.T@(p-hand) if held else None
            start_height=self.start[2]-self.table_z if self.table_plane is None else self.table_plane.height(self.start)
            raised=height-start_height>=.025
            self.streak=self.streak+1 if raised and not table and held else 0
            self.lift=self.lift or self.streak>=self.hold_steps
            initial_error=np.linalg.norm(self.start[:2]-target)
            self.transfer=self.transfer or bool(self.lift and raised and held and not table and np.linalg.norm(p[:2]-self.start[:2])>=min(.035,.7*self.transfer_distance)+self.transfer_margin_m and initial_error-np.linalg.norm(p[:2]-target)>=min(.015,.3*self.transfer_distance))
            if held and self.lift:self.anchor=R.T@(p-hand)
        else:self.streak=0
        if not closing:self.anchor=None
        c=np.array([table,held,held],np.float32);h=np.array([self.lift,self.transfer],np.float32)
        # Independent fresh-frame dwell, never certify on an extrapolated observation.
        open_measured=opening>=self.release_opening_m and command>=.8
        released=bool(fresh and self.lift and self.transfer and table and not held and open_measured and np.linalg.norm(p[:2]-target)<=.025 and np.linalg.norm(v)<=.12)
        self.release_streak=self.release_streak+1 if released else 0
        if released:
            self.window.append((stamp,p.copy()))
            while len(self.window)>1 and self.window[1][0]<=stamp-.4:self.window.popleft()
        else:self.window.clear()
        stable=bool(len(self.window)>1 and stamp-self.window[0][0]>=.4-1e-8 and max(np.linalg.norm(x-self.window[0][1]) for _,x in self.window)<=.012)
        self.place_streak=self.place_streak+1 if stable and np.linalg.norm(v)<=.03 else 0
        obs=rebuild(r,p,v,c,h,target)
        return obs, {'source':self.source,'position':p,'velocity':v,'contacts':c,'history':h,'released':self.release_streak>=2,'online_success':self.place_streak>=3}


def robot_features(q,dq,q_cmd,hand,hand_velocity,hand_target,opening_m,grip_command,progress):
    q=np.asarray(q,float);dq=np.asarray(dq,float);q_cmd=np.asarray(q_cmd,float)
    if any(x.shape!=(5,) for x in (q,dq,q_cmd)):raise ValueError('expected 5 arm joints')
    raw=np.zeros(46,np.float32);raw[:5]=q;raw[7:12]=dq;raw[14:19]=q_cmd
    err=np.asarray(hand_target)-hand;raw[5:7]=err[:2];raw[12]=err[2]
    raw[21:24]=hand;raw[24:27]=hand_velocity;raw[38:40]=[opening_m,grip_command];raw[42]=np.clip(progress,0,1)
    r=raw[KNOWN].copy()
    if not np.isfinite(r).all():raise ValueError('invalid robot observation')
    return r
