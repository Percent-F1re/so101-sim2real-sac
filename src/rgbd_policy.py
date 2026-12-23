"""Causal RGB-D tracking and observation reconstruction; no object oracle."""
import numpy as np
KNOWN=np.r_[0:27,38:40,42:43]


def robot_input(obs):
    a=np.asarray(obs)
    if a.shape!=(46,) or a.dtype!=np.float32:raise ValueError('Expected original float32 46D observation')
    r=a[KNOWN].copy()
    if not np.isfinite(r).all():raise ValueError('Nonfinite robot observation')
    return r


def rebuild(r,p,v,c,h,target):
    y=np.zeros(46,np.float32);y[KNOWN]=r;y[27:30]=p;y[30:33]=v;y[33:36]=p-r[21:24];y[36:38]=target-p[:2];y[40:42]=h;y[43:46]=c
    if not np.isfinite(y).all():raise ValueError('Invalid reconstructed state')
    return y


class VelocityKF:
    """Standard constant-velocity Kalman filter. Raw measured position stays
    in the actor input to avoid position lag. KF velocity is optional.
    """
    def __init__(self,dt):
        self.dt=dt;self.x=None;self.P=None
        self.F=np.eye(6);self.F[:3,3:]=np.eye(3)*dt
        G=np.vstack([np.eye(3)*dt*dt/2,np.eye(3)*dt]);self.Q=G@G.T*9
        self.H=np.eye(6)[:3];self.R=np.eye(3)*.003**2
    def step(self,p):
        if self.x is None:
            if p is None:return np.zeros(3)
            self.x=np.r_[p,np.zeros(3)];self.P=np.diag([.003**2]*3+[.1**2]*3)
        else:
            self.x=self.F@self.x;self.P=self.F@self.P@self.F.T+self.Q
            if p is not None:
                K=np.linalg.solve(self.H@self.P@self.H.T+self.R,self.H@self.P).T
                self.x+=K@(p-self.H@self.x);J=np.eye(6)-K@self.H;self.P=J@self.P@J.T+K@self.R@K.T
        return self.x[3:].copy()


class History:
    def __init__(self,n=5):self.n=n;self.streak=0;self.lift=False;self.transfer=False
    def update(self,p,start,c):
        raised=p[2]-start[2]>=.04
        self.streak=self.streak+1 if raised and c[0]==0 and c[1]==1 and c[2]==1 else 0
        self.lift=self.lift or self.streak>=self.n
        self.transfer=self.transfer or (self.lift and not c[0] and raised and np.linalg.norm(p[:2]-start[:2])>=.035)
        return np.array([self.lift,self.transfer],np.float32)


def contacts(r,p,table_z,grasp):
    # Approximate from observable pose/opening, not MuJoCo contact records.
    on_table=abs(p[2]-(table_z+.02))<=.012
    held=(.025<=r[27]<=.049 and r[28]<=.15 and np.linalg.norm(p-grasp)<=.035)
    return np.array([on_table,held,held],np.float32)


class Tracker:
    def __init__(self,dt,table_z,hold_steps=5,max_missing=5):
        self.table_z=table_z;self.kf=VelocityKF(dt);self.hist=History(hold_steps);self.max_missing=max_missing
        self.start=None;self.p=None;self.anchor=None;self.missing=0
    def step(self,detection,r,hand_R,grasp_local):
        hand=r[21:24].astype(float);R=np.asarray(hand_R,float);grasp=hand+R@grasp_local
        raw=detection.position
        if raw is not None:
            self.p=np.asarray(raw,float).copy();self.missing=0;source='rgbd'
            if self.start is None:self.start=self.p.copy()
            c=contacts(r,self.p,self.table_z,grasp)
            self.anchor=R.T@(self.p-hand) if c[1] and c[2] else None
        else:
            self.missing+=1;source='lost'
            if self.p is not None and self.missing<=self.max_missing:
                if self.anchor is not None and .025<=r[27]<=.049 and r[28]<=.15:
                    self.p=hand+R@self.anchor;source='hand_tracking'
                else:
                    self.anchor=None;source='last_position'
            else:
                self.kf.step(None);return None,None,None,None,source
        v=self.kf.step(self.p if source=='rgbd' else None)
        if source=='hand_tracking':v=r[24:27].astype(float)
        if source=='last_position':v=np.zeros(3)
        c=contacts(r,self.p,self.table_z,grasp);h=self.hist.update(self.p,self.start,c)
        return self.p.copy(),v,c,h,source


def actor_obs(mode,obs,r,p,v,c,h,target):
    if mode in ('position','position_velocity','position_contacts'):
        y=np.asarray(obs).copy();y[27:30]=p;y[33:36]=p-r[21:24];y[36:38]=target-p[:2]
        if mode=='position_velocity':y[30:33]=v
        if mode=='position_contacts':y[43:46]=c
        return y
    if mode=='full_command' or mode=='full_zero':v=np.zeros(3)
    if mode in ('full_command','full_zero','full_kf'):
        return rebuild(r,p,v,c,h,target)
    raise ValueError(mode)
