"""Return-only clearance-limited final descent; original nominal Home tolerance.

The caller supplies a fresh-sensor geometry check for the entire candidate
sweep (including the immediate reference). No object truth or new clearance
threshold is used. Intermediate goals outside the original tolerance are NOT
success. This is not a full-arm planner or hardware safety guarantee.
"""
from dataclasses import dataclass
import numpy as np
from src.return_supervisor_v65 import bounded_step

@dataclass
class HomeDecision:
    reference: np.ndarray | None
    goal: np.ndarray | None
    done: bool = False
    reason: str = ''

class AdaptiveHomeDescent:
    def __init__(self, home, low, high, settings, dt):
        self.home=np.asarray(home,float).copy();self.low=np.asarray(low,float);self.high=np.asarray(high,float)
        self.s=settings;self.dt=float(dt);self.streak=0;self.hold=None
        if any(v.shape!=(3,) for v in (self.home,self.low,self.high)) or not np.isfinite(np.r_[self.home,self.low,self.high,self.dt]).all() or self.dt<=0 or np.any(self.home<self.low) or np.any(self.home>self.high):
            raise ValueError('invalid adaptive home configuration')

    def update(self, hand, velocity, previous, check):
        """check(hand, reference, goal, kind) -> 'clear' or rejection reason.

        Only cube_overlap permits alternative reference probes. All other
        reasons stop. No command is returned unless its sweep passed.
        """
        h,v,prev=(np.asarray(x,float) for x in (hand,velocity,previous))
        if any(x.shape!=(3,) for x in (h,v,prev)) or not np.isfinite(np.r_[h,v,prev]).all() or np.any(h<self.low) or np.any(h>self.high):
            return HomeDecision(None,None,reason='invalid_robot_state')
        tol=self.s.home_tol_m
        # A measured pose already inside the original acceptance ball may be
        # held, but must pass a fresh safety check on every settling sample.
        if np.linalg.norm(h-self.home)<=tol:
            if self.hold is None:self.hold=h.copy()
            goal=self.hold.copy()
            reason=check(h,goal,goal,'adaptive_hold')
            if reason!='clear':
                self.streak=0;return HomeDecision(None,None,reason=reason)
            self.streak=self.streak+1 if np.linalg.norm(v)<=self.s.home_speed_m_s else 0
            return HomeDecision(goal,goal,self.streak>=self.s.settle_samples,'clear')
        self.streak=0;self.hold=None
        # Prefer nominal home; search upward in quarter-tolerance increments,
        # then larger clearance waypoints. The latter never count as arrival.
        offsets=[0.,tol/4,tol/2,3*tol/4,tol]
        z=2*tol
        while z<=self.high[2]-self.home[2]+1e-12:
            offsets.append(z);z*=2
        for dz in offsets:
            goal=self.home+np.array([0.,0.,dz])
            if goal[2]>h[2]+1e-12 or np.any(goal>self.high):continue
            # Discard a previous reference below the candidate safe plane.
            # In particular, do not carry an unapproved nominal descent into
            # the fallback; start from measured TCP on entry or on replan.
            start=h if prev[2]<goal[2] else prev
            ref=bounded_step(start,goal,self.s.retreat_speed_m_s*self.dt)
            ref=bounded_step(h,ref,self.s.max_reference_lead_m)
            ref=np.clip(ref,self.low,self.high)
            reason=check(h,ref,goal,'adaptive_candidate')
            if reason=='clear':return HomeDecision(ref,goal,reason='clear')
            if reason!='cube_overlap':return HomeDecision(None,None,reason=reason)
        return HomeDecision(None,None,reason='cube_overlap')
