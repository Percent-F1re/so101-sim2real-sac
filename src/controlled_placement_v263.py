"""Opt-in SIM-only placement supervisor. SI units, observable inputs only.

A blue-blob center is not an exact cube pose or bottom clearance. The gap
below is nominal (upright cube), not a hardware-certified safety bound.
No object truth, contact labels, or physical milestone enters this module.
"""
from dataclasses import dataclass
import numpy as np
from src.grip_stability_v2631 import GripStability

MODE = 'controlled'
DT = .04
SPEED = .010
XY_READY = .010
XY_CAPTURE = .030
GAP_GOAL = .006
GAP_MIN = .003
GAP_MAX = .009
MAX_SECONDS = 10.
HOLD_GAP_MAX = .040
OPEN_TIMEOUT = 2.
TABLE_MARGIN = .002

@dataclass
class Decision:
    ref: np.ndarray
    jaw: float
    reason: str
    abort: bool = False
    release: bool = False


def table_clearance(vertices, hand, goal, table_z, margin=TABLE_MARGIN):
    """Translated mesh envelope; not a full swept-arm collision check."""
    v,h,g = (np.asarray(x,float) for x in (vertices,hand,goal))
    if v.ndim!=2 or v.shape[1]!=3 or not len(v) or h.shape!=(3,) or g.shape!=(3,) or not np.isfinite(np.r_[v.ravel(),h,g,table_z,margin]).all() or margin<0:
        return False
    return bool(v[:,2].min()+min(0.,g[2]-h[2]) >= table_z+margin)


class ControlledPlacement:
    def __init__(self, *, stable_grasp=False, grip_target=.036):
        if not stable_grasp and grip_target!=.036:
            raise ValueError('tight grip requires stable grasp supervision')
        self.stable_grasp=bool(stable_grasp);self.grip=GripStability(target_gap=grip_target);self.reset()
    def reset(self):
        self.phase='idle';self.started=None;self.hold_jaw=None;self.offset=None
        self.xy_hold=None;self.release_ref=None;self.streak=0;self.last_p=None
        self.last_stamp=None;self.release_issued=False;self.opened_at=None
        self.grip.reset()

    def plan(self, *, stamp, source, obs, hand, ref, target, rotation, measured_gap,
             current_jaw, requested_jaw, requested_gap, current_gap, open_jaw,
             low, high, table_z, half, clearance, opening_clearance, grip_clearance=None):
        """Return None before takeover; thereafter exclusively own XYZ and jaw.

        clearance(goal) checks current measured robot mesh against table.
        opening_clearance(goal) also checks nominal jaw-angle sweep.
        Neither callback may inspect the object's true pose or contacts.
        """
        y,h,r,t,R,lo,hi=(np.asarray(x,float) for x in (obs,hand,ref,target,rotation,low,high))
        def stop(reason):
            self.phase='aborted';self.streak=0
            return Decision(h.copy(),float(open_jaw if self.release_issued else current_jaw if self.hold_jaw is None else self.hold_jaw),reason,True)
        if self.phase=='aborted': return stop('already_aborted')
        if self.phase=='opening':
            # Never reclose or resume actor following an authorized release.
            if not np.isfinite(stamp) or stamp-self.opened_at>OPEN_TIMEOUT: return stop('release_confirmation_timeout')
            return Decision(self.release_ref.copy(),float(open_jaw),'await_release_gate')
        if y.shape!=(46,) or h.shape!=(3,) or r.shape!=(3,) or t.shape!=(2,) or R.shape!=(3,3) or lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite(np.r_[y,h,r,t,R.ravel(),lo,hi,stamp,measured_gap,current_jaw,requested_jaw,requested_gap,current_gap,open_jaw,table_z,half]).all():
            return stop('invalid_feedback')
        p=y[27:30]; gap=float(p[2]-table_z-half); err=float(np.linalg.norm(p[:2]-t))
        held=bool(y[44]>.5 and y[45]>.5 and .022<=measured_gap<=.052 and current_gap<=HOLD_GAP_MAX and y[39]<=.35 and np.linalg.norm(p-h)<=.035)
        if self.phase=='idle':
            if not (y[40]>.5 and requested_gap>HOLD_GAP_MAX):return None
            # Intercept before the actor's jaw-opening target is applied.
            self.hold_jaw=float(current_jaw)
            if source!='camera' or not held or not y[41]>.5 or err>XY_CAPTURE:
                return stop('unsafe_open_intent')
            self.started=float(stamp);self.offset=R.T@(p-h);self.phase='align'
            if self.stable_grasp:
                self.grip.begin(self.offset,stamp,current_jaw);self.phase='grip'
            r=h.copy()  # discard any previously queued upward/lateral reference
        if stamp-self.started>MAX_SECONDS+1e-9:return stop('placement_timeout')
        if source!='camera':
            self.streak=0;self.last_p=None;self.last_stamp=None
            if self.stable_grasp:self.grip.missing()
            if source=='lost':return stop('placement_tracking_lost')
            return Decision(h.copy(),self.hold_jaw,'wait_fresh_stereo')
        if not (held and y[40]>.5 and y[41]>.5):return stop('grasp_proxy_invalid')
        if R[2,2]>-.80 or np.linalg.norm(R.T@(p-h)-self.offset)>.012:return stop('pose_or_grasp_offset_changed')
        if err>XY_CAPTURE or gap<GAP_MIN:return stop('outside_placement_region')
        if self.stable_grasp:
            relative=R.T@(p-h)
            if self.phase=='grip':
                status,jaw=self.grip.preload(relative,stamp,self.hold_jaw,measured_gap)
                if status not in ('grip_preload','grip_stabilize','grip_ready'):return stop(status)
                # Check the proposed closing sweep at measured arm pose.
                if grip_clearance is None or not clearance(h) or not grip_clearance(h,jaw):
                    return stop('grip_table_clearance')
                self.hold_jaw=float(jaw)
                if status=='grip_ready':
                    self.phase='align'
                # A fresh frame after stabilization is required to move.
                return Decision(h.copy(),self.hold_jaw,status)
            status=self.grip.monitor(relative,stamp)
            if status=='grip_slip_hold':
                self.streak=0;self.last_p=None;self.last_stamp=None
                if not clearance(h):return stop('table_clearance')
                return Decision(h.copy(),self.hold_jaw,status)
            if status!='ok':return stop(status)
        if self.last_stamp is not None and not 0<stamp-self.last_stamp<=DT+1e-6:
            self.streak=0;self.last_p=None
        prev=self.last_p;self.last_p=p.copy();self.last_stamp=float(stamp)
        def move(goal,reason):
            goal=np.asarray(goal,float)
            # Leash prevents reference accumulation while the arm lags.
            d=goal-h;n=np.linalg.norm(d)
            if n>.002:goal=h+d*.002/n
            if np.any(goal<lo) or np.any(goal>hi):return stop('workspace_limit')
            if not clearance(goal):return stop('table_clearance')
            return Decision(goal,self.hold_jaw,reason)
        if self.phase=='align':
            if err>XY_READY:
                if gap<.015:return stop('too_low_for_lateral_alignment')
                d=t-p[:2];d*=min(SPEED*DT/np.linalg.norm(d),1.)
                goal=h.copy();goal[:2]=r[:2]+d;goal[2]=h[2]
                return move(goal,'align_xy')
            self.xy_hold=h[:2].copy();self.phase='descend';r=h.copy()
        if err>.015:return stop('xy_drift')
        if np.linalg.norm(h[:2]-self.xy_hold)>.005:return stop('tcp_xy_drift')
        goal=h.copy();goal[:2]=self.xy_hold
        if gap>GAP_MAX:
            self.phase='descend';self.streak=0
            goal[2]=max(h[2]-(gap-GAP_GOAL),min(h[2],r[2])-min(SPEED*DT,gap-GAP_GOAL))
            return move(goal,'descend')
        # Stop advancing Z before release; require fresh settled evidence.
        self.phase='settle'
        stable=bool(err<=.012 and prev is not None and np.linalg.norm(p-prev)<=.002 and np.linalg.norm(y[24:27])<=.012 and np.linalg.norm(y[30:33])<=.030)
        self.streak=self.streak+1 if stable else 0
        hold=move(goal,'settle')
        if hold.abort:return hold
        if self.streak<3:return hold
        if not opening_clearance(hold.ref):return stop('opening_table_clearance')
        self.phase='opening';self.release_issued=True;self.release_ref=hold.ref.copy();self.opened_at=float(stamp)
        return Decision(self.release_ref.copy(),float(open_jaw),'controlled_open',release=True)
