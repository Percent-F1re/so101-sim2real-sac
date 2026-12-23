"""Controller-independent action contract.
No object simulator state or contact information is used by controllers.
"""
import numpy as np
from src.soarm101_native_geometry import angle_for_gap_m, jaw_gap_m


def grip_angles(closed, opened):
    return (angle_for_gap_m(.036,closed,opened), angle_for_gap_m(.038,closed,opened),float(opened))


def command_angle(action, angles):
    lo,mid,hi=angles; a=float(np.clip(action,-1,1))
    return mid+a*(mid-lo if a<=0 else hi-mid)


def inverse_angle(angle, angles):
    lo,mid,hi=angles
    return float(np.clip((angle-mid)/(mid-lo if angle<=mid else hi-mid),-1,1))


def bounded_reference(target,hand,delta,low,high,leash=.008):
    target,hand,delta,low,high=map(lambda x:np.asarray(x,float),(target,hand,delta,low,high))
    if any(x.shape!=(3,) for x in (target,hand,delta,low,high)) or not np.isfinite(np.r_[target,hand,delta,low,high,leash]).all() or leash<=0:raise ValueError('invalid reference')
    goal=np.clip(target+delta,low,high); err=goal-hand
    return np.clip(hand+err*min(1.,leash/max(np.linalg.norm(err),1e-12)),low,high)


def alignment_guard(action,hand,reference,cube,source,previous_angle,angles,low,high,table_center,yaw_error,step=.003):
    """Optional pre-Lift V30 alignment envelope, not a scripted controller.
    After observed lift the environment bypasses this envelope for transport.
    """
    a,h,ref,p=map(lambda x:np.asarray(x,float),(action,hand,reference,cube))
    a=np.clip(a,-1,1);flags=dict(blocked_close=False,blocked_descent=False,blocked_lateral=False,authorized_close=False)
    if source not in ('camera','state'):return h.copy(),previous_angle,{'tracking_hold':True}
    latched=jaw_gap_m(previous_angle)<=.045
    goal=bounded_reference(ref,h,step*a[:3],low,high)
    xy=np.linalg.norm(h[:2]-p[:2]);clearance=table_center+.035
    if h[2]<clearance-.003:
        if latched:
            flags['blocked_lateral']=bool(np.linalg.norm(goal[:2]-ref[:2])>1e-7);goal[:2]=ref[:2]
        elif xy>.008 or np.linalg.norm(goal[:2]-p[:2])>.008:
            flags['blocked_lateral']=bool(np.linalg.norm(goal[:2]-h[:2])>1e-7);goal[:2]=h[:2]
        else:
            d=goal[:2]-h[:2];n=np.linalg.norm(d)
            if n>.002:goal[:2]=h[:2]+d*.002/n;flags['blocked_lateral']=True
    if not latched and (xy>.008 or np.linalg.norm(goal[:2]-p[:2])>.008):
        floor=min(h[2],clearance)
        if goal[2]<floor:goal[2]=floor;flags['blocked_descent']=True
    if goal[2]<table_center-.003:goal[2]=table_center-.003;flags['blocked_descent']=True
    goal=bounded_reference(h,h,goal-h,low,high)
    ready=(xy<=.008 and abs(h[2]-table_center)<=.007 and np.linalg.norm(goal[:2]-p[:2])<=.008
           and abs(goal[2]-table_center)<=.007 and abs(yaw_error)<=np.deg2rad(5) and np.linalg.norm(ref-h)<=.005)
    requested=command_angle(a[3],angles);wants=jaw_gap_m(requested)<=.045
    if wants and (latched or ready):flags['authorized_close']=True;return goal,requested,flags
    flags['blocked_close']=bool(wants);return goal,float(angles[2]),flags

