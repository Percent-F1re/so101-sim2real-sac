"""Task semantics and Panda-style progress/event rewards. Units: SI."""
import numpy as np
SCHEMA='so101-clean-v1-46d-cartesian4'


def mask_task(obs,task):
    obs=np.asarray(obs,np.float32).copy()
    if task=='lift':obs[36:38]=0.;obs[41]=0.
    return obs


def release_gate(obs,source,open_fraction,target,center_z,*,allow_fixed=False):
    # No simulator force or contact truth. Requires observed lift/transport.
    y=np.asarray(obs,float)
    return bool((source in ('camera','state') or (allow_fixed and source=='fixed_cube')) and y[40]>.5 and y[41]>.5 and open_fraction>=.95
                and y[39]>=.8 and np.linalg.norm(y[27:29]-target)<=.020
                and abs(y[29]-center_z)<=.010 and np.linalg.norm(y[30:33])<=.12)


def placement_ok(s,opening,lift,transfer,drift):
    return bool(lift and transfer and opening>=.8 and s['table_contact']>0 and not s['fixed_contact']
      and not s['moving_contact'] and s['cube_xy_error_m']<=.020 and abs(s['bottom_gap_m'])<=.005
      and s['cube_speed_m_s']<=.030 and drift<=.005)


def reward_step(prev,s,a,dprev,d,old_lift,old_transfer,new_lift,new_transfer,success,task,table_hit,nonjaw,lost,macro):
    """Panda-style distance difference and once-only milestone bonuses.
    SO-101 distances are shorter, so progress gains are rescaled. Dense
    pinch/height reward precedes the lift event; no hold-forever bonus.
    Privileged physical state is used ONLY here and for audits/training stops.
    """
    r=-.01-.002*float(np.sum(np.asarray(a)[:3]**2))-.25*table_hit-.25*nonjaw
    if not old_lift:
        r+=60.*float(np.clip(dprev-d,-.03,.03))
        r+=1.0*(int(s['grasped'])-int(prev['grasped']))
        if s['grasped'] and not s['table_contact']:
            r+=180.*float(np.clip(s['rise_m']-prev['rise_m'],-.03,.03))
        if not prev['grasped'] and not s['grasped'] and prev['table_contact'] and s['table_contact']:
            r-=60.*min(float(np.linalg.norm(s['cube_xyz_m'][:2]-prev['cube_xyz_m'][:2])),.025)
    if new_lift:r+=10.
    if old_lift and not old_transfer:
        if s['grasped'] and not s['table_contact']:
            r+=120.*float(np.clip(prev['cube_xy_error_m']-s['cube_xy_error_m'],-.03,.03))
            r+=60.*float(np.clip(min(s['rise_m'],.04)-min(prev['rise_m'],.04),-.03,.03))
        if prev['grasped'] and not s['grasped']:r-=3.
    if new_transfer:r+=12.
    if old_transfer:
        r+=120.*float(np.clip(prev['cube_xy_error_m']-s['cube_xy_error_m'],-.03,.03))
        if s['cube_xy_error_m']<=.020:
            r+=80.*float(np.clip(abs(prev['bottom_gap_m'])-abs(s['bottom_gap_m']),-.03,.03))
        if prev['grasped'] and not s['grasped'] and (s['cube_xy_error_m']>.020 or abs(s['bottom_gap_m'])>.010):r-=3.
    if success:r+=30. if task=='lift' else 50.
    elif macro:r-=5.
    if lost:r-=2.
    return float(r)
