"""V6.5.1 simulation-only release gate and bounded Cartesian return reference.
Only sensor estimates and proprioception enter this module. No simulator truth.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ReturnSettings:
    release_samples: int = 2
    opening_m: float = .045
    open_command_frac: float = .65
    release_speed_m_s: float = .20
    retreat_m: float = .08
    retreat_speed_m_s: float = .05
    return_speed_m_s: float = .10
    max_reference_lead_m: float = .015
    home_tol_m: float = .005
    home_speed_m_s: float = .01
    settle_samples: int = 3
    return_timeout_s: float = 15.
    # Conservative orientation-independent bound from the supplied Panda hand
    # collision mesh, finger mesh/pads and full 0..40 mm finger travel.
    hand_envelope_m: float = .130
    descent_clearance_m: float = .020
    def __post_init__(self):
        for k,v in vars(self).items():
            if not np.isfinite(v) or v <= 0: raise ValueError(k)
        if self.open_command_frac > 1 or self.opening_m <= .04: raise ValueError('Unsafe release gate settings')

class ReleaseGate:
    def __init__(self, settings, table_z, rules):
        self.s=settings; self.table_z=table_z; self.rules=rules; self.streak=0
    def update(self,row,r):
        # No ground-truth fields are used. Loose speed gate is NOT success.
        keys=('est_x','est_y','est_z','est_vx','est_vy','est_vz','target_x','target_y','est_lift','est_transfer','est_table','est_left','est_right','touch_table')
        ok=False
        if row.get('source')=='rgbd' and all(k in row for k in keys) and np.isfinite([row[k] for k in keys]).all() and np.isfinite(r).all():
            p=np.array([row['est_x'],row['est_y'],row['est_z']]); v=np.array([row['est_vx'],row['est_vy'],row['est_vz']])
            ok=bool(row['est_lift'] and row['est_transfer'] and row['est_table'] and row['touch_table'] and not row['est_left'] and not row['est_right'] and np.linalg.norm(p[:2]-[row['target_x'],row['target_y']])<=self.rules.xy_tol_mm/1000 and abs(p[2]-self.table_z-.02)<=self.rules.z_tol_mm/1000 and np.linalg.norm(v)<=self.s.release_speed_m_s and r[27]>=self.s.opening_m and r[28]>=self.s.open_command_frac)
        self.streak=self.streak+1 if ok else 0
        return self.streak>=self.s.release_samples

def bounded_step(start, goal, max_step):
    d=np.asarray(goal,float)-start; n=np.linalg.norm(d)
    return np.asarray(goal,float).copy() if n<=max_step else np.asarray(start,float)+d*(max_step/n)

class ReturnPath:
    """Lift first, traverse at clearance height, then descend to home.
    Workspace checks are NOT a collision planner. Measured arrival gates each leg.
    """
    names=('retreat','return_xy','return_home')
    def __init__(self,home,release,low,high,settings,dt):
        self.s=settings; self.dt=float(dt); self.home=np.asarray(home,float).copy(); self.ref=np.asarray(release,float).copy()
        self.low=np.asarray(low,float); self.high=np.asarray(high,float)
        z=max(self.home[2],self.ref[2]+settings.retreat_m)
        self.goals=[np.r_[self.ref[:2],z],np.r_[self.home[:2],z],self.home.copy()]
        if not np.isfinite(np.r_[self.home,self.ref,self.low,self.high]).all() or any(np.any(g<self.low) or np.any(g>self.high) for g in self.goals+[self.ref]):
            raise ValueError('return_workspace_unreachable')
        self.index=0; self.streak=0; self.done=False
    @property
    def phase(self): return 'home_reached' if self.done else self.names[self.index]
    def next(self,p,v):
        p=np.asarray(p,float); v=np.asarray(v,float)
        if not np.isfinite(np.r_[p,v]).all(): raise ValueError('invalid_robot_state')
        goal=self.goals[self.index]
        if np.linalg.norm(p-goal)<=self.s.home_tol_m and np.linalg.norm(v)<=self.s.home_speed_m_s:
            self.streak+=1
        else: self.streak=0
        if self.streak>=self.s.settle_samples:
            if self.index==2:
                self.done=True; self.ref=self.home.copy(); return None
            self.index+=1; self.streak=0; self.ref=goal.copy(); goal=self.goals[self.index]
        speed=self.s.retreat_speed_m_s if self.index in (0,2) else self.s.return_speed_m_s
        # Do not accumulate arbitrarily distant targets as the original actor can.
        proposed=bounded_step(self.ref,goal,speed*self.dt)
        self.ref=bounded_step(p,proposed,self.s.max_reference_lead_m)
        self.ref=np.clip(self.ref,self.low,self.high)
        return self.ref.copy()


def _segment_distance(point, start, end):
    """Minimum Euclidean distance from a point to a closed line segment."""
    d=end-start; denom=float(d@d)
    t=0. if denom==0. else float(np.clip((point-start)@d/denom,0.,1.))
    return float(np.linalg.norm(point-(start+t*d)))


def descent_check(row, measured, reference, home, table_z, settings):
    """Conservative hand/finger swept sphere vs estimated cube and table.

    Check only when about to enter/continue final descent. The complete
    remaining descent, including the immediate reference, is checked. Uses
    fresh RGB-D center, known 40 mm cube, calibrated table plane and robot
    measurement. No object pose/contact truth. This is not full-arm planning.
    Returns (reason or None, diagnostic dict), without modifying the row.
    """
    if row.get('source')!='rgbd':
        return 'home_descent_no_fresh_rgbd', {}
    try:
        cube=np.array([row[k] for k in ('est_x','est_y','est_z')],float)
        p,ref,goal=(np.asarray(x,float) for x in (measured,reference,home))
        if any(x.shape!=(3,) for x in (cube,p,ref,goal)) or not np.isfinite(np.r_[cube,p,ref,goal,table_z]).all():
            raise ValueError('invalid geometry')
    except (KeyError,TypeError,ValueError):
        return 'home_descent_invalid_geometry', {}
    # A sphere around the cube covers arbitrary cube orientation.
    cube_radius=np.sqrt(3.)*.020
    distance=min(_segment_distance(cube,p,ref),_segment_distance(cube,ref,goal))
    object_gap=distance-settings.hand_envelope_m-cube_radius
    table_gap=min(p[2],ref[2],goal[2])-settings.hand_envelope_m-table_z
    diag=dict(descent_object_clearance_mm=1000*float(object_gap),
              descent_table_clearance_mm=1000*float(table_gap),
              descent_required_clearance_mm=1000*settings.descent_clearance_m)
    if table_gap < settings.descent_clearance_m:
        return 'home_descent_table_clearance',diag
    if object_gap < settings.descent_clearance_m:
        return 'home_descent_object_clearance',diag
    return None,diag
