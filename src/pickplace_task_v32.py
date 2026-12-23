"""V3.2 task computation only: no hardware imports, no connection or writes.
Restores original task reference/jaw semantics and RGB milestone estimator.
Not a powered deployment entry point. All outputs are proposals.
"""
import numpy as np
from src.control import alignment_guard, bounded_reference, command_angle, grip_angles
from src.soarm101_native_geometry import NOMINAL_GRIPPER_RANGE, jaw_gap_m, release_gap_m
from src.soarm101_observation import VisionTracker, robot_features
from src.soarm101_dls import yaw_error_rad
from src.table_plane_v326 import TablePlane

LOW=np.array([.19,-.12,.112]); HIGH=np.array([.33,.12,.24])

class PickPlaceTask:
    def __init__(self, q, tcp, jaw, target, *, table_z=.1, cube_side_m=.04,
                 max_steps=600, control_dt=.04, transfer_distance=.05, hold_steps=4, aperture=None, allow_tabletop=False, table_plane=None):
        self.q_cmd=np.array(q,float,copy=True); self.reference=np.array(tcp,float,copy=True)
        self.target=np.array(target,float,copy=True); self.jaw=float(jaw)
        self.table_z=float(table_z); self.side=float(cube_side_m); self.steps=0
        self.max_steps=int(max_steps); self.angles=grip_angles(*NOMINAL_GRIPPER_RANGE)
        if (self.q_cmd.shape!=(5,) or self.reference.shape!=(3,) or self.target.shape!=(2,)
            or not np.isfinite(np.r_[self.q_cmd,self.reference,self.target,self.jaw,self.table_z,self.side,control_dt,transfer_distance]).all()
            or not np.all(LOW<=self.reference) or not np.all(self.reference<=HIGH)
            or not np.all(LOW[:2]<=self.target) or not np.all(self.target<=HIGH[:2])
            or not NOMINAL_GRIPPER_RANGE[0]<=self.jaw<=NOMINAL_GRIPPER_RANGE[1]
            or self.max_steps<1 or control_dt<=0 or transfer_distance<=0 or hold_steps<1):
            raise ValueError('invalid task initial state')
        if not np.isclose(self.side,.04,rtol=0,atol=1e-6):
            raise ValueError('nominal trained 40 mm jaw mapping; physical 30 mm mapping not verified')
        self.aperture=aperture
        self.table_plane=table_plane if table_plane is not None else TablePlane.horizontal(self.table_z)
        self.tracker=VisionTracker(control_dt,self.table_z,self.side/2,hold_steps=hold_steps,
            release_opening_m=(aperture.release_mm/1000 if aperture is not None else release_gap_m(*NOMINAL_GRIPPER_RANGE)),transfer_distance=transfer_distance,table_plane=self.table_plane)
        self.obs=None; self.info=None; self.pending=None; self.ended=False
        self.stamp=None
        self.allow_tabletop=bool(allow_tabletop); self.grasp_started=False; self.source=None

    def tabletop_allowed(self,gap_m):
        return bool(self.allow_tabletop and not self.grasp_started and not self.tracker.lift
                    and not self.tracker.transfer and gap_m>=.045 and jaw_gap_m(self.jaw)>.045)

    def observe(self, *, q, dq, tcp, tcp_velocity, rotation, gap_m, cube, source, stamp):
        """Table-plane observations are allowed only before grasp; never lift evidence."""
        if self.ended: raise RuntimeError('task ended')
        self.obs=None; self.info=None; self.pending=None
        if cube is None or (source!='stereo' and not (source=='fixed_tabletop' and self.tabletop_allowed(gap_m))):
            self.tracker.streak=0; self.tracker.window.clear(); self.tracker.place_streak=0; self.tracker.release_streak=0
            raise ValueError('fresh stereo observation required after grasp begins; no proposal')
        p=np.asarray(cube,float); R=np.asarray(rotation,float); tcp=np.asarray(tcp,float)
        if (p.shape!=(3,) or tcp.shape!=(3,) or R.shape!=(3,3) or not np.isfinite(np.r_[p,tcp,R.ravel(),gap_m,stamp]).all()
            or not np.all(LOW<=tcp) or not np.all(tcp<=HIGH)
            or not np.all(LOW[:2]<=p[:2]) or not np.all(p[:2]<=HIGH[:2])
            or not self.table_z-.01<=p[2]<=HIGH[2] or self.table_plane.height(p)<-.005 or not 0<=gap_m<=.12
            or not np.allclose(R.T@R,np.eye(3),atol=1e-6) or np.linalg.det(R)<=0):
            raise ValueError('invalid measured geometry')
        if source=='fixed_tabletop' and abs(self.table_plane.height(p)-self.side/2)>.005:
            raise ValueError('tabletop observation has inconsistent height')
        if self.source is not None and source!=self.source:
            self.tracker.streak=0; self.tracker.window.clear(); self.tracker.place_streak=0; self.tracker.release_streak=0; self.tracker.anchor=None
            self.tracker.kf.x=None; self.tracker.kf.P=None
        self.source=source
        policy_gap=gap_m if self.aperture is None else self.aperture.physical_to_policy_mm(gap_m*1000)/1000
        lo,hi=NOMINAL_GRIPPER_RANGE
        r=robot_features(q,dq,self.q_cmd,tcp,tcp_velocity,self.reference,gap_m,(self.jaw-lo)/(hi-lo),self.steps/self.max_steps)
        obs,info=self.tracker.update(p,r,R,np.zeros(3),self.target,float(stamp),measurement_source='camera')
        # Tracker receives actual millimetres for contact and release evidence.
        # The actor alone receives the equivalent training-space opening (index 38).
        if source=='fixed_tabletop':
            # The existing tracker accepts camera measurements. Table Z here is
            # a prior, so suppress every contact/lift/release proxy explicitly.
            self.tracker.anchor=None; self.tracker.streak=0
            self.tracker.window.clear(); self.tracker.place_streak=0; self.tracker.release_streak=0
            obs[40:42]=0; obs[44:46]=0
            info=dict(info,contacts=obs[43:46].copy(),history=obs[40:42].copy(),released=False,online_success=False)
        obs[38]=policy_gap
        info=dict(info, local_table_z_mm=self.table_plane.z_at(p[:2])*1000, height_above_table_mm=self.table_plane.height(p)*1000, localization_source=source, height_measured=(source=='stereo'), physical_gap_mm=gap_m*1000, policy_gap_mm=policy_gap*1000,
                  physical_release_threshold_mm=self.tracker.release_opening_m*1000)
        self.obs=obs.copy(); self.info=info; self.rotation=R.copy(); self.tcp=tcp.copy(); self.stamp=float(stamp)
        self.ended=bool(info['online_success'] or self.steps>=self.max_steps)
        return obs.copy(), dict(info, evidence='original RGB geometric proxies, not tactile ground truth', hardware_motion_authorized=False)

    def propose(self, action):
        """Original simulation policy semantics, no Alpha 0.5 mm or 2 mm envelope."""
        if self.ended or self.obs is None or self.pending is not None: raise RuntimeError('fresh unconsumed observation required')
        a=np.asarray(action,float)
        if a.shape!=(4,) or not np.isfinite(a).all() or np.max(np.abs(a))>1.00001: raise ValueError('invalid action')
        a=np.clip(a,-1,1)
        if not self.tracker.lift:
            ref,jaw,flags=alignment_guard(a,self.tcp,self.reference,self.obs[27:30],'camera',self.jaw,self.angles,LOW,HIGH,self.table_plane.z_at(self.obs[27:29],self.side/2),yaw_error_rad(self.rotation),.003)
        else:
            ref=bounded_reference(self.reference,self.tcp,a[:3]*.003,LOW,HIGH)
            jaw=command_angle(a[3],self.angles);flags={}
        if flags.get('authorized_close'):
            if self.source!='stereo':
                raise RuntimeError('stereo required before grasp closure; tabletop position cannot verify lift')
            self.grasp_started=True
        self.pending=(ref.copy(),float(jaw))
        return dict(reference_m=ref.tolist(),nominal_jaw_rad=float(jaw),nominal_gap_mm=jaw_gap_m(jaw)*1000,
                    flags=flags,source_stamp=self.stamp,hardware_motion_authorized=False)

    def commit_observed_execution(self, q_cmd, *, executed_reference, executed_jaw):
        """Offline replay/integration seam. Caller must establish actual execution.
        Not an actuator or a verifier of motor motion. No automatic commit on send return.
        """
        if self.pending is None or self.ended: raise RuntimeError('no pending proposal')
        q=np.asarray(q_cmd,float);ref=np.asarray(executed_reference,float);jaw=float(executed_jaw)
        if q.shape!=(5,) or ref.shape!=(3,) or not np.isfinite(np.r_[q,ref,jaw]).all() or not np.allclose(ref,self.pending[0],atol=1e-9,rtol=0) or abs(jaw-self.pending[1])>1e-9:
            raise ValueError('execution does not match proposal')
        self.q_cmd=q.copy();self.reference=ref.copy();self.jaw=jaw;self.steps+=1
        self.pending=None;self.obs=None;self.info=None
