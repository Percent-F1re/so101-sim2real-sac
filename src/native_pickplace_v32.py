"""Full-task planning helpers; no hardware access in this module.

The 3 mm/axis policy contract is retained. One bounded native command is
planned at a time; a successful return is not proof of physical motion.
"""
import math
import numpy as np
from src.pickplace_task_v32 import PickPlaceTask, LOW, HIGH
from src.table_plane_v326 import TablePlane
from src.native_beta_v3130 import ARM, JOINTS, need
from src.soarm101_native_geometry import jaw_gap_m, NOMINAL_GRIPPER_RANGE

# Conservative initial deployment values, NOT the simulation servo rate.
# No cumulative 2 mm/1 degree envelope and no three-policy-step limit.
MAX_ARM_STEP_DEG = .9
MAX_JAW_STEP_PCT = 1.
NATIVE_RELATIVE_LIMIT = 1.2
INTEGRATION_S = .25
ARM_SPEED_RAD_S = .12
ENCODER_DEG = 360./4096

# Fixed task command in MuJoCo world, metres. Matches the simulation's
# nominal CUBE_START_XY=(.238,0) + positive-Y transfer distance .05 m.
# Edit this constant once if the physical placement site is changed.
TARGET_WORLD_XY_M = (.238, .050)


def fixed_target():
    target=np.asarray(TARGET_WORLD_XY_M,dtype=float)
    need(target.shape==(2,) and np.isfinite(target).all() and np.all(LOW[:2]<=target) and np.all(target<=HIGH[:2]),'invalid built-in world target')
    return target.copy()

class FullTask(PickPlaceTask):
    def commit_command(self, q_command, jaw_command):
        """Commit a legal transmitted/settled command, not a claimed grasp.

        Reference is the original bounded policy target; joint and jaw command
        fields reflect the actual limited command. Caller checks feedback first.
        An empty action can update only the reference/progress, not motion count.
        """
        need(self.pending is not None and not self.ended, 'no pending task command')
        q=np.asarray(q_command,float); jaw=float(jaw_command)
        reference, desired=self.pending
        need(q.shape==(5,) and np.isfinite(q).all() and math.isfinite(jaw),'invalid committed command')
        need(min(self.jaw,desired)-1e-8<=jaw<=max(self.jaw,desired)+1e-8,'jaw command not on requested segment')
        self.q_cmd=q.copy();self.reference=reference.copy();self.jaw=jaw
        self.steps+=1;self.pending=None;self.obs=None;self.info=None


def check_workspace(mapping,fk,fb,pose):
    mapping.check_pose(fb)
    q=np.asarray(mapping.model_rad(fb),float)
    fk.update(q)
    need(np.all(LOW<=fk.position) and np.all(fk.position<=HIGH),'TCP outside original task workspace')
    # The original task assumes top-down pickup, not arbitrary sideways poses.
    need(float(fk.rotation[2,2])<=-.8,'tool no longer points down')
    need(pose.errors(fk.rotation)['rotation_deg']<=8.,'tool orientation tracking fault')
    return q


def verify_geometry(p, target, table_z, *, baseline=None, table_plane=None):
    """Validate the observed reset geometry; no user-entered cube coordinate.

    An optional baseline is a previous visual measurement, used only to detect
    movement before the first command. It is NOT independent calibration proof.
    """
    p,target=map(lambda x:np.asarray(x,float),(p,target))
    need(p.shape==(3,) and target.shape==(2,) and np.isfinite(np.r_[p,target,table_z]).all(),'invalid observed world coordinates')
    need(np.all(LOW[:2]<=p[:2]) and np.all(p[:2]<=HIGH[:2]),'initial visual cube outside task workspace')
    need(np.all(LOW[:2]<=target) and np.all(target<=HIGH[:2]),'invalid built-in world target')
    plane=table_plane if table_plane is not None else TablePlane.horizontal(table_z)
    h=plane.height(p)
    need(abs(h-.02)<=.005,f'40 mm cube is not at expected tabletop center: normal height {h*1000:.3f} mm (expected 20 mm), local table Z {plane.z_at(p[:2])*1000:.3f} mm')
    need(np.linalg.norm(p[:2]-target)>=.045,'initial cube and target must be separated for transfer')
    if baseline is not None:
        baseline=np.asarray(baseline,float)
        need(baseline.shape==(3,) and np.isfinite(baseline).all(),'invalid visual baseline')
        need(np.linalg.norm(p-baseline)<=.005,'cube moved or visual estimate changed since visual reset (5 mm)')


def plan_command(mapping,fk,fb,pose,proposal,task,qp=None):
    q=check_workspace(mapping,fk,fb,pose); tcp=fk.position.copy()
    ref=np.asarray(proposal['reference_m'],float)
    need(ref.shape==(3,) and np.isfinite(ref).all() and np.all(LOW<=ref) and np.all(ref<=HIGH),'invalid policy reference')
    # Pose.velocity is the existing DLS / PlaCo backend, with the initial axis.
    dq=np.asarray(pose.velocity(fk,ref,qp),float)
    need(dq.shape==(5,) and np.isfinite(dq).all(),'invalid controller output')
    dq*=min(1.,ARM_SPEED_RAD_S/max(np.max(np.abs(dq)),1e-12),
            np.deg2rad(MAX_ARM_STEP_DEG)/(INTEGRATION_S*max(np.max(np.abs(dq)),1e-12)))
    qnext=q+INTEGRATION_S*dq
    out=mapping.feedback_deg(qnext)
    action={};goal=dict(fb)
    # Do not transmit the old one-tick motions. Reference can accumulate within
    # the original 8 mm leash; repeated lack of progress ends the episode.
    if max(abs(out[n]-fb[n]) for n in ARM)>=2*ENCODER_DEG:
        for n in ARM:
            goal[n]=float(out[n]);action[n+'.pos']=goal[n]
        for w in (.25,.5,.75,1.):
            test=dict(fb,**{n:fb[n]+w*(goal[n]-fb[n]) for n in ARM})
            check_workspace(mapping,fk,test,pose)
        need(np.linalg.norm(fk.position-ref)<np.linalg.norm(tcp-ref)-.00002,'controller has no predicted TCP progress')
    fk.update(q)
    desired=float(proposal['nominal_jaw_rad']); prev=float(task.jaw)
    desired_fb=mapping.grip.nominal_sim_rad_to_feedback(desired)
    previous_fb=mapping.grip.nominal_sim_rad_to_feedback(prev)
    # Bound from the actual position and the last issued command. A held cube
    # can block closing, so do not keep ratcheting the command beyond the
    # trained 36 mm endpoint or resend an unchanged squeeze.
    if abs(desired_fb-previous_fb)>.15:
        lo=max(min(previous_fb,desired_fb),fb['gripper']-MAX_JAW_STEP_PCT)
        hi=min(max(previous_fb,desired_fb),fb['gripper']+MAX_JAW_STEP_PCT)
        if lo<=hi:
            new=float(np.clip(desired_fb,lo,hi))
            if abs(new-previous_fb)>.15:
                need(mapping.grip.feedback_to_gap_mm(new)>=36.-1e-6,'jaw closure below trained minimum')
                action['gripper.pos']=new;goal['gripper']=new
        elif desired_fb>previous_fb and fb['gripper']>previous_fb:
            # Opening away from a held object: select a command in the requested
            # segment that is within the native relative bound, never jump it.
            new=min(desired_fb,fb['gripper']+MAX_JAW_STEP_PCT)
            if new>=previous_fb and abs(new-fb['gripper'])<=MAX_JAW_STEP_PCT:
                action['gripper.pos']=float(new);goal['gripper']=float(new)
    if action: mapping.check_pose(goal)
    need(all(np.isfinite(v) and abs(v-fb[k[:-4]])<=NATIVE_RELATIVE_LIMIT+1e-8 for k,v in action.items()),'native command outside relative bound')
    return action, q, tcp


def grip_blocked_at_cube(mapping, fb, goal, cube, tcp):
    """Geometric contact proxy, only for a closing command on a 40 mm cube.
    Never counts as lift or physical grasp proof.
    """
    gap=mapping.grip.feedback_to_gap_mm(fb['gripper'])
    requested=mapping.grip.feedback_to_gap_mm(goal)
    return bool(goal<fb['gripper'] and 36<=requested<=40.5 and 36<=gap<=44
                and gap-requested<=8 and np.linalg.norm(np.asarray(cube)-tcp)<=.035)
