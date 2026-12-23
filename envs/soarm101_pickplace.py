"""Native SO-101, single 46D/4D SAC policy, Panda-style staged rewards.
State is a simulation baseline. RGB uses only calibrated images and proprioception.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any
from envs.evaluation_protocol import CUSTOM, validate_environment_protocol
from src.soarm101_observation import VisionTracker, robot_features
from src.rgbd_policy import rebuild
from src.soarm101_vision import SimCameraRig, locate
from src.rgb_release_v261 import EarlyFixedRelease, stereo_failure
from src.rgb_release_v262 import ReleaseRecovery, EARLY_MODES, RECOVERY_MODE, DT_S
from src.controlled_placement_v263 import ControlledPlacement, MODE as PLACE_MODE
from src.grip_stability_v2631 import MODE as STABLE_PLACE_MODE, TIGHT_MODE as TIGHT_PLACE_MODE
from src.soarm101_fixed_cube import FixedCubeEstimator, FIXED_SOURCE, FRESH_RELEASE_SOURCES, FIXED_CENTER_ERROR_M
from src.soarm101_dls import dls_grasp_velocity, GRASP_YAW_RAD, yaw_error_rad
from src.control import bounded_reference, grip_angles, command_angle, inverse_angle, alignment_guard
from src.task import reward_step, placement_ok, release_gate, mask_task, SCHEMA
from src.robustness import Disturbance
from src.return_supervisor_v65 import ReturnPath, ReturnSettings
from src.soarm101_adaptive_home import AdaptiveHomeDescent
from src.soarm101_home_clearance import cube_bounds, swept_bounds, clearance, RGB_CENTER_ERROR_M, POLICY
from src.soarm101_native_geometry import NATIVE_FINGERS, NATIVE_CONTACT_GEOMS, TCP_LOCAL_M, jaw_gap_m, release_gap_m

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


SOARM101_DIR = Path(__file__).resolve().parent / "soarm101"
SCENE_PATH = SOARM101_DIR / "scene_pickplace_native_v25.xml"
ARM_JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"
)
GRIPPER_JOINT_NAME = "gripper"
ACTUATOR_NAMES = ARM_JOINT_NAMES + (GRIPPER_JOINT_NAME,)
BASE_POSITION = np.array([0.46, 0.0, 0.10], dtype=np.float64)
HOME_ARM = np.array([-0.0472, -1.3610, -1.4193, -1.5381, 1.6392], dtype=np.float64)
TABLE_TOP_Z = 0.10
CUBE_HALF_SIZE = 0.02
CUBE_START_XY = np.array([0.238, 0.0], dtype=np.float64)
GRASP_CENTER_OFFSET_M = 0.0  # hand is now the native TCP, not upstream gripperframe


def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    index = mujoco.mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"SO-ARM 101 scene is missing {kind.name} '{name}'")
    return int(index)


class SOArm101PickPlaceEnv(gym.Env):
    """SO-ARM101 SAC environment with explicit state or real-observable camera modes.

    ``action[:3]`` is a Cartesian position increment in the fixed world frame;
    ``action[3]`` controls the gripper (negative closes, positive opens).  The
    policy interface deliberately matches the project's original 46D / 4D SAC
    task. Train a new checkpoint for this robot; the Panda checkpoint is not a
    compatible zero-shot policy.
    """

    metadata = {"render_modes": ["human"], "render_fps": 25}

    def __init__(
        self,
        task: str = "pickplace",
        render_mode: str | None = None,
        random_xy_range_m: float = 0.005,
        max_xyz_step_m: float = 0.003,
        control_period_s: float = 0.04,
        max_episode_steps: int = 600,
        hold_lift_steps: int = 4,
        place_stable_seconds: float = 0.4,
        transfer_distance_m: float = 0.05,
        observation_mode: str = "state",
        termination_mode: str = "physical",
        scene_path: str | Path = SCENE_PATH,
        width: int = 320, height: int = 240,
        target_direction: str = "both",
        joint_speed_rad_s: float = 0.8,
        native_fingers: tuple[str,str] | None = None,
        controller: str = "dls", guard: str = "align", disturbance: str = "nominal",
        retreat: bool = True, return_home: bool = False,
        rgb_transfer_margin_m: float = 0.,
        home_geometry: str = "table-bound",
        rgb_return_vision: str = "stereo",
        home_descent_mode: str = "nominal",
        qp_position_weight: float = 1., qp_orientation_weight: float = .01,
        qp_kp: float = 5., qp_kyaw: float = 5., qp_kr: float = 3.,
        qp_regularization_weight: float = 0.,
        evaluation_protocol: str = CUSTOM,
        home_arm: np.ndarray | None = None,
        rgb_release_experiment: str = "off",
        placement_mode: str = "off",
    ):
        validate_environment_protocol(evaluation_protocol, locals())
        if rgb_release_experiment not in ('off','diagnose',*EARLY_MODES):
            raise ValueError('invalid RGB release experiment')
        if rgb_release_experiment != 'off' and not (evaluation_protocol == CUSTOM and task == 'pickplace' and observation_mode == 'rgb' and termination_mode == 'online' and retreat and return_home and rgb_return_vision == 'fixed-cube' and disturbance == 'nominal'):
            raise ValueError('RGB V2.6.1 requires custom nominal RGB online PickPlace with fixed-cube return home')
        if rgb_release_experiment == RECOVERY_MODE and not np.isclose(control_period_s, DT_S, rtol=0., atol=1e-9):
            raise ValueError('release-recovery requires the original 40 ms control period')
        if placement_mode not in ('off',PLACE_MODE,STABLE_PLACE_MODE,TIGHT_PLACE_MODE):raise ValueError('invalid placement mode')
        if placement_mode in (PLACE_MODE,STABLE_PLACE_MODE,TIGHT_PLACE_MODE) and not (evaluation_protocol==CUSTOM and rgb_release_experiment==RECOVERY_MODE and task=='pickplace' and observation_mode=='rgb' and termination_mode=='online' and guard=='align' and retreat and return_home and disturbance=='nominal'):
            raise ValueError('controlled placement requires custom nominal RGB online V2.6.2 with align guard and return home')
        self.placement_mode=placement_mode;self.placement=ControlledPlacement(stable_grasp=placement_mode in (STABLE_PLACE_MODE,TIGHT_PLACE_MODE),grip_target=.034 if placement_mode==TIGHT_PLACE_MODE else .036);self.placement_log=[]
        self._placement_audit_held=False;self._placement_audit_detached=False
        self.rgb_release_experiment=rgb_release_experiment
        self.early_fixed=EarlyFixedRelease();self.release_recovery=ReleaseRecovery();self.rgb_diagnostic_log=[]
        if home_arm is not None and evaluation_protocol != CUSTOM:
            raise ValueError("custom HOME requires custom protocol")
        super().__init__()
        self.evaluation_protocol = evaluation_protocol
        if task not in ("lift", "pickplace"):
            raise ValueError("task must be 'lift' or 'pickplace'")
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")
        if random_xy_range_m < 0 or max_xyz_step_m <= 0 or control_period_s <= 0:
            raise ValueError("Invalid workspace or control-period parameter")
        if max_episode_steps < 1 or hold_lift_steps < 1:
            raise ValueError("Invalid episode length or lift hold duration")
        if observation_mode not in ('state','rgb') or termination_mode not in ('physical','online'):
            raise ValueError('invalid observation/termination mode')
        if not np.isfinite(rgb_transfer_margin_m) or not 0<=rgb_transfer_margin_m<=.005 or (observation_mode=='state' and rgb_transfer_margin_m!=0):raise ValueError('invalid RGB transfer margin')
        if termination_mode=='online' and observation_mode=='state':raise ValueError('online evaluation requires cameras')
        if target_direction not in ('both','positive','negative') or not np.isfinite(joint_speed_rad_s) or joint_speed_rad_s<=0:raise ValueError('invalid configuration')
        if controller not in ('dls','qp') or guard not in ('align','none'): raise ValueError('invalid controller/guard')
        if home_geometry not in ("table-bound", "legacy"):raise ValueError("invalid home geometry")
        self.home_geometry=home_geometry
        if home_descent_mode not in ("nominal","adaptive") or (home_descent_mode=="adaptive" and home_geometry!="table-bound"):
            raise ValueError("invalid home descent mode")
        self.home_descent_mode=home_descent_mode
        if rgb_return_vision not in ("stereo","fixed-cube"):raise ValueError("invalid return vision")
        self.rgb_return_vision=rgb_return_vision;self.fixed_cube=FixedCubeEstimator(CUBE_HALF_SIZE);self._release_vision_active=False;self.return_vision_log=[]
        from src.lerobot_qp_bridge import validate_settings
        validate_settings(qp_position_weight,qp_orientation_weight,qp_kp,qp_kyaw,qp_kr,qp_regularization_weight)
        self._qp_settings=dict(position_weight=qp_position_weight,orientation_weight=qp_orientation_weight,kp=qp_kp,kyaw=qp_kyaw,kr=qp_kr,regularization_weight=qp_regularization_weight)
        self.qp_bridge=None
        self.controller=controller;self.guard=guard;self.retreat=bool(retreat);self.return_home=bool(return_home)
        self.disturbance=Disturbance(disturbance)
        if disturbance=='target_xy' and task!='pickplace':
            raise ValueError('target_xy disturbance requires pickplace')
        self.observation_mode=observation_mode; self.termination_mode=termination_mode; self.target_direction=target_direction; self.joint_speed_rad_s=joint_speed_rad_s
        self.scene_path=Path(scene_path).resolve()
        if not self.scene_path.is_file():
            raise FileNotFoundError(f"SO-ARM 101 scene missing: {self.scene_path}. Restore your XML and mesh assets.")
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        ratio = float(control_period_s) / self.dt
        self.frame_skip = int(round(ratio))
        if self.frame_skip < 1 or abs(self.frame_skip * self.dt - control_period_s) > 1e-9:
            raise ValueError("control_period_s must be an integer multiple of MuJoCo timestep")
        self.control_dt = self.frame_skip * self.dt

        self.arm_joint_ids = np.array([
            _id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINT_NAMES
        ], dtype=np.int32)
        self.arm_qpos_ids = self.model.jnt_qposadr[self.arm_joint_ids].astype(np.int32)
        self.arm_dof_ids = self.model.jnt_dofadr[self.arm_joint_ids].astype(np.int32)
        self.gripper_joint_id = _id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT_NAME
        )
        self.gripper_qpos_id = int(self.model.jnt_qposadr[self.gripper_joint_id])
        self.gripper_dof_id = int(self.model.jnt_dofadr[self.gripper_joint_id])
        # Native geometry is mandatory. Fail closed on old proxy scenes.
        self.native_fingers = NATIVE_FINGERS
        if native_fingers is not None and tuple(native_fingers) != NATIVE_FINGERS:
            raise ValueError("Native finger bodies must be gripper, moving_jaw_so101_v1")
        if self.model.nu != 6 or self.model.neq != 0:
            raise ValueError("Native scene must have exactly six actuators and no equality constraints")
        for name in ("soarm101_gripper_proxy", "soarm101_fixed_finger", "soarm101_moving_finger"):
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0:
                raise ValueError("Legacy proxy finger scene is not supported; use a native scene")
        self.actuator_ids = np.array([
            _id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATOR_NAMES
        ], dtype=np.int32)
        for joint_id, actuator_id in zip(
            np.append(self.arm_joint_ids, self.gripper_joint_id), self.actuator_ids
        ):
            if int(self.model.actuator_trnid[actuator_id, 0]) != int(joint_id):
                raise ValueError("SO-ARM 101 actuator and joint order do not match")

        base_id = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.model.body_pos[base_id] = BASE_POSITION
        self.hand = _id(self.model, mujoco.mjtObj.mjOBJ_SITE, "so101_grasp_tcp")
        if not np.allclose(self.model.site_pos[self.hand], TCP_LOCAL_M, atol=1e-9, rtol=0):
            raise ValueError("TCP geometry/schema mismatch; use a compatible native scene")
        self.cube = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_geom = _id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.table_geom = _id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.target_site = _id(self.model, mujoco.mjtObj.mjOBJ_SITE, "place_target")
        self.fixed_finger_body = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, NATIVE_FINGERS[0])
        self.moving_finger_body = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, NATIVE_FINGERS[1])
        self.fixed_finger_geom, self.moving_finger_geom = (
            _id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in NATIVE_CONTACT_GEOMS
        )
        # V2.5 split collision hulls retain the original primary names and
        # use numbered suffixes. Proximal hulls are NOT valid pinch contacts.
        def jaw_ids(prefix):
            result = set()
            for gid in range(self.model.ngeom):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                if name == prefix or (name.startswith(prefix + "_") and name[len(prefix)+1:].isdigit()):
                    result.add(gid)
            return frozenset(result)
        self.fixed_finger_geoms, self.moving_finger_geoms = (jaw_ids(n) for n in NATIVE_CONTACT_GEOMS)
        self.jaw_geoms = self.fixed_finger_geoms | self.moving_finger_geoms
        self._placement_meshes=[];self._placement_fk=None
        if self.placement_mode in (PLACE_MODE,STABLE_PLACE_MODE,TIGHT_PLACE_MODE):
            bodies={self.fixed_finger_body,self.moving_finger_body}
            for g in range(self.model.ngeom):
                if int(self.model.geom_bodyid[g]) in bodies and int(self.model.geom_contype[g])&2:
                    if self.model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:raise ValueError('unsupported distal collision geometry')
                    self._placement_meshes.append(g)
            if not self._placement_meshes:raise ValueError('missing distal collision meshes')
            self._placement_fk=mujoco.MjData(self.model)
        self.grasp_equality = -1  # compatibility with diagnostic readers, never activated
        for geom, body in [(g, self.fixed_finger_body) for g in self.fixed_finger_geoms] + [(g, self.moving_finger_body) for g in self.moving_finger_geoms]:
            if self.model.geom_bodyid[geom] != body:
                raise ValueError("Native contact geom attached to wrong body")
            if not ((self.model.geom_contype[geom] & self.model.geom_conaffinity[self.cube_geom])
                    or (self.model.geom_contype[self.cube_geom] & self.model.geom_conaffinity[geom])):
                raise ValueError("Native jaw cannot collide with cube; check collision masks")
        self.cube_joint_id = _id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        self.cube_qpos_addr = int(self.model.jnt_qposadr[self.cube_joint_id])
        self.cube_dof_addr = int(self.model.jnt_dofadr[self.cube_joint_id])
        self.qlo = self.model.jnt_range[self.arm_joint_ids, 0].copy()
        self.qhi = self.model.jnt_range[self.arm_joint_ids, 1].copy()
        self.home_arm = np.asarray(HOME_ARM if home_arm is None else home_arm, dtype=np.float64).copy()
        if self.home_arm.shape != (5,) or not np.isfinite(self.home_arm).all() or np.any(self.home_arm < self.qlo) or np.any(self.home_arm > self.qhi):
            raise ValueError("invalid HOME arm configuration")
        self.gripper_closed = float(self.model.jnt_range[self.gripper_joint_id, 0])
        self.gripper_open = float(self.model.jnt_range[self.gripper_joint_id, 1])

        self.angles=grip_angles(self.gripper_closed,self.gripper_open)
        self._nominal_gain=self.model.actuator_gainprm.copy();self._nominal_bias=self.model.actuator_biasprm.copy()
        self._nominal_ctrlrange=self.model.actuator_ctrlrange.copy()
        self._nominal_mass=self.model.body_mass.copy();self._nominal_inertia=self.model.body_inertia.copy()
        self._nominal_friction=self.model.geom_friction.copy()
        self.task = task
        self.render_mode = render_mode
        self.viewer = None
        self.max_xyz_step_m = float(max_xyz_step_m)
        self.random_xy_range_m = float(random_xy_range_m)
        self.max_episode_steps = int(max_episode_steps)
        self.hold_lift_steps = int(hold_lift_steps)
        self.place_window_steps = max(2, int(np.ceil(place_stable_seconds / self.control_dt)))
        self.transfer_distance_m = float(transfer_distance_m)
        self.max_gripper_opening_m = jaw_gap_m(self.gripper_open)
        self.release_opening_m = release_gap_m(self.gripper_closed, self.gripper_open)
        self.jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(46,), dtype=np.float32
        )

        self.step_count = 0
        self.q_cmd = self.home_arm.copy()
        self.gripper_target = self.gripper_open
        self.hand_target = np.zeros(3, dtype=np.float64)
        self.R_target = np.eye(3, dtype=np.float64)
        self.cube_start = np.zeros(3, dtype=np.float64)
        self.target_xy = np.zeros(2, dtype=np.float64)
        self.target_y_sign = 1
        self.workspace_low = np.zeros(3, dtype=np.float64)
        self.workspace_high = np.zeros(3, dtype=np.float64)
        self.has_lifted = False
        self.has_transferred = False
        self.lift_streak = 0
        self.place_streak = 0
        self.place_history: deque[np.ndarray] = deque(maxlen=self.place_window_steps)
        self.prev_grasp_distance = 0.0
        self.prev_cube_target_distance = 0.0
        self.prev_cube_rise = 0.0
        self.clip_steps = 0
        self.last_reward_grasp_hold = 0.0
        self.last_reward_lift_progress = 0.0
        self.rig=None
        self.tracker=VisionTracker(self.control_dt,TABLE_TOP_Z,CUBE_HALF_SIZE,hold_steps=self.hold_lift_steps, release_opening_m=self.release_opening_m,transfer_distance=self.transfer_distance_m,transfer_margin_m=rgb_transfer_margin_m)
        self.sensor=None; self.last_obs=None
        if observation_mode!='state':self.rig=SimCameraRig(self.model,self.data,width,height,'rgb')
        self.reset(seed=0)

    def _pose(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data.site_xpos[self.hand].copy(),
            self.data.site_xmat[self.hand].reshape(3, 3).copy(),
        )

    def _cube_velocity(self) -> np.ndarray:
        return self.data.qvel[self.cube_dof_addr:self.cube_dof_addr + 3].copy()

    def _cube_contacts(self) -> tuple[int, int, int]:
        table = fixed = moving = 0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geom1, geom2 = int(contact.geom1), int(contact.geom2)
            if geom1 == self.cube_geom:
                other = geom2
            elif geom2 == self.cube_geom:
                other = geom1
            else:
                continue
            if other == self.table_geom:
                table += 1
                continue
            fixed += int(other in self.fixed_finger_geoms)
            moving += int(other in self.moving_finger_geoms)
        return table, fixed, moving

    def _grasp_point(self) -> np.ndarray:
        hand, rotation = self._pose()
        return hand  # native TCP already lies at the nominal pinch center

    def _grasp_distance(self) -> float:
        return float(np.linalg.norm(self._grasp_point() - self.data.xpos[self.cube]))

    def _gripper_open_fraction(self) -> float:
        return float(np.clip(
            (self.gripper_target - self.gripper_closed)
            / (self.gripper_open - self.gripper_closed), 0.0, 1.0
        ))

    def _measured_open_fraction(self):
        return float(np.clip((self.data.qpos[self.gripper_qpos_id]-self.gripper_closed)/(self.gripper_open-self.gripper_closed),0,1))

    def robot_features(self):
        hand,R=self._pose()
        mujoco.mj_jacSite(self.model,self.data,self.jacp,self.jacr,self.hand)
        dq=self.data.qvel[self.arm_dof_ids]
        r=robot_features(self.data.qpos[self.arm_qpos_ids],dq,self.data.qpos[self.arm_qpos_ids],hand,self.jacp[:,self.arm_dof_ids]@dq,self.hand_target,jaw_gap_m(self.data.qpos[self.gripper_qpos_id]),self._gripper_open_fraction(),self.step_count/600.)
        return r,R

    def _get_obs(self):
        r,R=self.robot_features()
        if self.observation_mode=='state':
            p=self.data.xpos[self.cube].copy(); v=self._cube_velocity()
            c=np.array(self._cube_contacts())>0
            y=rebuild(r,p,v,c,[self.has_lifted,self.has_transferred],self.target_xy)
            self.last_obs=mask_task(y,self.task);return self.last_obs.copy()
        # No object positions, velocities, contact labels or physical milestone flags here.
        low=self.workspace_low.copy();low[2]=TABLE_TOP_Z-.01
        high=self.workspace_high.copy()
        views=self.rig.capture()
        p=locate(views,low,high,mode='rgb',table_z=TABLE_TOP_Z,half_size=CUBE_HALF_SIZE)
        self.camera_status=list(self.rig.last_detection)
        measurement_source='camera'
        mono_enabled=self._release_vision_active and self.rgb_return_vision=='fixed-cube' and self._measured_open_fraction()>=.95
        experiment=self.rgb_release_experiment
        raw_missing=p is None
        stamp=float(self.data.time)
        diag=None
        if experiment!='off' and raw_missing:
            diag=stereo_failure(views,low,high)
            diag.update(step=int(self.step_count),time_s=stamp,in_return=bool(self._release_vision_active),
                        measured_open=self._measured_open_fraction(),commanded_open=self._gripper_open_fraction(),
                        observed_lift=bool(self.tracker.lift),observed_transfer=bool(self.tracker.transfer))
        if experiment==RECOVERY_MODE:
            verification=self.release_recovery.new_frame(stamp,self._measured_open_fraction())
            if verification is not None:
                self.rgb_diagnostic_log.append(dict(event='recovery_verification',step=int(self.step_count),time_s=stamp,in_return=bool(self._release_vision_active),**verification))
        if experiment in EARLY_MODES and p is not None and not self._release_vision_active:
            self.early_fixed.stereo(p,stamp)
        if mono_enabled and p is None and self.camera_status[0] and (not self.camera_status[1] or experiment in EARLY_MODES):
            p=self.fixed_cube.estimate(views[0],low,high);measurement_source=FIXED_SOURCE
            if diag is not None:diag['return_fit']=dict(self.fixed_cube.last)
        elif experiment in EARLY_MODES and not self._release_vision_active and p is None and self.camera_status[0]:
            p,fit=self.early_fixed.estimate(self.fixed_cube,views[0],low,high,stamp=stamp,
                lift=self.tracker.lift,transfer=self.tracker.transfer,
                measured_open=self._measured_open_fraction(),commanded_open=self._gripper_open_fraction(),
                target=self.target_xy,center_z=TABLE_TOP_Z+CUBE_HALF_SIZE)
            diag['early_fit']=fit
            if p is not None:measurement_source=FIXED_SOURCE
            elif experiment==RECOVERY_MODE and fit['reason']=='jaw_not_open':
                # Current fixed-camera fit is a separate permission probe.
                # p remains None; no synthetic or premature fresh observation.
                diag['recovery_probe']=self.release_recovery.probe(self.early_fixed,self.fixed_cube,views[0],low,high,
                    stamp=stamp,step=self.step_count,lift=self.tracker.lift,transfer=self.tracker.transfer,
                    measured_open=self._measured_open_fraction(),commanded_open=self._gripper_open_fraction(),
                    target=self.target_xy,center_z=TABLE_TOP_Z+CUBE_HALF_SIZE,
                    remaining_missing=self.tracker.max_missing-self.tracker.missing)
        p=self.disturbance.measure(p)
        if mono_enabled and p is not None and measurement_source=='camera':self.fixed_cube.stereo(p)
        result=self.tracker.update(p,r,R,np.array([0,0,GRASP_CENTER_OFFSET_M]),self.target_xy,float(self.data.time),measurement_source=measurement_source)
        if diag is not None:
            diag.update(source='lost' if result is None else result[1]['source'],measurement=None if p is None else p.tolist())
            self.rgb_diagnostic_log.append(diag)
        if self._release_vision_active:
            self.return_vision_log.append(dict(time_s=float(self.data.time),retreat_steps=self.retreat_steps,return_steps=self.return_steps,
                fixed_detect=bool(self.camera_status[0]),wrist_detect=bool(self.camera_status[1]),source='lost' if result is None else result[1]['source'],
                measurement=None if p is None else p.tolist(),fit=dict(self.fixed_cube.last) if measurement_source==FIXED_SOURCE else {},
                online_success=False if result is None else bool(result[1]['online_success'])))
        if result is None:
            self.sensor={'source':'lost','released':False,'online_success':False}
            if self.last_obs is None:raise RuntimeError('Initial cube not visible/localizable; calibrate cameras and check blue cube visibility')
            # Terminal finite observation only; no further action after tracking lost.
            return self.last_obs.copy()
        y,self.sensor=result;self.last_obs=mask_task(y,self.task);return self.last_obs.copy()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        offset_limit = self.disturbance.initial_xy_limit(self.random_xy_range_m)
        if "xy_offset" in options:
            offset = np.asarray(options["xy_offset"], dtype=np.float64)
        else:
            offset = self.np_random.uniform(
                -offset_limit, offset_limit, size=2
            )
        if offset.shape != (2,) or not np.all(np.isfinite(offset)):
            raise ValueError("options['xy_offset'] must be two finite numbers")
        if np.any(np.abs(offset) > offset_limit + 1e-10):
            raise ValueError("xy_offset exceeds active profile range")

        # Restore nominal dynamics and position-servo mode before homing.
        self.model.actuator_gainprm[:]=self._nominal_gain;self.model.actuator_biasprm[:]=self._nominal_bias
        self.model.actuator_ctrlrange[:]=self._nominal_ctrlrange
        self.model.body_mass[:]=self._nominal_mass;self.model.body_inertia[:]=self._nominal_inertia
        self.model.geom_friction[:]=self._nominal_friction
        self.disturbance.reset(self.np_random)
        self.disturbance.apply(self)
        mujoco.mj_setConst(self.model,self.data)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos_ids] = self.home_arm
        self.data.qpos[self.gripper_qpos_id] = self.gripper_open
        start_xy = CUBE_START_XY.copy() + offset
        self.data.qpos[self.cube_qpos_addr:self.cube_qpos_addr + 3] = [
            start_xy[0], start_xy[1], TABLE_TOP_Z + CUBE_HALF_SIZE
        ]
        self.data.qpos[self.cube_qpos_addr + 3:self.cube_qpos_addr + 7] = [1, 0, 0, 0]
        self.q_cmd = self.home_arm.copy()
        self.gripper_target = self.gripper_open
        self.data.ctrl[self.actuator_ids] = np.append(self.q_cmd, self.gripper_target)
        self.data.qvel[:] = 0
        self.data.qacc_warmstart[:] = 0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(max(1, round(0.35 / self.dt))):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self.cube_start = self.data.xpos[self.cube].copy()
        requested_sign = options.get("target_y_sign")
        if requested_sign is None:
            transfer_sign = (1.0 if self.np_random.random() >= 0.5 else -1.0) if self.target_direction=="both" else (1.0 if self.target_direction=="positive" else -1.0)
        else:
            if isinstance(requested_sign, bool) or int(requested_sign) not in (-1, 1):
                raise ValueError("options['target_y_sign'] must be -1 or 1")
            transfer_sign = float(int(requested_sign))
        self.target_y_sign = int(transfer_sign)
        if self.task=="lift": self.target_y_sign=1; transfer_sign=1.
        # Task command from a fixed nominal scene location, not measured object truth.
        nominal_target = CUBE_START_XY.copy() + np.array([
            0.0, transfer_sign * self.transfer_distance_m
        ])
        self.target_xy = nominal_target.copy()
        if self.disturbance.profile == 'target_xy':
            self.target_xy += self.disturbance.target_offset
        if "target_xy" in options:
            target=np.asarray(options["target_xy"],float)
            if target.shape!=(2,) or not np.isfinite(target).all():raise ValueError("invalid commanded target")
            self.target_xy=target.copy()
        self.disturbance.record_geometry(offset, nominal_target, self.target_xy)
        self.model.site_pos[self.target_site] = [
            self.target_xy[0], self.target_xy[1], TABLE_TOP_Z + 0.001
        ]
        mujoco.mj_forward(self.model,self.data)
        self.hand_target, self.R_target = self._pose()
        self.home_xyz=self.hand_target.copy()
        self._switch_controller()
        if float(self.R_target[2, 2]) > -0.80:
            raise RuntimeError("SO-ARM 101 home pose does not point the gripper downward")
        # Nominal tabletop workspace around the new native grasp poses.
        # Not a hardware safety envelope; must be calibrated before deployment.
        self.workspace_low = np.array([.19, -.12, TABLE_TOP_Z + .012])
        self.workspace_high = np.array([.33, .12, .24])
        self.step_count = 0
        self.has_lifted = False
        self.has_transferred = False
        self.lift_streak = 0
        self.place_streak = 0
        self.place_history.clear()
        self.prev_grasp_distance = self._grasp_distance()
        self.prev_cube_target_distance = float(
            np.linalg.norm(self.data.xpos[self.cube, :2] - self.target_xy)
        )
        self.prev_cube_rise = 0.0
        self.clip_steps = 0
        self.last_reward_grasp_hold = 0.0
        self.last_reward_lift_progress = 0.0
        self.tracker.reset(); self.sensor=None;self.last_obs=None
        self.fixed_cube.reset();self._release_vision_active=False;self.return_vision_log=[]
        self.early_fixed.reset();self.release_recovery.reset();self.rgb_diagnostic_log=[]
        self.placement.reset();self.placement_log=[];self._placement_audit_held=False;self._placement_audit_detached=False
        self.camera_status=[];self.release_count=0;self.retreat_steps=0;self.return_steps=0
        self.retreat_reason='not_entered';self.return_reason='not_entered';self.home_success=False;self.home_adaptive_used=False
        self.return_checks=[];self.return_jaw_hits=0;self.return_max_cube_drift_mm=0.;self._home_motion_active=False;self._return_audit_start=None
        self.min_distance=float('inf');self.max_rise=0.;self.bilateral_steps=0;self.guard_counts={}
        self.contact_ever=False;self.table_hits=0;self.nonjaw_hits=0;self.max_ref_error=0.
        self.release_audit=False;self.online_place=False;self.physical_place=False;self.online_at_retreat=False
        self._ended=False;self.previous_state=self._physical_state()
        return self._get_obs(), self._info(False, False)

    def set_controller(self,name):
        """Change backend between episodes only. Reset before next action."""
        if name not in ('dls','qp'):raise ValueError(name)
        self.controller=name;self._ended=True

    def _switch_controller(self):
        # Both backends use the unchanged native position servos.
        if self.controller=='qp':
            if self.qp_bridge is None:
                from src.lerobot_qp_bridge import LeRobotQPBridge
                self.qp_bridge=LeRobotQPBridge(self,**self._qp_settings)
            self.qp_bridge.reset()
        elif self.qp_bridge is not None:
            self.qp_bridge.close();self.qp_bridge=None

    def controller_diagnostics(self):
        if self.controller=='qp' and self.qp_bridge is not None:
            return dict(mujoco_version=mujoco.__version__,**self.qp_bridge.diagnostics())
        return dict(controller=self.controller,mujoco_version=mujoco.__version__)

    def _apply_ik(self) -> None:
        if self.controller=='qp':
            if self.qp_bridge is None:raise RuntimeError('QP backend requires reset')
            dq=self.qp_bridge.velocity(self.hand_target,self.R_target[:,2])
        else:
            hand, rotation = self._pose()
            pos_error = self.hand_target - hand
            desired_axis = self.R_target[:, 2]
            mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.hand)
            jp = self.jacp[:, self.arm_dof_ids]
            jr = self.jacr[:, self.arm_dof_ids]
            dq=dls_grasp_velocity(jp,jr,pos_error,rotation,desired_axis,self.joint_speed_rad_s,
                                  target_yaw=GRASP_YAW_RAD)
        new_q = self.q_cmd + dq * self.dt
        self.clip_steps += int(np.any((new_q < self.qlo) | (new_q > self.qhi)))
        self.q_cmd = np.clip(new_q, self.qlo, self.qhi)
        self.data.ctrl[self.actuator_ids[:5]] = self.q_cmd
        self.data.ctrl[self.actuator_ids[5]] = self.gripper_target

    def _physical_state(self) -> dict[str, Any]:
        cube = self.data.xpos[self.cube].copy()
        table, fixed, moving = self._cube_contacts()
        rise = float(cube[2] - self.cube_start[2])
        # A cube can be pinched while its bottom is already touching the
        # placement surface. Keep pinch state separate from lift state so the
        # policy can still receive alignment feedback during the final descent.
        grasped = bool(fixed > 0 and moving > 0)
        lifted = bool(grasped and table == 0 and rise >= 0.025)
        moved = float(np.linalg.norm(cube[:2] - self.cube_start[:2]))
        xy_error = float(np.linalg.norm(cube[:2] - self.target_xy))
        initial_target_error = float(
            np.linalg.norm(self.cube_start[:2] - self.target_xy)
        )
        transferred = bool(
            self.has_lifted and grasped and table == 0 and rise >= 0.025
            and moved >= min(.035,.7*self.transfer_distance_m) and initial_target_error - xy_error >= min(.015,.3*self.transfer_distance_m)
        )
        cube_R = self.data.xmat[self.cube].reshape(3, 3)
        bottom_gap = float(cube[2] - CUBE_HALF_SIZE*np.sum(np.abs(cube_R[2])) - TABLE_TOP_Z)
        speed = float(np.linalg.norm(self._cube_velocity()))
        return {
            "cube_xyz_m": cube, "table_contact": table, "fixed_contact": fixed,
            "moving_contact": moving, "grasped": grasped,
            "currently_lifted": lifted, "currently_transferred": transferred,
            "rise_m": rise, "cube_xy_error_m": xy_error,
            "bottom_gap_m": bottom_gap, "cube_speed_m_s": speed,
        }

    def _info(self, success: bool, truncated: bool) -> dict[str, Any]:
        state = self._physical_state()
        return {
            "is_success": bool(success), "task": self.task,
            "steps": int(self.step_count), "sim_time_s": float(self.step_count * self.control_dt),
            "cube_xyz_m": state["cube_xyz_m"].tolist(),
            "target_xy_m": self.target_xy.tolist(),
            "grasped": state["grasped"], "has_lifted": bool(self.has_lifted),
            "has_transferred": bool(self.has_transferred),
            "cube_xy_error_mm": state["cube_xy_error_m"] * 1000,
            "cube_rise_mm": state["rise_m"] * 1000,
            "cube_bottom_gap_mm": state["bottom_gap_m"] * 1000,
            "cube_speed_m_s": state["cube_speed_m_s"],
            "released": bool(
                self._measured_open_fraction() >= 0.8
                and state["table_contact"] > 0
                and state["fixed_contact"] == 0
                and state["moving_contact"] == 0
            ),
            "contacts": (state["table_contact"], state["fixed_contact"], state["moving_contact"]),
            "place_streak": int(self.place_streak),
            "joint_clip_steps": int(self.clip_steps),
            "time_limit_reached": bool(truncated),
            "hand_xyz_m": self.data.site_xpos[self.hand].tolist(),
            "gripper_opening_m": jaw_gap_m(self.data.qpos[self.gripper_qpos_id]),
            "gripper_open_fraction": self._gripper_open_fraction(),
            "reward_grasp_hold": float(self.last_reward_grasp_hold),
            "reward_lift_progress": float(self.last_reward_lift_progress),
        }

    def action_for_gripper_angle(self,angle):
        return inverse_angle(angle,self.angles)

    def _unintended_contacts(self):
        table_hit=nonjaw=False
        for i in range(self.data.ncon):
            contact=self.data.contact[i]
            a,b=int(contact.geom1),int(contact.geom2)
            if self.table_geom in (a,b):
                other=b if a==self.table_geom else a
                table_hit |= bool(int(self.model.geom_contype[other]) & 2)
            if self.cube_geom in (a,b):
                other=b if a==self.cube_geom else a
                nonjaw |= bool(int(self.model.geom_contype[other]) & 2 and other not in self.jaw_geoms)
        return table_hit,nonjaw

    def _advance(self):
        hit=nonjaw=False
        for _ in range(self.frame_skip):
            self._apply_ik();mujoco.mj_step(self.model,self.data)
            t,n=self._unintended_contacts();hit|=t;nonjaw|=n
            if self._home_motion_active:
                # Physical audit only. Never used to gate RGB commands.
                _,fixed,moving=self._cube_contacts()
                self.return_jaw_hits+=int(bool(fixed or moving))
        mujoco.mj_forward(self.model,self.data)
        self.table_hits+=int(hit);self.nonjaw_hits+=int(nonjaw)
        return hit,nonjaw

    def _milestones(self,s):
        self.lift_streak=self.lift_streak+1 if s['currently_lifted'] else 0
        self.has_lifted=bool(self.has_lifted or self.lift_streak>=self.hold_lift_steps)
        self.has_transferred=bool(self.has_transferred or s['currently_transferred'])
        self.contact_ever |= s['grasped'];self.bilateral_steps+=int(s['grasped'])
        self.max_rise=max(self.max_rise,s['rise_m']);self.min_distance=min(self.min_distance,self._grasp_distance())
        self.place_history.append(s['cube_xyz_m'].copy())
        hist=np.asarray(self.place_history)
        drift=float(np.max(np.linalg.norm(hist-hist[0],axis=1))) if len(hist)>=self.place_window_steps else float('inf')
        stable=placement_ok(s,self._measured_open_fraction(),self.has_lifted,self.has_transferred,drift)
        self.place_streak=self.place_streak+1 if stable else 0
        self.physical_place=self.place_streak>=3
        return drift

    def _online_place(self):
        return bool(self.sensor and self.sensor.get('source') in FRESH_RELEASE_SOURCES and self.sensor.get('online_success',False))

    def _return_path(self,*,home=False):
        # Panda ReturnPath is reused. On training terminal macro-action, stop
        # at retreat height; in eval continue to home only after placement audit.
        h=self._pose()[0];settings=ReturnSettings(retreat_m=.06,retreat_speed_m_s=.05,return_speed_m_s=.05,
          max_reference_lead_m=.008,home_tol_m=.004,home_speed_m_s=.012,settle_samples=3)
        try:path=ReturnPath(self.home_xyz,h,self.workspace_low,self.workspace_high,settings,self.control_dt)
        except ValueError as e:self.retreat_reason=str(e);return
        # Use the same three waypoints. No object truth changes the path.
        self.hand_target=h.copy();self.gripper_target=self.gripper_open
        retreat_done=False;stable_wait=0;return_started=False;adaptive=None
        self.retreat_reason='timeout';self.return_reason='not_entered'
        settle=max(25,self.place_window_steps+3)
        for _ in range(int(settings.return_timeout_s/self.control_dt)):
            hand=self._pose()[0];r,_=self.robot_features();vel=r[24:27]
            if retreat_done and stable_wait<settle:
                self.hand_target=path.goals[0].copy();stable_wait+=1
            elif retreat_done and not return_started:
                self.online_at_retreat=self._online_place()
                if not home:break
                permitted=self.online_at_retreat if self.observation_mode=='rgb' else self.physical_place
                if not permitted:self.return_reason='placement_not_confirmed';break
                return_started=True;path.ref=path.goals[0].copy();path.index=1;path.streak=0
                self._return_audit_start=self._physical_state()['cube_xyz_m'].copy()
                continue
            else:
                if adaptive is None:
                    ref=path.next(hand,vel)
                    if path.index>=1 and not retreat_done:
                        retreat_done=True;self.retreat_reason='reached';self.hand_target=path.goals[0].copy()
                    elif path.index==2 or path.done:
                        candidate=self.home_xyz if path.done else ref
                        if self._descent_safe(hand,candidate):
                            if path.done:
                                self.home_success=True;self.return_reason='home_reached';break
                            self.hand_target=ref
                        elif self.home_descent_mode=='adaptive' and self.return_checks[-1]['reason']=='cube_overlap':
                            adaptive=AdaptiveHomeDescent(self.home_xyz,self.workspace_low,self.workspace_high,settings,self.control_dt)
                            self.home_adaptive_used=True
                            # Discard the nominal reference that failed the guard.
                            self.hand_target=hand.copy()
                        else:
                            self.hand_target=hand.copy();self.return_reason='home_descent_blocked';break
                    else:self.hand_target=ref
                if adaptive is not None:
                    def check(h,r,g,kind):
                        self._descent_safe(h,r,goal=g,check_kind=kind)
                        return self.return_checks[-1]['reason']
                    decision=adaptive.update(hand,vel,self.hand_target,check)
                    if decision.reference is None:
                        self.hand_target=hand.copy();self.return_reason='home_descent_blocked';break
                    self.hand_target=decision.reference.copy()
                    if decision.done:
                        # Same nominal Home ball, speed and consecutive samples
                        # as original ReturnPath. Intermediate goals are not success.
                        self.home_success=True;self.return_reason='home_reached';break
            self._home_motion_active=return_started
            try:self._advance()
            finally:self._home_motion_active=False
            physical_state=self._physical_state();self._milestones(physical_state);self._get_obs()
            if return_started:
                self.return_steps+=1
                self.return_max_cube_drift_mm=max(self.return_max_cube_drift_mm,1000*float(np.linalg.norm(physical_state['cube_xyz_m']-self._return_audit_start)))
            else:self.retreat_steps+=1
            if self.render_mode=='human':self.render()
        if home and self.return_reason=='not_entered':self.return_reason='timeout'
        self.online_place=self.online_at_retreat if retreat_done else False

    def _descent_safe(self,hand,ref,*,goal=None,check_kind="nominal"):
        goal=self.home_xyz if goal is None else np.asarray(goal,float)
        # Same Panda return waypoints; original 5 mm jaw margin. The cube
        # envelope now uses central symmetry and the calibrated table plane.
        source='state' if self.observation_mode=='state' else (self.sensor or {}).get('source','lost')
        record=dict(check=len(self.return_checks)+1,return_steps=self.return_steps,source=source,
                    check_kind=check_kind,goal_xyz=goal.tolist(),
                    policy=POLICY if self.home_geometry=='table-bound' else 'legacy',accepted=False,
                    reason='',hand_xyz=np.asarray(hand).tolist(),ref_xyz=np.asarray(ref).tolist(),
                    home_xyz=self.home_xyz.tolist(),cube_xyz=None,cube_lower=None,cube_upper=None,
                    center_error_mm=None,blocked_geoms=[],min_table_clearance_mm=None,min_cube_clearance_mm=None)
        def finish(reason,accepted=False):
            record.update(reason=reason,accepted=bool(accepted));self.return_checks.append(record);return bool(accepted)
        if source not in ('state',*FRESH_RELEASE_SOURCES):return finish('no_fresh_camera')
        if self._measured_open_fraction()<.95:return finish('jaw_not_open')
        p=self.last_obs[27:30].astype(float);record['cube_xyz']=p.tolist()
        try:
            e=(FIXED_CENTER_ERROR_M if source==FIXED_SOURCE else RGB_CENTER_ERROR_M) if self.observation_mode=='rgb' else np.zeros(3)
            if self.home_geometry=='legacy':
                rad=np.sqrt(3.)*CUBE_HALF_SIZE;cl,cu=p-rad,p+rad;e=np.zeros(3)
            else:cl,cu=cube_bounds(p,CUBE_HALF_SIZE,TABLE_TOP_Z,center_error=e)
            record.update(cube_lower=cl.tolist(),cube_upper=cu.tolist(),center_error_mm=(1000*e).tolist())
            rows=[]
            # Retain the exact distal mesh set checked by the original guard.
            for g in sorted(self.jaw_geoms):
                mesh=int(self.model.geom_dataid[g]);start=int(self.model.mesh_vertadr[mesh]);n=int(self.model.mesh_vertnum[mesh])
                pts=self.model.mesh_vert[start:start+n]@self.data.geom_xmat[g].reshape(3,3).T+self.data.geom_xpos[g]
                lower,upper=swept_bounds(pts,hand,ref,goal)
                row=clearance(lower,upper,cl,cu,TABLE_TOP_Z)
                row.update(geom=mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,g),lower_m=lower.tolist(),upper_m=upper.tolist());rows.append(row)
            if not rows:return finish('missing_jaw_geometry')
            record.update(min_table_clearance_mm=min(x['table_clearance_mm'] for x in rows),min_cube_clearance_mm=min(x['cube_clearance_mm'] for x in rows),blocked_geoms=[x for x in rows if x['table_block'] or x['cube_overlap']])
            if any(x['table_block'] for x in rows):return finish('table_clearance')
            if any(x['cube_overlap'] for x in rows):return finish('cube_overlap')
            return finish('clear',True)
        except (ValueError,IndexError,TypeError):return finish('invalid_geometry')

    def _placement_table_clear(self, goal, *, opening=False, jaw_goal=None):
        # Robot-only measured joint kinematics; no cube truth/contacts.
        from src.controlled_placement_v263 import table_clearance
        hand,_=self._pose()
        def vertices(data):
            pts=[]
            for g in self._placement_meshes:
                m=int(self.model.geom_dataid[g]);i=int(self.model.mesh_vertadr[m]);n=int(self.model.mesh_vertnum[m])
                pts.append(self.model.mesh_vert[i:i+n]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g])
            return np.concatenate(pts,axis=0)
        if not self._placement_meshes:return False
        if not table_clearance(vertices(self.data),hand,goal,TABLE_TOP_Z):return False
        if opening or jaw_goal is not None:
            # Isolated FK at measured arm pose, sampling the nominal jaw sweep.
            # Object qpos is not copied; mj_kinematics, not dynamics/contact queries.
            scratch=self._placement_fk
            scratch.qpos[self.arm_qpos_ids]=self.data.qpos[self.arm_qpos_ids]
            end=self.gripper_open if opening else float(jaw_goal)
            if not np.isfinite(end) or not self.gripper_closed<=end<=self.gripper_open:return False
            for angle in np.linspace(self.data.qpos[self.gripper_qpos_id],end,17):
                scratch.qpos[self.gripper_qpos_id]=angle
                mujoco.mj_kinematics(self.model,scratch)
                if not table_clearance(vertices(scratch),hand,goal,TABLE_TOP_Z):return False
        return True

    def _grip_force_audit_v2632(self):
        # Offline sampled forces only. No effect on actions, rewards, or gates.
        fixed=moving=0.
        wrench=np.zeros(6,dtype=float)
        for i in range(self.data.ncon):
            c=self.data.contact[i]
            g1,g2=int(c.geom1),int(c.geom2)
            if g1==self.cube_geom:other=g2
            elif g2==self.cube_geom:other=g1
            else:continue
            if other not in self.jaw_geoms or int(c.efc_address)<0:continue
            wrench.fill(0.)
            mujoco.mj_contactForce(self.model,self.data,i,wrench)
            if other in self.fixed_finger_geoms:fixed+=max(0.,float(wrench[0]))
            elif other in self.moving_finger_geoms:moving+=max(0.,float(wrench[0]))
        actuator=int(self.actuator_ids[5]);q=float(self.data.qpos[self.gripper_qpos_id])
        return dict(audit_fixed_normal_sum_N=fixed,audit_moving_normal_sum_N=moving,
            audit_gripper_actuator_force=float(self.data.actuator_force[actuator]),
            audit_gripper_qfrc_actuator_Nm=float(self.data.qfrc_actuator[self.gripper_dof_id]),
            audit_gripper_force_range=self.model.actuator_forcerange[actuator].tolist(),
            audit_gripper_force_limited=bool(self.model.actuator_forcelimited[actuator]),
            audit_gripper_measured_rad=q,
            audit_gripper_previous_ctrl_rad=float(self.data.ctrl[actuator]),
            audit_gripper_next_command_rad=float(self.gripper_target))

    def _placement_audit(self, event, state):
        # Offline audit only. Never read by the supervisor or release gate.
        self.placement_log.append(dict(event=event,step=int(self.step_count+1 if event=='controlled_open_command' else self.step_count),time_s=float(self.data.time),
            true_bottom_gap_mm=1000*state['bottom_gap_m'],true_cube_speed_mm_s=1000*state['cube_speed_m_s'],
            true_xy_error_mm=1000*state['cube_xy_error_m'],true_grasped=bool(state['grasped']),
            measured_open=self._measured_open_fraction()))

    def step(self, action):
        if self._ended:raise RuntimeError('reset required after terminal step')
        a=np.asarray(action,dtype=np.float32)
        if a.shape!=(4,) or not np.isfinite(a).all():raise ValueError('finite 4D action required')
        a=np.clip(a,-1.,1.); applied=self.disturbance.action(a)
        before=self._physical_state();old_lift=self.has_lifted;old_transfer=self.has_transferred
        hand,R=self._pose();source=self.sensor['source'] if self.sensor else 'state'
        # Only observable packet controls motion. No automatic pick/transport.
        observed_lift=bool(self.last_obs[40]>.5)
        decision=None
        if self.placement_mode in (PLACE_MODE,STABLE_PLACE_MODE,TIGHT_PLACE_MODE):
            requested=command_angle(applied[3],self.angles)
            decision=self.placement.plan(stamp=float(self.data.time),source=source,obs=self.last_obs,
                hand=hand,ref=self.hand_target,target=self.target_xy,rotation=R,
                measured_gap=jaw_gap_m(self.data.qpos[self.gripper_qpos_id]),current_jaw=self.gripper_target,
                requested_jaw=requested,requested_gap=jaw_gap_m(requested),current_gap=jaw_gap_m(self.gripper_target),
                open_jaw=self.gripper_open,low=self.workspace_low,high=self.workspace_high,
                table_z=TABLE_TOP_Z,half=CUBE_HALF_SIZE,clearance=self._placement_table_clear,
                opening_clearance=lambda goal:self._placement_table_clear(goal,opening=True),
                grip_clearance=lambda goal,jaw:self._placement_table_clear(goal,jaw_goal=jaw))
        if decision is not None:
            self.hand_target=decision.ref;self.gripper_target=decision.jaw
            flags={'placement_'+decision.reason:True}
            self.placement_log.append(dict(event='plan',step=int(self.step_count+1),time_s=float(self.data.time),
                phase=self.placement.phase,reason=decision.reason,source=source,
                observed_xyz=self.last_obs[27:30].tolist(),observed_nominal_gap_mm=1000*(float(self.last_obs[29])-TABLE_TOP_Z-CUBE_HALF_SIZE),
                tcp_xyz=hand.tolist(),tcp_ref=self.hand_target.tolist(),jaw_target_rad=float(self.gripper_target),
                measured_open=self._measured_open_fraction(),actor_action=applied.tolist()))
            if self.placement_mode in (STABLE_PLACE_MODE,TIGHT_PLACE_MODE):
                # Explicitly offline only: never read by placement.plan or grip monitor.
                self.placement_log[-1].update(
                    grip_diagnostic=dict(self.placement.grip.last),
                    observed_cube_tcp_local_m=(R.T@(self.last_obs[27:30]-hand)).tolist(),
                    audit_true_cube_xyz_m=before['cube_xyz_m'].tolist(),
                    audit_true_cube_tcp_local_m=(R.T@(before['cube_xyz_m']-hand)).tolist(),
                    audit_true_bottom_gap_mm=1000*before['bottom_gap_m'],
                    audit_true_fixed_contact=int(before['fixed_contact']),
                    audit_true_moving_contact=int(before['moving_contact']),
                    audit_true_grasped=bool(before['grasped']),
                    measured_gap_mm=1000*jaw_gap_m(self.data.qpos[self.gripper_qpos_id]),
                    command_gap_mm=1000*jaw_gap_m(self.gripper_target))
                if self.placement_mode==TIGHT_PLACE_MODE:
                    self.placement_log[-1].update(self._grip_force_audit_v2632())
            if decision.release:
                self._placement_audit_held=bool(before['grasped'])
                self._placement_audit('controlled_open_command',before)
        elif source not in ('state','camera'):
            self.hand_target=hand.copy();flags={'tracking_hold':True}
            if self.rgb_release_experiment==RECOVERY_MODE and self.release_recovery.consume(
                    source=source,stamp=float(self.data.time),step=self.step_count,
                    measured_open=self._measured_open_fraction(),commanded_open=self._gripper_open_fraction()):
                previous_open=self._gripper_open_fraction()
                self.gripper_target=self.gripper_open
                flags['release_recovery_open']=True
                self.rgb_diagnostic_log.append(dict(event='recovery_command',reason='open_only',step=int(self.step_count+1),
                    time_s=float(self.data.time),in_return=False,source=source,previous_commanded_open=previous_open,
                    commanded_open=self._gripper_open_fraction(),measured_open=self._measured_open_fraction(),
                    tcp_ref_m=self.hand_target.tolist(),supervisor_action=[0.,0.,0.,1.],verification_window_s=.16))
        elif self.guard=='align' and not observed_lift:
            self.hand_target,self.gripper_target,flags=alignment_guard(applied,hand,self.hand_target,self.last_obs[27:30],source,
                self.gripper_target,self.angles,self.workspace_low,self.workspace_high,TABLE_TOP_Z+CUBE_HALF_SIZE,yaw_error_rad(R),self.max_xyz_step_m)
        else:
            self.hand_target=bounded_reference(self.hand_target,hand,applied[:3]*self.max_xyz_step_m,self.workspace_low,self.workspace_high)
            self.gripper_target=command_angle(applied[3],self.angles);flags={}
        for k,v in flags.items():self.guard_counts[k]=self.guard_counts.get(k,0)+int(v)
        self.max_ref_error=max(self.max_ref_error,float(np.linalg.norm(self.hand_target-hand)))
        self.disturbance.push(self)
        table_hit,nonjaw=self._advance();self.data.xfrc_applied[:]=0.
        self.step_count+=1;state=self._physical_state();drift=self._milestones(state)
        obs=self._get_obs();source=self.sensor['source'] if self.sensor else 'state'
        if self.placement_mode in (PLACE_MODE,STABLE_PLACE_MODE,TIGHT_PLACE_MODE) and self.placement.release_issued and not self._placement_audit_detached:
            if state['grasped']:self._placement_audit_held=True
            elif self._placement_audit_held:
                self._placement_audit_detached=True
                self._placement_audit('first_sampled_bilateral_loss',state)
        new_lift=self.has_lifted and not old_lift;new_transfer=self.has_transferred and not old_transfer
        # Release gate is geometric and uses observed history, measured gripper.
        # State is privileged only in State experiments; RGB has no truth path.
        release= self.task=='pickplace' and release_gate(obs,source,self._measured_open_fraction(),self.target_xy,TABLE_TOP_Z+CUBE_HALF_SIZE,allow_fixed=self.rgb_release_experiment in EARLY_MODES)
        if self.placement_mode in (PLACE_MODE,STABLE_PLACE_MODE,TIGHT_PLACE_MODE) and not self.placement.release_issued:release=False
        placement_abort=bool(decision is not None and decision.abort)
        self.release_count=self.release_count+1 if release and not placement_abort else 0
        lost=source=='lost';macro=False
        if self.task=='pickplace' and self.retreat and self.release_count>=2 and not lost:
            self.release_audit=bool(self.has_lifted and self.has_transferred and state['table_contact'] and abs(state['bottom_gap_m'])<=.005 and state['cube_xy_error_m']<=.020)
            # Two consecutive fresh release-gate frames. Experimental mono may confirm release;
            # step() ignores Actor motion when source is not camera/state.
            self._release_vision_active=self.observation_mode=='rgb' and self.rgb_return_vision=='fixed-cube'
            if self._release_vision_active and source=='camera':self.fixed_cube.stereo(self.last_obs[27:30])
            try:self._return_path(home=self.return_home)
            finally:self._release_vision_active=False
            macro=True;obs=self.last_obs.copy();state=self._physical_state()
        physical=self.has_lifted if self.task=='lift' else bool(self.physical_place and (not self.retreat or (macro and self.retreat_reason=='reached')))
        online=bool(self.sensor and self.sensor.get('source')=='camera' and self.sensor.get('history',[False])[0]) if self.task=='lift' else self._online_place()
        if self.task=='pickplace':
            online=bool(self.online_at_retreat if macro else (online and not self.retreat));self.online_place=online
        success=physical if self.termination_mode=='physical' else online
        # A release macro ends the actor episode whether or not placement passes.
        # Truth is never a runtime stopping criterion in online mode.
        terminated=bool(success or lost or macro or placement_abort);truncated=bool(self.step_count>=self.max_episode_steps and not terminated)
        reward=reward_step(before,state,a,self.prev_grasp_distance,self._grasp_distance(),old_lift,old_transfer,new_lift,new_transfer,
            physical,self.task,table_hit,nonjaw,lost,macro)
        self.prev_grasp_distance=self._grasp_distance();self.prev_cube_target_distance=state['cube_xy_error_m'];self.prev_cube_rise=state['rise_m']
        self._ended=terminated or truncated
        info=self._info(success,truncated);info.update(physical_success=bool(physical),online_success=bool(online),
            source=self.sensor['source'] if self.sensor else 'state',termination_reason=('placement_'+decision.reason) if placement_abort else 'tracking_lost' if lost else 'success' if success else 'release_failed' if macro else 'time_limit' if truncated else 'running',
            stable_drift_mm=drift*1000.,grasp_distance_mm=1000*self._grasp_distance(),min_distance_mm=1000*self.min_distance,max_rise_mm=1000*self.max_rise,
            bilateral_steps=self.bilateral_steps,contact_ever=bool(self.contact_ever),table_hits=self.table_hits,nonjaw_hits=self.nonjaw_hits,
            guard_counts=dict(self.guard_counts),camera_status=self.camera_status,max_ref_error_mm=1000*self.max_ref_error,
            applied_action=applied.tolist(),retreat_steps=self.retreat_steps,retreat_reason=self.retreat_reason,home_success=bool(self.home_success),return_steps=self.return_steps,return_reason=self.return_reason,release_audit=bool(self.release_audit),online_at_retreat=bool(self.online_at_retreat),
            home_adaptive_used=self.home_adaptive_used,home_final_error_mm=1000*float(np.linalg.norm(self._pose()[0]-self.home_xyz)) if self.return_steps>0 else None,
            return_jaw_hits=self.return_jaw_hits,return_max_cube_drift_mm=self.return_max_cube_drift_mm,disturbance=self.disturbance.report())
        return obs,float(reward),terminated,truncated,info

    def render(self):
        if self.render_mode != "human":
            return None
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()
        return None

    def close(self):
        if self.qp_bridge is not None:self.qp_bridge.close();self.qp_bridge=None
        if self.rig is not None:self.rig.close();self.rig=None
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
