"""V3.5.1 command-integrated two-rate control & occlusion-resilient vision helpers.

Pure computation module (no hardware imports or direct motor writes).
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from src.control import alignment_guard, bounded_reference, command_angle, grip_angles
from src.native_beta_v3130 import ARM, JOINTS, need
from src.real_vision_bridge_v311 import LOW, HIGH, blue_center, ray, stereo
from src.return_supervisor_v65 import ReturnPath, ReturnSettings
from src.soarm101_dls import GRASP_YAW_RAD, dls_grasp_velocity, grasp_yaw, yaw_error_rad
from src.soarm101_native_geometry import NOMINAL_GRIPPER_RANGE, jaw_gap_m, release_gap_m
from src.soarm101_observation import VisionTracker, robot_features
from src.table_plane_v326 import TablePlane
from src.tabletop_hybrid_v3111 import tabletop_ray

ENCODER_DEG = 360.0 / 4096.0
DEFAULT_CONTROL_DT = 0.10
DEFAULT_INNER_IK_STEPS = 3
DEFAULT_ARM_SPEED_RAD_S = 0.45
DEFAULT_MAX_SUBSTEP_DEG = 2.0
DEFAULT_MAX_LEAD_DEG = 7.5
DEFAULT_MAX_JAW_STEP_PCT = 6.0
DEFAULT_MIN_JAW_GAP_MM = 32.0
DEFAULT_MAX_JAW_SQUEEZE_PCT = 1.0
DEFAULT_ARM_P_COEFF = 24
DEFAULT_MAX_RAY_RESIDUAL_MM = 15.0
DEFAULT_MAX_MISSING_VISION = 8
DEFAULT_HEALTH_INTERVAL = 5
WORKSPACE_FEEDBACK_MARGIN_M = 0.008
MIN_DOWNWARD_R22 = -0.55
MAX_RUNTIME_YAW_ERR_DEG = 25.0
CLOSED_40MM_CUBE_TCP_LOCAL = np.array([-0.021, 0.0, 0.008], dtype=float)
REAL_BIASED_CUBE_TCP_LOCAL = np.array([0.0, 0.0, 0.003], dtype=float)
OCCLUSION_AREA_RATIO = 0.85
OCCLUSION_RAY_DIST_M = 0.055
OCCLUSION_JUMP_M = 0.004
# Simulation-aligned controlled placement parameters (matching src/controlled_placement_v263.py)
PLACE_GAP_GOAL_M = 0.006
PLACE_GAP_MAX_M = 0.009
PLACE_XY_READY_M = 0.008
PLACE_XY_SPEED_M_S = 0.035
PLACE_DESCEND_SPEED_M_S = 0.025
PLACE_SETTLE_STEPS = 3
PLACE_MAX_LEAD_M = 0.008
PLACE_OPEN_TRIGGER_GAP_M = 0.0372


def clamp_gripper_feedback(mapping, raw_fb: float, tol_pct: float = 2.5) -> float:
    """Clamp tiny open/closed end-stop overshoot in gripper feedback without hiding faults."""
    v = float(raw_fb)
    if not math.isfinite(v):
        raise RuntimeError('nonfinite gripper feedback')
    lo = float(mapping.grip.measured.feedback[0])
    hi = float(mapping.grip.measured.feedback[-1])
    if v < lo - tol_pct or v > hi + tol_pct:
        raise RuntimeError(f'gripper feedback {v:.2f} outside calibrated interval [{lo:.2f}, {hi:.2f}]')
    return float(min(hi, max(lo, v)))


def safe_feedback_gap_mm(mapping, raw_fb: float) -> float:
    return float(mapping.grip.feedback_to_gap_mm(clamp_gripper_feedback(mapping, raw_fb)))


class BiasedFK:
    """Thin FK wrapper adding a constant world-frame TCP bias (actual - nominal, metres).

    Because the bias is a constant translation in world frame, the positional
    Jacobian `jp = d(position)/dq`, rotational Jacobian `jr`, `rotation`, and
    fixed-camera transform `camera_transforms` remain exact.
    """
    def __init__(self, fk, tcp_bias_m=(0.0, 0.0, 0.0)):
        self._fk = fk
        bias = np.asarray(tcp_bias_m, dtype=float)
        if bias.shape != (3,) or not np.isfinite(bias).all() or np.max(np.abs(bias)) > 0.08:
            raise ValueError('tcp_bias_m must be finite 3D vector within +/-80 mm')
        self.tcp_bias_m = bias.copy()
        self.position = getattr(fk, 'position', np.zeros(3)).copy() + self.tcp_bias_m

    def update(self, q):
        pos, rot = self._fk.update(q)
        self.position = pos + self.tcp_bias_m
        return self.position.copy(), rot

    def camera_transforms(self, fixed):
        return self._fk.camera_transforms(fixed)

    def __getattr__(self, name):
        return getattr(self._fk, name)

    def __setattr__(self, name, value):
        if name in ('_fk', 'tcp_bias_m', 'position'):
            object.__setattr__(self, name, value)
        else:
            setattr(self._fk, name, value)


class ConsistentObsJointSolver:
    """Solve virtual nominal joint angles `q_obs` matching `(tcp_actual, R_actual)`.

    When `--tcp-bias-mm` shifts `BiasedFK.position = FK_nominal(q_real) + tcp_bias_m`,
    feeding raw `q_real` alongside shifted `tcp_actual` into SAC's 46D observation
    creates a `(q, hand)` kinematic contradiction that sends the frozen policy OOD.
    This solver uses a private scratch `MjData` on the same MuJoCo model (never
    mutating live FK state) to produce warm-started `q_obs` with
    `FK_nominal(q_obs) == tcp_actual`, restoring 100% training-distribution parity.
    """
    def __init__(self, fk_nominal):
        base = getattr(fk_nominal, '_fk', fk_nominal)
        self._mj = base.mj
        self._model = base.model
        self._data = self._mj.MjData(self._model)
        self._arm_qpos_ids = base.arm_qpos_ids
        self._arm_dof_ids = base.arm_dof_ids
        self._hand = base.hand
        self._qlo = base.qlo + np.radians(2.0)
        self._qhi = base.qhi - np.radians(2.0)
        self._prev_q = None
        self.last_err_mm = 0.0

    def reset(self, q_init=None):
        self._prev_q = None if q_init is None else np.clip(np.asarray(q_init, dtype=float), self._qlo, self._qhi)
        self.last_err_mm = 0.0

    def solve(self, target_pos, target_rot, q_seed=None, *, max_iters: int = 20) -> np.ndarray:
        target_pos = np.asarray(target_pos, dtype=float)
        target_rot = np.asarray(target_rot, dtype=float)
        desired_axis = target_rot[:, 2].copy()
        target_yaw = grasp_yaw(target_rot)
        cold = self._prev_q is None
        if not cold:
            q = self._prev_q.copy()
        elif q_seed is not None:
            q = np.clip(np.asarray(q_seed, dtype=float), self._qlo, self._qhi)
        else:
            q = 0.5 * (self._qlo + self._qhi)
        jp_full = np.zeros((3, self._model.nv), dtype=float)
        jr_full = np.zeros((3, self._model.nv), dtype=float)
        n_iters = max(40, int(max_iters)) if cold else int(max_iters)
        for _ in range(n_iters):
            self._mj.mj_resetData(self._model, self._data)
            self._data.qpos[self._arm_qpos_ids] = q
            self._mj.mj_forward(self._model, self._data)
            pos = self._data.site_xpos[self._hand].copy()
            rot = self._data.site_xmat[self._hand].reshape(3, 3).copy()
            err = target_pos - pos
            if float(np.linalg.norm(err)) < 2e-4 and abs(yaw_error_rad(rot, target_yaw)) < 0.015:
                break
            self._mj.mj_jacSite(self._model, self._data, jp_full, jr_full, self._hand)
            dq = dls_grasp_velocity(
                jp_full[:, self._arm_dof_ids],
                jr_full[:, self._arm_dof_ids],
                err,
                rot,
                desired_axis,
                2.0,
                target_yaw=target_yaw,
            )
            q = np.clip(q + dq * 0.15, self._qlo, self._qhi)
        self._mj.mj_resetData(self._model, self._data)
        self._data.qpos[self._arm_qpos_ids] = q
        self._mj.mj_forward(self._model, self._data)
        self.last_err_mm = float(np.linalg.norm(target_pos - self._data.site_xpos[self._hand]) * 1000.0)
        self._prev_q = q.copy()
        return q


def check_runtime_pose(mapping, fk, fb: dict[str, float], *, strict_workspace: bool = False) -> np.ndarray:
    """Validate joint limits, workspace, and downward orientation during continuous motion."""
    fb_checked = dict(fb)
    fb_checked['gripper'] = clamp_gripper_feedback(mapping, fb['gripper'])
    mapping.check_pose(fb_checked)
    q = np.asarray(mapping.model_rad(fb_checked), dtype=float)
    fk.update(q)
    margin = 0.0 if strict_workspace else WORKSPACE_FEEDBACK_MARGIN_M
    need(
        np.all(LOW - margin <= fk.position) and np.all(fk.position <= HIGH + margin),
        f'TCP {np.round(fk.position * 1000, 1).tolist()} mm outside task workspace',
    )
    need(float(fk.rotation[2, 2]) <= MIN_DOWNWARD_R22, f'tool no longer points down (R22={fk.rotation[2, 2]:.3f})')
    yaw_err = abs(float(np.degrees(yaw_error_rad(fk.rotation, GRASP_YAW_RAD))))
    need(yaw_err <= MAX_RUNTIME_YAW_ERR_DEG, f'tool yaw error {yaw_err:.1f} deg exceeds {MAX_RUNTIME_YAW_ERR_DEG} deg')
    return q


def goal_deg_from_registers(fb: dict[str, float], rows: dict[str, dict[str, int]], calibration: dict) -> dict[str, float]:
    """Reconstruct each arm joint's active Goal_Position in feedback degrees."""
    out = {}
    for n in ARM:
        drive_mode = int(calibration[n].get('drive_mode', 0))
        sign = -1.0 if drive_mode == 1 else 1.0
        delta_ticks = int(rows[n]['Goal_Position']) - int(rows[n]['Present_Position'])
        out[n] = float(fb[n]) + sign * delta_ticks * ENCODER_DEG
    return out


def blue_center_roi(
    frame: np.ndarray,
    *,
    roi_uv: np.ndarray | None = None,
    max_dist_px: float | None = None,
    allow_border: bool = False,
):
    """Detect blue cube center with optional ROI filtering to ignore background blue clutter.

    Returns (uv_or_None, reason, area_px).
    """
    if frame is None or frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
        return None, 'invalid_camera_frame', 0
    b, g, r = cv2.split(frame.astype(np.int16))
    if np.mean((g > 80) & (g > r + 50) & (g > b + 50)) > 0.30:
        return None, 'green_frame', 0
    mask = cv2.inRange(
        cv2.cvtColor(frame, cv2.COLOR_BGR2HSV),
        np.array([95, 95, 35], np.uint8),
        np.array([135, 255, 255], np.uint8),
    )
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    candidates = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 80:
            continue
        if roi_uv is not None and max_dist_px is not None:
            if float(np.linalg.norm(centers[i] - roi_uv)) > max_dist_px:
                continue
        candidates.append((int(area), int(i)))
    if not candidates:
        return None, 'no_blue_blob', 0
    candidates.sort(reverse=True)
    area, idx = candidates[0]
    if len(candidates) > 1 and candidates[1][0] > 0.55 * area:
        return None, 'ambiguous_blue_blob', area
    x, y, w, h, area = stats[idx]
    touches_border = x <= 1 or y <= 1 or x + w >= 639 or y + h >= 479
    if (not allow_border and touches_border) or area > 0.25 * 640 * 480 or not 0.25 <= w / max(h, 1) <= 4.0 or area / max(w * h, 1) < 0.30:
        return None, 'blob_geometry_rejected', int(area)
    return np.asarray(centers[idx], dtype=float), 'ok', int(area)


def point_to_segment_distance(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance from point `pt` to 3D line segment [a, b]."""
    pt, a, b = (np.asarray(x, dtype=float) for x in (pt, a, b))
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(pt - a))
    t = float(np.clip(((pt - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(pt - (a + t * ab)))


class MotionEstimator:
    """Causal velocity estimator from timestamped joint/TCP proprioception."""
    def __init__(self, tau: float = 0.08):
        self.tau = float(tau)
        self.reset()

    def reset(self):
        self._last_t = None
        self._last_q = None
        self._last_tcp = None
        self._dq = np.zeros(5, dtype=float)
        self._tcp_vel = np.zeros(3, dtype=float)

    def update(self, stamp: float, q: np.ndarray, tcp: np.ndarray) -> dict[str, np.ndarray]:
        t = float(stamp)
        q = np.asarray(q, dtype=float).copy()
        tcp = np.asarray(tcp, dtype=float).copy()
        if not np.isfinite(np.r_[t, q, tcp]).all() or q.shape != (5,) or tcp.shape != (3,):
            raise ValueError('invalid proprioception sample')
        if self._last_t is not None:
            dt = t - self._last_t
            if dt <= 0:
                raise ValueError('non-increasing proprioception timestamp')
            if dt > 0.5:
                self._dq[:] = 0.0
                self._tcp_vel[:] = 0.0
            else:
                raw_dq = np.clip((q - self._last_q) / dt, -3.0, 3.0)
                raw_v = np.clip((tcp - self._last_tcp) / dt, -0.8, 0.8)
                alpha = 1.0 - math.exp(-dt / max(self.tau, 1e-4))
                self._dq = self._dq + alpha * (raw_dq - self._dq)
                self._tcp_vel = self._tcp_vel + alpha * (raw_v - self._tcp_vel)
        self._last_t = t
        self._last_q = q
        self._last_tcp = tcp
        return {'dq': self._dq.copy(), 'tcp_velocity': self._tcp_vel.copy()}


def localize_v350(
    retr,
    ok,
    t0: float,
    t2: float,
    fk,
    fixed: dict,
    K1,
    D1,
    K2,
    D2,
    table: float,
    *,
    allow_tabletop: bool,
    table_plane: TablePlane | None = None,
    max_ray_residual_mm: float = DEFAULT_MAX_RAY_RESIDUAL_MM,
    fixed_roi_uv: np.ndarray | None = None,
    fixed_roi_radius_px: float | None = None,
    prefer_tabletop: bool = False,
):
    """Stereo / tabletop cube localization with workspace-ROI filtering and area reporting.

    Returns (p_or_None, source, diag).
    """
    if len(retr) != 2 or len(ok) != 2 or not all(ok) or not all(r[0] for r in retr) or not 0.0 <= t2 - t0 <= 0.30:
        return None, 'missing', {'reason': 'invalid_camera_pair'}
    uv1, det1, area1 = blue_center_roi(retr[0][1], roi_uv=fixed_roi_uv, max_dist_px=fixed_roi_radius_px, allow_border=False)
    uv2, det2, area2 = blue_center_roi(retr[1][1], allow_border=False)
    T1, T2 = fk.camera_transforms(fixed)
    plane = table_plane if table_plane is not None else TablePlane.from_calibration(fk.T_WP, fixed['table_z_m'])
    diag = dict(
        detectors=[det1, det2],
        areas_px=[int(area1), int(area2)],
        uv=[None if u is None else u.tolist() for u in (uv1, uv2)],
        fixed_camera_origin_m=T1[:3, 3].tolist(),
        tabletop_allowed=bool(allow_tabletop),
    )
    lo = LOW.copy()
    lo[2] = table - 0.010
    hi = HIGH.copy() + np.array([0.010, 0.010, 0.015])
    r1 = ray(uv1, K1, D1, T1) if uv1 is not None else None
    r2 = ray(uv2, K2, D2, T2) if uv2 is not None else None

    fp = None
    if r1 is not None:
        fp, fdiag = tabletop_ray(r1, plane.origin, plane.normal, 0.04, lo, hi)
        diag['fixed_tabletop'] = fdiag
        if fp is not None:
            fdiag['height_above_table_mm'] = plane.height(fp) * 1000.0
    else:
        diag['fixed_tabletop'] = {'reason': 'fixed_cube_not_visible'}

    p = None
    sd = {'reason': 'cube_not_visible_in_both_cameras'}
    if r1 is not None and r2 is not None:
        o1, d1 = r1
        o2, d2 = r2
        depths = np.linalg.lstsq(np.column_stack([d1, -d2]), o2 - o1, rcond=None)[0]
        p, sd = stereo(r1, r2, lo, hi)
        sd = dict(sd, fixed_depth_mm=float(depths[0] * 1000.0), wrist_depth_mm=float(depths[1] * 1000.0))
        if p is not None and sd['ray_residual_mm'] > max_ray_residual_mm:
            p = None
            sd['reason'] = f'ray_residual_over_{max_ray_residual_mm:.1f}mm'
    diag['stereo'] = sd

    if allow_tabletop and prefer_tabletop and fp is not None and abs(plane.height(fp) - 0.02) <= 0.008:
        return fp, 'fixed_tabletop', dict(diag, source='fixed_tabletop', height_measured=False)

    if p is not None:
        h = plane.height(p)
        sd['height_above_table_mm'] = h * 1000.0
        sd['local_table_z_mm'] = plane.z_at(p[:2]) * 1000.0
        if h >= -0.010:
            # Keep tabletop stereo height gate strictly inside verify_geometry's +/-8 mm bound
            if not allow_tabletop or abs(h - 0.02) <= 0.007:
                return p, 'stereo', dict(diag, source='stereo', height_measured=True)
            sd['reason'] = 'stereo_tabletop_height_bias_fallback'

    if allow_tabletop and fp is not None and abs(plane.height(fp) - 0.02) <= 0.008:
        return fp, 'fixed_tabletop', dict(diag, source='fixed_tabletop', height_measured=False)

    return None, 'missing', dict(diag, source='missing', height_measured=False)


class ContinuousPickPlaceTask:
    """Full-episode SAC task state matching simulation semantics on real hardware.

    Supports two vision modes:
      - 'hybrid' (default): uses stereo when available, fixed_tabletop on the
        table before grasp & after release, freezes verified tabletop position
        when the descending arm eclipses the fixed camera, and uses physical
        gripper-encoder contact + FK hand_tracking during grasp/lift/transfer
        when stereo is occluded/unavailable.
      - 'stereo': requires live stereo before grasp closure and for lift/transfer
        milestones (preserving strict dual-camera gating).
    """
    def __init__(
        self,
        q,
        tcp,
        jaw,
        target,
        *,
        table_z: float = 0.10,
        cube_side_m: float = 0.04,
        max_steps: int = 600,
        control_dt: float = DEFAULT_CONTROL_DT,
        transfer_distance: float = 0.05,
        hold_steps: int = 4,
        max_missing: int = DEFAULT_MAX_MISSING_VISION,
        aperture=None,
        allow_tabletop: bool = True,
        table_plane: TablePlane | None = None,
        max_wait_stereo_close: int = 15,
        vision_mode: str = 'hybrid',
        placement_mode: str = 'controlled',
        placement_cube_local: np.ndarray | None = None,
        initial_cube_m: np.ndarray | None = None,
        baseline_fixed_area_px: int | None = None,
    ):
        if vision_mode not in ('hybrid', 'stereo'):
            raise ValueError('vision_mode must be hybrid or stereo')
        if placement_mode not in ('controlled', 'off'):
            raise ValueError('placement_mode must be controlled or off')
        self.vision_mode = vision_mode
        self.placement_mode = placement_mode
        self.placement_cube_local = (
            CLOSED_40MM_CUBE_TCP_LOCAL.copy()
            if placement_cube_local is None
            else np.asarray(placement_cube_local, dtype=float).copy()
        )
        self.control_dt = float(control_dt)
        self.q_cmd = np.array(q, dtype=float, copy=True)
        self.reference = np.array(tcp, dtype=float, copy=True)
        self.target = np.array(target, dtype=float, copy=True)
        self.jaw = float(jaw)
        self.table_z = float(table_z)
        self.side = float(cube_side_m)
        self.steps = 0
        self.max_steps = int(max_steps)
        self.angles = grip_angles(*NOMINAL_GRIPPER_RANGE)
        self.aperture = aperture
        self.table_plane = table_plane if table_plane is not None else TablePlane.horizontal(self.table_z)
        release_m = aperture.release_mm / 1000.0 if aperture is not None else release_gap_m(*NOMINAL_GRIPPER_RANGE)
        self.tracker = VisionTracker(
            control_dt,
            self.table_z,
            self.side / 2.0,
            max_missing=max_missing,
            hold_steps=hold_steps,
            release_opening_m=release_m,
            transfer_distance=transfer_distance,
            table_plane=self.table_plane,
        )
        self.obs = None
        self.info = None
        self.pending = None
        self.ended = False
        self.stamp = None
        self.rotation = None
        self.tcp = np.array(tcp, dtype=float, copy=True)
        self.allow_tabletop = bool(allow_tabletop)
        self.grasp_started = False
        self.source = None
        self.wait_stereo_close_streak = 0
        self.max_wait_stereo_close = int(max_wait_stereo_close)
        self.tabletop_cube = None if initial_cube_m is None else np.asarray(initial_cube_m, dtype=float).copy()
        self.baseline_fixed_area_px = int(baseline_fixed_area_px) if baseline_fixed_area_px else None
        self.hybrid_anchor = None
        self.release_started = False
        self.release_open_streak = 0
        self.lateral_block_streak = 0
        self.retreat_active = False
        self.retreat_target_z = None
        self.retreat_hold_cycles = 0
        self.place_phase = 'idle'
        self.place_hold_jaw = None
        self.place_hold_z = None
        self.place_xy_hold = None
        self.place_release_ref = None
        self.place_align_cycles = 0
        self.place_settle_streak = 0
        self.place_settle_cycles = 0

    def tabletop_allowed(self, gap_m: float) -> bool:
        pre_grasp = (
            self.allow_tabletop
            and not self.grasp_started
            and not self.tracker.lift
            and not self.tracker.transfer
            and gap_m >= 0.045
            and jaw_gap_m(self.jaw) > 0.045
        )
        post_release = (
            self.vision_mode == 'hybrid'
            and self.tracker.lift
            and self.tracker.transfer
            and gap_m >= self.tracker.release_opening_m
            and jaw_gap_m(self.jaw) >= 0.055
        )
        return bool(pre_grasp or post_release)

    def _is_pre_grasp_occluded(
        self,
        tcp: np.ndarray,
        cube,
        source: str,
        fixed_area_px: int | None,
        fixed_cam_origin: np.ndarray | None,
    ) -> bool:
        """Detect when the descending arm partially or fully eclipses the fixed camera."""
        if self.tabletop_cube is None or self.grasp_started or self.tracker.lift:
            return False
        if source == 'stereo':
            return False
        # 1. Fixed camera completely lost the cube while arm is approaching above it
        if cube is None or source == 'missing':
            if fixed_cam_origin is not None:
                if point_to_segment_distance(tcp, fixed_cam_origin, self.tabletop_cube) <= OCCLUSION_RAY_DIST_M:
                    return True
            return float(np.linalg.norm(tcp[:2] - self.tabletop_cube[:2])) <= 0.055
        # 2. If fixed camera just gained a significantly LARGER unoccluded view of the cube
        #    (e.g. arm moved away from a slightly clipped reset view), never reject it as occluded.
        if (
            self.baseline_fixed_area_px is not None
            and fixed_area_px is not None
            and fixed_area_px >= 1.08 * self.baseline_fixed_area_px
        ):
            return False
        # 3. Partial eclipse: blue blob area dropped sharply OR arm is inside camera ray while low/shifted
        area_drop = (
            self.baseline_fixed_area_px is not None
            and fixed_area_px is not None
            and fixed_area_px < OCCLUSION_AREA_RATIO * self.baseline_fixed_area_px
        )
        in_ray = (
            fixed_cam_origin is not None
            and point_to_segment_distance(tcp, fixed_cam_origin, self.tabletop_cube) <= OCCLUSION_RAY_DIST_M
        )
        shifted = float(np.linalg.norm(np.asarray(cube, dtype=float)[:2] - self.tabletop_cube[:2])) > OCCLUSION_JUMP_M
        low_approach = float(tcp[2]) <= float(self.tabletop_cube[2]) + 0.055
        above_cube = float(tcp[2]) > float(self.tabletop_cube[2]) + 0.015 and float(np.linalg.norm(tcp[:2] - self.tabletop_cube[:2])) <= 0.085
        return bool(area_drop or (in_ray and (low_approach or shifted)) or (above_cube and shifted))

    def observe(
        self,
        *,
        q,
        dq,
        tcp,
        tcp_velocity,
        rotation,
        gap_m: float,
        cube,
        source: str,
        stamp: float,
        fixed_area_px: int | None = None,
        fixed_cam_origin: np.ndarray | None = None,
    ):
        if self.ended:
            raise RuntimeError('task ended')
        self.obs = None
        self.info = None
        self.pending = None
        q = np.asarray(q, dtype=float)
        dq = np.asarray(dq, dtype=float)
        tcp = np.asarray(tcp, dtype=float)
        tcp_velocity = np.asarray(tcp_velocity, dtype=float)
        R = np.asarray(rotation, dtype=float)

        gap_clamped = float(np.clip(gap_m, 0.0, 0.12))
        lo, hi = NOMINAL_GRIPPER_RANGE
        grip_cmd_frac = float((self.jaw - lo) / (hi - lo))
        closing = grip_cmd_frac <= 0.35
        jaw_pinching_cube = bool(closing and max(0.0, self.side - 0.018) <= gap_clamped <= self.side + 0.012)

        measurement = None
        effective_source = source
        if cube is not None and source in ('stereo', 'fixed_tabletop'):
            p = np.asarray(cube, dtype=float)
            if source == 'fixed_tabletop' and not self.tabletop_allowed(gap_clamped):
                p = None
                effective_source = 'missing'
            if p is not None:
                if (
                    p.shape == (3,)
                    and np.isfinite(p).all()
                    and np.all(LOW[:2] - 0.01 <= p[:2])
                    and np.all(p[:2] <= HIGH[:2] + 0.01)
                    and self.table_z - 0.015 <= p[2] <= HIGH[2] + 0.02
                ):
                    measurement = p
                else:
                    effective_source = 'missing'
        else:
            effective_source = 'missing'

        # Pre-grasp fixed-camera eclipse protection: freeze verified tabletop cube position
        if not self.grasp_started and self._is_pre_grasp_occluded(
            tcp, measurement, effective_source, fixed_area_px, fixed_cam_origin
        ):
            measurement = self.tabletop_cube.copy()
            effective_source = 'tabletop_occlusion_hold'
        elif not self.grasp_started and measurement is not None and effective_source in ('stereo', 'fixed_tabletop'):
            self.tabletop_cube = measurement.copy()
            if fixed_area_px and fixed_area_px >= 80:
                if self.baseline_fixed_area_px is None or int(fixed_area_px) > self.baseline_fixed_area_px:
                    self.baseline_fixed_area_px = int(fixed_area_px)

        # Hybrid proprioceptive hand-tracking during grasp/lift/transfer.
        # In hybrid mode, wrist-camera stereo is uncalibrated and can spike 15-30 mm
        # during carry/lift, so keep proprioceptive hand_tracking while pinching the cube
        # and switch back to clean fixed_tabletop once released after transfer.
        if self.vision_mode == 'hybrid' and self.grasp_started:
            if jaw_pinching_cube and not self.release_started:
                if self.hybrid_anchor is None:
                    # SO-101 has an asymmetric single-moving-jaw gripper: TCP_LOCAL_M is offset
                    # toward the open jaw (+local X) to clear the fixed jaw on descent. When
                    # closed onto a 40 mm cube, the cube seats against the fixed jaw (~ -21 mm
                    # along local X, -8 mm along world Z). Using this geometric pinch center
                    # keeps obs[33:36] = (cube - tcp) in-distribution for the trained SAC policy.
                    self.hybrid_anchor = CLOSED_40MM_CUBE_TCP_LOCAL.copy()
                measurement = tcp + R @ self.hybrid_anchor
                effective_source = 'hybrid_hand_tracking'
            elif not self.tracker.lift and self.tabletop_cube is not None:
                # Jaws are still closing down onto the stationary tabletop cube
                measurement = self.tabletop_cube.copy()
                effective_source = 'tabletop_closing_hold'
            elif self.tracker.lift and self.tracker.transfer:
                # Just opened jaws at target; latch release so jaws open cleanly without flapping.
                # Ignore uncalibrated mid-opening stereo while gap < release_opening_m; accept
                # fixed_tabletop (or stereo once fully open) and otherwise hold tabletop drop pose.
                self.hybrid_anchor = None
                self.release_started = True
                allow_post_release_cam = (
                    effective_source == 'fixed_tabletop'
                    or (effective_source == 'stereo' and gap_clamped >= self.tracker.release_opening_m)
                )
                if not allow_post_release_cam or measurement is None:
                    if self.place_phase == 'opening':
                        p_drop = (tcp + R @ self.placement_cube_local).copy()
                    elif self.tracker.p is not None:
                        p_drop = self.tracker.p.copy()
                    else:
                        p_drop = tcp.copy()
                    p_drop[2] = self.table_plane.z_at(p_drop[:2], self.side / 2.0)
                    measurement = p_drop
                    effective_source = 'hybrid_release_hold'
        elif self.vision_mode == 'stereo' and effective_source == 'stereo' and measurement is not None and jaw_pinching_cube:
            self.hybrid_anchor = R.T @ (measurement - tcp)

        # Reset KF only when switching between tabletop prior and real stereo
        if effective_source in ('stereo', 'fixed_tabletop') and self.source in ('stereo', 'fixed_tabletop') and effective_source != self.source:
            self.tracker.kf.x = None
            self.tracker.kf.P = None
        if effective_source != 'missing':
            self.source = effective_source

        if self.aperture is not None:
            gap_mm_c = float(np.clip(gap_clamped * 1000.0, self.aperture.min_mm, self.aperture.max_mm))
            policy_gap = self.aperture.physical_to_policy_mm(gap_mm_c) / 1000.0
        else:
            policy_gap = gap_clamped

        # Match envs/soarm101_pickplace.py line 336: pass measured q into q_cmd slot
        r = robot_features(
            q,
            dq,
            q,
            tcp,
            tcp_velocity,
            self.reference,
            gap_clamped,
            grip_cmd_frac,
            self.steps / self.max_steps,
        )
        result = self.tracker.update(
            measurement,
            r,
            R,
            np.zeros(3),
            self.target,
            float(stamp),
            measurement_source='camera',
        )
        if result is None:
            raise RuntimeError(
                f'visual tracking lost for >{self.tracker.max_missing} consecutive frames; stopping safely'
            )
        obs, info = result
        final_source = effective_source if measurement is not None else info['source']
        if effective_source == 'hybrid_hand_tracking':
            # Use proprioceptive TCP velocity instead of noisy finite-diff KF velocity
            obs[30:33] = tcp_velocity.astype(np.float32)
            info = dict(info, velocity=tcp_velocity.copy())
        if final_source in ('fixed_tabletop', 'tabletop_occlusion_hold') and not self.tracker.lift:
            self.tracker.anchor = None
            self.tracker.streak = 0
            self.tracker.window.clear()
            self.tracker.place_streak = 0
            self.tracker.release_streak = 0
            obs[40:42] = 0.0
            obs[44:46] = 0.0
            info = dict(
                info,
                contacts=obs[43:46].copy(),
                history=obs[40:42].copy(),
                released=False,
                online_success=False,
            )
        # Never declare final placement success solely from hybrid_release_hold;
        # require an actual camera confirmation (fixed_tabletop or stereo) after release!
        if final_source == 'hybrid_release_hold':
            self.tracker.place_streak = 0
            info = dict(info, online_success=False)

        # Trigger gentle vertical retreat ONLY if jaws opened after transfer AND fixed camera
        # is still eclipsed (hybrid_release_hold) or release is already confirmed near target.
        if (
            self.vision_mode == 'hybrid'
            and self.tracker.lift
            and self.tracker.transfer
            and gap_clamped >= self.tracker.release_opening_m
            and grip_cmd_frac >= 0.8
            and (final_source == 'hybrid_release_hold' or info['released'])
        ):
            self.release_open_streak += 1
            if self.release_open_streak >= 3 and not self.retreat_active:
                self.retreat_active = True
                self.retreat_target_z = min(float(HIGH[2]), float(tcp[2]) + 0.055)
        else:
            self.release_open_streak = 0

        if (
            self.retreat_active
            and self.retreat_target_z is not None
            and float(tcp[2]) >= float(self.retreat_target_z) - 0.008
            and final_source in ('fixed_tabletop', 'stereo')
            and not info['online_success']
        ):
            self.retreat_hold_cycles += 1
        else:
            self.retreat_hold_cycles = 0

        obs[38] = np.float32(policy_gap)
        p_used = np.asarray(info['position'], dtype=float)
        info = dict(
            info,
            effective_source=final_source,
            local_table_z_mm=self.table_plane.z_at(p_used[:2]) * 1000.0,
            height_above_table_mm=self.table_plane.height(p_used) * 1000.0,
            localization_source=final_source,
            height_measured=(final_source == 'stereo'),
            physical_gap_mm=gap_clamped * 1000.0,
            policy_gap_mm=policy_gap * 1000.0,
            physical_release_threshold_mm=self.tracker.release_opening_m * 1000.0,
            missing_frames=int(self.tracker.missing),
            retreat_active=bool(self.retreat_active),
            place_phase=self.place_phase,
        )
        self.obs = obs.copy()
        self.info = info
        self.rotation = R.copy()
        self.tcp = tcp.copy()
        self.stamp = float(stamp)
        self.ended = bool(info['online_success'] or self.steps >= self.max_steps or self.retreat_hold_cycles >= 30)
        return obs.copy(), info

    def propose(self, action):
        if self.ended or self.obs is None or self.pending is not None:
            raise RuntimeError('fresh unconsumed observation required')
        a = np.asarray(action, dtype=float)
        if a.shape != (4,) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1.00001:
            raise ValueError('invalid SAC action')
        a = np.clip(a, -1.0, 1.0)

        # Post-release vertical retreat (matching simulation retreat=True) so fixed camera confirms placement
        if self.retreat_active and self.retreat_target_z is not None:
            dz = float(np.clip(self.retreat_target_z - self.reference[2], 0.0, 0.004))
            ref = bounded_reference(self.reference, self.tcp, np.array([0.0, 0.0, dz]), LOW, HIGH)
            jaw = float(self.angles[2])
            flags = {'post_release_retreat': True}
            self.pending = (ref.copy(), jaw)
            return dict(
                reference_m=ref.tolist(),
                nominal_jaw_rad=jaw,
                nominal_gap_mm=jaw_gap_m(jaw) * 1000.0,
                flags=flags,
                source_stamp=self.stamp,
            )

        # Simulation-aligned controlled placement (align -> descend -> settle -> open, matching
        # src/controlled_placement_v263.py): intercept premature mid-air SAC release after lift &
        # transfer so the cube is gently lowered to ~6 mm above the tabletop before opening.
        if self.placement_mode == 'controlled' and self.tracker.lift and self.tracker.transfer:
            requested_jaw = command_angle(a[3], self.angles)
            requested_gap = jaw_gap_m(requested_jaw)
            if self.place_phase == 'idle' and not self.release_started and requested_gap > PLACE_OPEN_TRIGGER_GAP_M:
                # Always hold firmly closed (angles[0] ~= 36 mm <= 37.5 mm closing_hard threshold)
                # so the gripper never relaxes to 38 mm (0 N squeeze) during align/descend/settle.
                self.place_hold_jaw = float(self.angles[0])
                self.place_hold_z = float(self.tcp[2])
                self.place_align_cycles = 0
                self.place_settle_streak = 0
                self.place_settle_cycles = 0
                self.place_phase = 'align'
                self.reference = self.tcp.copy()
            if self.place_phase != 'idle':
                ref, jaw, flags = self._propose_controlled_placement()
                self.pending = (ref.copy(), float(jaw))
                return dict(
                    reference_m=ref.tolist(),
                    nominal_jaw_rad=float(jaw),
                    nominal_gap_mm=jaw_gap_m(jaw) * 1000.0,
                    flags=flags,
                    source_stamp=self.stamp,
                )

        tracker_source = self.info['source']
        if tracker_source not in ('camera', 'state'):
            if self.grasp_started and tracker_source == 'hand_tracking':
                tracker_source = 'camera'
        if not self.tracker.lift:
            # On real servos, rate-limited jaw closure takes ~0.4 s (4-5 cycles).
            # Once grasp closure has been legitimately authorized, treat previous_angle
            # as latched (matching 1-step sim closure) so sub-mm jitter never re-opens mid-close.
            prev_jaw = min(self.jaw, float(self.angles[1])) if self.grasp_started else self.jaw
            table_center = self.table_plane.z_at(self.obs[27:29], self.side / 2.0)
            ref, jaw, flags = alignment_guard(
                a,
                self.tcp,
                self.reference,
                self.obs[27:30],
                tracker_source,
                prev_jaw,
                self.angles,
                LOW,
                HIGH,
                table_center,
                yaw_error_rad(self.rotation, GRASP_YAW_RAD),
                0.003,
            )
            clearance = table_center + 0.035
            xy_err = float(np.linalg.norm(self.tcp[:2] - self.obs[27:29]))
            # Real-servo anti-Z-sag floor: alignment_guard uses floor=min(h[2], clearance),
            # which on real servos with 1-2 mm gravity sag ratchets ref_z downward
            # (155.1 -> 154.6 -> 153.1 -> 151.0 mm) into the <clearance-3 mm blocked_lateral trap.
            # Actively hold ref_z >= clearance while descent is blocked before XY alignment.
            if (
                not self.grasp_started
                and flags.get('blocked_descent')
                and not flags.get('blocked_lateral')
                and xy_err > 0.008
                and float(ref[2]) < clearance
            ):
                ref = np.asarray(ref, dtype=float).copy()
                ref[2] = min(clearance + 0.001, float(self.tcp[2]) + 0.005)
                ref = bounded_reference(self.tcp, self.tcp, ref - self.tcp, LOW, HIGH)
                flags = dict(flags, clearance_sag_held=True)
            # Deadlock recovery: if real arm gets genuinely stuck below clearance
            # while >8 mm off in XY for 3 consecutive cycles, gently lift +3 mm
            # back above clearance so XY alignment unlocks without overreacting to 1-frame jitter.
            if (
                not self.grasp_started
                and flags.get('blocked_lateral')
                and xy_err > 0.008
                and ref[2] <= self.tcp[2] + 0.0005
            ):
                self.lateral_block_streak += 1
                if self.lateral_block_streak >= 3:
                    ref = bounded_reference(self.reference, self.tcp, np.array([0.0, 0.0, 0.003]), LOW, HIGH)
                    flags = dict(flags, clearance_lift_recovery=True)
            else:
                self.lateral_block_streak = 0
            if self.placement_mode == 'controlled' and self.grasp_started and not self.release_started:
                jaw = min(float(jaw), float(self.angles[0]))
        else:
            self.lateral_block_streak = 0
            if tracker_source not in ('camera', 'state'):
                ref = self.tcp.copy()
                jaw = float(self.angles[0]) if (self.placement_mode == 'controlled' and not self.release_started) else self.jaw
                flags = {'tracking_hold': True}
            else:
                ref = bounded_reference(self.reference, self.tcp, a[:3] * 0.003, LOW, HIGH)
                if self.release_started:
                    jaw = float(self.angles[2])
                    flags = {'release_open_latched': True}
                elif self.placement_mode == 'controlled':
                    # Keep firm squeeze (<= 37.5 mm closing_hard threshold) throughout lift/transfer
                    # until ControlledPlacement intercepts and executes low-altitude release.
                    jaw = float(self.angles[0])
                    flags = {'carry_squeeze_latched': True}
                else:
                    jaw = command_angle(a[3], self.angles)
                    flags = {}

        if flags.get('authorized_close'):
            if self.vision_mode == 'stereo' and not self.grasp_started and not self.info.get('height_measured', False):
                self.wait_stereo_close_streak += 1
                if self.wait_stereo_close_streak > self.max_wait_stereo_close:
                    raise RuntimeError(
                        'stereo observation unavailable when ready to close gripper; '
                        'use --vision-mode hybrid or recalibrate wrist camera'
                    )
                flags = dict(flags, authorized_close=False, waiting_for_stereo_to_close=True)
                jaw = float(self.angles[2])
            else:
                self.wait_stereo_close_streak = 0
                self.grasp_started = True
        else:
            self.wait_stereo_close_streak = 0

        self.pending = (ref.copy(), float(jaw))
        return dict(
            reference_m=ref.tolist(),
            nominal_jaw_rad=float(jaw),
            nominal_gap_mm=jaw_gap_m(jaw) * 1000.0,
            flags=flags,
            source_stamp=self.stamp,
        )

    def _leash_goal(self, goal: np.ndarray, max_lead: float = PLACE_MAX_LEAD_M) -> np.ndarray:
        g = np.clip(np.asarray(goal, dtype=float), LOW, HIGH)
        d = g - self.tcp
        n = float(np.linalg.norm(d))
        if n > max_lead:
            g = self.tcp + d * (max_lead / n)
        return np.clip(g, LOW, HIGH)

    def _propose_controlled_placement(self) -> tuple[np.ndarray, float, dict]:
        """Deterministic 4-phase gentle placement matching src/controlled_placement_v263.py."""
        cube_offset_w = self.rotation @ self.placement_cube_local
        tcp_goal_xy = np.clip(self.target - cube_offset_w[:2], LOW[:2], HIGH[:2])
        local_table_z = float(self.table_plane.z_at(self.target))
        cube_goal_z = local_table_z + self.side / 2.0 + PLACE_GAP_GOAL_M
        min_safe_tcp_z = max(float(LOW[2]), local_table_z + self.side / 2.0 + PLACE_GAP_GOAL_M)
        tcp_goal_z = float(np.clip(cube_goal_z - float(cube_offset_w[2]), min_safe_tcp_z, float(HIGH[2])))

        if self.place_phase == 'align':
            xy_err = float(np.linalg.norm(self.tcp[:2] - tcp_goal_xy))
            self.place_align_cycles += 1
            ready = (
                xy_err <= PLACE_XY_READY_M
                or (xy_err <= 0.011 and self.place_align_cycles >= 15)
                or self.place_align_cycles >= 35
            )
            if not ready:
                d_xy = tcp_goal_xy - self.reference[:2]
                dn = float(np.linalg.norm(d_xy))
                step = PLACE_XY_SPEED_M_S * self.control_dt
                next_xy = tcp_goal_xy if dn <= step else self.reference[:2] + d_xy * (step / dn)
                goal = np.array([next_xy[0], next_xy[1], self.place_hold_z], dtype=float)
                ref = self._leash_goal(goal, PLACE_MAX_LEAD_M)
                return ref, float(self.place_hold_jaw), {'controlled_placement': True, 'place_phase': 'align', 'xy_err_mm': xy_err * 1000.0}
            self.place_xy_hold = tcp_goal_xy.copy()
            self.place_phase = 'descend'
            self.reference = self.tcp.copy()

        if self.place_phase == 'descend':
            z_err = float(self.tcp[2] - tcp_goal_z)
            if z_err > (PLACE_GAP_MAX_M - PLACE_GAP_GOAL_M):
                dz_step = PLACE_DESCEND_SPEED_M_S * self.control_dt
                next_z = max(tcp_goal_z, min(float(self.reference[2]), float(self.tcp[2])) - dz_step)
                goal = np.array([self.place_xy_hold[0], self.place_xy_hold[1], next_z], dtype=float)
                ref = self._leash_goal(goal, PLACE_MAX_LEAD_M)
                return ref, float(self.place_hold_jaw), {'controlled_placement': True, 'place_phase': 'descend', 'z_above_goal_mm': z_err * 1000.0}
            self.place_phase = 'settle'
            self.place_settle_streak = 0
            self.place_settle_cycles = 0

        if self.place_phase == 'settle':
            goal = np.array([self.place_xy_hold[0], self.place_xy_hold[1], tcp_goal_z], dtype=float)
            ref = self._leash_goal(goal, 0.006)
            self.place_settle_cycles += 1
            tcp_vel_norm = float(np.linalg.norm(self.obs[24:27]))
            settled = bool(tcp_vel_norm <= 0.025 or self.place_settle_cycles >= 6)
            self.place_settle_streak = self.place_settle_streak + 1 if settled else 0
            if self.place_settle_streak < PLACE_SETTLE_STEPS:
                return ref, float(self.place_hold_jaw), {'controlled_placement': True, 'place_phase': 'settle', 'settle_streak': int(self.place_settle_streak)}
            self.place_release_ref = self.tcp.copy()
            self.place_phase = 'opening'
            self.release_started = True
            return self.place_release_ref.copy(), float(self.angles[2]), {'controlled_placement': True, 'place_phase': 'opening', 'controlled_open': True}

        # phase == 'opening': keep TCP stationary while jaws open cleanly
        return self.place_release_ref.copy(), float(self.angles[2]), {'controlled_placement': True, 'place_phase': 'opening', 'release_open_latched': True}

    def commit_command(self, q_command, jaw_command):
        need(self.pending is not None and not self.ended, 'no pending task command')
        q = np.asarray(q_command, dtype=float)
        jaw = float(jaw_command)
        reference, _ = self.pending
        need(q.shape == (5,) and np.isfinite(q).all() and math.isfinite(jaw), 'invalid committed command')
        self.q_cmd = q.copy()
        self.reference = reference.copy()
        self.jaw = jaw
        self.steps += 1
        self.pending = None
        self.obs = None
        self.info = None


class CommandIntegrator:
    """Command-anchored DLS/QP joint integrator with anti-windup lead bounding."""
    def __init__(
        self,
        mapping,
        initial_goal_deg: dict[str, float],
        desired_axis: np.ndarray,
        *,
        arm_speed_rad_s: float = DEFAULT_ARM_SPEED_RAD_S,
        max_substep_deg: float = DEFAULT_MAX_SUBSTEP_DEG,
        max_lead_deg: float = DEFAULT_MAX_LEAD_DEG,
        max_jaw_step_pct: float = DEFAULT_MAX_JAW_STEP_PCT,
        min_jaw_gap_mm: float = DEFAULT_MIN_JAW_GAP_MM,
        max_jaw_squeeze_pct: float = DEFAULT_MAX_JAW_SQUEEZE_PCT,
        target_yaw: float = GRASP_YAW_RAD,
    ):
        self.mapping = mapping
        self.q_cmd_deg = {n: float(initial_goal_deg[n]) for n in ARM}
        axis = np.asarray(desired_axis, dtype=float)
        self.desired_axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        self.arm_speed_rad_s = float(arm_speed_rad_s)
        self.max_substep_deg = float(max_substep_deg)
        self.max_lead_deg = float(max_lead_deg)
        self.max_jaw_step_pct = float(max_jaw_step_pct)
        self.min_jaw_gap_mm = float(min_jaw_gap_mm)
        self.max_jaw_squeeze_pct = float(max_jaw_squeeze_pct)
        self.target_yaw = float(target_yaw)
        self._last_jaw_fb = None
        self._jaw_stall_substeps = 0
        if not (
            0.05 <= self.arm_speed_rad_s <= 1.2
            and 0.2 <= self.max_substep_deg <= 6.0
            and 1.0 <= self.max_lead_deg <= 15.0
            and 0.5 <= self.max_jaw_step_pct <= 15.0
            and 20.0 <= self.min_jaw_gap_mm <= 40.0
            and 0.5 <= self.max_jaw_squeeze_pct <= 4.0
        ):
            raise ValueError('invalid CommandIntegrator bounds')

    @property
    def native_relative_limit(self) -> float:
        return float(max(self.max_lead_deg + 1.5, self.max_jaw_step_pct + 1.5))

    def step(
        self,
        fk,
        fb: dict[str, float],
        reference_m: np.ndarray,
        desired_jaw_rad: float,
        dt_s: float,
        qp=None,
    ) -> tuple[dict[str, float], np.ndarray, float, dict]:
        q_meas = check_runtime_pose(self.mapping, fk, fb)
        tcp = fk.position.copy()
        R = fk.rotation.copy()
        ref = np.asarray(reference_m, dtype=float)
        need(ref.shape == (3,) and np.isfinite(ref).all(), 'invalid reference target')
        ref = np.clip(ref, LOW, HIGH)

        q_cmd_rad = np.asarray(
            self.mapping.model_rad(dict(fb, **self.q_cmd_deg, gripper=clamp_gripper_feedback(self.mapping, fb['gripper']))),
            dtype=float,
        )
        if qp is not None:
            fk.q_cmd = np.clip(q_cmd_rad, fk.qlo, fk.qhi)
            qp_ref = ref - getattr(fk, 'tcp_bias_m', np.zeros(3))
            dq = np.asarray(qp.velocity(qp_ref, self.desired_axis, target_yaw=self.target_yaw), dtype=float)
        else:
            dq = np.asarray(
                dls_grasp_velocity(
                    fk.jp,
                    fk.jr,
                    ref - tcp,
                    R,
                    self.desired_axis,
                    self.arm_speed_rad_s,
                    target_yaw=self.target_yaw,
                ),
                dtype=float,
            )
        need(dq.shape == (5,) and np.isfinite(dq).all(), 'invalid IK velocity')
        peak_dq = float(np.max(np.abs(dq)))
        if peak_dq > self.arm_speed_rad_s:
            dq = dq * (self.arm_speed_rad_s / peak_dq)

        delta_rad = dq * float(dt_s)
        max_step_rad = math.radians(self.max_substep_deg)
        peak = float(np.max(np.abs(delta_rad)))
        if peak > max_step_rad:
            delta_rad = delta_rad * (max_step_rad / peak)

        q_cmd_next_rad = q_cmd_rad + delta_rad
        margin_rad = math.radians(5.0)
        q_cmd_next_rad = np.clip(q_cmd_next_rad, fk.qlo + margin_rad, fk.qhi - margin_rad)
        out_deg = self.mapping.feedback_deg(q_cmd_next_rad)

        action: dict[str, float] = {}
        goal_fb = dict(fb)
        lead_deg = {}
        for n in ARM:
            clamped = float(np.clip(out_deg[n], fb[n] - self.max_lead_deg, fb[n] + self.max_lead_deg))
            self.q_cmd_deg[n] = clamped
            goal_fb[n] = clamped
            action[n + '.pos'] = clamped
            lead_deg[n] = clamped - float(fb[n])

        cur_jaw_fb = clamp_gripper_feedback(self.mapping, fb['gripper'])
        desired_jaw_fb = float(self.mapping.grip.nominal_sim_rad_to_feedback(float(desired_jaw_rad)))
        min_jaw_fb = float(self.mapping.grip.gap_mm_to_feedback(self.min_jaw_gap_mm))
        # When SAC commands a firm grasp close (gap <= 37.5 mm), drive down to min_jaw_gap_mm
        # so bare PLA jaws apply positive clamping torque onto the 40 mm cube.
        closing_hard = jaw_gap_m(float(desired_jaw_rad)) <= 0.0375
        if closing_hard:
            desired_jaw_fb = min(desired_jaw_fb, min_jaw_fb)
        # Stay ~1.2 mm shy of the hard mechanical open stop (75.4-76 mm) while staying
        # above physical_release_mm (~73.25 mm) so the gripper servo never stalls open.
        safe_open_mm = min(float(self.mapping.grip.max_mm), max(float(self.mapping.grip.release_mm) + 1.0, 74.2))
        max_jaw_fb = float(self.mapping.grip.gap_mm_to_feedback(safe_open_mm))
        desired_jaw_fb = float(np.clip(desired_jaw_fb, min_jaw_fb, max_jaw_fb))

        # Anti-overload clamping: once the jaw physically contacts the rigid 40 mm cube
        # (measured position stops decreasing while still commanding close), bound the
        # closing lead to `max_jaw_squeeze_pct` (~1.5% ~= 22 ticks -> PWM ~350 < 500
        # Max_Torque_Limit in LeRobot SO101Follower.configure), maintaining firm holding
        # force without tripping STS3215's 2 s Overload alarm (Status=32).
        if desired_jaw_fb < cur_jaw_fb - 0.1:
            if self._last_jaw_fb is not None and (self._last_jaw_fb - cur_jaw_fb) < 0.25:
                self._jaw_stall_substeps += 1
            else:
                self._jaw_stall_substeps = 0
        else:
            self._jaw_stall_substeps = 0
        self._last_jaw_fb = cur_jaw_fb

        close_limit = self.max_jaw_squeeze_pct if self._jaw_stall_substeps >= 2 else self.max_jaw_step_pct
        jaw_cmd_fb = float(np.clip(desired_jaw_fb, cur_jaw_fb - close_limit, cur_jaw_fb + self.max_jaw_step_pct))
        jaw_cmd_fb = float(np.clip(jaw_cmd_fb, min_jaw_fb, max_jaw_fb))
        goal_fb['gripper'] = jaw_cmd_fb
        action['gripper.pos'] = jaw_cmd_fb

        self.mapping.check_pose(goal_fb)
        q_cmd_final_rad = np.asarray(self.mapping.model_rad(goal_fb), dtype=float)
        jaw_cmd_rad = float(self.mapping.grip.feedback_to_nominal_sim_rad(jaw_cmd_fb))
        diag = dict(
            tcp_mm=(tcp * 1000.0).tolist(),
            ref_mm=(ref * 1000.0).tolist(),
            pos_err_mm=float(np.linalg.norm(ref - tcp) * 1000.0),
            yaw_err_deg=float(np.degrees(yaw_error_rad(R, self.target_yaw))),
            max_lead_deg=float(max(abs(v) for v in lead_deg.values())),
            lead_deg=lead_deg,
            jaw_cmd_fb=jaw_cmd_fb,
            jaw_cmd_gap_mm=float(self.mapping.grip.feedback_to_gap_mm(jaw_cmd_fb)),
        )
        return action, q_cmd_final_rad, jaw_cmd_rad, diag

    def step_joint_target(
        self,
        fk,
        fb: dict[str, float],
        target_deg: dict[str, float],
        *,
        open_gripper: bool = True,
        max_step_deg: float | None = None,
    ) -> tuple[dict[str, float], float, dict]:
        """Step smoothly in joint space toward a verified home/return pose."""
        check_runtime_pose(self.mapping, fk, fb)
        step_lim = float(self.max_substep_deg if max_step_deg is None else min(max_step_deg, self.max_substep_deg))
        action: dict[str, float] = {}
        goal_fb = dict(fb)
        lead_deg = {}
        max_err_deg = 0.0
        for n in ARM:
            err = float(target_deg[n]) - float(self.q_cmd_deg[n])
            nxt = float(self.q_cmd_deg[n]) + float(np.clip(err, -step_lim, step_lim))
            clamped = float(np.clip(nxt, fb[n] - self.max_lead_deg, fb[n] + self.max_lead_deg))
            self.q_cmd_deg[n] = clamped
            goal_fb[n] = clamped
            action[n + '.pos'] = clamped
            lead_deg[n] = clamped - float(fb[n])
            max_err_deg = max(max_err_deg, abs(float(target_deg[n]) - float(fb[n])))

        cur_jaw_fb = clamp_gripper_feedback(self.mapping, fb['gripper'])
        min_jaw_fb = float(self.mapping.grip.gap_mm_to_feedback(self.min_jaw_gap_mm))
        safe_open_mm = min(float(self.mapping.grip.max_mm), max(float(self.mapping.grip.release_mm) + 1.0, 74.2))
        max_jaw_fb = float(self.mapping.grip.gap_mm_to_feedback(safe_open_mm))
        desired_jaw_fb = max_jaw_fb if open_gripper else cur_jaw_fb
        jaw_cmd_fb = float(np.clip(desired_jaw_fb, cur_jaw_fb - self.max_jaw_step_pct, cur_jaw_fb + self.max_jaw_step_pct))
        jaw_cmd_fb = float(np.clip(jaw_cmd_fb, min_jaw_fb, max_jaw_fb))
        goal_fb['gripper'] = jaw_cmd_fb
        action['gripper.pos'] = jaw_cmd_fb

        self.mapping.check_pose(goal_fb)
        return action, max_err_deg, dict(
            max_err_deg=max_err_deg,
            max_lead_deg=float(max(abs(v) for v in lead_deg.values())),
            jaw_cmd_gap_mm=float(self.mapping.grip.feedback_to_gap_mm(jaw_cmd_fb)),
        )


def canonical_trained_home_xyz(fk, home_arm_rad) -> tuple[np.ndarray, np.ndarray]:
    """Compute nominal trained HOME TCP (m) and downward tool axis without mutating live FK.

    Uses the underlying unbiased MuJoCo model (`fk._fk` when `fk` is a `BiasedFK`) so that
    with `--tcp-bias-mm`, the physical gripper is guided to the exact trained Cartesian HOME
    (e.g. [236.7, +19.6, 170.0] mm) where ConsistentObsJointSolver reproduces `home_arm_rad`.
    """
    base = getattr(fk, '_fk', fk)
    q_home = np.asarray(home_arm_rad, dtype=float)
    need(q_home.shape == (5,) and np.isfinite(q_home).all(), 'invalid home_arm_rad')
    scratch = base.mj.MjData(base.model)
    scratch.qpos[base.arm_qpos_ids] = q_home
    base.mj.mj_forward(base.model, scratch)
    pos = np.clip(scratch.site_xpos[base.hand].copy(), LOW, HIGH)
    axis = scratch.site_xmat[base.hand].reshape(3, 3)[:, 2].copy()
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    return pos, axis


def build_return_path(
    home_xyz,
    release_xyz,
    control_dt: float = DEFAULT_CONTROL_DT,
    *,
    low=LOW,
    high=HIGH,
    retreat_m: float = 0.06,
    home_tol_m: float = 0.008,
    home_speed_m_s: float = 0.020,
    settle_samples: int = 3,
    return_timeout_s: float = 25.0,
) -> tuple[ReturnPath, ReturnSettings]:
    """Build the exact 3-leg Cartesian ReturnPath used in envs/soarm101_pickplace.py.

    Leg 0 ('retreat'): vertical lift to clearance Z = max(home_z, release_z + retreat_m).
    Leg 1 ('return_xy'): horizontal transit at clearance Z back above home XY.
    Leg 2 ('return_home'): vertical descent to home_xyz.
    """
    home = np.clip(np.asarray(home_xyz, dtype=float), low, high)
    rel = np.clip(np.asarray(release_xyz, dtype=float), low, np.asarray(high, dtype=float) - np.array([0.0, 0.0, 0.002]))
    avail_z = max(0.001, float(high[2]) - float(rel[2]) - 0.0005)
    eff_retreat = min(float(retreat_m), avail_z)
    settings = ReturnSettings(
        retreat_m=eff_retreat,
        retreat_speed_m_s=0.05,
        return_speed_m_s=0.05,
        max_reference_lead_m=0.008,
        home_tol_m=float(home_tol_m),
        home_speed_m_s=float(home_speed_m_s),
        settle_samples=int(settle_samples),
        return_timeout_s=float(return_timeout_s),
    )
    path = ReturnPath(home, rel, low, high, settings, float(control_dt))
    return path, settings


def fast_health_check(
    bus,
    mapping,
    bounds: tuple[int, int],
    temp_max_c: int,
    expected_torque: int = 1,
    *,
    voltage_recheck_delay_s: float = 0.015,
) -> dict:
    """Fast sync_read hardware safety check (~10 ms) with 15 ms 2-sample ADC confirmation on transient undervoltage.

    Hardware bounds (e.g. 40..54 dV) and Status == 0 remain strictly enforced; a single
    unfiltered <1 ms PWM switching ADC dip with Status == 0 is re-checked once after 15 ms
    to distinguish transient PWM ripple from real sustained undervoltage.
    """
    snapshot = {}
    for reg in ('Status', 'Present_Voltage', 'Present_Temperature', 'Torque_Enable', 'Operating_Mode', 'Present_Position'):
        data = bus.sync_read(reg, normalize=False, num_retry=2)
        need(set(data) == set(JOINTS), 'incomplete sync_read: ' + reg)
        snapshot[reg] = {n: int(data[n]) for n in JOINTS}

    # 1. Always enforce Status == 0 and overvoltage immediately (zero retry)
    low_joints = {}
    for n in JOINTS:
        v = snapshot['Present_Voltage'][n]
        t = snapshot['Present_Temperature'][n]
        p = snapshot['Present_Position'][n]
        need(
            snapshot['Status'][n] == 0,
            f'servo status nonzero: {n}={snapshot["Status"][n]} (V={v}, T={t}C, P={p})',
        )
        need(v <= bounds[1], f'voltage outside bounds: {n}={v} not in {bounds}')
        if v < bounds[0]:
            low_joints[n] = v

    # 2. If any joint dipped below bounds[0] with Status == 0, confirm once after 15 ms
    if low_joints:
        if voltage_recheck_delay_s > 0:
            time.sleep(float(voltage_recheck_delay_s))
        st2_raw = bus.sync_read('Status', normalize=False, num_retry=2)
        v2_raw = bus.sync_read('Present_Voltage', normalize=False, num_retry=2)
        need(set(st2_raw) == set(JOINTS) and set(v2_raw) == set(JOINTS), 'incomplete voltage recheck sync_read')
        recovered = {}
        for n in JOINTS:
            st2 = int(st2_raw[n])
            v2 = int(v2_raw[n])
            t = snapshot['Present_Temperature'][n]
            p = snapshot['Present_Position'][n]
            need(st2 == 0, f'servo status nonzero: {n}={st2} (V={v2}, T={t}C, P={p})')
            if not (bounds[0] <= v2 <= bounds[1]):
                first_note = f' (first={low_joints[n]})' if n in low_joints else ''
                raise RuntimeError(f'voltage outside bounds: {n}={v2}{first_note} not in {bounds}')
            if n in low_joints:
                recovered[n] = {'first': int(low_joints[n]), 'recheck': v2}
            snapshot['Present_Voltage'][n] = v2
        snapshot['voltage_transient_recovered'] = recovered

    for n in JOINTS:
        t = snapshot['Present_Temperature'][n]
        p = snapshot['Present_Position'][n]
        need(0 < t <= temp_max_c, f'temperature outside bounds: {n}={t}C > {temp_max_c}C')
        need(snapshot['Torque_Enable'][n] == expected_torque, f'unexpected torque state: {n}')
        need(snapshot['Operating_Mode'][n] == 0, f'unexpected operating mode: {n}')
        c = mapping.cfg['calibration'][n]
        need(c['range_min'] + 60 <= p <= c['range_max'] - 60, f'raw position margin: {n}={p}')
    return snapshot
