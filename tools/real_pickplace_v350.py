"""V3.5.0 command-integrated two-rate full-episode native SO101 Pick-and-Place.

Default: read-only first proposal. Powered execution (`--execute`) runs a
continuous two-rate closed loop:
  - Outer SAC policy + RGB stereo/tabletop loop (~10 Hz, control_dt=0.10 s)
  - Inner DLS/QP command-integrated servo loop (~30 Hz, 3 substeps/cycle)

Key fixes over V3.4.1:
  - Integrates servo Goal_Position continuously (`q_cmd += dq * dt`) initialized
    from actual hardware Goal_Position registers with anti-windup lead bounding
    (default 6 deg), solving STS3215 stiction/gravity-droop lockup on all 5 axes.
  - Removes 1.5 s stop-and-wait settling, 84-read-per-step serial bottleneck,
    5-step stall abort, and the impossible <=8 deg rotation gate.
  - Uses fast sync_read periodic health checks (Status/Voltage/Temperature/Mode/
    Torque/Raw margin), motion-compatible velocity estimation, realistic 15 mm
    stereo ray residual, and VisionTracker occlusion bridging.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.metadata
import os
from pathlib import Path
import signal
import sys
import time

import cv2
import numpy as np

from src.continuous_shadow_v312 import History
from src.episode_feedback_v340 import update_milestones
from src.episode_feedback_v341 import log_residuals
from src.gripper_aperture_v323 import ApertureAdapter
from src.lerobot_qp_bridge import LeRobotQPBridge
from src.native_beta_v3130 import ARM, JOINTS, calibration, checkpoint, feedback, need
from src.native_limits_v3132 import DEFAULT_LIMITS_PATH, limits_for_run
from src.native_pickplace_v32 import fixed_target, verify_geometry
from src.native_startup_v3133 import align_startup_goals
from src.native_tracking_v328 import StableWindow
from src.real_hardware_bridge_v304 import Mapping
from src.real_pickplace_ctrl_v350 import (
    BiasedFK,
    CommandIntegrator,
    ConsistentObsJointSolver,
    ContinuousPickPlaceTask,
    DEFAULT_ARM_P_COEFF,
    DEFAULT_ARM_SPEED_RAD_S,
    DEFAULT_CONTROL_DT,
    DEFAULT_HEALTH_INTERVAL,
    DEFAULT_INNER_IK_STEPS,
    DEFAULT_MAX_JAW_SQUEEZE_PCT,
    DEFAULT_MAX_JAW_STEP_PCT,
    DEFAULT_MAX_LEAD_DEG,
    DEFAULT_MAX_MISSING_VISION,
    DEFAULT_MAX_RAY_RESIDUAL_MM,
    DEFAULT_MAX_SUBSTEP_DEG,
    DEFAULT_MIN_JAW_GAP_MM,
    MotionEstimator,
    REAL_BIASED_CUBE_TCP_LOCAL,
    build_return_path,
    canonical_trained_home_xyz,
    check_runtime_pose,
    clamp_gripper_feedback,
    fast_health_check,
    goal_deg_from_registers,
    localize_v350,
    safe_feedback_gap_mm,
)
from src.real_vision_bridge_v311 import FK, HIGH, blue_center, intrinsics, load_actor, read, sha
from src.soarm101_dls import GRASP_YAW_RAD, yaw_error_rad
from src.table_plane_v326 import TablePlane
from tools.live_stereo_rerun_v311 import RerunPreview, StereoStream
from tools.real_continuous_shadow_v312 import dump
from tools.real_shadow_rerun_v3111 import camera

LOADED_HOLD_MAX_DISP_TICKS = 25


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in [
        ('config', 'configs/real_hardware_v304.json'),
        ('alignment', 'configs/base_alignment_candidate_v310.json'),
        ('scene', 'envs/soarm101/scene_pickplace_real_alignment.xml'),
        ('fixed-config', 'configs/aruco_height_v3102.json'),
        ('wrist-intrinsics', 'configs/wrist_intrinsics_v309_candidate.json'),
        ('fixed-camera', '/dev/video0'),
        ('wrist-camera', '/dev/video2'),
    ]:
        p.add_argument('--' + k, default=v)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--cube-side-mm', type=float, default=40.0)
    p.add_argument('--fps', type=int, choices=(10, 15, 30), default=30)
    p.add_argument('--controller', choices=('dls', 'qp'), default='dls')
    p.add_argument('--wait-vision', type=float, default=15.0)
    p.add_argument('--web-port', type=int, default=9090)
    p.add_argument('--grpc-port', type=int, default=9876)
    p.add_argument('--preview-fps', type=int, default=8)
    # V3.5.0 continuous control parameters (proven defaults; drop-in compatible with V3.4.1 CLI)
    p.add_argument('--control-dt', type=float, default=DEFAULT_CONTROL_DT)
    p.add_argument('--inner-ik-steps', type=int, default=DEFAULT_INNER_IK_STEPS)
    p.add_argument('--arm-speed', type=float, default=DEFAULT_ARM_SPEED_RAD_S)
    p.add_argument('--max-substep-deg', type=float, default=DEFAULT_MAX_SUBSTEP_DEG)
    p.add_argument('--max-lead-deg', type=float, default=DEFAULT_MAX_LEAD_DEG)
    p.add_argument('--max-jaw-step-pct', type=float, default=DEFAULT_MAX_JAW_STEP_PCT)
    p.add_argument('--min-jaw-gap-mm', type=float, default=DEFAULT_MIN_JAW_GAP_MM, help='Calibrated closed jaw target (mm); default 32.0 mm gives firm squeeze on bare PLA jaws for 40 mm cube')
    p.add_argument('--max-jaw-squeeze-pct', type=float, default=DEFAULT_MAX_JAW_SQUEEZE_PCT, help='Max closing lead (%% feedback) once stalled on cube (default 1.0%% ~= 15 ticks, low current & no overload)')
    p.add_argument('--arm-p-coeff', type=int, default=DEFAULT_ARM_P_COEFF, help='STS3215 position P_Coefficient for the 5 ARM joints only (16..36; default 24; gripper stays 16 to prevent overload)')
    p.add_argument('--max-ray-residual-mm', type=float, default=DEFAULT_MAX_RAY_RESIDUAL_MM)
    p.add_argument('--max-missing-vision', type=int, default=DEFAULT_MAX_MISSING_VISION)
    p.add_argument('--health-interval', type=int, default=DEFAULT_HEALTH_INTERVAL)
    p.add_argument('--vision-mode', choices=('hybrid', 'stereo'), default='hybrid')
    p.add_argument(
        '--placement-mode',
        choices=('controlled', 'off'),
        default='controlled',
        help='controlled (default, matches src/controlled_placement_v263.py): intercept mid-air open to align/descend/settle/open gently; off: raw SAC release',
    )
    p.add_argument(
        '--cube-offset-mm',
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=('DX', 'DY', 'DZ'),
        help='Optional world-frame XYZ offset (mm) added to visual cube estimate to compensate systematic TCP/camera bias',
    )
    p.add_argument(
        '--tcp-bias-mm',
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=('BX', 'BY', 'BZ'),
        help='Actual physical fingertip minus nominal FK TCP in world mm (e.g. 0 -30 20 if gripper is 30mm in -Y and 20mm too high)',
    )
    p.add_argument(
        '--table-plane',
        choices=('horizontal', 'calibrated'),
        default='horizontal',
        help='Use horizontal Z=100mm table plane (default, removes 1.9deg hand-eye tilt bias) or raw calibrated tilted plane',
    )
    p.add_argument(
        '--home-mode',
        choices=('canonical', 'manual'),
        default='canonical',
        help='canonical (default): auto-position once to model trained HOME after loaded hold before starting SAC; manual: start from manual pose',
    )
    p.add_argument(
        '--no-return-home',
        action='store_true',
        help='Skip smooth return to initial HOME pose after verified placement',
    )
    p.add_argument('--execute', action='store_true')
    return p


def run_limits(execute: bool):
    return limits_for_run(execute, DEFAULT_LIMITS_PATH)


def approve(token: str):
    need(input('Type ' + token + ': ').strip() == token, 'cancelled')


def make_robot(m, max_relative_target: float):
    need(importlib.metadata.version('lerobot') == '0.7.1', 'requires recorded LeRobot 0.7.1 API')
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    return SO101Follower(
        SO101FollowerConfig(
            port=m.cfg['port'],
            id=m.cfg['robot_id'],
            use_degrees=True,
            max_relative_target=float(max_relative_target),
            disable_torque_on_disconnect=False,
            cameras={},
        )
    )


def apply_arm_p_coefficient(robot, arm_p_coeff: int, log) -> dict[str, int]:
    """Optionally raise STS3215 P_Coefficient on the 5 ARM joints while keeping gripper at 16.

    Must only be called right after robot.connect(calibrate=False) while the arm is
    physically supported (before SUPPORTED-HOLD-VERIFIED).
    """
    p_val = int(arm_p_coeff)
    need(16 <= p_val <= 36, f'arm-p-coeff must be in [16, 36], got {p_val}')
    if p_val != 16:
        with robot.bus.torque_disabled():
            for n in ARM:
                robot.bus.write('P_Coefficient', n, p_val)
    readback = {n: int(robot.bus.read('P_Coefficient', n, normalize=False, num_retry=2)) for n in JOINTS}
    for n in ARM:
        need(readback[n] == p_val, f'P_Coefficient readback mismatch on {n}: got {readback[n]}, expected {p_val}')
    need(readback['gripper'] == 16, f'gripper P_Coefficient must remain 16, got {readback["gripper"]}')
    log({'event': 'arm_p_coefficient', 'arm_p_coeff': p_val, 'readback': readback})
    if p_val != 16:
        print(f'Arm P_Coefficient applied (arm={p_val}, gripper=16): {readback}', flush=True)
    return readback


def collect_static_reset(robot, m, fk, stream, seq, estimate, wait, log):
    """Static 0.65 s visual acquisition used ONLY at startup/reset before motion."""
    deadline = time.monotonic() + wait
    baseline = feedback(robot)
    history = History()
    first = None
    previous = None
    last_reason = 'no fresh vision'
    previous_source = None
    areas = []
    while time.monotonic() < deadline:
        fb0 = feedback(robot)
        check_runtime_pose(m, fk, fb0)
        need(
            all(abs(fb0[n] - baseline[n]) <= 0.50 for n in ARM) and abs(fb0['gripper'] - baseline['gripper']) <= 0.50,
            'uncommanded drift during static reset observation',
        )
        try:
            seq, t0, t1, t2, ok, retr = stream.next_pair(
                seq, time.monotonic(), timeout=min(0.35, max(0.001, deadline - time.monotonic()))
            )
        except ValueError as exc:
            last_reason = str(exc)
            history.reset()
            first = None
            previous = None
            previous_source = None
            areas.clear()
            continue
        fb = feedback(robot)
        q = check_runtime_pose(m, fk, fb)
        try:
            if any(abs(fb[n] - fb0[n]) > 0.25 for n in ARM):
                raise ValueError('pose changed during reset frame')
            gap_m = safe_feedback_gap_mm(m, fb['gripper']) / 1000.0
            p, source, diag = estimate(retr, ok, t0, t2, allow_tabletop=(gap_m >= 0.045))
            if p is None:
                raise ValueError('reset vision missing: ' + str(diag.get('stereo', {}).get('reason', diag.get('reason'))))
            tcp = fk.position.copy()
            if source != previous_source:
                first = None
                previous = None
                areas.clear()
            previous_source = source
            vel = history.update(t2, q, tcp, p, source)
            if diag.get('areas_px') and diag['areas_px'][0] > 0:
                areas.append(int(diag['areas_px'][0]))
            log({'event': 'vision_reset_sample', 'source': source, 'cube_mm': p * 1000.0, 'tcp_mm': tcp * 1000.0, 'geometry': diag})
        except ValueError as exc:
            last_reason = str(exc)
            history.reset()
            first = None
            previous = None
            previous_source = None
            areas.clear()
            log({'event': 'vision_reset_reject', 'reason': last_reason})
            continue
        if vel is None:
            continue
        if first is None or (previous is not None and t2 - previous > 0.3):
            first = t2
        previous = t2
        if t2 - first >= 0.65:
            med_area = int(np.median(areas)) if areas else None
            return seq, t2, fb, q, p, vel, source, med_area
    raise RuntimeError('fresh visual acquisition expired: ' + last_reason)


def verify_loaded_hold(robot, m, fk, limits, supported_rows, log):
    """Wait for the loaded arm to stop settling under gravity and return final registers."""
    window = StableWindow(6, dict.fromkeys(JOINTS, 1))
    deadline = time.monotonic() + 3.5
    while time.monotonic() < deadline:
        rows = checkpoint(robot, m, limits.bounds, limits.temperature_max_c, 1, log, aligned=False)
        positions = {n: rows[n]['Present_Position'] for n in JOINTS}
        displacement = {n: positions[n] - supported_rows[n]['Present_Position'] for n in JOINTS}
        errors = {n: rows[n]['Present_Position'] - rows[n]['Goal_Position'] for n in ARM}
        log(dict(event='loaded_hold_sample', errors_ticks=errors, displacement_ticks=displacement, raw_positions=positions))
        for n in JOINTS:
            need(rows[n]['Goal_Position'] == supported_rows[n]['Goal_Position'], 'uncommanded goal changed during hold: ' + n)
            need(abs(displacement[n]) <= LOADED_HOLD_MAX_DISP_TICKS, f'loaded hold sagged too far: {n} ({displacement[n]:+d} ticks)')
        fb = feedback(robot)
        check_runtime_pose(m, fk, fb)
        if window.update(positions) and time.monotonic() <= deadline:
            log_residuals(rows, 'stable loaded hold', log)
            log(dict(event='loaded_hold_stable', feedback=fb, raw_positions=positions, errors_ticks=errors, tcp_mm=fk.position * 1000.0))
            print(f'Loaded hold stable (residuals ticks: {errors}); starting continuous SAC loop.', flush=True)
            return rows
        time.sleep(0.08)
    raise RuntimeError('loaded hold not stable; no SAC command sent')


def sample_live_vision(robot, m, fk, stream, seq, last_t, estimate, allow_tabletop: bool, *, fixed_roi_uv=None, fixed_roi_radius_px=None, timeout: float = 0.25):
    """Grab one fresh camera pair synchronized with live robot feedback (no dwell)."""
    not_before = max(float(last_t), time.monotonic() - 0.12)
    try:
        seq, t0, t1, t2, ok, retr = stream.next_pair(seq, not_before, timeout=timeout)
    except ValueError as exc:
        fb = feedback(robot)
        q = check_runtime_pose(m, fk, fb)
        return seq, max(time.monotonic(), float(last_t) + 1e-4), fb, q, None, 'missing', {'reason': str(exc)}
    fb = feedback(robot)
    q = check_runtime_pose(m, fk, fb)
    p, source, diag = estimate(
        retr,
        ok,
        t0,
        t2,
        allow_tabletop=allow_tabletop,
        fixed_roi_uv=fixed_roi_uv,
        fixed_roi_radius_px=fixed_roi_radius_px,
    )
    return seq, max(float(t2), float(last_t) + 1e-4), fb, q, p, source, diag


def project_fixed_uv(T_fixed, K1, D1, pw: np.ndarray):
    pc = T_fixed[:3, :3].T @ (np.asarray(pw, dtype=float) - T_fixed[:3, 3])
    if pc[2] <= 0.02:
        return None
    uv = cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), K1, D1)[0].reshape(2)
    return uv if np.isfinite(uv).all() else None


def run(a):
    need(sys.stdin.isatty(), 'interactive terminal required')
    need(abs(a.cube_side_mm - 40.0) < 1e-6, 'V3.5 requires measured 40 mm cube')
    need(
        os.path.realpath(a.fixed_camera) != os.path.realpath(a.wrist_camera)
        and 1.0 <= a.wait_vision <= 30.0
        and 1 <= a.preview_fps <= 30
        and 1 <= a.web_port <= 65535
        and 1 <= a.grpc_port <= 65535
        and a.web_port != a.grpc_port
        and 0.04 <= a.control_dt <= 0.25
        and 1 <= a.inner_ik_steps <= 10
        and 1 <= a.health_interval <= 50
        and 16 <= a.arm_p_coeff <= 36,
        'invalid runtime arguments',
    )
    limits = run_limits(a.execute)
    m = Mapping.load(a.config)
    align = read(a.alignment)
    fixed = read(a.fixed_config)
    wrist = read(a.wrist_intrinsics)
    need(
        align.get('hardware_motion_authorized') is False and fixed.get('hardware_motion_authorized') is False,
        'expected candidate calibration files',
    )
    h = Path('configs/wrist_handeye_candidate_v3091.json')
    digest = align.get('source_sha256', {}).get(h.name)
    if digest:
        need(h.is_file() and sha(h) == digest, 'wrist handeye hash mismatch')
    target = fixed_target()
    m.grip = ApertureAdapter(m.grip)
    print('Gripper aperture adaptation:', dump(m.grip.describe()), flush=True)
    K1, D1 = intrinsics(fixed)
    K2, D2 = intrinsics(wrist)
    tcp_bias_m = np.asarray(a.tcp_bias_mm, dtype=float) / 1000.0
    fk_raw = FK(a.scene, align)
    fk = BiasedFK(fk_raw, tcp_bias_m) if np.any(tcp_bias_m != 0.0) else fk_raw
    obs_q_solver = ConsistentObsJointSolver(fk_raw) if np.any(tcp_bias_m != 0.0) else None
    actor, meta = load_actor(a.model, align['scene_digest'])
    cfg = meta['config']
    need(cfg.get('guard') == 'align' and cfg.get('placement_mode', 'off') == 'off', 'unsupported policy guard/placement')
    max_steps = int(cfg.get('max_steps', 600))
    need(1 <= max_steps <= 10000, 'invalid model episode length')

    native_rel_limit = float(max(a.max_lead_deg + 1.5, a.max_jaw_step_pct + 1.5))
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=False)
    summary = dict(
        schema='so101_v354_continuous_command_integrated',
        vision_mode=a.vision_mode,
        placement_mode=a.placement_mode,
        status='setup',
        execute_requested=a.execute,
        policy_cycles=0,
        ik_writes=0,
        startup_goal_write_intents=0,
        startup_goal_write_returns=0,
        visual_task_success=False,
        physical_task_success_verified=False,
        returned_home=False,
        visual_milestones=dict(grasp_proxy=False, lift=False, transfer=False, release_proxy=False, place=False),
        task_milestones=dict(grasp_started=False, lift=False, transfer=False, release_proxy=False, place=False),
    )
    (root / 'metadata.json').write_text(
        dump(
            dict(
                schema='so101_v350_continuous_command_integrated',
                args=vars(a),
                native_relative_limit=native_rel_limit,
                target_world_mm=(target * 1000.0).tolist(),
                hardware_limits=asdict(limits) if limits else None,
                gripper_aperture=m.grip.describe(),
                model_meta=meta,
                config_hashes={p: sha(p) for p in (a.config, m.cfg['gripper_config'], a.alignment, a.fixed_config, a.wrist_intrinsics)},
            )
        )
    )

    robot = stream = qp = viewer = None
    cams = []
    seq = 0
    with (root / 'events.jsonl').open('x') as ef:
        def log(r):
            if r.get('event') in ('startup_goal_write_intent', 'startup_goal_write_return'):
                summary[r['event'] + 's'] += 1
            update_milestones(summary, r)
            ef.write(dump(dict(r, monotonic_s=time.monotonic())) + '\n')
            ef.flush()

        try:
            print('V3.5.0 command-integrated two-rate full episode. Fixed mechanical catch, hands clear, independent physical stop.')
            approve('READ-ONLY')
            robot = make_robot(m, native_rel_limit)
            robot.bus.connect()
            calibration(robot, m)
            for n in JOINTS:
                need(robot.bus.read('Torque_Enable', n, normalize=False, num_retry=2) == 0, 'all-off supported initial state required')
            initial = feedback(robot)
            q_init = check_runtime_pose(m, fk, initial, strict_workspace=True)
            need(abs(yaw_error_rad(fk.rotation, GRASP_YAW_RAD)) <= np.deg2rad(5.0), 'initial yaw differs from trained grasp orientation (>5 deg)')
            need(safe_feedback_gap_mm(m, initial['gripper']) >= 45.0, 'empty open gripper (>=45 mm) required')
            normal = fk.T_WP[:3, 2]
            need(normal[2] >= 0.998, 'physical table plane not aligned with policy world')
            cal_plane = TablePlane.from_calibration(fk.T_WP, fixed['table_z_m'])
            table = float(cal_plane.origin[2])
            need(abs(table - 0.10) <= 0.01, 'physical table height differs from training; verify geometry')
            plane = TablePlane.horizontal(table) if a.table_plane == 'horizontal' else cal_plane
            print(f'Table plane ({a.table_plane}):', dump(plane.describe()), 'tcp_bias_mm:', a.tcp_bias_mm, flush=True)
            log(dict(event='table_plane', mode=a.table_plane, tcp_bias_mm=list(a.tcp_bias_mm), **plane.describe(), target_local_table_z_mm=plane.z_at(target) * 1000.0))

            for dev in (a.fixed_camera, a.wrist_camera):
                cams.append(camera(dev, a.fps))
            viewer = RerunPreview(a.web_port, a.grpc_port, a.preview_fps, blue_center)
            stream = StereoStream(cams, viewer)
            stream.start()

            cube_offset_m = np.asarray(a.cube_offset_mm, dtype=float) / 1000.0
            need(cube_offset_m.shape == (3,) and np.isfinite(cube_offset_m).all() and np.max(np.abs(cube_offset_m)) <= 0.06, 'cube-offset-mm must be within +/-60 mm')
            task_plane = (
                TablePlane(plane.origin + np.array([0.0, 0.0, cube_offset_m[2]]), plane.normal)
                if cube_offset_m[2] != 0.0
                else plane
            )

            def estimate(retr, ok, t0, t2, *, allow_tabletop, fixed_roi_uv=None, fixed_roi_radius_px=None):
                p_est, src_est, diag_est = localize_v350(
                    retr,
                    ok,
                    t0,
                    t2,
                    fk,
                    fixed,
                    K1,
                    D1,
                    K2,
                    D2,
                    table,
                    allow_tabletop=allow_tabletop,
                    table_plane=plane,
                    max_ray_residual_mm=a.max_ray_residual_mm,
                    fixed_roi_uv=fixed_roi_uv,
                    fixed_roi_radius_px=fixed_roi_radius_px,
                    prefer_tabletop=(a.vision_mode == 'hybrid'),
                )
                if p_est is not None and np.any(cube_offset_m != 0.0):
                    p_est = p_est + cube_offset_m
                return p_est, src_est, diag_est

            def verify_cube_geom(p_obs, **kw):
                p_check = np.asarray(p_obs, dtype=float).copy()
                if cube_offset_m[2] != 0.0:
                    p_check[2] -= cube_offset_m[2]
                verify_geometry(p_check, target, table, table_plane=plane, **kw)

            need(input('Enter when supported and fixed camera sees the 40 mm cube resting on the table: ').strip() == '', 'cancelled')
            seq, t, fb, q, p, vel, source, base_area = collect_static_reset(robot, m, fk, stream, seq, estimate, a.wait_vision, log)
            verify_cube_geom(p)
            baseline = p.copy()
            T_fixed_world, _ = fk.camera_transforms(fixed)
            fixed_cam_origin = T_fixed_world[:3, 3].copy()
            # Workspace ROI in fixed camera: centered between cube start & target, radius 135 px
            # (covers the whole task tabletop while excluding background blue clutter like [471, 92])
            roi_mid_world = np.array([(baseline[0] + target[0]) * 0.5, (baseline[1] + target[1]) * 0.5, baseline[2]])
            fixed_roi_uv = project_fixed_uv(T_fixed_world, K1, D1, roi_mid_world)
            fixed_roi_radius_px = 135.0 if fixed_roi_uv is not None else None
            log(dict(event='visual_reset', cube_start_mm=baseline * 1000.0, target_mm=target * 1000.0, tcp_mm=fk.position * 1000.0, source=source, baseline_fixed_area_px=base_area))
            summary['cube_start_source'] = source
            summary['cube_start_world_mm'] = (baseline * 1000.0).tolist()
            summary['target_world_mm'] = (target * 1000.0).tolist()
            print(
                f'Visual reset OK | source={source} | cube={np.round(baseline*1000,1)} mm | '
                f'area={base_area} px | TCP={np.round(fk.position*1000,1)} mm | target={np.round(target*1000,1)} mm',
                flush=True,
            )

            loaded_rows = None
            if a.execute:
                approve('VERIFIED-NATIVE-CONNECT')
                torque = align_startup_goals(robot, m, limits.bounds, limits.temperature_max_c, initial, log)
                checkpoint(robot, m, limits.bounds, limits.temperature_max_c, torque, log, aligned=True)
                robot.bus.disconnect(disable_torque=False)
                robot.connect(calibrate=False)
                calibration(robot, m)
                apply_arm_p_coefficient(robot, a.arm_p_coeff, log)
                checkpoint(robot, m, limits.bounds, limits.temperature_max_c, 1, log, aligned=True)
                approve('SUPPORTED-HOLD-VERIFIED')
                end = time.monotonic() + 3.0
                while time.monotonic() < end:
                    fb_h = feedback(robot)
                    check_runtime_pose(m, fk, fb_h)
                    need(
                        all(abs(fb_h[n] - initial[n]) <= 0.25 for n in ARM) and abs(fb_h['gripper'] - initial['gripper']) <= 0.50,
                        'hold drift',
                    )
                    time.sleep(0.1)
                supported_rows = checkpoint(robot, m, limits.bounds, limits.temperature_max_c, 1, log, aligned=True)
                approve('EXECUTE-ONE-PICKPLACE')
                loaded_rows = verify_loaded_hold(robot, m, fk, limits, supported_rows, log)

            # Determine trained canonical HOME & downward tool axis without mutating live FK
            fb_pre = feedback(robot)
            q_pre = check_runtime_pose(m, fk, fb_pre)
            startup_tcp = fk.position.copy()
            if 'home_arm_rad' in cfg:
                trained_home_xyz, desired_axis = canonical_trained_home_xyz(fk, cfg['home_arm_rad'])
            else:
                trained_home_xyz = startup_tcp.copy()
                desired_axis = fk.rotation[:, 2].copy()
            fk.update(q_pre)

            if a.controller == 'qp':
                qp = LeRobotQPBridge(fk)
            dt_ik = a.control_dt / a.inner_ik_steps
            moved_to_canonical_home = False

            if a.execute and a.home_mode == 'canonical':
                home_xyz = trained_home_xyz.copy()
                startup_dist_mm = float(np.linalg.norm(startup_tcp - home_xyz) * 1000.0)
                if startup_dist_mm > 8.0:
                    print(
                        f'Auto-positioning from manual startup TCP {np.round(startup_tcp*1000,1)} mm '
                        f'to trained canonical HOME {np.round(home_xyz*1000,1)} mm (dist={startup_dist_mm:.1f} mm)...',
                        flush=True,
                    )
                    st_int = CommandIntegrator(
                        m,
                        goal_deg_from_registers(fb_pre, loaded_rows, m.cfg['calibration']),
                        desired_axis,
                        arm_speed_rad_s=a.arm_speed,
                        max_substep_deg=a.max_substep_deg,
                        max_lead_deg=a.max_lead_deg,
                        max_jaw_step_pct=a.max_jaw_step_pct,
                        min_jaw_gap_mm=a.min_jaw_gap_mm,
                        max_jaw_squeeze_pct=a.max_jaw_squeeze_pct,
                        target_yaw=GRASP_YAW_RAD,
                    )
                    st_motion = MotionEstimator(tau=0.08)
                    open_jaw_rad = float(m.grip.feedback_to_nominal_sim_rad(m.grip.gap_mm_to_feedback(74.2)))
                    transit_z = min(0.210, max(float(home_xyz[2]) + 0.025, float(startup_tcp[2]) + 0.015))
                    st_path, st_rset = build_return_path(
                        home_xyz, startup_tcp.copy(), a.control_dt,
                        retreat_m=max(0.005, transit_z - float(startup_tcp[2])),
                    )
                    log({'event': 'canonical_home_transit_start', 'startup_tcp_mm': (startup_tcp * 1000.0).tolist(), 'home_xyz_mm': (home_xyz * 1000.0).tolist()})
                    st_t = float(t)
                    for st_c in range(1, int(st_rset.return_timeout_s / a.control_dt) + 1):
                        if st_c % a.health_interval == 0:
                            hsnap = fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
                            log({'event': 'fast_health', 'phase': 'canonical_home', 'cycle': st_c, 'snapshot': hsnap})
                        fb_s = feedback(robot)
                        q_s = check_runtime_pose(m, fk, fb_s)
                        tcp_s = fk.position.copy()
                        st_t = max(time.monotonic(), st_t + 1e-4)
                        vel_s = st_motion.update(st_t, q_s, tcp_s)
                        ref_s = st_path.next(tcp_s, vel_s['tcp_velocity'])
                        if st_path.done or ref_s is None:
                            break
                        for sub in range(a.inner_ik_steps):
                            sub_t0 = time.monotonic()
                            fb_sub = fb_s if sub == 0 else feedback(robot)
                            cmd, _, _, _ = st_int.step(fk, fb_sub, ref_s, open_jaw_rad, dt_ik, qp)
                            sent = robot.send_action(cmd)
                            need(
                                set(sent) == set(cmd) and all(np.isfinite(sent[k]) and abs(sent[k] - cmd[k]) <= 1e-3 for k in cmd),
                                'canonical home transit action clipped or invalid',
                            )
                            summary['ik_writes'] += 1
                            rem = dt_ik - (time.monotonic() - sub_t0)
                            if rem > 0.002:
                                time.sleep(rem)
                    time.sleep(0.2)
                    fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
                    fb_after = feedback(robot)
                    check_runtime_pose(m, fk, fb_after)
                    dist_after = float(np.linalg.norm(fk.position - home_xyz) * 1000.0)
                    need(st_path.done or dist_after <= 12.0, f'failed to reach canonical HOME (dist={dist_after:.1f} mm)')
                    pres_r = robot.bus.sync_read('Present_Position', normalize=False, num_retry=2)
                    goal_r = robot.bus.sync_read('Goal_Position', normalize=False, num_retry=2)
                    loaded_rows = {n: {'Present_Position': int(pres_r[n]), 'Goal_Position': int(goal_r[n])} for n in JOINTS}
                    if qp is not None:
                        qp.reset()
                    moved_to_canonical_home = True
                    log({'event': 'canonical_home_transit_complete', 'final_dist_mm': dist_after, 'done': bool(st_path.done)})
                    print(f'Reached trained canonical HOME {np.round(fk.position*1000,1)} mm (dist={dist_after:.1f} mm).', flush=True)
            else:
                home_xyz = startup_tcp.copy()

            # Re-verify geometry on loaded pose
            seq, t, fb, q, p, vel, source, loaded_area = collect_static_reset(robot, m, fk, stream, seq, estimate, a.wait_vision, log)
            if moved_to_canonical_home:
                verify_cube_geom(p)
            else:
                verify_cube_geom(p, baseline=baseline - np.array([0.0, 0.0, cube_offset_m[2]]))
            need(abs(yaw_error_rad(fk.rotation, GRASP_YAW_RAD)) <= np.deg2rad(8.0), 'loaded reset yaw differs from trained grasp orientation')
            if not moved_to_canonical_home and base_area and loaded_area and loaded_area < 0.90 * base_area:
                print(
                    f'Loaded reset cube area dropped ({loaded_area} < {base_area} px; arm sag clipped view); '
                    f'retaining unclipped baseline cube {np.round(baseline*1000, 1)} mm.',
                    flush=True,
                )
                p_init_cube = baseline.copy()
                baseline_area = int(base_area)
            else:
                p_init_cube = p.copy()
                baseline_area = int(max(base_area or 0, loaded_area or 0) if not moved_to_canonical_home else (loaded_area or 0)) or None

            initial_goal_deg = (
                goal_deg_from_registers(fb, loaded_rows, m.cfg['calibration'])
                if loaded_rows is not None
                else {n: float(fb[n]) for n in ARM}
            )
            integrator = CommandIntegrator(
                m,
                initial_goal_deg,
                desired_axis,
                arm_speed_rad_s=a.arm_speed,
                max_substep_deg=a.max_substep_deg,
                max_lead_deg=a.max_lead_deg,
                max_jaw_step_pct=a.max_jaw_step_pct,
                min_jaw_gap_mm=a.min_jaw_gap_mm,
                max_jaw_squeeze_pct=a.max_jaw_squeeze_pct,
                target_yaw=GRASP_YAW_RAD,
            )
            init_jaw_rad = m.grip.feedback_to_nominal_sim_rad(clamp_gripper_feedback(m, fb['gripper']))
            q_obs_init = obs_q_solver.solve(fk.position, fk.rotation, q_seed=q) if obs_q_solver is not None else q
            task = ContinuousPickPlaceTask(
                q_obs_init,
                fk.position.copy(),
                init_jaw_rad,
                target,
                table_z=table + float(cube_offset_m[2]),
                cube_side_m=0.04,
                max_steps=max_steps,
                control_dt=a.control_dt,
                transfer_distance=float(cfg.get('transfer_distance_m', 0.05)),
                max_missing=a.max_missing_vision,
                aperture=m.grip,
                allow_tabletop=True,
                table_plane=task_plane,
                vision_mode=a.vision_mode,
                placement_mode=a.placement_mode,
                placement_cube_local=(REAL_BIASED_CUBE_TCP_LOCAL if np.any(tcp_bias_m != 0.0) else None),
                initial_cube_m=p_init_cube,
                baseline_fixed_area_px=baseline_area,
            )
            motion_est = MotionEstimator(tau=0.08)
            last_t = float(t)

            print(
                f'Episode loop started | mode={a.vision_mode} | placement={a.placement_mode} | controller={a.controller} | dt={a.control_dt:.2f}s x {a.inner_ik_steps} IK substeps | '
                f'speed={a.arm_speed:.2f} rad/s | max_step={a.max_substep_deg:.1f} deg | max_lead={a.max_lead_deg:.1f} deg',
                flush=True,
            )

            while not task.ended and task.steps < max_steps:
                cycle_t0 = time.monotonic()
                if a.execute and task.steps > 0 and (task.steps % a.health_interval == 0):
                    hsnap = fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
                    log({'event': 'fast_health', 'cycle': task.steps + 1, 'snapshot': hsnap})

                # Use reset measurement on step 0, live single-frame vision on subsequent steps
                if task.steps > 0:
                    fb_now = feedback(robot)
                    gap_now = safe_feedback_gap_mm(m, fb_now['gripper']) / 1000.0
                    seq, t, fb, q, p, source, diag = sample_live_vision(
                        robot,
                        m,
                        fk,
                        stream,
                        seq,
                        last_t,
                        estimate,
                        allow_tabletop=task.tabletop_allowed(gap_now),
                        fixed_roi_uv=fixed_roi_uv,
                        fixed_roi_radius_px=fixed_roi_radius_px,
                    )
                    last_t = float(t)
                else:
                    p = p_init_cube
                    diag = {'source': source, 'reset_frame': True, 'areas_px': [baseline_area or 0, 0]}

                tcp = fk.position.copy()
                q_obs = obs_q_solver.solve(tcp, fk.rotation, q_seed=q) if obs_q_solver is not None else q
                vel = motion_est.update(t, q_obs, tcp)
                gap_m = safe_feedback_gap_mm(m, fb['gripper']) / 1000.0
                fixed_area_px = diag['areas_px'][0] if diag.get('areas_px') else None
                obs, info = task.observe(
                    q=q_obs,
                    dq=vel['dq'],
                    tcp=tcp,
                    tcp_velocity=vel['tcp_velocity'],
                    rotation=fk.rotation,
                    gap_m=gap_m,
                    cube=p,
                    source=source,
                    stamp=t,
                    fixed_area_px=fixed_area_px,
                    fixed_cam_origin=fixed_cam_origin,
                )
                tm = summary['task_milestones']
                tm['grasp_started'] |= bool(task.grasp_started)
                tm['lift'] |= bool(task.tracker.lift)
                tm['transfer'] |= bool(task.tracker.transfer)
                tm['release_proxy'] |= bool(info['released'])
                tm['place'] |= bool(info['online_success'])
                p_est = np.asarray(info['position'], dtype=float)
                log(
                    dict(
                        event='task_observation',
                        cycle=task.steps + 1,
                        source=info['effective_source'],
                        missing_frames=info['missing_frames'],
                        cube_mm=p_est * 1000.0,
                        tcp_mm=tcp * 1000.0,
                        history=info['history'],
                        contacts=info['contacts'],
                        released=info['released'],
                        online_success=info['online_success'],
                        gap_mm=info['physical_gap_mm'],
                        height_above_table_mm=info['height_above_table_mm'],
                        obs_ik_err_mm=obs_q_solver.last_err_mm if obs_q_solver is not None else 0.0,
                        geometry=diag,
                    )
                )
                if task.ended:
                    break

                action_sac = actor.predict(obs, deterministic=True)[0]
                proposal = task.propose(action_sac)
                summary['policy_cycles'] += 1
                ref = np.asarray(proposal['reference_m'], dtype=float)
                desired_jaw_rad = float(proposal['nominal_jaw_rad'])

                if not a.execute:
                    cmd, q_cmd_rad, jaw_cmd_rad, ik_diag = integrator.step(fk, fb, ref, desired_jaw_rad, dt_ik, qp)
                    log(dict(event='read_only_proposal', action_sac=action_sac, proposal=proposal, command=cmd, ik=ik_diag))
                    print('Read-only first proposal:', dump(dict(action_sac=action_sac, proposal=proposal, command=cmd, ik=ik_diag)), flush=True)
                    summary['status'] = 'read_only_first_proposal'
                    break

                # Fast inner IK servo substeps (~30 Hz) to track `ref` smoothly across STS3215 stiction/droop
                last_q_cmd_rad = task.q_cmd.copy()
                last_jaw_rad = task.jaw
                last_ik_diag = None
                for sub in range(a.inner_ik_steps):
                    sub_t0 = time.monotonic()
                    fb_sub = fb if sub == 0 else feedback(robot)
                    cmd, last_q_cmd_rad, last_jaw_rad, last_ik_diag = integrator.step(
                        fk, fb_sub, ref, desired_jaw_rad, dt_ik, qp
                    )
                    sent = robot.send_action(cmd)
                    need(
                        set(sent) == set(cmd) and all(np.isfinite(sent[k]) and abs(sent[k] - cmd[k]) <= 1e-3 for k in cmd),
                        f'native action clipped or invalid: sent={sent}, cmd={cmd}',
                    )
                    summary['ik_writes'] += 1
                    rem = dt_ik - (time.monotonic() - sub_t0)
                    if rem > 0.002:
                        time.sleep(rem)

                task.commit_command(last_q_cmd_rad, last_jaw_rad)
                cycle_ms = (time.monotonic() - cycle_t0) * 1000.0
                row = dict(
                    event='policy_cycle',
                    cycle=task.steps,
                    action_sac=action_sac,
                    proposal=proposal,
                    ik=last_ik_diag,
                    source=info['effective_source'],
                    missing_frames=info['missing_frames'],
                    history=info['history'],
                    contacts=info['contacts'],
                    cycle_ms=cycle_ms,
                )
                log(row)
                ms = summary['task_milestones']
                p_ph = proposal.get('flags', {}).get('place_phase') or info.get('place_phase', 'idle')
                place_tag = {'align': 'PLACE_XY', 'descend': 'PLACE_DN', 'settle': 'PLACE_ST', 'opening': 'PLACE_OP'}.get(p_ph)
                phase = (
                    'PLACE'
                    if ms['place']
                    else 'RETREAT'
                    if info.get('retreat_active')
                    else place_tag
                    if place_tag
                    else 'REL'
                    if ms['release_proxy']
                    else 'XFER'
                    if ms['transfer']
                    else 'LIFT'
                    if ms['lift']
                    else 'GRASP'
                    if task.grasp_started
                    else 'APPROACH'
                )
                line = (
                    f"[{task.steps:3d}/{max_steps}] {phase:8s} | src={info['effective_source']:23s} | "
                    f"TCP={np.round(tcp*1000,1)} cube={np.round(p_est*1000,1)} | "
                    f"err={last_ik_diag['pos_err_mm']:4.1f}mm lead={last_ik_diag['max_lead_deg']:4.2f}deg "
                    f"yaw={last_ik_diag['yaw_err_deg']:+5.1f}deg gap={info['physical_gap_mm']:4.1f}mm | {cycle_ms:5.0f}ms"
                )
                print(line, flush=True)
                viewer.recording.log('/status', viewer.rr.TextDocument(line))

            if summary['status'] == 'setup':
                if a.execute:
                    fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
                summary['visual_task_success'] = bool(task.info and task.info.get('online_success'))
                summary['status'] = 'visual_pickplace_complete' if summary['visual_task_success'] else 'episode_step_limit'
                if a.execute and summary['visual_task_success'] and not a.no_return_home:
                    fb_r = feedback(robot)
                    check_runtime_pose(m, fk, fb_r)
                    path, rset = build_return_path(home_xyz, fk.position.copy(), a.control_dt)
                    print(
                        f'Placement confirmed; running simulation ReturnPath to HOME {np.round(home_xyz*1000,1)} mm '
                        f'(legs: retreat -> return_xy -> return_home)...',
                        flush=True,
                    )
                    log({'event': 'return_home_start', 'mode': 'ReturnPath', 'home_xyz_mm': (home_xyz * 1000.0).tolist(), 'goals_mm': [(g * 1000.0).tolist() for g in path.goals]})
                    max_ret_cycles = int(rset.return_timeout_s / a.control_dt)
                    ret_cycles = 0
                    prev_ret_phase = None
                    for ret_cycles in range(1, max_ret_cycles + 1):
                        cycle_t0 = time.monotonic()
                        if ret_cycles % a.health_interval == 0:
                            hsnap = fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
                            log({'event': 'fast_health', 'phase': 'return_home', 'cycle': ret_cycles, 'snapshot': hsnap})
                        fb_r = feedback(robot)
                        q_r = check_runtime_pose(m, fk, fb_r)
                        tcp_r = fk.position.copy()
                        t_now = max(time.monotonic(), last_t + 1e-4)
                        last_t = t_now
                        vel_r = motion_est.update(t_now, q_r, tcp_r)
                        ref_r = path.next(tcp_r, vel_r['tcp_velocity'])
                        if path.done or ref_r is None:
                            break
                        last_diag_r = None
                        for sub in range(a.inner_ik_steps):
                            sub_t0 = time.monotonic()
                            fb_sub = fb_r if sub == 0 else feedback(robot)
                            cmd, _, _, last_diag_r = integrator.step(
                                fk, fb_sub, ref_r, float(task.angles[2]), dt_ik, qp
                            )
                            sent = robot.send_action(cmd)
                            need(
                                set(sent) == set(cmd) and all(np.isfinite(sent[k]) and abs(sent[k] - cmd[k]) <= 1e-3 for k in cmd),
                                'return home action clipped or invalid',
                            )
                            summary['ik_writes'] += 1
                            rem = dt_ik - (time.monotonic() - sub_t0)
                            if rem > 0.002:
                                time.sleep(rem)
                        dist_home_mm = float(np.linalg.norm(tcp_r - home_xyz) * 1000.0)
                        if ret_cycles % 5 == 0 or ret_cycles == 1 or path.phase != prev_ret_phase:
                            prev_ret_phase = path.phase
                            print(
                                f'[HOME {ret_cycles:3d}] {path.phase:11s} | TCP={np.round(tcp_r*1000,1)} -> '
                                f'home={np.round(home_xyz*1000,1)} | dist={dist_home_mm:4.1f}mm lead={last_diag_r["max_lead_deg"]:4.2f}deg',
                                flush=True,
                            )
                    fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
                    final_dist_mm = float(np.linalg.norm(fk.position - home_xyz) * 1000.0)
                    summary['returned_home'] = bool(path.done)
                    log({'event': 'return_home_complete', 'mode': 'ReturnPath', 'phase': path.phase, 'cycles': ret_cycles, 'final_dist_mm': final_dist_mm, 'returned_home': summary['returned_home']})
                    print(f"Return HOME finished (phase={path.phase}, dist={final_dist_mm:.1f} mm).", flush=True)
                extra = f", stereo_milestones={summary['visual_milestones']}" if a.vision_mode == 'stereo' else ''
                print(
                    f"Episode finished: status={summary['status']}, "
                    f"task_milestones={summary['task_milestones']}{extra}",
                    flush=True,
                )

        except BaseException as exc:
            summary.update(status='stopped', error=repr(exc))
            log(dict(event='stopped', error=repr(exc)))
            raise
        finally:
            def cleanup(name, fn):
                try:
                    fn()
                except BaseException as exc:
                    summary.setdefault('cleanup_errors', []).append(dict(resource=name, error=repr(exc)))
                    log(dict(event='cleanup_error', resource=name, error=repr(exc)))

            if robot and robot.bus.is_connected:
                cleanup(
                    'serial',
                    lambda: robot.disconnect() if a.execute and robot.is_connected else robot.bus.disconnect(disable_torque=False),
                )
                if robot.bus.is_connected:
                    cleanup('serial_bus_fallback', lambda: robot.bus.disconnect(disable_torque=False))
            (root / 'summary.json').write_text(dump(summary))
            if qp:
                cleanup('qp', qp.close)
            if stream:
                cleanup('camera_stream', stream.close)
            else:
                for c in cams:
                    cleanup('camera', c.release)
            if viewer and (not stream or not stream.thread.is_alive()):
                disconnect = getattr(viewer.recording, 'disconnect', None)
                if callable(disconnect):
                    cleanup('rerun_recording', disconnect)
            if stream and stream.thread.is_alive():
                summary.setdefault('cleanup_errors', []).append(dict(resource='camera_stream', error='camera worker still blocked'))
            if summary.get('cleanup_errors') and summary['status'] != 'stopped':
                summary['status'] = 'cleanup_failed'
            (root / 'summary.json').write_text(dump(summary))
            print(
                'Saved:',
                root,
                summary,
                '\nSupport arm: last goal and torque may remain active. For normal shutdown use python -u -m tools.disable_torque_v328.',
                flush=True,
            )
            if summary['status'] == 'cleanup_failed':
                raise RuntimeError('resource cleanup failed; see summary.json')


def _interrupt(signum, frame):
    raise KeyboardInterrupt('termination requested')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        run(parser().parse_args())
    except (Exception, KeyboardInterrupt) as exc:
        print('STOP:', exc, file=sys.stderr)
        sys.exit(1)
