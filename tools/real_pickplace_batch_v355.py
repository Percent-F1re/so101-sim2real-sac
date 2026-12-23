"""V3.5.5 continuous multi-trial batch runner for real SO-101 DLS vs QP evaluation.

Designed for 5 groups x 20 trials per controller (100 trials each):
  - Only BEFORE Trial 1 does the operator manually position the arm at HOME (torque off)
    and complete the safe native connect + loaded-hold verification once.
  - After every trial, the arm automatically returns to the fixed initial HOME pose via
    simulation-aligned 3-leg ReturnPath and holds HOME safely with torque active.
  - Between trials, the operator only resets the 40 mm cube to the start region and
    presses Enter (optionally typing 'f' to mark physical failure or 'q' to finish early).
  - Incrementally saves per-trial events.jsonl/summary.json plus group trials.csv and
    group_summary.json after every single trial.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

from src.episode_feedback_v340 import update_milestones
from src.gripper_aperture_v323 import ApertureAdapter
from src.lerobot_qp_bridge import LeRobotQPBridge
from src.native_beta_v3130 import ARM, JOINTS, calibration, checkpoint, feedback, need
from src.native_pickplace_v32 import fixed_target, verify_geometry
from src.native_startup_v3133 import align_startup_goals
from src.real_hardware_bridge_v304 import Mapping
from src.real_pickplace_batch_v355 import (
    extract_trial_record,
    parse_trial_feedback,
    write_batch_outputs,
)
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
from src.real_vision_bridge_v311 import FK, HIGH, LOW, blue_center, intrinsics, load_actor, read, sha
from src.soarm101_dls import GRASP_YAW_RAD, yaw_error_rad
from src.table_plane_v326 import TablePlane
from tools.live_stereo_rerun_v311 import RerunPreview, StereoStream
from tools.real_continuous_shadow_v312 import dump
from tools.real_pickplace_v350 import (
    apply_arm_p_coefficient,
    approve,
    collect_static_reset,
    make_robot,
    project_fixed_uv,
    run_limits,
    sample_live_vision,
    verify_loaded_hold,
)
from tools.real_shadow_rerun_v3111 import camera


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
    p.add_argument('--out', required=True, help='Output directory for this batch group (must not exist yet)')
    p.add_argument('--group', default='', help='Group label (e.g. dls_g1, qp_g1); defaults to basename of --out')
    p.add_argument('--trials', type=int, default=20, help='Number of consecutive trials in this group (default 20)')
    p.add_argument('--cube-side-mm', type=float, default=40.0)
    p.add_argument('--fps', type=int, choices=(10, 15, 30), default=30)
    p.add_argument('--controller', choices=('dls', 'qp'), default='dls')
    p.add_argument('--vision-mode', choices=('hybrid', 'stereo'), default='hybrid')
    p.add_argument('--placement-mode', choices=('controlled', 'off'), default='controlled')
    p.add_argument('--wait-vision', type=float, default=30.0)
    p.add_argument('--web-port', type=int, default=9090)
    p.add_argument('--grpc-port', type=int, default=9876)
    p.add_argument('--preview-fps', type=int, default=8)
    p.add_argument('--control-dt', type=float, default=DEFAULT_CONTROL_DT)
    p.add_argument('--inner-ik-steps', type=int, default=DEFAULT_INNER_IK_STEPS)
    p.add_argument('--arm-speed', type=float, default=DEFAULT_ARM_SPEED_RAD_S)
    p.add_argument('--max-substep-deg', type=float, default=DEFAULT_MAX_SUBSTEP_DEG)
    p.add_argument('--max-lead-deg', type=float, default=DEFAULT_MAX_LEAD_DEG)
    p.add_argument('--max-jaw-step-pct', type=float, default=DEFAULT_MAX_JAW_STEP_PCT)
    p.add_argument('--min-jaw-gap-mm', type=float, default=DEFAULT_MIN_JAW_GAP_MM)
    p.add_argument('--max-jaw-squeeze-pct', type=float, default=DEFAULT_MAX_JAW_SQUEEZE_PCT)
    p.add_argument('--arm-p-coeff', type=int, default=DEFAULT_ARM_P_COEFF, help='STS3215 position P_Coefficient for the 5 ARM joints only (16..36; default 24; gripper stays 16)')
    p.add_argument('--max-ray-residual-mm', type=float, default=DEFAULT_MAX_RAY_RESIDUAL_MM)
    p.add_argument('--max-missing-vision', type=int, default=DEFAULT_MAX_MISSING_VISION)
    p.add_argument('--health-interval', type=int, default=DEFAULT_HEALTH_INTERVAL)
    p.add_argument('--cube-offset-mm', nargs=3, type=float, default=(0.0, 0.0, 0.0), metavar=('DX', 'DY', 'DZ'))
    p.add_argument('--tcp-bias-mm', nargs=3, type=float, default=(-20.0, -30.0, 18.0), metavar=('BX', 'BY', 'BZ'))
    p.add_argument('--table-plane', choices=('horizontal', 'calibrated'), default='horizontal')
    p.add_argument(
        '--home-mode',
        choices=('canonical', 'manual'),
        default='canonical',
        help='canonical (default): auto-position once to model trained HOME before Trial 1 and return there every trial; manual: use manual startup pose as HOME',
    )
    p.add_argument(
        '--target-xy-mm',
        nargs=2,
        type=float,
        default=None,
        metavar=('TX', 'TY'),
        help='Optional custom placement target XY in world mm (default: 238 50); for Target XY robustness tests',
    )
    p.add_argument(
        '--target-schedule-mm',
        default='',
        help='Optional semicolon-separated per-trial targets in mm (e.g. "228,50;248,50;238,60;228,58;248,58"); cycles across trials',
    )
    p.add_argument(
        '--action-delay-cycles',
        type=int,
        default=0,
        help='Optional FIFO policy-action delay in outer control cycles (0..4; default 0; matches src/robustness.py Latency profile)',
    )
    p.add_argument('--execute', action='store_true')
    return p


def parse_target_schedule_mm(target_xy_mm, target_schedule_mm: str) -> list[np.ndarray]:
    """Parse fixed or scheduled placement targets (metres) and validate workspace bounds."""
    sched_str = str(target_schedule_mm or '').strip()
    if target_xy_mm is not None and sched_str:
        raise ValueError('specify at most one of --target-xy-mm and --target-schedule-mm')
    targets: list[np.ndarray] = []
    if sched_str:
        for item in sched_str.split(';'):
            part = item.strip()
            if not part:
                continue
            coords = [c.strip() for c in part.split(',')]
            need(len(coords) == 2, f'invalid target schedule entry: {part!r} (expected X,Y in mm)')
            t_m = np.array([float(coords[0]) / 1000.0, float(coords[1]) / 1000.0], dtype=float)
            need(
                np.isfinite(t_m).all() and np.all(LOW[:2] <= t_m) and np.all(t_m <= HIGH[:2]),
                f'target {np.round(t_m * 1000.0, 1).tolist()} mm outside workspace',
            )
            targets.append(t_m)
        need(len(targets) > 0, 'empty --target-schedule-mm')
    elif target_xy_mm is not None:
        t_m = np.asarray(target_xy_mm, dtype=float) / 1000.0
        need(
            t_m.shape == (2,) and np.isfinite(t_m).all() and np.all(LOW[:2] <= t_m) and np.all(t_m <= HIGH[:2]),
            f'target {list(target_xy_mm)} mm outside workspace',
        )
        targets.append(t_m)
    else:
        targets.append(fixed_target())
    return targets


def read_goal_rows(bus) -> dict[str, dict[str, int]]:
    """Fast sync_read of Present_Position and Goal_Position for all joints."""
    pres = bus.sync_read('Present_Position', normalize=False, num_retry=2)
    goal = bus.sync_read('Goal_Position', normalize=False, num_retry=2)
    need(set(pres) == set(JOINTS) and set(goal) == set(JOINTS), 'incomplete sync_read for goal rows')
    return {n: {'Present_Position': int(pres[n]), 'Goal_Position': int(goal[n])} for n in JOINTS}


def health_stats(hsnap: dict) -> tuple[int, int]:
    """Return (max_temp_c, min_voltage_dv) from a fast_health_check snapshot."""
    max_t = max(int(v) for v in hsnap['Present_Temperature'].values())
    min_v = min(int(v) for v in hsnap['Present_Voltage'].values())
    return max_t, min_v


def open_gripper_in_place(robot, m, fk, integrator: CommandIntegrator, open_jaw_rad: float, dt_ik: float, max_steps: int = 18) -> int:
    """Smoothly open gripper to >= 65 mm while holding arm joints fixed at HOME."""
    writes = 0
    for _ in range(max_steps):
        fb = feedback(robot)
        check_runtime_pose(m, fk, fb)
        gap_mm = safe_feedback_gap_mm(m, fb['gripper'])
        if gap_mm >= 65.0:
            break
        t0 = time.monotonic()
        cmd, _, _ = integrator.step_joint_target(fk, fb, dict(integrator.q_cmd_deg), open_gripper=True, max_step_deg=0.5)
        sent = robot.send_action(cmd)
        need(
            set(sent) == set(cmd) and all(np.isfinite(sent[k]) and abs(sent[k] - cmd[k]) <= 1e-3 for k in cmd),
            'in-place gripper open action clipped or invalid',
        )
        writes += 1
        rem = dt_ik - (time.monotonic() - t0)
        if rem > 0.002:
            time.sleep(rem)
    return writes


def run_return_home(
    robot,
    m,
    fk,
    limits,
    integrator: CommandIntegrator,
    motion_est: MotionEstimator,
    home_xyz: np.ndarray,
    desired_jaw_rad: float,
    control_dt: float,
    inner_ik_steps: int,
    health_interval: int,
    last_t: float,
    qp,
    log,
    *,
    retreat_m: float = 0.06,
) -> tuple[bool, int, int, float, float, int | None, int | None]:
    """Run simulation-aligned 3-leg ReturnPath back to fixed home_xyz."""
    fb_r = feedback(robot)
    check_runtime_pose(m, fk, fb_r)
    path, rset = build_return_path(home_xyz, fk.position.copy(), control_dt, retreat_m=retreat_m)
    print(
        f'Returning to HOME {np.round(home_xyz*1000,1)} mm (legs: retreat -> return_xy -> return_home)...',
        flush=True,
    )
    log({
        'event': 'return_home_start',
        'mode': 'ReturnPath',
        'home_xyz_mm': (home_xyz * 1000.0).tolist(),
        'goals_mm': [(g * 1000.0).tolist() for g in path.goals],
    })
    dt_ik = control_dt / inner_ik_steps
    max_ret_cycles = int(rset.return_timeout_s / control_dt)
    ret_cycles = 0
    ik_writes = 0
    prev_phase = None
    max_temp = None
    min_volt = None

    for ret_cycles in range(1, max_ret_cycles + 1):
        if ret_cycles % health_interval == 0:
            hsnap = fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
            mt, mv = health_stats(hsnap)
            max_temp = mt if max_temp is None else max(max_temp, mt)
            min_volt = mv if min_volt is None else min(min_volt, mv)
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
        for sub in range(inner_ik_steps):
            sub_t0 = time.monotonic()
            fb_sub = fb_r if sub == 0 else feedback(robot)
            cmd, _, _, last_diag_r = integrator.step(fk, fb_sub, ref_r, desired_jaw_rad, dt_ik, qp)
            sent = robot.send_action(cmd)
            need(
                set(sent) == set(cmd) and all(np.isfinite(sent[k]) and abs(sent[k] - cmd[k]) <= 1e-3 for k in cmd),
                'return home action clipped or invalid',
            )
            ik_writes += 1
            rem = dt_ik - (time.monotonic() - sub_t0)
            if rem > 0.002:
                time.sleep(rem)
        dist_mm = float(np.linalg.norm(tcp_r - home_xyz) * 1000.0)
        if ret_cycles % 5 == 0 or ret_cycles == 1 or path.phase != prev_phase:
            prev_phase = path.phase
            print(
                f'[HOME {ret_cycles:3d}] {path.phase:11s} | TCP={np.round(tcp_r*1000,1)} -> '
                f'home={np.round(home_xyz*1000,1)} | dist={dist_mm:4.1f}mm lead={last_diag_r["max_lead_deg"]:4.2f}deg',
                flush=True,
            )

    time.sleep(0.25)
    hsnap = fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
    mt, mv = health_stats(hsnap)
    max_temp = mt if max_temp is None else max(max_temp, mt)
    min_volt = mv if min_volt is None else min(min_volt, mv)
    fb_end = feedback(robot)
    check_runtime_pose(m, fk, fb_end)
    final_dist_mm = float(np.linalg.norm(fk.position - home_xyz) * 1000.0)
    log({
        'event': 'return_home_complete',
        'mode': 'ReturnPath',
        'phase': path.phase,
        'cycles': ret_cycles,
        'final_dist_mm': final_dist_mm,
        'returned_home': bool(path.done),
    })
    print(f'Return HOME finished (phase={path.phase}, dist={final_dist_mm:.1f} mm, T_max={max_temp}C).', flush=True)
    return bool(path.done), ret_cycles, ik_writes, final_dist_mm, last_t, max_temp, min_volt


def acquire_ready_cube(
    robot,
    m,
    fk,
    stream,
    seq: int,
    estimate,
    verify_cube_geom,
    wait_vision: float,
    log,
    *,
    prompt_first: bool,
    trial_label: str,
    baseline_check: np.ndarray | None = None,
):
    """Acquire a verified static tabletop 40 mm cube; retry cleanly if cube is occluded or too close to target."""
    first_attempt = True
    while True:
        if prompt_first or not first_attempt:
            ans = input(f'[{trial_label}] 请将 40 mm 方块放到桌面初始区，手移开后按 Enter（输入 q 结束本组）: ').strip().lower()
            if ans in ('q', 'quit', 'stop'):
                return None
        first_attempt = False
        try:
            seq, t, fb, q, p, vel, source, area = collect_static_reset(
                robot, m, fk, stream, seq, estimate, wait_vision, log
            )
            if baseline_check is not None:
                verify_cube_geom(p, baseline=baseline_check)
            else:
                verify_cube_geom(p)
            return seq, t, fb, q, p, vel, source, area
        except RuntimeError as exc:
            print(f'[{trial_label}] 视觉/几何预检未通过（机械臂安全保持不动）: {exc}', flush=True)
            print('  -> 请检查方块未被手/机械臂遮挡、且与本轮目标保持 >= 45 mm 距离后重试。', flush=True)


def run(a):
    need(sys.stdin.isatty(), 'interactive terminal required')
    need(abs(a.cube_side_mm - 40.0) < 1e-6, 'V3.5.5 requires measured 40 mm cube')
    need(1 <= a.trials <= 100, 'trials must be in [1, 100]')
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
        and 16 <= a.arm_p_coeff <= 36
        and 0 <= a.action_delay_cycles <= 4,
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

    target_schedule = parse_target_schedule_mm(a.target_xy_mm, a.target_schedule_mm)
    target = target_schedule[0].copy()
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

    native_rel_limit = float(max(a.max_lead_deg + 1.5, a.max_jaw_step_pct + 1.5))
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=False)
    group_name = a.group.strip() or root.name
    group_meta = dict(
        schema='so101_v355_batch_group',
        group_name=group_name,
        args=vars(a),
        native_relative_limit=native_rel_limit,
        target_world_mm=(target * 1000.0).tolist(),
        target_schedule_mm=[(t_m * 1000.0).tolist() for t_m in target_schedule],
        action_delay_cycles=int(a.action_delay_cycles),
        hardware_limits=asdict(limits) if limits else None,
        gripper_aperture=m.grip.describe(),
        model_meta=meta,
        config_hashes={p: sha(p) for p in (a.config, m.cfg['gripper_config'], a.alignment, a.fixed_config, a.wrist_intrinsics)},
    )
    (root / 'metadata.json').write_text(dump(group_meta))

    robot = stream = qp = viewer = None
    cams = []
    seq = 0
    records = []
    startup_events_path = root / 'startup_events.jsonl'

    with startup_events_path.open('x') as sef:
        def startup_log(r):
            sef.write(dump(dict(r, monotonic_s=time.monotonic())) + '\n')
            sef.flush()

        try:
            print(
                f'V3.5.5 Batch Runner | group={group_name} | trials={a.trials} | '
                f'controller={a.controller} | vision={a.vision_mode} | placement={a.placement_mode}'
            )
            print('Only BEFORE Trial 1 do you manually place the arm at HOME. Fixed mechanical catch, hands clear, independent physical stop.')
            approve('READ-ONLY')
            robot = make_robot(m, native_rel_limit)
            robot.bus.connect()
            calibration(robot, m)
            for n in JOINTS:
                need(robot.bus.read('Torque_Enable', n, normalize=False, num_retry=2) == 0, 'all-off supported initial state required')
            initial = feedback(robot)
            check_runtime_pose(m, fk, initial, strict_workspace=True)
            need(abs(yaw_error_rad(fk.rotation, GRASP_YAW_RAD)) <= np.deg2rad(5.0), 'initial yaw differs from trained grasp orientation (>5 deg)')
            need(safe_feedback_gap_mm(m, initial['gripper']) >= 45.0, 'empty open gripper (>=45 mm) required')
            normal = fk.T_WP[:3, 2]
            need(normal[2] >= 0.998, 'physical table plane not aligned with policy world')
            cal_plane = TablePlane.from_calibration(fk.T_WP, fixed['table_z_m'])
            table = float(cal_plane.origin[2])
            need(abs(table - 0.10) <= 0.01, 'physical table height differs from training; verify geometry')
            plane = TablePlane.horizontal(table) if a.table_plane == 'horizontal' else cal_plane
            print(f'Table plane ({a.table_plane}):', dump(plane.describe()), 'tcp_bias_mm:', a.tcp_bias_mm, flush=True)
            startup_log(dict(event='table_plane', mode=a.table_plane, tcp_bias_mm=list(a.tcp_bias_mm), **plane.describe()))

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
                    retr, ok, t0, t2, fk, fixed, K1, D1, K2, D2, table,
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

            def verify_cube_geom(p_obs, *, target_override=None, **kw):
                p_check = np.asarray(p_obs, dtype=float).copy()
                if cube_offset_m[2] != 0.0:
                    p_check[2] -= cube_offset_m[2]
                tgt_check = target if target_override is None else np.asarray(target_override, dtype=float)
                verify_geometry(p_check, tgt_check, table, table_plane=plane, **kw)

            # One-time unpowered visual reset before connecting torque
            acq0 = acquire_ready_cube(
                robot, m, fk, stream, seq, estimate, verify_cube_geom, a.wait_vision, startup_log,
                prompt_first=True, trial_label='Startup / Trial 1',
            )
            need(acq0 is not None, 'cancelled before startup')
            seq, t, fb, q, p_unpowered, _, source0, base_area0 = acq0
            T_fixed_world, _ = fk.camera_transforms(fixed)
            fixed_cam_origin = T_fixed_world[:3, 3].copy()
            print(
                f'Visual reset OK | source={source0} | cube={np.round(p_unpowered*1000,1)} mm | '
                f'area={base_area0} px | TCP={np.round(fk.position*1000,1)} mm | target={np.round(target*1000,1)} mm',
                flush=True,
            )

            if not a.execute:
                print('Dry-run (no --execute) startup verification passed; add --execute to run batch trials.', flush=True)
                return

            approve('VERIFIED-NATIVE-CONNECT')
            torque = align_startup_goals(robot, m, limits.bounds, limits.temperature_max_c, initial, startup_log)
            checkpoint(robot, m, limits.bounds, limits.temperature_max_c, torque, startup_log, aligned=True)
            robot.bus.disconnect(disable_torque=False)
            robot.connect(calibrate=False)
            calibration(robot, m)
            apply_arm_p_coefficient(robot, a.arm_p_coeff, startup_log)
            checkpoint(robot, m, limits.bounds, limits.temperature_max_c, 1, startup_log, aligned=True)
            approve('SUPPORTED-HOLD-VERIFIED')
            end_hold = time.monotonic() + 3.0
            while time.monotonic() < end_hold:
                fb_h = feedback(robot)
                check_runtime_pose(m, fk, fb_h)
                need(
                    all(abs(fb_h[n] - initial[n]) <= 0.25 for n in ARM) and abs(fb_h['gripper'] - initial['gripper']) <= 0.50,
                    'hold drift',
                )
                time.sleep(0.1)
            supported_rows = checkpoint(robot, m, limits.bounds, limits.temperature_max_c, 1, startup_log, aligned=True)
            approve('EXECUTE-BATCH')
            loaded_rows = verify_loaded_hold(robot, m, fk, limits, supported_rows, startup_log)

            # Lock fixed HOME pose & trained downward axis for ALL trials in this group (no drift across 20 trials!)
            fb_home = feedback(robot)
            q_home_loaded = check_runtime_pose(m, fk, fb_home)
            startup_tcp = fk.position.copy()
            if 'home_arm_rad' in cfg:
                trained_home_xyz, desired_axis = canonical_trained_home_xyz(fk, cfg['home_arm_rad'])
            else:
                trained_home_xyz = startup_tcp.copy()
                desired_axis = fk.rotation[:, 2].copy()
            fk.update(q_home_loaded)

            if a.controller == 'qp':
                qp = LeRobotQPBridge(fk)
            dt_ik = a.control_dt / a.inner_ik_steps
            last_t = float(t)

            moved_to_canonical_home = False
            if a.home_mode == 'canonical':
                home_xyz = trained_home_xyz.copy()
                startup_dist_mm = float(np.linalg.norm(startup_tcp - home_xyz) * 1000.0)
                if startup_dist_mm > 8.0:
                    print(
                        f'Auto-positioning from manual startup TCP {np.round(startup_tcp*1000,1)} mm '
                        f'to trained canonical HOME {np.round(home_xyz*1000,1)} mm '
                        f'(dist={startup_dist_mm:.1f} mm)...',
                        flush=True,
                    )
                    startup_integrator = CommandIntegrator(
                        m,
                        goal_deg_from_registers(fb_home, loaded_rows, m.cfg['calibration']),
                        desired_axis,
                        arm_speed_rad_s=a.arm_speed,
                        max_substep_deg=a.max_substep_deg,
                        max_lead_deg=a.max_lead_deg,
                        max_jaw_step_pct=a.max_jaw_step_pct,
                        min_jaw_gap_mm=a.min_jaw_gap_mm,
                        max_jaw_squeeze_pct=a.max_jaw_squeeze_pct,
                        target_yaw=GRASP_YAW_RAD,
                    )
                    startup_motion = MotionEstimator(tau=0.08)
                    open_jaw_rad = float(m.grip.feedback_to_nominal_sim_rad(m.grip.gap_mm_to_feedback(74.2)))
                    transit_z = min(0.210, max(float(home_xyz[2]) + 0.025, float(startup_tcp[2]) + 0.015))
                    startup_retreat_m = max(0.005, transit_z - float(startup_tcp[2]))
                    ok_home, _, _, dist_after, last_t, _, _ = run_return_home(
                        robot, m, fk, limits, startup_integrator, startup_motion,
                        home_xyz, open_jaw_rad, a.control_dt, a.inner_ik_steps,
                        a.health_interval, last_t, qp, startup_log,
                        retreat_m=startup_retreat_m,
                    )
                    need(ok_home or dist_after <= 12.0, f'failed to reach canonical HOME (dist={dist_after:.1f} mm)')
                    moved_to_canonical_home = True
            else:
                home_xyz = startup_tcp.copy()

            group_meta['home_mode'] = a.home_mode
            group_meta['startup_tcp_mm'] = (startup_tcp * 1000.0).tolist()
            group_meta['home_world_mm'] = (home_xyz * 1000.0).tolist()
            (root / 'metadata.json').write_text(dump(group_meta))
            startup_log({
                'event': 'home_locked',
                'home_mode': a.home_mode,
                'startup_tcp_mm': (startup_tcp * 1000.0).tolist(),
                'home_xyz_mm': (home_xyz * 1000.0).tolist(),
                'moved_to_canonical_home': moved_to_canonical_home,
            })

            print(
                f'Batch armed and holding fixed HOME {np.round(home_xyz*1000,1)} mm ({a.home_mode}). '
                f'Running up to {a.trials} consecutive trials ({a.controller.upper()} / {a.vision_mode} / {a.placement_mode}).',
                flush=True,
            )

            for trial_idx in range(1, a.trials + 1):
                trial_target = target_schedule[(trial_idx - 1) % len(target_schedule)].copy()
                trial_dir = root / f'trial_{trial_idx:02d}'
                trial_dir.mkdir(parents=True, exist_ok=False)
                trial_label = f'{group_name} Trial {trial_idx}/{a.trials}'
                summary = dict(
                    schema='so101_v355_batch_trial',
                    group_name=group_name,
                    trial_index=trial_idx,
                    controller=a.controller,
                    vision_mode=a.vision_mode,
                    placement_mode=a.placement_mode,
                    action_delay_cycles=int(a.action_delay_cycles),
                    status='setup',
                    execute_requested=True,
                    policy_cycles=0,
                    return_cycles=0,
                    ik_writes=0,
                    visual_task_success=False,
                    physical_task_success_verified=False,
                    returned_home=False,
                    home_error_mm=None,
                    episode_duration_s=None,
                    max_temp_c=None,
                    min_voltage_dv=None,
                    qp_max_ms=None,
                    visual_milestones=dict(grasp_proxy=False, lift=False, transfer=False, release_proxy=False, place=False),
                    task_milestones=dict(grasp_started=False, lift=False, transfer=False, release_proxy=False, place=False),
                )

                with (trial_dir / 'events.jsonl').open('x') as ef:
                    def log(r):
                        update_milestones(summary, r)
                        ef.write(dump(dict(r, monotonic_s=time.monotonic())) + '\n')
                        ef.flush()

                    # Pre-trial hardware health check (never swallow hardware faults!)
                    hsnap0 = fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
                    mt0, mv0 = health_stats(hsnap0)
                    summary['max_temp_c'] = mt0
                    summary['min_voltage_dv'] = mv0
                    log({'event': 'fast_health', 'phase': 'pre_trial', 'snapshot': hsnap0})
                    if mt0 >= limits.temperature_max_c - 5:
                        print(f'[热预警] 当前最高舵机温度 {mt0}C（保护阈值 {limits.temperature_max_c}C），建议本轮后稍作散热。', flush=True)

                    # Ensure open gripper at HOME before visual reset
                    fb_pre = feedback(robot)
                    check_runtime_pose(m, fk, fb_pre)
                    reg_rows = loaded_rows if (trial_idx == 1 and not moved_to_canonical_home) else read_goal_rows(robot.bus)
                    initial_goal_deg = goal_deg_from_registers(fb_pre, reg_rows, m.cfg['calibration'])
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
                    if safe_feedback_gap_mm(m, fb_pre['gripper']) < 45.0:
                        summary['ik_writes'] += open_gripper_in_place(
                            robot, m, fk, integrator, float(m.grip.feedback_to_nominal_sim_rad(m.grip.gap_mm_to_feedback(74.2))), dt_ik
                        )
                        time.sleep(0.2)
                        reg_rows = read_goal_rows(robot.bus)
                        fb_pre = feedback(robot)
                        check_runtime_pose(m, fk, fb_pre)
                        integrator = CommandIntegrator(
                            m,
                            goal_deg_from_registers(fb_pre, reg_rows, m.cfg['calibration']),
                            desired_axis,
                            arm_speed_rad_s=a.arm_speed,
                            max_substep_deg=a.max_substep_deg,
                            max_lead_deg=a.max_lead_deg,
                            max_jaw_step_pct=a.max_jaw_step_pct,
                            min_jaw_gap_mm=a.min_jaw_gap_mm,
                            max_jaw_squeeze_pct=a.max_jaw_squeeze_pct,
                            target_yaw=GRASP_YAW_RAD,
                        )

                    # Acquire static cube on tabletop (Trial 1 already prompted before torque-on;
                    # Trials 2..N already prompted at end of Trial k-1, retryable if cube position invalid)
                    acq = acquire_ready_cube(
                        robot,
                        m,
                        fk,
                        stream,
                        seq,
                        estimate,
                        lambda p_obs, **kw: verify_cube_geom(p_obs, target_override=trial_target, **kw),
                        a.wait_vision,
                        log,
                        prompt_first=False,
                        trial_label=trial_label,
                        baseline_check=(p_unpowered - np.array([0.0, 0.0, cube_offset_m[2]]) if (trial_idx == 1 and not moved_to_canonical_home) else None),
                    )
                    if acq is None:
                        summary['status'] = 'cancelled_by_operator'
                        (trial_dir / 'summary.json').write_text(dump(summary))
                        print(f'Operator ended group before Trial {trial_idx}.', flush=True)
                        break
                    seq, t, fb, q, p, vel, source, loaded_area = acq
                    need(abs(yaw_error_rad(fk.rotation, GRASP_YAW_RAD)) <= np.deg2rad(8.0), 'loaded reset yaw differs from trained grasp orientation')

                    if trial_idx == 1 and not moved_to_canonical_home and base_area0 and loaded_area and loaded_area < 0.90 * base_area0:
                        p_init_cube = p_unpowered.copy()
                        baseline_area = int(base_area0)
                    else:
                        p_init_cube = p.copy()
                        baseline_area = int(
                            max(base_area0 or 0, loaded_area or 0)
                            if (trial_idx == 1 and not moved_to_canonical_home)
                            else (loaded_area or 0)
                        ) or None

                    roi_mid_world = np.array([(p_init_cube[0] + trial_target[0]) * 0.5, (p_init_cube[1] + trial_target[1]) * 0.5, p_init_cube[2]])
                    fixed_roi_uv = project_fixed_uv(T_fixed_world, K1, D1, roi_mid_world)
                    fixed_roi_radius_px = 135.0 if fixed_roi_uv is not None else None

                    summary['cube_start_source'] = source
                    summary['cube_start_world_mm'] = (p_init_cube * 1000.0).tolist()
                    summary['target_world_mm'] = (trial_target * 1000.0).tolist()
                    log(dict(event='visual_reset', cube_start_mm=p_init_cube * 1000.0, target_mm=trial_target * 1000.0, tcp_mm=fk.position * 1000.0, source=source, baseline_fixed_area_px=baseline_area))

                    if qp is not None:
                        qp.reset()
                    motion_est = MotionEstimator(tau=0.08)
                    init_jaw_rad = m.grip.feedback_to_nominal_sim_rad(clamp_gripper_feedback(m, fb['gripper']))
                    q_obs_init = obs_q_solver.solve(fk.position, fk.rotation, q_seed=q) if obs_q_solver is not None else q
                    task = ContinuousPickPlaceTask(
                        q_obs_init,
                        fk.position.copy(),
                        init_jaw_rad,
                        trial_target,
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

                    last_t = max(float(t), last_t + 1e-4)
                    ep_t0 = time.monotonic()
                    delay_queue = deque()
                    delay_tag = f' | delay={a.action_delay_cycles}cyc' if a.action_delay_cycles > 0 else ''
                    print(
                        f'\n=== [{trial_label}] START | {a.controller.upper()} | cube={np.round(p_init_cube*1000,1)} mm | '
                        f'target={np.round(trial_target*1000,1)} mm | TCP={np.round(fk.position*1000,1)} mm{delay_tag} | T_max={mt0}C ===',
                        flush=True,
                    )

                    while not task.ended and task.steps < max_steps:
                        cycle_t0 = time.monotonic()
                        if task.steps > 0 and (task.steps % a.health_interval == 0):
                            hsnap = fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
                            mt, mv = health_stats(hsnap)
                            summary['max_temp_c'] = max(summary['max_temp_c'], mt)
                            summary['min_voltage_dv'] = min(summary['min_voltage_dv'], mv)
                            log({'event': 'fast_health', 'cycle': task.steps + 1, 'snapshot': hsnap})

                        if task.steps > 0:
                            fb_now = feedback(robot)
                            gap_now = safe_feedback_gap_mm(m, fb_now['gripper']) / 1000.0
                            seq, t, fb, q, p, source, diag = sample_live_vision(
                                robot, m, fk, stream, seq, last_t, estimate,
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
                        vel = motion_est.update(last_t, q_obs, tcp)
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
                            stamp=last_t,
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
                        log(dict(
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
                        ))
                        if task.ended:
                            break

                        action_sac = actor.predict(obs, deterministic=True)[0]
                        if a.action_delay_cycles > 0:
                            delay_queue.append(np.asarray(action_sac, dtype=float).copy())
                            action_applied = (
                                delay_queue.popleft()
                                if len(delay_queue) > a.action_delay_cycles
                                else np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
                            )
                        else:
                            action_applied = action_sac
                        proposal = task.propose(action_applied)
                        summary['policy_cycles'] += 1
                        ref = np.asarray(proposal['reference_m'], dtype=float)
                        desired_jaw_rad = float(proposal['nominal_jaw_rad'])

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
                        log(dict(
                            event='policy_cycle',
                            cycle=task.steps,
                            action_sac=action_sac,
                            action_applied=action_applied,
                            proposal=proposal,
                            ik=last_ik_diag,
                            source=info['effective_source'],
                            missing_frames=info['missing_frames'],
                            history=info['history'],
                            contacts=info['contacts'],
                            cycle_ms=cycle_ms,
                        ))
                        p_ph = proposal.get('flags', {}).get('place_phase') or info.get('place_phase', 'idle')
                        place_tag = {'align': 'PLACE_XY', 'descend': 'PLACE_DN', 'settle': 'PLACE_ST', 'opening': 'PLACE_OP'}.get(p_ph)
                        phase = (
                            'PLACE' if tm['place']
                            else 'RETREAT' if info.get('retreat_active')
                            else place_tag if place_tag
                            else 'REL' if tm['release_proxy']
                            else 'XFER' if tm['transfer']
                            else 'LIFT' if tm['lift']
                            else 'GRASP' if task.grasp_started
                            else 'APPROACH'
                        )
                        line = (
                            f"[T{trial_idx:02d} {task.steps:3d}/{max_steps}] {phase:8s} | src={info['effective_source']:23s} | "
                            f"TCP={np.round(tcp*1000,1)} cube={np.round(p_est*1000,1)} | "
                            f"err={last_ik_diag['pos_err_mm']:4.1f}mm lead={last_ik_diag['max_lead_deg']:4.2f}deg "
                            f"yaw={last_ik_diag['yaw_err_deg']:+5.1f}deg gap={info['physical_gap_mm']:4.1f}mm | {cycle_ms:5.0f}ms"
                        )
                        print(line, flush=True)
                        viewer.recording.log('/status', viewer.rr.TextDocument(line))

                    # Post-episode health check & automatic return to fixed HOME pose
                    summary['episode_duration_s'] = round(time.monotonic() - ep_t0, 2)
                    summary['visual_task_success'] = bool(task.info and task.info.get('online_success'))
                    if summary['visual_task_success']:
                        summary['status'] = 'visual_pickplace_complete'
                    elif task.retreat_hold_cycles >= 30:
                        summary['status'] = 'post_release_outside_target'
                    else:
                        summary['status'] = 'episode_step_limit'
                    if qp is not None:
                        summary['qp_max_ms'] = round(float(qp.diagnostics().get('qp_max_ms', 0.0)), 3)

                    hsnap_post = fast_health_check(robot.bus, m, limits.bounds, limits.temperature_max_c, expected_torque=1)
                    mt_p, mv_p = health_stats(hsnap_post)
                    summary['max_temp_c'] = max(summary['max_temp_c'], mt_p)
                    summary['min_voltage_dv'] = min(summary['min_voltage_dv'], mv_p)

                    still_holding = bool(not summary['visual_task_success'] and task.grasp_started and not task.release_started)
                    ret_jaw = float(task.jaw) if still_holding else float(task.angles[2])
                    ret_done, ret_cycles, ret_writes, home_err_mm, last_t, mt_r, mv_r = run_return_home(
                        robot, m, fk, limits, integrator, motion_est, home_xyz, ret_jaw,
                        a.control_dt, a.inner_ik_steps, a.health_interval, last_t, qp, log,
                    )
                    summary['returned_home'] = ret_done
                    summary['return_cycles'] = ret_cycles
                    summary['ik_writes'] += ret_writes
                    summary['home_error_mm'] = round(home_err_mm, 2)
                    if mt_r is not None:
                        summary['max_temp_c'] = max(summary['max_temp_c'], mt_r)
                    if mv_r is not None:
                        summary['min_voltage_dv'] = min(summary['min_voltage_dv'], mv_r)

                    if still_holding:
                        print('  [提示] 本轮未完成放置且夹爪仍闭合，请托住/拿走方块后按 Enter 张开夹爪。', flush=True)
                        input('  拿走方块后按 Enter 张爪: ')
                        summary['ik_writes'] += open_gripper_in_place(robot, m, fk, integrator, float(task.angles[2]), dt_ik)
                        time.sleep(0.2)

                # Save trial summary & provisional batch outputs immediately
                (trial_dir / 'summary.json').write_text(dump(summary))
                rec = extract_trial_record(trial_idx, group_name, summary, trial_dir=str(trial_dir))
                records.append(rec)
                agg = write_batch_outputs(root, records, group_name=group_name, meta=group_meta)

                verdict = 'SUCCESS' if summary['visual_task_success'] else 'FAIL'
                print(
                    f"=== [{trial_label}] {verdict} | status={summary['status']} | "
                    f"place_err={rec['place_xy_error_mm']} mm | home_err={rec['home_error_mm']} mm | "
                    f"steps={summary['policy_cycles']}+{summary['return_cycles']} ({summary['episode_duration_s']}s) | "
                    f"T_max={summary['max_temp_c']}C | 累计={agg['human_success_count']}/{agg['total_trials']} "
                    f"({agg['human_success_rate']*100:.1f}%) ===",
                    flush=True,
                )

                # Between-trial operator confirmation & human physical verification
                if trial_idx < a.trials:
                    raw = input(
                        f'--> 请将 40 mm 方块放回初始区，手移开后按 Enter 自动开始第 {trial_idx + 1}/{a.trials} 次 '
                        f'(若刚才实际未成功请输入 f，结束本组请输入 q): '
                    )
                else:
                    raw = input(
                        f'--> 本组第 {trial_idx}/{a.trials} 次已完成！按 Enter 确认视觉判定并结束本组 '
                        f'(若最后一轮实际未成功请输入 f): '
                    )
                act_op, hum_ok, note = parse_trial_feedback(raw, summary['visual_task_success'])
                if hum_ok != rec['human_verified_success'] or note:
                    summary['physical_task_success_verified'] = bool(hum_ok)
                    summary['operator_note'] = note
                    (trial_dir / 'summary.json').write_text(dump(summary))
                    records[-1] = extract_trial_record(
                        trial_idx, group_name, summary, trial_dir=str(trial_dir),
                        human_verified_success=hum_ok, note=note,
                    )
                    agg = write_batch_outputs(root, records, group_name=group_name, meta=group_meta)
                else:
                    summary['physical_task_success_verified'] = bool(hum_ok)
                    (trial_dir / 'summary.json').write_text(dump(summary))
                if act_op == 'quit':
                    print(f'Operator ended group after Trial {trial_idx}.', flush=True)
                    break

            final_agg = write_batch_outputs(root, records, group_name=group_name, meta=group_meta)
            print('\n================ GROUP SUMMARY ================', flush=True)
            print(dump({k: v for k, v in final_agg.items() if k not in ('trials', 'meta')}), flush=True)
            print(f'Saved CSV : {root / "trials.csv"}', flush=True)
            print(f'Saved JSON: {root / "group_summary.json"}', flush=True)

        except BaseException as exc:
            startup_log(dict(event='batch_stopped', error=repr(exc), completed_trials=len(records)))
            if records:
                write_batch_outputs(root, records, group_name=group_name, meta=group_meta)
            raise
        finally:
            if robot and robot.bus.is_connected:
                try:
                    if a.execute and robot.is_connected:
                        robot.disconnect()
                    else:
                        robot.bus.disconnect(disable_torque=False)
                except BaseException:
                    pass
                if robot.bus.is_connected:
                    try:
                        robot.bus.disconnect(disable_torque=False)
                    except BaseException:
                        pass
            if qp:
                try:
                    qp.close()
                except BaseException:
                    pass
            if stream:
                try:
                    stream.close()
                except BaseException:
                    pass
            else:
                for c in cams:
                    try:
                        c.release()
                    except BaseException:
                        pass
            print(
                f'Batch dir: {root} (completed {len(records)}/{a.trials} trials)\n'
                'Support arm: last goal and torque remain active at HOME. For normal shutdown use python -u -m tools.disable_torque_v328.',
                flush=True,
            )


def _interrupt(signum, frame):
    raise KeyboardInterrupt('termination requested')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        run(parser().parse_args())
    except (Exception, KeyboardInterrupt) as exc:
        print('STOP:', exc, file=sys.stderr)
        sys.exit(1)
