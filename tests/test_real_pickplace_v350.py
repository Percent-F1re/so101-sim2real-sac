"""Unit and MuJoCo closed-loop regression tests for V3.5.0 real pick-and-place."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from src.gripper_aperture_v323 import ApertureAdapter
from src.native_beta_v3130 import ARM, JOINTS
from src.real_hardware_bridge_v304 import Mapping
from src.real_pickplace_ctrl_v350 import (
    BiasedFK,
    CommandIntegrator,
    ConsistentObsJointSolver,
    ContinuousPickPlaceTask,
    ENCODER_DEG,
    MotionEstimator,
    REAL_BIASED_CUBE_TCP_LOCAL,
    blue_center_roi,
    build_return_path,
    canonical_trained_home_xyz,
    check_runtime_pose,
    clamp_gripper_feedback,
    fast_health_check,
    goal_deg_from_registers,
    localize_v350,
    point_to_segment_distance,
)
from src.real_vision_bridge_v311 import FK, LOW, HIGH, load_actor, read
from src.soarm101_dls import GRASP_YAW_RAD
from src.soarm101_native_geometry import angle_for_gap_m
from tools import real_pickplace_v350 as launch

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / 'configs/real_hardware_v304.json'
ALIGN_PATH = ROOT / 'configs/base_alignment_candidate_v310.json'
SCENE_PATH = ROOT / 'envs/soarm101/scene_pickplace_real_alignment.xml'
MODEL_PATH = ROOT / 'results/real_alignment_pickplace_state/best_model.zip'

REAL_INIT_FB = dict(
    zip(
        JOINTS,
        [
            0.0,
            -56.08791208791209,
            51.20879120879121,
            67.78021978021978,
            5.846153846153846,
            39.504473503097046,
        ],
    )
)


class RealPickPlaceV350UnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping = Mapping.load(CONFIG_PATH)
        cls.mapping.grip = ApertureAdapter(cls.mapping.grip)
        cls.align = read(ALIGN_PATH)
        cls.fk = FK(SCENE_PATH, cls.align)

    def test_goal_deg_from_registers_preserves_gravity_sag(self):
        # Exact V3.3.0 real snapshot: elbow_flex Present=2554, Goal=2545 (-9 ticks)
        rows = {
            n: {'Present_Position': p, 'Goal_Position': g}
            for n, (p, g) in zip(
                JOINTS,
                [(2110, 2111), (1442, 1442), (2554, 2545), (2769, 2769), (2114, 2114), (2621, 2621)],
            )
        }
        goals = goal_deg_from_registers(REAL_INIT_FB, rows, self.mapping.cfg['calibration'])
        self.assertAlmostEqual(goals['elbow_flex'] - REAL_INIT_FB['elbow_flex'], -9 * ENCODER_DEG, places=6)
        self.assertAlmostEqual(goals['shoulder_pan'] - REAL_INIT_FB['shoulder_pan'], +1 * ENCODER_DEG, places=6)

    def test_command_integrator_overcomes_stiction_and_bounds_lead(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        self.fk.update(q0)
        desired_axis = self.fk.rotation[:, 2].copy()
        ref = self.fk.position + np.array([-0.008, -0.008, -0.008])
        integrator = CommandIntegrator(
            self.mapping,
            {n: REAL_INIT_FB[n] for n in ARM},
            desired_axis,
            arm_speed_rad_s=0.45,
            max_substep_deg=2.0,
            max_lead_deg=6.0,
            max_jaw_step_pct=6.0,
        )
        # Keep fb frozen (simulating stiction before breakaway): q_cmd must accumulate up to max_lead_deg
        leads = []
        for _ in range(12):
            cmd, q_cmd_rad, jaw_rad, diag = integrator.step(
                self.fk, REAL_INIT_FB, ref, angle_for_gap_m(0.064), 0.033
            )
            leads.append(diag['max_lead_deg'])
            self.assertLessEqual(diag['max_lead_deg'], 6.0 + 1e-6)
            self.assertEqual(set(cmd), {n + '.pos' for n in JOINTS})
        # Lead must grow significantly above V3.4.1's 0.9 deg ceiling to break stiction on all axes
        self.assertGreater(leads[-1], 3.0)
        # Multi-axis accumulation (not only shoulder_pan)
        moved_axes = sum(abs(integrator.q_cmd_deg[n] - REAL_INIT_FB[n]) > 1.0 for n in ARM)
        self.assertGreaterEqual(moved_axes, 3)

    def test_command_integrator_respects_jaw_bounds(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        self.fk.update(q0)
        integrator = CommandIntegrator(self.mapping, {n: REAL_INIT_FB[n] for n in ARM}, self.fk.rotation[:, 2], min_jaw_gap_mm=30.0)
        fb = dict(REAL_INIT_FB, gripper=self.mapping.grip.gap_mm_to_feedback(32.0))
        cmd, _, _, diag = integrator.step(self.fk, fb, self.fk.position, angle_for_gap_m(0.036), 0.033)
        self.assertGreaterEqual(diag['jaw_cmd_gap_mm'], 30.0 - 1e-5)
        self.assertLessEqual(diag['jaw_cmd_gap_mm'], 30.5)
        # Custom floor (36 mm) is also respected
        integrator36 = CommandIntegrator(self.mapping, {n: REAL_INIT_FB[n] for n in ARM}, self.fk.rotation[:, 2], min_jaw_gap_mm=36.0)
        fb36 = dict(REAL_INIT_FB, gripper=self.mapping.grip.gap_mm_to_feedback(38.0))
        _, _, _, diag36 = integrator36.step(self.fk, fb36, self.fk.position, angle_for_gap_m(0.036), 0.033)
        self.assertGreaterEqual(diag36['jaw_cmd_gap_mm'], 36.0 - 1e-5)
        # Also stays below mechanical open endstop (~75.4-76 mm) while above release threshold (~73.25 mm)
        fb_open = dict(REAL_INIT_FB, gripper=self.mapping.grip.gap_mm_to_feedback(73.5))
        _, _, _, diag_open = integrator.step(self.fk, fb_open, self.fk.position, 1.74533, 0.033)
        self.assertGreater(diag_open['jaw_cmd_gap_mm'], self.mapping.grip.release_mm)
        self.assertLessEqual(diag_open['jaw_cmd_gap_mm'], 74.5)

    def test_command_integrator_anti_overload_squeeze_lead(self):
        # Reproduce Run 7 (run_20261218_081651): cube holds jaw at 35.8 mm (~23.26% fb) while
        # closing toward 30.0 mm. Once stalled for >=2 substeps, closing lead must cap at
        # max_jaw_squeeze_pct (1.5% ~= 22 ticks, safely below STS3215 31-tick Max_Torque_Limit=500).
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        self.fk.update(q0)
        integrator = CommandIntegrator(
            self.mapping,
            {n: REAL_INIT_FB[n] for n in ARM},
            self.fk.rotation[:, 2],
            min_jaw_gap_mm=30.0,
            max_jaw_squeeze_pct=1.5,
        )
        fb_cube = dict(REAL_INIT_FB, gripper=self.mapping.grip.gap_mm_to_feedback(35.8))
        # First 2 substeps detect stall; 3rd substep caps lead to 1.5%
        for _ in range(3):
            _, _, _, diag = integrator.step(self.fk, fb_cube, self.fk.position, angle_for_gap_m(0.036), 0.033)
        lead_pct = fb_cube['gripper'] - diag['jaw_cmd_fb']
        self.assertAlmostEqual(lead_pct, 1.5, places=4)
        # Opening must still step at full max_jaw_step_pct (not restricted by squeeze cap)
        _, _, _, diag_open = integrator.step(self.fk, fb_cube, self.fk.position, 1.74533, 0.033)
        self.assertGreater(diag_open['jaw_cmd_fb'] - fb_cube['gripper'], 4.0)

    def test_clearance_deadlock_recovery_lifts_after_three_blocked_cycles(self):
        # Exact deadlock pose from run_20261217_174658 cycle 47:
        # TCP=[246.8, -18.6, 149.1] mm, cube=[235.9, -2.2, 120.1] mm (Z < 152.1 & XY > 8 mm)
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        tcp = np.array([0.2468, -0.0186, 0.1491])
        cube = np.array([0.2359, -0.0022, 0.1201])
        task = ContinuousPickPlaceTask(
            q0, tcp, angle_for_gap_m(0.074), np.array([0.238, 0.050]),
            aperture=self.mapping.grip, vision_mode='hybrid', initial_cube_m=cube,
        )
        # 1st & 2nd blocked cycles should NOT prematurely kick arm up on brief jitter
        for k in range(2):
            task.observe(
                q=q0, dq=np.zeros(5), tcp=tcp, tcp_velocity=np.zeros(3),
                rotation=R_grasp, gap_m=0.074, cube=cube, source='fixed_tabletop', stamp=1.0 + 0.1 * k,
            )
            prop = task.propose([-0.5, 0.8, -0.5, 1.0])
            self.assertFalse(prop['flags'].get('clearance_lift_recovery', False))
            task.commit_command(q0, prop['nominal_jaw_rad'])
        # 3rd consecutive blocked cycle confirms true deadlock and lifts +3 mm
        task.observe(
            q=q0, dq=np.zeros(5), tcp=tcp, tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.074, cube=cube, source='fixed_tabletop', stamp=1.2,
        )
        prop3 = task.propose([-0.5, 0.8, -0.5, 1.0])
        self.assertTrue(prop3['flags'].get('clearance_lift_recovery'))
        self.assertGreater(prop3['reference_m'][2], tcp[2] + 0.002)

    def test_runtime_pose_allows_realistic_tilt_but_rejects_inverted_tool(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        check_runtime_pose(self.mapping, self.fk, REAL_INIT_FB)
        # Slight gripper end-stop overshoot within 2.5% should clamp safely
        fb_over = dict(REAL_INIT_FB, gripper=float(self.mapping.grip.measured.feedback[-1]) + 1.0)
        self.assertAlmostEqual(
            clamp_gripper_feedback(self.mapping, fb_over['gripper']),
            float(self.mapping.grip.measured.feedback[-1]),
        )
        # Huge gripper fault must still raise
        with self.assertRaises(RuntimeError):
            clamp_gripper_feedback(self.mapping, 95.0)
        # Fake an inverted tool rotation in a mock FK
        bad_fk = SimpleNamespace(position=np.array([0.24, 0.0, 0.16]), rotation=np.eye(3), update=lambda q: None)
        with self.assertRaisesRegex(RuntimeError, 'points down'):
            check_runtime_pose(self.mapping, bad_fk, REAL_INIT_FB)

    def test_motion_estimator_handles_fast_motion_smoothly(self):
        est = MotionEstimator(tau=0.08)
        v0 = est.update(1.0, np.zeros(5), np.array([0.24, 0.0, 0.18]))
        np.testing.assert_allclose(v0['dq'], 0.0)
        # 50 mm/s cube/TCP movement would have killed V3.1.2 History (>5 mm spread),
        # but MotionEstimator tracks it cleanly.
        for i in range(1, 10):
            v = est.update(1.0 + i * 0.1, np.full(5, i * 0.02), np.array([0.24, i * 0.006, 0.18]))
            self.assertTrue(np.isfinite(v['dq']).all() and np.isfinite(v['tcp_velocity']).all())
        self.assertGreater(v['tcp_velocity'][1], 0.04)

    def test_continuous_task_occlusion_bridge_and_stereo_close_wait(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        self.fk.update(q0)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        task = ContinuousPickPlaceTask(
            q0,
            np.array([0.238, 0.0, 0.120]),
            angle_for_gap_m(0.064),
            np.array([0.238, 0.050]),
            max_missing=3,
            aperture=self.mapping.grip,
            max_wait_stereo_close=2,
            vision_mode='stereo',
        )
        # 1. Fixed tabletop ready-to-close should hold jaw open & wait for stereo (not crash on frame 1)
        obs, info = task.observe(
            q=q0, dq=np.zeros(5), tcp=np.array([0.238, 0.0, 0.120]), tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.064, cube=np.array([0.238, 0.0, 0.120]), source='fixed_tabletop', stamp=1.0,
        )
        # obs46[14:19] matches measured q0 (simulation parity)
        np.testing.assert_allclose(obs[14:19], q0.astype(np.float32), atol=1e-6)
        prop = task.propose([0.0, 0.0, 0.0, -1.0])
        self.assertTrue(prop['flags'].get('waiting_for_stereo_to_close'))
        self.assertFalse(task.grasp_started)
        task.commit_command(q0, prop['nominal_jaw_rad'])

        # 2. Stereo arrives -> grasp authorized
        task.observe(
            q=q0, dq=np.zeros(5), tcp=np.array([0.238, 0.0, 0.120]), tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.064, cube=np.array([0.238, 0.0, 0.120]), source='stereo', stamp=1.1,
        )
        prop = task.propose([0.0, 0.0, 0.0, -1.0])
        self.assertTrue(prop['flags'].get('authorized_close'))
        self.assertTrue(task.grasp_started)
        task.commit_command(q0, prop['nominal_jaw_rad'])

        # 3. Brief 2-frame stereo occlusion bridges without crashing; >3 frames stops safely
        for i in range(1, 4):
            _, info = task.observe(
                q=q0, dq=np.zeros(5), tcp=np.array([0.238, 0.0, 0.130]), tcp_velocity=np.zeros(3),
                rotation=R_grasp, gap_m=0.040, cube=None, source='missing', stamp=1.1 + 0.1 * i,
            )
            self.assertEqual(info['missing_frames'], i)
        with self.assertRaisesRegex(RuntimeError, 'visual tracking lost'):
            task.observe(
                q=q0, dq=np.zeros(5), tcp=np.array([0.238, 0.0, 0.130]), tcp_velocity=np.zeros(3),
                rotation=R_grasp, gap_m=0.040, cube=None, source='missing', stamp=1.5,
            )

    def test_fast_health_check_accepts_healthy_and_rejects_faults(self):
        healthy = {
            'Status': dict.fromkeys(JOINTS, 0),
            'Present_Voltage': dict.fromkeys(JOINTS, 50),
            'Present_Temperature': dict.fromkeys(JOINTS, 32),
            'Torque_Enable': dict.fromkeys(JOINTS, 1),
            'Operating_Mode': dict.fromkeys(JOINTS, 0),
            'Present_Position': {n: 2100 for n in JOINTS},
        }
        # Adjust gripper within calibrated range [2047+60, 3500-60]
        healthy['Present_Position']['gripper'] = 2600
        bus = Mock()
        bus.sync_read.side_effect = lambda reg, **kw: healthy[reg]
        snap = fast_health_check(bus, self.mapping, (40, 54), 50, expected_torque=1)
        self.assertEqual(snap['Status']['elbow_flex'], 0)

        faulty = {k: dict(v) for k, v in healthy.items()}
        faulty['Status']['elbow_flex'] = 1
        bus.sync_read.side_effect = lambda reg, **kw: faulty[reg]
        with self.assertRaisesRegex(RuntimeError, 'status nonzero'):
            fast_health_check(bus, self.mapping, (40, 54), 50, expected_torque=1)

        # Transient 1-sample PWM ADC dip (gripper=37 -> 15ms later 52, Status=0) recovers and logs transparently
        v_calls = {'n': 0}
        def transient_read(reg, **kw):
            if reg == 'Present_Voltage':
                v_calls['n'] += 1
                d = dict(healthy['Present_Voltage'])
                if v_calls['n'] == 1:
                    d['gripper'] = 37
                else:
                    d['gripper'] = 52
                return d
            return healthy[reg]
        bus.sync_read.side_effect = transient_read
        snap_t = fast_health_check(bus, self.mapping, (40, 54), 50, expected_torque=1, voltage_recheck_delay_s=0.0)
        self.assertEqual(snap_t['Present_Voltage']['gripper'], 52)
        self.assertEqual(snap_t['voltage_transient_recovered']['gripper'], {'first': 37, 'recheck': 52})

        # Sustained undervoltage (gripper=37 on BOTH reads) MUST still abort immediately!
        low_sustained = {k: dict(v) for k, v in healthy.items()}
        low_sustained['Present_Voltage']['gripper'] = 37
        bus.sync_read.side_effect = lambda reg, **kw: low_sustained[reg]
        with self.assertRaisesRegex(RuntimeError, 'voltage outside bounds'):
            fast_health_check(bus, self.mapping, (40, 54), 50, expected_torque=1, voltage_recheck_delay_s=0.0)

        # Overvoltage (v=56) MUST still abort immediately without retry!
        high_v = {k: dict(v) for k, v in healthy.items()}
        high_v['Present_Voltage']['gripper'] = 56
        bus.sync_read.side_effect = lambda reg, **kw: high_v[reg]
        with self.assertRaisesRegex(RuntimeError, 'voltage outside bounds'):
            fast_health_check(bus, self.mapping, (40, 54), 50, expected_torque=1, voltage_recheck_delay_s=0.0)

    def test_cli_drop_in_compatible_with_v341(self):
        p = launch.parser()
        a = p.parse_args(
            [
                '--model', 'm.zip', '--out', 'run_01',
                '--fixed-camera', '/dev/video0', '--wrist-camera', '/dev/video2',
                '--fps', '30', '--cube-side-mm', '40', '--controller', 'dls',
                '--wait-vision', '30', '--preview-fps', '8', '--web-port', '9090', '--grpc-port', '9876',
            ]
        )
        self.assertFalse(a.execute)
        self.assertEqual(a.inner_ik_steps, 3)
        self.assertAlmostEqual(a.max_lead_deg, 7.5)
        self.assertEqual(a.vision_mode, 'hybrid')
        self.assertEqual(a.table_plane, 'horizontal')
        self.assertEqual(a.home_mode, 'canonical')
        self.assertEqual(tuple(a.tcp_bias_mm), (0.0, 0.0, 0.0))

    def test_biased_fk_shifts_position_and_preserves_jacobian(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        pos_raw, rot_raw = self.fk.update(q0)
        jp_raw = self.fk.jp.copy()
        bias = np.array([0.0, -0.030, 0.020])
        bfk = BiasedFK(self.fk, bias)
        pos_b, rot_b = bfk.update(q0)
        np.testing.assert_allclose(pos_b, pos_raw + bias, atol=1e-12)
        np.testing.assert_allclose(bfk.position, pos_raw + bias, atol=1e-12)
        np.testing.assert_allclose(rot_b, rot_raw, atol=1e-12)
        np.testing.assert_allclose(bfk.jp, jp_raw, atol=1e-12)

    def test_consistent_obs_joint_solver_matches_biased_tcp_without_mutating_fk(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        bias = np.array([0.0, -0.030, 0.018])
        bfk = BiasedFK(self.fk, bias)
        pos_b, rot_b = bfk.update(q0)
        qpos_before = self.fk.data.qpos.copy()

        solver = ConsistentObsJointSolver(self.fk)
        q_obs = solver.solve(pos_b, rot_b, q_seed=q0)
        # Live FK state must remain untouched by scratch solver
        np.testing.assert_allclose(self.fk.data.qpos, qpos_before, atol=1e-12)
        self.assertLess(solver.last_err_mm, 0.5)
        # Nominal FK evaluated at q_obs must match biased TCP position
        pos_check, _ = self.fk.update(q_obs)
        np.testing.assert_allclose(pos_check, pos_b, atol=1e-3)

    def test_pre_grasp_occlusion_accepts_clearer_larger_area_view(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        cam_origin = np.array([0.1327, -0.1227, 0.4646])
        clipped_cube = np.array([0.2331, -0.0030, 0.1201])
        true_cube = np.array([0.2370, -0.0008, 0.1201])
        task = ContinuousPickPlaceTask(
            q0,
            np.array([0.2288, -0.0192, 0.1720]),
            angle_for_gap_m(0.074),
            np.array([0.238, 0.050]),
            aperture=self.mapping.grip,
            vision_mode='hybrid',
            initial_cube_m=clipped_cube,
            baseline_fixed_area_px=1585,
        )
        # Once arm moves aside and full unclipped cube (2215 px) is visible, accept and update baseline
        obs, info = task.observe(
            q=q0, dq=np.zeros(5), tcp=np.array([0.260, -0.018, 0.178]), tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.074, cube=true_cube, source='fixed_tabletop',
            stamp=1.0, fixed_area_px=2215, fixed_cam_origin=cam_origin,
        )
        self.assertEqual(info['effective_source'], 'fixed_tabletop')
        np.testing.assert_allclose(obs[27:30], true_cube, atol=1e-5)
        self.assertEqual(task.baseline_fixed_area_px, 2215)

    def test_localize_tabletop_falls_back_from_biased_stereo_height(self):
        from unittest.mock import patch
        from src.table_plane_v326 import TablePlane
        plane = TablePlane.horizontal(0.1001)
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        retr = [(True, dummy), (True, dummy)]
        ok = [True, True]
        T1 = np.eye(4)
        T1[:3, 3] = [0.13, -0.12, 0.46]
        T2 = np.eye(4)
        mock_fk = SimpleNamespace(T_WP=np.eye(4), camera_transforms=lambda fixed: (T1, T2))
        fixed_cfg = {'table_z_m': 0.1001}
        K = np.eye(3)
        D = np.zeros(5)
        # Reproduce run_20261217_191610: biased stereo gives h=8.91 mm (<12 mm verify_geometry limit)
        # while fixed_tabletop gives exact h=20.0 mm.
        p_stereo_biased = np.array([0.2469, -0.0002, 0.10901])
        p_tabletop = np.array([0.2370, -0.0008, 0.1201])
        with (
            patch('src.real_pickplace_ctrl_v350.blue_center_roi', return_value=(np.array([300.0, 220.0]), 'ok', 2213)),
            patch('src.real_pickplace_ctrl_v350.ray', return_value=(np.array([0.13, -0.12, 0.46]), np.array([0.3, 0.3, -0.9]))),
            patch('src.real_pickplace_ctrl_v350.tabletop_ray', return_value=(p_tabletop, {'reason': 'ok'})),
            patch('src.real_pickplace_ctrl_v350.stereo', return_value=(p_stereo_biased, {'ray_residual_mm': 4.0, 'reason': 'ok'})),
        ):
            p1, src1, _ = localize_v350(retr, ok, 0.0, 0.01, mock_fk, fixed_cfg, K, D, K, D, 0.1001, allow_tabletop=True, table_plane=plane, prefer_tabletop=False)
            self.assertEqual(src1, 'fixed_tabletop')
            np.testing.assert_allclose(p1, p_tabletop)
            p2, src2, _ = localize_v350(retr, ok, 0.0, 0.01, mock_fk, fixed_cfg, K, D, K, D, 0.1001, allow_tabletop=True, table_plane=plane, prefer_tabletop=True)
            self.assertEqual(src2, 'fixed_tabletop')
            np.testing.assert_allclose(p2, p_tabletop)

    def test_hybrid_mode_ignores_noisy_stereo_spike_during_carry(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        cube0 = np.array([0.237, -0.001, 0.120])
        task = ContinuousPickPlaceTask(
            q0, np.array([0.242, -0.004, 0.121]), angle_for_gap_m(0.036), np.array([0.238, 0.050]),
            aperture=self.mapping.grip, vision_mode='hybrid', initial_cube_m=cube0, baseline_fixed_area_px=2200,
        )
        task.grasp_started = True
        # Noisy wrist stereo claiming cube is 14 mm ABOVE the closed gripper (Run 5 c=84)
        obs, info = task.observe(
            q=q0, dq=np.zeros(5), tcp=np.array([0.2423, -0.0036, 0.1503]), tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.040, cube=np.array([0.2356, -0.0092, 0.1640]),
            source='stereo', stamp=1.0,
        )
        self.assertEqual(info['effective_source'], 'hybrid_hand_tracking')
        # Cube Z must remain below TCP (not corrupted to 164 mm above TCP)
        self.assertLess(float(obs[29]), 0.150)

    def test_grasp_started_latches_closure_against_submm_jitter(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        cube0 = np.array([0.2363, 0.0001, 0.1201])
        # Mid-close jaw (55 mm, still >45 mm due to real servo rate limit), TCP jittered to xy=8.1 mm (Run 5 c=51)
        task = ContinuousPickPlaceTask(
            q0, np.array([0.2435, -0.0036, 0.1229]), angle_for_gap_m(0.055), np.array([0.238, 0.050]),
            aperture=self.mapping.grip, vision_mode='hybrid', initial_cube_m=cube0, baseline_fixed_area_px=2200,
        )
        task.grasp_started = True
        task.observe(
            q=q0, dq=np.zeros(5), tcp=np.array([0.2435, -0.0036, 0.1229]), tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.055, cube=cube0, source='fixed_tabletop', stamp=1.0,
        )
        prop = task.propose([0.5, -0.1, 0.2, -0.8])
        self.assertTrue(prop['flags'].get('authorized_close'))
        self.assertFalse(prop['flags'].get('blocked_close'))
        self.assertLess(prop['nominal_gap_mm'], 42.0)

    def test_step_joint_target_moves_smoothly_to_home(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        self.fk.update(q0)
        shifted = dict(REAL_INIT_FB)
        shifted['shoulder_pan'] = REAL_INIT_FB['shoulder_pan'] + 10.0
        integrator = CommandIntegrator(self.mapping, {n: shifted[n] for n in ARM}, self.fk.rotation[:, 2])
        target_home = {n: REAL_INIT_FB[n] for n in ARM}
        cmd, max_err, diag = integrator.step_joint_target(self.fk, shifted, target_home, open_gripper=True, max_step_deg=1.5)
        self.assertAlmostEqual(max_err, 10.0, places=5)
        self.assertAlmostEqual(cmd['shoulder_pan.pos'], shifted['shoulder_pan'] - 1.5, places=5)
        self.assertLessEqual(diag['max_lead_deg'], integrator.max_lead_deg + 1e-6)
        self.assertGreater(diag['jaw_cmd_gap_mm'], 40.0)

    def test_blue_center_roi_ignores_background_clutter(self):
        # Synthetic BGR frame with blue cube at (296, 222) and background blue clutter at (471, 92)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[205:240, 280:312] = (230, 40, 20)  # cube
        img[78:110, 455:487] = (230, 40, 20)   # background clutter (equal size -> would be ambiguous without ROI!)
        uv_no_roi, reason_no_roi, _ = blue_center_roi(img)
        self.assertIsNone(uv_no_roi)
        self.assertEqual(reason_no_roi, 'ambiguous_blue_blob')
        uv, reason, area = blue_center_roi(img, roi_uv=np.array([296.0, 222.0]), max_dist_px=120.0)
        self.assertEqual(reason, 'ok')
        self.assertGreater(area, 800)
        self.assertLess(float(np.linalg.norm(uv - np.array([296.0, 222.0]))), 5.0)

    def test_pre_grasp_occlusion_holds_tabletop_cube_instead_of_drifting(self):
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        cam_origin = np.array([0.1327, -0.1227, 0.4646])
        cube_true = np.array([0.2416, 0.0008, 0.1145])
        task = ContinuousPickPlaceTask(
            q0,
            np.array([0.268, 0.028, 0.177]),
            angle_for_gap_m(0.075),
            np.array([0.238, 0.050]),
            aperture=self.mapping.grip,
            vision_mode='hybrid',
            initial_cube_m=cube_true,
            baseline_fixed_area_px=1200,
        )
        # Arm enters fixed-camera ray (step 42 of real log) and partially eclipses blob -> shifted cube & dropped area
        obs, info = task.observe(
            q=q0, dq=np.zeros(5), tcp=np.array([0.231, -0.010, 0.155]), tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.075, cube=np.array([0.2357, -0.0098, 0.1145]), source='fixed_tabletop',
            stamp=1.0, fixed_area_px=600, fixed_cam_origin=cam_origin,
        )
        self.assertEqual(info['effective_source'], 'tabletop_occlusion_hold')
        np.testing.assert_allclose(obs[27:30], cube_true, atol=1e-5)

        # Arm completely eclipses fixed camera (step 45 of real log) -> still holds cube cleanly without crashing
        obs2, info2 = task.observe(
            q=q0, dq=np.zeros(5), tcp=np.array([0.231, -0.010, 0.153]), tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.075, cube=None, source='missing',
            stamp=1.1, fixed_area_px=0, fixed_cam_origin=cam_origin,
        )
        self.assertEqual(info2['effective_source'], 'tabletop_occlusion_hold')
        np.testing.assert_allclose(obs2[27:30], cube_true, atol=1e-5)

    def test_mujoco_full_pickplace_hybrid_no_stereo_with_fixed_eclipse(self):
        """Reproduce real-robot conditions: ZERO stereo + fixed-camera eclipse during descent + STS3215 droop."""
        if not MODEL_PATH.is_file() or not SCENE_PATH.is_file():
            self.skipTest('model or scene asset unavailable')
        import mujoco
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv
        from src.common import scene_digest

        digest = scene_digest(SCENE_PATH)
        actor, meta = load_actor(MODEL_PATH, digest)
        c = meta['config']
        q_start = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        cam_origin = np.array([0.1327, -0.1227, 0.4646])
        env = SOArm101PickPlaceEnv(
            task='pickplace',
            scene_path=SCENE_PATH,
            controller='dls',
            guard='align',
            observation_mode='state',
            termination_mode='physical',
            max_xyz_step_m=c['xyz_step_mm'] / 1000.0,
            joint_speed_rad_s=c['joint_speed'],
            max_episode_steps=c['max_steps'],
            random_xy_range_m=0.005,
            transfer_distance_m=0.05,
            target_direction='positive',
            retreat=False,
            home_arm=q_start,
        )
        try:
            env.reset(seed=71000, options={'target_y_sign': 1, 'xy_offset': [0.0036, 0.001]})
            q0 = env.data.qpos[env.arm_qpos_ids].copy()
            self.fk.update(q0)
            sag_deg = np.array([0.0, 0.6, 1.2, 0.4, 0.0])
            stiction_deg = np.full(5, 0.65)
            fb0 = dict(self.mapping.feedback_deg(q0))
            fb0['gripper'] = self.mapping.grip.nominal_sim_rad_to_feedback(
                float(np.clip(env.data.qpos[env.gripper_qpos_id], -0.174533, 1.74533))
            )
            init_goal_deg = {n: fb0[n] - sag_deg[i] for i, n in enumerate(ARM)}
            integrator = CommandIntegrator(self.mapping, init_goal_deg, self.fk.rotation[:, 2].copy())
            cube_init = env.data.xpos[env.cube].copy()
            task = ContinuousPickPlaceTask(
                q0,
                self.fk.position.copy(),
                self.mapping.grip.feedback_to_nominal_sim_rad(fb0['gripper']),
                env.target_xy.copy(),
                table_z=0.10,
                cube_side_m=0.04,
                max_steps=400,
                control_dt=0.10,
                aperture=self.mapping.grip,
                allow_tabletop=True,
                vision_mode='hybrid',
                initial_cube_m=cube_init,
                baseline_fixed_area_px=1200,
            )
            motion_est = MotionEstimator(tau=0.08)
            dt_ctrl = 0.10
            inner_steps = 3
            dt_ik = dt_ctrl / inner_steps
            substeps = max(1, int(round(dt_ik / env.dt)))

            def read_fb():
                q_m = env.data.qpos[env.arm_qpos_ids].copy()
                d = dict(self.mapping.feedback_deg(q_m))
                d['gripper'] = self.mapping.grip.nominal_sim_rad_to_feedback(
                    float(np.clip(env.data.qpos[env.gripper_qpos_id], -0.174533, 1.74533))
                )
                return d

            for step in range(1, 350):
                fb = read_fb()
                q_m = check_runtime_pose(self.mapping, self.fk, fb)
                tcp = self.fk.position.copy()
                vel = motion_est.update(step * dt_ctrl, q_m, tcp)
                gap_m = self.mapping.grip.feedback_to_gap_mm(fb['gripper']) / 1000.0
                true_cube = env.data.xpos[env.cube].copy()
                # NEVER provide stereo; eclipse fixed camera whenever TCP is near the ray!
                eclipsed = point_to_segment_distance(tcp, cam_origin, true_cube) < 0.035
                if eclipsed:
                    cube, src, area = None, 'missing', 0
                elif abs(true_cube[2] - 0.12) <= 0.008 and task.tabletop_allowed(gap_m):
                    cube, src, area = np.array([true_cube[0], true_cube[1], 0.12]), 'fixed_tabletop', 1200
                else:
                    cube, src, area = None, 'missing', 0
                obs, info = task.observe(
                    q=q_m,
                    dq=vel['dq'],
                    tcp=tcp,
                    tcp_velocity=vel['tcp_velocity'],
                    rotation=self.fk.rotation,
                    gap_m=gap_m,
                    cube=cube,
                    source=src,
                    stamp=step * dt_ctrl,
                    fixed_area_px=area,
                    fixed_cam_origin=cam_origin,
                )
                if task.ended:
                    break
                act = actor.predict(obs, deterministic=True)[0]
                prop = task.propose(act)
                ref = np.asarray(prop['reference_m'], dtype=float)
                jaw_des = float(prop['nominal_jaw_rad'])
                for _ in range(inner_steps):
                    fb_s = read_fb()
                    cmd, q_cmd_rad, jaw_cmd_rad, _ = integrator.step(self.fk, fb_s, ref, jaw_des, dt_ik)
                    eff_deg = {}
                    for i, n in enumerate(ARM):
                        eff_target = cmd[n + '.pos'] + sag_deg[i]
                        err = eff_target - fb_s[n]
                        eff_deg[n] = (
                            eff_target - math.copysign(stiction_deg[i], err)
                            if abs(err) > stiction_deg[i]
                            else fb_s[n]
                        )
                    eff_deg['gripper'] = cmd['gripper.pos']
                    env.data.ctrl[env.actuator_ids[:5]] = self.mapping.model_rad(eff_deg)
                    env.data.ctrl[env.actuator_ids[5]] = jaw_cmd_rad
                    for _ in range(substeps):
                        mujoco.mj_step(env.model, env.data)
                    mujoco.mj_forward(env.model, env.data)
                task.commit_command(q_cmd_rad, jaw_cmd_rad)

            ps = env._physical_state()
            self.assertTrue(task.ended, f'did not finish: lift={task.tracker.lift}, transfer={task.tracker.transfer}')
            self.assertTrue(task.info['online_success'])
            self.assertLess(ps['cube_xy_error_m'], 0.020, f'cube not physically placed at target: {ps}')
            self.assertGreater(ps['table_contact'], 0)
        finally:
            env.close()

    def test_mujoco_full_pickplace_with_sts3215_stiction_sag_and_occlusion(self):
        if not MODEL_PATH.is_file() or not SCENE_PATH.is_file():
            self.skipTest('model or scene asset unavailable')
        import mujoco
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv
        from src.common import scene_digest

        digest = scene_digest(SCENE_PATH)
        actor, meta = load_actor(MODEL_PATH, digest)
        c = meta['config']
        q_start = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        env = SOArm101PickPlaceEnv(
            task='pickplace',
            scene_path=SCENE_PATH,
            controller='dls',
            guard='align',
            observation_mode='state',
            termination_mode='physical',
            max_xyz_step_m=c['xyz_step_mm'] / 1000.0,
            joint_speed_rad_s=c['joint_speed'],
            max_episode_steps=c['max_steps'],
            random_xy_range_m=0.005,
            transfer_distance_m=0.05,
            target_direction='positive',
            retreat=False,
            home_arm=q_start,
        )
        try:
            env.reset(seed=71000, options={'target_y_sign': 1, 'xy_offset': [0.0036, 0.001]})
            q0 = env.data.qpos[env.arm_qpos_ids].copy()
            self.fk.update(q0)
            sag_deg = np.array([0.0, 0.6, 1.2, 0.4, 0.0])
            stiction_deg = np.full(5, 0.65)
            fb0 = dict(self.mapping.feedback_deg(q0))
            fb0['gripper'] = self.mapping.grip.nominal_sim_rad_to_feedback(
                float(np.clip(env.data.qpos[env.gripper_qpos_id], -0.174533, 1.74533))
            )
            init_goal_deg = {n: fb0[n] - sag_deg[i] for i, n in enumerate(ARM)}
            integrator = CommandIntegrator(self.mapping, init_goal_deg, self.fk.rotation[:, 2].copy())
            task = ContinuousPickPlaceTask(
                q0,
                self.fk.position.copy(),
                self.mapping.grip.feedback_to_nominal_sim_rad(fb0['gripper']),
                env.target_xy.copy(),
                table_z=0.10,
                cube_side_m=0.04,
                max_steps=400,
                control_dt=0.10,
                aperture=self.mapping.grip,
                allow_tabletop=True,
            )
            motion_est = MotionEstimator(tau=0.08)
            dt_ctrl = 0.10
            inner_steps = 3
            dt_ik = dt_ctrl / inner_steps
            substeps = max(1, int(round(dt_ik / env.dt)))

            def read_fb():
                q_m = env.data.qpos[env.arm_qpos_ids].copy()
                d = dict(self.mapping.feedback_deg(q_m))
                d['gripper'] = self.mapping.grip.nominal_sim_rad_to_feedback(
                    float(np.clip(env.data.qpos[env.gripper_qpos_id], -0.174533, 1.74533))
                )
                return d

            for step in range(1, 350):
                fb = read_fb()
                q_m = check_runtime_pose(self.mapping, self.fk, fb)
                tcp = self.fk.position.copy()
                vel = motion_est.update(step * dt_ctrl, q_m, tcp)
                gap_m = self.mapping.grip.feedback_to_gap_mm(fb['gripper']) / 1000.0
                # Inject a 2-frame stereo occlusion during lift (steps 72-73) to test bridging
                if step in (72, 73):
                    cube, src = None, 'missing'
                else:
                    cube, src = env.data.xpos[env.cube].copy(), 'stereo'
                obs, info = task.observe(
                    q=q_m,
                    dq=vel['dq'],
                    tcp=tcp,
                    tcp_velocity=vel['tcp_velocity'],
                    rotation=self.fk.rotation,
                    gap_m=gap_m,
                    cube=cube,
                    source=src,
                    stamp=step * dt_ctrl,
                )
                if task.ended:
                    break
                act = actor.predict(obs, deterministic=True)[0]
                prop = task.propose(act)
                ref = np.asarray(prop['reference_m'], dtype=float)
                jaw_des = float(prop['nominal_jaw_rad'])
                for _ in range(inner_steps):
                    fb_s = read_fb()
                    cmd, q_cmd_rad, jaw_cmd_rad, _ = integrator.step(self.fk, fb_s, ref, jaw_des, dt_ik)
                    # Simulate STS3215 stiction + gravity droop
                    eff_deg = {}
                    for i, n in enumerate(ARM):
                        eff_target = cmd[n + '.pos'] + sag_deg[i]
                        err = eff_target - fb_s[n]
                        eff_deg[n] = (
                            eff_target - math.copysign(stiction_deg[i], err)
                            if abs(err) > stiction_deg[i]
                            else fb_s[n]
                        )
                    eff_deg['gripper'] = cmd['gripper.pos']
                    env.data.ctrl[env.actuator_ids[:5]] = self.mapping.model_rad(eff_deg)
                    env.data.ctrl[env.actuator_ids[5]] = jaw_cmd_rad
                    for _ in range(substeps):
                        mujoco.mj_step(env.model, env.data)
                    mujoco.mj_forward(env.model, env.data)
                task.commit_command(q_cmd_rad, jaw_cmd_rad)

            self.assertTrue(task.ended, f'did not finish: lift={task.tracker.lift}, transfer={task.tracker.transfer}')
            self.assertTrue(task.info['online_success'])
            self.assertTrue(task.tracker.lift)
            self.assertTrue(task.tracker.transfer)
        finally:
            env.close()

    def test_mujoco_full_pickplace_with_tcp_bias_and_consistent_obs_q(self):
        """Verify --tcp-bias-mm=(0,-30,18) completes full pick-and-place via ConsistentObsJointSolver."""
        if not MODEL_PATH.is_file() or not SCENE_PATH.is_file():
            self.skipTest('model or scene asset unavailable')
        import mujoco
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv
        from src.common import scene_digest

        digest = scene_digest(SCENE_PATH)
        actor, meta = load_actor(MODEL_PATH, digest)
        c = meta['config']
        q_home = np.asarray(c['home_arm_rad'], dtype=float)
        bias_m = np.array([-0.020, -0.030, 0.018])
        self.fk.update(q_home)
        desired_axis = self.fk.rotation[:, 2].copy()
        obs_solver = ConsistentObsJointSolver(self.fk)
        real_q_sim_solver = ConsistentObsJointSolver(self.fk)

        env = SOArm101PickPlaceEnv(
            task='pickplace',
            scene_path=SCENE_PATH,
            controller='dls',
            guard='align',
            observation_mode='state',
            termination_mode='physical',
            max_xyz_step_m=c['xyz_step_mm'] / 1000.0,
            joint_speed_rad_s=c['joint_speed'],
            max_episode_steps=400,
            random_xy_range_m=0.005,
            transfer_distance_m=0.05,
            target_direction='positive',
            retreat=False,
            home_arm=q_home,
        )
        try:
            env.reset(seed=71000, options={'target_y_sign': 1})
            q0_sim = env.data.qpos[env.arm_qpos_ids].copy()
            self.fk.update(q0_sim)
            tcp0 = self.fk.position.copy()
            R0 = self.fk.rotation.copy()
            # Simulate real robot whose encoder q_real satisfies FK_nom(q_real) = tcp_actual - bias_m
            q0_real = real_q_sim_solver.solve(tcp0 - bias_m, R0, q_seed=q0_sim)
            q0_obs = obs_solver.solve(tcp0, R0, q_seed=q0_real)

            sag_deg = np.array([0.0, 0.6, 1.2, 0.4, 0.0])
            stiction_deg = np.full(5, 0.65)
            fb0 = dict(self.mapping.feedback_deg(q0_sim))
            fb0['gripper'] = self.mapping.grip.nominal_sim_rad_to_feedback(
                float(np.clip(env.data.qpos[env.gripper_qpos_id], -0.174533, 1.74533))
            )
            init_goal_deg = {n: fb0[n] - sag_deg[i] for i, n in enumerate(ARM)}
            integrator = CommandIntegrator(self.mapping, init_goal_deg, desired_axis)
            task = ContinuousPickPlaceTask(
                q0_obs,
                tcp0,
                self.mapping.grip.feedback_to_nominal_sim_rad(fb0['gripper']),
                env.target_xy.copy(),
                table_z=0.10,
                cube_side_m=0.04,
                max_steps=400,
                control_dt=0.10,
                aperture=self.mapping.grip,
                allow_tabletop=True,
                vision_mode='hybrid',
                initial_cube_m=env.data.xpos[env.cube].copy(),
                baseline_fixed_area_px=2000,
            )
            motion_est = MotionEstimator(tau=0.08)
            dt_ctrl = 0.10
            inner_steps = 3
            dt_ik = dt_ctrl / inner_steps
            substeps = max(1, int(round(dt_ik / env.dt)))

            def read_fb():
                q_m = env.data.qpos[env.arm_qpos_ids].copy()
                d = dict(self.mapping.feedback_deg(q_m))
                d['gripper'] = self.mapping.grip.nominal_sim_rad_to_feedback(
                    float(np.clip(env.data.qpos[env.gripper_qpos_id], -0.174533, 1.74533))
                )
                return d

            open_tcp_z = None
            for step in range(1, 300):
                fb = read_fb()
                q_sim = check_runtime_pose(self.mapping, self.fk, fb)
                tcp = self.fk.position.copy()
                R = self.fk.rotation.copy()
                q_real = real_q_sim_solver.solve(tcp - bias_m, R, q_seed=q_sim)
                q_obs = obs_solver.solve(tcp, R, q_seed=q_real)
                self.assertLess(obs_solver.last_err_mm, 1.5)
                vel = motion_est.update(step * dt_ctrl, q_obs, tcp)
                gap_m = self.mapping.grip.feedback_to_gap_mm(fb['gripper']) / 1000.0
                cube = env.data.xpos[env.cube].copy()
                if not task.grasp_started or (task.tracker.lift and task.tracker.transfer and gap_m >= task.tracker.release_opening_m):
                    obs_cube, src = cube, 'fixed_tabletop'
                else:
                    obs_cube, src = None, 'missing'
                obs, info = task.observe(
                    q=q_obs,
                    dq=vel['dq'],
                    tcp=tcp,
                    tcp_velocity=vel['tcp_velocity'],
                    rotation=R,
                    gap_m=gap_m,
                    cube=obs_cube,
                    source=src,
                    stamp=step * dt_ctrl,
                    fixed_area_px=2000,
                )
                if task.ended:
                    break
                act = actor.predict(obs, deterministic=True)[0]
                prop = task.propose(act)
                if open_tcp_z is None and prop['flags'].get('controlled_open'):
                    open_tcp_z = float(tcp[2])
                ref = np.asarray(prop['reference_m'], dtype=float)
                jaw_des = float(prop['nominal_jaw_rad'])
                for _ in range(inner_steps):
                    fb_s = read_fb()
                    cmd, q_cmd_rad, jaw_cmd_rad, _ = integrator.step(self.fk, fb_s, ref, jaw_des, dt_ik)
                    eff_deg = {}
                    for i, n in enumerate(ARM):
                        eff_target = cmd[n + '.pos'] + sag_deg[i]
                        err = eff_target - fb_s[n]
                        eff_deg[n] = (
                            eff_target - math.copysign(stiction_deg[i], err)
                            if abs(err) > stiction_deg[i]
                            else fb_s[n]
                        )
                    eff_deg['gripper'] = cmd['gripper.pos']
                    env.data.ctrl[env.actuator_ids[:5]] = self.mapping.model_rad(eff_deg)
                    env.data.ctrl[env.actuator_ids[5]] = jaw_cmd_rad
                    for _ in range(substeps):
                        mujoco.mj_step(env.model, env.data)
                    mujoco.mj_forward(env.model, env.data)
                task.commit_command(q_cmd_rad, jaw_cmd_rad)

            ps = env._physical_state()
            self.assertTrue(task.ended, f'did not finish: lift={task.tracker.lift}, transfer={task.tracker.transfer}')
            self.assertTrue(task.info['online_success'])
            self.assertIsNotNone(open_tcp_z, 'controlled placement did not execute controlled_open')
            self.assertLess(open_tcp_z, 0.145, f'released too high (not lowered to table): {open_tcp_z*1000:.1f} mm')
            self.assertLess(ps['cube_xy_error_m'], 0.015, f'controlled placement XY error too high: {ps}')

            # Now verify simulation-aligned 3-leg ReturnPath brings TCP smoothly back to HOME!
            fb_r = read_fb()
            check_runtime_pose(self.mapping, self.fk, fb_r)
            path, rset = build_return_path(tcp0, self.fk.position.copy(), dt_ctrl)
            t_cur = step * dt_ctrl
            for rstep in range(1, int(rset.return_timeout_s / dt_ctrl) + 1):
                fb_r = read_fb()
                q_r = check_runtime_pose(self.mapping, self.fk, fb_r)
                tcp_r = self.fk.position.copy()
                t_cur += dt_ctrl
                vel_r = motion_est.update(t_cur, q_r, tcp_r)
                ref_r = path.next(tcp_r, vel_r['tcp_velocity'])
                if path.done or ref_r is None:
                    break
                for _ in range(inner_steps):
                    fb_s = read_fb()
                    cmd, _, jaw_cmd_rad, _ = integrator.step(self.fk, fb_s, ref_r, float(task.angles[2]), dt_ik)
                    eff_deg = {}
                    for i, n in enumerate(ARM):
                        eff_target = cmd[n + '.pos'] + sag_deg[i]
                        err = eff_target - fb_s[n]
                        eff_deg[n] = (
                            eff_target - math.copysign(stiction_deg[i], err)
                            if abs(err) > stiction_deg[i]
                            else fb_s[n]
                        )
                    eff_deg['gripper'] = cmd['gripper.pos']
                    env.data.ctrl[env.actuator_ids[:5]] = self.mapping.model_rad(eff_deg)
                    env.data.ctrl[env.actuator_ids[5]] = jaw_cmd_rad
                    for _ in range(substeps):
                        mujoco.mj_step(env.model, env.data)
                    mujoco.mj_forward(env.model, env.data)
            self.assertTrue(path.done, f'ReturnPath did not reach HOME: phase={path.phase}')
            self.assertLess(float(np.linalg.norm(self.fk.position - tcp0)), 0.010)
        finally:
            env.close()

    def test_controlled_placement_intercepts_midair_open_and_lowers_gently(self):
        """Reproduce Run 8 c=89 mid-air SAC release at Z=205 mm: must align -> descend -> settle -> open."""
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        tcp = np.array([0.2465, 0.0536, 0.2048])
        target = np.array([0.238, 0.050])
        task = ContinuousPickPlaceTask(
            q0,
            tcp,
            angle_for_gap_m(0.036),
            target,
            table_z=0.1001,
            cube_side_m=0.04,
            aperture=self.mapping.grip,
            vision_mode='hybrid',
            placement_mode='controlled',
            placement_cube_local=REAL_BIASED_CUBE_TCP_LOCAL,
            initial_cube_m=np.array([0.2348, -0.0006, 0.1201]),
        )
        task.grasp_started = True
        task.tracker.lift = True
        task.tracker.transfer = True

        seen_phases = []
        opened_tcp = None
        for i in range(1, 80):
            obs, info = task.observe(
                q=q0, dq=np.zeros(5), tcp=tcp, tcp_velocity=np.zeros(3),
                rotation=R_grasp, gap_m=0.0363, cube=None, source='missing', stamp=i * 0.1,
            )
            prop = task.propose([0.0, 0.4, 0.2, 0.35])  # SAC tries to open mid-air!
            ph = prop['flags'].get('place_phase')
            seen_phases.append(ph)
            ref = np.asarray(prop['reference_m'], dtype=float)
            if ph != 'opening':
                # Gripper MUST stay closed until opening!
                self.assertLess(prop['nominal_gap_mm'], 40.0, f'opened prematurely in phase={ph}')
            else:
                opened_tcp = tcp.copy()
                self.assertGreater(prop['nominal_gap_mm'], 90.0)
                break
            task.commit_command(q0, prop['nominal_jaw_rad'])
            tcp = ref.copy()

        self.assertIsNotNone(opened_tcp, f'never reached opening: {seen_phases}')
        for ph in ('align', 'descend', 'settle', 'opening'):
            self.assertIn(ph, seen_phases)
        # Opened right over target [238, 50] at safe height ~129.1 mm (6 mm above table, 5.7 mm above grasp Z)
        self.assertLess(float(np.linalg.norm(opened_tcp[:2] - target)), 0.008)
        self.assertAlmostEqual(float(opened_tcp[2]), 0.1291, delta=0.004)

    def test_hybrid_release_ignores_mid_opening_stereo_glitch(self):
        """Reproduce Run 8 c=92..93: noisy stereo while jaws are mid-opening (<73.25 mm) must be ignored."""
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        tcp = np.array([0.238, 0.050, 0.1291])
        task = ContinuousPickPlaceTask(
            q0,
            tcp,
            angle_for_gap_m(0.095),
            np.array([0.238, 0.050]),
            table_z=0.1001,
            cube_side_m=0.04,
            aperture=self.mapping.grip,
            vision_mode='hybrid',
            placement_mode='controlled',
            placement_cube_local=REAL_BIASED_CUBE_TCP_LOCAL,
            initial_cube_m=np.array([0.235, 0.0, 0.1201]),
        )
        task.grasp_started = True
        task.tracker.lift = True
        task.tracker.transfer = True
        task.release_started = True
        task.place_phase = 'opening'

        # While jaws are still mid-opening (gap=54.7 mm < 73.25 mm), noisy stereo reports [259.4, 83.5, 136.5]
        obs, info = task.observe(
            q=q0, dq=np.zeros(5), tcp=tcp, tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.0547,
            cube=np.array([0.2594, 0.0835, 0.1365]), source='stereo', stamp=1.0,
        )
        self.assertEqual(info['effective_source'], 'hybrid_release_hold')
        self.assertLess(float(np.linalg.norm(obs[27:29] - np.array([0.238, 0.050]))), 0.003)

    def test_apply_arm_p_coefficient_updates_only_arm_and_preserves_gripper(self):
        from contextlib import contextmanager
        regs = {n: 16 for n in JOINTS}
        torque_disabled_calls = []

        class FakeBus:
            @contextmanager
            def torque_disabled(self):
                torque_disabled_calls.append(True)
                yield

            def write(self, reg, motor, val):
                assert reg == 'P_Coefficient'
                regs[motor] = int(val)

            def read(self, reg, motor, **kw):
                assert reg == 'P_Coefficient'
                return regs[motor]

        robot = SimpleNamespace(bus=FakeBus())
        logged = []
        # Default 16 -> no write needed, readback verified
        rb16 = launch.apply_arm_p_coefficient(robot, 16, logged.append)
        self.assertEqual(len(torque_disabled_calls), 0)
        self.assertEqual(rb16, {n: 16 for n in JOINTS})

        # Raise arm to 26 -> only 5 ARM joints updated; gripper strictly remains 16!
        rb26 = launch.apply_arm_p_coefficient(robot, 26, logged.append)
        self.assertEqual(len(torque_disabled_calls), 1)
        for n in ARM:
            self.assertEqual(rb26[n], 26)
        self.assertEqual(rb26['gripper'], 16)

        # Out-of-bounds value rejected
        with self.assertRaises(RuntimeError):
            launch.apply_arm_p_coefficient(robot, 40, logged.append)

    def test_controlled_placement_intercepts_gentle_relax_40_7mm_and_holds_firm_squeeze(self):
        """Reproduce dls_p30_221017 c=90: SAC outputs act3=+0.028 (nom_gap=40.7 mm) -> must intercept and keep gap <= 37.5 mm!"""
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        tcp = np.array([0.2521, 0.0509, 0.2014])
        task = ContinuousPickPlaceTask(
            q0,
            tcp,
            angle_for_gap_m(0.0367),
            np.array([0.238, 0.050]),
            table_z=0.1001,
            cube_side_m=0.04,
            aperture=self.mapping.grip,
            vision_mode='hybrid',
            placement_mode='controlled',
            placement_cube_local=REAL_BIASED_CUBE_TCP_LOCAL,
            initial_cube_m=np.array([0.2366, -0.0031, 0.1201]),
        )
        task.grasp_started = True
        task.tracker.lift = True
        task.tracker.transfer = True
        task.observe(
            q=q0, dq=np.zeros(5), tcp=tcp, tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.0370, cube=None, source='missing', stamp=1.0,
        )
        prop = task.propose([0.0, 0.2, 0.1, 0.028])  # act3=+0.028 -> ~40.7 mm
        self.assertTrue(prop['flags'].get('controlled_placement'))
        self.assertEqual(prop['flags'].get('place_phase'), 'align')
        # Must stay firmly below 37.5 mm closing_hard threshold so bare PLA jaws keep clamping torque!
        self.assertLessEqual(prop['nominal_gap_mm'], 36.5)

    def test_no_clamping_deadzone_between_37_5_and_38_0_mm_during_carry_and_takeover(self):
        """Reproduce qp_g2 trial_02 c=424..426 (act3=-0.23..-0.09 -> 37.5..37.8 mm) and trial_03 c=443 (37.9 mm)."""
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        tcp = np.array([0.2359, 0.0433, 0.2021])
        task = ContinuousPickPlaceTask(
            q0,
            tcp,
            angle_for_gap_m(0.0361),
            np.array([0.238, 0.050]),
            table_z=0.1001,
            cube_side_m=0.04,
            aperture=self.mapping.grip,
            vision_mode='hybrid',
            placement_mode='controlled',
            placement_cube_local=REAL_BIASED_CUBE_TCP_LOCAL,
            initial_cube_m=np.array([0.234, 0.0, 0.1201]),
        )
        task.grasp_started = True
        task.tracker.lift = True
        task.tracker.transfer = False  # Still in LIFT before transfer
        task.observe(
            q=q0, dq=np.zeros(5), tcp=tcp, tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.0367, cube=None, source='missing', stamp=1.0,
        )
        prop_lift = task.propose([0.0, 0.2, 0.1, -0.23])  # 37.5 mm during lift!
        self.assertLessEqual(prop_lift['nominal_gap_mm'], 36.5)
        self.assertTrue(prop_lift['flags'].get('carry_squeeze_latched'))
        task.commit_command(q0, prop_lift['nominal_jaw_rad'])

        # Now transfer=True and SAC outputs act3=-0.06 (37.9 mm, trial_03 c=443)
        task.tracker.transfer = True
        task.observe(
            q=q0, dq=np.zeros(5), tcp=tcp, tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.0363, cube=None, source='missing', stamp=1.1,
        )
        prop_xfer = task.propose([0.0, 0.1, 0.1, -0.06])
        self.assertTrue(prop_xfer['flags'].get('controlled_placement'))
        self.assertLessEqual(prop_xfer['nominal_gap_mm'], 36.5)

    def test_clearance_sag_floor_prevents_downward_ratchet_into_lateral_lock(self):
        """Reproduce qp_g2 trial_02 c=24..25: gravity sag below 155.1 mm must hold ref_z >= clearance instead of ratcheting down."""
        q0 = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        R_grasp = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        cube = np.array([0.23505, 0.00044, 0.12010])
        tcp_sagged = np.array([0.2387, -0.0088, 0.1538])  # xy=9.9 mm > 8 mm, Z sagged 1.3 mm below 155.1 mm clearance
        task = ContinuousPickPlaceTask(
            q0,
            tcp_sagged,
            angle_for_gap_m(0.0736),
            np.array([0.238, 0.050]),
            table_z=0.1001,
            cube_side_m=0.04,
            aperture=self.mapping.grip,
            vision_mode='hybrid',
            placement_mode='controlled',
            initial_cube_m=cube,
        )
        task.reference = np.array([0.2363, -0.0083, 0.1551])
        task.observe(
            q=q0, dq=np.zeros(5), tcp=tcp_sagged, tcp_velocity=np.zeros(3),
            rotation=R_grasp, gap_m=0.0736, cube=cube, source='fixed_tabletop', stamp=1.0,
        )
        prop = task.propose([-0.53, 0.08, -0.94, 0.5])
        ref = np.asarray(prop['reference_m'], dtype=float)
        self.assertTrue(prop['flags'].get('blocked_descent'))
        self.assertFalse(prop['flags'].get('blocked_lateral'))
        self.assertTrue(prop['flags'].get('clearance_sag_held'))
        # Must hold ref_z actively at/above 155.1 mm clearance instead of ratcheting down to 153.8 mm
        self.assertGreaterEqual(float(ref[2]), 0.1551)

    def test_canonical_trained_home_xyz_unwraps_biased_fk_without_mutation(self):
        """Canonical HOME must come from nominal unbiased FK and never mutate live BiasedFK state."""
        q_cur = np.asarray(self.mapping.model_rad(REAL_INIT_FB), dtype=float)
        bias = np.array([-0.020, -0.030, 0.018])
        bfk = BiasedFK(self.fk, bias)
        pos_before, rot_before = bfk.update(q_cur)
        q_home = np.array([-0.06814643526977189, -0.5787371930801708, 0.7267448727607911, 1.0288762241569143, -1.5959414633084856])
        home_xyz, axis = canonical_trained_home_xyz(bfk, q_home)
        # Live BiasedFK state untouched
        np.testing.assert_allclose(bfk.position, pos_before, atol=1e-12)
        np.testing.assert_allclose(bfk.rotation, rot_before, atol=1e-12)
        # Matches exact nominal trained HOME [236.7, +19.6, 170.0] mm (NOT shifted by bias)
        np.testing.assert_allclose(home_xyz * 1000.0, [236.7, 19.6, 170.0], atol=0.3)
        self.assertLess(float(axis[2]), -0.85)


if __name__ == '__main__':
    unittest.main()
