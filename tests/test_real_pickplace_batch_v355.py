"""Unit and MuJoCo consecutive multi-trial tests for V3.5.5 batch evaluation."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.gripper_aperture_v323 import ApertureAdapter
from src.native_beta_v3130 import ARM, JOINTS
from src.real_hardware_bridge_v304 import Mapping
from src.real_pickplace_batch_v355 import (
    extract_trial_record,
    load_group_records,
    parse_trial_feedback,
    summarize_records,
    write_batch_outputs,
)
from src.real_pickplace_ctrl_v350 import (
    CommandIntegrator,
    ConsistentObsJointSolver,
    ContinuousPickPlaceTask,
    MotionEstimator,
    build_return_path,
    canonical_trained_home_xyz,
    check_runtime_pose,
)
from src.real_vision_bridge_v311 import FK, load_actor, read
from tools import real_pickplace_batch_v355 as batch_cli
from tools import summarize_eval_v355 as sum_cli

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / 'configs/real_hardware_v304.json'
ALIGN_PATH = ROOT / 'configs/base_alignment_candidate_v310.json'
SCENE_PATH = ROOT / 'envs/soarm101/scene_pickplace_real_alignment.xml'
MODEL_PATH = ROOT / 'results/real_alignment_pickplace_state/best_model.zip'


class RealPickPlaceBatchV355Tests(unittest.TestCase):
    def test_parse_trial_feedback_variants(self):
        self.assertEqual(parse_trial_feedback('', True), ('next', True, ''))
        self.assertEqual(parse_trial_feedback('', False), ('next', False, ''))
        self.assertEqual(parse_trial_feedback('f', True), ('next', False, 'marked_fail_by_operator'))
        self.assertEqual(parse_trial_feedback('f cube tipped', True), ('next', False, 'cube tipped'))
        self.assertEqual(parse_trial_feedback('o', False), ('next', True, 'marked_ok_by_operator'))
        self.assertEqual(parse_trial_feedback('q', True), ('quit', True, ''))
        self.assertEqual(parse_trial_feedback('qf', True), ('quit', False, 'marked_fail_by_operator'))

    def test_cli_defaults_and_args(self):
        args = batch_cli.parser().parse_args([
            '--model', str(MODEL_PATH),
            '--out', '/tmp/dls_g1',
            '--controller', 'qp',
            '--trials', '20',
            '--group', 'qp_g1',
            '--execute',
        ])
        self.assertEqual(args.controller, 'qp')
        self.assertEqual(args.trials, 20)
        self.assertEqual(args.group, 'qp_g1')
        self.assertEqual(args.vision_mode, 'hybrid')
        self.assertEqual(args.placement_mode, 'controlled')
        self.assertEqual(args.table_plane, 'horizontal')
        self.assertEqual(args.home_mode, 'canonical')
        self.assertEqual(args.action_delay_cycles, 0)
        self.assertIsNone(args.target_xy_mm)
        self.assertEqual(args.target_schedule_mm, '')
        self.assertEqual(tuple(args.tcp_bias_mm), (-20.0, -30.0, 18.0))
        self.assertTrue(args.execute)

        # Robustness CLI parsing & target schedule validation
        r_args = batch_cli.parser().parse_args([
            '--model', str(MODEL_PATH),
            '--out', '/tmp/rob_t',
            '--target-schedule-mm', '228,50;248,50;238,60;228,58;248,58',
            '--action-delay-cycles', '1',
        ])
        self.assertEqual(r_args.action_delay_cycles, 1)
        sched = batch_cli.parse_target_schedule_mm(r_args.target_xy_mm, r_args.target_schedule_mm)
        self.assertEqual(len(sched), 5)
        np.testing.assert_allclose(sched[0] * 1000.0, [228.0, 50.0])
        np.testing.assert_allclose(sched[2] * 1000.0, [238.0, 60.0])
        with self.assertRaises(ValueError):
            batch_cli.parse_target_schedule_mm([228.0, 50.0], '248,50')

    def test_batch_csv_json_and_100_trial_aggregator(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for ctrl in ('dls', 'qp'):
                for g in range(1, 6):
                    gdir = root / f'{ctrl}_g{g}'
                    recs = []
                    for t in range(1, 21):
                        ok = not (ctrl == 'dls' and g == 3 and t == 7)
                        summ = dict(
                            controller=ctrl,
                            vision_mode='hybrid',
                            placement_mode='controlled',
                            status='visual_pickplace_complete' if ok else 'post_release_outside_target',
                            visual_task_success=ok,
                            returned_home=True,
                            policy_cycles=145 if ctrl == 'dls' else 152,
                            return_cycles=48 if ctrl == 'dls' else 42,
                            ik_writes=580,
                            episode_duration_s=17.5 if ctrl == 'dls' else 18.2,
                            cube_start_world_mm=[236.0, -2.0, 120.1],
                            last_cube_mm=[236.0, 53.0, 120.1] if ok else [220.0, 82.0, 120.1],
                            target_world_mm=[238.0, 50.0],
                            home_error_mm=1.8 if ctrl == 'dls' else 1.2,
                            max_temp_c=42,
                            min_voltage_dv=52,
                            qp_max_ms=None if ctrl == 'dls' else 1.55,
                            task_milestones=dict(grasp_started=True, lift=True, transfer=True, release_proxy=True, place=ok),
                        )
                        recs.append(extract_trial_record(t, f'{ctrl}_g{g}', summ, trial_dir=str(gdir / f'trial_{t:02d}')))
                    write_batch_outputs(gdir, recs, group_name=f'{ctrl}_g{g}')

            out_dir = root / 'combined'
            sum_cli.main(sum_cli.parser().parse_args(['--root', str(root), '--out', str(out_dir)]))
            rep = json.loads((out_dir / 'comparison_report.json').read_text(encoding='utf-8'))
            self.assertEqual(rep['controllers']['dls']['total_trials'], 100)
            self.assertEqual(rep['controllers']['dls']['human_success_count'], 99)
            self.assertEqual(rep['controllers']['qp']['total_trials'], 100)
            self.assertEqual(rep['controllers']['qp']['human_success_count'], 100)
            self.assertAlmostEqual(rep['controllers']['qp']['qp_max_ms']['mean'], 1.55, places=2)
            loaded = load_group_records(sorted(root.glob('*_g*/group_summary.json')))
            self.assertEqual(len(loaded), 200)

    def test_mujoco_three_consecutive_trials_without_arm_reset(self):
        """Verify 3 consecutive pick-and-place trials where ONLY the cube is reset between trials."""
        if not MODEL_PATH.is_file() or not SCENE_PATH.is_file():
            self.skipTest('model or scene asset unavailable')
        import mujoco
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv
        from src.common import scene_digest

        mapping = Mapping.load(CONFIG_PATH)
        mapping.grip = ApertureAdapter(mapping.grip)
        fk = FK(SCENE_PATH, read(ALIGN_PATH))
        actor, meta = load_actor(MODEL_PATH, scene_digest(SCENE_PATH))
        c = meta['config']
        q_home = np.asarray(c['home_arm_rad'], dtype=float)
        fk.update(q_home)
        desired_axis = fk.rotation[:, 2].copy()
        bias_m = np.array([-0.020, -0.030, 0.018])
        obs_solver = ConsistentObsJointSolver(fk)
        real_q_solver = ConsistentObsJointSolver(fk)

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
            home_xyz, desired_axis = canonical_trained_home_xyz(fk, q_home)
            # Start arm at the exact OOD manual pose from qp_g2 ([276.2, +6.0, 184.5] mm)
            # and verify auto-transit to trained canonical HOME [236.7, +19.6, 170.0] mm before Trial 1!
            fk.update(q_home)
            R_home = fk.rotation.copy()
            q_ood_start = obs_solver.solve(np.array([0.2762, 0.0060, 0.1845]), R_home, q_seed=q_home)
            env.data.qpos[env.arm_qpos_ids] = q_ood_start
            env.data.ctrl[env.actuator_ids[:5]] = q_ood_start
            mujoco.mj_forward(env.model, env.data)
            fk.update(q_ood_start)
            sag_deg = np.array([0.0, 0.6, 1.2, 0.4, 0.0])
            stiction_deg = np.full(5, 0.65)
            dt_ctrl = 0.10
            inner_steps = 3
            dt_ik = dt_ctrl / inner_steps
            substeps = max(1, int(round(dt_ik / env.dt)))

            def read_fb():
                q_m = env.data.qpos[env.arm_qpos_ids].copy()
                d = dict(mapping.feedback_deg(q_m))
                d['gripper'] = mapping.grip.nominal_sim_rad_to_feedback(
                    float(np.clip(env.data.qpos[env.gripper_qpos_id], -0.174533, 1.74533))
                )
                return d

            def apply_cmd(cmd, jaw_cmd_rad, fb_s):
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
                env.data.ctrl[env.actuator_ids[:5]] = mapping.model_rad(eff_deg)
                env.data.ctrl[env.actuator_ids[5]] = jaw_cmd_rad
                for _ in range(substeps):
                    mujoco.mj_step(env.model, env.data)
                mujoco.mj_forward(env.model, env.data)

            # One-time startup auto-transit from [276.2, 6.0, 184.5] mm to canonical trained HOME
            t_cur = 0.0
            fb_st = read_fb()
            check_runtime_pose(mapping, fk, fb_st)
            st_tcp = fk.position.copy()
            st_int = CommandIntegrator(mapping, {n: fb_st[n] - sag_deg[i] for i, n in enumerate(ARM)}, desired_axis)
            st_mot = MotionEstimator(tau=0.08)
            transit_z = min(0.210, max(float(home_xyz[2]) + 0.025, float(st_tcp[2]) + 0.015))
            st_path, st_rset = build_return_path(home_xyz, st_tcp, dt_ctrl, retreat_m=max(0.005, transit_z - float(st_tcp[2])))
            open_jaw_rad = float(mapping.grip.feedback_to_nominal_sim_rad(mapping.grip.gap_mm_to_feedback(74.2)))
            for _ in range(1, int(st_rset.return_timeout_s / dt_ctrl) + 1):
                t_cur += dt_ctrl
                fb_r = read_fb()
                q_r = check_runtime_pose(mapping, fk, fb_r)
                tcp_r = fk.position.copy()
                vel_r = st_mot.update(t_cur, q_r, tcp_r)
                ref_r = st_path.next(tcp_r, vel_r['tcp_velocity'])
                if st_path.done or ref_r is None:
                    break
                for _ in range(inner_steps):
                    fb_s = read_fb()
                    cmd, _, jaw_cmd_rad, _ = st_int.step(fk, fb_s, ref_r, open_jaw_rad, dt_ik)
                    apply_cmd(cmd, jaw_cmd_rad, fb_s)
            self.assertTrue(st_path.done, 'Startup canonical HOME transit did not complete')
            self.assertLess(float(np.linalg.norm(fk.position - home_xyz)), 0.010)

            # 3 different start positions for the cube including exact qp_g2 trial_02 [235.05, +0.44]
            cube_starts = [
                np.array([0.23505, 0.00044, 0.120]),
                np.array([0.235, -0.004, 0.120]),
                np.array([0.242, 0.003, 0.120]),
            ]
            cube_qadr = int(env.model.jnt_qposadr[env.model.body_jntadr[env.cube]])
            cube_dadr = int(env.model.jnt_dofadr[env.model.body_jntadr[env.cube]])

            for trial_i, c_start in enumerate(cube_starts, start=1):
                # Reset ONLY the cube position (simulating operator placing cube back on table)
                env.data.qpos[cube_qadr:cube_qadr + 3] = c_start
                env.data.qpos[cube_qadr + 3:cube_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                env.data.qvel[cube_dadr:cube_dadr + 6] = 0.0
                mujoco.mj_forward(env.model, env.data)

                fb0 = read_fb()
                q_sim0 = check_runtime_pose(mapping, fk, fb0)
                tcp0 = fk.position.copy()
                R0 = fk.rotation.copy()
                q_obs0 = obs_solver.solve(tcp0, R0, q_seed=real_q_solver.solve(tcp0 - bias_m, R0, q_seed=q_sim0))
                init_goal_deg = {n: fb0[n] - sag_deg[i] for i, n in enumerate(ARM)}
                integrator = CommandIntegrator(mapping, init_goal_deg, desired_axis)
                task = ContinuousPickPlaceTask(
                    q_obs0,
                    tcp0,
                    mapping.grip.feedback_to_nominal_sim_rad(fb0['gripper']),
                    env.target_xy.copy(),
                    table_z=0.10,
                    cube_side_m=0.04,
                    max_steps=300,
                    control_dt=dt_ctrl,
                    aperture=mapping.grip,
                    allow_tabletop=True,
                    vision_mode='hybrid',
                    placement_mode='controlled',
                    initial_cube_m=env.data.xpos[env.cube].copy(),
                    baseline_fixed_area_px=2000,
                )
                motion_est = MotionEstimator(tau=0.08)

                for _ in range(1, 300):
                    t_cur += dt_ctrl
                    fb = read_fb()
                    q_sim = check_runtime_pose(mapping, fk, fb)
                    tcp = fk.position.copy()
                    R = fk.rotation.copy()
                    q_obs = obs_solver.solve(tcp, R, q_seed=real_q_solver.solve(tcp - bias_m, R, q_seed=q_sim))
                    vel = motion_est.update(t_cur, q_obs, tcp)
                    gap_m = mapping.grip.feedback_to_gap_mm(fb['gripper']) / 1000.0
                    cube = env.data.xpos[env.cube].copy()
                    if not task.grasp_started or (task.tracker.lift and task.tracker.transfer and gap_m >= task.tracker.release_opening_m):
                        obs_cube, src = cube, 'fixed_tabletop'
                    else:
                        obs_cube, src = None, 'missing'
                    obs, info = task.observe(
                        q=q_obs, dq=vel['dq'], tcp=tcp, tcp_velocity=vel['tcp_velocity'],
                        rotation=R, gap_m=gap_m, cube=obs_cube, source=src,
                        stamp=t_cur, fixed_area_px=2000,
                    )
                    if task.ended:
                        break
                    act = actor.predict(obs, deterministic=True)[0]
                    prop = task.propose(act)
                    ref = np.asarray(prop['reference_m'], dtype=float)
                    jaw_des = float(prop['nominal_jaw_rad'])
                    for _ in range(inner_steps):
                        fb_s = read_fb()
                        cmd, q_cmd_rad, jaw_cmd_rad, _ = integrator.step(fk, fb_s, ref, jaw_des, dt_ik)
                        apply_cmd(cmd, jaw_cmd_rad, fb_s)
                    task.commit_command(q_cmd_rad, jaw_cmd_rad)

                self.assertTrue(task.ended and task.info['online_success'], f'Trial {trial_i} failed')
                cube_xy_err = float(np.linalg.norm(env.data.xpos[env.cube][:2] - env.target_xy))
                self.assertLess(cube_xy_err, 0.015, f'Trial {trial_i} placement err={cube_xy_err*1000:.1f} mm')

                # Automatic ReturnPath back to FIXED home_xyz
                fb_r = read_fb()
                check_runtime_pose(mapping, fk, fb_r)
                path, rset = build_return_path(home_xyz, fk.position.copy(), dt_ctrl)
                for _ in range(1, int(rset.return_timeout_s / dt_ctrl) + 1):
                    t_cur += dt_ctrl
                    fb_r = read_fb()
                    q_r = check_runtime_pose(mapping, fk, fb_r)
                    tcp_r = fk.position.copy()
                    vel_r = motion_est.update(t_cur, q_r, tcp_r)
                    ref_r = path.next(tcp_r, vel_r['tcp_velocity'])
                    if path.done or ref_r is None:
                        break
                    for _ in range(inner_steps):
                        fb_s = read_fb()
                        cmd, _, jaw_cmd_rad, _ = integrator.step(fk, fb_s, ref_r, float(task.angles[2]), dt_ik)
                        apply_cmd(cmd, jaw_cmd_rad, fb_s)
                self.assertTrue(path.done, f'Trial {trial_i} ReturnPath did not reach HOME')
                self.assertLess(float(np.linalg.norm(fk.position - home_xyz)), 0.010, f'Trial {trial_i} HOME drift')
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
