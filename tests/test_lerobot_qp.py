import argparse
import json
import importlib.util
import unittest
from types import SimpleNamespace
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from src.lerobot_qp_bridge import (ARM_NAMES,LeRobotQPBridge,checked_velocity,
                                   differential_target,kinematic_urdf,validate_settings,increment_bounds,command_target,checked_command_seed,add_increment_regularization)
from src.common import env_args,finish_args,contract

ROOT=Path(__file__).resolve().parents[1]


def model_fixture():
    """Read the native MJCF arm chain independently, for offline URDF tests."""
    root=ET.parse(ROOT/'envs/soarm101/scene_pickplace_native_v25.xml').getroot()
    base=root.find('.//body[@name="base"]');bodies=[base];joints=[]
    for name in ARM_NAMES:
        body=next(b for b in bodies[-1].findall('body') if b.find(f'joint[@name="{name}"]') is not None)
        bodies.append(body);joints.append(body.find(f'joint[@name="{name}"]'))
    site=bodies[-1].find('site[@name="so101_grasp_tcp"]')
    arr=lambda nodes,key,default:np.array([np.fromstring(n.get(key,default),sep=' ') for n in nodes])
    m=SimpleNamespace(jnt_bodyid=np.arange(2,7),body_parentid=np.array([0,0,1,2,3,4,5]),
        body_jntnum=np.array([0,0,1,1,1,1,1]),site_bodyid=np.array([6]),jnt_type=np.full(5,3),jnt_limited=np.ones(5,bool),
        jnt_pos=arr(joints,'pos','0 0 0'),jnt_qposadr=np.arange(5),qpos0=np.zeros(5),
        body_pos=np.vstack([np.zeros(3),arr(bodies,'pos','0 0 0')]),body_quat=np.vstack([[1,0,0,0],arr(bodies,'quat','1 0 0 0')]),
        jnt_axis=arr(joints,'axis','0 0 1'),jnt_range=arr(joints,'range','0 0'),site_pos=arr([site],'pos','0 0 0'),site_quat=arr([site],'quat','1 0 0 0'))
    return m


def tf(pos,R):
    t=np.eye(4);t[:3,:3]=R;t[:3,3]=pos;return t


def from_wxyz(q):
    return Rotation.from_quat(q[[1,2,3,0]]).as_matrix()


class Offline(unittest.TestCase):
    def test_settings(self):
        validate_settings();
        for v in [0,-.1,np.nan,2.]:
            with self.assertRaises(ValueError):validate_settings(orientation_weight=v)
    def test_native_regularization_opt_in(self):
        class Solver:
            def __init__(self):self.weights=[]
            def add_regularization_task(self,weight):
                self.weights.append(weight);return self.weights
        solver=Solver()
        self.assertIsNone(add_increment_regularization(solver,0.))
        self.assertEqual(solver.weights,[])
        self.assertIs(add_increment_regularization(solver,.0036),solver.weights)
        self.assertEqual(solver.weights,[.0036])
        for v in (-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):validate_settings(regularization_weight=v)
            with self.assertRaises(ValueError):add_increment_regularization(solver,v)
        with self.assertRaisesRegex(RuntimeError,'no fallback'):
            add_increment_regularization(object(),.0036)
        p=argparse.ArgumentParser();env_args(p)
        a=finish_args(p.parse_args(['--task','pickplace','--qp-regularization-weight','.0036']))
        self.assertEqual(a.qp_regularization_weight,.0036)
        self.assertFalse(any(k.startswith('qp_') for k in contract(a)))
        self.assertEqual(finish_args(p.parse_args([])).qp_regularization_weight,0.)

    def test_audit_continuous_metric(self):
        from tools.check_controller_substeps import stats, JOINTS
        rows=[]
        for i,v in enumerate([.1,-.1,.1,-.1]):
            row=dict(substep=i,leg=0,phase='hold',speed_limit_rad_s=.8,
                     measured_outside_rad=0.,command_outside_rad=0.)
            for j in JOINTS:
                row[j+'_cmd_velocity_rad_s']=v
                row[j+'_qvel_rad_s']=0.
            rows.append(row)
        r=stats(rows)['joints']['elbow_flex']
        self.assertEqual(r['high_amplitude_sign_reversals'],0)
        self.assertAlmostEqual(r['adjacent_command_delta_speed_rms_rad_s'],.2)
        self.assertAlmostEqual(r['adjacent_command_delta_speed_max_rad_s'],.2)

    def test_differential_target(self):
        R=np.array([[0,1,0],[1,0,0],[0,0,-1.]])
        T=tf([.24,.02,.17],R);out=differential_target(T,[.248,.02,.17],R[:,2],.002)
        np.testing.assert_allclose(out[:3,3],[.24008,.02,.17]);np.testing.assert_allclose(out[:3,:3],R,atol=1e-12)
        R2=Rotation.from_euler('z',-.2).as_matrix()@R
        t=differential_target(tf([.24,0,.17],R2),[.24,0,.17],R[:,2],.002)
        self.assertGreater(t[1,0],R2[1,0]);self.assertAlmostEqual(np.linalg.det(t[:3,:3]),1.)
    def test_units_and_limits(self):
        q=np.array([.1,-.2,.3,-.4,.5]);dt=.002;v=np.array([.8,-.4,0,.2,-.8]);lo=np.full(5,-1.);hi=-lo
        np.testing.assert_allclose(checked_velocity(q,np.rad2deg(q+v*dt),dt,.8,lo,hi),v,atol=1e-12)
        for sol in (q+.01, np.full(5,np.nan),np.ones(5)*1.01):
            with self.assertRaises(RuntimeError):checked_velocity(q,np.rad2deg(sol),dt,.8,lo,hi)
    def test_increment_bounds(self):
        lo=np.full(5,-1.);hi=-lo
        r=increment_bounds(np.array([1.002,-1.0005,0.,0.,0.]),.002,.8,lo,hi)
        self.assertEqual(r['infeasible_joints'],[ARM_NAMES[0]])
        self.assertAlmostEqual(r['delta_lower_rad'][0],-.0016)
        self.assertAlmostEqual(r['delta_upper_rad'][0],-.002)
        self.assertAlmostEqual(r['delta_lower_rad'][1],.0005)
        self.assertEqual(increment_bounds(np.zeros(5),.002,.8,lo,hi)['infeasible_joints'],[])
    def test_failed_solve_records_exact_input_without_fallback(self):
        q=np.array([.1,.2,-.2,.05,.3]);R=np.array([[0,1,0],[1,0,0],[0,0,-1.]])
        class FakeKin:
            def forward_kinematics(self,deg):return tf([.24,0,.17],R)
            def inverse_kinematics(self,*args,**kwargs):raise RuntimeError('Infeasible QP')
        b=LeRobotQPBridge.__new__(LeRobotQPBridge);b.env=SimpleNamespace(data=SimpleNamespace(qpos=q),q_cmd=q.copy(),arm_qpos_ids=np.arange(5),dt=.002,joint_speed_rad_s=.8,qlo=np.full(5,-1.),qhi=np.ones(5));b.kin=FakeKin();b.weights=(1.,.01);b.gains=(5.,5.,3.);b.settings={};b.reset()
        with self.assertRaisesRegex(RuntimeError,'no fallback'):b.velocity([.248,0,.17],R[:,2])
        self.assertEqual(b.calls,0);self.assertEqual(b.failure['stage'],'inverse_kinematics');self.assertEqual(b.failure['q_measured_rad'],q.tolist());self.assertAlmostEqual(b.failure['target_pose'][0][3],.24008)
        self.assertIsNone(b.failure['solution_deg']);b.reset();self.assertIsNone(b.failure)
    def test_command_target_preserves_measured_feedback(self):
        R=np.array([[0,1,0],[1,0,0],[0,0,-1.]])
        M=tf([.24,.02,.17],Rotation.from_euler('z',-.2).as_matrix()@R)
        C=tf([.245,.019,.171],Rotation.from_euler('x',.04).as_matrix()@M[:3,:3])
        ref=np.array([.248,.02,.17]);axis=R[:,2];dt=.002
        L=differential_target(M,ref,axis,dt)
        T=command_target(M,C,ref,axis,dt)
        np.testing.assert_allclose(T[:3,3]-C[:3,3],L[:3,3]-M[:3,3],atol=1e-14)
        np.testing.assert_allclose(T[:3,:3]@C[:3,:3].T,L[:3,:3]@M[:3,:3].T,atol=1e-14)
        np.testing.assert_allclose(command_target(M,M,ref,axis,dt),L,atol=1e-14)
    def test_recorded_infeasible_measured_but_command_feasible(self):
        r=json.loads((ROOT/'tests/fixtures/qp_failure_v122.json').read_text())
        q,cmd,lo,hi=(np.array(r[k]) for k in ('q_measured_rad','q_cmd_rad','qlo_rad','qhi_rad'))
        dt=r['dt_s'];speed=r['speed_rad_s']
        self.assertEqual(increment_bounds(q,dt,speed,lo,hi)['infeasible_joints'],['wrist_flex'])
        self.assertEqual(increment_bounds(cmd,dt,speed,lo,hi)['infeasible_joints'],[])
        R=np.array(r['fk_pose'])[:3,:3];M=np.array(r['fk_pose']);C=M.copy();C[0,3]+=.001
        class FakeKin:
            def forward_kinematics(self,deg):
                if np.allclose(deg,np.rad2deg(q),atol=1e-9,rtol=0):return M
                np.testing.assert_allclose(deg,np.rad2deg(cmd));return C
            def inverse_kinematics(self,deg,target,**kw):
                np.testing.assert_allclose(deg,np.rad2deg(cmd))
                np.testing.assert_allclose(target,command_target(M,C,r['reference_xyz'],r['axis'],dt,*r['gains']))
                return np.rad2deg(cmd+np.array([0,0,0,.001,0]))
        b=LeRobotQPBridge.__new__(LeRobotQPBridge);b.env=SimpleNamespace(data=SimpleNamespace(qpos=q.copy()),q_cmd=cmd.copy(),arm_qpos_ids=np.arange(5),dt=dt,joint_speed_rad_s=speed,qlo=lo,qhi=hi);b.kin=FakeKin();b.weights=tuple(r['weights']);b.gains=tuple(r['gains']);b.settings={};b.reset()
        dq=b.velocity(r['reference_xyz'],r['axis'])
        np.testing.assert_allclose(dq,[0,0,0,.5,0],atol=1e-12)
        np.testing.assert_array_equal(b.env.data.qpos,q);np.testing.assert_array_equal(b.env.q_cmd,cmd)
        self.assertAlmostEqual(b.diagnostics()['qp_max_measured_outside_rad'],.0019042055461608864)
        self.assertEqual(b.diagnostics()['qp_measured_outside_calls'],1)
        with self.assertRaises(RuntimeError):checked_command_seed(q,lo,hi)
        b.env.q_cmd=q.copy()
        with self.assertRaisesRegex(RuntimeError,'previous position command'):b.velocity(r['reference_xyz'],r['axis'])
        self.assertEqual(b.failure['stage'],'command_seed')
    def test_urdf_matches_native_chain(self):
        m=model_fixture();u=ET.fromstring(kinematic_urdf(m,np.arange(5),0,.8));js=u.findall('joint')
        self.assertEqual([j.get('name') for j in js if j.get('type')=='revolute'],list(ARM_NAMES))
        self.assertEqual(len(u.findall('link')),8)
        rng=np.random.default_rng(221)
        for q in rng.uniform(m.jnt_range[:,0],m.jnt_range[:,1],(20,5)):
            t=np.eye(4)
            for i,j in enumerate(js):
                o=j.find('origin');t=t@tf(np.fromstring(o.get('xyz'),sep=' '),Rotation.from_euler('xyz',np.fromstring(o.get('rpy'),sep=' ')).as_matrix())
                if j.get('type')=='revolute':
                    self.assertEqual(float(j.find('limit').get('velocity')),.8)
                    t=t@tf(np.zeros(3),Rotation.from_rotvec(q[i-1]*np.fromstring(j.find('axis').get('xyz'),sep=' ')).as_matrix())
            native=tf(m.body_pos[1],from_wxyz(m.body_quat[1]))
            for i in range(5):native=native@tf(m.body_pos[i+2],from_wxyz(m.body_quat[i+2]))@tf(np.zeros(3),Rotation.from_rotvec(q[i]*m.jnt_axis[i]).as_matrix())
            native=native@tf(m.site_pos[0],from_wxyz(m.site_quat[0]));np.testing.assert_allclose(t,native,atol=1e-12)
    def test_urdf_reject_nonzero_anchor(self):
        m=model_fixture();m.jnt_pos[0,0]=.01
        with self.assertRaises(ValueError):kinematic_urdf(m,np.arange(5),0,.8)
    def test_bridge_calls_official_interface(self):
        """Mock only external library; validates adapter units/argument flow."""
        q=np.array([.1,.2,-.2,.05,.3]);R=np.array([[0,1,0],[1,0,0],[0,0,-1.]])
        class FakeKin:
            def forward_kinematics(self,deg):
                np.testing.assert_allclose(deg,np.rad2deg(q));return tf([.24,0,.17],R)
            def inverse_kinematics(self,deg,target,position_weight,orientation_weight,max_iters=8):
                np.testing.assert_allclose(deg,np.rad2deg(q));np.testing.assert_allclose(target[:3,3],[.24008,0,.17]);self.weights=(position_weight,orientation_weight);self.max_iters=max_iters
                return np.rad2deg(q+np.array([.0008,0,0,0,0]))
        b=LeRobotQPBridge.__new__(LeRobotQPBridge);b.env=SimpleNamespace(data=SimpleNamespace(qpos=q),q_cmd=q.copy(),arm_qpos_ids=np.arange(5),dt=.002,joint_speed_rad_s=.8,qlo=np.full(5,-1.),qhi=np.ones(5));b.kin=FakeKin();b.weights=(1.,.01);b.gains=(5.,5.,3.);b.settings={};b.reset()
        np.testing.assert_allclose(b.velocity([.248,0,.17],R[:,2]),[.4,0,0,0,0],atol=1e-12);self.assertEqual(b.kin.weights,(1.,.01));self.assertEqual(b.kin.max_iters,1);self.assertEqual(b.diagnostics()['qp_calls'],1)
    def test_cli_checkpoint_contract(self):
        p=argparse.ArgumentParser();env_args(p);a=finish_args(p.parse_args(['--task','pickplace']));c=contract(a)
        self.assertEqual(c['controller'],'dls');self.assertEqual(c['scene_sha256'],'71ca921809c0b6fba80999b9b1a13a0b8c67dbd225fa8df1ade2eb97fe1a04bd')
        self.assertFalse(any(k.startswith('qp_') for k in c));a=finish_args(p.parse_args(['--controller','qp']));self.assertEqual(a.controller,'qp')


AVAILABLE=all(importlib.util.find_spec(x) is not None for x in ('mujoco','gymnasium','lerobot','placo'))
@unittest.skipUnless(AVAILABLE,'requires actual MuJoCo/Gymnasium/LeRobot/PlaCo')
class Integration(unittest.TestCase):
    def test_actual_replay_recorded_failure(self):
        from tools.diagnose_qp_failure import replay
        r=json.loads((ROOT/'tests/fixtures/qp_failure_v122.json').read_text())
        rows={p['probe']:p for p in replay(r)['probes']}
        self.assertFalse(rows['both']['solved'])
        p=rows['command_anchored_both']
        self.assertTrue(p['solved'],p)
        self.assertTrue(p['within_native_joint_limits']);self.assertTrue(p['within_native_speed'])
    def test_actual_regularized_library(self):
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv
        e=SOArm101PickPlaceEnv(task='lift',controller='qp',observation_mode='state',
                              qp_orientation_weight=.0003,qp_regularization_weight=.0036)
        try:
            e.reset(seed=42)
            b=e.qp_bridge
            self.assertIsNotNone(b.regularization_task)
            self.assertEqual(b.diagnostics()['qp_regularization_weight'],.0036)
            self.assertEqual(b.diagnostics()['qp_regularization'],'native_increment_l2')
            count=b.kin.solver.tasks_count()
            for _ in range(3):
                before=e.q_cmd.copy()
                obs,*_=e.step([0,0,.25,1])
                self.assertTrue(np.isfinite(obs).all())
                self.assertLessEqual(np.max(np.abs(e.q_cmd-before)),e.joint_speed_rad_s*e.control_dt+1e-7)
                self.assertTrue(np.all(e.q_cmd>=e.qlo) and np.all(e.q_cmd<=e.qhi))
            self.assertEqual(b.kin.solver.tasks_count(),count)
            self.assertGreater(b.calls,0)
            e.reset(seed=42)
            self.assertEqual(e.qp_bridge.kin.solver.tasks_count(),count)
        finally:e.close()

    def test_actual_library_and_switch(self):
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv
        from lerobot.model.kinematics import RobotKinematics
        e=SOArm101PickPlaceEnv(task='lift',controller='dls',observation_mode='state')
        try:
            e.reset(seed=42);gain=e.model.actuator_gainprm.copy();bias=e.model.actuator_biasprm.copy();ctrlrange=e.model.actuator_ctrlrange.copy()
            e.set_controller('qp');obs,_=e.reset(seed=42)
            self.assertIsInstance(e.qp_bridge.kin,RobotKinematics)
            self.assertEqual(e.controller_diagnostics()['qp_max_iters'],1)
            self.assertEqual(e.controller_diagnostics()['lerobot_version'],'0.7.1')
            self.assertAlmostEqual(e.qp_bridge.kin.solver.dt,e.dt)
            self.assertLessEqual(e.controller_diagnostics()['fk_max_error_mm'],.001)
            self.assertLessEqual(e.controller_diagnostics()['fk_max_angle_deg'],.001)
            for _ in range(3):
                before=e.q_cmd.copy();obs,r,done,cut,info=e.step([0,0,.25,1]);self.assertTrue(np.isfinite(obs).all())
                self.assertLessEqual(np.max(np.abs(e.q_cmd-before)),e.joint_speed_rad_s*e.control_dt+1e-7)
            self.assertGreater(e.controller_diagnostics()['qp_calls'],0)
            np.testing.assert_array_equal(gain,e.model.actuator_gainprm);np.testing.assert_array_equal(bias,e.model.actuator_biasprm);np.testing.assert_array_equal(ctrlrange,e.model.actuator_ctrlrange)
            e.set_controller('dls');e.reset(seed=42);self.assertIsNone(e.qp_bridge);np.testing.assert_array_equal(gain,e.model.actuator_gainprm)
        finally:e.close()
