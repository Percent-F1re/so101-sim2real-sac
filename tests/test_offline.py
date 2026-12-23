import unittest,xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path
from src.common import SCENE,scene_digest,env_args,finish_args
from src.control import grip_angles,command_angle,inverse_angle,bounded_reference,alignment_guard
from src.soarm101_native_geometry import jaw_gap_m
from src.soarm101_dls import dls_grasp_velocity
from src.task import mask_task,release_gate,placement_ok,reward_step
from src.rgbd_policy import VelocityKF,rebuild
from src.soarm101_observation import VisionTracker,robot_features
from src.soarm101_vision import CameraView,triangulate,locate
from src.return_supervisor_v65 import ReturnPath,ReturnSettings
from src.robustness import Disturbance,PROFILES

class Offline(unittest.TestCase):
    def test_scene_assets(self):
        t=ET.parse(SCENE);self.assertEqual(len(t.findall('./actuator/general')),6);self.assertIsNone(t.find('equality'))
        self.assertEqual(len(t.findall('.//camera')),2);self.assertEqual(len(scene_digest(SCENE)),64)
        self.assertEqual(len([x for x in t.findall('.//mesh') if x.get('file')]),23)
    def test_grip(self):
        angles=grip_angles(-.174533,1.74533)
        for a,expected in [(-1,.036),(0,.038),(1,jaw_gap_m(1.74533))]:
            q=command_angle(a,angles);self.assertAlmostEqual(jaw_gap_m(q),expected);self.assertAlmostEqual(inverse_angle(q,angles),a)
        self.assertTrue(all(command_angle(a,angles)<command_angle(a+.1,angles) for a in np.linspace(-1,.8,20)))
    def test_reference(self):
        h=np.array([.24,0,.17]);goal=bounded_reference(h,h,np.ones(3)*.1,[.19,-.12,.112],[.33,.12,.24]);self.assertLessEqual(np.linalg.norm(goal-h),.008000001)
    def test_guard_no_auto_close(self):
        h=np.array([.24,.03,.17]);angles=grip_angles(-.174533,1.74533)
        _,q,f=alignment_guard([0,0,-1,-1],h,h,[.24,0,.12],'state',angles[-1],angles,[.19,-.12,.112],[.33,.12,.24],.12,0)
        self.assertEqual(q,angles[-1]);self.assertTrue(f['blocked_close'])
    def test_guard_allows_aligned_close(self):
        h=np.array([.24,0,.12]);angles=grip_angles(-.174533,1.74533)
        _,q,f=alignment_guard([0,0,0,-1],h,h,h,'camera',angles[-1],angles,[.19,-.12,.112],[.33,.12,.24],.12,0)
        self.assertEqual(q,angles[0]);self.assertTrue(f['authorized_close'])
    def test_guard_holds_missing(self):
        h=np.array([.24,0,.12]);angles=grip_angles(-.174533,1.74533);g,q,f=alignment_guard([1,1,1,1],h,h,h,'last_position',angles[0],angles,[.19,-.12,.112],[.33,.12,.24],.12,0)
        np.testing.assert_allclose(g,h);self.assertEqual(q,angles[0]);self.assertTrue(f['tracking_hold'])
    def test_controllers(self):
        jp=np.array([[1,0,0,0,0],[0,1,0,0,0],[0,0,1,0,0]])*.1;jr=np.eye(3,5,k=2);R=np.array([[0,1,0],[1,0,0],[0,0,-1.]])
        dq=dls_grasp_velocity(jp,jr,np.array([.01,0,0]),R,R[:,2]);self.assertGreater(dq[0],0);self.assertLessEqual(max(abs(dq)),.8000001)
    def test_task_mask(self):
        x=np.ones(46,np.float32);y=mask_task(x,'lift');self.assertEqual(y.shape,(46,));self.assertTrue(np.all(y[[36,37,41]]==0));self.assertEqual(x[36],1);np.testing.assert_array_equal(mask_task(x,'pickplace'),x)
    def test_release_requires_fresh(self):
        o=np.zeros(46);o[27:30]=[.24,.05,.12];o[39:42]=1
        self.assertTrue(release_gate(o,'camera',1,[.24,.05],.12));self.assertFalse(release_gate(o,'hand_tracking',1,[.24,.05],.12));self.assertFalse(release_gate(o,'camera',.8,[.24,.05],.12))
    def test_physical_release_strict(self):
        s=dict(table_contact=4,fixed_contact=0,moving_contact=0,cube_xy_error_m=.005,bottom_gap_m=0,cube_speed_m_s=.002)
        self.assertTrue(placement_ok(s,1,True,True,.002));s['fixed_contact']=1;self.assertFalse(placement_ok(s,1,True,True,.002))
    def test_reward_progress(self):
        b=dict(grasped=True,table_contact=0,cube_xyz_m=np.array([.24,0,.16]),rise_m=.04,cube_xy_error_m=.05,bottom_gap_m=.04)
        s=dict(b,cube_xy_error_m=.045);z=np.zeros(4)
        self.assertGreater(reward_step(b,s,z,0,0,True,False,False,False,False,'pickplace',False,False,False,False),0)
        self.assertGreater(reward_step(b,s,z,0,0,True,False,False,True,False,'pickplace',False,False,False,False),12)
    def test_kf(self):
        k=VelocityKF(.04)
        for i in range(30):v=k.step(np.array([i*.004,0,0]))
        self.assertAlmostEqual(v[0],.1,delta=.015)
    def test_triangulate(self):
        p=np.array([.24,0,.12]);orig=np.array([[0,-.4,.4],[.4,.1,.3]]);np.testing.assert_allclose(triangulate(orig,p-orig),p,atol=1e-10)
        self.assertIsNone(triangulate(orig,np.array([[1,0,0],[1,0,0]])))
    def test_image_localization(self):
        p=np.array([0.,0.,1.]);K=np.array([[200.,0,80],[0,200.,60],[0,0,1.]])
        views=[]
        for o in (np.array([-.2,0,0]),np.array([.2,0,0])):
            d=p-o;uv=K@d;u,v=np.rint(uv[:2]/uv[2]).astype(int);rgb=np.zeros((120,160,3),np.uint8);rgb[v-5:v+6,u-5:u+6]=[10,35,240];views.append(CameraView(rgb,K,o,np.eye(3)))
        np.testing.assert_allclose(locate(views,[-1,-1,0],[1,1,2]),p,atol=.01)
    def test_tracker_missing_never_success(self):
        r=robot_features(np.zeros(5),np.zeros(5),np.zeros(5),[.24,0,.17],[0,0,0],[.24,0,.17],.096,1,0)
        t=VisionTracker();result=t.update([.24,0,.12],r,np.eye(3),np.zeros(3),[.24,.05],.04);self.assertEqual(result[1]['source'],'camera')
        for i in range(1,6):result=t.update(None,r,np.eye(3),np.zeros(3),[.24,.05],.04*(i+1));self.assertFalse(result[1]['online_success'])
        self.assertIsNone(t.update(None,r,np.eye(3),np.zeros(3),[.24,.05],.28))
    def test_return_path(self):
        settings=ReturnSettings(retreat_m=.06,max_reference_lead_m=.008);p=np.array([.24,.05,.13]);home=np.array([.24,.02,.17]);r=ReturnPath(home,p,[.19,-.12,.112],[.33,.12,.24],settings,.04);phases=[]
        for _ in range(500):
            phases.append(r.phase);new=r.next(p,np.zeros(3))
            if new is None:break
            p=new
        self.assertTrue(r.done);self.assertEqual(list(dict.fromkeys(phases)),['retreat','return_xy','return_home']);np.testing.assert_allclose(p,home,atol=.005)
    def test_randomization_repeat(self):
        for profile in PROFILES:
            x,y=Disturbance(profile),Disturbance(profile);x.reset(np.random.default_rng(42));y.reset(np.random.default_rng(42));self.assertEqual(x.report(),y.report());np.testing.assert_array_equal(x.action(np.ones(4)),y.action(np.ones(4)))
    def test_cli_defaults(self):
        import argparse
        p=argparse.ArgumentParser();env_args(p);self.assertEqual(finish_args(p.parse_args([])).max_steps,300);self.assertEqual(finish_args(p.parse_args(['--task','pickplace'])).max_steps,600)
    def test_warmstart_actor_goal_invariance(self):
        try:import torch
        except ImportError:self.skipTest('torch not installed')
        from src.train_sac import transfer_actor
        class Actor(torch.nn.Module):
            def __init__(self):super().__init__();self.latent_pi=torch.nn.Sequential(torch.nn.Linear(46,8),torch.nn.ReLU());self.mu=torch.nn.Linear(8,4);self.log_std=torch.nn.Linear(8,4)
            def forward(self,x):return self.mu(self.latent_pi(x))
        class Model:pass
        source=Model();source.actor=Actor();model=Model();model.actor=Actor();transfer_actor(model,source,{'task':'lift'},'pickplace')
        x=torch.randn(4,46);old=x.clone();old[:,[36,37,41]]=0;torch.testing.assert_close(model.actor(x),source.actor(old));self.assertTrue(torch.all(model.actor.log_std.bias==-2.3))

if __name__=='__main__':unittest.main()
