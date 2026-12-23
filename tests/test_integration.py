import importlib.util,unittest,numpy as np
AVAILABLE=all(importlib.util.find_spec(x) is not None for x in ('mujoco','gymnasium','stable_baselines3'))
@unittest.skipUnless(AVAILABLE,'MuJoCo/Gymnasium/SB3 not installed')
class Integration(unittest.TestCase):
    def test_state_dls_step(self):
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv
        e=SOArm101PickPlaceEnv(task='lift',observation_mode='state')
        try:
            o,_=e.reset(seed=42);self.assertEqual(o.shape,(46,));o,r,d,c,i=e.step(np.array([0,0,0,1.]));self.assertTrue(np.isfinite(o).all());self.assertTrue(np.isfinite(r));self.assertEqual(e.model.nu,6)
        finally:e.close()
    def test_sb3_short_train(self):
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv
        from stable_baselines3 import SAC
        e=SOArm101PickPlaceEnv(task='lift',max_episode_steps=5)
        try:
            m=SAC('MlpPolicy',e,learning_starts=5,batch_size=4,buffer_size=32,policy_kwargs={'net_arch':[16,16]},device='cpu');m.learn(12)
        finally:e.close()
    def test_randomization_restore(self):
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv
        e=SOArm101PickPlaceEnv(task='lift',disturbance='combined')
        try:
            e.reset(seed=42);m=e.model.body_mass.copy();f=e.model.geom_friction.copy();e.reset(seed=42);np.testing.assert_allclose(m,e.model.body_mass);np.testing.assert_allclose(f,e.model.geom_friction)
        finally:e.close()
