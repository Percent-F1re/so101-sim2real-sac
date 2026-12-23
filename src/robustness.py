"""Reproducible nominal and one-factor/combined evaluation disturbances.
Same seed and profile => same sampled initial cube/target and disturbance
configuration across controllers. Closed-loop measurement sequences may differ.
"""
from collections import deque
import numpy as np
# Keep historical profiles available; the publication benchmark selects only
# the seven non-nominal profiles below.
BENCHMARK_PROFILES=('mass','friction','object_xy','target_xy','latency','combined_mild','combined_hard')
PROFILES=('nominal','mass','friction','servo','latency','vision','push','combined',
          'object_xy','target_xy','combined_mild','combined_hard')
OBJECT_XY_LIMIT_M=.015
TARGET_XY_LIMIT_M=.010
COMBINED_LEVELS={'combined_mild':(.10,1,1),'combined_hard':(.30,3,4)}


class Disturbance:
    def __init__(self,profile='nominal'):
        if profile not in PROFILES:raise ValueError(profile)
        self.profile=profile
    def initial_xy_limit(self, nominal_limit):
        # Total range around the nominal scene location, NOT additive jitter.
        return OBJECT_XY_LIMIT_M if self.profile=='object_xy' else nominal_limit
    def reset(self,rng):
        # Independent stream; do not perturb initial pose/target sampling.
        self.rng=np.random.default_rng(int(rng.integers(0,2**32-1)))
        active=lambda name:self.profile in (name,'combined')
        self.mass=float(self.rng.uniform(.8,1.2)) if active('mass') else 1.
        self.friction=float(self.rng.uniform(.8,1.2)) if active('friction') else 1.
        self.servo=float(self.rng.uniform(.85,1.15)) if active('servo') else 1.
        self.delay=int(self.rng.integers(1,3)) if active('latency') else 0
        self.noise=.002 if active('vision') else 0.;self.dropout=.03 if active('vision') else 0.
        self.push_active=active('push');self.push_step=int(self.rng.integers(40,81));self.push_force=float(self.rng.choice([-1.,1.])*.5)
        # Preserve the old profiles' RNG stream and parameter values. The two
        # new combination profiles share the same normalized draws per seed.
        if self.profile in COMBINED_LEVELS:
            amplitude,delay_low,delay_high=COMBINED_LEVELS[self.profile]
            mass_u,friction_u=self.rng.uniform(-1.,1.,size=2)
            self.mass=float(1.+amplitude*mass_u)
            self.friction=float(1.+amplitude*friction_u)
            self.delay=int(self.rng.integers(delay_low,delay_high+1))
        self.target_offset=self.rng.uniform(-TARGET_XY_LIMIT_M,TARGET_XY_LIMIT_M,size=2) if self.profile=='target_xy' else np.zeros(2)
        self.initial_offset=None;self.commanded_target=None;self.commanded_target_offset=None
        self.calls=0;self.queue=deque();self.applied=False
    def record_geometry(self, initial_offset, nominal_target, commanded_target):
        self.initial_offset=np.asarray(initial_offset,float).tolist()
        self.commanded_target=np.asarray(commanded_target,float).tolist()
        self.commanded_target_offset=(np.asarray(commanded_target,float)-np.asarray(nominal_target,float)).tolist()
    def apply(self,e):
        e.model.body_mass[e.cube]*=self.mass;e.model.body_inertia[e.cube]*=self.mass
        for g in {e.cube_geom,e.table_geom}|set(e.jaw_geoms):e.model.geom_friction[g,0]*=self.friction
        ids=e.actuator_ids;e.model.actuator_gainprm[ids,0]*=self.servo;e.model.actuator_biasprm[ids,1:3]*=self.servo
    def action(self,a):
        self.queue.append(np.asarray(a,np.float32).copy())
        if len(self.queue)>self.delay:return self.queue.popleft()
        return np.array([0,0,0,1],np.float32)
    def measure(self,p):
        self.calls+=1
        if p is None:return None
        if self.calls>1 and self.rng.random()<self.dropout:return None
        return np.asarray(p)+self.rng.normal(0,self.noise,3) if self.noise else p
    def push(self,e):
        if self.push_active and e.step_count==self.push_step:
            e.data.xfrc_applied[e.cube,1]=self.push_force;self.applied=True
    def report(self):
        return dict(profile=self.profile,mass_scale=self.mass,friction_scale=self.friction,servo_scale=self.servo,
            delay_steps=self.delay,vision_std_m=self.noise,dropout_probability=self.dropout,push_step=self.push_step,push_applied=self.applied,
            initial_xy_offset_m=self.initial_offset,target_xy_m=self.commanded_target,
            target_xy_offset_m=self.commanded_target_offset)
