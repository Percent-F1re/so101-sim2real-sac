"""Guarded SO101 commissioning bridge, not a safety-rated controller.
No autonomous motion, torque changes, calibration writes, HOME or gripper writes.
"""
from __future__ import annotations
import math, time, json
from dataclasses import asdict
from pathlib import Path
from src.real_joint_mapping_v301 import ARM, map_candidate, SCENE_SHA, MODEL_SHA
from src.real_gripper_mapping_v302 import GripperMapping

JOINTS=(*ARM,'gripper')
OFFSETS=(0,0,0,0,-90)
DT=.04
RATE=5.0
MAX_DELTA=3.0
MAX_IO=.10
MARGIN=5.0
TRACK=1.0
STATIC=.35
RAW_MARGIN=60

class SafetyError(RuntimeError): pass

def require(condition, message):
    if not condition: raise SafetyError(message)

def finite_map(values):
    require(set(values)==set(JOINTS),'missing/unexpected motor feedback')
    result={k:float(values[k]) for k in JOINTS}
    require(all(math.isfinite(v) for v in result.values()),'nonfinite motor feedback')
    return result

class Mapping:
    def __init__(self, cfg, grip):
        require(cfg['schema']=='so101-hardware-v304' and cfg['hardware_motion_authorized'] is False,'invalid candidate config')
        require(cfg['scene_sha256']==SCENE_SHA and cfg['checkpoint_sha256']==MODEL_SHA and cfg['placement_mode']=='off' and cfg['rgb_release_experiment']=='release-recovery','baseline identity mismatch')
        self.cfg=cfg; self.grip=grip
        self.joints={n:dict(scale_rad_per_unit=math.pi/180,offset_rad=math.radians(b)) for n,b in zip(ARM,OFFSETS)}
        self.limits=cfg['sim_limits_deg']
        require(len(self.limits)==5 and all(len(x)==2 and all(math.isfinite(v) for v in x) and x[1]-x[0]>2*MARGIN for x in self.limits),'invalid limits')
    @classmethod
    def load(cls,path):
        cfg=json.loads(Path(path).read_text());return cls(cfg,GripperMapping.load(cfg['gripper_config']))
    def model_rad(self,q):
        q=finite_map(q);return map_candidate([q[n] for n in ARM],self.joints).tolist()
    def feedback_deg(self,q):
        require(len(q)==5 and all(math.isfinite(float(v)) for v in q),'five finite radians required')
        return {n:math.degrees(float(v))-b for n,v,b in zip(ARM,q,OFFSETS)}
    def describe(self,q):
        q=finite_map(q); radians=self.model_rad(q)
        try: gap=self.grip.feedback_to_gap_mm(q['gripper'])
        except ValueError: gap=None
        return dict(feedback=q,model_arm_rad=radians,gripper_gap_mm=gap,model_margin_issues=self.margin_issues(q),hardware_motion_authorized=False)
    def margin_issues(self,q):
        q=finite_map(q)
        return [n for n,b,(lo,hi) in zip(ARM,OFFSETS,self.limits) if not lo+MARGIN<=q[n]+b<=hi-MARGIN]
    def check_pose(self,q):
        require(not self.margin_issues(q),'inside model limit margin required: '+str(self.margin_issues(q)))
        self.grip.feedback_to_gap_mm(q['gripper'])
    def plan(self,start,joint,delta):
        start=finite_map(start);self.check_pose(start)
        require(joint==self.cfg['first_jog_joint']=='wrist_roll','V304 first motion restricted to wrist_roll')
        require(math.isfinite(delta) and 0.5<=abs(delta)<=MAX_DELTA,'delta must be 0.5..3 degrees in magnitude')
        count=math.ceil(abs(delta)/(RATE*DT))
        goals=[start[joint]+delta*i/count for i in range(1,count+1)]
        for g in goals:self.check_pose(dict(start,**{joint:g}))
        return dict(joint=joint,delta_deg=delta,start=start,goals_deg=goals,period_s=DT,nominal_setpoint_rate_deg_s=RATE,hardware_motion_authorized=False)

class BusAdapter:
    """Uses local LeRobot bus methods, never robot.connect/configure/calibrate."""
    def __init__(self,robot,mapping):
        self.robot=robot;self.bus=robot.bus;self.mapping=mapping
        self._pending=[];self._armed=False;self._position_mode=None;self._read_at=None
    def check_calibration(self):
        expected=self.mapping.cfg['calibration']
        require({k:asdict(v) for k,v in self.robot.calibration.items()}==expected,'local calibration differs from V301 recorded baseline')
        require({k:asdict(v) for k,v in self.bus.read_calibration().items()}==expected,'motor calibration differs from baseline')
        require(self.bus.is_calibrated,'LeRobot calibration validation failed')
        require(set(self.bus.motors)==set(JOINTS),'unexpected motor names')
        for n,m in self.bus.motors.items():
            require(m.id==expected[n]['id'] and m.model=='sts3215','motor id/model mismatch: '+n)
            mode=getattr(m.norm_mode,'value',m.norm_mode)
            require(mode==('range_0_100' if n=='gripper' else 'degrees'),'normalization mismatch: '+n)
    def read(self):
        t=time.monotonic()
        if self._armed:
            for reg,value in (('Torque_Enable',1),('Operating_Mode',self._position_mode)):
                state=finite_map(self.bus.sync_read(reg,normalize=False))
                require(all(v==value for v in state.values()),'motor state changed: '+reg)
        q=finite_map(self.bus.sync_read('Present_Position',normalize=True))
        require(time.monotonic()-t<=MAX_IO,'feedback read timeout (detected after return)')
        self._read_at=time.monotonic();return q
    def registers(self):
        return {r:finite_map(self.bus.sync_read(r,normalize=False)) for r in ('Torque_Enable','Operating_Mode','Present_Position','Goal_Position')}
    def check_ready(self,regs,position_mode):
        expected=self.mapping.cfg['calibration']
        for n in JOINTS:
            require(regs['Torque_Enable'][n]==1,'torque not enabled: '+n)
            require(regs['Operating_Mode'][n]==position_mode,'not position mode: '+n)
            p=regs['Present_Position'][n];g=regs['Goal_Position'][n];c=expected[n]
            require(c['range_min']+RAW_MARGIN<=p<=c['range_max']-RAW_MARGIN,'raw encoder margin: '+n)
            require(abs(p-g)<=5,'existing goal not aligned with feedback: '+n)
    def arm_for_jog(self,plan,position_mode):
        require(not self._armed,'session already armed')
        checked=self.mapping.plan(plan['start'],plan['joint'],plan['delta_deg'])
        require(checked==plan,'invalid arming plan')
        self.check_calibration();self.check_ready(self.registers(),position_mode)
        q=self.read()
        require(all(abs(q[n]-plan['start'][n])<=STATIC for n in JOINTS),'start changed at arming')
        self._pending=checked['goals_deg'].copy();self._position_mode=position_mode;self._armed=True
    def disarm(self):
        self._armed=False;self._pending=[];self._read_at=None
    def command(self,joint,value):
        require(self._armed and bool(self._pending),'not armed or plan exhausted')
        require(joint=='wrist_roll' and math.isfinite(value) and value==self._pending[0],'invalid or out-of-order single-joint command')
        require(self._read_at is not None and time.monotonic()-self._read_at<=MAX_IO/2,'no fresh feedback for command')
        # Consume before writing: a transport failure must not be retried here.
        self._pending.pop(0);self._read_at=None
        self.bus.sync_write('Goal_Position',{joint:float(value)},normalize=True)

def check_tracking(q,start,joint,last_goal):
    q=finite_map(q)
    for n in JOINTS:
        target=last_goal if n==joint else start[n]
        require(abs(q[n]-target)<= (TRACK if n==joint else STATIC),'tracking/non-target movement: '+n)

def execute_jog(adapter, mapping, plan, log, *, clock=time.monotonic, sleep=time.sleep):
    """Caller owns session, calibration/torque checks and explicit operator approval.
    A fault latches by unwinding; no compensating write or automatic torque-off.
    """
    start=plan['start'];joint=plan['joint'];goals=mapping.plan(start,joint,plan['delta_deg'])['goals_deg']
    require(goals==plan['goals_deg'],'plan differs from guarded reconstruction')
    last=start[joint];prev=finite_map(adapter.read());mapping.check_pose(prev)
    require(all(abs(prev[n]-start[n])<=STATIC for n in JOINTS),'start changed')
    prev_t=clock()
    for i,goal in enumerate(goals):
        sleep(DT)
        now=clock();require(DT-.002<=now-prev_t<=MAX_IO,'control timing fault; no catch-up')
        q=adapter.read();t=clock();mapping.check_pose(q);check_tracking(q,start,joint,last)
        require(t-prev_t<=MAX_IO,'stale feedback/control cycle')
        require(abs(q[joint]-prev[joint])<=10*(t-prev_t)+.20,'measured joint increment excessive')
        require(abs(goal-last)<=RATE*DT+1e-9 and abs(goal-q[joint])<=TRACK,'unsafe setpoint increment/relative target')
        log(dict(event='intent',step=i,feedback=q,target_deg=goal,time_s=t))
        require(clock()-t<=MAX_IO/2,'log delay before command')
        adapter.command(joint,goal)
        log(dict(event='write_returned',step=i,target_deg=goal,time_s=clock()))
        require(clock()-t<=MAX_IO,'write/log timeout (detected after return)')
        last=goal;prev=q;prev_t=t
    # Feedback-only settle, no further target writes.
    for _ in range(25):
        sleep(DT);q=adapter.read();t=clock();mapping.check_pose(q);check_tracking(q,start,joint,last)
        require(t-prev_t<=MAX_IO,'settle feedback timeout')
        require(abs(q[joint]-prev[joint])<=10*(t-prev_t)+.20,'measured joint increment excessive during settle')
        log(dict(event='settle',feedback=q,target_deg=last,time_s=t));prev=q;prev_t=t
    require(abs(prev[joint]-last)<=STATIC,'target not reached')
    return prev
