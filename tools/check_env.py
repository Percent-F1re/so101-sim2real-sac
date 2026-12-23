"""Short physical/vision diagnostic. No model training or replay collection."""
import argparse,json
import numpy as np
from src.common import env_args,finish_args,make_env,new_out,evaluate
from src.soarm101_native_geometry import angle_for_gap_m
from src.evaluation_protocol import evaluation_args, parse_evaluation_args

class Diagnostic:
    def __init__(self,env):self.env=env;self.last=-1;self.reset()
    def reset(self):self.phase='align';self.hold=0;self.pick=None;self.near=0;self.close_xy=None
    def predict(self,obs,deterministic=True):
        e=self.env
        if e.step_count==0:self.reset()
        h=e._pose()[0];p=np.asarray(obs[27:30],float);ref=e.hand_target
        pick=np.r_[p[:2],.12];top=pick+np.array([0,0,.05]);gap=.038
        close=e.action_for_gripper_angle(angle_for_gap_m(gap,e.gripper_closed,e.gripper_open));a3=1.;step=e.max_xyz_step_m
        if self.phase=='align':
            goal=top;cap=.003
            if np.linalg.norm(h-goal)<.005:self.phase='descend'
        elif self.phase=='descend':
            goal=pick;cap=.001
            if np.linalg.norm(h-goal)<.004 and np.linalg.norm(h-ref)<.004:
                self.close_xy=h[:2].copy();self.phase='close';self.hold=0
        elif self.phase=='close':
            goal=np.r_[self.close_xy,.12];cap=.001;a3=close;self.hold+=1
            if self.hold>=5 and obs[44]>.5 and obs[45]>.5:self.phase='lift'
        elif self.phase=='lift':
            goal=np.r_[self.close_xy,.17];a3=close;cap=.003
            if obs[40]>.5 and e.task=='pickplace':self.phase='carry'
        elif self.phase=='carry':
            err=e.target_xy-p[:2];dz=.165-p[2];a3=close;cap=.0015
            goal=h+np.r_[err if p[2]>=.15 else [0,0],dz]
            self.near=self.near+1 if np.linalg.norm(err)<.009 and p[2]>.15 and obs[41]>.5 else 0
            if self.near>=3:self.phase='place'
        elif self.phase=='place':
            err=e.target_xy-p[:2];goal=h+np.r_[err,.12-p[2]];a3=close;cap=.001
            if np.linalg.norm(err)<.012 and abs(p[2]-.12)<.0025:self.phase='release'
        else:goal=h.copy();cap=.001;a3=1.
        delta=np.clip(goal-ref,-cap,cap);return np.r_[np.clip(delta/step,-1,1),a3].astype(np.float32),None

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);env_args(p);p.add_argument('--episodes',type=int,default=4);p.add_argument('--seed',type=int,default=52000);p.add_argument('--out',required=True)
    evaluation_args(p,checkpoint=False);p.set_defaults(trace=True);a=finish_args(parse_evaluation_args(p,argv))
    if a.episodes<1 or (a.online and a.observation!='rgb') or (a.return_home and (a.task!='pickplace' or a.no_retreat)):p.error('invalid options')
    out=new_out(a.out);env=make_env(a,home=a.return_home,online=a.online)
    try:r=evaluate(Diagnostic(env),env,a,a.episodes,a.seed,out,tag='diagnostic',trace=a.trace)
    finally:env.close()
    r['diagnostic_only']=True;r['protocol']=a.protocol;r['args']=vars(a);(out/'summary.json').write_text(json.dumps(r,indent=2),encoding='utf8');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
