"""Paired seed DLS/LeRobot-PlaCo QP-IK same actor evaluation and robustness ablations."""
import argparse,json
from src.common import env_args,finish_args,make_env,load,new_out,evaluate,append_csv,contract,sha
from src.robustness import PROFILES
from src.evaluation_protocol import evaluation_args, parse_evaluation_args, validate_frozen_checkpoint, audit_pairs

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);env_args(p)
    p.add_argument('--model',required=True)
    p.add_argument('--out',required=True);p.add_argument('--episodes',type=int,default=50);p.add_argument('--seed',type=int,default=50000)
    p.add_argument('--profiles',nargs='+',choices=PROFILES,default=['nominal'])
    evaluation_args(p,paired=True);a=finish_args(parse_evaluation_args(p,argv))
    if len(set(a.profiles))!=len(a.profiles):p.error('duplicate profiles')
    if a.episodes<=0 or (a.online and a.observation!='rgb') or (a.return_home and (a.task!='pickplace' or a.no_retreat)):p.error('invalid evaluation options')
    if a.observation=='state' and 'vision' in a.profiles:p.error('vision profile requires RGB observation')
    if a.task!='pickplace' and 'target_xy' in a.profiles:p.error('target_xy profile requires pickplace')
    # Load exactly once under the DLS contract; never train or load an alternate Actor.
    if a.controller!='dls':p.error('The comparison source must be the DLS checkpoint; both controllers run automatically')
    path=a.model
    validate_frozen_checkpoint(a)
    model,source=load(path,a,allow_observation=a.cross_observation)
    out=new_out(a.out);results=[]
    settings=vars(a).copy();settings.pop('controller')
    (out/'config.json').write_text(json.dumps(dict(args=settings,controllers=['dls','qp'],source_config=source,checkpoint_sha256=sha(path),source_mode='same_actor',seed_protocol='identical seeds and directions',scene_sha256=contract(a)['scene_sha256']),indent=2),encoding='utf8')
    for controller in ('dls','qp'):
        a.controller=controller
        for profile in a.profiles:
            env=make_env(a,online=a.online,home=a.return_home,render=False,disturbance=profile)
            try:r=evaluate(model,env,a,a.episodes,a.seed,out,f'{controller}_{profile}',trace=a.trace)
            finally:env.close()
            row=dict(controller=controller,profile=profile,model_sha256=sha(path),**r);results.append(row);append_csv(out/'summary.csv',row);print(row,flush=True)
    audit_pairs(out,a)
if __name__=='__main__':main()
