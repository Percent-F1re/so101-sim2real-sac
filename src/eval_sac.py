import argparse,json
from src.common import env_args,finish_args,make_env,load,new_out,evaluate,contract,sha

from src.evaluation_protocol import evaluation_args, parse_evaluation_args, validate_frozen_checkpoint

def main(argv=None):
    p=argparse.ArgumentParser(description='Independent full evaluation; use --online for RGB-only termination');env_args(p)
    p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.add_argument('--episodes',type=int,default=50);p.add_argument('--seed',type=int,default=42000)
    evaluation_args(p);a=finish_args(parse_evaluation_args(p,argv))
    if a.episodes<1 or (a.online and a.observation!='rgb') or (a.return_home and (a.task!='pickplace' or a.no_retreat)):p.error('invalid evaluation options')
    validate_frozen_checkpoint(a)
    model,source=load(a.model,a,allow_observation=a.cross_observation,allow_controller=a.cross_controller);out=new_out(a.out)
    env=make_env(a,online=a.online,home=a.return_home)
    try:r=evaluate(model,env,a,a.episodes,a.seed,out,trace=a.trace)
    finally:env.close()
    r.update(protocol=a.protocol,args=vars(a),config=contract(a),source_config=source,checkpoint_sha256=sha(a.model),termination='online' if a.online else 'physical',return_home=a.return_home)
    (out/'summary.json').write_text(json.dumps(r,indent=2),encoding='utf8');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
