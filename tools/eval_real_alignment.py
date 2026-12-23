"""Paired frozen historical actor on rotated-base simulation (NOT legacy-rgb)."""
import argparse,copy,json,csv,traceback
from pathlib import Path
import numpy as np
from src.real_alignment import MODEL_SHA, ORIGINAL_SCENE_SHA, check_scene_pair, home_config
from src.common import env_args,finish_args,make_env,load,new_out,evaluate,append_csv,contract,sha,scene_digest,SCENE
from src.evaluation_protocol import audit_pairs
from src.lerobot_qp_bridge import QP_ADAPTER


def main():
    p=argparse.ArgumentParser(description=__doc__);env_args(p)
    p.set_defaults(task='pickplace',scene=str(SCENE.with_name('scene_pickplace_real_alignment.xml')),device='cpu',max_steps=600,rgb_transfer_margin_mm=None,qp_position_weight=1.,qp_orientation_weight=.0003,qp_regularization_weight=.0003,qp_kp=5.,qp_kyaw=5.,qp_kr=3.,home_geometry='table-bound',home_descent_mode='adaptive',rgb_return_vision='fixed-cube')
    p.add_argument('--model',default='results/pickplace_dls_state/best_model.zip');p.add_argument('--original-scene',default=str(SCENE));p.add_argument('--out',required=True);p.add_argument('--episodes',type=int,default=20);p.add_argument('--seed',type=int,default=71000);p.add_argument('--no-trace',action='store_true')
    a=p.parse_args();a.protocol='custom';a.profiles=['nominal'];a.online=a.observation=='rgb';a.return_home=True;a.trace=not a.no_trace
    if a.rgb_transfer_margin_mm is None:a.rgb_transfer_margin_mm=2. if a.observation=='rgb' else 0.
    a=finish_args(a)
    if a.task!='pickplace' or a.controller!='dls' or a.guard!='align' or a.no_retreat or a.disturbance!='nominal' or a.episodes<1 or a.seed<0 or a.render or not a.home_config:p.error('Requires paired nominal PickPlace, DLS source, verified --home-config, no render')
    if QP_ADAPTER!='command_anchored_v124':raise RuntimeError('Unexpected QP adapter')
    if sha(a.model)!=MODEL_SHA:raise ValueError('Historical checkpoint digest mismatch')
    digest=check_scene_pair(a.original_scene,a.scene);q=home_config(a)
    # The historical loader validates every original checkpoint field against
    # its actual original scene. Only the evaluation environment is changed.
    source_args=copy.copy(a);source_args.scene=a.original_scene;source_args.home_config=None
    model,source=load(a.model,source_args,allow_observation=a.observation=='rgb')
    if (source.get('controller'),source.get('observation'),source.get('scene_sha256'))!=('dls','state',ORIGINAL_SCENE_SHA):raise ValueError('Expected historical state DLS source')
    src=contract(source_args);dst=contract(a)
    diff={k:dict(source=src.get(k),evaluation=dst.get(k)) for k in set(src)|set(dst) if src.get(k)!=dst.get(k)}
    if set(diff)!={'scene_sha256','home_arm_rad'}:raise RuntimeError(f'Unexpected transfer contract delta: {diff}')
    out=new_out(a.out);config=dict(experiment='rotated_base_new_home_frozen_actor',protocol='custom',args=vars(a),checkpoint_sha256=sha(a.model),source_checkpoint_config=source,source_validation_contract=src,evaluation_contract=dst,explicit_cross_scene_delta=diff,scene_sha256=digest,home_config_sha256=sha(a.home_config),home_arm_rad=q.tolist(),policy_action_transform='identity_world_xyz_delta',actor_weights='same frozen actor',hardware=False)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    (out/'home_config_used.json').write_bytes(Path(a.home_config).read_bytes())
    initial={};stage='init';controller=None
    try:
        # Additional full observation and reset-state pairing check on each
        # actually evaluated reset, beyond the canonical CSV pair audit.
        for controller in ('dls','qp'):
            stage='construct';env=make_env(a,controller=controller,online=a.online,home=True,render=False)
            try:
                raw_reset=env.reset
                def audited_reset(*args,**kwargs):
                    seed=kwargs.get('seed');key=int(seed);obs=None;error=None
                    try:obs,info=raw_reset(*args,**kwargs)
                    except RuntimeError as exc:
                        if 'Initial cube not visible/localizable' not in str(exc):raise
                        error=exc
                    rec=dict(qpos=env.data.qpos.tolist(),qvel=env.data.qvel.tolist(),ctrl=env.data.ctrl.tolist(),q_cmd=env.q_cmd.tolist(),home_xyz=env.home_xyz.tolist(),R_target=env.R_target.tolist(),target_xy=env.target_xy.tolist(),obs=None if obs is None else obs.tolist())
                    with (out/f'{controller}_initial_states.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(seed=key,**rec),allow_nan=False)+'\n')
                    if controller=='dls':initial[key]=rec
                    else:
                        ref=initial[key];diffs={}
                        for k,v in rec.items():
                            if v is None or ref[k] is None:
                                diffs[k]=0. if v is None and ref[k] is None else float('inf')
                            else:diffs[k]=float(np.max(np.abs(np.asarray(v)-np.asarray(ref[k]))))
                        if any(not np.isfinite(x) or x>1e-7 for x in diffs.values()):raise RuntimeError(f'Paired reset mismatch seed={key}: {diffs}')
                    if error is not None:raise error
                    return obs,info
                env.reset=audited_reset
                stage='evaluate';r=evaluate(model,env,a,a.episodes,a.seed,out,f'{controller}_nominal',trace=a.trace)
                row=dict(controller=controller,profile='nominal',model_sha256=MODEL_SHA,**r);append_csv(out/'summary.csv',row);print(row,flush=True)
            finally:env.close()
        stage='pair_audit';audit_pairs(out,a)
        records={}
        for c in ('dls','qp'):
            with (out/f'{c}_nominal_episodes.csv').open(newline='',encoding='utf8') as f:records[c]={int(r['seed']):r for r in csv.DictReader(f)}
        success=lambda r:r['unified_success'].lower()=='true'
        counts=dict(both_success=0,dls_only=0,qp_only=0,both_fail=0)
        for k in sorted(records['dls']):
            d=success(records['dls'][k]);q=success(records['qp'][k]);counts['both_success' if d and q else 'dls_only' if d else 'qp_only' if q else 'both_fail']+=1
        paired=dict(counts,episodes_per_controller=a.episodes,complete=True,paired_reset_tolerance=1e-7,scope='nominal simulation transfer; not historical or real-robot data')
        (out/'paired_outcomes.json').write_text(json.dumps(paired,indent=2),encoding='utf8');print(paired)
    except Exception as exc:
        (out/'failure.json').write_text(json.dumps(dict(stage=stage,controller=controller,error=str(exc),traceback=traceback.format_exc(),complete=False),indent=2),encoding='utf8');raise
    finally:
        if sha(a.model)!=MODEL_SHA:raise RuntimeError('Checkpoint unexpectedly changed')
if __name__=='__main__':main()
