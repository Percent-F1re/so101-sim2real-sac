"""Train Lift then single-actor PickPlace; optional State->RGB SAC adaptation.
No demonstrations, BC, or expert replay. All replay from the actor's own actions.
"""
import argparse,json
import numpy as np
from src.common import env_args,finish_args,make_env,contract,save,load,new_out,evaluate,append_csv


def transfer_actor(model,source,source_config,task):
    import torch
    model.actor.load_state_dict(source.actor.state_dict())
    # Goal fields were zero during Lift. Make new-task initial policy exactly
    # invariant to those newly active fields, then allow SAC to learn them.
    if source_config['task']=='lift' and task=='pickplace':
        first=next(x for x in model.actor.latent_pi.modules() if isinstance(x,torch.nn.Linear))
        if first.in_features!=46:raise ValueError('expected standard 46D MLP')
        with torch.no_grad():first.weight[:,[36,37,41]]=0.
    # Preserve deterministic mean, limit exploration variance initially.
    with torch.no_grad():
        model.actor.log_std.weight.zero_();model.actor.log_std.bias.fill_(-2.3)


def prefill(model,env,n,seed):
    rng=np.random.default_rng(seed);obs,_=env.reset(seed=seed);count=0;successes=0
    for _ in range(n):
        a,_=model.predict(obs,deterministic=True);a=np.clip(a+rng.normal(0,.08,4),-1,1).astype(np.float32)
        nxt,r,done,cut,info=env.step(a);done_any=done or cut
        model.replay_buffer.add(obs[None],nxt[None],a[None],np.array([r],np.float32),np.array([done_any]),[{'TimeLimit.truncated':bool(cut and not done)}])
        obs=nxt
        if done_any:
            count+=1;successes+=int(info['physical_success']);obs,_=env.reset()
    return dict(prefill_steps=n,completed_episodes=count,physical_successes=successes)


def warm_critic(model,n):
    import torch as th
    import torch.nn.functional as F
    from stable_baselines3.common.utils import polyak_update
    for _ in range(n):
        d=model.replay_buffer.sample(model.batch_size,env=None)
        with th.no_grad():
            a,lp=model.actor.action_log_prob(d.next_observations)
            q=th.cat(model.critic_target(d.next_observations,a),dim=1).min(dim=1,keepdim=True).values
            y=d.rewards+(1-d.dones)*model.gamma*(q-model.ent_coef_tensor*lp.reshape(-1,1))
        loss=.5*sum(F.mse_loss(q,y) for q in model.critic(d.observations,d.actions))
        model.critic.optimizer.zero_grad();loss.backward();model.critic.optimizer.step()
        polyak_update(model.critic.parameters(),model.critic_target.parameters(),model.tau)


def main():
    p=argparse.ArgumentParser(description=__doc__);env_args(p)
    p.add_argument('--steps',type=int);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--pretrained');p.add_argument('--eval-frequency',type=int,default=10000);p.add_argument('--eval-episodes',type=int,default=10);p.add_argument('--eval-seed',type=int,default=23000)
    p.add_argument('--learning-rate',type=float);p.add_argument('--learning-starts',type=int,default=2000);p.add_argument('--prefill',type=int,default=3000);p.add_argument('--critic-warmup',type=int,default=500)
    a=finish_args(p.parse_args());a.steps=a.steps if a.steps is not None else (150000 if a.task=='lift' else 500000)
    if a.controller!='dls':p.error('This same-Actor experiment trains only under DLS; QP is evaluation-only')
    if min(a.steps,a.eval_frequency,a.eval_episodes)<=0 or a.learning_starts<0 or a.prefill<0 or a.critic_warmup<0: p.error('invalid training budget')
    if a.pretrained and a.prefill<256:p.error('warm start requires at least 256 autonomous prefill steps')
    if a.task=='pickplace' and not a.pretrained: print('[warning] full task from scratch; normally use --pretrained Lift checkpoint')
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    out=new_out(a.out);(out/'checkpoints').mkdir()
    (out/'config.json').write_text(json.dumps(dict(args=vars(a),contract=contract(a),algorithm='SAC'),indent=2),encoding='utf8')
    train=val=prep=None
    try:
        train=Monitor(make_env(a,render=False),str(out/'monitor.csv'),info_keywords=('physical_success','has_lifted','has_transferred','contact_ever','max_rise_mm','termination_reason'))
        val=make_env(a,render=False,disturbance='nominal')
        lr=a.learning_rate or (1e-4 if a.pretrained else 3e-4)
        model=SAC('MlpPolicy',train,learning_rate=lr,buffer_size=300000,learning_starts=0 if a.pretrained else a.learning_starts,
                  batch_size=256,tau=.005,gamma=.99,train_freq=(1,'step'),gradient_steps=1,ent_coef=.02 if a.pretrained else 'auto',
                  policy_kwargs={'net_arch':[256,256]},seed=a.seed,device=a.device,verbose=1)
        if a.pretrained:
            source,c=load(a.pretrained,a,allow_task=True,allow_observation=True)
            if (c['task'],a.task) not in [('lift','lift'),('lift','pickplace'),('pickplace','pickplace')]:raise ValueError('unsupported source task')
            if c['observation']=='rgb' and a.observation=='state':raise ValueError('RGB->State warm start not supported')
            transfer_actor(model,source,c,a.task);save(model,out/'initial_model.zip',a)
            prep=make_env(a,render=False);stats=prefill(model,prep,a.prefill,a.seed+70000);prep.close();prep=None
            (out/'prefill.json').write_text(json.dumps(stats,indent=2),encoding='utf8');print('[autonomous prefill]',stats,flush=True)
            warm_critic(model,a.critic_warmup)
        class Validation(BaseCallback):
            def __init__(self):super().__init__();self.best=None;self.last=-1
            def check(self):
                step=int(self.num_timesteps)
                if step==self.last:return
                self.last=step;report=evaluate(self.model,val,a,a.eval_episodes,a.eval_seed,out,f'validation_{step}')
                append_csv(out/'evaluation.csv',dict(steps=step,**report))
                key=(report['physical_success_rate'],report['transfer_rate'] if a.task=='pickplace' else report['lift_rate'],report['lift_rate'],report['contact_rate'],report['mean_reward'])
                if self.best is None or key>self.best:self.best=key;save(self.model,out/'best_model.zip',a)
                save(self.model,out/'checkpoints'/f'step_{step}.zip',a)
                print(f'[validation] step={step} physical={report["physical_success_rate"]:.1%} lift={report["lift_rate"]:.1%} transfer={report["transfer_rate"]:.1%}',flush=True)
            def _on_training_start(self):self.check()
            def _on_step(self):
                if self.num_timesteps%a.eval_frequency==0:self.check()
                return True
            def _on_training_end(self):self.check()
        try:model.learn(total_timesteps=a.steps,callback=Validation())
        except KeyboardInterrupt:
            save(model,out/'interrupted_model.zip',a);print('Interrupted: saved current checkpoint; best_model retained.',flush=True);return
        save(model,out/'final_model.zip',a)
    finally:
        for e in (prep,val,train):
            if e is not None:e.close()

if __name__=='__main__':main()
