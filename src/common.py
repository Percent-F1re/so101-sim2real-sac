"""CLI, checkpoint contract, deterministic evaluation helpers."""
import argparse,csv,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from src.task import SCHEMA
from src.robustness import PROFILES
ROOT=Path(__file__).resolve().parents[1]
SCENE=ROOT/'envs/soarm101/scene_pickplace_native_v25.xml'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scene_digest(path):
    import xml.etree.ElementTree as ET
    p=Path(path);h=hashlib.sha256(p.read_bytes());tree=ET.parse(p)
    compiler=tree.find('compiler');meshdir=compiler.get('meshdir','') if compiler is not None else ''
    for file in sorted({m.get('file') for m in tree.findall('.//mesh') if m.get('file')}):
        h.update(file.encode());h.update((p.parent/meshdir/file).read_bytes())
    return h.hexdigest()


def env_args(p):
    p.add_argument('--task',choices=['lift','pickplace'],default='lift')
    p.add_argument('--home-config',help='Verified simulation-only alignment HOME JSON')
    p.add_argument('--scene',default=str(SCENE));p.add_argument('--controller',choices=['dls','qp'],default='dls')
    p.add_argument('--observation',choices=['state','rgb'],default='state');p.add_argument('--guard',choices=['align','none'],default='align')
    p.add_argument('--max-steps',type=int);p.add_argument('--xyz-step-mm',type=float,default=3.)
    p.add_argument('--random-xy',type=float,default=.005);p.add_argument('--target-direction',choices=['both','positive','negative'],default='both')
    p.add_argument('--rgb-transfer-margin-mm',type=float,default=0.,help='Opt-in extra RGB horizontal displacement before observed transfer; physical criterion unchanged')
    p.add_argument('--transfer-mm',type=float,default=50.);p.add_argument('--joint-speed',type=float,default=.8)
    p.add_argument('--width',type=int,default=320);p.add_argument('--height',type=int,default=240)
    p.add_argument('--disturbance',choices=PROFILES,default='nominal');p.add_argument('--device',default='auto')
    p.add_argument('--home-geometry',choices=['table-bound','legacy'],default='table-bound',help='Evaluation-only final descent geometry; checkpoint unchanged')
    p.add_argument('--home-descent-mode',choices=['nominal','adaptive'],default='nominal',help='Opt-in clearance-limited final descent inside original nominal Home tolerance')
    p.add_argument('--placement-mode',choices=['off','controlled','controlled-stable','controlled-stable-34'],default='off',help='V2.6.3 / V2.6.3.1 placement (simulation evaluation only)')
    p.add_argument('--rgb-release-experiment',choices=['off','diagnose','early-fixed','release-recovery'],default='off',help='Opt-in V2.6.1/V2.6.2 RGB release experiment')
    p.add_argument('--rgb-return-vision',choices=['stereo','fixed-cube'],default='stereo',help='Opt-in fixed camera silhouette fallback after release gate only')
    p.add_argument('--qp-position-weight',type=float,default=1.)
    p.add_argument('--qp-orientation-weight',type=float,default=.01)
    p.add_argument('--qp-regularization-weight',type=float,default=0.,help='Opt-in native PlaCo joint increment L2 weight; zero adds no task')
    p.add_argument('--qp-kp',type=float,default=5.);p.add_argument('--qp-kyaw',type=float,default=5.);p.add_argument('--qp-kr',type=float,default=3.)
    p.add_argument('--no-retreat',action='store_true');p.add_argument('--render',action='store_true')


def finish_args(a):
    if a.max_steps is None:a.max_steps=300 if a.task=='lift' else 600
    if not (a.max_steps>0 and 0<a.xyz_step_mm<=10 and 0<=a.random_xy<=.015 and 35<=a.transfer_mm<=60 and a.joint_speed>0 and min(a.width,a.height)>0):raise ValueError('invalid environment parameters')
    if not 0<=a.rgb_transfer_margin_mm<=5 or (a.observation=='state' and a.rgb_transfer_margin_mm!=0):raise ValueError('invalid RGB transfer margin')
    if a.home_descent_mode=='adaptive' and a.home_geometry!='table-bound':raise ValueError('adaptive descent requires table-bound geometry')
    from src.lerobot_qp_bridge import validate_settings
    validate_settings(a.qp_position_weight,a.qp_orientation_weight,a.qp_kp,a.qp_kyaw,a.qp_kr,getattr(a,'qp_regularization_weight',0.))
    return a


def make_env(a,*,online=False,home=False,render=None,controller=None,disturbance=None):
    from envs.soarm101_pickplace import SOArm101PickPlaceEnv
    from src.real_alignment import home_config
    return SOArm101PickPlaceEnv(task=a.task,scene_path=a.scene,controller=controller or a.controller,
      home_arm=home_config(a),
      evaluation_protocol=getattr(a,'protocol','custom'),
      guard=a.guard,observation_mode=a.observation,termination_mode='online' if online else 'physical',
      random_xy_range_m=a.random_xy,max_xyz_step_m=a.xyz_step_mm/1000,max_episode_steps=a.max_steps,
      transfer_distance_m=a.transfer_mm/1000,target_direction=a.target_direction,joint_speed_rad_s=a.joint_speed,
      width=a.width,height=a.height,disturbance=disturbance or a.disturbance,retreat=not a.no_retreat,
      qp_position_weight=a.qp_position_weight,qp_orientation_weight=a.qp_orientation_weight,qp_kp=a.qp_kp,qp_kyaw=a.qp_kyaw,qp_kr=a.qp_kr,qp_regularization_weight=getattr(a,'qp_regularization_weight',0.),
      rgb_release_experiment=getattr(a,'rgb_release_experiment','off'),
      placement_mode=getattr(a,'placement_mode','off'),
      return_home=home,home_descent_mode=getattr(a,'home_descent_mode','nominal'),rgb_return_vision=getattr(a,'rgb_return_vision','stereo'),home_geometry=getattr(a,'home_geometry','table-bound'),rgb_transfer_margin_m=getattr(a,'rgb_transfer_margin_mm',0.)/1000,render_mode='human' if (a.render if render is None else render) else None)


def contract(a):
    from src.real_alignment import home_config
    home = home_config(a)
    return dict(schema=SCHEMA,robot='soarm101',scene_sha256=scene_digest(a.scene),task=a.task,
        **({'home_arm_rad': home.tolist()} if home is not None else {}),
        observation=a.observation,controller=a.controller,guard=a.guard,xyz_step_mm=a.xyz_step_mm,
        joint_speed=a.joint_speed,width=a.width,height=a.height,transfer_mm=a.transfer_mm,
        max_steps=a.max_steps,random_xy=a.random_xy,target_direction=a.target_direction,retreat=not a.no_retreat,
        rgb_transfer_margin_mm=getattr(a,'rgb_transfer_margin_mm',0.),
        action='world_xyz_delta_and_absolute_native_jaw; -1/0/1 nominal 36/38/max mm',BC=False,expert_replay=False,weld=False)


def save(model,path,a):
    p=Path(path);model.save(str(p));meta=dict(config=contract(a),sha256=sha(p));p.with_suffix('.zip.json').write_text(json.dumps(meta,indent=2),encoding='utf8')



def load(path,a,*,allow_task=False,allow_observation=False,allow_controller=False):
    from stable_baselines3 import SAC
    from gymnasium import spaces
    from src.sb3_checkpoint_compat import install_numpy_pickle_compatibility
    p=Path(path);meta=json.loads(p.with_suffix('.zip.json').read_text(encoding='utf8'))
    if meta['sha256']!=sha(p):raise ValueError('checkpoint hash mismatch')
    c=meta['config'];expected=contract(a);skip={'max_steps','random_xy','target_direction','transfer_mm'}
    if ('home_arm_rad' in c) != ('home_arm_rad' in expected):raise ValueError('checkpoint HOME contract mismatch; supply matching --home-config')
    if allow_task:skip.add('task')
    if allow_observation:
        skip.add('observation')
        if c['observation']=='state' and a.observation=='rgb':skip.add('rgb_transfer_margin_mm')
    if allow_controller:
        if c.get('controller')!='dls' or a.controller not in ('dls','qp'):raise ValueError('cross-controller evaluation requires a DLS source')
        skip.add('controller')
    for k,v in expected.items():
        actual=c.get(k,0.) if k=='rgb_transfer_margin_mm' else c.get(k)
        if k not in skip and actual!=v:raise ValueError(f'checkpoint mismatch: {k}: {actual} != {v}')
    if not allow_task and c['task']!=a.task:raise ValueError('task mismatch')

    with zipfile.ZipFile(p) as z:
        checkpoint_data = json.loads(z.read("data"))

    for key, dim, low, high in [
        ("observation_space", 46, -np.inf, np.inf),
        ("action_space", 4, -1.0, 1.0),
    ]:
        meta = checkpoint_data[key]
        if tuple(meta["_shape"]) != (dim,):
            raise ValueError(f"Checkpoint shape mismatch: {key}")
        if np.dtype(meta["dtype"]) != np.dtype("float32"):
            raise ValueError(f"Checkpoint dtype mismatch: {key}")
        for field, expected in [("low", low), ("high", high)]:
            value = meta[field]
            if isinstance(value, str):
                value = np.fromstring(
                    value.strip("[]").replace(",", " "),
                    sep=" "
                )
            value = np.asarray(value)
            if value.shape != (dim,) or not np.all(value == expected):
                raise ValueError(f"Checkpoint bounds mismatch: {key}.{field}")

    install_numpy_pickle_compatibility()
    m = SAC.load(
        str(p),
        device=a.device,
        custom_objects={
            "observation_space": spaces.Box(
                -np.inf, np.inf, shape=(46,), dtype=np.float32
            ),
            "action_space": spaces.Box(
                -1.0, 1.0, shape=(4,), dtype=np.float32
            ),
        },
    )
    if m.observation_space.shape!=(46,) or m.action_space.shape!=(4,):raise ValueError('checkpoint spaces mismatch')
    return m,c


def new_out(path):
    out=Path(path)
    if out.exists() and any(out.iterdir()):raise ValueError(f'choose an empty output directory: {out}')
    out.mkdir(parents=True,exist_ok=True);return out


def append_csv(path,row):
    with Path(path).open('a',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(row));
        if f.tell()==0:w.writeheader()
        w.writerow(row)


def evaluate(model,env,a,episodes,seed,out=None,tag='eval',trace=False):
    rows=[];controller_rows=[]
    for i in range(episodes):
        k=seed+i;direction=1 if a.task=='lift' or a.target_direction=='positive' else -1 if a.target_direction=='negative' else (1 if i%2==0 else -1)
        try:obs,_=env.reset(seed=k,options={'target_y_sign':direction})
        except RuntimeError as exc:
            if 'Initial cube not visible/localizable' not in str(exc):raise
            state=env._physical_state()
            row=dict(seed=k,direction=direction,initial_observed_xyz='',initial_truth_xyz=json.dumps(state['cube_xyz_m'].tolist()),
              physical_success=False,online_success=False,unified_success=False,full_return_success=False,safe_full_return_success=False,
              lift=False,transfer=False,contact_ever=False,steps=0,reward=0.,reason='initial_tracking_lost',min_distance_mm=1000*env._grasp_distance(),
              max_rise_mm=0.,xy_error_mm=1000*state['cube_xy_error_m'],bilateral_steps=0,table_hits=0,nonjaw_hits=0,retreat_reason='not_entered',retreat_steps=0,
              home_success=False,return_steps=0,return_reason='not_entered',home_adaptive_used=False,home_final_error_mm=None,return_jaw_hits=0,return_max_cube_drift_mm=0.,guard_counts='{}',disturbance=json.dumps(env.disturbance.report()))
            rows.append(row)
            if out is not None:append_csv(out/(tag+'_episodes.csv'),row)
            continue
        total=0.;info={}
        initial=obs[27:30].copy();truth_initial=env._physical_state()['cube_xyz_m'].copy()
        for j in range(env.max_episode_steps):
            before=obs.copy();action,_=model.predict(obs,deterministic=True);obs,r,done,cut,info=env.step(action);total+=r
            if trace and out is not None:
                append_csv(out/(tag+'_frames.csv'),dict(seed=k,step=j+1,source=info['source'],raw_action=json.dumps(action.tolist()),applied_action=json.dumps(info['applied_action']),
                  observed_xyz=json.dumps(before[27:30].tolist()),next_observed_xyz=json.dumps(obs[27:30].tolist()),truth_xyz=json.dumps(info['cube_xyz_m']),
                  tcp_xyz=json.dumps(info['hand_xyz_m']),tcp_ref=json.dumps(env.hand_target.tolist()),contacts=json.dumps(info['contacts']),
                  camera_status=json.dumps(info['camera_status']),actor_observed_lift=bool(before[40]>.5),actor_observed_transfer=bool(before[41]>.5),observed_lift=bool(obs[40]>.5),observed_transfer=bool(obs[41]>.5),physical_lift=info['has_lifted'],physical_transfer=info['has_transferred'],guard_counts=json.dumps(info['guard_counts']),reason=info['termination_reason'],reward=r))
            if trace and out is not None and env.controller=='qp':
                with (out/(tag+'_qp_frames.jsonl')).open('a',encoding='utf8') as f:
                    f.write(json.dumps({"seed": k, "step": j+1, **env.controller_diagnostics(), "q_cmd_rad": env.q_cmd.tolist()})+'\n')
            if env.render_mode=='human':env.render()
            if done or cut:break
        physical=info['physical_success'];online=info['online_success'];unified=physical and (online if a.observation=='rgb' else True)
        row=dict(seed=k,direction=direction,initial_observed_xyz=json.dumps(initial.tolist()),initial_truth_xyz=json.dumps(truth_initial.tolist()),
          physical_success=physical,online_success=online,unified_success=unified,full_return_success=unified and info['home_success'],safe_full_return_success=unified and info['home_success'] and not info['table_hits'] and not info['nonjaw_hits'] and not info.get('return_jaw_hits',0) and info.get('return_max_cube_drift_mm',0.)<=5.,
          lift=info['has_lifted'],transfer=info['has_transferred'],contact_ever=info['contact_ever'],steps=j+1,reward=total,reason=info['termination_reason'],
          min_distance_mm=info['min_distance_mm'],max_rise_mm=info['max_rise_mm'],xy_error_mm=info['cube_xy_error_mm'],bilateral_steps=info['bilateral_steps'],
          table_hits=info['table_hits'],nonjaw_hits=info['nonjaw_hits'],retreat_reason=info['retreat_reason'],retreat_steps=info['retreat_steps'],
          home_success=info['home_success'],return_steps=info['return_steps'],return_reason=info['return_reason'],home_adaptive_used=info.get('home_adaptive_used',False),home_final_error_mm=info.get('home_final_error_mm'),return_jaw_hits=info.get('return_jaw_hits',0),return_max_cube_drift_mm=info.get('return_max_cube_drift_mm',0.),guard_counts=json.dumps(info['guard_counts']),disturbance=json.dumps(info['disturbance']))
        rows.append(row)
        diag=env.controller_diagnostics();controller_rows.append(diag)
        if out is not None:
            with (out/(tag+'_controller_episodes.jsonl')).open('a',encoding='utf8') as f:f.write(json.dumps(dict(seed=k,**diag))+'\n')
            append_csv(out/(tag+'_episodes.csv'),row)
            for check in getattr(env,'return_checks',[]):
                append_csv(out/(tag+'_return_checks.csv'),dict(seed=k,**{key:json.dumps(val) if isinstance(val,(list,dict)) else val for key,val in check.items()}))
            for frame in getattr(env,'return_vision_log',[]):
                with (out/(tag+'_return_vision.jsonl')).open('a',encoding='utf8') as f:f.write(json.dumps(dict(seed=k,**frame))+'\n')
            if getattr(env,'placement_log',[]):
                with (out/(tag+'_placement.jsonl')).open('a',encoding='utf8') as f:
                    for frame in env.placement_log:f.write(json.dumps(dict(seed=k,**frame))+'\n')
            if trace and getattr(env,'rgb_diagnostic_log',[]):
                with (out/(tag+'_rgb_diagnostics.jsonl')).open('a',encoding='utf8') as f:
                    for frame in env.rgb_diagnostic_log:f.write(json.dumps(dict(seed=k,**frame))+'\n')
    rate=lambda key:float(np.mean([r[key] for r in rows]))
    attempted=[r for r in rows if r['return_steps']>0]
    calls=sum(d.get('qp_calls',0) for d in controller_rows)
    runtime={k:v for k,v in (controller_rows[0] if controller_rows else {}).items() if k in ('controller','mujoco_version','qp_backend','qp_adapter','qp_constraint_reference','qp_regularization_weight','qp_regularization','lerobot_version','placo_version','qp_class','qp_source_sha256','urdf_sha256','qp_position_weight','qp_orientation_weight','qp_kp','qp_kyaw','qp_kr','qp_dt_s','qp_max_iters','fk_max_error_mm','fk_max_angle_deg')}
    return dict(controller_runtime=json.dumps(runtime),qp_calls=calls,qp_mean_solve_ms=sum(d.get('qp_total_ms',0) for d in controller_rows)/calls if calls else None,qp_max_solve_ms=max((d.get('qp_max_ms',0) for d in controller_rows),default=0.) if calls else None,qp_speed_bound_fraction=sum(d.get('qp_speed_bound_calls',0) for d in controller_rows)/calls if calls else None,episodes=len(rows),physical_success_rate=rate('physical_success'),online_success_rate=rate('online_success') if a.observation=='rgb' else None,
        unified_success_rate=rate('unified_success'),lift_rate=rate('lift'),transfer_rate=rate('transfer'),contact_rate=rate('contact_ever'),
        home_geometry=getattr(a,'home_geometry','table-bound'),home_descent_mode=getattr(a,'home_descent_mode','nominal'),home_adaptive_episode_count=sum(r['home_adaptive_used'] for r in rows),home_adaptive_success_count=sum(r['home_adaptive_used'] and r['home_success'] for r in rows),max_successful_home_error_mm=max((r['home_final_error_mm'] for r in rows if r['home_success'] and r['home_final_error_mm'] is not None),default=None),rgb_return_vision=getattr(a,'rgb_return_vision','stereo'),return_attempted_count=len(attempted),conditional_home_rate=float(np.mean([r['home_success'] for r in attempted])) if attempted else None,return_jaw_contact_episode_count=sum(r.get('return_jaw_hits',0)>0 for r in rows),max_return_cube_drift_mm=max(r.get('return_max_cube_drift_mm',0.) for r in rows),return_home_rate=rate('home_success'),full_return_rate=rate('full_return_success'),safe_full_return_rate=rate('safe_full_return_success'),false_online_success_count=sum(r['online_success'] and not r['physical_success'] for r in rows),mean_reward=rate('reward'),mean_max_rise_mm=rate('max_rise_mm'),
        mean_xy_error_mm=rate('xy_error_mm'),tracking_lost_rate=float(np.mean([r['reason'] in ('tracking_lost','initial_tracking_lost') for r in rows])))
