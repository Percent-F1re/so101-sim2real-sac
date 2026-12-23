"""Controller-only nominal tracking probe; no SAC and no demonstrations/replay.
Uses the same native scene and open gripper; never commands a grasp.
Randomized (default): one shared scenario per seed, fixed home pose.
Fixed: original six-waypoint benchmark for regression checks.
"""
import argparse,json,hashlib
import numpy as np
from src.common import env_args,finish_args,make_env,new_out,append_csv
from src.control import bounded_reference
from src.soarm101_dls import yaw_error_rad


def scenario_parameters(seed, random_xy_m, trajectory):
    """Draw once, independent of either controller's internal RNG."""
    if not np.isfinite(random_xy_m) or random_xy_m < 0:
        raise ValueError('random_xy_m must be finite and nonnegative')
    rng = np.random.default_rng(seed)
    cube_offset = rng.uniform(-random_xy_m, random_xy_m, size=2)
    if trajectory == 'fixed':
        shift, y_span, x_span, z_drop, z_offset, direction = [0., 0.], .035, .020, .015, 0., 1
    else:
        shift = rng.uniform(-.004, .004, size=2).tolist()
        y_span = float(rng.uniform(.030, .035))
        x_span = float(rng.uniform(.016, .020))
        z_drop = float(rng.uniform(.012, .015))
        z_offset = float(rng.uniform(-.005, 0.))
        direction = int(rng.choice([-1, 1]))
    return dict(seed=int(seed), trajectory=trajectory,
                cube_xy_offset_m=cube_offset.tolist(),
                xy_shift_m=shift, y_span_m=y_span, x_span_m=x_span,
                z_drop_m=z_drop, z_offset_m=z_offset,
                direction=direction)


def make_points(home, low, high, params):
    """Six targets near the original elevated trajectory; no low descent."""
    home, low, high = map(lambda x: np.asarray(x, dtype=float), (home, low, high))
    c = home[:2] + np.asarray(params['xy_shift_m'])
    z = min(.22, float(high[2]) - .01) + params['z_offset_m']
    s, y, x = params['direction'], params['y_span_m'], params['x_span_m']
    points = np.array([np.r_[c, z], np.r_[c + [0, s*y], z],
                       np.r_[c + [0, -s*y], z], np.r_[c + [s*x, 0], z],
                       np.r_[c + [-s*x, 0], z - params['z_drop_m']],
                       np.r_[home[:2], z]])
    if not np.isfinite(points).all() or np.any(points < low) or np.any(points > high):
        raise ValueError('scenario goals outside workspace; no silent clipping')
    return points


def initial_state(env):
    """Audit only; never feeds object truth into controller targets."""
    return dict(qpos=env.data.qpos.tolist(), qvel=env.data.qvel.tolist(),
                ctrl=env.data.ctrl.tolist(), q_cmd=env.q_cmd.tolist(),
                home_xyz_m=env.home_xyz.tolist(), hand_target_m=env.hand_target.tolist(),
                R_target=env.R_target.tolist(), cube_xyz_m=env.data.xpos[env.cube].tolist(),
                target_xy_m=env.target_xy.tolist(), workspace_low_m=env.workspace_low.tolist(),
                workspace_high_m=env.workspace_high.tolist(),
                gripper_target=float(env.gripper_target), time_s=float(env.data.time),
                dt_s=float(env.dt), control_dt_s=float(env.control_dt))


def scenario_id(scenario):
    return hashlib.sha256(json.dumps(scenario, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf8')).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf8')


def main():
    p=argparse.ArgumentParser(description=__doc__);env_args(p)
    p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=60000)
    p.add_argument('--controllers',nargs='+',choices=['dls','qp'],default=['dls','qp'])
    p.add_argument('--trajectory', choices=['randomized','fixed'], default='randomized')
    a=finish_args(p.parse_args())
    if a.seed < 0: p.error('seed must be nonnegative')
    if len(set(a.controllers)) != len(a.controllers): p.error('duplicate controllers')
    if a.disturbance!='nominal':p.error('tracking calibration uses nominal dynamics')
    # Deliberate diagnostic isolation; no RGB or actor required here.
    a.observation='state';a.rgb_transfer_margin_mm=0.
    out=new_out(a.out);reports=[];solve_error=False
    params=None;scenario=None;sid=None;first_state=None;initial_states={};pair_checks={}
    pair_tol=1e-10
    settings=dict(vars(a));settings.pop('controller',None)
    settings['controllers']=list(a.controllers)
    def save_summary(complete):
        write_json(out/'summary.json',dict(seed=a.seed,settings=settings,
                   scenario_id=sid,scenario=scenario,initial_states=initial_states,
                   initial_state_checks=pair_checks,initial_state_atol=pair_tol,
                   paired_initial_state_verified=(len(a.controllers)==2 and len(pair_checks)==1 and all(v['matched'] for v in pair_checks.values())),
                   run_complete=complete,all_legs_completed=(len(reports)==len(a.controllers) and all(r['completed_legs']==6 and not r['aborted'] for r in reports)),results=reports))
    for name in a.controllers:
        env=make_env(a,controller=name,render=a.render)
        rows=[];aborted=False;leg_results=[];failure=None
        try:
            if params is None:
                params=scenario_parameters(a.seed,env.random_xy_range_m,a.trajectory)
            # The motion sign is shared; the lift task has a fixed target sign.
            target_sign=1 if env.task=='lift' else params['direction']
            reset_options=dict(xy_offset=params['cube_xy_offset_m'],target_y_sign=target_sign)
            env.reset(seed=a.seed,options=reset_options)
            state=initial_state(env);initial_states[name]=state
            if scenario is None:
                points=make_points(env.home_xyz,env.workspace_low,env.workspace_high,params)
                scenario=dict(**params,reset_options=reset_options,
                              goals_xyz_m=points.tolist(),home_xyz_m=env.home_xyz.tolist(),
                              reference_speed_m_s=.05,max_ticks_per_leg=180,
                              settle_ticks=25,settle_position_tol_m=.004,settle_speed_tol_rad_s=.10)
                sid=scenario_id(scenario)
                first_state=state
                write_json(out/'scenario.json',dict(scenario_id=sid,**scenario))
            else:
                # Do not regenerate the goals using the second controller's home.
                diffs={k:float(np.max(np.abs(np.asarray(v)-np.asarray(first_state[k]))))
                       for k,v in state.items()}
                matched=all(np.isfinite(d) and d<=pair_tol for d in diffs.values())
                pair_checks[name]=dict(reference_controller=a.controllers[0],matched=matched,max_abs_differences=diffs)
                if not matched:
                    save_summary(False)
                    raise RuntimeError('Paired reset mismatch; see summary.json; second trajectory not run')
            points=np.asarray(scenario['goals_xyz_m'],dtype=float)
            if np.any(points<env.workspace_low) or np.any(points>env.workspace_high):
                raise RuntimeError('Shared goals outside controller workspace')
            write_json(out/'initial_states.json',initial_states)
            for leg,goal in enumerate(points):
                reached=False;settle=0
                for tick in range(180):
                    hand,R=env._pose();delta=goal-env.hand_target;n=np.linalg.norm(delta)
                    delta*=min(1.,.05*env.control_dt/max(n,1e-12))
                    env.hand_target=bounded_reference(env.hand_target,hand,delta,env.workspace_low,env.workspace_high)
                    env.gripper_target=env.gripper_open
                    try:
                        table,nonjaw=env._advance()
                    except RuntimeError:
                        bridge=getattr(env,'qp_bridge',None)
                        if name!='qp' or bridge is None or bridge.failure is None:raise
                        failure=dict(bridge.failure,leg=leg,tick=tick,goal_xyz=goal.tolist(),seed=a.seed,scenario_id=sid)
                        (out/'qp_failure.json').write_text(json.dumps(failure,indent=2),encoding='utf8')
                        # Some physics substeps of this tick may have completed.
                        # Do not treat the incomplete tick as a successful sample.
                        hand,_=env._pose();final=float(np.linalg.norm(hand-goal))
                        aborted=True;solve_error=True;break
                    hand,R=env._pose()
                    err=float(np.linalg.norm(hand-env.hand_target));final=float(np.linalg.norm(hand-goal));_,f,m=env._cube_contacts()
                    at_ref=np.linalg.norm(env.hand_target-goal)<1e-6
                    settle=settle+1 if at_ref and final<=.004 and np.linalg.norm(env.data.qvel[env.arm_dof_ids])<=.10 else 0
                    row=dict(controller=name,seed=a.seed,scenario_id=sid,leg=leg,tick=tick,phase='hold' if at_ref else 'move',tcp_xyz=json.dumps(hand.tolist()),ref_xyz=json.dumps(env.hand_target.tolist()),goal_xyz=json.dumps(goal.tolist()),ref_error_mm=err*1000,goal_error_mm=final*1000,yaw_error_deg=float(np.degrees(yaw_error_rad(R))),axis_error_deg=float(np.degrees(np.arccos(np.clip(R[:,2]@env.R_target[:,2],-1,1)))),joint_peak_speed_rad_s=float(np.max(np.abs(env.data.qvel[env.arm_dof_ids]))),table_hit=bool(table),nonjaw_hit=bool(nonjaw),cube_jaw_contact=bool(f or m),actuator_force_nm=json.dumps(env.data.actuator_force[env.actuator_ids[:5]].tolist()),controller_diag=json.dumps(env.controller_diagnostics()))
                    measured=env.data.qpos[env.arm_qpos_ids].copy();cmd=env.q_cmd.copy()
                    row.update(measured_outside_rad=float(np.max(np.maximum(np.maximum(env.qlo-measured,measured-env.qhi),0.))),command_outside_rad=float(np.max(np.maximum(np.maximum(env.qlo-cmd,cmd-env.qhi),0.))),command_gap_rad=float(np.max(np.abs(cmd-measured))))
                    rows.append(row);append_csv(out/(name+'_tracking.csv'),row)
                    if a.render:env.render()
                    if table or nonjaw or f or m:aborted=True;break
                    if settle>=25:reached=True;break
                leg_results.append(dict(leg=leg,completed=reached,goal_xyz=goal.tolist(),final_error_mm=1000*final,ticks=tick+1,reason='qp_error' if failure is not None else 'contact' if aborted else 'reached' if reached else 'timeout'))
                if aborted or not reached:aborted=True;break
            holds=[r for r in rows if r['phase']=='hold'];ends=[r for i,r in enumerate(rows) if i==len(rows)-1 or rows[i+1]['leg']!=r['leg']]
            reports.append(dict(controller=name,seed=a.seed,scenario_id=sid,aborted=aborted,completed_legs=sum(x['completed'] for x in leg_results),legs=leg_results,samples=len(rows),mean_ref_error_mm=float(np.mean([r['ref_error_mm'] for r in rows])) if rows else None,max_ref_error_mm=max((r['ref_error_mm'] for r in rows),default=None),mean_hold_error_mm=float(np.mean([r['goal_error_mm'] for r in holds])) if holds else None,max_end_goal_error_mm=max((r['goal_error_mm'] for r in ends),default=None),max_abs_yaw_error_deg=max((abs(r['yaw_error_deg']) for r in rows),default=None),max_axis_error_deg=max((r['axis_error_deg'] for r in rows),default=None),sampled_max_measured_outside_rad=max((r['measured_outside_rad'] for r in rows),default=None),sampled_max_command_outside_rad=max((r['command_outside_rad'] for r in rows),default=None),sampled_max_command_gap_rad=max((r['command_gap_rad'] for r in rows),default=None),sampled_max_joint_speed_rad_s=max((r['joint_peak_speed_rad_s'] for r in rows),default=None),contact_abort=any(r['table_hit'] or r['nonjaw_hit'] or r['cube_jaw_contact'] for r in rows),diagnostics=env.controller_diagnostics(),failure_file="qp_failure.json" if failure is not None else None))
        finally:
            env.close()
        save_summary(False)
    save_summary(True)
    print(json.dumps(reports,indent=2))
    if solve_error:
        print('QP failed: exact input saved to qp_failure.json; no fallback.')
        raise SystemExit(1)
if __name__=='__main__':main()
