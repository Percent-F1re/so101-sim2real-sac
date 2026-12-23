"""V3.0.12: bounded continuous tabletop shadow. Never enables torque or writes motors."""
import argparse,hashlib,json,sys,time
from pathlib import Path
from collections import Counter
from urllib.parse import urlencode
import numpy as np
from tools.real_shadow_rerun_v3111 import camera
from tools.live_stereo_rerun_v311 import StereoStream,RerunPreview
from tools.capture_wrist_handeye_v309 import read_map
from tools.capture_pivot_v3101 import EXPECTED_CAL
from src.real_vision_bridge_v311 import (JOINTS,OFFSETS,LOW,HIGH,FK,read,sha,need,intrinsics,blue_center,ray,stereo,load_actor,shadow,GripperMapping,point)
from src.soarm101_native_geometry import NOMINAL_GRIPPER_RANGE
from src.tabletop_hybrid_v3111 import tabletop_ray
from src.continuous_shadow_v312 import SafetyStop,IsolatedAlarm,check_snapshot,interpolate,History,dynamic_obs,paired_ok


def dump(x):return json.dumps(x,allow_nan=False,ensure_ascii=False,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item() if isinstance(a,np.generic) else str(a))


def snapshot(bus,log,allow):
    s={}; start=time.monotonic()
    try:
        for reg in ('Torque_Enable','Operating_Mode','Status','Present_Temperature','Present_Voltage','Moving','Present_Position'):
            s[reg]=read_map(bus,reg)
        a=time.monotonic();s['feedback']=read_map(bus,'Present_Position',True);b=time.monotonic();s['feedback_stamp']=(a+b)/2
        s['Torque_Enable_end']=read_map(bus,'Torque_Enable')
        log({'event':'snapshot','snapshot':s,'read_ms':(time.monotonic()-start)*1000})
    except Exception as e:
        log({'event':'snapshot_fault','partial':s,'error':repr(e)})
        raise SafetyStop('communication/read fault: '+str(e)) from e
    check_snapshot(s,allow)
    return s


class TimedActor:
    def __init__(self,actor):self.actor=actor;self.ms=None
    def predict(self,*args,**kwargs):
        t=time.monotonic()
        try:return self.actor.predict(*args,**kwargs)
        finally:self.ms=(time.monotonic()-t)*1000


class Viewer(RerunPreview):
    def __init__(self,a):
        import rerun as rr
        import rerun.blueprint as rrb
        self.rr=rr;self.detector=blue_center;self.interval=1/a.preview_fps;self.last=-float('inf')
        self.recording=rr.RecordingStream('SO101_V312_continuous_shadow')
        bp=rrb.Blueprint(rrb.Vertical(rrb.Horizontal(rrb.Spatial2DView(name='Fixed camera',origin='/fixed'),rrb.Spatial2DView(name='Wrist camera',origin='/wrist')),rrb.Horizontal(rrb.TextDocumentView(name='Current cycle (read only)',origin='/status'),rrb.TimeSeriesView(name='Cycle timing (ms)',origin='/timing'))))
        self.recording.serve_grpc(grpc_port=a.grpc_port,default_blueprint=bp,server_memory_limit='128MB')
        rr.serve_web_viewer(web_port=a.web_port,open_browser=False)
        print('Rerun browser URL: http://localhost:'+str(a.web_port)+'/?'+urlencode({'url':f'rerun+http://localhost:{a.grpc_port}/proxy'}),flush=True)
    def cycle(self,row):
        lines=['READ ONLY / NO MOTOR COMMANDS',f"cycle {row['cycle']}  {row['status']}",f"source: {row.get('source','none')}",f"reason: {row.get('reason','-')}"]
        for key in ('cube_world_m','tcp_world_m'):
            if key in row:lines.append(key.replace('_m','_mm')+': '+str(np.round(np.array(row[key])*1000,2)))
        if 'ray_residual_mm' in row.get('vision',{}):lines.append('ray residual mm: %.3f'%row['vision']['ray_residual_mm'])
        if 'q_model_rad' in row:lines.append('q rad: '+str(np.round(row['q_model_rad'],3)))
        if 'velocity' in row:lines.append('measured dq rad/s: '+str(np.round(row['velocity']['dq'],3)))
        if 'shadow' in row:
            sh=row['shadow'];lines.append('SAC (candidate only): '+str(np.round(sh.get('action',[]),4)));lines.append('controller: '+sh.get('controller_status','-'))
            if 'reference_xyz_m' in sh:lines.append('guarded delta mm: '+str(np.round((np.asarray(sh['reference_xyz_m'])-np.asarray(row['tcp_world_m']))*1000,2)))
            for k in ('dls','qp'):
                if k in sh:lines.append(k+' rad/s: '+str(np.round(sh[k]['dq_rad_s'],3)))
                elif k+'_error' in sh:lines.append(k+' error: '+sh[k+'_error'])
        lines.append('compute cycle ms: %.1f'%row['cycle_ms'])
        self.recording.log('/status',self.rr.TextDocument('\n'.join(lines)))
        for k,v in row.get('timing_ms',{}).items():self.recording.log('/timing/'+k,self.rr.Scalars(float(v)))
        self.recording.log('/timing/cycle_compute',self.rr.Scalars(row['cycle_ms']))


def vision(retr,ok,t0,t2,fk,fixed,K1,D1,K2,D2,side,allow,row):
    if not all(ok) or not all(r[0] for r in retr):raise ValueError('camera_read')
    if t2-t0>.25:raise ValueError('host_pair_timeout')
    d1,d2=[blue_center(r[1]) for r in retr];row['detectors']=[d1[1],d2[1]];row['uv']=[None if d[0] is None else d[0].tolist() for d in (d1,d2)]
    # Require both detections even in fallback during this initial test.
    if d1[0] is None or d2[0] is None:raise ValueError('detector_rejected')
    T1,T2=fk.camera_transforms(fixed);origin=point(fk.T_WP,[0,0,fixed['table_z_m']]);normal=fk.T_WP[:3,2];lo=LOW-np.array([0,0,.005])
    r1=ray(d1[0],K1,D1,T1);p,diag=stereo(r1,ray(d2[0],K2,D2,T2),lo,HIGH);row['vision']=diag
    fp,fdiag=tabletop_ray(r1,origin,normal,side,lo,HIGH);row['fixed_tabletop']=fdiag
    if p is not None and abs(float(normal@(p-origin))-side/2)>.015:diag['reason']='stereo_not_tabletop';p=None
    if p is not None:source='stereo'
    elif allow and fp is not None:p=fp;source='fixed_tabletop'
    else:raise ValueError('no allowed fresh position: '+diag['reason']+' / '+fdiag['reason'])
    h=float(normal@(p-origin));return p,source,float(p[2]-h)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixed-camera',required=True);p.add_argument('--wrist-camera',required=True);p.add_argument('--fps',type=int,choices=[10,15,30],default=30)
    p.add_argument('--port',default='/dev/ttyACM0');p.add_argument('--id',default='my_follower')
    p.add_argument('--fixed-config',default='configs/aruco_height_v3102.json');p.add_argument('--alignment',default='configs/base_alignment_candidate_v310.json');p.add_argument('--wrist-intrinsics',default='configs/wrist_intrinsics_v309_candidate.json');p.add_argument('--gripper-config',default='configs/real_gripper_v302_candidate.json');p.add_argument('--scene',default='envs/soarm101/scene_pickplace_real_alignment.xml')
    p.add_argument('--model',required=True);p.add_argument('--target-world-mm',nargs=2,type=float,required=True);p.add_argument('--cube-side-mm',type=float,default=30);p.add_argument('--tabletop-fallback',action='store_true')
    p.add_argument('--hz',type=float,default=10);p.add_argument('--seconds',type=float,default=30);p.add_argument('--out',required=True)
    p.add_argument('--web-port',type=int,default=9090);p.add_argument('--grpc-port',type=int,default=9876);p.add_argument('--preview-fps',type=int,default=8)
    p.add_argument('--continue-gripper-alarm-diagnostics',action='store_true',help='Only isolated gripper Status=1: discard sample, stop after 3 consecutive or 5 total. No cause assumed.')
    return p


def run(a):
    need(a.fixed_camera!=a.wrist_camera and 1<=a.hz<=15 and 5<=a.seconds<=120 and 5<=a.cube_side_mm<=100,'invalid camera/rate/duration/cube')
    need(1<=a.web_port<=65535 and 1<=a.grpc_port<=65535 and a.web_port!=a.grpc_port and 1<=a.preview_fps<=30,'invalid viewer settings')
    target=np.asarray(a.target_world_mm)/1000;need(np.isfinite(target).all() and np.all(target>=LOW[:2]) and np.all(target<=HIGH[:2]),'target outside shadow workspace')
    paths=[a.fixed_config,a.alignment,a.wrist_intrinsics,a.gripper_config,a.scene];fixed,align,wrist=map(read,paths[:3]);need(fixed.get('hardware_motion_authorized') is False and align.get('hardware_motion_authorized') is False,'expected offline candidate configurations')
    handeye=Path('configs/wrist_handeye_candidate_v3091.json');expected=align.get('source_sha256',{}).get(handeye.name)
    if expected and handeye.is_file():need(sha(handeye)==expected,'wrist handeye hash mismatch')
    K1,D1=intrinsics(fixed);K2,D2=intrinsics(wrist);grip=GripperMapping.load(a.gripper_config);fk=FK(a.scene,align,False);actor,meta=load_actor(a.model,align['scene_digest']);actor=TimedActor(actor)
    need(sys.stdin.isatty(),'interactive terminal required');print('READ ONLY. All six torques already OFF; supported arm; stationary tabletop cube; hands clear during entire run. No other robot process. Verify camera identities. No grasp or transport.')
    need(input('Type READ-ONLY: ').strip()=='READ-ONLY','cancelled')
    try:from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    except ImportError:from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=a.port,id=a.id,use_degrees=True));bus=robot.bus
    cal={n:{k:int(getattr(c,k)) for k in ('id','drive_mode','homing_offset','range_min','range_max')} for n,c in robot.calibration.items()}
    need(hashlib.sha256(json.dumps(cal,sort_keys=True).encode()).hexdigest()==EXPECTED_CAL,'servo calibration differs from V309')
    out=Path(a.out).expanduser();out.mkdir(parents=True,exist_ok=False)
    (out/'metadata.json').write_text(dump(dict(schema='so101_v312_continuous_shadow',hardware_motion_authorized=False,command_count=0,arguments=vars(a),config_hashes={str(x):sha(x) for x in paths},model_meta=meta,scene_digest=align['scene_digest'],joint_offsets_deg=OFFSETS,model_substep_s=fk.dt,training_cube_mm=40,notes=['Tabletop-only, fixed plane height assumed, no grasp evidence.','Measured q/TCP/opening are command proxies; progress=0; no command accumulation, simulation step or hardware write.','Velocity filtered finite differences; history resets on invalidity, source switch and timing gap.','Host timestamps only; no exposure synchronization.','30 mm real cube differs from nominal 36/38/max jaw contract.','Gripper Status=1 is not decoded as undervoltage.'])))
    stream=qp=None;cams=[];counts=Counter();durations=[];starts=[];source_counts=Counter();reasons=Counter();stop_reason='setup incomplete';seq=0;alarms=consecutive=bad=0;hist=History(max_gap=max(.35,2.5/a.hz));start=None;cycle=0;viewer=None
    with (out/'cycles.jsonl').open('x') as cf,(out/'events.jsonl').open('x') as ef:
        def log(row):ef.write(dump(dict(row,monotonic_s=time.monotonic()))+'\n');ef.flush()
        try:
            bus.connect();need(all(v==0 for v in read_map(bus,'Torque_Enable').values()),'torque must already be off');need(bus.is_calibrated,'motor calibration mismatch')
            for device in (a.fixed_camera,a.wrist_camera):cams.append(camera(device,a.fps))
            viewer=Viewer(a);stream=StereoStream(cams,viewer);stream.start();stream.next_pair(0,time.monotonic())
            from src.lerobot_qp_bridge import LeRobotQPBridge
            print('Preview ready. Keep arm supported and cube on table. Enter=start continuous run, q=cancel.',flush=True)
            if input().strip().lower()!='':stop_reason='cancelled';return
            start=time.monotonic();deadline=start+a.seconds;next_tick=start;period=1/a.hz;stop_reason='duration complete'
            while time.monotonic()<deadline:
                wait=next_tick-time.monotonic()
                if wait>0:time.sleep(min(wait,max(0,deadline-time.monotonic())))
                t=time.monotonic()
                if t>=deadline:break
                cycle+=1;starts.append(t);row=dict(cycle=cycle,elapsed_s=t-start,status='rejected',hardware_motion_authorized=False,command_count=0,timing_ms={});fatal=None
                try:
                    s0=snapshot(bus,log,a.continue_gripper_alarm_diagnostics);ts=time.monotonic();row['timing_ms']['read_before']=(ts-t)*1000
                    seq,t0,t1,t2,ok,retr=stream.next_pair(seq,ts,timeout=.35);row['pair_seq']=seq;row['timing_ms']['camera_wait']=(time.monotonic()-ts)*1000
                    ts=time.monotonic();s1=snapshot(bus,log,a.continue_gripper_alarm_diagnostics);row['timing_ms']['read_after']=(time.monotonic()-ts)*1000
                    consecutive=0
                    if time.monotonic()-t2>.25:raise ValueError('camera pair stale')
                    stamp=(t0+t2)/2;q,g=interpolate(s0,s1,stamp,OFFSETS);hand,R=fk.update(q)
                    gap=grip.feedback_to_gap_mm(g)/1000;ang=grip.feedback_to_nominal_sim_rad(g);frac=(ang-NOMINAL_GRIPPER_RANGE[0])/(NOMINAL_GRIPPER_RANGE[1]-NOMINAL_GRIPPER_RANGE[0])
                    row.update(q_model_rad=q,tcp_world_m=hand,gripper_feedback=g,gripper_gap_mm=gap,frame_stamp=stamp,host_pair_ms=(t2-t0)*1000,feedback_bracket_ms=(s1['feedback_stamp']-s0['feedback_stamp'])*1000)
                    ts=time.monotonic();pos,source,table_z=vision(retr,ok,t0,t2,fk,fixed,K1,D1,K2,D2,a.cube_side_mm/1000,a.tabletop_fallback,row);row['timing_ms']['vision']=(time.monotonic()-ts)*1000
                    row.update(cube_world_m=pos,source=source,table_height_assumed=source=='fixed_tabletop');vel=hist.update(stamp,q,hand,pos,source)
                    if qp is None:
                        ts=time.monotonic()
                        try:qp=LeRobotQPBridge(fk)
                        except Exception as e:raise SafetyStop('QP initialization failed: '+str(e)) from e
                        row['timing_ms']['qp_init']=(time.monotonic()-ts)*1000;log({'event':'qp_settings','settings':qp.settings})
                    if vel is None:row.update(status='warmup',reason='need 3 consecutive fresh same-source samples')
                    else:
                        obs=dynamic_obs(q,hand,pos,target,gap,frac,table_z,a.cube_side_mm/1000,vel);row.update(obs46=obs,velocity=vel)
                        if time.monotonic()-stamp>.25:raise ValueError('observation stale before inference')
                        ts=time.monotonic();sh=shadow(fk,actor,obs,qp);row['timing_ms']['paired_compute']=(time.monotonic()-ts)*1000;row['shadow']=sh;row['timing_ms']['sac_predict']=actor.ms
                        if 'qp' in sh:row['timing_ms']['qp_solve']=qp.last['solve_ms']
                        if time.monotonic()-stamp>.35:raise ValueError('candidate stale after inference')
                        if paired_ok(sh):row['status']='paired_ok'
                        else:row.update(status='controller_rejected',reason=sh.get('dls_error',sh.get('qp_error',sh.get('controller_status','controller bound'))));hist.reset()
                except IsolatedAlarm as e:
                    hist.reset();alarms+=1;consecutive+=1;row.update(status='alarm_isolated',reason=str(e));
                    if consecutive>=3 or alarms>=5:fatal='gripper alarm limit reached'
                except ValueError as e:hist.reset();row['reason']=str(e)
                except Exception as e:hist.reset();row.update(status='fatal',reason=repr(e));fatal=str(e)
                row['cycle_ms']=(time.monotonic()-t)*1000;durations.append(row['cycle_ms']);counts[row['status']]+=1
                if 'reason' in row:reasons[row['reason']]+=1
                if row['status']=='paired_ok':source_counts[row['source']]+=1
                if row['status']=='paired_ok':bad=0
                elif row['status']!='warmup':bad+=1
                if bad>=10:fatal=fatal or '10 invalid cycles without a successful pair (warmup excluded)'
                cf.write(dump(row)+'\n');cf.flush()
                viewer.cycle(row)
                if cycle%10==1 or row['status'] in ('alarm_isolated','fatal') or fatal:print(f"cycle={cycle} {row['status']} source={row.get('source','-')} ms={row['cycle_ms']:.1f} reason={row.get('reason','-')}",flush=True)
                if fatal:raise SafetyStop(fatal)
                # No catch-up bursts: skip expired schedule slots.
                next_tick=t+period;now=time.monotonic()
                if now>next_tick:counts['overrun']+=1;next_tick=now
        except KeyboardInterrupt:stop_reason='operator Ctrl-C'
        except BaseException as e:stop_reason=repr(e);raise
        finally:
            run_elapsed=0 if start is None else time.monotonic()-start
            cleanup=[]
            for label,fn in [('qp',lambda:qp.close() if qp else None),('camera',lambda:stream.close() if stream else [c.release() for c in cams]),('bus',lambda:bus.disconnect(disable_torque=False) if bus.is_connected else None)]:
                try:fn()
                except Exception as e:cleanup.append(label+': '+repr(e))
            elapsed=0 if start is None else time.monotonic()-start
            summary=dict(hardware_motion_authorized=False,command_count=0,stop_reason=stop_reason,cycles=cycle,counts=dict(counts),reasons=dict(reasons),paired_sources=dict(source_counts),isolated_alarms=alarms,run_elapsed_s=run_elapsed,elapsed_including_cleanup_s=elapsed,observed_cycle_hz=(len(starts)-1)/(starts[-1]-starts[0]) if len(starts)>1 and starts[-1]>starts[0] else 0,cycle_ms={k:float(np.percentile(durations,p)) for k,p in [('p50',50),('p95',95),('max',100)]} if durations else {},cleanup_errors=cleanup)
            (out/'summary.json').write_text(dump(summary));print('SUMMARY:',dump(summary),flush=True);print('Saved:',out,'Keep mechanical support.',flush=True)

if __name__=='__main__':
    try:run(parser().parse_args())
    except Exception as e:print('STOP:',e,file=sys.stderr);sys.exit(1)
