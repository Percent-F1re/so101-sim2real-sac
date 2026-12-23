"""Static two-RGB-camera + six-axis feedback + SAC/DLS/QP shadow probe. Never commands hardware."""
import argparse,json,sys,time,hashlib,os
from pathlib import Path
import cv2
from tools.live_stereo_rerun_v311 import StereoStream,RerunPreview
from src.tabletop_hybrid_v3111 import tabletop_ray,select_static
import numpy as np
from tools.capture_wrist_handeye_v309 import snapshot,static_check,read_map,require,ImageRejected
from tools.capture_pivot_v3101 import EXPECTED_CAL
from src.real_vision_bridge_v311 import (JOINTS,OFFSETS,LOW,HIGH,FK,read,sha,need,intrinsics,blue_center,ray,stereo,static_median,observation,load_actor,shadow,GripperMapping,point)
from src.soarm101_native_geometry import NOMINAL_GRIPPER_RANGE

def camera(device,fps):
    cap=cv2.VideoCapture(device,cv2.CAP_V4L2)
    try:
        need(cap.isOpened(),'camera failed: '+device)
        for prop,val in [(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')),(cv2.CAP_PROP_FRAME_WIDTH,640),(cv2.CAP_PROP_FRAME_HEIGHT,480),(cv2.CAP_PROP_FPS,fps)]:cap.set(prop,val)
        codec=''.join(chr((int(cap.get(cv2.CAP_PROP_FOURCC))>>(8*i))&255) for i in range(4))
        need(codec=='MJPG' and (cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT))==(640,480) and abs(cap.get(cv2.CAP_PROP_FPS)-fps)<=1,'camera format mismatch: '+device)
        return cap
    except BaseException:cap.release();raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixed-camera',required=True);p.add_argument('--wrist-camera',required=True);p.add_argument('--fps',type=int,choices=[10,15,30],default=15)
    p.add_argument('--port',default='/dev/ttyACM0');p.add_argument('--id',default='my_follower')
    p.add_argument('--fixed-config',default='configs/aruco_height_v3102.json');p.add_argument('--alignment',default='configs/base_alignment_candidate_v310.json');p.add_argument('--wrist-intrinsics',default='configs/wrist_intrinsics_v309_candidate.json');p.add_argument('--gripper-config',default='configs/real_gripper_v302_candidate.json');p.add_argument('--scene',default='envs/soarm101/scene_pickplace_real_alignment.xml')
    p.add_argument('--model',help='trusted local frozen SO101 SAC .zip + .zip.json; omit for perception only');p.add_argument('--qp',action='store_true',help='also compute original PlaCo QP; requires compatible versions; no fallback')
    p.add_argument('--local-candidate',action='store_true',help='experimental V3104 local TCP/base correction, shadow only')
    p.add_argument('--target-world-mm',nargs=2,type=float,required=True,metavar=('X','Y'),help='target in policy WORLD, not physical base');p.add_argument('--cube-side-mm',type=float,default=30.)
    p.add_argument('--poses',type=int,default=3);p.add_argument('--out',required=True)
    p.add_argument('--web-port',type=int,default=9090);p.add_argument('--grpc-port',type=int,default=9876);p.add_argument('--preview-fps',type=int,default=8)
    p.add_argument('--tabletop-fallback',action='store_true',help='Allow fixed camera ray + assumed tabletop center plane, static shadow only')
    a=p.parse_args();need(a.fixed_camera!=a.wrist_camera,'two distinct cameras required');need(1<=a.poses<=12 and 5<=a.cube_side_mm<=100,'invalid poses or cube size');need(not a.qp or a.model,'--qp requires --model')
    need(1<=a.web_port<=65535 and 1<=a.grpc_port<=65535 and a.web_port!=a.grpc_port and 1<=a.preview_fps<=30,'invalid Rerun ports/preview fps')
    target=np.asarray(a.target_world_mm)/1000;need(np.isfinite(target).all() and np.all(target>=LOW[:2]) and np.all(target<=HIGH[:2]),'target outside shadow workspace')
    paths=[a.fixed_config,a.alignment,a.wrist_intrinsics,a.gripper_config,a.scene];fixed,align,wrist=map(read,paths[:3]);need(fixed.get('hardware_motion_authorized') is False and align.get('hardware_motion_authorized') is False,'expected offline candidate configurations')
    if align.get('source_sha256',{}).get('wrist_handeye_candidate_v3091.json') and Path('configs/wrist_handeye_candidate_v3091.json').is_file():
        need(sha('configs/wrist_handeye_candidate_v3091.json')==align['source_sha256']['wrist_handeye_candidate_v3091.json'],'wrist handeye source hash mismatch')
    K1,D1=intrinsics(fixed);K2,D2=intrinsics(wrist);grip=GripperMapping.load(a.gripper_config);fk=FK(a.scene,align,a.local_candidate)
    actor,meta=(load_actor(a.model,align['scene_digest']) if a.model else (None,None))
    need(sys.stdin.isatty(),'interactive terminal required');print('READ ONLY: all six torques already OFF, supported arm, no other robot process. Remove large ArUco paper; blue cube stationary on table. No grasp/transport. Verify camera identities. Target is policy world, not physical base.')
    need(input('Type READ-ONLY: ').strip()=='READ-ONLY','cancelled')
    try:from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    except ImportError:from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=a.port,id=a.id,use_degrees=True));bus=robot.bus
    cal={n:{k:int(getattr(c,k)) for k in ('id','drive_mode','homing_offset','range_min','range_max')} for n,c in robot.calibration.items()}
    need(hashlib.sha256(json.dumps(cal,sort_keys=True).encode()).hexdigest()==EXPECTED_CAL,'servo calibration differs from V309')
    out=Path(a.out).expanduser();out.mkdir(parents=True,exist_ok=False)
    metadata=dict(schema='so101_real_shadow_v3111',hardware_motion_authorized=False,command_count=0,static_only=True,config_hashes={str(x):sha(x) for x in paths},scene_digest=align['scene_digest'],model_meta=meta,local_candidate=a.local_candidate,arguments=vars(a),joint_offsets_deg=OFFSETS.tolist(),cube_training_side_mm=40,actual_cube_side_mm=a.cube_side_mm,notes=['No actual contact sensors; table proximity proxy only; lift/transfer false for tabletop pre-grasp.','Zero velocities and progress, measured q/hand used as command/reference proxies; not dynamic policy rollout.','Camera host timestamps are not exposure synchronization.','TCP and calibration candidates not validated for motion.', 'Optional fixed tabletop fallback assumes cube remains on table, is not independently measured height, and is never used for physical motion.','Training jaw contract 36/38/max mm cannot securely grip 30 mm cube without separate adaptation.'])
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf8')
    cams=[];stream=None;qp=None;accepted=attempts=0;completed=False
    with (out/'events.jsonl').open('x',encoding='utf8') as f:
        def log(row):f.write(json.dumps(dict(row,monotonic_s=time.monotonic()),allow_nan=False)+'\n');f.flush()
        try:
            bus.connect();require(all(v==0 for v in read_map(bus,'Torque_Enable').values()),'torque must already be off');require(bus.is_calibrated,'motor calibration mismatch')
            for device in (a.fixed_camera,a.wrist_camera):cams.append(camera(device,a.fps))
            preview=RerunPreview(a.web_port,a.grpc_port,a.preview_fps,blue_center)
            stream=StereoStream(cams,preview);stream.start()
            stream.next_pair(0,time.monotonic())
            while accepted<a.poses:
                cmd=input(f'Pose {accepted+1}/{a.poses}: stationary tabletop cube, supported arm, hands clear. Enter=capture, q=finish: ').strip().lower()
                if cmd=='q':break
                if cmd:continue
                attempts+=1;folder=out/f'attempt_{attempts:03d}';folder.mkdir();row={'event':'attempt','attempt':attempts,'hardware_motion_authorized':False,'command_count':0}
                try:
                    s0=snapshot(bus,log);q=np.deg2rad(np.array([s0['feedback'][n] for n in JOINTS[:5]])+OFFSETS);hand,R=fk.update(q)
                    gap=grip.feedback_to_gap_mm(s0['feedback']['gripper'])/1000;gangle=grip.feedback_to_nominal_sim_rad(s0['feedback']['gripper']);frac=(gangle-NOMINAL_GRIPPER_RANGE[0])/(NOMINAL_GRIPPER_RANGE[1]-NOMINAL_GRIPPER_RANGE[0])
                    T1,T2=fk.camera_transforms(fixed);plane_origin=point(fk.T_WP,[0,0,fixed['table_z_m']]);normal=fk.T_WP[:3,2]
                    points=[];fixed_points=[];frames=[];lo=LOW-np.array([0,0,.005])
                    row.update(q_model_rad=q.tolist(),feedback=s0['feedback'],tcp_world_m=hand.tolist(),T_world_fixed=T1.tolist(),T_world_wrist=T2.tolist(),table_plane_origin_world_m=plane_origin.tolist(),table_plane_normal_world=normal.tolist(),object_workspace_low_m=lo.tolist(),object_workspace_high_m=HIGH.tolist())
                    seq=0;not_before=time.monotonic()
                    for i in range(5):
                        seq,t0,t1,t2,ok,retr=stream.next_pair(seq,not_before)
                        not_before=t2
                        diag=dict(event='frame',attempt=attempts,index=i,stream_pair_seq=seq,host_grab_ms=(t1-t0)*1000,host_pair_ms=(t2-t0)*1000,detectors=[],uv=[],image_files=[])
                        det=[]
                        for j,name in enumerate(('fixed','wrist')):
                            success,img=retr[j]
                            if not success or img is None or not img.size:
                                det.append((None,'camera_read',None));continue
                            path=folder/f'{name}_{i:02d}.png'
                            if not cv2.imwrite(str(path),img):raise OSError('image write failed: '+str(path))
                            diag['image_files'].append(path.name)
                            try:d=blue_center(img)
                            except ValueError as e:d=(None,'detector_error: '+str(e),None)
                            det.append(d);overlay=img.copy()
                            if d[2] is not None:
                                path=folder/f'{name}_mask_{i:02d}.png'
                                if not cv2.imwrite(str(path),d[2]):raise OSError('image write failed: '+str(path))
                            if d[0] is not None:cv2.circle(overlay,tuple(np.rint(d[0]).astype(int)),5,(0,255,255),2)
                            cv2.putText(overlay,d[1][:70],(8,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1,cv2.LINE_AA)
                            path=folder/f'{name}_overlay_{i:02d}.png'
                            if not cv2.imwrite(str(path),overlay):raise OSError('image write failed: '+str(path))
                        diag['detectors']=[d[1] for d in det];diag['uv']=[d[0].tolist() if d[0] is not None else None for d in det]
                        u,v=det[0][0],det[1][0]
                        if not all(ok) or not all(x[0] for x in retr):diag['reason']='camera_read'
                        elif t2-t0>.25:diag['reason']='host_pair_timeout'
                        else:
                            r1=ray(u,K1,D1,T1) if u is not None else None
                            if r1 is not None:
                                fp,fquality=tabletop_ray(r1,plane_origin,normal,a.cube_side_mm/1000,lo,HIGH)
                                diag['fixed_tabletop']=fquality
                                if fp is not None:fixed_points.append(fp)
                            if r1 is None or v is None:diag['reason']='detector_rejected'
                            else:
                                pos,quality=stereo(r1,ray(v,K2,D2,T2),lo,HIGH);diag.update(quality)
                                if pos is not None:
                                    h=float(normal@(pos-plane_origin))
                                    diag['stereo_height_above_table_mm']=h*1000
                                    if abs(h-a.cube_side_mm/2000)<=.015:
                                        points.append(pos);diag['position_world_m']=pos.tolist()
                                    else:diag['reason']='stereo_not_tabletop'
                        frames.append(diag);log(diag)
                        res=diag.get('ray_residual_mm');candidate=diag.get('position_world_m',diag.get('candidate_xyz_m'))
                        print(f"  Pair {i+1}/5: fixed={det[0][1]}, wrist={det[1][1]}, stereo={diag.get('reason','unknown')}, residual_mm={res}, stereo_xyz_m={candidate}, fixed_tabletop={diag.get('fixed_tabletop')}",flush=True)
                    row['valid_pairs']=len(points);row['valid_fixed_tabletop_pairs']=len(fixed_points);row['frames']=frames
                    s1=snapshot(bus,log);static_check([s0,s1]);pos,spread,source,count=select_static(points,fixed_points,a.tabletop_fallback)
                    row.update(position_source=source,selected_pairs=count,table_height_assumed=source=='fixed_tabletop')
                    # Test the pre-grasp assumption against transformed physical table at the observed XY.
                    plane_origin=point(fk.T_WP,[0,0,fixed['table_z_m']]);normal=fk.T_WP[:3,2]
                    height=float(normal@(pos-plane_origin));need(abs(height-a.cube_side_mm/2000)<=.015,'not consistent with stationary tabletop cube')
                    table_z=float(pos[2]-height);obs=observation(q,hand,pos,target,gap,frac,table_z,a.cube_side_mm/1000)
                    row.update(status='accepted',q_model_rad=q.tolist(),feedback=s0['feedback'],tcp_world_m=hand.tolist(),tcp_rotation=R.tolist(),T_world_fixed=T1.tolist(),T_world_wrist=T2.tolist(),cube_world_m=pos.tolist(),height_above_table_mm=height*1000,spread_mm=spread*1000,valid_pairs=len(points),obs46=obs.tolist(),gripper_gap_mm=gap*1000)
                    if actor is not None:
                        if a.qp and qp is None:
                            try:
                                from src.lerobot_qp_bridge import LeRobotQPBridge
                                qp=LeRobotQPBridge(fk)
                            except Exception as e:row['qp_init_error']=str(e)
                        try:row['shadow']=shadow(fk,actor,obs,qp)
                        except Exception as e:row['shadow_error']=str(e)
                    accepted+=1;print('Saved',accepted,'source',source,'cube world mm',np.round(pos*1000,2),'spread mm',round(spread*1000,2),flush=True)
                except (ImageRejected,ValueError) as e:row.update(status='rejected',reason=str(e));print('REJECTED:',e,flush=True)
                log(row);(folder/'result.json').write_text(json.dumps(row,indent=2,allow_nan=False),encoding='utf8')
                if row.get('status')=='rejected':
                    print(f"  Valid stereo pairs: {row.get('valid_pairs','not captured')}/5; fixed tabletop pairs: {row.get('valid_fixed_tabletop_pairs','not captured')}/5",flush=True)
                    print('  Debug images/results:',folder.resolve(),flush=True)
            completed=accepted==a.poses
        finally:
            if qp is not None:qp.close()
            if stream is not None:stream.close()
            else:
                for cap in cams:cap.release()
            if bus.is_connected:bus.disconnect(disable_torque=False)
            (out/'summary.json').write_text(json.dumps(dict(accepted=accepted,attempts=attempts,complete=completed,hardware_motion_authorized=False,command_count=0),indent=2),encoding='utf8')
    print('Saved:',out,'Keep mechanical support.')
if __name__=='__main__':
    try:main()
    except (RuntimeError,ValueError,OSError,KeyboardInterrupt) as e:print('STOP:',e,file=sys.stderr);sys.exit(1)
