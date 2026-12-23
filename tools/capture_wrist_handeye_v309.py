"""Read-only static pose/image collection. No robot motion or torque commands."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

JOINTS = ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
BOARD = (9,6)

class Stop(RuntimeError):
    pass

class ImageRejected(RuntimeError):
    pass

def require(ok, reason):
    if not ok:
        raise Stop(reason)

def read_map(bus, reg, normalize=False):
    data = bus.sync_read(reg, normalize=normalize, num_retry=0)
    require(set(data)==set(JOINTS), 'incomplete register: '+reg)
    values = {n:float(data[n]) for n in JOINTS}
    require(all(math.isfinite(v) for v in values.values()), 'nonfinite register: '+reg)
    if not normalize:
        require(all(v==int(v) for v in values.values()), 'noninteger register: '+reg)
        return {n:int(v) for n,v in values.items()}
    return values

def guard(s):
    for n in JOINTS:
        require(s['Torque_Enable'][n]==0, 'torque must already be off: '+n)
        require(s['Operating_Mode'][n]==0, 'not position mode: '+n)
        require(s['Status'][n]==0, 'servo alarm: '+n)
        require(0<s['Present_Temperature'][n]<=45, 'temperature guard: '+n)
        require(s['Present_Voltage'][n]>0, 'invalid voltage: '+n)
        require(s['Moving'][n]==0, 'not static: '+n)
        require(0<=s['Present_Position'][n]<=4095, 'raw position out of range: '+n)

def snapshot(bus, log):
    s={}; t=time.monotonic()
    try:
        for r in ('Torque_Enable','Operating_Mode','Status','Present_Temperature','Present_Voltage','Moving','Present_Position'):
            s[r]=read_map(bus,r)
        s['feedback']=read_map(bus,'Present_Position',True)
        s['Torque_Enable_end']=read_map(bus,'Torque_Enable')
        log({'event':'snapshot','snapshot':s,'read_ms':(time.monotonic()-t)*1000})
        guard(s)
        require(all(v==0 for v in s['Torque_Enable_end'].values()),'torque changed during read')
    except BaseException as e:
        log({'event':'snapshot_fault','partial_snapshot':s,'error':repr(e)})
        raise
    return s

def static_check(samples):
    for n in JOINTS:
        v=[s['Present_Position'][n] for s in samples]
        if max(v)-min(v)>1:
            raise ImageRejected('pose drift >1 tick: '+n)

def detect(frame):
    if frame is None or frame.shape!=(480,640,3):
        raise ImageRejected('invalid image shape, expected 640x480 BGR')
    b,g,r=cv2.split(frame.astype(np.int16))
    if np.mean((g>80)&(g>r+50)&(g>b+50))>.30:
        raise ImageRejected('green frame')
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    ok,c=cv2.findChessboardCornersSB(gray,BOARD,flags=cv2.CALIB_CB_NORMALIZE_IMAGE|cv2.CALIB_CB_EXHAUSTIVE)
    if not ok or len(c)!=54:
        raise ImageRejected('54 inner corners not detected')
    return c.reshape(54,2).astype(np.float64)

def stable_corners(corners):
    c=corners[0]; aligned=[c]
    for v in corners[1:]:
        if np.mean((v[::-1]-c)**2)<np.mean((v-c)**2):
            v=v[::-1]
        aligned.append(v)
    diff=np.asarray(aligned)-c
    rms=float(np.sqrt(np.mean(np.sum(diff**2,axis=2))))
    if rms>1.0:
        raise ImageRejected(f'corner motion RMS {rms:.3f} px >1.0 px')
    return rms, aligned

def camera_frame(cap):
    # Drain a few frames after the operator has stopped moving the arm.
    frame=None
    for _ in range(5):
        ok,img=cap.read()
        if ok and img is not None: frame=img
    if frame is None:
        raise ImageRejected('camera frame unavailable')
    return frame

def collect_pose(bus,cap,log):
    samples=[]; corners=[]; first_image=None
    for _ in range(3):
        samples.append(snapshot(bus,log))
        frame=camera_frame(cap)
        c=detect(frame)
        if first_image is None:first_image=frame.copy()
        corners.append(c)
        samples.append(snapshot(bus,log))
    static_check(samples)
    rms, aligned=stable_corners(corners)
    return first_image, {'snapshots':samples,'corners_uv_first':corners[0].tolist(),
                         'corners_uv_repeat_aligned':[v.tolist() for v in aligned],
                         'corner_repeat_rms_px':rms,
                         'corner_order':'OpenCV order of saved image; resolve physical origin using visible board mark',
                         'feedback_first':samples[0]['feedback'],
                         'raw_ticks_first':samples[0]['Present_Position']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',default='/dev/ttyACM0');p.add_argument('--id',default='my_follower')
    p.add_argument('--camera',default='/dev/video0');p.add_argument('--fps',type=int,choices=[10,15,30],default=30)
    p.add_argument('--square-mm',type=float,required=True)
    p.add_argument('--poses',type=int,default=15);p.add_argument('--out',required=True)
    a=p.parse_args()
    require(math.isfinite(a.square_mm) and a.square_mm>0,'invalid measured square size')
    require(1<=a.poses<=30,'poses must be 1..30')
    require(sys.stdin.isatty(),'interactive terminal required')
    print('Read-only collection. Arm mechanically supported; all six torques ALREADY off; no other robot process. Use only a safe supported repositioning procedure. Hands clear and arm static for each capture. Fixed target must not move.')
    require(input('Type READ-ONLY to start: ').strip()=='READ-ONLY','cancelled')
    try:
        from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=a.port,id=a.id,use_degrees=True))
    require(bool(robot.calibration),'local calibration missing')
    calibration={n:{k:int(getattr(c,k)) for k in ('id','drive_mode','homing_offset','range_min','range_max')} for n,c in robot.calibration.items()}
    require(set(calibration)==set(JOINTS),'calibration joint set mismatch')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    bus=robot.bus;cap=None;count=0;accepted=[]
    with (out/'poses.jsonl').open('x',encoding='utf-8') as f:
        def log(x):
            f.write(json.dumps(dict(x,time_monotonic_s=time.monotonic()),allow_nan=False)+'\n');f.flush()
        log({'event':'start','hardware_motion_authorized':False,'command_count':0})
        try:
            # Deliberately avoid robot.connect(), robot.configure(), send_action(), and torque APIs.
            bus.connect()
            initial=read_map(bus,'Torque_Enable');log({'event':'initial_torque','values':initial})
            require(all(v==0 for v in initial.values()),'all six torque states must already be 0')
            require(bus.is_calibrated,'motor calibration mismatch')
            cap=cv2.VideoCapture(a.camera,cv2.CAP_V4L2)
            require(cap.isOpened(),'cannot open wrist camera')
            cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480);cap.set(cv2.CAP_PROP_FPS,a.fps)
            fc=int(cap.get(cv2.CAP_PROP_FOURCC));codec=''.join(chr((fc>>(8*i))&255) for i in range(4))
            require(codec=='MJPG','MJPG format not accepted')
            meta={'camera':a.camera,'codec':codec,'requested_fps':a.fps,'reported_fps':cap.get(cv2.CAP_PROP_FPS),
                  'image_size_wh':[640,480],'pattern_inner_corners':list(BOARD),'square_mm':a.square_mm,
                  'port':a.port,'robot_id':a.id,'calibration':calibration,
                  'calibration_sha256':hashlib.sha256(json.dumps(calibration,sort_keys=True).encode()).hexdigest(),
                  'feedback_units':'arm: LeRobot degrees; gripper: LeRobot normalized units; raw encoder ticks also recorded',
                  'hardware_motion_authorized':False,'command_count':0,'opencv_version':cv2.__version__}
            (out/'metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
            print('Camera:',a.camera,'codec:',codec,'fps:',meta['reported_fps'])
            for _ in range(10): cap.read()
            while count<a.poses:
                cmd=input(f'Pose {count+1:02d}/{a.poses}: supported, static, all 54 corners and origin mark visible; hands clear. Enter=capture, q=finish: ').strip().lower()
                if cmd=='q':break
                if cmd:continue
                try:
                    img,data=collect_pose(bus,cap,log)
                except ImageRejected as e:
                    log({'event':'pose_rejected','error':str(e)});print('REJECTED:',e);continue
                # Warn of nearly repeated arm configurations; diversity needs later FK checks.
                q=np.array([data['feedback_first'][n] for n in JOINTS[:-1]])
                nearest=min((float(np.max(np.abs(q-old))) for old in accepted),default=None)
                if nearest is not None and nearest<5:
                    print('NOTE: pose similar to previous one; vary orientation for subsequent poses.')
                name=f'pose_{count+1:02d}.png'
                require(cv2.imwrite(str(out/name),img),'cannot save image')
                log(dict(event='pose',index=count+1,image=name,nearest_prior_arm_delta_deg=nearest,**data))
                accepted.append(q);count+=1
                print(f'Saved {name}; 54 corners; repeat RMS {data["corner_repeat_rms_px"]:.3f} px')
            log({'event':'result','accepted_poses':count,'hardware_motion_authorized':False,'command_count':0})
            print(f'Collected {count} poses. No hand-eye transform solved yet.')
        except BaseException as e:
            log({'event':'aborted','error':repr(e),'accepted_poses':count,'command_count':0});raise
        finally:
            try:
                if cap is not None:cap.release()
            finally:
                if bus.is_connected:bus.disconnect(disable_torque=False)
                print('Serial closed without deliberate torque change. Keep mechanical support.')

if __name__=='__main__':
    try:main()
    except (RuntimeError,ValueError,OSError,KeyboardInterrupt) as e:
        print('STOP:',e,file=sys.stderr);sys.exit(1)
