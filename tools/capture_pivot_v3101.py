"""Read-only static pivot capture; no camera or motion commands."""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
from tools.capture_wrist_handeye_v309 import JOINTS, require, read_map, snapshot, static_check, ImageRejected
EXPECTED_CAL='4bd5216def12a07b0e4637dbaf54ed83632ebd83d77ae0c77c15d70e61ba609a'
SCENE='3af8b05e12bd84c0b22bcfe13ac468ed89c8b5f69725485d2c873fd3d0fd3b90'
OFFSETS=[0,0,0,0,-90]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',default='/dev/ttyACM0');p.add_argument('--id',default='my_follower');p.add_argument('--out',required=True);p.add_argument('--probe-label',default='A');a=p.parse_args()
    require(sys.stdin.isatty(),'interactive terminal required')
    print('All six torques ALREADY off; mechanically supported arm, fixed probe and target. No force on target. No other robot process. Hands clear for read. No motion commands.')
    require(input('Type READ-ONLY: ').strip()=='READ-ONLY','cancelled')
    try:
        from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=a.port,id=a.id,use_degrees=True));bus=robot.bus
    cal={n:{k:int(getattr(c,k)) for k in ('id','drive_mode','homing_offset','range_min','range_max')} for n,c in robot.calibration.items()}
    require(hashlib.sha256(json.dumps(cal,sort_keys=True).encode()).hexdigest()==EXPECTED_CAL,'calibration differs from V309 session')
    out=Path(a.out).expanduser();out.mkdir(parents=True,exist_ok=False)
    data=dict(schema='so101_pivot_capture_v3101',hardware_motion_authorized=False,physical_validation_complete=False,scene_digest_expected=SCENE,joint_names=list(JOINTS[:-1]),mapping_offsets_deg=OFFSETS,calibration=cal,probe_label=a.probe_label,poses=[],complete=False)
    def save():
        tmp=out/'measurements.tmp';tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,out/'measurements.json')
    save()
    with (out/'events.jsonl').open('x') as f:
        def log(x): f.write(json.dumps(dict(x,time_monotonic_s=time.monotonic()),allow_nan=False)+'\n');f.flush()
        try:
            print('Connecting serial...',flush=True);bus.connect();require(all(v==0 for v in read_map(bus,'Torque_Enable').values()),'all six torques must already be off');require(bus.is_calibrated,'motor calibration mismatch');print('Serial ready.',flush=True)
            gap=None
            while len(data['poses'])<8:
                i=len(data['poses'])+1
                cmd=input(f'Pose {i}/8 ({"fit" if i<=6 else "holdout"}): same fixed point, supported, static, hands clear. Enter=capture, q=finish: ').strip().lower()
                if cmd=='q':break
                if cmd:continue
                samples=[]
                for _ in range(3):
                    samples.append(snapshot(bus,log));time.sleep(.1)
                try: static_check(samples)
                except ImageRejected as e: print('REJECTED:',e);continue
                ticks=samples[0]['Present_Position'];g=ticks['gripper']
                if gap is not None and abs(g-gap)>2: print('REJECTED: gripper opening changed >2 ticks; check fixture');continue
                fb=samples[0]['feedback'];q=[math.radians(fb[n]+off) for n,off in zip(JOINTS[:-1],OFFSETS)]
                if any(max(abs(v-w) for v,w in zip(q,r['q_model_rad']))<math.radians(3) for r in data['poses']):print('REJECTED: almost duplicate joint pose; change approach orientation');continue
                if gap is None:gap=g
                data['poses'].append(dict(index=i,role='fit' if i<=6 else 'holdout',q_model_rad=q,feedback_first=fb,raw_ticks_first=ticks,snapshots=samples));data['complete']=len(data['poses'])==8;save();print('Saved pose',i,flush=True)
        finally:
            if bus.is_connected:bus.disconnect(disable_torque=False)
            print('Serial closed; keep mechanical support.',flush=True)
    print('Saved',out/'measurements.json')
if __name__=='__main__':
    try:main()
    except (RuntimeError,ValueError,OSError,KeyboardInterrupt) as e:print('STOP:',e,file=sys.stderr);sys.exit(1)
