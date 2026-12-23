"""Record actual frozen-policy paired RGB rollouts, including retreat and home.

This tool does not alter the controller, sensor, scene XML, or checkpoint.
The presentation camera is not used as policy input. One frame per 40 ms
control tick, including internal return macro ticks; MP4 plays at 25 fps.
"""
from __future__ import annotations
import argparse
import copy
import csv
import itertools
import json
from pathlib import Path
import subprocess


def overlay(frame, label, detail, *, frozen=False):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    im=Image.fromarray(frame);w,h=im.size
    canvas=Image.new('RGB',(w,h+48),'#152334');canvas.paste(im,(0,48))
    draw=ImageDraw.Draw(canvas)
    try:
        font=ImageFont.truetype('DejaVuSans.ttf',20);small=ImageFont.truetype('DejaVuSans.ttf',14)
    except OSError:
        font=small=ImageFont.load_default()
    draw.text((12,3),label,font=font,fill='white');draw.text((12,27),detail,font=small,fill='#D6E0EB')
    if frozen:
        draw.rectangle((0,h+22,w,h+48),fill='#152334');draw.text((12,h+26),'Final frame held',font=small,fill='white')
    return np.asarray(canvas)


def held_frame(frame):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    im=Image.fromarray(frame);w,h=im.size;draw=ImageDraw.Draw(im)
    try:font=ImageFont.truetype('DejaVuSans.ttf',15)
    except OSError:font=ImageFont.load_default()
    draw.rectangle((0,h-28,w,h),fill='#152334');draw.text((12,h-23),'Final frame held',font=font,fill='white')
    return np.asarray(im)


def writer(path,fps):
    import imageio.v2 as iio
    return iio.get_writer(str(path),fps=fps,codec='libx264',pixelformat='yuv420p',quality=8,macro_block_size=16)


def combine(left,right,out,fps):
    import imageio.v2 as iio
    import numpy as np
    with iio.get_reader(str(left)) as l, iio.get_reader(str(right)) as r, writer(out,fps) as w:
        last_l=last_r=None;final=None
        for a,b in itertools.zip_longest(l,r):
            if a is not None:last_l=a
            if b is not None:last_r=b
            if last_l is None or last_r is None:raise RuntimeError('empty input video')
            final=np.concatenate([last_l if a is not None else held_frame(last_l),last_r if b is not None else held_frame(last_r)],axis=1)
            w.append_data(final)
        if final is None:raise RuntimeError('empty video')
        # One second of explicitly marked final-frame hold for readability.
        final=np.concatenate([held_frame(last_l),held_frame(last_r)],axis=1)
        for _ in range(fps):w.append_data(final)


def record_one(model,a,controller,direction,out):
    import mujoco
    from src.common import make_env,evaluate
    env=make_env(a,controller=controller,online=a.online,home=a.return_home,render=False)
    tag=controller;path=out/f'{tag}.mp4';label='DLS' if controller=='dls' else 'LeRobot + PlaCo QP-IK'
    renderer=None
    try:
        fps=round(1/env.control_dt)
        if abs(fps*env.control_dt-1)>1e-8:raise RuntimeError('Non-integer control frame rate')
        # Respect scene offscreen buffer; default MuJoCo framebuffer is 640 x 480.
        renderer=mujoco.Renderer(env.model,height=480,width=640)
        if a.view=='overview':
            cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam)
            cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.32,0.,.17]
            cam.distance=a.camera_distance;cam.azimuth=a.camera_azimuth;cam.elevation=a.camera_elevation
        else:cam={'fixed':'so101_fixed','wrist':'so101_wrist'}[a.view]
        with writer(path,fps) as video:
            ticks=0;frames=0
            def capture(stage):
                nonlocal frames
                renderer.update_scene(env.data,camera=cam)
                frame=renderer.render().copy()
                video.append_data(overlay(frame,label,f'Seed {a.seed} | {"+Y" if direction==1 else "-Y"} | {ticks*env.control_dt:05.2f} s | {stage}'))
                frames+=1
            reset_original=env.reset;advance_original=env._advance
            def reset(*args,**kwargs):
                result=reset_original(*args,**kwargs);capture('Start');return result
            def advance(*args,**kwargs):
                nonlocal ticks
                result=advance_original(*args,**kwargs);ticks+=1
                stage='Return home' if env._home_motion_active else 'Retreat' if env._release_vision_active else 'Pick & place'
                if not env._release_vision_active and not env._home_motion_active and getattr(env,'placement_mode','off') in ('controlled','controlled-stable','controlled-stable-34'):
                    phase=env.placement.phase
                    stage={'grip':'Place: grip stabilization','align':'Place: align','descend':'Place: descend','settle':'Place: settle','opening':'Place: release','aborted':'Place: stopped'}.get(phase,stage)
                capture(stage);return result
            # Instrument this environment instance only; no persistent source changes.
            env.reset=reset;env._advance=advance
            b=copy.copy(a);b.target_direction='positive' if direction==1 else 'negative';b.controller=controller
            try:summary=evaluate(model,env,b,1,a.seed,out,tag,trace=False)
            finally:env.reset=reset_original;env._advance=advance_original
        with (out/f'{tag}_episodes.csv').open(newline='',encoding='utf8') as f:row=next(csv.DictReader(f))
        expected=sum(int(row[k]) for k in ('steps','retreat_steps','return_steps'))
        if ticks!=expected or frames!=expected+1:raise RuntimeError(f'Video/control-step mismatch: ticks={ticks}, expected={expected}, frames={frames}')
        return dict(controller=controller,video=path.name,fps=fps,control_ticks=ticks,frames=frames,summary=summary,episode=row)
    finally:
        try:
            if renderer is not None:renderer.close()
        finally:env.close()


def main(argv=None):
    from src.common import env_args,finish_args,load,new_out,sha
    from src.evaluation_protocol import evaluation_args,parse_evaluation_args,validate_frozen_checkpoint
    p=argparse.ArgumentParser(description=__doc__);env_args(p);evaluation_args(p,paired=True)
    p.set_defaults(protocol='legacy-rgb',device='cpu')
    p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=62012)
    p.add_argument('--direction',choices=['auto','positive','negative'],default='auto',help='auto: even seeds +Y, odd seeds -Y, matching main100')
    p.add_argument('--view',choices=['overview','fixed','wrist'],default='overview');p.add_argument('--gif',action='store_true')
    p.add_argument('--camera-distance',type=float,default=.65);p.add_argument('--camera-azimuth',type=float,default=145.);p.add_argument('--camera-elevation',type=float,default=-25.)
    a=finish_args(parse_evaluation_args(p,argv))
    if a.protocol not in ('legacy-rgb','custom') or a.controller!='dls' or a.disturbance!='nominal':
        p.error('Demo requires nominal RGB evaluation and both controllers')
    if a.protocol=='custom' and not (a.task=='pickplace' and a.observation=='rgb' and a.online and a.return_home and not a.no_retreat and a.rgb_release_experiment=='release-recovery'):
        p.error('Custom V2.6.2/V2.6.3 demo requires online RGB PickPlace, return-home and release-recovery')
    if a.camera_distance<=0:p.error('camera distance must be positive')
    validate_frozen_checkpoint(a)
    model,source=load(a.model,a,allow_observation=a.cross_observation)
    out=new_out(a.out);direction=(1 if a.seed%2==0 else -1) if a.direction=='auto' else (1 if a.direction=='positive' else -1)
    results=[record_one(model,a,c,direction,out) for c in ('dls','qp')]
    l,r=results
    for field in ('seed','direction','initial_truth_xyz','initial_observed_xyz','disturbance'):
        if l['episode'][field]!=r['episode'][field]:raise RuntimeError(f'Paired demo initial-field mismatch: {field}')
    if l['fps']!=r['fps']:raise RuntimeError('fps mismatch')
    combined=out/'comparison.mp4';combine(out/'dls.mp4',out/'qp.mp4',combined,l['fps'])
    report=dict(seed=a.seed,direction=direction,checkpoint_sha256=sha(a.model),protocol=a.protocol,view=a.view,source_config=source,settings=vars(a),results=results,notes='New rendered rollouts. Not solver-latency benchmarks. Shorter clip holds its final frame.')
    (out/'demo_summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({c['controller']:{k:c['episode'][k] for k in ('unified_success','safe_full_return_success','steps','retreat_steps','return_steps','reason')} for c in results},indent=2))
    if a.gif:
        import imageio_ffmpeg
        # Single-pass palette generation and use; keep README GIF compact.
        vf='fps=12,scale=960:-2:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3'
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-i',str(combined),'-filter_complex',vf,'-loop','0',str(out/'comparison.gif')],check=True)
    print(f'Output: {out}')

if __name__=='__main__':main()
