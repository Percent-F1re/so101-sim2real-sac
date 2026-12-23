"""Offline only: no serial/camera, simulation stepping or actuator commands."""
import argparse, hashlib, json, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

DEFAULT_INPUT='configs/wrist_handeye_input_v3091.json'
DEFAULT_SCENE='envs/soarm101/scene_pickplace_real_alignment.xml'

def read(path): return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f: json.dump(data,f,indent=2,allow_nan=False)
    print('Saved:',p)
def digest(path):
    # Same digest convention as uploaded common.py.
    p=Path(path); h=hashlib.sha256(p.read_bytes());tree=ET.parse(p)
    compiler=tree.find('compiler'); meshdir=compiler.get('meshdir','') if compiler is not None else ''
    for file in sorted({m.get('file') for m in tree.findall('.//mesh') if m.get('file')}):
        h.update(file.encode()); h.update((p.parent/meshdir/file).read_bytes())
    return h.hexdigest()
def tf(R,p):
    T=np.eye(4);T[:3,:3]=np.asarray(R).reshape(3,3);T[:3,3]=np.asarray(p).reshape(3);return T
def validate(T):
    T=np.asarray(T,float)
    if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-7) or not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-7): raise ValueError('invalid rigid transform')
    return T

def export(a):
    import mujoco as mj
    inp=read(a.input); observed=digest(a.scene)
    if observed!=inp['scene_digest_expected']: raise ValueError('scene/assets digest mismatch; use frozen real_alignment XML, do not bypass: '+observed)
    m=mj.MjModel.from_xml_path(str(a.scene)); d=mj.MjData(m)
    def ix(kind,name):
        j=mj.mj_name2id(m,kind,name)
        if j<0: raise ValueError('missing '+name)
        return j
    J=mj.mjtObj.mjOBJ_JOINT;B=mj.mjtObj.mjOBJ_BODY;S=mj.mjtObj.mjOBJ_SITE
    joints=[ix(J,n) for n in inp['joint_names']];base=ix(B,'base');site=ix(S,'so101_grasp_tcp');end=int(m.site_bodyid[site]);end_name=mj.mj_id2name(m,B,end)
    chain=[];b=end
    while b!=base and b!=0:
        chain.extend(range(int(m.body_jntadr[b]),int(m.body_jntadr[b])+int(m.body_jntnum[b])))
        b=int(m.body_parentid[b])
    if b!=base or set(chain)!=set(joints) or len(chain)!=5 or int(m.body_jntnum[base])!=0: raise ValueError('TCP parent is not rigidly attached to the five-arm-joint chain')
    if any(m.jnt_type[j]!=mj.mjtJoint.mjJNT_HINGE for j in joints): raise ValueError('expected five hinge joints')
    adr=np.asarray(m.jnt_qposadr[joints],int); rows=[]
    for p in inp['poses']:
        q=np.asarray(p['q_model_rad'],float)
        if q.shape!=(5,) or not np.isfinite(q).all(): raise ValueError('bad q')
        mj.mj_resetData(m,d); d.qpos[adr]=q; mj.mj_kinematics(m,d)
        WB=tf(d.xmat[base],d.xpos[base]); WE=tf(d.xmat[end],d.xpos[end]); WT=tf(d.site_xmat[site],d.site_xpos[site]); BE=np.linalg.inv(WB)@WE;BT=np.linalg.inv(WB)@WT
        outside=[n for n,j,v in zip(inp['joint_names'],joints,q) if m.jnt_limited[j] and not m.jnt_range[j,0]<=v<=m.jnt_range[j,1]]
        rows.append(dict(index=p['index'],q_model_rad=q.tolist(),outside_model_limits=outside,T_base_end=validate(BE).tolist(),T_base_tcp=validate(BT).tolist()))
    write(a.out,dict(schema='so101_handeye_fk_v3091',hardware_motion_authorized=False,scene_digest=observed,input_sha256=sha(a.input),mujoco_version=mj.__version__,base_body='base',end_body=end_name,tcp_site='so101_grasp_tcp',units='m, rad',pose_count=len(rows),poses=rows))

def angle(R):
    return float(np.rad2deg(np.arccos(np.clip((np.trace(R)-1)/2,-1,1))))
def mean_tf(Ts):
    U,_,V=np.linalg.svd(np.mean(Ts[:,:3,:3],axis=0));D=np.diag([1,1,np.linalg.det(U@V)]);return tf(U@D@V,np.mean(Ts[:,:3,3],axis=0))
def estimate(G,C,method):
    import cv2
    R,t=cv2.calibrateHandEye([x[:3,:3] for x in G],[x[:3,3] for x in G],[x[:3,:3] for x in C],[x[:3,3] for x in C],method=method)
    return validate(tf(R,t))
def err(T,ref):
    # Independent board origin and orientation consistency, not external ground truth.
    return float(np.linalg.norm(T[:3,3]-ref[:3,3])*1000),angle(ref[:3,:3].T@T[:3,:3])
def stats(x):
    x=np.asarray(x,float);return dict(rms=float(np.sqrt(np.mean(x*x))),max=float(np.max(x)))
def compare(G,C,ids):
    import cv2
    G=np.asarray(G);C=np.asarray(C);n=len(G)
    if n<6: raise ValueError('need at least six poses')
    methods={k:getattr(cv2,'CALIB_HAND_EYE_'+k) for k in ('TSAI','PARK','HORAUD','ANDREFF','DANIILIDIS')};results={}
    for name,method in methods.items():
        try:
            X=estimate(G,C,method);Y=G@X@C;Ymean=mean_tf(Y);train=[err(y,Ymean) for y in Y];hold=[];variation=[]
            for i in range(n):
                mask=np.arange(n)!=i; Xi=estimate(G[mask],C[mask],method);Yi=mean_tf(G[mask]@Xi@C[mask]);hold.append(err(G[i]@Xi@C[i],Yi));variation.append(err(Xi,X))
            def aggregate(rows):
                p,r=np.array(rows).T;return dict(translation_mm=stats(p),rotation_deg=stats(r))
            results[name]=dict(T_end_camera=X.tolist(),T_base_board_mean=Ymean.tolist(),all_pose_consistency=aggregate(train),leave_one_out=aggregate(hold),handeye_fold_variation=aggregate(variation),per_pose=[dict(index=int(i),train_origin_mm=t[0],train_rotation_deg=t[1],heldout_origin_mm=h[0],heldout_rotation_deg=h[1]) for i,t,h in zip(ids,train,hold)])
        except (ValueError,np.linalg.LinAlgError,cv2.error) as e: results[name]=dict(error=str(e))
    pairs=[]; axes=[]
    for i in range(n):
        for j in range(i+1,n):
            A=np.linalg.inv(G[j])@G[i];B=C[j]@np.linalg.inv(C[i]);aa=angle(A[:3,:3]);bb=angle(B[:3,:3]);pairs.append(abs(aa-bb));rv=cv2.Rodrigues(A[:3,:3])[0].ravel()
            if aa>5: axes.append(rv/np.linalg.norm(rv))
    sv=np.linalg.svd(np.array(axes),compute_uv=False).tolist() if axes else []
    return dict(methods=results,relative_rotation_angle_mismatch_deg=stats(pairs),rotation_axis_singular_values=sv)

def solve(a):
    inp=read(a.input); fk=read(a.fk)
    if fk['input_sha256']!=sha(a.input) or fk['scene_digest']!=inp['scene_digest_expected']: raise ValueError('FK provenance mismatch')
    rows=fk['poses']; pp=inp['poses']; ids=[p['index'] for p in pp]
    if [p['index'] for p in rows]!=ids or not np.allclose([p['q_model_rad'] for p in rows],[p['q_model_rad'] for p in pp],rtol=0,atol=1e-12): raise ValueError('FK pose correspondence mismatch')
    G=np.array([validate(p['T_base_end']) for p in rows]); C=np.array([validate(p['T_camera_board']) for p in pp]); result=compare(G,C,ids)
    ET=np.array([np.linalg.inv(g)@validate(p['T_base_tcp']) for g,p in zip(G,rows)])
    if not np.allclose(ET,ET[0],rtol=0,atol=1e-8): raise ValueError('TCP is not rigidly attached to end body')
    for v in result['methods'].values():
        if 'T_end_camera' in v:v['T_tcp_camera']=(np.linalg.inv(ET[0])@np.array(v['T_end_camera'])).tolist()
    write(a.out,dict(schema='so101_handeye_review_v3091',hardware_motion_authorized=False,physical_validation_complete=False,selected_method=None,scene_digest=fk['scene_digest'],end_body=fk['end_body'],base_body=fk['base_body'],out_of_range_poses=[dict(index=p['index'],joints=p['outside_model_limits']) for p in rows if p['outside_model_limits']],note='Candidate FK and intrinsics; LOO consistency not independent physical accuracy; no automatic acceptance or motion',**result))

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    e=s.add_parser('export-fk');e.add_argument('--scene',default=DEFAULT_SCENE);e.add_argument('--input',default=DEFAULT_INPUT);e.add_argument('--out',required=True);e.set_defaults(fn=export)
    e=s.add_parser('solve');e.add_argument('--input',default=DEFAULT_INPUT);e.add_argument('--fk',required=True);e.add_argument('--out',required=True);e.set_defaults(fn=solve)
    a=p.parse_args();a.fn(a)
if __name__=='__main__':main()
