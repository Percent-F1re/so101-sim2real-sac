"""Static, operator-confirmed tabletop position proxy; never a motion authorization."""
import numpy as np

def tabletop_ray(ray, plane_origin, normal, side_m, low, high):
    o,d=map(lambda x:np.asarray(x,float),ray)
    p0,n,lo,hi=map(lambda x:np.asarray(x,float),(plane_origin,normal,low,high))
    if any(x.shape!=(3,) or not np.isfinite(x).all() for x in (o,d,p0,n,lo,hi)) or not np.isfinite(side_m) or not .005<=side_m<=.1:
        return None,{'reason':'invalid_tabletop_geometry'}
    nn=np.linalg.norm(n);dn=np.linalg.norm(d)
    if nn<1e-9 or dn<1e-9:return None,{'reason':'invalid_tabletop_geometry'}
    n=n/nn;d=d/dn;den=float(n@d)
    if abs(den)<.1:return None,{'reason':'tabletop_grazing_ray'}
    t=float((side_m/2+n@(p0-o))/den)
    if t<=0:return None,{'reason':'tabletop_behind_camera'}
    p=o+t*d
    info={'candidate_xyz_m':p.tolist(),'table_height_assumed':True}
    if np.any(p<lo) or np.any(p>hi):return None,dict(info,reason='outside_shadow_workspace')
    return p,dict(info,reason='ok')

def select_static(stereo_points,fixed_points,allow_fixed):
    # No mixing distinct estimators in one median. Existing 5 mm spread gate retained.
    for source,points in [('stereo',stereo_points),('fixed_tabletop',fixed_points)]:
        if source=='fixed_tabletop' and not allow_fixed:continue
        p=np.asarray(points,float)
        if p.ndim!=2 or p.shape[1]!=3 or len(p)<3 or not np.isfinite(p).all():continue
        med=np.median(p,axis=0);spread=float(np.max(np.linalg.norm(p-med,axis=1)))
        if spread<=.005:return med,spread,source,len(p)
    raise ValueError('need three consistent fresh measurements from one allowed source')
