"""RGB-only localization: table-plane prior before grasp, real stereo otherwise.
A tabletop estimate is not a measurement of Z or evidence of grasp/lift.
"""
import numpy as np
import cv2
from src.real_vision_bridge_v311 import LOW, HIGH, blue_center, point, ray, stereo
from src.tabletop_hybrid_v3111 import tabletop_ray
from src.table_plane_v326 import TablePlane


def localize(retr, ok, t0, t2, fk, fixed, K1, D1, K2, D2, table, *, allow_tabletop, table_plane=None):
    if len(retr)!=2 or len(ok)!=2 or not all(ok) or not all(r[0] for r in retr) or not 0<=t2-t0<=.25:
        raise ValueError('invalid fresh camera pair')
    detections=[blue_center(r[1]) for r in retr]
    uv1,uv2=[d[0] for d in detections]
    T1,T2=fk.camera_transforms(fixed)
    diag=dict(detectors=[d[1] for d in detections], uv=[None if u is None else u.tolist() for u in (uv1,uv2)],
              camera_origins_world_mm=[(T[:3,3]*1000).tolist() for T in (T1,T2)],
              optical_axes_world=[T[:3,2].tolist() for T in (T1,T2)], tabletop_allowed=bool(allow_tabletop))
    plane=table_plane if table_plane is not None else TablePlane.from_calibration(fk.T_WP,fixed['table_z_m'])
    diag['table_plane']=plane.describe()
    # Keep the existing world workspace and ray quality gates. The lower Z
    # bound is only a broad acquisition bound; local signed height checked below.
    lo=LOW.copy();lo[2]=table-.005
    r1=ray(uv1,K1,D1,T1) if uv1 is not None else None
    r2=ray(uv2,K2,D2,T2) if uv2 is not None else None
    diag['rays_world']=[None if r is None else r[1].tolist() for r in (r1,r2)]
    fp=None
    if r1 is not None:
        fp,fdiag=tabletop_ray(r1,plane.origin,plane.normal,.04,lo,HIGH)
        diag['fixed_tabletop']=fdiag
        if fp is not None:
            fdiag['height_above_table_mm']=plane.height(fp)*1000
            fdiag['local_table_z_mm']=plane.z_at(fp[:2])*1000
            pc=T2[:3,:3].T@(fp-T2[:3,3])
            diag['tabletop_in_wrist_camera_mm']=(pc*1000).tolist()
            if pc[2]>0:
                expected=cv2.projectPoints(pc.reshape(1,3),np.zeros(3),np.zeros(3),K2,D2)[0].reshape(2)
                diag['tabletop_expected_wrist_uv']=expected.tolist()
                if uv2 is not None:diag['tabletop_wrist_reprojection_error_px']=float(np.linalg.norm(expected-uv2))
    else:diag['fixed_tabletop']={'reason':'fixed_cube_not_visible'}
    p=None;sd={'reason':'cube_not_visible_in_both_cameras'}
    if r1 is not None and r2 is not None:
        o1,d1=r1;o2,d2=r2
        depths=np.linalg.lstsq(np.column_stack([d1,-d2]),o2-o1,rcond=None)[0]
        p,sd=stereo(r1,r2,lo,HIGH)
        sd=dict(sd,fixed_depth_mm=float(depths[0]*1000),wrist_depth_mm=float(depths[1]*1000))
        if p is not None and sd['ray_residual_mm']>5.:
            p=None;sd['reason']='ray_residual_over_5mm'
    diag['stereo']=sd
    if p is not None:
        sd['height_above_table_mm']=plane.height(p)*1000
        sd['local_table_z_mm']=plane.z_at(p[:2])*1000
        if plane.height(p)<-.005:
            diag['reason']='stereo_below_local_table'
            raise ValueError('visual geometry: '+str(diag))
        if allow_tabletop and abs(plane.height(p)-.02)>.005:
            diag['reason']='valid_stereo_not_at_tabletop_height'
            raise ValueError('visual geometry: '+str(diag))
        return p,dict(diag,source='stereo',height_measured=True)
    if allow_tabletop and fp is not None:
        if abs(plane.height(fp)-.02)>.005:raise ValueError('table plane estimate inconsistent with table center: '+str(diag))
        return fp,dict(diag,source='fixed_tabletop',height_measured=False)
    raise ValueError('visual geometry: '+str(diag))
