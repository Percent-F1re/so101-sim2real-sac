"""Calibrated two-camera geometry. RGB is the default; no synthetic depth.
Camera convention: world coordinates, optical right/down/forward; metres.
The original Panda RGB-D plane fitting is reused when both cameras really supply depth.
"""
from dataclasses import dataclass
import numpy as np
import cv2
from src.rgbd_geometry import color_mask, isolate_cube_cloud, fit_cube

@dataclass
class CameraView:
    rgb: np.ndarray
    K: np.ndarray
    origin: np.ndarray
    R_wc: np.ndarray  # columns: optical right, down, forward
    depth: np.ndarray | None = None

    def ray(self, uv):
        v = self.R_wc @ np.linalg.solve(self.K, np.r_[uv, 1.])
        return v / np.linalg.norm(v)


def blob(view):
    mask = color_mask(view.rgb, 'blue').astype(np.uint8)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
    i = order[0]
    area = stats[i, cv2.CC_STAT_AREA]
    if area < 20 or (len(order)>1 and stats[order[1],cv2.CC_STAT_AREA] > .55*area):
        return None
    x,y,w,h,_ = stats[i]
    H,W = mask.shape
    if x<=0 or y<=0 or x+w>=W or y+h>=H:
        return None
    # Color-region center is an approximate center projection, not a cube pose.
    return centers[i], labels == i


def triangulate(origins, directions, min_angle_deg=8., max_residual_m=.015):
    o=np.asarray(origins,float); d=np.asarray(directions,float)
    if o.shape!=(2,3) or d.shape!=(2,3) or not np.isfinite(np.r_[o.ravel(),d.ravel()]).all():
        return None
    norm=np.linalg.norm(d,axis=1)
    if np.any(norm<1e-9): return None
    d=d/norm[:,None]
    if abs(d[0]@d[1])>np.cos(np.deg2rad(min_angle_deg)): return None
    A=np.column_stack([d[0],-d[1]])
    t=np.linalg.lstsq(A,o[1]-o[0],rcond=None)[0]
    if np.any(t<=0): return None
    p=o+t[:,None]*d
    if np.linalg.norm(p[0]-p[1])>max_residual_m: return None
    return p.mean(axis=0)


def locate(views, low, high, *, mode='rgb', table_z=.1, half_size=.02):
    """Only camera pixels/calibration and workspace priors enter localization."""
    if len(views)!=2: raise ValueError('Exactly fixed and wrist camera views required')
    blobs=[blob(v) for v in views]
    if mode=='rgb':
        if any(b is None for b in blobs): return None
        p=triangulate([v.origin for v in views],[v.ray(b[0]) for v,b in zip(views,blobs)])
    elif mode=='rgbd':
        clouds=[]; origins=[]
        for view,b in zip(views,blobs):
            if b is None: continue
            if view.depth is None: raise ValueError('RGB-D mode requires actual aligned axial depth')
            depth=np.asarray(view.depth); mask=b[1]&np.isfinite(depth)&(depth>0)
            vv,uu=np.nonzero(mask)
            rays=np.linalg.solve(view.K,np.vstack([uu,vv,np.ones(len(uu))]))
            pts=view.origin+(view.R_wc@(rays*depth[vv,uu])).T
            ok=np.all((pts>=np.asarray(low)-.04)&(pts<=np.asarray(high)+.04),axis=1)&(pts[:,2]>table_z+.003)
            clouds.append(isolate_cube_cloud(pts[ok])); origins.append(view.origin)
        p=fit_cube(clouds,origins,side=2*half_size).position if clouds else None
    else: raise ValueError(mode)
    if p is None or not np.isfinite(p).all() or np.any(p<low) or np.any(p>high): return None
    return np.asarray(p,float)


class SimCameraRig:
    """Render named physical cameras; wrist camera must be attached to arm body."""
    def __init__(self,model,data,width=320,height=240,mode='rgb',names=('so101_fixed','so101_wrist')):
        import mujoco as mj
        self.mj=mj; self.data=data; self.mode=mode; self.names=names
        ids=[mj.mj_name2id(model,mj.mjtObj.mjOBJ_CAMERA,n) for n in names]
        if min(ids)<0: raise ValueError('Missing so101_fixed / so101_wrist cameras. Run tools.prepare_soarm101_cameras or configure your scene.')
        if model.cam_bodyid[ids[0]]!=0 or model.cam_bodyid[ids[1]]==0:
            raise ValueError('Fixed camera must belong to world; wrist camera to moving arm body')
        self.renderer=mj.Renderer(model,height=height,width=width)
    def capture(self):
        views=[]; r=self.renderer
        for name in self.names:
            r.disable_depth_rendering();r.update_scene(self.data,camera=name)
            r.scene.stereo=self.mj.mjtStereo.mjSTEREO_NONE
            a,b=r.scene.camera[0],r.scene.camera[1]
            avg=lambda k:(np.asarray(getattr(a,k),float)+np.asarray(getattr(b,k),float))/2
            f=avg('forward'); f/=np.linalg.norm(f)
            right=np.cross(f,avg('up'));right/=np.linalg.norm(right);down=np.cross(f,right)
            rgb=r.render().copy(); h,w=rgb.shape[:2]
            near=float(avg('frustum_near')); top=float(avg('frustum_top')); bottom=float(avg('frustum_bottom'))
            # Same frustum convention as Panda Frame.backproject (pixel centres).
            span=top-bottom; width=2*float(avg('frustum_width')) if hasattr(a,'frustum_width') else 0.
            if width<=0: width=span*w/h
            center=float(avg('frustum_center'))
            K=np.array([[near*w/width,0,w*(.5-center/width)-.5],[0,near*h/span,h*top/span-.5],[0,0,1.]])
            depth=None
            if self.mode=='rgbd':
                r.enable_depth_rendering()
                try: depth=r.render().copy()
                finally:r.disable_depth_rendering()
            views.append(CameraView(rgb,K,avg('pos'),np.column_stack([right,down,f]),depth))
        self.last_detection=[blob(v) is not None for v in views]
        return views
    def close(self):self.renderer.close()
