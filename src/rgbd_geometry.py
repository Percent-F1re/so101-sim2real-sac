"""Classical RGB-D cube localization. No simulator/object state dependency.
All distances are metres. Camera depth is axial (not ray range).
"""
from dataclasses import dataclass
import numpy as np
import cv2

@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    origin: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    near: float
    top: float
    bottom: float
    center: float=0.
    half_width: float=0.

    def backproject(self, mask):
        h,w=self.depth.shape
        if self.rgb.shape!=(h,w,3) or mask.shape!=(h,w) or not 0<self.near or not self.top>self.bottom:
            raise ValueError('Invalid aligned RGB-D / perspective frustum')
        f=np.array(self.forward,float); f/=np.linalg.norm(f)
        right=np.cross(f,self.up); right/=np.linalg.norm(right); up=np.cross(right,f)
        v,u=np.nonzero(mask & np.isfinite(self.depth) & (self.depth>self.near))
        d=self.depth[v,u].astype(float)
        width=2*self.half_width if self.half_width>0 else (self.top-self.bottom)*w/h
        x=self.center+((u+.5)/w-.5)*width
        y=self.top-(v+.5)/h*(self.top-self.bottom)
        return np.asarray(self.origin)+d[:,None]*(f+(x/self.near)[:,None]*right+(y/self.near)[:,None]*up)


def color_mask(rgb, mode='blue'):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    if mode=='blue':
        mask=cv2.inRange(hsv,np.array([85,65,30],np.uint8),np.array([140,255,255],np.uint8))
    elif mode=='chromatic':
        mask=cv2.inRange(hsv,np.array([0,95,35],np.uint8),np.array([179,255,255],np.uint8))
    else: raise ValueError('Unknown fixed color profile')
    return mask>0


def isolate_cube_cloud(points):
    """Separate disconnected 3-D surfaces before fitting a known 40 mm cube.

    A blue background or an RGB/depth edge mismatch can survive the workspace
    crop. Never reject the whole mask just because such points are far apart.
    No object coordinates, segmentation IDs or per-episode tuning are used.
    """
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    p=np.asarray(points,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3:raise ValueError('Expected Nx3 cloud')
    p=p[np.isfinite(p).all(axis=1)]
    empty=lambda:np.empty((0,3),dtype=float)
    if len(p)<18:return empty()
    # Bound neighbor-graph memory for unusually large masks. For typical cube
    # clouds (hundreds of points), keep every original sample.
    if len(p)>4000:
        _,ix=np.unique(np.floor(p/.0015).astype(np.int64),axis=0,return_index=True)
        p=p[np.sort(ix)]
    if len(p)>20000:return empty()
    pairs=cKDTree(p).query_pairs(.006,output_type='ndarray')
    graph=coo_matrix((np.ones(len(pairs),dtype=bool),(pairs[:,0],pairs[:,1])),shape=(len(p),len(p))).tocsr()
    _,labels=connected_components(graph,directed=False)
    candidates=[]
    for k,count in enumerate(np.bincount(labels)):
        if count<18:continue
        q=p[labels==k]
        span=float(np.linalg.norm(np.quantile(q,.95,axis=0)-np.quantile(q,.05,axis=0)))
        # 40 mm cube diagonal is 69.3 mm; allow a small edge margin.
        # Rank and residual checks in fit_cube remain unchanged.
        if .012<=span<=.075:candidates.append(q)
    if not candidates:return empty()
    candidates.sort(key=len,reverse=True)
    # Avoid silently choosing between two similarly sized object candidates.
    if len(candidates)>1 and len(candidates[1])>=.5*len(candidates[0]):return empty()
    q=candidates[0]
    return q[np.linspace(0,len(q)-1,min(550,len(q)),dtype=int)]


def extract(frame,table_z,mode):
    p=frame.backproject(color_mask(frame.rgb,mode))
    # Original fixed workspace and known table prior; no object-state query.
    good=((p[:,0]>.25)&(p[:,0]<.95)&(np.abs(p[:,1])<.35)&(p[:,2]>table_z+.004)&(p[:,2]<table_z+.45))
    return isolate_cube_cloud(p[good])


def planes(points,origin,rng,tol=.0015):
    """Sequential RANSAC and least-squares plane refinement; outward normals."""
    p=np.asarray(points,float); result=[]
    for _ in range(3):
        if len(p)<15:break
        ix=rng.integers(0,len(p),(96,3)); a,b,c=p[ix[:,0]],p[ix[:,1]],p[ix[:,2]]
        n=np.cross(b-a,c-a); norm=np.linalg.norm(n,axis=1); ok=norm>1e-7
        if not ok.any():break
        n=n[ok]/norm[ok,None]; a=a[ok]; offset=np.sum(n*a,axis=1)
        distance=np.abs(np.einsum('ij,kj->ik',p,n)-offset)
        best=np.argmax((distance<tol).sum(0)); mask=distance[:,best]<tol
        if mask.sum()<max(15,.08*len(points)):break
        q=p[mask]; center=q.mean(0); _,s,vt=np.linalg.svd(q-center,full_matrices=False)
        if s[1]/np.sqrt(len(q))<.0018:break
        normal=vt[-1]
        if np.dot(normal,origin-center)<0:normal=-normal
        d=float(normal@center)
        mask=np.abs(p@normal-d)<tol
        result.append((normal,d,int(mask.sum())))
        p=p[~mask]
    return result

@dataclass
class Detection:
    position: np.ndarray|None
    points: int
    rank: int
    residual_mm: float|None
    reason: str


def fit_cube(clouds, origins, side=.04):
    """Fit known-size cube center from visible face planes.
    Rank-2 fit requires coverage in the unobserved direction; rank-1 is rejected.
    No visible-surface centroid is used as a full center estimate.
    """
    total=sum(len(p) for p in clouds)
    bad=lambda reason,rank=0:Detection(None,total,rank,None,reason)
    if total<30:return bad('few_points')
    rng=np.random.default_rng(418); candidates=[]
    for p,o in zip(clouds,origins):
        candidates.extend(planes(p,o,rng))
    if not candidates:return bad('no_planes')
    # Cube faces must be parallel or perpendicular. Keep the dominant mutually
    # compatible set, rejecting mixed edge/contaminant planes.
    chosen=[]
    for n,d,w in sorted(candidates,key=lambda a:-a[2]):
        if all(abs(n@m)<.20 or abs(n@m)>.98 for m,_,_ in chosen):chosen.append((n,d,w))
    A=np.asarray([n for n,_,_ in chosen]); b=np.asarray([d-side/2 for _,d,_ in chosen]); w=np.sqrt([v for _,_,v in chosen]); w=w/max(w)
    Aw=A*w[:,None]; bw=b*w
    u,s,vt=np.linalg.svd(Aw,full_matrices=True)
    rank=int(np.sum(s>s[0]*.18))
    if rank<2:return bad('insufficient_face_directions',rank)
    center=vt[:rank].T@((u[:,:rank].T@bw)/s[:rank])
    allp=np.concatenate([p for p in clouds if len(p)])
    if rank==2:
        axis=vt[2]; lo,hi=np.quantile(allp@axis,[.015,.985]); span=hi-lo
        if not .030<=span<=.046:return bad('insufficient_extent',rank)
        center+=axis*(lo+hi)/2
    residual=float(np.sqrt(np.average((A@center-b)**2,weights=w*w)))
    if residual>.0025 or np.quantile(np.linalg.norm(allp-center,axis=1),.95)>.039:
        return bad('inconsistent_cube_geometry',rank)
    return Detection(center,total,rank,residual*1000,'measured')


class RGBDCameraRig:
    """Only reads renderer output and its calibrated camera frustum.
    Never reads geom IDs, segmentation buffers, object position or contacts.
    """
    def __init__(self,model,data,width=320,height=240,lookat=(.58,.03,.47),distance=.72):
        import mujoco as mj
        self.mj=mj; self.data=data
        if width>model.vis.global_.offwidth or height>model.vis.global_.offheight:
            raise ValueError('Render resolution exceeds MJCF offscreen framebuffer; choose smaller --width/--height')
        self.renderer=mj.Renderer(model,height=height,width=width);self.cameras=[]
        for az,el in [(90.,-48.),(210.,-55.)]:
            c=mj.MjvCamera();mj.mjv_defaultCamera(c);c.type=mj.mjtCamera.mjCAMERA_FREE;c.lookat[:]=lookat;c.distance=distance;c.azimuth=az;c.elevation=el;self.cameras.append(c)
    def capture(self):
        result=[]
        for cam in self.cameras:
            r=self.renderer;r.disable_depth_rendering();r.update_scene(self.data,camera=cam)
            scene=r.scene
            # Mono renderer uses average of two OpenGL eyes. Explicitly disable stereo.
            scene.stereo=self.mj.mjtStereo.mjSTEREO_NONE
            a,b=scene.camera[0],scene.camera[1]
            avg=lambda key:(np.asarray(getattr(a,key),float)+np.asarray(getattr(b,key),float))/2
            if getattr(a,'orthographic',0) or getattr(b,'orthographic',0):raise ValueError('Perspective camera required')
            rgb=r.render().copy();r.enable_depth_rendering()
            try:depth=r.render().copy()
            finally:r.disable_depth_rendering()
            result.append(Frame(rgb,depth,avg('pos'),avg('forward'),avg('up'),float(avg('frustum_near')),float(avg('frustum_top')),float(avg('frustum_bottom')),float(avg('frustum_center')),float(avg('frustum_width')) if hasattr(a,'frustum_width') else 0.))
        return result
    def close(self):self.renderer.close()


class Locator:
    def __init__(self,rig,table_z,mode='blue'):
        self.rig=rig;self.table_z=float(table_z);self.mode=mode
    def locate(self):
        frames=self.rig.capture();clouds=[extract(f,self.table_z,self.mode) for f in frames]
        return fit_cube(clouds,[f.origin for f in frames]),frames
