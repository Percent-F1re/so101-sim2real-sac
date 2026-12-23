"""Post-release fixed-RGB cube silhouette pose estimate (no depth or table constraint).
Known rigid cube, calibrated pinhole camera, recent dual-view position prior.
Nominal simulation candidate, not a certified uncertainty bound or contact sensor.
"""
from itertools import product
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from src.soarm101_vision import blob

FIXED_SOURCE = 'fixed_cube'
FRESH_RELEASE_SOURCES = ('camera', FIXED_SOURCE)
# Same 5 mm vertical allowance as dual RGB, wider XY for one-view estimation.
# Provisional sim envelope; recalibrate for real cameras.
FIXED_CENTER_ERROR_M = np.array([.010,.010,.005])
_A = np.arange(48)*2*np.pi/48
_DIR = np.column_stack((np.cos(_A),np.sin(_A)))

class FixedCubeEstimator:
    def __init__(self, half=.02):
        self.vertices=np.array(list(product([-half,half],repeat=3)),float)
        self.reset()
    def reset(self):
        self.anchor=None;self._key=None;self._cached=None;self.last={}
    def stereo(self,p):
        p=np.asarray(p,float)
        if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('bad stereo anchor')
        self.anchor=p.copy();self._key=None;self._cached=None
    def estimate(self,view,low,high):
        self.last={'reason':'no_anchor'}
        if self.anchor is None:return None
        b=blob(view)
        if b is None:self.last={'reason':'no_fixed_blob'};return None
        mask=b[1].astype(np.uint8); K=np.asarray(view.K,float);R=np.asarray(view.R_wc,float);o=np.asarray(view.origin,float)
        if K.shape!=(3,3) or R.shape!=(3,3) or o.shape!=(3,) or not np.isfinite(np.r_[K.ravel(),R.ravel(),o]).all() or min(K[0,0],K[1,1])<=0 or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<.999:
            self.last={'reason':'invalid_calibration'};return None
        key=(mask.tobytes(),K.tobytes(),R.tobytes(),o.tobytes(),np.asarray(low).tobytes(),np.asarray(high).tobytes())
        if key==self._key:
            p,record=self._cached;self.last=dict(record);return None if p is None else p.copy()
        self._key=key
        def finish(reason,p=None,**kw):
            self.last=dict(reason=reason,**kw);self._cached=(None if p is None else p.copy(),dict(self.last));return p
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:return finish('empty_contour')
        c=max(contours,key=cv2.contourArea);hull=cv2.convexHull(c);area=cv2.contourArea(hull)
        _,_,w,h=cv2.boundingRect(hull)
        fill=cv2.contourArea(c)/max(area,1.)
        if min(w,h)<12 or fill<.85:return finish('incomplete_silhouette',fill=float(fill))
        yy,xx=np.nonzero(mask);pix=np.column_stack((xx,yy));support=(pix@_DIR.T).max(axis=0)+.35*np.abs(_DIR).sum(axis=1)
        anchor=self.anchor*1000.
        # Free XYZ and 3D rotation. Near-upright local branch (tilt up to ~40 deg
        # per rotvec component); multiple yaw starts avoid a single local minimum.
        # Prior discourages poorly observed range jumps; never pins Z to table.
        lo=np.r_[anchor-40.,-.7,-.7,-1.6];hi=np.r_[anchor+40.,.7,.7,1.6]
        def residual(x):
            v=(self.vertices@Rotation.from_rotvec(x[3:]).as_matrix().T+x[:3]*.001-o)@R
            if np.any(v[:,2]<=.02):return np.full(len(_DIR),1e3)
            uv=v@K.T;uv=uv[:,:2]/uv[:,2:]
            return (uv@_DIR.T).max(axis=0)-support
        def objective(x):return np.r_[residual(x),.15*(x[:3]-anchor),.8*x[3:5]]
        best=None
        try:
            for yaw in np.arange(-.785,.8,.39):
                sol=least_squares(objective,np.r_[anchor,0.,0.,yaw],bounds=(lo,hi),max_nfev=90,loss='soft_l1',f_scale=.5)
                cost=float(sol.cost)
                if sol.success and (best is None or cost<best[0]):best=(cost,sol.x)
            if best is None:return finish('fit_failed')
            x=best[1];p=x[:3]*.001;err=residual(x);rms=float(np.sqrt(np.mean(err**2)));peak=float(np.max(np.abs(err)));shift=float(np.linalg.norm(p-self.anchor))
            diag=dict(rms_px=rms,max_residual_px=peak,anchor_shift_mm=1000*shift,fill=float(fill),rotation_vector=x[3:].tolist(),anchor_m=self.anchor.tolist())
            if rms>.65 or peak>1.5 or shift>.015 or np.any(p<low) or np.any(p>high):return finish('fit_rejected',**diag)
            # Check that pixels alone locally support the regularized solution.
            # An anchor cannot turn an inconsistent silhouette into a fresh detection.
            free=least_squares(residual,x,bounds=(lo,hi),max_nfev=90,loss='soft_l1',f_scale=.5)
            difference=np.abs(free.x[:3]-x[:3]);diag['free_fit_difference_mm']=difference.tolist()
            if not free.success or np.any(difference>1000*FIXED_CENTER_ERROR_M):return finish('range_ambiguous',**diag)
            return finish('accepted',p,**diag)
        except (ValueError, FloatingPointError,np.linalg.LinAlgError):return finish('fit_failed')
