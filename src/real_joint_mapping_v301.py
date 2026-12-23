"""Offline SO101 degree-to-radian calibration candidates. No hardware writes."""
import numpy as np

ARM=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll')
SCENE_SHA='3af8b05e12bd84c0b22bcfe13ac468ed89c8b5f69725485d2c873fd3d0fd3b90'
MODEL_SHA='663038d0a04a8475e689e07fa775e434cbce013dcce4fc1ead8be38c32c1cd00'
HOME=np.array([-.06814643526977189,-.5787371930801708,.7267448727607911,1.0288762241569143,-1.5959414633084856])


def fit_joint(fit, validation):
    """Rows: measured feedback degrees, independently referenced model degrees.
    Fixed unit scale, fit only sign and zero offset; no wrapping or clipping.
    Numerical pass is not hardware authorization.
    """
    a,b=np.asarray(fit,float),np.asarray(validation,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=2 or b.shape[1]!=2 or len(a)<3 or len(b)<2 or not np.isfinite(np.r_[a.ravel(),b.ravel()]).all():
        raise ValueError('need >=3 fit and >=2 independent validation angle pairs')
    if min(np.ptp(a[:,0]),np.ptp(a[:,1]))<20 or min(np.ptp(b[:,0]),np.ptp(b[:,1]))<10:
        raise ValueError('insufficient angular span: fit >=20 deg, validation >=10 deg')
    candidates=[]
    for sign in (1,-1):
        offset=float(np.median(a[:,1]-sign*a[:,0]))
        e=a[:,0]*sign+offset-a[:,1];v=b[:,0]*sign+offset-b[:,1]
        candidates.append(dict(sign=sign,offset_deg=offset,fit_rmse_deg=float(np.sqrt(np.mean(e**2))),fit_max_deg=float(np.max(np.abs(e))),validation_rmse_deg=float(np.sqrt(np.mean(v**2))),validation_max_deg=float(np.max(np.abs(v))),validation_errors_deg=v.tolist()))
    candidates.sort(key=lambda r:r['fit_rmse_deg']); r=candidates[0].copy()
    r['alternative_fit_rmse_deg']=candidates[1]['fit_rmse_deg']
    r['numerical_pass']=bool(r['fit_max_deg']<=3 and r['validation_max_deg']<=3 and candidates[1]['fit_rmse_deg']-r['fit_rmse_deg']>=5)
    r['scale_rad_per_unit']=float(r['sign']*np.pi/180);r['offset_rad']=float(np.deg2rad(r['offset_deg']))
    r['measured_fit_feedback_deg_range']=[float(np.min(a[:,0])),float(np.max(a[:,0]))]
    r['measured_validation_feedback_deg_range']=[float(np.min(b[:,0])),float(np.max(b[:,0]))]
    return r


def map_candidate(feedback_deg, joints):
    q=np.asarray(feedback_deg,float)
    if q.shape!=(5,) or not np.isfinite(q).all():raise ValueError('five finite degree feedback values required')
    s=np.array([joints[n]['scale_rad_per_unit'] for n in ARM]);o=np.array([joints[n]['offset_rad'] for n in ARM])
    if not np.isfinite(np.r_[s,o]).all() or not np.allclose(np.abs(s),np.pi/180,atol=1e-12,rtol=0):raise ValueError('invalid candidate mapping')
    return s*q+o
