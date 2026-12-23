"""SO-101 return-only geometric guard. Metres, world frame.
No simulator object state is required. Conditional on a known rigid cube and
nonpenetration of the calibrated tabletop (up to the explicit tolerance).
This is a translated jaw AABB check, NOT a full-arm swept collision planner.
"""
import numpy as np

POLICY = 'table_constrained_cube_v1'
JAW_MARGIN_M = .005
TABLE_PENETRATION_M = .001
# Initial nominal SIM error envelopes; not certified hardware error bounds.
RGB_CENTER_ERROR_M = np.array([.008, .008, .005])


def cube_bounds(center, half, table_z, *, center_error=(0., 0., 0.), penetration=TABLE_PENETRATION_M):
    """Conservative AABB for any cube orientation above a known plane.

    Central symmetry: top=2*center_z-bottom. Since bottom>=table_z-penetration,
    top<=2*center_z-table_z+penetration, even for a tilted or airborne cube.
    Intersect this with the orientation-independent circumsphere AABB.
    Center error is a componentwise bound, not a standard deviation.
    """
    c=np.asarray(center,float); e=np.asarray(center_error,float)
    if c.shape!=(3,) or e.shape!=(3,) or not np.isfinite(np.r_[c,e,half,table_z,penetration]).all() or half<=0 or penetration<0 or np.any(e<0):
        raise ValueError('invalid_cube_geometry')
    floor=table_z-penetration; rad=np.sqrt(3.)*half
    # Minimum vertical half-extent of a cube is its half-side.
    if c[2]+e[2]+1e-9 < floor+half:
        raise ValueError('cube_center_below_feasible_height')
    lower=c-e-rad;upper=c+e+rad
    lower[2]=max(lower[2],floor)
    upper[2]=min(upper[2],2*(c[2]+e[2])-floor)
    if np.any(lower>upper):raise ValueError('invalid_cube_bounds')
    return lower,upper


def swept_bounds(points,hand,ref,home,margin=JAW_MARGIN_M):
    pts=np.asarray(points,float); h,r,g=(np.asarray(v,float) for v in (hand,ref,home))
    if pts.ndim!=2 or pts.shape[1]!=3 or len(pts)==0 or any(v.shape!=(3,) for v in (h,r,g)) or not np.isfinite(np.r_[pts.ravel(),h,r,g,margin]).all() or margin<0:
        raise ValueError('invalid_jaw_geometry')
    delta=np.stack([np.zeros(3),r-h,g-h])
    return pts.min(axis=0)+delta.min(axis=0)-margin,pts.max(axis=0)+delta.max(axis=0)+margin


def clearance(lower,upper,cube_lower,cube_upper,table_z):
    a,b,c,d=(np.asarray(v,float) for v in (lower,upper,cube_lower,cube_upper))
    if any(v.shape!=(3,) for v in (a,b,c,d)) or not np.isfinite(np.r_[a,b,c,d,table_z]).all() or np.any(a>b) or np.any(c>d):
        raise ValueError('invalid_clearance_bounds')
    sep=np.maximum(c-b,a-d)
    overlap=bool(np.all(sep<=0.))
    return dict(table_clearance_mm=float(1000*(a[2]-table_z)),cube_clearance_mm=float(1000*np.linalg.norm(np.maximum(sep,0.))),cube_vertical_separation_mm=float(1000*(a[2]-d[2])),table_block=bool(a[2]<table_z),cube_overlap=overlap)
