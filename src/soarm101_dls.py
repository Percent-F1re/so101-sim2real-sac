"""Shared five-joint position/axis DLS; parameters require real calibration."""
import numpy as np

def dls_velocity(jp,jr,error,current_axis,desired_axis,max_speed=.8,damping=.06,kp=5.,kr=3.):
    jp,jr,error,current_axis,desired_axis=(np.asarray(x,float) for x in (jp,jr,error,current_axis,desired_axis))
    if jp.shape!=(3,5) or jr.shape!=(3,5) or any(x.shape!=(3,) for x in (error,current_axis,desired_axis)):raise ValueError("invalid DLS shapes")
    if not np.isfinite(np.r_[jp.ravel(),jr.ravel(),error,current_axis,desired_axis,max_speed]).all() or max_speed<=0:raise ValueError('invalid IK input')
    inverse=jp.T@np.linalg.solve(jp@jp.T+damping**2*np.eye(3),np.eye(3))
    # Strict primary-task nullspace (SVD), damped secondary axis task.
    N=np.eye(5)-np.linalg.pinv(jp,rcond=1e-5)@jp
    A=-np.array([[0,-current_axis[2],current_axis[1]],[current_axis[2],0,-current_axis[0]],[-current_axis[1],current_axis[0],0]])@jr@N
    correction=desired_axis-current_axis
    dq=inverse@(kp*error)+N@A.T@np.linalg.solve(A@A.T+damping**2*np.eye(3),kr*correction)
    peak=np.max(np.abs(dq));return dq*min(1.,max_speed/max(peak,1e-12))

# Fixed world-frame nominal closing direction for a square, aligned object.
# TCP local +X is the nominal closing direction in the supplied native MJCF.
GRASP_YAW_RAD = np.pi / 2


def grasp_yaw(rotation):
    """Yaw of TCP local +X projected onto the horizontal world plane."""
    r = np.asarray(rotation, float)
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError('invalid TCP rotation')
    x = r[:, 0]
    if np.hypot(x[0], x[1]) < 1e-6:
        raise ValueError('closing direction has no horizontal projection')
    return float(np.arctan2(x[1], x[0]))


def yaw_error_rad(rotation, target_yaw=GRASP_YAW_RAD):
    delta = float(target_yaw) - grasp_yaw(rotation)
    return float(np.arctan2(np.sin(delta), np.cos(delta)))


def _skew(a):
    x,y,z=a
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def dls_grasp_velocity(jp, jr, error, rotation, desired_axis, max_speed=.8,
                       damping=.06, kp=5., kr=3., kyaw=5.,
                       target_yaw=GRASP_YAW_RAD, yaw_weight=.08, axis_weight=.02):
    """Weighted DLS for position, closing azimuth and soft tool-axis alignment.

    Five joints cannot generally realize a full six-dimensional pose. The
    two angular weights (m/rad scale) prioritize closing direction over tilt.
    Only the FK rotation and a commanded nominal direction are used here.
    Gains/weights require simulation and eventual hardware validation.
    """
    jp,jr,error,r,zref=(np.asarray(x,float) for x in (jp,jr,error,rotation,desired_axis))
    if jp.shape!=(3,5) or jr.shape!=(3,5) or error.shape!=(3,) or r.shape!=(3,3) or zref.shape!=(3,):
        raise ValueError('invalid grasp IK shapes')
    if not np.isfinite(np.r_[jp.ravel(),jr.ravel(),error,r.ravel(),zref,max_speed,damping,kp,kr,kyaw,target_yaw,yaw_weight,axis_weight]).all() or min(max_speed,damping,kp,kr,kyaw,yaw_weight,axis_weight)<=0:
        raise ValueError('invalid grasp IK input')
    x=r[:,0];z=r[:,2]
    radius2=float(x[0]**2+x[1]**2)
    if radius2<1e-8:
        raise ValueError('undefined horizontal closing direction')
    # d(atan2(x_y,x_x))/dt, with xdot = omega cross x.
    J_yaw=(np.array([-x[1],x[0],0.])/radius2)@(-_skew(x))@jr
    J_axis=-_skew(z)@jr
    A=np.vstack([jp,yaw_weight*J_yaw,axis_weight*J_axis])
    b=np.r_[kp*error,yaw_weight*kyaw*yaw_error_rad(r,target_yaw),axis_weight*kr*(zref-z)]
    dq=np.linalg.solve(A.T@A+damping**2*np.eye(5),A.T@b)
    peak=np.max(np.abs(dq))
    return dq*min(1.,max_speed/max(peak,1e-12))
