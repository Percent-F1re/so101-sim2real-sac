"""Real deployment table geometry in the existing MuJoCo world (metres).
No coordinate remapping, extrapolated observations or actuator access.
"""
import numpy as np


class TablePlane:
    def __init__(self, origin, normal):
        o, n = np.asarray(origin, float), np.asarray(normal, float)
        if o.shape != (3,) or n.shape != (3,) or not np.isfinite(np.r_[o,n]).all() or np.linalg.norm(n)<1e-9:
            raise ValueError('invalid calibrated table plane')
        n=n/np.linalg.norm(n)
        # Same orientation gate as the original native startup.
        if n[2]<.998:raise ValueError('physical table plane not aligned with policy world')
        self.origin=o.copy();self.normal=n.copy()
        self.origin.setflags(write=False);self.normal.setflags(write=False)

    @classmethod
    def horizontal(cls,z):
        return cls([0,0,float(z)],[0,0,1])

    @classmethod
    def from_calibration(cls,T_WP,table_z_m):
        T=np.asarray(T_WP,float)
        if T.shape!=(4,4) or not np.isfinite(T).all() or not np.isfinite(table_z_m):raise ValueError('invalid table calibration transform')
        return cls(T[:3,3]+T[:3,2]*float(table_z_m),T[:3,2])

    def height(self,p):
        """Signed normal distance from physical tabletop; not a Z estimate."""
        p=np.asarray(p,float)
        if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('invalid table height point')
        return float(self.normal@(p-self.origin))

    def z_at(self,xy,height=0.):
        """World Z on the parallel plane at specified normal height."""
        xy=np.asarray(xy,float)
        if xy.shape!=(2,) or not np.isfinite(np.r_[xy,height]).all():raise ValueError('invalid local table coordinates')
        return float(self.origin[2]+(height-self.normal[:2]@(xy-self.origin[:2]))/self.normal[2])

    def describe(self):
        return dict(origin_world_mm=(self.origin*1000).tolist(),normal_world=self.normal.tolist(),tilt_deg=float(np.degrees(np.arccos(np.clip(self.normal[2],-1,1)))))
