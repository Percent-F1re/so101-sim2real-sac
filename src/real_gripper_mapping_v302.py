"""Offline gripper aperture candidate. No motor commands or extrapolation."""
import json
import numpy as np
from src.soarm101_native_geometry import jaw_gap_m, angle_for_gap_m, NOMINAL_GRIPPER_RANGE

class GripperMapping:
    def __init__(self, config):
        if config.get("schema") != "so101-gripper-candidate-v302" or config.get("hardware_motion_authorized") is not False:
            raise ValueError("expected offline V302 candidate")
        knots = config["knots"]
        self.feedback = np.array([k["feedback"] for k in knots], dtype=float)
        self.gaps = np.array([k["gap_mm"] for k in knots], dtype=float)
        if (len(knots)<3 or not np.isfinite(np.r_[self.feedback,self.gaps]).all()
            or np.any(np.diff(self.feedback)<=0) or np.any(np.diff(self.gaps)<=0)
            or self.gaps[0]<0):
            raise ValueError("invalid monotonic calibration knots")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @staticmethod
    def _interp(value, xp, fp):
        value=float(value)
        if not np.isfinite(value) or not xp[0]<=value<=xp[-1]:
            raise ValueError(f"value {value} outside measured interval [{xp[0]}, {xp[-1]}]; no extrapolation")
        return float(np.interp(value,xp,fp))

    def feedback_to_gap_mm(self, feedback):
        return self._interp(feedback,self.feedback,self.gaps)

    def gap_mm_to_feedback(self, gap_mm):
        return self._interp(gap_mm,self.gaps,self.feedback)

    def feedback_to_nominal_sim_rad(self, feedback):
        return angle_for_gap_m(self.feedback_to_gap_mm(feedback)/1000.)

    def nominal_sim_rad_to_feedback(self, angle):
        angle=float(angle)
        if not np.isfinite(angle) or not NOMINAL_GRIPPER_RANGE[0]<=angle<=NOMINAL_GRIPPER_RANGE[1]:
            raise ValueError("outside nominal sim joint range")
        gap = jaw_gap_m(angle)*1000.
        # Snap only numerical roundoff at the measured endpoints.
        for endpoint in (self.gaps[0], self.gaps[-1]):
            if abs(gap-endpoint)<=1e-10:
                gap=float(endpoint)
        return self.gap_mm_to_feedback(gap)

