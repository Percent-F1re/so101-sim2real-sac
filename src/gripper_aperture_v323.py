"""V3.2.3 real-task-only aperture adaptation. No hardware writes.

Keep measured gap and equivalent policy gap distinct. Preserve the original
40 mm grasp region (including the 52 mm visual contact upper bound), compress
only larger openings, and never extrapolate the V302 calibration.
"""
import math
from src.soarm101_native_geometry import NOMINAL_GRIPPER_RANGE, jaw_gap_m, angle_for_gap_m, release_gap_m

ANCHOR_MM = 52.0
MIN_COMMAND_MM = 36.0
SIM_MIN_MM = jaw_gap_m(NOMINAL_GRIPPER_RANGE[0])*1000
SIM_MAX_MM = jaw_gap_m(NOMINAL_GRIPPER_RANGE[1])*1000
SIM_RELEASE_MM = release_gap_m(*NOMINAL_GRIPPER_RANGE)*1000

class ApertureAdapter:
    def __init__(self, measured):
        self.measured = measured
        self.min_mm = float(measured.gaps[0])
        self.max_mm = min(float(measured.gaps[-1]), SIM_MAX_MM)
        if not (0 <= self.min_mm <= MIN_COMMAND_MM < ANCHOR_MM < self.max_mm <= SIM_MAX_MM):
            raise ValueError('measured aperture must cover 36 mm grasp and opening beyond 52 mm')
        self.release_mm = self.policy_to_physical_mm(SIM_RELEASE_MM)
        for gap in (MIN_COMMAND_MM, 38., 40., ANCHOR_MM, self.release_mm, self.max_mm):
            self.measured.gap_mm_to_feedback(gap)

    @staticmethod
    def _checked(x, lo, hi):
        x = float(x)
        if not math.isfinite(x) or x < lo-1e-9 or x > hi+1e-9:
            raise ValueError(f'aperture {x} outside [{lo}, {hi}]; no extrapolation')
        return min(hi, max(lo, x))

    def policy_to_physical_mm(self, gap):
        g = self._checked(gap, max(SIM_MIN_MM, self.min_mm), SIM_MAX_MM)
        if g <= ANCHOR_MM: return g
        if g == SIM_MAX_MM: return self.max_mm
        return ANCHOR_MM+(g-ANCHOR_MM)*(self.max_mm-ANCHOR_MM)/(SIM_MAX_MM-ANCHOR_MM)

    def physical_to_policy_mm(self, gap):
        g = self._checked(gap, max(SIM_MIN_MM, self.min_mm), self.max_mm)
        if g <= ANCHOR_MM: return g
        if g == self.max_mm: return SIM_MAX_MM
        return ANCHOR_MM+(g-ANCHOR_MM)*(SIM_MAX_MM-ANCHOR_MM)/(self.max_mm-ANCHOR_MM)

    def feedback_to_gap_mm(self, feedback):
        return self.measured.feedback_to_gap_mm(feedback)

    def gap_mm_to_feedback(self, gap):
        return self.measured.gap_mm_to_feedback(gap)

    def nominal_sim_rad_to_feedback(self, angle):
        a = self._checked(angle, *NOMINAL_GRIPPER_RANGE)
        return self.gap_mm_to_feedback(self.policy_to_physical_mm(jaw_gap_m(a)*1000))

    def feedback_to_nominal_sim_rad(self, feedback):
        gap = self.physical_to_policy_mm(self.feedback_to_gap_mm(feedback))
        if gap == SIM_MAX_MM: return NOMINAL_GRIPPER_RANGE[1]
        if gap == SIM_MIN_MM: return NOMINAL_GRIPPER_RANGE[0]
        return angle_for_gap_m(gap/1000)

    def describe(self):
        return dict(anchor_mm=ANCHOR_MM, measured_min_mm=self.min_mm,
                    measured_max_mm=float(self.measured.gaps[-1]),
                    physical_open_command_mm=self.max_mm,
                    policy_open_mm=SIM_MAX_MM, physical_release_mm=self.release_mm,
                    policy_release_mm=SIM_RELEASE_MM, physical_min_command_mm=MIN_COMMAND_MM,
                    physical_open_feedback=self.gap_mm_to_feedback(self.max_mm))
