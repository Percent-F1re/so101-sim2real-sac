"""SO101 native-jaw nominal geometry from the supplied STL/MJCF.

The aperture model is a geometric proxy, not a force or tactile measurement.
It must be calibrated against the physical gripper before hardware deployment.
"""
import numpy as np

NATIVE_FINGERS = ("gripper", "moving_jaw_so101_v1")
NATIVE_CONTACT_GEOMS = ("so101_native_fixed_contact", "so101_native_moving_contact")
# Candidate nominal TCP, offset toward the opening (+local X) to clear
# the fixed jaw convex hull during a top-down approach to a 40 mm cube.
# Geometry-only calibration; confirm physical grasp and real measurements.
TCP_LOCAL_M = np.array([.032, 0., -.091])
NOMINAL_GRIPPER_RANGE = (-.174533, 1.74533)


def jaw_gap_m(angle):
    """Projected distance between nominal opposing fingertip reference points (m)."""
    a = float(angle)
    if not np.isfinite(a):
        raise ValueError("nonfinite gripper angle")
    a = np.clip(a, *NOMINAL_GRIPPER_RANGE)
    return float(max(0., .0281 - .0123*np.cos(a) + .0676*np.sin(a)))


def angle_for_gap_m(target_gap_m, closed=NOMINAL_GRIPPER_RANGE[0],
                    opened=NOMINAL_GRIPPER_RANGE[1]):
    """Invert the monotone nominal aperture curve with bounded bisection."""
    target = float(target_gap_m)
    lo, hi = float(closed), float(opened)
    if not np.isfinite(target) or not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("invalid target gap or gripper limits")
    g_lo, g_hi = jaw_gap_m(lo), jaw_gap_m(hi)
    if target < g_lo or target > g_hi:
        raise ValueError(
            f"target gap {target:.6f} m outside nominal range [{g_lo:.6f}, {g_hi:.6f}] m"
        )
    # The nominal curve is monotone over the SO-ARM101 joint range.
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if jaw_gap_m(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gripper_action_for_gap_m(target_gap_m, closed=NOMINAL_GRIPPER_RANGE[0],
                             opened=NOMINAL_GRIPPER_RANGE[1]):
    """Map a desired nominal aperture to the environment's [-1, 1] action."""
    q = angle_for_gap_m(target_gap_m, closed, opened)
    fraction = (q - float(closed)) / (float(opened) - float(closed))
    return float(2.0 * fraction - 1.0)


def release_gap_m(closed, opened):
    return jaw_gap_m(float(closed) + .8 * (float(opened) - float(closed)))
