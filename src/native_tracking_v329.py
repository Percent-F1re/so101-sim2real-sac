"""Loaded reset based on stable measured position, not exact goal arrival.

No new motor writes or automatic goal chasing. The existing .9 degree
per-command arm step is also a provisional HARD elbow displacement/tracking
ceiling, not a hardware rating. Other axes retain v328 guards. Goal error is
logged during settling; it is not the criterion for declaring a pose stable.
"""
import math
from src.native_tracking_v328 import ARM, JOINTS, RAW_LIMITS, DEG_LIMITS, StableWindow
from src.native_pickplace_v32 import MAX_ARM_STEP_DEG, ENCODER_DEG

ELBOW = 'elbow_flex'
# Use an existing engineering motion bound, round down to whole encoder ticks.
HARD_RAW = dict(RAW_LIMITS, elbow_flex=math.floor(MAX_ARM_STEP_DEG/ENCODER_DEG))
HARD_DEG = dict(DEG_LIMITS, elbow_flex=HARD_RAW[ELBOW]*ENCODER_DEG)


def raw_errors(rows):
    errors = {n: rows[n]['Present_Position'] - rows[n]['Goal_Position'] for n in ARM}
    if not all(math.isfinite(x) for x in errors.values()):
        raise RuntimeError('nonfinite raw tracking feedback')
    return errors


def check_raw_tracking(rows, label, log):
    """Runtime hard envelope, not the loaded-hold stability criterion."""
    errors = raw_errors(rows)
    log(dict(event='arm_tracking', phase=label, errors_ticks=errors,
             hard_limits_ticks=HARD_RAW.copy()))
    for n, err in errors.items():
        if abs(err) > HARD_RAW[n]:
            raise RuntimeError(f'{label}: {n} outside hard tracking envelope ({err:+g} ticks)')
    return errors


def arm_near_goal(fb, sent, before):
    return all(math.isfinite(fb[n]) and abs(fb[n] - sent.get(n+'.pos', before[n])) <= HARD_DEG[n]+1e-9 for n in ARM)


def hold_sample(rows, supported_rows, log):
    """During loaded settling, observe actual displacement, not target error.

    The supported pose remains fixed for the entire wait, so the displacement
    bound cannot walk with a slowly falling arm. Goal registers must not change.
    The gripper is not part of the gravity accommodation.
    """
    errors = raw_errors(rows)
    positions = {n: rows[n]['Present_Position'] for n in JOINTS}
    displacement = {n: positions[n] - supported_rows[n]['Present_Position'] for n in JOINTS}
    log(dict(event='loaded_hold_sample', errors_ticks=errors,
             displacement_ticks=displacement, raw_positions=positions))
    for n in JOINTS:
        if not math.isfinite(displacement[n]):
            raise RuntimeError('nonfinite loaded hold: '+n)
        if rows[n]['Goal_Position'] != supported_rows[n]['Goal_Position']:
            raise RuntimeError('uncommanded goal changed during hold: '+n)
        if abs(displacement[n]) > HARD_RAW.get(n, 3):
            raise RuntimeError('loaded hold moved beyond hard displacement envelope: '+n)
    if abs(rows['gripper']['Present_Position'] - rows['gripper']['Goal_Position']) > 3:
        raise RuntimeError('gripper drift during hold')
    return positions
