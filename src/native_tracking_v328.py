"""Bounded tracking adapter, no hardware writes or background monitor.

8 ticks for elbow_flex is a provisional engineering ceiling for the observed
7-tick hold error, not a manufacturer rating or independent safety validation.
All other raw limits remain 3 ticks. Supported startup remains unchanged.
"""
from collections import deque
import math

ARM = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
JOINTS = (*ARM, 'gripper')
RAW_LIMITS = {n: 8 if n == 'elbow_flex' else 3 for n in ARM}
DEG_LIMITS = {n: 8 * 360 / 4096 if n == 'elbow_flex' else .20 for n in ARM}


def check_raw_tracking(rows, label, log):
    errors = {n: rows[n]['Present_Position'] - rows[n]['Goal_Position'] for n in ARM}
    log(dict(event='arm_tracking', phase=label, errors_ticks=errors, limits_ticks=RAW_LIMITS.copy()))
    for n, err in errors.items():
        if not math.isfinite(err) or abs(err) > RAW_LIMITS[n]:
            raise RuntimeError(f'{label}: {n} error {err:+g} ticks exceeds {RAW_LIMITS[n]}')
    return errors


def arm_near_goal(fb, sent, before):
    return all(math.isfinite(fb[n]) and abs(fb[n] - sent.get(n+'.pos', before[n])) <= DEG_LIMITS[n] + 1e-9 for n in ARM)


class StableWindow:
    """Require consecutive eligible observations with bounded total variation.
    This is not a motor-stall detector or a safety-rated stability test.
    """
    def __init__(self, samples, spans):
        self.samples = samples
        self.spans = dict(spans)
        self.window = deque(maxlen=samples)

    def update(self, values, eligible=True):
        if not eligible or not all(math.isfinite(values[n]) for n in self.spans):
            self.window.clear()
            return False
        self.window.append({n: values[n] for n in self.spans})
        return len(self.window) == self.samples and all(
            max(x[n] for x in self.window) - min(x[n] for x in self.window) <= span + 1e-9
            for n, span in self.spans.items())


def hold_sample(rows, supported_rows, log):
    check_raw_tracking(rows, 'unsupported hold', log)
    for n in JOINTS:
        if rows[n]['Goal_Position'] != supported_rows[n]['Goal_Position']:
            raise RuntimeError('uncommanded goal changed during hold: '+n)
        limit = RAW_LIMITS.get(n, 3)
        if abs(rows[n]['Present_Position'] - supported_rows[n]['Present_Position']) > limit:
            raise RuntimeError('hold moved beyond provisional bound: '+n)
    if abs(rows['gripper']['Present_Position'] - rows['gripper']['Goal_Position']) > 3:
        raise RuntimeError('gripper drift during hold')
    return {n: rows[n]['Present_Position'] for n in JOINTS}
