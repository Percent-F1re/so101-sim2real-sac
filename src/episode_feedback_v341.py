"""Goal residuals are diagnostic only; bounded measured-motion checks remain.
Not a safety-rated controller. No hardware access in this module.
"""
import math
from src.native_tracking_v329 import ARM, JOINTS, raw_errors
from src.native_pickplace_v32 import MAX_ARM_STEP_DEG, ENCODER_DEG
from src.episode_feedback_v340 import axis_report, update_milestones


def log_residuals(rows, phase, log):
    errors = raw_errors(rows)
    log(dict(event='arm_tracking', phase=phase, errors_ticks=errors,
             residual_policy='diagnostic_only'))
    return errors


class ResponseGuard:
    """Check actual motion, not distance remaining to the commanded goal.

    One tick is allowed for encoder sampling/quantization. The raw goal bound
    is derived from the existing step bound plus two ticks for quantization
    and snapshot skew. Five consecutive same-direction requests of at least
    two ticks with zero observed motion are treated as a possible stall.
    These are provisional software guards, not hardware ratings.
    """
    def __init__(self):
        self.last_goals = None
        self.reset_streak()

    def reset_streak(self):
        self.streak = dict.fromkeys(ARM, 0)
        self.direction = dict.fromkeys(ARM, 0)

    def check_before(self, rows):
        if self.last_goals is not None and any(rows[n]['Goal_Position'] != self.last_goals[n] for n in JOINTS):
            raise RuntimeError('goal registers changed between policy cycles')

    def validate(self, before, after, sent, log):
        axes = axis_report(before, after)
        limit = math.ceil(MAX_ARM_STEP_DEG / ENCODER_DEG) + 2
        for n in ARM:
            r = axes[n]
            req, moved = r['requested_ticks'], r['moved_ticks']
            if not all(math.isfinite(x) for x in (req, moved)):
                raise RuntimeError('invalid encoder response: '+n)
            if n+'.pos' in sent and abs(req)>limit:
                raise RuntimeError('raw command exceeds bounded step: '+n)
            if not min(0, req)-1 <= moved <= max(0, req)+1:
                raise RuntimeError('actual motion outside commanded segment: '+n)
        for n in ARM:
            r=axes[n];req=r['requested_ticks'];moved=r['moved_ticks']
            direction=1 if req>0 else -1 if req<0 else 0
            if n+'.pos' in sent and abs(req)>=2 and moved==0:
                self.streak[n] = self.streak[n]+1 if self.direction[n]==direction else 1
                self.direction[n] = direction
            else:
                self.streak[n]=0;self.direction[n]=0
        log(dict(event='measured_response_guard', axes=axes,
                 no_response_streak=self.streak.copy(), residual_policy='diagnostic_only'))
        for n in ARM:
            if self.streak[n]>=5:
                raise RuntimeError('five consecutive same-direction commands without encoder motion: '+n)
        self.last_goals = {n:after[n]['Goal_Position'] for n in JOINTS}
        return axes
