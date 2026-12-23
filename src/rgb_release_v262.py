"""Simulation-only release recovery. A probe authorizes a jaw command, not a measurement.
No simulator object state, contact truth, or physical success flags enter this module.
"""
import math

RECOVERY_MODE = 'release-recovery'
EARLY_MODES = ('early-fixed', RECOVERY_MODE)
CANDIDATE_OPEN = .94
RELEASE_OPEN = .95
ANCHOR_AGE_S = .24
VERIFY_S = .16
DT_S = .04
EPS = 1e-9


class ReleaseRecovery:
    """One-shot per episode; fresh image permit is consumed only once.

    A permitted command sets the existing gripper target to fully open; the
    existing tracking hold keeps that target (never automatically recloses).
    Verification is observed, not an extension of tracking timeout.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.pending = None
        self.issued_at = None
        self.verification = None

    def new_frame(self, stamp, measured_open):
        self.pending = None
        if self.issued_at is None or self.verification is not None:
            return None
        elapsed = float(stamp - self.issued_at)
        if elapsed <= 0:
            return None
        if elapsed <= VERIFY_S + EPS and math.isfinite(measured_open) and measured_open >= RELEASE_OPEN:
            self.verification = 'opening_reached'
        elif elapsed >= VERIFY_S - EPS:
            self.verification = 'opening_not_verified_in_window'
        if self.verification is not None:
            return dict(reason=self.verification, elapsed_s=elapsed, measured_open=float(measured_open))
        return None

    def probe(self, early, estimator, view, low, high, *, stamp, step, lift, transfer,
              measured_open, commanded_open, target, center_z, remaining_missing):
        """Fit current silhouette for permission ONLY, never pass it to tracker."""
        self.pending = None
        if self.issued_at is not None:
            return {'reason':'already_issued'}
        if not all(map(math.isfinite, (stamp, measured_open, commanded_open))):
            return {'reason':'nonfinite_feedback'}
        if not (lift and transfer):
            return {'reason':'no_visual_milestones'}
        if not (CANDIDATE_OPEN <= measured_open < RELEASE_OPEN and CANDIDATE_OPEN <= commanded_open < 1.):
            return {'reason':'not_near_open'}
        if early.stamp is None:
            return {'reason':'no_recent_stereo'}
        age = float(stamp - early.stamp)
        # Need time for at least two new release frames, without extending hold.
        if not 0 < age or age + 2*DT_S > ANCHOR_AGE_S + EPS or remaining_missing < 2:
            return dict(reason='insufficient_recovery_window', age_s=age, remaining_missing=int(remaining_missing))
        p, fit = early.fit_release_geometry(estimator, view, low, high, stamp=stamp,
                                            target=target, center_z=center_z)
        if p is None:
            return dict(reason='probe_rejected', geometry=fit)
        self.pending = (int(step), float(stamp))
        return dict(reason='authorized_candidate', geometry=fit)

    def consume(self, *, source, stamp, step, measured_open, commanded_open):
        """Check frame identity and current feedback again before opening."""
        pending = self.pending
        self.pending = None
        if pending is None or self.issued_at is not None or source != 'last_position':
            return False
        if not all(map(math.isfinite, (stamp, measured_open, commanded_open))):
            return False
        if pending[0] != step or abs(pending[1]-stamp)>EPS:
            return False
        if not (CANDIDATE_OPEN <= measured_open < RELEASE_OPEN and CANDIDATE_OPEN <= commanded_open < 1.):
            return False
        self.issued_at = float(stamp)
        return True
