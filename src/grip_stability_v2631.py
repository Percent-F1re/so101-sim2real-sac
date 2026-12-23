"""Simulation-only, observable grip supervision. SI units.

Nominal aperture is NOT contact force. No object truth, contact or torque
signals are used for decisions. Defaults are hypotheses for a paired demo.
"""
from collections import deque
import numpy as np
from src.soarm101_native_geometry import jaw_gap_m, angle_for_gap_m

MODE = "controlled-stable"
TIGHT_MODE = "controlled-stable-34"
GAP_TARGET = .036
GAP_STEP = .00025          # at most 0.25 mm nominal aperture / 40 ms
PRELOAD_TIMEOUT = .60
STABLE_FRAMES = 5
STABLE_SPREAD = .0015
SLIP_PAUSE = .003
SLIP_ABORT = .006
SLIP_RESUME = .002
SLIP_TIMEOUT = .20
DT = .04

class GripStability:
    def __init__(self, *, target_gap=GAP_TARGET):
        if target_gap not in (GAP_TARGET, .034):
            raise ValueError('unsupported experimental grip target')
        self.target_gap=float(target_gap)
        # Extra bounded time for the additional 2 mm closing travel only.
        self.preload_timeout=PRELOAD_TIMEOUT+(.32 if target_gap==.034 else 0.)
        self.reset()

    def reset(self):
        self.origin = None
        self.goal_gap = None
        self.started = None
        self.anchor = None
        self.samples = deque(maxlen=STABLE_FRAMES)
        self.last_stamp = None
        self.pause_at = None
        self.recovered = 0
        self.last = {}

    def begin(self, rel, stamp, current_jaw):
        self.reset()
        self.origin = np.asarray(rel, float).copy()
        self.started = float(stamp)
        # Never open a grip that already has a tighter nominal command.
        self.goal_gap = min(self.target_gap, jaw_gap_m(current_jaw))

    def missing(self):
        self.samples.clear()
        self.last_stamp = None
        self.recovered = 0

    def _fresh(self, stamp):
        contiguous = self.last_stamp is not None and abs(stamp-self.last_stamp-DT) <= 1e-6
        if not contiguous:
            self.samples.clear()
            self.recovered = 0
        self.last_stamp = float(stamp)
        return contiguous

    def preload(self, rel, stamp, jaw, measured_gap):
        """Return (status, next command). Caller must check robot geometry."""
        rel = np.asarray(rel, float)
        now = float(stamp)
        if not np.isfinite(np.r_[rel,now,jaw,measured_gap]).all() or self.origin is None:
            return "grip_invalid_feedback", jaw
        if self.last_stamp is not None and now <= self.last_stamp:
            return "grip_invalid_timestamp", jaw
        self._fresh(now)
        drift = float(np.linalg.norm(rel-self.origin))
        gap = jaw_gap_m(jaw)
        self.last = dict(stage="preload", origin_drift_mm=1000*drift,
                         goal_gap_mm=1000*self.goal_gap, command_gap_mm=1000*gap,
                         measured_gap_mm=1000*measured_gap)
        if drift >= SLIP_PAUSE:
            return "grip_preload_slip", jaw
        if now-self.started > self.preload_timeout+1e-9:
            return "grip_preload_timeout", jaw
        # Keep the old geometric proxy's measured gap limits.
        if not .022 <= measured_gap <= .052:
            return "grip_invalid_gap", jaw
        if gap > self.goal_gap+1e-8:
            target = max(self.goal_gap, gap-GAP_STEP)
            self.samples.clear()
            return "grip_preload", min(float(jaw), angle_for_gap_m(target))
        self.samples.append(rel.copy())
        spread = max(float(np.linalg.norm(a-b)) for a in self.samples for b in self.samples)
        self.last.update(stable_samples=len(self.samples), spread_mm=1000*spread)
        if len(self.samples)==STABLE_FRAMES and spread<=STABLE_SPREAD:
            self.anchor = np.mean(self.samples, axis=0)
            return "grip_ready", jaw
        return "grip_stabilize", jaw

    def monitor(self, rel, stamp):
        """Only fresh stereo is accepted; pause cannot reset the reference."""
        rel = np.asarray(rel, float)
        now = float(stamp)
        if self.anchor is None or not np.isfinite(np.r_[rel,now]).all():
            return "grip_invalid_feedback"
        if self.last_stamp is not None and now <= self.last_stamp:
            return "grip_invalid_timestamp"
        self._fresh(now)
        drift = float(np.linalg.norm(rel-self.anchor))
        origin_drift = float(np.linalg.norm(rel-self.origin))
        self.last = dict(stage="monitor", drift_mm=1000*drift,
                         origin_drift_mm=1000*origin_drift,
                         pause_at_s=self.pause_at)
        if max(drift,origin_drift) >= SLIP_ABORT:
            return "grip_slip_limit"
        if self.pause_at is None and max(drift,origin_drift) >= SLIP_PAUSE:
            self.pause_at = now
            self.recovered = 0
        if self.pause_at is not None:
            if now-self.pause_at > SLIP_TIMEOUT+1e-9:
                return "grip_slip_timeout"
            self.recovered = self.recovered+1 if max(drift,origin_drift) <= SLIP_RESUME else 0
            self.last["recovery_samples"] = self.recovered
            if self.recovered >= 3:
                self.pause_at = None
                self.recovered = 0
            else:
                return "grip_slip_hold"
        return "ok"
