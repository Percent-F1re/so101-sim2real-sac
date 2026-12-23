"""Opt-in simulation experiment; only camera geometry and robot proprioception.
Not a hardware safety certificate. No simulator object truth or contact flags.
"""
import numpy as np
from src.soarm101_vision import blob


def stereo_failure(views, low, high):
    """Explain rejection with the same tests as the unchanged RGB locator."""
    bs = [blob(v) for v in views]
    record = {'blobs': [b is not None for b in bs]}
    if any(b is None for b in bs):
        return dict(record, reason='missing_or_rejected_blob')
    o = np.asarray([v.origin for v in views], float)
    d = np.asarray([v.ray(b[0]) for v, b in zip(views, bs)], float)
    if not np.isfinite(np.r_[o.ravel(), d.ravel()]).all() or np.any(np.linalg.norm(d, axis=1) < 1e-9):
        return dict(record, reason='invalid_rays')
    d /= np.linalg.norm(d, axis=1)[:, None]
    dot = float(np.clip(d[0] @ d[1], -1, 1))
    record['ray_angle_deg'] = float(np.rad2deg(np.arccos(abs(dot))))
    if abs(dot) > np.cos(np.deg2rad(8.)):
        return dict(record, reason='ray_angle')
    t = np.linalg.lstsq(np.column_stack([d[0], -d[1]]), o[1] - o[0], rcond=None)[0]
    if np.any(t <= 0):
        return dict(record, reason='behind_camera')
    pp = o + t[:, None] * d
    residual = float(np.linalg.norm(pp[0] - pp[1]))
    record['ray_residual_mm'] = residual * 1000
    p = pp.mean(axis=0)
    record['candidate_m'] = p.tolist()
    if residual > .015:
        return dict(record, reason='ray_residual')
    if not np.isfinite(p).all() or np.any(p < low) or np.any(p > high):
        return dict(record, reason='workspace')
    return dict(record, reason='locator_rejected_other')


class EarlyFixedRelease:
    """Retain only a recent actual stereo measurement; never re-anchor on mono."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.anchor = None
        self.stamp = None

    def stereo(self, p, stamp):
        self.anchor = np.asarray(p, float).copy()
        self.stamp = float(stamp)

    def estimate(self, estimator, view, low, high, *, stamp, lift, transfer,
                 measured_open, commanded_open, target, center_z):
        def reject(reason, **kw):
            return None, dict(reason=reason, **kw)
        if not (lift and transfer):
            return reject('no_visual_milestones')
        if measured_open < .95 or commanded_open < .8:
            return reject('jaw_not_open')
        return self.fit_release_geometry(estimator, view, low, high, stamp=stamp, target=target, center_z=center_z)

    def fit_release_geometry(self, estimator, view, low, high, *, stamp, target, center_z):
        # Geometry only: callers must independently enforce the jaw/history gate.
        # A recovery probe is never forwarded to the tracker as a measurement.
        def reject(reason, **kw):
            return None, dict(reason=reason, **kw)
        if self.anchor is None or self.stamp is None:
            return reject('no_recent_stereo')
        age = float(stamp - self.stamp)
        if not 0 < age <= .24 + 1e-9:
            return reject('stereo_anchor_expired', age_s=age)
        target = np.asarray(target, float)
        if abs(self.anchor[2] - center_z) > .025 or np.linalg.norm(self.anchor[:2] - target) > .035:
            return reject('anchor_not_near_release', age_s=age)
        # Existing free-XYZ silhouette fit, not a ray/table intersection.
        # Keep the original fit residual, ambiguity and shift limits.
        if estimator.anchor is None or not np.array_equal(estimator.anchor, self.anchor):
            estimator.stereo(self.anchor)
        p = estimator.estimate(view, low, high)
        diag = dict(age_s=age, fit=dict(estimator.last))
        if p is None:
            return reject('fit_rejected', **diag)
        p = np.asarray(p, float)
        if p.shape != (3,) or not np.isfinite(p).all() or np.any(p < low) or np.any(p > high):
            return reject('invalid_fit', **diag)
        if abs(p[2] - center_z) > .010 or np.linalg.norm(p[:2] - target) > .020:
            return reject('fit_outside_release_region', **diag)
        return p, dict(reason='accepted', measurement_m=p.tolist(), **diag)
