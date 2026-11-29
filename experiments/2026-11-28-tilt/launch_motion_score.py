"""Two-frame directional displacement in recorded control-loop time."""

import numpy as np


def support_rows(t, frame, pos, cutoff):
    fresh = np.r_[True, np.diff(frame) > 0] if len(t) else np.zeros(0, bool)
    baseline = fresh & np.isfinite(pos).all(axis=1) & (t >= -1.5) & (t < 0)
    active = np.flatnonzero(fresh & (t >= 0) & (t <= cutoff))
    rows = active[1:]
    if not baseline.any() or not len(rows):
        return rows, np.zeros(len(rows)), np.zeros(len(rows), bool), baseline
    delta = pos[active] - np.median(pos[baseline], axis=0)
    length = np.linalg.norm(delta, axis=1)
    direction = delta[1:] / np.maximum(length[1:, None], 1e-9)
    support = np.minimum(length[1:], np.sum(delta[:-1] * direction, axis=1))
    valid = (np.diff(frame[active]) <= .15) & (t[rows]-frame[rows] <= .15) & np.isfinite(support)
    return rows, np.where(valid, np.maximum(support, 0), 0), valid, baseline
