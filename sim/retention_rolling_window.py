"""Experimental camera feedback for the measured SO-101 rolling-ball simulation."""

import numpy as np

from sim.retention_pulse import RobustPulseController


class RollingController(RobustPulseController):
    """Apply a trained two-axis correction using recent camera motion."""

    def __init__(self, config):
        super().__init__(config["base"])
        weights = np.asarray(config["weights"], dtype=float)
        if weights.shape != (14,) or not np.isfinite(weights).all():
            raise ValueError("expected fourteen finite residual weights")
        self.weight = weights.reshape(2, 7)
        self.anchor = None
        self.activity = 0.0

    def step(self, obs):
        tick = self.tick
        action = super().step(obs)
        pos = obs[:2] * 40
        if self.anchor is None:
            self.anchor = pos.copy()
        if len(self.frames) < 2 or tick < 24 or obs[8] > 0.15:
            self.anchor = pos.copy()
            return action
        stamp, new = self.frames[-1]
        old_stamp, old = self.frames[-2]
        vel = 0.5 * (new - old) / max(0.03, stamp - old_stamp) + 0.5 * obs[2:4] * 80
        delta = pos - self.anchor
        self.activity = max(self.activity * 0.88, min(1.0, np.linalg.norm(delta) / 3.0))
        self.anchor += 0.08 * delta
        if self.activity < 0.15 or self.started == tick:
            return action
        features = np.r_[
            np.clip(pos / 25, -2, 2),
            np.clip(vel / 50, -2, 2),
            np.clip(delta / 7, -2, 2),
            1.0,
        ]
        residual = np.tanh(self.weight @ features) * self.activity
        return np.clip(action + residual, -1, 1)
