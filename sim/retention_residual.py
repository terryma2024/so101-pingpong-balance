"""Residual PPO actuator interface for a fan with uncertain breakaway and motor deadband."""

import numpy as np

from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv
from sim.retention_feedback import INITIAL, Feedback


def residual_increment(obs, residual, brake):
    # A quiet ball allows the pitch command to traverse target slack inside the measured
    # deadband. The target stays at/below the encoder, so this alone cannot lift the wrist.
    reference = brake.step(obs)
    velocity = obs[2:4] * 80
    if velocity @ velocity < 4.0**2:
        enc = np.rint(obs[4:6] * 12)
        goal = np.rint(obs[6:8] * 32)
        return np.array([0.0, np.clip(enc[1] - 2 - goal[1], -2, 2) / 2])
    return np.clip(np.asarray(reference) + np.clip(residual, -1, 1), -1, 1)


class ResidualEnv(RetentionEnv):
    """PPO samples an adjustment to the velocity brake; both share the 30 Hz slew limiter."""

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = dict(options or {})
        # Keep the original bank and add measured-response-compatible easier-start cases.
        mobile = self.rng.random() < 0.5
        if mobile:
            roll, threshold, tilt = ((0.0002, 0.00035, 0.0), (0.0003, 0.00045, 0.35))[
                self.rng.integers(2)
            ]
            options.setdefault(
                "contact", Contact(self.rng.uniform(0.04, 0.08), roll, threshold)
            )
            options.setdefault("lateral_grade_offset", tilt)
        if self.rng.random() < 0.28:
            options.setdefault(
                "slip_patch",
                [*self.rng.uniform(-18, 18, 2), self.rng.uniform(7, 18), 0.4, 0.65],
            )
        self.brake = Feedback(INITIAL)
        self.latest, info = super().reset(options=options)
        return self.latest, info

    def step(self, action):
        combined = residual_increment(self.latest, action, self.brake)
        self.latest, r, term, trunc, info = super().step(combined)
        return self.latest, r, term, trunc, info
