"""Parameterized two-wrist brake; gains are learnable from episodic MuJoCo returns."""

from collections import deque

import numpy as np

# Bounds are in the physical units used in step(). The first vector starts near the archived brake.
NAMES = (
    "speed_gate_mm_s",
    "roll_counts_per_mm_s",
    "pitch_counts_per_mm_s",
    "position_gain_per_s",
    "roll_accel_lead_s",
    "pitch_accel_lead_s",
    "roll_deadband_counts",
    "pitch_deadband_counts",
    "roll_takeup_counts",
    "pitch_takeup_counts",
    "roll_bias_counts",
    "pitch_bias_counts",
)
INITIAL = np.array([5.0, 0.21, 0.21, 0.36, 0.08, 0.08, 1.5, 1.5, 10.0, 3.0, 0.0, 0.0])
LOW = np.array([1.0, -0.15, -0.3, -0.25, -0.25, -0.25, 0.2, 0.2, 6.0, 1.0, -5.0, -5.0])
HIGH = np.array([12.0, 0.8, 0.8, 1.5, 0.45, 0.45, 4.0, 4.0, 15.0, 7.0, 5.0, 5.0])


class Feedback:
    def __init__(self, parameters):
        self.p = np.asarray(parameters, float)
        if self.p.shape != INITIAL.shape or not np.isfinite(self.p).all():
            raise ValueError("expected one finite value per gain")
        self.velocity_history = deque(maxlen=5)

    def step(self, obs):
        p = self.p
        pos, velocity = obs[:2] * 40, obs[2:4] * 80
        self.velocity_history.append(velocity)
        if velocity @ velocity <= p[0] ** 2:
            return (0.0, 0.0)
        dt = (len(self.velocity_history) - 1) / 30
        accel = np.clip(
            (velocity - self.velocity_history[0]) / max(dt, 1 / 30), -160.0, 160.0
        )
        predicted = velocity + p[4:6] * accel + p[3] * pos
        desired = np.clip(p[1:3] * predicted * [1.0, -1.0] + p[10:12], -11.0, 11.0)
        encoder = np.rint(obs[4:6] * 12)
        goal = np.rint(obs[6:8] * 32)
        error = desired - encoder
        # Move past the measured directional start threshold, with sufficient travel to
        # reach the desired encoder plateau. Hold the previous goal inside the deadband.
        up = np.maximum(encoder + p[8:10], desired + [5.0, 0.0])
        down = np.minimum(encoder - [p[8] + 1.0, 34.0], desired - [7.0, 29.0])
        target = np.where(error > p[6:8], up, np.where(error < -p[6:8], down, goal))
        return np.clip(np.rint(target) - goal, -2, 2) / 2
