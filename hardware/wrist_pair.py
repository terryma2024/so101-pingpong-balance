"""Local two-wrist predictor for the measured SO101 and fan working pose."""

import numpy as np

COUNT_DEG = 360 / 4095
SLOPE_SIGN = np.array([1.0, -1.0])  # wrist roll raises the right edge, flex lowers the tip
ACCEL_PER_DEG = 102.73  # hollow shell, (3/5) g, in mm/s² per degree
GRID = np.arange(-20.0, 21.0, 2.0)
FIRST = np.repeat(GRID, len(GRID))[:, None]
SECOND = np.tile(GRID, len(GRID))[:, None]


class WristPairPredictor:
    def __init__(self, roll_reference, pitch_reference, neutral_deg, max_deg):
        self.level, self.hold = np.asarray([roll_reference, pitch_reference]).T
        self.low = (np.maximum(0.0, neutral_deg) - max_deg) / COUNT_DEG
        self.high = (np.minimum(0.0, neutral_deg) + max_deg) / COUNT_DEG
        self.tick = None

    def observe(self, position_mm, fresh, tick, encoder_deg):
        """Estimate position, velocity and residual downhill acceleration in both axes."""
        acceleration = -ACCEL_PER_DEG * SLOPE_SIGN * (encoder_deg - self.level)
        if self.tick is None:
            self.state = np.stack([position_mm, np.zeros(2), np.zeros(2)])
            self.covariance = np.diag([2.0, 49.0, 256.0])
            self.acceleration = acceleration
            self.tick = tick
        dt = tick - self.tick
        half_dt2 = dt**2 / 2
        dynamics = np.array([[1.0, dt, half_dt2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        self.state = dynamics @ self.state + np.outer([half_dt2, dt, 0.0], self.acceleration)
        covariance = dynamics @ self.covariance @ dynamics.T + dt * np.diag([0.05, 45.0, 20.0])
        if fresh:
            # The centroid belongs to the preceding camera exposure.
            lag = 1 / 30
            observation = np.array([1.0, -lag, lag**2 / 2])
            residual = position_mm - observation @ self.state - lag**2 / 2 * self.acceleration
            gain = covariance @ observation / (observation @ covariance @ observation + 1.4**2)
            self.state += np.outer(gain, residual)
            covariance -= np.outer(gain, observation @ covariance)
        self.covariance = covariance
        self.tick = tick
        self.acceleration = acceleration

    def target_deg(self, encoder_deg, command_deg, setpoint_right_mm=0.):
        """Score 21×21 two-block register trajectories independently for each axis."""
        goal = command_deg / COUNT_DEG
        encoder = (encoder_deg - self.hold) / COUNT_DEG
        level = (self.level - self.hold) / COUNT_DEG
        position, velocity, residual = self.state
        position = position + 0.07 * velocity - np.array([setpoint_right_mm, 0.])
        grade = np.clip(-residual / ACCEL_PER_DEG, -0.6, 0.6)
        cost = np.zeros((len(FIRST), 2))
        dt = 2 / 30
        for i in range(18):
            requested = np.clip(FIRST if i < 4 else SECOND, self.low, self.high)
            goal = goal + np.clip(requested - goal, -0.36 / COUNT_DEG, 0.36 / COUNT_DEG)
            tilt = SLOPE_SIGN * (encoder - level) * COUNT_DEG
            acceleration = -ACCEL_PER_DEG * (tilt + grade)
            position = position + dt * velocity + dt**2 / 2 * acceleration
            velocity = velocity + dt * acceleration
            # Static encoder-minus-goal envelope fitted to the loaded step trials.
            register = np.floor(goal)
            plateau = np.clip(encoder, register + [-7.0, -2.0], register + [6.0, 27.0])
            encoder = encoder + 0.75 * (plateau - encoder)
            cost += position**2 + (0.23 * velocity) ** 2 + 0.08 * tilt**2
        cost += 5 * (position**2 + (0.4 * velocity) ** 2)
        best = np.argmin(cost, axis=0)
        return COUNT_DEG * np.clip(FIRST[best, 0], self.low, self.high)
