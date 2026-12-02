"""Ordinary wrist feedback using velocity fitted from distinct, timestamped camera frames."""

from collections import deque

import numpy as np

from sim.retention_feedback import Feedback


def fit_velocity(times, xy, shrink):
    dt = times - times.mean()
    return shrink * (dt @ xy) / (dt @ dt)


class ForecastFeedback:
    started = None

    def __init__(self, config):
        self.brake = Feedback(config["parameters"])
        self.window = int(config["window"])
        self.shrink = float(config["shrink"])
        self.weight, self.lead, self.radius = config["forecast_control"]
        if (
            self.window != config["window"]
            or self.window < 2
            or not 0 < self.shrink <= 1
            or not 0 <= self.weight <= 1
            or not np.isfinite([self.lead, self.radius]).all()
            or self.lead < 0
            or self.radius < 0
        ):
            raise ValueError("invalid camera forecast parameters")
        self.frames = deque(maxlen=self.window)
        self.history = deque(maxlen=12)
        self.speed = np.zeros(2)
        self.tick = 0
        self.coast = False

    def step(self, obs):
        age = float(obs[8])
        stamp = self.tick / 30 - age
        if abs(stamp) < 1e-7:  # Frame age is carried in a float32 observation.
            stamp = 0.0
        self.tick += 1
        xy = obs[:2].astype(float) * 40
        if stamp >= 0 and (not self.frames or stamp > self.frames[-1][0] + 1.0e-5):
            self.frames.append((stamp, xy))
            if len(self.frames) >= 2:
                t = np.array([s for s, _ in self.frames])
                self.speed = np.clip(
                    fit_velocity(t, np.stack([p for _, p in self.frames]), self.shrink),
                    -180,
                    180,
                )
                self.history.append((stamp, self.speed.copy()))
                while len(self.history) > 1 and stamp - self.history[0][0] > 0.25:
                    self.history.popleft()
                self.coast = False
                dt = stamp - self.history[0][0]
                speed = np.linalg.norm(self.speed)
                if self.radius > 0 and dt >= 0.1 and speed > 1.0:
                    acceleration = (self.speed - self.history[0][1]) / dt
                    deceleration = -float(self.speed @ acceleration) / speed
                    if deceleration > 2 * speed:
                        stop_xy = xy + (age + speed / (2 * deceleration)) * self.speed
                        self.coast = (
                            max(np.linalg.norm(xy), np.linalg.norm(stop_xy))
                            <= self.radius
                        )
        if len(self.frames) < 2 or self.weight == 0:
            return self.brake.step(obs)
        corrected = obs.copy()
        corrected[:2] = (xy + self.weight * (age + self.lead) * self.speed) / 40
        corrected[2:4] = (1 - self.weight) * obs[2:4] + self.weight * self.speed / 80
        action = self.brake.step(corrected)
        return (0.0, 0.0) if self.coast else action
