"""Camera-triggered single measured pitch waveform on top of the ordinary velocity brake."""

from collections import deque

import numpy as np

from sim.retention_feedback import Feedback
from sim.retention_forecast import fit_velocity
from sim.retention_pulse import LOADED_PULSE


class EdgePulseFeedback:
    def __init__(self, config):
        self.brake = Feedback(np.array(config["parameters"], dtype=float, copy=True))
        self.enabled = bool(config["enabled"])
        self.trigger, self.lead, self.clearance, self.roll_bias = config["pulse_gate"]
        if (
            not np.isfinite(config["pulse_gate"]).all()
            or self.lead < 0
            or not 0 < self.clearance < 40
        ):
            raise ValueError("invalid pitch pulse gate")
        self.tick = 0
        self.started = None
        self.require_motion_frames = config.get("require_motion_frames", False)
        self.frames = deque(maxlen=6)
        self.frame_tick = 0
        self.prepared_bias = config.get("prepared_bias_scale")
        if self.prepared_bias is not None:
            self.prepared_bias = np.asarray(self.prepared_bias, dtype=float)
            if (
                self.prepared_bias.shape != (2,)
                or not np.isfinite(self.prepared_bias).all()
            ):
                raise ValueError("invalid prepared wrist bias")
        self.roll_stage = config.get("roll_during_pulse")
        if self.roll_stage is not None:
            offset, duration = self.roll_stage
            if (
                not np.isfinite(offset)
                or not isinstance(duration, int)
                or duration <= 0
            ):
                raise ValueError("invalid roll target or hold duration")

    def observe(self, obs):
        stamp = self.frame_tick / 30 - float(obs[8])
        self.frame_tick += 1
        if stamp >= -1e-7 and (not self.frames or stamp > self.frames[-1][0] + 1e-5):
            self.frames.append((stamp, obs[:2].astype(float) * 40))

    def warm(self, obs):
        self.observe(obs)
        self.brake.step(obs)

    def step(self, obs):
        self.observe(obs)
        if self.tick == 0 and self.prepared_bias is not None:
            self.brake.p[10:12] += self.prepared_bias * np.rint(obs[4:6] * 12)
        action = np.array(self.brake.step(obs), dtype=float)
        if self.enabled and self.started is None:
            pos, velocity = obs[:2] * 40, obs[2:4] * 80
            start = round(2344 + obs[11] * 3)
            measured = start + round(obs[5] * 12)
            goal = start + round(obs[7] * 32)
            # Only stage close to the observed predecessor. Recheck camera clearance
            # after staging, including one full waveform and the current camera age.
            end = pos + (max(0.0, obs[8]) + self.lead) * velocity
            radius = max(np.linalg.norm(pos), np.linalg.norm(end))
            if self.require_motion_frames:
                recent = [
                    (s, xy) for s, xy in self.frames if self.frames[-1][0] - s <= 0.24
                ]
                if len(recent) < 3 or recent[-1][0] - recent[0][0] < 0.12:
                    radius = np.inf
                else:
                    times, points = zip(*recent[-3:], strict=True)
                    fast = fit_velocity(np.array(times), np.array(points), 1.0)
                    fast_end = pos + (max(0.0, obs[8]) + self.lead) * fast
                    radius = max(radius, np.linalg.norm(fast_end))
            if (
                2314 <= goal <= 2320
                and velocity[1] > self.trigger
                and radius < 40 - self.clearance
                and abs(min(LOADED_PULSE) + 29 - start) <= 12
                and abs(min(LOADED_PULSE) - measured) <= 42
            ):
                if goal == 2315:
                    self.started = self.tick
                else:
                    action[1] = np.clip(2315 - goal, -2, 2) / 2
        if self.started is not None:
            self.brake.p[10] = self.roll_bias
            if (
                self.roll_stage is not None
                and self.tick - self.started < self.roll_stage[1]
            ):
                start_roll = 2089 + round(obs[10] * 3)
                goal = start_roll + round(obs[6] * 32)
                target = np.clip(start_roll + self.roll_stage[0], 2076, 2106)
                action[0] = np.clip(target - goal, -2, 2) / 2
        self.tick += 1
        return action
