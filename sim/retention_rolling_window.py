"""Experimental camera feedback for the measured SO-101 rolling-ball simulation."""

import numpy as np

from sim.retention_pulse import RobustPulseController, loaded_pulse_fits


class RollingController(RobustPulseController):
    """Apply a trained two-axis correction using recent camera motion."""

    def __init__(self, config):
        super().__init__(config["base"])
        weights = np.asarray(config["weights"], dtype=float)
        if weights.shape != (14,) or not np.isfinite(weights).all():
            raise ValueError("expected fourteen finite residual weights")
        self.weight = weights.reshape(2, 7)
        offset = np.asarray(config.get("motion_reference_mm", [0.0, 0.0]), dtype=float)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("expected two finite motion reference offsets in mm")
        self.reference_offset = offset if np.any(offset) else None
        self.reference_pitches = frozenset(
            config.get("motion_reference_start_pitch_counts", ())
        )
        if self.reference_offset is not None and not self.reference_pitches:
            raise ValueError(
                "motion reference requires its calibrated starting pitch counts"
            )
        self.reference_weight = 0.0
        self.anchor = None
        self.activity = 0.0

    def step(self, obs):
        tick = self.tick
        if (
            self.reference_offset is not None
            and round(2344 + 3 * obs[11]) in self.reference_pitches
        ):
            measured = obs[:2] * 40
            if self.anchor is None:
                self.anchor = measured.copy()
            displacement = measured - self.anchor
            self.anchor += 0.08 * displacement
            if tick >= 24 and obs[8] < 0.16 and np.linalg.norm(displacement) >= 2.5:
                self.reference_weight = min(1.0, self.reference_weight + 0.3)
            else:
                self.reference_weight *= 0.92
            obs = obs.copy()
            obs[:2] -= self.reference_offset * self.reference_weight / 40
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


class OutwardPulseController(RollingController):
    """Reserve the recorded pitch waveform for camera-detected outward motion."""

    def __init__(self, config):
        super().__init__(config)
        self.outward_speed = float(config["outward_pulse_min_mm_s"])
        self.outward_pitches = frozenset(config["outward_pulse_start_pitch_counts"])
        if (
            not np.isfinite(self.outward_speed)
            or self.outward_speed <= 0
            or not self.outward_pitches
        ):
            raise ValueError(
                "expected a positive outward speed and calibrated starting pitch counts"
            )

    def step(self, obs):
        start = round(2344 + 3 * obs[11])
        measured = start + round(obs[5] * 12)
        if (
            start not in self.outward_pitches
            or self.started is not None
            or not loaded_pulse_fits(start, measured)
        ):
            return super().step(obs)
        pos = obs[:2] * 40
        velocity = obs[2:4] * 80
        if self.anchor is None:
            self.anchor = pos.copy()
        delta = pos - self.anchor
        displacement = np.linalg.norm(delta)
        self.anchor += 0.06 * delta
        tick = self.tick
        margin = self.p[3]
        # Inhibit the parent's release-time trigger while preserving its roll feedback.
        self.p[3] = 41.0
        try:
            action = super().step(obs)
        finally:
            self.p[3] = margin
        pitch = start + round(obs[7] * 32)
        action[1] = np.clip(2315 - pitch, -2, 2) / 2
        radial_speed = velocity @ pos / max(1, np.linalg.norm(pos))
        if (
            tick >= 16
            and obs[8] < 0.15
            and pitch == 2315
            and displacement >= 2
            and radial_speed > self.outward_speed
            and np.linalg.norm(pos + 0.2 * velocity) < 35
        ):
            self.started = tick
        return action


class MotionGainController(RollingController):
    """Scale per-axis commands for one second following observed motion."""

    def __init__(self, config):
        super().__init__(config)
        self.gain = np.asarray(config["gain"], dtype=float)
        if self.gain.shape != (2,) or not np.all((0 <= self.gain) & (self.gain <= 1)):
            raise ValueError("expected two finite motion gains between zero and one")
        self.remaining = 0

    def step(self, obs):
        tick = self.tick
        action = super().step(obs)
        if tick >= 24 and obs[8] < 0.15 and np.linalg.norm(obs[2:4] * 80) > 5:
            self.remaining = 30
        if self.remaining:
            self.remaining -= 1
            return action * self.gain
        return action


ROLLING_CONTROLLERS = {
    "rolling-window-residual-v1": RollingController,
    "rolling-window-outward-pulse-v1": OutwardPulseController,
    "rolling-window-motion-gain-v1": MotionGainController,
}
