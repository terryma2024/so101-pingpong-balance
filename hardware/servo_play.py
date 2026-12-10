"""Translate learned encoder targets to calibrated loaded servo registers (degrees)."""
import json

import numpy as np


def advance_servos(desired, measured, previous, hold, lower, upper, step, max_dev=3., *,
                   loaded_tracking=False):
    """One register update, in degrees. Leading batch dimensions are optional."""
    error = desired - measured
    if not np.isfinite(error).all():
        raise ValueError("nonfinite servo encoder or target")
    tolerance = 2 * 360 / 4095
    requested = np.where(error > tolerance, desired - lower, previous)
    requested = np.where(error < -tolerance, desired - upper, requested)
    if loaded_tracking:
        # Load and direction change the breakaway register. Once the calibrated
        # endpoint is reached, take up up to 1.2 more degrees while error persists.
        correction = np.clip(.10 * error, -.044, .044)
        further = np.clip(previous + correction, requested - 1.2, requested + 1.2)
        requested = np.where((error > tolerance) & (previous >= requested), further,
                             np.where((error < -tolerance) & (previous <= requested), further, requested))
    bounded = np.clip(requested, hold - max_dev, hold + max_dev)
    return previous + np.clip(bounded - previous, -step, step)


class LoadedPositionServo:
    def __init__(self, lower, upper, hold, max_dev, step, *, home=None, register_limit=None):
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.hold = np.asarray(hold, dtype=float)
        if any(x.shape != (5,) or not np.isfinite(x).all() for x in (self.lower, self.upper, self.hold)):
            raise ValueError("expected five finite angles per row")
        if np.any(self.upper < self.lower) or not 0 < step <= max_dev or not np.isfinite([step, max_dev]).all():
            raise ValueError("invalid servo travel or encoder envelope")
        self.goal = self.hold.copy()
        self.max_dev, self.step = max_dev, step
        self.home = None if home is None else np.asarray(home, dtype=float).copy()
        self.register_limit = register_limit
        if register_limit is not None and (
            self.home is None or self.home.shape != (5,) or not np.isfinite(self.home).all()
            or not 0 < max_dev <= 3. or not max_dev <= register_limit <= 5.
        ):
            raise ValueError("loaded tracking requires five home angles and bounded physical/register travel")

    @classmethod
    def load(cls, path, joints, hold, max_dev, step, **kwargs):
        with open(path) as f:
            calibration = json.load(f)
        if calibration["joint_names"] != list(joints):
            raise ValueError("servo calibration joint order mismatch")
        axes = [calibration["axes"][j] for j in joints]
        return cls([s["lower_deg"] for s in axes], [s["upper_deg"] for s in axes], hold, max_dev, step, **kwargs)

    def command(self, desired, measured):
        tracking = self.register_limit is not None
        if tracking and (np.any(np.abs(desired-self.home) > self.max_dev)
                         or np.any(np.abs(measured-self.home) > self.max_dev)):
            raise ValueError(f"joint travel exceeds {self.max_dev} degrees around measured home")
        goal = advance_servos(desired, measured, self.goal, self.hold, self.lower, self.upper,
                              self.step, self.register_limit if tracking else self.max_dev,
                              loaded_tracking=tracking)
        if tracking and np.any(np.abs(goal-measured) > 8.):
            raise ValueError("register would exceed measured position by more than eight degrees")
        self.goal = goal
        return self.goal.copy()
