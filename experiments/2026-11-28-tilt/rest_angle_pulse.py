"""One short roll excursion from the measured 2089-count static release pose."""
import numpy as np


class RestAnglePulse:
    def __init__(self, hold_pitch, initial_xy):
        self.hold_pitch = hold_pitch
        self.origin = np.asarray(initial_xy)
        self.phase = "drive"

    def targets(self, elapsed, xy, stamp, enc):
        moved = np.linalg.norm(np.asarray(xy) - self.origin) >= 1.5
        if enc[0] <= 2081 or elapsed >= 0.46 or moved:
            self.phase = "restore"
        roll = 2073 if self.phase == "drive" else 2093
        return np.array([roll, self.hold_pitch])
