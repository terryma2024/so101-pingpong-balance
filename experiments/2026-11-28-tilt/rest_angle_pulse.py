"""One short roll excursion from the measured 2089-count static release pose."""
import numpy as np


class RestAnglePulse:
    def __init__(self, hold_pitch, initial_xy, *, short=False):
        self.hold_pitch = hold_pitch
        self.origin = np.asarray(initial_xy)
        self.phase = "drive"
        self.short = short
        self.return_started = None
        self.boost_done = False

    def targets(self, elapsed, xy, stamp, enc):
        moved = np.linalg.norm(np.asarray(xy) - self.origin) >= 1.5
        trigger_count, deadline, drive_goal = (2084, .40, 2075) if self.short else (2081, .46, 2073)
        if self.phase == "drive" and (enc[0] <= trigger_count or elapsed >= deadline or moved):
            self.return_started = elapsed
            self.phase = "restore"
        roll = drive_goal if self.phase == "drive" else 2093
        if self.short and self.phase == "restore":
            since = elapsed - self.return_started
            if since >= .4 and (enc[0] >= 2089 or since >= .85):
                self.boost_done = True
            if since >= .4 and not self.boost_done:
                roll = 2095
        return np.array([roll, self.hold_pitch])
