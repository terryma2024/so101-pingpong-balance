"""One short roll excursion from the measured 2089-count static release pose."""
import numpy as np


def match_empty_start(poses, holds, rolls, q, goal, raw):
    """Choose a measured empty-tray start, using the original pose and goal tolerances."""
    poses, holds, rolls = np.asarray(poses), np.asarray(holds), np.asarray(rolls)
    if (poses.ndim != 2 or poses.shape[1] != 5 or holds.shape != poses.shape
            or rolls.shape != (len(poses),) or not np.all(np.isin(rolls, [2089, 2090]))):
        raise ValueError("Invalid empty-tray starting poses")
    distance = np.max(np.abs(poses - q), axis=1)
    matches = np.flatnonzero((rolls == raw) & (distance <= .18)
                             & (np.max(np.abs(holds - goal), axis=1) <= .10))
    if not len(matches):
        raise ValueError("当前姿态与已实测的空扇面起点均不符")
    i = matches[np.argmin(distance[matches])]
    return poses[i], holds[i], int(rolls[i])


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


class RightReturn:
    """Repeat the verified pulse while a settled ball still needs leftward correction."""
    def __init__(self, initial, center, pitch):
        self.center = np.asarray(center)
        self.pitch = pitch
        self.initial = np.asarray(initial)
        self.pulse = RestAnglePulse(pitch, initial, short=True)
        self.start = 0.
        self.count = 1
        self.history = []
        self.phase = "pulse1-drive"
        self.finished = False

    def targets(self, elapsed, xy, stamp, enc):
        if not self.history or stamp > self.history[-1][0]:
            self.history.append((stamp, np.array(xy)))
            self.history = [(t, v) for t, v in self.history if t >= stamp-.50]
        if (not self.finished and elapsed - self.start >= 2.6 and enc[0] in (2089, 2090)
                and len(self.history) >= 4 and stamp-self.history[0][0] >= .35):
            positions = np.array([v for _, v in self.history])
            position = np.median(positions, axis=0)
            if np.max(np.linalg.norm(positions-position, axis=1)) <= .5:
                error = position-self.center
                if (self.count >= 3 or error[0] <= 4.5 or abs(error[1]) > 5
                        or self.initial[0]-position[0] < .8):
                    self.finished = True
                else:
                    self.count += 1
                    self.start = elapsed
                    self.initial = position
                    self.pulse = RestAnglePulse(self.pitch, position, short=True)
        if self.finished:
            self.phase = "hold"
            return np.array([2093, self.pitch])
        goal = self.pulse.targets(elapsed-self.start, xy, stamp, enc)
        self.phase = f"pulse{self.count}-{self.pulse.phase}"
        return goal


class DirectRightPulse:
    """Raise the right edge once, then take up reverse slack before holding."""
    raise_goal, peak, deadline, brake_goal = 2102, 2095, .40, 2082

    def __init__(self, pitch, origin, *, extended=False):
        self.extended = extended
        if extended:
            self.raise_goal, self.peak, self.deadline = 2107, 2101, .50
        self.pitch = pitch
        self.origin = np.array(origin)
        self.phase = "raise"
        self.reverse_time = None

    def targets(self, elapsed, xy, stamp, enc):
        displacement = np.linalg.norm(np.asarray(xy) - self.origin)
        if self.phase == "raise" and (enc[0] >= self.peak or elapsed >= self.deadline or displacement >= 1.5):
            self.phase = "brake"
            self.reverse_time = elapsed
        if self.phase == "brake":
            dt = elapsed - self.reverse_time
            if (dt >= .15 and enc[0] <= 2090) or dt >= .70:
                self.phase = "hold"
        roll = {"raise": self.raise_goal, "brake": self.brake_goal, "hold": 2093}[self.phase]
        return np.array([roll, self.pitch])


class MiddleRightPulse(DirectRightPulse):
    """Fixed-pitch middle pulse with the return goal verified on the empty fan."""
    raise_goal, peak, deadline, brake_goal = 2106, 2096, .27, 2082


class CountergradeReturn:
    """Continue the wrist reversal past neutral when the ball starts moving left."""
    def __init__(self, origin, pitch_raw, pitch_hold):
        self.origin = np.asarray(origin)
        self.pitch_raw = int(pitch_raw)
        self.pitch_hold = int(pitch_hold)
        self.launch = DirectRightPulse(self.pitch_hold, origin, extended=True)
        self.trigger = None
        self.recovering = False
        self.roll_home = False
        self.pitch_home = False
        self.lifting = True
        self.points = []
        self.phase = "raise"

    def targets(self, elapsed, xy, stamp, enc):
        roll, pitch = self.launch.targets(elapsed, xy, stamp, enc)
        if not self.points or stamp > self.points[-1][0]:
            self.points.append((stamp, xy[0]))
            self.points = [point for point in self.points if stamp-point[0] <= .25]
        if self.trigger is None and elapsed <= .85 and self.origin[0]-xy[0] >= 1.:
            self.trigger = elapsed
        if self.trigger is None:
            self.phase = self.launch.phase
            return np.array([roll, pitch])

        # Allow a slowing ball to shorten the counter-tilt. Cap both excursions
        # when friction, camera cadence or a servo delay obscures that change.
        span = self.points[-1][0]-self.points[0][0]
        slowed = (len(self.points) >= 3 and span >= .12
                  and (self.points[-1][1]-self.points[0][1])/span >= -8.)
        if self.launch.phase != "raise":
            if elapsed >= 1.20 or (elapsed >= .96 and enc[0] <= 2085 and slowed):
                self.recovering = True
            if self.recovering:
                if enc[0] >= 2089 or elapsed >= 1.95:
                    self.roll_home = True
                roll = 2093 if self.roll_home else 2096
            else:
                roll = 2076

        since = elapsed - self.trigger
        if enc[1] <= self.pitch_raw-4 or since >= .44:
            self.lifting = False
        if self.lifting:
            pitch = self.pitch_raw-37
        else:
            if enc[1] >= self.pitch_raw-1 or since >= 1.65:
                self.pitch_home = True
            pitch = self.pitch_hold if self.pitch_home else self.pitch_raw+2
        self.phase = "hold" if self.roll_home and self.pitch_home else "countergrade"
        return np.array([roll, pitch])
