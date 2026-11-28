"""One lateral setpoint step from the verified 2080-count center-rest pose."""

import numpy as np
from launch_roll_feedback import requested_goal


class CenterStep:
    def __init__(self, xy, stamp, roll, pitch_hold, drive=2066, lead=0.65, duration=0.85, brake=2093):
        self.start = self.x = float(xy[0])
        self.stamp, self.speed = stamp, 0.0
        self.roll, self.pitch_hold = roll, pitch_hold
        self.drive, self.lead, self.duration, self.brake = drive, lead, duration, brake
        self.phase, self.brake_s = "right", None

    def targets(self, elapsed, xy, stamp, enc):
        if stamp > self.stamp:
            self.speed = 0.5 * self.speed + 0.5 * (xy[0] - self.x) / max(0.025, stamp - self.stamp)
            self.x, self.stamp = xy[0], stamp
        if self.phase == "right" and (
            self.x - self.start + self.lead * self.speed >= 6 or elapsed >= self.duration
        ):
            self.phase, self.brake_s = "brake", elapsed
        if self.phase == "brake":
            since = elapsed - self.brake_s
            if (since > 0.2 and self.speed <= 1 and enc[0] >= self.roll) or since >= 0.9:
                self.phase = "center"
        if self.phase == "right":
            target = self.drive
        elif self.phase == "brake":
            target = self.brake
        else:
            target = requested_goal(
                enc[0], self.roll, self.x, self.speed, (0.65, 0.28, 1, 5), limits=(2062, 2096)
            )
        return np.array([int(target), self.pitch_hold])


class CenterBrakeProbe:
    """Repeat the measured 0.20 s empty-tray drive and 0.70 s braking pulse."""

    def __init__(self, hold_roll, hold_pitch):
        self.hold_roll, self.hold_pitch = hold_roll, hold_pitch
        self.phase = "drive"

    def targets(self, elapsed, xy, stamp, enc):
        if elapsed < 0.2:
            self.phase, goal = "drive", 2066
        elif elapsed < 0.9:
            self.phase, goal = "brake", 2093
        else:
            self.phase, goal = "return", self.hold_roll
        return np.array([goal, self.hold_pitch])


class CenterServoFeedback:
    """Track a temporary lateral offset using encoder feedback in either direction."""

    def __init__(
        self,
        xy,
        stamp,
        roll,
        pitch_hold,
        kp,
        lead,
        swing,
        positive_gap,
        negative_gap,
        settle_radius=0.0,
        settle_speed=0.0,
    ):
        self.start = self.x = float(xy[0])
        self.stamp, self.speed = stamp, 0.0
        self.roll, self.pitch_hold = roll, pitch_hold
        self.kp, self.lead, self.swing = kp, lead, swing
        self.positive_gap, self.negative_gap = positive_gap, negative_gap
        self.settle_radius, self.settle_speed = settle_radius, settle_speed
        self.settling = False

    def targets(self, elapsed, xy, stamp, enc):
        if stamp > self.stamp:
            self.speed = 0.5 * self.speed + 0.5 * (xy[0] - self.x) / max(0.025, stamp - self.stamp)
            self.x, self.stamp = xy[0], stamp
        target_x = self.start + 6 if elapsed < 1.2 else 0.0
        offset = np.clip(self.kp * (self.x - target_x + self.lead * self.speed), -self.swing, self.swing)
        if elapsed >= 1.2 and self.settle_radius > 0:
            if self.settling and (np.linalg.norm(xy) > 5.5 or abs(self.speed) > 6):
                self.settling = False
            elif np.linalg.norm(xy) <= self.settle_radius and abs(self.speed) <= self.settle_speed:
                self.settling = True
        wanted = self.roll if self.settling else self.roll + offset
        if wanted > enc[0] + 1:
            goal = max(enc[0] + self.positive_gap, wanted + 4)
        elif wanted < enc[0] - 1:
            goal = min(enc[0] - self.negative_gap, wanted - 8)
        else:
            goal = enc[0]
        return np.array([int(np.rint(np.clip(goal, 2062, 2096))), self.pitch_hold])
