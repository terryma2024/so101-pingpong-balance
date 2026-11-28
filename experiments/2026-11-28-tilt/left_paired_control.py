"""Launch and brake a ball placed to the left at the measured pitch-preloaded pose."""
import numpy as np

from launch_roll_feedback import requested_goal


def limited_goals(policy, elapsed, xy, frame_time, encoder, current):
    """Compute one 30 Hz command in raw counts, in roll/pitch order."""
    desired = policy.targets(elapsed, xy, frame_time, encoder)
    return current + np.clip(desired - current, -2, 2)


class LeftPairedControl:
    def __init__(self, initial_mm, frame_time, launch_roll, launch_pitch):
        self.initial = np.asarray(initial_mm, dtype=float)
        self.previous = self.initial.copy()
        self.frame_time = frame_time
        self.velocity = np.zeros(2)
        self.roll = launch_roll
        self.pitch = launch_pitch
        self.low_since = None
        self.brake_since = None
        self.motion_frames = 0
        self.phase = "preload"
        self.return_pitch = False

    def targets(self, elapsed, position_mm, frame_time, encoder):
        roll_raw = encoder[0]
        xy = np.asarray(position_mm)
        if frame_time > self.frame_time:
            dt = max(.025, frame_time - self.frame_time)
            self.velocity = .5*self.velocity + .5*(xy-self.previous)/dt
            self.previous, self.frame_time = xy.copy(), frame_time
            moved = xy[0]-self.initial[0] > 1.2 and self.velocity[0] > 2
            self.motion_frames = self.motion_frames+1 if moved or np.linalg.norm(xy-self.initial) > 2.2 else 0
        if self.phase == "preload" and (roll_raw >= self.roll+1 or elapsed >= .13):
            self.phase = "lower"
        if self.low_since is None and roll_raw <= self.roll-6:
            self.low_since = elapsed
        held_low = self.low_since is not None and elapsed-self.low_since >= .22
        if self.phase == "lower" and (self.motion_frames >= 2 or held_low or elapsed >= .86):
            self.phase, self.brake_since = "brake", elapsed
        if self.phase == "brake":
            dt = elapsed-self.brake_since
            if (dt > .12 and roll_raw >= self.roll+1) or dt > 1.:
                self.phase = "feedback"
        if self.phase == "feedback":
            roll = requested_goal(roll_raw, self.roll, xy[0], self.velocity[0], (.24, .35, 1, 3))
        else:
            roll = 2077 if self.phase == "lower" else 2102
        preview_tip = xy[1]+.35*self.velocity[1]
        if elapsed >= .65 and preview_tip < -4:
            self.return_pitch = True
        if elapsed < .65:
            pitch = self.pitch-20
        elif elapsed < 1.15 and not self.return_pitch:
            pitch = self.pitch-40
        elif elapsed < 2.7:
            pitch = self.pitch
        elif preview_tip > 4:
            pitch = self.pitch-40
        elif preview_tip < 1:
            pitch = self.pitch
        else:
            pitch = self.pitch-20
        return np.array([int(roll), int(pitch)])


class TwoWristPreview:
    """Use the observed ball velocity and inverse directional wrist play at each tick."""
    def __init__(self, initial_mm, frame_time, launch_roll, launch_pitch, gain, lead, swing):
        self.previous = np.asarray(initial_mm, dtype=float)
        self.frame_time = frame_time
        self.velocity = np.zeros(2)
        self.launch = np.array([launch_roll, launch_pitch])
        self.gain, self.lead, self.swing = gain, lead, swing

    def targets(self, elapsed, position_mm, frame_time, encoder):
        xy = np.asarray(position_mm)
        if frame_time > self.frame_time:
            dt = max(.025, frame_time-self.frame_time)
            self.velocity = .5*self.velocity + .5*(xy-self.previous)/dt
            self.previous, self.frame_time = xy.copy(), frame_time
        desired = self.launch + np.array([1, -1])*np.clip(self.gain*(xy+self.lead*self.velocity),
                                                           -self.swing, self.swing)
        encoder = np.asarray(encoder)
        increasing = np.maximum(desired+[5, 0], encoder+[10, 2])
        decreasing = np.minimum(desired-[5, 29], encoder-[10, 34])
        goal = np.where(desired > encoder+1, increasing,
                        np.where(desired < encoder-1, decreasing, encoder+[0, -16]))
        return np.rint(np.clip(goal, [2077, self.launch[1]-40],
                               [2102, self.launch[1]+6])).astype(int)
