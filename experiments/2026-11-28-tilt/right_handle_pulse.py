"""A measured two-wrist response for a ball released right of center toward the handle."""

from collections import deque

import numpy as np
from rest_angle_pulse import MiddleRightPulse


class PitchTravel:
    def __init__(self, start, hold, floor, latch_counts, correct):
        self.reference = 2344 if correct else start
        self.hold = int(hold)
        self.floor = floor
        self.latch_counts = latch_counts
        self.correct = correct
        self.returning = False
        self.latched = False
        self.outside_since = None

    def target(self, age, encoder, brake=False):
        self.returning |= brake or age >= 1.3
        if not self.returning:
            return 2354
        error = self.reference - encoder
        self.latched |= error >= -self.latch_counts
        target = self.hold if self.latched else self.floor
        if self.correct and age >= 2.4:
            if abs(error) <= 1:
                self.outside_since = None
                return self.hold
            if self.outside_since is None:
                self.outside_since = age
            if age - self.outside_since >= 0.25:
                return self.floor if error < 0 else 2348
        return target


class MeasuredCounterRoll:
    """Brake at a measured goal, hold the opposite tilt, then recover the neutral encoder."""

    def __init__(self, cap, dwell):
        self.cap = cap
        self.dwell = dwell
        self.phase = "raise"
        self.brake_at = self.bottom_at = self.restore_at = None

    def command(self, elapsed, encoder, goal):
        if self.phase == "raise" and (goal >= self.cap or encoder >= 2096 or elapsed >= .27):
            self.phase, self.brake_at = "brake", elapsed
        if self.phase == "brake":
            if encoder <= 2085:
                self.phase, self.bottom_at = "dwell", elapsed
            elif elapsed - self.brake_at >= .85:
                self.phase, self.restore_at = "restore", elapsed
        if self.phase == "dwell" and elapsed - self.bottom_at >= self.dwell:
            self.phase, self.restore_at = "restore", elapsed
        if self.phase == "restore" and (encoder >= 2089 or elapsed - self.restore_at >= .85):
            self.phase = "hold"
        return {"raise": self.cap, "brake": 2076, "dwell": 2084, "restore": 2096, "hold": 2093}[self.phase]


class RightHandlePulse:
    def __init__(self, initial, start_pitch, pitch_hold, *, mode="visual", counter_dwell=None, release_tip_mm=-3.):
        if mode not in ("visual", "encoder", "load", "short", "hold"):
            raise ValueError(f"Unknown pitch braking mode {mode}")
        self.counter = MeasuredCounterRoll(2103, counter_dwell) if counter_dwell is not None else None
        # The paired empty trials reference a release 3 mm toward the handle.
        self.pitch_offset = release_tip_mm + 3. if self.counter is not None else 0.
        self.mode = mode
        self.pitch_trigger = (
            max(start_pitch + 1, 2346) if mode in ("short", "hold") else 2348
        )
        self.initial = np.array(initial)
        self.roll = MiddleRightPulse(pitch_hold, self.initial)
        self.pitch = PitchTravel(start_pitch, pitch_hold, 2314, 3, True)
        self.frames = deque()
        self.phase = "raise"

    def command(self, age, frame, xy, encoder, goal):
        if not self.frames or frame > self.frames[-1][0]:
            self.frames.append((frame, xy[1]))
            while self.frames[0][0] < frame - 0.35:
                self.frames.popleft()
        brake = False
        velocity = 0.0
        if len(self.frames) >= 4 and self.frames[-1][0] - self.frames[0][0] >= 0.2:
            times, positions = np.array(self.frames).T
            velocity = np.polyfit(times - times[-1], positions, 1)[0]
            brake = (
                xy[1] > self.initial[1] + 0.6
                and velocity > 0
                and xy[1] + 0.55 * velocity >= self.pitch_offset - 1
            )
        if self.mode != "visual":
            brake |= encoder[1] >= self.pitch_trigger
        roll_age = age - (0.0 if self.mode == "visual" else 0.30)
        target = np.array([2093, self.pitch.hold])
        if roll_age >= 0:
            if self.counter is None:
                target = self.roll.targets(roll_age, xy, frame, encoder)
            else:
                target[0] = self.counter.command(roll_age, encoder[0], goal[0])
        target[1] = self.pitch.target(age, encoder[1], brake)
        if (
            self.mode in ("load", "short")
            and target[1] == self.pitch.floor
            and encoder[1] > self.pitch.reference + 1
        ):
            target[1] = min(target[1], max(2310, encoder[1] - 36))
        if (
            self.mode == "short"
            and self.pitch.returning
            and encoder[1] > self.pitch.reference + 1
        ):
            target[1] = max(2307, int(encoder[1]) - 41)
        if self.mode == "hold" and self.pitch.returning:
            target[1] = self.pitch.hold
            if xy[1] > self.pitch_offset + 0.3 and velocity > 3 and encoder[1] > self.pitch.reference + 1:
                target[1] = 2314
        self.phase = (
            self.roll.phase
            if self.roll.phase != "hold"
            else ("return" if self.pitch.returning else "lower")
        )
        if self.counter is not None and roll_age >= 0:
            self.phase = self.counter.phase
        if age >= 8.4:
            self.phase = "finish"
            return np.array([2093, self.pitch.hold])
        return target
