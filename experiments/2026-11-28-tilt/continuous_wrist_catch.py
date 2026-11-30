"""Estimate a rolling ball from delayed frames and replan bounded wrist goals at each tick."""

from collections import deque
import json
import numpy as np

from sim.fan_tray import BALL_STOP_RADIUS_MM

from rest_angle_pulse import MiddleRightPulse
from right_handle_pulse import RightHandlePulse
from servo_brake_transfer import ROOT, step

# Planar acceleration per encoder count, in mm/s². Positive pitch lowers the tip.
ACCEL = 102.73 * (360 / 4095) * np.array([-1.0, 1.0])


def settings():
    config = json.loads((ROOT / "nov30-continuous-catch.json").read_text())
    motors = [
        json.loads((ROOT / "nov30-rebound-screen.json").read_text())[
            "empty_fit_parameters"
        ],
        json.loads((ROOT / "servo-brake-transfer.json").read_text())["pitch"][
            "parameter"
        ],
    ]
    return config, motors


def trial_settings(config):
    return dict(config["selected"], capture=True, finish_at=10.4, protect_restart=True)


def neutral_target(enc, start, hold):
    error = start - enc
    up = np.array([13, 3])
    down = np.array([14, 37])
    return np.clip(
        np.where(error > 1, start + up, np.where(error < -1, start - down, hold)),
        [2076, start[1] - 37],
        [2106, start[1] + 2],
    )


class RollingState:
    def __init__(self, initial, encoder, window=0.40, ridge=0.025):
        self.window, self.ridge = window, ridge
        self.start = np.asarray(encoder)
        self.t = deque([-1.0])
        self.input = deque([np.zeros(2)])
        self.integral = deque([np.zeros(2)])
        self.previous_accel = np.zeros(2)
        self.frames = deque()
        self.last_frame = -np.inf
        self.initial = np.asarray(initial)

    def update(self, now, frame, xy, encoder):
        dt = now - self.t[-1]
        accel = ACCEL * (encoder - self.start)
        midpoint = (accel + self.previous_accel) / 2
        self.integral.append(
            self.integral[-1] + dt * self.input[-1] + 0.5 * dt * dt * midpoint
        )
        self.input.append(self.input[-1] + dt * midpoint)
        self.t.append(now)
        self.previous_accel = accel
        if frame > self.last_frame:
            clock = np.array(self.t)
            i = np.clip(np.searchsorted(clock, frame) - 1, 0, len(clock) - 2)
            frac = np.clip((frame - clock[i]) / (clock[i + 1] - clock[i]), 0, 1)
            at_frame = self.integral[i] + frac * (
                self.integral[i + 1] - self.integral[i]
            )
            self.frames.append((frame, np.asarray(xy) - at_frame))
            self.last_frame = frame
        while len(self.t) > 2 and self.t[1] < now - 1.0:
            self.t.popleft()
            self.integral.popleft()
            self.input.popleft()
        while (
            len(self.frames) > 1 and self.frames[0][0] < self.last_frame - self.window
        ):
            self.frames.popleft()
        if len(self.frames) < 3 or self.last_frame - self.frames[0][0] < 0.12:
            return np.asarray(xy), np.zeros(2), np.zeros(2)
        stamps, residual = zip(*self.frames, strict=True)
        times = np.array(stamps) - now
        design = np.column_stack([np.ones(len(times)), times, 0.5 * times**2])
        # The ridge limits extrapolated acceleration when only a few frames span the window.
        coef = np.linalg.lstsq(
            np.vstack([design, [0, 0, self.ridge]]),
            np.vstack([residual, [0, 0]]),
            rcond=None,
        )[0]
        return (
            self.integral[-1] + coef[0],
            self.input[-1] + coef[1],
            np.clip(coef[2], -100, 100),
        )


class HandleDriftPitch:
    """Briefly lower the tip on confirmed handle drift during the roll catch."""

    def __init__(self, start, hold):
        self.start, self.hold = int(start), int(hold)
        self.reference_y = None
        self.last_frame = -np.inf
        self.frames = 0
        self.trigger_s = None
        self.finished = False

    def target(self, now, frame, y, phase, encoder, ordinary):
        if self.finished or phase == "finish":
            return ordinary
        if self.trigger_s is None:
            if phase != "capture":
                self.reference_y = None
                self.frames = 0
                return ordinary
            if self.reference_y is None:
                if abs(encoder - self.start) > 1:
                    return ordinary
                self.reference_y = y
            if frame > self.last_frame:
                if frame - self.last_frame > 0.15:
                    self.frames = 0
                self.last_frame = frame
                self.frames = (
                    self.frames + 1 if y <= min(-0.5, self.reference_y - 1.0) else 0
                )
            if self.frames < 2:
                return self.start - 5
            self.trigger_s = now
        age = now - self.trigger_s
        if age < 0.55:
            return self.start + 2
        if encoder > self.start + 1 and age < 1.55:
            return self.start - 37
        self.finished = True
        return self.hold


class ContinuousCatch:
    """After confirmed motion, choose roll and pitch from measured position and speed."""

    def __init__(
        self,
        initial,
        start,
        hold,
        motors,
        *,
        horizon=15,
        damping=0.16,
        aim=2.0,
        window=0.4,
        ridge=0.025,
        recover=True,
        capture=False,
        compensate_capture=True,
        finish_at=None,
        protect_restart=False,
        handle_brake=False,
    ):
        self.start = np.asarray(start)
        self.hold = np.asarray(hold)
        self.launch = MiddleRightPulse(hold[1], initial)
        self.state = RollingState(initial, start, window, ridge)
        self.motors = np.array(motors).T
        self.horizon, self.damping, self.aim = horizon, damping, np.array([aim, 0.0])
        self.initial = np.asarray(initial)
        self.left_frames = 0
        self.active = False
        self.phase = "raise"
        self.choices = np.column_stack(
            [
                np.arange(2076, 2107, 2),
                np.rint(np.linspace(start[1] - 37, start[1] + 2, 16)).astype(int),
            ]
        )
        self.choices = np.vstack([self.choices, hold])
        self.cache = {}
        self.finish_at = finish_at
        self.protect_restart = protect_restart
        self.handle_pitch = (
            HandleDriftPitch(start[1], hold[1]) if handle_brake else None
        )
        self.capture = capture
        self.compensate_capture = compensate_capture
        self.capturing = False
        self.capture_armed = True
        self.capture_hold = np.zeros(2, dtype=bool)
        self.capture_previous = np.asarray(start).copy()
        self.capture_entered = 0.0
        self.recover = recover
        self.recent = deque()
        self.restart_at = -np.inf
        self.restart_xy = None
        self.restart_goal = None

    def moments(self, axis, encoder, current):
        key = (axis, int(encoder), int(current))
        if key not in self.cache:
            choices = self.choices[:, axis]
            pos = rest = np.full(len(choices), float(encoder))
            cmd = np.full(len(choices), current)
            displacement = np.zeros(len(choices))
            speed = np.zeros_like(displacement)
            for _ in range(self.horizon):
                cmd += np.clip(choices - cmd, -2, 2)
                new, rest = step(pos, rest, cmd, 1 / 30, self.motors[:, axis])
                delta_v = ACCEL[axis] * ((new + pos) / 2 - self.start[axis]) / 30
                displacement += (speed + 0.5 * delta_v) / 30
                speed += delta_v
                pos = new
            self.cache[key] = displacement, speed
        return self.cache[key]

    def return_to_hold(self, encoder, reference, hold):
        self.capture_hold |= (abs(encoder - reference) <= 1) | (
            (encoder - reference) * (self.capture_previous - reference) < 0
        )
        self.capture_previous = encoder.copy()
        return np.where(
            self.capture_hold, hold, neutral_target(encoder, reference, hold)
        )

    def command(self, now, frame, xy, encoder, goal):
        ordinary = self.wrist_targets(now, frame, xy, encoder, goal)
        if self.handle_pitch is None:
            return ordinary
        target = ordinary.copy()
        target[1] = self.handle_pitch.target(
            now, frame, xy[1], self.phase, encoder[1], ordinary[1]
        )
        return target

    def wrist_targets(self, now, frame, xy, encoder, goal):
        if self.finish_at is not None and now >= self.finish_at - 2.0:
            reference = self.start + [2, 0]
            hold = self.hold + [2, 0]
            if self.phase != "finish":
                self.capture_hold[:] = False
                self.capture_previous = encoder.copy()
            self.phase = "finish"
            self.restart_goal = None
            if now >= self.finish_at - 1.0:
                # At two counts/tick, the entire allowed goal range can return to hold in <1 s.
                return hold
            return self.return_to_hold(encoder, reference, hold)
        fresh = frame > self.state.last_frame
        if fresh:
            if frame - self.state.last_frame > 0.15:
                self.left_frames = 0
            self.recent.append((frame, np.array(xy)))
            while self.recent and self.recent[0][0] < frame - 0.45:
                self.recent.popleft()
            self.left_frames = (
                self.left_frames + 1 if self.initial[0] - xy[0] >= 0.98 else 0
            )
        p, v, b = self.state.update(now, frame, xy, encoder)
        launch = self.launch.targets(now, xy, frame, encoder)
        if self.left_frames >= 2 and self.launch.phase != "raise":
            self.active = True
        quiet = False
        quiet_radius = np.inf
        if len(self.recent) >= 5 and self.recent[-1][0] - self.recent[0][0] >= 0.34:
            points = np.array([point for _, point in self.recent])
            median = np.median(points, axis=0)
            quiet_radius = np.linalg.norm(median)
            quiet = np.max(np.linalg.norm(points - median, axis=1)) < 0.60
        if self.capture and self.active:
            radius = np.linalg.norm(xy)
            if self.capturing and (
                radius > 8
                or (quiet and quiet_radius > 6 and now - self.capture_entered > 1.5)
            ):
                self.capturing = False
                self.capture_armed = False
            if fresh and radius > 7.25:
                self.capture_armed = True
            if (
                not self.capturing
                and self.capture_armed
                and (
                    not self.protect_restart
                    or (self.restart_goal is None and not quiet)
                )
                and fresh
                and (
                    radius <= 7
                    or (
                        self.compensate_capture
                        and radius <= 8
                        and np.linalg.norm(p) <= 7
                    )
                )
                and xy[0] > 0
                and v[0] < -1
            ):
                self.capturing = True
                self.capture_entered = now
                self.capture_hold[:] = False
                self.capture_previous = encoder.copy()
                self.restart_goal = None
            if self.capturing:
                self.phase = "capture"
                shift = np.array([2, 0])
                reference = self.start + shift
                return self.return_to_hold(encoder, reference, self.hold + shift)
        if self.restart_goal is not None:
            if (
                np.linalg.norm(xy - self.restart_xy) < 0.90
                and now - self.restart_at < 0.40
            ):
                self.phase = "restart"
                return self.restart_goal
            self.restart_goal = None
            self.active = True
        if self.recover and quiet and now > 1.20 and now - self.restart_at > 1.0:
            if np.linalg.norm(xy) <= 5.25:
                self.phase = "settled"
                return goal.copy()
            if np.linalg.norm(xy) > 5.50:
                self.restart_at = now
                self.restart_xy = np.array(xy)
                self.restart_goal = goal.copy()
                axis = np.argmax(abs(xy))
                if axis == 0:
                    self.restart_goal[0] = 2106 if xy[0] > 0 else 2076
                else:
                    self.restart_goal[1] = (
                        self.start[1] - 37 if xy[1] > 0 else self.start[1] + 2
                    )
                self.phase = "restart"
                return self.restart_goal
        if not self.active:
            self.phase = self.launch.phase
            return launch
        self.phase = "feedback"
        h = self.horizon / 30
        target = goal.copy()
        for axis in (0, 1):
            dp, dv = self.moments(axis, encoder[axis], goal[axis])
            x = p[axis] - self.aim[axis] + v[axis] * h + 0.5 * b[axis] * h * h + dp
            speed = v[axis] + h * b[axis] + dv
            cost = (
                x * x
                + self.damping * speed * speed
                + 0.002 * (self.choices[:, axis] - goal[axis]) ** 2
            )
            target[axis] = self.choices[np.argmin(cost), axis]
        return target


class HandleRestartCatch(ContinuousCatch):
    """Use the measured two-wrist pulse when a quiet ball is right and toward the handle."""

    def __init__(
        self,
        *args,
        pitch_mode="hold",
        release_pulse=True,
        verified_placement=False,
        counter_dwell=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.pitch_mode = pitch_mode
        self.release_pulse = release_pulse
        self.verified_placement = verified_placement
        self.counter_dwell = counter_dwell
        self.first_command = True
        self.paired_start = None
        self.paired = None

    def command(self, now, frame, xy, encoder, goal):
        if self.paired is None:
            ordinary = super().command(now, frame, xy, encoder, goal)
            at_release = (
                self.release_pulse
                and self.first_command
                and (self.verified_placement or self.initial[1] <= -2.5)
            )
            self.first_command = False
            if not (
                (at_release or (self.phase == "restart" and self.restart_at == now))
                and xy[0] >= 5.5
                and (at_release or xy[1] <= -3.0)
                and 2088 <= encoder[0] <= 2092
                and abs(encoder[1] - 2344) <= 2
                and 2082 <= goal[0] <= 2106
                and abs(goal[1] - 2319) <= 3
                and now <= self.finish_at - 3.4
            ):
                return ordinary
            self.paired_start = now
            self.paired = RightHandlePulse(
                xy,
                encoder[1],
                self.hold[1],
                mode=self.pitch_mode, counter_dwell=self.counter_dwell,
                release_tip_mm=self.initial[1],
            )
        if now >= self.finish_at - 1.0:
            self.phase = "finish"
            return self.hold + [2, 0]
        target = self.paired.command(now - self.paired_start, frame, xy, encoder, goal)
        self.phase = "paired_" + self.paired.phase
        return target


def verify_placed_release(archive, initial, *, supplemental=False):
    """Check the same measured wrist actions and settling score at a new static release."""
    initial = np.asarray(initial)
    min_tip = -4.5 if supplemental else -3.5
    if not (7 <= initial[0] <= 11 and min_tip <= initial[1] < 0):
        raise ValueError("实际球位超出已计分的右后方范围")
    config, motors = settings()
    for name in ("hold", "hold-repeat"):

        def get(field):
            return archive[f"{name}_{field}"]

        delta = initial - get("initial_mm")
        clock = get("t")
        passive = get("phase") == "observe"
        tail = (clock >= 8.4) & ~passive
        hold = get("hold")
        dwell = float(archive.get(f"{name}_counter_dwell_s", -1.))
        control = HandleRestartCatch(
            initial, get("start"), hold, motors, handle_brake=True,
            verified_placement=True, counter_dwell=dwell if dwell >= 0 else None, **trial_settings(config),
        )
        seen = get("seen_mm") + delta
        truth = get("true_mm") + delta
        if (
            np.linalg.norm(truth, axis=1).max() >= BALL_STOP_RADIUS_MM
            or np.linalg.norm(seen, axis=1).max() >= BALL_STOP_RADIUS_MM
            or np.linalg.norm(seen[tail], axis=1).max() > 6
            or np.linalg.norm(truth[tail | passive], axis=1).max() > 6
        ):
            raise ValueError("实测腕轨迹在新起点的回放未达到距离要求")
        goals, actual, written, frame = (
            get(field) for field in ("goal", "encoder", "written", "frame_s")
        )
        for i in np.flatnonzero(~passive):
            target = control.command(
                clock[i], frame[i] - 0.04, seen[i], actual[i], goals[i]
            )
            if not np.array_equal(
                goals[i] + np.clip(target - goals[i], -2, 2), written[i]
            ):
                raise ValueError("新起点需要不同的双腕动作，无法沿用空载轨迹")
