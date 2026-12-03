"""Choose successive short ordinary wrist commands from fresh release-camera observations."""

from collections import deque

import numpy as np

from sim.retention_wrist_response import STROKES, select

# None delegates that axis to the incumbent; half scale is one register count per tick.
COMMANDS = (*STROKES, (0, 0), (0.5, None), (-0.5, None))
FEATURES = (
    "tick",
    "right_mm",
    "tip_mm",
    "right_mm_s",
    "tip_mm_s",
    "fast_right_mm_s",
    "fast_tip_mm_s",
    "right_speed_change",
    "tip_speed_change",
    "projected_right_mm",
    "projected_tip_mm",
    "outward_speed",
    "roll_read",
    "pitch_read",
    "roll_gap",
    "pitch_gap",
    "right_displacement_mm",
    "tip_displacement_mm",
    "roll_travel",
    "pitch_travel",
    "age_s",
)


def check_tree(node, feature_count):
    if "feature" in node:
        if (
            not isinstance(node["feature"], int)
            or not 0 <= node["feature"] < feature_count
            or not np.isfinite(node["threshold"])
        ):
            raise ValueError("invalid replanning feature")
        for child in ("left", "right"):
            check_tree(node[child], feature_count)
    elif not isinstance(node["action"], int) or not 0 <= node["action"] < len(COMMANDS):
        raise ValueError("invalid replanning command")


class PositionOpening:
    """Choose a short ordinary command from a stationary first view, with optional motion release."""

    def __init__(self, tree, *, ticks=8, axes=(0, 1), motion_mm=None):
        check_tree(tree, 2)
        if not isinstance(ticks, int) or not 1 <= ticks <= 32:
            raise ValueError("invalid opening duration")
        if tuple(axes) not in ((0,), (1,), (0, 1)):
            raise ValueError("invalid opening axes")
        self.motion = None if motion_mm is None else np.asarray(motion_mm, dtype=float)
        if self.motion is not None and (
            self.motion.shape != (2,)
            or not np.isfinite(self.motion).all()
            or np.min(self.motion) <= 0
        ):
            raise ValueError("invalid opening displacement")
        self.axes = tuple(axes)
        self.end = ticks
        self.tree = tree
        self.command = 0
        self.origin = None

    def apply(self, tick, obs, ordinary):
        if tick >= self.end or not (obs[9] > 0 and 0 <= obs[8] <= 0.20):
            return ordinary
        if tick == 0 and not np.any(obs[2:4]):
            self.origin = obs[:2] * 40
            self.command = select(self.tree, self.origin)
        if (
            self.command
            and self.motion is not None
            and tick / 30 - float(obs[8]) > 0
            and np.any(np.abs(obs[:2] * 40 - self.origin) >= self.motion)
        ):
            self.command = 0
        for axis in self.axes:
            value = COMMANDS[self.command][axis]
            if value is not None:
                ordinary[axis] = value
        return ordinary


class PreparedReturnGate:
    """Recover the prepared wrist targets until the camera sees a return toward the handle or left."""

    def __init__(self, config):
        self.axes = tuple(config["axes"])
        self.threshold = float(config["threshold_mm"])
        self.lead = float(config["lead_s"])
        if (
            len(self.axes) != 2
            or any(mode not in ("free", "hold", "return") for mode in self.axes)
            or not -40 < self.threshold < 40
            or not 0 <= self.lead <= 1
        ):
            raise ValueError("invalid prepared return feedback")
        self.goals = None

    def apply(self, tick, obs, action):
        if obs[9] <= 0 or not 0 <= obs[8] <= 0.2:
            return action
        relative_goal = np.rint(obs[6:8] * 32)
        if (
            tick == 0
            and not np.any(obs[2:4])
            and 2344 + round(obs[11] * 3) >= 2351
            and round(obs[5] * 12) <= -4
        ):
            self.goals = relative_goal.copy()
        if self.goals is not None:
            velocity = obs[2:4] * 80
            projection = obs[:2] * 40 + (self.lead + obs[8]) * velocity
            for axis, mode in enumerate(self.axes):
                returning = velocity[axis] < 0 and projection[axis] <= self.threshold
                if mode == "hold" or (mode == "return" and not returning):
                    action[axis] = (
                        np.clip(self.goals[axis] - relative_goal[axis], -2, 2) / 2
                    )
        return action


class VisualReplan:
    def __init__(self, config):
        self.start, self.period, self.end = config["ticks"]
        if not all(
            isinstance(v, int) for v in (self.start, self.period, self.end)
        ) or not (
            0 <= self.start < self.end <= 60
            and 1 <= self.period <= self.end - self.start
        ):
            raise ValueError("invalid replanning interval")
        self.tree = config["tree"]
        check_tree(self.tree, len(FEATURES))
        self.frames = deque(maxlen=4)
        self.initial = None
        self.active = False
        self.command = 0
        self.last_view = None

    def apply(self, tick, obs, ordinary):
        self.last_view = None
        if tick >= self.end:
            return ordinary
        fresh = obs[9] > 0 and 0 <= obs[8] <= 0.20
        if tick == 0:
            self.active = bool(fresh and not np.any(obs[2:4]))
            self.initial = np.r_[obs[:2] * 40, np.rint(obs[4:6] * 12)]
        if not self.active or not fresh:
            self.command = 0
            return ordinary
        stamp = tick / 30 - float(obs[8])
        xy = obs[:2].astype(float) * 40
        if stamp >= -1e-7 and (not self.frames or stamp > self.frames[-1][0] + 1e-5):
            self.frames.append((stamp, xy))
        if tick >= self.start and (tick - self.start) % self.period == 0:
            self.last_view = self.view(tick, obs, xy)
            self.command = (
                select(self.tree, self.last_view) if self.last_view is not None else 0
            )
        for j, value in enumerate(COMMANDS[self.command]):
            if value is not None:
                ordinary[j] = value
        return ordinary

    def view(self, tick, obs, xy):
        if len(self.frames) < 2:
            return None
        stamp, point = self.frames[-1]
        previous, past = self.frames[-2]
        dt = stamp - previous
        if not 0.035 <= dt <= 0.16:
            return None
        fast = np.clip((point - past) / dt, -180, 180)
        velocity = obs[2:4].astype(float) * 80
        change = np.zeros(2)
        if len(self.frames) >= 3:
            old_time, old = self.frames[0]
            if previous - old_time >= 0.035:
                change = fast - np.clip((past - old) / (previous - old_time), -180, 180)
        projected = xy + (0.35 + float(obs[8])) * (0.5 * velocity + 0.5 * fast)
        encoder = np.rint(obs[4:6] * 12)
        gap = np.rint(obs[6:8] * 32) - encoder
        return np.r_[
            tick,
            xy,
            velocity,
            fast,
            change,
            projected,
            xy @ fast / max(1, np.linalg.norm(xy)),
            encoder,
            gap,
            np.r_[xy, encoder] - self.initial,
            float(obs[8]),
        ].tolist()


class ReleaseDisplacement:
    """One ordinary roll stroke on displacement from a fresh stationary release view."""

    def __init__(self, config):
        self.threshold = config["right_mm"]
        self.length = config["duration_ticks"]
        self.commands = config["left_right"]
        if (
            not 0 < self.threshold < 40
            or not isinstance(self.length, int)
            or not 1 <= self.length <= 32
        ):
            raise ValueError("invalid release displacement or stroke duration")
        if len(self.commands) != 2 or any(
            v not in (-1, -0.5, 0, 0.5, 1) for v in self.commands
        ):
            raise ValueError("invalid release roll command")
        self.origin = None
        self.triggered = None
        self.roll = 0

    def apply(self, tick, obs, ordinary):
        if obs[9] <= 0 or not 0 <= obs[8] <= 0.20:
            self.origin = None
            return ordinary
        if tick == 0 and not np.any(obs[2:4]):
            self.origin = float(obs[0]) * 40
        if self.origin is None:
            return ordinary
        if self.triggered is None and tick <= 8 and tick / 30 - float(obs[8]) > 0:
            dx = float(obs[0]) * 40 - self.origin
            if abs(dx) >= self.threshold:
                self.roll = self.commands[int(dx > 0)]
                self.triggered = tick
        if (
            self.triggered is not None
            and tick < self.triggered + self.length
            and self.roll
        ):
            ordinary[0] = self.roll
        return ordinary
