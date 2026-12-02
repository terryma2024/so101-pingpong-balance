"""Two bounded wrist decisions informed by the observed response to the first command."""

import numpy as np

# None on an axis delegates to the existing feedback controller.
STROKES = (
    (None, None),
    (1, None),
    (-1, None),
    (None, 1),
    (None, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)
FEATURES = (
    "right_mm",
    "tip_mm",
    "right_mm_s",
    "tip_mm_s",
    "roll",
    "pitch",
    "roll_gap",
    "pitch_gap",
    "delta_right_mm",
    "delta_tip_mm",
    "delta_roll",
    "delta_pitch",
    "frame_age_s",
)


def select(tree, values):
    while "feature" in tree:
        tree = (
            tree["left"]
            if values[tree["feature"]] <= tree["threshold"]
            else tree["right"]
        )
    return tree["action"]


def validate(tree):
    if "feature" in tree:
        if (
            not isinstance(tree["feature"], int)
            or not 0 <= tree["feature"] < len(FEATURES)
            or not np.isfinite(tree["threshold"])
        ):
            raise ValueError("invalid wrist decision split")
        validate(tree["left"])
        validate(tree["right"])
    elif not isinstance(tree["action"], int) or not 0 <= tree["action"] < len(STROKES):
        raise ValueError("invalid wrist stroke")


class WristResponse:
    def __init__(self, config):
        self.change, self.end = config["ticks"]
        if (
            not all(isinstance(x, int) for x in (self.change, self.end))
            or not 0 < self.change < self.end <= 60
        ):
            raise ValueError("invalid wrist decision ticks")
        self.first = config["first"]
        self.second = config["second"]
        if len(self.second) != len(STROKES):
            raise ValueError("missing second wrist decisions")
        for tree in [self.first, *self.second]:
            validate(tree)
        self.entry_speed = config.get("entry_speed_mm_s", 0.0)
        if not np.isfinite(self.entry_speed) or self.entry_speed < 0:
            raise ValueError("invalid entry speed")
        self.admitted = True
        self.initial = None
        self.stroke = 0
        self.readings = [None, None]

    def apply(self, tick, obs, action):
        if tick == 0 and self.entry_speed:
            self.admitted = bool(
                obs[9] > 0
                and 0 <= obs[8] <= 0.20
                and np.linalg.norm(obs[2:4] * 80) >= self.entry_speed
            )
        if not self.admitted or tick >= self.end or obs[9] <= 0:
            return action
        if tick in (0, self.change):
            stage = int(tick != 0)
            if not 0 <= obs[8] <= 0.20:
                self.stroke = 0
                return action
            xy = obs[:2] * 40
            enc = np.rint(obs[4:6] * 12)
            if self.initial is None:
                self.initial = np.r_[xy, enc]
            values = np.r_[
                xy,
                obs[2:4] * 80,
                enc,
                np.rint(obs[6:8] * 32) - enc,
                np.r_[xy, enc] - self.initial,
                obs[8],
            ].tolist()
            self.readings[stage] = values
            tree = self.second[self.stroke] if stage else self.first
            self.stroke = select(tree, values)
        for j, u in enumerate(STROKES[self.stroke]):
            if u is not None:
                action[j] = u
        return action
