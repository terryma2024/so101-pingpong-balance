"""Causal discrete corrections to the measured single-pulse feedback policy."""

import numpy as np

from sim.retention_pulse import LaunchPulseController

DECISIONS = (0, 3, 6, 10, 16, 25, 38)
END_TICK = 48
FEATURES = 20


class SequencePolicy(LaunchPulseController):
    def __init__(self, config):
        super().__init__(config["base_gains"])
        self.layers = [
            (np.asarray(w, np.float32), np.asarray(b, np.float32))
            for w, b in config["layers"]
        ]
        self.decisions = tuple(config.get("decision_ticks", DECISIONS))
        self.require_release_frame = config.get("require_release_frame", False)
        if (
            not self.decisions
            or self.decisions[0] != 0
            or self.decisions[-1] >= END_TICK
            or tuple(sorted(set(self.decisions))) != self.decisions
        ):
            raise ValueError("invalid decision schedule")
        self.choice = (0, 0)
        self.first_xy = None
        self.previous_xy = None

    def features(self, obs):
        first = obs[:2] if self.first_xy is None else self.first_xy
        previous = obs[:2] if self.previous_xy is None else self.previous_xy
        return np.r_[
            obs[:12],
            obs[:2] - first,
            obs[:2] - previous,
            self.tick / 30,
            self.started is not None,
            np.asarray(self.choice) / 3,
        ].astype(np.float32)

    def step(self, obs, *, choice=None):
        tick = self.tick
        if tick in self.decisions:
            if choice is None:
                (w, b), (out, bias) = self.layers
                logits = out @ np.tanh(w @ self.features(obs) + b) + bias
                choice = np.argmax(logits.reshape(2, 4), axis=1)
            self.choice = tuple(choice)
            self.previous_xy = obs[:2].copy()
            if self.first_xy is None:
                self.first_xy = self.previous_xy
        roll, pitch = self.choice if tick < END_TICK else (0, 0)
        start = np.rint([2089, 2344] + obs[10:12] * 3)
        goal = start + np.rint(obs[6:8] * 32)
        # Retain the action bounds and the recorded waveform in PulseEnv. Only
        # pulse admission and ordinary actions between decisions are learned.
        feasible = (
            abs(2336 - start[1]) <= 10
            and abs(2307 - (start[1] + round(obs[5] * 12))) <= 40
        )
        margin = self.p[3]
        if pitch == 1 or not feasible:
            self.p[3] = 41.0
        action = super().step(obs)
        self.p[3] = margin
        if roll == 1:
            action[0] = 0.5 if tick == 0 else 1.0
        elif roll == 2:
            action[0] = -1.0
        elif roll == 3:
            action[0] = 0.0
        if pitch and self.started is None and feasible:
            action[1] = np.clip(2315 - goal[1], -2, 2) / 2
            if pitch == 2 and goal[1] == 2315:
                xy, velocity = obs[:2] * 40, obs[2:4] * 80
                forecast = xy + (max(0, obs[8]) + 0.36) * velocity
                if max(np.linalg.norm(xy), np.linalg.norm(forecast)) < 27:
                    self.started = tick
        if pitch == 3 and self.started is not None:
            action[1] = np.clip(2314 - goal[1], -2, 2) / 2
        if not feasible and self.started is None:
            action[1] = 0.0
        if (
            self.require_release_frame
            and self.started == tick
            and tick / 30 <= float(obs[8]) + 1e-6
        ):
            self.started = None
            action[1] = 0.0
        return action


def tree_action(node, features):
    while "action" not in node:
        side = "left" if features[node["feature"]] <= node["threshold"] else "right"
        node = node[side]
    return node["action"]


class OpeningPolicy(SequencePolicy):
    """Choose an opening roll on release, then reconsider pitch on the fifth tick."""

    def __init__(self, config):
        super().__init__(config["parent"])
        if not {0, 3, 5, 6}.issubset(self.decisions):
            raise ValueError("opening decisions require the refined schedule")
        self.trees = config["trees"]
        self.opened = False
        self.opening_inputs = [None, None]

    def step(self, obs):
        tick = self.tick
        choice = None
        if tick == 0:
            self.opening_inputs[0] = self.features(obs).tolist()
            self.opened = bool(tree_action(self.trees[0], self.opening_inputs[0]))
        if self.opened:
            if tick in (0, 3):
                choice = (1, 1)
            elif tick == 5:
                self.opening_inputs[1] = self.features(obs).tolist()
                if tree_action(self.trees[1], self.opening_inputs[1]):
                    choice = (1, 2)
        return super().step(obs, choice=choice)


class PreparedSequencePolicy(SequencePolicy):
    """Apply the frozen actor after the prescribed empty-tray movement."""

    def __init__(self, config):
        super().__init__(config["parent"])
        self.allow_loaded_pulse = config["allow_loaded_pulse"]

    def step(self, obs):
        tick = self.tick
        action = super().step(obs)
        if not self.allow_loaded_pulse and self.started == tick:
            self.started = None
            action[1] = 0.0
        return action
