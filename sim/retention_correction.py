"""One camera-conditioned ordinary wrist correction after an empty-tray tip lift."""

import numpy as np

from sim.retention_feedback import Feedback
from sim.retention_sequence import tree_action

DECISION = 5
END = 23
DIRECTIONS = (
    (0, 0),
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)


class CorrectionFeedback(Feedback):
    started = None

    def __init__(self, config):
        super().__init__(config["parameters"])
        self.tree = config["tree"]
        self.tick = 0
        self.first = None
        self.third = None
        self.features = None
        self.choice = 0

    def step(self, obs):
        tick = self.tick
        self.tick += 1
        action = np.array(super().step(obs))
        if tick == 0:
            self.first = obs[:2].copy()
        if tick == 3:
            self.third = obs[:2].copy()
        if tick == DECISION and tick / 30 - float(obs[8]) > 1e-6:
            self.features = np.r_[
                obs[:12], (obs[:2] - self.first) * 40, (obs[:2] - self.third) * 40
            ].tolist()
            self.choice = tree_action(self.tree, self.features)
        if self.choice and tick < END:
            roll, pitch = DIRECTIONS[self.choice]
            goal = np.rint([2089, 2344] + 3 * obs[10:12]) + np.rint(32 * obs[6:8])
            if roll:
                action[0] = np.clip((2106 if roll > 0 else 2076) - goal[0], -2, 2) / 2
            if pitch:
                action[1] = np.clip((2354 if pitch > 0 else 2314) - goal[1], -2, 2) / 2
        return action
