"""Compare release-time roll commands which explicitly traverse the measured deadband."""

import argparse
import gzip
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np

from sim.retention_contact import Contact
from sim.retention_pulse import LaunchPulseController, PulseEnv

ROOT = Path(__file__).resolve().parent
GAINS = json.loads((ROOT / "launch-pulse-policy/s1-12.json").read_text())["gains"]


@cache
def roll_path(register, encoder, positive, negative, direction):
    """Shortest command path to the extremal modeled plateau, preferring early travel."""
    end = 2101 if direction == 1 else 2083
    queue = deque([(register, encoder, ())])
    visited = {(register, encoder)}
    while queue:
        goal, plateau, path = queue.popleft()
        if plateau == end:
            return path
        for change in (2, 1, -1, -2):
            new = goal + change * direction
            if not 2076 <= new <= 2106:
                continue
            gap = new - plateau
            target = (
                new - 5 if gap >= positive else new + 7 if gap <= -negative else plateau
            )
            if (new, target) not in visited:
                visited.add((new, target))
                queue.append((new, target, (*path, new)))
    raise ValueError("unreachable roll endpoint")


class EndpointPolicy(LaunchPulseController):
    def __init__(self, option):
        super().__init__(GAINS)
        self.option = option
        self.path = None

    def step(self, obs):
        tick = self.tick
        action = super().step(obs)
        if self.option is None:
            return action
        direction, threshold, duration, pitch = self.option
        start = round(2089 + 3 * obs[10])
        goal = start + round(32 * obs[6])
        if self.path is None:
            self.path = roll_path(goal, start, threshold, threshold, direction)
        if tick < duration:
            dest = self.path[min(tick, len(self.path) - 1)] if self.path else goal
            action[0] = np.clip(dest - goal, -2, 2) / 2
        if pitch == "immediate":
            current = round(2344 + 3 * obs[11] + 32 * obs[7])
            if self.started is None and current == 2315:
                self.started = tick
            if self.started is None:
                action[1] = np.clip(2315 - current, -2, 2) / 2
        return action


def init():
    global env
    env = PulseEnv()


def evaluate(job):
    case, option, horizon = job
    controller = EndpointPolicy(option)
    obs, _ = env.reset(
        seed=case["seed"],
        options=dict(
            case["options"], horizon=horizon, contact=Contact(*case["contact"])
        ),
    )
    while True:
        action = (0, 0) if env.hold_reason else controller.step(obs)
        obs, _, fall, timeout, _ = env.step(
            action, start_pulse=controller.started == env.tick
        )
        if fall or timeout:
            return {
                "id": case["id"],
                "option": option,
                "time_s": env.fall_s if fall else horizon,
                "latched_low": bool(env.latched_low),
                "guard_s": env.guard_s,
            }


def options():
    return [
        None,
        *(
            (direction, threshold, duration, pitch)
            for direction in (1, -1)
            for threshold in (9, 10, 11)
            for duration in (12, 30)
            for pitch in ("feedback", "immediate")
        ),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    cases = json.loads(
        gzip.decompress(
            (ROOT / "launch-pulse-policy/dev.manifest.json.gz").read_bytes()
        )
    )["cases"]
    jobs = (
        (c, opt, args.horizon)
        for c in cases
        if c["group"] == "combined"
        for opt in options()
    )
    with (
        args.out.open("x") as f,
        ProcessPoolExecutor(args.workers, initializer=init) as pool,
    ):
        for row in pool.map(evaluate, jobs, chunksize=4):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
