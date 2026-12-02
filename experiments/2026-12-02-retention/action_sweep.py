"""Enumerate bounded step targets on development releases to diagnose the available braking authority."""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv


def init():
    global env
    env = RetentionEnv()


def measure(task):
    case, roll, pitch, wait = task
    opt = dict(case["options"], contact=Contact(*case["contact"]))
    env.reset(seed=case["seed"], options=opt)
    initial = env.goal.copy()
    target = np.array([roll, pitch])
    lo, hi = env.enc.copy(), env.enc.copy()
    while True:
        goal = initial if env.tick < wait else target
        action = np.clip(goal - env.goal, -2, 2) / 2
        _, _, fall, timeout, _ = env.step(action)
        lo, hi = np.minimum(env.enc, lo), np.maximum(env.enc, hi)
        if fall or timeout:
            return {
                "id": case["id"],
                "group": case["group"],
                "moving": case["moving"],
                "target": target.tolist(),
                "delay_ticks": wait,
                "duration": env.fall_s if fall else opt["horizon"],
                "retained": bool(timeout),
                "span_counts": (hi - lo).tolist(),
            }


if __name__ == "__main__":
    launches = list(cases("dev", 8, 8.0, True))
    targets = itertools.product(
        (2076, 2081, 2093, 2101, 2106), (2314, 2319, 2349, 2354), (0, 6)
    )
    jobs = [(case, r, p, w) for r, p, w in targets for case in launches]
    with ProcessPoolExecutor(3, initializer=init) as pool:
        for row in pool.map(measure, jobs, chunksize=4):
            print(json.dumps(row), flush=True)
