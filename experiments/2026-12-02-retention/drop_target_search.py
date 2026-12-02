"""Sweep ordinary wrist targets from a single recorded moving-ball takeover."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from recorded_takeover import init_worker, replay
from train_camera_feedback import save


def run(task):
    case, p, model, spin, delay, goal = task
    row = replay(
        (case, p, model, spin, delay, "target", None),
        condition_deadband=True,
        register_target=np.array(goal),
    )
    row["goal"] = goal
    return row


def main(out, workers):
    states = json.loads((out / "takeover-states.json").read_bytes())
    (case,) = [
        s for s in states if s["name"] == "nov30-lifted-pulse-real" and s["radius"] == 3
    ]
    physics = json.loads((out / "driven-drop-contact.json").read_bytes())["parameters"]
    compare = json.loads((out / "drop-feedback.json").read_bytes())
    train, check = compare["selected"]
    goals = list(
        itertools.product(
            (2076, 2080, 2085, 2090, 2093, 2096, 2101, 2106),
            (2314, 2319, 2325, 2335, 2345, 2354),
        )
    )
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        rows = list(
            pool.map(
                run,
                (
                    (case, physics[train], train, spin, 0, goal)
                    for goal in goals
                    for spin in (0.0, 1.0)
                ),
            )
        )

        def key(goal):
            durations = [r["time_s"] for r in rows if r["goal"] == goal]
            return (
                min(durations),
                np.mean(durations),
                -sum(abs(np.array(goal) - case["goal"])),
            )

        selected = max(goals, key=key)
        validation = list(
            pool.map(
                run,
                (
                    (case, physics[check], check, spin, lag, selected)
                    for spin, lag in itertools.product((0.0, 1.0), (0, 1, 2))
                ),
            )
        )
    save(
        out / "drop-targets.json",
        {"training": rows, "selected": selected, "validation": validation},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    main(args.out, args.workers)
