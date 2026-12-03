"""Train bounded corrective roll on fresh moving and stationary releases under optical gain uncertainty."""

import argparse
from pathlib import Path

import numpy as np
from train_midroll_general import cases, train_population
from train_return_axis import read

from sim.retention_replan import FEATURES

TRAIN = (948619, 596917, 108497)
SELECT = (384481, 909091)
CHECK = (921073, 794827)


def branch(feature, threshold, left, right):
    return {
        "feature": FEATURES.index(feature),
        "threshold": float(threshold),
        "left": left,
        "right": right,
    }


def population(base):
    result = {"base": base}
    for seed in TRAIN:
        rng = np.random.default_rng(seed)
        for j in range(12):
            # The predicted ball position requests a correction. Require motion
            # in the same direction, then stop overriding when the shaft has moved.
            base_action = {"action": 0}
            neg, pos = rng.choice((5, 10, 15, 20, 25, 30), (2,))
            dl, dr = rng.choice((0, 1, 2, 4), (2,))
            travel_l, travel_r = rng.choice((3, 5, 7, 10, 12), (2,))
            left = branch("roll_travel", -travel_l, base_action, {"action": 2})
            left = branch("right_displacement_mm", -dl, left, base_action)
            right = branch("roll_travel", travel_r, {"action": 1}, base_action)
            right = branch("right_displacement_mm", dr, base_action, right)
            tree = branch(
                "projected_right_mm",
                -neg,
                left,
                branch("projected_right_mm", pos, base_action, right),
            )
            result[f"{seed}-{j}"] = dict(
                base,
                visual_replan={
                    "tree": tree,
                    "ticks": [
                        int(rng.choice((2, 3, 5))),
                        1,
                        int(rng.choice((10, 16, 24, 30))),
                    ],
                },
            )
    return result


def main(out, workers):
    prior = out.parent / "table-pair6"
    motor = read(prior / "high-roll-records.json")
    base = read(prior / "general/base.json")

    def sample(seed, n, horizon):
        cs = cases(seed, n, horizon, motor)
        for c in cs:
            # Complementary gains at each motor fit, alternating by release. Each
            # release seed yields a fresh assignment while preserving paired cases.
            high = bool(c["seed"] % 2) != c["id"].endswith("/refit")
            c["options"]["roll_angle_gain"] = 1.17 if high else 0.92
        return cs

    train_population(out, workers, population(base), sample, TRAIN, SELECT, CHECK)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    main(a.out, a.workers)
