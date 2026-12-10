"""Choose a demonstration by cross-validating the probability of a settled return."""

import gzip
import json
from itertools import product

import numpy as np
from check_slow_ball_recovery import FOLDER, key


def bank(rows):
    groups = {}
    for r in rows:
        if r["feature"] is not None:
            groups.setdefault(key(r), {})[r["mode"]] = r
    groups = [g for g in groups.values() if len(g) == 5]

    def values(r):
        ok = r["retained"] and not r["hold"]
        return [
            float(ok),
            float(ok and r["result"]["resting_at_center"]),
            min(65, r["result"]["end_mm"]) / 65,
        ]

    return {
        "features": [g[0]["feature"] for g in groups],
        "values": [[values(g[i]) for i in range(5)] for g in groups],
    }


def choose(feature, bank):
    distance = np.linalg.norm(np.asarray(bank["features"]) - feature, axis=1)
    k, bonus, margin, limit = bank["rule"]
    near = np.argsort(distance)[:k]
    if distance[near[0]] > limit:
        return 0
    weights = 1 / (0.25 + distance[near]) ** 2
    estimates = np.average(np.asarray(bank["values"])[near], axis=0, weights=weights)
    gain = estimates - estimates[0]
    utility = gain @ np.array([1, bonus, -0.3])
    utility[(gain[:, 0] < -0.1) | (gain[:, 1] < -0.03)] = -np.inf
    selected = int(np.argmax(utility))
    return selected if utility[selected] > margin else 0


def train(rows):
    base = {key(r): r for r in rows if r["mode"] == 0}
    outcomes = {(key(r), r["mode"]): r for r in rows}
    banks = {
        m: bank([r for r in rows if r["model"] != m])
        for m in {r["model"] for r in rows}
    }
    trials = []
    for rule in product((3, 7, 15), (1.0, 3.0, 8.0), (0.02, 0.12), (0.7, 1.5)):
        counts = [0, 0, 0]
        for k, r in base.items():
            b = banks[r["model"]]
            m = (
                choose(r["feature"], dict(b, rule=rule))
                if r["feature"] is not None
                else 0
            )
            case = outcomes[k, m]
            ok = case["retained"] and not case["hold"]
            counts[0] += int(ok and case["result"]["resting_at_center"])
            counts[1] += int(ok)
            counts[2] += int(m != 0)
        trials.append(dict(rule=rule, counts=counts))
    # Keep at least the fitted base retention count. Favor genuine returns.
    threshold = sum(r["retained"] and not r["hold"] for r in base.values())
    valid = [t for t in trials if t["counts"][1] >= threshold]
    winner = max(
        valid or trials, key=lambda t: (t["counts"][0], t["counts"][1], -t["counts"][2])
    )
    return dict(bank(rows), rule=winner["rule"], cv=winner["counts"])


if __name__ == "__main__":
    with gzip.open(FOLDER / "outward-demo-fit.json.gz") as f:
        result = train(json.load(f))
    (FOLDER / "outward-choice.json").write_text(json.dumps(result) + "\n")
