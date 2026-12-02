"""Learn an empty-tray roll target over repeated releases using only wrist guard times."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from settled_roll_study import PROFILES, SEEDS, TARGETS
from train_camera_feedback import save

CONDITIONS = (*PROFILES, None)
CUTS = (0.5, 1.0, 2.0, 6.0)


def read(path):
    with gzip.open(path) as stream:
        return [json.loads(line) for line in stream]


def event(t):
    return int(np.searchsorted(CUTS, np.inf if t is None else t, side="left"))


def train(out):
    counts = np.full((len(CONDITIONS), len(TARGETS), len(CUTS) + 1), 2.0)
    returns = np.zeros(counts.shape[:2])
    weight = np.zeros_like(returns)
    for seed in SEEDS:
        for r in read(out / f"train-{seed}.jsonl.gz"):
            i, j = CONDITIONS.index(r["profile"]), TARGETS.index(r["target"])
            w = (
                (0.5 if r["geometry"] == "nominal" else 0.25)
                if r["profile"] == "right-low"
                else 1.0
            )
            counts[i, j, event(r["guard_s"])] += w
            returns[i, j] += w * r["time_s"]
            weight[i, j] += w
    return returns / weight, counts / counts.sum(axis=2, keepdims=True)


class SetupMemory:
    """Reset once when the fixture changes. No setup identity or ball state is supplied."""

    def __init__(self, values, likelihood):
        self.values = values
        self.likelihood = likelihood
        self.probability = np.full(len(values), 1 / len(values))

    def target(self):
        return int(np.argmax(self.probability @ self.values))

    def observe(self, action, guard_s):
        self.probability *= self.likelihood[:, action, event(guard_s)]
        self.probability /= self.probability.sum()


def replay(groups, values, likelihood, order_seed):
    rng = np.random.default_rng(order_seed)
    rows = []
    for group in groups.values():
        memory = SetupMemory(values, likelihood)
        for ix in rng.permutation(len(group)):
            case = group[ix]
            action = memory.target()
            r = case[TARGETS[action]]
            rows.append(
                {
                    "seed": r["seed"],
                    "target": r["target"],
                    "time_s": r["time_s"],
                    "held": r["censored"],
                    "guard_s": r["guard_s"],
                }
            )
            memory.observe(action, r["guard_s"])
    return rows


def main(out):
    values, likelihood = train(out)
    save(
        out / "setup-memory.json",
        {
            "conditions": CONDITIONS,
            "targets": TARGETS,
            "guard_bins_s": CUTS,
            "mean_training_s": values.tolist(),
            "event_probability": likelihood.tolist(),
        },
    )
    result = {}
    for name in ("dev", "fresh"):
        groups = defaultdict(lambda: defaultdict(dict))
        for r in read(out / f"{name}.jsonl.gz"):
            if r["geometry"] == "nominal":
                groups[r["profile"]][r["seed"]][r["target"]] = r
        sessions = {g: list(cases.values()) for g, cases in groups.items()}
        if len(sessions) != 4 or not all(
            set(c) == set(TARGETS) for session in sessions.values() for c in session
        ):
            raise ValueError("incomplete paired counterfactuals")
        # The simulator arranges releases into unmixed setup sessions, but the controller
        # receives only a reset signal between sessions and its own previous guard time.
        by_order = []
        for seed in range(47611, 47711):
            chosen = replay(sessions, values, likelihood, seed)
            by_order.append(
                {
                    "held": sum(r["held"] for r in chosen),
                    "mean_s": float(np.mean([r["time_s"] for r in chosen])),
                }
            )
            if seed == 47611:
                save(out / f"{name}-setup-memory-trace.json", chosen)
        result[name] = {
            "n": len(chosen),
            "first_order": by_order[0],
            "orders": by_order,
            "fixed": {},
            "known": {},
        }
        for label in ("fixed", "known"):
            refs = []
            for g, session in sessions.items():
                action = int(
                    np.argmax(
                        values.mean(0)
                        if label == "fixed"
                        else values[CONDITIONS.index(g)]
                    )
                )
                refs.extend(c[TARGETS[action]] for c in session)
            result[name][label] = {
                "held": sum(r["censored"] for r in refs),
                "mean_s": float(np.mean([r["time_s"] for r in refs])),
            }
    save(out / "setup-memory-summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
