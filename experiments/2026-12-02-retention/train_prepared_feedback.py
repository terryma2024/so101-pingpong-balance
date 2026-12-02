"""Train ordinary two-wrist feedback after a measured empty tip lift on paired releases."""

import argparse
import json
from pathlib import Path

import numpy as np
from preposition_study import write

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_env import GROUPS
from sim.retention_feedback import HIGH, INITIAL, LOW, NAMES, Feedback
from sim.retention_pulse import PulseEnv
from sim.train_retention_pulse import warp_population

SEEDS = (4601203, 5731261, 8792243)


class OrdinaryFeedback(Feedback):
    # The batched pulse environment accepts ordinary actions with no pulse request.
    started = None


def releases(seed, generation, horizon):
    rng = np.random.default_rng([seed, generation, 279])
    batch = []
    for j, split in enumerate(("dev6", "mobile6")):
        pool = list(
            cases(split, 36, horizon, True, release_seed=seed + 2 * generation + j)
        )
        for group in GROUPS:
            for moving in (False, True):
                cell = [
                    c for c in pool if c["group"] == group and c["moving"] == moving
                ]
                if group == "combined":
                    chosen = [
                        rng.choice(
                            [c for c in cell if c["options"]["profile"] == profile]
                        )
                        for profile in ("left-low", "right-low", "tip-low", None)
                    ]
                else:
                    chosen = [cell[i] for i in rng.choice(len(cell), 2, replace=False)]
                batch.extend(dict(c, domain=split) for c in chosen)
    fractions = rng.permutation([1.0] * 30 + [0.75] * 9 + [0.5] * 6 + [0.0] * 3)
    for c, fraction in zip(batch, fractions, strict=True):
        c["options"] = dict(
            c["options"],
            contact=Contact(*c["contact"]),
            empty_wrist_directions=[0, -1],
            empty_pitch_retained=float(fraction),
        )
    return batch


def train(seed, out):
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    center = INITIAL.copy()
    spread = (HIGH - LOW) * 0.23
    env = PulseEnv()
    try:
        with (out / "train.jsonl").open("x") as stream:
            for gen in range(8):
                horizon = 6 if gen < 4 else 12
                batch = releases(seed, gen, horizon)
                candidates = np.clip(
                    rng.normal(center, spread, (16, len(center))), LOW, HIGH
                )
                candidates[0] = center
                scores = warp_population(
                    batch, candidates, source_env=env, actor_type=OrdinaryFeedback
                )
                if scores[:, :, 1].any():
                    raise ValueError("ordinary feedback entered the low-target range")
                times = scores[:, :, 0]
                # Reward both contact domains equally. In each, give half the weight
                # to the four equally represented combined profiles at each launch speed.
                terms = []
                for domain in ("dev6", "mobile6"):
                    for hard in (False, True):
                        ix = [
                            i
                            for i, c in enumerate(batch)
                            if c["domain"] == domain
                            and (c["group"] == "combined") == hard
                        ]
                        terms.append(times[:, ix].mean(axis=1))
                rank = np.argsort(-np.mean(terms, axis=0), kind="stable")
                elite = candidates[rank[:4]]
                center = 0.3 * center + 0.7 * elite.mean(0)
                spread = np.maximum(
                    (HIGH - LOW) * 0.045, 0.3 * spread + 0.7 * elite.std(0)
                )
                record = {
                    "generation": gen + 1,
                    "horizon": horizon,
                    "releases": [
                        {
                            "seed": c["seed"],
                            "domain": c["domain"],
                            "group": c["group"],
                            "moving": c["moving"],
                            "profile": c["options"].get("profile"),
                            "retained": c["options"]["empty_pitch_retained"],
                        }
                        for c in batch
                    ],
                    "candidates": candidates.tolist(),
                    "seconds": times.tolist(),
                    "elite": rank[:4].tolist(),
                }
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                print(seed, gen + 1, float(np.mean(terms, axis=0)[rank[0]]), flush=True)
        write(
            out / "policy.json",
            {
                "kind": "retention-feedback-v1",
                "seed": seed,
                "generation": 8,
                "parameters": center.tolist(),
                "parameter_names": list(NAMES),
                "empty_wrist_directions": [0, -1],
            },
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    train(args.seed, args.out)
