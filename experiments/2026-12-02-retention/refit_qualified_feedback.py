"""Choose feedback strength against the models passing the static- and moving-ball checks."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from current_motion_fit import TRAIN
from settled_roll_study import write_rows
from train_camera_feedback import PARENT, save
from train_frame_feedback import SEEDS, current_cases, initialize, simulate

from sim import eval_retention as ev

SEED = 721582


def main(out, workers):
    base = json.loads(PARENT.read_bytes())
    test = json.loads((out / "fit.json").read_bytes())["validation"]
    count = len(json.loads((out / "qualified.json").read_bytes())["ensemble"])
    selected = []
    occupied = set()
    for seed in SEEDS:
        with gzip.open(out / f"train-{seed}.json.gz") as f:
            occupied.update(c["seed"] for c in json.load(f)["cases"])
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for i, prior_seed in enumerate(SEEDS):
            seed = SEED + 29 * i
            learned = json.loads((out / f"forecast-{prior_seed}.json").read_bytes())
            measured = list(current_cases(out, TRAIN, seed, 10, 2, qualified=True))
            hard = [
                c
                for c in ev.cases("dev6", 36, 10, True, release_seed=seed + 7)
                if c["group"] == "combined" and c["moving"]
            ]
            batch = measured + hard
            ids = {c["seed"] for c in batch}
            if occupied.intersection(ids):
                raise ValueError("reused training release")
            occupied.update(ids)
            configs = []
            for f in (0.0, 1 / 3, 2 / 3, 1.0):
                pars = (1 - f) * np.array(base["parameters"]) + f * np.array(
                    learned["parameters"]
                )
                beta, lead, radius = learned["forecast_control"]
                configs.append(
                    dict(
                        learned,
                        parameters=pars.tolist(),
                        forecast_control=[f * beta, lead, radius],
                    )
                )
            rows = list(
                pool.map(
                    simulate,
                    ((c, str(i), cfg) for i, cfg in enumerate(configs) for c in batch),
                    chunksize=3,
                )
            )
            times = np.array([r["time_s"] for r in rows]).reshape(
                len(configs), len(batch)
            )
            # Select by the least favorable compatible contact/shape model on moving
            # real-derived starts, balanced equally with the broad hard-moving scenarios.
            values = np.stack(
                [
                    times[
                        :,
                        [
                            j
                            for j, c in enumerate(measured)
                            if c["moving"] and c["family"] == k
                        ],
                    ].mean(1)
                    for k in range(count)
                ]
            )
            scores = (values.min(0) + times[:, len(measured) :].mean(1)) / 2
            idx = int(scores.argmax())
            cfg = configs[idx]
            selected.append((str(prior_seed), cfg))
            save(out / f"qualified-forecast-{prior_seed}.json", cfg)
            result = {
                "seed": seed,
                "cases": batch,
                "configs": configs,
                "seconds": times.tolist(),
                "score": scores.tolist(),
                "selected": idx,
            }
            (out / f"qualified-train-{prior_seed}.json.gz").write_bytes(
                gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
            )
            print("qualified", seed, idx, scores.tolist(), flush=True)
        current = list(current_cases(out, test, SEED + 234, 60, 3, qualified=True))
        gate = [
            c
            for c in ev.cases("dev6", 72, 60, True)
            if c["group"] == "combined" and c["moving"]
        ]
        for name, batch, policies in (
            ("qualified-gate", gate, selected),
            (
                "qualified-current",
                current,
                [("fixed", None), ("rule", None), ("parent", None), *selected],
            ),
        ):
            keys = {c["seed"] for c in batch}
            if occupied.intersection(keys):
                raise ValueError("evaluation overlaps training")
            occupied.update(keys)
            rows = list(
                pool.map(
                    simulate,
                    ((c, label, cfg) for c in batch for label, cfg in policies),
                    chunksize=2,
                )
            )
            write_rows(out / f"{name}.jsonl.gz", rows)
            print(name, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    main(args.out, args.workers)
