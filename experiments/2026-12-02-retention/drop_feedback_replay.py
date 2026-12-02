"""Compare frozen controllers from the recorded fall using physics selected before intervention."""

import argparse
import itertools
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from recorded_takeover import init_worker, replay
from train_camera_feedback import save
from train_frame_feedback import SEEDS


def main(out, workers):
    trials = json.loads((out / "driven-drop-contact.json").read_bytes())
    states = json.loads((out / "takeover-states.json").read_bytes())
    (anchor,) = [
        s for s in states if s["name"] == "nov30-lifted-pulse-real" and s["radius"] == 3
    ]
    baseline = json.loads((out / "observed-drop.json").read_bytes())
    lo, hi = baseline[0]["observed_remaining_s"]
    cells = defaultdict(lambda: defaultdict(list))
    for r in trials["fixed_checks"]:
        cells[int(r["model"])][r["name"]].append(r)
    scores = []
    pass_counts = defaultdict(int)
    for i in trials["checked_all_five"]:
        losses = {}
        if len(cells[i]) != 5:
            raise ValueError("incomplete fixed-record replay")
        for name, rows in cells[i].items():
            bounds = rows[0]["observed_s"]
            t = float(np.median([r["duration_s"] for r in rows]))
            if len(bounds) == 1:
                assert len(rows) == 1
                miss = 0.0 if rows[0]["held"] else max(1e-12, bounds[0] - t)
                scale = bounds[0]
            else:
                assert len(rows) == 2
                miss = max(0.0, bounds[0] - 0.5 - t, t - bounds[1] - 0.5)
                if any(r["held"] for r in rows) and miss == 0:
                    raise ValueError("horizon too short for censored push")
                scale = 0.5
            losses[name] = miss / scale
            pass_counts[name] += int(miss == 0)
        falls = trials["falls_s"][2 * i : 2 * i + 2]
        middle = float(np.mean(falls))
        scores.append(
            {
                "model": i,
                "misses": sum(x > 0 for x in losses.values()),
                "exact": lo <= middle <= hi,
                "worst": max(losses.values()),
                "total": sum(losses.values()),
                "fall_midpoint_error": abs(middle - (lo + hi) / 2),
                "fixed_normalized_excess": losses,
                "recorded_falls_s": falls,
            }
        )
    scores.sort(
        key=lambda r: (
            r["misses"],
            not r["exact"],
            r["worst"],
            r["total"],
            r["fall_midpoint_error"],
            r["model"],
        )
    )
    if {r["model"] for r in scores if not r["misses"]} != set(trials["passing_all"]):
        raise ValueError("inconsistent physical qualification")
    selected = scores[:2]
    actors = [("encoder-fixed", None), ("hold-register", None), ("parent", None)]
    actors.extend(
        (str(seed), json.loads((out / f"qualified-forecast-{seed}.json").read_bytes()))
        for seed in SEEDS
    )
    tasks = [
        (anchor, trials["parameters"][r["model"]], r["model"], spin, delay, label, cfg)
        for r in selected
        for spin, delay in itertools.product((0.0, 1.0), (0, 1, 2))
        for label, cfg in actors
    ]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        results = list(pool.map(replay, tasks))
        conditioned = list(pool.map(partial(replay, condition_deadband=True), tasks))
    hold = {
        (r["model"], r["spin"], r["delay"]): r
        for r in conditioned
        if r["policy"] == "hold-register"
    }
    for row in conditioned:
        if row["policy"] == "encoder-fixed":
            paired = hold[row["model"], row["spin"], row["delay"]]
            if (
                paired["time_s"] != row["time_s"]
                or paired["last_encoder"] != anchor["motor"]
            ):
                raise ValueError(
                    "conditioned held register did not reproduce fixed encoders"
                )
    save(
        out / "drop-feedback.json",
        {
            "fixed_pass_counts": pass_counts,
            "ranked": scores,
            "selected": [r["model"] for r in selected],
            "interventions": results,
            "conditioned_interventions": conditioned,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    main(args.out, args.workers)
