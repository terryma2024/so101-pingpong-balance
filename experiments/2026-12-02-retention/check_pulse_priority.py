"""Test a first-view routing rule for a mechanically reachable guarded pulse on independent replay disturbances."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from fit_rolling_paths import PREVIOUS
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE, PRIOR
from train_handoff_travel import group
from train_return_axis import read
from train_rolling_feedback import variant

from sim import eval_retention as ev


def main(out, workers, development, long, label):
    directed = read(out / "rightward-policy.json")
    routed = dict(directed, prefer_ready_pulse=True)
    policy_path = out / "pulse-ready-policy.json"
    if development:
        # Exercise the checkpoint loader through the standard evaluation entry point.
        pol = [(label, out / f"{label}-policy.json")]
        cases = list(ev.cases("dev6", 72, 60, True))
        with ProcessPoolExecutor(
            workers, initializer=ev.init_worker, initargs=(pol, True)
        ) as pool:
            rs = list(pool.map(ev.run_one, [(c, label) for c in cases], chunksize=3))
        write_rows(out / f"{label}-dev.jsonl.gz", rs)
        return
    if not long:
        save(policy_path, routed)
    sources = read(PREVIOUS / "takeover-states.json")
    with gzip.open(PRIOR / "refined/sweep.json.gz") as f:
        bank = {r["id"]: r["physics"] for r in json.load(f)["candidates"]}
    models = read(PRIOR / "selection-490097.json")["reserved_physics"]
    configs = {
        "fixed": None,
        "rightward": directed,
        "original-pulse": read(EDGE),
        "pulse-ready": routed,
    }
    rng = np.random.default_rng(530713)
    rows = []
    inputs = []
    for c in sources:
        cases = []
        for model, spin, delay in product(models, (0, 1), (0, 2)):
            anchor = variant(c, rng)
            cases.append((anchor, bank[model], model, spin, delay))
            inputs.append(
                {
                    "source": c["name"],
                    "radius": c["radius"],
                    "model": model,
                    "window": anchor["window"],
                    "position": anchor["position"],
                    "velocity": anchor["velocity"],
                    "seed": anchor["camera_seed"],
                    "spin": spin,
                    "delay": delay,
                }
            )
        if long:
            if c["name"] == "nov30-lifted-pulse-real":
                rows = paired(cases, list(configs.items()), 300, workers)
                write_rows(out / "priority-lifted-300.jsonl.gz", rows)
                return
        else:
            rows.extend(paired(cases, list(configs.items()), 60, workers))
    if long:
        raise ValueError("missing loaded-pulse archive")
    save(out / "priority-transfer-inputs.json", inputs)
    write_rows(out / "priority-transfer-60.jsonl.gz", rows)
    group(
        out,
        "priority-right",
        849713,
        [0, 2, 5],
        "wrist-late",
        480,
        "fitted",
        {"rightward": directed, "pulse-ready": routed},
        60,
        workers,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--long", action="store_true")
    p.add_argument(
        "--development-policy",
        choices=["pulse-ready", "entry-brake"],
        default="pulse-ready",
    )
    a = p.parse_args()
    main(a.out, a.workers, a.development, a.long, a.development_policy)
