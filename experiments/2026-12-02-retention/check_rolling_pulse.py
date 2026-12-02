"""Recheck the frozen waveform gates with post-release motion frames, including 300 s retention."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_rolling_paths import LIFTED, PREVIOUS
from recorded_takeover import init_worker
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_rolling_feedback import SEEDS, simulate, variant

from sim import eval_retention as ev


def main(out, workers):
    with gzip.open(out / "refined/sweep.json.gz") as f:
        rows = json.load(f)["candidates"]
    models = {
        r["id"]: r["physics"]
        for r in rows
        if r.get("fixed_pass") and all(r["fixed_pass"].values())
    }
    selection = json.loads((out / f"selection-{SEEDS[0]}.json").read_bytes())
    reserved = selection["reserved_physics"]
    states = json.loads((PREVIOUS / "takeover-states.json").read_bytes())
    (anchor,) = [c for c in states if c["name"] == LIFTED]
    ranks = {}
    configs = []
    for seed in SEEDS:
        selected = json.loads((out / f"selection-{seed}.json").read_bytes())
        ranks[str(seed)] = selected["scores"][selected["selected"]]
        cfg = dict(
            json.loads((out / f"pulse-{seed}.json").read_bytes()),
            require_motion_frames=True,
        )
        configs.append((str(seed), cfg))
        save(out / f"guarded-{seed}.json", cfg)
    primary = min(ranks, key=ranks.get)
    cfg = dict(configs)[primary]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        tasks = (
            (c, p, m, spin, d, label, v, 60.0)
            for c in states
            for m, p in models.items()
            if c["name"] == LIFTED or m in reserved
            for spin, d in itertools.product((0.0, 1.0), (0, 1, 2))
            for label, v in configs
        )
        write_rows(
            out / "guarded-takeover.jsonl.gz",
            list(pool.map(simulate, tasks, chunksize=2)),
        )
        rng = np.random.default_rng(408173)
        release = []
        for j in range(12):
            a = variant(anchor, rng)
            for m in reserved:
                release.append((j, a, m, rng.uniform(), int(rng.integers(3))))
        actors = [("hold-register", None), ("parent", None), (primary, cfg)]
        tasks = [
            (a, models[m], m, s, d, label, v, 300.0)
            for j, a, m, s, d in release
            for label, v in actors
        ]
        results = list(pool.map(simulate, tasks))
        for r, (j, a, m, s, d) in zip(
            results, (case for case in release for _ in actors), strict=True
        ):
            r.update(
                draw=j,
                window=a["window"],
                velocity=a["velocity"],
                camera_seed=a["camera_seed"],
            )
        write_rows(out / "long.jsonl.gz", results)
    controllers = [(str(s), out / f"guarded-{s}.json") for s in SEEDS]
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=(controllers, True)
    ) as pool:
        tasks = ((c, l) for c in ev.cases("dev6", 72, 60, True) for l, _ in controllers)
        write_rows(
            out / "guarded-dev.jsonl.gz", list(pool.map(ev.run_one, tasks, chunksize=3))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    main(args.out, args.workers)
