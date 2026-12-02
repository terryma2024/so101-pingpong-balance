"""Transfer a frozen rightward roll schedule to other recorded handoffs and retain the previous policy for leftward entries."""

import argparse
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np
from fit_rolling_paths import PREVIOUS
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import PRIOR
from train_handoff_travel import group
from train_projected_roll import generic
from train_return_axis import hard, read
from train_rolling_feedback import variant


def main(out, workers, previous=False):
    original = read(out.parent / "wrist-response6/moving-entry-policy.json")
    timed = read(out / "roll-selected.json")
    directed = dict(original, rightward_wrist_response=timed["wrist_response"])
    configs = {"incumbent": original, "selected": timed, "rightward": directed}
    if previous:
        for seed, method in ((837169, "old-early"), (116527, "wrist-late")):
            group(
                out,
                f"previous-{seed}",
                seed,
                [0, 2, 5],
                method,
                480,
                "mixed",
                configs,
                60,
                workers,
            )
        return
    save(out / "rightward-policy.json", directed)
    anchors = read(PREVIOUS / "takeover-states.json")
    with gzip.open(PRIOR / "refined/sweep.json.gz") as f:
        bank = {r["id"]: r["physics"] for r in json.load(f)["candidates"]}
    models = read(PRIOR / "selection-490097.json")["reserved_physics"]
    rng = np.random.default_rng(551429)
    data = []
    sources = []
    for anchor in anchors:
        for model, spin, delay in product(models, (0, 1), (0, 2)):
            c = variant(anchor, rng)
            sources.append((c, bank[model], model, spin, delay))
    # Pair each launch across controllers and use the same source order in both solvers.
    for i in range(0, len(sources), 8):
        rs = paired(sources[i : i + 8], list(configs.items()), 60, workers)
        data.extend(rs)
    save(
        out / "transfer-inputs.json",
        [
            {
                "name": c["name"],
                "radius": c["radius"],
                "window": c["window"],
                "v": c["velocity"],
                "position": c["position"],
                "seed": c["camera_seed"],
                "model": m,
                "spin": s,
                "delay": d,
            }
            for c, _, m, s, d in sources
        ],
    )
    write_rows(out / "transfer-60.jsonl.gz", data)
    group(
        out,
        "direction-long",
        188137,
        [0, 2, 5],
        "wrist-late",
        480,
        "prior-2",
        configs,
        300,
        workers,
    )
    for seed in (859423, None):
        rr = generic(
            hard(seed, 72, 60),
            [("incumbent", original), ("rightward", directed)],
            workers,
        )
        write_rows(out / f"direction-{seed or 'dev'}.jsonl.gz", rr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--previous", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.previous)
