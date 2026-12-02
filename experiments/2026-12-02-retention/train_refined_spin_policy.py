"""Train on a timing-qualified fitted contact and freeze before comparing other plausible surfaces."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_printed_feedback import releases, select, spec
from train_projected_roll import generic

from sim import eval_retention as ev


def main(out, workers):
    data = json.loads((out / "launch.json").read_bytes())
    fitted = json.loads((out / "breakaway-fit.json").read_bytes())
    base = json.loads(EDGE.read_bytes())
    first = json.loads((out / "printed-policy.json").read_bytes())
    m = fitted["accepted"][0]
    models = {m: fitted["models"][m], "1318/2/1": data["models"]["1318/2/1"]}
    tr = releases(data, models, 794177, 8)
    pop = [("base", base), ("first", first)]
    rng = np.random.default_rng(841291)
    for j in range(42):
        gate = list(base["pulse_gate"])
        gate[0] = float(rng.choice([4, 8, 12, 16, 22, 28]))
        gate[1] = float(rng.uniform(0.19, 0.52))
        gate[2] = float(rng.uniform(4, 14))
        offset = int(rng.choice([-15, -11, -8, -4, 0, 6, 12, 17]))
        duration = int(rng.choice([3, 6, 9, 12, 16]))
        cfg = dict(first, pulse_gate=gate, roll_during_pulse=[offset, duration])
        if j % 2:
            cfg.pop("return_brake")
        else:
            cfg["return_brake"] = [
                int(rng.choice([6, 12, 20])),
                float(rng.uniform(0.1, 0.45)),
                int(rng.choice([4, 12, 18])),
                int(rng.choice([-16, -8, 8, 16])),
                int(rng.choice([2314, 2324, 2336, 2350])),
            ]
        pop.append((f"joint-{j}", cfg))
    hard = [
        c
        for c in ev.cases("dev6", 36, 8, True, release_seed=762529)
        if c["moving"] and c["group"] == "combined"
    ]
    broad = generic(hard, pop, workers)
    write_rows(out / "joint-hard-train.jsonl.gz", broad)
    results = []
    for j in range(0, len(pop), 8):
        results.extend(paired(tr, pop[j : j + 8], 8, workers))
    write_rows(out / "joint-archive-train.jsonl.gz", results)
    cells = [(b, m) for m, b in itertools.product(models, ("cpu", "gpu"))]
    selected, scores = select(pop, results, broad, cells)
    cfg = dict(pop)[selected]
    save(out / "joint-policy.json", cfg)
    save(
        out / "joint-selection.json",
        {
            "seed": 841291,
            "training": spec(tr),
            "hard_seed": 762529,
            "population": dict(pop),
            "scores": scores,
            "selected": selected,
        },
    )
    # Freeze the rule, then use previously untrained moving surfaces and newly drawn camera states.
    valmodels = {"1317/0/0": data["models"]["1317/0/0"]}
    new = json.loads((out / "refinement.json").read_bytes())
    if new["accepted"]:
        name = new["accepted"][0]
        valmodels[name] = new["models"][name]
    other = next(i for i in fitted["accepted"] if i.split("_")[0] != m.split("_")[0])
    valmodels[other] = fitted["models"][other]
    draws = releases(data, valmodels, 710569, 12)
    pol = [("ordinary", dict(base, enabled=False)), ("base", base), ("joint", cfg)]
    save(out / "joint-holdout.json", spec(draws))
    result = paired(draws, pol, 300, workers)
    write_rows(out / "joint-long.jsonl.gz", result)
    gate = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if c["moving"] and c["group"] == "combined"
    ]
    write_rows(out / "joint-gate.jsonl.gz", generic(gate, [("joint", cfg)], workers))
    print(selected, scores[selected], scores["base"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    main(a.out, a.workers)
