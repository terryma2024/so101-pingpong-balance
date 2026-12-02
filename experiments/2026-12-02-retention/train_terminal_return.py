"""Select a bounded first wrist stroke on the dual-solver event-qualified surface, then test unseen handoffs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from check_return_momentum import active_init, handoff_cases
from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired, simulate
from train_entry_stroke import config
from train_printed_feedback import spec
from train_projected_roll import generic
from train_return_axis import hard, read, setup_cases


def sample(out, prior, seed, stages):
    _, cases, metadata = handoff_cases(out, prior, seed, stages, "terminal")
    # Balance the two spin sources across stages and both planar-state sources.
    return [
        c
        for c, m in zip(cases, metadata, strict=True)
        if m["spin_source"]
        == ("cpu", "gpu")[(stages.index(m["stage"]) + int(m["mode"] == "camera")) % 2]
    ]


def scores(rows, cases, policies, dual):
    labels = [k for k, _ in policies]
    cells = sorted({(c[0]["name"], c[2].split("/")[0]) for c in cases})
    out = {}
    for k, label in enumerate(labels):
        values = []
        for e in ("cpu", "gpu") if dual else ("cpu",):
            for name, mode in cells:
                delta = []
                for i, c in enumerate(cases):
                    if c[0]["name"] != name or c[2].split("/")[0] != mode:
                        continue
                    r, base = rows[i * len(labels) + k], rows[i * len(labels)]
                    if dual:
                        r, base = r[e], base[e]
                    delta.append(r["time_s"] - base["time_s"])
                values.append(np.mean(delta))
        out[label] = float(np.mean(values) + 0.5 * min(values))
    return out


def main(out, prior, workers):
    settled = read(out / "settled-axis-policy.json")
    joint = read(MOVING / "joint-policy.json")
    library = read(prior / "stroke-fit.json")
    rng = np.random.default_rng(774691)
    ids = list(
        dict.fromkeys(
            [*library["shortlist"][1:], *map(str, rng.choice(80, 15, replace=False))]
        )
    )
    opts = [("settled", settled)]
    for i in ids:
        stroke = library["candidates"][i]
        for split in (12, 21):
            opts.append((f"{i}/{split}", config(settled, split, None, stroke)))
    tr = sample(out, prior, 861637, [1, 3, 4])
    initializer = partial(active_init, out, prior, "terminal")
    with ProcessPoolExecutor(workers, initializer=initializer) as pool:
        cpu = list(
            pool.map(
                simulate, [(*c, k, p, 9) for c in tr for k, p in opts], chunksize=4
            )
        )
    write_rows(out / "terminal-policy-train.jsonl.gz", cpu)
    order = scores(cpu, tr, opts, False)
    # Preserve more than one short-stroke regime when checking the other engine.
    names = list(
        dict.fromkeys(
            [
                "settled",
                *sorted(order, key=order.get, reverse=True)[:6],
                *sorted(order, key=order.get, reverse=True)[6::9],
            ]
        )
    )
    choices = [(k, dict(opts)[k]) for k in names]
    results = paired(tr, choices, 12, workers, initialize=initializer)
    write_rows(out / "terminal-policy-paired.jsonl.gz", results)
    score = scores(results, tr, choices, True)
    winner = max(names, key=score.get)
    selected = dict(choices)[winner]
    save(out / "terminal-policy.json", selected)
    save(
        out / "terminal-policy-fit.json",
        {
            "selection_seed": 774691,
            "train_seed": 861637,
            "training_cases": spec(tr),
            "candidates": [k for k, _ in opts],
            "cpu_scores": order,
            "dual_scores": score,
            "selected": winner,
        },
    )
    held = sample(out, prior, 937177, [0, 2, 5])
    save(out / "terminal-policy-held.json", {"seed": 937177, "cases": spec(held)})
    write_rows(
        out / "terminal-policy-dev.jsonl.gz",
        generic(hard(None, 72, 60), [("joint", joint), ("trained", selected)], workers),
    )
    write_rows(
        out / "terminal-policy-300.jsonl.gz",
        paired(
            held,
            [("fixed", None), ("joint", joint), ("trained", selected)],
            300,
            workers,
            initialize=initializer,
        ),
    )


def transfer(out, prior, workers):
    joint = read(MOVING / "joint-policy.json")
    new = read(out / "terminal-policy.json")
    policies = [("joint", joint), ("trained", new)]
    legacy, initialize = setup_cases(
        prior, "legacy", 677149, [0, 1, 2, 3, 4, 5, 1, 4], ["opt-4-84", "opt-5-9"]
    )
    write_rows(
        out / "terminal-policy-legacy.jsonl.gz",
        paired(legacy, policies, 60, workers, initialize=initialize),
    )
    for seed in (799433, 242293):
        write_rows(
            out / f"terminal-policy-{seed}.jsonl.gz",
            generic(hard(seed, 72, 60), policies, workers),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--transfer", action="store_true")
    a = p.parse_args()
    (transfer if a.transfer else main)(a.out, a.prior, a.workers)
