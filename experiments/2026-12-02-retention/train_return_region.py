"""Learn a contiguous first-look wrist-response region with different targets on either side of a position cut."""

import argparse
import itertools
from functools import partial
from pathlib import Path

import numpy as np
from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_entry_stroke import config, inputs, times
from train_printed_feedback import spec
from train_projected_roll import generic
from train_recorded_tail import cases, init, read, surfaces

from sim import eval_retention as ev


def train(out, workers):
    old = read(out / "stroke-fit.json")
    base = read(MOVING / "joint-policy.json")
    labels = old["shortlist"]
    opts = old["candidates"]
    pol = [(k, config(base, 16, opts[k], opts[k])) for k in labels]
    allx = []
    alllead = []
    allgain = []
    cohorts = []
    saved = []
    for seed in (912971, 531577):
        cc = cases(["opt-6-43", "opt-6-69", "1801"], seed, [0, 2, 3, 5, 0, 3], None)
        rs = []
        for i in range(0, len(cc), 12):
            rs += paired(cc[i : i + 12], pol, 16, workers)
        tt = times(rs, cc, labels, True)
        allx.extend(inputs(cc))
        alllead.extend([c["goal"][0] - c["motor"][0] for c, _, _, _, _ in cc])
        allgain.extend(tt - tt[:, :1])
        cohorts.extend([(seed, c["name"], m) for c, _, m, _, _ in cc])
        saved.extend(dict(r, seed=seed) for r in rs)
    write_rows(out / "region-train.jsonl.gz", saved)
    x = np.asarray(allx)
    lead = np.asarray(alllead)
    gain = np.asarray(allgain)
    # Finite physical bins, shared across both real recordings and both solvers.
    best = (0.0, None, None)
    masks = [
        np.array([c[0] == s for c in cohorts]) for s in sorted({c[0] for c in cohorts})
    ]
    for lo, hi, ming, maxg, split in itertools.product(
        (0, 7, 14), (17, 26, 40), (3, 6), (8, 12), (10, 17, 24)
    ):
        eligible = (x >= lo) & (x <= hi) & (lead >= ming) & (lead <= maxg)
        left = eligible & (x < split)
        right = eligible & (x >= split)
        if not eligible.any():
            continue
        # Require support in at least two visibly different positions per non-default branch.
        il = range(len(labels)) if len(np.unique(x[left])) >= 2 else [0]
        ir = range(len(labels)) if len(np.unique(x[right])) >= 2 else [0]
        totals = []
        for mask in masks:
            a = gain[left & mask].sum(axis=0) / sum(mask)
            b = gain[right & mask].sum(axis=0) / sum(mask)
            totals.append(a[:, None, :] + b[None, :, :])
        totals = np.stack(totals)
        scores = totals.mean(axis=(0, 3)) + 0.7 * totals.min(axis=(0, 3))
        for i, j in itertools.product(il, ir):
            if scores[i, j] > best[0]:
                best = (
                    float(scores[i, j]),
                    [lo, hi, ming, maxg, split, labels[i], labels[j]],
                    totals[:, i, j, :].tolist(),
                )
    if best[1] is None:
        candidate = base
    else:
        lo, hi, ming, maxg, split, l, r = best[1]
        candidate = config(base, split, opts[l], opts[r])
        candidate["return_first_strokes"].update(
            min_lead_counts=ming, max_lead_counts=maxg, projected_range_mm=[lo, hi]
        )
    save(out / "region-policy.json", candidate)
    save(
        out / "region-fit.json",
        {"seeds": [912971, 531577], "choice": best, "labels": labels},
    )
    print("selected", best, flush=True)


def check(out, workers):
    old = read(MOVING / "joint-policy.json")
    policy = read(out / "region-policy.json")
    coef, patch = surfaces(out)
    pol = [("joint", old), ("region", policy)]
    for domain, models, seed, spot, geo, limit in [
        ("original", ["opt-4-84", "opt-5-9", "1833"], 314171, None, None, 300),
        ("surface", ["opt-4-84", "1833"], 813649, patch, coef, 60),
    ]:
        cc = cases(models, seed, [0, 1, 2, 3, 4, 5, 1, 4], spot)
        kw = {"initialize": partial(init, geo)} if geo is not None else {}
        save(out / f"region-{domain}-inputs.json", {"seed": seed, "cases": spec(cc)})
        write_rows(
            out / f"region-{domain}.jsonl.gz", paired(cc, pol, limit, workers, **kw)
        )
    for label, settings in (("dev6", {}), ("fresh", {"release_seed": 321671})):
        hard = [
            c
            for c in ev.cases("dev6", 72, 60, True, **settings)
            if c["moving"] and c["group"] == "combined"
        ]
        write_rows(out / f"region-{label}.jsonl.gz", generic(hard, pol, workers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (check if a.check else train)(a.out, a.workers)
