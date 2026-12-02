"""Refit rolling resistance on the CPU time-qualified tip surface; check the same parameters on both solvers."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as replay
import check_return_corridors as prev
import fit_tip_exit as tip
import numpy as np
from check_excursion_lobe import LIFTED, archive_rows
from fit_rest_return import EARLY, MOVING, PRIOR, metrics, prepare
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import read


def init(out, prior):
    global CORE
    tip.init(out, prior)
    fit = read(out / "late-fit.json")
    # CPU score was frozen before the contact search. This surface reproduces the
    # turn toward the tip and EARLY exit on CPU, and STEP parking on both engines.
    core_id = int(np.argmin(fit["cpu_scores"]))
    CORE = tip.environment(fit["params"][core_id])
    return core_id


def physics(params):
    x, y, radius, patch_roll, roll = params
    core = CORE.copy()
    core[1] *= roll
    return core, [x, y, radius, 1.0, patch_roll]


def jobs(params):
    core, patch = physics(params)
    return [(c, core, 0, 0, dict(r, slip_patch=patch)) for c, r in prev.TRACK.values()]


def score(result, job):
    c, _, _, _, ref = job
    s = metrics(result, ref)
    if c["name"] == EARLY:
        lo, hi = ref["bounds"]
        miss = (
            max(0, lo - result["duration"], result["duration"] - hi)
            if result["fell"]
            else 2.0
        )
    else:
        miss = max(0, ref["horizon"] - result["duration"]) + int(result["fell"])
    return {
        "name": c["name"],
        "fell": result["fell"],
        "duration": result["duration"],
        "segments": s,
        "miss": miss,
    }


def cpu(params):
    return [score(replay.cpu(j, prepare), j) for j in jobs(params)]


def rank(cells):
    errs = [v["segments"]["late"] for v in cells]
    misses = [v["miss"] for v in cells]
    return (sum(m > 0 for m in misses), max(misses), max(errs) + np.mean(errs))


def main(out, prior, workers, refine=False):
    core_id = init(out, prior)
    p = prev.PATCH
    base = np.array([p[0], p[1], p[2], p[4], 1.0])
    low = [65, 2, 5, 0.65, 0.74]
    high = [94, 32, 23, 3.8, 1.26]
    rng = np.random.default_rng(613271)
    variants = np.vstack(
        [
            base,
            np.clip(
                base + rng.normal(size=(255, 5)) * [3, 4, 3, 0.35, 0.06], low, high
            ),
            rng.uniform(low, high, (256, 5)),
        ]
    )
    prefix = "contact"
    if refine:
        prefix = "refined-contact"
        fit = read(out / "contact-fit.json")
        with gzip.open(out / "contact-paired.jsonl.gz", "rt") as stream:
            previous = list(map(json.loads, stream))
        centres = sorted(
            fit["paired_ids"],
            key=lambda i: rank(
                [r[e] for r in previous if r["id"] == i for e in ("cpu", "gpu")]
            ),
        )[:4]
        pop = [fit["params"][fit["selected"]]]
        for j, i in enumerate(centres):
            for spread in (0.12, 0.45, 1.0):
                n = 80 if j == 0 else 32
                pop.extend(
                    np.clip(
                        fit["params"][i]
                        + spread
                        * rng.normal(size=(n, 5))
                        * [1.7, 2.2, 1.3, 0.16, 0.026],
                        low,
                        high,
                    )
                )
        variants = np.asarray(pop)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(out, prior)) as pool:
        cp = list(pool.map(cpu, variants, chunksize=4))
    order = sorted(range(len(cp)), key=lambda i: rank(cp[i]))
    ids = list(dict.fromkeys([0, *order[:80], *order[80::8]]))
    paired = []
    for start in range(0, len(ids), 12):
        block = ids[start : start + 12]
        batch = [j for i in block for j in jobs(variants[i])]
        gp = replay.gpu(batch, prepare)
        for i in range(len(batch)):
            k = block[i // 2]
            paired.append({"id": k, "cpu": cp[k][i % 2], "gpu": score(gp[i], batch[i])})

    def objective(i):
        return rank([r[k] for r in paired if r["id"] == i for k in ("cpu", "gpu")])

    best = min(ids, key=objective)
    detailed = []
    checked = list(
        dict.fromkeys([0, *(sorted(ids, key=objective)[:6] if refine else [best])])
    )
    for i in checked:
        js = jobs(variants[i])
        for j, b in zip(js, replay.gpu(js, prepare), strict=True):
            a = replay.cpu(j, prepare)
            for v in (a, b):
                v["segments"] = metrics(v, j[-1])
            detailed.append({"id": i, "name": j[0]["name"], "cpu": a, "gpu": b})
    if refine:
        # Keep both GPU batch sizes in the final event and trajectory ranking.
        def repeat_score(i):
            js = jobs(variants[i])
            independent = [
                score(r[e], j)
                for r, j in zip((r for r in detailed if r["id"] == i), js, strict=True)
                for e in ("cpu", "gpu")
            ]
            return max(rank(independent), objective(i))

        best = min(checked, key=repeat_score)
    core, patch = physics(variants[best])
    rec = read(PRIOR / "observed-grade-records.json")
    spin = read(MOVING.parent / "rest-roll6/ink-audit.json")[LIFTED][
        "all_pairs_omega_local"
    ]
    gates, archive = archive_rows(
        {n: dict(r, slip_patch=patch) for n, r in rec.items()}, core, spin
    )
    save(
        out / f"{prefix}-fit.json",
        {
            "seed": 613271,
            "late_surface": core_id,
            "params": variants.tolist(),
            "selected": best,
            "paired_ids": ids,
            "archive": gates,
        },
    )
    write_rows(
        out / f"{prefix}-cpu.jsonl.gz",
        [{"id": i, "records": records} for i, records in enumerate(cp)],
    )
    write_rows(out / f"{prefix}-paired.jsonl.gz", paired)
    write_rows(out / f"{prefix}-paths.jsonl.gz", detailed)
    write_rows(out / f"{prefix}-archive.jsonl.gz", archive)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--refine", action="store_true")
    a = p.parse_args()
    main(a.out, a.prior, a.workers, a.refine)
