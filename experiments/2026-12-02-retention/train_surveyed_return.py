"""Learn when to give loaded wrist feedback control of each pretilted axis."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs, jobs


def population(base):
    bank = {"active": base}
    for axes in product(("free", "hold", "return"), repeat=2):
        if axes == ("free", "free"):
            continue
        params = product((-10, 0, 10), (0.1, 0.35)) if "return" in axes else [(0, 0.1)]
        for threshold, lead in params:
            key = f"{axes[0]}-{axes[1]}-{threshold}-{lead}"
            bank[key] = dict(
                base,
                prepared_return_gate={
                    "axes": list(axes),
                    "threshold_mm": threshold,
                    "lead_s": lead,
                },
            )
    return bank


def perturb(c, seed):
    rng = np.random.default_rng(seed + c["seed"])
    opt = c["options"]
    return dict(
        c,
        seed=c["seed"] + seed,
        options=dict(
            opt,
            start_mm=(np.array(opt["start_mm"]) + rng.uniform(-1, 1, 2)).tolist(),
            velocity_mm_s=(
                np.array(opt["velocity_mm_s"]) * rng.uniform(0.9, 1.1, 2)
            ).tolist(),
        ),
    )


def score(rows, k):
    group = [r for r in rows if r["policy"] == k]
    if any(not r["admitted"] or r["latched_low"] for r in group):
        return -1
    times = np.array([r["time_s"] for r in group])
    return float(times.mean() + np.quantile(times, 0.25))


def main(out, workers):
    base, motors, scenes = inputs(out)
    bank = population(base)
    plans = read(out / "lift-selection.json")
    chosen = {}
    held = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(bank,)) as pool:
        for tr in (1, 2):
            recipe = {"lift": plans[str(tr)]["options"]}
            short = jobs(
                [perturb(c, 7919) for c in scenes(tr, tr, 12)], recipe, motors, bank
            )
            rr = list(pool.map(evaluate, short, chunksize=2))
            write_rows(out / f"return-train-{tr}.jsonl.gz", rr)
            scores = {k: score(rr, k) for k in bank}
            finalists = list(
                dict.fromkeys(
                    ["active", *sorted(bank, key=scores.get, reverse=True)[:5]]
                )
            )
            test = jobs(
                [perturb(c, 36761) for c in scenes(tr, tr, 20)],
                recipe,
                motors,
                finalists,
            )
            vr = list(pool.map(evaluate, test, chunksize=2))
            write_rows(out / f"return-select-{tr}.jsonl.gz", vr)
            vs = {k: score(vr, k) for k in finalists}
            best = max(finalists, key=lambda k: min(vs[k] / 20, scores[k] / 12))
            chosen[tr] = {
                "selected": best,
                "policy": bank[best],
                "train": scores,
                "validation": vs,
            }
            held.extend(
                jobs(
                    scenes(tr, 3 - tr, 60),
                    recipe,
                    motors,
                    list(dict.fromkeys(["active", "fixed", best])),
                )
            )
        checked = list(pool.map(evaluate, held, chunksize=2))
    save(out / "return-selection.json", chosen)
    write_rows(out / "return-held-cpu.jsonl.gz", checked)
    write_rows(
        out / "return-held-paired.jsonl.gz",
        gpu_checks(
            held, checked, base, batch_size=32, actor_configs=dict(bank, fixed=base)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    main(a.out, a.workers)
