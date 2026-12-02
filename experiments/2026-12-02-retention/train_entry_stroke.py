"""Train immediate bounded wrist strokes against both recorded returns; select by projected observed position."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_rest_return import EARLY, MOVING, PRIOR, STEP
from recorded_takeover import init_worker, prepare_takeover
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired, simulate
from train_moving_return import draws
from train_printed_feedback import spec
from train_projected_roll import generic

from sim import eval_retention as ev


def read(p):
    return json.loads(p.read_bytes())


def make_cases(ids, seed, stages):
    old = read(PRIOR / "observed-grade-fit.json")["models"]
    new = read(MOVING.parent / "rest-roll6/excursion-fit.json")["models"]
    bank = old | new
    cases = []
    for c, _, _, s, d in draws(MOVING, ["opt-6-43"], [EARLY, STEP], seed, stages):
        for k in ids:
            p = bank[k].copy()
            p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
            cases.append((c, p, k, s, d))
    return cases


def inputs(cases):
    init_worker()
    pred = []
    for c, p, k, s, d in cases:
        _, _, obs, _ = prepare_takeover(
            (c, p, k, s, d, "fixed", None), condition_deadband=True, horizon=12
        )
        pred.append(float(obs[0] * 40 + obs[8] * obs[2] * 80))
    return np.array(pred)


def config(base, split, left, right):
    if left is None and right is None:
        return base
    return dict(
        base, return_first_strokes={"split_mm": split, "strokes": [left, right]}
    )


def score(delta):
    # Keep both recordings and solvers represented, including short falls in each cell.
    return float(np.mean(delta) + 0.65 * np.min(delta))


def losses(times, cases):
    groups = sorted({(c[0]["name"], c[2]) for c in cases})
    return np.array(
        [
            np.mean(
                times[[i for i, c in enumerate(cases) if (c[0]["name"], c[2]) == g]],
                axis=0,
            )
            for g in groups
        ]
    )


def times(rows, cases, ids, dual):
    ne = 2 if dual else 1
    a = np.empty((len(cases), len(ids), ne))
    for i, r in enumerate(rows):
        vals = [r["cpu"]["time_s"], r["gpu"]["time_s"]] if dual else [r["time_s"]]
        key = (r["cpu"] if dual else r)["policy"]
        j, k = divmod(i, len(ids))
        assert key == ids[k]
        a[j, k] = vals
    return a


def choose(t, cases, x, labels):
    best = (-float("inf"), 0, "joint", "joint", [])
    baseline = losses(t[:, 0], cases)
    for threshold in (9, 14, 18, 22, 27):
        late = x >= threshold
        if min(sum(late), sum(~late)) < 2:
            continue
        for i, l in enumerate(labels):
            for j, r in enumerate(labels):
                delta = (
                    losses(np.where(late[:, None], t[:, j], t[:, i]), cases) - baseline
                )
                v = score(delta)
                if v > best[0]:
                    best = (v, threshold, l, r, delta.tolist())
    return best


def train(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    base = read(MOVING / "joint-policy.json")
    rng = np.random.default_rng(811439)
    opts = {"joint": None}
    for i in range(80):
        params = [
            0.1,
            0.1,
            0.05,
            int(rng.choice([3, 5, 8, 12, 18])),
            int(rng.choice([-24, -12, -3, 6, 16, 28])),
            int(rng.choice([2314, 2324, 2338, 2354])),
            int(rng.choice([4, 7, 12, 20])),
            int(rng.choice([-24, -9, 0, 14, 28])),
            int(rng.choice([2314, 2328, 2344, 2354])),
        ]
        opts[str(i)] = params
    configs = {k: config(base, 16, p, p) for k, p in opts.items()}
    tr = make_cases(["opt-6-43", "1801"], 598461, [0, 1, 2, 3, 4, 5])
    x = inputs(tr)
    ids = list(opts)
    tasks = [(*c, k, configs[k], 12) for c in tr for k in ids]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        cpu = list(pool.map(simulate, tasks, chunksize=3))
    write_rows(out / "stroke-cpu.jsonl.gz", cpu)
    t = times(cpu, tr, ids, False)
    best = choose(t, tr, x, ids)
    shortlist = ["joint", best[2], best[3]]
    for m in (np.ones(len(tr), bool), x <= 15, x > 15):
        delta = t[m, :, 0] - t[m, :1, 0]
        shortlist.extend(ids[i] for i in np.argsort(-np.mean(delta, axis=0))[:4])
    shortlist = list(dict.fromkeys(shortlist))
    # Another draw prevents choosing register targets just from the first spin and motor-delay assignment.
    val = make_cases(["opt-6-43", "1801", "opt-6-69"], 928721, [0, 1, 2, 3, 4, 5, 0, 3])
    rows = []
    pol = [(k, configs[k]) for k in shortlist]
    for j in range(0, len(val), 12):
        rows += paired(val[j : j + 12], pol, 18, workers)
    write_rows(out / "stroke-paired.jsonl.gz", rows)
    t = times(rows, val, shortlist, True)
    s, th, l, r, delta = choose(t, val, inputs(val), shortlist)
    chosen = config(base, th, opts[l], opts[r])
    save(out / "entry-policy.json", chosen)
    save(
        out / "stroke-fit.json",
        {
            "train_seed": 598461,
            "validation_seed": 928721,
            "draw_seed": 811439,
            "candidates": opts,
            "shortlist": shortlist,
            "train_models": ["opt-6-43", "1801"],
            "validation_models": ["opt-6-43", "1801", "opt-6-69"],
            "cpu_selection": best,
            "chosen": [th, l, r],
            "score": s,
            "cell_improvements": delta,
        },
    )
    print("chosen", th, l, r, s, flush=True)


def check(out, workers):
    base = read(MOVING / "joint-policy.json")
    chosen = read(out / "entry-policy.json")
    ids = ["opt-5-9", "opt-4-84", "1833"]
    cases = make_cases(ids, 881621, [0, 1, 2, 3, 4, 5, 1, 4])
    save(
        out / "stroke-held.json", {"models": ids, "seed": 881621, "cases": spec(cases)}
    )
    rows = paired(
        cases, [("fixed", None), ("joint", base), ("entry", chosen)], 300, workers
    )
    write_rows(out / "stroke-300.jsonl.gz", rows)
    for name, settings in (("dev6", {}), ("fresh", {"release_seed": 249371})):
        hard = [
            c
            for c in ev.cases("dev6", 72, 60, True, **settings)
            if c["moving"] and c["group"] == "combined"
        ]
        write_rows(
            out / f"stroke-{name}.jsonl.gz",
            generic(hard, [("joint", base), ("entry", chosen)], workers),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", default=14, type=int)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (check if a.check else train)(a.out, a.workers)
