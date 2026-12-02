"""Train wrist corrections relative to the archived roll that reached a stable point on the right lobe."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_rest_return import DATA, EARLY, MOVING, PRIOR, STEP
from recorded_takeover import init_worker
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired, simulate
from train_moving_return import draws
from train_printed_feedback import spec
from train_projected_roll import generic

from sim import eval_retention as ev


def path():
    rows = json.loads((MOVING / "moving-side.json").read_bytes())[STEP]["rows"]
    t = np.array([r["t"] - 0.04 for r in rows])
    xy = np.array([r["xy"] for r in rows])
    with np.load(DATA / (STEP + ".npz")) as z:
        mt = z["host_s"] - z["action_start_host_s"]
        goal = z["goal"]
    result = []
    for at in (0.28, 0.58, 0.78, 0.98, 1.18, 1.38, 1.58, 1.80):
        use = abs(t - at) < 0.26
        a = np.polyfit(t[use] - at, xy[use], 2)
        result.append([*a[2], *a[1], float(np.interp(at, mt, goal))])
    return result


def cases(bank, ids, seed, stages):
    # Use identical camera, motor and hidden launch states across physical surfaces.
    old = "opt-6-43"
    result = []
    for c, _, _, s, d in draws(MOVING, [old], [EARLY, STEP], seed, stages):
        for k in ids:
            p = bank[k].copy()
            p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
            result.append((c, p, k, s, d))
    return result


def ranking(rows, dual):
    cells = {}
    for row in rows:
        c = row["cpu"] if dual else row
        for b in ("cpu", "gpu") if dual else ("cpu",):
            s = row[b] if dual else row
            cells.setdefault((c["model"], c["name"], b), []).append(s["time_s"])
    return np.array([np.mean(v) for _, v in sorted(cells.items())])


def main(out, workers):
    fit = json.loads((out / "excursion-fit.json").read_bytes())
    old = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    base = json.loads((MOVING / "joint-policy.json").read_bytes())
    bank = old["models"] | {f"fit-{k}": v for k, v in fit["models"].items()}
    ids = ["opt-6-43", "fit-" + fit["selected"]]
    tr = cases(bank, ids, 790097, [0, 2, 4, 0])
    route = path()
    rng = np.random.default_rng(441079)
    pol = {"joint": base}
    for i in range(56):
        gains = [
            rng.choice([7, 16, 25, 38]),
            rng.uniform(0, 0.38),
            rng.uniform(-0.35, 0.75),
            rng.uniform(-1.2, 2.6),
            rng.uniform(-0.55, 1.3),
            rng.integers(-15, 17),
            rng.integers(-38, 2),
        ]
        pol[str(i)] = dict(
            base, recorded_approach={"path": route, "gains": np.array(gains).tolist()}
        )
    tasks = [
        (c, p, m, s, d, k, cfg, 12) for c, p, m, s, d in tr for k, cfg in pol.items()
    ]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        rows = list(pool.map(simulate, tasks, chunksize=3))
    write_rows(out / "approach-train-cpu.jsonl.gz", rows)
    scores = {k: ranking([r for r in rows if r["policy"] == k], False) for k in pol}

    def order(k, scores):
        delta = scores[k] - scores["joint"]
        return min(delta) + np.mean(delta), np.mean(delta)

    bests = sorted(pol, key=lambda k: order(k, scores), reverse=True)
    finalists = list(dict.fromkeys(["joint", *bests[:10]]))
    results = paired(tr, [(k, pol[k]) for k in finalists], 18, workers)
    write_rows(out / "approach-train-paired.jsonl.gz", results)
    full = {
        k: ranking([r for r in results if r["cpu"]["policy"] == k], True)
        for k in finalists
    }
    hard = [
        c
        for c in ev.cases("dev6", 36, 12, True, release_seed=816319)
        if c["moving"] and c["group"] == "combined"
    ]
    dev = generic(hard, [(k, pol[k]) for k in finalists], workers)
    write_rows(out / "approach-train-hard.jsonl.gz", dev)
    count = {k: sum(r["censored"] for r in dev if r["policy"] == k) for k in finalists}
    eligible = [
        k
        for k in finalists
        if count[k] >= count["joint"]
        and not any(r["latched_low"] for r in dev if r["policy"] == k)
    ]
    pick = max(eligible, key=lambda k: order(k, full))
    save(out / "approach-policy.json", pol[pick])
    save(
        out / "approach-fit.json",
        {
            "seed": 441079,
            "models": ids,
            "selected": pick,
            "hard": count,
            "path": route,
            "scores": {k: v.tolist() for k, v in full.items()},
        },
    )
    print("selected", pick, count[pick], flush=True)


def check(out, workers):
    fit = json.loads((out / "excursion-fit.json").read_bytes())
    old = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    bank = old["models"] | {f"fit-{k}": v for k, v in fit["models"].items()}
    other = next(k for k in fit["models"] if k not in ("0", "1", fit["selected"]))
    ids = ["opt-6-69", "opt-5-9", "fit-" + other]
    tr = cases(bank, ids, 475349, [0, 1, 2, 3, 4, 5, 0, 3])
    pick = json.loads((out / "approach-policy.json").read_bytes())
    joint = json.loads((MOVING / "joint-policy.json").read_bytes())
    save(out / "approach-held.json", {"seed": 475349, "models": ids, "cases": spec(tr)})
    rows = paired(
        tr, [("fixed", None), ("joint", joint), ("learned", pick)], 300, workers
    )
    write_rows(out / "approach-long.jsonl.gz", rows)
    for label, opts in (("dev6", {}), ("fresh", {"release_seed": 863291})):
        hard = [
            c
            for c in ev.cases("dev6", 72, 60, True, **opts)
            if c["moving"] and c["group"] == "combined"
        ]
        write_rows(
            out / f"approach-{label}.jsonl.gz",
            generic(hard, [("joint", joint), ("learned", pick)], workers),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=15)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (check if a.check else main)(a.out, a.workers)
