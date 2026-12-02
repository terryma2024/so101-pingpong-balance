"""Train a first-frame wrist brake on ball positions registered against the real fan outline."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_right_axes import early_anchor
from fit_outline_paths import PREVIOUS
from outline_observation import wrist_metric
from recorded_takeover import init_worker
from right_observation import anchor
from right_side_paths import EARLY, RIGHT
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired, simulate
from train_empty_level import EDGE
from train_printed_feedback import spec
from train_projected_roll import generic

from sim import eval_retention as ev

SEEDS = (217771, 927773, 502801)


def handover(name, count, equal, seed, mapping, servo, speed_scale):
    # Later wrist frames estimate a hidden physical launch velocity when taking over
    # at the first or second observation. They never enter the controller prefix.
    src = (
        anchor(max(count, 3), "centroid", equal_latency=equal, camera_seed=seed)
        if name == RIGHT
        else early_anchor(max(count, 3), 3, seed)
    )
    xy = wrist_metric(np.array(src["seen_xy"]), mapping)
    times = np.array(src["received_t"])
    v = speed_scale * np.polyfit(times[-3:] - times[-1], xy[-3:], 1)[0]
    now = times[count - 1]
    xy = xy[:count]
    pos = xy[-1] + 0.04 * v
    mt = np.array(src["motor_t"])
    mask = mt < now - 1e-10
    enc = np.array(src["motor_xy"])[mask].tolist() + [src["motor"]]
    goal = np.array(src["goal_xy"])[mask].tolist() + [src["goal"]]
    raw_times = times[:count] - now
    data = dict(
        src,
        position=pos.tolist(),
        velocity=v.tolist(),
        seen_xy=xy.tolist(),
        seen_t=(raw_times - 0.04).tolist(),
        received_t=raw_times.tolist(),
        warm_ticks=int(-raw_times[0] * 30),
        camera_seed=int(seed),
        frames=src["frames"][:count],
        motor_t=np.r_[mt[mask] - now, 0].tolist(),
        motor_xy=enc,
        goal_xy=goal,
        radius=float(np.linalg.norm(pos)),
        speed_scale=speed_scale,
        roll_parameters=servo,
        equal_latency=equal,
        count=count,
    )
    if "receipt_after_enter" in data:
        data["receipt_after_enter"] += now
    if "receipt_s" in data:
        data["receipt_s"] += now
    return data, bool(np.all(np.linalg.norm(xy, axis=1) < 40))


def releases(out, models, seed, repeats):
    mappings = json.loads((out / "outline-fit.json").read_bytes())["wrist_maps"]
    local = json.loads((PREVIOUS / "roll-servo.json").read_bytes())
    rng = np.random.default_rng(seed)
    jobs, rejected = [], []
    for j in range(repeats):
        for n in (RIGHT, EARLY):
            for count in (1, 2, 3, 4):
                equal = (j + count) % 2 == 0
                c, allowed = handover(
                    n,
                    count,
                    equal,
                    int(rng.integers(2**29)),
                    mappings[n],
                    local["local" if j % 2 == 0 else "prior"],
                    float(rng.uniform(0.85, 1.15)),
                )
                spin = float(rng.uniform())
                delay = int(rng.integers(3))
                if not allowed:
                    rejected.append(
                        {
                            "name": n,
                            "count": count,
                            "frames": c["frames"],
                            "last_xy": c["seen_xy"][-1],
                        }
                    )
                    continue
                jobs.extend((c, p, m, spin, delay) for m, p in models.items())
    return jobs, rejected


def family(seed):
    rng = np.random.default_rng(seed)
    base = json.loads(EDGE.read_bytes())
    candidates = [("base", base)]
    for j in range(45):
        roll = int(rng.choice([-24, -16, -8, 0, 8, 16, 24]))
        pitch = int(rng.choice([2314, 2320, 2326, 2338, 2354]))
        duration = int(rng.choice([3, 5, 8, 12, 16, 22]))
        threshold = int(rng.choice([14, 18, 22, 26, 30]))
        second = int(rng.choice([0, -roll, roll]))
        p2 = int(rng.choice([2314, 2324, 2354]))
        candidates.append(
            (
                f"brake-{j}",
                dict(
                    base,
                    lateral_first_look=True,
                    lateral_stroke=[
                        threshold,
                        12,
                        0.8,
                        duration,
                        roll,
                        pitch,
                        8,
                        second,
                        p2,
                    ],
                ),
            )
        )
    return candidates


def rank(rows, dual):
    cells = {}
    for row in rows:
        cpu = row["cpu"] if dual else row
        for b in ("cpu", "gpu") if dual else ("cpu",):
            r = row[b] if dual else row
            cells.setdefault((cpu["name"], cpu["model"], b), []).append(r["time_s"])
    x = [np.mean(v) for v in cells.values()]
    return [float(np.mean(x)), float(min(x))]


def main(out, workers):
    fit = json.loads((out / "physics.json").read_bytes())
    # Models chosen on trajectory/timing evidence before evaluating the learned controls.
    best = min(fit["check"], key=lambda i: sum(fit["scores"][i]))
    ids = list(dict.fromkeys(["5-155", best]))
    models = {i: fit["models"][i] for i in ids}
    runs = []
    for seed in SEEDS:
        jobs, rejected = releases(out, models, seed, 2)
        family_cfg = family(seed)
        tasks = [
            (c, p, m, s, d, l, cfg, 12)
            for c, p, m, s, d in jobs
            for l, cfg in family_cfg
        ]
        with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
            cpu = list(pool.map(simulate, tasks, chunksize=4))
        write_rows(out / f"train-{seed}.jsonl.gz", cpu)
        ranking = {
            l: rank([r for r in cpu if r["policy"] == l], False) for l, _ in family_cfg
        }
        finalists = list(
            dict.fromkeys(["base", *sorted(ranking, key=ranking.get, reverse=True)[:6]])
        )
        pol = [(l, dict(family_cfg)[l]) for l in finalists]
        dual = paired(jobs, pol, 12, workers)
        write_rows(out / f"paired-{seed}.jsonl.gz", dual)
        scored = {
            l: rank([r for r in dual if r["cpu"]["policy"] == l], True)
            for l in finalists
        }
        best = max(scored, key=scored.get)
        cfg = dict(pol)[best]
        runs.append(
            {
                "seed": seed,
                "selected": best,
                "config": cfg,
                "scores": scored,
                "gain": scored[best][0] - scored["base"][0],
                "models": ids,
                "rejected": rejected,
            }
        )
    chosen = max(runs, key=lambda r: r["gain"])
    save(out / "training.json", {"runs": runs, "seed": chosen["seed"], "models": ids})
    save(out / "brake.json", chosen["config"])
    print("training", [(r["selected"], r["gain"]) for r in runs], flush=True)


def check(out, workers):
    fit = json.loads((out / "mixtures.json").read_bytes())
    trained = json.loads((out / "training.json").read_bytes())

    # Freeze the control before choosing physics by timing pass count and moving-track loss.
    def order(i):
        misses = sum(not v for v in fit["passed"][i].values())
        return misses, sum(fit["scores"][i][2:])

    ordered = sorted(fit["check"], key=order)
    # Preserve the best transfer fit, then span the two training-path tradeoffs
    # among surfaces missing at most one additional timing check.
    pool = [i for i in ordered if order(i)[0] <= order(ordered[0])[0] + 1]
    feats = np.array(
        [
            [
                fit["metrics"][i][n + "/" + b][j]
                for n in (RIGHT, EARLY)
                for b in ("cpu", "gpu")
                for j in (0, 1, 2)
            ]
            for i in pool
        ]
    )
    feats = (feats - feats.mean(axis=0)) / np.maximum(feats.std(axis=0), 1e-8)
    take = [0]
    while len(take) < min(3, len(pool)):
        distances = np.linalg.norm(feats[:, None] - feats[take], axis=2).min(axis=1)
        distances[take] = -1
        take.append(int(distances.argmax()))
    ids = [pool[j] for j in take]
    models = {i: fit["models"][i] for i in ids}
    jobs, rejected = releases(out, models, 419729, 4)
    save(
        out / "held.json",
        {
            "cases": spec(jobs),
            "rejected": rejected,
            "models": ids,
            "all_nine": [i for i in ids if i in fit["accepted"]],
        },
    )
    base = json.loads(EDGE.read_bytes())
    cfg = json.loads((out / "brake.json").read_bytes())
    pol = [("fixed", None), ("base", base), ("brake", cfg)]
    rows = paired(jobs, pol, 300, workers)
    write_rows(out / "long.jsonl.gz", rows)
    for label, seed in (("dev6", None), ("fresh", 328477)):
        opts = {} if seed is None else {"release_seed": seed}
        cases = [
            c
            for c in ev.cases("dev6", 72, 60, True, **opts)
            if c["moving"] and c["group"] == "combined"
        ]
        pol = [
            ("base", base),
            *[(str(r["seed"]), r["config"]) for r in trained["runs"]],
        ]
        write_rows(out / f"gate-{label}.jsonl.gz", generic(cases, pol, workers))


def development(out, workers):
    cfg = json.loads((out / "brake.json").read_bytes())
    rest = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if not (c["moving"] and c["group"] == "combined")
    ]
    write_rows(out / "dev.jsonl.gz", generic(rest, [("brake", cfg)], workers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=18)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--development", action="store_true")
    a = p.parse_args()
    run = development if a.development else check if a.check else main
    run(a.out, a.workers)
