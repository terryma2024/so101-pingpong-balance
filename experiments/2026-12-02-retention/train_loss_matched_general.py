"""Learn generic wrist gains and preparation on new releases, including time-qualified tip surfaces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_position_opening import cells
from train_profile_preparation import evaluate
from train_return_axis import read

from sim import eval_retention as ev

SEEDS = (640237, 781723, 953431)
SCREEN = (155849, 495913)
CHECK = (286771, 730321, 409637)


def population(base):
    bank = {"base": base}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for j in range(14):
            p = np.array(base["parameters"])
            p[[1, 2, 3, 4, 5, 10, 11]] += rng.uniform(-1, 1, 7) * [
                0.19,
                0.15,
                0.5,
                0.12,
                0.12,
                1.8,
                2.0,
            ]
            cfg = dict(
                base,
                parameters=p.tolist(),
                prepared_bias_scale=[
                    float(rng.choice([0.0, 0.5, 1.0])),
                    float(rng.choice([0.0, 0.5, 1.0])),
                ],
            )
            cfg["empty_release_roll"] = int(rng.choice([2087, 2089, 2091, 2093, 2095]))
            cfg["empty_release_pitch"] = int(rng.choice([2315, 2319, 2323]))
            bank[f"{seed}-{j}"] = cfg
    return bank


def panels(seed, n, horizon, shapes):
    result = []
    for i, c in enumerate(cells(seed, n, horizon)):
        result.append(dict(c, id=c["id"] + "/original"))
        if c["options"]["profile"] == "tip-low":
            key = list(shapes)[(i // 4) % len(shapes)]
            opt = dict(c["options"] | shapes[key], profile_scale=1.0, shape=[0, 0, 0])
            result.append(
                dict(
                    c,
                    options=opt,
                    contact=[c["contact"][0], 0.00020, 0.00035],
                    id=c["id"] + "/tip",
                )
            )
    return result


def roll(pool, cs, bank, keys):
    batch = [
        (
            c,
            {
                p: v
                for p, v in bank[k].items()
                if p
                in (
                    "empty_wrist_directions",
                    "empty_release_pitch",
                    "empty_release_roll",
                )
            },
            k,
            k,
        )
        for c in cs
        for k in keys
    ]
    return list(pool.map(evaluate, batch, chunksize=3))


def score(rows, k):
    subset = [r for r in rows if r["policy"] == k]
    base = [r for r in rows if r["policy"] == "base"]
    if any(not r["admitted"] or r["latched_low"] for r in subset):
        return -1e4
    gains = []
    for tag in ("original", "tip"):
        for moving in (True, False):
            delta = []
            for r, b in zip(subset, base, strict=True):
                assert r["id"] == b["id"]
                if r["moving"] == moving and r["id"].endswith("/" + tag):
                    delta.append(r["time_s"] - b["time_s"])
            gains.append(np.mean(delta))
    return float(np.average(gains, weights=[3, 1, 2, 1]) + 0.5 * min(gains))


def main(out, workers):
    checked = read(out / "loss-refined-check.json")
    records = read(out / "refined-surfaces.json")
    all_shapes = sorted(
        k
        for k, v in checked.items()
        if all(r["both_in_window"] for rs in v.values() for r in rs)
    )
    train_shapes = {k: records[k] for k in all_shapes[::2]}
    unseen = {k: records[k] for k in all_shapes[1::2]}
    bank = population(read(out.parent / "position-opening6/base-policy.json"))
    save(out / "general-candidates.json", bank)
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(bank,)) as pool:
        short = {}
        train_scores = {}
        for seed in SEEDS:
            keys = ["base", *(k for k in bank if k.startswith(str(seed) + "-"))]
            rr = roll(pool, panels(seed, 40, 6, train_shapes), bank, keys)
            write_rows(out / f"general-train-{seed}.jsonl.gz", rr)
            scores = {k: score(rr, k) for k in keys}
            train_scores[seed] = scores
            short[seed] = ["base", *sorted(keys[1:], key=scores.get, reverse=True)[:3]]
        shortlist = list(dict.fromkeys(k for ks in short.values() for k in ks))
        val = {}
        for seed in SCREEN:
            rr = roll(pool, panels(seed, 48, 10, train_shapes), bank, shortlist)
            write_rows(out / f"general-select-{seed}.jsonl.gz", rr)
            val[seed] = {k: score(rr, k) for k in shortlist}
        chosen = {}
        for seed, keys in short.items():
            eligible = [
                k
                for k in keys
                if all(v[k] > -1e4 for v in [train_scores[seed], *val.values()])
            ]
            chosen[seed] = (
                max(
                    eligible,
                    key=lambda k: (
                        min(v[k] for v in val.values())
                        + 0.5 * np.mean([v[k] for v in val.values()])
                    ),
                )
                if eligible
                else None
            )
        keys = list(dict.fromkeys(["base", *(k for k in chosen.values() if k)]))
        save(
            out / "general-selected.json",
            {
                "chosen": chosen,
                "train_scores": train_scores,
                "validation": val,
                "train_shapes": list(train_shapes),
                "check_shapes": list(unseen),
            },
        )
        for k in keys:
            save(out / f"general-{k}-policy.json", bank[k])
        for seed in CHECK:
            rr = roll(pool, panels(seed, 48, 60, unseen), bank, keys)
            write_rows(out / f"general-fresh-{seed}.jsonl.gz", rr)
    # Freeze candidates before consulting the exposed development manifest.
    with ProcessPoolExecutor(
        workers,
        initializer=ev.init_worker,
        initargs=([(k, out / f"general-{k}-policy.json") for k in keys], True),
    ) as pool:
        core = [
            c
            for c in ev.cases("dev6", 72, 60, True)
            if c["group"] in ("combined", "slippery")
            or (c["group"] == "nominal" and not c["moving"])
        ]
        rows = list(
            pool.map(ev.run_one, [(c, k) for c in core for k in keys], chunksize=3)
        )
    write_rows(out / "general-dev-core.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--archive", action="store_true")
    a = p.parse_args()
    if a.archive:
        from check_ready_launch import archived

        selection = read(a.out / "general-selected.json")
        keys = dict.fromkeys(["base", *(k for k in selection["chosen"].values() if k)])
        archived(
            a.out,
            a.workers,
            [(k, read(a.out / f"general-{k}-policy.json")) for k in keys],
            "general-archive.jsonl.gz",
        )
    else:
        main(a.out, a.workers)
