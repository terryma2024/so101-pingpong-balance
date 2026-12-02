"""Train lateral projection on new hard releases and the archived wrist-driven fall."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_rolling_paths import LIFTED, PREVIOUS
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_rolling_feedback import variant

from sim import eval_retention as ev

SEEDS = (291163, 838163, 653057)


def anchor():
    return next(
        c
        for c in json.loads((PREVIOUS / "takeover-states.json").read_bytes())
        if c["name"] == LIFTED
    )


def population(seed):
    rng = np.random.default_rng(seed)
    base = json.loads(EDGE.read_bytes())
    controls = [
        [0.18, 0.45, 0, 12],
        [0.32, 0.60, -3, 18],
        [0.45, 0.30, 0, 24],
        [0, 0.55, -3, 14],
    ]
    for _ in range(20):
        controls.append(
            [
                rng.uniform(0, 0.5),
                rng.uniform(-0.25, 1.1),
                float(rng.integers(-9, 7)),
                float(rng.choice([6, 12, 18, 24, 30])),
            ]
        )
    return [("base", base)] + [
        (str(i), dict(base, projected_roll=x)) for i, x in enumerate(controls)
    ]


def init_generic(policies):
    ev.init_worker([("base", EDGE)], True)
    for label, cfg in policies:
        ev.PULSES[label] = (ev.PULSES["base"][0], cfg)
        ev.PREPARATIONS[label] = cfg["empty_wrist_directions"]


def generic(cases, policies, workers):
    with ProcessPoolExecutor(
        workers, initializer=init_generic, initargs=(policies,)
    ) as pool:
        return list(
            pool.map(
                ev.run_one,
                ((c, label) for c in cases for label, _ in policies),
                chunksize=3,
            )
        )


def inputs(out):
    sel = json.loads((out / "selection.json").read_bytes())
    models = json.loads((out / "models.json").read_bytes())
    if len(sel["all_six"]) < 2:
        raise ValueError("need multiple jointly qualified surfaces")
    return sel["all_six"], models


def main(out, workers):
    ids, models = inputs(out)
    m = ids[0]
    for seed in SEEDS:
        pol = population(seed)
        hard = [
            c
            for c in ev.cases("dev6", 36, 8, True, release_seed=seed)
            if c["moving"] and c["group"] == "combined"
        ]
        rows = generic(hard, pol, workers)
        write_rows(out / f"train-hard-{seed}.jsonl.gz", rows)
        rng = np.random.default_rng(seed)
        draws = [
            (variant(anchor(), rng), models[m], m, spin, d)
            for spin, d in itertools.product((0.0, 1.0), (0, 1, 2))
        ]
        runs = paired(draws, pol, 8, workers)
        write_rows(out / f"train-archive-{seed}.jsonl.gz", runs)
        scores = {}
        for label, _ in pol:
            h = [r for r in rows if r["policy"] == label]
            a = [r for r in runs if r["cpu"]["policy"] == label]
            cells = [h, *[[r[b] for r in a] for b in ("cpu", "gpu")]]
            scores[label] = {
                "latches": sum(r["latched_low"] for cell in cells for r in cell),
                "means": [
                    float(np.mean([r["time_s"] for r in cell])) for cell in cells
                ],
            }
        ref = scores["base"]
        eligible = [
            lab
            for lab, s in scores.items()
            if s["latches"] <= ref["latches"]
            and all(
                v >= b - 1e-9 for v, b in zip(s["means"], ref["means"], strict=True)
            )
        ]
        best = max(eligible, key=lambda lab: np.mean(scores[lab]["means"]))
        save(out / f"projection-{seed}.json", dict(pol)[best])
        save(
            out / f"learn-{seed}.json",
            {
                "seed": seed,
                "training_model": m,
                "population": dict(pol),
                "selected": best,
                "scores": scores,
                "hard_ids": [c["id"] for c in hard],
                "draws": [
                    {"model": m, "anchor": c, "spin": s, "delay": d}
                    for c, _, m, s, d in draws
                ],
            },
        )
        print(seed, best, ref, scores[best], flush=True)


def check(out, workers):
    ids, models = inputs(out)
    pol = [("base", json.loads(EDGE.read_bytes()))]
    for seed in SEEDS:
        pol.append(
            (str(seed), json.loads((out / f"projection-{seed}.json").read_bytes()))
        )

    # Select the representative only from training uplift over its own paired parent.
    def uplift(seed):
        d = json.loads((out / f"learn-{seed}.json").read_bytes())
        scores = d["scores"]
        return float(
            np.mean(np.array(scores[d["selected"]]["means"]) - scores["base"]["means"])
        )

    primary = max(SEEDS, key=uplift)
    save(
        out / "primary.json",
        {"seed": primary, "uplifts": {str(s): uplift(s) for s in SEEDS}},
    )
    cfg = dict(pol)[str(primary)]
    cases = list(ev.cases("dev6", 72, 60, True))
    hard = [c for c in cases if c["moving"] and c["group"] == "combined"]
    write_rows(out / "gate.jsonl.gz", generic(hard, pol, workers))
    hard_ids = {c["id"] for c in hard}
    write_rows(
        out / "dev.jsonl.gz",
        generic(
            [c for c in cases if c["id"] not in hard_ids],
            [(str(primary), cfg)],
            workers,
        ),
    )
    rng = np.random.default_rng(457237)
    draws = []
    for _ in range(12):
        c = variant(anchor(), rng)
        s, d = rng.uniform(), int(rng.integers(3))
        draws.extend((c, models[m], m, s, d) for m in ids[1:])
    # All actors start from the same observed motor state and warmed camera history.
    runs = paired(
        draws,
        [("gain3", dict(pol[0][1], enabled=False)), pol[0], (str(primary), cfg)],
        300,
        workers,
    )
    for i, r in enumerate(runs):
        c, _, _, s, d = draws[i // 3]
        r.update(
            draw=i // (3 * len(ids[1:])),
            window=c["window"],
            camera_seed=c["camera_seed"],
            spin=s,
            delay=d,
        )
    write_rows(out / "archive-long.jsonl.gz", runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    (check if a.check else main)(a.out, a.workers)
