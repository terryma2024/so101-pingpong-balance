"""Train one recorded pitch waveform and roll feedback on observed moving-ball starts."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_rolling_paths import LIFTED, PREVIOUS
from recorded_takeover import init_worker, replay
from settled_roll_study import write_rows
from train_camera_feedback import PARENT, save

from sim import eval_retention as ev
from sim.retention_forecast import fit_velocity

SEEDS = (490097, 791003, 907427)


def controls(seed):
    base = json.loads(PARENT.read_bytes())["parameters"]
    rng = np.random.default_rng(seed)
    gates = [(4, 0.32, 4, 0), (10, 0.45, 6, 3), (16, 0.38, 9, -3)] + [
        (
            rng.uniform(3, 26),
            rng.uniform(0.30, 0.60),
            rng.uniform(2, 12),
            rng.uniform(-5, 5),
        )
        for _ in range(10)
    ]
    for i, gate in enumerate([gates[0], *gates]):
        yield {
            "kind": "prepared-edge-pulse-v1",
            "parameters": base,
            "enabled": i > 0,
            "pulse_gate": list(gate),
            "empty_wrist_directions": [0, -1],
        }


def variant(anchor, rng):
    n = int(rng.integers(3, 7))
    t = np.array(anchor["seen_t"][-n:])
    xy = np.array(anchor["seen_xy"][-n:])
    v = fit_velocity(t, xy, 1.0)
    return dict(
        anchor,
        velocity=v.tolist(),
        position=(xy[-1] - t[-1] * v).tolist(),
        camera_seed=int(rng.integers(1, 2**30)),
        window=n,
    )


def simulate(task):
    c, p, m, spin, delay, label, cfg, horizon = task
    return replay(
        (c, p, m, spin, delay, label, cfg), condition_deadband=True, horizon=horizon
    )


def main(out, workers):
    src = out / "refined"
    with gzip.open(src / "sweep.json.gz") as f:
        candidates = json.load(f)["candidates"]
    feasible = [
        r for r in candidates if "fixed_pass" in r and all(r["fixed_pass"].values())
    ]
    ids = json.loads((src / "fit.json").read_bytes())["selected"]
    held = [r["id"] for r in feasible if r["id"] not in ids]
    if not held:
        raise ValueError("missing reserved compatible physics")
    params = {r["id"]: r["physics"] for r in feasible}
    anchors = json.loads((PREVIOUS / "takeover-states.json").read_bytes())
    (c0,) = [c for c in anchors if c["name"] == LIFTED]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        frozen = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            releases = [
                (variant(c0, rng), m, rng.uniform(), int(rng.integers(3)))
                for _ in range(9)
                for m in ids
            ]
            configs = list(controls(seed))
            rows = list(
                pool.map(
                    simulate,
                    (
                        (c, params[m], m, s, lag, str(j), cfg, 8.0)
                        for j, cfg in enumerate(configs)
                        for c, m, s, lag in releases
                    ),
                    chunksize=2,
                )
            )
            scores = []
            for j, cfg in enumerate(configs):
                sub = [r for r in rows if r["policy"] == str(j)]
                # Worst-model retention first, then mean across the two compatible surfaces.
                scores.append(
                    (
                        sum(r["latched_low"] for r in sub),
                        -min(
                            np.mean([r["time_s"] for r in sub if r["model"] == m])
                            for m in ids
                        ),
                        -np.mean([r["time_s"] for r in sub]),
                    )
                )
            best = min(range(len(configs)), key=lambda j: scores[j])
            cfg = configs[best]
            path = out / f"pulse-{seed}.json"
            save(path, cfg)
            frozen.append((str(seed), cfg))
            save(
                out / f"selection-{seed}.json",
                {
                    "training_physics": ids,
                    "reserved_physics": held,
                    "candidates": configs,
                    "scores": scores,
                    "selected": best,
                    "releases": [
                        {
                            "window": c["window"],
                            "v": c["velocity"],
                            "position": c["position"],
                            "camera_seed": c["camera_seed"],
                            "model": m,
                            "spin": s,
                            "delay": d,
                        }
                        for c, m, s, d in releases
                    ],
                },
            )
            write_rows(out / f"training-{seed}.jsonl.gz", rows)
            print("trained", seed, best, scores[0], scores[best], flush=True)
        labels = [("hold-register", None), ("parent", None), *frozen]
        old = json.loads((PREVIOUS / "driven-drop-contact.json").read_bytes())[
            "parameters"
        ]
        extra = json.loads((PREVIOUS / "drop-feedback.json").read_bytes())["selected"]
        domains = {**params, **{f"prior-{j}": old[j] for j in extra}}
        tasks = (
            (c, p, m, spin, d, label, cfg, 60.0)
            for c in anchors
            for m, p in domains.items()
            if c["name"] == LIFTED or m in held
            for spin, d in itertools.product((0.0, 1.0), (0, 1, 2))
            for label, cfg in labels
        )
        rows = list(pool.map(simulate, tasks, chunksize=2))
        write_rows(out / "takeover.jsonl.gz", rows)
    gates = [
        c
        for c in ev.cases("dev6", 72, 60, True)
        if c["group"] == "combined" and c["moving"]
    ]
    controllers = [(str(s), out / f"pulse-{s}.json") for s in SEEDS]
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=(controllers, True)
    ) as pool:
        rows = list(
            pool.map(
                ev.run_one,
                ((c, label) for c in gates for label, _ in controllers),
                chunksize=2,
            )
        )
    write_rows(out / "hard-moving.jsonl.gz", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    main(args.out, args.workers)
