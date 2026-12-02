"""Measure preparation authority at the November 28 exposure, with held contact models."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import PRIOR, archive, init, make_case, measured_models, run

from sim.retention_level import PITCH, ROLL


@cache
def launch(window):
    name = "static-right-onset"
    record = archive()[name]
    onset = json.loads((PRIOR / "independent-release.json").read_bytes())[
        "control_start"
    ]
    times = np.array(onset["seen_t"][-window:])
    xy = np.array(onset["seen_xy"][-window:])
    return record, np.polyfit(times - times[-1], xy, 1)[0].tolist()


def task(model, physics, spin, delay, horizon, opt, actor="edge", window=4):
    name = "static-right-onset"
    record, velocity = launch(window)
    seed = 902101 + model * 100 + window * 6 + spin * 3 + delay
    c = make_case(name, record, physics, model, seed, spin, delay, horizon, velocity)
    return c, opt, actor


def main(out, workers):
    init()
    models = measured_models()
    bank = [
        {
            "empty_wrist_directions": [0, -lift],
            "align_high_empty_pitch": bool(lift),
            "empty_release_roll": r,
            "empty_release_pitch": p,
        }
        for lift, r, p in itertools.product((0, 1), (*ROLL, 2104), PITCH)
    ]
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        jobs = [
            task(151, models[151], spin, 0, 8, opt) for opt in bank for spin in (0, 1)
        ]
        rows = list(pool.map(run, jobs, chunksize=2))
        scores = []
        for i in range(len(bank)):
            sub = rows[2 * i : 2 * i + 2]
            scores.append(
                [
                    sum(not r["admitted"] or r["latched_low"] for r in sub),
                    -min(r["time_s"] for r in sub),
                    -sum(r["time_s"] for r in sub),
                ]
            )
        best = min(range(len(bank)), key=scores.__getitem__)
        save(
            out / "single-release-bank.json",
            {
                "model": 151,
                "horizon": 8,
                "bank": bank,
                "scores": scores,
                "selected": best,
            },
        )
        write_rows(out / "single-release-fit.jsonl.gz", rows)
        opt = bank[best]
        jobs, meta = [], []
        for m, spin, delay, win in itertools.product(
            (1317, 1318), (0, 1), range(3), (2, 3, 4)
        ):
            for tag, opts, actor in (
                ("original", {"empty_wrist_directions": [0, 0]}, "edge"),
                ("prepared", opt, "edge"),
                ("fixed", opt, "fixed"),
                ("empty-fit", dict(opt, empty_pitch_fit=[3, 32, 0, 29, 0.4]), "edge"),
                ("half-retained", dict(opt, empty_pitch_retained=0.5), "edge"),
            ):
                jobs.append(task(m, models[m], spin, delay, 60, opts, actor, win))
                meta.append(
                    {
                        "condition": tag,
                        "model": m,
                        "spin": spin,
                        "delay": delay,
                        "window": win,
                    }
                )
        rows = list(pool.map(run, jobs, chunksize=2))
        write_rows(
            out / "single-release-check.jsonl.gz",
            [dict(r, **x) for r, x in zip(rows, meta, strict=True)],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
