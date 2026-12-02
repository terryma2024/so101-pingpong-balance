"""Matched CPU MuJoCo and MJWarp releases from the November 28 hand-clear measurement."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

from check_empty_level import selection
from fit_high_release import task
from settled_roll_study import write_rows
from train_empty_level import EDGE, action, init, measured_models, run

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import finish_batch, outcome


class Fixed:
    started = None

    def step(self, obs):
        return (0, 0)


def main(out, workers):
    init()
    primary, levels = selection(out)
    cfg = json.loads(EDGE.read_bytes())
    fitted_path = out / "prepared-brake.json"
    fitted = json.loads(fitted_path.read_bytes())
    ev.init_worker([("adapted", fitted_path), ("edge", EDGE)], True)
    bank = json.loads((out / "single-release-bank.json").read_bytes())
    diagnostic = bank["bank"][bank["selected"]]
    models = measured_models()
    jobs, meta = [], []
    for m, spin, delay, window in itertools.product(
        (1317, 1318), (0, 1), range(3), (2, 3, 4)
    ):
        case, _, _ = task(m, models[m], spin, delay, 300, {}, window=window)
        for tag, opt, actor in (
            ("original", {"empty_wrist_directions": [0, 0]}, "edge"),
            ("frozen", action(case, levels[primary]), "edge"),
            ("fitted", diagnostic, "edge"),
            ("fitted-fixed", diagnostic, "fixed"),
            ("adapted", action(case, fitted["empty_level_policy"]), "adapted"),
        ):
            jobs.append((case, opt, actor))
            meta.append(
                {
                    "condition": tag,
                    "model": m,
                    "spin": spin,
                    "delay": delay,
                    "window": window,
                }
            )
    with ProcessPoolExecutor(
        workers,
        initializer=ev.init_worker,
        initargs=([("adapted", fitted_path), ("edge", EDGE)], True),
    ) as pool:
        cpu = list(pool.map(run, jobs, chunksize=2))
    sources, actors = [], []
    for c, opt, actor in jobs:
        e = ev.ENV
        opt = dict(c["options"], **opt, contact=Contact(*c["contact"]))
        e.reset(seed=c["seed"], options=opt)
        src = copy(e)
        src.m, src.d = copy(e.m), copy(e.d)
        sources.append(src)
        actors.append(
            Fixed()
            if actor == "fixed"
            else EdgePulseFeedback(fitted if actor == "adapted" else cfg)
        )
    batch = WarpRelease(sources[0], 1, sources[1:])
    finish_batch(batch, actors)
    write_rows(
        out / "long-backends.jsonl.gz",
        [
            dict(x, cpu=c, gpu=outcome(w))
            for x, c, w in zip(meta, cpu, batch.worlds, strict=True)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    main(a.out, a.workers)
