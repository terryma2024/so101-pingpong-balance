"""Isolate CPU contact update cadence on identical measured starts and wrist controls."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fit_high_release import task
from settled_roll_study import write_rows
from train_empty_level import EDGE, init, measured_models, run

from sim import eval_retention as ev


def main(out, workers):
    init()
    models = measured_models()
    jobs, labels = [], []
    for m, s, d, w, interval in itertools.product(
        (1317, 1318), (0, 1), range(3), (2, 3, 4), (1, 2)
    ):
        for label, opt in (("joint", {}), ("edge", {"empty_wrist_directions": [0, 0]})):
            c = task(m, models[m], s, d, 60, {}, window=w)[0]
            jobs.append((c, dict(opt, contact_update_substeps=interval), label))
            labels.append(
                {"model": m, "spin": s, "delay": d, "window": w, "interval": interval}
            )
    with ProcessPoolExecutor(
        workers,
        initializer=ev.init_worker,
        initargs=([("joint", out / "joint-brake.json"), ("edge", EDGE)], True),
    ) as pool:
        rows = list(pool.map(run, jobs, chunksize=2))
    write_rows(
        out / "contact-cadence.jsonl.gz",
        [dict(row, **label) for row, label in zip(rows, labels, strict=True)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    main(a.out, a.workers)
