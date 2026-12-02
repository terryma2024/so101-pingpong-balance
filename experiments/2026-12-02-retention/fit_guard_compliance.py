"""Compare a common ball–fan contact time constant at two integration rates before checking a third."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from fit_rest_return import prepare
from fit_rest_uncertainty import compact, init, jobs, rank
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import read

TRAIN = ("old-early", "wrist-early")


def setup(task, methods):
    i, tau, hz = task
    e = still.ENV
    e.m.opt.timestep = 1 / hz
    e.n_substeps = hz // 30
    e.m.geom_solref[e.ids, 0] = tau
    return jobs(PARAMS[i], methods)


def initialize(out):
    global PARAMS
    init(out)
    PARAMS = read(out / "uncertainty-fit.json")["params"]


def cpu(task):
    return [compact(replay.cpu(j, prepare), j) for j in setup(task, TRAIN)]


def paired(task, methods):
    js = setup(task, methods)
    return [
        {"cpu": compact(replay.cpu(j, prepare), j), "gpu": compact(v, j)}
        for j, v in zip(js, replay.gpu(js, prepare), strict=True)
    ]


def main(out, workers):
    fit = read(out / "uncertainty-fit.json")
    # The three two-backend qualifiers at 480 Hz use the original geometry and damping.
    candidates = [
        (i, tau)
        for i in fit["eligible"]
        for tau in (0.004, 2 / 480, *np.linspace(0.0045, 0.016, 14))
    ]
    rates = (480, 960)
    tasks = [(*p, hz) for p in candidates for hz in rates]
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(out,)) as pool:
        scans = dict(zip(tasks, pool.map(cpu, tasks), strict=True))

    def order(p):
        return rank([r for hz in rates for r in scans[*p, hz]])

    shortlist = list(dict.fromkeys([(0, 0.004), *sorted(candidates, key=order)[:4]]))
    initialize(out)
    checks = {(*p, hz): paired((*p, hz), TRAIN) for p in shortlist for hz in rates}

    def score(p):
        cells = [v for hz in rates for r in checks[*p, hz] for v in r.values()]
        original = [v for v in cells if v["method"] == "old-early"]
        return (rank(original)[0], *rank(cells))

    best = min(shortlist, key=score)
    methods = (*TRAIN, "wrist-late", "physical-late")
    hold = [
        {"model": p[0], "tau_s": p[1], "hz": 1920, "rows": paired((*p, 1920), methods)}
        for p in dict.fromkeys([(0, 0.004), best])
    ]
    save(
        out / "compliance-fit.json",
        {
            "rates": rates,
            "shortlist": shortlist,
            "selected": best,
            "scores": [
                {"model": p[0], "tau_s": p[1], "score": score(p)} for p in shortlist
            ],
        },
    )
    write_rows(
        out / "compliance-cpu.jsonl.gz",
        [
            {"model": i, "tau_s": tau, "hz": hz, "rows": v}
            for (i, tau, hz), v in scans.items()
        ],
    )
    write_rows(
        out / "compliance-paired.jsonl.gz",
        [
            {"model": i, "tau_s": tau, "hz": hz, "rows": v}
            for (i, tau, hz), v in checks.items()
        ]
        + hold,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    a = parser.parse_args()
    main(a.out, a.workers)
