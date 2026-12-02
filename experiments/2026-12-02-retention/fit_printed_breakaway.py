"""Test whether low-speed rolling resistance reconciles the moving and static recordings."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from check_spin_physics import cpu, gpu
from fit_interior_tilt import DIAGONAL, LIFTED, RIGHT, SIDE, collect, init, records
from fit_printed_relief import qualify
from settled_roll_study import write_rows
from train_camera_feedback import save


def main(out, workers):
    rec = records()
    search = json.loads((out / "relief-fit.json").read_bytes())
    spin = json.loads((out / "launch.json").read_bytes())["omega"]["print"]
    parents = [
        i
        for i in search["checked"]
        if i in search["scores"] and not search["pass"][i]["quiet"]
    ][:12]
    models = {}
    for i, resistance, transition in itertools.product(
        parents, (0.0010, 0.0014, 0.0020), (0.001, 0.002, 0.004)
    ):
        p = search["models"][i].copy()
        p[2:4] = [resistance, transition]
        models[f"{i}_{resistance:g}_{transition:g}"] = p
    quiet = [n for n in rec if "quiet_s" in rec[n]]
    still = collect([(i, n, 1) for i in models for n in quiet], rec, models, workers)
    write_rows(out / "breakaway-quiet.jsonl.gz", still)
    candidates = [
        i
        for i in models
        if all(not r[b]["fell"] for r in still if r["id"] == i for b in ("cpu", "gpu"))
    ]
    jobs = [
        (i, n, s)
        for i in candidates
        for n in (RIGHT, LIFTED, DIAGONAL, SIDE)
        for s in ([spin] if n == LIFTED else [0, 1])
    ]
    full = collect(jobs, rec, models, workers) if jobs else []
    write_rows(out / "breakaway-paths.jsonl.gz", full)
    tests = qualify(candidates, rec, full, still)
    accepted = [i for i in candidates if all(tests[i].values())]

    def path_error(i):
        return max(
            sum(
                r[b]["rmse"]
                for r in full
                if r["id"] == i and r["record"] in (RIGHT, LIFTED) and r["spin"] != 0
            )
            / 2
            for b in ("cpu", "gpu")
        )

    accepted.sort(key=path_error)
    save(
        out / "breakaway-fit.json",
        {
            "models": models,
            "quiet_pass": candidates,
            "pass": tests,
            "accepted": accepted,
            "path_error": {i: path_error(i) for i in accepted},
        },
    )
    finalists = accepted[:4]
    if finalists:
        jobs = [(rec[LIFTED], models[i], spin) for i in finalists]
        with ProcessPoolExecutor(workers, initializer=init) as pool:
            a = list(pool.map(cpu, jobs))
        init()
        b = gpu(jobs)
        write_rows(
            out / "breakaway-spin.jsonl.gz",
            [
                {"model": i, "cpu": x, "gpu": y}
                for i, x, y in zip(finalists, a, b, strict=True)
            ],
        )
    print(len(models), len(candidates), accepted, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    main(a.out, a.workers)
