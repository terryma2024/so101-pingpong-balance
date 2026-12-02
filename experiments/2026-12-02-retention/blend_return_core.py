"""Blend the return-fit cores with qualified physical surfaces and recheck all nine archived releases."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as moving
import numpy as np
from check_return_transfer import launch_jobs
from fit_outline_paths import GRADE, LIFTED, RIGHT, check_models
from fit_return_core import evaluate, initialize
from moving_anchors import EARLY, PRIOR
from settled_roll_study import write_rows
from train_camera_feedback import save


def main(out, workers):
    previous = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    fit = json.loads((out / "core-fit.json").read_bytes())
    records = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    omega = json.loads((PRIOR.parent / "printed-spin6/launch.json").read_bytes())[
        "omega"
    ]["print"]
    parent = previous["accepted"]
    rank = fit["ranking"]
    children = sorted([k for k in fit["models"] if k.startswith("core")], key=rank.get)[
        :3
    ]
    models = {}
    for i in parent:
        for j in children:
            for w in (0.06, 0.14, 0.25, 0.40, 0.56):
                models[f"{i}/{j}/{w}"] = (
                    (1 - w) * np.array(previous["models"][i])
                    + w * np.array(fit["models"][j])
                ).tolist()
    historic = next(
        j
        for j in launch_jobs(out, {"source": models[next(iter(models))]})
        if j[0]["name"] == EARLY
        and j[0]["stage"] == 0
        and j[0]["launch_source"] == "centered"
    )
    archive = [
        (records[RIGHT], 1),
        (records[EARLY], 1),
        (records[GRADE], 1),
        (records[LIFTED], omega),
    ]
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        metrics = dict(
            zip(
                models,
                pool.map(
                    evaluate,
                    [(p, historic, archive) for p in models.values()],
                    chunksize=2,
                ),
                strict=True,
            )
        )
    # Admit several weights per parent to keep the neighborhood of each already qualified surface represented.
    check = list(
        dict.fromkeys(
            [
                *sorted(models, key=metrics.get)[:12],
                *(
                    k
                    for i in parent
                    for k in sorted(
                        [k for k in models if k.startswith(i + "/")], key=metrics.get
                    )[:2]
                ),
                *(
                    min(
                        (
                            k
                            for k in models
                            if k.startswith(i + "/") and k.endswith("/0.06")
                        ),
                        key=metrics.get,
                    )
                    for i in parent
                ),
            ]
        )
    )
    passed, _measured, full, quiet = check_models(
        records, models, check, omega, workers
    )
    accepted = sorted((k for k in check if all(passed[k].values())), key=metrics.get)
    save(
        out / "blended-core.json",
        {
            "models": {k: models[k] for k in check},
            "accepted": accepted,
            "metrics": metrics,
            "passed": passed,
        },
    )
    write_rows(out / "blended-archive.jsonl.gz", full)
    write_rows(out / "blended-quiet.jsonl.gz", quiet)
    sub = list(dict.fromkeys([*accepted[:4], min(check, key=metrics.get)]))
    jobs = [
        j
        for j in launch_jobs(out, {k: models[k] for k in sub})
        if j[0]["stage"] in (0, 3) and j[0]["launch_source"] in ("side", "centered")
    ]
    write_rows(out / "blended-history.jsonl.gz", moving.collect(jobs, workers))
    print("accepted", accepted, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=14)
    a = parser.parse_args()
    main(a.out, a.workers)
