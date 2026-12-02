"""Fit central contact and shape on the early wrist return; qualify on older recordings and the later return."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import check_moving_paths as moving
import fit_interior_tilt as still
import numpy as np
import recorded_takeover
from check_return_transfer import launch_jobs
from fit_outline_paths import GRADE, LIFTED, RIGHT, check_models
from moving_anchors import EARLY, PRIOR
from settled_roll_study import write_rows
from train_camera_feedback import save


def initialize():
    recorded_takeover.init_worker()
    still.ENV = recorded_takeover.ENV


def evaluate(job):
    p, historical, archival = job
    c, _, _, s, r = historical
    model = p.copy()
    model[4:6] = (np.array(model[4:6]) + c["grade_delta"]).tolist()
    row = moving.cpu((c, model, "trial", s, r))
    gt = np.array(r["xy"])
    pred = np.array(row["prediction"][1:])
    t = np.array(r["times"])
    traj = float(
        np.mean(np.linalg.norm(pred[t < 1.5] - gt[t < 1.5], axis=1) ** 2) ** 0.5
    )
    score = row["early_rmse"] + 0.75 * traj
    penalties = []
    for track, spin in archival:
        result = still.cpu((track, p, spin))
        lo, hi = track["bounds"]
        penalties.append(
            max(0, lo - result["duration"], result["duration"] - hi)
            + int(not result["fell"])
        )
    return [
        float(score + 15 * max(penalties) + 5 * np.mean(penalties)),
        row["early_rmse"],
        traj,
        penalties,
    ]


def main(out, workers):
    fit = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    old = json.loads((PRIOR / "observed-grade-records.json").read_bytes())
    omega = json.loads((PRIOR.parent / "printed-spin6/launch.json").read_bytes())[
        "omega"
    ]["print"]
    seed = 397661
    rng = np.random.default_rng(seed)
    models = {k: fit["models"][k] for k in fit["accepted"]}
    raw = next(iter(models.values()))
    historic = next(
        j
        for j in launch_jobs(out, {"source": raw})
        if j[0]["name"] == EARLY
        and j[0]["stage"] == 0
        and j[0]["launch_source"] == "centered"
    )
    arch = [(old[RIGHT], 1), (old[EARLY], 1), (old[GRADE], 1), (old[LIFTED], omega)]
    rank = {}
    elite = list(models)
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for gen in range(4):
            ids = list(models) if not gen else []
            if gen:
                for j in range(88):
                    u, v = rng.choice(elite, 2)
                    w = rng.random()
                    p = w * np.array(models[u]) + (1 - w) * np.array(models[v])
                    scale = 0.78 ** (gen - 1)
                    p[4:6] = np.clip(
                        p[4:6] + rng.normal(0, 0.14 * scale, 2), -0.95, 0.95
                    )
                    p[10:] = np.clip(
                        p[10:] + rng.normal(0, 0.00026 * scale, 11), -0.0018, 0.0018
                    )
                    k = f"core-{gen}-{j}"
                    models[k] = p.tolist()
                    ids.append(k)
            metrics = pool.map(
                evaluate, [(models[k], historic, arch) for k in ids], chunksize=2
            )
            rank.update(zip(ids, metrics, strict=True))
            elite = sorted(rank, key=rank.get)[:15]
            print(gen, elite[0], rank[elite[0]], flush=True)
    check = list(
        dict.fromkeys(
            [
                *elite,
                *sorted(rank, key=lambda k: rank[k][2])[:6],
                min(fit["accepted"], key=rank.get),
            ]
        )
    )
    passed, metrics, full, quiet = check_models(old, models, check, omega, workers)
    jobs = [
        j
        for j in launch_jobs(out, {k: models[k] for k in check})
        if j[0]["stage"] == 0 and j[0]["launch_source"] in ("side", "centered")
    ]
    long = moving.collect(jobs, workers)
    write_rows(out / "core-history.jsonl.gz", long)
    write_rows(out / "core-archive.jsonl.gz", full)
    write_rows(out / "core-quiet.jsonl.gz", quiet)
    save(
        out / "core-fit.json",
        {
            "seed": seed,
            "train": EARLY,
            "ranking": rank,
            "models": {k: models[k] for k in check},
            "passed": passed,
            "metrics": metrics,
            "accepted": [k for k in check if all(passed[k].values())],
        },
    )
    print([k for k in check if all(passed[k].values())], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
