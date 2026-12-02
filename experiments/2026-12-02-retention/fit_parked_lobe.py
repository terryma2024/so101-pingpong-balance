"""Identify a local outer-fan depression from STEP approach and rest, then transfer to independent paths."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fit_interior_tilt as replay
import numpy as np
from check_outline_rim import RimEnv
from moving_anchors import DATA, EARLY, PRIOR, STEP
from right_side_paths import RIGHT
from settled_roll_study import write_rows
from train_camera_feedback import save


def records(out):
    observations = json.loads((out / "moving-side.json").read_bytes())
    anchors = json.loads((out / "moving-anchors.json").read_bytes())
    shots = {}
    for n, starts in ((STEP, [1.5, 1.8, 2.1, 2.5, 3.0]), (EARLY, [1.8, 2.1, 2.5, 2.9])):
        rows = observations[n]["rows"]
        t = np.array([r["t"] - 0.04 for r in rows])
        xy = np.array([r["xy"] for r in rows])
        with np.load(DATA / (n + ".npz")) as z:
            q = z["launch_q_deg"].copy()
            mt = z["host_s"] - z["action_start_host_s"]
            q[4] += (
                (np.median(z["present"][(mt > 1.5) & (mt < 3)]) - z["launch_raw"])
                * 360
                / 4095
            )
        for start in starts:
            j = int(np.argmin(abs(t - start)))
            window = abs(t - t[j]) <= 0.25
            velocity = np.polyfit(t[window] - t[j], xy[window], 2)[1]
            mask = (t > t[j]) & (t <= t[j] + (3.2 if start == 3.0 else 0.8))
            shots[f"{n}/{start}"] = {
                "source": n,
                "pos": xy[j].tolist(),
                "q": q.tolist(),
                "v": velocity.tolist(),
                "observed_grade_delta": anchors[n]["grade_delta"],
                "times": (t[mask] - t[j]).tolist(),
                "xy": xy[mask].tolist(),
                "horizon": float(t[mask][-1] - t[j] + 0.01),
                "start_s": float(t[j]),
            }
    for name, r in json.loads((PRIOR / "rim-segments.json").read_bytes()).items():
        if r["source"] == RIGHT:
            shots[name] = dict(r, observed_grade_delta=[0, 0])
    return shots


def run(args):
    profile, items = args
    replay.ENV = RimEnv(0, None, profile)
    return [replay.cpu(job) for job in items]


def main(out, workers):
    rec = records(out)
    training = [f"{STEP}/{s}" for s in (1.8, 2.1, 3.0)]
    fit = json.loads((PRIOR / "observed-grade-fit.json").read_bytes())
    train_ids = json.loads((PRIOR / "optical-inputs.json").read_bytes())["models"]
    held_ids = json.loads((out / "held.json").read_bytes())["models"]
    rng = np.random.default_rng(631779)
    profiles = {"legacy": None, "flat": [0, 0.085, 0.015, 0.018, 0.017]}
    for i in range(64):
        profiles[str(i)] = (
            rng.uniform([0.18, 80, -1, 10, 10], [1.8, 99, 23, 29, 31]) / 1000
        ).tolist()
    jobs = [(rec[n], fit["models"][m], 1) for n in training for m in train_ids]
    with ProcessPoolExecutor(workers) as pool:
        result = list(pool.map(run, [(p, jobs) for p in profiles.values()]))
    ranks = {
        k: float(np.mean([row["rmse"] for row in rr]))
        for k, rr in zip(profiles, result, strict=True)
    }
    best = min(ranks, key=ranks.get)
    save(
        out / "lobe-fit.json",
        {
            "profiles": profiles,
            "train_ids": train_ids,
            "train_shots": training,
            "mean_rmse_mm": ranks,
            "selected": best,
            "check_ids": held_ids,
        },
    )
    save(out / "lobe-shots.json", rec)
    rows = []
    manifest = [(n, m, s) for n in rec for m in held_ids for s in (0, 1)]
    jobs = [(rec[n], fit["models"][m], s) for n, m, s in manifest]
    for k in dict.fromkeys(["legacy", "flat", best]):
        cp = run((profiles[k], jobs))
        gp = []
        for start in range(0, len(jobs), 36):
            gp.extend(replay.gpu(jobs[start : start + 36]))
        rows.extend(
            {"shape": k, "record": n, "model": m, "spin": s, "cpu": a, "gpu": b}
            for (n, m, s), a, b in zip(manifest, cp, gp, strict=True)
        )
    write_rows(out / "lobe-check.jsonl.gz", rows)
    print(best, {k: ranks[k] for k in ("legacy", "flat", best)}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    main(a.out, a.workers)
