"""Estimate shared central relief from short measured displacements. Hold out entire recordings."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_interior_tilt import DIAGONAL, LIFTED, RIGHT, SIDE, collect, cpu, init, records
from settled_roll_study import write_rows
from train_camera_feedback import save

from sim.retention_surface import HALF, surface_height

NAMES = (RIGHT, LIFTED, SIDE)


def windows(rec):
    result = []
    for n in NAMES:
        r = rec[n]
        t = np.array([0, *r["times"]])
        xy = np.array([r["pos"], *r["xy"]])
        for i in range(3, len(t) - 2, 2):
            j = np.searchsorted(t, t[i] + 0.23)
            if j == len(t) or t[j] - t[i] > 0.35 or np.max(np.abs(xy[i])) > 55:
                continue
            dt = t[j] - t[i]
            v = np.polyfit(t[i - 3 : i + 1] - t[i], xy[i - 3 : i + 1], 1)[0]
            result.append(
                {
                    "record": n,
                    "time": t[i],
                    "target_s": t[j],
                    "q": r["q"],
                    "pos": xy[i].tolist(),
                    "v": v.tolist(),
                    "times": [dt],
                    "xy": [xy[j].tolist()],
                    "horizon": dt + 1 / 30,
                }
            )
    return result


def fit(X, y, mask):
    # 2 mm endpoint uncertainty and a 0.2 mm Gaussian prior on each archived-shape correction.
    design = np.concatenate([X[mask].reshape(-1, 9), 10 * np.eye(9)])
    obs = np.r_[y[mask].ravel(), np.zeros(9)]
    mm = np.linalg.lstsq(design, obs, rcond=None)[0]
    grid = np.linspace(-HALF, HALF, 101)
    h = surface_height(*np.meshgrid(grid, grid), 0, 0, 0, local_relief=mm)
    return (mm * min(1, 0.5 / max(1e-12, np.abs(h).max())) / 1000).tolist()


def main(out, workers):
    rec = records()
    parent = json.loads((out / "selection.json").read_bytes())["selected"][0]
    base = json.loads((out / "models.json").read_bytes())[parent]
    cuts = windows(rec)
    # Central differences in mm of predicted endpoint displacement per mm of local relief.
    perturb = np.vstack([np.zeros((1, 9)), 0.08 * np.eye(9), -0.08 * np.eye(9)])
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        runs = list(
            pool.map(
                cpu,
                (
                    (c, base + (w / 1000).tolist(), s)
                    for c in cuts
                    for w in perturb
                    for s in (0, 1)
                ),
                chunksize=4,
            )
        )
    if any(r["fell"] for r in runs):
        raise ValueError("lost support inside short training window")
    points = (
        np.array([r["prediction"][-1] for r in runs])
        .reshape(len(cuts), 19, 2, 2)
        .mean(axis=2)
    )
    X = np.swapaxes((points[:, 1:10] - points[:, 10:]) / 0.16, 1, 2)
    y = np.array([c["xy"][0] for c in cuts]) - points[:, 0]
    names = np.array([c["record"] for c in cuts])
    fits = {"base": base}
    for held in (*NAMES, "none"):
        fits[held] = base + fit(X, y, names != held)
    save(
        out / "local-fit.json",
        {
            "parent": parent,
            "models": fits,
            "windows": cuts,
            "endpoints_mm": points.tolist(),
            "delta_mm": 0.08,
        },
    )
    jobs = [(key, n, s) for key in fits for n in (*NAMES, DIAGONAL) for s in (0, 1)]
    write_rows(out / "local-full-paths.jsonl.gz", collect(jobs, rec, fits, workers))
    quiet = [n for n in rec if "quiet_s" in rec[n]]
    write_rows(
        out / "local-quiet.jsonl.gz",
        collect([(key, n, 1) for key in fits for n in quiet], rec, fits, workers),
    )
    windows_rec = {str(i): c for i, c in enumerate(cuts)}
    jobs = [
        (key, str(i), s)
        for i, c in enumerate(cuts)
        for key in ("base", c["record"], "none")
        for s in (0, 1)
    ]
    write_rows(
        out / "local-window-check.jsonl.gz", collect(jobs, windows_rec, fits, workers)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
