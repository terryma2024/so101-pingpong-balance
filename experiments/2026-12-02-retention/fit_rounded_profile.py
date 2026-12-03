"""Test smooth sub-millimetre changes to the measured central surface on another release."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from check_right_low_motion import fit_launch_velocity, fixed_pose_options, predict
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import read

from sim.retention_env import RetentionEnv
from sim.retention_surface import HALF, surface_height


def init():
    global env
    env = RetentionEnv()


def corrections():
    mesh = np.linspace(-HALF, HALF, 101)
    x, y = np.meshgrid(mesh, mesh)
    bank = {}
    for center, tx, ty in product((0, -1, 1), repeat=3):
        vals = np.array([center, tx, ty]) * 0.00049
        heights = surface_height(x, y, 0, 0, 0, vals[0], vals[1:])
        vals /= max(1, np.max(np.abs(heights)) / 0.00049)
        bank[f"{center},{tx},{ty}"] = {
            "center_offset_m": float(vals[0]),
            "interior_tilt_m": vals[1:].tolist(),
        }
    return bank


def fit(job):
    clip, key, opt, mu, drag, spin = job
    profile = clip["measured_profile"]
    options = fixed_pose_options(clip, profile, [mu, drag, 0.0008], spin, 1.0) | opt
    t = np.array(clip["time_s"])
    xy = np.array(clip["xy_mm"])
    v = fit_launch_velocity(env, options, t, xy, 3)
    row = {
        "profile": profile,
        "repeat": clip["repeat"],
        "key": key,
        "contact": [mu, drag, 0.0008],
        "spin": spin,
        "fit_v": v.tolist(),
    }
    try:
        predicted = predict(env, options, v, t)
    except RuntimeError as exc:
        if str(exc) != "ball fell within forecast window":
            raise
        return dict(row, rmse=None)
    residual = np.diff(predicted[2:] - xy[2:], axis=0).cumsum(axis=0)
    squared = np.r_[0.0, np.sum(residual**2, axis=1)]
    error = float(
        np.sqrt(np.diff(t[2:]) @ ((squared[1:] + squared[:-1]) / 2) / (t[-1] - t[2]))
    )
    return dict(
        row,
        rmse=error,
        endpoint_error=residual[-1].tolist(),
        positions=predicted.tolist(),
    )


def main(out, workers):
    clips = read(out.parent / "cross-profile6/clips.json")
    bank = corrections()
    save(out / "rounded-shapes.json", bank)
    jobs = [
        (c, k, opt, mu, drag, spin)
        for c in clips
        for k, opt in bank.items()
        for mu, drag, spin in product((0.04, 0.06), (0.00030, 0.00035), (0, 1))
    ]
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        rows = list(pool.map(fit, jobs, chunksize=4))
    write_rows(out / "rounded-tracks.jsonl.gz", rows)
    report = {}
    for name in sorted({c["measured_profile"] for c in clips}):
        res = {}
        for k in bank:
            res[k] = []
            for rep in (1, 2):
                v = [
                    r["rmse"]
                    for r in rows
                    if (r["profile"], r["key"], r["repeat"]) == (name, k, rep)
                ]
                assert len(v) == 8
                res[k].append(float(np.mean(v)) if None not in v else None)
        folds = []
        for i in (0, 1):
            best = min(
                (k for k in bank if res[k][i] is not None), key=lambda k: res[k][i]
            )
            folds.append(
                {
                    "train_repeat": i + 1,
                    "selected": best,
                    "held_mm": res[best][1 - i],
                    "nominal_mm": res["0,0,0"][1 - i],
                }
            )
        report[name] = {"folds": folds, "rmse": res}
    save(out / "rounded-fit.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
