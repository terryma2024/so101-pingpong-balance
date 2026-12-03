"""Replay complete measured trajectories with velocity fitted solely to the first three wrist frames."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_right_low_motion import fixed_pose_options, predict
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import read

from sim.retention_env import RetentionEnv


def init():
    global env
    env = RetentionEnv()


def track(job):
    clip, model = job
    t = np.array(clip["time_s"])
    xy = np.array(clip["xy_mm"])
    opt = fixed_pose_options(
        clip,
        model["profile"],
        model["contact"],
        model["spin_ratio"],
        model["relief_scale"],
    )
    v = model["v_mm_s"]
    mid = t[2] + 0.15
    base = predict(env, opt, v, [t[2], mid])
    real = [np.interp(mid, t, col) for col in xy.T] - xy[2]
    np.testing.assert_allclose(
        np.diff(base, axis=0)[0] - real, model["error_mm"], atol=1e-6
    )
    try:
        pred = predict(env, opt, v, t)
    except RuntimeError as exc:
        if str(exc) != "ball fell within forecast window":
            raise
        pred = None
    row = {
        "clip": clip["clip"],
        "profile": clip["measured_profile"],
        "repeat": clip["repeat"],
        "geometry": model["geometry"],
        "contact": model["contact"],
        "spin": model["spin_ratio"],
    }
    if pred is None:
        return dict(row, early_fall=True)
    residual = (pred[2:] - pred[2]) - (xy[2:] - xy[2])
    delta = np.diff(t[2:])
    err2 = residual**2
    rmse = np.sqrt((delta @ ((err2[1:] + err2[:-1]) / 2)) / delta.sum())
    return dict(
        row,
        early_fall=False,
        time_s=t[2:].tolist(),
        predicted_mm=pred[2:].tolist(),
        rmse_axes_mm=rmse.tolist(),
        rmse_mm=float(np.linalg.norm(rmse)),
        endpoint_mm=residual[-1].tolist(),
    )


def main(out, workers):
    origin = out.parent / "cross-profile6"
    clips = {c["clip"]: c for c in read(origin / "clips.json")}
    models = load(origin / "camera.jsonl.gz")
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        rows = list(
            pool.map(track, [(clips[r["clip"]], r) for r in models], chunksize=4)
        )
    write_rows(out / "profile-tracks.jsonl.gz", rows)
    old = read(origin / "camera-summary.json")
    summary = {}
    for profile in sorted({r["profile"] for r in rows}):
        stats = {}
        for name in sorted({r["geometry"] for r in rows if r["profile"] == profile}):
            scores = []
            for rep in (1, 2):
                g = [
                    r
                    for r in rows
                    if (r["profile"], r["geometry"], r["repeat"])
                    == (profile, name, rep)
                ]
                assert len(g) == 8
                scores.append(
                    float(np.mean([r["rmse_mm"] for r in g]))
                    if not any(r["early_fall"] for r in g)
                    else None
                )
            stats[name] = scores
        folds = []
        for i in (0, 1):
            eligible = [
                k for k, v in stats.items() if k != "plane" and v[i] is not None
            ]
            best = min(eligible, key=lambda k: stats[k][i])
            previous = old[profile]["held_out"][i]["selected"]
            folds.append(
                {
                    "test_repeat": 2 - i,
                    "selected": best,
                    "prior_short_selected": previous,
                    "held_rmse_mm": stats[best][1 - i],
                    "short_selected_mm": stats[previous][1 - i],
                    "nominal_mm": stats["smooth-measured"][1 - i],
                }
            )
        summary[profile] = {"by_geometry": stats, "folds": folds}
    save(out / "profile-tracks.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    main(a.out, a.workers)
