"""Test whether tipward gains survive models selected for the speed of the measured ball."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from check_right_low_motion import fit_launch_velocity, fixed_pose_options, predict
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks, task
from train_return_axis import read

from sim.retention_pulse import PulseEnv

# Existing development mobility brackets and the two contact extremes from the original fit.
REGIMES = {
    "low": (0.00020, 0.00035),
    "mid": (0.00030, 0.00045),
    "prior-low": (0.00030, 0.0008),
    "prior-high": (0.00035, 0.0008),
}


def init():
    global env
    env = PulseEnv()


def forecast(job):
    c, key, shape, name, mu, spin = job
    contact = [mu, *REGIMES[name]]
    opt = fixed_pose_options(c, "tip-low", contact, spin, 1.0) | shape
    t = np.array(c["time_s"])
    xy = np.array(c["xy_mm"])
    v = fit_launch_velocity(env, opt, t, xy, 3)
    row = {
        "repeat": c["repeat"],
        "key": key,
        "regime": name,
        "contact": contact,
        "spin": spin,
        "v": v.tolist(),
    }
    try:
        pred = predict(env, opt, v, t)
    except RuntimeError as exc:
        if str(exc) != "ball fell within forecast window":
            raise
        return dict(row, rmse=None)
    residual = (pred[2:] - pred[2]) - (xy[2:] - xy[2])
    err = np.sum(residual**2, axis=1)
    return dict(
        row,
        positions=pred.tolist(),
        rmse=float(
            np.sqrt(np.diff(t[2:]) @ ((err[1:] + err[:-1]) / 2) / (t[-1] - t[2]))
        ),
    )


def tip_scene(clip, row, shape, poses, horizon):
    pose = next(p for p in poses if p["clip"] == clip["clip"])
    opt = fixed_pose_options(clip, "tip-low", row["contact"], row["spin"], 1.0) | shape
    del opt["contact"]
    opt.update(
        velocity_mm_s=row["v"],
        start_counts=pose["start"],
        hold_counts=pose["hold"],
        pitch_delay_ticks=2,
        horizon=horizon,
    )
    return {
        "id": f"tip-low/{row['repeat']}/{row['key']}/{row['regime']}/{row['contact'][0]}/{row['spin']}",
        "seed": 580999 + poses.index(pose),
        "options": opt,
        "contact": row["contact"],
        "moving": True,
        "group": "warp",
        "family": 0,
    }


def main(out, workers):
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    shapes = read(out / "rounded-shapes.json")
    pairs = list(product(shapes, REGIMES))
    jobs = [
        (c, k, shapes[k], n, mu, spin)
        for c in clips.values()
        for k, n in pairs
        for mu, spin in product((0.04, 0.06), (0, 1))
    ]
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        rows = list(pool.map(forecast, jobs, chunksize=4))
    write_rows(out / "mobile-tip-tracks.jsonl.gz", rows)
    scores = {}
    for rep in clips:
        for k, n in pairs:
            errors = [
                r["rmse"]
                for r in rows
                if (r["repeat"], r["key"], r["regime"]) == (rep, k, n)
            ]
            assert len(errors) == 4
            scores[rep, k, n] = float(np.mean(errors)) if None not in errors else np.inf
    plans = read(out / "pretilt-selection.json")
    poses = read(out / "loaded-poses.json")
    fit = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    windows = read(out / "side-release-windows.json")
    base = read(out / "base-policy.json")
    records = {}
    work = []
    for train in (1, 2):
        rep = 3 - train
        k, n = min(pairs, key=lambda pair: scores[train, *pair])
        records[train] = {
            "shape": k,
            "regime": n,
            "train_mm": scores[train, k, n],
            "held_mm": None
            if not np.isfinite(scores[rep, k, n])
            else scores[rep, k, n],
        }
        c = clips[rep]
        assert windows[f"tip-low/{rep}"]["first"] == 0
        for r in rows:
            if (r["repeat"], r["key"], r["regime"]) != (rep, k, n):
                continue
            scene = tip_scene(c, r, shapes[k], poses, 60)
            for f in (1, 0.5):
                for tag, recipe in [
                    ("original", {}),
                    ("trained", plans[str(train)]["target"]),
                ]:
                    for actor in ("fixed", "active"):
                        work.append(task(scene, recipe, tag, fit, f, actor))
    save(out / "mobile-tip-selection.json", records)
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=({"active": base},)
    ) as pool:
        checked = list(pool.map(evaluate, work))
    assert all(r["admitted"] for r in checked)
    write_rows(out / "mobile-tip-cpu.jsonl.gz", checked)
    write_rows(
        out / "mobile-tip-paired.jsonl.gz",
        gpu_checks(work, checked, base, batch_size=32),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
