"""Qualify rolling surfaces against independently reviewed loss times as well as the wrist track."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_tip_mobility import tip_scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read


def main(out, workers):
    shapes = read(out / "shapes.json")
    curves = load(out / "forecasts.jsonl.gz")
    poses = read(out.parent / "position-opening6/loaded-poses.json")
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    windows = {c["repeat"]: c["bracket_s"] for c in read(out / "tip-departures.json")}
    jobs = []
    for r in curves:
        c = tip_scene(clips[r["repeat"]], r, shapes[r["key"]], poses, 2.5)
        jobs.append((c, {}, "fixed", "passive"))
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=({},)) as pool:
        checked = list(pool.map(evaluate, jobs, chunksize=3))
    assert all(r["admitted"] for r in checked)
    write_rows(out / "loss-cpu.jsonl.gz", checked)
    paired = gpu_checks(jobs, checked, None, batch_size=48)
    write_rows(out / "loss-paired.jsonl.gz", paired)
    scores = {}
    for rep, c in clips.items():
        times = np.array(c["time_s"])
        xy = np.array(c["xy_mm"])
        speed = float(np.linalg.norm(xy[-1] - xy[-3]) / (times[-1] - times[-3]))
        low, high = windows[rep]
        scores[rep] = {}
        for k in shapes:
            ii = [
                i for i, r in enumerate(curves) if (r["repeat"], r["key"]) == (rep, k)
            ]
            assert len(ii) == 4
            predictions = np.array(
                [[paired[i]["time_s"], paired[i]["gpu"]["time_s"]] for i in ii]
            )
            within = (predictions >= low) & (predictions <= high)
            distance = np.maximum(0, np.maximum(low - predictions, predictions - high))
            rms = [curves[i]["rmse"] for i in ii]
            rmse = None if None in rms else float(np.mean(rms))
            scores[rep][k] = {
                "joint_pass": int(np.all(within, axis=1).sum()),
                "cpu_pass": int(within[:, 0].sum()),
                "gpu_pass": int(within[:, 1].sum()),
                "distance_s": float(distance.mean()),
                "rmse_mm": rmse,
                "score_mm": None
                if rmse is None
                else float(rmse + speed * distance.mean()),
            }
    winners = {}
    for tr in (1, 2):
        sc = scores[tr]
        keys = [k for k in sc if sc[k]["rmse_mm"] is not None]
        key = min(keys, key=lambda k: (-sc[k]["joint_pass"], sc[k]["score_mm"]))
        winners[tr] = {"shape": key, "train": sc[key], "held": scores[3 - tr][key]}
    save(out / "loss-scores.json", scores)
    save(out / "loss-selected.json", winners)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
