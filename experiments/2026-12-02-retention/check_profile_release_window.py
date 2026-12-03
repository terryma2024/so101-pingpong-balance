"""Test later side-confirmed starts and five-minute pretilt retention on the camera-constrained scenes."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_right_low_motion import fit_launch_velocity, predict
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks, task
from train_return_axis import read

from sim.retention_contact import Contact
from sim.retention_pulse import PulseEnv


def strict_times(out):
    clips = read(out.parent / "cross-profile6/clips.json")
    summary = {}
    for c in clips:
        root = Path("outputs/ball-response") / c["source"]
        cap = root / f"repeat-{c['repeat']:02}" / c["clip"] / "capture.npz"
        assert hashlib.sha256(cap.read_bytes()).hexdigest() == c["sha256"][cap.name]
        meta = next(
            p
            for p in [
                root / "lateral-comparison.json",
                root / "paired-release-analysis.json",
            ]
            if p.exists()
        )
        trial = next(r for r in read(meta)["trials"] if r["repeat"] == c["repeat"])
        with np.load(cap) as z:
            t = z["wrist_host_s"][c["frames"]] - z["manual_done_host_s"]
        bound = max(trial["release_rel_enter_s"])
        first = int(np.searchsorted(t, bound))
        xy = np.asarray(c["xy_mm"])[first:]
        assert len(xy) >= 4
        summary[f"{c['measured_profile']}/{c['repeat']}"] = {
            "first": first,
            "first_frame": c["frames"][first],
            "initial_frame": c["frames"][0],
            "side_interval_s": trial["release_rel_enter_s"],
            "first_wrist_s": float(t[first]),
            "time_s": (t[first:] - t[first]).tolist(),
            "xy_mm": xy.tolist(),
        }
    return summary


def main(out, workers, long):
    bank = read(out / "pretilt-selection.json")
    folds = read(out / "loaded-selection.json")
    model = read(out.parent / "preposition/empty-pitch-fit.json")["parameters"]
    base = read(out / "base-policy.json")
    cs = load(out / "loaded-cases.jsonl.gz")
    timing = strict_times(out)
    save(out / "side-release-windows.json", timing)
    env = PulseEnv()
    work = []
    forecasts = []
    for c in cs:
        profile, rep, geom, *_ = c["id"].split("/")
        train = str(3 - int(rep))
        if geom not in folds[train]["geometry"][profile]:
            continue
        clip = timing[f"{profile}/{rep}"]
        if long:
            # Both recorded tip releases, both eligible shapes, one central contact and both spin limits.
            if profile != "tip-low" or not np.allclose(
                c["contact"][:2], [0.06, 0.00030]
            ):
                continue
            horizon = 300
        elif not clip["first"]:
            continue
        else:
            horizon = 60
        opt = dict(c["options"], horizon=horizon, start_mm=clip["xy_mm"][0])
        t, xy = np.array(clip["time_s"]), np.array(clip["xy_mm"])
        physical = dict(opt, contact=Contact(*c["contact"]))
        v = (
            fit_launch_velocity(env, physical, t, xy, 3)
            if clip["first"]
            else opt["velocity_mm_s"]
        )
        opt["velocity_mm_s"] = np.asarray(v).tolist()
        pred = predict(env, physical, v, t)
        residual = (pred[2:] - pred[2]) - (xy[2:] - xy[2])
        err = np.sum(residual**2, axis=1)
        rmse = float(
            np.sqrt(np.diff(t[2:]) @ ((err[1:] + err[:-1]) / 2) / (t[-1] - t[2]))
        )
        forecasts.append({"id": c["id"], "v": opt["velocity_mm_s"], "rmse_mm": rmse})
        scene = dict(c, options=opt, group="warp", moving=True, family=0)
        for fraction in (1, 0.5):
            for tag, recipe in [("original", {}), ("trained", bank[train]["target"])]:
                for actor in ("fixed", "active"):
                    work.append(task(scene, recipe, tag, model, fraction, actor))
    env.close()
    prefix = "pretilt-long" if long else "side-confirmed"
    write_rows(out / f"{prefix}-forecasts.jsonl.gz", forecasts)
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=({"active": base},)
    ) as pool:
        checked = list(pool.map(evaluate, work, chunksize=1))
    assert all(r["admitted"] for r in checked)
    write_rows(out / f"{prefix}-cpu.jsonl.gz", checked)
    write_rows(
        out / f"{prefix}-paired.jsonl.gz",
        gpu_checks(work, checked, base, batch_size=32),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--long", action="store_true")
    a = p.parse_args()
    main(a.out, a.workers, a.long)
