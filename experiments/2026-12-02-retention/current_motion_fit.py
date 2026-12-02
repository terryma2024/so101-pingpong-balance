"""Calibrate the moving current mount with real encoders and scored wrist-camera frames."""

import argparse
import gzip
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from replay_motion import RecordedWrists
from train_camera_feedback import save

from sim.retention_contact import Contact
from sim.retention_env import DATA

TRAIN = (
    "nov30-direct-right-real",
    "nov30-direct-extended-real",
    "nov30-paired-hold-real",
)
BASE = (0.08, 0.00035, 0.0008, 0.002, 0.0, 0.0)
BEFORE, AFTER = 0.5, 1.5


def recordings():
    clips = {}
    for path in sorted(DATA.glob("nov30-*-real.npz")):
        with np.load(path) as z:
            pose = next(
                (k for k in ("launch_q_deg", "matched_empty_q_deg") if k in z), None
            )
            if not pose:
                continue
            t = z["host_s"] - z["action_start_host_s"]
            f = z["frame_host_s"] - z["action_start_host_s"]
            xy = z["xy_mm"]
            take = (
                np.isfinite(xy).all(axis=1)
                & np.r_[True, np.diff(f) > 0]
                & (f >= -BEFORE)
                & (f <= AFTER)
            )
            times, xy = f[take], xy[take]
            baseline = xy[times <= -0.32]
            if (
                len(baseline) < 2
                or not -0.5 <= times[0] < -0.40
                or times[-1] < 1.36
                or np.max(np.diff(times)) > 0.15
                or np.any(np.diff(times) <= 0)
                or np.any(np.diff(t) <= 0)
                or t[0] > -BEFORE
                or t[-1] < AFTER
            ):
                raise ValueError(f"insufficient synchronized coverage: {path.stem}")
            enc = np.stack([z["present"], z["pitch_present"]], 1)
            goal = np.stack([z["goal"], z["pitch_goal"]], 1)
            # Keep a bracketing sample for all interpolations on the model's 30 Hz clock.
            a = np.searchsorted(t, -BEFORE) - 1
            b = np.searchsorted(t, AFTER) + 1
            clips[path.stem] = {
                "pose_source": pose,
                "q": z[pose].tolist(),
                "t": t[a:b].tolist(),
                "enc": enc[a:b].tolist(),
                "hold": goal[a].tolist(),
                "camera_s": times.tolist(),
                "camera_mm": xy.tolist(),
                "start_mm": np.median(baseline, axis=0).tolist(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    if len(clips) != 10 or not set(TRAIN) <= clips.keys():
        raise ValueError("unexpected synchronized corpus")
    return clips


def parameters():
    for mu, pair, speed, right, tip in itertools.product(
        (0.04, 0.08),
        (
            (0.00035, 0.00080),
            (0.00030, 0.00045),
            (0.00020, 0.00035),
            (0.00015, 0.00024),
        ),
        (0.0005, 0.002, 0.008),
        (-0.35, 0.0, 0.35),
        (-0.35, 0.0, 0.35),
    ):
        yield (mu, *pair, speed, right, tip)


def init(clips):
    global ENV, CLIPS
    ENV = RecordedWrists()
    CLIPS = clips


def replay(task, *, include_track=False):
    name, pars = task
    c = CLIPS[name]
    t = np.array(c["t"])
    enc = np.array(c["enc"])
    ts = np.arange(round(30 * (BEFORE + AFTER)) + 1) / 30 - BEFORE
    motor = np.column_stack([np.interp(ts, t, axis) for axis in enc.T])
    if not np.array_equal(np.rint(motor[0]), motor[0]):
        raise ValueError("encoder moving at initialization")
    dq = np.array(c["q"]) - ENV.ref_pose
    grade = ENV.base_grade + [dq[4], -sum(dq[1:4])] + np.array(pars[4:6])
    ENV.reset(
        seed=3,
        options={
            "group": "nominal",
            "start_mm": c["start_mm"],
            "joints_deg": c["q"],
            "start_counts": motor[0].astype(int),
            "hold_counts": c["hold"],
            "horizon": len(ts) / 30,
            "velocity_mm_s": [0, 0],
            "contact": Contact(*pars[:4]),
            "grade_deg": grade,
            "shape": pars[6:9] or (0.0, 0.0, 0.0),
            "center_offset_m": pars[9] if len(pars) > 9 else 0.0,
        },
    )
    trace = [ENV.initial_xy.copy()]
    for x in motor[1:]:
        ENV.next_encoder = x
        _, _, fall, _, _ = ENV.step([0, 0])
        trace.append(ENV.truth[-1].copy())
        if fall:
            break
    simulated = np.array(trace)
    f = np.array(c["camera_s"])
    xy = np.array(c["camera_mm"])
    end = ts[len(trace) - 1]
    pred = np.column_stack(
        [np.interp(f, ts[: len(trace)], axis) for axis in simulated.T]
    )
    err = np.linalg.norm(pred - xy, axis=1)
    err[f > end] = (
        120  # A missing simulated ball is an error at every later real frame.
    )
    before = f <= 0
    after = f > 0
    if include_track:
        pred[f > end] = np.nan
        return pred.astype(np.float32)

    def crossing(track, supported):
        idx = np.flatnonzero(
            after
            & supported
            & (np.linalg.norm(track - np.array(c["start_mm"]), axis=1) >= 3.0)
        )
        return float(f[idx[0]]) if len(idx) else None

    return {
        "true_first_3mm_s": crossing(xy, True),
        "pred_first_3mm_s": crossing(pred, f <= end),
        "true_delta_mm": (xy[-1] - c["start_mm"]).tolist(),
        "pred_delta_mm": (pred[-1] - c["start_mm"]).tolist() if end >= f[-1] else None,
        "name": name,
        "parameters": pars,
        "before_rmse_mm": float(np.sqrt(np.mean(err[before] ** 2))),
        "rmse_mm": float(np.sqrt(np.mean(err[after] ** 2))),
        "end_supported": bool(end >= f[-1]),
        "end_mm": pred[-1].tolist() if end >= f[-1] else None,
        "real_travel_mm": float(np.linalg.norm(xy[-1] - c["start_mm"])),
        "pred_travel_mm": float(np.linalg.norm(pred[-1] - c["start_mm"]))
        if end >= f[-1]
        else None,
    }


def main(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    clips = recordings()
    params = list(parameters())
    with ProcessPoolExecutor(workers, initializer=init, initargs=(clips,)) as pool:
        rows = list(pool.map(replay, itertools.product(clips, params), chunksize=6))
    save(out / "recordings.json", clips)
    (out / "forecasts.jsonl.gz").write_bytes(
        gzip.compress(
            ("\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n").encode(),
            mtime=0,
        )
    )
    by = {(r["name"], tuple(r["parameters"])): r for r in rows}

    def score(p, names):
        return float(np.mean([by[n, p]["rmse_mm"] for n in names]))

    # The two-dimensional residual tilt is bounded by the ruler quantization.
    # Include prefix agreement, so a model that rolls before commanded motion cannot win cheaply.
    ranked = sorted(
        params,
        key=lambda p: np.mean(
            [by[n, p]["rmse_mm"] + by[n, p]["before_rmse_mm"] for n in TRAIN]
        ),
    )
    test = [name for name in clips if name not in TRAIN]
    models = {"baseline": BASE, "best": ranked[0]}
    # Record alternative contact/transition models ranked on the same three tapes.
    ensemble = []
    for p in ranked:
        if not any(p[1:4] == q[1:4] for q in ensemble):
            ensemble.append(p)
        if len(ensemble) == 3:
            break
    result = {
        "training": TRAIN,
        "validation": test,
        "ensemble": ensemble,
        "results": {
            label: {
                "parameters": p,
                "train_mm": score(p, TRAIN),
                "validation_mm": score(p, test),
                "clips": {n: by[n, p] for n in clips},
            }
            for label, p in models.items()
        },
    }
    save(out / "fit.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    main(args.out, args.workers)
