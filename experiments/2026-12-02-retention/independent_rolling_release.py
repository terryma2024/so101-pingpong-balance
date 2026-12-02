"""Transfer the frozen models and controllers to a November 28 fall excluded from this study."""

import argparse
import gzip
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_rolling_paths import init, predict, record
from recorded_takeover import CAMERA_DELAY, init_worker
from train_camera_feedback import save
from train_rolling_feedback import simulate

from sim.retention_env import DATA
from sim.retention_forecast import fit_velocity


def main(out, workers):
    name = "static-right-onset"
    meta = json.loads((DATA / f"{name}.json").read_bytes())
    with (
        np.load(DATA / f"{name}.npz") as z,
        np.load(DATA / "nov30-paired-hold-real.npz") as ref,
    ):
        det = z["det"]
        proj = (
            np.column_stack((det[:, :2], np.ones(len(det))))
            @ z["centroid_homography"].T
        )
        xy = 10 * (
            proj[:, :2] / proj[:, 2:]
            + [0, z["centroid_w_offset_cm"]]
            - z["physical_zero_cm"]
        )
        t = z["wrist_host_s"] - z["operator_enter_host_s"]
        keep = (
            (det[:, 3] > 0)
            & np.isfinite(xy).all(1)
            & (t >= meta["first_clear_wrist_s"])
        )
        t, xy = t[keep], xy[keep]
        q = z["pose_deg"]
        motor = ref["launch_roll_pitch_counts"] + np.rint(
            (q - ref["launch_q_deg"])[[4, 3]] * 4095 / 360
        ).astype(int)
        hold = np.array([ref["goal"][0], ref["pitch_goal"][0]]) + np.rint(
            (z["hold_deg"] - ref["launch_hold_goal_deg"])[[4, 3]] * 4095 / 360
        ).astype(int)
    origin = meta["early_velocity_fit_to_s"]
    prefix = t <= origin
    v = fit_velocity(t[prefix], xy[prefix], 1.0)
    np.testing.assert_allclose(v, meta["early_linear_velocity_mm_s"], atol=1e-7)
    np.testing.assert_allclose(xy[0], meta["first_clear_xy_mm"], atol=1e-7)
    t = t - origin
    bounds = (
        np.array([meta["last_frame_at_edge_s"], meta["first_frame_beyond_edge_s"]])
        - origin
    )
    r = record(q, xy[prefix][-1], v, t, xy, bounds, meta["last_scored_s"] - origin)
    init({name: r})
    with gzip.open(out / "refined/sweep.json.gz") as f:
        rows = json.load(f)["candidates"]
    models = {
        row["id"]: row["physics"]
        for row in rows
        if row.get("fixed_pass") and all(row["fixed_pass"].values())
    }
    models["flat"] = [0.08, 0.00035, 0.0008, 0.002, 0, 0, 0, 0, 0, 0]
    paths = {
        key: [predict((name, p, s), full=True) for s in (0.0, 1.0)]
        for key, p in models.items()
    }
    # For the intervention only, align physical motion to host arrival, leaving the
    # evaluator above on the original third-party camera-relative scoring clock.
    a = {
        "name": name,
        "radius": float(np.linalg.norm(xy[prefix][-1])),
        "q": q.tolist(),
        "initial": motor.tolist(),
        "motor": motor.tolist(),
        "goal": hold.tolist(),
        "velocity": v.tolist(),
        "position": (xy[prefix][-1] + CAMERA_DELAY * v).tolist(),
        "seen_t": (t[prefix] - CAMERA_DELAY).tolist(),
        "received_t": t[prefix].tolist(),
        "seen_xy": xy[prefix].tolist(),
        "motor_t": [float(t[0]), 0.0],
        "motor_xy": [motor.tolist()] * 2,
        "goal_xy": [hold.tolist()] * 2,
        "warm_ticks": int(-t[0] * 30),
    }
    policy = json.loads((out / "cross-backend-policy.json").read_bytes())
    tasks = [
        (a, p, m, spin, lag, lab, c, 60.0)
        for m, p in models.items()
        for spin, lag in itertools.product((0.0, 1.0), (0, 1, 2))
        for lab, c in (("hold-register", None), ("parent", None), ("selected", policy))
    ]
    with ProcessPoolExecutor(workers, initializer=init_worker) as pool:
        results = list(pool.map(simulate, tasks, chunksize=2))
    save(
        out / "independent-release.json",
        {
            "physics_record": r,
            "control_start": a,
            "reference": paths,
            "interventions": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    main(args.out, args.workers)
