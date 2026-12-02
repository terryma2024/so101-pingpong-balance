"""Compare roll and pitch under the calibrated roll drive at an observed push and a separate takeover."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_printed_axes import paired_axes
from right_side_paths import EARLY
from rolling_video import DATA
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import EDGE
from train_printed_feedback import spec


def early_anchor(count, window, seed):
    with np.load(DATA / (EARLY + ".npz")) as z:
        t = z["wrist_host_s"] - z["action_start_host_s"]
        xy = z["wrist_silhouette_mm"]
        prefix = np.flatnonzero((t - 0.04 >= 0.80) & np.isfinite(xy).all(1))[:count]
        mt = z["host_s"] - z["action_start_host_s"]
        valid = (mt >= 0.80) & (mt <= t[prefix[-1]] + 0.01)
        enc = np.stack([z["present"], z["pitch_present"]], axis=1)
        goal = np.stack([z["goal"], z["pitch_goal"]], axis=1)
        if np.any(enc[valid] != [2089, 2354]) or np.any(goal[valid, 1] != 2356):
            raise ValueError("unstable historical wrist")
        q = z["launch_q_deg"].copy()
        q[4] += (2089 - z["launch_raw"]) * 360 / 4095
    now = t[prefix[-1]]
    dt = t[prefix] - now
    v = np.polyfit(dt[-window:], xy[prefix][-window:], 1)[0]
    pos = xy[prefix[-1]] + 0.04 * v
    sel = np.flatnonzero(mt <= now)
    last = sel[-1]
    # Only the counterfactual takeover register starts at the ordinary upper
    # limit. The prefix contains actual historical targets and optical timing.
    clock = np.r_[mt[sel] - now, 0.0]
    encs = np.vstack([enc[sel], enc[last]])
    goals = np.vstack([goal[sel], [goal[last, 0], 2354]])
    keep = clock >= dt[0] - 0.12
    return {
        "name": EARLY,
        "radius": float(np.linalg.norm(pos)),
        "q": q.tolist(),
        "initial": enc[last].tolist(),
        "motor": enc[last].tolist(),
        "goal": goals[-1].tolist(),
        "velocity": v.tolist(),
        "position": pos.tolist(),
        "seen_t": (dt - 0.04).tolist(),
        "received_t": dt.tolist(),
        "seen_xy": xy[prefix].tolist(),
        "motor_t": clock[keep].tolist(),
        "motor_xy": encs[keep].tolist(),
        "goal_xy": goals[keep].tolist(),
        "warm_ticks": int(-dt[0] * 30),
        "camera_seed": int(seed),
        "frames": prefix.tolist(),
        "receipt_s": float(now),
        "observed_pitch_goal": 2356,
        "window": window,
    }


def main(out, workers, combined, original=False):
    cfg = json.loads((out / "stroke.json").read_bytes())
    ref = json.loads(EDGE.read_bytes())
    servo = json.loads((out / "roll-servo.json").read_bytes())["local"]
    val = json.loads((out / "validation.json").read_bytes())
    if combined:
        fit = json.loads((out / "three-fit.json").read_bytes())
        if not fit["accepted"]:
            print("no nine-record physics")
            return
        model = fit["accepted"][0]
    else:
        fit = json.loads((out / "fit.json").read_bytes())
        model = val["held_models"][0]
    prefix = "nine" if combined else "local"
    p = fit["models"][model]
    matched = [c for c in val["cases"] if c["model"] == val["held_models"][0]]
    cases = []
    for j, case in enumerate(matched):
        right = dict(case["anchor"], roll_parameters=servo)
        n = 3 + j % 2
        early = dict(
            early_anchor(n, 3 + j % 2, case["anchor"]["camera_seed"]),
            roll_parameters=servo,
        )
        cases.extend((c, p, model, case["spin"], case["delay"]) for c in (right, early))
    if not original:
        save(
            out / (prefix + "-motor-inputs.json"),
            {"model": model, "cases": spec(cases)},
        )
    rows = paired_axes(
        cases, ref if original else cfg, workers, reference=None if original else ref
    )
    for row in rows:
        row["source"] = cases[row["draw"]][0]["name"]
    filename = "-original-axes.jsonl.gz" if original else "-axes.jsonl.gz"
    write_rows(out / (prefix + filename), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--combined", action="store_true")
    p.add_argument("--original", action="store_true")
    args = p.parse_args()
    main(args.out, args.workers, args.combined, args.original)
