"""Restart from the final prefix exposure and test wrist feedback on prefix-conditioned physics."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from fit_interior_tilt import LIFTED, records
from recorded_takeover import CAMERA_DELAY
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE, archive
from train_projected_roll import anchor


def make_anchor(name, record, prefix, window):
    if name == LIFTED:
        a = anchor()
        initial, motor, goal = a["initial"], a["motor"], a["goal"]
    else:
        opt = archive()[name]
        initial = motor = opt["start_counts"]
        goal = opt["hold_counts"]
    t = np.array([0, *record["times"]])
    xy = np.array([record["pos"], *record["xy"]])[t <= prefix]
    t = t[t <= prefix]
    t0 = t[-1]
    t = t - t0
    velocity = np.polyfit(t[-window:], xy[-window:], 1)[0]
    position = xy[-1] + CAMERA_DELAY * velocity
    return {
        "name": name,
        "q": record["q"],
        "initial": initial,
        "motor": motor,
        "goal": goal,
        "radius": float(np.linalg.norm(position)),
        "position": position.tolist(),
        "velocity": velocity.tolist(),
        "seen_t": (t - CAMERA_DELAY).tolist(),
        "received_t": t.tolist(),
        "seen_xy": xy.tolist(),
        "motor_t": [t[0], 0.0],
        "motor_xy": [motor, motor],
        "goal_xy": [goal, goal],
        "warm_ticks": min(int(-t[0] * 30), 18),
        "camera_seed": 720913,
        "window": window,
        "exposure_s": t0,
        "received_s": t0 + CAMERA_DELAY,
    }


def main(out, workers):
    rec = records()
    primary = json.loads((out / "primary.json").read_bytes())["seed"]
    base = json.loads(EDGE.read_bytes())
    cfg = json.loads((out / f"projection-{primary}.json").read_bytes())
    fit = json.loads((out / "grade-forecast.json").read_bytes())
    draws = []
    meta = []
    starts = []
    for row in fit["results"]:
        name = row["record"]
        for window in (3, 4):
            c = make_anchor(name, rec[name], row["prefix"], window)
            starts.append(c)
            for model, spin, delay in itertools.product(
                ("0/0", row["selected"]), (0, 1), (0, 2)
            ):
                draws.append((c, fit["models"][model], model, spin, delay))
                meta.append(
                    {
                        "record": name,
                        "prefix": row["prefix"],
                        "window": window,
                        "grade_id": model,
                        "spin": spin,
                        "delay": delay,
                    }
                )
    results = paired(
        draws,
        [("hold-register", None), ("base", base), ("projected", cfg)],
        12,
        workers,
    )
    write_rows(
        out / "prefix-control.jsonl.gz",
        [dict(row, **meta[j // 3]) for j, row in enumerate(results)],
    )
    save(out / "prefix-starts.json", starts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
