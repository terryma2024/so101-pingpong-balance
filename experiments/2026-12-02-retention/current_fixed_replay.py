"""Test the moving-tape contact hypotheses on independent types of fixed-wrist records."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from current_motion_fit import BASE
from qualify_contact import cases
from train_camera_feedback import save

from sim.retention_contact import Contact
from sim.retention_env import RetentionEnv


def init():
    global ENV
    ENV = RetentionEnv()


def run(task):
    label, p, n, q, xy, v, horizon, bounds, spin = task
    dq = q - ENV.ref_pose
    grade = ENV.base_grade + [dq[4], -sum(dq[1:4])] + np.array(p[4:6])
    ENV.reset(
        seed=7,
        options={
            "group": "nominal",
            "joints_deg": q,
            "start_mm": xy,
            "velocity_mm_s": v,
            "contact": Contact(*p[:4]),
            "shape": p[6:9],
            "center_offset_m": p[9] if len(p) > 9 else 0.0,
            "grade_deg": grade,
            "spin_ratio": spin,
            "start_counts": [2089, 2344],
            "hold_counts": [2089, 2344],
            "horizon": horizon,
        },
    )
    while True:
        _, _, term, trunc, _ = ENV.step([0.0, 0.0])
        if term or trunc:
            break
    if not np.array_equal(ENV.enc, ENV.start):
        raise ValueError("wrist moved")
    duration = float(ENV.fall_s) if term else horizon
    return {
        "name": n,
        "model": label,
        "spin": spin,
        "held": not term,
        "duration_s": duration,
        "observed_s": bounds.tolist() if bounds is not None else [horizon],
    }


def main(out):
    flat = json.loads((out / "fit.json").read_bytes())["results"]["best"]["parameters"]
    curve = json.loads((out / "response.json").read_bytes())["selected"]
    specs = {
        "baseline": (*BASE, 0, 0, 0),
        "fit-plane": (*flat, 0, 0, 0),
        "fit-relief": curve,
    }
    tasks = [
        (label, p, n, q, xy, v, h, b, spin)
        for n, q, xy, v, h, b in cases()
        for label, p in specs.items()
        for spin in ((0, 1) if b is not None else (1,))
    ]
    with ProcessPoolExecutor(4, initializer=init) as pool:
        rows = list(pool.map(run, tasks))
    save(out / "fixed-records.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
