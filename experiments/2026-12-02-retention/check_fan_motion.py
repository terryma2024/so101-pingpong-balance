"""Compare recorded rigid wrist motion with the fan-plane rotation reconstructed by the side camera."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from types import MethodType

import check_moving_paths as replay
import fit_interior_tilt as still
import numpy as np
from fit_rest_return import MOVING, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save

COUNT_DEG = 360 / 4095


@lru_cache
def camera_grade(name):
    rows = json.loads((MOVING / "moving-side.json").read_bytes())[name]["rows"]
    t = np.array([r["t"] - 0.04 for r in rows])
    g = np.array([r["grade_deg"] for r in rows])
    # Three-frame centered median limits single-frame jitter in this offline diagnostic.
    smooth = np.stack(
        [np.median(g[max(0, j - 1) : j + 2], axis=0) for j in range(len(t))]
    )
    return t, smooth - np.median(smooth[(t >= -0.9) & (t <= -0.4)], axis=0)


def impose_optical(world):
    def move(w, goal):
        t, g = camera_grade(w.capture_source)
        now = w.capture_start + (w.tick + 1) / 30
        # Convert the two relative grades to equivalent roll and pitch at the wrist.
        a = np.array([np.interp(now, t, v) for v in g.T])
        init = np.array([np.interp(w.capture_start, t, v) for v in g.T])
        return w.start + (a - init) * [1, -1] / COUNT_DEG - w.enc

    world._wrist_motion = MethodType(move, world)


def main(out):
    fit = json.loads((out / "excursion-fit.json").read_bytes())
    ids = ["1", fit["selected"]]
    tracks = records()
    angles = {}
    for n in tracks:
        t, g = camera_grade(n)
        mt, enc = replay.registers(n)
        first = np.median(enc[(mt >= -0.9) & (mt <= -0.4)], axis=0)
        rigid = np.stack([np.interp(t, mt, v) for v in enc.T], axis=1) - first
        use = (t >= 0) & (t <= 1.45)
        residual = (g - rigid * [COUNT_DEG, -COUNT_DEG])[use]
        angles[n] = {
            "frames": int(use.sum()),
            "rmse_deg": np.mean(residual**2, axis=0) ** 0.5,
            "peak_deg": np.max(abs(residual), axis=0),
        }
        angles[n] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in angles[n].items()
        }
    save(out / "fan-angles.json", angles)
    jobs = [(c, fit["models"][k], k, 0, r) for c, r in tracks.values() for k in ids]
    still.init()
    gp = replay.gpu(jobs, prepare, impose_optical)
    rows = []
    for j, b in zip(jobs, gp, strict=True):
        a = replay.cpu(j, prepare, impose_optical)
        for x in [a, b]:
            x["segments"] = metrics(x, j[-1])
        rows.append({"name": j[0]["name"], "model": j[2], "cpu": a, "gpu": b})
    write_rows(out / "fan-optical-paths.jsonl.gz", rows)
    # MJWarp refreshes friction each integration substep. Check that numerical
    # choice independently of the camera registration or the contact parameters.
    cadence = []
    for every in (1, 2, 4):

        def setup(job, interval=every):
            world = prepare(job)
            world.contact_update_substeps = interval
            return world

        for job in jobs:
            row = replay.cpu(job, setup)
            row["segments"] = metrics(row, job[-1])
            cadence.append(
                {"name": job[0]["name"], "model": job[2], "substeps": every, **row}
            )
    write_rows(out / "contact-cadence.jsonl.gz", cadence)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
