"""Apply the frozen wrist brake on fresh launches with optical pose differences and refitted surfaces."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from fit_outline_paths import PREVIOUS
from right_side_paths import EARLY, RIGHT
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import EDGE
from train_outline_brake import handover
from train_printed_feedback import spec


def main(out, workers):
    fit = json.loads((out / "observed-grade-fit.json").read_bytes())
    rec = json.loads((out / "observed-grade-records.json").read_bytes())
    coordinate = json.loads((out / "outline-fit.json").read_bytes())
    grade = json.loads((out / "relative-grade.json").read_bytes())
    servo = json.loads((PREVIOUS / "roll-servo.json").read_bytes())
    base = json.loads(EDGE.read_bytes())
    cfg = json.loads((out / "brake.json").read_bytes())

    def rank(i):
        missed = sum(not v for v in fit["passed"][i].values())
        rmse = [
            fit["metrics"][i][n + "/" + b][1]
            for n in (RIGHT, EARLY)
            for b in ("cpu", "gpu")
        ]
        return missed, max(rmse) + 0.5 * float(np.mean(rmse))

    ids = sorted(fit["check"], key=rank)[:2]
    maps = coordinate["wrist_maps"]
    p = np.array(grade[EARLY]["fits"][0]["pose"])
    maps[EARLY] = dict(
        maps[EARLY],
        rotation=cv2.Rodrigues(p[:3])[0].tolist(),
        translation=p[3:].tolist(),
    )
    rng = np.random.default_rng(592519)
    jobs, rejected = [], []
    for j in range(4):
        for n in (RIGHT, EARLY):
            for count in (1, 3):
                c, ok = handover(
                    n,
                    count,
                    j % 2 == 1,
                    int(rng.integers(2**29)),
                    maps[n],
                    servo["local"],
                    float(rng.uniform(0.85, 1.15)),
                )
                if not ok:
                    rejected.append({"name": n, "count": count, "frames": c["frames"]})
                    continue
                spin = float(rng.uniform())
                delay = int(rng.integers(3))
                for i in ids:
                    params = list(fit["models"][i])
                    params[4:6] = (
                        np.array(params[4:6])
                        + rec[n].get("observed_grade_delta", [0, 0])
                    ).tolist()
                    jobs.append((c, params, i, spin, delay))
    save(
        out / "optical-inputs.json",
        {
            "cases": spec(jobs),
            "models": ids,
            "rejected": rejected,
            "all_nine": [i for i in ids if i in fit["accepted"]],
        },
    )
    rows = paired(jobs, [("fixed", None), ("base", base), ("brake", cfg)], 300, workers)
    write_rows(out / "optical-control.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    main(a.out, a.workers)
