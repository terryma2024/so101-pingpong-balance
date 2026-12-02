"""Compare conditional, open-loop and one-stage controls on the frozen calibrated takeovers."""

import argparse
from pathlib import Path

import numpy as np
from check_response_long import saved_cases
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_return_axis import read
from train_wrist_response import base, constant

from sim.retention_wrist_response import STROKES


def main(out, workers):
    cfg = read(out / "policy.json")
    policy = cfg["wrist_response"]
    zeros = [{"action": 0} for _ in STROKES]
    cells = [load(out / f"train-{k}.jsonl.gz") for k in ("side", "wrist")]
    scores = np.array(
        [
            [
                np.mean([r["seconds"][i] - r["seconds"][0] for r in rs])
                for i in range(len(STROKES) ** 2)
            ]
            for rs in cells
        ]
    )
    risk = np.array([r["low"] for rs in cells for r in rs]).any(0)
    winner = int(
        np.where(risk, -np.inf, scores.mean(0) + 0.65 * scores.min(0)).argmax()
    )
    i, j = divmod(winner, len(STROKES))
    pol = [
        ("base", base()),
        ("constant", constant(i, j)),
        ("first", dict(cfg, wrist_response=dict(policy, second=zeros))),
        ("second", dict(cfg, wrist_response=dict(policy, first={"action": 0}))),
        ("full", cfg),
    ]
    save(
        out / "ablation-control.json",
        {"constant": [i, j], "training_gains": scores[:, winner].tolist()},
    )
    cs, start = saved_cases(out)
    write_rows(
        out / "ablation-60.jsonl.gz", paired(cs, pol, 60, workers, initialize=start)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
