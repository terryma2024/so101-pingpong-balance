"""Replay five distinct archived SO101 poses at one identical command on matched release scenes."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sim.eval_retention import SPLITS, cases, init_worker, run_one
from sim.retention_env import DATA

ROOT = Path(__file__).resolve().parent
CAPTURES = (
    (
        "nov30-continuous-right-real",
        "launch_q_deg",
        "launch_hold_goal_deg",
        "launch_roll_pitch_counts",
    ),
    (
        "nov30-finish-real",
        "launch_q_deg",
        "launch_hold_goal_deg",
        "launch_roll_pitch_counts",
    ),
    ("nov30-finish-right8-hil", "launch_q_deg", "launch_hold_goal_deg", "encoder"),
    (
        "nov30-paired-hold-real",
        "launch_q_deg",
        "launch_hold_goal_deg",
        "launch_roll_pitch_counts",
    ),
    (
        "nov30-paired-restart-hil",
        "hold_launch_q_deg",
        "hold_launch_hold_goal_deg",
        "hold_start",
    ),
)


def scenarios():
    poses = []
    goal = None
    for name, qkey, gkey, ckey in CAPTURES:
        path = DATA / (name + ".npz")
        with np.load(path) as data:
            hold = data[gkey]
            counts = data[ckey].reshape(-1, 2)[0]
            if goal is not None and not np.array_equal(hold, goal):
                raise ValueError("different measured holding command")
            goal = hold
            poses.append(
                {
                    "source": name,
                    "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "joints": data[qkey].tolist(),
                    "counts": counts.tolist(),
                }
            )
    if len({tuple(p["joints"]) for p in poses}) != 5:
        raise ValueError("expected five distinct encoder poses")
    SPLITS["pose-study"] = 539173
    releases = []
    for c in cases("pose-study", 12, 60, True):
        if c["group"] not in ("repeatability", "combined"):
            continue
        k = int(c["id"].split("-")[-1])
        base = dict(c["options"], pitch_delay_ticks=(k // 4 + k % 4) % 3)
        if c["group"] == "combined":
            base["profile"] = ("tip-low", "right-low", "left-low", None)[k % 4]
        for i, p in enumerate(poses):
            opt = dict(base, joints_deg=p["joints"], start_counts=p["counts"])
            releases.append(
                dict(c, id=f"{c['id']}-p{i}", options=opt, base_id=c["id"], pose=i)
            )
    return {"poses": poses, "command_deg": goal.tolist(), "cases": releases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--policy", action="append", default=[], metavar="LABEL=FILE")
    parser.add_argument("--skip-baselines", action="store_true")
    a = parser.parse_args()
    controllers = [p.split("=", 1) for p in a.policy]
    labels = ([] if a.skip_baselines else ["fixed", "rule"]) + [
        p for p, _ in controllers
    ]
    if not labels or len(labels) != len(set(labels)):
        parser.error("need distinct policy labels")
    manifest = scenarios()
    manifest.update(
        labels=labels,
        controllers={
            p: hashlib.sha256(Path(f).read_bytes()).hexdigest() for p, f in controllers
        },
    )
    a.out.with_suffix(".manifest.json.gz").write_bytes(
        gzip.compress(json.dumps(manifest).encode(), mtime=0)
    )
    jobs = [(c, p) for c in manifest["cases"] for p in labels]
    with (
        ProcessPoolExecutor(
            a.workers, initializer=init_worker, initargs=(controllers, True)
        ) as pool,
        a.out.open("x") as f,
    ):
        for r in pool.map(run_one, jobs):
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
