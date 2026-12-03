"""Compare early bounded wrist strokes at each calibrated held-out release and trace observed response."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from check_tip_mobility import tip_scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate
from train_return_axis import read
from train_surveyed_lift import inputs, jobs, run_trace

from sim import eval_retention as ev


class OrdinaryStroke:
    def __init__(self, parameters):
        self.start, self.length, self.roll, self.pitch = parameters
        self.tick = 0
        self.started = None

    def step(self, obs):
        tick = self.tick
        self.tick += 1
        if self.start <= tick < self.start + self.length and obs[9] > 0:
            return self.roll, self.pitch
        return 0, 0


def start(config, bank):
    initialize({"active": config})
    ev.PULSES.update({k: (OrdinaryStroke, v) for k, v in bank.items()})


def main(out, workers):
    base, motors, _ = inputs(out)
    chosen = read(out / "matched-control-selection.json")
    curves = load(out / "loss-refined-tracks.jsonl.gz")
    poses = read(out.parent / "position-opening6/loaded-poses.json")
    clips = {
        c["repeat"]: c
        for c in read(out.parent / "cross-profile6/clips.json")
        if c["measured_profile"] == "tip-low"
    }
    bank = read(out / "refined-surfaces.json")
    motions = {
        f"{s}-{l}-{r}-{p}": [s, l, r, p]
        for s, l, r, p in product((0, 6), (4, 12, 24), (-1, 0, 1), (-1, 0, 1))
        if r or p
    }
    work = []
    for tr in (1, 2):
        fold = chosen[str(tr)]
        cases = [
            tip_scene(clips[r["repeat"]], r, bank[r["key"]], poses, 60)
            for r in curves
            if r["repeat"] != tr and r["key"] in fold["test_shapes"]
        ]
        work.extend(
            jobs(
                cases,
                {"selected": fold["preparation"]},
                motors,
                ["active", "fixed", *motions],
            )
        )
    with ProcessPoolExecutor(
        workers, initializer=start, initargs=(base, motions)
    ) as pool:
        rows = list(pool.map(evaluate, work, chunksize=4))
    write_rows(out / "matched-authority.jsonl.gz", rows)
    assert all(r["admitted"] and not r["latched_low"] for r in rows)
    traces = [run_trace(j, base) for j in work if j[2] == "active"]
    write_rows(out / "matched-traces.jsonl.gz", traces)
    data = []
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["policy"]] = r["time_s"]
    for tr in traces:
        p = np.array(tr["path"])
        limit = tr["stop_s"] if tr["stop_s"] is not None else p[-1, 0]
        pre = p[p[:, 0] <= limit + 1e-6]
        enc = np.rint(pre[:, 5:7])
        goal = pre[:, 7:9]
        scores = by[tr["id"]]
        winner = max(scores, key=scores.get)
        data.append(
            {
                "id": tr["id"],
                "before_stop_s": float(limit),
                "true40_s": tr["true40_s"],
                "stop": tr["reason"],
                "fixed_s": scores["fixed"],
                "active_s": scores["active"],
                "best": winner,
                "best_s": scores[winner],
                "read_travel": np.abs(enc - enc[0]).max(axis=0).tolist(),
                "goal_travel": np.abs(goal - goal[0]).max(axis=0).tolist(),
            }
        )
    save(out / "matched-authority.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=18)
    a = p.parse_args()
    main(a.out, a.workers)
