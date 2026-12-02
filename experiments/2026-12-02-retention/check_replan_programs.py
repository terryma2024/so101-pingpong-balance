"""Measure attainable retention on new releases with hindsight choice of ordinary wrist programs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_release_displacement import noise_limit
from train_return_axis import hard, read
from train_visual_replan import PRIOR

from sim import eval_retention as ev
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_replan import COMMANDS, ReleaseDisplacement


class Program(EdgePulseFeedback):
    def __init__(self, config):
        super().__init__(config)
        self.blocks = config["blocks"]
        self.begin = config["begin"]
        self.detector = (
            ReleaseDisplacement(
                {
                    "right_mm": config["threshold"],
                    "duration_ticks": 1,
                    "left_right": [0, 0],
                }
            )
            if self.begin == "observed"
            else None
        )

    def step(self, obs):
        tick = self.tick
        act = super().step(obs)
        begin = self.begin
        if self.detector is not None:
            self.detector.apply(tick, obs, act)
            begin = self.detector.triggered
        if (
            begin is not None
            and begin <= tick < 32
            and self.started is None
            and not self.entry_brake
            and 0 <= obs[8] <= 0.20
            and obs[9] > 0
        ):
            for j, value in enumerate(COMMANDS[self.blocks[tick // 8]]):
                if value is not None:
                    act[j] = value
        return act


def initialize(programs):
    ev.init_worker([("base", PRIOR)], True)
    base = read(PRIOR)
    for k, program in programs.items():
        ev.PULSES[k] = Program, dict(base, **program)
        ev.PREPARATIONS[k] = base["empty_wrist_directions"]


def main(out, workers, timing):
    starts = (4, "observed") if timing else (0, 8)
    stem = "program-timing" if timing else "program"
    seed = 360713
    rng = np.random.default_rng(836297)
    patterns = {(a, a, a, a) for a in range(1, len(COMMANDS))}
    while len(patterns) < 48:
        patterns.add(tuple(map(int, rng.integers(len(COMMANDS), size=4))))
    threshold = float(np.ceil(noise_limit()[0] * 10) / 10) if timing else None
    programs = {
        f"{start}-{i}": {
            "begin": start,
            "blocks": p,
            **({"threshold": threshold} if start == "observed" else {}),
        }
        for i, p in enumerate(sorted(patterns))
        for start in starts
    }
    save(
        out / ("program-timing-inputs.json" if timing else "programs.json"),
        {"seed": seed, "programs": programs},
    )
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(programs,)
    ) as pool:
        cases = hard(seed, 72, 60)
        if timing:
            baseline = load(out / "program-base.jsonl.gz")
        else:
            baseline = list(pool.map(ev.run_one, [(c, "base") for c in cases]))
            write_rows(out / "program-base.jsonl.gz", baseline)
        missed = {r["id"] for r in baseline if r["time_s"] < 60 or r["latched_low"]}
        short = [
            (c, k) for c in hard(seed, 72, 6) if c["id"] in missed for k in programs
        ]
        rows = list(pool.map(ev.run_one, short, chunksize=3))
        write_rows(out / f"{stem}-screen.jsonl.gz", rows)
        cases_by_id = {c["id"]: c for c in cases}
        jobs = [
            (cases_by_id[r["id"]], r["policy"])
            for r in rows
            if r["time_s"] >= 6 and not r["latched_low"]
        ]
        long = list(pool.map(ev.run_one, jobs, chunksize=2))
        write_rows(out / f"{stem}-check.jsonl.gz", long)
    full = {r["id"] for r in baseline if r["id"] not in missed}
    result = {
        "baseline": len(full),
        "failed_ids": sorted(missed),
        "long_checked": len(long),
    }
    for start in starts:
        rescues = {
            r["id"]
            for r in long
            if programs[r["policy"]]["begin"] == start
            and r["time_s"] >= 60
            and not r["latched_low"]
        }
        result[str(start)] = {"rescued": sorted(rescues), "total": len(full | rescues)}
    save(out / f"{stem}-summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--timing", action="store_true")
    args = p.parse_args()
    main(args.out, args.workers, args.timing)
