"""Replay the eight trajectories found on dev4 on independent difficult dev5 releases."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from search_single_pulse import run

from sim.retention_pulse import PulseEnv

ROOT = Path(__file__).resolve().parent


def init():
    global env
    env = PulseEnv()


def replay(job):
    case, previous = job
    seconds, latched = run(env, case, np.array(previous["sequence"]), 60.0)
    return {
        "case": case["id"],
        "training_example": previous["id"],
        "full60": bool(seconds >= 60 and not latched),
        "time_s": seconds,
        "latched_low": latched,
    }


if __name__ == "__main__":
    catalog = json.loads(
        (ROOT / "evaluation/loaded-pulse-feasibility.json").read_text()
    )
    saved = [r for r in catalog if r["seconds"] == 60.0 and not r["latched_low"]]
    cases = json.loads(
        gzip.decompress(
            (ROOT / "launch-pulse-policy/dev.manifest.json.gz").read_bytes()
        )
    )["cases"]
    jobs = [(c, seq) for c in cases if c["group"] == "combined" for seq in saved]
    with ProcessPoolExecutor(6, initializer=init) as pool:
        for r in pool.map(replay, jobs):
            print(json.dumps(r, allow_nan=False), flush=True)
