"""Paired rollouts with fixed outer grade and alternative ruler-compatible relief."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from roll_authority_policy import ROOT

from sim.eval_retention import init_worker, run_one
from sim.retention_contact import Contact
from sim.retention_pulse import PulseEnv


def init():
    global geometry
    geometry = PulseEnv()
    init_worker(
        [("v5", str(ROOT / "launch-pulse-policy/s1-12.json"))], single_pulse=True
    )


def replay(job):
    case, factor, chord, policy = job
    options = case["options"]
    geometry.reset(
        seed=case["seed"], options=dict(options, contact=Contact(*case["contact"]))
    )
    adjusted = dict(
        options,
        grade_deg=geometry.grade.tolist(),
        profile_scale=options["profile_scale"] * factor,
        chord_fraction=chord,
    )
    row = run_one((dict(case, options=adjusted), policy))
    row.update(relief_factor=factor, chord=chord)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cases = json.loads(
        gzip.decompress(
            (ROOT / "launch-pulse-policy/dev.manifest.json.gz").read_bytes()
        )
    )["cases"]
    jobs = (
        (c, factor, chord, policy)
        for c in cases
        if c["options"].get("profile") == "right-low"
        for factor in (0.5, 0.75, 1.0, 1.25, 1.5)
        for chord in (0, 1)
        for policy in ("v5", "fixed", "rule")
    )
    with args.out.open("x") as f, ProcessPoolExecutor(18, initializer=init) as pool:
        for r in pool.map(replay, jobs, chunksize=3):
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
