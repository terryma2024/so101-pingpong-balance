"""Extend a prespecified stratified dev5 subsample to 300 seconds on reference physics."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import train_endpoint
from roll_authority_policy import ROOT

from sim.eval_retention import init_worker, run_one


def manifest():
    cases = json.loads(
        gzip.decompress(
            (ROOT / "launch-pulse-policy/dev.manifest.json.gz").read_bytes()
        )
    )["cases"]
    selected = []
    for cell in range(10):
        block = [c for c in cases if int(c["id"].split("-")[1]) == cell]
        rng = np.random.default_rng([602122, cell])
        for i in sorted(rng.choice(len(block), 6, replace=False)):
            case = block[i]
            selected.append(dict(case, options=dict(case["options"], horizon=300.0)))
    return selected


def init(endpoint, sequence):
    global sequence_digest
    sequence_digest = None
    tree = json.loads(endpoint.read_text())["tree"]
    train_endpoint.init(tree, train_endpoint.Choice)
    controllers = [("v5", str(ROOT / "launch-pulse-policy/s1-12.json"))]
    if sequence is not None:
        controllers.append(("sequence", str(sequence)))
        sequence_digest = hashlib.sha256(sequence.read_bytes()).hexdigest()
    init_worker(controllers, True)


def long_run(job):
    c, label = job
    if label == "endpoint2":
        return dict(train_endpoint.replay(c), policy=label)
    result = run_one((c, label))
    if label == "sequence":
        result["policy_sha256"] = sequence_digest
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--endpoint", type=Path, required=True)
    p.add_argument("--sequence-only", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    candidates = (
        ["sequence"] if args.sequence_only else ["endpoint2", "v5", "fixed", "rule"]
    )
    jobs = ((c, label) for c in manifest() for label in candidates)
    with (
        args.out.open("x") as out,
        ProcessPoolExecutor(
            args.workers, initializer=init, initargs=(args.endpoint, args.sequence_only)
        ) as pool,
    ):
        for row in pool.map(long_run, jobs):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
