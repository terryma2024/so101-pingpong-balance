"""Fit the fifth-tick and release choices on disjoint paired CPU MuJoCo releases."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from archive_wrist_study import ROOT
from train_branch_choice import fit

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_pulse import PulseEnv
from sim.retention_sequence import OpeningPolicy, tree_action
from sim.train_retention_pulse import outcome


def training_cases(seed):
    yield from cases("dev5", 54, 9, True, release_seed=seed)
    source = ROOT / "evaluation/poses.manifest.json.gz"
    poses = json.loads(gzip.decompress(source.read_bytes()))["poses"]
    for c in cases("dev5", 54, 9, True, release_seed=seed + 1):
        if c["group"] == "combined":
            i = int(c["id"].split("-")[-1]) % len(poses)
            p = poses[i]
            yield dict(
                c,
                pose_index=i,
                options=dict(
                    c["options"], joints_deg=p["joints"], start_counts=p["counts"]
                ),
            )
    for c in cases("dev5", 54, 9, True, release_seed=seed + 2):
        if c["group"] == "combined" and c["options"].get("profile") == "right-low":
            yield c


def init(parent):
    global env, config
    env, config = PulseEnv(), parent


def collect(job):
    fold, case = job
    obs0 = None
    obs5 = None
    seconds, locked = [], []
    for start, pulse in [(0, 0), (1, 0), (1, 1)]:
        actor = OpeningPolicy(
            {"parent": config, "trees": [{"action": start}, {"action": pulse}]}
        )
        obs, _ = env.reset(
            seed=case["seed"],
            options=dict(case["options"], contact=Contact(*case["contact"])),
        )
        while True:
            action = (0, 0) if env.hold_reason else actor.step(obs)
            obs, _, fall, timeout, _ = env.step(
                action, start_pulse=actor.started == env.tick
            )
            if fall or timeout:
                break
        result = outcome(env)
        seconds.append(result["time_s"])
        locked.append(result["latched_low"])
        if start == 0:
            obs0 = actor.opening_inputs[0]
        elif obs0 != actor.opening_inputs[0]:
            raise ValueError("different observation before the opening choice")
        if start and not pulse:
            obs5 = actor.opening_inputs[1]
        if pulse and obs5 != actor.opening_inputs[1]:
            raise ValueError("different observation before the pitch choice")
    return {
        "fold": fold,
        "seed": case["seed"],
        "group": case["group"],
        "moving": case["moving"],
        "profile": case["options"].get("profile"),
        "pose": case.get("pose_index"),
        "x0": obs0,
        "x5": obs5,
        "seconds": seconds,
        "locked": locked,
    }


def example(row, features, indices):
    return {
        "features": features,
        "seconds": [row["seconds"][i] for i in indices],
        "locked": [row["locked"][i] for i in indices],
    }


def train(parent_path, seed, workers, out):
    raw = parent_path.read_bytes()
    parent = json.loads(raw)
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(fold, c) for fold in (0, 1) for c in training_cases(seed + fold * 20)]
    if len({c["seed"] for _, c in jobs}) != len(jobs):
        raise ValueError("overlapping training releases")
    with (
        ProcessPoolExecutor(workers, initializer=init, initargs=(parent,)) as pool,
        (out / "train.jsonl").open("x") as f,
    ):
        rows = []
        for row in pool.map(collect, jobs, chunksize=2):
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
    late = fit([example(r, r["x5"], [1, 2]) for r in rows if r["fold"] == 0])
    first = []
    for r in rows:
        if r["fold"] == 1 and r["x0"] is not None:
            branch = 1 + (tree_action(late, r["x5"]) if r["x5"] is not None else 0)
            first.append(example(r, r["x0"], [0, branch]))
    early = fit(first)
    config = {
        "kind": "opening-pulse-v1",
        "seed": seed,
        "parent_sha256": hashlib.sha256(raw).hexdigest(),
        "parent": parent,
        "trees": [early, late],
    }
    (out / "policy.json").write_text(json.dumps(config, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    train(args.parent, args.seed, args.workers, args.out)
