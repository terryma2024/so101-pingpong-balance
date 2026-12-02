"""Fit a delayed ordinary-wrist action choice to paired CPU MuJoCo returns."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from archive_wrist_study import OUT, read_rows
from preposition_study import write
from train_branch_choice import fit

from sim.eval_retention import cases
from sim.retention_contact import Contact
from sim.retention_correction import DIRECTIONS, CorrectionFeedback
from sim.retention_pulse import PulseEnv
from sim.train_retention_pulse import outcome

SEEDS = (5784301, 8273601, 3161851)
PREVIOUS = OUT / "prepared-feedback6"


def draws(seed):
    regular = list(cases("dev6", 36, 9, True, release_seed=seed))
    easy = list(cases("dev6-mobile", 12, 9, True, release_seed=seed + 1))
    hard = [
        c
        for c in cases("dev6", 72, 9, True, release_seed=seed + 2)
        if c["group"] == "combined"
    ]
    return [*regular, *easy, *hard]


def init(parameters):
    global env, gains
    env, gains = PulseEnv(), parameters


def paired(case):
    options = dict(
        case["options"],
        empty_wrist_directions=[0, -1],
        contact=Contact(*case["contact"]),
    )
    features = None
    times = []
    locked = []
    for branch in range(len(DIRECTIONS)):
        controller = CorrectionFeedback(
            {"parameters": gains, "tree": {"action": branch}}
        )
        obs, _ = env.reset(seed=case["seed"], options=options)
        while True:
            action = (0, 0) if env.hold_reason else controller.step(obs)
            obs, _, fell, truncated, _ = env.step(action)
            if fell or truncated:
                break
        if branch == 0:
            features = controller.features
        elif controller.features != features:
            raise RuntimeError("paired actions diverged before the camera decision")
        r = outcome(env)
        if r["pulse_tick"] is not None or r["low_ticks"]:
            raise RuntimeError("ordinary correction violated the ordinary pitch range")
        times.append(r["time_s"])
        locked.append(r["latched_low"])
    return {
        "seed": case["seed"],
        "group": case["group"],
        "moving": case["moving"],
        "profile": case["options"].get("profile"),
        "features": features,
        "seconds": times,
        "locked": locked,
    }


def train(n, out, workers):
    out.mkdir(exist_ok=True, parents=True)
    parent = PREVIOUS / f"gain{n}.json"
    config = json.loads(parent.read_bytes())
    seed = SEEDS[n - 1]
    manifest = draws(seed)
    log = out / f"train{n}.jsonl"
    old = read_rows(log) if log.exists() else []
    if [r["seed"] for r in old] != [c["seed"] for c in manifest[: len(old)]]:
        raise ValueError("training release order differs")
    source_digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    settings = {
        "seed": seed,
        "parent_sha256": source_digest,
        "horizon": 9,
        "directions": list(map(list, DIRECTIONS)),
    }
    metadata = out / f"train{n}.config.json"
    if (metadata.exists() and json.loads(metadata.read_bytes()) != settings) or (
        old and not metadata.exists()
    ):
        raise ValueError("incompatible saved training")
    write(metadata, settings)
    if len(old) < len(manifest):
        with (
            ProcessPoolExecutor(
                workers, initializer=init, initargs=(config["parameters"],)
            ) as pool,
            log.open("a") as stream,
        ):
            for r in pool.map(paired, manifest[len(old) :]):
                print(json.dumps(r, allow_nan=False), file=stream, flush=True)
    rows = read_rows(log)
    if len(rows) != 624 or len({r["seed"] for r in rows}) != 624:
        raise ValueError("incomplete matched training")
    tree = fit(rows)
    write(
        out / f"choice{n}.json",
        {
            "kind": "prepared-correction-v1",
            "parameters": config["parameters"],
            "empty_wrist_directions": config["empty_wrist_directions"],
            "parent_sha256": source_digest,
            "seed": seed,
            "tree": tree,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replica", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    train(a.replica, a.out, a.workers)
