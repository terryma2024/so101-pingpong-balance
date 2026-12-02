"""Search admissible wrist sequences for failures of the prepared speed feedback on dev6."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from archive_wrist_study import OUT, read_rows
from search_remaining_releases import cpu_verify, search, sequence_commands

from sim.eval_retention import init_worker, run_one
from sim.retention_contact import Contact
from sim.retention_feedback import Feedback
from sim.retention_pulse import PulseEnv
from sim.train_retention_pulse import outcome

DATA = OUT / "prepared-feedback6"


def inputs():
    selection = json.loads((DATA / "selection.json").read_bytes())
    primary = selection["primary"]
    cases = json.loads(gzip.decompress((DATA / "dev.manifest.json.gz").read_bytes()))[
        "cases"
    ]
    rows = {
        r["id"]: r
        for s in gzip.decompress(
            (DATA / (primary + ".jsonl.gz")).read_bytes()
        ).splitlines()
        if (r := json.loads(s))["group"] == "combined" and not r["censored"]
    }
    return primary, [
        (
            dict(c, options=dict(c["options"], empty_wrist_directions=[0, -1])),
            rows[c["id"]],
        )
        for c in cases
        if c["id"] in rows
    ]


def measure(out):
    primary, cases = inputs()
    init_worker([(primary, str(DATA / (primary + ".json")))], True)
    env = PulseEnv()
    out.parent.mkdir(exist_ok=True, parents=True)
    prior_rows = read_rows(out) if out.exists() else []
    if [r["id"] for r in prior_rows] != [c["id"] for c, _ in cases[: len(prior_rows)]]:
        raise ValueError("unexpected saved release order")
    try:
        with out.open("a") as stream:
            for case, reference in cases[len(prior_rows) :]:
                if run_one((case, primary)) != reference:
                    raise ValueError("reference trajectory did not reproduce")
                ordinary = search(env, case, [], True, ordinary_only=True)
                pulse = None
                if ordinary["seconds"] < 60 or ordinary["latched_low"]:
                    pulse = search(env, case, [ordinary["sequence"]], True)
                for r in [ordinary] + ([pulse] if pulse else []):
                    t, latch = cpu_verify(env, case, np.array(r["sequence"]), True)
                    if (t, latch) != (r["seconds"], r["latched_low"]):
                        raise ValueError("selected register sequence did not reproduce")
                row = {
                    "id": case["id"],
                    "seed": case["seed"],
                    "moving": case["moving"],
                    "profile": case["options"]["profile"],
                    "feedback_s": reference["time_s"],
                    "ordinary": ordinary,
                    "pulse_allowed": pulse,
                }
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    finally:
        env.close()


def correction_bank(out, workers):
    from train_prepared_correction import init, paired

    primary, failures = inputs()
    gains = json.loads((DATA / (primary + ".json")).read_bytes())["parameters"]
    out.parent.mkdir(exist_ok=True, parents=True)
    with (
        ProcessPoolExecutor(workers, initializer=init, initargs=(gains,)) as pool,
        out.open("x") as stream,
    ):
        for (case, reference), row in zip(
            failures, pool.map(paired, [c for c, _ in failures]), strict=True
        ):
            if row["seconds"][0] != reference["time_s"] or any(row["locked"]):
                raise ValueError("ordinary bank did not reproduce its reference")
            print(
                json.dumps(dict(row, id=case["id"]), allow_nan=False),
                file=stream,
                flush=True,
            )


def timing_job(job):
    case, gains, sequence, delay, axes = job
    env = PulseEnv()
    try:
        actor = Feedback(gains)
        obs, _ = env.reset(
            seed=case["seed"],
            options=dict(case["options"], contact=Contact(*case["contact"])),
        )
        seq = np.array(sequence)
        deadlines = seq[1:7].reshape(1, 2, 3).cumsum(axis=2)
        targets = seq[7:].reshape(1, 2, 4)
        while True:
            pulse = False
            if env.tick < delay:
                action = actor.step(obs)
            else:
                actions, trigger = sequence_commands(
                    env.tick - delay,
                    seq[:1],
                    env.goal[None],
                    np.array([env.pulse_start is None]),
                    deadlines,
                    targets,
                    True,
                )
                action = actions[0].copy()
                pulse = bool(trigger[0])
                if axes == "roll":
                    action[1], pulse = 0.0, False
                elif axes == "pitch":
                    action[0] = 0.0
            obs, _, fell, truncated, _ = env.step(action, start_pulse=pulse)
            if fell or truncated:
                return dict(outcome(env), id=case["id"], delay=delay, axes=axes)
    finally:
        env.close()


def timing(search_file, out, workers):
    primary, failures = inputs()
    results = {r["id"]: r for r in read_rows(search_file)}
    if set(results) != {c["id"] for c, _ in failures}:
        raise ValueError("timing requires the complete search")
    gains = json.loads((DATA / (primary + ".json")).read_bytes())["parameters"]
    jobs = []
    for case, _ in failures:
        r = results[case["id"]]
        candidates = [r["ordinary"], r["pulse_allowed"]]
        win = next(
            (
                x
                for x in candidates
                if x and x["seconds"] == 60 and not x["latched_low"]
            ),
            None,
        )
        if win:
            for delay, axes in (
                (0, "both"),
                (3, "both"),
                (5, "both"),
                (8, "both"),
                (0, "roll"),
                (0, "pitch"),
            ):
                jobs.append((case, gains, win["sequence"], delay, axes))
    with ProcessPoolExecutor(workers) as pool, out.open("x") as stream:
        for r in pool.map(timing_job, jobs):
            if (
                r["delay"] == 0
                and r["axes"] == "both"
                and (not r["censored"] or r["latched_low"])
            ):
                raise ValueError("timing control changed the original rescue")
            print(json.dumps(r, allow_nan=False), file=stream, flush=True)


def empty_roll(out, workers):
    from preposition_study import evaluate

    primary, _ = inputs()
    manifest = json.loads(
        gzip.decompress((DATA / "dev.manifest.json.gz").read_bytes())
    )["cases"]
    controls = [(primary, str(DATA / (primary + ".json")))]
    jobs = [
        (c, primary, [direction, -1], "diagnostic")
        for c in manifest
        if c["group"] == "combined"
        for direction in (-1, 0, 1)
    ]
    with (
        ProcessPoolExecutor(
            workers, initializer=init_worker, initargs=(controls, True)
        ) as pool,
        out.open("x") as stream,
    ):
        for r in pool.map(evaluate, jobs):
            print(json.dumps(r, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank-workers", type=int, default=0)
    parser.add_argument("--timing-from", type=Path)
    parser.add_argument("--timing-workers", type=int, default=12)
    parser.add_argument("--empty-roll-workers", type=int, default=0)
    args = parser.parse_args()
    if args.empty_roll_workers:
        empty_roll(args.out, args.empty_roll_workers)
    elif args.timing_from:
        timing(args.timing_from, args.out, args.timing_workers)
    elif args.bank_workers:
        correction_bank(args.out, args.bank_workers)
    else:
        measure(args.out)
