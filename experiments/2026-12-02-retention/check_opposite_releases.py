"""Test which eight-tick openings can serve indistinguishable releases with opposite initial velocities."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_replan_programs import initialize
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_return_axis import hard, read
from train_visual_replan import PRIOR

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_replan import COMMANDS


def releases(horizon):
    pairs = []
    for case in hard(656273, 36, horizon):
        velocity = np.asarray(case["options"]["velocity_mm_s"])
        for direction in (1, -1):
            opt = dict(case["options"], velocity_mm_s=(direction * velocity).tolist())
            pairs.append(dict(case, id=f"{case['id']}/{direction}", options=opt))
    return pairs


def main(out, workers):
    programs = {
        str(i): {"begin": 0, "blocks": [i, 0, 0, 0]} for i in range(1, len(COMMANDS))
    }
    controls = ["base", *programs]
    initialize(programs)
    inputs = []
    standard = read(PRIOR)
    short = releases(6)
    for a, b in zip(short[::2], short[1::2], strict=True):
        observed = []
        for case in (a, b):
            options = dict(
                case["options"],
                contact=Contact(*case["contact"]),
                empty_wrist_directions=standard["empty_wrist_directions"],
            )
            obs, _ = ev.ENV.reset(seed=case["seed"], options=options)
            observed.append(obs.copy())
        if not np.array_equal(*observed):
            raise ValueError("opposite velocities differ in the first policy view")
        inputs.append(
            {
                "id": a["id"].split("/")[0],
                "seed": a["seed"],
                "xy": a["options"]["start_mm"],
                "velocity": a["options"]["velocity_mm_s"],
                "view": observed[0].tolist(),
            }
        )
    save(out / "opposite-inputs.json", inputs)
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(programs,)
    ) as pool:
        screen = list(
            pool.map(ev.run_one, [(c, k) for c in short for k in controls], chunksize=3)
        )
        write_rows(out / "opposite-6.jsonl.gz", screen)
        long = {c["id"]: c for c in releases(60)}
        jobs = [
            (long[r["id"]], r["policy"])
            for r in screen
            if r["time_s"] >= 6 and not r["latched_low"]
        ]
        rows = list(pool.map(ev.run_one, jobs, chunksize=3))
        write_rows(out / "opposite-60.jsonl.gz", rows)
    good = {
        (r["id"], r["policy"])
        for r in rows
        if r["time_s"] >= 60 and not r["latched_low"]
    }
    counts = []
    for a, b in zip(short[::2], short[1::2], strict=True):
        avail = [{k for k in controls if (c["id"], k) in good} for c in (a, b)]
        each = sum(bool(x) for x in avail)
        joint = 2 if set.intersection(*avail) else min(1, each)
        counts.append(
            {
                "id": a["id"].split("/")[0],
                "base": sum("base" in x for x in avail),
                "per_direction": each,
                "common": joint,
                "controls": [sorted(x) for x in avail],
            }
        )
    save(
        out / "opposite-summary.json",
        {
            "pairs": counts,
            **{
                k: sum(r[k] for r in counts)
                for k in ("base", "per_direction", "common")
            },
            "conflicting_pairs": sum(r["per_direction"] > r["common"] for r in counts),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
