"""Find the exact 60 s dev upper bound for the finite two-stroke library after freezing the learned policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_guard_approach import CROSS
from train_projected_roll import generic, init_generic
from train_return_axis import hard, read
from train_wrist_response import FIRST, constant

from sim import eval_retention as ev
from sim.retention_wrist_response import STROKES


def main(out, workers):
    read(out / "selection.json")
    ref = {
        r["id"]: r for r in load(CROSS / "axis-dev.jsonl.gz") if r["policy"] == "axis"
    }
    cases = hard(None, 72, 8)
    if set(ref) != {c["id"] for c in cases}:
        raise ValueError("development release identities differ")
    if any(r["latched_low"] for r in ref.values() if r["censored"]):
        raise ValueError("A held baseline release has a low latch")
    failed = [c for c in cases if not ref[c["id"]]["censored"]]
    pol = [(f"{i}/{j}", constant(i, j)) for i in FIRST for j in range(len(STROKES))]
    short = generic(failed, pol, workers)
    jobs = []
    longcases = {c["id"]: c for c in hard(None, 72, 60)}
    for r in short:
        if (
            r["policy"] == "0/0"
            and abs(r["time_s"] - min(8, ref[r["id"]]["time_s"])) > 1 / 480
        ):
            raise ValueError("baseline differs from the archived 60 s trajectory")
        if r["censored"] and not r["latched_low"]:
            jobs.append((longcases[r["id"]], r["policy"]))
    with ProcessPoolExecutor(
        workers, initializer=init_generic, initargs=(pol,)
    ) as pool:
        long = list(pool.map(ev.run_one, jobs, chunksize=3))
    keys = (
        "id",
        "policy",
        "time_s",
        "censored",
        "latched_low",
        "stop",
        "stop_s",
        "pulse_tick",
    )
    write_rows(
        out / "dev-envelope-8.jsonl.gz", [{k: r[k] for k in keys} for r in short]
    )
    write_rows(
        out / "dev-envelope-60.jsonl.gz", [{k: r[k] for k in keys} for r in long]
    )
    saved = {r["id"] for r in long if r["censored"] and not r["latched_low"]}
    save(
        out / "dev-envelope.json",
        {
            "baseline_full": len(ref) - len(failed),
            "actions": len(pol),
            "screened": len(short),
            "extended": len(long),
            "recoverable": sorted(saved),
            "upper": len(ref) - len(failed) + len(saved),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    main(a.out, a.workers)
