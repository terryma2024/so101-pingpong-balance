"""Check preparation admission and retention from five archived, measured launch states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from historical_releases import launches
from settled_roll_study import write_rows
from train_camera_feedback import PARENT, save
from train_settled_feedback import TUNE

from sim import eval_retention as ev


def replay(task):
    c, label = task
    opt = c["options"].copy()
    if label == "original-wrist":
        opt["empty_wrist_directions"] = [0, 0]
    elif label != "original-lift":
        opt["align_high_empty_pitch"] = True
        opt["empty_release_roll"] = 2093 if label == "aligned-2093" else 2102
    try:
        r = ev.run_one((dict(c, options=opt), label))
    except ValueError as error:
        expected = {
            "encoder": "pre-release wrist protection: encoder",
            "launch_window": "preparation requires a fresh admissible release",
        }
        if str(error) != expected.get(ev.ENV.hold_reason):
            raise
        return {
            "recording": c["recording"],
            "id": c["id"],
            "policy": label,
            "admitted": False,
            "reason": ev.ENV.hold_reason,
        }
    if r["low_ticks"] or r["latched_low"]:
        raise ValueError("low pitch register after release")
    return dict(
        r,
        recording=c["recording"],
        admitted=True,
        release_encoder=ev.ENV.preparation["encoder"],
    )


def main(out, workers):
    controllers = [
        (s, PARENT)
        for s in ("original-wrist", "original-lift", "aligned-2093", "aligned-2102")
    ]
    controllers.extend((str(s), out / f"feedback-{s}.json") for s in TUNE)
    batch = list(launches())
    with ProcessPoolExecutor(
        workers, initializer=ev.init_worker, initargs=(controllers, True)
    ) as pool:
        rows = list(
            pool.map(
                replay, ((c, s) for c in batch for s, _ in controllers), chunksize=4
            )
        )
    write_rows(out / "historical.jsonl.gz", rows)
    report = {}
    for name in sorted({c["recording"] for c in batch}):
        c = next(c for c in batch if c["recording"] == name)
        data = {}
        for s, _ in controllers:
            group = [r for r in rows if r["recording"] == name and r["policy"] == s]
            valid = [r for r in group if r["admitted"]]
            data[s] = {
                "n": len(group),
                "admitted": len(valid),
                "held": sum(r["censored"] for r in valid),
                "mean_s": float(np.mean([r["time_s"] for r in valid]))
                if valid
                else None,
                "rejections": sorted({r["reason"] for r in group if not r["admitted"]}),
            }
        report[name] = {
            "start": c["options"]["start_counts"],
            "hold": c["options"]["hold_counts"],
            "observed_s": c["observed_lower_or_interval_s"],
            "results": data,
        }
    save(out / "historical-summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    main(args.out, args.workers)
