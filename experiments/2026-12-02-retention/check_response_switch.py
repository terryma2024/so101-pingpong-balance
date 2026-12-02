"""Use the incumbent fitted motion threshold to distinguish takeovers with a measured entry velocity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from check_response_launch import init_scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_empty_level import run
from train_printed_feedback import spec
from train_projected_roll import generic
from train_return_axis import hard, read
from train_wrist_response import base, calibrated


def main(out, workers):
    incumbent = base()
    full = read(out / "policy.json")
    cutoff = incumbent["parameters"][0]
    rule = dict(
        full, wrist_response=dict(full["wrist_response"], entry_speed_mm_s=cutoff)
    )
    save(out / "moving-entry-policy.json", rule)
    pol = [("base", incumbent), ("full", full), ("moving-entry", rule)]
    cs, meta, start = calibrated(116527, [0, 2, 5], method="wrist-late")
    save(out / "moving-entry-inputs.json", {"cases": spec(cs), "meta": meta})
    write_rows(
        out / "moving-entry-handoff.jsonl.gz",
        paired(cs, pol, 60, workers, initialize=start),
    )
    rs = generic(hard(351697, 72, 60), pol, workers)
    write_rows(out / "moving-entry-generic.jsonl.gz", rs)
    entries = read(out / "archive-launch-inputs.json")
    prior = load(out / "archive-launch-60.jsonl.gz")
    jobs = [(r["case"], r["recipe"], "moving-entry") for r in entries]
    with ProcessPoolExecutor(workers, initializer=partial(init_scene, pol)) as pool:
        rr = list(pool.map(run, jobs))
    baseline = [r["cpu"] for r in prior if r["policy"] == "base"]
    for a, b in zip(rr, baseline, strict=True):
        if (
            a["id"] != b["id"]
            or a["admitted"] != b["admitted"]
            or abs(a["time_s"] - b["time_s"]) > 1 / 480
        ):
            raise ValueError(
                "Motion-gated release differed from the original pitch hold"
            )
    write_rows(
        out / "moving-entry-archive.jsonl.gz",
        [
            dict(row, preparation=e["preparation"])
            for row, e in zip(rr, entries, strict=True)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    main(a.out, a.workers)
