"""Extend all 12 frozen calibrated takeovers to 300 s using the saved 60 s release manifest."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from check_multirate_control import initialize
from check_wrist_response import policies
from settled_roll_study import write_rows
from train_cross_backend_roll import paired
from train_return_axis import read
from train_wrist_response import SOURCE


def saved_cases(out, hz=480, method="old-early"):
    model, tau = read(SOURCE / "compliance-fit.json")["selected"]
    start = partial(initialize, SOURCE, model, tau, method, hz)
    core = start()
    cases = []
    for r in read(out / f"check-{hz}-inputs.json")["cases"]:
        c = r["anchor"]
        p = core.copy()
        p[4:6] = (np.array(core[4:6]) + c["grade_delta"]).tolist()
        cases.append((c, p, r["model"], r["spin"], r["delay"]))
    return cases, start


def main(out, workers):
    cases, start = saved_cases(out)
    result = paired(
        cases, [("fixed", None), *policies(out)], 300, workers, initialize=start
    )
    write_rows(out / "check-record-480-300.jsonl.gz", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
