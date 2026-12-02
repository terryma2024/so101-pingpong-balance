"""Check the frozen two-decision controller on fresh releases, multi-rate handoffs, and loaded pitch uncertainty."""

import argparse
from functools import partial
from pathlib import Path

import fit_interior_tilt as still
from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_printed_feedback import spec
from train_projected_roll import generic
from train_return_axis import hard, read
from train_wrist_response import HOLD, base, calibrated


def install_motor(start, pars):
    start()
    still.ENV.motor = still.ENV.motor.copy()
    still.ENV.motor[:, 1] = pars


def policies(out):
    choice = read(out / "selection.json")
    configs = read(out / "policies.json")
    scores = choice["scores"]
    challengers = [
        k
        for k in configs
        if k != "base" and scores[k]["latches"] <= scores["base"]["latches"]
    ]
    best = max(challengers, key=lambda k: scores[k]["score"]) if challengers else None
    primary = [("joint", read(MOVING / "joint-policy.json")), ("base", base())]
    if best is not None:
        primary.append((best, configs[best]))
    return primary


def main(out, workers):
    pol = policies(out)
    for seed in (None, *HOLD):
        write_rows(
            out / f"check-{seed or 'dev'}.jsonl.gz",
            generic(hard(seed, 72, 60), pol, workers),
        )
    motor = read(out / "pitch-response.json")["models"]
    for hz, method in ((480, "old-early"), (1920, "wrist-late")):
        cs, meta, start = calibrated(837169, [0, 2, 5], hz, method)
        save(out / f"check-{hz}-inputs.json", {"cases": spec(cs), "meta": meta})
        checks = [("nominal", cs, start)]
        if hz == 480:
            for label in ("prior-2", "fitted"):
                pars, d = motor[label]
                changed = [(*c[:4], d) for c in cs]
                checks.append((label, changed, partial(install_motor, start, pars)))
        for label, cases, init in checks:
            rr = paired(cases, [("fixed", None), *pol], 60, workers, initialize=init)
            write_rows(out / f"check-record-{hz}-{label}.jsonl.gz", rr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
