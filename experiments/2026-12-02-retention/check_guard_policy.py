"""Evaluate the frozen approach rule on new generic releases and held-out calibrated wrist takeovers."""

import argparse
from pathlib import Path

from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_guard_approach import domains
from train_printed_feedback import spec
from train_projected_roll import generic
from train_return_axis import hard, read


def main(out, workers):
    base = read(MOVING / "joint-policy.json")
    policy = read(out / "guard-policy.json")
    pol = [("joint", base), ("approach", policy)]
    for seed in (None, 593387, 925183, 364711):
        key = str(seed) if seed is not None else "dev"
        write_rows(
            out / f"generic-check-{key}.jsonl.gz",
            generic(hard(seed, 72, 60), pol, workers),
        )
    for name, cases, init in domains(508537, True):
        save(out / f"{name}-check-inputs.json", {"cases": spec(cases)})
        write_rows(
            out / f"{name}-check-60.jsonl.gz",
            paired(cases, [("fixed", None), *pol], 60, workers, initialize=init),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    main(a.out, a.workers)
