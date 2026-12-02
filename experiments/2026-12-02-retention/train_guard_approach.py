"""Learn the last ordinary wrist target before an observed outward ball reaches the 40 mm guard."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from check_return_momentum import active_init
from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import simulate
from train_printed_feedback import spec
from train_projected_roll import generic
from train_return_axis import hard, read, setup_cases
from train_terminal_return import sample

from sim.retention_edge_pulse import GuardApproach

CROSS = MOVING.parent / "cross-lobe6"
PRIOR = MOVING.parent / "entry-motion6"
OFFSETS = [
    None,
    [0, None],
    [None, 0],
    [0, 0],
    [18, None],
    [-18, None],
    [None, 34],
    [None, -34],
    [18, 34],
    [-18, 34],
    [18, -34],
    [-18, -34],
]
LEADS = [0.24, 0.52]


def rule(base, lead, left, right, feature="right_mm", threshold=0, trigger=40):
    return dict(
        base,
        guard_approach={
            "lead_s": lead,
            "trigger_mm": trigger,
            "ticks": 21,
            "feature": feature,
            "threshold": float(threshold),
            "offsets": [left, right],
        },
    )


def domains(seed, held):
    stages = [0, 2, 5] if held else [1, 3, 4]
    cases = sample(CROSS, PRIOR, seed, stages)
    legacy, initial = setup_cases(
        PRIOR,
        "legacy",
        seed + 1,
        stages,
        ["opt-4-84", "opt-5-9"] if held else ["opt-6-43", "opt-6-69"],
    )
    return [
        ("terminal", cases, partial(active_init, CROSS, PRIOR, "terminal")),
        ("legacy", legacy, initial),
    ]


def collect(out, workers, early):
    gates = [(0.30, 10), (0.30, 24)] if early else [(lead, 40) for lead in LEADS]
    out.mkdir(parents=True, exist_ok=True)
    base = read(MOVING / "joint-policy.json")
    opts = [
        (f"{a}/{i}", rule(base, lead, target, target, trigger=radius))
        for a, (lead, radius) in enumerate(gates)
        for i, target in enumerate(OFFSETS)
    ]
    save(
        out / "bank.json",
        {
            "gates": gates,
            "offsets": OFFSETS,
            "features": GuardApproach.features,
            "ticks": 21,
        },
    )
    for label, cases, init in domains(353863, False):
        save(out / f"{label}-train-inputs.json", {"seed": 353863, "cases": spec(cases)})
        jobs = [(*c, k, p, 8) for c in cases for k, p in opts]
        with ProcessPoolExecutor(workers, initializer=init) as pool:
            rows = list(pool.map(simulate, jobs, chunksize=3))
        write_rows(out / f"{label}-train.jsonl.gz", rows)
    for seed in (337829, 691193):
        write_rows(
            out / f"generic-train-{seed}.jsonl.gz",
            generic(hard(seed, 72, 8), opts, workers),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=22)
    p.add_argument("--early", action="store_true")
    a = p.parse_args()
    collect(a.out, a.workers, a.early)
