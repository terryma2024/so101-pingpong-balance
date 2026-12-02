"""Collect paired one- and two-axis command returns before and after measuring the first 0.2 s of motion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from check_multirate_control import initialize
from check_return_momentum import handoff_cases_from_core
from fit_rest_return import MOVING
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import simulate
from train_guard_approach import CROSS
from train_printed_feedback import spec
from train_projected_roll import generic
from train_return_axis import hard, read

from sim.retention_wrist_response import STROKES

SOURCE = MOVING.parent / "guard-approach6"
FIRST = (0, 1, 2, 3, 4, 5, 6, 7, 8)
TRAIN = (872341, 517931)
SELECT = (795149, 264763)
HOLD = (491881, 672757, 310333)


def calibrated(seed, stages, hz=480, method="old-early"):
    model, tau = read(SOURCE / "compliance-fit.json")["selected"]
    start = partial(initialize, SOURCE, model, tau, method, hz)
    core = start()
    _, cs, meta = handoff_cases_from_core(core, seed, stages)
    selected = [
        (c, r)
        for c, r in zip(cs, meta, strict=True)
        if r["spin_source"]
        == ("cpu", "gpu")[(int(r["mode"] == "camera") + stages.index(r["stage"])) % 2]
    ]
    return [c for c, _ in selected], [r for _, r in selected], start


def base():
    return read(CROSS / "axis-policy.json")


def constant(i, j):
    return dict(
        base(),
        wrist_response={
            "ticks": [6, 21],
            "first": {"action": i},
            "second": [{"action": j} for _ in STROKES],
        },
    )


def pack(rows):
    # All follow-up actions share the same observable prefix for a given first stroke.
    size = len(STROKES) * len(FIRST)
    out = []
    for offset in range(0, len(rows), size):
        part = rows[offset : offset + size]
        first = part[0]["response_views"][0]
        second = []
        for k, i in enumerate(FIRST):
            block = part[k * len(STROKES) : (k + 1) * len(STROKES)]
            view = block[0]["response_views"][1]
            if any(
                r["response_views"] != [first, view] or r["policy"] != f"{i}/{j}"
                for j, r in enumerate(block)
            ):
                raise ValueError("unmatched pre-action observation")
            second.append(view)
        out.append(
            {
                "id": part[0].get("id", part[0].get("name")),
                "first": first,
                "second": second,
                "seconds": [r["time_s"] for r in part],
                "low": [int(r["latched_low"]) for r in part],
            }
        )
    return out


def collect(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    policies = [
        (f"{i}/{j}", constant(i, j)) for i in FIRST for j in range(len(STROKES))
    ]
    for seed in TRAIN:
        rows = generic(hard(seed, 72, 6), policies, workers)
        write_rows(out / f"train-{seed}.jsonl.gz", pack(rows))
    stages = [1, 3, 4]
    for name, method in (("side", "old-early"), ("wrist", "wrist-late")):
        cs, meta, start = calibrated(428741, stages, method=method)
        save(out / f"train-{name}-inputs.json", {"cases": spec(cs), "meta": meta})
        tasks = [(*c, k, p, 6) for c in cs for k, p in policies]
        with ProcessPoolExecutor(workers, initializer=start) as pool:
            rows = list(pool.map(simulate, tasks, chunksize=3))
        write_rows(out / f"train-{name}.jsonl.gz", pack(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    collect(a.out, a.workers)
