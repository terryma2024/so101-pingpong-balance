"""Pair fixed and active wrists at the same prepared pose for archived launch states and new generic releases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import partial
from pathlib import Path

import check_return_corridors as surface
import fit_interior_tilt as still
from check_multirate_control import initialize
from fit_rest_return import PRIOR
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_empty_level import action, archive, make_case, reference, run
from train_response_preparation import init_checked
from train_return_axis import hard, read
from train_wrist_response import SOURCE, base

from sim import eval_retention as ev
from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import FixedWrist, finish_batch, outcome


def init_scene(policies):
    init_checked(policies)
    i, tau = read(SOURCE / "compliance-fit.json")["selected"]
    core = initialize(SOURCE, i, tau, "old-early", 480)
    ev.ENV = still.ENV
    return core


def main(out, workers):
    config = read(out / "policy.json")
    prep = read(out / "prepared-policy.json").get("empty_level_policy")
    pol = [("base", base()), ("response", config)]
    start = partial(init_scene, pol)
    core = start()
    measured = read(PRIOR / "observed-grade-records.json")
    cases = []
    for n, o in archive().items():
        for spin in (0, 1) if any(o["velocity_mm_s"]) else (1,):
            for delay in (0, 2):
                c = make_case(n, o, core, 74, 417179, spin, delay, 60)
                c["id"] = f"{n}/{spin}/{delay}"
                opt = c["options"]
                d = measured.get(n, {}).get("observed_grade_delta", [0, 0])
                opt.update(
                    grade_deg=[a + b for a, b in zip(opt["grade_deg"], d, strict=True)],
                    slip_patch=surface.PATCH,
                    interior_tilt_m=core[10:12],
                    local_relief_m=core[12:],
                )
                configs = [("prior", reference(c))]
                if prep is not None:
                    configs.append(("prepared", action(c, prep)))
                for name, recipe in configs:
                    cases.append((c, name, recipe))
    labels = ["fixed", "base", "response"]
    tasks = [(c, recipe, k) for c, _, recipe in cases for k in labels]
    with ProcessPoolExecutor(workers, initializer=start) as pool:
        cp = list(pool.map(run, tasks))
    result = []
    for off in range(0, len(cases), 8):
        src = []
        actors = []
        valid = []
        items = cases[off : off + 8]
        for j, (c, _, recipe) in enumerate(items):
            good = [
                cp[(off + j) * len(labels) + k]["admitted"] for k in range(len(labels))
            ]
            if len(set(good)) != 1:
                raise ValueError("preparation differed by controller")
            if not good[0]:
                continue
            valid.append(j)
            ev.ENV.reset(
                seed=c["seed"],
                options=dict(c["options"], **recipe, contact=Contact(*c["contact"])),
            )
            w = copy(ev.ENV)
            w.m, w.d = copy(w.m), copy(w.d)
            src.append(w)
            actors.extend(
                [FixedWrist(), EdgePulseFeedback(base()), EdgePulseFeedback(config)]
            )
        gpu = {}
        if src:
            batch = WarpRelease(src[0], len(labels), src[1:])
            finish_batch(batch, actors)
            gpu = {
                (j, k): outcome(batch.worlds[a * len(labels) + k])
                for a, j in enumerate(valid)
                for k in range(len(labels))
            }
        for j, (c, name, _) in enumerate(items):
            for k, label in enumerate(labels):
                result.append(
                    {
                        "id": c["id"],
                        "source": c["source"],
                        "preparation": name,
                        "policy": label,
                        "cpu": cp[(off + j) * len(labels) + k],
                        "gpu": gpu.get((j, k)),
                    }
                )
    save(
        out / "archive-launch-inputs.json",
        [{"case": c, "preparation": name, "recipe": r} for c, name, r in cases],
    )
    write_rows(out / "archive-launch-60.jsonl.gz", result)


def fix_generic(out, workers):
    pol = [("response", read(out / "policy.json"))]
    prep = read(out / "prepared-policy.json").get("empty_level_policy")
    if prep is None:
        return
    tasks = []
    for seed in (None, 862373, 528391, 396773):
        tasks.extend(
            (
                c,
                {"empty_wrist_directions": [0, -1], "empty_level_policy": prep},
                "fixed",
            )
            for c in hard(seed, 72, 60)
        )
    with ProcessPoolExecutor(
        workers, initializer=init_checked, initargs=(pol,)
    ) as pool:
        rr = list(pool.map(run, tasks, chunksize=3))
    seeds = ("dev", 862373, 528391, 396773)
    write_rows(
        out / "prepared-fixed.jsonl.gz",
        [dict(r, release_seed=seeds[i // 72]) for i, r in enumerate(rr)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--generic", action="store_true")
    a = p.parse_args()
    (fix_generic if a.generic else main)(a.out, a.workers)
